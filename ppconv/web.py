"""The REST API and the web page, on the standard library's threading HTTP server.

Uploads come either as the raw request body (``Content-Type: image/png`` and the operation in
the query string) or as ``multipart/form-data`` with a ``file`` field. See README.md for the
endpoints.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import re
import time
import urllib.parse
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from . import VERSION
from .jobs import JobError
from .models import InUse, ModelError
from .options import OptionError
from .settings import SettingsError

log = logging.getLogger("pp-conv")
STATIC = Path(__file__).with_name("static")
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
                ".ico": "image/x-icon"}
MEDIA_FORMATS = {"image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/pjpeg": ".jpg",
                 "image/gif": ".gif", "image/bmp": ".bmp", "image/x-ms-bmp": ".bmp", "image/tiff": ".tiff",
                 "image/webp": ".webp", "application/pdf": ".pdf", "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
                 "audio/wav": ".wav", "audio/wave": ".wav", "audio/x-wav": ".wav", "audio/vnd.wave": ".wav",
                 "audio/flac": ".flac", "audio/x-flac": ".flac", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a"}
FORMAT_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff", ".webp": "image/webp",
                ".pdf": "application/pdf", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac",
                ".m4a": "audio/mp4"}
QUIET = re.compile(r"^/(?:api/(?:status|health|jobs/[0-9a-f]+(?:/input)?|llm/log|models)|static/.*)?$")
MAX_WAIT = 60.0


class HttpError(Exception):
    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status = status
        self.extra = extra


class Response:
    def __init__(self, body: bytes, content_type: str, status: int = 200, headers: Optional[Dict[str, str]] = None):
        self.body = body
        self.content_type = content_type
        self.status = status
        self.headers = headers or {}


def json_response(data, status: int = 200, headers: Optional[Dict[str, str]] = None) -> Response:
    return Response(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8",
                    status, headers)


def attachment(filename: str, inline: bool = False) -> str:
    fallback = re.sub(r'[^A-Za-z0-9._-]+', "_", filename) or "result"
    quoted = urllib.parse.quote(filename, safe="")
    return '%s; filename="%s"; filename*=UTF-8\'\'%s' % ("inline" if inline else "attachment", fallback, quoted)


# ------------------------------------------------------------------------------ uploads


def header_params(value: str, header: str = "content-type") -> Message:
    message = Message()
    message[header] = value
    return message


def parse_multipart(body: bytes, content_type: str) -> Dict[str, Tuple[Optional[str], str, bytes]]:
    """``multipart/form-data`` fields: name -> (filename, content type, data); the first of a name wins."""
    boundary = header_params(content_type).get_param("boundary")
    if not boundary or not isinstance(boundary, str) or len(boundary) > 200:
        raise HttpError(400, "multipart body without a boundary")
    delimiter = b"\r\n--" + boundary.encode("latin-1")
    data = (b"\r\n" + body) if body.startswith(delimiter[2:]) else body
    sections = data.split(delimiter)
    if len(sections) < 3:
        raise HttpError(400, "malformed multipart body")
    fields: Dict[str, Tuple[Optional[str], str, bytes]] = {}
    for section in sections[1:]:
        if section.startswith(b"--"):
            break
        section = section.lstrip(b" \t")
        if not section.startswith(b"\r\n"):
            raise HttpError(400, "malformed multipart body")
        head, separator, content = section[2:].partition(b"\r\n\r\n")
        if not separator:
            raise HttpError(400, "malformed multipart part")
        headers = {}
        for line in head.decode("utf-8", "replace").split("\r\n"):
            key, _, value = line.partition(":")
            headers[key.strip().lower()] = value.strip()
        disposition = header_params(headers.get("content-disposition", ""), "content-disposition")
        name = disposition.get_param("name", header="content-disposition")
        if not isinstance(name, str) or name in fields:
            continue
        filename = disposition.get_filename()
        fields[name] = (filename, headers.get("content-type", "text/plain").split(";")[0].strip().lower(), content)
    return fields


def sniff(data: bytes) -> Optional[str]:
    """The file format from its first bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data.startswith(b"%PDF-"):
        return ".pdf"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tiff"
    if data.startswith(b"BM"):
        return ".bmp"
    if data[:4] in (b"RIFF", b"RF64", b"BW64") and data[8:12] == b"WAVE":
        return ".wav"
    if data.startswith(b"fLaC"):
        return ".flac"
    if data[4:12] == b"ftypM4A ":
        return ".m4a"
    if data.startswith(b"ID3") or (len(data) >= 4 and data[0] == 0xff and data[1] & 0xe6 == 0xe2
                                   and data[1] & 0x18 != 0x08 and data[2] >> 4 not in (0, 15)
                                   and data[2] & 0x0c != 0x0c):
        return ".mp3"
    return None


def picture_format(explicit: Optional[str], filename: Optional[str], media_type: Optional[str], data: bytes) -> str:
    if explicit:
        explicit = explicit.strip().lower()
        return explicit if explicit.startswith(".") else "." + explicit
    suffix = Path(filename).suffix.lower() if filename else ""
    if suffix:
        return suffix
    if media_type and media_type in MEDIA_FORMATS:
        return MEDIA_FORMATS[media_type]
    return sniff(data) or ""


# ------------------------------------------------------------------------------ access


class Access:
    """Who may call the API.

    * ``Host`` must be an IP address, ``localhost`` or a configured name (DNS rebinding);
    * a request that changes something and comes from a web page of another origin is refused,
      unless that origin is allowed for CORS;
    * with a token every API call except /api/health needs it (``Authorization: Bearer``,
      ``X-PP-Token`` or ``?token=`` for links).
    """

    def __init__(self, token: str = "", cors_origins: Tuple[str, ...] = (), hosts: Tuple[str, ...] = ()):
        self.token = token
        self.cors_origins = tuple(o.rstrip("/") for o in cors_origins if o)
        self.hosts = tuple(h.lower() for h in hosts if h)

    def host_allowed(self, host_header: Optional[str]) -> bool:
        if "*" in self.hosts:
            return True
        host = (host_header or "").strip().lower()
        if host.startswith("["):
            host = host[1:].partition("]")[0]
        elif host.count(":") == 1:
            host = host.partition(":")[0]
        if not host:
            return False
        try:
            ipaddress.ip_address(host)
            return True
        except ValueError:
            pass
        return host == "localhost" or host.endswith(".localhost") or host in self.hosts

    def cors_origin(self, origin: Optional[str]) -> Optional[str]:
        if not origin:
            return None
        if "*" in self.cors_origins or origin.rstrip("/") in self.cors_origins:
            return origin
        return None

    @staticmethod
    def same_origin(origin: str, host: Optional[str]) -> bool:
        parsed = urllib.parse.urlsplit(origin)
        return bool(host) and parsed.scheme in ("http", "https") and parsed.netloc.lower() == (host or "").lower()

    def authorized(self, headers, query: Mapping[str, str]) -> bool:
        if not self.token:
            return True
        offered = ""
        auth = headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            offered = auth[7:].strip()
        offered = offered or headers.get("X-PP-Token") or query.get("token") or ""
        return hmac.compare_digest(offered.encode("utf-8"), self.token.encode("utf-8"))


# ------------------------------------------------------------------------------ handler


class Request:
    def __init__(self, handler: "Handler", method: str):
        self.handler = handler
        self.method = method
        parsed = urllib.parse.urlsplit(handler.path)
        self.path = urllib.parse.unquote(parsed.path)
        self.query = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query, keep_blank_values=True).items()}
        self.headers = handler.headers
        self._body: Optional[bytes] = None

    def body(self, limit: int) -> bytes:
        if self._body is not None:
            return self._body
        handler = self.handler
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            chunks, size = [], 0
            while True:
                line = handler.rfile.readline(1024)
                try:
                    length = int(line.split(b";")[0].strip(), 16)
                except ValueError:
                    raise HttpError(400, "malformed chunked body")
                if length == 0:
                    while handler.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                        pass
                    break
                size += length
                if size > limit:
                    handler.close_connection = True
                    raise HttpError(413, "the upload is larger than %d MB" % (limit // 2 ** 20))
                chunks.append(handler.rfile.read(length))
                handler.rfile.readline(1024)
            self._body = b"".join(chunks)
            return self._body
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise HttpError(400, "bad Content-Length")
        if length > limit:
            handler.close_connection = True
            raise HttpError(413, "the upload is larger than %d MB" % (limit // 2 ** 20))
        self._body = handler.rfile.read(length) if length else b""
        return self._body

    def unread_body(self) -> bool:
        if self._body is not None:
            return False
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            return True
        try:
            return int(self.headers.get("Content-Length") or 0) > 0
        except ValueError:
            return True

    def json(self, limit: int = 4 * 2 ** 20):
        data = self.body(limit)
        if not data:
            return {}
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise HttpError(400, "the body is not valid JSON")


Route = Tuple[str, "re.Pattern", Callable]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "pp-conv/" + VERSION
    routes: List[Route] = []
    api = None  # set by make_server: the Api instance
    access: Access = Access()

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler's signature
        log.debug("%s " + format, self.address_string(), *args)

    def _dispatch(self, method: str) -> None:
        started = time.time()
        request = Request(self, method)
        origin = self.headers.get("Origin")
        cors = self.access.cors_origin(origin)
        try:
            if not self.access.host_allowed(self.headers.get("Host")):
                raise HttpError(403, "unknown Host header; set PPCONV_ALLOWED_HOSTS to accept it")
            if method == "OPTIONS":
                response = self._preflight(cors)
            else:
                if (method not in ("GET", "HEAD") and origin and not cors
                        and not Access.same_origin(origin, self.headers.get("Host"))):
                    raise HttpError(403, "requests from %s are not allowed (PPCONV_CORS_ORIGINS)" % origin)
                if request.path.startswith("/api/") and request.path != "/api/health" \
                        and not self.access.authorized(self.headers, request.query):
                    raise HttpError(401, "a token is required")
                response = self._route(request)
        except HttpError as exc:
            response = json_response(dict({"error": str(exc)}, **exc.extra), exc.status)
        except (OptionError, SettingsError, JobError, InUse, ModelError) as exc:
            status = getattr(exc, "status", None) or (409 if isinstance(exc, InUse) else 400)
            response = json_response({"error": str(exc)}, status)
        except (BrokenPipeError, ConnectionResetError):
            return
        except BaseException as exc:  # noqa: BLE001 - one request must not stop the server
            if isinstance(exc, KeyboardInterrupt):
                raise
            log.exception("%s %s", method, request.path)
            response = json_response({"error": "internal error: %s" % exc}, 500)
        if request.unread_body():
            self.close_connection = True  # the next request would start inside this body
        if cors:
            response.headers.setdefault("Access-Control-Allow-Origin", cors)
            response.headers.setdefault("Access-Control-Expose-Headers",
                                        "Content-Disposition, Location, X-PP-Job, X-PP-Revision")
            response.headers["Vary"] = "Origin"
        self._send(response, method == "HEAD")
        if not QUIET.match(request.path) or response.status >= 400:
            log.info("%s %s %s %d (%d bytes, %.2f s)", self.client_address[0], method, request.path,
                     response.status, len(response.body), time.time() - started)

    def _preflight(self, cors: Optional[str]) -> Response:
        if not cors:
            raise HttpError(403, "origin not allowed (PPCONV_CORS_ORIGINS)")
        headers = {
            "Access-Control-Allow-Origin": cors,
            "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization, X-PP-Token, X-PP-Client",
            "Access-Control-Max-Age": "600"}
        # Chromium asks before a public page (e.g. a web app on https) calls a local address.
        if (self.headers.get("Access-Control-Request-Private-Network") or "").lower() == "true":
            headers["Access-Control-Allow-Private-Network"] = "true"
        return Response(b"", "text/plain", 204, headers)

    def _route(self, request: Request) -> Response:
        allowed = []
        for method, pattern, function in self.routes:
            match = pattern.fullmatch(request.path)
            if not match:
                continue
            if method == request.method or (method == "GET" and request.method == "HEAD"):
                return function(self.api, request, **match.groupdict())
            allowed.append(method)
        if allowed:
            raise HttpError(405, "use %s" % ", ".join(sorted(set(allowed))))
        raise HttpError(404, "not found: %s" % request.path)

    def _send(self, response: Response, head_only: bool) -> None:
        try:
            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in response.headers.items():
                self.send_header(key, value)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if not head_only and response.body:
                self.wfile.write(response.body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_GET(self):  # noqa: N802
        self._dispatch("GET")

    def do_HEAD(self):  # noqa: N802
        self._dispatch("HEAD")

    def do_POST(self):  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self):  # noqa: N802
        self._dispatch("PUT")

    def do_DELETE(self):  # noqa: N802
        self._dispatch("DELETE")

    def do_OPTIONS(self):  # noqa: N802
        self._dispatch("OPTIONS")


def route(method: str, pattern: str):
    def register(function):
        Handler.routes.append((method, re.compile(pattern), function))
        return function
    return register


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def make_server(api, host: str, port: int, access: Access) -> Server:
    from . import api as routes  # noqa: F401 - registers the routes

    handler = type("PpConvHandler", (Handler,), {"api": api, "access": access})
    return Server((host, port), handler)


def static_file(name: str) -> Response:
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.[a-z]+", name):
        raise HttpError(404, "not found")
    path = STATIC / name
    if not path.is_file() or path.suffix not in STATIC_TYPES:
        raise HttpError(404, "not found")
    return Response(path.read_bytes(), STATIC_TYPES[path.suffix], headers={"Cache-Control": "no-cache"})


def wait_seconds(request: Request) -> float:
    try:
        return max(0.0, min(MAX_WAIT, float(request.query.get("wait") or 0)))
    except ValueError:
        raise HttpError(400, "wait must be a number of seconds")


def integer(request: Request, name: str, default: int) -> int:
    try:
        return int(request.query.get(name) or default)
    except ValueError:
        raise HttpError(400, "%s must be a whole number" % name)

