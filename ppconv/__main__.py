"""python -m ppconv serve [--host H] [--port P] [--data DIR]"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path
from typing import List, Optional, Sequence

from . import VERSION


def _list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pp-conv", description="pic2chp and pic2mxl as a REST service.")
    parser.add_argument("--version", action="version", version="pp-conv " + VERSION)
    sub = parser.add_subparsers(dest="command")
    serve = sub.add_parser("serve", help="run the service")
    serve.add_argument("--host", default=os.environ.get("PPCONV_HOST", "127.0.0.1"),
                       help="listen address (the image uses 0.0.0.0; default: %(default)s)")
    serve.add_argument("--port", type=int, default=int(os.environ.get("PPCONV_PORT", "8787")))
    serve.add_argument("--data", default=os.environ.get("PPCONV_DATA", "data"),
                       help="settings, logs and models/ (default: PPCONV_DATA or ./data)")
    serve.add_argument("--work", default=os.environ.get("PPCONV_WORK"),
                       help="folder for the jobs' pictures and results (emptied at start; default: a temp folder)")
    serve.add_argument("--import-dir", action="append", default=_list(os.environ.get("PPCONV_IMPORT", "")),
                       help="local model folder to copy pinned files from (repeatable; PPCONV_IMPORT, comma separated)")
    serve.add_argument("--no-preload", action="store_true", help="do not load the default model at start")
    serve.add_argument("-v", "--verbose", action="store_true")
    return parser


def serve(args: argparse.Namespace) -> int:
    from .app import Service
    from .web import Access, make_server

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    log = logging.getLogger("pp-conv")
    imports = [Path(d) for d in args.import_dir]
    if not args.import_dir and Path("/import").is_dir():
        imports = [Path("/import")]
    access = Access(token=os.environ.get("PPCONV_TOKEN", ""),
                    cors_origins=tuple(_list(os.environ.get("PPCONV_CORS_ORIGINS", ""))),
                    hosts=tuple(_list(os.environ.get("PPCONV_ALLOWED_HOSTS", ""))))
    service = Service(Path(args.data), Path(args.work) if args.work else None, imports)
    server = make_server(service, args.host, args.port, access)

    def stop(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("pp-conv %s on http://%s:%d/ (data: %s%s%s)", VERSION, args.host, args.port, service.data_dir,
             ", import: " + ", ".join(map(str, imports)) if imports else "",
             ", token required" if access.token else "")
    service.start(preload=not args.no_preload)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        log.info("stopping")
        server.server_close()
        service.close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "serve":
        build_parser().print_help()
        return 2
    return serve(args)


if __name__ == "__main__":
    sys.exit(main())
