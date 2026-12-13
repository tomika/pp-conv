"""The REST endpoints (registered on web.Handler when imported)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from . import VERSION
from .app import Service
from .detect import sniff
from .jobs import Job
from .models import VOCALS_GROUP, VOCALS_PRESET, WHISPER_GROUP, ModelError
from .options import whisper_models
from .web import (FORMAT_TYPES, HttpError, Request, Response, attachment, integer, json_response, parse_multipart,
                  picture_format, route, static_file, wait_seconds)

MB = 2 ** 20


# ------------------------------------------------------------------------------ page


@route("GET", r"/")
def page(_service: Service, _request: Request) -> Response:
    return static_file("index.html")


@route("GET", r"/static/(?P<name>[^/]+)")
def static(_service: Service, _request: Request, name: str) -> Response:
    return static_file(name)


@route("GET", r"/api/health")
def health(service: Service, _request: Request) -> Response:
    return json_response({"status": "ok", "name": "pp-conv", "version": VERSION, "llm": service.llm.status()["state"]})


@route("GET", r"/api/capabilities")
def capabilities(service: Service, _request: Request) -> Response:
    return json_response(service.capabilities())


@route("GET", r"/api/status")
def status(service: Service, request: Request) -> Response:
    since = integer(request, "since", 0)
    wait = wait_seconds(request)
    if since and wait:
        service.changes.wait(since, wait)
    return json_response(service.status())


# ------------------------------------------------------------------------------ jobs


def _upload(service: Service, request: Request) -> Tuple[str, bytes, str, str, Dict, str]:
    """(operation, file data, format, name, options, source) of an upload request."""
    limit = int(service.settings.service("maxUploadMB")) * MB
    content_type = request.headers.get("Content-Type") or ""
    fields: Dict[str, str] = {}
    if content_type.lower().startswith("multipart/form-data"):
        parts = parse_multipart(request.body(limit + MB), content_type)
        if "file" not in parts:
            raise HttpError(400, "the multipart body has no 'file' field")
        filename, media_type, data = parts.pop("file")
        for key, (_name, _type, value) in parts.items():
            fields[key] = value.decode("utf-8", "replace")
    else:
        data = request.body(limit)
        filename, media_type = None, content_type.split(";")[0].strip().lower()
    for key in ("operation", "format", "name", "options", "source"):
        if key in request.query and key not in fields:
            fields[key] = request.query[key]
    if len(data) > limit:
        raise HttpError(413, "the file is larger than %d MB" % (limit // MB))
    operation = fields.get("operation") or "auto"
    name = fields.get("name") or filename or ""
    input_format = picture_format(fields.get("format"), name or filename, media_type, data)
    if operation == "auto":
        input_format = sniff(data) or input_format
    raw = fields.get("options") or ""
    try:
        options = json.loads(raw) if raw.strip() else {}
    except ValueError:
        raise HttpError(400, "options must be a JSON object")
    source = (fields.get("source") or request.headers.get("X-PP-Client") or "api")[:40]
    return operation, data, input_format, Path(name).name[:200] if name else "", options, source


def _client(request: Request) -> str:
    agent = (request.headers.get("User-Agent") or "").split(" ")[0][:60]
    return ("%s %s" % (request.handler.client_address[0], agent)).strip()


def _job(service: Service, job_id: str) -> Job:
    job = service.jobs.get(job_id)
    if job is None:
        raise HttpError(404, "no such job: %s (finished jobs are removed after a while)" % job_id)
    return job


def _job_public(service: Service, job: Job, detail: bool = True, estimates: Optional[Dict] = None) -> Dict:
    data = job.public(detail)
    data["position"] = service.jobs.position(job)
    if estimates is None:
        estimates = service.jobs.estimates() if not job.finished_state else {}
    data["eta"] = estimates.get(job.id)
    data["links"] = {"self": "/api/jobs/%s" % job.id, "result": "/api/jobs/%s/result" % job.id,
                     "input": "/api/jobs/%s/input" % job.id}
    return data


@route("GET", r"/api/jobs")
def jobs(service: Service, request: Request) -> Response:
    wanted = request.query.get("state")
    estimates = service.jobs.estimates()
    found = [_job_public(service, j, False, estimates) for j in service.jobs.list() if not wanted or j.state == wanted]
    return json_response({"jobs": found[:integer(request, "limit", 1000)], "revision": service.changes.revision})


@route("POST", r"/api/jobs")
def submit(service: Service, request: Request) -> Response:
    operation, data, input_format, name, options, source = _upload(service, request)
    job = service.submit(operation, data, input_format, name, options, source, _client(request))
    return json_response(_job_public(service, job), 202, {"Location": "/api/jobs/%s" % job.id})


@route("POST", r"/api/convert")
def convert(service: Service, request: Request) -> Response:
    """Submit and wait: the result itself, or the job when it failed or takes longer than ``timeout``."""
    operation, data, input_format, name, options, source = _upload(service, request)
    try:
        timeout = float(request.query.get("timeout") or 3600)
    except ValueError:
        raise HttpError(400, "timeout must be a number of seconds")
    job = service.submit(operation, data, input_format, name, options, source, _client(request))
    headers = {"X-PP-Job": job.id, "Location": "/api/jobs/%s" % job.id}
    if not job.done_event.wait(max(0.0, timeout)):
        return json_response(_job_public(service, job), 202, headers)
    return _result(service, job, request, headers)


def _result(service: Service, job: Job, request: Request, headers: Dict[str, str]) -> Response:
    if job.state == "done":
        headers["Content-Disposition"] = attachment(job.result_name, request.query.get("inline") == "1")
        return Response(job.result_path.read_bytes(), job.media_type, 200, headers)
    status = {"failed": 422, "cancelled": 409}.get(job.state, 409)
    return json_response(dict(_job_public(service, job), error=job.error or "the job is %s" % job.state),
                         status, headers)


@route("GET", r"/api/jobs/(?P<job_id>[0-9a-f]+)")
def job_detail(service: Service, request: Request, job_id: str) -> Response:
    job = _job(service, job_id)
    since = integer(request, "since", 0)
    deadline = time.time() + wait_seconds(request)
    while since and job.revision == since and time.time() < deadline:
        service.changes.wait(service.changes.revision, deadline - time.time())
    return json_response(_job_public(service, job))


@route("GET", r"/api/jobs/(?P<job_id>[0-9a-f]+)/result")
def job_result(service: Service, request: Request, job_id: str) -> Response:
    job = _job(service, job_id)
    wait = wait_seconds(request)
    if wait:
        job.done_event.wait(wait)
    return _result(service, job, request, {"X-PP-Job": job.id})


@route("GET", r"/api/jobs/(?P<job_id>[0-9a-f]+)/input")
def job_input(service: Service, _request: Request, job_id: str) -> Response:
    job = _job(service, job_id)
    if not job.input_path.is_file():
        raise HttpError(404, "the input file is gone")
    return Response(job.input_path.read_bytes(), FORMAT_TYPES.get(job.input_format, "application/octet-stream"),
                    headers={"Content-Disposition": attachment(job.name, inline=True), "Cache-Control": "max-age=3600"})


@route("GET", r"/api/jobs/(?P<job_id>[0-9a-f]+)/files/(?P<relpath>.+)")
def job_file(service: Service, request: Request, job_id: str, relpath: str) -> Response:
    job = _job(service, job_id)
    base = job.work_dir.resolve()
    path = (job.work_dir / relpath).resolve()
    if base not in path.parents or not path.is_file():
        raise HttpError(404, "no such file")
    text = path.suffix.lower() in (".txt", ".log", ".json", ".chp", ".xml", ".musicxml")
    media = "text/plain; charset=utf-8" if text else FORMAT_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return Response(path.read_bytes(), media,
                    headers={"Content-Disposition": attachment(path.name, inline=text or request.query.get("inline") == "1")})


@route("POST", r"/api/jobs/(?P<job_id>[0-9a-f]+)/cancel")
def job_cancel(service: Service, _request: Request, job_id: str) -> Response:
    job = service.jobs.cancel(job_id)
    if job is None:
        raise HttpError(404, "no such job: %s" % job_id)
    return json_response(_job_public(service, job))


@route("DELETE", r"/api/jobs/(?P<job_id>[0-9a-f]+)")
def job_delete(service: Service, _request: Request, job_id: str) -> Response:
    if not service.jobs.remove(job_id):
        raise HttpError(404, "no such job: %s" % job_id)
    return json_response({"removed": job_id})


@route("DELETE", r"/api/jobs")
def jobs_clear(service: Service, request: Request) -> Response:
    if request.query.get("state") != "finished":
        raise HttpError(400, "only finished jobs can be cleared at once (?state=finished)")
    removed = [job.id for job in service.jobs.list() if job.finished_state and service.jobs.remove(job.id)]
    return json_response({"removed": removed})


# ------------------------------------------------------------------------------ models


@route("GET", r"/api/models")
def models(service: Service, _request: Request) -> Response:
    return json_response(service.models_listing())


def _text(body: Dict, key: str) -> Optional[str]:
    value = body.get(key)
    if value is not None and not isinstance(value, str):
        raise HttpError(400, "%s must be text" % key)
    return value


@route("POST", r"/api/models/lookup")
def model_lookup(service: Service, request: Request) -> Response:
    body = request.json()
    repo = _text(body, "repo") if isinstance(body, dict) else None
    if not repo:
        raise HttpError(400, "give the Hugging Face repository: {\"repo\": \"org/name\"}")
    return json_response(service.lookup_model(repo))


@route("POST", r"/api/models/add")
def model_add(service: Service, request: Request) -> Response:
    body = request.json()
    if not isinstance(body, dict) or not _text(body, "repo"):
        raise HttpError(400, "give the Hugging Face repository: {\"repo\": \"org/name\"}")
    added = service.add_model(body["repo"], **{key: _text(body, key)
                                                for key in ("label", "description", "args", "mmproj")})
    return json_response(added, 201)


@route("DELETE", r"/api/models/(?P<model>[^/]+)")
def model_remove(service: Service, _request: Request, model: str) -> Response:
    if model not in service.catalogue["models"]:
        raise HttpError(404, "unknown model %r" % model)
    return json_response(service.remove_model(model))


@route("POST", r"/api/models/download")
def model_download(service: Service, request: Request) -> Response:
    body = request.json()
    model, quant = body.get("model"), body.get("quant")
    if not isinstance(model, str) or not isinstance(quant, str):
        raise HttpError(400, "give the model and the quant")
    try:
        task = service.store.start(model, quant)
    except ModelError as exc:
        raise HttpError(404, str(exc))
    return json_response(task.public(), 202)


@route("POST", r"/api/models/downloads/(?P<task_id>d[0-9]+)/cancel")
def model_download_cancel(service: Service, _request: Request, task_id: str) -> Response:
    task = service.store.task(task_id)
    if task is None:
        raise HttpError(404, "no such download")
    service.store.cancel(task_id)
    return json_response(task.public())


@route("POST", r"/api/whisper/models/(?P<model>[^/]+)")
def whisper_download(service: Service, _request: Request, model: str) -> Response:
    if model not in whisper_models(service.catalogue):
        raise HttpError(404, "unknown Whisper model %r" % model)
    return json_response(service.store.start(WHISPER_GROUP, model).public(), 202)


@route("DELETE", r"/api/whisper/models/(?P<model>[^/]+)")
def whisper_delete(service: Service, _request: Request, model: str) -> Response:
    if model not in whisper_models(service.catalogue):
        raise HttpError(404, "unknown Whisper model %r" % model)
    return json_response({"removed": service.store.delete_audio_model(WHISPER_GROUP, model)})


@route("POST", r"/api/vocal-separation/model")
def vocal_model_download(service: Service, _request: Request) -> Response:
    if not service.catalogue.get("audio_vocals"):
        raise HttpError(404, "no vocal separation model is available")
    return json_response(service.store.start(VOCALS_GROUP, VOCALS_PRESET).public(), 202)


@route("DELETE", r"/api/vocal-separation/model")
def vocal_model_delete(service: Service, _request: Request) -> Response:
    if not service.catalogue.get("audio_vocals"):
        raise HttpError(404, "no vocal separation model is available")
    return json_response({"removed": service.store.delete_audio_model(VOCALS_GROUP, VOCALS_PRESET)})


@route("DELETE", r"/api/models/(?P<model>[^/]+)/(?P<quant>[^/]+)")
def model_delete(service: Service, _request: Request, model: str, quant: str) -> Response:
    if model not in service.catalogue["models"]:
        raise HttpError(404, "unknown model %r" % model)
    return json_response({"removed": service.store.delete(model, quant)})


@route("DELETE", r"/api/models")
def model_delete_other(service: Service, request: Request) -> Response:
    path = request.query.get("path")
    if not path:
        raise HttpError(400, "path is missing")
    service.store.delete_other(path)
    return json_response({"removed": [path]})


# ------------------------------------------------------------------------------ llama-server


@route("GET", r"/api/llm")
def llm_status(service: Service, _request: Request) -> Response:
    return json_response(service.llm.status())


@route("POST", r"/api/llm/load")
def llm_load(service: Service, request: Request) -> Response:
    from . import options as opts

    body = request.json()
    raw = body.get("options") if isinstance(body, dict) else None
    values = service.effective(opts.normalize(raw or {}, service.catalogue, "chords"), "chords")
    try:
        spec, _thread = service.chords.load(values)
    except RuntimeError as exc:
        raise HttpError(409, str(exc))
    except ValueError as exc:  # e.g. a default model that the catalogue no longer has
        raise HttpError(400, str(exc))
    return json_response({"loading": spec.public()}, 202)


@route("POST", r"/api/llm/unload")
def llm_unload(service: Service, _request: Request) -> Response:
    if not service.llm.unload():
        raise HttpError(409, "a job is using the model; it is unloaded when idle")
    return json_response(service.llm.status())


@route("GET", r"/api/llm/log")
def llm_log(service: Service, request: Request) -> Response:
    lines = max(1, min(5000, integer(request, "lines", 300)))
    return Response(service.llm.log_tail(lines).encode("utf-8"), "text/plain; charset=utf-8")


@route("GET", r"/api/devices")
def devices(service: Service, _request: Request) -> Response:
    data = service.devices.public()
    data["omr"] = service.score.public()
    return json_response(data)


@route("POST", r"/api/devices/refresh")
def devices_refresh(service: Service, _request: Request) -> Response:
    service.devices.refresh()
    return devices(service, _request)


# ------------------------------------------------------------------------------ settings


@route("GET", r"/api/settings")
def settings(service: Service, _request: Request) -> Response:
    return json_response(service.settings.snapshot())


@route("PUT", r"/api/settings")
def settings_update(service: Service, request: Request) -> Response:
    body = request.json()
    if not isinstance(body, dict):
        raise HttpError(400, "send a JSON object with defaults and/or service")
    snapshot = service.settings.update(body.get("defaults"), body.get("service"), bool(body.get("replaceDefaults")))
    service.jobs.ensure_workers()
    service.changes.bump()
    return json_response(snapshot)

