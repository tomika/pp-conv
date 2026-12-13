"""Keeps one llama-server running between jobs.

Starting llama-server and loading a vision model takes from a few seconds to minutes, so the
server stays up while jobs keep asking for the
same configuration (model files, devices, context, threads, extra arguments). A job with a
different configuration replaces it, and an idle server is stopped after the configured time.
"""
from __future__ import annotations

import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from pic2chp_core import llm

from .util import Cancelled, Changes, tail

log = logging.getLogger("pp-conv")


@dataclass(frozen=True)
class ServerSpec:
    model: str  # a .gguf path, or "org/repo:quant" for an unpinned Hugging Face model
    mmproj: Optional[str]
    devices: Tuple[str, ...]  # llama.cpp device names; empty: the CPU
    ctx: int
    threads: Optional[int]
    extra_args: Tuple[str, ...]
    label: str = field(default="", compare=False)  # e.g. qwen35-9b:Q8_0
    device_label: str = field(default="", compare=False)
    offline: bool = field(default=False, compare=False)

    def files(self) -> List[Path]:
        """The local model files (an unpinned Hugging Face model is a repository name instead)."""
        return [Path(p) for p in (self.model, self.mmproj) if p and p.lower().endswith(".gguf")]

    def public(self) -> Dict:
        return {"model": self.label or self.model, "file": self.model, "mmproj": self.mmproj,
                "devices": list(self.devices), "deviceLabel": self.device_label or "CPU",
                "ctx": self.ctx, "threads": self.threads, "extraArgs": list(self.extra_args)}


def probe_health(port: int) -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def start_server(spec: ServerSpec, log_path: Path, cache_dir: str):
    return llm.Server(model=spec.model, devices=list(spec.devices), ctx=spec.ctx, threads=spec.threads,
                      extra_args=list(spec.extra_args), log_path=log_path, cache_dir=cache_dir,
                      offline=spec.offline, mmproj=spec.mmproj)


class LlmHost:
    def __init__(self, models_dir: Path, log_dir: Path, changes: Changes,
                 idle_minutes: Callable[[], int] = lambda: 30,
                 factory: Callable = start_server, probe: Callable[[int], bool] = probe_health,
                 poll_interval: float = 0.5, watch_interval: float = 5.0) -> None:
        self.models_dir = models_dir
        self.log_dir = log_dir
        self.log_path = log_dir / "llama-server.log"
        self.changes = changes
        self.idle_minutes = idle_minutes
        self.factory = factory
        self.probe = probe
        self.poll_interval = poll_interval
        self.watch_interval = watch_interval
        self._lock = threading.Lock()  # guards the fields below; never held while waiting
        self._transition = threading.Lock()  # one start or stop at a time
        self._server = None
        self._spec: Optional[ServerSpec] = None
        self._generation = 0
        self.state = "stopped"  # stopped | loading | ready | failed
        self.error = ""
        self.started_at: Optional[float] = None
        self.ready_at: Optional[float] = None
        self.last_used: Optional[float] = None
        self.holders = 0  # jobs using the server right now
        self.loads = 0
        self._stop = threading.Event()
        self._watcher = threading.Thread(target=self._watch_idle, name="llm-idle", daemon=True)
        self._watcher.start()

    # ---------------------------------------------------------------------------- state

    def status(self) -> Dict:
        with self._lock:
            idle = self.idle_minutes()
            unload_at = None
            if self.state == "ready" and not self.holders and idle > 0 and self.last_used:
                unload_at = self.last_used + idle * 60
            return {"state": self.state, "error": self.error, "spec": self._spec.public() if self._spec else None,
                    "pid": getattr(getattr(self._server, "proc", None), "pid", None),
                    "startedAt": self.started_at, "readyAt": self.ready_at,
                    "loadSeconds": round(self.ready_at - self.started_at, 1)
                    if self.ready_at and self.started_at else None,
                    "lastUsed": self.last_used, "busy": self.holders > 0, "unloadAt": unload_at,
                    "idleMinutes": idle, "loads": self.loads}

    def ready_with(self, spec: ServerSpec) -> bool:
        """True when ``spec`` is loaded and answering: acquiring it takes no time."""
        with self._lock:
            return self.state == "ready" and self._spec == spec

    def uses(self, paths: Sequence[Path]) -> bool:
        with self._lock:
            if not self._spec or self.state == "stopped":
                return False
            loaded = {p.resolve() for p in self._spec.files()}
        return any(Path(p).resolve() in loaded for p in paths)

    def log_tail(self, lines: int = 200) -> str:
        return tail(self.log_path, lines)

    # ---------------------------------------------------------------------------- start / stop

    def _detach(self):
        """Forget the current server (caller holds _lock); returns it for stopping."""
        server, self._server = self._server, None
        self._generation += 1
        if self.state != "failed":
            self.state = "stopped"
        self.ready_at = None
        return server

    def _stop_server(self, server) -> None:
        if server is None:
            return
        try:
            server.stop()
        except Exception:  # noqa: BLE001 - stopping must not fail the caller
            log.exception("stopping llama-server")

    def _ensure_started(self, spec: ServerSpec) -> Tuple[object, int]:
        """Return the matching server or start it while the caller holds _transition."""
        with self._lock:
            alive = self._server is not None and self._server.proc.poll() is None
            if alive and self._spec == spec:
                return self._server, self._generation
            old = self._detach()
        self._stop_server(old)
        if self.log_path.exists():
            try:
                self.log_path.replace(self.log_path.with_name("llama-server.previous.log"))
            except OSError:
                pass
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log.info("starting llama-server: %s on %s", spec.label or spec.model, spec.device_label or "CPU")
        with self._lock:
            self._spec, self.state, self.error = spec, "loading", ""
            self.started_at, self.ready_at, self.last_used = time.time(), None, time.time()
            self.loads += 1
        self.changes.bump()
        try:
            server = self.factory(spec, self.log_path, str(self.models_dir))
        except llm.ServerError as exc:
            with self._lock:
                self.state, self.error = "failed", str(exc)
            self.changes.bump()
            raise
        with self._lock:
            self._server = server
            return server, self._generation

    def _wait_ready(self, server, generation: int, cancelled: Optional[Callable[[], bool]],
                    on_wait: Optional[Callable[[float], None]]) -> None:
        started = time.time()
        while True:
            with self._lock:
                if self._generation != generation:
                    raise llm.ServerError("the model was unloaded while it was loading")
                if self.state == "ready":
                    return
            code = server.proc.poll()
            if code is not None:
                message = "llama-server exited with code %s:\n%s" % (code, self.log_tail(25))
                with self._lock:
                    if self._generation == generation:
                        self._server = None
                        self._generation += 1
                        self.state, self.error = "failed", message
                self.changes.bump()
                raise llm.ServerError(message)
            if self.probe(server.port):
                with self._lock:
                    if self._generation == generation and self.state == "loading":
                        self.state, self.ready_at = "ready", time.time()
                        log.info("model ready in %.1f s", self.ready_at - (self.started_at or started))
                self.changes.bump()
                continue
            if cancelled and cancelled():
                raise Cancelled()
            if on_wait:
                on_wait(time.time() - started)
            time.sleep(self.poll_interval)

    def acquire(self, spec: ServerSpec, cancelled: Optional[Callable[[], bool]] = None,
                on_wait: Optional[Callable[[float], None]] = None, hold: bool = True):
        """The running server for ``spec``, started and loaded first when needed.

        With ``hold`` the caller uses it (a job) and must call ``release()``; the idle timer and
        the unload button leave a held server alone. A cancelled caller stops waiting, but the
        model goes on loading for the next job.
        """
        started = time.monotonic()
        while True:
            if cancelled and cancelled():
                raise Cancelled()
            with self._transition:
                with self._lock:
                    busy = self.holders and self._spec != spec
                if not busy:
                    server, generation = self._ensure_started(spec)
                    if hold:
                        with self._lock:
                            self.holders += 1
                    break
            if on_wait:
                on_wait(time.monotonic() - started)
            time.sleep(self.poll_interval)
        try:
            self._wait_ready(server, generation, cancelled, on_wait)
        except BaseException:
            if hold:
                self.release()
            raise
        with self._lock:
            self.last_used = time.time()
        return server

    def release(self) -> None:
        with self._lock:
            self.holders = max(0, self.holders - 1)
            self.last_used = time.time()
        self.changes.bump()

    def unload(self, force: bool = False) -> bool:
        """Stop the server; False when a job is using it (unless ``force``)."""
        with self._transition:
            with self._lock:
                if self.holders and not force:
                    return False
                old = self._detach()
                self.state, self.error = "stopped", ""
                self._spec = None
            self._stop_server(old)
        self.changes.bump()
        return True

    def free(self, paths: List[Path]) -> Optional[str]:
        """For model deletion: unload the server when it uses one of ``paths``."""
        if not self.uses(paths):
            return None
        if not self.unload():
            return "the model is in use by a running job"
        return None

    def _watch_idle(self) -> None:
        while not self._stop.wait(self.watch_interval):
            try:
                with self._transition:
                    with self._lock:
                        if self.state != "ready" or self._server is None:
                            continue
                        idle = self.idle_minutes()
                        due = (not self.holders and idle > 0 and self.last_used
                               and time.time() - self.last_used > idle * 60)
                        exited = self._server.proc.poll() is not None
                        if not exited and not due:
                            continue
                        old = self._detach()
                        if exited:
                            self.state, self.error = "failed", "llama-server stopped unexpectedly:\n" + self.log_tail(25)
                        else:
                            self._spec = None
                            log.info("unloading the idle model")
                    self._stop_server(old)
                self.changes.bump()
            except Exception:  # noqa: BLE001
                log.exception("idle watcher")

    def close(self) -> None:
        self._stop.set()
        self.unload(force=True)
