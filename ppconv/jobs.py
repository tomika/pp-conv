"""Conversion jobs: queues, workers, progress, cancellation and retention.

Chord jobs share the one loaded vision model, so they run one after the other on the "llm"
queue. Score jobs (Audiveris) need no model and run on their own queue, in parallel with the
chord jobs (as many at a time as the ``omrWorkers`` setting allows).

A job of the ``auto`` operation first waits on the "detect" queue: its runner looks at the
picture and answers with a Route (sheet music or a song sheet); the job then moves on to the
queue of that route, with the switches that apply to it. A runner may also decide the kind of
its result (a Result): an automatic chord job gives one .chp, or a ZIP when the page holds
several songs.
"""
from __future__ import annotations

import collections
import logging
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from . import eta
from .util import Cancelled, Changes, Throttle

log = logging.getLogger("pp-conv")
LOG_LINES = 400
# Failures a conversion is expected to have (bad picture, missing model, engine error); others
# are logged with their traceback.
EXPECTED = (OSError, ValueError, RuntimeError)


@dataclass(frozen=True)
class Operation:
    id: str
    output: str  # "" when the content decides
    media_type: str
    queue: str
    inputs: Sequence[str]
    engine: str


@dataclass(frozen=True)
class Route:
    """The detect runner's answer: where an automatic job continues."""
    route: str  # a key of JobManager.routes
    detected: Dict


@dataclass(frozen=True)
class Result:
    """A runner's result when the operation does not fix its kind."""
    data: bytes
    suffix: str
    media_type: str


class JobError(Exception):
    """A request for a job that cannot be accepted (HTTP 4xx)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class Job:
    def __init__(self, operation: Operation, name: str, input_format: str, options: Dict, source: str,
                 client: str, root: Path, request_options: Dict):
        self.id = uuid.uuid4().hex[:12]
        self.folder = root / self.id
        self.operation = operation  # what the client asked for
        self.route: Optional[str] = None if operation.queue == "detect" else operation.id
        self.detected: Optional[Dict] = None
        self.result_suffix = operation.output
        self.media_type = operation.media_type
        self.name = name
        self.input_format = input_format
        self.options = options  # effective values
        self.request_options = request_options  # what the client asked for
        self.source = source
        self.client = client
        self.remove_when_done = False
        self.state = "queued"  # queued | running | done | failed | cancelled
        self.percent = 0
        self.stage = "queued"
        self.stage_detail = ""
        self.error = ""
        self.created = time.time()
        self.started: Optional[float] = None
        self.first_started: Optional[float] = None  # an automatic job starts again on its route
        self.finished: Optional[float] = None
        self.result_size = 0
        self.revision = 1
        self.log: Deque[List] = collections.deque(maxlen=LOG_LINES)
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        # For the remaining time (eta.py): progress since the job started running on its queue,
        # and what its runner told about it.
        self.timeline: eta.Timeline = []
        self.eta_keys: Tuple[str, ...] = ()
        self.eta_units: Optional[float] = None
        self.eta_setup: Tuple[str, ...] = ()
        self.stage_left: Optional[Tuple[str, float, float]] = None  # (stage, seconds, when told)

    @property
    def input_path(self) -> Path:
        return self.folder / ("input" + self.input_format)

    @property
    def result_path(self) -> Path:
        return self.folder / ("result" + self.result_suffix)

    @property
    def work_dir(self) -> Path:
        return self.folder / "work"

    @property
    def result_name(self) -> str:
        return Path(self.name).stem + self.result_suffix

    @property
    def finished_state(self) -> bool:
        return self.state in ("done", "failed", "cancelled")

    def files(self) -> List[Dict]:
        if not self.work_dir.is_dir():
            return []
        return [{"path": p.relative_to(self.work_dir).as_posix(), "size": p.stat().st_size}
                for p in sorted(self.work_dir.rglob("*")) if p.is_file()]

    def public(self, detail: bool = False) -> Dict:
        log = self.log.copy()  # one C call: a worker may append meanwhile
        data = {"id": self.id, "operation": self.operation.id, "name": self.name, "state": self.state,
                "percent": self.percent, "stage": self.stage, "error": self.error, "source": self.source,
                "client": self.client, "created": self.created, "started": self.started,
                "finished": self.finished, "revision": self.revision, "resultName": self.result_name,
                "resultSize": self.result_size, "mediaType": self.media_type,
                "route": self.route, "detected": self.detected,
                "lastLog": log[-1][1] if log else "",
                "requestOptions": self.request_options}
        if detail:
            data["log"] = [{"time": t, "message": m} for t, m in log]
            data["options"] = self.options
            data["files"] = self.files()
        if self.state == "running" and self.stage_detail:
            data["stageDetail"] = self.stage_detail
        return data


class JobStatus:
    """What a runner reports through (report, log, inference), as the engines expect it.

    Every call raises Cancelled once the job is cancelled, which stops the conversion at the
    next progress point (a streaming model answer, an Audiveris log line, a download chunk).
    """

    enabled = True

    def __init__(self, job: Job, changed: Callable[[Job], None]):
        self.job = job
        self.changed = changed
        self._throttle = Throttle(0.25)

    def cancelled(self) -> bool:
        return self.job.cancel_event.is_set()

    def check(self) -> None:
        if self.job.cancel_event.is_set():
            raise Cancelled()

    def report(self, percent: int, stage: str, *, detail: str = "") -> None:
        self.check()
        percent = max(self.job.percent, min(99, int(percent)))
        if (percent, stage, detail) != (self.job.percent, self.job.stage, self.job.stage_detail):
            stage_changed = stage != self.job.stage
            if (stage_changed or percent != self.job.percent) and len(self.job.timeline) < eta.MAX_TIMELINE:
                self.job.timeline.append((time.time(), percent, stage))
            self.job.percent, self.job.stage, self.job.stage_detail = percent, stage, detail
            if self._throttle() or stage_changed:
                self.changed(self.job)

    def expect(self, keys: Sequence[str], units: Optional[float] = None, setup: Iterable[str] = ()) -> None:
        """What kind of job this is, for its remaining time: ``keys`` from the most to the least
        specific (route, device, model ...), ``units`` of work (pages, minutes of audio) and the
        setup stages still ahead (eta.SETUP_STAGES: a model to download or load)."""
        self.job.eta_keys = tuple(keys)
        if units:
            self.job.eta_units = float(units)
        self.job.eta_setup = tuple(setup)

    def remaining_in_stage(self, seconds: Optional[float]) -> None:
        """How long the current stage still takes, when the runner can tell (a download)."""
        self.job.stage_left = None if seconds is None else (self.job.stage, float(seconds), time.time())

    def log(self, message: str) -> None:
        self.check()
        for line in str(message).splitlines() or [""]:
            self.job.log.append([time.time(), line])
        self.changed(self.job)

    def inference(self, stage: str, completed: int, total: int) -> None:
        if total > 0:
            low, high = (20, 35) if stage == "prompt" else (35, 80)
            self.report(low + (high - low) * min(completed, total) // total, stage)
        else:
            self.check()


Runner = Callable[[Job, JobStatus], Union[bytes, Result, Route]]


class JobManager:
    def __init__(self, root: Path, changes: Changes, operations: Mapping[str, Operation],
                 runners: Mapping[str, Runner], setting: Callable[[str], int],
                 routes: Optional[Mapping[str, str]] = None,
                 options_for: Optional[Callable[[Dict, str], Dict]] = None,
                 history: Optional[eta.EtaHistory] = None):
        """``runners``: queue name -> runner. ``routes``: route -> queue (default: every operation
        that is not detected is its own route). ``options_for(request options, route)``: the
        effective switches of a job that was routed after detection."""
        self.root = root
        self.changes = changes
        self.operations = operations
        self.runners = runners
        self.setting = setting
        self.routes = dict(routes) if routes is not None else {
            op.id: op.queue for op in operations.values() if op.queue != "detect"}
        self.options_for = options_for or (lambda request, route: dict(request))
        self.history = history or eta.EtaHistory()
        self._lock = threading.Condition()
        self._jobs: "collections.OrderedDict[str, Job]" = collections.OrderedDict()
        self._queues: Dict[str, Deque[str]] = {name: collections.deque() for name in runners}
        self._workers: Dict[str, List[threading.Thread]] = {name: [] for name in runners}
        self._closing = False
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        for name in runners:
            self._ensure_workers(name)
        threading.Thread(target=self._clean_loop, name="job-cleanup", daemon=True).start()

    # ---------------------------------------------------------------------------- workers

    def _target(self, queue: str) -> int:
        return max(1, int(self.setting("omrWorkers"))) if queue == "omr" else 1

    def _ensure_workers(self, queue: str) -> None:
        with self._lock:
            alive = [t for t in self._workers[queue] if t.is_alive()]
            while len(alive) < self._target(queue):
                thread = threading.Thread(target=self._work, args=(queue,), daemon=True,
                                          name="%s-worker-%d" % (queue, len(alive) + 1))
                alive.append(thread)
                thread.start()
            self._workers[queue] = alive

    def _work(self, queue: str) -> None:
        me = threading.current_thread()
        while True:
            with self._lock:
                while not self._closing and not self._queues[queue]:
                    self._lock.wait()
                if self._closing:
                    return
                if len([t for t in self._workers[queue] if t.is_alive()]) > self._target(queue):
                    self._workers[queue].remove(me)  # fewer workers wanted now
                    return
                job = self._jobs.get(self._queues[queue].popleft())
                if job is None or job.state != "queued":
                    continue
                job.state, job.started, job.stage = "running", time.time(), "starting"
                job.first_started = job.first_started or job.started
                job.timeline = [(job.started, job.percent, job.stage)]
                job.eta_keys, job.eta_units, job.eta_setup, job.stage_left = (), None, (), None
            self._changed(job)
            self._execute(job)

    def queue_of(self, job: Job) -> str:
        return self.routes[job.route] if job.route else job.operation.queue

    def _execute(self, job: Job) -> None:
        status = JobStatus(job, self._changed)
        try:
            job.work_dir.mkdir(parents=True, exist_ok=True)
            result = self.runners[self.queue_of(job)](job, status)
            if isinstance(result, Route):
                self._reroute(job, result)
                return
            if not isinstance(result, Result):
                result = Result(result, job.result_suffix, job.media_type)
            job.result_suffix, job.media_type = result.suffix, result.media_type
            job.result_path.write_bytes(result.data)
            job.result_size = len(result.data)
            job.state, job.percent, job.stage = "done", 100, "done"
            job.finished = time.time()
            try:
                self.history.learn(job)
            except Exception:  # noqa: BLE001 - an estimate must never fail a job
                log.exception("learning the duration of job %s", job.id)
            if not job.options.get("keep"):
                shutil.rmtree(job.work_dir, ignore_errors=True)
        except Cancelled:
            job.state, job.stage = "cancelled", "cancelled"
        except Exception as exc:  # noqa: BLE001 - every failure belongs to the job, not the worker
            job.state, job.error = "failed", str(exc) or exc.__class__.__name__
            if not isinstance(exc, EXPECTED):
                log.exception("job %s", job.id)
        self._finish(job)

    def _reroute(self, job: Job, route: Route) -> None:
        """An automatic job continues on the queue its detection chose."""
        if route.route not in self.routes:
            raise ValueError("unknown route %r" % route.route)
        job.route, job.detected = route.route, route.detected
        target = self.operations.get(route.route)
        if target is not None:  # the kind of result an operation fixes; otherwise the runner decides
            job.result_suffix, job.media_type = target.output, target.media_type
        job.options = self.options_for(job.request_options, route.route)
        with self._lock:
            if job.cancel_event.is_set():
                job.state, job.stage = "cancelled", "cancelled"
            else:
                job.state, job.stage = "queued", "queued"
                self._queues[self.queue_of(job)].append(job.id)
                self._lock.notify_all()
        if job.state == "cancelled":
            self._finish(job)
            return
        self._ensure_workers(self.queue_of(job))
        self._changed(job)

    def _finish(self, job: Job) -> None:
        job.finished = job.finished or time.time()
        if job.error:
            job.log.append([job.finished, "error: " + job.error])
        log.info("job %s %s (%s%s, %s) in %.1f s%s", job.id, job.state, job.operation.id,
                 " -> " + job.route if job.route and job.route != job.operation.id else "", job.name,
                 job.finished - (job.started or job.finished), (": " + job.error.splitlines()[0]) if job.error else "")
        job.done_event.set()
        self._changed(job)
        if job.remove_when_done:
            self.remove(job.id)

    def _changed(self, job: Job) -> None:
        job.revision += 1
        self.changes.bump()

    # ---------------------------------------------------------------------------- requests

    def submit(self, operation_id: str, data: bytes, input_format: str, name: str, options: Dict,
               request_options: Dict, source: str = "api", client: str = "") -> Job:
        operation = self.operations.get(operation_id)
        if operation is None:
            raise JobError("unknown operation %r (choose from %s)" % (operation_id, ", ".join(self.operations)))
        if input_format not in operation.inputs:
            if operation.queue not in ("audio", "detect"):
                raise JobError("%s cannot read this format (%s). Accepted: %s"
                               % (operation_id, input_format or "unknown", " ".join(operation.inputs)), 415)
            # Keep the original display name and store an unrecognised upload under a safe path.
            input_format = ".bin"
        if not data:
            raise JobError("no file received")
        if (self.routes.get(operation_id) or operation.queue) not in self.runners:
            raise JobError("%s is not available in this service" % operation_id, 503)
        with self._lock:
            if self._closing:
                raise JobError("the service is shutting down", 503)
            waiting = sum(1 for j in self._jobs.values() if not j.finished_state)
            if waiting >= int(self.setting("maxQueuedJobs")):
                raise JobError("too many jobs are waiting (%d)" % waiting, 429)
        default_name = "audio" if operation.queue == "audio" else "picture"
        job = Job(operation, name or (default_name + input_format), input_format, options, source, client,
                  self.root, request_options)
        job.folder.mkdir(parents=True)
        job.input_path.write_bytes(data)
        job.log.append([job.created, "received %s (%d bytes) from %s" % (job.name, len(data), client or source)])
        with self._lock:
            self._jobs[job.id] = job
            self._queues[self.queue_of(job)].append(job.id)
            self._lock.notify_all()
        self._ensure_workers(self.queue_of(job))
        self._changed(job)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> List[Job]:
        with self._lock:
            return list(reversed(self._jobs.values()))

    def position(self, job: Job) -> Optional[int]:
        """1-based place in its queue while it waits."""
        with self._lock:
            queue = self._queues[self.queue_of(job)]
            return list(queue).index(job.id) + 1 if job.id in queue else None

    def estimates(self) -> Dict[str, Dict]:
        """The remaining time of every running and waiting job that can be estimated, as the
        API gives it (job id -> {seconds, basis[, startsIn]})."""
        with self._lock:
            running = [j for j in self._jobs.values() if j.state == "running"]
            queues = {name: (self._target(name), [self._jobs[i] for i in ids if i in self._jobs
                                                   and self._jobs[i].state == "queued"])
                      for name, ids in self._queues.items()}
        try:
            found = eta.estimates(self.history, running, queues, self.queue_of)
        except Exception:  # noqa: BLE001 - an estimate must never break a status answer
            log.exception("estimating the remaining time")
            return {}
        return {job_id: eta.public(estimate) for job_id, estimate in found.items()}

    def cancel(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.finished_state:
                return job
            job.cancel_event.set()
            if job.state == "queued":
                job.state, job.stage, job.finished = "cancelled", "cancelled", time.time()
                job.done_event.set()
        self._changed(job)
        return job

    def remove(self, job_id: str) -> bool:
        job = self.cancel(job_id)
        if job is None:
            return False
        with self._lock:
            if job.state == "running":
                job.remove_when_done = True  # the worker removes it when it has stopped
                return True
            self._jobs.pop(job_id, None)
        shutil.rmtree(job.folder, ignore_errors=True)
        self.changes.bump()
        return True

    def ensure_workers(self) -> None:
        for name in self._queues:
            self._ensure_workers(name)

    # ---------------------------------------------------------------------------- retention

    def clean(self) -> None:
        now = time.time()
        keep_for = int(self.setting("jobRetentionMinutes")) * 60
        keep_count = int(self.setting("maxFinishedJobs"))
        with self._lock:
            finished = [j for j in self._jobs.values() if j.finished_state and j.finished]
            expired = [j for j in finished if now - j.finished > keep_for]
            surplus = [j for j in finished if j not in expired][:max(0, len(finished) - len(expired) - keep_count)]
            for job in expired + surplus:
                self._jobs.pop(job.id, None)
        for job in expired + surplus:
            shutil.rmtree(job.folder, ignore_errors=True)
        if expired or surplus:
            self.changes.bump()

    def _clean_loop(self) -> None:
        while not self._closing:
            time.sleep(30)
            try:
                self.clean()
            except Exception:  # noqa: BLE001
                log.exception("job cleanup")

    def close(self, timeout: float = 30.0) -> None:
        """Cancel what is left and wait (up to ``timeout``) until the running jobs have stopped."""
        with self._lock:
            self._closing = True
            jobs = [j for j in self._jobs.values() if not j.finished_state]
            self._lock.notify_all()
        for job in jobs:
            self.cancel(job.id)
        deadline = time.time() + timeout
        for job in jobs:
            job.done_event.wait(max(0.0, deadline - time.time()))
