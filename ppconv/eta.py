"""Estimated remaining time of conversion jobs.

A client that sees only the percentage can merely extrapolate it. The service knows more: the
stage a job is in, which stages only fetch or load a model (their length follows the caches,
not the work: a model that is already loaded takes no time, a download goes at the network's
pace), what a job still has to set up, and how long earlier jobs of the same kind took on this
machine (same route, device and model; per page or per minute of audio).

Every finished job adds to that history (``eta-history.json`` in the data folder): its work time
per unit, the share of the work time at which it reached each 5 % of progress (the percentage
does not follow the time evenly: a vision model's answer moves it slower than placing the
chords), and how long its setup stages took. A running job is estimated from the history and
from its own pace, the pace counting the more the further the job is. A waiting job adds the
time until a worker of its queue is free.
"""
from __future__ import annotations

import heapq
import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .util import write_json

log = logging.getLogger("pp-conv")

# Stages whose length depends on the caches (model files, the loaded llama-server), not on the work.
SETUP_STAGES = frozenset({
    "download-model", "load-model", "reload-model", "load-chord-ocr",
    "download-audio-model", "import-audio-model", "transfer-lyric-model", "load-lyric-model",
})
GRID = 5  # the progress profile has a point every GRID percent
POINTS = 100 // GRID + 1
ALPHA = 0.3  # weight of the newest job once a key has a few
MAX_KEYS = 300
MAX_TIMELINE = 4000  # progress points kept per job (a job with more is not learned from)
MIN_SETUP_SECONDS = 1.0  # a "load" that took less found the model loaded: not learned
MIN_PACE_SECONDS = 3.0
PACE_TRUSTED_AT = 0.6  # share of the work after which the job's own pace alone counts

Timeline = List[Tuple[float, int, str]]  # (time, percent, stage), when the job reported them


def _mix(old: Optional[float], new: float, runs: int) -> float:
    if old is None or runs <= 0:
        return new
    weight = max(ALPHA, 1.0 / (runs + 1))
    return old + (new - old) * weight


def split(timeline: Timeline) -> Tuple[float, Dict[str, List[float]], List[Tuple[float, int]]]:
    """Work seconds, setup stages {stage: [seconds, percent at its start]}, and the progress as
    (work seconds so far, percent) points. A point's percent was reported at its time."""
    work = 0.0
    setup: Dict[str, List[float]] = {}
    points = [(0.0, timeline[0][1])] if timeline else []
    for (start, percent, stage), (end, reached, _) in zip(timeline, timeline[1:]):
        seconds = max(0.0, end - start)
        if stage in SETUP_STAGES:
            entry = setup.setdefault(stage, [0.0, float(percent)])
            entry[0] += seconds
        else:
            work += seconds
        points.append((work, reached))
    return work, setup, points


def profile(points: Sequence[Tuple[float, int]], work: float) -> List[float]:
    """The share of the work time at which the job reached 0, GRID, 2*GRID ... 100 percent."""
    shares = []
    for index in range(POINTS):
        goal = index * GRID
        reached = work
        for (before, low), (after, high) in zip(points, points[1:]):
            if high >= goal:
                if low >= goal:
                    reached = before
                else:
                    reached = before + (after - before) * (goal - low) / (high - low)
                break
        else:
            if points and points[0][1] >= goal:
                reached = points[0][0]
        shares.append(min(1.0, max(0.0, reached / work)) if work > 0 else index / (POINTS - 1))
    shares[-1] = 1.0
    for index in range(1, POINTS):  # never decreasing
        shares[index] = max(shares[index], shares[index - 1])
    return shares


def share_at(shares: Optional[Sequence[float]], percent: float) -> float:
    """The share of the work done at ``percent``, from a learned profile (or the percentage)."""
    percent = min(100.0, max(0.0, percent))
    if not shares or len(shares) != POINTS:
        return percent / 100.0
    index = min(POINTS - 2, int(percent // GRID))
    fraction = (percent - index * GRID) / GRID
    return shares[index] + (shares[index + 1] - shares[index]) * fraction


class EtaHistory:
    """What earlier jobs took, per kind of job (a key such as ``chords|NVIDIA RTX 4060|qwen35-9b:Q8_0``)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._entries: Dict[str, Dict] = {}
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("keys"), dict):
                    self._entries = {str(k): v for k, v in data["keys"].items() if isinstance(v, dict)}
            except (OSError, ValueError) as exc:
                log.warning("ignoring %s: %s", path, exc)

    def entry(self, key: str) -> Optional[Dict]:
        with self._lock:
            found = self._entries.get(key)
            return dict(found) if found else None

    def first(self, keys: Iterable[str], field: str) -> Optional[Dict]:
        """The most specific entry that knows ``field``."""
        for key in keys:
            found = self.entry(key)
            if found and found.get(field) is not None:
                return found
        return None

    def setup(self, keys: Iterable[str], stage: str) -> Optional[Dict]:
        for key in keys:
            found = self.entry(key)
            if found and stage in (found.get("setup") or {}):
                return found["setup"][stage]
        return None

    # ---------------------------------------------------------------------------- learning

    def learn(self, job) -> None:
        """Add a job that has just finished successfully."""
        if job.state != "done" or not job.timeline or len(job.timeline) >= MAX_TIMELINE or not job.finished:
            return
        timeline = list(job.timeline) + [(job.finished, 100, "done")]
        work, setup, points = split(timeline)
        if work <= 0:
            return
        shares = profile(points, work)
        units = job.eta_units or 1.0
        total = max(0.0, job.finished - timeline[0][0])
        route = job.route or job.operation.id
        keys = list(dict.fromkeys(list(job.eta_keys) + [route]))
        with self._lock:
            for key in keys:
                self._update(key, total, work / units, shares, setup)
            if job.operation.id != route and job.first_started:  # e.g. auto: detection and conversion
                self._update("op:" + job.operation.id, job.finished - job.first_started, None, None, {})
            self._trim()
            entries = dict(self._entries)
        if self.path is not None:
            try:
                write_json(self.path, {"version": 1, "keys": entries})
            except OSError as exc:
                log.warning("could not save %s: %s", self.path, exc)

    def _update(self, key: str, total: float, per_unit: Optional[float], shares: Optional[List[float]],
                setup: Mapping[str, List[float]]) -> None:
        entry = self._entries.setdefault(key, {"runs": 0})
        runs = int(entry.get("runs") or 0)
        entry["total"] = round(_mix(entry.get("total"), total, runs), 2)
        if per_unit is not None:
            entry["work"] = round(_mix(entry.get("work"), per_unit, runs), 3)
        if shares is not None:
            old = entry.get("profile")
            entry["profile"] = [round(_mix(a, b, runs), 4) for a, b in zip(old, shares)] \
                if isinstance(old, list) and len(old) == POINTS else [round(b, 4) for b in shares]
        known = entry.setdefault("setup", {})
        for stage, (seconds, percent) in setup.items():
            if seconds < MIN_SETUP_SECONDS:
                continue
            previous = known.get(stage) or {}
            count = int(previous.get("runs") or 0)
            known[stage] = {"seconds": round(_mix(previous.get("seconds"), seconds, count), 2),
                            "at": round(_mix(previous.get("at"), percent, count), 1), "runs": count + 1}
        entry["runs"] = runs + 1
        entry["updated"] = round(time.time())

    def _trim(self) -> None:
        if len(self._entries) > MAX_KEYS:
            oldest = sorted(self._entries, key=lambda k: self._entries[k].get("updated") or 0)
            for key in oldest[:len(self._entries) - MAX_KEYS]:
                del self._entries[key]

    # ---------------------------------------------------------------------------- estimates

    @staticmethod
    def default_keys(job) -> Tuple[str, ...]:
        return (job.route,) if job.route else ("op:" + job.operation.id,)

    def prior(self, job) -> Optional[float]:
        """The whole running time of a job that has not started yet."""
        found = self.first(self.default_keys(job), "total")
        return float(found["total"]) if found else None

    def running(self, job, now: float) -> Optional[Dict]:
        """The remaining seconds of a running job, and what the estimate rests on."""
        timeline = list(job.timeline)
        if not timeline:
            return None
        percent = job.percent
        if not job.eta_keys:  # the runner has not told yet what kind of job this is
            found = self.first(self.default_keys(job), "total")
            if not found:
                return None
            return {"seconds": max(1.0, float(found["total"]) - (now - timeline[0][0])), "basis": "history"}
        keys = job.eta_keys
        work, setup, _ = split(timeline + [(now, percent, "")])
        stage, since = timeline[-1][2], timeline[-1][0]
        left = 0.0
        if stage in SETUP_STAGES:
            current = self._setup_left(job, keys, stage, now - since, now)
            if current is None:
                return None
            left += current
        for pending in job.eta_setup:
            if pending in setup or pending == stage:
                continue
            known = self.setup(keys, pending)
            if known and float(known.get("at") or 0) + GRID >= percent:  # not passed yet
                left += float(known["seconds"])
        learned = self.first(keys, "work")
        done = share_at(learned.get("profile") if learned else None, percent)
        expected = learned["work"] * (job.eta_units or 1.0) * (1 - done) if learned else None
        pace = work * (1 - done) / done if work >= MIN_PACE_SECONDS and done >= 0.02 and percent >= 1 else None
        if expected is None and pace is None:
            return None
        if expected is None:
            remaining = pace
        elif pace is None:
            remaining = expected
        else:
            trust = min(1.0, done / PACE_TRUSTED_AT)
            remaining = expected * (1 - trust) + pace * trust
        return {"seconds": max(1.0, remaining + left), "basis": "history" if learned else "progress"}

    def _setup_left(self, job, keys: Sequence[str], stage: str, spent: float, now: float) -> Optional[float]:
        hint = job.stage_left
        if hint and hint[0] == stage:
            return max(1.0, hint[1] - (now - hint[2]))
        known = self.setup(keys, stage)
        if not known:
            return None
        typical = float(known["seconds"])
        return max(1.0, 0.1 * typical, typical - spent)


def public(estimate: Optional[Dict]) -> Optional[Dict]:
    if estimate is None:
        return None
    data = {"seconds": int(math.ceil(estimate["seconds"])), "basis": estimate["basis"]}
    if "startsIn" in estimate:
        data["startsIn"] = int(math.ceil(estimate["startsIn"]))
    return data


def estimates(history: EtaHistory, running: Sequence, queues: Mapping[str, Tuple[int, Sequence]],
              queue_of, now: Optional[float] = None) -> Dict[str, Dict]:
    """The estimates of the running jobs and of those waiting in ``queues`` (name -> (workers,
    waiting jobs in order)): a waiting job starts when a worker of its queue is free."""
    now = time.time() if now is None else now
    found: Dict[str, Optional[Dict]] = {job.id: history.running(job, now) for job in running}
    for name, (workers, waiting) in queues.items():
        busy = [found[job.id] for job in running if queue_of(job) == name]
        if any(estimate is None for estimate in busy):
            continue
        free = sorted(estimate["seconds"] for estimate in busy)[:workers]
        free += [0.0] * (max(1, workers) - len(free))
        heapq.heapify(free)
        for job in waiting:
            own = history.prior(job)
            if own is None:
                break  # the ones behind it cannot be told either
            start = heapq.heappop(free)
            found[job.id] = {"seconds": max(1.0, start + own), "startsIn": start, "basis": "queue"}
            heapq.heappush(free, start + own)
    return {job_id: estimate for job_id, estimate in found.items() if estimate is not None}
