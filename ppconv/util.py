"""Small shared pieces: cancellation, change notification, file helpers."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


class Cancelled(Exception):
    """The job (or download) was cancelled; deliberately not an OSError/ValueError."""


class Changes:
    """A revision counter that long-polling clients wait on."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self.revision = 1

    def bump(self) -> None:
        with self._condition:
            self.revision += 1
            self._condition.notify_all()

    def wait(self, since: int, timeout: float) -> int:
        """Returns as soon as the revision differs from ``since``, or after ``timeout`` seconds."""
        with self._condition:
            self._condition.wait_for(lambda: self.revision != since, timeout=max(0.0, timeout))
            return self.revision


class Throttle:
    """True at most once per ``interval`` seconds (for progress that changes very often)."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self._last = 0.0

    def __call__(self) -> bool:
        now = time.monotonic()
        if now - self._last >= self.interval:
            self._last = now
            return True
        return False


def write_json(path: Path, data: Any) -> None:
    """Atomic write: a reader never sees a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=1)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def tail(path: Path, lines: int) -> str:
    """The last ``lines`` lines of a text file ("" when it does not exist)."""
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 256 * 1024))
            data = stream.read()
    except OSError:
        return ""
    return "\n".join(data.decode("utf-8", "replace").splitlines()[-lines:])
