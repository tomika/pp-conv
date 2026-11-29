"""Saved service settings: default conversion switches and how the service behaves.

Stored as JSON in the data folder (``/data/settings.json`` in the image). Requests may still
override every conversion switch; these are only the defaults.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, NamedTuple, Optional

from . import options as opts
from .util import write_json

log = logging.getLogger("pp-conv")


class Setting(NamedTuple):
    kind: type
    default: Any
    minimum: Optional[int]
    maximum: Optional[int]
    label: str
    description: str


SERVICE = {
    "idleUnloadMinutes": Setting(int, 30, 0, 7 * 24 * 60, "Unload when idle",
                                 "Minutes without a job before the model is unloaded (0: never)"),
    "preloadOnStart": Setting(bool, True, None, None, "Load at start",
                              "Load the default model when the service starts, if it is installed"),
    "jobRetentionMinutes": Setting(int, 120, 1, 7 * 24 * 60, "Keep finished jobs",
                                   "Minutes a finished job and its result stay available"),
    "maxFinishedJobs": Setting(int, 200, 1, 10000, "Finished jobs kept", "The oldest are removed beyond this"),
    "maxQueuedJobs": Setting(int, 100, 1, 10000, "Queue limit", "New jobs are refused beyond this"),
    "omrWorkers": Setting(int, 1, 1, 8, "Parallel score jobs", "Audiveris runs at the same time (memory!)"),
    "maxUploadMB": Setting(int, 64, 1, 1024, "Upload limit", "Largest accepted picture, MB"),
}


class SettingsError(ValueError):
    pass


def check_service(values: Any) -> Dict[str, Any]:
    if not isinstance(values, Mapping):
        raise SettingsError("service settings must be a JSON object")
    clean, errors = {}, []
    for key, value in values.items():
        setting = SERVICE.get(key)
        if setting is None:
            errors.append("unknown setting %r" % key)
            continue
        if setting.kind is bool:
            if not isinstance(value, bool):
                errors.append("%s: expected true or false" % key)
                continue
        elif isinstance(value, bool) or not isinstance(value, int):
            errors.append("%s: expected a whole number" % key)
            continue
        elif not setting.minimum <= value <= setting.maximum:
            errors.append("%s: between %d and %d" % (key, setting.minimum, setting.maximum))
            continue
        clean[key] = value
    if errors:
        raise SettingsError("; ".join(errors))
    return clean


class Settings:
    def __init__(self, path: Path, catalogue: Mapping) -> None:
        self.path = path
        self.catalogue = catalogue
        self._lock = threading.Lock()
        self._defaults: Dict[str, Any] = {}
        self._service: Dict[str, Any] = {key: setting.default for key, setting in SERVICE.items()}
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.warning("settings file %s ignored: %s", self.path, exc)
            return
        # Keep what is still valid; a switch that a newer or older version does not know is dropped.
        for key, value in (data.get("defaults") or {}).items():
            try:
                self._defaults.update({k: v for k, v in opts.normalize({key: value}, self.catalogue).items()
                                       if v is not None})
            except opts.OptionError as exc:
                log.warning("saved default dropped: %s", exc)
        for key, value in (data.get("service") or {}).items():
            try:
                self._service.update(check_service({key: value}))
            except SettingsError as exc:
                log.warning("saved setting dropped: %s", exc)

    def defaults(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._defaults)

    def service(self, key: str) -> Any:
        with self._lock:
            return self._service[key]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {"defaults": dict(self._defaults), "service": dict(self._service),
                    "builtin": {k: v for k, v in opts.BUILTIN_DEFAULTS.items() if v is not None},
                    "serviceSettings": [{"id": key, "type": "flag" if s.kind is bool else "integer",
                                         "label": s.label, "description": s.description, "default": s.default,
                                         "min": s.minimum, "max": s.maximum} for key, s in SERVICE.items()]}

    def update(self, defaults: Optional[Mapping] = None, service: Optional[Mapping] = None,
               replace_defaults: bool = False) -> Dict[str, Any]:
        """Change settings; ``defaults`` values of None remove a saved default."""
        clean_defaults = opts.normalize(defaults, self.catalogue) if defaults is not None else None
        clean_service = check_service(service) if service is not None else None
        with self._lock:
            if clean_defaults is not None:
                merged = {} if replace_defaults else dict(self._defaults)
                for key, value in clean_defaults.items():
                    if value is None:
                        merged.pop(key, None)
                    else:
                        merged[key] = value
                self._defaults = merged
            if clean_service is not None:
                self._service.update(clean_service)
            write_json(self.path, {"version": 1, "defaults": self._defaults, "service": self._service})
        return self.snapshot()
