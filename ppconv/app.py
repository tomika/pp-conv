"""The service: settings, model store, llama-server host, devices and job queues together."""
from __future__ import annotations

import logging
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

from pic2chp_core import models as chp_store

from . import VERSION, hardware
from . import options as opts
from .audio import AudioRunner
from .audio_review import LyricReviewer
from .audio_song import SongRunner
from .catalogue import CustomModels
from .engines import AUTO_OUTPUTS, OPERATIONS, ROUTE_OPTIONS, ROUTES, ChordsRunner, DetectRunner, DeviceCache, ScoreRunner
from .eta import EtaHistory
from .jobs import Job, JobManager
from .llmhost import LlmHost
from .models import ModelError, ModelStore
from .settings import Settings
from .util import Changes

log = logging.getLogger("pp-conv")


class Service:
    def __init__(self, data_dir: Path, work_dir: Optional[Path] = None, import_dirs: Sequence[Path] = (),
                 catalogue: Optional[Mapping] = None, runners: Optional[Mapping] = None,
                 llm_host: Optional[LlmHost] = None, devices: Optional[DeviceCache] = None,
                 downloader=None, changes: Optional[Changes] = None, repository_lister=None) -> None:
        self.data_dir = Path(data_dir)
        self.models_dir = self.data_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.changes = changes or Changes()
        self.catalogue = dict(catalogue or chp_store.load_catalogue())
        self.custom = CustomModels(self.data_dir / "custom-models.json", self.catalogue,
                                   **({"lister": repository_lister} if repository_lister else {}))
        self.settings = Settings(self.data_dir / "settings.json", self.catalogue)
        store_args = {"downloader": downloader} if downloader else {}
        self.store = ModelStore(self.models_dir, self.catalogue, self.changes, import_dirs, **store_args)
        self.devices = devices or DeviceCache(self.changes)
        self.llm = llm_host or LlmHost(self.models_dir, self.data_dir / "logs", self.changes,
                                       idle_minutes=lambda: self.settings.service("idleUnloadMinutes"))
        self.store.free_files = self.llm.free
        self.score = ScoreRunner()
        self.chords = ChordsRunner(self.llm, self.store, self.devices, self.models_dir, self.score)
        song = SongRunner(self.store, LyricReviewer(self.store, self.chords))
        work = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / "pp-conv-jobs"
        self.jobs = JobManager(work, self.changes, OPERATIONS,
                               runners or {"detect": DetectRunner(), "llm": self.chords, "omr": self.score,
                                           "audio": AudioRunner(song)},
                               self.settings.service, routes=ROUTES,
                               options_for=lambda request, route: self.effective(request, ROUTE_OPTIONS[route]),
                               history=EtaHistory(self.data_dir / "eta-history.json"))
        self.started_at = time.time()

    # ---------------------------------------------------------------------------- lifecycle

    def start(self, preload: bool = True) -> None:
        threading.Thread(target=self._warm_up, args=(preload,), name="warm-up", daemon=True).start()

    def _warm_up(self, preload: bool) -> None:
        try:
            devices = self.devices.refresh()
            log.info("offload devices: %s", ", ".join("%s (%s)" % (d.name, d.description) for d in devices) or "none")
        except Exception:  # noqa: BLE001
            log.exception("listing the devices")
        if not (preload and self.settings.service("preloadOnStart")):
            return
        try:
            spec, _thread = self.chords.load(self.effective({}, "chords"))
            log.info("loading the default model %s", spec.label)
        except (ModelError, RuntimeError, ValueError) as exc:
            log.info("the default model is not loaded at start: %s", exc)

    def close(self) -> None:
        self.jobs.close()
        self.llm.close()

    # ---------------------------------------------------------------------------- requests

    def effective(self, request: Mapping, operation: str) -> Dict:
        values = opts.effective(self.settings.defaults(), request, operation)
        quant = values.get("quant")
        if quant and request.get("quant") is None and not (values.get("model") or values.get("hf")):
            # A saved quantization can belong to the previous automatic model or another device.
            device = values["device"]
            cpu = device == "cpu" or (device == "auto" and not self.devices.devices())
            preset = self.catalogue["models"][self.catalogue["default"]["cpu" if cpu else "gpu"]]
            if quant not in chp_store.quantizations(preset):
                values["quant"] = None
        return values

    def submit(self, operation: str, data: bytes, input_format: str, name: str, raw_options,
               source: str, client: str) -> Job:
        concrete = operation in OPERATIONS and operation != "auto"
        request = opts.normalize(raw_options, self.catalogue, operation if operation in OPERATIONS else None)
        values = self.effective(request, operation) if concrete else {}  # auto: once the route is known
        asked = {key: value for key, value in request.items() if value is not None}
        return self.jobs.submit(operation, data, input_format, name, values, asked, source, client)

    def capabilities(self) -> Dict:
        installed = self.store.installed_state()
        backends = self.devices.backends
        defaults = {}
        for operation in OPERATIONS:
            defaults.update({k: v for k, v in self.effective({}, operation).items() if v is not None})
        return {
            "protocolVersion": 1, "name": "pp-conv", "version": VERSION,
            "operations": [{"id": op.id, "input": list(op.inputs), "output": op.output or None,
                            "outputs": [op.output] if op.output else AUTO_OUTPUTS,
                            "mediaType": op.media_type or None, "engine": op.engine} for op in OPERATIONS.values()],
            "defaultOperation": "auto",
            "options": opts.describe(self.catalogue, installed, backends),
            "defaults": defaults,
            "defaultModel": self.catalogue.get("default"),
            "modelsRevision": self.store.revision,
        }

    # ---------------------------------------------------------------------------- models

    def machine(self) -> Dict:
        known = self.devices.known()
        data = hardware.describe(known or [], self.settings.defaults().get("device") or "auto")
        data["detecting"] = known is None
        return data

    def models_listing(self) -> Dict:
        """The model store's listing with what this machine can run and the recommendation."""
        listing = self.store.listing()
        machine = self.machine()
        models = self.catalogue["models"]
        for model in listing["models"]:
            preset = models.get(model["id"])
            for quant in model["quants"]:
                quant.update(hardware.quant_fit(preset, quant["quant"], machine) if preset else {})
        listing["machine"] = machine
        listing["recommended"] = hardware.recommend(self.catalogue, machine)
        defaults = self.effective({}, "chords")
        listing["defaultChoice"] = {key: defaults.get(key) for key in ("model", "quant")}
        listing["defaultWhisper"] = self.effective({}, "audio-song")["audio_whisper_model"]
        return listing

    def lookup_model(self, repo: str) -> Dict:
        found = self.custom.lookup(repo)
        machine = self.machine()
        for quant in found["quants"]:
            sizes = [quant["size"]] + ([found["projectors"][0]["size"]] if found["projectors"] else [])
            required = hardware.need(sizes)
            quant.update(need=required, fit=hardware.fit(required, machine))
        return found

    def add_model(self, repo: str, **details) -> Dict:
        added = self.custom.add(repo, **details)
        self._models_changed()
        return added

    def remove_model(self, name: str) -> Dict:
        """Forget an added model (or the quantizations added to a built-in one) and delete its files."""
        removed = []
        for quant in self.custom.removable(name):
            files = self.store.files(name, quant)
            if any(self.store.in_cache(f) or self.store._partial(f) for f in files):
                removed += self.store.delete(name, quant)
        self.custom.remove(name)
        # A saved default that pointed at what is gone would make every job fail.
        saved = self.settings.defaults()
        models = self.catalogue["models"]
        if saved.get("model") == name and name not in models:
            self.settings.update({"model": None, "quant": None})
        elif saved.get("quant"):
            owners = [models[saved["model"]]] if saved.get("model") in models else list(models.values())
            if not any(saved["quant"] in chp_store.quantizations(preset) for preset in owners):
                self.settings.update({"quant": None})
        self._models_changed()
        return {"removed": name, "files": removed}

    def _models_changed(self) -> None:
        self.store.revision += 1
        self.changes.bump()

    def status(self) -> Dict:
        jobs = self.jobs.list()
        estimates = self.jobs.estimates()
        counts: Dict[str, int] = {}
        listed = []
        for job in jobs:
            counts[job.state] = counts.get(job.state, 0) + 1
            entry = job.public()
            entry["position"] = self.jobs.position(job) if job.state == "queued" else None
            entry["eta"] = estimates.get(job.id)
            listed.append(entry)
        return {"revision": self.changes.revision, "time": time.time(), "version": VERSION,
                "startedAt": self.started_at, "llm": self.llm.status(), "jobs": listed, "counts": counts,
                "downloads": self.store.tasks(), "modelsRevision": self.store.revision,
                "devices": self.devices.public()}
