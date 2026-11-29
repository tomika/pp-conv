"""The two conversions, as job runners on top of the pic2chp and pic2mxl libraries."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

from pic2chp_core import chordpro, geometry, llm, pipeline
from pic2mxl_core import engine as mxl_engine

from . import detect
from . import options as opts
from .jobs import Job, JobStatus, Operation, Result, Route
from .llmhost import LlmHost, ServerSpec
from .models import ModelError, ModelStore
from .util import Changes

log = logging.getLogger("pp-conv")

CHORD_INPUTS = pipeline.IMAGE_SUFFIXES
SCORE_INPUTS = tuple(mxl_engine.IMAGE_SUFFIXES)
CHP_TYPE = "text/plain; charset=utf-8"
ZIP_TYPE = "application/zip"
MXL_TYPE = "application/vnd.recordare.musicxml"
OPERATIONS = {
    "auto": Operation("auto", "", "", "detect", tuple(sorted(set(CHORD_INPUTS) | set(SCORE_INPUTS))), "pp-conv"),
    "chords": Operation("chords", ".chp", CHP_TYPE, "llm", CHORD_INPUTS, "pic2chp"),
    "chords-split": Operation("chords-split", ".zip", ZIP_TYPE, "llm", CHORD_INPUTS, "pic2chp"),
    "score": Operation("score", ".mxl", MXL_TYPE, "omr", SCORE_INPUTS, "pic2mxl"),
}
AUTO_OUTPUTS = [".chp", ".zip", ".mxl"]
# Where a job runs (route -> queue). "chords-auto": a song sheet found by the automatic
# operation: read like chords-split, answered as one .chp or, for several songs, a ZIP.
ROUTES = {"chords": "llm", "chords-split": "llm", "chords-auto": "llm", "score": "omr"}
# The operation whose switches apply to a route.
ROUTE_OPTIONS = {"chords": "chords", "chords-split": "chords-split", "chords-auto": "chords-split", "score": "score"}


class DetectRunner:
    """auto: decides between sheet music and a song sheet by looking at the picture (detect.py)."""

    def __call__(self, job: Job, status: JobStatus) -> Route:
        status.report(1, "detect")
        verdict = detect.classify(job.input_path)
        status.log("detected %s" % verdict.reason)
        return Route("score" if verdict.kind == "score" else "chords-auto", verdict.public())


class DeviceCache:
    """The offload devices llama-server reports; asking it takes a moment, so it is remembered."""

    def __init__(self, changes: Changes, lister=llm.list_devices, backends=llm.bundled_backends):
        self.changes = changes
        self.lister = lister
        self.backends_of = backends
        self._lock = threading.Lock()
        self._devices: Optional[List[llm.Device]] = None
        self.backends: Optional[List[str]] = None
        self.probed_at: Optional[float] = None

    def refresh(self) -> List[llm.Device]:
        devices = self.lister()
        backends = self.backends_of()
        with self._lock:
            self._devices, self.backends, self.probed_at = devices, backends, time.time()
        self.changes.bump()
        return devices

    def devices(self) -> List[llm.Device]:
        known = self.known()
        return known if known is not None else self.refresh()

    def known(self) -> Optional[List[llm.Device]]:
        """The devices found so far; None before the first look (does not wait for one)."""
        with self._lock:
            return self._devices

    def public(self) -> Dict:
        with self._lock:
            devices = self._devices
        return {"devices": None if devices is None else [d._asdict() for d in devices],
                "backends": self.backends, "probedAt": self.probed_at,
                "server": llm.find_server()}


@dataclass
class ChordPlan:
    args: object
    model: Dict
    preset: Optional[str]  # preset name; None for an unpinned Hugging Face model
    chosen: List[llm.Device]


class ChordsRunner:
    """chords / chords-split: the vision model reads, the picture is measured (pic2chp)."""

    def __init__(self, llm_host: LlmHost, store: ModelStore, devices: DeviceCache, models_dir: Path):
        self.llm = llm_host
        self.store = store
        self.devices = devices
        self.models_dir = models_dir

    def plan(self, values: Mapping, operation: str, prompt_file: Optional[Path] = None,
             keep: Optional[Path] = None) -> ChordPlan:
        args = opts.chord_args(values, operation, str(self.models_dir), prompt_file, keep)
        chosen = llm.select_devices(args.device, [] if args.device == "cpu" else self.devices.devices())
        device = "gpu" if chosen else "cpu"
        model = pipeline.resolve_model(args, device, self.store.catalogue)
        name = (args.model or self.store.catalogue["default"][device]) if model["preset"] is not None else None
        return ChordPlan(args, model, name, chosen)

    def spec(self, plan: ChordPlan, paths: List[Path]) -> ServerSpec:
        args, model = plan.args, plan.model
        mmproj = None
        if plan.preset is not None:
            model["ref"] = str(paths[0])
            mmproj = str(paths[1]) if len(paths) > 1 else None
        return ServerSpec(model=model["ref"], mmproj=mmproj, devices=tuple(d.name for d in plan.chosen),
                          ctx=args.ctx, threads=args.threads, extra_args=tuple(model["args"] + args.server_arg),
                          label=model["name"], offline=bool(args.offline),
                          device_label=", ".join("%s (%s)" % (d.name, d.description) for d in plan.chosen))

    def __call__(self, job: Job, status: JobStatus) -> bytes:
        status.report(2, "plan")
        route = job.route or job.operation.id
        split = route in ("chords-split", "chords-auto")
        prompt_file = None
        if job.options.get("prompt"):
            prompt_file = job.folder / "prompt.txt"
            prompt_file.write_text(job.options["prompt"], encoding="utf-8")
        keep = job.work_dir if job.options.get("keep") else None
        plan = self.plan(job.options, "chords-split" if split else "chords", prompt_file, keep)
        paths: List[Path] = []
        if plan.preset is not None:
            paths = self.store.ensure(plan.preset, plan.model["quant"], offline=bool(plan.args.offline),
                                      status=status)
        spec = self.spec(plan, paths)
        status.report(11, "load-model")
        status.log("model %s on %s" % (spec.label, spec.device_label or "the CPU"))
        loading = {"noted": 0.0}

        def waiting(seconds: float) -> None:
            if seconds - loading["noted"] >= 15:
                loading["noted"] = seconds
                status.log("still loading the model (%.0f s)" % seconds)

        before = self.llm.status()
        server = self.llm.acquire(spec, cancelled=status.cancelled, on_wait=waiting)
        try:
            after = self.llm.status()
            if after["loads"] != before["loads"] or before["state"] != "ready":
                status.log("model loaded in %s s" % after.get("loadSeconds"))
            prompt = pipeline.choose_prompt(plan.args, plan.model, split)
            if plan.args.mode == "hybrid" and not geometry.available():
                status.log("tesseract/numpy missing: chord positions will not be measured")
            text = pipeline.recognize(server, job.input_path, plan.args, plan.model, prompt=prompt, split=split,
                                      status=status, note=status.log, keep=keep, devices=spec.devices)
        finally:
            self.llm.release()
        status.report(98, "write")
        if route != "chords-auto":
            return pipeline.conversion_bytes(text, route)
        songs = chordpro.split_songs(text)
        if len(songs) > 1:
            status.log("%d songs on the page: one .chp per song in a ZIP" % len(songs))
            return Result(pipeline.conversion_bytes(text, "chords-split"), ".zip", ZIP_TYPE)
        return Result(pipeline.conversion_bytes(text, "chords"), ".chp", CHP_TYPE)

    def load(self, values: Mapping) -> Tuple[ServerSpec, threading.Thread]:
        """Load the model of these switches in the background without a job (installed models only)."""
        plan = self.plan(values, "chords")
        paths: List[Path] = []
        if plan.preset is not None:
            if not self.store.installed(plan.preset, plan.model["quant"]):
                raise ModelError("%s is not installed; download it on the Models page first" % plan.model["name"])
            paths = [self.store.path(f) for f in self.store.files(plan.preset, plan.model["quant"])]
        spec = self.spec(plan, paths)

        def run() -> None:
            try:
                self.llm.acquire(spec, hold=False)
            except Exception as exc:  # noqa: BLE001 - shown as the host's state
                log.warning("loading %s failed: %s", spec.label, str(exc).splitlines()[0] if str(exc) else exc)

        thread = threading.Thread(target=run, name="llm-load", daemon=True)
        thread.start()
        return spec, thread


class ScoreRunner:
    """score: sheet music picture -> compressed MusicXML with Audiveris (pic2mxl)."""

    def __init__(self) -> None:
        self._engine: Optional[mxl_engine.Engine] = None

    def engine(self) -> mxl_engine.Engine:
        if self._engine is None:
            self._engine = mxl_engine.find_engine()
        return self._engine

    def __call__(self, job: Job, status: JobStatus) -> bytes:
        values = job.options
        status.report(3, "preparing")
        picture = job.input_path
        if picture.suffix.lower() not in SCORE_INPUTS:  # e.g. a .webp that the detection found to be sheet music
            from PIL import Image

            picture = job.work_dir / (Path(job.name).stem + ".png")
            with Image.open(job.input_path) as image:
                image.save(picture)
        try:
            engine = self.engine()
            tessdata = mxl_engine.tessdata_dir()
            languages = (mxl_engine.parse_languages(values["omr_lang"]) if values.get("omr_lang")
                         else mxl_engine.installed_languages(tessdata))
            status.log("Audiveris %s, OCR languages: %s" % (engine.version, "+".join(languages) or "none"))
            scores = mxl_engine.transcribe(picture, job.work_dir / "omr", engine, tessdata, languages, status,
                                           java_mem=values.get("java_mem"), pdf_dpi=values.get("pdf_dpi") or 400,
                                           enlarge=not values.get("no_enlarge"))
        except mxl_engine.EngineError as exc:
            raise RuntimeError(str(exc)) from exc
        if len(scores) != 1 or scores[0].suffix.lower() != ".mxl":
            raise RuntimeError("Audiveris did not produce a single compressed MusicXML score")
        status.report(98, "write")
        return scores[0].read_bytes()

    def public(self) -> Dict:
        try:
            engine = self.engine()
            tessdata = mxl_engine.tessdata_dir()
            return {"audiveris": engine.version, "root": str(engine.root),
                    "languages": mxl_engine.installed_languages(tessdata), "tessdata": str(tessdata)}
        except mxl_engine.EngineError as exc:
            return {"audiveris": None, "error": str(exc)}
