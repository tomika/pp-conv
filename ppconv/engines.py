"""The two conversions, as job runners on top of the pic2chp and pic2mxl libraries."""
from __future__ import annotations

import logging
import re
import subprocess
import threading
import time
from copy import copy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union
from xml.etree import ElementTree as ET

from pic2chp_core import chordpro, geometry, llm, lyrics, metadata, notation, pipeline, sections
from pic2mxl_core import engine as mxl_engine

from . import detect, pdfpages, scoreexcerpts, scoretempo
from . import options as opts
from .audio import AUDIO_INPUTS, has_audio_stream
from .jobs import Job, JobStatus, Operation, Result, Route
from .llmhost import LlmHost, ServerSpec
from .models import ModelError, ModelStore
from .util import Changes

log = logging.getLogger("pp-conv")

CHORD_INPUTS = tuple(pipeline.IMAGE_SUFFIXES) + (".pdf",)  # a PDF is read page by page (pdfpages.py)
SCORE_INPUTS = tuple(mxl_engine.IMAGE_SUFFIXES)
PICTURE_INPUTS = tuple(sorted(set(CHORD_INPUTS) | set(SCORE_INPUTS)))
CHORD_PDF_DPI = 300  # PDF song sheet pages are rendered at this resolution
CHORD_PDF_PAGES = 12  # at most this many pages of a PDF are read as song sheets
MIXED_CHORDS_END = 72
EXCERPTS_START = 74
WRITE_PROGRESS = 98
CHP_TYPE = "text/plain; charset=utf-8"
ZIP_TYPE = "application/zip"
MXL_TYPE = "application/vnd.recordare.musicxml"
OPERATIONS = {
    "auto": Operation("auto", "", "", "detect", PICTURE_INPUTS + AUDIO_INPUTS, "pp-conv"),
    "chords": Operation("chords", ".chp", CHP_TYPE, "llm", CHORD_INPUTS, "pic2chp"),
    "chords-split": Operation("chords-split", ".zip", ZIP_TYPE, "llm", CHORD_INPUTS, "pic2chp"),
    "score": Operation("score", ".mxl", MXL_TYPE, "omr", SCORE_INPUTS, "pic2mxl"),
    "audio-song": Operation("audio-song", ".chp", CHP_TYPE, "audio", AUDIO_INPUTS, "whisper+chordino"),
}
AUTO_OUTPUTS = [".chp", ".zip", ".mxl"]
# Where a job runs (route -> queue). "chords-auto": a song sheet found by the automatic
# operation: read like chords-split, answered as one .chp or, for several songs, a ZIP.
ROUTES = {op.id: op.queue for op in OPERATIONS.values() if op.id != "auto"}
ROUTES["chords-auto"] = "llm"
# The operation whose switches apply to a route.
ROUTE_OPTIONS = {op: op for op in ROUTES}
ROUTE_OPTIONS["chords-auto"] = "chords-split"


class DetectRunner:
    """Route uploaded media to audio conversion or classify its picture."""

    def __call__(self, job: Job, status: JobStatus) -> Route:
        status.report(1, "detect")
        with job.input_path.open("rb") as source:
            signature = detect.sniff(source.read(16))
        if signature not in PICTURE_INPUTS:
            if has_audio_stream(job, status):
                reason = "FFmpeg found an audio stream"
                status.log(reason)
                return Route("audio-song", {"kind": "audio", "reason": reason})
            if job.input_format not in PICTURE_INPUTS:
                raise ValueError("The upload has no recognised picture or audio stream")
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


class ProgressSlice:
    """A page, column or score excerpt's share of a job's progress range."""

    def __init__(self, status: JobStatus, index: int, count: int, *, start: int, end: int,
                 input_start: int = 0, input_end: int = 100, stage_prefix: str = ""):
        self.status = status
        self.index = index
        self.count = count
        self.start = start
        self.end = end
        self.input_start = input_start
        self.input_end = input_end
        self.stage_prefix = stage_prefix
        self.enabled = status.enabled

    def report(self, percent: int, stage: str) -> None:
        span = self.input_end - self.input_start
        within = max(0, min(span, int(percent) - self.input_start))
        scaled = (self.index * span + within) * (self.end - self.start) // (self.count * span)
        self.status.report(self.start + scaled, self.stage_prefix + stage)

    def inference(self, stage: str, completed: int, total: int) -> None:
        if total > 0:
            low, high = (20, 35) if stage == "prompt" else (35, 80)
            self.report(low + (high - low) * min(completed, total) // total, stage)
        else:
            self.status.check()

    def log(self, message: str) -> None:
        self.status.log(message)

    def check(self) -> None:
        self.status.check()

    def cancelled(self) -> bool:
        return self.status.cancelled()


class PageStatus(ProgressSlice):
    """Scale the chord engine's 12-97 reading progress to a page or column."""

    def __init__(self, status: JobStatus, index: int, count: int, *, end: int = 97):
        super().__init__(status, index, count, start=12, end=end, input_start=12, input_end=97)


TITLE_LINE = re.compile(r"^\s*\{(?:title|t):\s*(.*?)\s*\}\s*$", re.IGNORECASE | re.MULTILINE)
SONG_BREAK_LINE = re.compile(r"^\s*\{\s*(?:new_song|ns)\s*\}\s*$", re.IGNORECASE)


def join_columns(texts: List[str]) -> str:
    """The selected two-column layout describes one song on this page."""
    columns = []
    for index, content in enumerate(texts):
        lines = ["" if SONG_BREAK_LINE.match(line) else line for line in content.split("\n")]
        if index:
            lines = [TITLE_LINE.sub(r"{comment: \1}", line) for line in lines]
        columns.append("\n".join(lines).strip("\n"))
    return "\n\n".join(column for column in columns if column)


def join_pages(texts: List[str], split: bool) -> str:
    """The ChordPro text of the pages of one PDF. A song going on over a page break stays one
    song; when songs are split, a page that begins with a title begins a new song. A page
    repeating the title of the song before it (a song book's page header) goes on with that
    song, and the repeated title is dropped."""
    joined = ""
    for page in (text.strip("\n") for text in texts):
        if not page:
            continue
        if joined:
            first = TITLE_LINE.match(page.split("\n", 1)[0])
            titles = TITLE_LINE.findall(joined)
            if first and titles and first.group(1).casefold() == titles[-1].casefold():
                page = page.split("\n", 1)[1].strip("\n") if "\n" in page else ""
                if not page:
                    continue
                first = None
            joined += "\n{new_song}\n" if split and first else "\n\n"
        joined += page
    return joined + "\n"


def pdf_pages(job: Job, status: JobStatus) -> List[Path]:
    """The pages of a PDF song sheet as pictures (at most CHORD_PDF_PAGES)."""
    count = pdfpages.page_count(job.input_path)
    if count > CHORD_PDF_PAGES:
        raise ValueError("the PDF has %d pages; at most %d are read as song sheets (split it, or read it as "
                         "sheet music)" % (count, CHORD_PDF_PAGES))
    status.report(3, "render-pdf")
    pages = pdfpages.render(job.input_path, job.work_dir / "pages", CHORD_PDF_DPI, 1, count, check=status.check)
    status.log("PDF: %d page%s rendered (at most %d dpi; a page that is a picture at its own resolution)"
               % (len(pages), "" if len(pages) == 1 else "s", CHORD_PDF_DPI))
    return pages


@dataclass
class ChordPlan:
    args: object
    model: Dict
    preset: Optional[str]  # preset name; None for an unpinned Hugging Face model
    chosen: List[llm.Device]


class ChordsRunner:
    """chords / chords-split: the vision model reads, the picture is measured (pic2chp)."""

    def __init__(self, llm_host: LlmHost, store: ModelStore, devices: DeviceCache, models_dir: Path,
                 score: ScoreRunner):
        self.llm = llm_host
        self.store = store
        self.devices = devices
        self.models_dir = models_dir
        self.score = score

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
        regions = {}
        scores_by_page = {}
        try:
            if job.input_path.suffix.lower() == ".pdf":
                from PIL import Image

                originals = pdf_pages(job, status)
                pages = []
                for number, picture in enumerate(originals, 1):
                    status.check()
                    layout = job.options.get("pdf_layout", "auto")
                    if layout in ("auto", "two-columns"):
                        columns = pdfpages.chord_columns(picture, rotate=job.options.get("rotate") or "auto",
                                                        lang=job.options.get("lang"), auto=layout == "auto",
                                                        note=status.log, regions=regions)
                    else:
                        columns = [picture]
                    pages.append(columns)
                    if len(columns) == 1 or all(column in regions for column in columns):
                        status.report(3, "find-score-excerpts")
                        try:
                            with Image.open(picture) as image:
                                scores = scoreexcerpts.find(job.input_path, number, image, job.work_dir / "excerpts")
                            if scores:
                                scores_by_page[picture] = scores
                                status.log("PDF page %d: %d embedded staff excerpts" % (number, len(scores)))
                        except (pdfpages.PdfError, OSError, ValueError, KeyError, ET.ParseError) as exc:
                            status.log("warning: could not locate score excerpts on PDF page %d: %s" % (number, exc))
            else:
                originals, pages = [job.input_path], [[job.input_path]]
        except pdfpages.PdfError as exc:
            raise RuntimeError(str(exc)) from exc
        plan = self.plan(job.options, "chords-split" if split else "chords", prompt_file, keep)
        review_chords = bool(job.options.get("ocr_reread") and plan.preset == "visionpsy2-850m" and
                             plan.args.mode == "hybrid" and not plan.args.no_reread and not prompt_file)
        self._expect(status, plan, route, bool(scores_by_page), review_chords, sum(map(len, pages)))
        paths: List[Path] = []
        if plan.preset is not None:
            paths = self.store.ensure(plan.preset, plan.model["quant"], offline=bool(plan.args.offline),
                                      status=status)
        spec = self.spec(plan, paths)
        read_end = MIXED_CHORDS_END if scores_by_page else 97
        if review_chords:
            read_end = 67 if scores_by_page else 85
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
            if plan.args.mode == "hybrid" and not geometry.available():
                status.log("tesseract/numpy missing: chord positions will not be measured")
            readings = []
            strips: List[geometry.ChordReview] = []
            count = sum(map(len, pages))
            index = 0
            column_args = copy(plan.args)
            column_args.rotate = "0"
            for number, columns in enumerate(pages, 1):
                cut = len(columns) > 1
                if len(pages) > 1:
                    status.log("page %d of %d" % (number, len(pages)))
                if cut:
                    status.log("PDF page %d: reading left and right columns separately" % number)
                page_readings = []
                for column, picture in enumerate(columns):
                    page_status = status
                    if scores_by_page or review_chords or count > 1:
                        page_status = PageStatus(status, index, count, end=read_end)
                    can_split = split and not cut
                    args = column_args if cut else plan.args
                    prompt = pipeline.choose_prompt(args, plan.model, can_split)
                    if cut and not prompt_file and plan.model["kind"] == "vlm":
                        prompt += pipeline.COLUMN_PROMPT[column] + pipeline.COLUMN_RULES
                        if picture in regions:
                            native = pdfpages.column_text(job.input_path, number, regions[picture])
                            if native and len(native) <= min(3500, plan.args.ctx // 2):
                                prompt += ("\nThe PDF contains this text in the pictured column. Use it to "
                                           "check for missing lines and spelling. Follow the picture for "
                                           "headings, chord positions, and musical symbols. Extracted text:\n" + native)
                    reviews: List[geometry.ChordReview] = []
                    recognition_options = {"reviews": reviews} if review_chords else {}
                    if cut and column > 0 and plan.preset == "visionpsy2-850m":
                        recognition_options["continued_column"] = True
                    content = pipeline.recognize(
                        server, picture, args, plan.model, prompt=prompt, split=can_split,
                        status=page_status, note=status.log, keep=keep, devices=spec.devices, **recognition_options)
                    strips.extend(reviews)
                    page_readings.append((content, reviews))
                    index += 1
                readings.append(page_readings)
            if strips:
                self.llm.release()
                server = None
                review_end = MIXED_CHORDS_END if scores_by_page else 94
                self._review_chords(strips, plan, status, read_end, review_end)
                status.report(review_end, "reload-model")
                server = self.llm.acquire(spec, cancelled=status.cancelled, on_wait=waiting)
            texts = []
            for number, (original, columns, page_readings) in enumerate(zip(originals, pages, readings), 1):
                page_scores = scores_by_page.get(original)
                page_texts = []
                for picture, (content, reviews) in zip(columns, page_readings):
                    if review_chords:
                        content = pipeline.finish_reviews(content, reviews, status.log)
                    if page_scores:
                        status.report(MIXED_CHORDS_END, "place-score-excerpts")
                        region = regions.get(picture, (0, 0, 1, 1))
                        try:
                            with Image.open(original) as image:
                                content = scoreexcerpts.place(content, image, page_scores, region, plan.args.lang,
                                                              status.log)
                        except (OSError, ValueError) as exc:
                            status.log("warning: could not place score excerpts on PDF page %d: %s" % (number, exc))
                    page_texts.append(content.strip("\n"))
                texts.append(join_columns(page_texts) if len(columns) > 1 else page_texts[0])
            text = join_pages(texts, split)
            if scores_by_page:
                status.report(73, "finalize-chords")
            classify_with_model = plan.model["kind"] == "vlm" and not prompt_file
            capitalize_titles = None
            if classify_with_model:
                text = sections.classify(text, server, check=status.check, note=status.log)
                capitalize_titles = partial(metadata.capitalize_titles, server=server,
                                            check=status.check, note=status.log)
            else:
                text = sections.explicit_metadata(text, allow_plain=plan.model["kind"] == "ocr")
            text = chordpro.normalize(text, capitalize_titles=capitalize_titles)
            text = lyrics.join_syllables(text, plan.args.lang,
                                         keep_words=plan.args.no_spell, server=server if classify_with_model else None,
                                         check=status.check, note=status.log)
        finally:
            if server is not None:
                self.llm.release()
        if scores_by_page:
            excerpts = {score.picture.stem: score.picture for scores in scores_by_page.values() for score in scores}
            text = self._embed_scores(text, excerpts, job.work_dir / "excerpts", status)
        status.report(WRITE_PROGRESS, "write")
        if route != "chords-auto":
            return pipeline.conversion_bytes(text, route)
        songs = chordpro.split_songs(text)
        if len(songs) > 1:
            status.log("%d songs on the page: one .chp per song in a ZIP" % len(songs))
            return Result(pipeline.conversion_bytes(text, "chords-split"), ".zip", ZIP_TYPE)
        return Result(pipeline.conversion_bytes(text, "chords"), ".chp", CHP_TYPE)

    def _expect(self, status: JobStatus, plan: ChordPlan, route: str, excerpts: bool, review: bool,
                units: int) -> None:
        """Tell the remaining-time estimate what kind of job this is and what it still sets up."""
        setup = []
        planned: List[Path] = []
        if plan.preset is not None:
            quant = plan.model["quant"]
            if not self.store.installed(plan.preset, quant):
                setup.append("download-model")
            planned = [self.store.path(f) for f in self.store.files(plan.preset, quant)]
        if not self.llm.ready_with(self.spec(plan, planned)):
            setup.append("load-model")
        if review:  # LightOnOCR replaces the model for the doubtful chords, then it is loaded again
            setup += ["load-chord-ocr", "reload-model"]
        device = ", ".join(d.description or d.name for d in plan.chosen) or "cpu"
        kind = route + ("+excerpts" if excerpts else "") + ("+review" if review else "")
        status.expect(["%s|%s|%s" % (kind, device, plan.model.get("name", "")), "%s|%s" % (kind, device),
                       "%s|%s" % (route, "gpu" if plan.chosen else "cpu")], units=units, setup=setup)

    def _review_chords(self, strips: List[geometry.ChordReview], primary: ChordPlan, status: JobStatus,
                       start: int, end: int) -> None:
        status.report(start, "load-chord-ocr")
        status.log("LightOnOCR: reviewing %d doubtful chord strips" % len(strips))
        try:
            plan = self.plan({"model": "lightonocr-3-1b", "quant": "Q8_0", "device": primary.args.device,
                              "threads": primary.args.threads, "offline": primary.args.offline, "ctx": 4096}, "chords")
            paths = self.store.ensure(plan.preset, plan.model["quant"], offline=bool(plan.args.offline), status=status)
            server = self.llm.acquire(self.spec(plan, paths), cancelled=status.cancelled)
        except (ModelError, llm.ServerError, OSError, ValueError) as exc:
            status.log("warning: LightOnOCR unavailable, keeping the initial chord readings: %s" % exc)
            return
        try:
            for index, strip in enumerate(strips):
                status.report(start + (end - start) * index // len(strips), "review-chord-strips")
                try:
                    reply = server.chat(strip.image, "", max_tokens=120, temperature=0,
                                        progress=lambda *_: status.check())
                    if reply["finish"] == "stop":
                        strip.answer = notation.strip_chords(reply["text"])
                except llm.ServerError as exc:
                    status.log("warning: LightOnOCR strip review stopped: %s" % exc)
                    break
        finally:
            self.llm.release()

    def _embed_scores(self, text: str, excerpts: Mapping[str, Path], work: Path, status: JobStatus) -> str:
        count = sum(match[1] in excerpts for match in scoreexcerpts.MARKER.finditer(text))
        index = 0

        def convert(match: re.Match) -> str:
            nonlocal index
            name = match[1]
            if name not in excerpts:
                return match[0]
            excerpt_status = ProgressSlice(status, index, count, start=EXCERPTS_START, end=WRITE_PROGRESS,
                                           stage_prefix="score-excerpts-")
            index += 1
            excerpt_status.report(0, "start")
            status.log("reading score excerpt %d of %d: %s" % (index, count, name))
            try:
                mxl = self.score.recognize(excerpts[name], work / name, {}, excerpt_status)
                excerpt_status.report(96, "abc")
                abc, warnings = scoreexcerpts.to_abc(mxl)
            except (mxl_engine.EngineError, OSError, ValueError, subprocess.SubprocessError) as exc:
                excerpt_status.report(100, "failed")
                status.log("warning: %s could not be embedded: %s" % (name, exc))
                return ""
            for warning in warnings:
                status.log("%s: %s" % (name, warning))
            excerpt_status.report(100, "done")
            status.log("%s: embedded as ABC" % name)
            return "{start_of_abc}\n" + abc + "\n{end_of_abc}\n"

        return scoreexcerpts.MARKER.sub(convert, text)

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

    def recognize(self, picture: Path, work: Path, values: Mapping, status: Union[JobStatus, ProgressSlice]) -> Path:
        engine = self.engine()
        tessdata = mxl_engine.tessdata_dir()
        languages = (mxl_engine.parse_languages(values["omr_lang"]) if values.get("omr_lang")
                     else mxl_engine.installed_languages(tessdata))
        status.log("Audiveris %s, OCR languages: %s" % (engine.version, "+".join(languages) or "none"))

        scores = mxl_engine.transcribe(picture, work, engine, tessdata, languages, status,
                                       java_mem=values.get("java_mem"),
                                       pdf_dpi=values.get("pdf_dpi") or 400, enlarge=not values.get("no_enlarge"))
        if len(scores) != 1 or scores[0].suffix.lower() != ".mxl":
            raise mxl_engine.EngineError("Audiveris did not produce a single compressed MusicXML score")
        return scores[0]

    def __call__(self, job: Job, status: JobStatus) -> bytes:
        values = job.options
        status.report(3, "preparing")
        status.expect(["score"])
        picture = job.input_path
        if picture.suffix.lower() not in SCORE_INPUTS:  # e.g. a .webp that the detection found to be sheet music
            from PIL import Image

            picture = job.work_dir / (Path(job.name).stem + ".png")
            with Image.open(job.input_path) as image:
                image.save(picture)
        try:
            score = self.recognize(picture, job.work_dir / "omr", values, status)
        except mxl_engine.EngineError as exc:
            raise RuntimeError(str(exc)) from exc
        status.report(WRITE_PROGRESS, "write")
        data = score.read_bytes()
        if picture.suffix.lower() == ".pdf":
            data, bpm = scoretempo.recover(picture, data)
            if bpm is not None:
                status.log("initial quarter-note tempo restored from PDF text: %d bpm" % bpm)
        return data

    def public(self) -> Dict:
        try:
            engine = self.engine()
            tessdata = mxl_engine.tessdata_dir()
            return {"audiveris": engine.version, "root": str(engine.root),
                    "languages": mxl_engine.installed_languages(tessdata), "tessdata": str(tessdata)}
        except mxl_engine.EngineError as exc:
            return {"audiveris": None, "error": str(exc)}
