"""Running Audiveris as the optical music recognition engine.

The image installs the Audiveris Linux package: a jpackage application, i.e. a Java runtime
plus the jars, listed in order in ``lib/app/Audiveris.cfg`` together with the JVM options.
Audiveris is started through ``java`` directly (instead of its native launcher) so that it
runs headless and with the heap size asked for.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".pdf")
AUDIVERIS = "/opt/audiveris"
TESSDATA = "/opt/tessdata"

_EXTRA_JVM_ARGS = [
    "-Djava.awt.headless=true",  # batch mode needs no display (and no X11 libraries)
    # Audiveris 5.11 probes GTK through JNA for HiDPI scaling in a static initializer
    # (WellKnowns.enableHiDpiScaling) and only catches Exception, so a missing libgtk-3
    # aborts startup with UnsatisfiedLinkError. An explicit scale skips the probe; it is
    # irrelevant in headless batch mode anyway.
    "-Dsun.java2d.uiScale=1",
    "-Dstdout.encoding=UTF-8",
    "-Dstderr.encoding=UTF-8",
]


class EngineError(Exception):
    pass


@dataclass
class Engine:
    root: Path
    java: Path
    main_class: str
    classpath: List[Path]
    java_options: List[str]

    @property
    def version(self) -> str:
        for opt in self.java_options:
            if opt.startswith("-Djpackage.app-version="):
                return opt.split("=", 1)[1]
        return "unknown"


# --------------------------------------------------------------------------------------
# The installation and its OCR data
# --------------------------------------------------------------------------------------


def parse_cfg(text: str, app_dir: Path, root_dir: Path) -> tuple:
    """Return (main class, classpath, java options) from a jpackage .cfg file."""
    main_class, classpath, options = None, [], []
    section = ""

    def expand(value: str) -> str:
        return value.replace("$APPDIR", str(app_dir)).replace("$ROOTDIR", str(root_dir))

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        key, _, value = line.partition("=")
        if section == "Application" and key == "app.mainclass":
            main_class = value
        elif section == "Application" and key == "app.classpath" and value:
            classpath.append(Path(expand(value)))
        elif section == "JavaOptions" and key == "java-options":
            options.append(expand(value))
    return main_class, classpath, options


def load_engine(root: Path) -> Engine:
    """Read the installation at ``root`` (``lib/app/*.cfg`` and ``lib/runtime/bin/java``)."""
    cfgs = sorted((root / "lib" / "app").glob("*.cfg"))
    if not cfgs:
        raise EngineError("%s: not an Audiveris installation (no lib/app/*.cfg)." % root)
    java = root / "lib" / "runtime" / "bin" / "java"
    if not java.is_file():
        raise EngineError("%s: the bundled Java runtime (lib/runtime/bin/java) is missing." % root)
    main_class, classpath, options = parse_cfg(cfgs[0].read_text(encoding="utf-8"), cfgs[0].parent, root)
    missing = [str(p) for p in classpath if not p.is_file()]
    if not main_class or not classpath or missing:
        raise EngineError("%s: incomplete installation %s" % (cfgs[0], ", ".join(missing[:3])))
    return Engine(root=root, java=java, main_class=main_class, classpath=classpath, java_options=options)


def find_engine(explicit: Optional[str] = None) -> Engine:
    root = Path(explicit or os.environ.get("PIC2MXL_AUDIVERIS") or AUDIVERIS)
    if not root.exists():
        raise EngineError("Audiveris not found at %s (set PIC2MXL_AUDIVERIS)." % root)
    return load_engine(root)


def tessdata_dir(explicit: Optional[str] = None) -> Path:
    return Path(explicit or os.environ.get("PIC2MXL_TESSDATA") or TESSDATA)


def installed_languages(tessdata: Path) -> List[str]:
    if not tessdata.is_dir():
        return []
    return sorted(p.stem for p in tessdata.glob("*.traineddata") if p.stem != "osd")


_LANG_RE = re.compile(r"^[a-z]{3}(?:_[a-z]+)?$")


def parse_languages(spec: str) -> List[str]:
    langs = [x.strip() for x in re.split(r"[+,\s]+", spec) if x.strip()]
    bad = [x for x in langs if not _LANG_RE.match(x)]
    if bad:
        raise EngineError("Invalid Tesseract language code(s): %s (e.g. eng, hun, deu)" % ", ".join(bad))
    return langs


# --------------------------------------------------------------------------------------
# Running the OMR
# --------------------------------------------------------------------------------------


# Audiveris starts a new movement (a separate score) at every indented system. On song
# sheets the labels in front of a system ("REFR.", "BRIDGE") look like indentation, so a
# single song would be split; one picture is always one score here.
NO_INDENTATION_MOVEMENTS = "org.audiveris.omr.sheet.ProcessingSwitches.indentations=false"
# Audiveris renders PDF pages (Apache PDFBox) at this resolution; its own default is 300.
PDF_RESOLUTION = "org.audiveris.omr.image.ImageLoading.pdfResolution="

# Audiveris 5.11 batch logs emit the ordered OmrStep names per sheet. Track the
# highest observed step per sheet because the engine can process sheets in parallel.
_STEPS = (
    "LOAD", "BINARY", "SCALE", "GRID", "HEADERS", "STEM_SEEDS", "BEAMS",
    "LEDGERS", "HEADS", "STEMS", "REDUCTION", "CUE_BEAMS", "TEXTS",
    "MEASURES", "CHORDS", "CURVES", "SYMBOLS", "LINKS", "RHYTHMS", "PAGE",
)
_STEP_ORDER = {step: index for index, step in enumerate(_STEPS)}
_BOOK_START = re.compile(r"\bBook reaching PAGE(?: force)? on sheets:\[([#0-9]+)\]")
_STEP_LOG = re.compile(r"\[([^\]]*)\].*\bStepMonitoring\s+\d+\s*\|\s*([A-Z_]+)\s*$")
_EXPORT_LOG = re.compile(r"\|\s*(?:Exporting sheet\(s\):|Score .* exported to )")


class OmrProgress:
    """Turns Audiveris log lines into progress percentages (6-90, export 94)."""

    def __init__(self, emit: Callable[[int, str], None]):
        self.emit = emit
        self.steps = {}

    def __call__(self, line: str) -> None:
        book = _BOOK_START.search(line)
        if book and not self.steps:
            self.steps = dict.fromkeys(re.findall(r"#(\d+)", book[1]), 0)
            return
        if _EXPORT_LOG.search(line):
            self.emit(94, "audiveris-export")
            return
        step = _STEP_LOG.search(line)
        if not step or step[2] not in _STEP_ORDER or not self.steps:
            return
        sheet = re.search(r"#(\d+)$", step[1])
        page = sheet[1] if sheet else next(iter(self.steps)) if len(self.steps) == 1 else None
        if page not in self.steps:
            return
        # A marker announces the start of its step. Earlier steps on this page
        # contribute equally to the estimate, with a separate allowance for export.
        self.steps[page] = max(self.steps[page], _STEP_ORDER[step[2]])
        percent = 6 + 84 * sum(self.steps.values()) // (len(self.steps) * len(_STEPS))
        self.emit(percent, "audiveris-" + step[2].lower().replace("_", "-"))


def build_command(engine: Engine, image: Path, out_dir: Path, languages: List[str],
                  java_mem: Optional[str], pdf_dpi: Optional[int] = None) -> List[str]:
    options = [o for o in engine.java_options if not (java_mem and o.startswith("-Xmx"))]
    if java_mem:
        options.append("-Xmx" + java_mem)
    cmd = [str(engine.java)] + options + _EXTRA_JVM_ARGS + [
        "-cp", os.pathsep.join(str(p) for p in engine.classpath), engine.main_class,
        "-batch", "-transcribe", "-export", "-output", str(out_dir),
    ]
    if languages:
        cmd += ["-constant", "org.audiveris.omr.text.Language.defaultSpecification=" + "+".join(languages)]
    cmd += ["-constant", NO_INDENTATION_MOVEMENTS]
    if pdf_dpi and image.suffix.lower() == ".pdf":
        cmd += ["-constant", PDF_RESOLUTION + str(pdf_dpi)]
    return cmd + ["--", str(image)]


def run_omr(engine: Engine, image: Path, out_dir: Path, tessdata: Path, languages: List[str],
            java_mem: Optional[str], report: Callable[[str], None], pdf_dpi: Optional[int] = None,
            on_log_line: Optional[Callable[[str], None]] = None) -> List[Path]:
    """Transcribe ``image`` and export MusicXML into ``out_dir``; return the .mxl files.

    ``report`` receives warnings; a callback that raises (a cancelled job) stops Audiveris.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    have = set(installed_languages(tessdata))
    usable = [lang for lang in languages if lang in have]
    missing = [lang for lang in languages if lang not in have]
    if missing:
        report("warning: OCR language(s) not available in %s: %s" % (tessdata, ", ".join(missing)))
    if not usable:
        report("warning: no OCR language data: titles, lyrics and chord names will not be read")
    cmd = build_command(engine, image, out_dir, usable, java_mem, pdf_dpi)
    env = dict(os.environ, TESSDATA_PREFIX=str(tessdata))

    log_path = out_dir / "audiveris-console.log"
    problems: List[str] = []
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + subprocess.list2cmdline(cmd) + "\n")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        except OSError as ex:
            raise EngineError("Cannot start Java (%s): %s" % (engine.java, ex))
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                log.write(line + "\n")
                if on_log_line:
                    on_log_line(line)
                if line.startswith(("WARN", "ERROR")) or "Exception" in line:
                    problems.append(line)
                    report(line)
            code = proc.wait()
        except BaseException:
            # A callback gave up (a cancelled job): Audiveris must not keep running without
            # anyone reading its output.
            proc.kill()
            proc.wait()
            raise

    exported = sorted(out_dir.glob("*.mxl")) + sorted(out_dir.glob("*.musicxml"))
    if code != 0 or not exported:
        detail = "\n  ".join(problems[-15:]) or "(no warnings logged)"
        hint = ""
        if any("interline" in p.lower() for p in problems):
            hint = ("\nHint: the staff lines are too close together for Audiveris; "
                    "use a higher-resolution picture (a 300 DPI scan, or the original image "
                    "file instead of a screenshot).")
        raise EngineError(
            "Audiveris produced no MusicXML for %s (exit code %d).\n  %s%s\nFull log: %s"
            % (image, code, detail, hint, log_path))
    return exported


def transcribe(picture: Path, work: Path, engine: Engine, tessdata: Path, languages: List[str], status, *,
               java_mem: Optional[str] = None, pdf_dpi: int = 400, enlarge: bool = True) -> List[Path]:
    """A picture (or PDF) to MusicXML: low-resolution pictures are enlarged first (prepare.py).

    ``status`` takes ``report(percent, stage)`` and ``log(message)`` calls.
    """
    from . import prepare

    if enlarge:
        prepared = prepare.prepare(picture, work / "enlarged")
        if prepared:
            status.log("low resolution (%s)" % prepared.describe())
            picture = prepared.path
    status.report(5, "audiveris-start")
    return run_omr(engine, picture, work, tessdata, languages, java_mem, status.log, pdf_dpi,
                   on_log_line=OmrProgress(status.report))
