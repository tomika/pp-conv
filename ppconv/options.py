"""The conversion switches the service accepts, described once.

The chord switches are the table of the chord reading (``pic2chp_core.options.SPECS``); a few
service-only switches and the score (OMR) switches are added here. Every switch has an id, a type and very short English texts; the
capabilities document hands them to clients (the web page builds its forms from it).

A value of ``None`` (or an empty string) always means "not set": the saved default of the
service applies, else the built-in one.
"""
from __future__ import annotations

import argparse
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from pic2chp_core import models as chp_store
from pic2chp_core import options as chp_options
from pic2mxl_core import engine as mxl_engine

CHORD_OPERATIONS = ("chords", "chords-split")
SCORE_OPERATIONS = ("score",)
AUDIO_OPERATIONS = ("audio-song",)
ALL_OPERATIONS = CHORD_OPERATIONS + SCORE_OPERATIONS + AUDIO_OPERATIONS
DEFAULT_WHISPER_MODEL = "large-v3-turbo"
# Switches that decide how llama-server runs: a different value loads the model again.
SERVER_SCOPE = {"model", "quant", "hf", "device", "threads", "ctx", "server_args"}

LANG_CODES = re.compile(r"^[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*$")
HF_REPO = re.compile(r"^[\w.-]+/[\w.-]+(?::[\w.-]+)?$")
JAVA_MEMORY = re.compile(r"^[1-9][0-9]{0,5}[mMgG]$")


class OptionError(ValueError):
    pass


@dataclass(frozen=True)
class Option:
    id: str
    kind: str  # choice | flag | integer | number | text
    label: str
    description: str
    group: str
    operations: Sequence[str]
    default: Any = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    values: Optional[Sequence[str]] = None  # fixed choices (None: from the catalogue)
    advanced: bool = False
    multiline: bool = False
    max_length: int = 300
    check: Optional[Callable[[str], Optional[str]]] = None  # returns an error message
    when: Optional[Dict[str, List[str]]] = None
    request_only: bool = False

    @property
    def scope(self) -> str:
        return "server" if self.id in SERVER_SCOPE else "job"


def _check_lang(value: str) -> Optional[str]:
    return None if LANG_CODES.match(value) else "Tesseract language codes joined by +, e.g. hun+eng"


def _check_omr_lang(value: str) -> Optional[str]:
    try:
        mxl_engine.parse_languages(value)
    except mxl_engine.EngineError as exc:
        return str(exc)
    return None


def _check_hf(value: str) -> Optional[str]:
    return None if HF_REPO.match(value) else "a Hugging Face repository like org/name or org/name:Q4_K_M"


def _check_java(value: str) -> Optional[str]:
    return None if JAVA_MEMORY.match(value) else "a size like 2g or 1536m"


def _check_server_args(value: str) -> Optional[str]:
    try:
        shlex.split(value)
    except ValueError as exc:
        return "cannot be split into arguments: %s" % exc
    return None


TEXT_CHECKS = {"lang": _check_lang, "hf": _check_hf}


def _chord_options() -> List[Option]:
    found = []
    for spec in chp_options.SPECS:
        values = spec.choices_values() if spec.strict else None
        operations = CHORD_OPERATIONS + ("audio-song",) if spec.id == "offline" else CHORD_OPERATIONS
        found.append(Option(spec.id, spec.kind, spec.label, spec.description, spec.group, operations,
                            default=spec.default, minimum=spec.minimum, maximum=spec.maximum, values=values,
                            advanced=spec.advanced, check=TEXT_CHECKS.get(spec.id), when=spec.when))
    found += [
        Option("pdf_layout", "choice", "PDF song sheet layout", "Read a two-column song from left to right",
               "Picture", CHORD_OPERATIONS, default="auto", values=("auto", "page", "two-columns"), advanced=True),
        Option("prompt", "text", "Prompt", "Replaces the built-in prompt", "Model", CHORD_OPERATIONS,
               advanced=True, multiline=True, max_length=20000),
        Option("server_args", "text", "Server arguments", "Extra llama-server arguments", "Hardware",
               CHORD_OPERATIONS, advanced=True, max_length=2000, check=_check_server_args),
    ]
    return found


SCORE_OPTIONS = [
    Option("omr_lang", "text", "Text languages", "OCR of titles and lyrics, e.g. eng+hun", "Recognition",
           SCORE_OPERATIONS, check=_check_omr_lang),
    Option("no_enlarge", "flag", "Keep resolution", "Do not enlarge small pictures", "Picture", SCORE_OPERATIONS),
    Option("pdf_dpi", "integer", "PDF resolution", "PDF pages are rendered at this DPI", "Picture",
           SCORE_OPERATIONS, default=400, minimum=72, maximum=1200, advanced=True),
    Option("java_mem", "text", "Java memory", "Audiveris heap limit, e.g. 4g", "Hardware", SCORE_OPERATIONS,
           advanced=True, check=_check_java),
]
AUDIO_OPTIONS = [
    Option("audio_lyrics", "text", "Lyrics", "Paste plain lyrics or timestamped LRC text",
           "Audio", AUDIO_OPERATIONS, multiline=True, max_length=40000, request_only=True),
    Option("audio_whisper_model", "choice", "Whisper model", "Model for singing transcription",
           "Audio", ("audio-song",), default=DEFAULT_WHISPER_MODEL),
    Option("audio_whisper_device", "choice", "Whisper device", "Auto: GPU if enough of its memory is free",
           "Audio", ("audio-song",), default="auto", values=("auto", "gpu", "cpu")),
    Option("audio_language", "text", "Singing language", "Whisper language code, e.g. hu, en or auto",
           "Audio", ("audio-song",), default="hu",
           check=lambda value: None if re.fullmatch(r"(?:auto|[a-z]{2,3})", value) else "use a Whisper language code"),
    Option("audio_chord_system", "choice", "Chord notation", "G uses H and B, S uses B and Bb",
           "Audio", ("audio-song",), default="G", values=("G", "S")),
    Option("audio_time", "choice", "Time signature", "Estimate or specify the time signature",
           "Audio", ("audio-song",), default="auto", values=("auto", "3/4", "4/4"), advanced=True),
    Option("audio_title", "text", "Title", "Override the title from the audio file",
           "Audio", ("audio-song",), request_only=True, advanced=True),
    Option("audio_composer", "text", "Composer", "Override the composer from the audio file",
           "Audio", ("audio-song",), request_only=True, advanced=True),
    Option("audio_vocal_filter", "flag", "Separate singing", "Transcribe the full HTDemucs vocal track",
           "Audio", ("audio-song",), default=False),
    Option("audio_lyric_review", "flag", "Review lyrics with Qwen", "Compare uncertain readings using Qwen3.5 9B Q8",
           "Audio", ("audio-song",), default=False),
]
COMMON_OPTIONS = [
    Option("keep", "flag", "Keep files", "Keep the intermediate files", "Diagnostics", ALL_OPERATIONS,
           advanced=True),
]
OPTIONS: List[Option] = _chord_options() + SCORE_OPTIONS + AUDIO_OPTIONS + COMMON_OPTIONS
BY_ID: Dict[str, Option] = {option.id: option for option in OPTIONS}
BUILTIN_DEFAULTS: Dict[str, Any] = {option.id: option.default for option in OPTIONS}


def whisper_models(catalogue: Mapping) -> Mapping:
    audio = catalogue.get("audio", {})
    if "name" in audio:  # Older custom catalogues pinned only Large v3 Turbo.
        return {DEFAULT_WHISPER_MODEL: dict(audio, label="Large v3 Turbo Q5_0", dtw="large.v3.turbo")}
    return audio.get("models", {})


def _choices(option: Option, catalogue: Mapping) -> Optional[Iterable[str]]:
    if option.values is not None:
        return option.values
    if option.id == "model":
        return catalogue["models"].keys()
    if option.id == "quant":
        return {quant for preset in catalogue["models"].values() for quant in chp_store.quantizations(preset) if quant}
    if option.id == "audio_whisper_model":
        return whisper_models(catalogue).keys()
    return None


def _boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("1", "true", "yes", "on"):
        return True
    if isinstance(value, str) and value.strip().lower() in ("0", "false", "no", "off"):
        return False
    raise OptionError("expected true or false")


def _number(option: Option, value: Any) -> Any:
    if isinstance(value, bool):
        raise OptionError("expected a number")
    try:
        number = float(value) if not isinstance(value, (int, float)) else value
    except (TypeError, ValueError):
        raise OptionError("expected a number") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise OptionError("expected a number")
    if option.kind == "integer":
        if float(number) != int(number):
            raise OptionError("expected a whole number")
        number = int(number)
    else:
        number = float(number)
    if option.minimum is not None and number < option.minimum:
        raise OptionError("at least %g" % option.minimum)
    if option.maximum is not None and number > option.maximum:
        raise OptionError("at most %g" % option.maximum)
    return number


def coerce(option: Option, value: Any, catalogue: Mapping) -> Any:
    """The checked value of one switch, or OptionError."""
    if option.kind == "flag":
        return _boolean(value)
    if option.kind in ("integer", "number"):
        return _number(option, value)
    if not isinstance(value, str):
        raise OptionError("expected text")
    if len(value) > option.max_length or "\x00" in value:
        raise OptionError("too long or not text")
    if option.kind == "choice":
        allowed = _choices(option, catalogue)
        if allowed is not None and value not in allowed:
            raise OptionError("one of %s" % ", ".join(sorted(allowed)))
        return value
    value = value if option.multiline else value.strip()
    if option.check and value:
        message = option.check(value)
        if message:
            raise OptionError(message)
    return value


def normalize(values: Any, catalogue: Mapping, operation: Optional[str] = None) -> Dict[str, Any]:
    """Check a client's switches. Unset ones are kept as None; switches of another operation fail."""
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise OptionError("options must be a JSON object")
    errors, clean = [], {}
    for key, value in values.items():
        option = BY_ID.get(key)
        if option is None:
            errors.append("unknown option %r" % key)
            continue
        if option.request_only and operation is None:
            errors.append("%s must be sent with operation %s" % (key, ", ".join(option.operations)))
            continue
        if operation and operation != "auto" and operation not in option.operations:
            errors.append("%s does not apply to the %s operation" % (key, operation))
            continue
        if value is None or (isinstance(value, str) and not value.strip() and option.kind != "flag"):
            clean[key] = None
            continue
        try:
            clean[key] = coerce(option, value, catalogue)
        except OptionError as exc:
            errors.append("%s: %s" % (key, exc))
    if errors:
        raise OptionError("; ".join(errors))
    return clean


def effective(saved: Mapping[str, Any], request: Mapping[str, Any], operation: str) -> Dict[str, Any]:
    """Built-in defaults, overridden by the saved defaults, overridden by the request."""
    result = {}
    for option in OPTIONS:
        if operation not in option.operations:
            continue
        value = option.default
        if not option.request_only and saved.get(option.id) is not None:
            value = saved[option.id]
        if request.get(option.id) is not None:
            value = request[option.id]
        result[option.id] = value
    return result


def chord_args(values: Mapping[str, Any], operation: str, models_dir: str,
               prompt_file: Optional[Path] = None, keep: Optional[Path] = None) -> argparse.Namespace:
    """The settings of the chord reading (pic2chp_core.pipeline) for a set of effective switch values."""
    args = argparse.Namespace(**{spec.id: spec.default for spec in chp_options.SPECS})
    for spec in chp_options.SPECS:
        value = values.get(spec.id)
        if value is not None:
            setattr(args, spec.id, value)
    args.operation = operation
    args.models_dir = models_dir
    args.server_arg = shlex.split(values.get("server_args") or "")
    args.prompt_file = str(prompt_file) if prompt_file else None
    args.keep = str(keep) if keep else None
    args.gguf = None
    args.mmproj = None
    return args


def describe(catalogue: Mapping, installed: Mapping[str, List[str]], backends: Optional[List[str]]) -> List[Dict]:
    """The switches for the capabilities document, with the values a client may choose."""
    chord = {entry["id"]: entry for entry in chp_options.option_entries(catalogue, installed, backends)}
    result = []
    for option in OPTIONS:
        entry = dict(chord.get(option.id) or {
            "id": option.id, "type": option.kind, "label": option.label,
            "description": option.description, "group": option.group})
        if option.default is not None:
            entry["default"] = option.default
        if option.minimum is not None:
            entry["min"] = option.minimum
        if option.maximum is not None:
            entry["max"] = option.maximum
        if option.advanced:
            entry["advanced"] = True
        if option.multiline:
            entry["multiline"] = True
        if option.when:
            entry["when"] = option.when
        if option.values and "values" not in entry:
            entry["values"] = [{"value": value, "label": value.replace("-", " ").capitalize()}
                               for value in option.values]
        if option.id == "audio_whisper_device":
            entry["values"] = [{"value": value, "label": label}
                               for value, label in (("auto", "Auto"), ("gpu", "GPU"), ("cpu", "CPU"))]
        if option.id == "audio_whisper_model":
            entry["values"] = [{"value": name, "label": model["label"],
                                "description": (f"{model['size'] / 1e9:.2f} GB" if model["size"] >= 1e9
                                                else f"{model['size'] / 1e6:.0f} MB")}
                               for name, model in whisper_models(catalogue).items()]
        entry["operations"] = ["auto", *option.operations]
        if option.request_only:
            entry["requestOnly"] = True
        entry["scope"] = option.scope
        result.append(entry)
    return result
