"""The switches of chord reading, described once.

pp-conv offers them over REST and builds its forms from them; each switch has a very short
label and description, and choices carry their own. A switch may be hidden unless other
switches have certain values (``when``), and a choice can be limited the same way (a
quantization that exists only for some models).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from . import models


@dataclass(frozen=True)
class Choice:
    value: str
    label: str
    description: str


@dataclass(frozen=True)
class Spec:
    id: str
    kind: str  # choice | flag | integer | number | text
    label: str
    description: str
    group: str
    default: Any = None
    choices: Sequence[Choice] = ()
    strict: bool = False  # only the static choices are accepted
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    when: Optional[Dict[str, List[str]]] = None
    advanced: bool = False

    def choices_values(self) -> List[str]:
        return [choice.value for choice in self.choices]


DEVICE_CHOICES = {
    "auto": Choice("auto", "Automatic", "GPU if found, else CPU"),
    "cpu": Choice("cpu", "CPU", "Slow, works everywhere"),
    "gpu": Choice("gpu", "Any GPU", "Fails when there is none"),
    "cuda": Choice("cuda", "NVIDIA CUDA", "NVIDIA graphics cards"),
    "vulkan": Choice("vulkan", "Vulkan", "Most graphics cards"),
    "metal": Choice("metal", "Apple Metal", "Apple graphics"),
    "hip": Choice("hip", "AMD ROCm", "AMD graphics cards"),
    "sycl": Choice("sycl", "Intel SYCL", "Intel graphics"),
    "opencl": Choice("opencl", "OpenCL", "Other graphics cards"),
}
QUANT_CHOICES = {
    "Q4_K_M": Choice("Q4_K_M", "Q4_K_M", "Small, a bit less exact"),
    "Q5_K_M": Choice("Q5_K_M", "Q5_K_M", "Medium size and accuracy"),
    "Q6_K": Choice("Q6_K", "Q6_K", "Large, close to original"),
    "Q8_0": Choice("Q8_0", "Q8_0", "Largest, most exact"),
}

SPECS = (
    Spec("model", "choice", "Model", "Vision model that reads the page", "Model"),
    Spec("quant", "choice", "Quantization", "Precision: size against quality", "Model"),
    Spec("hf", "text", "Hugging Face model", "Own GGUF repo, e.g. org/name:Q4_K_M", "Model", advanced=True),
    Spec("device", "choice", "Device", "Where the model runs", "Hardware", default="auto",
         strict=True, choices=tuple(DEVICE_CHOICES.values())),
    Spec("threads", "integer", "CPU threads", "Default: automatic", "Hardware", minimum=1, maximum=512),
    Spec("ctx", "integer", "Context size", "Tokens; more needs more memory", "Hardware",
         default=16384, minimum=2048, maximum=262144, advanced=True),
    Spec("mode", "choice", "Method", "How chords are placed", "Recognition", default="hybrid", strict=True,
         choices=(Choice("hybrid", "Measured", "Model reads, picture is measured"),
                  Choice("chordpro", "Direct", "Model writes ChordPro itself"),
                  Choice("overlay", "Columns", "Chord rows merged by column"),
                  Choice("boxes", "Boxes", "Chords placed by model boxes"))),
    Spec("rotate", "choice", "Page rotation", "Turn the page upright", "Recognition", default="auto", strict=True,
         choices=(Choice("auto", "Detect", "Find the orientation"), Choice("0", "None", "Already upright"),
                  Choice("90", "90°", "Turn clockwise"), Choice("180", "180°", "Turn upside down"),
                  Choice("270", "270°", "Turn counter-clockwise"))),
    Spec("lang", "text", "Text languages", "Tesseract codes, e.g. hun+eng", "Recognition"),
    Spec("no_reread", "flag", "Keep chord rows", "Do not re-read doubtful chord rows", "Recognition",
         default=False, when={"mode": ["hybrid"]}, advanced=True),
    Spec("ocr_reread", "flag", "LightOnOCR chord review", "Re-read doubtful printed chord strips",
         "Recognition", default=False, when={"model": ["visionpsy2-850m"], "mode": ["hybrid"]}, advanced=True),
    Spec("no_spell", "flag", "Keep model words", "Skip the dictionary correction", "Recognition",
         default=False, when={"mode": ["hybrid"]}, advanced=True),
    Spec("max_side", "integer", "Longest side", "Picture size sent to the model, px", "Picture",
         default=1792, minimum=256, maximum=8192, advanced=True),
    Spec("min_side", "integer", "Smaller pictures", "Enlarged to this size, px", "Picture",
         default=1100, minimum=0, maximum=8192, advanced=True),
    Spec("max_tokens", "integer", "Answer limit", "Longest answer, tokens", "Model",
         default=6000, minimum=256, maximum=65536, advanced=True),
    Spec("temperature", "number", "Temperature", "0 = most repeatable", "Model",
         default=0.0, minimum=0, maximum=2, advanced=True),
    Spec("offline", "flag", "Offline", "Never download models", "Downloads", default=False),
)
BY_ID = {spec.id: spec for spec in SPECS}


def _model_values(catalogue: Dict, installed: Dict[str, List[str]]) -> List[Dict]:
    return [{"value": name, "label": preset.get("label") or name, "description": preset.get("description") or "",
             "installed": bool(installed.get(name))}
            for name, preset in catalogue["models"].items()]


def _quant_values(catalogue: Dict) -> List[Dict]:
    owners: Dict[str, List[str]] = {}
    for name, preset in catalogue["models"].items():
        for quant in models.quantizations(preset):
            if quant:
                owners.setdefault(quant, []).append(name)
    known = [q for q in QUANT_CHOICES if q in owners] + sorted(q for q in owners if q not in QUANT_CHOICES)
    values = []
    for quant in known:
        choice = QUANT_CHOICES.get(quant) or Choice(quant, quant, "Other variant")
        entry = {"value": choice.value, "label": choice.label, "description": choice.description}
        if len(owners[quant]) < len(catalogue["models"]):
            entry["when"] = {"model": owners[quant]}
        values.append(entry)
    return values


def _device_values(backends: Optional[List[str]]) -> List[Dict]:
    keys = ["auto", "cpu", "gpu"] + [b for b in (backends or []) if b in DEVICE_CHOICES]
    return [{"value": c.value, "label": c.label, "description": c.description}
            for c in (DEVICE_CHOICES[key] for key in keys)]


def option_entries(catalogue: Dict, installed: Dict[str, List[str]], backends: Optional[List[str]]) -> List[Dict]:
    """Every switch with the values a client may choose: models with their installed state,
    quantizations with the models they exist for, the devices of the bundled GPU backends."""
    entries = []
    for spec in SPECS:
        entry: Dict[str, Any] = {"id": spec.id, "type": spec.kind, "label": spec.label,
                                 "description": spec.description, "group": spec.group}
        if spec.default is not None:
            entry["default"] = spec.default
        if spec.kind == "choice":
            if spec.id == "model":
                entry["values"] = _model_values(catalogue, installed)
            elif spec.id == "quant":
                entry["values"] = _quant_values(catalogue)
            elif spec.id == "device":
                entry["values"] = _device_values(backends)
            else:
                entry["values"] = [{"value": c.value, "label": c.label, "description": c.description}
                                   for c in spec.choices]
        if spec.minimum is not None:
            entry["min"] = spec.minimum
        if spec.maximum is not None:
            entry["max"] = spec.maximum
        if spec.when:
            entry["when"] = spec.when
        if spec.advanced:
            entry["advanced"] = True
        entries.append(entry)
    return entries
