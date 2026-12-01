"""Stage 0: make a picture readable for the recognizer.

* applies the EXIF orientation of photos;
* turns the page upright (0/90/180/270) with Tesseract's orientation detection (OSD),
  which only needs the script-independent ``osd`` model;
* enlarges small pictures (screenshots) and shrinks big photos, so the text height suits
  the vision model and the picture fits its image-token budget.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageOps


OSD_SIDE = 1600          # OSD runs on a copy of at most this size
OSD_MIN_CONFIDENCE = 1.5  # below this Tesseract is guessing (handwriting, few letters)


@dataclass
class Prepared:
    image: "Image.Image"
    notes: List[str] = field(default_factory=list)
    rotation: int = 0
    scale: float = 1.0


def detect_rotation(img: "Image.Image", tessdata: Optional[str] = None) -> Optional[tuple]:
    """-> (degrees to rotate clockwise, confidence) or None when OSD is unavailable/failed."""
    exe = shutil.which("tesseract")
    if not exe:
        return None
    probe = img.convert("L")
    probe.thumbnail((OSD_SIDE, OSD_SIDE), Image.LANCZOS)
    with tempfile.TemporaryDirectory(prefix="pic2chp-osd-") as tmp:
        path = Path(tmp) / "probe.png"
        probe.save(path)
        cmd = [exe, str(path), "-", "--psm", "0"]
        if tessdata:
            cmd += ["--tessdata-dir", tessdata]
        try:
            out = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            return None
    text = out.stdout + out.stderr
    rotate = re.search(r"^Rotate:\s*(\d+)", text, re.M)
    conf = re.search(r"^Orientation confidence:\s*([\d.]+)", text, re.M)
    if not rotate:
        return None
    return int(rotate.group(1)) % 360, float(conf.group(1)) if conf else 0.0


def choose_rotation(img: "Image.Image", notes: List[str], tessdata: Optional[str] = None,
                    lang: Optional[str] = None) -> int:
    """Clockwise rotation that makes the page upright.

    OSD proposes a rotation, but it is easily fooled (handwriting, few letters), so a
    rotation is only accepted when Tesseract really reads much more text that way than in
    the picture as it is. Unreadable pages (handwriting) therefore stay as they are.
    """
    from . import geometry

    if not geometry.available():
        found = detect_rotation(img, tessdata)
        return found[0] if found and found[1] >= 4 * OSD_MIN_CONFIDENCE else 0
    probe = img.copy()
    probe.thumbnail((OSD_SIDE, OSD_SIDE), Image.LANCZOS)

    def readable(degrees: int) -> float:
        turned = probe.rotate(-degrees, expand=True) if degrees else probe
        return geometry.reading_score(geometry.ocr_words(turned, lang))

    upright = readable(0)
    found = detect_rotation(img, tessdata)
    candidates = [found[0]] if found and found[0] else []
    if not candidates and upright < 40:
        candidates = [90, 270, 180]
    best, best_score = 0, upright
    for degrees in candidates:
        value = readable(degrees)
        if value > max(40.0, 1.6 * upright) and value > best_score:
            best, best_score = degrees, value
    if candidates and not best:
        notes.append("orientation: kept as is (rotating does not make it more readable)")
    return best


def upright(src: Path, *, rotate: str = "auto", tessdata: Optional[str] = None,
            lang: Optional[str] = None) -> Prepared:
    """Load a page and apply its orientation at the original resolution."""
    with Image.open(src) as original:
        img = ImageOps.exif_transpose(original)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(base, rgba)
    img = img.convert("RGB")
    result = Prepared(image=img)

    if rotate == "auto":
        result.rotation = choose_rotation(img, result.notes, tessdata, lang)
    else:
        result.rotation = int(rotate) % 360
    if result.rotation:
        # PIL rotates counter-clockwise
        result.image = result.image.rotate(-result.rotation, expand=True)
        result.notes.append(f"rotated {result.rotation} degrees clockwise")

    return result


def prepare(src: Path, *, rotate: str = "auto", max_side: int = 1792, min_side: int = 1100,
            tessdata: Optional[str] = None, lang: Optional[str] = None) -> Prepared:
    """``rotate``: "auto" or clockwise degrees ("0", "90", "180", "270")."""
    result = upright(src, rotate=rotate, tessdata=tessdata, lang=lang)
    width, height = result.image.size
    long_side = max(width, height)
    scale = 1.0
    if long_side > max_side:
        scale = max_side / long_side
    elif long_side < min_side:
        scale = min(3.0, min_side / long_side, max_side / long_side)
    if abs(scale - 1.0) > 0.02:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        result.image = result.image.resize(size, Image.LANCZOS)
        result.scale = scale
        result.notes.append(f"{'enlarged' if scale > 1 else 'reduced'} x{scale:.2f} to {size[0]}x{size[1]}")
    return result
