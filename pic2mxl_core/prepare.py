"""Stage 0: make low-resolution pictures readable for Audiveris.

Audiveris measures the interline (distance between two staff lines) first. Below about
10 pixels it rejects the sheet ("too low interline value"); it works best around 20
pixels, which is what a 300 DPI scan gives. Screenshots of web pages are far below that
(4-9 pixels), and the browser's down-scaling also turns some staff lines into faint grey
rows that Audiveris' binarization drops, losing whole staves.

For such pictures pic2mxl estimates the interline itself and enlarges the picture to
about TARGET_INTERLINE (Lanczos). When the picture is a clean digital rendering (a
uniform background, unlike a scan or photo) it also binarizes it with a threshold just
below the background, so that the faint lines become solid.

Needs Pillow (the container image has it); without it pictures are passed unchanged.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

try:
    from PIL import Image
except ImportError:  # pragma: no cover - the container image always has Pillow
    Image = None  # type: ignore[assignment]

RASTER_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif")

LOW_INTERLINE = 12.0      # below this the picture is enlarged
TARGET_INTERLINE = 20.0   # what a 300 DPI scan of ordinary sheet music gives
MAX_FACTOR = 6.0
MAX_PIXELS = 40_000_000   # Audiveris' default 8 GB heap handles this comfortably
FAINT_INK = 19            # clean pictures: anything this much darker than the background is ink
CLEAN_SHARE = 0.5         # clean picture: at least half the pixels within +-2 of the background


@dataclass
class Prepared:
    path: Path
    interline: float      # estimated interline of the original, in pixels
    factor: float
    binarized: bool

    def describe(self) -> str:
        return "staff line spacing %.1f px, enlarged x%.1f%s" % (
            self.interline, self.factor, " and binarized" if self.binarized else "")


def available() -> bool:
    return Image is not None


def _gray(img: "Image.Image") -> "Image.Image":
    """Grey levels, with transparent areas (common in screenshots and exports) as white."""
    if img.mode == "P":
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA", "PA"):
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img.convert("RGBA"))
    return img.convert("L")


def background(gray: "Image.Image") -> Tuple[int, float, bool]:
    """(background level, share of pixels within +-2 of it, clean digital picture?)."""
    hist = gray.histogram()
    bg = max(range(128, 256), key=hist.__getitem__)
    share = sum(hist[max(0, bg - 2):bg + 3]) / float(gray.width * gray.height)
    return bg, share, bg >= 200 and share >= CLEAN_SHARE


def _ink_threshold(gray: "Image.Image", bg: int, clean: bool) -> int:
    if clean:
        return bg - FAINT_INK
    hist = gray.histogram()
    total, seen, ink = gray.width * gray.height, 0, 0
    for level, count in enumerate(hist):  # darkest 1 % of the pixels = ink level
        seen += count
        if seen >= total * 0.01:
            ink = level
            break
    return (bg + ink) // 2


def estimate_interline(gray: "Image.Image", threshold: int) -> Optional[float]:
    """Staff interline in pixels, or None when the picture shows no clear staff spacing.

    Like Audiveris: in every column, the distance from the start of one black run to the
    start of the next one; staff lines make the most frequent distance the interline.
    Sub-pixel spacing (typical for screenshots) is resolved by averaging the peak with
    its neighbours.
    """
    w, h = gray.size
    data = gray.tobytes()
    table = bytes(49 if v < threshold else 48 for v in range(256))  # b"1" ink, b"0" paper
    step = max(1, w // 600)
    distances: Counter = Counter()
    for x in range(0, w, step):
        column = data[x::w].translate(table)
        starts = [m.start() for m in re.finditer(b"1+", column)]
        distances.update(b - a for a, b in zip(starts, starts[1:]))
    candidates = [d for d in distances if 3 <= d <= h // 8]
    if not candidates:
        return None
    peak = max(candidates, key=distances.__getitem__)
    if distances[peak] < 40:
        return None
    near = {d: distances[d] for d in (peak - 1, peak, peak + 1)}
    return sum(d * c for d, c in near.items()) / float(sum(near.values()))


def prepare(src: Path, work_dir: Path) -> Optional[Prepared]:
    """Enlarge a low-resolution picture for OMR; None when `src` is fine as it is."""
    if Image is None or src.suffix.lower() not in RASTER_SUFFIXES:
        return None
    with Image.open(src) as img:
        if getattr(img, "n_frames", 1) > 1:
            return None  # multi-page TIFF/GIF: left to Audiveris
        gray = _gray(img)
    bg, _share, clean = background(gray)
    threshold = _ink_threshold(gray, bg, clean)
    interline = estimate_interline(gray, threshold)
    if interline is None or interline >= LOW_INTERLINE:
        return None
    factor = min(TARGET_INTERLINE / interline, MAX_FACTOR,
                 math.sqrt(MAX_PIXELS / float(gray.width * gray.height)))
    if factor < 1.2:
        return None
    big = gray.resize((round(gray.width * factor), round(gray.height * factor)), Image.LANCZOS)
    if clean:
        big = big.point(lambda v: 0 if v < threshold else 255)
    work_dir.mkdir(parents=True, exist_ok=True)
    # Same file name: Audiveris names the book (and the .mxl) after it.
    out = work_dir / (src.stem + ".png")
    big.save(out)
    return Prepared(out, interline, factor, clean)
