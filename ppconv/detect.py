"""Which conversion a picture needs: sheet music (staves) or a song sheet (lyrics with chords).

Staff notation is recognised by its staves: five thin, equally spaced horizontal lines, with a
clearly larger gap above and below, running across a large part of the picture. Every sampled
pixel column is searched for such five-line patterns; patterns that continue from column to
column at nearly the same height (a photo may be slightly tilted) form a staff. Ruled paper
(many equal lines, no larger gap) and chord diagrams (short grids) do not form wide five-line
staves, and lyric text does not form five equal thin lines at all. Pictures lying on their
side are tried turned by 90 degrees as well. No model is involved: it takes a fraction of a
second. A PDF is judged by its first pages, rendered with Poppler (pdfpages.py).

Needs numpy and Pillow (both are in the image).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

ANALYSIS_SIDE = 2000  # a longer side is reduced to this (small pictures stay as they are:
                      # enlarging blurs the one-pixel staff lines of screenshots)
COLUMNS = 400  # sampled pixel columns across the picture
MIN_INTERLINE = 3.0
LINE_SHARE = 0.5  # a staff line is at most this thick, in interlines ...
MIN_LINE_RUN = 2.0  # ... or this many pixels (sub-pixel lines of small screenshots)
GAP_FACTOR = 1.6  # the gaps around a staff are at least this many interlines
TRACK_GAP = 0.12  # a staff may be hidden by notes and beams over this share of the width
MIN_COVERAGE = 0.3  # a staff runs across at least this share of the width
MIN_DENSITY = 0.2  # ... and is found in at least this share of the columns it spans
WIDE_STAFF = 0.5  # one staff alone counts when it is at least this wide
PDF_DETECT_DPI = 200  # a printed staff's lines are 10+ pixels apart at this resolution
PDF_DETECT_PAGES = 3  # a PDF with staves on one of its first pages is sheet music


def sniff(data: bytes) -> Optional[str]:
    """Recognise common file signatures before running a decoder."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data.startswith(b"%PDF-"):
        return ".pdf"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tiff"
    if data.startswith(b"BM"):
        return ".bmp"
    if data[:4] in (b"RIFF", b"RF64", b"BW64") and data[8:12] == b"WAVE":
        return ".wav"
    if data.startswith(b"fLaC"):
        return ".flac"
    if data[4:12] == b"ftypM4A ":
        return ".m4a"
    if data.startswith(b"ID3") or (len(data) >= 4 and data[0] == 0xff and data[1] & 0xe6 == 0xe2
                                   and data[1] & 0x18 != 0x08 and data[2] >> 4 not in (0, 15)
                                   and data[2] & 0x0c != 0x0c):
        return ".mp3"
    return None


@dataclass
class Verdict:
    kind: str  # "score" or "chords"
    staves: int = 0
    interline: Optional[float] = None
    turned: bool = False
    reason: str = ""
    widths: List[float] = field(default_factory=list)

    def public(self):
        return {"kind": self.kind, "staves": self.staves,
                "interline": round(self.interline, 1) if self.interline else None,
                "turned": self.turned, "reason": self.reason}


@dataclass
class _Track:
    x0: int
    x: int
    y: float
    interline: float
    hits: int = 1


def _dark(gray) -> "numpy.ndarray":
    """Ink pixels: a fixed threshold just under a clean digital background (faint grey staff
    lines of scaled screenshots stay ink), a local one for photos and scans."""
    import numpy as np
    from PIL import ImageFilter
    from pic2mxl_core import prepare

    pixels = np.asarray(gray, dtype=np.int16)
    if np.median(pixels) < 110:  # light ink on a dark background (dark-mode screenshots)
        pixels = 255 - pixels
        gray = gray.point(lambda v: 255 - v)
    level, _share, clean = prepare.background(gray)
    if clean:
        return pixels < prepare._ink_threshold(gray, level, True)
    radius = max(6, round(min(gray.size) / 60))
    local = np.asarray(gray.filter(ImageFilter.BoxBlur(radius)), dtype=np.int16)
    return pixels < np.minimum(local - 10, local * 0.88)


def _column_hits(column, height: int) -> List[Tuple[float, float]]:
    """(top line centre, interline) of every bounded five-line pattern in one pixel column."""
    import numpy as np

    edges = np.diff(np.concatenate(([0], column.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    if len(starts) < 5:
        return []
    centres = (starts + ends - 1) / 2.0
    lengths = ends - starts
    gaps = np.diff(centres)
    found = []
    for i in range(len(centres) - 4):
        four = gaps[i:i + 4]
        interline = float(four.mean())
        if interline < MIN_INTERLINE or interline > height / 12:
            continue
        if four.max() - four.min() > 0.2 * interline + 1.5:
            continue
        if lengths[i:i + 5].max() > max(MIN_LINE_RUN, LINE_SHARE * interline):
            continue
        before = gaps[i - 1] if i > 0 else np.inf
        after = gaps[i + 4] if i + 4 < len(gaps) else np.inf
        if before < GAP_FACTOR * interline or after < GAP_FACTOR * interline:
            continue
        found.append((float(centres[i]), interline))
    return found


def find_staves(dark) -> List[Tuple[float, float, float]]:
    """(width share, interline, top line height) of every staff in an ink mask."""
    height, width = dark.shape
    step = max(1, width // COLUMNS)
    tracks: List[_Track] = []
    finished: List[_Track] = []
    for x in range(0, width, step):
        for top, interline in _column_hits(dark[:, x], height):
            match = None
            for track in tracks:
                if (abs(top - track.y) <= max(2.0, 0.5 * track.interline)
                        and abs(interline - track.interline) <= 0.25 * track.interline):
                    match = track
                    break
            if match is None:
                tracks.append(_Track(x, x, top, interline))
            else:
                match.x, match.y, match.hits = x, top, match.hits + 1
                match.interline += (interline - match.interline) / match.hits
        gap = TRACK_GAP * width
        finished += [t for t in tracks if x - t.x > gap]
        tracks = [t for t in tracks if x - t.x <= gap]
    staves = []
    for track in finished + tracks:
        span = track.x - track.x0
        if span >= MIN_COVERAGE * width and track.hits >= MIN_DENSITY * (span / step + 1):
            staves.append((span / float(width), track.interline, track.y))
    return staves


def _music_appendix(dark, staves: List[Tuple[float, float, float]]) -> bool:
    """A chord sheet can have a short printed music example below its lyrics."""
    import numpy as np

    if not 1 <= len(staves) <= 3 or min(top for _, _, top in staves) < 0.65 * dark.shape[0]:
        return False
    # A title and credits alone do not form the body of a chord sheet. Look for many
    # separate rows of ink above the notation, starting below the header area.
    height, width = dark.shape
    before = dark[round(0.16 * height):round(min(top for _, _, top in staves) - 0.03 * height)]
    # A low-resolution score can have earlier staves that were too faint for the
    # five-line detector. Long horizontal marks above the excerpt veto this override.
    middle = before[:round(0.44 * height), round(0.42 * width):round(0.58 * width)]
    if (middle.mean(axis=1) > 0.75).sum() >= 3:
        return False
    has_text = before.sum(axis=1) > 0.025 * width
    edges = np.flatnonzero(np.diff(np.r_[False, has_text, False]))
    return sum(end - start >= 0.003 * height for start, end in zip(edges[::2], edges[1::2])) >= 8


def classify_image(image, *, pdf_page: bool = False) -> Verdict:
    """The verdict for a Pillow image (any mode)."""
    from PIL import Image, ImageOps
    from pic2mxl_core import prepare

    image = ImageOps.exif_transpose(image)
    gray = prepare._gray(image)
    scale = min(1.0, ANALYSIS_SIDE / float(max(gray.size)))
    if scale < 1:
        gray = gray.resize((max(1, round(gray.width * scale)), max(1, round(gray.height * scale))), Image.LANCZOS)
    dark = _dark(gray)
    best = None
    for turned, mask in ((False, dark), (True, dark.T)):
        staves = find_staves(mask)
        if best is None or len(staves) > len(best[1]):
            best = (turned, staves)
    turned, staves = best
    widths = sorted((round(s[0], 2) for s in staves), reverse=True)
    interline = sorted(s[1] for s in staves)[len(staves) // 2] / scale if staves else None
    if pdf_page and not turned and _music_appendix(dark, staves):
        return Verdict("chords", len(staves), interline, reason="lyrics above a short music excerpt", widths=widths)
    if len(staves) >= 2 or (staves and widths[0] >= WIDE_STAFF):
        reason = "sheet music: %d staff%s (line spacing %.0f px)%s" % (
            len(staves), "" if len(staves) == 1 else "s", interline, ", the picture lies on its side" if turned else "")
        return Verdict("score", len(staves), interline, turned, reason, widths)
    reason = "no staves found: a song sheet with chords" if not staves else \
        "only a short staff fragment: treated as a song sheet with chords"
    return Verdict("chords", len(staves), interline, turned, reason, widths)


def _printed_chord_pairs(text: str) -> bool:
    """Look for repeated chord-over-lyric pairs in a PDF with a few short staves."""
    from pic2chp_core import chordpro

    # Poppler can put a superscript chord suffix on the next extracted line.
    text = re.sub(r"(?<=[A-H#b])\r?\n(?=(?:m|m?\d{1,2}|maj\d{1,2})(?:\s|$))", "", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pairs = multiple = 0
    for chords, lyric in zip(lines, lines[1:]):
        if chordpro.grid_row(chords, labeled=True) and len(re.findall(r"\b[^\W\d_]{3,}\b", lyric)) >= 3:
            pairs += 1
            multiple += len(chords.split()) >= 2
    return pairs >= 6 and multiple >= 2


def classify_pdf(path: Path) -> Verdict:
    """A PDF is sheet music when one of its first pages has staves; it is rendered for that.

    Without a renderer, or when the renderer cannot read it, the PDF goes to Audiveris, which
    reads PDF files itself.
    """
    import tempfile

    from PIL import Image

    from . import pdfpages

    if not pdfpages.available():
        return Verdict("score", reason="PDF: no PDF renderer, so the sheet music engine reads it")
    try:
        with tempfile.TemporaryDirectory(prefix="pp-conv-detect-") as folder:
            pages = pdfpages.render(path, Path(folder), PDF_DETECT_DPI, 1, PDF_DETECT_PAGES)
            first: Optional[Verdict] = None
            for number, page in enumerate(pages, 1):
                with Image.open(page) as image:
                    image.load()
                    verdict = classify_image(image, pdf_page=True)
                if (verdict.kind == "score" and not verdict.turned and verdict.staves <= 3
                        and max(verdict.widths, default=1) < .75):
                    try:
                        text = pdfpages._run(["pdftotext", "-f", str(number), "-l", str(number),
                                              "-raw", str(path), "-"])
                    except pdfpages.PdfError:
                        text = ""
                    if _printed_chord_pairs(text):
                        verdict.kind = "chords"
                        verdict.reason = "printed chord and lyric rows around short music excerpts"
                verdict.reason = "PDF page %d: %s" % (number, verdict.reason)
                if verdict.kind == "score":
                    return verdict
                first = first or verdict
            assert first is not None  # render() returns at least one page
            return first
    except (pdfpages.PdfError, OSError, ValueError, MemoryError, Image.DecompressionBombError) as exc:
        return Verdict("score", reason="PDF not rendered (%s), so the sheet music engine reads it" % exc)


def classify(path: Path) -> Verdict:
    """The verdict for a picture file or a PDF."""
    if path.suffix.lower() == ".pdf":
        return classify_pdf(path)
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        return classify_image(image)
