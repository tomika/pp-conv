"""Read embedded staff images from PDF chord sheets and place them in the lyrics."""
from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Optional, Tuple
from xml.etree import ElementTree as ET

from pic2chp_core import chordpro, geometry

from . import detect, pdfpages

CONVERTER = Path(__file__).resolve().parents[1] / "musicxml" / "convert.mjs"
MARKER = re.compile(r"^\{ppconv_score: (page-\d+-score-\d+)\}\n?", re.MULTILINE)


@dataclass(frozen=True)
class Excerpt:
    picture: Path
    box: Tuple[int, int, int, int]


def _has_staff(image) -> bool:
    """The printed image is tightly cropped, so use a horizontal projection of its ink."""
    import numpy as np

    gray = image.convert("L")
    # A stricter threshold isolates the rules when antialiasing and JPEG halos
    # would otherwise connect them to stems or thicken them beyond a staff line.
    for ink in (np.asarray(gray) < 180, detect._dark(gray)):
        rows = ink.mean(axis=1) >= 0.65
        padded = np.pad(rows, len(rows) // 2)
        if detect._column_hits(padded, len(padded)):
            return True
    return False


def find(pdf: Path, number: int, page, work: Path) -> List[Excerpt]:
    """Use Poppler's image bounds and crop the rendered page, respecting PDF clipping."""
    from PIL import ImageOps

    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="layout-", dir=work) as folder:
        layout = Path(folder) / "page"
        pdfpages._run(["pdftohtml", "-q", "-xml", "-noroundcoord", "-f", str(number), "-l", str(number),
                       str(pdf), str(layout)])
        info = ET.parse(layout.with_suffix(".xml")).find("page")
    if info is None:
        return []
    layout_width, layout_height = (float(info.attrib[key]) for key in ("width", "height"))
    if layout_width <= 0 or layout_height <= 0:
        raise ValueError("invalid PDF page dimensions")
    scale_x = page.width / layout_width
    scale_y = page.height / layout_height
    excerpts = []
    for image in info.findall("image"):
        x, y, w, h = (float(image.attrib[key]) for key in ("left", "top", "width", "height"))
        # Poppler reports signed dimensions for images with reversed axes.
        box = (max(0, round(min(x, x + w) * scale_x)), max(0, round(min(y, y + h) * scale_y)),
               min(page.width, round(max(x, x + w) * scale_x)), min(page.height, round(max(y, y + h) * scale_y)))
        width, height = box[2] - box[0], box[3] - box[1]
        if width < 40 or height < 15 or (width > 0.6 * page.width and height > 0.6 * page.height):
            continue
        if any(score.box == box for score in excerpts):
            continue
        crop = page.crop(box)
        if _has_staff(crop):
            picture = work / ("page-%02d-score-%02d.png" % (number, len(excerpts) + 1))
            ImageOps.expand(crop.convert("RGB"), border=max(12, crop.height // 3), fill="white").save(picture)
            excerpts.append(Excerpt(picture, box))
    return sorted(excerpts, key=lambda score: (score.box[1], score.box[0]))


def _is_chord_row(line: str) -> bool:
    directive = chordpro._DIRECTIVE.fullmatch(line)
    return directive[1] == "chord" if directive else bool(chordpro.grid_row(line, labeled=True))


def place(text: str, page, excerpts: List[Excerpt], region: pdfpages.Crop, lang: Optional[str], note) -> str:
    """Leave a marker between the rows bracketing each score, before ChordPro normalization."""
    x, y, w, h = region
    left, top, right, bottom = (round(x * page.width), round(y * page.height),
                                round((x + w) * page.width), round((y + h) * page.height))
    in_column = [score for score in excerpts if left <= (score.box[0] + score.box[2]) / 2 < right]
    if not in_column:
        return text

    image = page.crop((left, top, right, bottom)).convert("RGB")
    for score in excerpts:
        x1, y1, x2, y2 = score.box
        overlap = (max(left, x1) - left, max(top, y1) - top,
                   min(right, x2) - left, min(bottom, y2) - top)
        if overlap[0] < overlap[2] and overlap[1] < overlap[3]:
            image.paste("white", overlap)
    lines = text.splitlines()
    first = chordpro._DIRECTIVE.fullmatch(lines[0]) if lines else None
    # Page joining needs the title at the start to recognize a new song.
    first_insert = 1 if first and first[1] == "title" else 0
    candidates = []
    for line in lines:
        directive = chordpro._DIRECTIVE.fullmatch(line)
        if directive:
            candidates.append(directive[2] or "")
        else:
            lyric = chordpro._INLINE.sub("", line)
            candidates.append(lyric if geometry.fold(lyric) else line)
    rows = geometry.rows_of(geometry.ocr_words(image, lang)) if any(candidates) else []
    matches = geometry.match_rows(candidates, rows)
    markers = defaultdict(list)
    for score in in_column:
        # A score beside a chord row belongs after that row. A following heading
        # starts a new passage even when it sits immediately below the image.
        target = score.box[3] - top
        index = next((i for i, match in enumerate(matches)
                      if match is not None and (rows[match].y1 + rows[match].y2) / 2 > target), len(lines))
        while index > first_insert and not lines[index - 1].strip():
            index -= 1
        index = max(index, first_insert)
        if index > 0 and _is_chord_row(lines[index - 1]):
            while index < len(lines) and _is_chord_row(lines[index]):
                index += 1
        if not any(match is not None for match in matches):
            note("%s: could not align the score to text rows; appended to the column" % score.picture.stem)
        markers[index].append("{ppconv_score: %s}" % score.picture.stem)
    output = []
    for i, line in enumerate(lines):
        output.extend(markers[i])
        output.append(line)
    output.extend(markers[len(lines)])
    return "\n".join(output)


def to_abc(mxl: Path) -> Tuple[str, List[str]]:
    result = subprocess.run(["node", "--experimental-strip-types", str(CONVERTER), str(mxl)],
                            capture_output=True, encoding="utf-8", timeout=30)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "MusicXML to ABC conversion failed")
    data = json.loads(result.stdout)
    if not isinstance(data, dict):
        raise ValueError("invalid MusicXML converter output")
    abc, warnings = data.get("abc"), data.get("warnings")
    if not isinstance(abc, str) or not abc.strip() or not isinstance(warnings, list) or not all(
        isinstance(warning, str) for warning in warnings
    ):
        raise ValueError("invalid MusicXML converter output")
    if re.search(r"^\s*\{\s*(?:end_of_abc|new_song)\s*\}\s*$", abc, re.I | re.M):
        raise ValueError("unexpected ChordPro directive inside ABC notation")
    return abc.strip(), warnings
