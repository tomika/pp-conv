"""The "ruler": measures in the picture where each chord stands above its lyric line.

Vision models read song sheets well but cannot say reliably *where* a chord stands. So the
model only reads (a chord row, then a lyric row), and this module measures:

1. Tesseract (native, with word boxes) finds the lyric rows of the picture. Its text may
   be poor: it is only matched fuzzily against the rows the model read.
2. In the band above a matched lyric row, the chord symbols are located as ink blobs. The
   model already told how many chords the row has, so the blobs are cut into that many
   tokens at the widest gaps: no OCR is needed for the chords themselves.
3. Each chord goes to the lyric character below its left edge, snapped to the nearest
   syllable start.

Rows that cannot be matched (handwriting) keep the columns the model wrote.
"""
from __future__ import annotations

import csv
import difflib
import io
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from . import chordpro, llm
from .layout import _char_width, syllable_starts

try:
    import numpy as np
except ImportError:  # pragma: no cover - the image has numpy
    np = None

OCR_LONG_SIDE = 2600   # Tesseract works on a copy enlarged up to this (at most x2)
MIN_MATCH = 0.55       # share of a lyric row's letters that must be found in an OCR row


@dataclass
class Word:
    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    line: Tuple[int, int, int] = (0, 0, 0)


@dataclass
class Row:
    words: List[Word]
    x1: float = 0
    y1: float = 0
    x2: float = 0
    y2: float = 0
    text: str = ""
    norm: str = ""
    xs: List[float] = field(default_factory=list)  # left edge of every char of text, + end

    def finish(self) -> "Row":
        self.words.sort(key=lambda w: w.x1)
        self.x1 = min(w.x1 for w in self.words)
        self.x2 = max(w.x2 for w in self.words)
        self.y1 = min(w.y1 for w in self.words)
        self.y2 = max(w.y2 for w in self.words)
        text = ""
        xs: List[float] = []
        for k, word in enumerate(self.words):
            if k:
                text += " "
                xs.append(self.words[k - 1].x2)
            weights = [_char_width(ch) for ch in word.text]
            total = sum(weights) or 1.0
            run = 0.0
            for weight in weights:
                xs.append(word.x1 + (word.x2 - word.x1) * run / total)
                run += weight
            text += word.text
        xs.append(self.x2)
        self.text, self.xs, self.norm = text, xs, fold(text)
        return self

    @property
    def height(self) -> float:
        heights = sorted(w.y2 - w.y1 for w in self.words)
        return max(4.0, heights[len(heights) // 2])


def fold(text: str) -> str:
    """Letters and digits only, lower case, without diacritics: for fuzzy matching."""
    plain = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in plain if ch.isalnum())


def fold_keep(text: str) -> str:
    """Same length as ``text``: lower case, diacritics removed, the rest kept."""
    out = []
    for ch in text:
        base = unicodedata.normalize("NFD", ch.lower())[0]
        out.append(base if len(base) == 1 else ch)
    return "".join(out)


# --------------------------------------------------------------------------------------
# Tesseract
# --------------------------------------------------------------------------------------


def available() -> bool:
    return bool(shutil.which("tesseract")) and np is not None


def installed_languages() -> List[str]:
    exe = shutil.which("tesseract")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--list-langs"], capture_output=True,
                             encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in out.stdout.splitlines()[1:] if line.strip() and line.strip() != "osd"]


def ocr_words(image, lang: Optional[str] = None, psm: int = 3) -> List[Word]:
    """Word boxes in the coordinates of ``image``."""
    exe = shutil.which("tesseract")
    if not exe:
        return []
    if not lang:
        have = installed_languages()
        lang = "+".join(code for code in ("hun", "eng") if code in have) or (have[0] if have else "eng")
    from PIL import Image
    width, height = image.size
    scale = max(1.0, min(2.0, OCR_LONG_SIDE / max(width, height)))
    work = image.convert("L")
    if scale > 1.05:
        work = work.resize((round(width * scale), round(height * scale)), Image.LANCZOS)
    else:
        scale = 1.0
    with tempfile.TemporaryDirectory(prefix="pic2chp-ocr-") as tmp:
        path = Path(tmp) / "page.png"
        work.save(path)
        try:
            out = subprocess.run([exe, str(path), "-", "-l", lang, "--psm", str(psm), "tsv"],
                                 capture_output=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired):
            return []
    text = out.stdout.decode("utf-8", "replace")
    words: List[Word] = []
    reader = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    for cells in reader:
        if len(cells) < 12 or cells[0] != "5":
            continue
        value = cells[11].strip()
        if not value:
            continue
        try:
            left, top, w, h = (float(v) / scale for v in cells[6:10])
            conf = float(cells[10])
        except ValueError:
            continue
        words.append(Word(value, left, top, left + w, top + h, conf,
                          (int(cells[2]), int(cells[3]), int(cells[4]))))
    return words


def rows_of(words: Sequence[Word]) -> List[Row]:
    """Physical text rows: Tesseract's lines, merged when they lie side by side."""
    by_line: Dict[Tuple[int, int, int], List[Word]] = {}
    for word in words:
        by_line.setdefault(word.line, []).append(word)
    rows = [Row(list(group)).finish() for group in by_line.values()]
    rows.sort(key=lambda r: (r.y1 + r.y2) / 2)
    merged: List[Row] = []
    for row in rows:
        target = None
        for other in merged[-4:]:
            overlap = min(row.y2, other.y2) - max(row.y1, other.y1)
            apart = row.x1 > other.x2 or other.x1 > row.x2
            if apart and overlap > 0.6 * min(row.y2 - row.y1, other.y2 - other.y1):
                target = other
        if target is not None:
            target.words.extend(row.words)
            target.finish()
        else:
            merged.append(row)
    merged.sort(key=lambda r: (r.y1 + r.y2) / 2)
    return merged


def reading_score(words: Sequence[Word]) -> float:
    """How much confidently read text there is: to compare the four orientations."""
    return sum(len(w.text) * w.conf / 100.0 for w in words if w.conf >= 60 and len(w.text) >= 3)


# --------------------------------------------------------------------------------------
# Matching the model's lyric rows to the OCR rows
# --------------------------------------------------------------------------------------


def _similarity(model_norm: str, row_norm: str) -> float:
    if not model_norm or not row_norm:
        return 0.0
    matcher = difflib.SequenceMatcher(None, row_norm, model_norm, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(model_norm)


def match_rows(lyrics: Sequence[str], rows: Sequence[Row]) -> List[Optional[int]]:
    """Best order-preserving assignment of lyric rows to OCR rows (None = unmatched)."""
    n, m = len(lyrics), len(rows)
    norms = [fold(text) for text in lyrics]
    sim = [[0.0] * m for _ in range(n)]
    for i in range(n):
        if len(norms[i]) < 3:
            continue
        for j in range(m):
            # cheap bound first: the letters in common cannot exceed the shorter string
            if len(rows[j].norm) < len(norms[i]) * MIN_MATCH:
                continue
            value = _similarity(norms[i], rows[j].norm)
            if value >= MIN_MATCH:
                sim[i][j] = value * len(norms[i])
    # best[i][j]: best total using lyric rows < i and OCR rows < j
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best[i][j] = max(best[i - 1][j], best[i][j - 1],
                             best[i - 1][j - 1] + sim[i - 1][j - 1] if sim[i - 1][j - 1] else 0.0)
    result: List[Optional[int]] = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        if sim[i - 1][j - 1] and best[i][j] == best[i - 1][j - 1] + sim[i - 1][j - 1]:
            result[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return result


def char_positions(lyric: str, row: Row) -> Optional[List[float]]:
    """x of the left edge of every character of ``lyric`` (+ the end), from the OCR row."""
    a, b = fold_keep(row.text), fold_keep(lyric)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    known: Dict[int, float] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            known[block.b + k] = row.xs[block.a + k]
            known.setdefault(block.b + k + 1, row.xs[block.a + k + 1])
    anchors = sorted(k for k in known if b[k:k + 1].strip() or k == len(b))
    if len(anchors) < 2:
        return None
    xs: List[float] = [0.0] * (len(lyric) + 1)
    first, last = anchors[0], anchors[-1]
    mean = (known[last] - known[first]) / max(1, last - first)
    for k in range(len(lyric) + 1):
        if k in known and (k in anchors):
            xs[k] = known[k]
        elif k < first:
            xs[k] = known[first] - (first - k) * mean
        elif k > last:
            xs[k] = known[last] + (k - last) * mean
        else:
            lo = max(q for q in anchors if q < k)
            hi = min(q for q in anchors if q > k)
            xs[k] = known[lo] + (known[hi] - known[lo]) * (k - lo) / (hi - lo)
    for k in range(1, len(xs)):  # keep it monotonic
        xs[k] = max(xs[k], xs[k - 1])
    return xs


# --------------------------------------------------------------------------------------
# Chord symbols as ink blobs above a lyric row
# --------------------------------------------------------------------------------------


def _fit_top(row: Row) -> Tuple[float, float]:
    """Least-squares line through the baselines of the row's words: y = a*x + b (bottoms
    are steadier than tops, which jump with capitals and accents)."""
    pts = [((w.x1 + w.x2) / 2, w.y2) for w in row.words if len(w.text) >= 2] or \
          [((w.x1 + w.x2) / 2, w.y2) for w in row.words]
    if len(pts) < 2 or (max(p[0] for p in pts) - min(p[0] for p in pts)) < row.height * 4:
        return 0.0, sum(p[1] for p in pts) / len(pts)
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    var = sum((p[0] - mx) ** 2 for p in pts)
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / var if var else 0.0
    slope = max(-0.12, min(0.12, slope))
    return slope, my - slope * mx


def baseline(row: Row) -> Tuple[float, float]:
    """y = a*x + b of the row's baseline: the median word bottom, so that words with
    descenders (g, j, p, y, commas) do not pull it down."""
    slope, _ = _fit_top(row)
    bottoms = sorted(w.y2 - slope * (w.x1 + w.x2) / 2 for w in row.words)
    return slope, bottoms[(len(bottoms) - 1) // 2]


def chord_blobs(pixels, row: Row, count: int, ceiling: Optional[Row],
                x_from: Optional[float] = None, x_to: Optional[float] = None,
                letters: int = 0, info: Optional[dict] = None,
                names: Optional[Sequence[str]] = None) -> List[Tuple[float, float]]:
    """(x1, x2) of ``count`` chord symbols in the band above ``row``; [] when not found.

    ``pixels``: H x W x 3 uint8 array. ``ceiling``: y of the bottom of the lyric row above
    (the band never reaches higher), or None.
    """
    if np is None or count <= 0:
        return []
    height_px, width_px = pixels.shape[:2]
    h = row.height
    slope, intercept = _fit_top(row)
    x_lo = int(max(0, (row.x1 if x_from is None else x_from) - 2.0 * h))
    x_hi = int(min(width_px, (row.x2 if x_to is None else x_to) + 14.0 * h))
    if x_hi - x_lo < 4:
        return []
    columns = np.arange(x_lo, x_hi)
    # The band ends just above the tops of the lyric words (their upper envelope, parallel
    # to the baseline) and is two line heights tall.
    tops = sorted(w.y1 - slope * (w.x1 + w.x2) / 2 for w in row.words)
    envelope = tops[int(0.15 * (len(tops) - 1))]
    band_bottom = slope * columns + envelope - 0.06 * h
    band_top = band_bottom - 2.0 * h
    if ceiling is not None:
        above_slope, above_base = baseline(ceiling)
        band_top = np.maximum(band_top, above_slope * columns + above_base + 0.08 * ceiling.height)
    y_min = int(max(0, np.floor(band_top.min())))
    y_max = int(min(height_px, np.ceil(band_bottom.max())))
    if y_max - y_min < max(3, int(0.3 * h)):
        return []
    region = pixels[y_min:y_max, x_lo:x_hi].astype(np.int16)
    ys = np.arange(y_min, y_max)[:, None]
    inside = (ys >= band_top[None, :]) & (ys < band_bottom[None, :])
    # ink = far from the local paper colour (works for dark-on-light and light-on-dark)
    paper = np.median(region.reshape(-1, 3), axis=0)
    distance = np.abs(region - paper[None, None, :]).max(axis=2)
    spread = float(np.percentile(distance, 99.5))
    if spread < 28:
        if info is not None:
            info["glyphs"] = 0
        return []
    ink = (distance > max(24.0, spread * 0.45)) & inside
    per_column = ink.sum(axis=0)
    on = per_column >= max(1, int(0.06 * h))
    # glyph runs along x
    runs: List[List[int]] = []
    start = None
    for k, flag in enumerate(on):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            runs.append([start, k])
            start = None
    if start is not None:
        runs.append([start, len(on)])
    # drop specks: a real letter is tall enough
    glyphs: List[List[int]] = []
    ink_top, ink_bottom = y_max, y_min
    for a, b in runs:
        rows_with_ink = np.where(ink[:, a:b].any(axis=1))[0]
        if not len(rows_with_ink):
            continue
        extent = rows_with_ink[-1] - rows_with_ink[0] + 1
        # Ink that sticks into the band from its edge is a descender of the row above or
        # an accent of the lyric row below, unless it is as tall as a letter.
        at_top = rows_with_ink[0] <= band_top[a:b].max() - y_min + 1
        at_bottom = rows_with_ink[-1] >= band_bottom[a:b].min() - y_min - 2
        if extent >= (0.62 if at_top or at_bottom else 0.38) * h:
            glyphs.append([a, b])
            ink_top = min(ink_top, y_min + int(rows_with_ink[0]))
            ink_bottom = max(ink_bottom, y_min + int(rows_with_ink[-1]) + 1)
    if info is not None:
        info["glyphs"] = len(glyphs)
        if glyphs:
            # chord symbols as they appear: letters closer than half a line height belong
            # to one symbol
            info["clusters"] = 1 + sum(1 for k in range(len(glyphs) - 1)
                                       if glyphs[k + 1][0] - glyphs[k][1] >= 0.45 * h)
            info["box"] = (x_lo + glyphs[0][0], y_min, x_lo + glyphs[-1][1], y_max)
            info["ink_box"] = (x_lo + glyphs[0][0], ink_top, x_lo + glyphs[-1][1], ink_bottom)
    if len(glyphs) < count:
        return []
    if letters and len(glyphs) > 2.5 * letters + 3:
        return []  # far more ink than these chords: a text line, not a chord row
    gap = [glyphs[k + 1][0] - glyphs[k][1] for k in range(len(glyphs) - 1)]
    widest = sorted(range(len(gap)), key=lambda k: gap[k], reverse=True)[:count - 1]
    cuts = sorted(widest)
    if names and len(names) == count and count > 1:
        # Cut the letters into `count` symbols so that every symbol is about as wide as
        # its name is long and the cuts fall into wide gaps. (Cutting at the widest gaps
        # alone fails where "Am7 Dm7" stand closer than the letters of a spaced "G m7".)
        lengths = [max(1.0, len(name) - 0.5 * name.count("/")) for name in names]
        ink = (glyphs[-1][1] - glyphs[0][0]) - sum(gap[k] for k in widest)
        unit = max(1.0, ink / sum(lengths))                       # width of one letter
        n = len(glyphs)
        best = [[float("inf")] * n for _ in range(count)]
        back = [[0] * n for _ in range(count)]
        for b in range(n):
            best[0][b] = ((glyphs[b][1] - glyphs[0][0]) / unit - lengths[0]) ** 2
        for i in range(1, count):
            for b in range(i, n):
                for a in range(i, b + 1):                         # symbol i = glyphs a..b
                    before = gap[a - 1] / unit
                    value = best[i - 1][a - 1] + ((glyphs[b][1] - glyphs[a][0]) / unit - lengths[i]) ** 2 \
                        + 6.0 * max(0.0, 0.5 - before) ** 2 - 0.15 * min(before, 4.0)
                    if value < best[i][b]:
                        best[i][b], back[i][b] = value, a
        cuts = []
        b = n - 1
        for i in range(count - 1, 0, -1):
            a = back[i][b]
            cuts.append(a - 1)
            b = a - 1
        cuts.reverse()
    if cuts and min(gap[k] for k in cuts) < 0.1 * h:
        return []  # the chords are not separable: the count does not fit the ink
    tokens: List[Tuple[float, float]] = []
    first = 0
    for cut in cuts + [len(glyphs) - 1]:
        tokens.append((x_lo + glyphs[first][0], x_lo + glyphs[cut][1]))
        first = cut + 1
    return tokens


# --------------------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------------------


def insert_chords(lyric: str, names: Sequence[str], spots: Sequence[Tuple[float, float]],
                  xs: Sequence[float]) -> str:
    starts = syllable_starts(lyric)
    letters = sum(1 for ch in lyric if not ch.isspace())
    char = (xs[-1] - xs[0]) / max(1, len(lyric))
    if letters:
        # width of a letter without the wide gaps of sheets with several phrases per line
        widths = sorted(xs[k + 1] - xs[k] for k in range(len(lyric)) if not lyric[k].isspace())
        char = max(1.0, widths[len(widths) // 2])
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", lyric)]
    inserts: List[Tuple[int, int, str]] = []
    tail: List[str] = []
    for index, (name, (x1, _x2)) in enumerate(zip(names, spots)):
        if x1 > xs[-1] - 0.4 * char:
            tail.append(bracket(name))
            continue
        text = bracket(name)
        # a chord standing in a wide gap between two phrases belongs to neither word
        in_gap = False
        for (_, end), (start, _) in zip(words, words[1:]):
            if xs[start] - xs[end] > 3.5 * char and xs[end] + 0.3 * char < x1 < xs[start] - 1.2 * char:
                inserts.append((start, index, text + " "))
                in_gap = True
                break
        if in_gap:
            continue
        offset = min(range(len(lyric) + 1), key=lambda k: abs(xs[k] - x1))
        if starts:
            offset = min(starts, key=lambda s: (abs(xs[s] - x1), s))
        inserts.append((offset, index, text))
    out = lyric
    for offset, _index, text in sorted(inserts, key=lambda item: (-item[0], -item[1])):
        out = out[:offset] + text + out[offset:]
    if tail:
        out = out.rstrip() + " " + " ".join(tail)
    return out


_RUN_TOGETHER = re.compile(r"^[A-H]{2,4}$")


def bracket(name: str) -> str:
    """[G]; chords written without a gap ("DAE") become [D][A][E]."""
    if _RUN_TOGETHER.match(name):
        return "".join("[%s]" % letter for letter in name)
    return "[%s]" % name


_CHORDISH = re.compile(r"^[A-Ha-h#b♯♭/0-9msuadigjo+°()\-]+$")


def row_chords(line: str, lone_ok: bool = False) -> Optional[List[Tuple[str, int]]]:
    """Like chordpro.chord_tokens but forgiving, for rows the model wrote: tokens such as
    "DAE" (chords written without a gap) or "#Fm" pass when the rest of the row is chords,
    and a lone "a"/"A"/"E" counts when the caller knows a lyric row follows."""
    strict = chordpro.chord_tokens(line)
    if strict is not None:
        return strict
    found = chordpro.row_tokens(line)
    if not found:
        return None
    if len(found) == 1:
        return found if lone_ok and chordpro.is_chord(found[0][0]) else None
    good = sum(1 for token, _ in found if chordpro.is_chord(token) or _RUN_TOGETHER.match(token))
    chordish = all(_CHORDISH.match(token) for token, _ in found)
    if chordish and good >= 0.6 * len(found):
        return found
    return None


def spread_evenly(lyric: str, names: Sequence[str]) -> str:
    """No position is known: the first chord at the start, the others on later words."""
    words = [m.start() for m in re.finditer(r"\S+", lyric)]
    if not words:
        return " ".join(bracket(n) for n in names)
    inserts = []
    for index, name in enumerate(names):
        inserts.append((words[min(len(words) - 1, (index * len(words)) // len(names))], index, name))
    out = lyric
    for offset, _index, name in sorted(inserts, key=lambda item: (-item[0], -item[1])):
        out = out[:offset] + bracket(name) + out[offset:]
    return out


_SPELL_DICTS = {"hun": "hu_HU", "eng": "en_US", "deu": "de_DE"}
_LETTERS = re.compile(r"[^\W\d_]+")
_PREVIOUS_SYLLABLE = re.compile(r"[^\W\d_][ \t]*[-‐–\u00ad][ \t]*$")
_NEXT_SYLLABLE = re.compile(r"[ \t]*[-‐–\u00ad][ \t]*[^\W\d_]")


def misspelled(words: Sequence[str], lang: Optional[str] = None) -> Optional[set]:
    """The words hunspell does not know, or None when no dictionary is installed."""
    exe = shutil.which("hunspell")
    if not exe or not words:
        return None
    codes = lang.split("+") if lang else ("hun", "eng")
    directories = [Path(path) for path in os.environ.get("DICPATH", "").split(os.pathsep) if path]
    directories.append(Path("/usr/share/hunspell"))
    dicts = [_SPELL_DICTS[code] for code in codes if code in _SPELL_DICTS
             and any((folder / (_SPELL_DICTS[code] + ".dic")).is_file() for folder in directories)]
    if not dicts:
        return None
    try:
        out = subprocess.run([exe, "-d", ",".join(dicts), "-i", "utf-8", "-l"],
                             input="\n".join(words).encode("utf-8"), capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode:
        return None
    return set(out.stdout.decode("utf-8", "replace").split())


def _distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def spell_fix(lyrics: Dict[int, str], rows: Dict[int, Optional[Row]], lang: Optional[str]) -> Dict[int, str]:
    """Second opinion on the model's reading: where it wrote a word the dictionary does
    not know and Tesseract read a known word at the same place, Tesseract's word wins.
    (The model sometimes "improves" a word; Tesseract is poor on photos but honest.)"""
    pairs = []  # (line, start, end, model word, ocr word)
    for k, lyric in lyrics.items():
        row = rows.get(k)
        if row is None:
            continue
        mine = [(m.start(), m.end(), m.group(0)) for m in _LETTERS.finditer(lyric)]
        theirs = [m.group(0) for m in _LETTERS.finditer(row.text)]
        matcher = difflib.SequenceMatcher(None, [fold(w[2]) for w in mine], [fold(w) for w in theirs],
                                          autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                for (start, end, word), other in zip(mine[i1:i2], theirs[j1:j2]):
                    if word != other and len(word) >= 3 and len(other) >= 3 \
                            and _distance(word.lower(), other.lower()) <= 2:
                        # The dictionary can judge a whole word, not a printed syllable.
                        if _PREVIOUS_SYLLABLE.search(lyric, 0, start) or _NEXT_SYLLABLE.match(lyric, end):
                            continue
                        pairs.append((k, start, end, word, other))
    if not pairs:
        return {}
    unknown = misspelled(sorted({p[3] for p in pairs} | {p[4] for p in pairs}), lang)
    if unknown is None:
        return {}
    fixed: Dict[int, str] = {}
    for k, start, end, word, other in sorted(pairs, key=lambda p: (p[0], -p[1])):
        if word in unknown and other not in unknown:
            if word[:1].isupper() != other[:1].isupper():
                other = (other[:1].upper() if word[:1].isupper() else other[:1].lower()) + other[1:]
            text = fixed.get(k, lyrics[k])
            fixed[k] = text[:start] + other + text[end:]
    return fixed


STRIP_PROMPT = (
    "This image is a strip cut from a song sheet. It shows only chord symbols (for example "
    "G, D, Hm, F#m, A/C#, Em7, Asus, a). List the chord symbols from left to right, separated "
    "by single spaces. Copy them exactly as written. Output only the chords.")


def printed_rules(image) -> List[int]:
    """Find thin, near-full-width dark lines on an upright song sheet."""
    gray = np.asarray(image.convert("L"))
    # Dark paper shadows can have more ink than text. Require a line to stay
    # thin and span almost the page, allowing a few pixels of camera skew.
    ink, paper = np.percentile(gray, (10, 75))
    threshold = max(40, min(180, ink - 10))
    if paper <= threshold:
        return []
    dark = gray < threshold
    candidates = np.flatnonzero(dark.mean(axis=1) >= 0.52)
    groups = np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1)
    padding = max(2, round(image.height * 0.0025))
    rules = []
    for group in groups:
        if not 0 < len(group) <= 2 * padding:
            continue
        first, last = int(group[0]), int(group[-1])
        band = dark[max(0, first - padding):last + padding + 1]
        if band.any(axis=0).mean() >= 0.78:
            rules.append((first + last) // 2)
    return rules


def ruled_song_breaks(lines: List[str], lyric_at: List[int], row_of_line: Dict[int, Optional[Row]],
                      image) -> Set[int]:
    """Reconcile model separators with recurring rules between matched lyric rows."""
    rules = printed_rules(image)
    if len(rules) < 2:
        return set()
    gaps = []
    for before, after in zip(lyric_at, lyric_at[1:]):
        above, below = row_of_line[before], row_of_line[after]
        if above is None or below is None or above is below:
            continue
        if _similarity(fold(lines[before]), above.norm) < 0.72 or _similarity(fold(lines[after]), below.norm) < 0.72:
            continue
        top = (above.y1 + above.y2) / 2 + 0.3 * above.height
        bottom = (below.y1 + below.y2) / 2 - 0.3 * below.height
        if top < bottom:
            ruled = any(top < rule < bottom for rule in rules)
            wide = below.y1 - above.y2 > 2.5 * max(above.height, below.height)
            gaps.append((before + 1, after, ruled, wide))

    # Several internal dividers establish that this page uses rules for song
    # boundaries. A page border, a single underline or an unruled page do not.
    if sum(ruled for _, _, ruled, _ in gaps) < 2:
        return set()

    inserted = set()
    for start, end, ruled, wide in gaps:
        directives = [(index, match.group(1).strip().lower()) for index in range(start, end)
                      if (match := chordpro._DIRECTIVE.match(lines[index]))]
        markers = [index for index, kind in directives if kind in ("new_song", "ns")]
        if ruled and not markers:
            inserted.add(start)
        if not ruled and not wide and not any(kind in ("title", "t") for _, kind in directives):
            for marker in markers:
                lines[marker] = ""
    return inserted


def _trim_tall_words(row: Optional[Row]) -> Optional[Row]:
    if row is None:
        return None
    heights = [word.y2 - word.y1 for word in row.words if len(word.text) >= 2]
    if len(heights) < 3:
        return row
    limit = 1.65 * statistics.median(heights)
    kept = [word for word in row.words if word.y2 - word.y1 <= limit]
    if len(kept) == len(row.words) or len(kept) < 2:
        return row
    return replace(row, words=kept, y1=min(word.y1 for word in kept), y2=max(word.y2 for word in kept))


def _chord_strip(image, box, height: float, *, tight: bool = False):
    x1, y1, x2, y2 = box
    pad = int(0.5 * height)
    pad_y = pad // (3 if tight else 2)
    strip = image.crop((max(0, x1 - pad), max(0, y1 - pad_y),
                        min(image.width, x2 + pad), min(image.height, y2 + pad_y)))
    factor = max(1.0, min(4.0, (96.0 if tight else 72.0) / max(1, strip.height)))
    if factor > 1.05:
        strip = strip.resize((round(strip.width * factor), round(strip.height * factor)))
    return strip


@dataclass
class ChordReview:
    line: int
    image: bytes
    lyric: str
    spots: List[Tuple[float, float]]
    xs: List[float]
    answer: Optional[str] = None

    def replacement(self) -> Optional[str]:
        if not self.answer:
            return None
        names = [name for name, _ in chordpro.row_tokens(self.answer)]
        if len(names) != len(self.spots) or not all(chordpro.is_chord(name) for name in names):
            return None
        return insert_chords(self.lyric, names, self.spots, self.xs)


def _review_missing(image, pixels, rows: List[Row], matched: Set[int], index: int, row: Row,
                    previous: Optional[Row], lyric: str, line: int,
                    standalone_chords: Set[Tuple[str, ...]]) -> Optional[ChordReview]:
    # An unassigned, tightly adjacent OCR row must itself look like printed chords.
    # Require more than one symbol to avoid treating a lone lyric or section label as a chord.
    if previous is None or index == 0 or index - 1 in matched or "[" in lyric or \
            _similarity(fold(lyric), row.norm) < 0.72:
        return None
    above = rows[index - 1]
    if not previous.y2 <= above.y1 or not 0 <= row.y1 - above.y2 <= row.height:
        return None
    found = chordpro.chord_tokens(above.text)
    if not found or len(found) < 2:
        return None
    xs = char_positions(lyric, row)
    if not xs:
        return None
    names = tuple(name for name, _ in found)
    if names in standalone_chords:
        return None  # The model already recorded these chords as an instrumental row.
    info: dict = {}
    spots = chord_blobs(pixels, row, len(names), previous, xs[0], xs[-1], sum(map(len, names)), info, names)
    if info.get("clusters") != len(names) or not spots:
        return None
    x1, _, x2, _ = info["box"]
    if abs(x1 - above.x1) > row.height or abs(x2 - above.x2) > row.height:
        return None
    strip = _chord_strip(image, info["ink_box"], row.height, tight=True)
    return ChordReview(line, llm.png_bytes(strip), lyric, spots, xs)


def refine(answer: str, image, lang: Optional[str] = None, words: Optional[List[Word]] = None,
           debug: Optional[list] = None, reread=None, spell: bool = True,
           progress=None, split: bool = False, reviews: Optional[List[ChordReview]] = None
           ) -> Tuple[str, Dict[str, int]]:
    """Model answer in overlay form (chord row above lyric row) -> ChordPro with measured
    chord positions. Returns the text and counters for the report."""
    text = chordpro.strip_wrapping(answer).replace("\t", "    ")
    lines = text.split("\n")
    stats = {"pairs": 0, "measured": 0, "by_columns": 0, "guessed": 0, "dropped": 0, "reread": 0,
             "spelling": 0}

    # classify the model's rows
    kinds: List[str] = []
    for line in lines:
        if not line.strip():
            kinds.append("blank")
        elif chordpro._DIRECTIVE.match(line):
            kinds.append("directive")
        elif row_chords(line) is not None:
            kinds.append("chords")
        else:
            kinds.append("lyric")
    # a lone "a" / "A" / "E" between a non-lyric row and a lyric row is a chord row
    for k, kind in enumerate(kinds):
        if kind == "lyric" and row_chords(lines[k], lone_ok=True) is not None \
                and k + 1 < len(lines) and kinds[k + 1] == "lyric" \
                and row_chords(lines[k + 1], lone_ok=True) is None:
            kinds[k] = "chords"
    lyric_at = [k for k, kind in enumerate(kinds) if kind == "lyric"]

    rows: List[Row] = []
    assigned: List[Optional[int]] = [None] * len(lyric_at)
    pixels = None
    if available():
        if words is None:
            words = ocr_words(image, lang)
        rows = rows_of(words)
        if rows and lyric_at:
            wanted = [lines[k].strip() for k in lyric_at]
            assigned = match_rows(wanted, rows)
            missing = sum(1 for j in assigned if j is None)
            if missing and missing < 0.5 * len(assigned):
                # Page layout analysis sometimes loses a line: look for the missing rows
                # with Tesseract's "single block" mode and add what lies in the gaps.
                extra = [r for r in rows_of(ocr_words(image, lang, psm=6))
                         if not any(min(r.y2, o.y2) - max(r.y1, o.y1) > 0.4 * (r.y2 - r.y1) and
                                    min(r.x2, o.x2) > max(r.x1, o.x1) for o in rows)]
                if extra:
                    rows = sorted(rows + extra, key=lambda r: (r.y1 + r.y2) / 2)
                    assigned = match_rows(wanted, rows)
            pixels = np.asarray(image.convert("RGB"))
    row_of_line = {k: (rows[j] if j is not None else None) for k, j in zip(lyric_at, assigned)}
    row_indices = {k: j for k, j in zip(lyric_at, assigned) if j is not None}
    matched = set(row_indices.values())
    song_breaks = ruled_song_breaks(lines, lyric_at, row_of_line, image) if split and rows else set()
    if spell:
        corrections = spell_fix({k: lines[k] for k in lyric_at}, row_of_line, lang)
        for k, line in corrections.items():
            if debug is not None:
                debug.append({"how": "spelling", "lyric": line, "chords": [], "was": lines[k]})
            lines[k] = line
        stats["spelling"] = len(corrections)
    if debug is not None:
        debug.append({"ocr_rows": [{"y": [round(r.y1), round(r.y2)], "x": [round(r.x1), round(r.x2)],
                                    "text": r.text} for r in rows]})

    def names_of(k: int) -> List[str]:
        return [name for name, _ in row_chords(lines[k], lone_ok=True)]

    def standalone(k: int) -> str:
        if chordpro.grid_row(lines[k], labeled=True):
            return chordpro.instrumental_line(lines[k])
        return " ".join(bracket(name) for name in names_of(k))

    out: List[str] = []
    undecided: List[Tuple[int, str, str]] = []
    standalone_chords: Set[Tuple[str, ...]] = set()
    previous_row: Optional[Row] = None
    k = 0
    while k < len(lines):
        if progress:
            progress(k, len(lines))
        if k in song_breaks:
            out.append("{new_song}")
        kind = kinds[k]
        if kind == "chords":
            # the chord rows directly above the next lyric row
            end = k
            while end + 1 < len(lines) and kinds[end + 1] == "chords":
                end += 1
            lyric_k = end + 1 if end + 1 < len(lines) and kinds[end + 1] == "lyric" else None
            row = row_of_line.get(lyric_k) if lyric_k is not None else None
            if lyric_k is None:
                for q in range(k, end + 1):
                    out.append(standalone(q))
                    if reviews is not None:
                        standalone_chords.add(tuple(names_of(q)))
                k = end + 1
                continue
            first = end  # printed sheets: only the last chord row belongs to the lyric row
            if row is None and all(len(names_of(q)) <= 3 for q in range(k, end + 1)):
                first = k  # handwriting: chords at uneven heights come as several rows
            names = [name for q in range(first, end + 1) for name in names_of(q)]
            chord_line, lyric_line = lines[end], lines[lyric_k]
            lyric = lyric_line.strip()
            stats["pairs"] += 1
            merged = None
            review = None
            note = {"lyric": lyric, "chords": names, "how": ""}
            if row is not None and pixels is not None:
                xs = char_positions(lyric, row)
                # the row above ends at its baseline: its descenders may reach into the band
                # (they are too short to be taken for chord letters)
                ceiling = None
                if previous_row is not None and previous_row is not row:
                    above_slope, above_base = baseline(previous_row)
                    if above_slope * (row.x1 + row.x2) / 2 + above_base < row.y1:
                        ceiling = previous_row
                info: dict = {}
                letters = sum(len(name) for name in names)
                spots = chord_blobs(pixels, row, len(names), ceiling, xs[0], xs[-1], letters, info,
                                    names) if xs else []
                if xs and info.get("glyphs") == 0:
                    adjusted, adjusted_ceiling = _trim_tall_words(row), _trim_tall_words(ceiling)
                    if adjusted is not row or adjusted_ceiling is not ceiling:
                        recovered: dict = {}
                        retry = chord_blobs(pixels, adjusted, len(names), adjusted_ceiling, xs[0], xs[-1],
                                            letters, recovered, names)
                        if retry and recovered.get("clusters") == len(names):
                            spots, info = retry, recovered
                note["glyphs"] = info.get("glyphs")
                note["clusters"] = info.get("clusters")
                seen = info.get("clusters")
                if xs and k < first and ceiling is not None and row.y1 - ceiling.y2 <= 2 * row.height:
                    # The model can split a single printed chord row into several lines.
                    # Check the whole gap before emitting the earlier chords as a grid.
                    combined = [name for q in range(k, end + 1) for name in names_of(q)]
                    if seen == len(combined):
                        between = [r for r in rows if ceiling.y2 < (r.y1 + r.y2) / 2 < row.y1]
                        expected = " ".join(combined)
                        if len(between) == 1 and chordpro.grid_row(between[0].text, labeled=True) == expected \
                                and chordpro.grid_row(" ".join(lines[k:end + 1]), labeled=True) == expected:
                            measured = chord_blobs(pixels, row, len(combined), ceiling, xs[0], xs[-1],
                                                   sum(map(len, combined)), names=combined)
                            if measured:
                                first, names, spots = k, combined, measured
                                note["chords"] = names
                if (reread or reviews is not None) and xs and seen and seen != len(names) \
                        and info["glyphs"] <= 4 * seen + 6:
                    # The picture shows another number of chord symbols than the model
                    # read (it skipped one, or invented some): read just this strip again.
                    if reread:
                        strip = _chord_strip(image, info["box"], row.height)
                        again = [name for name, _ in chordpro.row_tokens(reread(strip).replace(",", " "))]
                        note["reread"] = again
                        if len(again) == seen and all(_CHORDISH.match(t) for t in again):
                            names = again
                            note["chords"] = names
                            spots = chord_blobs(pixels, row, seen, ceiling, xs[0], xs[-1], sum(map(len, names)),
                                                {}, names)
                            stats["reread"] += 1
                    if reviews is not None and (seen != len(names) or not spots):
                        candidates = chord_blobs(pixels, row, seen, ceiling, xs[0], xs[-1])
                        if candidates:
                            strip = _chord_strip(image, info["ink_box"], row.height, tight=True)
                            review = ChordReview(len(out) + first - k, llm.png_bytes(strip), lyric, candidates, xs)
                if spots:
                    merged = insert_chords(lyric, names, spots, xs)
                    stats["measured"] += 1
                    note["how"] = "measured"
                    note["spots"] = [round(s[0]) for s in spots]
                elif xs and (info.get("glyphs") == 0 or
                             (ceiling is None and previous_row is not None and previous_row is not row)):
                    # nothing stands above this row in the picture (or there is no room
                    # for anything): the model probably made the chord row up, it likes to
                    # repeat the pattern of a verse. Decided at the end.
                    note["empty"] = True
            if merged is None:
                columns = [col for _, col in row_chords(chord_line, lone_ok=True)]
                aligned = first == end and any(b - a > len(n) + 1 for (a, b), n in
                                               zip(zip(columns, columns[1:]), names)) or \
                    (first == end and len(names) == 1 and columns[0] > 0)
                if aligned:
                    indent = min(len(chord_line) - len(chord_line.lstrip()),
                                 len(lyric_line) - len(lyric_line.lstrip()))
                    fixed = "".join(" " if ch.isspace() else ch for ch in chord_line[indent:])
                    merged = chordpro.merge_overlay(fixed, lyric_line[indent:]) \
                        if chordpro.chord_tokens(fixed) else spread_evenly(lyric, names)
                    stats["by_columns"] += 1
                    note["how"] = "columns"
                else:
                    merged = spread_evenly(lyric, names)
                    stats["guessed"] += 1
                    note["how"] = "guessed"
            for q in range(k, first):
                out.append(standalone(q))
            if review is not None:
                reviews.append(review)
            if note.get("empty"):
                undecided.append((len(out), lyric, note["how"]))
            if debug is not None:
                note["row"] = row.text if row is not None else None
                debug.append(note)
            out.append(merged)
            standalone_chords.clear()
            previous_row = row or previous_row
            k = lyric_k + 1
            continue
        if kind == "lyric":
            lyric = lines[k].strip()
            if reviews is not None and k in row_indices:
                review = _review_missing(image, pixels, rows, matched, row_indices[k], row_of_line[k],
                                         previous_row, lyric, len(out), standalone_chords)
                if review is not None:
                    reviews.append(review)
            out.append(lyric)
            standalone_chords.clear()
            previous_row = row_of_line.get(k) or previous_row
        else:
            out.append(lines[k].strip())
        k += 1
    # Chord rows with nothing above their lyric row are only dropped on pages where the
    # measuring works in general (print), not on handwriting, where it proves nothing.
    if undecided and stats["measured"] >= 0.6 * stats["pairs"]:
        for index, lyric, how in undecided:
            out[index] = lyric
            stats["dropped"] += 1
            stats["guessed" if how == "guessed" else "by_columns"] -= 1
    return "\n".join(out), stats
