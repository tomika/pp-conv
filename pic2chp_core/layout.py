""""boxes" mode: the model reports every lyric line and every chord with its bounding box,
and the chords are put into the lyrics by geometry instead of by the model's judgement.

Only the relative positions matter, so the unit of the coordinates (pixels or the
0..1000 grid some models use) does not.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional

from . import chordpro, metadata

PROMPT = """\
This picture is a song sheet: lines of lyrics with chord symbols written above them. Locate every piece of text and report it as JSON.

Output a JSON array. Each element is an object {"bbox_2d": [x1, y1, x2, y2], "type": T, "text": "..."} where T is one of:
- "chord": ONE chord symbol (D, Hm, F#m, G/H, Asus, Em7, a ...). Every chord symbol is its own element with its own tight box, also when several chords stand next to each other and also when it is a single letter. Never merge chords, never skip one.
- "lyric": one whole line of lyrics, from its first to its last letter, as one element with the box of the whole line.
- Song metadata: """ + ", ".join(metadata.FIELDS) + """. Give each field its own box with only its value.
- "verse", "chorus", "bridge", or "grid": the printed section heading. Choose its role from the passage, in any language. A grid is an instrumental passage. Keep the printed label verbatim.
- "grid_row": one whole instrumental row, with the printed chord names, bars and repeat marks. Use this instead of individual chord boxes in instrumental passages.
- "comment": uncertain credits and performance notes.
- "rule": a horizontal line that separates two songs (text is "").

""" + metadata.GUIDE + """
Copy the text exactly as written, letter by letter, in its own language (often Hungarian: keep á é í ó ö ő ú ü ű). Do not translate, do not correct, do not add anything that is not in the picture. Copy chord names exactly (Hungarian sheets use H and B; lowercase letters such as a are minor chords).
List the elements from top to bottom. Ignore everything that is not part of a song. Answer with the JSON array only."""

_NARROW = set("iíjlI.,;:!'|/()[] ")
_SEMI = set("ftr-")
_WIDE = set("mwMWÖŐÓOQGDCHNUÚÜŰ")


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    kind: str
    text: str

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def height(self) -> float:
        return max(1e-6, self.y2 - self.y1)


def parse_boxes(answer: str) -> List[Box]:
    """Tolerant JSON reader: a cut-off answer still yields its complete elements."""
    text = chordpro.strip_wrapping(answer)
    items = None
    try:
        items = json.loads(text)
    except ValueError:
        items = []
        for match in re.finditer(r"\{[^{}]*\}", text):
            try:
                items.append(json.loads(match.group(0)))
            except ValueError:
                continue
    if isinstance(items, dict):
        items = next((v for v in items.values() if isinstance(v, list)), [])
    boxes: List[Box] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox_2d") or item.get("bbox") or item.get("box")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        kind = str(item.get("type") or item.get("label") or "lyric").lower()
        value = str(item.get("text") or item.get("text_content") or "").strip()
        boxes.append(Box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), kind, value))
    return boxes


def _char_width(ch: str) -> float:
    if ch in _NARROW:
        return 0.5
    if ch in _SEMI:
        return 0.7
    if ch in _WIDE or ch.isupper():
        return 1.35
    return 1.0


_VOWELS = set("aáeéiíoóöőuúüűAÁEÉIÍOÓÖŐUÚÜŰ")
_DIGRAPHS = ("dzs", "sz", "cs", "gy", "ly", "ny", "ty", "zs", "dz")


def syllable_starts(text: str) -> List[int]:
    """Offsets where a chord may sensibly stand: word starts and (Hungarian) syllable starts."""
    starts = set()
    for match in re.finditer(r"[^\W\d_]+", text):
        word = match.group(0)
        base = match.start()
        starts.add(base)
        low = word.lower()
        vowel_at = [k for k, ch in enumerate(word) if ch in _VOWELS]
        for prev, cur in zip(vowel_at, vowel_at[1:]):
            # the syllable starts at the last consonant (or digraph) before the vowel
            if cur - prev == 1:
                starts.add(base + cur)
                continue
            begin = cur - 1
            for digraph in _DIGRAPHS:
                if cur - len(digraph) > prev and low[cur - len(digraph):cur] == digraph:
                    begin = cur - len(digraph)
                    break
            starts.add(base + begin)
    return sorted(starts)


def offset_at(text: str, fraction: float) -> int:
    """Character offset in ``text`` at ``fraction`` (0..1) of its drawn width."""
    widths = [_char_width(ch) for ch in text]
    total = sum(widths) or 1.0
    target = fraction * total
    run = 0.0
    for index, width in enumerate(widths):
        if run + width / 2 >= target:
            return index
        run += width
    return len(text)


def place(text: str, chords: List[Box], line: Box, snap: bool = True) -> str:
    """Insert ``chords`` (boxes above ``line``) into the lyric ``text``."""
    width = max(1e-6, line.x2 - line.x1)
    starts = syllable_starts(text) if snap else []
    inserts = []
    tail: List[str] = []
    char = width / max(1.0, sum(_char_width(ch) for ch in text))
    for chord in sorted(chords, key=lambda b: b.x1):
        fraction = (chord.x1 - line.x1) / width
        if chord.x1 > line.x2 - char * 0.5:
            tail.append("[%s]" % chord.text)
            continue
        offset = offset_at(text, max(0.0, fraction))
        if starts:
            offset = min(starts, key=lambda s: (abs(s - offset), s))
        inserts.append((offset, chord.text))
    out = text
    for offset, name in sorted(inserts, key=lambda item: -item[0]):
        out = out[:offset] + "[%s]" % name + out[offset:]
    if tail:
        out = out.rstrip() + " " + " ".join(tail)
    return out


def boxes_to_chordpro(boxes: List[Box], snap: bool = True) -> str:
    lyrics = sorted((b for b in boxes if b.kind == "lyric" and b.text), key=lambda b: b.cy)
    chords = [b for b in boxes if b.kind == "chord" and b.text]
    others = [b for b in boxes if b.kind in (*metadata.FIELDS, "label", "comment", "rule", "verse", "chorus", "bridge",
                                            "grid", "grid_row")]
    heights = sorted(b.height for b in lyrics + chords) or [1.0]
    line_height = heights[len(heights) // 2]

    # each chord belongs to the nearest lyric line below it that it overlaps horizontally
    owned = {id(line): [] for line in lyrics}
    loose: List[Box] = []
    for chord in chords:
        best: Optional[Box] = None
        for line in lyrics:
            gap = line.cy - chord.cy
            if gap <= line_height * 0.25 or gap > line_height * 2.6:
                continue
            if chord.x2 < line.x1 - line_height * 3:
                continue
            if best is None or gap < best.cy - chord.cy:
                best = line
        if best is None:
            loose.append(chord)
        else:
            owned[id(best)].append(chord)

    rows = []  # (y, text)
    for line in lyrics:
        rows.append((line.cy, place(line.text, owned[id(line)], line, snap)))
    loose.sort(key=lambda b: b.cy)
    group: List[Box] = []
    for chord in loose + [None]:
        if chord is not None and (not group or abs(chord.cy - group[0].cy) < line_height * 0.6):
            group.append(chord)
            continue
        if group:
            group.sort(key=lambda b: b.x1)
            rows.append((sum(b.cy for b in group) / len(group), " ".join("[%s]" % b.text for b in group)))
        group = [chord] if chord is not None else []
    for box in others:
        if box.kind in metadata.FIELDS:
            rows.append((box.cy - line_height * 0.5, "{%s: %s}" % (box.kind, box.text)))
        elif box.kind in ("label", "comment"):
            rows.append((box.cy - line_height * 1.2, "{comment: %s}" % box.text))
        elif box.kind == "grid_row":
            rows.append((box.cy, box.text))
        elif box.kind != "rule":
            rows.append((box.cy - line_height * 1.2, "{start_of_%s: %s}" % (box.kind, box.text)))
        else:
            rows.append((box.cy, "{new_song}"))
    rows.sort(key=lambda row: row[0])

    out: List[str] = []
    previous_y: Optional[float] = None
    for y, text in rows:
        if previous_y is not None and y - previous_y > line_height * 3.2 and not text.startswith("{") \
                and out and out[-1] and not out[-1].startswith("{"):
            out.append("")  # a visible gap between blocks
        out.append(text)
        previous_y = y
    return "\n".join(out)
