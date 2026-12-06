"""Repair notation emitted by the chord-sheet VLM and the strip OCR."""
from __future__ import annotations

import re

from . import chordpro, geometry


_LEADING = re.compile(r"^\s*(\[?[^\s\[\]]+\]?)\s+(.+)$")
_HEADING = re.compile(
    r"(?:intro|vamp|verse|chorus|pre-?chorus|post-?chorus|bridge|interlude|"
    r"instrumental|outro|tag|ending|coda|refr[eé]n|versszak|átvezetés|vége)\s*\d*$", re.I)


def visionpsy_overlay(answer: str, *, continued_column: bool = False) -> str:
    """Unwrap chord and lyric rows and split a leading chord from its lyric."""
    raw_lines = answer.splitlines()
    wrapped_lyrics = sum(1 for line in raw_lines if line.strip().startswith("{")
                         and line.strip().endswith("}") and len(line.split()) >= 3 and ":" not in line)
    lines = []
    for line in raw_lines:
        trimmed = line.strip()
        if _HEADING.fullmatch(trimmed):
            lines.append("{section: " + trimmed + "}")
            continue
        if trimmed.startswith("{") and trimmed.endswith("}"):
            original = trimmed[1:-1]
            inner = original.replace(":", " ").replace("·", " ")
            label, sep, body = original.partition(":")
            if continued_column and label.strip().lower() in {"title", "t"} and \
                    geometry.row_chords(body) is not None:
                # The right column has no song title. VisionPsy2 can use the first chord as its title.
                lines.append(body.strip())
                continue
            if geometry.row_chords(inner, lone_ok=True) is not None:
                lines.append(inner)
                continue
            if _HEADING.fullmatch(label.strip()):
                lines.append("{section: " + label.strip() + "}")
                if sep and body.strip():
                    lines.append(body.strip())
                continue
            if wrapped_lyrics >= 3 and not sep and len(original.split()) >= 3:
                lines.append(original)
                continue
        match = _LEADING.match(line)
        if match and not trimmed.startswith("{") and geometry.row_chords(line, lone_ok=True) is None:
            head = chordpro.tidy_chord(match[1].strip("[]"))
            tail = match[2]
            if chordpro.is_chord(head) and head not in {"A", "a", "E", "e"} and len(tail) >= 5 \
                    and geometry.row_chords(tail, lone_ok=True) is None:
                lines.extend((head, tail))
                continue
        lines.append(line)
    return "\n".join(lines)


def strip_chords(answer: str) -> str:
    """Convert OCR math notation and detached superscripts to plain chord spellings."""
    text = chordpro.strip_wrapping(answer).replace("$", "")
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\(?:hspace\{[^{}]*\}|qquad|quad|,)", " ", text)
    text = re.sub(r"\^\{([A-Za-z0-9]+)\}", r"\1", text)
    text = re.sub(r"\^([0-9]+)", r"\1", text)
    text = re.sub(r"\b([A-H][#b]?m?)\s+(2|4|5|6|7|9|11|13)(?![\w/])", r"\1\2", text)
    # A parenthesized bass is legible as a slash chord to ChordPro.
    return re.sub(r"\b([A-H][#b]?m?)\s*(?:\(/|/\()([A-H][#b]?)\)", r"\1/\2", text)
