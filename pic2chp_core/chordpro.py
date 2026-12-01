"""Turn the recognizer's answer into clean ChordPro.

Two answer shapes are understood:

* ChordPro (``Az [D]Úr irgalma``): cleaned up and normalized;
* "overlay" text (a line of chords above each lyric line, aligned with spaces): merged
  into ChordPro by column.

Songs on one page are separated by ``{new_song}`` lines.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

# Chord names as they appear on Hungarian/German/English sheets: H and B roots, lowercase
# minor roots ("a"), -is/-es suffixes, slash basses, "Asus", "Em7", "F#m/E", "Hsus7".
_ROOT = r"[A-Ha-h](?:#|b|♯|♭|is|es|s)?"
_QUALITY = r"(?:maj|min|mol|moll|dur|dim|aug|sus|add|m|M|\+|-|°|ø|o)?"
_EXT = r"(?:[0-9]{1,2}|[#b♯♭+\-][0-9]{1,2}|sus[0-9]?|add[0-9]{1,2}|maj[0-9]?|dim[0-9]?|aug|[()])*"
CHORD = re.compile(rf"^{_ROOT}{_QUALITY}{_EXT}(?:/{_ROOT}[0-9]*)?$")
# Things that may stand on a chord line besides chords.
_FILLER = re.compile(r"^(?:\||\|\||:\||\|:|%|-|–|x[0-9]+|[0-9]+x|\(?[0-9]+x\)?|N\.?C\.?|\.{2,}|…)$", re.I)
_INLINE = re.compile(r"\[([^\]\n]*)\]")
_DIRECTIVE = re.compile(r"^\s*\{([^}:]*)(?::\s*(.*?))?\s*\}\s*$")
_FENCE = re.compile(r"^\s*```[\w-]*\s*$")
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_PREFIX_ACCIDENTAL = re.compile(r"^([#♯b♭])([A-Ha-h])(.*)$")
_MINOR_THEN_SHARP = re.compile(r"^([A-Ha-h])m([#♯])(?=\d|/|$)")
_SEPARATE_SUFFIX = re.compile(r"^(?:sus[24]?|add\d{1,2}|maj[79]|dim7)$")
_LABEL = re.compile(
    r"^\s*(?:(?P<num>\d{1,2})\s*[.)]|(?P<word>verse|vers|versszak|chorus|refr(?:[eé]n)?|ref|bridge|"
    r"híd|intro|outro|pre-?chorus|átvezetés|coda|tag|ending|interlude)\b\.?\s*(?P<n>\d{0,2})\s*[:.]?)\s*$",
    re.I)


def is_chord(token: str) -> bool:
    return bool(CHORD.match(token))


def tidy_chord(name: str) -> str:
    """Place the accidental on the root when the print puts it before the root or after m."""
    fixed = _PREFIX_ACCIDENTAL.sub(r"\2\1\3", name)
    fixed = _MINOR_THEN_SHARP.sub(r"\1\2m", fixed)
    return fixed if fixed == name or is_chord(fixed) else name


def row_tokens(line: str) -> List[Tuple[str, int]]:
    """Read chord spellings with their original columns, including a detached superscript."""
    found: List[Tuple[str, int]] = []
    for match in re.finditer(r"\S+", line):
        value = tidy_chord(match.group(0))
        if found and _SEPARATE_SUFFIX.fullmatch(value):
            previous, column = found[-1]
            if is_chord(previous) and is_chord(previous + value):
                found[-1] = (previous + value, column)
                continue
        found.append((value, match.start()))
    return found


def chord_tokens(line: str) -> Optional[List[Tuple[str, int]]]:
    """Tokens and columns of a pure chord line, or None when the line is lyrics."""
    found = row_tokens(line)
    if not found:
        return None
    chords = [(t, c) for t, c in found if is_chord(t)]
    fillers = [t for t, _ in found if _FILLER.match(t)]
    if not chords or len(chords) + len(fillers) != len(found):
        return None
    # One-letter words are ambiguous ("A", "a", "E" are Hungarian words too): a line is
    # a chord line when it has several tokens or a token that can only be a chord.
    if len(chords) == 1 and len(found) == 1 and chords[0][0] in ("A", "a", "E", "e"):
        return None
    return chords


def merge_overlay(chord_line: str, lyric: str) -> str:
    """Insert the chords of ``chord_line`` into ``lyric`` at the same columns."""
    chords = chord_tokens(chord_line) or []
    lyric = lyric.rstrip()
    out = lyric
    tail: List[str] = []
    for name, col in sorted(chords, key=lambda item: -item[1]):
        if col >= len(lyric):
            tail.insert(0, f"[{name}]")
        else:
            out = out[:col] + f"[{name}]" + out[col:]
    if tail:
        out = (out + " " if out and not out.endswith(" ") else out) + " ".join(tail)
    return out


def overlay_to_chordpro(text: str) -> str:
    lines = text.replace("\t", "    ").split("\n")
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _DIRECTIVE.match(line) or _INLINE.search(line):
            out.append(line.strip())
        elif chord_tokens(line) is not None:
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if nxt.strip() and chord_tokens(nxt) is None and not _DIRECTIVE.match(nxt):
                # Leading spaces are layout: keep the columns of both lines in step.
                indent = min(len(line) - len(line.lstrip()), len(nxt) - len(nxt.lstrip()))
                out.append(merge_overlay(line[indent:], nxt[indent:]))
                i += 1
            else:
                out.append(" ".join(f"[{name}]" for name, _ in chord_tokens(line)))
        else:
            out.append(line.strip())
        i += 1
    return "\n".join(out)


def strip_wrapping(text: str) -> str:
    """Remove reasoning blocks, code fences and chatty lead-ins from a model answer."""
    text = _THINK.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    # a model that reasons although told not to: the answer follows the closing tag
    for closing in ("</think>", "<channel|>"):
        if closing in text:
            text = text.rsplit(closing, 1)[1]
    lines = text.split("\n")
    fences = [k for k, line in enumerate(lines) if _FENCE.match(line)]
    if len(fences) >= 2:
        lines = lines[fences[0] + 1:fences[-1]]
    elif len(fences) == 1:
        lines = lines[:fences[0]] + lines[fences[0] + 1:]
    return "\n".join(lines).strip("\n")


def _section(label: str) -> str:
    low = label.lower()
    if re.match(r"(refr|ref\b|chorus)", low):
        return "chorus"
    if re.match(r"(bridge|híd|átvezet)", low):
        return "bridge"
    return "verse"


def normalize(text: str) -> str:
    """Tidy ChordPro: chord brackets, section blocks, blank lines, loop guard."""
    lines: List[str] = []
    for raw in text.split("\n"):
        line = raw.rstrip()
        line = _INLINE.sub(lambda m: "[" + tidy_chord(re.sub(r"\s+", "", m.group(1))) + "]", line)
        line = line.replace("[]", "")
        directive = _DIRECTIVE.match(line)
        if directive:
            name = directive.group(1).strip().lower()
            value = (directive.group(2) or "").strip()
            name = {"t": "title", "st": "subtitle", "c": "comment", "ns": "new_song"}.get(name, name)
            line = "{%s: %s}" % (name, value) if value else "{%s}" % name
        lines.append(line)

    # A model stuck in a loop repeats one line: cut after the 4th identical line in a row.
    cut: List[str] = []
    run = 0
    for line in lines:
        run = run + 1 if cut and line.strip() and line == cut[-1] else 0
        if run >= 4:
            break
        cut.append(line)
    lines = cut

    # {comment: Verse 2} / bare "Refr." labels -> {start_of_...} blocks ending at the next
    # blank line, label or song.
    out: List[str] = []
    open_section: Optional[str] = None
    section_start = 0

    def close() -> None:
        nonlocal open_section
        if open_section:
            while out and not out[-1].strip():
                out.pop()
            out.append("{end_of_%s}" % open_section)
            open_section = None

    for line in lines:
        directive = _DIRECTIVE.match(line)
        label = None
        if directive and directive.group(1).strip() == "comment" and _LABEL.match(directive.group(2) or ""):
            label = directive.group(2).strip()
        elif not directive and not _INLINE.search(line) and _LABEL.match(line):
            label = line.strip()
        if label is not None:
            close()
            if out and out[-1].strip():
                out.append("")
            open_section = _section(label)
            out.append("{start_of_%s: %s}" % (open_section, label.rstrip(":")))
            section_start = len(out)
            continue
        if directive and directive.group(1).strip() in ("new_song", "title"):
            close()
        if not line.strip():
            if open_section and len(out) == section_start:
                continue
            close()
        out.append(line)
    close()

    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")
    return text + "\n"


def guess_title(text: str) -> str:
    """Plain OCR answers carry no markup: a first line standing alone above the song (a
    blank line, a label or a chord row follows) is its title."""
    lines = text.split("\n")
    first = next((k for k, line in enumerate(lines) if line.strip()), None)
    if first is None:
        return text
    head = lines[first].strip().lstrip("#").strip()
    rest = [line for line in lines[first + 1:] if line.strip()]
    if not head or not rest or _DIRECTIVE.match(head) or _INLINE.search(head) or _LABEL.match(head) \
            or chord_tokens(head) is not None or len(head) > 80:
        return text
    stands_alone = first + 1 < len(lines) and not lines[first + 1].strip()
    if stands_alone and (_LABEL.match(rest[0]) or chord_tokens(rest[0]) is not None):
        lines[first] = "{title: %s}" % head
    return "\n".join(lines)


def to_chordpro(answer: str, mode: str = "auto") -> str:
    """``mode``: "chordpro", "overlay" or "auto" (overlay when the answer has no brackets
    but has chord lines)."""
    text = strip_wrapping(answer)
    if mode == "auto":
        bracketed = len(_INLINE.findall(text))
        chord_lines = sum(1 for line in text.split("\n") if chord_tokens(line) is not None)
        mode = "overlay" if chord_lines > bracketed else "chordpro"
    if mode == "overlay":
        text = overlay_to_chordpro(text)
    return normalize(text)


def split_songs(text: str) -> List[str]:
    parts = re.split(r"(?m)^\{new_song\}\s*$", text)
    return [p.strip("\n") + "\n" for p in parts if p.strip()]
