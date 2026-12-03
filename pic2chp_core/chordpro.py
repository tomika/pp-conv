"""Turn the recognizer's answer into clean ChordPro.

Two answer shapes are understood:

* ChordPro (``Az [D]Úr irgalma``): cleaned up and normalized;
* "overlay" text (a line of chords above each lyric line, aligned with spaces): merged
  into ChordPro by column.

Songs on one page are separated by ``{new_song}`` lines.
"""
from __future__ import annotations

import re
from typing import List, NamedTuple, Optional, Tuple

from . import metadata

# Chord names as they appear on Hungarian/German/English sheets: H and B roots, lowercase
# minor roots ("a"), -is/-es suffixes, slash basses, "Asus", "Em7", "F#m/E", "Hsus7".
_ROOT = r"[A-Ha-h](?:#|b|♯|♭|is|es|s)?"
_QUALITY = r"(?:maj|min|mol|moll|dur|dim|aug|sus|add|m|M|\+|-|°|ø|o)?"
_EXT = r"(?:[0-9]{1,2}|[#b♯♭+\-][0-9]{1,2}|sus[0-9]?|add[0-9]{1,2}|maj[0-9]?|dim[0-9]?|aug|[()])*"
CHORD = re.compile(rf"^{_ROOT}{_QUALITY}{_EXT}(?:/{_ROOT}[0-9]*)?$")
# Things that may stand on a chord line besides chords.
_FILLER = re.compile(r"^(?:,|:?\|+:?|%|-|–|x[0-9]+|[0-9]+x|\(?[0-9]+x\)?|N\.?C\.?|\.{2,}|…)$", re.I)
_INLINE = re.compile(r"\[([^\]\n]*)\]")
_ELLIPSIS = re.compile(r"(?:\.{3}|…)\s*$")
_DIRECTIVE = re.compile(r"^\s*\{([^}:]*)(?::\s*(.*?))?\s*\}\s*$")
_FENCE = re.compile(r"^\s*```[\w-]*\s*$")
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_PREFIX_ACCIDENTAL = re.compile(r"^([#♯b♭])([A-Ha-h])(.*)$")
_MINOR_THEN_SHARP = re.compile(r"^([A-Ha-h])m([#♯])(?=\d|/|$)")
_SEPARATE_SUFFIX = re.compile(r"^(?:m\d{0,2}|sus[24]?|add\d{1,2}|maj[79]|dim7)$")
_HUNGARIAN_ACCIDENTAL = re.compile(r"(^|/)([A-Ha-h])(isz|esz|(?<=[AEae])sz?(?!us))")
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_GRID_TOKEN = re.compile(r":?\|+:?|,|[^\s,|:]+|:")
# Fixed-prompt OCR engines only return plain text. Keep their existing label fallback.
_LABEL = re.compile(
    r"^\s*(?:\d{1,2}\s*[.)]|(?:verse|vers|versszak|chorus|refr(?:[eé]n)?|ref|bridge|"
    r"híd|intro|outro|pre-?chorus|átvezetés|coda|tag|ending|interlude|instrumental)\b\.?\s*\d{0,2}\s*[:.]?)\s*$",
    re.I)
_ENV_ALIASES = {prefix + short: long_prefix + kind
                for prefix, long_prefix in (("so", "start_of_"), ("eo", "end_of_"))
                for short, kind in zip("vcbgt", ("verse", "chorus", "bridge", "grid", "tab"))}


def is_chord(token: str) -> bool:
    return bool(CHORD.match(token))


def tidy_chord(name: str) -> str:
    """Place the accidental on the root when the print puts it before the root or after m."""
    fixed = _PREFIX_ACCIDENTAL.sub(r"\2\1\3", name.translate(_SUPERSCRIPTS))
    fixed = _MINOR_THEN_SHARP.sub(r"\1\2m", fixed)
    fixed = _HUNGARIAN_ACCIDENTAL.sub(lambda m: m[1] + m[2] + ("#" if m[3] == "isz" else "b"), fixed)
    return fixed if fixed == name or is_chord(fixed) else name


def row_tokens(line: str) -> List[Tuple[str, int]]:
    """Read chord spellings with their original columns, including a detached superscript."""
    found: List[Tuple[str, int]] = []
    for match in _GRID_TOKEN.finditer(line):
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


def grid_row(line: str, *, labeled: bool = False) -> Optional[str]:
    """Unbracket an instrumental row, keeping the printed bars and repeats."""
    if _INLINE.search(line) and any(not _FILLER.fullmatch(t) and not (labeled and t in ("/", "I"))
                                    for t in _INLINE.sub(" ", line).split()):
        return None
    plain = _INLINE.sub(lambda m: " " + m[1] + " ", line)
    tokens = [t for t, _ in row_tokens(plain)]
    if labeled:
        # OCR sometimes runs two adjacent grid chords together (A6B6).
        separated = []
        for token in tokens:
            parts = re.split(r"(?<=\d)(?=[A-H])", token)
            separated.extend(parts if all(is_chord(p) for p in parts) else [token])
        tokens = separated
    chord_names = [t.strip("()") if not is_chord(t) else t for t in tokens]
    if labeled:
        chord_names = [name.removesuffix(".") for name in chord_names]
    if not any(is_chord(t) for t in chord_names):
        return None
    if not all(is_chord(name) or _FILLER.fullmatch(t) or (labeled and t in ("/", "I"))
               for t, name in zip(tokens, chord_names)):
        return None
    if len(tokens) == 1 and tokens[0] in ("A", "a", "E", "e") and not (labeled or "[" in line):
        return None
    return " ".join(tokens).replace(" ,", ",")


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
                out.append(instrumental_line(line))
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
    text = "\n".join(lines).strip("\n")
    # A model occasionally puts an entire instrumental passage or a long credit
    # inside one multiline directive. ChordPro directives occupy one line.
    def unwrap(match: re.Match) -> str:
        first, *rest = match[2].splitlines()
        if all(grid_row(row, labeled=True) for row in rest):
            return "{%s: %s}\n%s" % (match[1], first.strip(), "\n".join(rest))
        return "{%s: %s}" % (match[1], " ".join(line.strip() for line in (first, *rest)))

    fields = "|".join(("comment", "section", *metadata.FIELDS))
    return re.sub(r"(?m)^\{(" + fields + r"):[ \t]*([^{}\n]+(?:\n[^{}\n]+)+)\}[ \t]*$", unwrap, text)


def _section(label: str) -> str:
    low = re.sub(r"^\d+[.)]\s*", "", label.lower())
    if re.match(r"(refr|ref\b|chorus)", low):
        return "chorus"
    if re.match(r"(bridge|híd|átvezet)", low):
        return "bridge"
    return "verse"


def legacy_headings(text: str) -> str:
    """Translate headings for a plain OCR model or an older custom prompt."""
    out = []
    for line in text.splitlines():
        directive = _DIRECTIVE.fullmatch(line)
        candidate = line.strip()
        if directive and directive[1].lower() in ("comment", "c"):
            candidate = (directive[2] or "").strip()
        if _LABEL.fullmatch(candidate):
            line = "{start_of_%s: %s}" % (_section(candidate), candidate.rstrip(":"))
        out.append(line)
    return "\n".join(out)


def instrumental_line(line: str) -> str:
    """Keep punctuation in standalone rows when converting an overlay to inline chords."""
    return " ".join(f"[{t}]" if is_chord(t) else t for t, _ in row_tokens(line))


def clean(text: str) -> str:
    """Clean one recognizer answer before joining columns and pages."""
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
            name = _ENV_ALIASES.get(name, name)
            line = "{%s: %s}" % (name, value) if value else "{%s}" % name
        lines.append(line)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n") + "\n"


def limit_repeated_tail(text: str) -> str:
    """Limit a repeated tail when generation ran into its token limit."""
    lines = text.rstrip().splitlines()
    start = len(lines) - 1
    while start > 0 and lines[start - 1] == lines[-1]:
        start -= 1
    return "\n".join(lines[:start + 4])


def _lyric_words(line):
    return re.findall(r"[^\W_]+", _INLINE.sub("", line).casefold())


class _SungPassage(NamedTuple):
    label: str
    lyrics: list
    chorded: list
    opening_is_abbreviated: bool

    @classmethod
    def read(cls, label, rows):
        content = [row for row in rows if row.strip()]
        # Keep the positions of any printed chords when comparing a full repeat.
        return cls(label, [_lyric_words(row) for row in content],
                   [re.findall(r"\[[^\]]+\]|\w+", row) if _INLINE.search(row) else [] for row in content],
                   bool(content and _ELLIPSIS.search(_INLINE.sub("", content[0]))))

    def repeated_in(self, other):
        return (self.lyrics == other.lyrics and
                all(not row or row == earlier for row, earlier in zip(other.chorded, self.chorded)))


class _SongSections:
    """Resolve references only against passages already printed in this song."""

    def __init__(self):
        self.grids = {}
        self.sung = []

    def _unique_target(self, targets, sung):
        if len(targets) != 1:
            return None
        label, = targets
        key = label.casefold()
        if sum(passage.label.casefold() == key for passage in sung) + (key in self.grids) == 1:
            return label
        return None

    def cue(self, line, pending=None):
        sung = [*self.sung, pending] if pending else self.sung
        plain = _INLINE.sub("", line).strip()
        if _ELLIPSIS.search(plain):
            words = _lyric_words(plain)
            targets = {p.label for p in sung if words and not p.opening_is_abbreviated
                       and p.lyrics[0][:len(words)] == words}
        else:
            if _INLINE.search(line):
                return None
            name = re.sub(r"^(?:repeat|ismételd|ismétlés)\s*[:\-]?\s+|"
                          r"\s*\((?:repeat|ism\.?|ismétlés)\)$", "", plain, flags=re.I)
            targets = {p.label for p in sung if p.label.casefold() == name.casefold()}
            if name.casefold() in self.grids:
                targets.add(self.grids[name.casefold()])
        return self._unique_target(targets, sung)

    def written_repeat(self, rows, label, pending=None):
        current = _SungPassage.read(label, rows)
        candidates = [*self.sung, pending] if pending else self.sung
        targets = {p.label for p in candidates if (not label or label.casefold() == p.label.casefold())
                   and p.repeated_in(current)}
        return self._unique_target(targets, candidates)

    def render(self, kind, label, rows):
        tag = ": " + label if label else ""
        start, end = "{start_of_%s%s}" % (kind, tag), "{end_of_%s}" % kind
        if kind == "grid" and label:
            self.grids[label.casefold()] = label
        if kind not in ("verse", "chorus", "bridge"):
            return [start, *rows, end]

        target = self.written_repeat(rows, label)
        if target:
            return ["{comment:%s}" % target]

        result = []
        passage = []
        name = label or (kind.title() if kind != "verse" else "")

        def emit_passage():
            while passage and not passage[-1].strip():
                passage.pop()
            if passage:
                result.extend([start, *passage, end])
                if name:
                    self.sung.append(_SungPassage.read(name, passage))
                passage.clear()

        # Blank lines may separate an unheaded written-out repeat from a
        # stanza, or just be paragraph breaks inside one named section.
        for paragraph in "\n".join(rows).split("\n\n"):
            lines = paragraph.splitlines()
            pending = _SungPassage.read(name, passage) if passage and name else None
            heading = "" if passage else label
            target = self.written_repeat(lines, heading, pending)
            if not target and len(lines) == 1:
                cue = self.cue(lines[0], pending)
                if cue and (not heading or heading.casefold() == cue.casefold()):
                    target = cue
            if target:
                emit_passage()
                result.append("{comment:%s}" % target)
                continue
            if passage:
                passage.append("")
            passage.extend(lines)
        emit_passage()
        return result


def normalize(text: str, *, capitalize_titles=None) -> str:
    """Assign sections once the complete song is in reading order."""
    out: List[str] = []
    body: List[str] = []
    section = "verse"
    label = ""
    named = False
    active_kind = ""
    pending_heading = False
    known = _SongSections()
    rights_notices = {}
    uppercase_titles = {}

    def flush(*, boundary: bool = False) -> None:
        nonlocal pending_heading
        while body and not body[-1].strip():
            body.pop()
        if body:
            out.extend(known.render(active_kind, label, body))
            body.clear()
            pending_heading = False
        elif boundary and pending_heading and label:
            # A printed cue can stand alone (a reference to an earlier passage).
            target = known.cue(label)
            out.append("{comment:%s}" % target if target else "{comment: %s}" % label)
            pending_heading = False

    lines = clean(text).splitlines()
    for i, line in enumerate(lines):
        directive = _DIRECTIVE.fullmatch(line)
        name, value = (directive[1], directive[2] or "") if directive else ("", "")
        if section in ("abc", "tab") and name != "section" and not name.startswith(("start_of_", "end_of_")):
            active_kind = section
            body.append(line)
            continue
        if name:
            flush(boundary=True)
        if name == "comment" and (value.startswith("©") or value.lower().startswith("copyright")):
            fields = metadata.labelled(value)
            if len(fields) == 1 and fields[0][0] == "copyright":
                name, value = fields[0]
                line = "{copyright: %s}" % value
        if name == "copyright":
            # A reader may emit both the header field and the same printed footer notice.
            key = value.removeprefix("©").strip().casefold()
            if key in rights_notices:
                if value.startswith("©"):
                    out[rights_notices[key]] = line
                continue
            rights_notices[key] = len(out)
        if name in ("section", "comment", "start_of_verse", "start_of_chorus", "start_of_bridge"):
            grid_label = known.grids.get(value.casefold())
            if grid_label or value.casefold() == "instrumental":
                following = next((lines[j] for j in range(i + 1, len(lines)) if lines[j].strip()), "")
                if grid_row(following, labeled=True):
                    name, value = "start_of_grid", grid_label or value
        if name == "comment":
            target = known.cue(value)
            if target:
                out.append("{comment:%s}" % target)
                section, label, named = "verse", "", False
                continue
        if name == "section" or name.startswith("start_of_"):
            section = name.removeprefix("start_of_") if name.startswith("start_of_") else "verse"
            label, named, pending_heading = value, True, True
            continue
        if name.startswith("end_of_"):
            section, label, named = "verse", "", False
            continue
        if name:
            formatted = metadata.normalize_case(name, value)
            if formatted != value:
                line = "{%s: %s}" % (name, formatted)
                if capitalize_titles is not None and name in metadata.TITLE_FIELDS:
                    uppercase_titles[len(out)] = (name, formatted)
            out.append(line)
            if name in ("new_song", "title"):
                known = _SongSections()
                rights_notices.clear()
                section, label, named = "verse", "", False
            continue
        if not line.strip():
            if named and body:
                body.append("")
            elif not named:
                flush()
            continue
        grid = grid_row(line, labeled=section == "grid")
        if section == "grid" and grid is None:
            # A printed intro is frequently followed by lyrics without a new heading.
            # Only unbracket an unknown symbol when there is no sung text beside it.
            if not any(c.isalpha() for c in _INLINE.sub("", line)):
                grid = _INLINE.sub(r"\1", line)
            else:
                flush(boundary=True)
                section, label, named = "verse", "", False
        kind = "grid" if grid else section
        if kind != active_kind:
            flush()
        active_kind = kind
        body.append(grid or line)
    flush(boundary=True)
    if uppercase_titles:
        titles = list(dict.fromkeys(value for _, value in uppercase_titles.values()))
        corrected = capitalize_titles(titles)
        for index, (name, title) in uppercase_titles.items():
            out[index] = "{%s: %s}" % (name, corrected.get(title, title))
    return "\n".join(out) + "\n"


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
            or metadata.labelled(head) \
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
    return clean(text)


def split_songs(text: str) -> List[str]:
    parts = re.split(r"(?m)^\{new_song\}\s*$", text)
    return [p.strip("\n") + "\n" for p in parts if p.strip()]
