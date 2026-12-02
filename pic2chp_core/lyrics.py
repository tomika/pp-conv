"""Join printed syllables after the chords have been positioned on the page."""
import json
import re
from dataclasses import dataclass

from . import chordpro, llm
from .geometry import misspelled

_LETTER = r"[^\W\d_]"
_BREAK = r"[ \t]*[-‐–][ \t]*"
_SPLIT_WORD = re.compile(rf"(?<!{_LETTER}){_LETTER}+(?:{_BREAK}{_LETTER}+)+")
_SOFT_BREAK = re.compile(rf"(?<={_LETTER})[ \t]*\u00ad[ \t]*(?={_LETTER})|\u00ad")
_INSTRUCTIONS = """Prepare readable lyrics for projection. Each entry is from a musical score.
Choose the spelling used in normal prose from its choices, using the lyric line as context.
Remove note-by-note hyphens even if OCR misread a letter. Keep lexical hyphens and punctuation.
Use a space between distinct words. Dictionary readings are suggestions in the song's language."""


@dataclass
class SplitWord:
    row: int
    context: str
    parts: list
    gaps: list
    spaced_chord: bool

    def phrases(self):
        # A transcription can also put a syllable dash between two separate words.
        for split in range(1, len(self.parts)):
            yield "".join(self.parts[:split]), "".join(self.parts[split:])


def _lyric_rows(lines):
    sung = False
    for row, line in enumerate(lines):
        directive = chordpro._DIRECTIVE.fullmatch(line)
        if directive:
            sung = directive[1] in ("start_of_verse", "start_of_chorus", "start_of_bridge")
            continue
        if sung and any(c in line for c in "-‐–\u00ad"):
            yield row, line


def _visible_text(line):
    offsets = []
    start = 0
    for chord in chordpro._INLINE.finditer(line):
        offsets.extend(range(start, chord.start()))
        start = chord.end()
    offsets.extend(range(start, len(line)))
    return "".join(line[i] for i in offsets), offsets


def _split_words(row, line):
    # Match across inline chords, then remove only separators in the original line.
    plain, offsets = _visible_text(line)
    for word in _SPLIT_WORD.finditer(plain):
        gaps = []
        spaced_chord = False
        for gap in re.finditer(_BREAK, word[0]):
            start, end = word.start() + gap.start(), word.start() + gap.end()
            gaps.append(offsets[start:end])
            if len(gap[0]) > 1 and "[" in line[offsets[start - 1]:offsets[end]]:
                spaced_chord = True
        context = plain[max(0, word.start() - 60):word.end() + 60]
        yield SplitWord(row, context, re.split(_BREAK, word[0]), gaps, spaced_chord)


def _read_spellings(words, unknown, server, check, note):
    """Constrain the model to the original letters, in order, even for an OCR error."""
    for offset in range(0, len(words), 16):
        if check is not None:
            check()
        batch = words[offset:offset + 16]
        entries = {}
        choices = {}
        for i, word in enumerate(batch):
            printed = "-".join(word.parts)
            key = f"{i}: {printed}"
            joined = "".join(word.parts)
            phrases = [a + " " + b for a, b in word.phrases()
                       if unknown is None or (a not in unknown and b not in unknown)]
            options = [joined, printed, *phrases]
            entries[key] = {"line": word.context, "choices": options}
            if unknown is not None:
                entries[key]["dictionary"] = ([joined] if joined not in unknown else []) + phrases
            choices[key] = {"type": "string", "enum": options}
        schema = {"type": "object", "properties": choices, "required": list(entries),
                  "additionalProperties": False}
        try:
            answer = server.chat(None, json.dumps(entries, ensure_ascii=False), system=_INSTRUCTIONS,
                                 schema=schema, max_tokens=32 + sum(20 + 2 * len("-".join(w.parts).encode())
                                                                     for w in batch))
            spellings = json.loads(answer["text"])
            if not isinstance(spellings, dict):
                raise ValueError("expected word spellings")
        except (ValueError, llm.ServerError) as exc:
            if note is not None:
                note("could not read lyric word boundaries: %s" % exc)
            continue
        for key, word in zip(entries, batch):
            spelling = spellings.get(key)
            if spelling in choices[key]["enum"]:
                yield word, re.fullmatch("([- ]?)".join(word.parts), spelling).groups()


def join_syllables(text, lang=None, *, keep_words=False, server=None, check=None, note=None):
    lines = text.splitlines(keepends=True)
    words = []
    for row, line in _lyric_rows(lines):
        if "\u00ad" in line:
            plain, offsets = _visible_text(line)
            remove = {i for gap in _SOFT_BREAK.finditer(plain) for i in offsets[gap.start():gap.end()]}
            line = lines[row] = "".join(c for i, c in enumerate(line) if i not in remove)
        if not keep_words:
            words.extend(_split_words(row, line))
    if not words:
        return "".join(lines)
    vocabulary = {part for w in words for part in [*w.parts, "".join(w.parts)]}
    vocabulary.update(part for w in words for phrase in w.phrases() for part in phrase)
    unknown = misspelled(sorted(vocabulary), lang)
    edits = []
    ambiguous = []
    for word in words:
        joined = "".join(word.parts)
        if unknown is not None and joined in unknown and len(word.gaps) == 1:
            gap = word.gaps[0]
            line = lines[word.row]
            if line[gap[0]].isspace() and line[gap[-1]].isspace() and all(p not in unknown for p in word.parts):
                continue  # Two complete words separated by a punctuation dash.
        # A spaced separator at a chord change is especially common on chord sheets.
        if unknown is not None and joined not in unknown and (
                word.spaced_chord or any(p in unknown for p in word.parts)):
            edits.append((word, [""] * len(word.gaps)))
        else:
            ambiguous.append(word)
    if server is not None:
        edits.extend(_read_spellings(ambiguous, unknown, server, check, note))
    changed = {}
    for word, breaks in edits:
        if word.row not in changed:
            changed[word.row] = list(lines[word.row])
        row = changed[word.row]
        for gap, separator in zip(word.gaps, breaks):
            if separator != "-":
                for i in gap:
                    row[i] = ""
                row[gap[0]] = separator
    for index, row in changed.items():
        lines[index] = "".join(row)
    return "".join(lines)
