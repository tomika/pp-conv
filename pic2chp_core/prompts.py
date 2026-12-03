"""Prompts for general vision-language models (``kind: vlm``)."""
from . import metadata

SECTIONS = """
Mark each printed section heading with {section: exact heading}. Copy the heading in its original language.
If a section continues across a blank line or onto this column or page, just continue its content.
The next heading closes the preceding section. Copy song metadata, including credits in footers,
as {field: value}, one field per line. Use only the value, without its field label.
""" + metadata.GUIDE + """
For example "Ford.: A. Nagy" gives {lyricist: A. Nagy}. Keep other notes as {comment: text}.
Each row of a separate band arrangement or playing-order table is one comment, including its label.
For example a printed "Intro: Am" yields two lines: {section: Intro} then Am.
Transcribe every instrumental row including those before the first sung stanza.
Copy the plain chord symbols, bars, dashes and repeats exactly.
Retain the complete accidental in Hungarian spellings such as Ciszm and E/Gisz.
Do not treat a chord row over sung words as a grid. Do not invent sections or repeat printed lines."""

CHORDPRO = """\
This picture is a song sheet: lyrics with chord symbols written above the syllable where the chord changes. Transcribe it to ChordPro.

Rules:
1. Write each chord in square brackets inside the lyric line, immediately before the letter it stands above. Example: a "D" above "Úr", a "G" above "vég" and a "D" above "len" in "Az Úr irgalma végtelen" gives: Az [D]Úr irgalma [G]végte[D]len
2. A chord standing to the right of the end of the lyric line goes at the end of the line. Preserve bars, dashes, repeats and line breaks in instrumental passages, e.g. [G] [C] | [F] - [C] |
3. Copy the lyrics exactly as written, letter by letter, in their own language (often Hungarian: keep á é í ó ö ő ú ü ű). Do not translate, do not correct, do not add lines that are not in the picture, do not continue the song from memory. Keep the original line breaks and punctuation.
4. Copy the chord names exactly as written. Hungarian sheets use H and B, sharps like F#m, slash chords like G/H, and sometimes lowercase letters for minor chords (a, e): keep them. Never leave out a chord, also when it is a single letter.
5. If the sheet has a title, the first line is {title: the title}.
6. If the page holds several songs (divided by horizontal rules or large gaps), put a line {new_song} between them.
7. Ignore everything that is not part of a song (page numbers, logos, background, other paper).

Answer with the ChordPro text only: no explanation, no code fence."""

OVERLAY = """\
This picture is a song sheet: lyrics with chord symbols written above the syllable where the chord changes. Type it out as plain monospaced text.

Rules:
1. Copy only the chord rows actually printed above lyrics. Use spaces so each chord starts above the letter it belongs to. Write lyrics without chords on their own. In instrumental passages copy each printed row once, including bars, dashes and repeats, e.g. G C | F - C |.
2. Copy the lyrics exactly as written, letter by letter, in their own language (often Hungarian: keep á é í ó ö ő ú ü ű). Do not translate, do not correct, do not add lines that are not in the picture, do not continue the song from memory. Keep the original line breaks and punctuation. Start every lyric line at the first column.
3. Copy the chord names exactly as written. Hungarian sheets use H and B, sharps like F#m, slash chords like G/H, and sometimes lowercase letters for minor chords (a, e): keep them. Never leave out a chord, also when it is a single letter.
4. If the sheet has a title, the first line is {title: the title}.
5. If the page holds several songs (divided by horizontal rules or large gaps), put a line {new_song} between them.
6. Ignore everything that is not part of a song (page numbers, logos, background, other paper).

Answer with the text only: no explanation, no code fence."""

BY_MODE = {"chordpro": CHORDPRO + SECTIONS, "overlay": OVERLAY + SECTIONS, "hybrid": OVERLAY + SECTIONS}
