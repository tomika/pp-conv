"""Prompts for general vision-language models (``kind: vlm``)."""

CHORDPRO = """\
This picture is a song sheet: lyrics with chord symbols written above the syllable where the chord changes. Transcribe it to ChordPro.

Rules:
1. Write each chord in square brackets inside the lyric line, immediately before the letter it stands above. Example: a "D" above "Úr", a "G" above "vég" and a "D" above "len" in "Az Úr irgalma végtelen" gives: Az [D]Úr irgalma [G]végte[D]len
2. A chord standing to the right of the end of the lyric line goes at the end of the line. A line that has only chords becomes: [G] [C] [F] [C]
3. Copy the lyrics exactly as written, letter by letter, in their own language (often Hungarian: keep á é í ó ö ő ú ü ű). Do not translate, do not correct, do not add lines that are not in the picture, do not continue the song from memory. Keep the original line breaks and punctuation.
4. Copy the chord names exactly as written. Hungarian sheets use H and B, sharps like F#m, slash chords like G/H, and sometimes lowercase letters for minor chords (a, e): keep them. Never leave out a chord, also when it is a single letter.
5. If the sheet has a title, the first line is {title: the title}. A section label next to a block (Verse 2, Chorus, Refr., 1.) becomes a line {comment: label} before that block. Put an empty line between blocks.
6. If the page holds several songs (divided by horizontal rules or large gaps), put a line {new_song} between them.
7. Ignore everything that is not part of a song (page numbers, logos, background, other paper).

Answer with the ChordPro text only: no explanation, no code fence."""

OVERLAY = """\
This picture is a song sheet: lyrics with chord symbols written above the syllable where the chord changes. Type it out as plain monospaced text.

Rules:
1. For each line of lyrics write two lines: first the line of chords, then the lyric line. Use spaces in the chord line so that every chord starts exactly above the letter of the lyric line that it stands above in the picture. A line that has only chords stays a single chord line.
2. Copy the lyrics exactly as written, letter by letter, in their own language (often Hungarian: keep á é í ó ö ő ú ü ű). Do not translate, do not correct, do not add lines that are not in the picture, do not continue the song from memory. Keep the original line breaks and punctuation. Start every lyric line at the first column.
3. Copy the chord names exactly as written. Hungarian sheets use H and B, sharps like F#m, slash chords like G/H, and sometimes lowercase letters for minor chords (a, e): keep them. Never leave out a chord, also when it is a single letter.
4. If the sheet has a title, the first line is {title: the title}. A section label next to a block (Verse 2, Chorus, Refr., 1.) becomes a line {comment: label} before that block. Put an empty line between blocks.
5. If the page holds several songs (divided by horizontal rules or large gaps), put a line {new_song} between them.
6. Ignore everything that is not part of a song (page numbers, logos, background, other paper).

Answer with the text only: no explanation, no code fence."""

BY_MODE = {"chordpro": CHORDPRO, "overlay": OVERLAY, "hybrid": OVERLAY}
