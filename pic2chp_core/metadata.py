"""PraiseProjector song fields and explicitly labelled credits on chord sheets."""
import re

FIELDS = ("title", "subtitle", "artist", "composer", "lyricist", "copyright", "album",
          "year", "key", "time", "tempo", "duration", "capo")
NAME_FIELDS = ("artist", "composer", "lyricist")
TITLE_FIELDS = ("title", "subtitle")

GUIDE = """Use the printed primary title as title; use a subtitle or original-language title as subtitle.
On translated sheets a phrase under the local title is often the original title, followed by
the writer or band. A one-word song name in this position can also be the subtitle.
An artist is the performer or band (e.g. Hillsong); a composer is the music writer or credited author.
Under the title, a bare personal name or list of personal names is a composer byline unless
the sheet identifies a different role. A group credited there is the artist.
For a translated song with the credit "You - Hillsong", use subtitle "You" and artist "Hillsong".
A lyricist writes or translates the words. "Ford.", "fordította" and "magyar szöveg" credit the lyricist.
Credit both composer and lyricist for "music and lyrics" or "zene és szöveg".
Use copyright for a rights notice (including its year and holder), album for a record title,
year for a stated song/release year, key for the song's stated key, time for its meter (e.g. 6/8),
tempo for a printed quarter-note BPM, duration for playing time, and capo for the fret.
Keep a school, workshop, event or songbook imprint together as one comment, including its year.
For example a footer "2021 DICS-SULI" identifies the sheet series and edition; copy it as one
comment. Assign year only when the date refers to the song or its release, and artist only for
a performer credit. A logo, website or series name in the page footer is not a performer.
Use separate fields for distinct values printed together. Keep uncertain credits, arrangement cues,
alternative keys and later changes as comments. Never infer a key from chords or supply missing facts."""

# These are standalone field labels. The unlabelled text and other languages
# go to the reader/classifier with the song context.
_LABELS = {
    "title": r"title|cím",
    "subtitle": r"subtitle|original title|alcím|eredeti cím",
    "artist": r"artist|performer|előadó",
    "composer": r"composer|music|szerzők?|zeneszerző|zene",
    "lyricist": r"lyricist|lyrics|translated by|translator|szövegíró|szöveg|fordító|fordította|ford\.?|magyar szöveg",
    "both": r"zene\s*(?:és|&)\s*szöveg|szöveg\s*(?:és|&)\s*zene|music and lyrics|words and music",
    "copyright": r"copyright|szerzői jog",
    "album": r"album",
    "year": r"year|év|évszám",
    "key": r"key|hangnem",
    "time": r"time signature|time|meter|ütemmutató",
    "tempo": r"temp[oó]|bpm",
    "duration": r"duration|időtartam",
    "capo": r"capo|kapodaszter",
}
_FIELD = re.compile(r"(?<!\w)(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _LABELS.items()) + r")\s*:\s*", re.I)
_TRANSLATION = re.compile(r"(?:magyar szöveg|fordította|ford\.)\s+(.+)", re.I)
_CREDIT_QUALIFIER = re.compile(r"[():;|]")
_BPM = re.compile(r"(?:♩\s*=\s*(\d+)|(\d+)\s*bpm)", re.I)
_KEY = re.compile(r"[A-H](?:[#b♯♭]|isz|esz|is|es|s)?(?:m|[ -]*(?:major|minor|dúr|dur|moll))?", re.I)
_METER = re.compile(r"(?:\d+(?:\s*\+\s*\d+)*\s*/\s*\d+|[C¢])")
_KEY_OPTION = re.compile(r"^(?:(?:alternatív|női|férfi|fiú|lány)\s+hangnem|alternative key)\b", re.I)
_EVENT = r"(?:iskola|suli|tábor|konferencia|fesztivál|school|camp|conference|workshop|festival)"
_EVENT_YEAR = re.compile(r"\b" + _EVENT + r"\b\s*[-–—,:]?\s*(?:19|20)\d{2}\b|"
                         r"\b(?:19|20)\d{2}\s+[^:;|]{0,40}\b" + _EVENT + r"\b", re.I)


def normalize_case(field: str, value: str) -> str:
    """Normalize uppercase names and titles, preserving their punctuation."""
    if field in NAME_FIELDS:
        parts = re.split(r"([,;/&|])", value)
        return "".join(part.title() if part.isupper() else part for part in parts)
    if field in TITLE_FIELDS and value.isupper():
        # A title may start with a songbook number or an opening quotation mark.
        first_letter = next(index for index, char in enumerate(value) if char.isupper())
        return value[:first_letter] + value[first_letter:].capitalize()
    return value


def performance_or_event_note(label):
    return bool(_KEY_OPTION.match(label) or _EVENT_YEAR.search(label)
                or re.fullmatch(r"dics[- ]suli", label, re.I))


def labelled(text):
    """Return (field, printed value) pairs for a complete explicit metadata line."""
    if not text or any(c in text for c in "{}\n"):
        return []
    notice = re.fullmatch(r"(?:copyright\s*:?\s*)?(©\s*.+)", text, re.I)
    if notice:
        return [("copyright", notice[1])]
    marks = list(_FIELD.finditer(text))
    if not marks or marks[0].start():
        bpm = _BPM.fullmatch(text)
        if bpm:
            return [("tempo", bpm[1] or bpm[2])]
        translation = _TRANSLATION.fullmatch(text)
        return [("lyricist", translation[1])] if translation and not _CREDIT_QUALIFIER.search(translation[1]) else []
    fields = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        value = text[mark.end():end].strip()
        if i + 1 < len(marks):
            value = value.rstrip(" ,;|/–—-")
        kind = mark.lastgroup
        # A qualifier or an extra credit merged into the value needs the model's reading.
        if not value or (kind in ("both", "composer", "artist", "lyricist") and _CREDIT_QUALIFIER.search(value)):
            return []
        if kind == "key" and not _KEY.fullmatch(value):
            return []
        if kind == "time" and not _METER.fullmatch(value):
            return []
        if kind == "tempo":
            bpm = _BPM.fullmatch(value)
            if bpm:
                value = bpm[1] or bpm[2]
            if not value.isdecimal():
                return []
        fields.extend((field, value) for field in (("composer", "lyricist") if kind == "both" else (kind,)))
    return fields
