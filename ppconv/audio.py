"""Decode an audio file and write Chordino's chord changes as a ChordPro song."""
from __future__ import annotations

import re
import subprocess
import time
import wave
from bisect import bisect_right
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Callable, List, NamedTuple, Sequence, Tuple

from pic2chp_core import chordpro

from .jobs import Job, JobStatus
from .util import tail, write_json

# Common formats advertised to existing API clients. FFmpeg probes the uploaded bytes.
AUDIO_INPUTS = (".mp3", ".wav", ".flac", ".m4a")
# The upload is a seekable stdin file. Restrict FFmpeg to that descriptor for input.
MEDIA_INPUT = ("-protocol_whitelist", "fd", "-i", "fd:")
SAMPLE_RATE = 44100
MAX_SECONDS = 15 * 60
CHORDINO = "/opt/chordino/chordextract"
_CHANGE = re.compile(r"\s*(-?\d+(?:\.\d+)?):\s*(\S+)\s*")
_CLOCK = r"(\d{1,3}):([0-5]\d)(?:[.:](\d{1,3}))?"
_LINE_TIME = re.compile(r"\[" + _CLOCK + r"\]")
_WORD_TIME = re.compile(r"<" + _CLOCK + r">")
_LRC_METADATA = re.compile(r"\[(?:ar|al|ti|au|by|re|ve|length):[^\]]*\]", re.IGNORECASE)
_OFFSET = re.compile(r"\[offset:([+-]?\d{1,7})\]", re.IGNORECASE)
_LITERAL = str.maketrans("{}[]", "｛｝［］")


class Change(NamedTuple):
    time: float
    chord: str


class TimedLyric(NamedTuple):
    time: float
    text: str
    word_shift: float


def _read_progress(stream: BinaryIO, callback: Callable[[str], None]) -> None:
    while line := stream.readline():
        if not line.endswith(b"\n"):
            # A subprocess can still be writing this line. Read it on the next poll.
            stream.seek(-len(line), 1)
            break
        callback(line.decode("utf-8", "replace").strip())


def _run(args: Sequence[str], status: JobStatus, output: Path, errors: Path, message: str,
         timeout: float = 180, input_file: Path | None = None,
         on_progress: Callable[[str], None] | None = None, progress_stdout: bool = False) -> None:
    """Keep the worker cancellable and reap the child before releasing the audio queue."""
    deadline = time.monotonic() + timeout
    source = input_file.open("rb") if input_file else nullcontext(subprocess.DEVNULL)
    progress_log = output if progress_stdout else errors
    with (source as stdin, output.open("wb") as out, errors.open("wb") as err,
          (progress_log.open("rb") if on_progress else nullcontext()) as reader):
        with subprocess.Popen(args, stdin=stdin, stdout=out, stderr=err) as process:
            try:
                while process.poll() is None:
                    status.check()
                    if on_progress:
                        _read_progress(reader, on_progress)
                    if time.monotonic() >= deadline:
                        raise RuntimeError(message + ": timed out")
                    status.job.cancel_event.wait(0.2)
            finally:
                if process.poll() is None:
                    process.kill()
            status.check()
            if on_progress:
                _read_progress(reader, on_progress)
    if process.returncode:
        detail = tail(errors, 2).strip()
        raise RuntimeError(message + (": " + detail if detail else ""))


def _audio_time(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def has_audio_stream(job: Job, status: JobStatus) -> bool:
    """Probe the first audio stream on the detection queue without decoding the entire file."""
    streams = job.work_dir / "audio-stream.txt"
    try:
        _run(["ffprobe", "-v", "error", *MEDIA_INPUT, "-select_streams", "a:0",
              "-show_entries", "stream=index", "-of", "csv=p=0"], status, streams,
             job.work_dir / "audio-probe.log", "Could not read the media streams",
             timeout=15, input_file=job.input_path)
    except RuntimeError:
        return False
    return bool(streams.read_bytes().strip())


def _transfer_detail(done: int, total: int) -> str:
    unit, scale = ("GB", 10 ** 9) if total >= 10 ** 9 else ("MB", 10 ** 6)
    return f"{done / scale:.1f} / {total / scale:.1f} {unit}"


def read_changes(raw: str, duration: float) -> List[Change]:
    """Retain gaps inside the track and discard timestamps outside the decoded samples."""
    by_time = {}
    for line in raw.splitlines():
        match = _CHANGE.fullmatch(line)
        if match is None:
            continue
        seconds = max(0.0, float(match[1]))
        chord = chordpro.tidy_chord(match[2])
        if seconds < duration and (chord == "N" or chordpro.is_chord(chord)):
            by_time[seconds] = "" if chord == "N" else chord
    changes: List[Change] = []
    for seconds, chord in sorted(by_time.items()):
        if not changes or changes[-1].chord != chord:
            changes.append(Change(seconds, chord))
    return changes


def _seconds(match: re.Match) -> float:
    minutes, seconds, fraction = match.groups()
    return 60 * int(minutes) + int(seconds) + int((fraction or "").ljust(3, "0")) / 1000


def _lyrics_rows(lyrics: str) -> Tuple[List[str], List[TimedLyric]]:
    plain, timed = [], []
    offset = 0.0
    complete = True
    for raw in lyrics.splitlines():
        row = raw.strip()
        meta_offset = _OFFSET.fullmatch(row)
        if meta_offset:
            offset = int(meta_offset[1]) / 1000
            continue
        if _LRC_METADATA.fullmatch(row):
            continue
        times = []
        while match := _LINE_TIME.match(row):
            times.append(_seconds(match))
            row = row[match.end():].lstrip()
        plain.append(_WORD_TIME.sub("", row).translate(_LITERAL))
        if row and not times:
            complete = False
        for timestamp in times:
            if row:
                timed.append(TimedLyric(timestamp, row, timestamp - times[0]))
    # LRC offset advances the displayed lyrics. Retain the source time for word tags.
    if not complete:
        return plain, []
    return plain, [TimedLyric(t.time - offset, t.text, t.word_shift - offset) for t in timed]


def _aligned_lyric(row: TimedLyric, changes: Sequence[Change], starts: Sequence[float]) -> str:
    fragments = []
    position, second = 0, row.time
    for match in _WORD_TIME.finditer(row.text):
        fragments.append((second, row.text[position:match.start()]))
        position, second = match.end(), max(second, _seconds(match) + row.word_shift)
    fragments.append((second, row.text[position:]))
    previous = ""
    parts = []
    for second, fragment in fragments:
        literal = fragment.translate(_LITERAL)
        if fragment.strip():
            index = bisect_right(starts, second) - 1
            chord = changes[index].chord if index >= 0 else ""
            if chord and chord != previous:
                boundary = len(literal) - len(literal.lstrip())
                literal = literal[:boundary] + f"[{chord}]" + literal[boundary:]
            previous = chord
        parts.append(literal)
    return "".join(parts).rstrip()


def make_chart(title: str, changes: Sequence[Change], duration: float, lyrics: str = "") -> Tuple[str, bool]:
    chords = [change.chord or "." for change in changes]
    if not any(change.chord for change in changes):
        raise ValueError("Chordino did not find any chords in this recording")
    first = next(i for i, chord in enumerate(chords) if chord != ".")
    last = max(i for i, chord in enumerate(chords) if chord != ".")
    chords = chords[first:last + 1]
    title = " ".join(title.split()).translate(_LITERAL) or "Audio"
    chart = [f"{{title: {title}}}", "", "{start_of_grid}"]
    chart.extend(" ".join(chords[i:i + 8]) for i in range(0, len(chords), 8))
    chart.append("{end_of_grid}")
    if not lyrics.strip():
        return "\n".join(chart) + "\n", False
    plain, timed = _lyrics_rows(lyrics)
    aligned = bool(timed) and all(0 <= row.time < duration for row in timed)
    if aligned:
        starts = [change.time for change in changes]
        rows = [_aligned_lyric(row, changes, starts) for row in sorted(timed, key=lambda item: item.time)]
    else:
        rows = plain
    return "\n".join(chart + [""] + rows).rstrip() + "\n", aligned


class AudioRunner:
    def __init__(self, song=None):
        self.song = song

    def _recognize(self, job: Job, status: JobStatus, decoded: Path) -> Tuple[List[Change], float]:
        work = job.work_dir

        def decoding(line: str) -> None:
            key, _, value = line.partition("=")
            if key == "out_time_us" and value.isdigit():
                status.report(2, "decode-audio", detail=f"{_audio_time(int(value) / 10 ** 6)} decoded")

        _run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
              "-nostats", "-progress", "pipe:1", *MEDIA_INPUT,
              "-map", "0:a:0", "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(SAMPLE_RATE),
              "-c:a", "pcm_s16le", str(decoded)], status, work / "ffmpeg.stdout.log", work / "ffmpeg.log",
             "FFmpeg could not decode an audio stream from this file", input_file=job.input_path,
             on_progress=decoding, progress_stdout=True)
        with wave.open(str(decoded), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
        if duration > MAX_SECONDS:
            raise ValueError("audio must be at most %d minutes" % (MAX_SECONDS // 60))
        if duration < 0.5:
            raise ValueError("the recording is too short to find chords")
        status.log("Decoded %.1f seconds of audio" % duration)
        status.report(5 if job.route == "audio-song" else 15, "recognize-audio-chords")
        raw = work / "chordino.txt"
        _run([CHORDINO, str(decoded)], status, raw, work / "chordino.log", "Chordino could not analyse the audio")
        return read_changes(raw.read_text(encoding="utf-8"), duration), duration

    def __call__(self, job: Job, status: JobStatus) -> bytes:
        status.report(2, "decode-audio")
        with TemporaryDirectory(dir=job.folder) as temp:
            decoded = Path(temp) / "audio.wav"
            changes, duration = self._recognize(job, status, decoded)
            if job.route == "audio-song":
                result = self.song(job, status, decoded, changes, duration)
            else:
                result = None
        status.report(98, "write")
        status.log("Chordino found %d chord segments" % sum(bool(change.chord) for change in changes))
        if job.options.get("keep"):
            write_json(job.work_dir / "chords.json", {"duration": duration, "segments": [
                {"start": change.time, "end": changes[index + 1].time if index + 1 < len(changes) else duration,
                 "chord": change.chord or None} for index, change in enumerate(changes)]})
        if result is None:
            lyrics = job.options.get("audio_lyrics") or ""
            result, aligned = make_chart(Path(job.name).stem, changes, duration, lyrics)
            if lyrics:
                status.log("Placed chords using the supplied lyric timestamps" if aligned
                           else "Kept the lyrics below the chord grid because usable timestamps were missing")
        return result.encode("utf-8")
