"""Join detected harmony and timestamped singing on the audio timeline."""
from __future__ import annotations

import json
import math
import os
import re
import wave
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

from pic2chp_core import llm

from . import audio_vocals
from .audio import MEDIA_INPUT, Change, _LITERAL, _audio_time, _lyrics_rows, _run, _transfer_detail, make_chart
from .jobs import Job, JobStatus
from .models import VOCALS_GROUP, VOCALS_PRESET, WHISPER_GROUP, ModelError, ModelStore
from .options import whisper_models
from .util import write_json

WHISPER = "/opt/whisper/whisper-cli"
# Present only for a base image with a GPU backend, which gpu-backend names (whisper-gpu.sh).
WHISPER_GPU = "/opt/whisper/gpu/whisper-cli"
WHISPER_GPU_BACKEND = Path("/opt/whisper/gpu-backend")
GPU_WORK_MIB = 1200  # buffers of the decoder and the word timing beside the weights
BEAT_TOOL = Path(__file__).parent.parent / "audio_tools" / "beat.mjs"
RATE = 16000
WINDOW = 14.0
OVERLAP = 3.0
UNCERTAIN = 0.75
PITCHES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
CHORD_ROOT = re.compile(r"([A-G])([#b]?)(.*)")
SUBTITLE_TEXT = re.compile(r"amara\.org|felirat(?:ok)?at? készítette|köszönöm,? hogy (?:megnézted|megtaláltad)|^namaste[.!]*$", re.I)
HU_VOWEL = re.compile(r"[aáeéiíoóöőuúüű]", re.IGNORECASE)
HU_ONSET = re.compile(r"(?:dzs|cs|dz|gy|ly|ny|sz|ty|zs|[^\W\d_])$", re.IGNORECASE)


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    score: float = 1.0


@dataclass(frozen=True)
class Transcript:
    words: Sequence[Word]
    alternate: Sequence[Word]
    language: str
    separated: bool = False


@dataclass(frozen=True)
class Rhythm:
    bpm: int
    beats: Sequence[float]
    meter: int = 0
    phase: int = 0

    @property
    def period(self) -> float:
        return 60 / self.bpm if self.bpm else 0.4


def _read_words(body: dict, offset: float, limit: float) -> List[Word]:
    words = []
    for segment in body.get("transcription", []):
        text = segment["text"].strip()
        if not text or SUBTITLE_TEXT.search(text):
            continue
        groups = []
        for token in segment.get("tokens", []):
            value = token["text"]
            if not value or value.startswith("[_"):
                continue
            if not groups or value[0].isspace():
                groups.append([])
            groups[-1].append(token)
        for group in groups:
            label = "".join(t["text"] for t in group).strip()
            if not label:
                continue
            first, last = group[0], group[-1]
            start = first.get("t_dtw", -1)
            start = start / 100 if start >= 0 else first["offsets"]["from"] / 1000
            end = last["offsets"]["to"] / 1000
            if 0 <= start < limit:
                score = sum(t.get("p", 0) for t in group) / len(group)
                words.append(Word(label, offset + start, offset + min(limit, start + 1.8, max(start, end)), score))
    return words


def _norm_word(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _nearest(starts: Sequence[float], time: float) -> int:
    right = bisect_left(starts, time)
    return min(range(max(0, right - 1), min(len(starts), right + 1)), key=lambda i: abs(starts[i] - time))


def _vocal_words(vocals: Sequence[Word], mix: Sequence[Word]) -> List[Word]:
    """Use matched mix durations and remove isolated, weak words unsupported by the mix."""
    starts = [word.start for word in mix]
    result = []
    for i, word in enumerate(vocals):
        previous = vocals[i - 1].start if i else word.start
        following = vocals[i + 1].start if i + 1 < len(vocals) else word.start
        match = mix[_nearest(starts, word.start)] if starts else None
        nearby = match and abs(match.start - word.start) < 0.45
        if starts and not nearby and word.score < UNCERTAIN and min(word.start - previous, following - word.start) > 2:
            continue
        end = match.end if nearby and _norm_word(match.text) == _norm_word(word.text) else word.end
        if i + 1 < len(vocals):
            end = min(end, following)
        result.append(Word(word.text, word.start, max(word.start, end), word.score))
    return result


def _merge_windows(windows: Sequence[Tuple[float, float, Sequence[Word]]]) -> List[Word]:
    """Use the centre of each window, deduplicating only neighbouring overlapping words."""
    merged = []
    for index, (start, end, words) in enumerate(windows):
        lo = (start + max(start, windows[index - 1][1])) / 2 if index else start
        hi = (end + min(end, windows[index + 1][0])) / 2 if index + 1 < len(windows) else end
        for word in sorted(words, key=lambda item: item.start):
            if not (lo <= word.start < hi) or word.score < 0.20:
                continue
            if merged and _norm_word(merged[-1].text) == _norm_word(word.text) and word.start - merged[-1].start < 0.28:
                if word.score > merged[-1].score:
                    merged[-1] = word
                continue
            merged.append(word)
    return merged


def _combine_words(continuous: Sequence[Word], windowed: Sequence[Word]) -> List[Word]:
    """Keep the continuous reading for context and use corroborated window timings."""
    if not continuous:
        return list(windowed)
    matches = SequenceMatcher(None, [_norm_word(word.text) for word in continuous],
                              [_norm_word(word.text) for word in windowed], autojunk=False)
    anchors = {a + i: windowed[b + i] for a, b, count in matches.get_matching_blocks()
               if count >= 2 for i in range(count)}
    combined = []
    for i, word in enumerate(continuous):
        anchor = anchors.get(i)
        if anchor and (abs(anchor.start - word.start) < 2 or i < 2):
            word = Word(word.text, anchor.start, anchor.end, word.score)
        if word.score < 0.20:
            continue
        if combined and word.start < combined[-1].start:
            start = combined[-1].start
            word = Word(word.text, start, max(start, word.end), word.score)
        combined.append(word)
    return combined


def _read_rhythm(body: dict, changes: Sequence[Change], time_signature: str = "auto") -> Rhythm:
    bpm = body.get("bpm")
    beats = tuple(float(t) for t in body.get("beats", ()) if math.isfinite(float(t)))
    selected_meter = {"3/4": 3, "4/4": 4}.get(time_signature, 0)
    if not bpm or not 40 <= bpm <= 240 or len(beats) < 12 or body.get("confidence", 0) < 0.15:
        return Rhythm(0, (), selected_meter)
    counts = [0] * len(beats)
    for change in changes:
        if change.chord and change.time < min(50, beats[-1]):
            previous = bisect_right(beats, change.time) - 1
            nearby = range(max(0, previous), min(len(beats), previous + 2))
            nearest = min(nearby, key=lambda i: abs(beats[i] - change.time))
            counts[nearest] += 1
    meters = [selected_meter] if selected_meter else [3, 4]
    events = sum(counts)
    scores = []
    for meter in meters:
        phases = [sum(counts[phase::meter]) for phase in range(meter)]
        phase = max(range(meter), key=phases.__getitem__)
        scores.append((meter * phases[phase] / max(1, events), meter, phase))
    score, meter, phase = max(scores)
    if len(meters) > 1 and (events < 12 or score < 1.3 or score - min(scores)[0] < 0.15):
        return Rhythm(round(bpm), beats)
    return Rhythm(round(bpm), beats, meter, phase)


def _root(label: str) -> Tuple[int, bool]:
    match = CHORD_ROOT.fullmatch(label)
    natural = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    return (natural[match[1]] + (match[2] == "#") - (match[2] == "b")) % 12, bool(
        re.match(r"m(?!aj)", match[3]))


def _key(changes: Sequence[Change], start: float, end: float) -> str:
    exposure = [0.0] * 12
    for change, following in zip(changes, list(changes[1:]) + [Change(end, "")]):
        weight = min(end, following.time) - max(start, change.time)
        if weight <= 0 or not change.chord:
            continue
        root, minor = _root(change.chord)
        for interval, gain in ((0, 1.0), (3 if minor else 4, 0.8), (7, 0.7)):
            exposure[(root + interval) % 12] += weight * gain
    if not any(exposure):
        return ""
    major = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
    minor = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
    scored = []
    for profile, suffix in ((major, ""), (minor, "m")):
        average = sum(profile) / 12
        scale = math.sqrt(sum((value - average) ** 2 for value in profile))
        for root, name in enumerate(PITCHES):
            scored.append((sum((profile[i] - average) * exposure[(root + i) % 12] for i in range(12)) / scale,
                           name + suffix))
    return max(scored)[1]


def _label(chord: str, system: str) -> str:
    if system != "G":
        return chord
    return re.sub(r"(^|/)(Bb|B)(?![#b])", lambda m: m[1] + ("B" if m[2] == "Bb" else "H"), chord)


def _lines(words: Sequence[Word], rhythm: Rhythm) -> List[List[Word]]:
    result, line = [], []
    for word in words:
        if line:
            previous = line[-1]
            elapsed = word.start - line[0].start
            sentence_end = previous.text.endswith((".", "!", "?")) and word.text[0].isupper()
            if (sentence_end or (len(line) >= 2 and word.start - previous.end > 1.15) or elapsed > 9 * rhythm.period
                    or (len(line) >= 3 and previous.text.endswith((",", ".", "!", "?"))
                        and elapsed >= 4 * rhythm.period)):
                result.append(line)
                line = []
        line.append(word)
    if line:
        result.append(line)
    return result


def _apply_reference(words: Sequence[Word], supplied: str) -> List[List[Word]]:
    """Leave uncertain reference text alone if the recognizer cannot establish enough anchors."""
    rows = [line.split() for line in supplied.splitlines() if line.strip()]
    reference = [word for line in rows for word in line]
    if not reference or not words:
        return []
    match = SequenceMatcher(None, [_norm_word(word) for word in reference],
                            [_norm_word(word.text) for word in words], autojunk=False)
    anchors = {a + i: words[b + i] for a, b, count in match.get_matching_blocks() for i in range(count)}
    if len(anchors) < 0.7 * len(reference):
        return []
    indexes = sorted(anchors)
    result = []
    index = 0
    for row in rows:
        line = []
        for word in row:
            if index in anchors:
                anchor = anchors[index]
                line.append(Word(word, anchor.start, anchor.end, anchor.score))
            else:
                right = bisect_right(indexes, index)
                if 0 < right < len(indexes):
                    a, b = indexes[right - 1:right + 1]
                    start = anchors[a].end
                    width = max(0.0, anchors[b].start - start) / (b - a)
                    start += (index - a - 1) * width
                else:
                    start = anchors[indexes[0]].start if not right else anchors[indexes[-1]].end
                    width = 0
                line.append(Word(word, start, start + width, 0))
            index += 1
        result.append(line)
    return result


def _chord_at(changes: Sequence[Change], starts: Sequence[float], second: float) -> str:
    index = bisect_right(starts, second) - 1
    return changes[index].chord if index >= 0 else ""


def _grid(changes: Sequence[Change], starts: Sequence[float], rhythm: Rhythm, start: float, end: float,
          label: str, system: str) -> List[str]:
    anchors = [(i, b) for i, b in enumerate(rhythm.beats) if start - 0.10 <= b < end - 0.07]
    if rhythm.meter and len(anchors) >= rhythm.meter:
        bars = [[]]
        for index, beat in anchors:
            if bars[-1] and index % rhythm.meter == rhythm.phase:
                bars.append([])
            bars[-1].append(_label(_chord_at(changes, starts, beat + rhythm.period * 0.40), system) or ".")
        cells = [" ".join(chord if k == 0 or chord != bar[k - 1] else "." for k, chord in enumerate(bar))
                 if len(set(bar)) > 1 else bar[0] for bar in bars]
        rows = ["| " + " | ".join(cells[i:i + 4]) + " |" for i in range(0, len(cells), 4)]
    else:
        chords = [_label(chord, system) for chord in [_chord_at(changes, starts, start)] +
                  [c.chord for c in changes if start < c.time < end] if chord]
        rows = [" ".join(chords[i:i + 8]) for i in range(0, len(chords), 8)]
    return [f"{{start_of_grid: {label}}}", *rows, "{end_of_grid}"] if rows else []


def _syllable_positions(word: str) -> List[int]:
    vowels = list(HU_VOWEL.finditer(word))
    positions = [0]
    for previous, following in zip(vowels, vowels[1:]):
        onset = HU_ONSET.search(word[previous.end():following.start()])
        positions.append(previous.end() + onset.start() if onset else following.start())
    return positions


def _singing_line(words: Sequence[Word], changes: Sequence[Change], starts: Sequence[float],
                  system: str, lead: float, syllables: bool) -> str:
    placed = [{} for _ in words]
    anchors = []
    for index, word in enumerate(words):
        positions = _syllable_positions(word.text) if syllables else [0]
        end = min(word.end, words[index + 1].start) if index + 1 < len(words) else word.end
        for i, position in enumerate(positions):
            anchors.append((word.start + i * max(0, end - word.start) / len(positions), index, position))
    first = _chord_at(changes, starts, words[0].start + lead)
    if first:
        placed[0][0] = [first]
    for change in changes:
        if change.chord and words[0].start + lead < change.time <= words[-1].end:
            _, word, position = min(anchors, key=lambda anchor: abs(anchor[0] - change.time))
            group = placed[word].setdefault(position, [])
            if not group or group[-1] != change.chord:
                group.append(change.chord)
    out = []
    for word, positions in zip(words, placed):
        text = word.text.translate(_LITERAL)
        for position, chords in sorted(positions.items(), reverse=True):
            inline = "".join(f"[{_label(chord, system)}]" for chord in chords)
            text = text[:position] + inline + text[position:]
        out.append(text)
    return " ".join(out)


def _headers(metadata: dict) -> List[str]:
    return [f"{{{key}: {' '.join(str(value).split()).translate(_LITERAL)}}}"
            for key, value in metadata.items() if value]


def song_chart(metadata: dict, changes: Sequence[Change], rhythm: Rhythm, lines: Sequence[Sequence[Word]],
               duration: float, system: str) -> str:
    headers = _headers(metadata)
    starts = [change.time for change in changes]
    if not lines:
        return "\n".join(headers + _grid(changes, starts, rhythm, 0, duration, "Chords", system)) + "\n"
    first = lines[0][0].start
    minimum_gap = max(2.5, 6 * rhythm.period)
    result = headers + _grid(changes, starts, rhythm, 0, first, "Intro", system) if first > minimum_gap else headers
    verse, vamp = 0, 0
    previous_end, verse_start = 0.0, 0.0
    for line in lines:
        start = line[0].start
        gap = start - previous_end
        if not verse or gap > minimum_gap or (start - verse_start > 30 * rhythm.period and gap > 0.65 * rhythm.period):
            if verse:
                result.append("{end_of_verse}")
                if gap > minimum_gap:
                    vamp += 1
                    result.extend(_grid(changes, starts, rhythm, previous_end, start, f"Vamp {vamp}", system))
            verse += 1
            verse_start = start
            result.append(f"{{start_of_verse: Verse {verse}}}")
        result.append(_singing_line(line, changes, starts, system, rhythm.period * 0.25, metadata.get("language") == "hu"))
        previous_end = max(line[-1].end, line[-1].start)
    result.append("{end_of_verse}")
    if duration - previous_end > minimum_gap:
        result.extend(_grid(changes, starts, rhythm, previous_end, duration, "Outro", system))
    return "\n".join(result) + "\n"


def _enhance(job: Job, status: JobStatus, folder: Path, low: int, high: int):
    """Keep the centre of the stereo recording and band-limit it for the singing recognizer."""
    import numpy as np
    from scipy import ndimage, signal

    raw = folder / "stereo.raw"
    _run(["ffmpeg", "-nostdin", "-v", "error", *MEDIA_INPUT,
          "-map", "0:a:0", "-ac", "2", "-ar", str(RATE), "-f", "f32le", str(raw)], status,
         job.work_dir / "speech-decode.txt", job.work_dir / "speech-decode.log", "Could not prepare singing audio",
         input_file=job.input_path)
    stereo = np.fromfile(raw, dtype="<f4").reshape(-1, 2).T
    mid = (stereo[0] + stereo[1]) * 0.5
    side = (stereo[0] - stereo[1]) * 0.5
    # Work in blocks with overlap so large recordings don't require a track-length STFT.
    pcm = np.empty_like(mid)
    block, pad = RATE * 30, RATE // 4
    status.report(low, "prepare-vocals")
    sos = signal.butter(5, (145, 5200), btype="bandpass", fs=RATE, output="sos")
    for start in range(0, len(mid), block):
        status.check()
        lo, hi = max(0, start - pad), min(len(mid), start + block + pad)
        sample = mid[lo:hi]
        if len(sample) >= 1024 and np.max(np.abs(side[lo:hi])) > 1e-4:
            _, _, mixed = signal.stft(sample, nperseg=1024, noverlap=768)
            _, _, sides = signal.stft(side[lo:hi], nperseg=1024, noverlap=768)
            amplitude = np.abs(mixed)
            side_rms = np.sqrt(ndimage.gaussian_filter(np.abs(sides) ** 2, sigma=(1.1, 1.2)))
            center = np.clip((amplitude - side_rms) / (amplitude + 1e-8), 0, 1)
            _, sample = signal.istft(mixed * (0.06 + 0.94 * center) ** 1.7, nperseg=1024, noverlap=768)
            sample = sample[:hi - lo]
        sample = signal.sosfiltfilt(sos, sample)
        end = min(start + block, len(mid))
        pcm[start:end] = sample[start - lo:end - lo]
        status.report(low + (high - low) * end // len(mid), "prepare-vocals",
                      detail=f"{_audio_time(end / RATE)} / {_audio_time(len(mid) / RATE)}")
    return (pcm * (0.97 * 32767 / max(0.02, np.max(np.abs(pcm))))).astype("<i2")


class _WhisperProgress:
    """Track the original recording and the second pass's audio inputs."""

    def __init__(self, status: JobStatus, low: int, duration: float, clips: int, *, separated: bool = False,
                 require_gpu: bool = False):
        self.status = status
        self.low = low
        self.duration = duration
        self.clips = clips
        self.separated = separated
        self.require_gpu = require_gpu
        # Each short clip needs one encoder pass. Estimate the full mix's share in 30-second blocks.
        full_passes = max(1, math.ceil(duration / 30))
        second_passes = full_passes if separated else clips
        self.split = low + round((88 - low) * full_passes / (full_passes + second_passes))
        self.index = -1

    def __call__(self, line: str) -> None:
        # whisper.cpp can continue with the CPU backend after a failed GPU initialisation.
        if self.require_gpu and line.startswith(("whisper_backend_init_gpu: no GPU found",
                                                "whisper_backend_init_gpu: failed to initialize ")):
            raise RuntimeError("Whisper could not initialise the GPU: " + line.partition(": ")[2])
        if line.startswith("main: processing '"):
            self.index += 1
            progress = 0
        elif line.startswith("output_json: saving output to "):
            progress = 100
        elif match := re.fullmatch(r"whisper_print_progress_callback: progress =\s*(\d+)%", line):
            progress = min(100, int(match[1]))
        else:
            return
        if self.index == 0:
            completed = _audio_time(self.duration * progress / 100)
            self.status.report(self.low + (self.split - self.low) * progress // 100, "recognize-singing",
                               detail=f"{completed} / {_audio_time(self.duration)}")
        elif self.index == 1 and self.separated:
            completed = _audio_time(self.duration * progress / 100)
            self.status.report(self.split + (88 - self.split) * progress // 100, "recognize-vocals",
                               detail=f"{completed} / {_audio_time(self.duration)}")
        elif 1 <= self.index <= self.clips:
            fraction = (self.index - 1 + progress / 100) / self.clips
            self.status.report(self.split + int((88 - self.split) * fraction), "recognize-vocal-clips",
                               detail=f"Clip {self.index} / {self.clips} · {progress}%")


def _whisper_gpu(setting: str, size: int, status: JobStatus, lister) -> Optional[int]:
    """The GPU that Whisper should run on (its index within the backend), None for the CPU.

    ``auto`` takes the GPU with the most free memory if the model fits in it; ``gpu`` takes that GPU
    whatever is free, and fails without one.
    """
    if setting == "cpu":
        return None
    try:
        backend = WHISPER_GPU_BACKEND.read_text(encoding="utf-8").strip()
    except OSError:
        backend = ""
    devices = [device for device in lister() if device.backend == backend] if backend else []
    if not devices:
        if setting == "gpu":
            raise RuntimeError("Whisper has no GPU to run on (set the Whisper device to Auto or CPU)")
        return None
    best = max(devices, key=lambda device: device.free_mib)
    needed = math.ceil(size / 1024 ** 2) + GPU_WORK_MIB
    if setting == "auto" and best.free_mib < needed:
        status.log(f"Whisper runs on the CPU: it needs about {needed} MiB of GPU memory, "
                   f"{best.free_mib} MiB is free")
        return None
    return int(re.search(r"\d*$", best.name)[0] or 0)


def eta_keys(options: Mapping, device: Optional[str] = None) -> List[str]:
    """The kinds of audio job for the remaining-time estimate, the most specific first."""
    parts = [str(options.get("audio_whisper_model") or "")]
    parts += [name for name, key in (("vocals", "audio_vocal_filter"), ("review", "audio_lyric_review"),
                                     ("lyrics", "audio_lyrics")) if options.get(key)]
    base = "audio-song|" + "+".join(parts)
    return ([base + "|" + device] if device else []) + [base]


class SongRunner:
    def __init__(self, models: ModelStore, review=None, devices=llm.list_devices):
        self.models = models
        self.review = review
        self.devices = devices

    def _audio_model(self, group, name, job: Job, status: JobStatus, low: int, high: int) -> List[Path]:
        files = self.models.files(group, name)
        missing = [file for file in files if not self.models.in_cache(file)]
        local = missing and all(self.models.local_source(file) for file in missing)
        stage = "import-audio-model" if local else "download-audio-model"

        def transfer(done, total):
            status.report(low + (high - low) * done // max(total, 1), stage,
                          detail=f"{files[0].name} · {_transfer_detail(done, total)}")

        return self.models.ensure(group, name, offline=bool(job.options.get("offline")),
                                  status=status, transfer=transfer)

    def _recognize_words(self, job: Job, status: JobStatus, folder: Path, duration: float) -> Transcript:
        name = job.options["audio_whisper_model"]
        whisper = whisper_models(self.models.catalogue)[name]
        model, = self._audio_model(WHISPER_GROUP, name, job, status, 11, 17)
        status.report(18, "prepare-vocals")
        whole = folder / "song.wav"
        _run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(folder / "audio.wav"), "-ar", str(RATE), str(whole)],
             status, job.work_dir / "speech-resample.txt", job.work_dir / "speech-resample.log",
             "Could not resample the song")
        vocals = None
        use_separator = job.options.get("audio_vocal_filter")
        if use_separator:
            try:
                with self.models.use_audio_model(VOCALS_GROUP, VOCALS_PRESET):
                    graph, _ = self._audio_model(VOCALS_GROUP, VOCALS_PRESET, job, status, 19, 23)
                    vocals = audio_vocals.separate(job, status, folder, graph, duration)
            except (ModelError, OSError, RuntimeError) as exc:
                status.log(f"Vocal separation skipped: {exc}")
        whisper_start = 45 if use_separator else 25
        windows = []
        if vocals is None:
            pcm = _enhance(job, status, folder, 41 if use_separator else 18, 43 if use_separator else 23)
            status.report(whisper_start - 1, "prepare-vocal-clips")
            for i in range(0, len(pcm), round((WINDOW - OVERLAP) * RATE)):
                stop = min(len(pcm), i + round(WINDOW * RATE))
                if stop - i < RATE:
                    break
                path = folder / f"window-{i}.wav"
                with wave.open(str(path), "wb") as clip:
                    clip.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    clip.writeframes(pcm[i:stop].tobytes())
                windows.append((i / RATE, stop / RATE, path))
        language = job.options["audio_language"]
        args = ["-m", str(model), "-l", language, "-t", str(min(8, os.cpu_count() or 1)),
                "-ojf", "-mc", "0", "-nfa", "-dtw", whisper["dtw"], "-pp"]
        for path in [whole] + ([vocals] if vocals is not None else [path for _, _, path in windows]):
            args.extend(("-f", str(path)))
        device_setting = job.options.get("audio_whisper_device") or "auto"
        gpu = _whisper_gpu(device_setting, whisper["size"], status, self.devices)
        status.expect(eta_keys(job.options, "cpu" if gpu is None else "gpu"), setup=job.eta_setup)

        def transcribe(device: Optional[int]) -> None:
            status.check()
            status.log(f"Transcribing with Whisper {whisper['label']} on the {'CPU' if device is None else 'GPU'}")
            status.report(whisper_start, "load-whisper")
            command, env = [WHISPER], None
            if device is not None:
                command, env = [WHISPER_GPU, "-dev", str(device)], llm.server_environment(WHISPER_GPU)
            _run(command + args, status, job.work_dir / "whisper.txt", job.work_dir / "whisper.log",
                 "Whisper could not read the singing", timeout=max(240, 6 * duration), env=env,
                 on_progress=_WhisperProgress(status, whisper_start, duration, len(windows),
                                              separated=vocals is not None, require_gpu=device is not None))

        try:
            transcribe(gpu)
        except (OSError, RuntimeError) as exc:
            if gpu is None or device_setting == "gpu":
                raise
            status.log(f"Whisper failed on the GPU, trying the CPU: {exc}")
            transcribe(None)
        status.report(89, "align-lyrics")
        continuous = json.loads(whole.with_suffix(".wav.json").read_text(encoding="utf-8"))
        raw = _read_words(continuous, 0, duration)
        if vocals is not None:
            vocal_body = json.loads(vocals.with_suffix(".wav.json").read_text(encoding="utf-8"))
            isolated = _read_words(vocal_body, 0, duration)
            if isolated:
                mix = sorted((word for word in raw if word.score >= 0.20), key=lambda word: word.start)
                if language == "auto":
                    language = vocal_body.get("result", {}).get("language", language)
                return Transcript(_vocal_words(isolated, mix), mix, language, separated=True)
            status.log("Whisper found no words in the isolated vocal track. Using the full recording.")
        pieces, languages = [], []
        for start, end, path in windows:
            body = json.loads(path.with_suffix(".wav.json").read_text(encoding="utf-8"))
            pieces.append((start, end, _read_words(body, start, end - start)))
            if body.get("result", {}).get("language"):
                languages.append(body["result"]["language"])
        if language == "auto":
            language = (max(dict.fromkeys(languages), key=languages.count) if languages
                        else continuous.get("result", {}).get("language", "auto"))
        clips = _merge_windows(pieces)
        return Transcript(_combine_words(raw, clips), clips, language)

    def __call__(self, job: Job, status: JobStatus, decoded: Path, changes: Sequence[Change], duration: float) -> str:
        work = job.work_dir
        folder = decoded.parent
        info, beat_file = folder / "tags.json", work / "beats.json"
        review = job.options.get("audio_lyric_review") and self.review and not job.options.get("audio_lyrics")
        status.expect(eta_keys(job.options), units=duration / 60, setup=["load-lyric-model"] if review else [])
        status.report(8, "read-audio-tags")
        _run(["ffprobe", "-v", "error", *MEDIA_INPUT, "-show_entries", "format_tags", "-of", "json"],
             status, info, work / "metadata.log", "Could not read audio metadata", input_file=job.input_path)
        tags = {key.lower(): value for key, value in json.loads(info.read_text(encoding="utf-8"))
                .get("format", {}).get("tags", {}).items()}
        title = job.options.get("audio_title") or tags.get("title") or Path(job.name).stem
        status.report(10, "detect-beats")
        _run(["node", str(BEAT_TOOL), str(decoded)], status, beat_file, work / "beat.log", "Could not estimate the beat")
        rhythm = _read_rhythm(json.loads(beat_file.read_text(encoding="utf-8")), changes, job.options["audio_time"])
        supplied = job.options.get("audio_lyrics") or ""
        plain, timed = _lyrics_rows(supplied)
        key = _key(changes, 0, min(duration, 35))
        system = job.options["audio_chord_system"]
        language = job.options["audio_language"]
        metadata = {"title": title, "composer": job.options.get("audio_composer") or tags.get("composer"),
                    "artist": tags.get("artist"), "key": _label(key, system), "tempo": rhythm.bpm,
                    "time": f"{rhythm.meter}/4" if rhythm.meter else "", "language": language if language != "auto" else ""}
        if timed and all(0 <= row.time < duration for row in timed):
            status.report(96, "align-lyrics")
            labeled = [Change(change.time, _label(change.chord, system)) for change in changes]
            chart, _ = make_chart(title, labeled, duration, supplied)
            status.log("Placed chords using the supplied lyric timestamps")
            return "\n".join(_headers(metadata)) + "\n" + chart.partition("\n")[2]
        with self.models.use_audio_model(WHISPER_GROUP, job.options["audio_whisper_model"]):
            transcript = self._recognize_words(job, status, folder, duration)
        words, language = transcript.words, transcript.language
        reference = _apply_reference(words, "\n".join(plain)) if supplied else []
        if supplied and not reference:
            status.log("Could not align the supplied lyrics. Used the recognizer's candidate words.")
        review = []
        if not reference and job.options.get("audio_lyric_review") and self.review:
            words, review = self.review(job, status, transcript)
        status.report(97, "align-lyrics")
        lines = reference or _lines(words, rhythm)
        status.log("Whisper found %d words. Check the lyrics and chord placement against the recording." % len(words))
        metadata["language"] = language if language != "auto" else ""
        if job.options.get("keep"):
            data = {"language": language, "whisper_model": job.options["audio_whisper_model"],
                    "words": [asdict(word) for word in words],
                    "lines": [[asdict(word) for word in line] for line in lines], "tempo": rhythm.bpm, "key": key}
            if job.options.get("audio_vocal_filter") or job.options.get("audio_lyric_review"):
                data.update(before_review=[asdict(word) for word in transcript.words],
                            alternate=[asdict(word) for word in transcript.alternate], review=review)
            if transcript.separated:
                data["vocal_model"] = VOCALS_PRESET
            write_json(work / "singing.json", data)
        return song_chart(metadata, changes, rhythm, lines, duration, system)
