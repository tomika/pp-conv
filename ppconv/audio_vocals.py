"""Extract vocal activity while keeping all offsets on the recording timeline."""
from __future__ import annotations

import re
import sys
import wave
from pathlib import Path

from .audio import MEDIA_INPUT, _run

RATE = 16000
FRAME = 0.04
SEPARATOR = Path(__file__).parent.parent / "audio_tools" / "separate_vocals.py"


def separate(job, status, folder, model, duration):
    import numpy as np

    original, stem, output = (folder / name for name in ("stereo.wav", "vocals.wav", "vocals-16k.wav"))
    _run(["ffmpeg", "-nostdin", "-v", "error", *MEDIA_INPUT,
          "-map", "0:a:0", "-ac", "2", "-ar", "44100", str(original)],
         status, job.work_dir / "vocal-decode.txt", job.work_dir / "vocal-decode.log",
         "Could not decode audio for vocal separation", input_file=job.input_path)
    status.report(24, "separate-vocals")

    def progress(line):
        if match := re.fullmatch(r"chunks (\d+) (\d+)", line):
            done, total = map(int, match.groups())
            if 0 < total and 0 <= done <= total:
                status.report(24 + 16 * done // total, "separate-vocals", detail=f"{done} / {total} chunks")

    _run([sys.executable, str(SEPARATOR), str(model), str(original), str(stem)],
         status, job.work_dir / "demucs.txt", job.work_dir / "demucs.log",
         "Demucs could not isolate the singing", timeout=max(180, 6 * duration), on_progress=progress)
    status.report(41, "find-vocal-regions")
    _run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(stem), "-ar", str(RATE), str(output)],
         status, job.work_dir / "vocal-resample.txt", job.work_dir / "vocal-resample.log",
         "Could not resample the vocal stem")
    with wave.open(str(output), "rb") as wav:
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return pcm


def activity(vocals, mix, sensitivity="normal"):
    """Return padded (start, end) intervals estimated from vocal and mixture energy."""
    import numpy as np
    from scipy.ndimage import uniform_filter1d

    size = round(FRAME * RATE)
    count = min(len(vocals), len(mix)) // size
    if not count:
        return []

    def energy(pcm):
        samples = pcm[:count * size].reshape(count, size).astype(np.float32) / 32768
        return np.sqrt(uniform_filter1d(np.mean(samples ** 2, axis=1), size=5, mode="nearest"))

    voice, mixture = energy(vocals), energy(mix)
    threshold = {"low": 1.25, "normal": 1.0, "high": 0.75}[sensitivity]
    floor = threshold * max(0.003, 0.26 * np.percentile(voice, 80))
    active = (voice >= floor) & (voice >= threshold * 0.24 * mixture)
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    regions = []
    for lo, hi in zip(edges[::2], edges[1::2]):
        if regions and lo - regions[-1][1] <= 20:
            regions[-1] = (regions[-1][0], hi)
        else:
            regions.append((lo, hi))
    return [(max(0.0, lo * FRAME - 0.32), min(len(vocals) / RATE, hi * FRAME + 0.32))
            for lo, hi in regions if (hi - lo) * FRAME >= 0.28]
