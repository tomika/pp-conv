"""Isolate vocals while keeping the original recording timeline."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from .audio import MEDIA_INPUT, _run

RATE = 16000
SEPARATOR = Path(__file__).parent.parent / "audio_tools" / "separate_vocals.py"


def separate(job, status, folder, model, duration):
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
    status.report(41, "resample-vocals")
    _run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(stem), "-ar", str(RATE), str(output)],
         status, job.work_dir / "vocal-resample.txt", job.work_dir / "vocal-resample.log",
         "Could not resample the vocal stem")
    return output
