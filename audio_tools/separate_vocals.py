"""Extract a mono vocal stem without shifting the original audio timeline."""

import os
import sys

sys.path.insert(0, "/opt/demucs")

import soundfile as sf
from demucs_onnx import Separator, SeparatorOptions, read_audio


def main(model, source, output):
    with Separator(model, SeparatorOptions(device="cpu", batch=1, threads=min(4, os.cpu_count() or 1))) as separator:
        audio = read_audio(source, separator.samplerate, separator.channels)
        vocal = separator.sources.index("vocals")
        # Stream only the vocal stem to disk. FFmpeg resamples it in a single pass.
        with sf.SoundFile(output, "w", samplerate=separator.samplerate, channels=1, subtype="FLOAT") as song:
            separator.separate(audio.samples, sink=lambda offset, block: song.write(block[vocal].mean(axis=0)),
                               progress=lambda done, total: print(f"chunks {done} {total}", file=sys.stderr, flush=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
