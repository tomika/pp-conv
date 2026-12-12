# Third-Party Notices

pp-conv's own code is licensed under the PolyForm Noncommercial License 1.0.0 (see
[LICENSE.md](LICENSE.md)). The image that the Dockerfile builds contains the following
third-party software, each under its own license.

## MusicXML to ABC

- [PraiseProjector's MusicXML converter and xml2abc-js 122](musicxml/README.md) (LGPL).
  The source and license are included under `musicxml/` and in the image.
- Node.js (MIT and bundled component licenses), with its license file installed in
  `/opt/pp-conv/musicxml/NODE-LICENSE`.
- abcjs, fflate and @xmldom/xmldom (MIT), pinned by integrity in
  `musicxml/package-lock.json`. The packages include their licenses.

## Downloaded by the image build (pinned by SHA-256 in packaging/deps.json)

- [whisper.cpp 1.9.6](https://github.com/ggml-org/whisper.cpp/tree/v1.9.6) (MIT), with its license
  installed in `/opt/whisper/`. The selected [Whisper weights](https://huggingface.co/ggerganov/whisper.cpp)
  are downloaded separately at run time. The GPU build of `whisper-cli` and its ggml libraries come
  from the project's official CUDA or Vulkan image. An image on a CUDA base also installs the
  CUDA 13 runtime and cuBLAS from NVIDIA's repository, under the
  [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/).
- [Demucs ONNX](https://github.com/HRSadeghi/demucs-onnx/tree/757ab9face37c20edd2e08ac82410da82320763b)
  and [ONNX Runtime](https://onnxruntime.ai/) (MIT) for optional vocal separation, with licenses
  installed in `/opt/demucs/`. The [HTDemucs Fine-tuned vocal weights](https://huggingface.co/HRSadeghi/demucs-onnx/blob/9128f6ee0f1b8e333b5b8d12613aefb3bebc249a/htdemucs_ft_3.onnx)
  are downloaded separately at run time.
- [audiojs beat detection](https://github.com/audiojs/beat), pinned by integrity in
  `audio_tools/package-lock.json`. The packages include their licenses.
- [NNLS Chroma / Chordino](https://github.com/c4dm/nnls-chroma) (GPL-2.0-or-later), by Matthias
  Mauch and Chris Cannam at the Centre for Digital Music, Queen Mary University of London.
  The unmodified `chordextract` runs as a separate program. Its exact source archive and license
  are installed in `/opt/chordino/`.
- Audiveris 5.11.0 (optical music recognition, with its bundled Java runtime)
  - Project: https://github.com/Audiveris/audiveris
  - License: GNU Affero General Public License v3.0 (AGPL-3.0)
  - Source of the exact version: https://github.com/Audiveris/audiveris/tree/5.11.0
  - Used unmodified, as a separate program.
- Tesseract OCR language data 4.1.0 (eng, hun; for Audiveris)
  - Project: https://github.com/tesseract-ocr/tessdata
  - License: Apache License 2.0

## Base image

- llama.cpp server image (`ghcr.io/ggml-org/llama.cpp:server*`): llama.cpp and ggml
  - Project: https://github.com/ggml-org/llama.cpp
  - License: MIT License
  - The CUDA variants contain NVIDIA CUDA runtime libraries under the NVIDIA CUDA Toolkit
    End User License Agreement (https://docs.nvidia.com/cuda/eula/).
- Ubuntu packages of the base image and the ones the Dockerfile installs: their licenses are
  in the image under `/usr/share/doc/*/copyright`. Among them:
  - Tesseract OCR (tesseract-ocr, with the hun, eng and osd data): Apache License 2.0
  - Hunspell and the Hungarian (magyarispell) and English dictionaries: MPL / GPL / LGPL
  - Poppler utilities (poppler-utils: pdfinfo, pdfimages, pdftoppm, pdftohtml): GNU General Public License v2 or
    v3; run as separate programs
  - Pillow: MIT-CMU (HPND) License
  - NumPy: BSD 3-Clause License
  - Python: Python Software Foundation License
  - FFmpeg, libsndfile and the Vamp Host SDK are used by the audio conversion subprocesses.
  - SciPy (BSD 3-Clause License) is used for audio signal processing.

## Vision models (not shipped)

The image contains no model. The models listed in `pic2chp_core/models.json` are downloaded
by the user at run time from Hugging Face, each under the license on its model card, for
example Qwen3.5 and Qwen3-VL: Apache License 2.0; GLM-OCR: MIT License; Gemma 4: see its
model card. The web page shows the license of every model before it is downloaded.

[VisionPsy2-850M GGUF](https://huggingface.co/qvac/VisionPsy2-850M-GGUF) and
[LightOnOCR-3-1B GGUF](https://huggingface.co/prithivMLmods/LightOnOCR-3-1B-GGUF)
are available under Apache License 2.0. The VisionPsy2 repository includes its
[attributions](https://huggingface.co/qvac/VisionPsy2-850M-GGUF/blob/main/ATTRIBUTIONS.md).
