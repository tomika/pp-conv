# Third-Party Notices

pp-conv's own code is licensed under the PolyForm Noncommercial License 1.0.0 (see
[LICENSE.md](LICENSE.md)). This repository contains no third-party code. The image that the
Dockerfile builds contains the following third-party software, each under its own license;
pp-conv runs them as separate programs or uses them as unmodified libraries.

## Downloaded by the image build (pinned by SHA-256 in packaging/deps.json)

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
  - Poppler utilities (poppler-utils: pdfinfo, pdfimages, pdftoppm): GNU General Public License v2 or
    v3; run as separate programs
  - Pillow: MIT-CMU (HPND) License
  - NumPy: BSD 3-Clause License
  - Python: Python Software Foundation License

## Vision models (not shipped)

The image contains no model. The models listed in `pic2chp_core/models.json` are downloaded
by the user at run time from Hugging Face, each under the license on its model card, for
example Qwen3.5 and Qwen3-VL: Apache License 2.0; GLM-OCR: MIT License; Gemma 4: see its
model card. The web page shows the license of every model before it is downloaded.
