# pp-conv: pictures of song sheets (lyrics with chords) -> ChordPro with a llama.cpp vision model,
# and sheet music pictures/PDFs -> compressed MusicXML with Audiveris, as one REST service with
# a web page. FFmpeg and Chordino extract chords from audio. The vision model stays loaded
# between requests; with the "auto" operation the
# service decides from the picture itself which conversion and which result it needs.
#
# The image holds NO model: vision models are downloaded at run time, from the web page or by
# the first job that needs one, into /data/models (mount a volume at /data).
#
# Build:  build.cmd   (or: podman|docker|wslc build -t localhost/pp-conv:latest .)
#
# BASE is a llama.cpp server image; it supplies llama-server, its CPU backends and at most one
# GPU backend as a plugin (server-cuda: CUDA 12, server-cuda13: CUDA 13, server-vulkan,
# server: CPU only). GRAFT_VULKAN=1 adds the Vulkan plugin of VULKAN_BASE to a CUDA image.

ARG BASE=ghcr.io/ggml-org/llama.cpp:server-cuda
ARG VULKAN_BASE=${BASE}
ARG GRAFT_VULKAN=0

FROM ${VULKAN_BASE} AS vulkan-graft
ARG GRAFT_VULKAN
COPY packaging/graft-vulkan.sh /graft-vulkan.sh
RUN mkdir /graft && if [ "$GRAFT_VULKAN" = 1 ]; then sh /graft-vulkan.sh /graft; fi

FROM node:22-bookworm-slim@sha256:d20a7b8b4184bf74fe77499b5460a3d69e582bc733d50287e40c3fe791764851 AS musicxml
WORKDIR /musicxml
COPY musicxml/package.json musicxml/package-lock.json ./
RUN npm ci --omit=dev --ignore-scripts --no-audit --no-fund
WORKDIR /audio-tools
COPY audio_tools/package.json audio_tools/package-lock.json ./
RUN npm ci --omit=dev --ignore-scripts --no-audit --no-fund

# Pinned downloads (packaging/deps.json, SHA-256 checked by fetch.py): Audiveris with its own
# Java runtime, and the OCR data it reads titles, lyrics and chord names with.
FROM ${BASE} AS downloads
COPY packaging/deps.json packaging/fetch.py /fetch/
ARG OMR_LANGUAGES=eng,hun
RUN set -e; fetch="python3 /fetch/fetch.py --dest /tmp/dl"; mkdir -p /out/tessdata; \
    dpkg-deb -x "$($fetch --platform linux-x86_64 audiveris)" /out/deb; \
    mv /out/deb/opt/audiveris /out/audiveris; \
    for lang in $(echo "$OMR_LANGUAGES" | tr ',+' '  '); do \
      cp "$($fetch "tessdata-$lang")" "/out/tessdata/$lang.traineddata"; \
    done; \
    rm -rf /tmp/dl /out/deb

FROM ${BASE} AS audio
RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake g++ make libboost-dev libsndfile1-dev vamp-plugin-sdk
COPY packaging/deps.json packaging/fetch.py /fetch/
RUN set -e; mkdir -p /out/chordino /src; \
    cp "$(python3 /fetch/fetch.py --dest /tmp/dl chordino)" /out/chordino/source.tar.gz; \
    tar -xf /out/chordino/source.tar.gz --strip-components=1 -C /src; \
    cd /src; \
    g++ -D_VAMP_PLUGIN_IN_HOST_NAMESPACE -O2 -ffast-math chordextract.cpp Chordino.cpp \
        NNLSBase.cpp chromamethods.cpp viterbi.cpp nnls.c -o /out/chordino/chordextract -lsndfile -lvamp-hostsdk -ldl; \
    cp COPYING /out/chordino/COPYING
RUN set -e; mkdir -p /out/whisper /whisper; \
    tar -xf "$(python3 /fetch/fetch.py --dest /tmp/dl whisper-cpp)" --strip-components=1 -C /whisper; \
    cmake -S /whisper -B /whisper/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
      -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF; \
    cmake --build /whisper/build --target whisper-cli -j 4; \
    cp /whisper/build/bin/whisper-cli /whisper/LICENSE /out/whisper/

FROM ${BASE} AS whisper-gpu
COPY packaging/deps.json packaging/fetch.py packaging/whisper-gpu.sh /fetch/
RUN sh /fetch/whisper-gpu.sh /out/whisper

FROM ${BASE} AS vocal-separation
COPY packaging/deps.json packaging/fetch.py /fetch/
RUN set -e; mkdir -p /out /src; \
    fetch='python3 /fetch/fetch.py --dest /tmp/dl'; \
    tar -xf "$($fetch demucs-onnx)" --strip-components=1 -C /src; \
    cp -R /src/python/demucs_onnx /out/; cp /src/LICENSE /out/DEMUCS-ONNX-LICENSE; \
    python3 -m zipfile -e "$($fetch --platform linux-x86_64 onnxruntime)" /out

FROM ${BASE}
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1
# Pillow + numpy: picture preparation, the chord ruler and the automatic detection. Tesseract
# (hun/eng/osd) measures where the lyric words stand and turns pages upright; hunspell
# arbitrates between the model's and Tesseract's reading. fontconfig + a font: Java's font
# manager (Audiveris). poppler-utils (pdfinfo, pdfimages, pdftoppm): PDF pages as pictures for the
# automatic detection and for reading PDF song sheets. libgomp and, on a CUDA base, the CUDA 13
# runtime: what the GPU build of whisper.cpp links against.
ARG LANGUAGES="hun eng"
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates python3 python3-pil python3-numpy \
      tesseract-ocr tesseract-ocr-osd $(for l in $LANGUAGES; do echo tesseract-ocr-$l; done) \
      hunspell $(for l in $LANGUAGES; do case $l in hun) echo hunspell-hu;; eng) echo hunspell-en-us;; \
        deu) echo hunspell-de-de;; esac; done) \
      fontconfig fonts-dejavu-core poppler-utils libatomic1 ffmpeg libsndfile1 libvamp-hostsdk3v5 python3-scipy \
      python3-soundfile python3-packaging libgomp1 \
      $([ -f /app/libggml-cuda.so ] && echo cuda-cudart-13-0 libcublas-13-0) \
 && rm -rf /var/lib/apt/lists/*
COPY --from=vulkan-graft /graft/ /app/
COPY --from=downloads /out/audiveris /opt/audiveris
COPY --from=downloads /out/tessdata /opt/tessdata
COPY --from=audio /out/ /opt/
COPY --from=whisper-gpu /out/ /opt/
COPY --from=vocal-separation /out/ /opt/demucs/
COPY --from=musicxml /usr/local/bin/node /usr/local/bin/node
COPY --from=musicxml /usr/local/LICENSE /opt/pp-conv/musicxml/NODE-LICENSE
COPY --from=musicxml /musicxml/node_modules /opt/pp-conv/musicxml/node_modules
COPY --from=musicxml /audio-tools/node_modules /opt/pp-conv/audio_tools/node_modules
COPY audio_tools /opt/pp-conv/audio_tools
COPY musicxml /opt/pp-conv/musicxml
COPY pic2chp_core /opt/pp-conv/pic2chp_core
COPY pic2mxl_core /opt/pp-conv/pic2mxl_core
COPY ppconv /opt/pp-conv/ppconv
COPY pp-conv.py README.md LICENSE.md POLYFORM-NONCOMMERCIAL-1.0.0.txt THIRD_PARTY_NOTICES.md /opt/pp-conv/
# /data: settings, logs and models/ (mount a volume). HOME is world-writable so the image
# also runs as an arbitrary --user: Audiveris keeps its configuration there.
RUN python3 -m compileall -q /opt/pp-conv && mkdir -m 1777 /data /home/ppconv
ENV PPCONV_DATA=/data PPCONV_HOST=0.0.0.0 PPCONV_PORT=8787 \
    PIC2CHP_LLAMA_SERVER=/app/llama-server \
    PIC2MXL_AUDIVERIS=/opt/audiveris PIC2MXL_TESSDATA=/opt/tessdata \
    HOME=/home/ppconv
EXPOSE 8787
WORKDIR /opt/pp-conv
ENTRYPOINT ["python3", "-B", "/opt/pp-conv/pp-conv.py"]
CMD ["serve"]
LABEL org.opencontainers.image.title="pp-conv" \
      org.opencontainers.image.description="Song sheet and sheet music pictures -> ChordPro / MusicXML, as a REST service" \
      org.opencontainers.image.licenses="PolyForm-Noncommercial-1.0.0"
