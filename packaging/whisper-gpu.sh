#!/bin/sh
# Runs on the llama.cpp base image: unpacks the GPU build of whisper-cli for the backend that
# image carries (CUDA, else Vulkan; nothing for a CPU-only base) from the official whisper.cpp
# image of the same release. It keeps its ggml libraries to itself, beside the binary.
set -eu
out=$1
mkdir -p "$out"
if [ -f /app/libggml-cuda.so ]; then
  backend=cuda; bin=app/build/bin; lib=app/build/bin
elif [ -f /app/libggml-vulkan.so ]; then
  backend=vulkan; bin=usr/local/bin; lib=usr/local/lib
else
  exit 0
fi
layer=$(python3 /fetch/fetch.py --dest /tmp/dl --platform linux-x86_64 "whisper-cpp-$backend")
mkdir -p /tmp/layer "$out/gpu"
tar -xzf "$layer" -C /tmp/layer
cp -P "/tmp/layer/$lib"/libggml*.so* "/tmp/layer/$lib"/libwhisper.so* "$out/gpu/"
cp "/tmp/layer/$bin/whisper-cli" "$out/gpu/"
echo "$backend" > "$out/gpu-backend"
rm -rf /tmp/dl /tmp/layer
