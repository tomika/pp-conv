#!/bin/sh
# Runs inside the llama.cpp Vulkan image: collects what the Vulkan backend adds to a build
# whose primary llama.cpp image is another one (CUDA): the ggml plugin and the Vulkan loader.
# Everything else the plugin links against (ggml, libstdc++, libc) the primary image has.
set -eu
out=$1
mkdir -p "$out"
[ -f /app/libggml-vulkan.so ] || { echo "graft: /app/libggml-vulkan.so is missing in the Vulkan image" >&2; exit 1; }
cp -L /app/libggml-vulkan.so "$out/"
loader=$(ldconfig -p | awk '$1 == "libvulkan.so.1" {print $NF; exit}')
[ -n "$loader" ] || { echo "graft: libvulkan.so.1 is missing in the Vulkan image" >&2; exit 1; }
cp -L "$loader" "$out/libvulkan.so.1"
