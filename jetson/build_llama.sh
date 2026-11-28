#!/bin/bash
# Build llama.cpp (llama-server, llama-cli, llama-bench) with CUDA for Jetson Orin (compute capability 8.7), at the same
# commit as the workstation runs. JetPack 6 (CUDA 12.x, nvcc in /usr/local/cuda/bin).
#   ./build_llama.sh [dir, default ~/llama.cpp]        JOBS=4 ./build_llama.sh   (fewer jobs if the build OOMs)
set -euo pipefail
COMMIT=0ec4027a2a0183de87c007069adddc06e665f7de      # = third_party/llama.cpp on the workstation
DIR=${1:-$HOME/llama.cpp}
JOBS=${JOBS:-$(( $(nproc) / 2 > 0 ? $(nproc) / 2 : 1 ))}   # nvcc needs ~1-2 GB per job; 8 GB modules swap at -j8
export PATH=/usr/local/cuda/bin:$PATH

command -v nvcc > /dev/null || { echo "nvcc not found: install JetPack's CUDA (sudo apt install nvidia-jetpack)"; exit 1; }
command -v cmake > /dev/null || { echo "cmake not found: sudo apt install cmake build-essential git"; exit 1; }
nvcc --version | tail -2
cat /etc/nv_tegra_release 2>/dev/null | head -1 || true

if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$DIR"
fi
git -C "$DIR" fetch origin
git -C "$DIR" checkout --detach $COMMIT

cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$DIR/build" --target llama-server llama-cli llama-bench -j "$JOBS"

"$DIR/build/bin/llama-server" --version
echo "built $DIR/build/bin/llama-server at $(git -C "$DIR" rev-parse --short HEAD)"
