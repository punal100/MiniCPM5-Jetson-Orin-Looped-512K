#!/usr/bin/env bash
# Build tc-mb/llama.cpp-omni for Jetson Orin Nano Super (CUDA sm_87) with project patches.
set -euo pipefail

WS="${LLM_WORKSPACE:-/home/nvidia/llm-workspace}"
REPO="$WS/engines/llama.cpp-omni"
BUILD_DIR="$REPO/build-cuda"
JOBS="${BUILD_JOBS:-4}"

export PATH=/usr/local/cuda/bin:$PATH

if [[ ! -d "$REPO" ]]; then
  mkdir -p "$WS/engines"
  git clone --depth 1 https://github.com/tc-mb/llama.cpp-omni.git "$REPO"
fi

cd "$REPO"

PATCH_DIR="${PATCH_DIR:-$WS/engines/patches}"
if [[ "${APPLY_PATCHES:-1}" == "1" && -d "${PATCH_DIR}" ]]; then
  for p in "${PATCH_DIR}"/*.patch; do
    [[ -f "$p" ]] || continue
    echo "[patch] Checking $(basename "$p")..."
    if git apply --check "$p" 2>/dev/null; then
      git apply "$p"
      echo "[patch] Applied $(basename "$p")"
    else
      echo "[patch] Already applied or skipped: $(basename "$p")"
    fi
  done
  # Overlay latest LoopV2 (format_version=2, Dual-Coda, concurrent seq64) C++ headers & sources
  [[ -f "${PATCH_DIR}/minicpm5-loop.h" ]] && cp -f "${PATCH_DIR}/minicpm5-loop.h" "$REPO/src/models/minicpm5-loop.h"
  [[ -f "${PATCH_DIR}/minicpm5-wsp.h" ]] && cp -f "${PATCH_DIR}/minicpm5-wsp.h" "$REPO/src/models/minicpm5-wsp.h"
  [[ -f "${PATCH_DIR}/minicpm5-moe.cpp" ]] && cp -f "${PATCH_DIR}/minicpm5-moe.cpp" "$REPO/src/models/minicpm5-moe.cpp"
  [[ -f "${PATCH_DIR}/llama-context.cpp" ]] && cp -f "${PATCH_DIR}/llama-context.cpp" "$REPO/src/llama-context.cpp"
  echo "[patch] Synced LoopV2 runtime sources (minicpm5-loop.h, minicpm5-wsp.h, minicpm5-moe.cpp, llama-context.cpp)"
fi

cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_OPENSSL=OFF

TARGETS=(llama-cli llama-bench llama-completion llama-perplexity)
if grep -q "add_executable(llama-server" tools/server/CMakeLists.txt 2>/dev/null; then
  TARGETS+=(llama-server)
fi

cmake --build "$BUILD_DIR" --config Release --target "${TARGETS[@]}" -j"$JOBS"
ls -lh "$BUILD_DIR/bin/"
