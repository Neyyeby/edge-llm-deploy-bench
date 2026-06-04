#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_ROOT="${THIRD_PARTY_ROOT:-$PROJECT_ROOT/third_party}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$THIRD_PARTY_ROOT/llama.cpp}"
JOBS="${JOBS:-4}"
CUDA_ARCH="${CUDA_ARCH:-87}"

echo "============================================================"
echo " Build llama.cpp with CUDA backend"
echo "============================================================"
echo "[info] PROJECT_ROOT     = $PROJECT_ROOT"
echo "[info] THIRD_PARTY_ROOT = $THIRD_PARTY_ROOT"
echo "[info] LLAMA_CPP_DIR    = $LLAMA_CPP_DIR"
echo "[info] JOBS             = $JOBS"
echo "[info] CUDA_ARCH        = $CUDA_ARCH"
echo

if ! command -v git >/dev/null 2>&1; then
  echo "[error] git not found"
  exit 1
fi

if ! command -v cmake >/dev/null 2>&1; then
  echo "[error] cmake not found"
  exit 1
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[error] nvcc not found. CUDA toolkit is required for GGML_CUDA build."
  exit 1
fi

mkdir -p "$THIRD_PARTY_ROOT"

# If a previous interrupted clone left a broken directory, remove it.
if [ -d "$LLAMA_CPP_DIR" ] && [ ! -d "$LLAMA_CPP_DIR/.git" ]; then
  echo "[warn] Found incomplete llama.cpp directory: $LLAMA_CPP_DIR"
  echo "[warn] Removing incomplete directory..."
  rm -rf "$LLAMA_CPP_DIR"
fi

if [ ! -d "$LLAMA_CPP_DIR/.git" ]; then
  echo "[info] cloning llama.cpp into project third_party directory..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
else
  echo "[info] llama.cpp already exists."
  echo "[info] fetching latest metadata..."
  git -C "$LLAMA_CPP_DIR" fetch --all --prune || true
fi

cd "$LLAMA_CPP_DIR"

echo
echo "==================== llama.cpp git info ===================="
git status --short
git rev-parse HEAD
git log -1 --oneline

echo
echo "==================== configure ===================="
rm -rf build

cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"

echo
echo "==================== build ===================="
cmake --build build --config Release -j "$JOBS"

echo
echo "==================== build artifacts ===================="
find build/bin -maxdepth 1 -type f -executable | sort || true

echo
echo "==================== smoke test ===================="
if [ -x build/bin/llama-cli ]; then
  echo "[ok] llama-cli found"
  build/bin/llama-cli --help | head -30 || true
else
  echo "[warn] build/bin/llama-cli not found"
fi

if [ -x build/bin/llama-bench ]; then
  echo "[ok] llama-bench found"
  build/bin/llama-bench --help | head -30 || true
else
  echo "[warn] build/bin/llama-bench not found"
fi

if [ -x build/bin/llama-server ]; then
  echo "[ok] llama-server found"
  build/bin/llama-server --help | head -30 || true
else
  echo "[warn] build/bin/llama-server not found"
fi

echo
echo "============================================================"
echo " llama.cpp CUDA build finished."
echo "============================================================"
