#!/usr/bin/env bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${PROJECT_ROOT}/build_runtime/edge_llm_runtime"
OUT="${PROJECT_ROOT}/outputs/benchmark/runtime_smoke_qwen05b_q4.jsonl"

LLAMA_LIB_DIR="${PROJECT_ROOT}/third_party/llama.cpp/build/bin"
export LD_LIBRARY_PATH="${LLAMA_LIB_DIR}:${LD_LIBRARY_PATH:-}"

MODEL_PATH="/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf"

if [[ ! -x "${BIN}" ]]; then
  echo "[error] binary not found: ${BIN}"
  echo "Run: scripts/build_cpp_runtime.sh"
  exit 1
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "[error] model not found: ${MODEL_PATH}"
  echo "Use: find /home/seeed/models -iname '*.gguf' | head"
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/outputs/benchmark"

"${BIN}" \
  --model "${MODEL_PATH}" \
  --prompt "You are running the first real llama.cpp model loading smoke test on Jetson." \
  --n-predict 8 \
  --ctx 2048 \
  --ngl 999 \
  --threads 4 \
  --output "${OUT}"

echo "[ok] JSONL output:"
tail -n 5 "${OUT}"