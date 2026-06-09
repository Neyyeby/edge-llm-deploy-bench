#!/usr/bin/env bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${PROJECT_ROOT}/build_runtime/edge_llm_runtime"
OUT="${PROJECT_ROOT}/outputs/benchmark/fake_cpp_runtime.jsonl"

if [[ ! -x "${BIN}" ]]; then
  echo "[error] binary not found: ${BIN}"
  echo "Run: scripts/build_cpp_runtime.sh"
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/outputs/benchmark"

"${BIN}" \
  --model "FAKE_QWEN_MODEL.gguf" \
  --prompt "You are running the first C++ RuntimeLab smoke test on Jetson." \
  --n-predict 16 \
  --ctx 2048 \
  --ngl 999 \
  --threads 4 \
  --output "${OUT}"

echo "[ok] JSONL output:"
tail -n 5 "${OUT}"
