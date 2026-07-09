#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODEL_PATH="${MODEL_PATH:-/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
PREFIX_FILE="${PREFIX_FILE:-prompts/cache/prefix_corpus_long.txt}"
QUERY_FILE="${QUERY_FILE:-prompts/cache/query_1.txt}"

CTX="${CTX:-4096}"
NGL="${NGL:-99}"
THREADS="${THREADS:-4}"
N_PREDICT="${N_PREDICT:-32}"
REPEATS="${REPEATS:-3}"

OUT_DIR="outputs/benchmark/prefix_cache_manager"
mkdir -p "${OUT_DIR}"

TS="$(date +%Y%m%d_%H%M%S)"
CSV_OUT="${OUT_DIR}/prefix_cache_manager_${TS}.csv"

cmake --build build_runtime -j"$(nproc)"

for max_entries in 1 2 3; do
  for repeat_id in $(seq 0 $((REPEATS - 1))); do
    case_name="prefix_cache_entries_${max_entries}"

    echo "============================================================"
    echo "[run] case=${case_name} repeat=${repeat_id}"
    echo "============================================================"

    ./build_runtime/prefix_cache_manager_bench \
      --model "${MODEL_PATH}" \
      --prefix-file "${PREFIX_FILE}" \
      --query-file "${QUERY_FILE}" \
      --ctx "${CTX}" \
      --ngl "${NGL}" \
      --threads "${THREADS}" \
      --max-cache-entries "${max_entries}" \
      --n-predict "${N_PREDICT}" \
      --csv-out "${CSV_OUT}" \
      --case-name "${case_name}" \
      --repeat-id "${repeat_id}"
  done
done

echo "[done] csv=${CSV_OUT}"

python3 scripts/summarize_prefix_cache_manager_benchmark.py "${CSV_OUT}"