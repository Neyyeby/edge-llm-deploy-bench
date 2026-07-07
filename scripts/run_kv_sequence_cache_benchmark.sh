#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

BIN="${PROJECT_ROOT}/build_runtime/kv_sequence_cache_bench"

OUT_ROOT="${PROJECT_ROOT}/outputs/kv_sequence_cache"

TS="$(date +%Y%m%d_%H%M%S)"

RUN_DIR="${OUT_ROOT}/runs/${TS}"
LOG_DIR="${OUT_ROOT}/logs/${TS}"
SUMMARY_DIR="${OUT_ROOT}/summary"

mkdir -p "${RUN_DIR}" "${LOG_DIR}" "${SUMMARY_DIR}"

CSV_OUT="${RUN_DIR}/kv_sequence_cache_benchmark.csv"

PREFIX_FILE="prompts/cache/prefix_corpus_long.txt"
QUERY_FILE="prompts/cache/query_1.txt"

CTX=4096
NGL=99
THREADS=4
N_PREDICT=32
REPEATS=3

MODEL_05B="/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf"
MODEL_15B="/home/seeed/models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf"

echo "============================================================"
echo " KV Sequence Prefix Cache Benchmark"
echo "============================================================"
echo "[info] PROJECT_ROOT = ${PROJECT_ROOT}"
echo "[info] BIN          = ${BIN}"
echo "[info] RUN_DIR      = ${RUN_DIR}"
echo "[info] LOG_DIR      = ${LOG_DIR}"
echo "[info] CSV_OUT      = ${CSV_OUT}"
echo "[info] CTX          = ${CTX}"
echo "[info] NGL          = ${NGL}"
echo "[info] THREADS      = ${THREADS}"
echo "[info] N_PREDICT    = ${N_PREDICT}"
echo "[info] REPEATS      = ${REPEATS}"
echo "============================================================"

if [[ ! -x "${BIN}" ]]; then
  echo "[info] benchmark binary not found, building..."
  cmake --build build_runtime -j"$(nproc)"
fi

declare -a MODEL_CASES=()

if [[ -f "${MODEL_05B}" ]]; then
  MODEL_CASES+=("qwen05b_q4:${MODEL_05B}")
else
  echo "[warn] missing model: ${MODEL_05B}"
fi

if [[ -f "${MODEL_15B}" ]]; then
  MODEL_CASES+=("qwen15b_q4:${MODEL_15B}")
else
  echo "[warn] missing model: ${MODEL_15B}"
fi

if [[ "${#MODEL_CASES[@]}" -eq 0 ]]; then
  echo "[error] no model found"
  exit 1
fi

for MODEL_CASE in "${MODEL_CASES[@]}"; do
  CASE_NAME="${MODEL_CASE%%:*}"
  MODEL_PATH="${MODEL_CASE#*:}"

  for PREFIX_TOKENS in 128 512 1024; do
    for REPEAT_ID in $(seq 0 $((REPEATS - 1))); do
      LOG_FILE="${LOG_DIR}/${CASE_NAME}_prefix${PREFIX_TOKENS}_np${N_PREDICT}_rep${REPEAT_ID}.log"

      echo "------------------------------------------------------------"
      echo "[run] case=${CASE_NAME}, prefix_tokens=${PREFIX_TOKENS}, repeat=${REPEAT_ID}"
      echo "[run] model=${MODEL_PATH}"
      echo "[run] log=${LOG_FILE}"

      "${BIN}" \
        --model "${MODEL_PATH}" \
        --prefix-file "${PREFIX_FILE}" \
        --query-file "${QUERY_FILE}" \
        --prefix-tokens "${PREFIX_TOKENS}" \
        --n-predict "${N_PREDICT}" \
        --ctx "${CTX}" \
        --ngl "${NGL}" \
        --threads "${THREADS}" \
        --case-name "${CASE_NAME}" \
        --repeat-id "${REPEAT_ID}" \
        --csv-out "${CSV_OUT}" \
        2>&1 | tee "${LOG_FILE}"
    done
  done
done

echo "============================================================"
echo "[done] benchmark finished"
echo "[done] run_dir: ${RUN_DIR}"
echo "[done] csv:     ${CSV_OUT}"
echo "[done] logs:    ${LOG_DIR}"
echo "============================================================"