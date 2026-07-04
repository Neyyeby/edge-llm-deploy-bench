#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BIN="${PROJECT_ROOT}/build_runtime/prompt_cache_bench"
MODEL_CONFIG="${MODEL_CONFIG:-${PROJECT_ROOT}/configs/models.yaml}"
MODEL_FILTER="${MODEL_FILTER:-qwen05b_q4_k_m,qwen15b_q4_k_m}"

PREFIX_FILE="${PREFIX_FILE:-${PROJECT_ROOT}/prompts/cache/prefix_corpus_long.txt}"
QUERY_FILE="${QUERY_FILE:-${PROJECT_ROOT}/prompts/cache/query_1.txt}"

CTX="${CTX:-2048}"
NGL="${NGL:-999}"
THREADS="${THREADS:-4}"

PREFIX_TOKENS_VALUES="${PREFIX_TOKENS_VALUES:-128 512 1024}"
N_PREDICT_VALUES="${N_PREDICT_VALUES:-32 64}"
REPEATS="${REPEATS:-3}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"

OUTPUT_ROOT="${PROJECT_ROOT}/outputs/prompt_cache"
RUN_DIR="${OUTPUT_ROOT}/runs/${RUN_TAG}"
LOG_DIR="${OUTPUT_ROOT}/logs/${RUN_TAG}"
SUMMARY_DIR="${OUTPUT_ROOT}/summary"

RAW_CSV="${SUMMARY_DIR}/prompt_cache_${RUN_TAG}.csv"
LATEST_RAW_CSV="${SUMMARY_DIR}/prompt_cache_latest.csv"
MODEL_LIST="${RUN_DIR}/enabled_models.tsv"

mkdir -p "${RUN_DIR}" "${LOG_DIR}" "${SUMMARY_DIR}"

echo "============================================================"
echo " EdgeLLM Prompt Cache Benchmark Runner"
echo "============================================================"
echo "[info] PROJECT_ROOT          = ${PROJECT_ROOT}"
echo "[info] BIN                   = ${BIN}"
echo "[info] MODEL_CONFIG          = ${MODEL_CONFIG}"
echo "[info] MODEL_FILTER          = ${MODEL_FILTER}"
echo "[info] PREFIX_FILE           = ${PREFIX_FILE}"
echo "[info] QUERY_FILE            = ${QUERY_FILE}"
echo "[info] CTX                   = ${CTX}"
echo "[info] NGL                   = ${NGL}"
echo "[info] THREADS               = ${THREADS}"
echo "[info] PREFIX_TOKENS_VALUES  = ${PREFIX_TOKENS_VALUES}"
echo "[info] N_PREDICT_VALUES      = ${N_PREDICT_VALUES}"
echo "[info] REPEATS               = ${REPEATS}"
echo "[info] RUN_TAG               = ${RUN_TAG}"
echo "[info] RAW_CSV               = ${RAW_CSV}"
echo "============================================================"

if [[ ! -x "${BIN}" ]]; then
  echo "[error] binary not found or not executable: ${BIN}"
  echo "[hint] run: rm -rf build_runtime && scripts/build_cpp_runtime.sh"
  exit 1
fi

python3 "${PROJECT_ROOT}/scripts/list_enabled_models.py" \
  --config "${MODEL_CONFIG}" \
  --filter "${MODEL_FILTER}" \
  > "${MODEL_LIST}"

if [[ ! -s "${MODEL_LIST}" ]]; then
  echo "[error] no selected models"
  exit 1
fi

echo
echo "[info] selected models:"
cat "${MODEL_LIST}"

while IFS=$'\t' read -r model_name model_path model_size quant model_file_mb; do
  for prefix_tokens in ${PREFIX_TOKENS_VALUES}; do
    for n_predict in ${N_PREDICT_VALUES}; do
      for repeat_id in $(seq 1 "${REPEATS}"); do
        case_name="${model_name}_prefix${prefix_tokens}_n${n_predict}_r${repeat_id}_${RUN_TAG}"
        log_file="${LOG_DIR}/${case_name}.log"

        echo
        echo "------------------------------------------------------------"
        echo "[run] case_name     = ${case_name}"
        echo "[run] model_name    = ${model_name}"
        echo "[run] model_path    = ${model_path}"
        echo "[run] model_size    = ${model_size}"
        echo "[run] quant         = ${quant}"
        echo "[run] prefix_tokens = ${prefix_tokens}"
        echo "[run] n_predict     = ${n_predict}"
        echo "[run] repeat_id     = ${repeat_id}"
        echo "------------------------------------------------------------"

        "${BIN}" \
          --model "${model_path}" \
          --model-name "${model_name}" \
          --model-size "${model_size}" \
          --quant "${quant}" \
          --case-name "${case_name}" \
          --prefix-file "${PREFIX_FILE}" \
          --query-file "${QUERY_FILE}" \
          --prefix-tokens "${prefix_tokens}" \
          --n-predict "${n_predict}" \
          --ctx "${CTX}" \
          --ngl "${NGL}" \
          --threads "${THREADS}" \
          --csv-output "${RAW_CSV}" \
          > "${log_file}" 2>&1

        grep -E "state_snapshot_correct|split_vs_cached_match|full_to_cached_ttft_speedup|cached_ttft_ms" "${log_file}" || true
      done
    done
  done
done < "${MODEL_LIST}"

cp "${RAW_CSV}" "${LATEST_RAW_CSV}"

echo
echo "============================================================"
echo "[done] prompt cache benchmark finished"
echo "[info] raw csv        = ${RAW_CSV}"
echo "[info] latest raw csv = ${LATEST_RAW_CSV}"
echo "============================================================"
