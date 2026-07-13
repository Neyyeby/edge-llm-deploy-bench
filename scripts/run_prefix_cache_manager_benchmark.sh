#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODEL_PATH="${MODEL_PATH:-/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
PREFIX_FILE="${PREFIX_FILE:-prompts/cache/prefix_corpus_long.txt}"
QUERY_FILE="${QUERY_FILE:-prompts/cache/query_1.txt}"

CTX="${CTX:-16384}"
NGL="${NGL:-99}"
THREADS="${THREADS:-4}"
N_PREDICT="${N_PREDICT:-16}"
REPEATS="${REPEATS:-3}"

WORKLOAD_MODE="${WORKLOAD_MODE:-synthetic}"
NUM_PREFIXES="${NUM_PREFIXES:-16}"
PREFIX_MIN_LEN="${PREFIX_MIN_LEN:-128}"
PREFIX_MAX_LEN="${PREFIX_MAX_LEN:-1024}"
NUM_REQUESTS="${NUM_REQUESTS:-48}"
HOT_PREFIX_COUNT="${HOT_PREFIX_COUNT:-4}"
HOT_PREFIX_RATIO="${HOT_PREFIX_RATIO:-0.8}"
WORKLOAD_SEED="${WORKLOAD_SEED:-12345}"

BATCH="${BATCH:-1024}"
UBATCH="${UBATCH:-512}"
MAX_CACHE_TOKENS_LIST="${MAX_CACHE_TOKENS_LIST:-512 1024 2048 4096}"
WORKER_SAFETY_TOKENS="${WORKER_SAFETY_TOKENS:-128}"

CACHE_ENTRIES_LIST="${CACHE_ENTRIES_LIST:-1 2 4 8 16}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

OUTPUT_ROOT="outputs/prefix_cache_manager"
RUN_DIR="${OUTPUT_ROOT}/runs/${TIMESTAMP}"
LOG_DIR="${OUTPUT_ROOT}/logs/${TIMESTAMP}"
SUMMARY_DIR="${OUTPUT_ROOT}/summary"

CSV_OUT="${RUN_DIR}/prefix_cache_manager_benchmark.csv"

mkdir -p \
    "${RUN_DIR}" \
    "${LOG_DIR}" \
    "${SUMMARY_DIR}"

echo "============================================================"
echo " PrefixCacheManager Benchmark Pipeline"
echo "============================================================"
echo "MODEL_PATH          = ${MODEL_PATH}"
echo "PREFIX_FILE         = ${PREFIX_FILE}"
echo "QUERY_FILE          = ${QUERY_FILE}"
echo "CTX                 = ${CTX}"
echo "NGL                 = ${NGL}"
echo "THREADS             = ${THREADS}"
echo "N_PREDICT           = ${N_PREDICT}"
echo "BATCH                  = ${BATCH}"
echo "UBATCH                 = ${UBATCH}"
echo "MAX_CACHE_TOKENS_LIST  = ${MAX_CACHE_TOKENS_LIST}"
echo "WORKER_SAFETY_TOKENS   = ${WORKER_SAFETY_TOKENS}"
echo "REPEATS             = ${REPEATS}"
echo "WORKLOAD_MODE       = ${WORKLOAD_MODE}"
echo "NUM_PREFIXES        = ${NUM_PREFIXES}"
echo "PREFIX_MIN_LEN      = ${PREFIX_MIN_LEN}"
echo "PREFIX_MAX_LEN      = ${PREFIX_MAX_LEN}"
echo "NUM_REQUESTS        = ${NUM_REQUESTS}"
echo "HOT_PREFIX_COUNT    = ${HOT_PREFIX_COUNT}"
echo "HOT_PREFIX_RATIO    = ${HOT_PREFIX_RATIO}"
echo "WORKLOAD_SEED       = ${WORKLOAD_SEED}"
echo "CACHE_ENTRIES_LIST  = ${CACHE_ENTRIES_LIST}"
echo "RUN_DIR             = ${RUN_DIR}"
echo "LOG_DIR             = ${LOG_DIR}"
echo "CSV_OUT             = ${CSV_OUT}"
echo "============================================================"

cmake --build build_runtime -j"$(nproc)"

rm -f "${CSV_OUT}"

for max_entries in ${CACHE_ENTRIES_LIST}; do
    for max_cache_tokens in ${MAX_CACHE_TOKENS_LIST}; do
        for repeat_id in $(seq 0 $((REPEATS - 1))); do
            case_name="prefix_cache_${WORKLOAD_MODE}_entries_${max_entries}_tokens_${max_cache_tokens}"

            log_file="${LOG_DIR}/${case_name}_rep${repeat_id}.log"

            echo "============================================================"
            echo "[run] case=${case_name}"
            echo "[run] repeat_id=${repeat_id}"
            echo "[run] max_cache_entries=${max_entries}"
            echo "[run] max_cache_tokens=${max_cache_tokens}"
            echo "[run] log=${log_file}"
            echo "============================================================"

            ./build_runtime/prefix_cache_manager_bench \
                --model "${MODEL_PATH}" \
                --prefix-file "${PREFIX_FILE}" \
                --query-file "${QUERY_FILE}" \
                --ctx "${CTX}" \
                --batch "${BATCH}" \
                --ubatch "${UBATCH}" \
                --ngl "${NGL}" \
                --threads "${THREADS}" \
                --max-cache-entries "${max_entries}" \
                --max-cache-tokens "${max_cache_tokens}" \
                --worker-safety-tokens "${WORKER_SAFETY_TOKENS}" \
                --n-predict "${N_PREDICT}" \
                --workload-mode "${WORKLOAD_MODE}" \
                --num-prefixes "${NUM_PREFIXES}" \
                --prefix-min-len "${PREFIX_MIN_LEN}" \
                --prefix-max-len "${PREFIX_MAX_LEN}" \
                --num-requests "${NUM_REQUESTS}" \
                --hot-prefix-count "${HOT_PREFIX_COUNT}" \
                --hot-prefix-ratio "${HOT_PREFIX_RATIO}" \
                --workload-seed "${WORKLOAD_SEED}" \
                --csv-out "${CSV_OUT}" \
                --case-name "${case_name}" \
                --repeat-id "${repeat_id}" \
                2>&1 | tee "${log_file}"
        done
    done
done

python3 scripts/summarize_prefix_cache_manager_benchmark.py \
    --csv "${CSV_OUT}" \
    --summary-dir "${SUMMARY_DIR}" \
    --timestamp "${TIMESTAMP}"

echo "============================================================"
echo " PrefixCacheManager Benchmark Completed"
echo "============================================================"
echo "[done] raw_csv     = ${CSV_OUT}"
echo "[done] logs        = ${LOG_DIR}"
echo "[done] summary_dir = ${SUMMARY_DIR}"
echo "============================================================"