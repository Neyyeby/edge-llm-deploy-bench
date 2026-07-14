#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    pwd
)"

cd "${PROJECT_ROOT}"

MODEL_PATH="${MODEL_PATH:-/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf}"

PREFIX_MANIFEST="${PREFIX_MANIFEST:-prompts/semantic_cache/prefix_manifest.tsv}"
QUERY_MANIFEST="${QUERY_MANIFEST:-prompts/semantic_cache/query_manifest.tsv}"
REQUEST_TRACE="${REQUEST_TRACE:-prompts/semantic_cache/request_trace.tsv}"

CTX="${CTX:-8192}"
BATCH="${BATCH:-1024}"
UBATCH="${UBATCH:-512}"

NGL="${NGL:-99}"
THREADS="${THREADS:-4}"
N_PREDICT="${N_PREDICT:-16}"

CACHE_ENTRIES_LIST="${CACHE_ENTRIES_LIST:-2 4 8}"
MAX_CACHE_TOKENS="${MAX_CACHE_TOKENS:-4096}"

WORKER_SAFETY_TOKENS="${WORKER_SAFETY_TOKENS:-128}"
REPEATS="${REPEATS:-3}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

OUTPUT_ROOT="outputs/prefix_cache_manager/semantic"
RUN_DIR="${OUTPUT_ROOT}/runs/${TIMESTAMP}"
LOG_DIR="${OUTPUT_ROOT}/logs/${TIMESTAMP}"
SUMMARY_DIR="${OUTPUT_ROOT}/summary"

CSV_OUT="${RUN_DIR}/semantic_prefix_cache_benchmark.csv"

mkdir -p \
    "${RUN_DIR}" \
    "${LOG_DIR}" \
    "${SUMMARY_DIR}"

echo "============================================================"
echo " Semantic PrefixCacheManager Benchmark"
echo "============================================================"
echo "MODEL_PATH           = ${MODEL_PATH}"
echo "PREFIX_MANIFEST      = ${PREFIX_MANIFEST}"
echo "QUERY_MANIFEST       = ${QUERY_MANIFEST}"
echo "REQUEST_TRACE        = ${REQUEST_TRACE}"
echo "CTX                  = ${CTX}"
echo "BATCH                = ${BATCH}"
echo "UBATCH               = ${UBATCH}"
echo "CACHE_ENTRIES_LIST   = ${CACHE_ENTRIES_LIST}"
echo "MAX_CACHE_TOKENS     = ${MAX_CACHE_TOKENS}"
echo "REPEATS              = ${REPEATS}"
echo "CSV_OUT              = ${CSV_OUT}"
echo "============================================================"

cmake --build build_runtime -j"$(nproc)"

rm -f "${CSV_OUT}"

for max_entries in ${CACHE_ENTRIES_LIST}; do
    for repeat_id in $(seq 0 $((REPEATS - 1))); do
        case_name="semantic_exact_entries_${max_entries}_tokens_${MAX_CACHE_TOKENS}"

        log_file="${LOG_DIR}/${case_name}_rep${repeat_id}.log"

        echo "============================================================"
        echo "[run] case=${case_name}"
        echo "[run] repeat_id=${repeat_id}"
        echo "[run] log=${log_file}"
        echo "============================================================"

        ./build_runtime/prefix_cache_manager_bench \
            --model "${MODEL_PATH}" \
            --ctx "${CTX}" \
            --batch "${BATCH}" \
            --ubatch "${UBATCH}" \
            --ngl "${NGL}" \
            --threads "${THREADS}" \
            --max-cache-entries "${max_entries}" \
            --max-cache-tokens "${MAX_CACHE_TOKENS}" \
            --worker-safety-tokens "${WORKER_SAFETY_TOKENS}" \
            --n-predict "${N_PREDICT}" \
            --workload-mode semantic \
            --semantic-prefix-manifest "${PREFIX_MANIFEST}" \
            --semantic-query-manifest "${QUERY_MANIFEST}" \
            --semantic-request-trace "${REQUEST_TRACE}" \
            --csv-out "${CSV_OUT}" \
            --case-name "${case_name}" \
            --repeat-id "${repeat_id}" \
            2>&1 | tee "${log_file}"
    done
done

python3 scripts/summarize_prefix_cache_manager_benchmark.py \
    --csv "${CSV_OUT}" \
    --summary-dir "${SUMMARY_DIR}" \
    --timestamp "${TIMESTAMP}"

echo "============================================================"
echo " Semantic PrefixCacheManager Benchmark Completed"
echo "============================================================"
echo "[done] raw_csv         = ${CSV_OUT}"
echo "[done] logs            = ${LOG_DIR}"
echo "[done] summary         = ${SUMMARY_DIR}"
echo "[done] by_prefix_type  = ${SUMMARY_DIR}/prefix_cache_manager_${TIMESTAMP}_by_prefix_type.csv"
echo "============================================================"