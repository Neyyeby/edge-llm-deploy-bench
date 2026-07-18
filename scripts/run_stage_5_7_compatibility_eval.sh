#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-}"
NGL=0
BLOCK_SIZES="16,32"
REPEATS=3
OUTPUT_DIR="outputs/stage_5_7_compatibility"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --ngl) NGL="$2"; shift 2 ;;
        --block-sizes) BLOCK_SIZES="$2"; shift 2 ;;
        --repeats) REPEATS="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 64 ;;
    esac
done
cd "${PROJECT_ROOT}"
[[ -f "${MODEL}" ]] || { echo "--model or MODEL must name a local GGUF file" >&2; exit 66; }
mkdir -p "${OUTPUT_DIR}/logs"
CSV="${OUTPUT_DIR}/compatibility_requests.csv"
: > "${CSV}"
cmake -S cpp -B build_runtime
cmake --build build_runtime --target block_prefix_components_test prefix_cache_manager_bench -j"$(nproc)"
./build_runtime/block_prefix_components_test | tee "${OUTPUT_DIR}/logs/components.log"

BASE=(--model "${MODEL}" --ctx 4096 --batch 1024 --ubatch 512 --ngl "${NGL}" --threads 4 --max-cache-entries 2 --max-cache-tokens 2048 --worker-safety-tokens 128 --n-predict 4)
COMMON=("${BASE[@]}" --workload-mode semantic --semantic-prefix-manifest prompts/semantic_cache/prefix_manifest.tsv --semantic-query-manifest prompts/semantic_cache/query_manifest.tsv)
run_expected() {
    local expected="$1" name="$2" trace="$3" mode="$4" block="$5" policy="$6"
    set +e
    ./build_runtime/prefix_cache_manager_bench "${COMMON[@]}" --semantic-request-trace "${trace}" --prefix-cache-mode "${mode}" --block-size "${block}" --block-validation "${policy}" --csv-out "${CSV}" --case-name "${name}" --repeat-id 0 2>&1 | tee "${OUTPUT_DIR}/logs/${name}.log"
    local status=${PIPESTATUS[0]}
    set -e
    if [[ "${status}" -ne "${expected}" ]]; then
        echo "${name}: expected exit ${expected}, got ${status}" >&2
        exit 3
    fi
}
./build_runtime/prefix_cache_manager_bench "${BASE[@]}" --workload-mode smoke --prefix-cache-mode legacy --csv-out "${CSV}" --case-name legacy_exact --repeat-id 0 2>&1 | tee "${OUTPUT_DIR}/logs/legacy_exact.log"
run_expected 2 legacy_partial prompts/semantic_cache/request_trace_partial_kv_smoke.tsv legacy 32 compatibility
run_expected 2 block_strict_sensitive_b16 prompts/semantic_cache/request_trace_partial_kv_smoke.tsv block 16 strict
run_expected 0 block_compat_sensitive_b16 prompts/semantic_cache/request_trace_partial_kv_smoke.tsv block 16 compatibility

IFS=',' read -r -a requested_sizes <<< "${BLOCK_SIZES}"
sizes=("${requested_sizes[@]}")
for required in 64 128; do
    if [[ ",${BLOCK_SIZES}," != *",${required},"* ]]; then sizes+=("${required}"); fi
done
for block in "${sizes[@]}"; do
    if [[ "${block}" -le 32 ]]; then trace=prompts/semantic_cache/compatibility_eval/request_trace_compatibility.tsv; run_repeats="${REPEATS}"; label=full
    else trace=prompts/semantic_cache/compatibility_eval/request_trace_compatibility_mini.tsv; run_repeats=1; label=mini
    fi
    for ((repeat=0; repeat<run_repeats; repeat++)); do
        name="compatibility_${label}_b${block}"
        ./build_runtime/prefix_cache_manager_bench "${COMMON[@]}" --semantic-prefix-manifest prompts/semantic_cache/compatibility_eval/prefix_manifest_compatibility.tsv --semantic-query-manifest prompts/semantic_cache/compatibility_eval/query_manifest_compatibility.tsv --semantic-request-trace "${trace}" --prefix-cache-mode block --block-size "${block}" --block-validation compatibility --csv-out "${CSV}" --case-name "${name}" --repeat-id "${repeat}" 2>&1 | tee "${OUTPUT_DIR}/logs/${name}_rep${repeat}.log"
    done
done
python3 scripts/summarize_stage_5_7_compatibility.py --csv "${CSV}" --log-dir "${OUTPUT_DIR}/logs" --output-dir "${OUTPUT_DIR}" --ngl "${NGL}" --model "${MODEL}"
echo "Stage 5.7 compatibility evaluation complete: ${OUTPUT_DIR}"
