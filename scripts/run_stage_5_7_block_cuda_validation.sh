#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-}"
NGL=99
CTX=4096
BATCH=1024
UBATCH=512
THREADS=4
BLOCK_SIZES="16,32,64,128"
FULL_REPEATS=3
MINI_REPEATS=1
OUTPUT_DIR="outputs/stage_5_7_block_cuda_validation"
TEGRASTATS="tegrastats"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --ngl) NGL="$2"; shift 2 ;;
        --ctx) CTX="$2"; shift 2 ;;
        --batch) BATCH="$2"; shift 2 ;;
        --ubatch) UBATCH="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --block-sizes) BLOCK_SIZES="$2"; shift 2 ;;
        --full-repeats) FULL_REPEATS="$2"; shift 2 ;;
        --mini-repeats) MINI_REPEATS="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --tegrastats) TEGRASTATS="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 64 ;;
    esac
done
cd "$ROOT"
[[ -f "$MODEL" ]] || { echo "--model or MODEL must name a local GGUF file" >&2; exit 66; }
mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/tegrastats" "$OUTPUT_DIR/summary"
CSV="$OUTPUT_DIR/block_cuda_requests.csv"
: > "$CSV"
cmake --build build_runtime_cuda_verify --target block_prefix_components_test prefix_cache_manager_bench -j2
./build_runtime_cuda_verify/block_prefix_components_test | tee "$OUTPUT_DIR/logs/components.log"

PREFIX_MANIFEST="prompts/semantic_cache/compatibility_eval/prefix_manifest_compatibility.tsv"
QUERY_MANIFEST="prompts/semantic_cache/compatibility_eval/query_manifest_compatibility.tsv"
FULL_TRACE="prompts/semantic_cache/compatibility_eval/request_trace_compatibility.tsv"
MINI_TRACE="prompts/semantic_cache/compatibility_eval/request_trace_compatibility_mini.tsv"
SENSITIVE_TRACE="prompts/semantic_cache/request_trace_partial_kv_smoke.tsv"
BENCH="./build_runtime_cuda_verify/prefix_cache_manager_bench"
COMMON=(--model "$MODEL" --ctx "$CTX" --batch "$BATCH" --ubatch "$UBATCH" --ngl "$NGL" --threads "$THREADS" --max-cache-entries 2 --max-cache-tokens 2048 --worker-safety-tokens 128 --n-predict 4 --workload-mode semantic --prefix-cache-mode block --block-validation compatibility)
TEGRA_PID=""

cleanup_tegrastats() {
    if [[ -n "$TEGRA_PID" ]]; then
        kill "$TEGRA_PID" 2>/dev/null || true
        wait "$TEGRA_PID" 2>/dev/null || true
        TEGRA_PID=""
    fi
}
trap cleanup_tegrastats EXIT INT TERM

validate_cuda_backend_log() {
    local log="$1" tegra="$2"
    grep -Eq 'ggml_cuda_init: found [1-9][0-9]* CUDA devices' "$log"
    grep -Eq 'Device 0: Orin, compute capability 8\.7' "$log"
    grep -Eq 'offloaded ([1-9][0-9]*)/[1-9][0-9]* layers to GPU' "$log"
    grep -Eq 'CUDA0 model buffer size' "$log"
    grep -Eq 'CUDA0 KV buffer size' "$log"
    grep -Eq 'CUDA0 compute buffer size' "$log"
    ! grep -Eq 'failed to initialize CUDA|assigned to device CPU' "$log"
    grep -Eq 'GR3D_FREQ ([1-9][0-9]*)%' "$tegra"
}

run_case() {
    local name="$1" block="$2" repeat="$3" trace="$4" prefix_manifest="$5" query_manifest="$6"
    local log="$OUTPUT_DIR/logs/${name}_rep${repeat}.log"
    local tegra="$OUTPUT_DIR/tegrastats/${name}_rep${repeat}.log"
    "$TEGRASTATS" --interval 500 > "$tegra" 2>&1 &
    TEGRA_PID=$!
    set +e
    "$BENCH" "${COMMON[@]}" --block-size "$block" --semantic-prefix-manifest "$prefix_manifest" --semantic-query-manifest "$query_manifest" --semantic-request-trace "$trace" --csv-out "$CSV" --case-name "$name" --repeat-id "$repeat" 2>&1 | tee "$log"
    local status=${PIPESTATUS[0]}
    set -e
    cleanup_tegrastats
    if [[ "$status" -ne 0 ]]; then
        echo "$name/repeat$repeat: benchmark exit $status" >&2
        exit "$status"
    fi
    validate_cuda_backend_log "$log" "$tegra" || {
        echo "$name/repeat$repeat: CUDA backend evidence gate failed" >&2
        exit 3
    }
    grep -q 'structural_all_pass=true' "$log"
    grep -q 'compatibility_run_pass=true' "$log"
}

run_case cuda_block_sensitive_b16 16 0 "$SENSITIVE_TRACE" prompts/semantic_cache/prefix_manifest.tsv prompts/semantic_cache/query_manifest.tsv
IFS=',' read -r -a sizes <<< "$BLOCK_SIZES"
for block in "${sizes[@]}"; do
    if [[ "$block" -le 32 ]]; then
        trace="$FULL_TRACE"; repeats="$FULL_REPEATS"; workload=full
    else
        trace="$MINI_TRACE"; repeats="$MINI_REPEATS"; workload=mini
    fi
    for ((repeat=0; repeat<repeats; repeat++)); do
        run_case "cuda_block_${workload}_b$block" "$block" "$repeat" "$trace" "$PREFIX_MANIFEST" "$QUERY_MANIFEST"
    done
done
python3 scripts/summarize_stage_5_7_block_cuda_validation.py \
    --csv "$CSV" --log-dir "$OUTPUT_DIR/logs" --tegrastats-dir "$OUTPUT_DIR/tegrastats" \
    --cpu-summary outputs/stage_5_7_cpu_compatibility/final_summary/compatibility_aggregate.csv \
    --model "$MODEL" --output-dir "$OUTPUT_DIR/summary"
echo "Stage 5.7 Block CUDA validation complete: $OUTPUT_DIR"
