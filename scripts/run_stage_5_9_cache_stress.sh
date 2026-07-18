#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL=""
MODEL_LABEL=""
PREFIX_TARGET=""
SCENARIO=""
REPEATS=2
BLOCK_SIZE=64
OUTPUT_DIR="outputs/stage_5_9_cache_stress"
TEMPERATURE_STOP=75
TEMPERATURE_RESUME=65
COOLDOWN_SECONDS=20
RESUME=false
PILOT_ONLY=false
CASE_SUFFIX=""
POST_COMPATIBILITY=false
TEGRASTATS="${STAGE5C_TEGRASTATS:-tegrastats}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --model-label) MODEL_LABEL="$2"; shift 2 ;;
        --prefix-target) PREFIX_TARGET="$2"; shift 2 ;;
        --scenario) SCENARIO="$2"; shift 2 ;;
        --repeats) REPEATS="$2"; shift 2 ;;
        --block-size) BLOCK_SIZE="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --temperature-stop) TEMPERATURE_STOP="$2"; shift 2 ;;
        --temperature-resume) TEMPERATURE_RESUME="$2"; shift 2 ;;
        --cooldown-seconds) COOLDOWN_SECONDS="$2"; shift 2 ;;
        --resume) RESUME=true; shift ;;
        --pilot-only) PILOT_ONLY=true; shift ;;
        --case-suffix) CASE_SUFFIX="$2"; shift 2 ;;
        --post-compatibility) POST_COMPATIBILITY=true; shift ;;
        *) echo "unknown argument: $1" >&2; exit 64 ;;
    esac
done

cd "$ROOT"
[[ -f "$MODEL" && -n "$MODEL_LABEL" && "$PREFIX_TARGET" =~ ^[0-9]+$ ]] || {
    echo "--model, --model-label and --prefix-target are required" >&2; exit 64;
}
[[ "$SCENARIO" =~ ^(hotset|churn|boundary)$ ]] || {
    echo "--scenario must be hotset, churn or boundary" >&2; exit 64;
}
[[ "$BLOCK_SIZE" -eq 64 && "$REPEATS" -eq 2 ]] || {
    echo "Stage 5C requires B=64 and exactly two repeats" >&2; exit 64;
}
[[ "$CASE_SUFFIX" =~ ^[A-Za-z0-9_.-]*$ ]] || {
    echo "--case-suffix must contain only letters, numbers, dot, underscore or dash" >&2; exit 64;
}
CASE_TAG="${CASE_SUFFIX:+_${CASE_SUFFIX}}"

BENCH="$ROOT/build_runtime_cuda_verify/prefix_cache_manager_bench"
GENERATOR="$ROOT/scripts/generate_stage_5_9_cache_stress_workload.py"
SUMMARIZER="$ROOT/scripts/summarize_stage_5_9_cache_stress.py"
RSS_SAMPLER="$ROOT/scripts/sample_process_rss.sh"
TOKENIZER="${STAGE5C_TOKENIZER:-$ROOT/third_party/llama.cpp/build/bin/llama-tokenize}"
[[ -x "$BENCH" && -x "$TOKENIZER" && -x "$RSS_SAMPLER" ]] || {
    echo "benchmark, tokenizer or RSS sampler is missing" >&2; exit 66;
}

mkdir -p "$OUTPUT_DIR"/{cases,logs,tegrastats,rss,complete,generated_workloads,summary}
MANIFEST="$OUTPUT_DIR/run_manifest.csv"
HEADER="case_name,kind,scenario,model_label,prefix_target,repeat_id,run_order,status,start_time,end_time,runtime_seconds,request_rows,expected_rows,workload_sha256,csv_path,log_path,tegrastats_path,rss_path,benchmark_pid,tegrastats_pid,rss_sampler_pid,tegrastats_cleanup,rss_cleanup,pre_temperature_c,max_temperature_c,thermal_valid,requested_layers,offloaded_layers,total_layers,backend_actual,cpu_fallback,structural_pass,failure_reason"
if [[ ! -s "$MANIFEST" ]]; then echo "$HEADER" > "$MANIFEST"; fi
[[ "$(head -n 1 "$MANIFEST")" == "$HEADER" ]] || { echo "manifest schema mismatch" >&2; exit 65; }
CASE_CONFIG="$OUTPUT_DIR/case_configuration.csv"
CONFIG_HEADER="case_name,run_order,scenario,ctx,batch,ubatch,threads,ngl,max_cache_entries,max_cache_tokens,worker_safety_tokens"
if [[ ! -s "$CASE_CONFIG" ]]; then echo "$CONFIG_HEADER" > "$CASE_CONFIG"; fi
[[ "$(head -n 1 "$CASE_CONFIG")" == "$CONFIG_HEADER" ]] || { echo "case configuration schema mismatch" >&2; exit 65; }

WORKLOAD="$OUTPUT_DIR/generated_workloads/$MODEL_LABEL/${SCENARIO}${CASE_TAG}"
if [[ ! -s "$WORKLOAD/workload_metadata.json" ]]; then
    python3 "$GENERATOR" --model "$MODEL" --model-label "$MODEL_LABEL" \
        --prefix-target "$PREFIX_TARGET" --scenario "$SCENARIO" \
        --block-size "$BLOCK_SIZE" --tokenizer "$TOKENIZER" --output-dir "$WORKLOAD"
fi
WORKLOAD_SHA="$(python3 "$GENERATOR" --verify --output-dir "$WORKLOAD")"
EXPECTED_FORMAL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["request_count"])' "$WORKLOAD/workload_metadata.json")"
MAX_ENTRIES="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["max_cache_entries"])' "$WORKLOAD/workload_metadata.json")"
MAX_CACHE_TOKENS="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["recommended_max_cache_tokens"])' "$WORKLOAD/workload_metadata.json")"
MAX_PREFIX="$(python3 -c 'import json,sys; print(max(v["actual_prefix_tokens"] for v in json.load(open(sys.argv[1]))["prefixes"].values()))' "$WORKLOAD/workload_metadata.json")"

if [[ "$MODEL_LABEL" == *3b* ]]; then
    EXPECTED_LAYERS=37; DEFAULT_BATCH=512; DEFAULT_UBATCH=256
else
    EXPECTED_LAYERS=29; DEFAULT_BATCH=1024; DEFAULT_UBATCH=512
fi
THREADS="${STAGE5C_THREADS:-4}"
NGL="${STAGE5C_NGL:-99}"
BATCH="${STAGE5C_BATCH:-$DEFAULT_BATCH}"
UBATCH="${STAGE5C_UBATCH:-$DEFAULT_UBATCH}"
(( MAX_PREFIX > BATCH )) && BATCH="$MAX_PREFIX"
REQUIRED_CTX=$((MAX_PREFIX + MAX_CACHE_TOKENS + 128 + BLOCK_SIZE))
CTX=$(((REQUIRED_CTX + 1023) / 1024 * 1024))
if [[ -n "${STAGE5C_CTX:-}" && "$STAGE5C_CTX" -gt "$CTX" ]]; then CTX="$STAGE5C_CTX"; fi

RUN_ORDER="$(awk -F, 'NR>1 && $7+0>m {m=$7+0} END {print m+0}' "$MANIFEST")"
TEGRA_PID=""; RSS_PID=""; BENCH_PID=""
cleanup_case_processes() {
    local pid
    for pid in "$RSS_PID" "$TEGRA_PID"; do
        [[ -n "$pid" ]] || continue
        if kill -0 "$pid" 2>/dev/null; then kill "$pid" 2>/dev/null || true; fi
        wait "$pid" 2>/dev/null || true
    done
    RSS_PID=""; TEGRA_PID=""
}
trap cleanup_case_processes EXIT INT TERM

temperature_c() {
    local maximum=0 value file
    for file in /sys/devices/virtual/thermal/thermal_zone*/temp; do
        [[ -r "$file" ]] || continue
        read -r value < "$file" 2>/dev/null || continue
        [[ "$value" =~ ^[0-9]+$ ]] || continue
        (( value > maximum )) && maximum="$value"
    done
    awk -v value="$maximum" 'BEGIN {printf "%.3f", value/1000.0}'
}
wait_for_temperature() {
    local value="$(temperature_c)"
    if awk -v value="$value" -v stop="$TEMPERATURE_STOP" 'BEGIN {exit !(value>stop)}'; then
        while awk -v value="$value" -v resume="$TEMPERATURE_RESUME" 'BEGIN {exit !(value>resume)}'; do
            sleep 15; value="$(temperature_c)"
        done
    fi
    printf '%s' "$value"
}
case_complete() {
    local name="$1"
    [[ "$RESUME" == true && -f "$OUTPUT_DIR/complete/$name.complete" ]] || return 1
    awk -F, -v name="$name" '$1==name && $8=="complete" {ok=1} END {exit !ok}' "$MANIFEST"
}
record() {
    local line="" value
    for value in "$@"; do value="${value//,/;}"; line+="${line:+,}$value"; done
    echo "$line" >> "$MANIFEST"
}
next_paths() {
    local name="$1" suffix="" retry=0
    if [[ -e "$OUTPUT_DIR/cases/$name.csv" || -e "$OUTPUT_DIR/logs/$name.log" ]]; then
        retry=1
        while [[ -e "$OUTPUT_DIR/cases/${name}_resume_retry${retry}.csv" ]]; do retry=$((retry+1)); done
        suffix="_resume_retry${retry}"
    fi
    printf '%s' "$suffix"
}
backend_values() {
    python3 - "$1" <<'PY'
import sys
sys.path.insert(0, "scripts")
from summarize_stage_5_8_multimodel_long_prefix import backend
info = backend(sys.argv[1])
print(info["offloaded_layers"], info["total_layers"], info["backend_actual"],
      str(info["cpu_fallback"]).lower())
PY
}

run_case() {
    local name="$1" kind="$2" repeat="$3" trace="$4" expected="$5" compatibility="$6"
    if case_complete "$name"; then echo "preserving complete $name"; return 0; fi
    RUN_ORDER=$((RUN_ORDER+1))
    local suffix="$(next_paths "$name")"
    local csv="$OUTPUT_DIR/cases/${name}${suffix}.csv"
    local log="$OUTPUT_DIR/logs/${name}${suffix}.log"
    local tegra="$OUTPUT_DIR/tegrastats/${name}${suffix}.log"
    local rss="$OUTPUT_DIR/rss/${name}${suffix}.csv"
    local start end begin_ns end_ns runtime status rows pre max_temp thermal=true
    local tegra_cleanup=success rss_cleanup=success failure="" structural=false
    local offloaded=0 total=0 backend_actual=unknown cpu_fallback=true
    local case_ctx="$CTX" case_batch="$BATCH" case_entries="$MAX_ENTRIES" case_tokens="$MAX_CACHE_TOKENS"
    local prefix_manifest="$WORKLOAD/prefix_manifest.tsv" query_manifest="$WORKLOAD/query_manifest.tsv"
    if [[ "$compatibility" == true ]]; then
        local compat_dir="$(dirname "$trace")"
        prefix_manifest="$compat_dir/prefix_manifest.tsv"; query_manifest="$compat_dir/query_manifest.tsv"
        case_entries=2; case_tokens=$((PREFIX_TARGET * 2 + BLOCK_SIZE * 2))
        # Keep the main-model pre/post smoke on one fixed logical batch even
        # though the independently calibrated stress scenarios may differ by
        # one or two boundary tokens.
        case_batch=$((PREFIX_TARGET + 3))
        local compat_required=$((PREFIX_TARGET + case_tokens + 128 + BLOCK_SIZE))
        case_ctx=$(((compat_required + 1023) / 1024 * 1024))
    fi
    echo "$name,$RUN_ORDER,$SCENARIO,$case_ctx,$case_batch,$UBATCH,$THREADS,$NGL,$case_entries,$case_tokens,128" >> "$CASE_CONFIG"
    pre="$(wait_for_temperature)"; start="$(date --iso-8601=seconds)"; begin_ns="$(date +%s%N)"
    "$TEGRASTATS" --interval 500 > "$tegra" 2>&1 & TEGRA_PID=$!
    local command=("$BENCH" --model "$MODEL" --ctx "$case_ctx" --batch "$case_batch" --ubatch "$UBATCH"
        --ngl "$NGL" --threads "$THREADS" --max-cache-entries "$case_entries"
        --max-cache-tokens "$case_tokens" --worker-safety-tokens 128 --n-predict 4
        --workload-mode semantic --prefix-cache-mode block --block-size "$BLOCK_SIZE"
        --semantic-prefix-manifest "$prefix_manifest"
        --semantic-query-manifest "$query_manifest" --semantic-request-trace "$trace"
        --csv-out "$csv" --case-name "$name" --repeat-id "$repeat")
    if [[ "$compatibility" == true ]]; then
        command+=(--block-validation compatibility)
    else
        command+=(--block-run-mode performance --performance-path cached --run-order "$RUN_ORDER")
    fi
    set +e
    "${command[@]}" > "$log" 2>&1 & BENCH_PID=$!
    "$RSS_SAMPLER" --pid "$BENCH_PID" --output "$rss" --interval 2 & RSS_PID=$!
    local benchmark_pid="$BENCH_PID" tegra_pid="$TEGRA_PID" rss_pid="$RSS_PID"
    wait "$BENCH_PID"; status=$?
    set -e
    if kill -0 "$RSS_PID" 2>/dev/null; then kill "$RSS_PID" 2>/dev/null || rss_cleanup=failed; fi
    wait "$RSS_PID" 2>/dev/null || true; RSS_PID=""
    if kill -0 "$TEGRA_PID" 2>/dev/null; then kill "$TEGRA_PID" 2>/dev/null || tegra_cleanup=failed; fi
    wait "$TEGRA_PID" 2>/dev/null || true; TEGRA_PID=""
    end_ns="$(date +%s%N)"; end="$(date --iso-8601=seconds)"
    runtime="$(awk -v a="$begin_ns" -v b="$end_ns" 'BEGIN {printf "%.6f",(b-a)/1e9}')"
    rows=0; [[ -s "$csv" ]] && rows=$(( $(wc -l < "$csv") - 1 ))
    max_temp="$(python3 "$SUMMARIZER" --print-max-temperature --tegrastats "$tegra" 2>/dev/null || true)"
    read -r offloaded total backend_actual cpu_fallback < <(backend_values "$log")
    if [[ "$status" -eq 0 ]]; then
        if [[ "$compatibility" == true ]]; then
            python3 "$SUMMARIZER" --validate-compatibility --csv "$csv" --log "$log" \
                --tegrastats "$tegra" --expected-rows "$expected" >/dev/null || status=$?
        else
            python3 "$SUMMARIZER" --validate-case --csv "$csv" --log "$log" \
                --tegrastats "$tegra" --expected-rows "$expected" --max-cache-entries "$case_entries" \
                --max-cache-tokens "$case_tokens" --expected-layers "$EXPECTED_LAYERS" >/dev/null || status=$?
        fi
    fi
    [[ "$status" -eq 0 ]] && structural=true || failure="runtime_or_validation_exit_$status"
    if [[ ! "$max_temp" =~ ^[0-9]+([.][0-9]+)?$ ]]; then thermal=false; failure="${failure:+$failure;}missing_temperature";
    elif awk -v value="$max_temp" -v limit="$TEMPERATURE_STOP" 'BEGIN {exit !(value>limit)}'; then thermal=false; failure="${failure:+$failure;}thermal_limit"; fi
    local final_status=failed
    [[ "$status" -eq 0 && "$thermal" == true && "$tegra_cleanup" != failed && "$rss_cleanup" != failed ]] && final_status=complete
    record "$name" "$kind" "$SCENARIO" "$MODEL_LABEL" "$PREFIX_TARGET" "$repeat" "$RUN_ORDER" "$final_status" \
        "$start" "$end" "$runtime" "$rows" "$expected" "$WORKLOAD_SHA" "$csv" "$log" "$tegra" "$rss" \
        "$benchmark_pid" "$tegra_pid" "$rss_pid" "$tegra_cleanup" "$rss_cleanup" "$pre" "$max_temp" "$thermal" \
        "$NGL" "$offloaded" "$total" "$backend_actual" "$cpu_fallback" "$structural" "$failure"
    BENCH_PID=""
    if [[ "$final_status" == complete ]]; then touch "$OUTPUT_DIR/complete/$name.complete"; echo "completed $name"; return 0; fi
    echo "failed $name: $failure" >&2; return 1
}

compat_trace="$ROOT/outputs/stage_5_8_multimodel_long_prefix/generated_workloads/$MODEL_LABEL/$PREFIX_TARGET/request_trace.tsv"
if [[ "$SCENARIO" == hotset || "$SCENARIO" == boundary ]]; then
    [[ -f "$compat_trace" ]] || { echo "retained Stage 5B compatibility trace missing" >&2; exit 67; }
    run_case "compat_${MODEL_LABEL}_${PREFIX_TARGET}_${SCENARIO}${CASE_TAG}_pre" compatibility_pre 0 "$compat_trace" 14 true
    sleep "$COOLDOWN_SECONDS"
fi

run_case "warmup_${MODEL_LABEL}_${SCENARIO}${CASE_TAG}" warmup 0 "$WORKLOAD/warmup_trace.tsv" 12 false
if [[ "$PILOT_ONLY" == true ]]; then echo "stage5c_pilot_finished=true"; exit 0; fi
sleep "$COOLDOWN_SECONDS"
for repeat in $(seq 1 "$REPEATS"); do
    run_case "formal_${MODEL_LABEL}_${SCENARIO}${CASE_TAG}_rep${repeat}" formal "$repeat" "$WORKLOAD/request_trace.tsv" "$EXPECTED_FORMAL" false
    [[ "$repeat" -eq "$REPEATS" ]] || sleep "$COOLDOWN_SECONDS"
done

if [[ "$SCENARIO" == churn || "$POST_COMPATIBILITY" == true ]]; then
    sleep "$COOLDOWN_SECONDS"
    [[ -f "$compat_trace" ]] || { echo "retained Stage 5B compatibility trace missing" >&2; exit 67; }
    run_case "compat_${MODEL_LABEL}_${PREFIX_TARGET}_main${CASE_TAG}_post" compatibility_post 0 "$compat_trace" 14 true
fi
echo "stage5c_${SCENARIO}_runner_finished=true"
