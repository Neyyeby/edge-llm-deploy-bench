#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf"
NGL=99
CTX=4096
BATCH=1024
UBATCH=512
THREADS=4
BLOCK_SIZES="16,32,64,128"
REPEATS=3
OUTPUT_DIR="outputs/stage_5_7_block_gpu_performance"
COOLDOWN_SECONDS=30
TEMPERATURE_STOP=75
TEMPERATURE_RESUME=65
TEGRASTATS=tegrastats
SMOKE_ONLY=false
MAX_THERMAL_RETRIES=2

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --ngl) NGL="$2"; shift 2 ;;
        --ctx) CTX="$2"; shift 2 ;;
        --batch) BATCH="$2"; shift 2 ;;
        --ubatch) UBATCH="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --block-sizes) BLOCK_SIZES="$2"; shift 2 ;;
        --repeats) REPEATS="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --cooldown-seconds) COOLDOWN_SECONDS="$2"; shift 2 ;;
        --temperature-stop) TEMPERATURE_STOP="$2"; shift 2 ;;
        --temperature-resume) TEMPERATURE_RESUME="$2"; shift 2 ;;
        --tegrastats) TEGRASTATS="$2"; shift 2 ;;
        --smoke-only) SMOKE_ONLY=true; shift ;;
        --max-thermal-retries) MAX_THERMAL_RETRIES="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 64 ;;
    esac
done

cd "$ROOT"
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 66; }
[[ "$REPEATS" -ge 3 ]] || { echo "--repeats must be at least 3" >&2; exit 64; }
mkdir -p "$OUTPUT_DIR"/{cases,logs,tegrastats,complete,summary}
MANIFEST="$OUTPUT_DIR/run_manifest.csv"
MANIFEST_HEADER="case_name,kind,repeat_id,run_order,block_size,performance_path,status,start_time,end_time,runtime_seconds,pre_start_temperature_c,max_runtime_temperature_c,thermal_valid,thermal_retry_count,csv_path,log_path,tegrastats_pid,tegrastats_start_timestamp,tegrastats_stop_timestamp,tegrastats_exit_status,tegrastats_cleanup_status,tegrastats_log_path,failure_reason"
if [[ ! -s "$MANIFEST" ]]; then
    echo "$MANIFEST_HEADER" > "$MANIFEST"
elif [[ "$(head -n 1 "$MANIFEST")" != "$MANIFEST_HEADER" ]]; then
    echo "legacy manifest schema detected; use a new --output-dir to preserve existing evidence" >&2
    exit 65
fi

BENCH="./build_runtime_cuda_verify/prefix_cache_manager_bench"
SUMMARIZER="scripts/summarize_stage_5_7_block_gpu_performance.py"
PREFIX_MANIFEST="prompts/semantic_cache/compatibility_eval/prefix_manifest_compatibility.tsv"
QUERY_MANIFEST="prompts/semantic_cache/compatibility_eval/query_manifest_compatibility.tsv"
FULL_TRACE="prompts/semantic_cache/compatibility_eval/request_trace_compatibility.tsv"
MINI_TRACE="prompts/semantic_cache/compatibility_eval/request_trace_compatibility_mini.tsv"
PHASE4B_CSV="outputs/stage_5_7_block_cuda_validation/block_cuda_requests.csv"
PHASE4B_SUMMARY="outputs/stage_5_7_block_cuda_validation/summary/block_cuda_aggregate.csv"
COMMON=(--model "$MODEL" --ctx "$CTX" --batch "$BATCH" --ubatch "$UBATCH"
        --ngl "$NGL" --threads "$THREADS" --max-cache-entries 2 --max-cache-tokens 2048
        --worker-safety-tokens 128 --n-predict 4 --workload-mode semantic
        --prefix-cache-mode block --block-run-mode performance
        --semantic-prefix-manifest "$PREFIX_MANIFEST" --semantic-query-manifest "$QUERY_MANIFEST")

TEGRA_PID=""
TEGRA_START_TIMESTAMP=""
TEGRA_STOP_TIMESTAMP=""
TEGRA_EXIT_STATUS=""
TEGRA_CLEANUP_STATUS="not_started"
cleanup_tegrastats() {
    if [[ -n "$TEGRA_PID" ]]; then
        local pid="$TEGRA_PID" wait_status=0
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
        set +e
        wait "$pid" 2>/dev/null
        wait_status=$?
        set -e
        TEGRA_STOP_TIMESTAMP="$(date --iso-8601=seconds)"
        TEGRA_EXIT_STATUS="$wait_status"
        if kill -0 "$pid" 2>/dev/null; then
            TEGRA_CLEANUP_STATUS="failed_pid_alive"
        else
            TEGRA_CLEANUP_STATUS="success"
        fi
        TEGRA_PID=""
    fi
}
handle_signal() {
    cleanup_tegrastats
    exit 130
}
trap cleanup_tegrastats EXIT
trap handle_signal INT TERM

start_tegrastats() {
    local tegra_path="$1"
    TEGRA_PID=""
    TEGRA_START_TIMESTAMP="$(date --iso-8601=seconds)"
    TEGRA_STOP_TIMESTAMP=""
    TEGRA_EXIT_STATUS=""
    TEGRA_CLEANUP_STATUS="starting"
    "$TEGRASTATS" --interval 250 > "$tegra_path" 2>&1 &
    TEGRA_PID=$!
    if ! kill -0 "$TEGRA_PID" 2>/dev/null; then
        TEGRA_CLEANUP_STATUS="failed_to_start"
        return 1
    fi
    TEGRA_CLEANUP_STATUS="active"
}

max_temperature_c() {
    local maximum=0 value file
    for file in /sys/devices/virtual/thermal/thermal_zone*/temp; do
        [[ -r "$file" ]] || continue
        read -r value < "$file" 2>/dev/null || continue
        [[ "$value" =~ ^[0-9]+$ ]] || continue
        (( value > maximum )) && maximum=$value
    done
    awk -v value="$maximum" 'BEGIN { printf "%.1f", value / 1000.0 }'
}

wait_for_temperature() {
    local temperature
    temperature="$(max_temperature_c)"
    if awk -v current="$temperature" -v stop="$TEMPERATURE_STOP" 'BEGIN { exit !(current > stop) }'; then
        echo "Temperature ${temperature}C exceeds ${TEMPERATURE_STOP}C; cooling to ${TEMPERATURE_RESUME}C" >&2
        while awk -v current="$temperature" -v resume="$TEMPERATURE_RESUME" 'BEGIN { exit !(current > resume) }'; do
            sleep 15
            temperature="$(max_temperature_c)"
        done
    fi
    printf '%s' "$temperature"
}

wait_until_resume() {
    local temperature
    temperature="$(max_temperature_c)"
    while awk -v current="$temperature" -v resume="$TEMPERATURE_RESUME" \
        'BEGIN { exit !(current > resume) }'; do
        sleep 15
        temperature="$(max_temperature_c)"
    done
}

runtime_max_temperature() {
    python3 "$SUMMARIZER" --print-tegrastats-max-temperature --tegrastats "$1"
}

record_manifest() {
    local case_name="$1" kind="$2" repeat="$3" order="$4" block="$5" path="$6"
    local status="$7" start="$8" end="$9" runtime="${10}" pre_temperature="${11}"
    local max_temperature="${12}" thermal_valid="${13}" thermal_retry_count="${14}"
    local csv_path="${15}" log_path="${16}" tegra_pid="${17}"
    local tegra_start="${18}" tegra_stop="${19}" tegra_exit="${20}"
    local tegra_cleanup="${21}" tegra_path="${22}" reason="${23}"
    reason="${reason//,/;}"
    echo "$case_name,$kind,$repeat,$order,$block,$path,$status,$start,$end,$runtime,$pre_temperature,$max_temperature,$thermal_valid,$thermal_retry_count,$csv_path,$log_path,$tegra_pid,$tegra_start,$tegra_stop,$tegra_exit,$tegra_cleanup,$tegra_path,$reason" >> "$MANIFEST"
}

case_is_complete() {
    local case_name="$1" record
    [[ -f "$OUTPUT_DIR/complete/$case_name.complete" ]] || return 1
    record="$(awk -F, -v name="$case_name" '$1 == name { latest=$0 } END { print latest }' "$MANIFEST")"
    [[ -n "$record" ]] || return 1
    local _name _kind _repeat _order _block _path status _start _end _runtime
    local _pre _max thermal_valid _retry csv_path log_path _pid _ts _te _tx cleanup tegra_path _reason
    IFS=, read -r _name _kind _repeat _order _block _path status _start _end _runtime \
        _pre _max thermal_valid _retry csv_path log_path _pid _ts _te _tx cleanup tegra_path _reason <<< "$record"
    [[ "$status" == "complete" && "$thermal_valid" == "true" && "$cleanup" == "success" \
        && -s "$csv_path" && -s "$log_path" && -s "$tegra_path" ]]
}

RUN_ORDER="$(awk -F, 'NR > 1 && $4 + 0 > max { max=$4+0 } END { print max+0 }' "$MANIFEST")"

run_case() {
    local case_name="$1" kind="$2" repeat="$3" block="$4" path="$5" trace="$6" count="$7"
    local compare_phase4b="${8:-false}"
    if case_is_complete "$case_name"; then
        echo "Resume: keeping completed case $case_name"
        return 0
    fi
    local thermal_retry_count=0
    while true; do
        RUN_ORDER=$((RUN_ORDER + 1))
        local attempt="" csv_path log_path tegra_path
        if [[ "$thermal_retry_count" -gt 0 ]]; then
            attempt="_thermal_retry${thermal_retry_count}"
        elif [[ -e "$OUTPUT_DIR/cases/$case_name.csv" ]]; then
            attempt="_retry$(date +%s)"
        fi
        csv_path="$OUTPUT_DIR/cases/${case_name}${attempt}.csv"
        log_path="$OUTPUT_DIR/logs/${case_name}${attempt}.log"
        tegra_path="$OUTPUT_DIR/tegrastats/${case_name}${attempt}.log"
        local start end start_ns end_ns runtime pre_temperature max_runtime_temperature
        local status=0 reason="" thermal_valid=false case_tegra_pid=""
        pre_temperature="$(wait_for_temperature)"
        start="$(date --iso-8601=seconds)"
        start_ns="$(date +%s%N)"
        if ! start_tegrastats "$tegra_path"; then
            status=70
            reason="tegrastats_start_failed"
        else
            case_tegra_pid="$TEGRA_PID"
            set +e
            "$BENCH" "${COMMON[@]}" --performance-path "$path" --block-size "$block" \
                --semantic-request-trace "$trace" --csv-out "$csv_path" --case-name "$case_name" \
                --repeat-id "$repeat" --run-order "$RUN_ORDER" > "$log_path" 2>&1
            status=$?
            set -e
        fi
        cleanup_tegrastats
        end_ns="$(date +%s%N)"
        end="$(date --iso-8601=seconds)"
        runtime="$(awk -v begin="$start_ns" -v finish="$end_ns" 'BEGIN { printf "%.6f", (finish-begin)/1000000000 }')"
        max_runtime_temperature="$(runtime_max_temperature "$tegra_path" 2>/dev/null || true)"
        if [[ "$max_runtime_temperature" =~ ^[0-9]+([.][0-9]+)?$ ]] \
            && ! awk -v maximum="$max_runtime_temperature" -v stop="$TEMPERATURE_STOP" \
                'BEGIN { exit !(maximum <= stop) }'; then
            thermal_valid=false
        elif [[ "$max_runtime_temperature" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
            thermal_valid=true
        fi
        if [[ "$TEGRA_CLEANUP_STATUS" != "success" ]]; then
            status=71
            reason="tegrastats_cleanup_$TEGRA_CLEANUP_STATUS"
        elif [[ "$status" -ne 0 ]]; then
            reason="benchmark_exit_$status"
        elif [[ "$thermal_valid" != "true" ]]; then
            reason="runtime_temperature_invalid_or_above_${TEMPERATURE_STOP}C"
        else
            local validate=(python3 "$SUMMARIZER" --validate-case --csv "$csv_path" --log "$log_path"
                            --tegrastats "$tegra_path" --path "$path" --block "$block" --expected-count "$count")
            if [[ "$compare_phase4b" == "true" ]]; then
                validate+=(--expected-cache-csv "$PHASE4B_CSV")
            fi
            set +e
            reason="$("${validate[@]}" 2>&1)"
            status=$?
            set -e
            [[ "$status" -eq 0 ]] && reason=""
        fi

        if [[ "$thermal_valid" != "true" && "$TEGRA_CLEANUP_STATUS" == "success" \
            && "$status" -eq 0 ]]; then
            status=72
        fi
        if [[ "$thermal_valid" != "true" && "$TEGRA_CLEANUP_STATUS" == "success" \
            && "$status" -eq 72 \
            && "$thermal_retry_count" -lt "$MAX_THERMAL_RETRIES" ]]; then
            record_manifest "$case_name" "$kind" "$repeat" "$RUN_ORDER" "$block" "$path" thermal_invalid \
                "$start" "$end" "$runtime" "$pre_temperature" "$max_runtime_temperature" false \
                "$thermal_retry_count" "$csv_path" "$log_path" "$case_tegra_pid" \
                "$TEGRA_START_TIMESTAMP" "$TEGRA_STOP_TIMESTAMP" "$TEGRA_EXIT_STATUS" \
                "$TEGRA_CLEANUP_STATUS" "$tegra_path" "$reason"
            thermal_retry_count=$((thermal_retry_count + 1))
            wait_until_resume
            continue
        fi
        if [[ "$status" -ne 0 || "$thermal_valid" != "true" ]]; then
            record_manifest "$case_name" "$kind" "$repeat" "$RUN_ORDER" "$block" "$path" failed \
                "$start" "$end" "$runtime" "$pre_temperature" "$max_runtime_temperature" "$thermal_valid" \
                "$thermal_retry_count" "$csv_path" "$log_path" "$case_tegra_pid" \
                "$TEGRA_START_TIMESTAMP" "$TEGRA_STOP_TIMESTAMP" "$TEGRA_EXIT_STATUS" \
                "$TEGRA_CLEANUP_STATUS" "$tegra_path" "$reason"
            echo "$case_name failed: $reason" >&2
            exit "${status:-1}"
        fi
        record_manifest "$case_name" "$kind" "$repeat" "$RUN_ORDER" "$block" "$path" complete \
            "$start" "$end" "$runtime" "$pre_temperature" "$max_runtime_temperature" true \
            "$thermal_retry_count" "$csv_path" "$log_path" "$case_tegra_pid" \
            "$TEGRA_START_TIMESTAMP" "$TEGRA_STOP_TIMESTAMP" "$TEGRA_EXIT_STATUS" \
            "$TEGRA_CLEANUP_STATUS" "$tegra_path" ""
        printf 'complete\n' > "$OUTPUT_DIR/complete/$case_name.complete"
        echo "Completed $case_name (${runtime}s, ${pre_temperature}C -> max ${max_runtime_temperature}C, tegrastats cleanup ${TEGRA_CLEANUP_STATUS})"
        return 0
    done
}

cooldown() {
    if [[ "$COOLDOWN_SECONDS" -gt 0 ]]; then
        sleep "$COOLDOWN_SECONDS"
    fi
}

cmake --build build_runtime_cuda_verify --target block_prefix_components_test prefix_cache_manager_bench -j2
./build_runtime_cuda_verify/block_prefix_components_test > "$OUTPUT_DIR/logs/components.log" 2>&1
grep -q 'all 226 deterministic checks passed' "$OUTPUT_DIR/logs/components.log"

{
    uname -a
    cat /etc/nv_tegra_release
    nvpmodel -q --verbose 2>/dev/null || true
    jetson_clocks --show 2>/dev/null || true
    cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null || true
} > "$OUTPUT_DIR/device_environment.txt"

if [[ "$SMOKE_ONLY" == "true" ]]; then
    run_case phase4d_harness_short_warmup warmup 0 64 monolithic "$MINI_TRACE" 8
    cooldown
    run_case phase4d_b64_cached_smoke_1 smoke 1 64 cached "$FULL_TRACE" 28
    cooldown
    run_case phase4d_b64_cached_smoke_2 smoke 2 64 cached "$FULL_TRACE" 28
    python3 "$SUMMARIZER" --audit-b64-smoke \
        "$OUTPUT_DIR/cases/phase4d_b64_cached_smoke_1.csv" \
        "$OUTPUT_DIR/cases/phase4d_b64_cached_smoke_2.csv"
    echo "Stage 5.7 Phase 4D harness smoke complete: $OUTPUT_DIR"
    exit 0
fi

# One backend gate before all measurement work.
run_case backend_gate warmup 0 16 monolithic "$MINI_TRACE" 8
cooldown

# Mandatory B16 full-trace pilot. Cached decisions are checked against Phase 4B.
for path in monolithic canonical cached; do
    compare=false
    [[ "$path" == cached ]] && compare=true
    run_case "pilot_b16_$path" pilot 0 16 "$path" "$FULL_TRACE" 28 "$compare"
    cooldown
done

IFS=',' read -r -a requested_blocks <<< "$BLOCK_SIZES"
for block in "${requested_blocks[@]}"; do
    for path in monolithic canonical cached; do
        run_case "warmup_b${block}_${path}" warmup 0 "$block" "$path" "$FULL_TRACE" 28
        cooldown
    done
done

block_order() {
    case "$1" in
        1) echo "16 32 64 128" ;;
        2) echo "32 64 128 16" ;;
        3) echo "64 128 16 32" ;;
        4) echo "128 16 32 64" ;;
        *) echo "16 32 64 128" ;;
    esac
}
path_order() {
    case "$1" in
        1) echo "monolithic canonical cached" ;;
        2) echo "canonical cached monolithic" ;;
        3) echo "cached monolithic canonical" ;;
        4) echo "monolithic cached canonical" ;;
        5) echo "canonical monolithic cached" ;;
        *) echo "monolithic canonical cached" ;;
    esac
}
block_requested() {
    [[ ",$BLOCK_SIZES," == *",$1,"* ]]
}

for ((repeat=1; repeat<=REPEATS; repeat++)); do
    read -r -a blocks <<< "$(block_order "$repeat")"
    read -r -a paths <<< "$(path_order "$repeat")"
    for block in "${blocks[@]}"; do
        block_requested "$block" || continue
        for path in "${paths[@]}"; do
            run_case "formal_b${block}_${path}_rep${repeat}" formal "$repeat" "$block" "$path" "$FULL_TRACE" 28
            cooldown
        done
    done
done

python3 "$SUMMARIZER" --input-dir "$OUTPUT_DIR" --output-dir "$OUTPUT_DIR/summary" \
    --phase4b-summary "$PHASE4B_SUMMARY"

if [[ -s "$OUTPUT_DIR/summary/cv_extensions.csv" ]] \
    && [[ "$(wc -l < "$OUTPUT_DIR/summary/cv_extensions.csv")" -gt 1 ]]; then
    while IFS=, read -r block path _; do
        [[ "$block" == block_size ]] && continue
        for repeat in 4 5; do
            run_case "formal_b${block}_${path}_rep${repeat}" formal "$repeat" "$block" "$path" "$FULL_TRACE" 28
            cooldown
        done
    done < "$OUTPUT_DIR/summary/cv_extensions.csv"
    python3 "$SUMMARIZER" --input-dir "$OUTPUT_DIR" --output-dir "$OUTPUT_DIR/summary" \
        --phase4b-summary "$PHASE4B_SUMMARY"
fi

[[ "$(wc -l < "$OUTPUT_DIR/summary/run_manifest_audit.csv")" -ge 37 ]]
if [[ -n "$TEGRA_PID" ]]; then
    echo "tracked tegrastats PID leak detected: $TEGRA_PID" >&2
    exit 4
fi
echo "Stage 5.7 Phase 4C performance sweep complete: $OUTPUT_DIR"
