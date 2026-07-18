#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_CONFIG=""
PREFIX_LENGTHS="512,1024,2048"
REPEATS=3
BLOCK_SIZE=64
OUTPUT_DIR="outputs/stage_5_8_multimodel_long_prefix"
COOLDOWN_SECONDS=20
TEMPERATURE_STOP=75
TEMPERATURE_RESUME=65
RESUME=false
PILOT_ONLY=false
MAX_THERMAL_RETRIES=2
TEGRASTATS=tegrastats

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models-config) MODELS_CONFIG="$2"; shift 2 ;;
        --prefix-lengths) PREFIX_LENGTHS="$2"; shift 2 ;;
        --repeats) REPEATS="$2"; shift 2 ;;
        --block-size) BLOCK_SIZE="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --cooldown-seconds) COOLDOWN_SECONDS="$2"; shift 2 ;;
        --temperature-stop) TEMPERATURE_STOP="$2"; shift 2 ;;
        --temperature-resume) TEMPERATURE_RESUME="$2"; shift 2 ;;
        --resume) RESUME=true; shift ;;
        --pilot-only) PILOT_ONLY=true; shift ;;
        --tegrastats) TEGRASTATS="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 64 ;;
    esac
done

cd "$ROOT"
[[ -n "$MODELS_CONFIG" && -f "$MODELS_CONFIG" ]] || { echo "--models-config is required" >&2; exit 64; }
[[ "$BLOCK_SIZE" -eq 64 ]] || { echo "Stage 5B is frozen to block size 64" >&2; exit 64; }
[[ "$REPEATS" -ge 3 ]] || { echo "--repeats must be at least 3" >&2; exit 64; }
mkdir -p "$OUTPUT_DIR"/{cases,logs,tegrastats,complete,summary,generated_workloads,inventory}
MODEL_INVENTORY_ROOT="${STAGE5B_MODEL_INVENTORY_ROOT:?Set STAGE5B_MODEL_INVENTORY_ROOT to a local model directory}"
{
    echo -e "path\tsize_bytes"
    find "$MODEL_INVENTORY_ROOT" -type f -name '*.gguf' -printf '%p\t%s\n' | sort
} > "$OUTPUT_DIR/inventory/local_gguf_files.tsv"
MANIFEST="$OUTPUT_DIR/run_manifest.csv"
HEADER="case_name,kind,model_id,model_size,quantization,prefix_target,path,repeat_id,run_order,status,start_time,end_time,runtime_seconds,request_rows,csv_path,log_path,tegrastats_path,tegrastats_pid,tegrastats_cleanup,pre_temperature_c,max_temperature_c,thermal_valid,thermal_retry_count,requested_layers,offloaded_layers,total_layers,backend_actual,cpu_fallback,structural_pass,failure_reason"
if [[ ! -s "$MANIFEST" ]]; then echo "$HEADER" > "$MANIFEST"; fi
[[ "$(head -n 1 "$MANIFEST")" == "$HEADER" ]] || { echo "manifest schema mismatch" >&2; exit 65; }
CASE_CONFIG_MANIFEST="$OUTPUT_DIR/case_configuration.csv"
CASE_CONFIG_HEADER="case_name,run_order,model_id,prefix_target,path,ctx,batch,ubatch,threads,ngl,max_cache_entries,max_cache_tokens"
if [[ ! -s "$CASE_CONFIG_MANIFEST" ]]; then echo "$CASE_CONFIG_HEADER" > "$CASE_CONFIG_MANIFEST"; fi
[[ "$(head -n 1 "$CASE_CONFIG_MANIFEST")" == "$CASE_CONFIG_HEADER" ]] || { echo "case configuration schema mismatch" >&2; exit 65; }

BENCH="$ROOT/build_runtime_cuda_verify/prefix_cache_manager_bench"
GENERATOR="$ROOT/scripts/generate_stage_5_8_long_prefix_workload.py"
SUMMARIZER="$ROOT/scripts/summarize_stage_5_8_multimodel_long_prefix.py"
TOKENIZER="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tokenizer"])' "$MODELS_CONFIG")"
[[ -x "$BENCH" && -x "$TOKENIZER" ]] || { echo "benchmark/tokenizer missing" >&2; exit 66; }

MODEL_TSV="$OUTPUT_DIR/model_execution_plan.tsv"
python3 - "$MODELS_CONFIG" > "$MODEL_TSV" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
print("id\tsize\tquantization\tpath\tctx\tbatch\tubatch\tthreads\tngl")
for m in cfg["models"]:
    print("\t".join(str(m[k]) for k in
          ("id", "size", "quantization", "path", "ctx", "batch", "ubatch", "threads", "ngl")))
PY

TEGRA_PID=""
cleanup_tegrastats() {
    if [[ -n "$TEGRA_PID" ]]; then
        if kill -0 "$TEGRA_PID" 2>/dev/null; then kill "$TEGRA_PID" 2>/dev/null || true; fi
        wait "$TEGRA_PID" 2>/dev/null || true
        if kill -0 "$TEGRA_PID" 2>/dev/null; then return 1; fi
        TEGRA_PID=""
    fi
}
trap cleanup_tegrastats EXIT INT TERM

temperature_c() {
    local maximum=0 value file
    for file in /sys/devices/virtual/thermal/thermal_zone*/temp; do
        [[ -r "$file" ]] || continue
        read -r value < "$file" 2>/dev/null || continue
        [[ "$value" =~ ^[0-9]+$ ]] || continue
        (( value > maximum )) && maximum=$value
    done
    awk -v value="$maximum" 'BEGIN { printf "%.3f", value/1000.0 }'
}
wait_for_temperature() {
    local value="$(temperature_c)"
    while awk -v value="$value" -v limit="$TEMPERATURE_STOP" 'BEGIN { exit !(value > limit) }'; do
        sleep 15; value="$(temperature_c)"
    done
    printf '%s' "$value"
}
wait_until_resume() {
    local value="$(temperature_c)"
    while awk -v value="$value" -v limit="$TEMPERATURE_RESUME" 'BEGIN { exit !(value > limit) }'; do
        sleep 15; value="$(temperature_c)"
    done
}
LAST_CASE_EXECUTED=true
cooldown() {
    [[ "$LAST_CASE_EXECUTED" == false || "$COOLDOWN_SECONDS" -le 0 ]] || sleep "$COOLDOWN_SECONDS"
}

RUN_ORDER="$(awk -F, 'NR>1 && $9+0>m {m=$9+0} END {print m+0}' "$MANIFEST")"
case_complete() {
    local name="$1"
    [[ "$RESUME" == true && -f "$OUTPUT_DIR/complete/$name.complete" ]] || return 1
    awk -F, -v n="$name" '$1==n && $10=="complete" {ok=1} END {exit !ok}' "$MANIFEST"
}
record() {
    local values=("$@") line="" value
    for value in "${values[@]}"; do value="${value//,/;}"; line+="${line:+,}$value"; done
    echo "$line" >> "$MANIFEST"
}

run_case() {
    local name="$1" kind="$2" model_id="$3" model_size="$4" quant="$5" model="$6"
    local target="$7" path="$8" repeat="$9" ctx="${10}" batch="${11}" ubatch="${12}"
    local threads="${13}" ngl="${14}" mode="${15:-performance}"
    LAST_CASE_EXECUTED=false
    if case_complete "$name"; then echo "preserving complete $name"; return 0; fi
    LAST_CASE_EXECUTED=true
    local retry=0 resume_retry=0 base_suffix=""
    if [[ -e "$OUTPUT_DIR/cases/${name}.csv" || -e "$OUTPUT_DIR/logs/${name}.log" || -e "$OUTPUT_DIR/tegrastats/${name}.log" ]]; then
        resume_retry=1
        while [[ -e "$OUTPUT_DIR/cases/${name}_resume_retry${resume_retry}.csv" \
              || -e "$OUTPUT_DIR/logs/${name}_resume_retry${resume_retry}.log" \
              || -e "$OUTPUT_DIR/tegrastats/${name}_resume_retry${resume_retry}.log" ]]; do
            resume_retry=$((resume_retry + 1))
        done
        base_suffix="_resume_retry${resume_retry}"
    fi
    while true; do
        RUN_ORDER=$((RUN_ORDER + 1))
        local suffix="$base_suffix"; [[ "$retry" -eq 0 ]] || suffix+="_thermal_retry${retry}"
        local csv="$OUTPUT_DIR/cases/${name}${suffix}.csv" log="$OUTPUT_DIR/logs/${name}${suffix}.log"
        local tegra="$OUTPUT_DIR/tegrastats/${name}${suffix}.log" workload
        workload="$OUTPUT_DIR/generated_workloads/$model_id/$target"
        local cache_tokens=$((target * 2 + BLOCK_SIZE * 2))
        local max_prefix_tokens effective_batch="$batch" effective_ctx="$ctx" required_ctx
        max_prefix_tokens="$(python3 -c 'import json,sys; print(max(v["actual_prefix_tokens"] for v in json.load(open(sys.argv[1]))["prefixes"].values()))' "$workload/workload_metadata.json")"
        (( max_prefix_tokens > effective_batch )) && effective_batch="$max_prefix_tokens"
        required_ctx=$((max_prefix_tokens + cache_tokens + 128 + BLOCK_SIZE))
        if (( required_ctx > effective_ctx )); then effective_ctx=$(( (required_ctx + 1023) / 1024 * 1024 )); fi
        echo "$name,$RUN_ORDER,$model_id,$target,$path,$effective_ctx,$effective_batch,$ubatch,$threads,$ngl,2,$cache_tokens" >> "$CASE_CONFIG_MANIFEST"
        local pre start end begin_ns end_ns runtime status rows expected_rows max_temp cleanup=success tegra_pid reason=""
        expected_rows="$(awk 'NF && $1 !~ /^#/ {count++} END {print count+0}' "$workload/request_trace.tsv")"
        pre="$(wait_for_temperature)"; start="$(date --iso-8601=seconds)"; begin_ns="$(date +%s%N)"
        "$TEGRASTATS" --interval 250 > "$tegra" 2>&1 & TEGRA_PID=$!; tegra_pid="$TEGRA_PID"; kill -0 "$TEGRA_PID"
        local command=("$BENCH" --model "$model" --ctx "$effective_ctx" --batch "$effective_batch" --ubatch "$ubatch"
            --ngl "$ngl" --threads "$threads" --max-cache-entries 2 --max-cache-tokens "$cache_tokens"
            --worker-safety-tokens 128 --n-predict 4 --workload-mode semantic --prefix-cache-mode block
            --block-size "$BLOCK_SIZE" --semantic-prefix-manifest "$workload/prefix_manifest.tsv"
            --semantic-query-manifest "$workload/query_manifest.tsv" --semantic-request-trace "$workload/request_trace.tsv"
            --csv-out "$csv" --case-name "$name" --repeat-id "$repeat")
        if [[ "$mode" == performance ]]; then command+=(--block-run-mode performance --performance-path "$path" --run-order "$RUN_ORDER");
        else command+=(--block-validation compatibility); fi
        set +e; "${command[@]}" > "$log" 2>&1; status=$?; set -e
        cleanup_tegrastats || cleanup=failed
        end_ns="$(date +%s%N)"; end="$(date --iso-8601=seconds)"
        runtime="$(awk -v a="$begin_ns" -v b="$end_ns" 'BEGIN {printf "%.6f",(b-a)/1e9}')"
        rows=0; [[ -s "$csv" ]] && rows=$(( $(wc -l < "$csv") - 1 ))
        max_temp="$(python3 "$SUMMARIZER" --print-max-temperature --tegrastats "$tegra" 2>/dev/null || true)"
        local thermal=true
        [[ "$max_temp" =~ ^[0-9]+([.][0-9]+)?$ ]] || thermal=false
        if [[ "$thermal" == true ]] && awk -v v="$max_temp" -v l="$TEMPERATURE_STOP" 'BEGIN {exit !(v>l)}'; then thermal=false; fi
        set +e
        if [[ "$status" -eq 0 && "$cleanup" == success && "$thermal" == true ]]; then
            if [[ "$mode" == performance ]]; then
                python3 "$SUMMARIZER" --validate-case --csv "$csv" --log "$log" --tegrastats "$tegra" --path "$path" --expected-rows "$expected_rows"
            else
                python3 "$SUMMARIZER" --validate-compatibility --csv "$csv" --log "$log" --tegrastats "$tegra" --expected-rows "$expected_rows"
            fi
            status=$?
        fi
        set -e
        local layers requested="$ngl" offloaded=0 total=0 backend=unknown fallback=true structural=false
        layers="$(grep -Eo 'offloaded [0-9]+/[0-9]+ layers to GPU' "$log" | tail -n1 || true)"
        if [[ "$layers" =~ offloaded\ ([0-9]+)/([0-9]+) ]]; then offloaded="${BASH_REMATCH[1]}"; total="${BASH_REMATCH[2]}"; fi
        if grep -Eq 'ggml_cuda_init: found [1-9][0-9]* CUDA devices' "$log" && [[ "$offloaded" -gt 0 ]]; then backend=CUDA; fallback=false; fi
        if grep -Eq '\[performance final\] structural_all_pass=true|\[compatibility summary\] structural_all_pass=true' "$log"; then structural=true; fi
        if [[ "$thermal" == false && "$retry" -lt "$MAX_THERMAL_RETRIES" ]]; then
            reason="thermal_invalid"; record "$name" "$kind" "$model_id" "$model_size" "$quant" "$target" "$path" "$repeat" "$RUN_ORDER" thermal_invalid "$start" "$end" "$runtime" "$rows" "$csv" "$log" "$tegra" "$tegra_pid" "$cleanup" "$pre" "$max_temp" false "$retry" "$requested" "$offloaded" "$total" "$backend" "$fallback" "$structural" "$reason"
            retry=$((retry+1)); wait_until_resume; continue
        fi
        if [[ "$status" -ne 0 || "$cleanup" != success || "$thermal" != true ]]; then
            reason="case_validation_or_runtime_failure_$status"; record "$name" "$kind" "$model_id" "$model_size" "$quant" "$target" "$path" "$repeat" "$RUN_ORDER" failed "$start" "$end" "$runtime" "$rows" "$csv" "$log" "$tegra" "$tegra_pid" "$cleanup" "$pre" "$max_temp" "$thermal" "$retry" "$requested" "$offloaded" "$total" "$backend" "$fallback" "$structural" "$reason"
            echo "$name failed" >&2; return 1
        fi
        record "$name" "$kind" "$model_id" "$model_size" "$quant" "$target" "$path" "$repeat" "$RUN_ORDER" complete "$start" "$end" "$runtime" "$rows" "$csv" "$log" "$tegra" "$tegra_pid" "$cleanup" "$pre" "$max_temp" true "$retry" "$requested" "$offloaded" "$total" "$backend" "$fallback" "$structural" ""
        touch "$OUTPUT_DIR/complete/$name.complete"; echo "completed $name"; return 0
    done
}

# Generate every model/target workload before CUDA execution.
while IFS=$'\t' read -r id size quant model ctx batch ubatch threads ngl; do
    [[ "$id" == id ]] && continue
    IFS=',' read -r -a targets <<< "$PREFIX_LENGTHS"
    for target in "${targets[@]}"; do
        workload="$OUTPUT_DIR/generated_workloads/$id/$target"
        if [[ ! -s "$workload/workload_metadata.json" ]]; then
            python3 "$GENERATOR" --model "$model" --model-id "$id" --target-prefix-tokens "$target" \
                --block-size "$BLOCK_SIZE" --tokenizer "$TOKENIZER" --output-dir "$workload"
        fi
    done
done < "$MODEL_TSV"

model_index=0
while IFS=$'\t' read -r id size quant model ctx batch ubatch threads ngl; do
    [[ "$id" == id ]] && continue
    (( model_index += 1 ))
    [[ "$model_index" -eq 1 ]] || sleep 30
    pilot_failed=false
    for path in monolithic canonical cached; do
        run_case "pilot_${id}_512_${path}" pilot "$id" "$size" "$quant" "$model" 512 "$path" 0 "$ctx" "$batch" "$ubatch" "$threads" "$ngl" performance || pilot_failed=true
        cooldown
    done
    if [[ "$pilot_failed" == true ]]; then echo "$id pilot failed; skipping model"; continue; fi
    if [[ "$PILOT_ONLY" == true ]]; then continue; fi
    run_case "compat_${id}_1024" compatibility "$id" "$size" "$quant" "$model" 1024 compatibility 0 "$ctx" "$batch" "$ubatch" "$threads" "$ngl" compatibility || { echo "$id compatibility smoke failed"; continue; }
    cooldown
    if [[ "$size" == "3B" ]]; then
        run_case "capacity_pilot_${id}_2048_cached" capacity_pilot "$id" "$size" "$quant" "$model" 2048 cached 0 "$ctx" "$batch" "$ubatch" "$threads" "$ngl" performance \
            || { echo "$id 2048 capacity pilot failed; skipping formal matrix"; continue; }
        cooldown
    fi
    IFS=',' read -r -a targets <<< "$PREFIX_LENGTHS"
    for target in "${targets[@]}"; do
        for path in monolithic canonical cached; do
            run_case "warmup_${id}_${target}_${path}" warmup "$id" "$size" "$quant" "$model" "$target" "$path" 0 "$ctx" "$batch" "$ubatch" "$threads" "$ngl" performance || exit $?
            cooldown
        done
    done
    for ((repeat=1; repeat<=REPEATS; repeat++)); do
        case "$repeat" in 1) paths=(monolithic canonical cached);; 2) paths=(canonical cached monolithic);; *) paths=(cached monolithic canonical);; esac
        for target in "${targets[@]}"; do
            for path in "${paths[@]}"; do
                run_case "formal_${id}_${target}_${path}_rep${repeat}" formal "$id" "$size" "$quant" "$model" "$target" "$path" "$repeat" "$ctx" "$batch" "$ubatch" "$threads" "$ngl" performance || exit $?
                cooldown
            done
        done
    done
done < "$MODEL_TSV"

if [[ "$PILOT_ONLY" == false ]]; then
    python3 "$SUMMARIZER" --input-dir "$OUTPUT_DIR" --output-dir "$OUTPUT_DIR/summary" --models-config "$MODELS_CONFIG"
    if [[ -s "$OUTPUT_DIR/summary/cv_extensions.csv" ]] \
        && [[ "$(wc -l < "$OUTPUT_DIR/summary/cv_extensions.csv")" -gt 1 ]]; then
        while IFS=, read -r extension_id extension_target extension_path _reason; do
            [[ "$extension_id" == model_id ]] && continue
            model_row="$(awk -F '\t' -v id="$extension_id" '$1==id {print; exit}' "$MODEL_TSV")"
            [[ -n "$model_row" ]] || { echo "missing model plan for CV extension $extension_id" >&2; exit 67; }
            IFS=$'\t' read -r id size quant model ctx batch ubatch threads ngl <<< "$model_row"
            for repeat in 4 5; do
                run_case "formal_${id}_${extension_target}_${extension_path}_rep${repeat}" formal \
                    "$id" "$size" "$quant" "$model" "$extension_target" "$extension_path" "$repeat" \
                    "$ctx" "$batch" "$ubatch" "$threads" "$ngl" performance
                cooldown
            done
        done < "$OUTPUT_DIR/summary/cv_extensions.csv"
        python3 "$SUMMARIZER" --input-dir "$OUTPUT_DIR" --output-dir "$OUTPUT_DIR/summary" --models-config "$MODELS_CONFIG"
    fi
fi
echo "stage5b_runner_finished=true"
