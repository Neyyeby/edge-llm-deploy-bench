#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# EdgeLLM Runtime Benchmark Runner
# ============================================================
# Purpose:
#   Run edge_llm_runtime repeatedly across prompts and generation lengths.
#   Collect each run as JSONL and aggregate summary rows into CSV.
#
# Current scope:
#   - single model
#   - greedy decoding
#   - multiple prompts
#   - multiple n_predict values
#   - repeated runs
#
# Later extension:
#   - sample decoding
#   - quantization comparison
#   - tegrastats alignment
#   - prompt cache experiments
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${PROJECT_ROOT}/build_runtime/edge_llm_runtime"

MODEL_PATH="${MODEL_PATH:-/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
MODEL_NAME="${MODEL_NAME:-qwen05b_q4}"

CTX="${CTX:-2048}"
NGL="${NGL:-999}"
THREADS="${THREADS:-4}"

# Space-separated list. You can override like:
#   N_PREDICT_VALUES="32 64 128" scripts/run_runtime_benchmark.sh
N_PREDICT_VALUES="${N_PREDICT_VALUES:-32 64 128}"

# Number of repeated runs for each case.
# You can override like:
#   REPEATS=1 scripts/run_runtime_benchmark.sh
REPEATS="${REPEATS:-3}"

SAMPLER="${SAMPLER:-greedy}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"

PROMPT_DIR="${PROJECT_ROOT}/prompts/benchmark"
RUN_DIR="${PROJECT_ROOT}/outputs/benchmark/runs/${RUN_TAG}"
LOG_DIR="${PROJECT_ROOT}/outputs/benchmark/logs/${RUN_TAG}"
SUMMARY_DIR="${PROJECT_ROOT}/outputs/benchmark/summary"
SUMMARY_CSV="${SUMMARY_DIR}/runtime_benchmark_${RUN_TAG}.csv"
LATEST_CSV="${SUMMARY_DIR}/runtime_benchmark_latest.csv"

LLAMA_LIB_DIR="${PROJECT_ROOT}/third_party/llama.cpp/build/bin"
export LD_LIBRARY_PATH="${LLAMA_LIB_DIR}:${LD_LIBRARY_PATH:-}"

mkdir -p "${RUN_DIR}" "${LOG_DIR}" "${SUMMARY_DIR}"

echo "============================================================"
echo " EdgeLLM Runtime Benchmark Runner"
echo "============================================================"
echo "[info] PROJECT_ROOT      = ${PROJECT_ROOT}"
echo "[info] BIN               = ${BIN}"
echo "[info] MODEL_PATH        = ${MODEL_PATH}"
echo "[info] MODEL_NAME        = ${MODEL_NAME}"
echo "[info] CTX               = ${CTX}"
echo "[info] NGL               = ${NGL}"
echo "[info] THREADS           = ${THREADS}"
echo "[info] N_PREDICT_VALUES  = ${N_PREDICT_VALUES}"
echo "[info] REPEATS           = ${REPEATS}"
echo "[info] SAMPLER           = ${SAMPLER}"
echo "[info] RUN_TAG           = ${RUN_TAG}"
echo "[info] RUN_DIR           = ${RUN_DIR}"
echo "[info] LOG_DIR           = ${LOG_DIR}"
echo "[info] SUMMARY_CSV       = ${SUMMARY_CSV}"
echo "============================================================"

if [[ ! -x "${BIN}" ]]; then
  echo "[error] binary not found or not executable: ${BIN}"
  echo "[hint] run: scripts/build_cpp_runtime.sh"
  exit 1
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "[error] model not found: ${MODEL_PATH}"
  echo "[hint] use: find /home/seeed/models -iname '*.gguf' | head"
  exit 1
fi

if [[ ! -d "${PROMPT_DIR}" ]]; then
  echo "[error] prompt directory not found: ${PROMPT_DIR}"
  exit 1
fi

shopt -s nullglob
PROMPT_FILES=("${PROMPT_DIR}"/*.txt)
shopt -u nullglob

if [[ ${#PROMPT_FILES[@]} -eq 0 ]]; then
  echo "[error] no prompt files found in: ${PROMPT_DIR}"
  exit 1
fi

cat > "${SUMMARY_CSV}" <<'CSV'
case_name,model_name,prompt_name,sampler,n_predict,ctx,ngl,threads,run_id,prompt_tokens,generated_tokens,tokenize_ms,prompt_eval_ms,first_token_sample_ms,ttft_ms,tpot_ms,total_decode_ms,total_ms,output_file,log_file
CSV

run_one_case() {
  local prompt_file="$1"
  local prompt_name="$2"
  local n_predict="$3"
  local run_id="$4"

  local case_name="${MODEL_NAME}_${prompt_name}_${SAMPLER}_n${n_predict}_ctx${CTX}_run${run_id}"
  local output_jsonl="${RUN_DIR}/${case_name}.jsonl"
  local run_log="${LOG_DIR}/${case_name}.log"

  echo
  echo "------------------------------------------------------------"
  echo "[run] case_name = ${case_name}"
  echo "[run] prompt    = ${prompt_file}"
  echo "[run] output    = ${output_jsonl}"
  echo "[run] log       = ${run_log}"
  echo "------------------------------------------------------------"

  local sampler_args=()
  if [[ "${SAMPLER}" == "greedy" ]]; then
    sampler_args=(--greedy)
  else
    echo "[error] unsupported SAMPLER=${SAMPLER}; current runner only supports greedy"
    exit 1
  fi

  set +e
  "${BIN}" \
    --model "${MODEL_PATH}" \
    --prompt-file "${prompt_file}" \
    --n-predict "${n_predict}" \
    --ctx "${CTX}" \
    --ngl "${NGL}" \
    --threads "${THREADS}" \
    "${sampler_args[@]}" \
    --output "${output_jsonl}" \
    > "${run_log}" 2>&1
  local ret=$?
  set -e

  if [[ ${ret} -ne 0 ]]; then
    echo "[error] runtime failed for case: ${case_name}"
    echo "[error] last 80 lines of log:"
    tail -n 80 "${run_log}" || true
    exit ${ret}
  fi

  if [[ ! -s "${output_jsonl}" ]]; then
    echo "[error] output jsonl is empty or missing: ${output_jsonl}"
    tail -n 80 "${run_log}" || true
    exit 1
  fi

  python3 - \
    "${output_jsonl}" \
    "${case_name}" \
    "${MODEL_NAME}" \
    "${prompt_name}" \
    "${SAMPLER}" \
    "${n_predict}" \
    "${CTX}" \
    "${NGL}" \
    "${THREADS}" \
    "${run_id}" \
    "${SUMMARY_CSV}" \
    "${run_log}" <<'PY'
import csv
import json
import sys

(
    jsonl_path,
    case_name,
    model_name,
    prompt_name,
    sampler,
    n_predict,
    ctx,
    ngl,
    threads,
    run_id,
    csv_path,
    log_file,
) = sys.argv[1:]

with open(jsonl_path, "r", encoding="utf-8") as f:
    first_line = f.readline().strip()

if not first_line:
    raise RuntimeError(f"empty JSONL file: {jsonl_path}")

summary = json.loads(first_line)

if summary.get("event") != "summary":
    raise RuntimeError(f"first JSONL line is not summary: {jsonl_path}")

row = {
    "case_name": case_name,
    "model_name": model_name,
    "prompt_name": prompt_name,
    "sampler": sampler,
    "n_predict": n_predict,
    "ctx": ctx,
    "ngl": ngl,
    "threads": threads,
    "run_id": run_id,
    "prompt_tokens": summary.get("prompt_tokens", ""),
    "generated_tokens": summary.get("generated_tokens", ""),
    "tokenize_ms": summary.get("tokenize_ms", ""),
    "prompt_eval_ms": summary.get("prompt_eval_ms", ""),
    "first_token_sample_ms": summary.get("first_token_sample_ms", ""),
    "ttft_ms": summary.get("ttft_ms", ""),
    "tpot_ms": summary.get("tpot_ms", ""),
    "total_decode_ms": summary.get("total_decode_ms", ""),
    "total_ms": summary.get("total_ms", ""),
    "output_file": jsonl_path,
    "log_file": log_file,
}

fieldnames = [
    "case_name",
    "model_name",
    "prompt_name",
    "sampler",
    "n_predict",
    "ctx",
    "ngl",
    "threads",
    "run_id",
    "prompt_tokens",
    "generated_tokens",
    "tokenize_ms",
    "prompt_eval_ms",
    "first_token_sample_ms",
    "ttft_ms",
    "tpot_ms",
    "total_decode_ms",
    "total_ms",
    "output_file",
    "log_file",
]

with open(csv_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writerow(row)

print(
    "[summary] "
    f"prompt_tokens={row['prompt_tokens']} "
    f"generated_tokens={row['generated_tokens']} "
    f"ttft_ms={row['ttft_ms']} "
    f"tpot_ms={row['tpot_ms']} "
    f"total_ms={row['total_ms']}"
)
PY
}

for prompt_file in "${PROMPT_FILES[@]}"; do
  prompt_base="$(basename "${prompt_file}")"
  prompt_name="${prompt_base%.txt}"

  for n_predict in ${N_PREDICT_VALUES}; do
    for ((run_id = 0; run_id < REPEATS; run_id++)); do
      run_one_case "${prompt_file}" "${prompt_name}" "${n_predict}" "${run_id}"
    done
  done
done

cp "${SUMMARY_CSV}" "${LATEST_CSV}"

echo
echo "============================================================"
echo "[done] benchmark finished"
echo "[info] summary csv = ${SUMMARY_CSV}"
echo "[info] latest csv  = ${LATEST_CSV}"
echo "[info] runs dir    = ${RUN_DIR}"
echo "[info] logs dir    = ${LOG_DIR}"
echo "============================================================"

echo
echo "[preview] summary head:"
head -n 10 "${SUMMARY_CSV}"
