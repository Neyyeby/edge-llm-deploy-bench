#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# EdgeLLM Runtime Profiling Benchmark Runner
# ============================================================
# Purpose:
#   Run multiple runtime profiling cases.
#   For each case:
#     1. run edge_llm_runtime with tegrastats
#     2. parse tegrastats log
#     3. merge runtime summary + profiling summary
#   Then aggregate all merged rows into one CSV.
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
MODEL_NAME="${MODEL_NAME:-qwen05b_q4}"

PROMPT_FILE="${PROMPT_FILE:-${PROJECT_ROOT}/prompts/benchmark/kv_cache.txt}"
PROMPT_NAME="${PROMPT_NAME:-$(basename "${PROMPT_FILE}" .txt)}"

CTX="${CTX:-2048}"
NGL="${NGL:-999}"
THREADS="${THREADS:-4}"
SAMPLER="${SAMPLER:-greedy}"
INTERVAL_MS="${INTERVAL_MS:-100}"

N_PREDICT_VALUES="${N_PREDICT_VALUES:-32 64 128}"
REPEATS="${REPEATS:-3}"

PROFILE_RUN_TAG="$(date +%Y%m%d_%H%M%S)"

PROFILE_ROOT="${PROJECT_ROOT}/outputs/profiling"
RUN_DIR="${PROFILE_ROOT}/runs/${PROFILE_RUN_TAG}"
SUMMARY_DIR="${PROFILE_ROOT}/summary"
SUMMARY_CSV="${SUMMARY_DIR}/profile_benchmark_${PROFILE_RUN_TAG}.csv"
LATEST_CSV="${SUMMARY_DIR}/profile_benchmark_latest.csv"

mkdir -p "${RUN_DIR}" "${SUMMARY_DIR}"

echo "============================================================"
echo " EdgeLLM Runtime Profiling Benchmark Runner"
echo "============================================================"
echo "[info] PROJECT_ROOT      = ${PROJECT_ROOT}"
echo "[info] MODEL_PATH        = ${MODEL_PATH}"
echo "[info] MODEL_NAME        = ${MODEL_NAME}"
echo "[info] PROMPT_FILE       = ${PROMPT_FILE}"
echo "[info] PROMPT_NAME       = ${PROMPT_NAME}"
echo "[info] CTX               = ${CTX}"
echo "[info] NGL               = ${NGL}"
echo "[info] THREADS           = ${THREADS}"
echo "[info] SAMPLER           = ${SAMPLER}"
echo "[info] INTERVAL_MS       = ${INTERVAL_MS}"
echo "[info] N_PREDICT_VALUES  = ${N_PREDICT_VALUES}"
echo "[info] REPEATS           = ${REPEATS}"
echo "[info] PROFILE_RUN_TAG   = ${PROFILE_RUN_TAG}"
echo "[info] RUN_DIR           = ${RUN_DIR}"
echo "[info] SUMMARY_CSV       = ${SUMMARY_CSV}"
echo "============================================================"

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "[error] model not found: ${MODEL_PATH}"
  exit 1
fi

if [[ ! -f "${PROMPT_FILE}" ]]; then
  echo "[error] prompt file not found: ${PROMPT_FILE}"
  exit 1
fi

if [[ ! -x "${PROJECT_ROOT}/scripts/profile_runtime_with_tegrastats.sh" ]]; then
  echo "[error] missing script: scripts/profile_runtime_with_tegrastats.sh"
  exit 1
fi

if [[ ! -x "${PROJECT_ROOT}/scripts/parse_tegrastats_log.py" ]]; then
  echo "[error] missing script: scripts/parse_tegrastats_log.py"
  exit 1
fi

if [[ ! -x "${PROJECT_ROOT}/scripts/merge_runtime_profile_summary.py" ]]; then
  echo "[error] missing script: scripts/merge_runtime_profile_summary.py"
  exit 1
fi

append_merged_csv() {
  local merged_csv="$1"

  if [[ ! -s "${merged_csv}" ]]; then
    echo "[error] merged csv missing or empty: ${merged_csv}"
    exit 1
  fi

  if [[ ! -f "${SUMMARY_CSV}" ]]; then
    head -n 1 "${merged_csv}" > "${SUMMARY_CSV}"
  fi

  tail -n +2 "${merged_csv}" >> "${SUMMARY_CSV}"
}

run_one_case() {
  local n_predict="$1"
  local run_id="$2"

  local case_name="${MODEL_NAME}_${PROMPT_NAME}_${SAMPLER}_n${n_predict}_ctx${CTX}_run${run_id}"

  local runtime_jsonl="${RUN_DIR}/${case_name}.jsonl"
  local tegralog="${RUN_DIR}/${case_name}.tegrastats.log"
  local metadata="${RUN_DIR}/${case_name}.metadata.env"
  local tegra_summary="${RUN_DIR}/${case_name}.tegrastats_summary.csv"
  local merged_csv="${RUN_DIR}/${case_name}.runtime_profile_merged.csv"

  echo
  echo "------------------------------------------------------------"
  echo "[run] case_name = ${case_name}"
  echo "[run] n_predict = ${n_predict}"
  echo "[run] run_id    = ${run_id}"
  echo "------------------------------------------------------------"

  PROFILE_RUN_TAG="${PROFILE_RUN_TAG}" \
  CASE_NAME="${case_name}" \
  MODEL_PATH="${MODEL_PATH}" \
  MODEL_NAME="${MODEL_NAME}" \
  PROMPT_FILE="${PROMPT_FILE}" \
  N_PREDICT="${n_predict}" \
  CTX="${CTX}" \
  NGL="${NGL}" \
  THREADS="${THREADS}" \
  SAMPLER="${SAMPLER}" \
  INTERVAL_MS="${INTERVAL_MS}" \
    "${PROJECT_ROOT}/scripts/profile_runtime_with_tegrastats.sh"

  if [[ ! -s "${runtime_jsonl}" ]]; then
    echo "[error] runtime jsonl not found: ${runtime_jsonl}"
    exit 1
  fi

  if [[ ! -s "${tegralog}" ]]; then
    echo "[error] tegrastats log not found: ${tegralog}"
    exit 1
  fi

  if [[ ! -s "${metadata}" ]]; then
    echo "[error] metadata not found: ${metadata}"
    exit 1
  fi

  python3 "${PROJECT_ROOT}/scripts/parse_tegrastats_log.py" \
    --tegrastats "${tegralog}" \
    --metadata "${metadata}" \
    --output "${tegra_summary}"

  python3 "${PROJECT_ROOT}/scripts/merge_runtime_profile_summary.py" \
    --runtime-jsonl "${runtime_jsonl}" \
    --profile-csv "${tegra_summary}" \
    --output "${merged_csv}"

  append_merged_csv "${merged_csv}"
}

for n_predict in ${N_PREDICT_VALUES}; do
  for ((run_id = 0; run_id < REPEATS; run_id++)); do
    run_one_case "${n_predict}" "${run_id}"
  done
done

cp "${SUMMARY_CSV}" "${LATEST_CSV}"

echo
echo "================================================------------"
echo "[done] profiling benchmark finished"
echo "[info] summary csv = ${SUMMARY_CSV}"
echo "[info] latest csv  = ${LATEST_CSV}"
echo "[info] run dir     = ${RUN_DIR}"
echo "================================================------------"

echo
echo "[preview] summary:"
head -n 10 "${SUMMARY_CSV}"
