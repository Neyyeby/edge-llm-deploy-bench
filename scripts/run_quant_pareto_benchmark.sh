#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# EdgeLLM Quantization Pareto Benchmark Runner
# ============================================================
# Purpose:
#   Read enabled models from configs/models.yaml.
#   For each model, run runtime profiling benchmark.
#   Merge all model results into one quantization Pareto CSV.
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_CONFIG="${MODEL_CONFIG:-${PROJECT_ROOT}/configs/models.yaml}"
MODEL_FILTER="${MODEL_FILTER:-}"

PROMPT_FILE="${PROMPT_FILE:-${PROJECT_ROOT}/prompts/benchmark/kv_cache.txt}"
PROMPT_NAME="${PROMPT_NAME:-$(basename "${PROMPT_FILE}" .txt)}"

CTX="${CTX:-2048}"
NGL="${NGL:-999}"
THREADS="${THREADS:-4}"
SAMPLER="${SAMPLER:-greedy}"
INTERVAL_MS="${INTERVAL_MS:-100}"

N_PREDICT_VALUES="${N_PREDICT_VALUES:-32 64 128}"
REPEATS="${REPEATS:-3}"

QUANT_RUN_TAG="$(date +%Y%m%d_%H%M%S)"

OUTPUT_ROOT="${PROJECT_ROOT}/outputs/quant_pareto"
RUN_DIR="${OUTPUT_ROOT}/runs/${QUANT_RUN_TAG}"
SUMMARY_DIR="${OUTPUT_ROOT}/summary"
RAW_CSV="${SUMMARY_DIR}/quant_pareto_${QUANT_RUN_TAG}.csv"
AGG_CSV="${SUMMARY_DIR}/quant_pareto_${QUANT_RUN_TAG}_agg.csv"
LATEST_RAW_CSV="${SUMMARY_DIR}/quant_pareto_latest.csv"
LATEST_AGG_CSV="${SUMMARY_DIR}/quant_pareto_latest_agg.csv"
MODEL_LIST="${RUN_DIR}/enabled_models.tsv"

mkdir -p "${RUN_DIR}" "${SUMMARY_DIR}"

echo "============================================================"
echo " EdgeLLM Quantization Pareto Benchmark Runner"
echo "============================================================"
echo "[info] PROJECT_ROOT      = ${PROJECT_ROOT}"
echo "[info] MODEL_CONFIG      = ${MODEL_CONFIG}"
echo "[info] MODEL_FILTER      = ${MODEL_FILTER}"
echo "[info] PROMPT_FILE       = ${PROMPT_FILE}"
echo "[info] PROMPT_NAME       = ${PROMPT_NAME}"
echo "[info] CTX               = ${CTX}"
echo "[info] NGL               = ${NGL}"
echo "[info] THREADS           = ${THREADS}"
echo "[info] SAMPLER           = ${SAMPLER}"
echo "[info] INTERVAL_MS       = ${INTERVAL_MS}"
echo "[info] N_PREDICT_VALUES  = ${N_PREDICT_VALUES}"
echo "[info] REPEATS           = ${REPEATS}"
echo "[info] QUANT_RUN_TAG     = ${QUANT_RUN_TAG}"
echo "[info] RAW_CSV           = ${RAW_CSV}"
echo "[info] AGG_CSV           = ${AGG_CSV}"
echo "============================================================"

if [[ ! -f "${MODEL_CONFIG}" ]]; then
  echo "[error] model config not found: ${MODEL_CONFIG}"
  exit 1
fi

if [[ ! -f "${PROMPT_FILE}" ]]; then
  echo "[error] prompt file not found: ${PROMPT_FILE}"
  exit 1
fi

if [[ ! -x "${PROJECT_ROOT}/scripts/list_enabled_models.py" ]]; then
  echo "[error] missing script: scripts/list_enabled_models.py"
  exit 1
fi

if [[ ! -x "${PROJECT_ROOT}/scripts/run_runtime_profile_benchmark.sh" ]]; then
  echo "[error] missing script: scripts/run_runtime_profile_benchmark.sh"
  exit 1
fi

if [[ ! -x "${PROJECT_ROOT}/scripts/summarize_quant_pareto.py" ]]; then
  echo "[error] missing script: scripts/summarize_quant_pareto.py"
  exit 1
fi

python3 "${PROJECT_ROOT}/scripts/list_enabled_models.py" \
  --config "${MODEL_CONFIG}" \
  --filter "${MODEL_FILTER}" \
  > "${MODEL_LIST}"

if [[ ! -s "${MODEL_LIST}" ]]; then
  echo "[error] no enabled models selected"
  exit 1
fi

echo
echo "[info] selected models:"
cat "${MODEL_LIST}"

append_profile_csv_with_model_meta() {
  local input_csv="$1"
  local short_name="$2"
  local model_size="$3"
  local quant="$4"
  local model_file_mb="$5"

  python3 - \
    "${input_csv}" \
    "${RAW_CSV}" \
    "${short_name}" \
    "${model_size}" \
    "${quant}" \
    "${model_file_mb}" \
    "${PROMPT_NAME}" <<'PY'
import csv
import os
import sys

input_csv, raw_csv, short_name, model_size, quant, model_file_mb, prompt_name = sys.argv[1:]

with open(input_csv, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

if not rows:
    raise RuntimeError(f"empty input csv: {input_csv}")

out_rows = []
for row in rows:
    out = {
        "model_name": short_name,
        "model_size": model_size,
        "quant": quant,
        "model_file_mb": model_file_mb,
        "prompt_name": prompt_name,
    }
    out.update(row)
    # Force canonical model_name from registry, because profile runner also has model_name.
    out["model_name"] = short_name
    out_rows.append(out)

write_header = not os.path.exists(raw_csv)

with open(raw_csv, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    if write_header:
        writer.writeheader()
    writer.writerows(out_rows)
PY
}

while IFS=$'\t' read -r short_name model_path model_size quant model_file_mb; do
  echo
  echo "============================================================"
  echo "[model] short_name    = ${short_name}"
  echo "[model] model_path    = ${model_path}"
  echo "[model] model_size    = ${model_size}"
  echo "[model] quant         = ${quant}"
  echo "[model] model_file_mb = ${model_file_mb}"
  echo "============================================================"

  MODEL_NAME="${short_name}" \
  MODEL_PATH="${model_path}" \
  PROMPT_FILE="${PROMPT_FILE}" \
  PROMPT_NAME="${PROMPT_NAME}" \
  CTX="${CTX}" \
  NGL="${NGL}" \
  THREADS="${THREADS}" \
  SAMPLER="${SAMPLER}" \
  INTERVAL_MS="${INTERVAL_MS}" \
  N_PREDICT_VALUES="${N_PREDICT_VALUES}" \
  REPEATS="${REPEATS}" \
    "${PROJECT_ROOT}/scripts/run_runtime_profile_benchmark.sh"

  PROFILE_LATEST="${PROJECT_ROOT}/outputs/profiling/summary/profile_benchmark_latest.csv"

  if [[ ! -s "${PROFILE_LATEST}" ]]; then
    echo "[error] profile latest csv not found: ${PROFILE_LATEST}"
    exit 1
  fi

  append_profile_csv_with_model_meta \
    "${PROFILE_LATEST}" \
    "${short_name}" \
    "${model_size}" \
    "${quant}" \
    "${model_file_mb}"

done < "${MODEL_LIST}"

cp "${RAW_CSV}" "${LATEST_RAW_CSV}"

python3 "${PROJECT_ROOT}/scripts/summarize_quant_pareto.py" \
  --input "${RAW_CSV}" \
  --output "${AGG_CSV}"

cp "${AGG_CSV}" "${LATEST_AGG_CSV}"

echo
echo "============================================================"
echo "[done] quantization pareto benchmark finished"
echo "[info] raw csv        = ${RAW_CSV}"
echo "[info] agg csv        = ${AGG_CSV}"
echo "[info] latest raw csv = ${LATEST_RAW_CSV}"
echo "[info] latest agg csv = ${LATEST_AGG_CSV}"
echo "============================================================"

echo
echo "[preview] latest aggregated results:"
head -n 20 "${LATEST_AGG_CSV}"
