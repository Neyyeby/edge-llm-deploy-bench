#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# EdgeLLM Runtime + tegrastats Profiler
# ============================================================
# Purpose:
#   Run one edge_llm_runtime case while collecting tegrastats logs.
#
# Outputs:
#   - runtime JSONL
#   - runtime stdout/stderr log
#   - tegrastats raw log
#   - metadata env file
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${PROJECT_ROOT}/build_runtime/edge_llm_runtime"

MODEL_PATH="${MODEL_PATH:-/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
MODEL_NAME="${MODEL_NAME:-qwen05b_q4}"

PROMPT_FILE="${PROMPT_FILE:-${PROJECT_ROOT}/prompts/benchmark/kv_cache.txt}"
PROMPT_TEXT="${PROMPT_TEXT:-In LLM inference, explain what KV cache stores and why it improves decoding speed.}"

N_PREDICT="${N_PREDICT:-128}"
CTX="${CTX:-2048}"
NGL="${NGL:-999}"
THREADS="${THREADS:-4}"
SAMPLER="${SAMPLER:-greedy}"

INTERVAL_MS="${INTERVAL_MS:-100}"

PROFILE_RUN_TAG="${PROFILE_RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
CASE_NAME="${CASE_NAME:-${MODEL_NAME}_${SAMPLER}_n${N_PREDICT}_ctx${CTX}_profile_${PROFILE_RUN_TAG}}"

PROFILE_ROOT="${PROJECT_ROOT}/outputs/profiling"
RUN_DIR="${PROFILE_ROOT}/runs/${PROFILE_RUN_TAG}"
mkdir -p "${RUN_DIR}"

RUNTIME_JSONL="${RUN_DIR}/${CASE_NAME}.jsonl"
RUNTIME_LOG="${RUN_DIR}/${CASE_NAME}.runtime.log"
TEGRALOG="${RUN_DIR}/${CASE_NAME}.tegrastats.log"
METADATA="${RUN_DIR}/${CASE_NAME}.metadata.env"

LLAMA_LIB_DIR="${PROJECT_ROOT}/third_party/llama.cpp/build/bin"
export LD_LIBRARY_PATH="${LLAMA_LIB_DIR}:${LD_LIBRARY_PATH:-}"

echo "============================================================"
echo " EdgeLLM Runtime + tegrastats Profiler"
echo "============================================================"
echo "[info] PROFILE_RUN_TAG = ${PROFILE_RUN_TAG}"
echo "[info] PROJECT_ROOT  = ${PROJECT_ROOT}"
echo "[info] BIN           = ${BIN}"
echo "[info] MODEL_PATH    = ${MODEL_PATH}"
echo "[info] MODEL_NAME    = ${MODEL_NAME}"
echo "[info] PROMPT_FILE   = ${PROMPT_FILE}"
echo "[info] N_PREDICT     = ${N_PREDICT}"
echo "[info] CTX           = ${CTX}"
echo "[info] NGL           = ${NGL}"
echo "[info] THREADS       = ${THREADS}"
echo "[info] SAMPLER       = ${SAMPLER}"
echo "[info] INTERVAL_MS   = ${INTERVAL_MS}"
echo "[info] CASE_NAME     = ${CASE_NAME}"
echo "[info] RUN_DIR       = ${RUN_DIR}"
echo "[info] RUNTIME_JSONL = ${RUNTIME_JSONL}"
echo "[info] RUNTIME_LOG   = ${RUNTIME_LOG}"
echo "[info] TEGRALOG      = ${TEGRALOG}"
echo "============================================================"

if [[ ! -x "${BIN}" ]]; then
  echo "[error] binary not found or not executable: ${BIN}"
  echo "[hint] run: scripts/build_cpp_runtime.sh"
  exit 1
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "[error] model not found: ${MODEL_PATH}"
  exit 1
fi

if ! command -v tegrastats >/dev/null 2>&1; then
  echo "[error] tegrastats not found"
  echo "[hint] this script must run on Jetson with JetPack installed"
  exit 1
fi

SAMPLER_ARGS=()
if [[ "${SAMPLER}" == "greedy" ]]; then
  SAMPLER_ARGS=(--greedy)
elif [[ "${SAMPLER}" == "sample" ]]; then
  SAMPLER_ARGS=(--sample)
else
  echo "[error] unsupported SAMPLER=${SAMPLER}"
  exit 1
fi

PROMPT_ARGS=()
if [[ -f "${PROMPT_FILE}" ]]; then
  PROMPT_ARGS=(--prompt-file "${PROMPT_FILE}")
else
  PROMPT_ARGS=(--prompt "${PROMPT_TEXT}")
fi

TEGRAPID=""

cleanup() {
  if [[ -n "${TEGRAPID}" ]]; then
    if kill -0 "${TEGRAPID}" >/dev/null 2>&1; then
      kill "${TEGRAPID}" >/dev/null 2>&1 || true
      wait "${TEGRAPID}" >/dev/null 2>&1 || true
    fi
  fi
}
trap cleanup EXIT

echo "[profile] starting tegrastats..."
stdbuf -oL tegrastats --interval "${INTERVAL_MS}" 2>&1 | while IFS= read -r line; do
  echo "$(date +%s%3N) ${line}"
done > "${TEGRALOG}" &
TEGRAPID=$!

# Give tegrastats a short time to start and emit initial samples.
sleep 1

START_EPOCH_MS="$(date +%s%3N)"
START_ISO="$(date --iso-8601=seconds)"

echo "[profile] running runtime..."
set +e
"${BIN}" \
  --model "${MODEL_PATH}" \
  "${PROMPT_ARGS[@]}" \
  --n-predict "${N_PREDICT}" \
  --ctx "${CTX}" \
  --ngl "${NGL}" \
  --threads "${THREADS}" \
  "${SAMPLER_ARGS[@]}" \
  --output "${RUNTIME_JSONL}" \
  > "${RUNTIME_LOG}" 2>&1
RET=$?
set -e

END_EPOCH_MS="$(date +%s%3N)"
END_ISO="$(date --iso-8601=seconds)"

cleanup
trap - EXIT

cat > "${METADATA}" <<META
CASE_NAME=${CASE_NAME}
MODEL_PATH=${MODEL_PATH}
MODEL_NAME=${MODEL_NAME}
PROMPT_FILE=${PROMPT_FILE}
N_PREDICT=${N_PREDICT}
CTX=${CTX}
NGL=${NGL}
THREADS=${THREADS}
SAMPLER=${SAMPLER}
INTERVAL_MS=${INTERVAL_MS}
START_EPOCH_MS=${START_EPOCH_MS}
END_EPOCH_MS=${END_EPOCH_MS}
START_ISO=${START_ISO}
END_ISO=${END_ISO}
RUNTIME_JSONL=${RUNTIME_JSONL}
RUNTIME_LOG=${RUNTIME_LOG}
TEGRALOG=${TEGRALOG}
META

if [[ ${RET} -ne 0 ]]; then
  echo "[error] runtime failed with code ${RET}"
  echo "[error] last 80 lines of runtime log:"
  tail -n 80 "${RUNTIME_LOG}" || true
  exit "${RET}"
fi

if [[ ! -s "${RUNTIME_JSONL}" ]]; then
  echo "[error] runtime JSONL missing or empty: ${RUNTIME_JSONL}"
  exit 1
fi

if [[ ! -s "${TEGRALOG}" ]]; then
  echo "[error] tegrastats log missing or empty: ${TEGRALOG}"
  exit 1
fi

echo
echo "============================================================"
echo "[done] profiling finished"
echo "[info] metadata      = ${METADATA}"
echo "[info] runtime jsonl = ${RUNTIME_JSONL}"
echo "[info] runtime log   = ${RUNTIME_LOG}"
echo "[info] tegrastats    = ${TEGRALOG}"
echo "============================================================"

echo
echo "[preview] runtime summary:"
head -n 1 "${RUNTIME_JSONL}" || true

echo
echo "[preview] tegrastats head:"
head -n 5 "${TEGRALOG}" || true

echo
echo "[preview] tegrastats tail:"
tail -n 5 "${TEGRALOG}" || true
