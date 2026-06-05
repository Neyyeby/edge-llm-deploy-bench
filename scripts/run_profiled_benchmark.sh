#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_BENCH="${LLAMA_BENCH:-$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-bench}"

MODEL_PATH="${MODEL_PATH:-}"
CASE_NAME="${CASE_NAME:-profile_case}"
N_GPU_LAYERS="${N_GPU_LAYERS:-99}"

PROMPT_TOKENS="${PROMPT_TOKENS:-512}"
GEN_TOKENS="${GEN_TOKENS:-128}"
REPEATS="${REPEATS:-3}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-900}"
TEGRA_INTERVAL_MS="${TEGRA_INTERVAL_MS:-1000}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

BENCH_DIR="$PROJECT_ROOT/outputs/benchmark"
PROFILE_DIR="$PROJECT_ROOT/outputs/profiling"
LOG_DIR="$PROJECT_ROOT/outputs/logs"

mkdir -p "$BENCH_DIR" "$PROFILE_DIR" "$LOG_DIR"

BENCH_OUT="$BENCH_DIR/profiled_${CASE_NAME}_ngl${N_GPU_LAYERS}_pp${PROMPT_TOKENS}_tg${GEN_TOKENS}_${TIMESTAMP}.txt"
BENCH_ERR="$LOG_DIR/profiled_${CASE_NAME}_ngl${N_GPU_LAYERS}_pp${PROMPT_TOKENS}_tg${GEN_TOKENS}_${TIMESTAMP}.err.log"
TEGRA_LOG="$PROFILE_DIR/tegrastats_${CASE_NAME}_ngl${N_GPU_LAYERS}_pp${PROMPT_TOKENS}_tg${GEN_TOKENS}_${TIMESTAMP}.log"
SUMMARY_FILE="$PROFILE_DIR/profiled_summary_${CASE_NAME}_${TIMESTAMP}.txt"

if [ -z "$MODEL_PATH" ]; then
  echo "[error] MODEL_PATH is required."
  echo "Example:"
  echo "MODEL_PATH=/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf CASE_NAME=qwen05b_q4_gpu ./scripts/run_profiled_benchmark.sh"
  exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
  echo "[error] model file not found: $MODEL_PATH"
  exit 1
fi

if [ ! -x "$LLAMA_BENCH" ]; then
  echo "[error] llama-bench not found: $LLAMA_BENCH"
  exit 1
fi

cleanup() {
  if [ "${TEGRA_PID:-}" != "" ]; then
    kill "$TEGRA_PID" >/dev/null 2>&1 || true
    wait "$TEGRA_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

{
  echo "============================================================"
  echo " EdgeLLM-DeployBench Profiled Benchmark"
  echo "============================================================"
  echo "[info] PROJECT_ROOT       = $PROJECT_ROOT"
  echo "[info] LLAMA_BENCH        = $LLAMA_BENCH"
  echo "[info] CASE_NAME          = $CASE_NAME"
  echo "[info] MODEL_PATH         = $MODEL_PATH"
  echo "[info] N_GPU_LAYERS       = $N_GPU_LAYERS"
  echo "[info] PROMPT_TOKENS      = $PROMPT_TOKENS"
  echo "[info] GEN_TOKENS         = $GEN_TOKENS"
  echo "[info] REPEATS            = $REPEATS"
  echo "[info] TIMEOUT_SECONDS    = $TIMEOUT_SECONDS"
  echo "[info] TEGRA_INTERVAL_MS  = $TEGRA_INTERVAL_MS"
  echo "[info] BENCH_OUT          = $BENCH_OUT"
  echo "[info] BENCH_ERR          = $BENCH_ERR"
  echo "[info] TEGRA_LOG          = $TEGRA_LOG"
  echo

  echo "==================== system snapshot ===================="
  date
  uname -a
  free -h
  df -h /home/seeed || true
  if command -v nvpmodel >/dev/null 2>&1; then
    nvpmodel -q || true
  fi
  echo

  echo "==================== start tegrastats ===================="
} | tee "$SUMMARY_FILE"

if command -v tegrastats >/dev/null 2>&1; then
  tegrastats --interval "$TEGRA_INTERVAL_MS" > "$TEGRA_LOG" 2>&1 &
  TEGRA_PID=$!
  sleep 2
else
  echo "[warn] tegrastats not found" | tee -a "$SUMMARY_FILE"
  TEGRA_PID=""
fi

{
  echo "==================== run llama-bench ===================="
  echo "[cmd] timeout ${TIMEOUT_SECONDS}s $LLAMA_BENCH -m $MODEL_PATH -p $PROMPT_TOKENS -n $GEN_TOKENS -ngl $N_GPU_LAYERS -r $REPEATS"
} | tee -a "$SUMMARY_FILE"

set +e
timeout "${TIMEOUT_SECONDS}s" "$LLAMA_BENCH" \
  -m "$MODEL_PATH" \
  -p "$PROMPT_TOKENS" \
  -n "$GEN_TOKENS" \
  -ngl "$N_GPU_LAYERS" \
  -r "$REPEATS" \
  > "$BENCH_OUT" \
  2> "$BENCH_ERR"
EXIT_CODE=$?
set -e

cleanup
trap - EXIT

{
  echo
  echo "==================== benchmark exit ===================="
  echo "[info] exit_code = $EXIT_CODE"
  echo

  echo "==================== benchmark output ===================="
  cat "$BENCH_OUT" || true
  echo

  echo "==================== benchmark stderr tail ===================="
  tail -80 "$BENCH_ERR" || true
  echo

  echo "==================== tegrastats tail ===================="
  tail -40 "$TEGRA_LOG" || true
  echo

  echo "==================== output files ===================="
  echo "[info] BENCH_OUT = $BENCH_OUT"
  echo "[info] BENCH_ERR = $BENCH_ERR"
  echo "[info] TEGRA_LOG = $TEGRA_LOG"
  echo "[info] SUMMARY   = $SUMMARY_FILE"
  echo "============================================================"
} | tee -a "$SUMMARY_FILE"

exit "$EXIT_CODE"
