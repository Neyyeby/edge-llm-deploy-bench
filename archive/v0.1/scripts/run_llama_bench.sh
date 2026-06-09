#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_BENCH="${LLAMA_BENCH:-$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-bench}"

OUT_DIR="$PROJECT_ROOT/outputs/benchmark"
LOG_DIR="$PROJECT_ROOT/outputs/logs"

mkdir -p "$OUT_DIR" "$LOG_DIR"

REPEATS="${REPEATS:-3}"
PROMPT_TOKENS="${PROMPT_TOKENS:-512}"
GEN_TOKENS="${GEN_TOKENS:-128}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-900}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SUMMARY_FILE="$OUT_DIR/bench_summary_${TIMESTAMP}.txt"

if [ ! -x "$LLAMA_BENCH" ]; then
  echo "[error] llama-bench not found or not executable: $LLAMA_BENCH"
  exit 1
fi

echo "============================================================" | tee "$SUMMARY_FILE"
echo " EdgeLLM-DeployBench llama-bench run" | tee -a "$SUMMARY_FILE"
echo "============================================================" | tee -a "$SUMMARY_FILE"
echo "[info] PROJECT_ROOT     = $PROJECT_ROOT" | tee -a "$SUMMARY_FILE"
echo "[info] LLAMA_BENCH      = $LLAMA_BENCH" | tee -a "$SUMMARY_FILE"
echo "[info] REPEATS          = $REPEATS" | tee -a "$SUMMARY_FILE"
echo "[info] PROMPT_TOKENS    = $PROMPT_TOKENS" | tee -a "$SUMMARY_FILE"
echo "[info] GEN_TOKENS       = $GEN_TOKENS" | tee -a "$SUMMARY_FILE"
echo "[info] TIMEOUT_SECONDS  = $TIMEOUT_SECONDS" | tee -a "$SUMMARY_FILE"
echo | tee -a "$SUMMARY_FILE"

declare -a CASES=(
  "qwen05b_q4_gpu|/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf|99"
  "qwen05b_q4_cpu|/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf|0"
  "qwen05b_q8_gpu|/home/seeed/models/llm/qwen2.5-0.5b-instruct-q8_0.gguf|99"
  "qwen15b_q4_gpu|/home/seeed/models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf|99"
)

for item in "${CASES[@]}"; do
  IFS='|' read -r CASE_NAME MODEL_PATH N_GPU_LAYERS <<< "$item"

  echo | tee -a "$SUMMARY_FILE"
  echo "============================================================" | tee -a "$SUMMARY_FILE"
  echo " Case: $CASE_NAME" | tee -a "$SUMMARY_FILE"
  echo "============================================================" | tee -a "$SUMMARY_FILE"
  echo "[info] MODEL_PATH    = $MODEL_PATH" | tee -a "$SUMMARY_FILE"
  echo "[info] N_GPU_LAYERS  = $N_GPU_LAYERS" | tee -a "$SUMMARY_FILE"

  if [ ! -f "$MODEL_PATH" ]; then
    echo "[error] model file not found: $MODEL_PATH" | tee -a "$SUMMARY_FILE"
    exit 1
  fi

  OUT_FILE="$OUT_DIR/llama_bench_${CASE_NAME}_ngl${N_GPU_LAYERS}_pp${PROMPT_TOKENS}_tg${GEN_TOKENS}_${TIMESTAMP}.txt"
  ERR_FILE="$LOG_DIR/llama_bench_${CASE_NAME}_ngl${N_GPU_LAYERS}_pp${PROMPT_TOKENS}_tg${GEN_TOKENS}_${TIMESTAMP}.err.log"

  echo "[info] OUT_FILE = $OUT_FILE" | tee -a "$SUMMARY_FILE"
  echo "[info] ERR_FILE = $ERR_FILE" | tee -a "$SUMMARY_FILE"
  echo "[info] running..." | tee -a "$SUMMARY_FILE"

  set +e
  timeout "${TIMEOUT_SECONDS}s" "$LLAMA_BENCH" \
    -m "$MODEL_PATH" \
    -p "$PROMPT_TOKENS" \
    -n "$GEN_TOKENS" \
    -ngl "$N_GPU_LAYERS" \
    -r "$REPEATS" \
    > "$OUT_FILE" \
    2> "$ERR_FILE"

  EXIT_CODE=$?
  set -e

  echo "[info] exit_code = $EXIT_CODE" | tee -a "$SUMMARY_FILE"

  if [ "$EXIT_CODE" -eq 124 ]; then
    echo "[error] benchmark timed out: $CASE_NAME" | tee -a "$SUMMARY_FILE"
    tail -80 "$ERR_FILE" | tee -a "$SUMMARY_FILE" || true
    exit 124
  fi

  if [ "$EXIT_CODE" -ne 0 ]; then
    echo "[error] benchmark failed: $CASE_NAME" | tee -a "$SUMMARY_FILE"
    echo "---------- stderr tail ----------" | tee -a "$SUMMARY_FILE"
    tail -120 "$ERR_FILE" | tee -a "$SUMMARY_FILE" || true
    echo "---------- stdout tail ----------" | tee -a "$SUMMARY_FILE"
    tail -120 "$OUT_FILE" | tee -a "$SUMMARY_FILE" || true
    exit "$EXIT_CODE"
  fi

  echo "[ok] benchmark finished: $CASE_NAME" | tee -a "$SUMMARY_FILE"
  echo "---------- stdout ----------" | tee -a "$SUMMARY_FILE"
  cat "$OUT_FILE" | tee -a "$SUMMARY_FILE"
done

echo | tee -a "$SUMMARY_FILE"
echo "============================================================" | tee -a "$SUMMARY_FILE"
echo " All benchmark cases finished." | tee -a "$SUMMARY_FILE"
echo " Summary file: $SUMMARY_FILE" | tee -a "$SUMMARY_FILE"
echo "============================================================" | tee -a "$SUMMARY_FILE"
