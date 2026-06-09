#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LLAMA_CLI="${LLAMA_CLI:-$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-cli}"
MODEL_PATH="${MODEL_PATH:-}"
PROMPT_FILE="${PROMPT_FILE:-$PROJECT_ROOT/prompts/short_zh.txt}"

N_GPU_LAYERS="${N_GPU_LAYERS:-99}"
CTX_SIZE="${CTX_SIZE:-512}"
N_PREDICT="${N_PREDICT:-64}"
TEMP="${TEMP:-0}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-180}"

LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"

MODEL_BASENAME="$(basename "${MODEL_PATH:-unknown}" .gguf)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_FILE:-$LOG_DIR/run_${MODEL_BASENAME}_ngl${N_GPU_LAYERS}_ctx${CTX_SIZE}_n${N_PREDICT}_${TIMESTAMP}.log}"

if [ -z "$MODEL_PATH" ]; then
  echo "[error] MODEL_PATH is required."
  exit 1
fi

if [ ! -x "$LLAMA_CLI" ]; then
  echo "[error] llama-cli not found: $LLAMA_CLI"
  exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
  echo "[error] model file not found: $MODEL_PATH"
  exit 1
fi

if [ ! -f "$PROMPT_FILE" ]; then
  echo "[error] prompt file not found: $PROMPT_FILE"
  exit 1
fi

PROMPT_CONTENT="$(cat "$PROMPT_FILE")"

{
  echo "============================================================"
  echo " llama-cli one-shot run"
  echo "============================================================"
  echo "[info] PROJECT_ROOT    = $PROJECT_ROOT"
  echo "[info] LLAMA_CLI       = $LLAMA_CLI"
  echo "[info] MODEL_PATH      = $MODEL_PATH"
  echo "[info] PROMPT_FILE     = $PROMPT_FILE"
  echo "[info] N_GPU_LAYERS    = $N_GPU_LAYERS"
  echo "[info] CTX_SIZE        = $CTX_SIZE"
  echo "[info] N_PREDICT       = $N_PREDICT"
  echo "[info] TEMP            = $TEMP"
  echo "[info] TIMEOUT_SECONDS = $TIMEOUT_SECONDS"
  echo "[info] LOG_FILE        = $LOG_FILE"
  echo

  echo "==================== prompt ===================="
  echo "$PROMPT_CONTENT"
  echo

  echo "==================== llama-cli output ===================="

  # llama-cli may enter conversation mode after one response.
  # We pipe "/exit" into stdin so that it exits after the first generated response.
  printf "/exit\n" | timeout "${TIMEOUT_SECONDS}s" stdbuf -oL -eL "$LLAMA_CLI" \
    -m "$MODEL_PATH" \
    -p "$PROMPT_CONTENT" \
    -n "$N_PREDICT" \
    -c "$CTX_SIZE" \
    -ngl "$N_GPU_LAYERS" \
    --temp "$TEMP"

  echo
  echo "==================== finished ===================="
} 2>&1 | tee "$LOG_FILE"
