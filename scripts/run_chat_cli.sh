#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LLAMA_CLI="${LLAMA_CLI:-$PROJECT_ROOT/third_party/llama.cpp/build/bin/llama-cli}"
MODEL_PATH="${MODEL_PATH:-}"
PROMPT_FILE="${PROMPT_FILE:-$PROJECT_ROOT/prompts/short_zh.txt}"
N_GPU_LAYERS="${N_GPU_LAYERS:-99}"
CTX_SIZE="${CTX_SIZE:-2048}"
N_PREDICT="${N_PREDICT:-256}"
TEMP="${TEMP:-0.7}"

if [ -z "$MODEL_PATH" ]; then
  echo "[error] MODEL_PATH is required."
  echo "Example:"
  echo "MODEL_PATH=/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf N_GPU_LAYERS=99 ./scripts/run_chat_cli.sh"
  exit 1
fi

if [ ! -x "$LLAMA_CLI" ]; then
  echo "[error] llama-cli not found or not executable: $LLAMA_CLI"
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

mkdir -p "$PROJECT_ROOT/outputs/logs"

PROMPT_CONTENT="$(cat "$PROMPT_FILE")"

# Qwen Instruct chat template.
# 这里不是为了追求聊天 UI，而是为了让 instruct 模型更稳定地按用户指令回答。
PROMPT="<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
<|im_end|>
<|im_start|>user
${PROMPT_CONTENT}
<|im_end|>
<|im_start|>assistant
"

echo "============================================================"
echo " llama-cli run"
echo "============================================================"
echo "[info] LLAMA_CLI     = $LLAMA_CLI"
echo "[info] MODEL_PATH    = $MODEL_PATH"
echo "[info] PROMPT_FILE   = $PROMPT_FILE"
echo "[info] N_GPU_LAYERS  = $N_GPU_LAYERS"
echo "[info] CTX_SIZE      = $CTX_SIZE"
echo "[info] N_PREDICT     = $N_PREDICT"
echo "[info] TEMP          = $TEMP"
echo

"$LLAMA_CLI" \
  -m "$MODEL_PATH" \
  -p "$PROMPT" \
  -n "$N_PREDICT" \
  -c "$CTX_SIZE" \
  -ngl "$N_GPU_LAYERS" \
  --temp "$TEMP"

echo
echo "============================================================"
echo " llama-cli run finished."
echo "============================================================"
