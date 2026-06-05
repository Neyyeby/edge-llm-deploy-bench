#!/usr/bin/env bash
set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:-/home/seeed/models/llm}"

echo "============================================================"
echo " Download GGUF models for EdgeLLM-DeployBench"
echo "============================================================"
echo "[info] MODEL_ROOT = ${MODEL_ROOT}"
echo

mkdir -p "${MODEL_ROOT}"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v hf >/dev/null 2>&1; then
  echo "[info] hf not found. Installing huggingface_hub..."
  python3 -m pip install --user -U huggingface_hub
  export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v hf >/dev/null 2>&1; then
  echo "[error] hf command still not found after installing huggingface_hub."
  echo "[hint] Try: export PATH=\"\$HOME/.local/bin:\$PATH\""
  exit 1
fi

echo
echo "==================== hf version ===================="
hf --help | head -20 || true

echo
echo "==================== disk before download ===================="
df -h /home/seeed || true
du -sh "${MODEL_ROOT}" || true
du -sh "$HOME/.cache/huggingface" 2>/dev/null || true

echo
echo "==================== show available Qwen0.5B GGUF files ===================="
hf repo files Qwen/Qwen2.5-0.5B-Instruct-GGUF | grep -E "q4_k_m|q8_0|gguf" | head -30 || true

echo
echo "==================== show available Qwen1.5B GGUF files ===================="
hf repo files Qwen/Qwen2.5-1.5B-Instruct-GGUF | grep -E "q4_k_m|q8_0|gguf" | head -30 || true

download_one() {
  local repo="$1"
  local file="$2"

  echo
  echo "==================== download ${repo}/${file} ===================="
  hf download "${repo}" "${file}" --local-dir "${MODEL_ROOT}"

  if [ ! -f "${MODEL_ROOT}/${file}" ]; then
    echo "[error] expected file not found after download: ${MODEL_ROOT}/${file}"
    exit 1
  fi

  echo "[ok] downloaded: ${MODEL_ROOT}/${file}"
  ls -lh "${MODEL_ROOT}/${file}"
}

download_one "Qwen/Qwen2.5-0.5B-Instruct-GGUF" "qwen2.5-0.5b-instruct-q4_k_m.gguf"
download_one "Qwen/Qwen2.5-0.5B-Instruct-GGUF" "qwen2.5-0.5b-instruct-q8_0.gguf"
download_one "Qwen/Qwen2.5-1.5B-Instruct-GGUF" "qwen2.5-1.5b-instruct-q4_k_m.gguf"
download_one "Qwen/Qwen2.5-1.5B-Instruct-GGUF" "qwen2.5-1.5b-instruct-q8_0.gguf"

echo
echo "==================== final model files ===================="
ls -lh "${MODEL_ROOT}"/*.gguf

echo
echo "==================== disk after download ===================="
du -sh "${MODEL_ROOT}" || true
du -sh "$HOME/.cache/huggingface" 2>/dev/null || true
df -h /home/seeed || true

echo
echo "============================================================"
echo " Model download finished."
echo "============================================================"
