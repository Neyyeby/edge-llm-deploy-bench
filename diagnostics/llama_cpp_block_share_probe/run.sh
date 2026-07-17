#!/usr/bin/env bash
set -euo pipefail
PROBE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${PROBE_ROOT}/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${PROBE_ROOT}/build}"
MODEL_PATH="${MODEL_PATH:-/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
NGL="${NGL:-99}"
LOG_FILE="${LOG_FILE:-${PROBE_ROOT}/outputs/block_share_ngl${NGL}.log}"
mkdir -p "${BUILD_DIR}" "$(dirname "${LOG_FILE}")"
cmake -S "${PROBE_ROOT}" -B "${BUILD_DIR}"
cmake --build "${BUILD_DIR}" --target llama_cpp_block_share_probe -j2
cd "${PROJECT_ROOT}"
set +e
"${BUILD_DIR}/bin/llama_cpp_block_share_probe" --model "${MODEL_PATH}" --ngl "${NGL}" "$@" 2>&1 | tee "${LOG_FILE}"
status=${PIPESTATUS[0]}
set -e
if [[ ${status} -eq 2 ]]; then exit 0; fi
exit "${status}"
