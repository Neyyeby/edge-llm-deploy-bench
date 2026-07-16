#!/usr/bin/env bash

set -euo pipefail

PROBE_ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)"

PROJECT_ROOT="$(
    cd "${PROBE_ROOT}/../.."
    pwd
)"

BUILD_DIR="${BUILD_DIR:-${PROBE_ROOT}/build}"
BIN="${BIN:-${BUILD_DIR}/bin/llama_cpp_seq_share_probe}"

MODEL_PATH="${MODEL_PATH:-/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf}"

SOURCE_FILE="${SOURCE_FILE:-${PROJECT_ROOT}/prompts/semantic_cache/prefixes/system_general.txt}"
TARGET_FILE="${TARGET_FILE:-${PROJECT_ROOT}/prompts/semantic_cache/prefixes/tool_device_ops.txt}"
QUERY_FILE="${QUERY_FILE:-${PROJECT_ROOT}/prompts/semantic_cache/queries/query_tool_plan.txt}"

SPLIT_POS="${SPLIT_POS:-81}"

N_CTX="${N_CTX:-8192}"
N_BATCH="${N_BATCH:-1024}"
N_UBATCH="${N_UBATCH:-512}"
N_GPU_LAYERS="${N_GPU_LAYERS:-99}"
N_THREADS="${N_THREADS:-4}"
N_PREDICT="${N_PREDICT:-8}"

LOG_FILE="${LOG_FILE:-${PROBE_ROOT}/outputs/seq_share_probe.log}"

mkdir -p "${BUILD_DIR}"
mkdir -p "$(dirname "${LOG_FILE}")"

echo "============================================================"
echo " Standalone llama.cpp Sequence Sharing Probe"
echo "============================================================"
echo "PROBE_ROOT    = ${PROBE_ROOT}"
echo "PROJECT_ROOT  = ${PROJECT_ROOT}"
echo "BUILD_DIR     = ${BUILD_DIR}"
echo "BIN           = ${BIN}"
echo "LOG_FILE      = ${LOG_FILE}"
echo "============================================================"

echo
echo "[1/3] Configure standalone probe"

cmake \
    -S "${PROBE_ROOT}" \
    -B "${BUILD_DIR}"

echo
echo "[2/3] Build standalone probe"

cmake --build "${BUILD_DIR}" \
    --target llama_cpp_seq_share_probe \
    -j"$(nproc)"

if [[ ! -f "${BIN}" ]]; then
    echo "[error] binary does not exist: ${BIN}" >&2
    exit 1
fi

if [[ ! -x "${BIN}" ]]; then
    echo "[error] binary is not executable: ${BIN}" >&2
    exit 1
fi

if [[ -d "${BIN}" ]]; then
    echo "[error] binary path is unexpectedly a directory: ${BIN}" >&2
    exit 1
fi

echo
echo "[binary]"
ls -lh "${BIN}"
file "${BIN}"

echo
echo "[3/3] Run correctness probe"

cd "${PROJECT_ROOT}"

set +e

"${BIN}" \
    --model "${MODEL_PATH}" \
    --source-file "${SOURCE_FILE}" \
    --target-file "${TARGET_FILE}" \
    --query-file "${QUERY_FILE}" \
    --split-pos "${SPLIT_POS}" \
    --ctx "${N_CTX}" \
    --batch "${N_BATCH}" \
    --ubatch "${N_UBATCH}" \
    --ngl "${N_GPU_LAYERS}" \
    --threads "${N_THREADS}" \
    --n-predict "${N_PREDICT}" \
    2>&1 | tee "${LOG_FILE}"

RAW_STATUS=${PIPESTATUS[0]}

set -e

echo
echo "[raw probe exit status] ${RAW_STATUS}" \
    | tee -a "${LOG_FILE}"

case "${RAW_STATUS}" in
    0)
        echo "[probe result] all isolated paths matched." \
            | tee -a "${LOG_FILE}"
        exit 0
        ;;

    2)
        # 退出码 2 是诊断程序主动报告路径不一致。
        # 包装脚本将它转换为成功退出，避免 VS Code 关闭终端。
        echo "[probe result] correctness difference detected." \
            | tee -a "${LOG_FILE}"

        echo "[wrapper status] normalized diagnostic exit code 2 to 0." \
            | tee -a "${LOG_FILE}"

        exit 0
        ;;

    *)
        echo "[probe error] actual runtime failure, status=${RAW_STATUS}" \
            | tee -a "${LOG_FILE}"

        exit "${RAW_STATUS}"
        ;;
esac
