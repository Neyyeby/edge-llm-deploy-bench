#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DESTINATION="${1:-${ROOT}/third_party/llama.cpp}"
REVISION="$(head -n 1 "${ROOT}/LLAMA_CPP_REVISION")"
REPOSITORY="https://github.com/ggerganov/llama.cpp.git"

if [[ -d "${DESTINATION}/.git" ]]; then
  actual="$(git -C "${DESTINATION}" rev-parse HEAD)"
  [[ "${actual}" == "${REVISION}" ]] || {
    echo "llama.cpp revision mismatch: expected ${REVISION}, found ${actual}" >&2
    exit 2
  }
elif [[ -e "${DESTINATION}" ]]; then
  echo "destination exists but is not a llama.cpp Git checkout: ${DESTINATION}" >&2
  exit 2
else
  git clone "${REPOSITORY}" "${DESTINATION}"
  git -C "${DESTINATION}" checkout --detach "${REVISION}"
fi

cmake -S "${DESTINATION}" -B "${DESTINATION}/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "${DESTINATION}/build" -j"$(nproc)"
git -C "${DESTINATION}" rev-parse HEAD
