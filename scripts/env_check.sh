#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo " EdgeLLM-DeployBench Jetson Environment Check"
echo "============================================================"
echo

section() {
  echo
  echo "==================== $1 ===================="
}

run_or_warn() {
  local cmd="$1"
  echo "[cmd] $cmd"
  bash -lc "$cmd" || echo "[warn] command failed or not available: $cmd"
  echo
}

section "Basic System Info"
run_or_warn "date"
run_or_warn "hostname"
run_or_warn "uname -a"
run_or_warn "uname -m"
run_or_warn "lsb_release -a"
run_or_warn "cat /etc/os-release"

section "Jetson / L4T Info"
run_or_warn "cat /etc/nv_tegra_release"
run_or_warn "dpkg-query --show nvidia-l4t-core"
run_or_warn "dpkg -l | grep -E 'nvidia-l4t|jetpack|cuda|cudnn|tensorrt' | head -80"

section "CPU / Memory / Disk"
run_or_warn "nproc"
run_or_warn "lscpu | head -40"
run_or_warn "free -h"
run_or_warn "df -h /"
run_or_warn "df -h \$HOME"

section "CUDA / Compiler Toolchain"
run_or_warn "which nvcc"
run_or_warn "nvcc --version"
run_or_warn "which gcc"
run_or_warn "gcc --version | head -5"
run_or_warn "which g++"
run_or_warn "g++ --version | head -5"
run_or_warn "which cmake"
run_or_warn "cmake --version"
run_or_warn "which make"
run_or_warn "make --version | head -5"
run_or_warn "which ninja"
run_or_warn "ninja --version"
run_or_warn "which git"
run_or_warn "git --version"
run_or_warn "which python3"
run_or_warn "python3 --version"
run_or_warn "which pip3"
run_or_warn "pip3 --version"

section "CUDA Runtime Paths"
run_or_warn "ls -l /usr/local | grep cuda"
run_or_warn "ls -l /usr/local/cuda || true"
run_or_warn "echo CUDA_HOME=\${CUDA_HOME:-not_set}"
run_or_warn "echo PATH=\$PATH"
run_or_warn "echo LD_LIBRARY_PATH=\${LD_LIBRARY_PATH:-not_set}"

section "Jetson Power / Monitoring Tools"
run_or_warn "which tegrastats"
run_or_warn "tegrastats --help | head -20"
run_or_warn "which jtop"
run_or_warn "which nvpmodel"
run_or_warn "sudo nvpmodel -q"
run_or_warn "which jetson_clocks"
run_or_warn "sudo jetson_clocks --show"

section "Short tegrastats Sample"
if command -v tegrastats >/dev/null 2>&1; then
  timeout 5s tegrastats --interval 1000 || true
else
  echo "[warn] tegrastats not found"
fi

echo
echo "============================================================"
echo " Environment check finished."
echo "============================================================"
