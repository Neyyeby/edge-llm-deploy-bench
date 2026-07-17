# Reproduction Guide

## Prerequisites

- Jetson Orin with a working CUDA-enabled llama.cpp build
- The documented Qwen2.5 0.5B Q4_K_M GGUF model
- `tegrastats`, CMake, a C++ toolchain, Python 3, and tmux
- Sufficient writable space for isolated build and output directories

Models and generated evidence must remain outside Git commits.

## Build

```bash
cmake -S cpp -B build_runtime_cuda_verify -DCMAKE_BUILD_TYPE=Release
cmake --build build_runtime_cuda_verify \
  --target block_prefix_components_test prefix_cache_manager_bench -j2
./build_runtime_cuda_verify/block_prefix_components_test
```

The expected component-test count for the frozen Stage 5.7 baseline is 226.
Do not rebuild the benchmark while a compatibility process is running.

## B=64 full compatibility command shape

Run each repeat in a new process with an independent CSV, runtime log, and
tegrastats log:

```bash
./build_runtime_cuda_verify/prefix_cache_manager_bench \
  --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --ctx 4096 --batch 1024 --ubatch 512 --ngl 99 --threads 4 \
  --max-cache-entries 2 --max-cache-tokens 2048 \
  --worker-safety-tokens 128 --n-predict 4 \
  --workload-mode semantic --prefix-cache-mode block \
  --block-size 64 --block-validation compatibility \
  --semantic-prefix-manifest \
    prompts/semantic_cache/compatibility_eval/prefix_manifest_compatibility.tsv \
  --semantic-query-manifest \
    prompts/semantic_cache/compatibility_eval/query_manifest_compatibility.tsv \
  --semantic-request-trace \
    prompts/semantic_cache/compatibility_eval/request_trace_compatibility.tsv \
  --csv-out outputs/stage_5_8_b64_full_compatibility/repeat_N.csv \
  --case-name b64_full_compat --repeat-id N
```

Use tmux as the task owner, not a bare shell background process. Record the
session name, start time, pane/runner PID, branch, commit, and output directory.
Terminate and `wait` the dedicated tegrastats PID after every repeat.

## Per-repeat audit

Verify 28 ordered request rows, CUDA/Orin/25-layer evidence, no CPU fallback,
structural and compatibility pass, finite values, block alignment, cache-token
budget, legal sequence IDs, worker cleanup, and nonzero GR3D activity.

Across three repeats compare request order, Full/Partial/Miss classifications,
sequence IDs, eviction identity/order, generated tokens, logit metrics,
mismatch IDs, and structural results. Only audited aggregates belong in
[Results](results.md); raw outputs and logs remain untracked.

## Performance reproduction

Use `scripts/run_stage_5_7_block_gpu_performance_sweep.sh` only for the
documented isolated performance workflow. Project finalization must not rerun a
performance sweep merely to improve observed numbers.
