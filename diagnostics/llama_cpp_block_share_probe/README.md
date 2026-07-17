# Block Sequence Sharing Invariance Probe

Standalone Stage 5.7-B0 diagnostic for canonical B=16 sequence-backed KV sharing.
It creates a fresh context for every R0-R8 path and does not use PrefixCacheManager,
WorkloadRunner, the benchmark CSV path, or modified prompts.

Run default offload configuration with `./run.sh`; use `NGL=0 ./run.sh` for the
CPU-only control. Build and output directories are ignored. Differences are
diagnostic output; actual runtime errors remain non-zero.

B1 adds R9-R14 ownership experiments, a direct R14 rag reference, and S0 host
sequence-state export/import across clean contexts. S1 is reported unsupported
because the public sequence-state API has no position-range parameter.

## Native Jetson CUDA validation

Run outside the restricted Codex environment where `/dev/nvmap` and the GPU are
available:

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench
LOG_FILE=/tmp/stage57_b1_cuda.log NGL=99 \
  diagnostics/llama_cpp_block_share_probe/run.sh
grep -E 'ggml_cuda_init|assigned to device CUDA|\[B1 SUMMARY\]|S1_' \
  /tmp/stage57_b1_cuda.log
```

CUDA validation is complete only if initialization succeeds and model layers are
actually assigned to CUDA; `--ngl 99` alone is not proof of GPU execution.
