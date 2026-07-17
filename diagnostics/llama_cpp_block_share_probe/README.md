# Block Sequence Sharing Invariance Probe

Standalone Stage 5.7-B0 diagnostic for canonical B=16 sequence-backed KV sharing.
It creates a fresh context for every R0-R8 path and does not use PrefixCacheManager,
WorkloadRunner, the benchmark CSV path, or modified prompts.

Run default offload configuration with `./run.sh`; use `NGL=0 ./run.sh` for the
CPU-only control. Build and output directories are ignored. Differences are
diagnostic output; actual runtime errors remain non-zero.
