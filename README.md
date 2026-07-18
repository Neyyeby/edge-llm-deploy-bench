# Edge LLM Deploy Bench

Edge LLM Deploy Bench is a Jetson-oriented evaluation project for measuring
resident prefix reuse in `llama.cpp`. Its current production direction is a
block-aligned resident prefix cache: complete logical token blocks are indexed,
verified, copied into a worker sequence, and extended with only the unmatched
suffix.

The project separates structural correctness, functional compatibility, and
numerical compatibility. A structurally valid cache run is not automatically
claimed to be bitwise or token-for-token identical across CUDA layouts.

## Documentation

- [Architecture](docs/architecture.md)
- [Implementation](docs/implementation.md)
- [Benchmark methodology](docs/benchmark_methodology.md)
- [Results](docs/results.md)
- [Known limitations](docs/known_limitations.md)
- [Reproduction](docs/reproduction.md)
- [Detailed Stage 5.7 design](docs/block_aligned_prefix_cache_design.md)

## Current scope

The frozen Stage 5.7 baseline contains the resident Block Cache implementation,
Monolithic/Canonical/Cached performance paths, CUDA validation, deterministic
component tests, and benchmark auditing tools. Stage 5B has now evaluated that
unchanged B=64 implementation on three local Qwen2.5 Q4_K_M sizes and
tokenizer-calibrated 512/1024/2048-token prefixes.

Final project-level conclusions remain intentionally open:

- `TODO_B64_FULL_COMPATIBILITY`
- `TODO_STRESS_RESULTS`
- `TODO_FINAL_RECOMMENDATION`

Stage 5B completed all 81 formal CUDA Cases: 0.5B, 1.5B, and 3B Q4_K_M × three
prefix targets × three isolated paths × three repeats. All selected models
loaded with full CUDA offload and reached a stable 2048-token prefix. The matrix
uses deterministic technical documents, observed reuse buckets, isolated
performance processes, and a per-model compatibility smoke. See
[Results](docs/results.md) for the bounded measurements; no stress or universal
deployment recommendation is implied.

## Repository boundaries

Models, generated outputs, build directories, tegrastats logs, and internal
stage-review notes are local evidence and are not committed. Legacy CUDA
mismatch investigation, sampler expansion, diagnostics probes, and third-party
runtime changes are outside the current finalization scope.
