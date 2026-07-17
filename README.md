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
component tests, and benchmark auditing tools. Project finalization validates
B=64 on the full 28-request compatibility trace before considering broader
model, long-prefix, or stress matrices.

Final project-level conclusions remain intentionally open:

- `TODO_B64_FULL_COMPATIBILITY`
- `TODO_MULTIMODEL_RESULTS`
- `TODO_LONG_PREFIX_RESULTS`
- `TODO_STRESS_RESULTS`
- `TODO_FINAL_RECOMMENDATION`

## Repository boundaries

Models, generated outputs, build directories, tegrastats logs, and internal
stage-review notes are local evidence and are not committed. Legacy CUDA
mismatch investigation, sampler expansion, diagnostics probes, and third-party
runtime changes are outside the current finalization scope.
