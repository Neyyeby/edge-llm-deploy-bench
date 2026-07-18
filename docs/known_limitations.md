# Known Limitations

## Resident layout dependence

Logical token/position equality does not guarantee identical CUDA KV placement
or reduction order. Resident Direct, Cached, and Clean Canonical paths can
therefore differ numerically or generate different tokens while satisfying all
structural invariants.

## Compatibility is measured, not assumed

Compatibility policy accepts structurally correct and same-layout-repeatable
runs while publishing first-token, exact-sequence, common-prefix, and logit
differences. Applications requiring strict cross-layout identity need a
different ownership model or an independently evaluated state representation.

## Legacy path

The known Legacy CUDA Direct/Cached mismatch remains frozen and disclosed. It
is not attributed to the Block Cache, and project finalization does not modify,
rerun, or repair Legacy behavior.

## Benchmark scope

- tegrastats energy is a sampled estimate, not a hardware power-meter result.
- Unlocked clocks and thermal/device state limit absolute comparisons.
- Batch and micro-batch shapes affect canonicalization and CUDA execution.
- The evaluated matrix covers one model family and one Q4_K_M quantization on
  one Jetson device; it is multi-size evidence, not a universal recommendation.
- The deterministic long-prefix trace does not replace stress or lifecycle
  testing.
- B=128 may have no Partial samples in a given trace.

The remaining stress gap is explicitly tracked as `TODO_STRESS_RESULTS`. It
does not authorize changing the sampler, prompts, Legacy path, diagnostics, or
third-party runtime during documentation finalization.

## Model availability and capacity

The matrix is bounded by GGUF files already present on the device. A missing
scale remains missing evidence; another family or quantization is not presented
as a substitute. Full CUDA and mixed-offload cases are distinct classes.

Long-prefix feasibility is constrained by unified KV capacity, model buffers,
entry count, token budget, batch shape, and device memory. The tested 2048-token
matrix required effective ctx 7168 and a batch that accepts the calibrated
2049-token maximum; ctx 4096 exposed only 1889 effective cache tokens and could
not admit the target. This was a configuration boundary, not OOM. An actual OOM
would remain a reported capacity boundary, not permission to alter cache
semantics or system swap.
