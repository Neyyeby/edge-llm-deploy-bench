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
- A single quantized model cannot establish a multi-model recommendation.
- The current semantic trace does not replace long-prefix or stress testing.
- B=128 may have no Partial samples in a given trace.

These gaps remain explicitly tracked as `TODO_MULTIMODEL_RESULTS`,
`TODO_LONG_PREFIX_RESULTS`, and `TODO_STRESS_RESULTS`. They do not authorize
changing the sampler, prompts, Legacy path, diagnostics, or third-party runtime
during documentation finalization.
