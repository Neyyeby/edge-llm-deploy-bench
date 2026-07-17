# Results

This document is the stable location for final project-level evidence. Stage
review notes and raw outputs remain local and are not committed.

## Stage 5.7 baseline

The frozen baseline establishes genuine Jetson CUDA execution, structural
correctness, repeatable cache decisions, isolated Monolithic/Canonical/Cached
performance paths, and explicit functional/numerical compatibility reporting.
Detailed historical evidence remains in the Stage 5.7 design and local review
artifacts.

## B=64 full compatibility

`TODO_B64_FULL_COMPATIBILITY`

The completed section will report three fresh-process repeats of the full
28-request trace, including Full/Partial/Miss counts, structural pass,
first-token and exact-sequence rates, common-prefix ratio, maximum and mean
logit differences, mismatch IDs, sensitive-prompt variants, repeatability,
CUDA gates, GR3D, RAM, and temperature. No value is filled before the audit.

## Multi-model matrix

`TODO_MULTIMODEL_RESULTS`

## Long-prefix evaluation

`TODO_LONG_PREFIX_RESULTS`

## Stress and lifecycle evaluation

`TODO_STRESS_RESULTS`

## Final recommendation

`TODO_FINAL_RECOMMENDATION`

The final recommendation must distinguish same-plan speedup from deployment
speedup, retain Miss penalties and compatibility differences, and state the
model/device/trace boundaries. A provisional candidate must not be presented
as a universal block size.
