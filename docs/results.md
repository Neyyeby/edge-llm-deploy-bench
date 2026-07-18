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

Stage 5B found all requested scales locally and selected the Q4_K_M file at
each scale. All pilots, the 3B/2048 capacity pilot, and all 81 formal Cases
passed the structural and CUDA gates. No model was missing and no mixed/CPU
fallback was included.

| Model | GGUF bytes | Quant | Native ctx / tokenizer | CUDA layers | Pilot | 2048 stable | Compatibility structural / first / sequence / common |
|---|---:|---|---|---:|---|---|---|
| Qwen2.5 0.5B | 491,400,032 | Q4_K_M | 32768 / gpt2 | 25/25 full | pass | yes | pass / 1.000 / 1.000 / 1.000 |
| Qwen2.5 1.5B | 1,117,320,736 | Q4_K_M | 32768 / gpt2 | 29/29 full | pass | yes | pass / 0.929 / 0.929 / 0.929 |
| Qwen2.5 3B | 2,104,932,768 | Q4_K_M | 32768 / gpt2 | 37/37 full | pass | yes | pass / 1.000 / 1.000 / 1.000 |

The local inventory also contained 0.5B and 1.5B Q8_0 files. They were
load/offload inventoried but not mixed into the selected Q4_K_M comparison.
Compatibility logit differences are reported evidence rather than a strict
cross-layout identity claim; their maxima were 1.045810, 2.539420, and
2.208590 respectively.

## Long-prefix evaluation

Each row below aggregates 3 repeats per isolated path over the deterministic
14-request trace. `Mono/Canon/Cached` are mean TTFT in milliseconds; the next
pair is Cached p50/p95. `Same` is Canonical/Cached, `Deploy` is
Monolithic/Cached, and `Canon` is Canonical/Monolithic. Partial speedup combines
the observed 25/50/75% samples.

| Model | Target (actual) | Mono / Canon / Cached ms | Cached p50 / p95 ms | Same / Deploy / Canon | Full / Partial | Miss delta ms |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 512 (511–513) | 104.864 / 150.392 / 88.061 | 74.034 / 208.342 | 1.708x / 1.191x / 1.434x | 27.005x / 2.029x | -0.191 |
| 0.5B | 1024 (1023–1024) | 196.991 / 290.045 / 164.234 | 131.689 / 370.028 | 1.766x / 1.199x / 1.472x | 52.755x / 2.265x | -1.903 |
| 0.5B | 2048 (2048–2049) | 391.486 / 572.699 / 334.966 | 267.112 / 710.215 | 1.710x / 1.169x / 1.463x | 102.677x / 2.249x | 27.169 |
| 1.5B | 512 (511–513) | 264.866 / 342.849 / 197.059 | 163.801 / 445.425 | 1.740x / 1.344x / 1.294x | 55.560x / 2.126x | 3.007 |
| 1.5B | 1024 (1023–1024) | 514.247 / 670.839 / 381.254 | 302.079 / 828.681 | 1.760x / 1.349x / 1.305x | 111.587x / 2.322x | 14.162 |
| 1.5B | 2048 (2048–2049) | 1036.629 / 1348.007 / 786.348 | 621.695 / 1699.776 | 1.714x / 1.318x / 1.300x | 222.200x / 2.291x | 73.910 |
| 3B | 512 (511–513) | 525.694 / 650.907 / 370.519 | 307.899 / 813.558 | 1.757x / 1.419x / 1.238x | 60.115x / 2.160x | 2.733 |
| 3B | 1024 (1023–1024) | 1023.880 / 1271.424 / 715.889 | 567.624 / 1543.917 | 1.776x / 1.430x / 1.242x | 118.076x / 2.353x | 19.528 |
| 3B | 2048 (2048–2049) | 2052.173 / 2545.454 / 1456.608 | 1154.301 / 3137.085 | 1.748x / 1.409x / 1.240x | 229.478x / 2.334x | 98.378 |

Observed partial reuse was block-aligned: 512 and 2048 targets produced about
0.25/0.50/0.75; the 1024 trace produced 0.25 and 0.50 requests that aggregate
to 0.375 in the `(0.25,0.50]` bucket, plus 0.75. Same-plan gain increased with
reuse: individual 25% buckets were 1.238–1.302x, 50% buckets 1.854–1.941x, and
75% buckets 2.943–3.822x. Full hits were 27.005–229.478x. Misses were broadly
neutral-to-costly, so hit-heavy traces must not hide their penalty.

| Model | Prefix | RAM / SWAP max MiB | GR3D mean / max | Temp max | Power mean / max mW |
|---|---:|---:|---:|---:|---:|
| 0.5B | 512 | 3890 / 2280 | 60.8 / 99% | 55.9 C | 12368 / 15378 |
| 0.5B | 1024 | 3959 / 3115 | 68.8 / 99% | 55.6 C | 13433 / 16411 |
| 0.5B | 2048 | 3665 / 2802 | 78.9 / 99% | 57.2 C | 14554 / 17714 |
| 1.5B | 512 | 4747 / 2652 | 74.3 / 99% | 60.8 C | 14307 / 17010 |
| 1.5B | 1024 | 4752 / 2651 | 82.9 / 99% | 60.8 C | 15136 / 17127 |
| 1.5B | 2048 | 4752 / 2651 | 87.3 / 99% | 62.2 C | 15943 / 18192 |
| 3B | 512 | 5085 / 2663 | 80.5 / 99% | 63.1 C | 15542 / 17997 |
| 3B | 1024 | 5101 / 2663 | 88.0 / 99% | 63.1 C | 16064 / 18036 |
| 3B | 2048 | 5104 / 2661 | 91.5 / 99% | 65.0 C | 16548 / 18279 |

No formal run OOMed or fell back to CPU. Six failed setup attempts remain in
the audit: three reuse-trace calibration failures, two `n_batch` rejections,
and one insufficient effective-cache-capacity rejection. Corrected effective
configurations used ctx 4096 for 512/1024, ctx 7168 for 2048, and batch at least
the maximum actual prefix. No Repeat 4/5 was needed: every core TTFT CV stayed
below 5%. Within the tested Qwen2.5 Q4_K_M/Jetson/configuration boundary, B=64
was feasible through 2048 tokens; this is not a stress result.

## Stress and lifecycle evaluation

`TODO_STRESS_RESULTS`

## Final recommendation

`TODO_FINAL_RECOMMENDATION`

The final recommendation must distinguish same-plan speedup from deployment
speedup, retain Miss penalties and compatibility differences, and state the
model/device/trace boundaries. A provisional candidate must not be presented
as a universal block size.
