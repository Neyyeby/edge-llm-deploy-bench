# Stage 5.7 Phase 4B Block CUDA 验证

> 历史工程诊断记录，保留原始英文表头、Token、CLI 与字段证据；不作为 v1.0 最终用户入口。

## 中文摘要

Phase 4B 仅在真实 Jetson CUDA 环境验证 Fast Resident Block Cache。Legacy 因 CUDA 下
`[To]/[The]` Direct/Cached mismatch 而冻结；本阶段未运行 Legacy 或 Block Strict，未修改 Prompt、
第三方源码、诊断探针或 Cache 算法。每个 Case 必须证明 Orin CUDA 初始化、25/25 层卸载、CUDA
模型/KV/计算缓冲区、无 CPU fallback、GR3D 非零，以及 `structural_all_pass=true` 和
`compatibility_run_pass=true`。

B=16/B=32 的 Full（三次重复）均为 28 请求、`11/7/10`、15 次 eviction，且重复布局与关键结构
证据一致；B=64/B=128 Mini 作为单次 GPU 功能验证。全部 `block_aligned_matched_tokens` 是 B 的整数倍，
Partial 的 `matched_prefix_tokens` 对齐，短于一个 Block 的前缀稳定为 Miss，预算与 Worker Cleanup
正常，无 NaN/Inf 或运行时错误。CPU 与 CUDA 的 Cache 决策一致，但生成 Token/Logit 的差异量化为
Backend Sensitivity，而非结构失败；本阶段不据此作速度或最优 Block Size 结论。

所有正式运行均有 25 层卸载和非零 GR3D；每请求的 timing 字段仅用于 schema/readiness 验证。结论是
Block CUDA 功能验证完成，可据此规划独立受控的性能 Sweep，但当时尚未作 Block Size 选择。

## 目标与边界（原始证据）

Phase 4B validates only the Fast Resident Block Cache in the real Jetson CUDA environment. Legacy is frozen because its CUDA `[To]/[The]` Direct/Cached mismatch is a known, separately scoped issue. No Legacy case, Block Strict case, diagnostics probe, prompt modification, third-party source change, or cache-algorithm optimization was performed.

Starting branch state was `fix/stage-5.7-cuda-backend` at `312948b`. Formal work continued on `feature/stage-5.7-block-cuda-validation`.

## Execution environment and backend gate

The Block-only script ran through the approved sandbox-external execution path so the process retained `video`/`render` groups and could access `/dev/nvmap` and `/dev/nvhost-gpu`. Every case independently required:

- one Orin CUDA device with compute capability 8.7;
- CUDA initialization success;
- 25/25 layers offloaded;
- CUDA0 model, KV, and compute buffers;
- no CPU fallback;
- nonzero tegrastats GR3D;
- `structural_all_pass=true` and `compatibility_run_pass=true`.

The script starts and cleans up one tegrastats process per case, including failure paths.

## Block-only matrix

| workload | B | requests | F/P/M | evictions | structural | C/R first | R/K first | C/K first | C/R seq | R/K seq | C/K seq | common-prefix ratio | max diff | mean request max | p50/p95 | mismatch IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Full x3 | 16 | 28 | 11/7/10 | 15 | 1.0 | 0.964286 | 0.964286 | 0.928571 | 0.821429 | 0.857143 | 0.821429 | 0.898810 | 2.35024 | 1.045221 | 0.95626/1.88759 | 3;12;22;26;27 |
| Full x3 | 32 | 28 | 11/7/10 | 15 | 1.0 | 0.892857 | 0.964286 | 0.928571 | 0.785714 | 0.785714 | 0.857143 | 0.880952 | 2.20538 | 1.055599 | 0.970415/1.89649 | 3;22;24;26 |
| Mini x1 | 64 | 8 | 1/2/5 | 5 | 1.0 | 0.750000 | 0.625000 | 0.875000 | 0.625000 | 0.625000 | 0.750000 | 0.729167 | 1.28899 | 0.870335 | 0.888243/1.11548 | 2;6 |
| Mini x1 | 128 | 8 | 1/0/7 | 5 | 1.0 | 1.000000 | 1.000000 | 1.000000 | 0.875000 | 1.000000 | 0.875000 | 0.979167 | 1.29227 | 0.916462 | 1.08629/1.22794 | 2 |

B=16 and B=32 repeated three times with identical request order, hit classification, source/target/worker IDs, eviction order, all three generated-token lists, first tokens, printed logit metrics, structural fields, and mismatch IDs. B=64 and B=128 are single-run GPU functional validations.

All `block_aligned_matched_tokens` values were multiples of B; every Partial `matched_prefix_tokens` value was aligned. Shorter-than-block prefixes were stable misses, cache budgets were respected, worker cleanup succeeded, and no NaN/Inf or runtime error occurred.

## Sensitive prompt results

| B | prompt | Clean/Resident/Cached first | first/sequence | margin | max/mean diff | top5 overlap | text Clean / Resident / Cached |
|---:|---|---|---|---:|---:|---:|---|
| 16 | original | 16/16/18493 | false/false | 0.056908 | 0.615252/0.103580 | 5 | `1. 请` / `1. 请` / `在性能测试中` |
| 16 | no numbering | 86119/86119/86119 | true/true | 0.497826 | 0.733789/0.121235 | 4 | `问题根因：` on all paths |
| 16 | JSON-only | 99408/99408/99408 | true/false | 0.385826 | 1.61031/0.254851 | 4 | `根因：设备` / `根因：设备` / `根因：工具` |
| 16 | Chinese-first | 99408/99408/99408 | true/false | 2.11463 | 1.11590/0.195485 | 5 | `根因：设备` / `根因：参数` / `根因：参数` |
| 32 | original | 18493/16/16 | false/false | 0.114769 | 0.607793/0.110723 | 5 | `在性能测试过程中` / `1. 读` / `1. 请` |
| 32 | no numbering | 86119/86119/86119 | true/true | 0.649895 | 1.42119/0.176800 | 4 | `问题根因：` on all paths |
| 32 | JSON-only | 99408/99408/99408 | true/true | 0.338034 | 1.86771/0.295201 | 4 | `根因：设备` on all paths |
| 32 | Chinese-first | 99408/99408/99408 | true/true | 2.20442 | 1.26651/0.211794 | 5 | `根因：参数` on all paths |

The original `[1]/[在]` instability remains. B=16 JSON-only and Chinese-first produced new CUDA-only later-token sequence divergence without a first-token flip. B=32 original changed from CPU three-path agreement to a Clean-versus-Resident/Cached flip.

## CPU versus CUDA

Cache decisions were identical between CPU and CUDA for B=16 and B=32: `11/7/10` with 15 evictions. Structural pass remained 1.0.

- B=16 Clean/Cached first rate stayed 0.928571; sequence rate changed 0.928571 to 0.821429; mismatch IDs changed `3;22` to `3;12;22;26;27`; maximum three-pair diff changed 1.20471 to 2.35024.
- B=32 first rate changed 0.964286 to 0.928571; sequence rate changed 0.964286 to 0.857143; mismatch IDs changed `22` to `3;22;24;26`; maximum diff changed 0.991893 to 2.20538.

CPU/CUDA generated tokens and logits are not required to match. This comparison quantifies backend sensitivity rather than treating it as a structural failure.

## tegrastats and resources

Every formal run had nonzero GR3D and 25 offloaded layers. Representative repeat-0 evidence:

| case | GR3D max/mean | RAM max MiB | max temperature C | VDD_IN max mW |
|---|---:|---:|---:|---:|
| sensitive B16 | 98/61.3 | 6145 | 54.4 | 14303 |
| Full B16 | 99/63.1 | 6157 | 56.6 | 14853 |
| Full B32 | 99/65.2 | 6192 | 60.0 | 14578 |
| Mini B64 | 96/70.0 | 6206 | 60.9 | 14343 |
| Mini B128 | 96/58.8 | 6202 | 60.9 | 14712 |

The installed tegrastats format did not emit an `EMC_FREQ` field, so EMC utilization is recorded as unavailable rather than inferred.

## Timing fields

Canonical-reference TTFT, cached TTFT, prefix build, seq_copy, suffix-prefill, query evaluation, and request-prefill fields were present for every request. They are collected only for schema/readiness validation. Phase 4B makes no speedup or best-block-size claim.

## Pipelines

```mermaid
flowchart LR
  S[Sandbox-external shell] --> G[CUDA backend gate]
  G --> C[Block compatibility case]
  C --> T[Per-case tegrastats]
  C --> V[Structural validation]
  T --> A[CUDA aggregate]
  V --> A
```

```mermaid
flowchart TD
  R[Case starts] --> I{Orin initialized?}
  I -- no --> F[Stop]
  I -- yes --> O{Layers offloaded and buffers CUDA?}
  O -- no --> F
  O -- yes --> D{GR3D nonzero?}
  D -- no --> F
  D -- yes --> S{Structural pass?}
  S -- no --> F
  S -- yes --> P[Accept case]
```

```mermaid
flowchart LR
  W[Full or Mini trace] --> CR[Clean Reference]
  W --> RR[Resident Direct]
  W --> CP[Cached Path]
  CR --> M[Functional and numerical metrics]
  RR --> M
  CP --> M
  M --> REP[Repeatability]
```

```mermaid
flowchart LR
  CPU[Phase 3 CPU aggregate] --> X[Backend comparison]
  GPU[Phase 4B CUDA aggregate] --> X
  X --> D[Cache decisions and structural invariants]
  X --> F[Functional and numerical distributions]
```

```mermaid
stateDiagram-v2
  [*] --> Lookup
  Lookup --> Copy: Partial or Full reuse
  Lookup --> Build: Miss
  Copy --> Suffix
  Build --> Promote
  Suffix --> Promote
  Promote --> QueryDecode
  QueryDecode --> WorkerCleanup
  WorkerCleanup --> [*]
```

## Files and next stage

Formal outputs are under `outputs/stage_5_7_block_cuda_validation/summary/`. This review document and all outputs remain untracked. The tracked submission contains only the Block-only CUDA runner, CUDA summarizer, and the design-record update.

Phase 4B functional validation is complete. The data is sufficient to plan a separately controlled Block GPU performance sweep, but no block-size selection has been made.
