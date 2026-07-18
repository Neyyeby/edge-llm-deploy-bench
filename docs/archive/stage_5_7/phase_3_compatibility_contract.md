# Stage 5.7-C0 兼容性契约评审

> 历史工程诊断记录，以下保留原始字段、日志术语和可追溯数值证据；不作为 v1.0 最终用户入口。

## 中文摘要

生产路径仍为 Fast Resident Block Cache：一个统一 KV Context、多个常驻 Sequence Entry、块对齐
前缀共享、既有 Admission/LRU/Eviction 与 Greedy Decode。Externalized State 仍只是严格可行性原型，
未接入生产路径。C0 只涉及配置、Runner 测量、指标、Workload 资源、脚本、CMake 与设计记录；未改变
Block Hash、匹配、复制或 Manager 策略。

Block 模式提供默认 `compatibility` 和诊断用 `strict`：前者会因结构、运行时或重复性故障失败，
但会报告 Token/Logit mismatch；后者要求 Clean Canonical 与 Cached 的 Token 完全一致且最大 Logit
差为零。Legacy 验收保持不变。审计分为结构正确性、功能兼容性和数值兼容性三层，并要求独立 Clean
Context、主 Resident Context 和 Cached Path 之间的成对比较。

CPU 门禁中，205 项组件检查全部通过；Legacy Exact 为 `3/2/1` 且 `all_match=true`，Legacy
Partial 保留已知 mismatch。B=16 的 Strict 按预期失败；Compatibility 保持结构通过。完整 B=16/B=32
三次重复的布局、Sequence ID、Eviction 顺序、生成 Token 列表和结构字段一致；B=64/B=128 Mini 也
结构通过。该阶段实际后端仍是 CPU（CUDA 初始化失败），因此不构成 Jetson CUDA 性能结论。Fast
Resident 模式不保证 bitwise 不变性或所有生成 Token 恒等；CUDA 验证须另以原生设备日志证明。

## 决策与实现（原始证据）

The production path remains Fast Resident Block Cache: one unified KV context, multiple resident sequence entries, block-aligned prefix sharing, existing admission/LRU/eviction, and greedy decode. Externalized state remains a strict-feasibility prototype and is not connected to production. C0 changes configuration, runner measurements, metrics, workload assets, scripts, CMake, and the tracked design document; it does not change block hash/match/copy or manager policy.

Block mode adds `compatibility` (default) and `strict`. Compatibility fails on structural/runtime/repeatability faults but reports token/logit mismatch without failing. Strict requires Clean Canonical versus Cached exact tokens and zero max logit difference. Legacy acceptance is unchanged.

## Three layers

- Structural: block/token verification, alignment/ranges/classification, canonical segment/position/sequence lifecycle, source and metadata protection, rollback and budgets, finite nonempty logits, legal tokens, and runtime error propagation.
- Functional: three pairwise first-token and generated-sequence equality, length equality, common prefix and ratio, plus generated token IDs.
- Numerical: three pairwise max/mean logit differences and token IDs, top-1/top-2 profiles and margin, top-5 overlap, distributions and margin buckets.

## Execution attribution

```mermaid
flowchart LR
  R[Request] --> C[Clean context\ncanonical direct]
  C --> D[Main context\nresident-aware direct]
  D --> X[Existing cached path\nlookup/copy/suffix/promote]
  C --> M[Compatibility metrics]
  D --> M
  X --> M
```

```mermaid
flowchart TB
  L[Loaded model] --> CC[Independent clean context]
  L --> MC[Main unified resident context]
  MC --> RD[Temporary worker: direct full prefix]
  MC --> CP[Resident cache entries + cached worker]
  RD --> V[Verify removal and unchanged manager metadata]
```

```mermaid
flowchart TD
  S{Structural pass?} -- no --> F[Fail compatibility run]
  S -- yes --> R{Repeated layouts identical?}
  R -- no --> F
  R -- yes --> P[Compatibility pass]
  P --> O[Publish token/logit mismatch metrics]
  P --> T{Strict policy?}
  T -- yes --> Q{Exact tokens and zero logit diff?}
  Q -- no --> D[Expected diagnostic failure]
```

The clean path owns a separate context but shares the loaded model. The resident-aware direct path runs before cache mutation, uses the existing worker sequence, performs no prefix copy, removes the sequence, and verifies manager entry/token counts. The capacity planner and main `n_seq_max` formulas are unchanged.

## Workload

`prompts/semantic_cache/compatibility_eval/` contains 24 category queries (four each for fact QA, summary, classification, JSON/tool format, C++ output, and open explanation), the original `query_tool_plan`, and three adversarial variants: no numbering, JSON-only, and Chinese-first-character. Existing system/tool/RAG/code/conversation prefixes are reused; four deliberately distinct local prefixes provide deterministic miss and eviction coverage. The full trace has 28 requests; the mini trace has eight.

## CSV, exit codes, and backend

Old CSV fields stay ordered and C0 fields are appended. They include policy/structure, generated token ID lists, pairwise functional comparisons, full numerical comparisons, profiles, margins, and top-5 overlap. The summarizer writes Markdown and aggregate CSV, validates repeatability, reports mismatch IDs/margin buckets/sensitive variants, and derives actual CPU/CUDA state from logs rather than `--ngl` alone.

Legacy exit behavior is retained. Block strict returns nonzero for the preserved sensitive mismatch. Block compatibility returns nonzero for structural/runtime/invariant faults; the wrapper/summarizer additionally fails cross-run instability.

## Validation record

Pre-change gates on CPU passed: 205 component checks; Legacy Exact `3/2/1`, eviction 1, `all_match=true`; Legacy Partial `2/3/1`, eviction 2 with token IDs `18493` and `16`; strict B=16 failed as expected with request 2/3 max diffs `0.409282` and `0.687474`.

Post-change B=16/32/64/128, sensitive variants, repeatability, backend status, and probe results are recorded below after the scripted run.

<!-- RESULTS_START -->
- Component regression: all 205 deterministic checks passed.
- Legacy Exact: Full/Partial/Miss `3/2/1`, eviction 1, `all_match=true`.
- Legacy Partial: `2/3/1`, eviction 2, known generated mismatch retained, `all_match=false`.
- Strict sensitive B=16: expected exit 2; `strict_same_plan_all_match=false`; Clean/Cached request-2 max diff `0.514692` and first token `16` versus `18493` (`[1]` versus `[在]`). The pre-change request-2/request-3 maxima were `0.409282`/`0.687474`; the new Clean reference retains the same order of magnitude and the adversarial flip.
- Compatibility sensitive B=16: exit 0; structural pass; Clean/Resident first and sequence rates 1.0; Clean/Cached first and sequence rates `0.833333`; max observed three-pair diff `0.687474`; mismatch request 2; strict observation false.
- Full B=16, three repeats: each repeat Full/Partial/Miss `11/7/10`; structural pass; Clean/Resident first rate 1.0 and sequence rate `0.928571`; Resident/Cached first `0.928571`, sequence `0.892857`; Clean/Cached first and sequence `0.928571`; average three-pair common-prefix ratio `0.934524`; maximum three-pair diff `1.20471`; Clean/Cached mismatch requests 3 and 22.
- Full B=32, three repeats: each repeat `11/7/10`; structural pass; Clean/Resident first 1.0 and sequence `0.964286`; Resident/Cached first `0.964286`, sequence `0.928571`; Clean/Cached first and sequence `0.964286`; average common-prefix ratio `0.964286`; maximum three-pair diff `0.991893`; mismatch request 22.
- Mini B=64: eight requests, `1/2/5`; structural pass; Clean/Cached first and sequence `0.75`; Clean/Cached maximum diff `0.728208`; mismatches 2 and 3.
- Mini B=128: the initial attempt stopped after three rows without a final marker and was preserved as an ignored partial artifact. The clean rerun completed eight requests, `1/0/7`; structural pass; Clean/Cached first and sequence `0.75`; maximum observed three-pair diff `0.766178`; mismatches 2 and 3.
- Repeatability: B=16 and B=32 decision sequence, sequence IDs, eviction identity/order, three generated-token lists, logit strings, flips, and structural fields were identical across all three repeats. `same_layout_repeatability_all_pass=true`; `compatibility_run_pass=true`.
- Margin buckets are not mixed across Full and Mini workloads. B=16 Full buckets `<0.1`, `[0.1,0.5)`, `>=0.5` contain `2/5/21` requests and `1/1/0` flips. B=32 Full contains `2/5/21` and `1/0/0`. B=64 Mini contains `1/2/5` and `1/1/0`; B=128 Mini contains `2/1/5` and `2/0/0`.
- Sensitive variants at B=16: original flips `16 -> 18493`; no-list stays `86119`; JSON-only stays `99408`; Chinese-first stays `99408`. The three variants have nonzero max logit differences (`0.617401`, `0.933404`, `0.623172`) even without a first-token flip.
- Backend evaluation target: CUDA (`ngl=99`); actual CPU, 0 layers offloaded, CUDA initialization false, CPU fallback true. The environment emitted `ggml_cuda_init: failed to initialize CUDA`; native Jetson CUDA evaluation remains pending.
- Probe evidence remains frozen from the prior diagnostic phase. No diagnostics probe was run, modified, or extended during Phase 3 closeout.
<!-- RESULTS_END -->

## Closeout output audit

Branch: `feature/stage-5.7-resident-cache-compatibility`; starting commit: `0f3b01f`. B=16 repeats 0–2 and B=32 repeats 0–2 each have 28 ordered rows, a normal final marker, and structural/compatibility pass. The interrupted B=32 artifact was not accepted as a complete repeat; complete repeats were restarted from request 1. B=64 has eight complete rows. The first B=128 artifact had three rows and no final marker; it is preserved in the output directory, excluded from the authoritative CSV, and the complete rerun has eight ordered rows.

```mermaid
flowchart LR
  W[Deterministic Full or Mini trace] --> R[Benchmark process]
  R --> C[CSV and runtime log]
  C --> G{Expected rows, order, final marker?}
  G -- no --> I[Ignored partial artifact]
  G -- yes --> S[Structural and repeatability validation]
  S --> A[Full/Mini-separated aggregates]
  A --> M[Markdown, pairwise, margins, sensitive prompts]
```

```mermaid
flowchart TB
  B16[B16 Full x3\nrepeatable\n2 mismatches]
  B32[B32 Full x3\nrepeatable\n1 mismatch]
  B64[B64 Mini x1\nstructural pass]
  B128[B128 Mini x1\nstructural pass\nno partial hit]
  B16 --> N[CPU compatibility observations]
  B32 --> N
  B64 --> N
  B128 --> N
  N --> X[No performance ranking]
```

Authoritative generated reports are under `outputs/stage_5_7_cpu_compatibility/final_summary/`: `compatibility_summary.md`, `compatibility_aggregate.csv`, `compatibility_pairwise.csv`, `compatibility_margin_buckets.csv`, and `compatibility_sensitive_prompts.csv`. Outputs and this review directory remain untracked and excluded from the formal commit.

## Known limits and next stage

Fast resident mode does not guarantee bitwise invariance or universal generated-token identity. A temporary resident sequence can alter allocator layout even after correct removal. A clean reference context increases evaluation-only memory. CUDA results remain pending until native logs prove device initialization and actual layer offload.

After CPU correctness and repeatability gates pass, proceed to the Stage 5.7 block-size performance sweep. Preserve strict mode as a diagnostic and use observed margin/mismatch distributions to define any future application-specific acceptance threshold.
