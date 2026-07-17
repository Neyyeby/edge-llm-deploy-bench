# Fast Resident Block Cache Design

## Scope and production choice

Stage 5.7-C0 keeps the integrated fast data plane: unified KV, one main `llama_context`, multiple resident sequence entries, chained block lookup, token secondary verification, and block-range `seq_copy`. It does not add a radix tree, physical KV pool, PagedAttention, or externalized sequence-state cache.

This is the production direction because it preserves resident reuse and avoids state serialization on every request. The separate Externalized State Prototype proved that strict reconstruction is feasible, but its copy and storage costs make it a diagnostic result rather than the active data plane. Production therefore optimizes reuse while measuring layout-dependent numerical behavior openly.

## Logical blocks and cache identity

A block is a logical, contiguous token range, not a physical page. For prefix length `N` and block size `B`, only `floor(N/B)` complete blocks participate in lookup; the remainder is evaluated but not reusable. Each deterministic FNV-1a hash includes the namespace, block size, parent hash, token IDs, and token count. Hash equality is always followed by token comparison, so collisions cannot silently become matches.

The canonical prefill plan covers `[0,N)` exactly once: complete blocks in order followed by at most one remainder. Block hash semantics, longest-prefix semantics, LRU/admission/eviction, and copied range are unchanged by C0.

## Resident layout dependence

Resident sequences share a unified KV allocator. Creating, copying, decoding, and removing a temporary sequence can produce a different physical execution layout from a clean context even when logical tokens and positions match. The fast cache therefore does not promise bitwise-identical logits across resident layouts, nor does it promise an identical generated sequence for every prompt. It does promise deterministic structure, explicit measurements, and same-layout repeatability across runs.

## Validation policies

Block mode accepts `--block-validation compatibility|strict` and defaults to `compatibility`. Legacy mode retains its historical `all_match` behavior and ignores this policy for acceptance.

- `compatibility` treats structural correctness and cross-run same-layout repeatability as hard gates. Token and logit differences remain visible metrics and do not by themselves fail a request.
- `strict` retains the Phase 2 diagnostic contract: Clean Canonical versus Cached must have an exact generated sequence and zero first-token logit difference. The known B=16 `[在]`/`[1]` case is intentionally preserved.

`compatibility_run_pass = structural_all_pass && same_layout_repeatability_all_pass`. Functional token equality is deliberately not part of this Boolean.

## Three-layer correctness contract

Structural correctness is the hard runtime contract. It covers validated block/token matches, block alignment and bounds, legal Full/Partial/Miss classification, canonical segment continuity, positions and sequence IDs, source protection, complete promotion/rollback metadata, cache entry/token budgets, worker cleanup, nonempty finite logits, legal generated token IDs, and propagated runtime errors. The per-request outputs are `structural_match`, `structural_error_code`, and `structural_error_message`.

Functional compatibility records first-token equality, sequence equality, length equality, common-prefix length and ratio, and all generated token IDs for every pair of execution paths. It is a measured distribution, not an assumed 100% acceptance threshold.

Numerical compatibility records maximum and mean absolute first-token logit differences, maximum-difference token ID, top-1/top-2 IDs and logits, their margin, and top-5 overlap. Differences are never clamped or hidden. Summaries include percentiles, flips, mismatch IDs, and margin buckets `<0.1`, `[0.1,0.5)`, and `>=0.5`.

## Clean, resident-aware direct, and cached paths

Each block request runs in this order:

1. Clean Canonical Reference creates a separate context from the already loaded model. It uses the same context parameters, canonical block plan, query, and greedy decode, with no resident cache entries.
2. Resident-aware Direct Reference uses the main unified context and the existing worker sequence. It computes the full target directly from position zero before cached mutation and performs no prefix copy. The temporary sequence is removed afterward; manager entry count and token occupancy are checked before and after. This isolates resident-context influence but is not claimed to have a bitwise-identical cell layout.
3. Cached Path performs the existing block lookup, range copy, suffix canonical prefill, promotion or rollback, query, and decode.

The clean context adds reference-evaluation memory but does not increase main-context `n_seq_max`. The resident path reuses the existing worker sequence, so the capacity planner and Legacy formulas are unchanged.

## CSV and repeatability

All Phase 2 CSV columns retain their order. C0 appends policy and structural fields, three-path first tokens and generated token ID lists, pairwise functional metrics, full pairwise numerical metrics, top profiles, margins, and overlap counts/ratios. The old `strict_*` fields map to Clean Canonical versus Cached; the old `monolithic_*` fields remain as the historical split-sequence versus Clean Canonical observation.

The evaluation script runs identical configurations repeatedly and compares cache classifications, sequence IDs, eviction identity/order, all three generated token lists, printed logit metrics, flips, and structural results. The standalone summarizer is the authority for `same_layout_repeatability_all_pass`; a single benchmark process can report only its local structural result.

## Backend reporting and limits

Requested GPU layers are not evidence of CUDA execution. The evaluation summary parses runtime logs for CUDA initialization, devices, actual offloaded layers, and CPU fallback, and reports `backend_requested`, `backend_actual`, `gpu_layers_requested`, `gpu_layers_offloaded`, `cuda_initialized`, and `cpu_fallback`.

CUDA validation remains pending unless those runtime facts show genuine offload. CPU compatibility results are valid but must not be presented as CUDA results. Fast mode is suitable where resident-cache latency matters and a measured functional-compatibility contract is acceptable; strict bitwise invariance, cross-layout identity, and external state persistence are outside its guarantees.

## Phase 3 CPU functional results

The Phase 3 compatibility contract is implemented and the CPU functional matrix completed. These are functional observations with four-token greedy decode, not a performance sweep:

| workload | B | requests | Full/Partial/Miss | evictions | structural | Clean/Cached first | Clean/Cached sequence | average three-pair common prefix | maximum observed logit diff | mismatch requests | repeatability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Full | 16 | 28 | 11/7/10 | 15 | 1.0 | 0.928571 | 0.928571 | 0.934524 | 1.20471 | 3;22 | three runs identical |
| Full | 32 | 28 | 11/7/10 | 15 | 1.0 | 0.964286 | 0.964286 | 0.964286 | 0.991893 | 22 | three runs identical |
| Mini | 64 | 8 | 1/2/5 | 5 | 1.0 | 0.750000 | 0.750000 | 0.833333 | 0.728208 | 2;3 | single-run validation |
| Mini | 128 | 8 | 1/0/7 | 5 | 1.0 | 0.750000 | 0.750000 | 0.833333 | 0.766178 | 2;3 | single-run validation |

For B=16 and B=32, request order, cache decisions, sequence IDs, eviction order, three-path token IDs, printed logit metrics, structural results, and mismatch IDs were identical across three runs. B=64 and B=128 are explicitly single-run mini validations.

The original `query_tool_plan` remains adversarial. At B=16, Clean and Resident started with token 16 (`1`) while Cached started with token 18493 (`在`); the Clean margin was 0.201796 and the Clean/Cached maximum logit difference was 0.514692. The no-numbering, JSON-only, and Chinese-first variants had identical three-path sequences despite visible numerical differences. At B=32, all four sensitive prompts matched. This does not justify removing the original case or claiming universal stability.

For exact Full hits, `matched_prefix_tokens` can describe the complete resident entry, including its identical tail. `block_aligned_matched_tokens` is the block-index metric and remains a multiple of B. Every Partial hit was block-aligned; B=128 produced no Partial hits, and prefixes shorter than 128 produced stable misses. A remainder did not create a Partial block match.

The evaluation target requested CUDA with 99 GPU layers, but runtime logs report `ggml_cuda_init: failed to initialize CUDA`; zero layers were offloaded and the actual backend was CPU. Phase 3 therefore cannot select a final block size, report Jetson GPU performance, or claim TTFT improvement. CUDA backend repair and a native GPU sweep belong to the next stage.

## Phase 4C isolated Jetson CUDA performance method

Phase 4C adds explicit `--block-run-mode performance` and
`--performance-path monolithic|canonical|cached`. Compatibility remains the
default and its CSV semantics are unchanged. Each process executes one path:
Monolithic is the deployment no-cache baseline, Canonical uses the same block
segmentation without cache I/O, and Cached uses the existing Resident Block
Cache data plane unchanged. The frozen 28-request Semantic Full Trace is used
for every B=16/32/64/128 case.

The runner rotates block/path order, starts a dedicated `tegrastats` process,
validates each 28-row output immediately, preserves valid slow runs, and uses
three fresh-process repeats with CV-based extensions. CUDA/Orin/25-layer and
structural gates are required per process. `VDD_IN × runtime` is a sampled
energy estimate, not a power-meter measurement. Functional Compatibility Rate
is referenced from Phase 4B and is not rerun as a three-way matrix.

The validity gate requires a normal program completion, exactly 28 unique and
ordered request rows, finite measurements, CUDA initialization, Orin compute
capability 8.7, 25/25 layers offloaded, CUDA buffers, no CPU fallback,
nonzero GR3D activity, and structural pass. Invalid or thermally invalid cases
are excluded rather than hidden in an aggregate. The 36 formal processes yield
1008 raw request rows. Aggregating the three repeats by
`block_size × performance_path × request_id` yields 336 request groups; this is
not the raw row count. The run-level table has 36 rows and the matrix has 12
block/path combinations. A former 336-row paired table instead used
`block_size × repeat_id × request_id` with three paths joined horizontally, so
the equal count was coincidental; both semantics now have explicit filenames.

Each attempt owns one `tegrastats` PID. The hardened harness records its PID,
start and stop timestamps, exit status, cleanup result, and log path, verifies
the process after launch, cleans it from a trap, stops and waits only for that
PID, and confirms the PID is gone. It never uses a global `killall`. The same
attempt log supplies a post-run maximum over all reported temperature sensors.
A case above 75°C is marked `thermal_valid=false`, omitted from statistics, and
rerun alone after cooling below the resume threshold; its retry count remains
in the manifest. Old manifest schemas are refused for resume so stale PIDs
cannot be mistaken for the current collector.

Reports expose all three comparisons: Canonicalization overhead
(`canonical / monolithic`), Same-plan Cache speedup (`canonical / cached`), and
Deployment speedup (`monolithic / cached`). Full, Partial, Miss,
Admission Reject/Fallback, Eviction and Overall strata are separate; Partial
hits are bucketed by `(0,0.25]`, `(0.25,0.50]`, `(0.50,0.75]`, `(0.75,1.00]`,
with empty buckets shown as `N/A`. Run-level statistics include repeat count,
mean, median, stddev, CV, min, max, p50 and p95. Pareto and provisional
recommendation gates include latency, reuse, miss penalty, overhead, RAM,
structural pass, repeatability and referenced compatibility, and do not make
cross-device claims when Jetson clocks are unlocked.

Detailed evidence is kept in
`docs/stage_5_7_review/phase_4c_block_gpu_performance_sweep.md` and
`outputs/stage_5_7_block_gpu_performance/summary/`.

Phase 4C completed the 36-process matrix with zero CUDA/structural audit
errors: 36 valid CUDA runs, 1008 raw request rows, 336 repeat-aggregated request
groups, no TTFT-driven Repeat 4/5, and no thermal reruns. The maximum observed
formal runtime temperature was 55.656°C. The full-trace aggregate (three
repeats × 28 requests) is:

| B | Cached p50/p95 TTFT (ms) | Same-plan | Deployment | Canonical overhead | Miss penalty (ms) | RAM max MiB | GR3D mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 55.626 / 166.743 | 1.820x | 0.734x | 72.778 ms / 2.479x | 0.513 | 6025 | 66.0% |
| 32 | 35.573 / 125.972 | 1.696x | 0.960x | 37.695 ms / 1.767x | 0.478 | 6058 | 65.4% |
| 64 | 26.425 / 85.861 | 1.713x | 1.315x | 14.880 ms / 1.303x | 0.349 | 6078 | 60.8% |
| 128 | 26.760 / 92.361 | 1.336x | 1.200x | 5.576 ms / 1.114x | 0.625 | 6113 | 62.7% |

Across the three repeats, Full Hit same-plan speedups are 19.441x, 13.776x,
14.810x, and 12.034x for B=16/32/64/128. Partial Hit same-plan speedups are
1.363x, 1.237x, and 1.291x for B=16/32/64; this trace has no B=128 Partial
sample. Miss penalties versus Canonical are +0.513, +0.478, +0.349, and
+0.625 ms. Average canonical segment counts fall from 10.25 at B=16 to 1.68 at
B=128, while canonicalization overhead falls from 72.778 ms (2.479x) to 5.576
ms (1.114x). These strata preserve negative deployment results instead of
discarding them.

All four sizes remain Pareto-visible. B=64 has the lowest cached p95 and the
highest overall deployment speedup in this trace, but its Phase 4B functional
evidence is only an 8-request Mini validation with Clean/Cached sequence rate
0.750000, not a 28-request Full Compatibility Evaluation. Therefore B=64 is
only the provisional low-latency candidate under the current Jetson Orin Nano
performance trace, pending full B64 compatibility evaluation. It is not a
final, universal, or cross-device best block size. The data was collected at
roughly 54–56°C with unlocked device clocks; `tegrastats` energy is a sampled
estimate. Complete raw, run-level, repeat-aggregated, hit-type, prefix-bucket,
CV, resource, and manifest outputs are kept under
`outputs/stage_5_7_block_gpu_performance/summary/`.

## B=64 short-prefix insertion correction

Block prefixes shorter than one full block have `full_block_count=0`. They can
never be indexed, so lookup correctly classifies them as Miss. The old write
path nevertheless reserved and committed a manager entry; a repeated short
prefix then collided with that non-indexable entry and failed with
`reserve_entry called for an existing prefix`. This was an internal contract
bug, not a performance-policy change.

The corrected path checks that a cacheable full block exists before reserve.
If not, it reports Miss plus admission rejection/fallback, performs uncached
canonical prefill, removes the worker sequence, and leaves entry count, cached
tokens, peak tokens, and cache sequence allocation unchanged. Repeating the
same short request remains an uncached Miss. Full/Partial/Miss semantics for
cacheable prefixes and the Block Hash, longest match, copy range, LRU,
admission budget, eviction, promotion, and rollback algorithms are unchanged.
The rule is generic for `prefix_len < B`: B=64 exposed the failure in this
trace, and B=128 receives the same protection.

The model-free component test covers repeated 51-token requests at B=64 and
the 63/64 boundary, including no insertion, occupancy change, admission, or
sequence-ID leak. The test suite now has 226 deterministic checks. Manifest
time ordering shows two failing B64 Cached warmups at 17:39, a successful
post-fix warmup at 17:47, and all B64 formal cases beginning at 17:53 or later;
therefore the formal B64 performance matrix was collected after the runtime
fix. Older formal CSVs retained a misleading `admitted` telemetry label on
these no-occupancy short misses; the current path explicitly records rejection.
The hardened harness subsequently completed one short warmup and two B64
Cached CUDA smokes. Both 28-request smokes were structural passes, every short
prefix was a rejected uncached Miss without occupancy change, and the two
per-request cache-decision sequences were identical
(`b64_smoke_repeatability=true`). All three collector PIDs were stopped and
waited successfully; the highest observed smoke temperature was 54.031°C.

## Phase 4B native Jetson Block CUDA validation

Block mode was validated outside the Codex device sandbox on the Jetson Orin CUDA backend. Every formal case detected Orin compute capability 8.7, offloaded 25/25 layers, allocated CUDA model/KV/compute buffers, avoided CPU fallback, and produced nonzero GR3D activity. Legacy remains frozen: its CUDA Direct/Cached `[To]/[The]` mismatch is an independent follow-up and was neither run nor modified in Phase 4B or Phase 4C/4D.

| workload | B | requests | Full/Partial/Miss | structural | Clean/Cached first | Clean/Cached sequence | maximum observed logit diff | mismatch requests | repeatability | GR3D max |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Full | 16 | 28 | 11/7/10 | 1.0 | 0.928571 | 0.821429 | 2.35024 | 3;12;22;26;27 | three runs identical | 99% |
| Full | 32 | 28 | 11/7/10 | 1.0 | 0.928571 | 0.857143 | 2.20538 | 3;22;24;26 | three runs identical | 99% |
| Mini | 64 | 8 | 1/2/5 | 1.0 | 0.875000 | 0.750000 | 1.28899 | 2;6 | single-run GPU validation | 96% |
| Mini | 128 | 8 | 1/0/7 | 1.0 | 1.000000 | 0.875000 | 1.29227 | 2 | single-run GPU validation | 96% |

CPU and CUDA retained identical Full/Partial/Miss counts, sequence-ID decisions, and eviction behavior. CUDA changed functional and numerical distributions: B=16 Clean/Cached sequence equality moved from 0.928571 on CPU to 0.821429 on CUDA, while B=32 moved from 0.964286 to 0.857143. The CUDA mismatch sets expanded to `3;12;22;26;27` and `3;22;24;26` respectively. These differences remain public compatibility metrics; they are not structural failures.

The original sensitive prompt retained the token 16 (`1`) versus token 18493 (`在`) flip at B=16. At B=32, Clean began with 18493 while Resident and Cached began with 16, demonstrating backend- and layout-sensitive attribution. The no-numbering variant remained sequence-identical. Other variants exhibited some CUDA-only later-token divergence without first-token flips.

All configured timing fields were populated, but Phase 4B is functional validation only. No best block size, speedup claim, or final GPU performance conclusion is made. A separate controlled performance sweep is required.
