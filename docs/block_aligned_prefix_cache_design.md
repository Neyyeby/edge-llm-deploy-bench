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

## Phase 4B native Jetson Block CUDA validation

Block mode was validated outside the Codex device sandbox on the Jetson Orin CUDA backend. Every formal case detected Orin compute capability 8.7, offloaded 25/25 layers, allocated CUDA model/KV/compute buffers, avoided CPU fallback, and produced nonzero GR3D activity. Legacy remains frozen: its CUDA Direct/Cached `[To]/[The]` mismatch is an independent follow-up and was neither run nor modified in Phase 4B.

| workload | B | requests | Full/Partial/Miss | structural | Clean/Cached first | Clean/Cached sequence | maximum observed logit diff | mismatch requests | repeatability | GR3D max |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Full | 16 | 28 | 11/7/10 | 1.0 | 0.928571 | 0.821429 | 2.35024 | 3;12;22;26;27 | three runs identical | 99% |
| Full | 32 | 28 | 11/7/10 | 1.0 | 0.928571 | 0.857143 | 2.20538 | 3;22;24;26 | three runs identical | 99% |
| Mini | 64 | 8 | 1/2/5 | 1.0 | 0.875000 | 0.750000 | 1.28899 | 2;6 | single-run GPU validation | 96% |
| Mini | 128 | 8 | 1/0/7 | 1.0 | 1.000000 | 0.875000 | 1.29227 | 2 | single-run GPU validation | 96% |

CPU and CUDA retained identical Full/Partial/Miss counts, sequence-ID decisions, and eviction behavior. CUDA changed functional and numerical distributions: B=16 Clean/Cached sequence equality moved from 0.928571 on CPU to 0.821429 on CUDA, while B=32 moved from 0.964286 to 0.857143. The CUDA mismatch sets expanded to `3;12;22;26;27` and `3;22;24;26` respectively. These differences remain public compatibility metrics; they are not structural failures.

The original sensitive prompt retained the token 16 (`1`) versus token 18493 (`在`) flip at B=16. At B=32, Clean began with 18493 while Resident and Cached began with 16, demonstrating backend- and layout-sensitive attribution. The no-numbering variant remained sequence-identical. Other variants exhibited some CUDA-only later-token divergence without first-token flips.

All configured timing fields were populated, but Phase 4B is functional validation only. No best block size, speedup claim, or final GPU performance conclusion is made. A separate controlled performance sweep is required.
