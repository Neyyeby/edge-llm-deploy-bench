# Implementation Guide

## Module responsibilities

| Area | Responsibility |
|---|---|
| `cache/block_prefix_index.*` | Chained block hashes, token verification, longest complete-block match |
| `cache/prefix_cache_manager.*` | Entry ownership, sequence IDs, LRU, admission, eviction, token budget, statistics |
| `benchmark/canonical_prefill_plan.*` | Exact `[0,N)` segmentation into complete blocks and at most one remainder |
| `benchmark/canonical_prefill_executor.*` | Execute canonical segments with contiguous positions |
| `benchmark/workload_runner.*` | Reference, resident, cached, and isolated performance paths |
| `benchmark/capacity_planner.*` | Context, batch, KV, worker, and cache capacity checks |
| `benchmark/metrics.*` | Per-request structural, functional, numerical, timing, and cache telemetry |
| `runtime/llama_runtime_adapter.*` | Model/context ownership and llama.cpp runtime operations |
| `runtime/sampler.*` | Frozen deterministic greedy decoding |

## Canonical prefill

For prefix length `N` and block size `B`, the canonical plan emits complete
segments `[0,B)`, `[B,2B)`, and so on, followed by `[floor(N/B)B,N)` when a
remainder exists. Validation requires ordered, gap-free, non-overlapping
coverage of `[0,N)` exactly once.

This plan is shared by the no-cache Canonical reference and the unmatched
portion of the Cached path. It separates cache benefit from the cost of block
segmentation.

## Request processing

1. Clear and validate the dedicated worker sequence.
2. Perform longest verified block-prefix lookup.
3. Classify Full Hit, Partial Hit, or Miss.
4. Reserve a target only when the request has a complete cacheable block.
5. Protect a Partial Hit source from eviction.
6. Copy only `[0, matched_blocks × block_size)`.
7. Prefill the unmatched suffix with canonical positions.
8. Evaluate the query and perform frozen greedy decode.
9. Promote on success or roll back on failure.
10. Remove the worker and validate manager/KV invariants.

## LRU, admission, and eviction

LRU is entry-based. Admission checks entry capacity and effective token budget
before reserving a cache sequence. Eviction excludes protected source and
in-flight target sequences. Eviction metadata records identity, token count,
sequence ID, and order so repeats can be audited.

The B=64 short-prefix correction is a contract fix: a prefix with zero complete
blocks bypasses reservation and remains an uncached Miss. It does not change
Block Hash, longest-match, LRU, token-budget, or eviction policy.

## Correctness and failure handling

Structural errors are propagated rather than converted into compatibility
differences. Runtime failures trigger worker cleanup and target rollback.
Functional token differences and numerical logit differences remain explicit
metrics under compatibility policy.

The implementation deliberately does not include a radix tree, physical block
pool, PagedAttention, externalized state cache, alternative sampler, or changes
to `third_party/llama.cpp`.

## Evaluation tooling

Stage 5B adds only test-plane tooling: an offline per-model tokenizer
calibrator; a deterministic 14-request Full/25/50/75%-Partial/Miss/Eviction
trace; a tmux-safe Pilot, compatibility, warmup, performance, thermal, and
resume runner; and a summarizer for dynamic layer counts, reuse buckets,
repeat CV, resources, and OOM/fallback reporting.

Generated model-specific prompts and absolute-path model configuration live in
`outputs/` and are not part of the implementation commit.
