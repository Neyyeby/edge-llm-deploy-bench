# Block-Aligned Prefix Cache Design

## Scope

Stage 5.7 introduces two deterministic, model-independent building blocks:

- a logical block prefix index over token IDs; and
- a canonical prefill plan that partitions a prefix into cacheable full blocks and an optional non-cacheable remainder.

They are compiled into the benchmark binary for future integration, but are not connected to the current Exact/Partial cache execution path. This stage therefore changes no runtime cache behavior.

## Why the fixed 80-token node is not extended

The earlier 80-token shared-prefix probe established that `llama.cpp` sequence-state reuse is possible, but its node boundary is workload-specific. Extending that fixed node would bake a prompt length into cache identity and make reuse depend on the probe layout. The block-aligned design instead uses a configurable block size and derives all reusable boundaries from token positions.

## `llama.cpp` API boundary

The new components operate only on token IDs, integer ranges, namespaces, and hashes. They do not call `llama_decode`, manipulate `llama_batch`, or invoke sequence-copy/remove APIs. Actual KV ownership and sequence operations remain behind the existing runtime/cache boundary. This separation lets block lookup and prefill planning be tested without a model, CUDA, or a live `llama_context`.

## Logical blocks and sequence-backed KV

A logical block describes a contiguous full-block token range and its chained identity. In a future integration, a cache entry may associate that logical identity with KV state held by a `llama.cpp` sequence. The index does not own, allocate, move, or free physical KV memory.

This is intentionally not a vLLM-style physical block pool. There is no page allocator, block table, KV compaction layer, or independent physical-block lifecycle in this design. “Block” refers to the granularity of logical prefix identity and reuse.

## Hash-chain definition

For block `i`, the deterministic 64-bit FNV-1a input is serialized in this order:

1. cache namespace length and bytes;
2. configured block size;
3. parent hash (`ROOT` for block zero, otherwise block `i - 1`'s hash);
4. the block's token IDs; and
5. the block token count.

Fixed-width integers use an explicit little-endian byte order, so results do not depend on host object layout. Including the parent makes each block hash identify the full block-aligned prefix ending at that block, rather than an isolated token span. The namespace is the caller's compatibility boundary for model/tokenizer/configuration identity; this stage does not persist or infer a model fingerprint.

## Full blocks and remainder

For prefix length `N` and block size `B`:

- `floor(N / B)` full blocks are indexed and cacheable;
- `N % B` tokens form the remainder; and
- the remainder is recorded but never hashed or treated as a reusable block.

Consequently, two prefixes can match only through their longest common sequence of complete blocks. A token difference inside a remainder does not reduce an already established full-block match, and a prefix shorter than one block yields zero matched tokens.

## Canonical prefill plan

The canonical plan covers `[0, N)` exactly once and in order. It emits one cacheable segment of exactly `B` tokens per full block, followed by at most one non-cacheable remainder segment. Empty segments, gaps, overlaps, reordered indices, incorrect flags, and inconsistent metadata are rejected by validation.

The plan is a description only: it does not execute decode calls. Future uncached and cached paths must consume the same segment boundaries so correctness comparisons do not accidentally compare different prefill schedules.

## Collision defense

Hash equality is necessary but not sufficient for a match. Longest-prefix lookup also compares the token IDs for every candidate block. This secondary verification prevents a hash collision or corrupted descriptor from creating a false reusable prefix.

## Current non-integration status

No real KV entry is created from a `BlockDescriptor` in Stage 5.7, and no request uses `CanonicalPrefillPlan` during inference. The existing Exact/Partial manager, runner, and benchmark entrypoint remain the production behavior. The deterministic test target validates only the pure logical layer.

## Next integration order

1. Add block-aligned lookup and entry metadata to the cache manager.
2. Make the runner execute uncached prefill from the canonical plan.
3. Add sequence-backed reuse for matched cached blocks.
4. Compare cached and uncached execution using the same canonical plan and verify generated tokens.
5. Sweep block sizes (including 16, 32, 64, and 128) and measure reuse, latency, memory, and eviction trade-offs.
