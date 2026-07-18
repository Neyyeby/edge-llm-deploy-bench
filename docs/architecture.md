# Block Prefix Cache Architecture

## System overview

The data plane keeps one model, one unified KV context, several resident cache
sequences, and one worker sequence. Logical blocks identify reusable prefix
ranges; they are not physical KV pages.

```mermaid
flowchart LR
  Req[Request prefix + query] --> Plan[Canonical block plan]
  Plan --> Lookup[Longest block-prefix lookup]
  Lookup --> Manager[PrefixCacheManager]
  Manager --> Index[Block hash-chain index]
  Manager --> Policy[LRU + admission + eviction]
  Lookup --> Copy[Range-bounded seq_copy]
  Copy --> Worker[Worker sequence]
  Plan --> Suffix[Unmatched suffix prefill]
  Suffix --> Worker
  Worker --> Query[Query eval + greedy decode]
  Worker --> Promote[Promote or rollback]
  Promote --> Manager
```

## Block identity and lookup

Only `floor(prefix_tokens / block_size)` complete blocks participate in the
index. Each chained hash includes the namespace, block size, parent hash,
token IDs, and token count. Hash hits are followed by exact token verification.

```mermaid
flowchart TD
  P[Incoming prefix] --> Split[Split into complete blocks + remainder]
  Split --> H1[Hash block 1 with namespace]
  H1 --> H2[Hash block 2 with parent hash]
  H2 --> HN[Continue hash chain]
  HN --> Probe[Probe deepest candidate first]
  Probe --> Verify{Stored tokens equal?}
  Verify -- no --> Shorter[Try shorter complete-block prefix]
  Shorter --> Probe
  Verify -- yes --> Match[Longest verified block match]
  Probe -- none --> Miss[Complete miss]
```

Prefixes shorter than one block remain uncached misses. A remainder is
evaluated but never creates an independently reusable block.

## Full, partial, and miss paths

- Full Hit copies the complete resident prefix and evaluates the query.
- Partial Hit copies only the verified complete-block range, evaluates the
  unmatched suffix canonically, then promotes the completed entry.
- Miss evaluates the complete canonical prefix and may admit it if it contains
  at least one cacheable block and satisfies policy/budget constraints.

```mermaid
sequenceDiagram
  participant R as Request
  participant I as Block index
  participant C as Resident cache seq
  participant W as Worker seq
  participant M as Cache manager
  R->>I: longest verified block-prefix lookup
  I-->>R: Partial Hit (matched blocks K)
  R->>C: protect source sequence
  C->>W: seq_copy [0, K × B)
  R->>W: prefill unmatched suffix
  R->>W: query eval and decode
  R->>M: promote worker target
  M-->>R: commit or rollback metadata
```

## Cache entry lifecycle

Admission reserves a target sequence before mutation. Source entries used by a
Partial Hit are protected from eviction. Any runtime failure rolls the target
back and clears the worker.

```mermaid
stateDiagram-v2
  [*] --> Candidate: verified request prefix
  Candidate --> Bypassed: no complete block
  Candidate --> Rejected: admission/budget rejection
  Candidate --> Reserved: target seq reserved
  Reserved --> Building: copy + suffix prefill
  Building --> Resident: promote and commit
  Building --> RolledBack: runtime/validation failure
  Resident --> Touched: cache hit
  Touched --> Resident: update LRU
  Resident --> Evicted: LRU policy needs capacity
  Bypassed --> [*]
  Rejected --> [*]
  RolledBack --> [*]
  Evicted --> [*]
```

## Ownership and sequence layout

Cache sequence IDs are bounded by `max_cache_entries`; the worker uses the
dedicated ID immediately after that range. Promotion, rollback, source
protection, token occupancy, and worker removal are checked as structural
invariants. Physical CUDA KV allocation remains runtime-controlled, so equal
logical sequences can still have layout-dependent numerical differences.

## Multi-model evaluation plane

The evaluation plane is outside the frozen cache data plane. Each model's own
tokenizer creates model-specific text artifacts, isolated processes execute the
three paths, and results are joined only after CUDA and structural gates.

```mermaid
flowchart LR
  Templates[Deterministic technical templates] --> Calibrate[Per-model tokenizer calibration]
  Calibrate --> Workloads[512 / 1024 / 2048 workloads]
  Workloads --> Pilot[Per-model CUDA pilot]
  Pilot --> Compat[B64 compatibility smoke]
  Pilot --> Paths[Monolithic / Canonical / Cached]
  Compat --> Audit[Correctness and offload audit]
  Paths --> Audit
  Audit --> Aggregate[Model × prefix × reuse summaries]
```
