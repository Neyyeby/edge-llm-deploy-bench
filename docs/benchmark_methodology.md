# Benchmark Methodology

## Three-layer correctness contract

Correctness is reported in three layers rather than collapsed into one Boolean.

```mermaid
flowchart TD
  Run[Benchmark request] --> S{Structural correctness}
  S -- fail --> Stop[Invalid run: exclude from performance]
  S -- pass --> F[Functional compatibility]
  F --> N[Numerical compatibility]
  N --> Report[Publish all three layers]
  F --> Tokens[First token, exact sequence, common prefix]
  N --> Logits[Max/mean logit diff, top IDs, margins, overlap]
  S --> Invariants[Alignment, ranges, budgets, seq lifecycle, finite logits]
```

- Structural correctness is a hard gate.
- Functional compatibility measures generated-token agreement.
- Numerical compatibility exposes logit differences without clamping.

`compatibility_run_pass` requires structural correctness and same-layout
repeatability. It does not assert universal cross-layout token equality.

## Isolated performance paths

Compatibility evaluation executes Clean Canonical, Resident Direct, and Cached
paths for correctness attribution. Performance evaluation instead gives each
process exactly one path to prevent cross-path CUDA/context warming.

```mermaid
flowchart LR
  Trace[Fixed request trace] --> Fork{Fresh process selects one path}
  Fork --> M[Monolithic<br/>deployment no-cache baseline]
  Fork --> C[Canonical<br/>block plan, no cache]
  Fork --> K[Cached<br/>resident block reuse]
  M --> A[Per-request CSV + runtime log + tegrastats]
  C --> A
  K --> A
  A --> Audit[CUDA/structure/thermal validity gate]
  Audit --> Summary[Repeat and request aggregates]
```

The comparisons are:

```text
canonicalization overhead = canonical / monolithic
same-plan speedup         = canonical / cached
deployment speedup        = monolithic / cached
```

## CUDA validity gate

Every selected run must prove CUDA initialization, Orin compute capability
8.7, 25/25 layers offloaded, CUDA model/KV/compute buffers, no CPU fallback,
nonzero GR3D activity, complete request rows, finite values, and structural
pass. CPU fallback and thermally invalid runs are excluded, never averaged in.

Each repeat uses a fresh benchmark process, an empty cache, and a dedicated
tegrastats process. The collector PID is started, checked, stopped, waited, and
audited independently.

## Repeatability

Repeat comparison includes request order, classification, matched blocks and
tokens, cache/source/target/worker sequence IDs, eviction identity and order,
all three generated token lists, printed logit metrics, mismatch IDs, and
structural outcomes. Performance variability is reported with mean, median,
standard deviation, CV, min, max, p50, and p95.

## Batch shape and resident layout dependence

`n_batch`, `n_ubatch`, segment boundaries, and KV layout can change CUDA kernel
shape and numerical accumulation. Resident sequences share a unified allocator;
copying and promoting a sequence can therefore produce a different physical
layout from a clean context even when logical tokens and positions agree.

Results apply only to the documented model, trace, batch shape, device state,
and runtime revision. Cross-device or cross-model recommendations require their
own controlled matrices.

## Multi-model and long-prefix design

Models are selected from the local GGUF inventory, preferring Qwen2.5 Q4_K_M
at each requested scale. Quantization, layers, native context, tokenizer,
loadability, and actual offload are recorded separately; a missing scale is not
replaced by another family.

Targets are 512, 1024, and 2048 tokens. The generator uses the target model's
tokenizer and rejects lengths outside ±5%. Its 14-request trace contains A
Miss/Full, A-derived 75/50/25% Partial candidates with A promotions between
them, independent B/C/D entries, eviction, post-eviction revisit, and two
repeated sub-block prefixes. The generator compares complete A/partial token-ID
streams so concatenation-boundary token merges cannot silently remove a B=64
block. Partial acceptance uses observed reuse ranges 0.17–0.33, 0.42–0.58,
and 0.67–0.83.

Every model first executes 512-token Monolithic, Canonical, and Cached pilots.
A 1024-token compatibility smoke records the correctness layers. Formal testing
starts only after model-load, CUDA-buffer, offload, structural, memory, and
thermal gates pass. Full CUDA and mixed offload remain separate classes.
The logical batch is raised to at least the prefix target and recorded per
Case; configured micro-batch values remain model-specific. A 3B 2048-token
capacity pilot must pass before that model enters its formal matrix.

Results group by model, size, quantization, prefix target, actual tokens, path,
hit type, reuse bucket, repeat, and offload class. Empty buckets are N/A. Core
combinations report mean, median, standard deviation, CV, min, max, p50, and
p95; only combinations above 5% core TTFT CV receive Repeat 4/5.
