# Long-prefix workload schema

The generator creates one directory per model and target length. Each directory
contains a prefix manifest, query manifest, deterministic 14-request trace,
model-tokenizer calibration metadata, and generated text files.

The trace order is A Miss, A Full Hit, A 75% Partial, A promotion, A 50%
Partial, A promotion, A 25% Partial, B Miss, B Full Hit, C Miss, D
Miss/eviction, A revisit after eviction, short-prefix Miss, and repeated
short-prefix Miss. The A promotions keep A resident in the two-entry LRU while
each partial entry is admitted. Partial prefixes share exact leading text with
A and diverge afterward. Acceptance uses actual B=64 lookup telemetry, not the
intended text ratio.

Generated model-specific files belong under
`outputs/stage_5_8_multimodel_long_prefix/generated_workloads/` and are not
committed. The stable templates and this schema are committed.
