# Cache stress workload schema

The generator writes tokenizer-calibrated prefix files, a prefix manifest, a
query manifest, a formal request trace, a short warmup trace, and metadata.
Metadata records the explicit deterministic seed, scenario, request count,
cache budget, actual token lengths, expected hit distribution, and a SHA-256
over every generated workload input. Model-specific generated files belong in
`outputs/` and are not committed.

The three fixed scenarios are `hotset` (200 requests, six entries), `churn`
(300 requests, one entry), and `boundary` (100 requests, two entries). A trace
line is `prefix_id<TAB>query_id`; comments begin with `#`.
