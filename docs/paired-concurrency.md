# Compare paired concurrency receipts

Use this offline audit to check whether two runs served the same requests
with the same cache reuse before comparing wall throughput.

```sh
cuda-xray ablate compare-concurrency \
  --baseline control-r1.json control-r2.json \
  --candidate candidate-r1.json candidate-r2.json > comparison.json
```

Pair files in repeat order. Use one policy and one suite per invocation.
Tags must be `<policy>_ctrl_rN` and `<policy>_cand_rN`. Both arms must
record the same model ID and explicit greedy sampling (temperature 0,
top_k 1, top_p 1 and a matching integer seed).

* `pl02_matched_conc` pairs cold and warm waves at every recorded level.
  The request pool, token cap, prefix isolation and priming metadata must
  agree. Cold requests must have zero cached tokens.
* `pl02_matched_warm_c32_16x2` pairs 32 requests sharing 16 primed prefixes.
  Slots 0 through 15 repeat in slots 16 through 31. This is a separate
  workload from 32 distinct prompts.

Within each wave the audit joins by slot index, checks request IDs,
rendered input hashes, prompt lengths, raw output IDs, output hashes and
finish reasons, then compares per-request cached and uncached token counts.
Matching totals alone can conceal a cache miss on a different request.
A partially warm wave stays labeled even when both arms match.

Wall throughput equals total completion tokens divided by recorded wave
wall seconds. Each request must fit inside the wave. The audit checks
the reported rate and token totals but cannot independently reconstruct
start and end timestamps or establish build identity. Keep the build pins
alongside the input file hashes in the report.

By default, exit 0 means all request and cache checks passed. Exit 2 with a comparison report indicates
cache mismatches. Inspect `cache_mismatch_slots` and `excluded_pairs`.
Affected pairs have no speedup, and a wave with any exclusion has no
median. For complete waves the reported gain is 100 times the median
of paired candidate/control throughput ratios minus 100. Invalid receipts,
timing or identity failures exit 2 without a comparison report.

## Separate scheduling differences

Each arm records `prefill_launches` from the wave's `prom_delta.graphs.prefill`.
Missing counts stay null, including on fully warm waves. Explicit zero is
valid only with zero uncached tokens. Negative, boolean and non-integer
counts are invalid. Each pair reports `prefill_launch_match` and lists
all cache and launch exclusions in `launch_match_exclusions`.

The original wave median describes cache-matched wall performance across
all schedules. Use the separate `launch_matched` object for comparisons
limited to repeats with equal explicit counts and matching cache use.
It lists included repeats and exclusion counts. Its median uses paired
ratios. Each pooled rate divides total completion tokens by total wall
seconds over that subset. An empty subset has no median or rates.
Equal counts alone cannot establish equal graph widths or causality.

Add `--require-matched-launches` for exit 2 with the full report when
any pair is excluded from that subset. `launch_match_excluded_pairs`
counts affected pairs once, even if several checks fail.
