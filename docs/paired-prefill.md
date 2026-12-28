# Compare cold prefill latency

Run this offline after collecting two ordered cold ladders.

```sh
cuda-xray ablate compare-prefill --baseline base.json --candidate candidate.json
```

The command emits JSON on success and exits 2 on invalid or mismatched evidence.
Each input must have passed its source checks, with explicit greedy settings
(temperature 0 and top_k 1) and a nonempty prefill_ladder. See
tests/test_paired_prefill.py for the input schema.

Within each target width, trials must match in order on rendered input hash,
prefill launch count, raw output tokens and finish reason. Use distinct inputs
and zero cache hits. The command recomputes median TTFT in milliseconds per
arm from the trials. A change from 10 ms to 8 ms is a 20% latency reduction
and a 1.25x speedup. Negative reduction means a slowdown.

Matching launch counts alone cannot establish equal graph widths or kernel
activation. Check trace evidence separately. Compare disjoint confirmation
sets separately and retain failed runs, including cache misses.

## Inspect an excluded width

A trial failure excludes its entire target width. The CLI still exits 2
with `ok: false`. Read `width_errors` for the target, trial and reason.
Only independently valid targets receive timings in `widths`. A 69-token
request labeled 64 is excluded without relabeling or dropping individual
trials. Duplicate cold inputs invalidate every affected width in either arm.

Partial reports retain both file SHA-256 digests and ordered rendered
hashes by width for each arm. Invalid rendered hashes appear as null.
A failed source verdict, invalid ladder structure, unmatched target sets
or different sampling settings still invalidates the entire comparison.
Python callers can request this diagnostic report with
`report_width_errors=True`. The default raises on validation errors.

## Audit long-context requests

Add `--long-context` to audit three single observations alongside the ladder.
The default output stays unchanged. Each entry in `long_context.cases`
retains both arms, scheduler reasons and exclusions. Positive
`ttft_change_pct` and `wall_change_pct` mean increased time, calculated
as 100 times (candidate / baseline minus one) for each metric.

* `split_cold` requires zero cached tokens and multiple prefill launches.
* `split_warm_same` requires exact cold input, output and finish replay,
  full cache reuse, restore and resume. A missing sparse prefill counter
  counts as zero only with matching usage, timing and captured zero
  prefill-token evidence. The report marks this inference.
* `long_cached_suffix` requires a distinct rendered request, at least
  4096 reused tokens within the common prefix, a restore and positive
  uncached tokens and prefill launches.

Each comparison requires equal rendered hashes, token counts, cache use,
raw generated IDs, finish reasons and prefill launch counts across arms.
A timing refresh in just one arm excludes the pair. Other scheduler
differences remain visible. Missing cases and invalid evidence also give
exit 2. Independent cases survive a trial-level ladder failure. Compare
individual observations separately from replicated measurements. The
audit establishes neither graph widths nor kernel attribution.
