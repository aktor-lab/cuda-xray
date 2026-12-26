# Audit mixed prefill timing

Run one comparison per decode mode on two five-domain JSON receipts.
Use this diagnostic when the full panel and cold trials point in different
directions. Separate jobs cannot establish a controlled speedup.

```sh
cuda-xray ablate compare-mixed-prefill \
  --baseline baseline.json --candidate candidate.json > mixed.json
```

The report matches unique prompt IDs across arms and records both zero-based
positions. It requires the same rendered input hash, prompt length, domain,
raw output tokens and finish reason. It checks explicit greedy settings,
model, token cap and whether the panel recorded speculative rounds.
Confirm exact draft depth, scheduler, build pins and calibration separately.

For each arm, divide the sum of prompt tokens minus cached tokens by the
sum of prompt_ms in seconds. This reproduces the harness using its rounded
row times. The audit checks those times against the nested timings and
checks the panel rate to its reported two decimals. The measurement covers
prompt processing. It excludes decode and does not measure wall TTFT.

* all_rows includes every prompt, even when launch counts differ.
* cohorts separates cold, cached and cache-count mismatches, then splits
  each by prefill launch-count agreement. A matched count cannot establish
  matching graph widths or kernel activation.
* rate_change_pct appears only for cache and launch matched groups with
  nonzero uncached work. excluded_from_rate_comparison lists all IDs with
  mismatched conditions. Each row gives the reasons.
* Paired arrays list baseline first. cohort_time_share_pct shows how much
  of each arm's cohort time the row consumed. cohort_time_change_pp is
  100 times the row's candidate minus baseline time divided by total
  baseline cohort time. These signed contributions sum to the cohort's
  percent change in time. No timing outlier is trimmed.

Exit 0 means the audit completed, including any exclusions. Exit 2 rejects
invalid inputs or failed identity checks. Keep the source files with the
report and use controlled repeats before attributing any change.

## Compare ordered graph widths in profiled replays

When both arms have Nsight attribution JSON, supply the two matching
instrumented replay files and their traces together.

```sh
cuda-xray ablate compare-mixed-prefill \
  --baseline replay_a.json --candidate replay_b.json \
  --baseline-trace attr_a.json --candidate-trace attr_b.json
```

The trace must name its replay file and match its arm label, order mode,
panel positions, prompt IDs, domains, prompt and cache counts, start times
and prompt timings. The audit checks every attributed launch against the
ordered raw graph list by index, correlation ID and graph width, including
warmup and probes. Each trace reports a file hash and separate total and
panel launch counts. Missing or inconsistent evidence exits 2.

Each row lists both ordered `width_sequences`. For equal counts the cohort
suffix becomes `matched_widths` or `changed_widths`. A different width
or order excludes the pair from rate comparison even when both counts
are one. Rows with unequal counts retain the `changed_launches` suffix.
The resulting rates are profiled diagnostics only. A matching sequence
does not prove kernel activation or identify a scheduler decision.
Never attach a separate profiling run to uninstrumented timing rows.
Without traces the original count-only report is unchanged.
