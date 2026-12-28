# Compare paired c1 decode repeats

Run the offline audit on a directory containing all 24 JSON files.

    cuda-xray ablate compare-decode --receipts ./receipts

The filename pattern is
`paired_{m1,d3}_{ctrl,cand}_r{1,2,3}_{fresh40,disjoint30}.json`.
Each file must carry the matching policy, arm and repeat tag. The suites
are `qual_final_fresh40` and `fresh30_disjoint`. Keep the job and build
records separately. SHA-256 pins identify receipt bytes only.

## Reading the result

Exit 0 means the comparison passed its checks. An empty `confirmed` list
means no metric replicated at 3% or more. Exit 2 reports evidence failures
and withholds all gains. The report retains the original disjoint exclusions
and checks actual request IDs and rendered hashes across panels.

The audit checks ordered workload, model, greedy settings, token cap,
per-request cache counts, exact output IDs and finish reasons across all
arms, modes and repeats. It combines English, German and Chinese chat,
both reasoning categories, and long context with prose. Code and tool JSON
remain separate. Inspect `workload` for panel composition. A repeated
prompt contributes one observation per repeat but remains one unique prompt.

Each ratio divides candidate rate by control rate in the same repeat.
Thresholds use the unrounded median of three ratios independently in
each panel for the same policy, domain and metric. Overall is evaluated
separately. Pooled rates divide summed tokens by summed seconds across
three repeats. They do not determine confirmation.

* Decode excludes one first token per request and uses summed decode time.
* End-to-end counts all completion tokens. Overall uses recorded panel
  wall time, including between-request overhead. Domains use summed
  request times because no separate domain wall clock was recorded.
* M1 counts verification rounds. D3 uses speculative rounds for wall
  milliseconds per round, including zero-output rounds. Both verification
  and decode round denominators are shown for tau and milliseconds per
  round. Tau counts emitted decode tokens including the guaranteed token.
  These are wall timings. The audit makes no GPU-time or quality claim.

## Opt-in Spark ABBA receipts

    cuda-xray ablate compare-decode --receipts ./panel --spark-pairs pins.json

Use one manifest per mode. Replace each placeholder with the full lowercase
SHA-256 of the corresponding file. The file names are
`{panel}_{mode}_{order}_{ctrl,cand}.json`. Set mode to `m1` or `d3`.

```json
{
  "mode": "d3",
  "pairs": [
    {"order":"AB_orig", "panel":"five_domain", "ctrl":"...", "cand":"..."},
    {"order":"AB_orig", "panel":"disjoint20", "ctrl":"...", "cand":"..."},
    {"order":"BA_reord", "panel":"five_domain", "ctrl":"...", "cand":"..."},
    {"order":"BA_reord", "panel":"disjoint20", "ctrl":"...", "cand":"..."}
  ]
}
```

This targets the v4 locked 20-prompt workload (cap 256) and the flat
disjoint20 workload (cap 128), with greedy top-k 1 and seed 42. File pins
and tags identify the supplied comparisons. Retain independent job records
for boot order, model provenance and paging gates.

The audit checks every pair including the extra BA probe, then excludes
that probe from repeat statistics. AB and BA reuse inputs. Cache counts
must agree within each pair. The report lists cache changes between orders
and tests actual cross-panel ID and rendered hash overlap. Launch counts
are diagnostic. Paging is retained even on successful comparisons.

Pooled decode uses the sum of completion tokens minus one per request,
divided by the sum of raw predicted seconds. Median request ratios give
each prompt equal weight. Both ratios are candidate over control.
Verification tau and milliseconds use verification rounds. Speculative
denominators include terminal no-op rounds. The flat panel reports GPU
milliseconds per verification round and the nested panel uses program
rounds. The audit checks both conventions and preserves raw sums.

A confirmation requires the same domain and metric to gain at least 3%
in each order on both panels. Exit 2 withholds confirmation if evidence
is incomplete or inconsistent. Inspect sources and exclusions before
interpreting any individual pair.

## Capped single-pass comparison

    cuda-xray ablate compare-decode --receipts ./runs --capped-pairs pins.json

Use one Stage B pass per policy. Add the optional P3 block to compare
each policy against its earlier build. Keep the original file names and
tags. The two panels have 40 requests capped at 256 tokens and 30 disjoint
requests capped at 128 tokens.

Replace all placeholders with full lowercase SHA-256 values from trusted
run records. Directories are relative to the receipt root.

```json
{
  "stage_b": {
    "directory": "current",
    "core_sha256": "...",
    "sha256": {
      "qual_m1_fresh40_256.json": "...",
      "qual_d3_fresh40_256.json": "...",
      "qual_m1_disjoint30.json": "...",
      "qual_d3_disjoint30.json": "...",
      "qual_job_extended_m1_summary.json": "...",
      "qual_job_extended_d3_summary.json": "..."
    }
  },
  "p3": {
    "directory": "previous",
    "core_sha256": "...",
    "sha256": {
      "p3_m1_fresh40_256.json": "...",
      "p3_d3_fresh40_256.json": "...",
      "p3_m1_disjoint30.json": "...",
      "p3_d3_disjoint30.json": "...",
      "p3_job2_m1_summary.json": "...",
      "p3_job2_d3_summary.json": "..."
    }
  }
}
```

The audit checks each raw summary against the pinned job summary and
reads the core digest from serving telemetry. It never opens model files.
The 30G runtime limit and 32607 MiB peak ceiling apply to these captures.
Host paging remains visible and requires separate assessment.

Decode uses all exact pairs. Launch-matched results use only requests
with equal recorded prefill counts. They include both decode and E2E,
using summed request times for E2E. Missing counts and differences appear
in launch_exclusions. An empty subset yields null. Equal counts alone
cannot establish equal graph widths. The audit reports a single pass,
leaves confirmed empty, and exits 2 on invalid pins or parity failures.

## Short capped ABBA panels

    cuda-xray ablate compare-decode --receipts ./receipts --capped-abba pins.json

Supply full lowercase SHA-256 values from trusted run records in place of
the placeholders. The audit reads the declaration and eight raw slots
directly. It requires no previously computed comparison.

```json
{
  "ctrl_core_sha256": "...",
  "cand_core_sha256": "...",
  "flare_binary_sha256": "...",
  "sha256": {
    "predeclared_panels.json": "...",
    "paired_m1_a1.json": "...",
    "paired_m1_b1.json": "...",
    "paired_m1_b2.json": "...",
    "paired_m1_a2.json": "...",
    "paired_d3_a1.json": "...",
    "paired_d3_b1.json": "...",
    "paired_d3_b2.json": "...",
    "paired_d3_a2.json": "..."
  }
}
```

The audit checks recorded binary and core digests, boot order, readiness,
the 32607 MiB peak limit, device KV residency and priming. Executables
and model files stay unopened. Each timed request must match the pinned
rendered hash, 128 greedy IDs and finish. The two five-domain panels must
have disjoint IDs and rendered hashes. Warmup and prefix priming do not
contribute to timing. Paging and scheduler observations remain visible.

Each panel has 635 decode tokens and 640 completion tokens. Decode uses
summed decode seconds. E2E uses the panel wall clock. AB compares B1/A1
and BA compares B2/A2. The report gives each percentage change and the
median of the two, separately per panel and policy. A mismatch in cache
or prefill launches within a pair fails the comparison with exit 2.
Separate investigations are needed for power, paging and scheduler effects.

To exercise capture-based failure tests, point XRAY_ABBA_RECEIPTS and
XRAY_ABBA_PINS at the receipt directory and manifest. Tests mutate copies
in temporary directories.
