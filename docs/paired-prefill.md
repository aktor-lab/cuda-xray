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
