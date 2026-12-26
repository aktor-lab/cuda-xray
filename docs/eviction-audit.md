# Check L2 eviction before graduation

A large scrub buffer can evict prior weights while leaving dirty lines in
L2. The next kernel may pay for that writeback. A streaming candidate can
then appear faster solely because it avoids allocation. Check the eviction
method alongside the byte counts before trusting a cold timing.

## Audit an existing receipt offline

```sh
cuda-xray race --audit-eviction pick.json
cuda-xray race --audit-eviction screen.json --min-gain-pct 3
```

The first form reads a full pick receipt. It checks all timed slots against
the palindromic schedule, device L2 size and reported flush volume. Every
slot must report l2_eviction_method as clean_read. A dirty_write slot,
mixed methods, missing evidence or incomplete schedule fails the audit.
Size verification alone (cold_l2_verified) cannot establish clean reads.
The method is a runner declaration. Verify the runner source independently.

The second form accepts a paired diagnostic screen with a variants object.
Each variant needs parity_ok true and a shapes object. Each shape needs
zero bit_diff_bf16 and bit_diff_f16, plus positive base_us and cand_us
for cold_single_dirty, cold_single_clean and cold_ring_clean. The audit
recomputes gains from times. A dirty gain meeting the threshold is
unconfirmed if either clean control falls short. The default is 3 percent.
Exit 2 indicates unconfirmed results or invalid evidence. Exit 0 means the
audit passed. A screen cannot qualify a winner or establish a cause.

## Enforce clean evidence

Add `--require-clean-eviction` to `graduate` or `race --graduate` to
block graduation unless the raw pick passes. Without the option, a failed
audit is a warning for compatibility. The audit runs before graduation,
after measurement. It does not change picker cache policy.

The bundled native runners and newly generated benchmark and tournament
scaffolds use writes and report dirty_write. They cannot pass strict mode.
Existing binaries without tags remain unknown. For a clean run use a
runner that actually reads the eviction buffer without rewriting it before
each timed iteration, consumes the read result, orders eviction before the
start event, and reports clean_read in every timed JSON record. Keep the
same eviction setup across arms. Never relabel a historical receipt.
