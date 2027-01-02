# CUDA X-Ray Verdicts, Gates, Parity Defaults & External Library Protocol

Authoritative lookup table for verdict tokens, detector flags, exit codes, parity defaults, salvage/variance playbooks, and the optional external kernel library plugin contract. Load this file on demand when diagnosing a specific verdict, flag, exit code, or plugin setting.

---

## 1. Verdict & Detector Flag Dictionary

| Token | Subsystem | Meaning & Required Action |
|---|---|---|
| `SALVAGE_CANDIDATE` | `race`, `tournament`, `ablate`, `graduate`, `diff-test` | Major speedup (`>= +10%` standalone OR `>= +5%` E2E) paired with a parity or KL failure. Preserve the branch behind a toggle, isolate the first-diff boundary, fix, and re-verify before reverting. |
| `CONTROL_VARIANCE_DETECTED` | `ablate`, `graduate` | Repeated baseline controls drift significantly (spread/CV exceeds threshold or overlaps the candidate delta). Do not blindly discard the candidate; pin speculative depth and seed, run replicated interleaved ABBA, and separate `ms_per_round` from `tau`. |
| `LEAN_AUTO_SKIPPED_UNPROVABLE_FP` | `check`, `dev-check`, `lean-proof` | FP circuit breaker fired automatically on an unprovable floating-point approximation kernel (e.g. `ex2.approx`, `rsqrt.approx`). Continue with `diff-test` and runtime parity instead of burning Lean proof budget. |
| `ROOFLINE_STOP` | `inspect` (`next`) | Top-1/2 GEMV or MoE kernel is at `>= 85%` peak DRAM bandwidth. Stops micro-tuning inside that kernel only; does not stop megakernel fusion, Blackwell PDL overlap, drafter work, or prefill dequant-once + cuBLAS. |
| `AMDAHL_SKIP_MICRO` | `inspect` (`next`) | A 2x kernel speedup has a theoretical gain below 3% on the reported `amdahl_gate.basis`. With `kernel_time` this is a GPU-only ranking hint. Only an established application wall duration yields a whole-process estimate. |
| `LOW_SHARE_ROTATE` | `inspect` (`next`) | Soft ROI rotation warning emitted when a kernel's trace share is small relative to remaining structural levers. Consider rotating to higher-share bottlenecks. |
| `ROOF_PRESSURE_ROTATE` | `inspect` (`next`) | Soft ROI rotation warning emitted when a kernel presses hard against memory or compute roofline. Pivot to fusion, PDL overlap, algorithmic change, or drafter efficiency. |
| `SM_UNDERFILL` | `inspect` (`next`) | Grid launches fewer CTAs than `0.85 * sm_count` on a kernel with `>= 5%` trace share or `>= 10 ms` total time. Add split-K, widen batch/tile work, or fuse adjacent work. |
| `MEGA_FUSION_CANDIDATE` | `inspect` (`next`) | Fragmented launch regime (`launches_per_ms > 50`, Blackwell zero-PDL across `>= 500` launches, or `Other` glue `>= 10%` across `>= 500` micro-calls). Pivot to megakernel fusion or PDL overlap. |
| `PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE` | `inspect --prefill` | Prefill trace performs software dequantization inside GEMM/GEMV loops (including `_tc_` kernels) or runs at `< 30%` Tensor Core SOL. Evaluate dequant-once into BF16/FP16 workspace followed by cuBLAS/CUTLASS GEMM. |
| `DRAFTER_AUDIT` | `inspect` (`next`) | Speculative drafter audit triggered (`UNFUSED_DRAFTER` when `> 50` launches/step, `OVERSIZED_DRAFTER` when `> 4.0` bpw or `>= 8%` share, or M1 shortlist check). Inspect drafter fusion and bits-per-weight before tuning target kernels. |
| `NOT_ACTIVE` | `ablate` | `--assert-active <kernel>` found 0 captured executions in the supplied Nsight trace. Confirm the toggle or dispatch path actually exercised the candidate kernel before interpreting timing deltas. |
| `PROVISIONAL_MICRO_ONLY` | `race --graduate`, `graduate` | Candidate beat an `untuned` or `eager` baseline (`--baseline-kind`), or passed `--breaks-fusion`. Not allowed to ship as `GRADUATED` until paired in-graph ablation beats the autotuned production stack. |
| `DECODED_NO_LITMUS_MATCH` | `verify-sync`, `check` | PTX decoded cleanly in Mode A, but 0 Mode B litmus templates matched (`mode_b.all_clean: null`, never falsely `true`). Do not claim formal sync proof; keep full `diff-test` coverage. |
| `NON_DETERMINISTIC_TAU_WARNING` | `ablate analyze` | Modified PTX uses global atomic adds/reductions or `CV(tau)` exceeds `--tau-cv-warn-pct` (default `2.5%`). Separate kernel latency (`ms_per_round`) from speculative acceptance (`tau`). |
| `LEAN_TOOLCHAIN_MISSING` | `check`, `dev-check`, `doctor` | `lean` or `lake` (or pre-built Lachesis Lean project) was not found. Emitted loudly so missing formal checks are never mistaken for a green pass. |
| `EVTCHK_NOT_FOUND` | `check`, `dev-check`, `doctor` | Lachesis `evtchk` binary was not found. Emitted loudly so skipped sync model-checking is never mistaken for a green pass. |

Additional standard verdicts:
- `OVERLAPPED` / `SERIALIZED` / `INCONCLUSIVE`: Metadata-paired PDL timeline overlap verdicts from `inspect --pdl` (`0 us` observed overlap is valid `SERIALIZED`, exit `0`; missing/ambiguous timestamps or pairing fail closed as `INCONCLUSIVE`, exit `2`).
- `CLEAN` / `IMPROVED` / `SPILL_CLUE` / `REGRESSION`: Dual-`ptxas` 13.0/13.1 diff verdicts (`check --ptxas-13-0` / `arch-check --ptxas-diff`); compiler spill divergences are always labeled unconfirmed clues (`confirmed_runtime_spills: false`) pending SASS (`LDL`/`STL`) or `ncu` local-memory confirmation.
- `GO_TO_GPU`: CPU pre-gate (`check` / `dev-check`) passed with zero blockers.
- `FIX_BEFORE_GPU`: CPU pre-gate blocked due to spills, register/spill regression, barrier/sync issue, or cross-arch mismatch.
- `KEEP` / `REVERT`: Standalone `race` outcome when parity passes (or fails below salvage thresholds).
- `GRADUATED` / `BLOCKED_FROM_GRADUATION`: Ship-gate verdict from `graduate` or `race --graduate`.
- `INTERACTION_DETECTED`: `ablate analyze` detected non-additive interaction (`Delta_int > 1.5%`); follow the emitted Stage-2 plan.
- `HEALTHY`: `cuda-xray doctor` confirmed live install parity, all 4 skill roots, and toolchain health.

---

## 2. Exit Code Table

| Exit Code | Meaning | Typical Verdicts / Conditions |
|---:|---|---|
| `0` | Pass / healthy / keep / graduated | `KEEP`, `GO_TO_GPU`, `GRADUATED`, `HEALTHY`, `PORTABLE`, `library status` |
| `1` | Usage or input error | Missing file, invalid CLI flag, malformed JSON, cache miss |
| `2` | Gate failure, salvage, variance, or mismatch | `SALVAGE_CANDIDATE`, `CONTROL_VARIANCE_DETECTED`, `REVERT`, `FIX_BEFORE_GPU`, `BLOCKED_FROM_GRADUATION`, `PROVISIONAL_MICRO_ONLY`, `NOT_ACTIVE`, sync/Lean/diff/drift/fabric/cross-arch failure, unconfigured `cuda-xray library <action>` |
| `3` | Policy or physics pre-gate block | `dossier` saturation/attempt-cap veto, `CROSS_SITE_COLLECTIVE_BLOCKED` |

---

A successful standalone `graduate` needs the winning `--binary`, the full
`--pick-json` report and its original `--diff-receipt`. The receipt binding
gate checks the tested artifact, device and case evidence. It replays the
paired trials from raw iterations across all candidates, including drift
and significance checks. Historical summaries may still produce diagnostic
verdicts. Hashes check consistency without authenticating the producer.

## 3. Parity Modes & Telemetry Fields

`--parity-mode` controls acceptance across `race`, `race --graduate`, `diff-test`, `ablate`, and `graduate`:

- **`--parity-mode kl_tol` (default):** Standard mode for FP16, BF16, FP8, and Tensor Core inference. Accepts candidates when outputs are finite (zero NaN, Inf, or poison canary hits) and KL divergence satisfies `kl_delta <= --max-kl` (default `0.001`).
- **`--parity-mode bit_exact` (opt-in):** Strict bitwise equality (`max_kl = 0.0`, `atol = 0.0`, `rtol = 0.0`). Use for integer, layout, index, routing, or exact transform kernels.

For a summary-only `race` or tournament, the [runner contract](RUNNER_CONTRACT.md#summary-only-race-and-tournament-runners) also requires measured error, a zero nonfinite count and the existing absolute tolerance check.

Telemetry fields for full comparisons include
- `bitwise_match` (boolean)
- `max_abs_diff` / `max_abs`
- `max_rel_diff` / `max_rel`
- `rel_l2` and `cos`
- `kl_delta` / `kl_divergence` and `max_kl`
- `top1_match` (when logits/softmax are evaluated)

---

## 4. Salvage Playbook (`SALVAGE_CANDIDATE`)

When a candidate delivers `>= +10%` standalone speedup OR `>= +5%` E2E speedup but fails parity or KL:
1. **Do not flat-revert.** Preserve the winning code path on a branch or behind a runtime toggle (`ablate emit-toggle-header`).
2. **Reproduce minimally.** Capture the failing shape or prompt under deterministic seed / fixed speculative depth.
3. **Isolate the first-diff boundary.** Check layer-by-layer activations, token position, KV-cache writeback, odd tail masks (`M=1,3,15,17`, non-power-of-2 `N`), and dispatch/bucket boundary switching.
4. **Fix and re-gate.** Run `cuda-xray check`, re-verify parity under `kl_tol` (or `bit_exact` for integer/index ops), and only graduate once clean.
5. **Log reusable traps.** If an external kernel library is configured, record the failure signature with `cuda-xray library record-trap`.

---

## 5. Control-Variance Playbook (`CONTROL_VARIANCE_DETECTED`)

When baseline controls self-drift across repeated runs (CV/spread threshold exceeded or control range overlaps the candidate delta):
1. **Do not blindly discard the candidate.** A zero-KL change masked by control drift is unmeasured, not proven slower.
2. **Freeze nondeterminism.** Pin speculative decoding depth, random seed, warm-up count, and server state.
3. **Separate latency from acceptance.** Track `{ms_per_round, tau, tok_s, wall_agg}` separately; watch for `NON_DETERMINISTIC_TAU_WARNING` on atomic reductions.
4. **Replicate interleaved ABBA.** Run paired interleaved ABBA slots with cold-L2 eviction and clock-drift telemetry (`pick` or `ablate run --replicates 2`).

---

## 6. Standing Methodology Contracts & Toolchain Checks

Key tokens enforced across `cuda-xray` methodology checks (`scripts/backtest_hy41_methodology.py` and `doctor`):
- Parity modes: `kl_tol`, `bit_exact`
- Triage verdicts: `SALVAGE_CANDIDATE`, `CONTROL_VARIANCE_DETECTED`
- Multi-change batch workflow: `split-plan`, `emit-toggle-header`, `ablate`
- Formal CPU gates and health: `lean-proof`, `LEAN_AUTO_SKIPPED_UNPROVABLE_FP`, `doctor`

Always verify GB10 (`sm_121a`) kernels with CUDA 13.0 `ptxas -v` (CUDA 13.1 can mask 4-32 B local-memory spills). Verify install parity, all 4 skill roots, and Lean 4 + Lachesis `evtchk` availability on every new host using `CUDA_VISIBLE_DEVICES="" cuda-xray doctor --repo-dir . --json`.

---

## 7. Optional External Kernel Library Plugin Protocol

`cuda-xray` is 100% standalone and silent when no external kernel library plugin is configured: zero subprocess calls, zero directory scans, and zero extra output in `inspect`, `check`, `race`, or `ablate`.

### Configuration Lookup Order

1. Environment variables:
   - `CUDA_XRAY_KLIB_BIN`: path to plugin executable (required to enable via env)
   - `CUDA_XRAY_KLIB_ROOT`: optional data/catalog root forwarded automatically as `--root <dir>`
   - `CUDA_XRAY_KLIB_WRITEBACK`: optional boolean (`1`/`true`/`yes`/`on`), default `false`
2. Local user config file `~/.config/cuda-xray/klib.json`:
   ```json
   {
     "bin": "/path/to/plugin-cli",
     "root": "/path/to/library-root",
     "writeback": false
   }
   ```
   `CUDA_XRAY_KLIB_WRITEBACK` overrides the file's `writeback` field when explicitly set.

### `cuda-xray library` Subcommands

All subcommands strip GPU visibility (`CUDA_VISIBLE_DEVICES=""`) and inject `--root <cfg.root>` automatically when configured. Except for `status` (always exit `0`), invoking any action subcommand while unconfigured exits with code `2`.

- `cuda-xray library status [--json]` -- inspect active configuration (`configured`, `bin`, `root`, `writeback`).
- `cuda-xray library match [--backend B] [--arch A] [--op O] [--quant Q] [--m M] [--phase P] [--query S] [--public-safe] [--top N] [--json]` -- search donors matching the active op/arch/quant.
- `cuda-xray library show <kernel_id> [--json]` -- show compact metadata card for a donor kernel.
- `cuda-xray library export <kernel_id> --out <dir> [--with-bench] [--public-safe] [--json]` -- copy donor source (and optional benchmark harness) with provenance header.
- `cuda-xray library promote <new_id> --source <file> --arch <arch> --op-family <op> [--bench-file <file>] [--abi <text>] [--regs <n>] [--json]` -- forwards to plugin `promote-winner` to contribute a brand-new graduated kernel.
- `cuda-xray library record-trap <trap_id> --arch <arch> --op <op> --symptom <text> --why <text> [--related <id>] [--json]` -- forwards to plugin `record-trap` to log reusable spill, sync, compiler, or parity traps.

### Automatic Fail-Open Hooks & `--public-safe` Invariant

- **`inspect` (read-only lookup):** Queries donors with a hard 2-second timeout strictly for `PRIORITY: HIGH` bottlenecks (never on `AMDAHL_SKIP_MICRO` or Tier 3 flag sweeps; on `ROOFLINE_STOP` only for `fusion`/`megakernel`/`pdl`). Fails open silently on missing binary, timeout, bad JSON, or nonzero exit.
- **Opt-in write-back (`writeback: true` only):**
  - Executed `race --tournament` (with optional `--donor-map <map.json>`) calls plugin `ingest-tournament`.
  - `ablate analyze` (with pairwise interactions and optional `--donor-map <map.json>`) calls plugin `ingest-ablate`.
  - `race --graduate --donor-id <id>` calls plugin `record-receipt`.
- **CLI tips (emitted only when configured):** Pull hint on `inspect` hits, promote hint on `GRADUATED` without `--donor-id`, and trap-logging hint on `FIX_BEFORE_GPU` / `SALVAGE_CANDIDATE` / parity or spill failures.
- **`--public-safe` invariant:** Always pass `--public-safe` to `library match` and `library export` when working inside public repositories so non-exportable or proprietary donor code is refused cleanly.
