---
name: cuda-xray
description: >-
  Make local AI, inference engines, distributed RoCEv2/NCCL workloads, and CUDA
  kernels run faster on NVIDIA GPUs (sm_86, sm_89, sm_120/120a, sm_121/121a).
  4-verb agent loop (inspect -> check -> race [--graduate] -> ablate) with
  batched multi-change PB/factorial screening across all tiers, kl_tol parity
  default, SALVAGE_CANDIDATE triage, CONTROL_VARIANCE_DETECTED guard, Lean 4 +
  Lachesis pre-GPU gate, Kernel Vault pre-flight, and cuda-xray doctor.
---

# CUDA X-Ray: 4-Verb Agent Kernel Optimizer

Use `cuda-xray` (on `$PATH`, or [`./scripts/cuda-xray`](./scripts/cuda-xray)). Supported GPUs: **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell (`sm_120`/`120a`, live-verified on RTX PRO 6000 Blackwell)**, **GB10 (`sm_121`/`121a`)** across **111 SKUs** (`sm_80`/`sm_90`/`sm_100`/`sm_103`/`sm_75` fail closed).

**Anti-Checklist Rule:** Do **NOT** run 10+ subcommands as a ritual checklist. Run `doctor` on a new host, run **Kernel Vault pre-flight**, follow the **4-Verb Default Loop** (batched multi-change screening when `>= 2` high-ROI bottlenecks or `>= 3` orthogonal edits exist), and open `references/` **ONLY** when triggered.

- **Single-device default:** Optimize `TP=1` on 1 GPU (`parallel-plan`); shard (`TP`/`PP`) ONLY on VRAM overflow or multi-GPU latency.
- **Cross-model reuse first / Kernel Vault pre-flight (REQUIRED before coding a new kernel):** Run `cuda-xray vault match --arch <sm_120a|sm_121a> --ops <csv> --engine <hyperflare|basalt|tensorfold>`. Never port RTX 32-bit `tiled4` verbatim to GB10 (`sm_121a`); verify GB10 `sm_121a` on CUDA 13.0 `ptxas -v` (CUDA 13.1 can hide 4-32 B spills).
- **Batched multi-change screening (ALL tiers, NOT Tier 3 only):** With `>= 2` high-ROI bottlenecks OR `>= 3` orthogonal candidates on **Tier 0/1/2/3**, bundle edits behind toggles (`split-plan` + `ablate emit-toggle-header`), run CPU pre-gate (`check` + `lean-proof`), and screen on a warm server via `ablate --design factorial|pb|pb-foldover|loo` + 1-pass `attribute-nsys` (`inspect --baseline ... --merged ...`). Reserve single-kernel `check -> race` for single-bottleneck traces.
- **KL-tolerance parity default (`--parity-mode kl_tol|bit_exact`):** Default for FP16/BF16/Tensor Core inference is `kl_tol` (`max_kl = 0.001`, finite/non-NaN/non-Inf/non-poison + tolerance); `bitwise_match`, `max_abs_diff`, `max_rel_diff`, and `kl_delta` are telemetry, NEVER a hard reject. Opt into `--parity-mode bit_exact` for integer/layout/index transforms.
- **Salvage-first (`SALVAGE_CANDIDATE`):** Major speedup (`>= +10%` standalone OR `>= +5%` E2E) with parity/KL failure emits `SALVAGE_CANDIDATE`: preserve the branch behind a toggle, isolate the first-diff layer/token/KV-cache/dispatch boundary, fix, and re-verify before reverting.
- **Control variance (`CONTROL_VARIANCE_DETECTED`):** If repeated baseline controls drift significantly (overlapping candidate delta or exceeding CV/spread threshold), do NOT blindly discard; pin speculative depth / fixed seed, run replicated ABBA, and separate `ms_per_round` from `tau`.
- **Amdahl Gate (`<3.0%` 2x), 2-Tier Verification & Hard Roofline-Stop:** Skip GPU micro-runs on `PRIORITY: AMDAHL_SKIP_MICRO`. Keep explore rounds `<=45 min`; `ROOFLINE_STOP` (`>=85%` BW on top-1/2 GEMV/MoE) stops micro-tuning on that kernel, NOT megakernel fusion, Blackwell PDL overlap, drafter work, or prefill dequant-once+cuBLAS. **1 Worker per GPU.**

---

## Pre-Flight: `doctor` & `vault`

Verify install parity, all 4 skill roots, and Lean 4 + Lachesis `evtchk` health before a campaign, then query the offline Kernel Vault (`measured_gpu` ranks above `cpu_verified_only`).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray doctor --repo-dir . --json
CUDA_VISIBLE_DEVICES="" cuda-xray vault match --arch sm_121a --ops moe,exl3 --engine hyperflare --top 5 --json
CUDA_VISIBLE_DEVICES="" cuda-xray vault list --arch sm_120a --engine basalt --status measured_gpu
CUDA_VISIBLE_DEVICES="" cuda-xray vault show rosetta-xfer-11 --json
```

---

## The 4-Verb Default Loop (Start Here)

### Verb 1: `inspect` -- Profiling, Blind-Spot Detectors & Batched Coach

Supports `--decode-only` (strips prefill bursts), `--prefill` (TC SOL + dequant-once + `SM_UNDERFILL`), `--all-phases`, and 1-pass `attribute-nsys` (`--baseline ... --merged ... --edited-kernels ...`). Prints `RECOMMENDED_NEXT_COMMAND` (batched screening when `>= 2` high-ROI bottlenecks or `>= 3` orthogonal candidates exist).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray inspect decode.sqlite --decode-only \
  --drafter-regex 'dfly|dflash' --drafter-bpw 6.0 --drafter-launches 120 \
  --state-file .cuda-xray/session_state.json --out next.json
CUDA_VISIBLE_DEVICES="" cuda-xray inspect prefill.sqlite --prefill \
  --prefill-tokens 2048 --active-params-b 20.0 --json
CUDA_VISIBLE_DEVICES="" cuda-xray inspect --baseline base.sqlite --merged merged.sqlite \
  --edited-kernels k1,k2 --decode-only --json
```

- **4-Tier Ladder:**
  - **TIER 0 (LAUNCH / FUSION / PDL):** Idle bubbles, host syncs, ungraphed loops, OR fragmented in-graph decode (`launches_per_ms > 50`, Blackwell zero-PDL with `>= 500` launches, or `Other` glue `>= 10%` across `>= 500` micro-calls) -> `vault match` + megakernel/PDL fusion.
  - **TIER 1 (MEMORY / L2 ROOFLINE):** BW/L2-bound GEMV/attention -> 128b/256b loads, `L2::evict_first`/`evict_last`, native `cvt`/MMA.
  - **TIER 2 (COMPUTE / SPILLS / OCCUPANCY):** `lmem > 0` spills, reg/SMEM cliffs, `SM_UNDERFILL` (`0 < grid_ctas < 0.85 * sm_count`).
  - **TIER 3 (KNOBS / FLAGS):** Allowed ONLY when no Tier 0/1/2 bottleneck dominates (`STOP_SWEEPING_KNOBS` -> Verb 4 `ablate`).
- **Blind-Spot Detectors:** `MEGA_FUSION_CANDIDATE` (`>50` launches/ms or zero PDL), `PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE` (software-dequant prefill incl. `_tc_` or TC SOL `<30%`), `SM_UNDERFILL` (`<0.85 * sm_count` at `>=5%` share or `>=10 ms`), `DRAFTER_AUDIT` (`UNFUSED_DRAFTER >50` launches, `OVERSIZED_DRAFTER >4.0` bpw or `>=8%` share, M1 shortlist).
- **Amdahl & Soft ROI Rotation:** `PRIORITY: HIGH`, `PRIORITY: AMDAHL_SKIP_MICRO`, `PRIORITY: LOW_SHARE_ROTATE`, `PRIORITY: ROOF_PRESSURE_ROTATE`.

### Verb 2: `check` -- `<0.5s` Cached CPU Pre-Gate (`dev-check` + `verify-sync` + `lean-proof` + `arch-check`)

Run on CPU after every edit before touching a GPU (prefer exact `<0.5s` cached `check` over `surrogate score`). Checks spills/baseline diffs, predicated `@p bar.sync` / divergent `__syncthreads()`, Lachesis `verify-sync` (`verify_sync_gate`), pre-GPU `lean-proof` eligibility on provable sync/OOB/indexing/exactness kernels (with FP circuit-breaker auto-skip `LEAN_AUTO_SKIPPED_UNPROVABLE_FP` on unprovable FP approx kernels), and optional `--target-arch`. Missing `lean`/`lake`/`evtchk` emits loud `LEAN_TOOLCHAIN_MISSING` / `EVTCHK_NOT_FOUND` warnings (never silent green).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_120a --entry my_kernel \
  --baseline prev_check.json --state-file .cuda-xray/session_state.json --nvcc-flag "-O3"
CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof gate --cu kernel.cu --arch sm_120a --entry my_kernel --graduation --json
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_120a --target-arch sm_121a --entry my_kernel
```

### Verb 3: `race` -- Single-Bottleneck Inner Loop & One-Command `--graduate`

Use for single-bottleneck kernels (`<2` high-ROI bottlenecks). Defaults to `--parity-mode kl_tol --max-kl 0.001`; emits `SALVAGE_CANDIDATE` instead of flat `REVERT` when a parity-failing candidate achieves `>= +10%` standalone speedup.

```bash
cuda-xray race --scaffold my_kernel --out bench_base.cu
cuda-xray race --baseline bench_base.cu --candidate bench_cand.cu --arch sm_120a --entry my_kernel \
  --parity-mode kl_tol --shapes "M=1,N=4096;M=4,N=4096"
cuda-xray race --graduate --baseline bench_base.cu --candidate bench_cand.cu --entry my_kernel \
  --arch sm_120a --parity-mode kl_tol --max-kl 0.001 --baseline-kind autotuned --out grad_receipt.json
```

### Verb 4: `ablate` -- Batched Multi-Change Warm-Server Screening & Paired Comparators

Auto-choose `factorial` (2-3 factors), `pb`/`pb-foldover` (`>=4` factors), `loo` (verification). Tracks paired `{ms_per_round, tau, tok_s, wall_agg}`, `NON_DETERMINISTIC_TAU_WARNING`, `CONTROL_VARIANCE_DETECTED`, `SALVAGE_CANDIDATE`, and paired comparators (`compare-prefill`, `compare-decode`, `compare-concurrency`, `compare-mixed-prefill`).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray split-plan --trace base.sqlite --max-workers 4 --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate emit-toggle-header --lang cpp --toggles a,b,c,d --out xray_exp_toggles.h
CUDA_VISIBLE_DEVICES="" cuda-xray ablate plan --toggles a,b,c,d --design pb --out plan.json --json
cuda-xray ablate run --plan plan.json --server-cmd './engine --serve --port 8080' \
  --server-ready-url http://127.0.0.1:8080/health --probe-cmd './probe {exp_flags}' --replicates 2 --out results.json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate analyze --results results.json --parity-mode kl_tol \
  --ptx cand.ptx --assert-active my_kernel --nsys-sqlite trace.sqlite --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate compare-prefill --baseline base.json --candidate cand.json --long-context
CUDA_VISIBLE_DEVICES="" cuda-xray ablate compare-decode --receipts ./receipts [--capped-abba PINS.json | --capped-pairs PINS.json | --spark-pairs PINS.json]
CUDA_VISIBLE_DEVICES="" cuda-xray ablate compare-concurrency --baseline b1.json --candidate c1.json --cache-mode warm --require-matched-launches
```

---

## Incremental Relink & Specialist References (Run ONLY When Triggered)

- **Batched relink (CMake/Ninja, Zig, Make, Meson):** `CUDA_VISIBLE_DEVICES="" cuda-xray build-fast --build-dir build --tu src/kernels/foo.cu --plan --json`
- **Specialist references:**
  - [`references/WORKFLOWS.md`](./references/WORKFLOWS.md) -- Engine profiling, `nsys`/`ncu`, WSL2, capture/replay.
  - [`references/LACHESIS.md`](./references/LACHESIS.md) -- CPU-only `verify-sync --from-ptx`, `evtchk` & `lean-proof`.
  - [`references/PLAYBOOK.md`](./references/PLAYBOOK.md) -- Occupancy cliffs, stall menu, `dossier` (`--json-out dossier.json`), `ERR_NVGPUCTRPERM`.
  - [`references/RUNNER_CONTRACT.md`](./references/RUNNER_CONTRACT.md) -- `--grad-mode`, `diff_spec.json`, wall receipts, telemetry.
  - [`references/DISTRIBUTED.md`](./references/DISTRIBUTED.md) -- `fabric-info`, `comm-bench`, `analyze-comm`, `fleet`, RoCEv2/NCCL.
  - [`references/multi_gpu_tp_pp.md`](./references/multi_gpu_tp_pp.md) -- `topo-info`, `parallel-plan`, single-host `analyze-comm`, TP/PP/EP.
  - [`references/PORTABILITY.md`](./references/PORTABILITY.md) -- `arch-check` (`sm_120a`/`sm_121a`, host ELF ISA, GB10 UMA).

---

## Exit Codes & Honest Verification Rules

| Code | Meaning |
|---:|---|
| `0` | `KEEP` / `GO_TO_GPU` / `GRADUATED` / `HEALTHY` / pass |
| `1` | Usage, missing file, invalid input, or cache miss |
| `2` | `SALVAGE_CANDIDATE` / `CONTROL_VARIANCE_DETECTED` / `REVERT` / `FIX_BEFORE_GPU` / `BLOCKED_FROM_GRADUATION` / `DRIFT_OR_MISSING_TOOLCHAIN` / sync/Lean/diff/drift fail |
| `3` | Policy or physics pre-gate block (`dossier` veto or `CROSS_SITE_COLLECTIVE_BLOCKED`) |

1. **No false greens:** `DECODED_NO_LITMUS_MATCH` is not sync-proved; `cpu_verified_only` vault entries have zero live GPU receipts; never skip `diff-test` or `fuzz-spec`; missing `lean`/`evtchk` always emits loud warnings.
2. **Surgical `nsys` cadence:** Capture `2-3` traces per sprint (`baseline`, `mid-sprint`, `final attribution`), not after every edit.
