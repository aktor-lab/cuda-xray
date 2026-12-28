---
name: cuda-xray
description: >-
  Make local AI, inference engines, distributed RoCEv2/NCCL workloads, and CUDA
  kernels run faster on NVIDIA GPUs (sm_86, sm_89, sm_120/120a, sm_121/121a).
  v0.6.2 4-verb agent loop (inspect -> check -> race [--graduate] -> ablate)
  with offline Kernel Vault pre-flight, Amdahl E2E <3% gate, TIER_0 launch/fusion/PDL
  detection, prefill dequant-once + SM_UNDERFILL, DRAFTER_AUDIT, and paired ablate comparators.
---

# CUDA X-Ray v0.6.2: 4-Verb Agent Kernel Optimizer

Use `cuda-xray` (on `$PATH`, or [`./scripts/cuda-xray`](./scripts/cuda-xray)). Supported GPUs: **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell (`sm_120`/`120a`, live-verified on RTX PRO 6000 Blackwell)**, **GB10 (`sm_121`/`121a`)** across **111 SKUs** (`sm_80`/`sm_90`/`sm_100`/`sm_103`/`sm_75` fail closed).

**Anti-Checklist Rule:** Do **NOT** run 10+ subcommands as a ritual checklist. Run **Kernel Vault pre-flight**, follow the **4-Verb Default Loop**, and use `references/` **ONLY** when triggered.

- **Single-device default:** Optimize `TP=1` on 1 GPU (`parallel-plan`); shard (`TP`/`PP`) ONLY on VRAM overflow or explicit multi-GPU latency.
- **Cross-model reuse first / Kernel Vault pre-flight (REQUIRED before coding any new kernel):** Run `cuda-xray vault match --arch <sm_120a|sm_121a> --ops <csv> --engine <hyperflare|basalt|tensorfold>` to reuse proven donors and anti-patterns. Never port RTX 32-bit `tiled4` verbatim to GB10 (`sm_121a`), and confirm GB10 `sm_121a` kernels on Spark CUDA 13.0 `ptxas -v` (CUDA 13.1 can hide 4-32 B spills).
- **Amdahl E2E Gate (`<3.0%` 2x ceiling):** Skip standalone GPU micro-runs on `PRIORITY: AMDAHL_SKIP_MICRO` (`max_e2e_gain_2x_pct < 3.0%`, share `< ~5.83%`). Pivot to **megakernel fusion**, **PDL overlap**, **speculative `tau` / drafter optimization**, or **PCIe offload staging**.
- **Ban manual `>3`-point E2E knob sweeps:** Use warm-server `cuda-xray ablate --design auto`.
- **Prefer `<0.5s` exact `check` over `surrogate score`:** Exact cached `check` reads real `ptxas -v` register/spill/SMEM counts and skips full-TU SASS by default.
- **2-Tier Verification & Hard Roofline-Stop (with Non-Veto Guard):** Keep explore rounds `<=45 min`; reserve full matrices and 8-slot ABBA for ship milestones or `>= +5%` wins. `ROOFLINE_STOP` (`>=85%` BW on top-1/top-2 GEMV/MoE) stops register/split-K micro-tuning on that kernel, but does **NOT** veto megakernel fusion, Blackwell PDL overlap, drafter optimization, or prefill dequant-once+cuBLAS levers when `launches_per_ms > 50`, `Other` glue `>= 10%`, or Blackwell `pdl_overlap_kernels_detected == 0`.
- **1 Worker per GPU:** Never stack multiple GPU optimization workers behind the same device.

---

## Pre-Flight: `vault` -- Offline Proven Kernel & Megakernel Vault

Query the offline vault (`experience.jsonl` + Rosetta Stone + Evo Factory manifests) before authoring new kernels. `measured_gpu` donors rank above `cpu_verified_only` manifests (never treat `cpu_verified_only` as GPU-measured until live clean-eviction ABBA passes).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray vault match --arch sm_121a --ops moe,exl3 --engine hyperflare --top 5 --json
CUDA_VISIBLE_DEVICES="" cuda-xray vault list --arch sm_120a --engine basalt --status measured_gpu
CUDA_VISIBLE_DEVICES="" cuda-xray vault show rosetta-xfer-11 --json
CUDA_VISIBLE_DEVICES="" cuda-xray vault sync-index --json
```

---

## The 4-Verb Default Loop (Start Here)

### Verb 1: `inspect` -- Decode/Prefill Profiling, Blind-Spot Detectors & Coach

Supports `--decode-only` (strips prefill bursts), `--prefill` (preserves prefill bursts for TC SOL & dequant-once audit), and `--all-phases` (full trace). Computes Blackwell PDL-corrected critical-path time, phase breakdown (`Draft / Verify / Rollback / Attention / MoE-Linear / Other / Host-Gap`), packed CUDA-graph drafter attribution, Amdahl E2E Gate, and prints `RECOMMENDED_NEXT_COMMAND`.

```bash
# Decode (fragmented launch-wall / PDL / packed-graph drafter audit)
CUDA_VISIBLE_DEVICES="" cuda-xray inspect decode.sqlite --decode-only \
  --drafter-regex 'dfly|dflash' --drafter-bpw 6.0 --drafter-launches 120 \
  --state-file .cuda-xray/session_state.json --out next.json

# Prefill (no burst stripping; TC SOL + dequant-once + SM underfill)
CUDA_VISIBLE_DEVICES="" cuda-xray inspect prefill.sqlite --prefill \
  --prefill-tokens 2048 --active-params-b 20.0 --json

# All phases or 1-pass baseline vs merged attribution
CUDA_VISIBLE_DEVICES="" cuda-xray inspect trace.sqlite --all-phases
CUDA_VISIBLE_DEVICES="" cuda-xray inspect --baseline base.sqlite --merged merged.sqlite \
  --edited-kernels k1,k2 --decode-only --json
```

- **4-Tier Bottleneck Ladder:**
  - **TIER 0 (LAUNCH / FUSION / PDL):** Idle bubbles, host syncs, ungraphed loops, OR fragmented in-graph decode (`launches_per_ms > 50`, Blackwell `pdl_overlap_kernels_detected == 0` with `>= 500` repeated-layer launches, or `Other` glue `>= 10%` across `>= 500` micro-calls). Never falls through to TIER 3; coach emits megakernel fusion + PDL + `cuda-xray vault match`.
  - **TIER 1 (MEMORY / L2 ROOFLINE):** BW/L2-bound GEMV/attention -> 128b/256b loads, `L2::evict_first`/`evict_last`, native `cvt`/MMA.
  - **TIER 2 (COMPUTE / SPILLS / OCCUPANCY):** `lmem > 0` spills, reg/SMEM cliffs, `SM_UNDERFILL` (`0 < grid_ctas < 0.85 * sm_count`).
  - **TIER 3 (KNOBS / FLAGS):** Allowed ONLY when no Tier 0/1/2 bottleneck dominates (`STOP_SWEEPING_KNOBS` -> Verb 4 `ablate`).
- **Optimization Blind-Spot Detectors:**
  - **`MEGA_FUSION_CANDIDATE`:** Triggers at `> 50` launches/ms OR `pdl_overlap_kernels_detected == 0` across repeated layer blocks; cross-references `cuda-xray vault`.
  - **`PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE`:** Flags software-dequant-in-MMA-loop dense/MoE prefill kernels (`exl3_trellis_prefill`, `hy41_moe_tc`, trellis/q4/q6/dequant -- even with `_tc_` in name) or effective prefill TC SOL `< 30%` (via `--prefill-tokens` + `--active-params-b`). Recommends bulk dequant-once to BF16/FP8 + native cuBLASLt/CUTLASS TC GEMM.
  - **`SM_UNDERFILL`:** Flags any kernel with `0 < grid_ctas < 0.85 * sm_count` taking `>= 5%` GPU share OR `>= 10 ms` total GPU time (e.g., `128 < 188` SMs on MLA prefill attention) -> split-KV / split-K / wave-tiling.
  - **`DRAFTER_AUDIT`:** Expanded `_RE_PHASE_DRAFT` (`dfly`, `dflash`, `prepared_logprobs`, `confidence_head`), `--drafter-regex` / `--drafter-bpw` / `--drafter-launches`, and packed CUDA-graph phase parsing. Flags unfused drafters (`draft_launches > 50` -> megakernel fusion + `vault match`) and oversized drafters (`drafter_bpw > 4.0` or `draft_share_pct >= 8%` -> test `3.0-4.0 bpw`/FP4 + draft-only LM head shortlist `M1`), cross-referenced against `cuda-xray vault`.
- **Amdahl E2E Gate & Soft ROI Rotation:** `PRIORITY: HIGH` (`>= 3%` 2x E2E), `PRIORITY: AMDAHL_SKIP_MICRO` (`< 3%`), `PRIORITY: LOW_SHARE_ROTATE` (`< 2.5%`), `PRIORITY: ROOF_PRESSURE_ROTATE` (`>= 85%` BW, soft-demoted).

### Verb 2: `check` -- `<0.5s` Cached CPU Pre-Gate (`dev-check` + `verify-sync` + `arch-check`)

Run on CPU after every edit before touching a GPU. Checks spills/baseline diffs, predicated `@p bar.sync` / divergent `__syncthreads()`, auto-gated Lachesis `verify-sync` (`verify_sync_gate`), and optional `--target-arch` portability.

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_120a --entry my_kernel \
  --baseline prev_check.json --state-file .cuda-xray/session_state.json --nvcc-flag "-O3"
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_120a --target-arch sm_121a --entry my_kernel
```

### Verb 3: `race` -- 10-Second Inner Loop & One-Command `--graduate`

Iterate on standalone shapes before engine relink (`build-fast`) after `>= 10-15%` standalone speedup with clean parity.

```bash
cuda-xray race --scaffold my_kernel --out bench_base.cu
cuda-xray race --baseline bench_base.cu --candidate bench_cand.cu --arch sm_120a --entry my_kernel --shapes "M=1,N=4096;M=4,N=4096"
cuda-xray race --tournament --baseline base.cu --variants v1.cu,v2.cu --arch sm_120a --entry my_kernel --json
cuda-xray race --graduate --baseline bench_base.cu --candidate bench_cand.cu --entry my_kernel --arch sm_120a --baseline-kind autotuned --out grad_receipt.json
```

### Verb 4: `ablate` -- Warm-Server Ablation & Paired Comparators

Starts the server ONCE, tears down in `finally:`, and tracks paired `{ms_per_round, tau, tok_s, wall_agg}` (`NON_DETERMINISTIC_TAU_WARNING` if `CV(tau) > 2.5%` or atomic adds in PTX). Also includes paired offline receipt comparators (`compare-prefill`, `compare-decode`, `compare-concurrency`, `compare-mixed-prefill`).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray ablate plan --toggles a,b,c,d --design auto --out plan.json --json
cuda-xray ablate run --plan plan.json --server-cmd './engine --serve --port 8080' \
  --server-ready-url http://127.0.0.1:8080/health --probe-cmd './probe {exp_flags}' --replicates 2 --out results.json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate analyze --results results.json --ptx cand.ptx --assert-active my_kernel --nsys-sqlite trace.sqlite --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate compare-prefill --baseline base.json --candidate cand.json --long-context
CUDA_VISIBLE_DEVICES="" cuda-xray ablate compare-decode --receipts ./receipts [--capped-abba PINS.json | --capped-pairs PINS.json | --spark-pairs PINS.json]
CUDA_VISIBLE_DEVICES="" cuda-xray ablate compare-concurrency --baseline b1.json --candidate c1.json --cache-mode warm --require-matched-launches
```

---

## Incremental Relink & Specialist References (Run ONLY When Triggered)

- **Batched relink (CMake/Ninja, Zig, Make, Meson):** `CUDA_VISIBLE_DEVICES="" cuda-xray build-fast --build-dir build --tu src/kernels/foo.cu --plan --json`
- **Plumbing & specialist references:**
  - [`references/WORKFLOWS.md`](./references/WORKFLOWS.md) -- Engine profiling, `nsys`/`ncu`, WSL2, capture/replay.
  - [`references/LACHESIS.md`](./references/LACHESIS.md) -- CPU-only `verify-sync --from-ptx`, ARM64/x86_64 `evtchk` & `lean-proof`.
  - [`references/PLAYBOOK.md`](./references/PLAYBOOK.md) -- Occupancy cliffs, stall menu, `dossier` (`--json-out dossier.json`), `ERR_NVGPUCTRPERM`.
  - [`references/RUNNER_CONTRACT.md`](./references/RUNNER_CONTRACT.md) -- `--grad-mode`, `diff_spec.json`, wall receipts, telemetry.
  - [`references/DISTRIBUTED.md`](./references/DISTRIBUTED.md) -- `fabric-info`, `comm-bench`, `analyze-comm`, `fleet`, RoCEv2/NCCL.
  - [`references/multi_gpu_tp_pp.md`](./references/multi_gpu_tp_pp.md) -- `topo-info`, `parallel-plan`, single-host `analyze-comm`, TP/PP/EP.
  - [`references/PORTABILITY.md`](./references/PORTABILITY.md) -- `arch-check` (`sm_120a`/`sm_121a`, host ELF ISA, GB10 UMA).

---

## Exit Codes & Honest Verification Rules

| Code | Meaning |
|---:|---|
| `0` | `KEEP` / `GO_TO_GPU` / `GRADUATED` / pass / healthy / authorized |
| `1` | Usage, missing file, invalid input, or cache miss |
| `2` | `REVERT` / `FIX_BEFORE_GPU` / `BLOCKED_FROM_GRADUATION` / sync/Lean/diff/drift/fabric/arch/comparator fail |
| `3` | Policy or physics pre-gate block (`dossier` veto or `CROSS_SITE_COLLECTIVE_BLOCKED`) |

1. **No false greens:** `DECODED_NO_LITMUS_MATCH` is not sync-proved; `cpu_verified_only` vault entries have zero live GPU receipts; never skip `diff-test` or `fuzz-spec`.
2. **Surgical `nsys` cadence:** Capture `2-3` traces per sprint (`baseline`, `mid-sprint`, `final attribution`), not after every edit.
