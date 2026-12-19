---
name: cuda-xray
description: >-
  Make local AI, inference engines, distributed RoCEv2/NCCL workloads, and CUDA
  kernels run faster on NVIDIA GPUs (sm_86, sm_89, sm_120/120a, sm_121/121a).
  v0.6.2 4-verb agent loop (inspect -> check -> race [--graduate] -> ablate)
  with stateful next-step coach, soft ROI priority rotation, <0.5s cached CPU
  pre-gate, warm-server ablation with --assert-active and paired
  {ms_per_round, tau, tok_s}, and multi-build-system build-fast.
---

# CUDA X-Ray v0.6.2: 4-Verb Agent Kernel Optimizer

Use `cuda-xray` (on `$PATH`, or [`./scripts/cuda-xray`](./scripts/cuda-xray)). Supported GPUs: **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell (`sm_120`/`120a`, live-verified on RTX PRO 6000 Blackwell & RTX PRO 4500 Blackwell)**, **GB10 (`sm_121`/`121a`)** across **111 SKUs** (`sm_80`/`sm_90`/`sm_100`/`sm_103`/`sm_75` fail closed).

**Anti-Checklist Rule:** Do **NOT** execute 10+ subcommands as a ritual checklist. Follow the **4-Verb Default Loop** below and run extra plumbing commands in `references/` **ONLY** when the Stateful Coach or a concrete failure triggers them.

- **Single-device default:** On 1 GPU (`parallel-plan`), optimize `TP=1` and run orthogonal tracks on spare GPUs; shard (`TP`/`PP`) ONLY on VRAM overflow or explicit multi-GPU latency.
- **Cross-model reuse first:** Before writing new kernels for a model, carry over proven fused kernels whose assumptions match.
- **Ban manual `>3`-point E2E knob sweeps:** NEVER write bash loops running 10-100 cold-start E2E engine invocations to test flags or toggles. Use warm-server `cuda-xray ablate --design auto` (loads weights ONCE, detects 2-factor interactions).
- **Prefer `<0.5s` exact `check` over `surrogate score`:** Exact cached `check` (`dev-check`) reads real `ptxas -v` register/spill/SMEM counts and skips full-TU SASS dumps by default; do not rely on raw SSA virtual-reg heuristics when `check` is available.
- **2-Tier Verification & Hard Roofline-Stop:** Keep explore rounds fast (`<=45 min`: `check` + `race` + warm-server `ablate` or 3-workload smoke + `KL` parity); reserve 10-15 workload matrices and 8-slot rotated ABBA strictly for ship milestones or `>= +5%` E2E winners. Once top kernels hit `>=85%` physical BW/TC roofline (or `ms/rnd` beats the reference anchor), stop micro-kernel grinding and pivot to algorithmic/structural levers (`tau`, acceptance policy, native lower-precision TC MMA, drafter retraining, multi-GPU scaling).
- **1 Worker per GPU:** Never stack multiple GPU optimization workers behind the same device in the queue.

---

## The 4-Verb Default Loop (Start Here)

### Verb 1: `inspect` — Multi-Phase Decode Profiling, Soft ROI Rotation & 1-Pass Attribution

Replaces guessing among `next` and `attribute-nsys`: strips both initial AND interleaved eager prefill bursts (`--decode-only`), groups templates & speculative-decode phases (`Draft / Verify / Rollback / Attention / MoE-Linear / Host-Gap`), computes **Blackwell PDL-corrected critical-path time**, applies **soft ROI rotation**, and prints a copy-pasteable **`RECOMMENDED_NEXT_COMMAND`**.

```bash
# Baseline or mid-sprint trace -> Action Card + RECOMMENDED_NEXT_COMMAND
CUDA_VISIBLE_DEVICES="" cuda-xray inspect trace.sqlite --chip rtx_pro_6000_blackwell_workstation \
  --decode-only --src-dir ./src --state-file .cuda-xray/session_state.json --out next.json

# Compare candidate vs baseline trace (diff regressions/wins)
CUDA_VISIBLE_DEVICES="" cuda-xray inspect cand.sqlite --compare base.sqlite --decode-only

# 1-pass multi-kernel attribution after batched relink (routes to attribute-nsys)
CUDA_VISIBLE_DEVICES="" cuda-xray inspect --baseline base.sqlite --merged merged.sqlite \
  --edited-kernels k1,k2 --decode-only --json
```

- **4-Tier Bottleneck Ladder:**
  - **TIER 0 (LAUNCH/SYNC/BATCHING):** Idle bubbles, host syncs, ungraphed micro-loops -> CUDA Graph or fuse.
  - **TIER 1 (MEMORY/L2 ROOFLINE):** BW/L2-bound GEMV/attention -> 128b/256b loads, `L2::evict_first`/`evict_last`, native `cvt`/MMA.
  - **TIER 2 (COMPUTE/SPILLS/OCCUPANCY):** `lmem > 0` spills, reg/SMEM cliffs, grid `< SMs` -> cut live state, `__launch_bounds__`, split-K.
  - **TIER 3 (KNOBS/FLAGS):** Allowed ONLY when no Tier 0/1/2 bottleneck dominates (`STOP_SWEEPING_KNOBS` -> use Verb 4 `ablate`).
- **Soft ROI Priority Rotation (NO hard 85% BW stop veto):**
  - `PRIORITY: HIGH`: High share & headroom -> target first.
  - `PRIORITY: LOW_SHARE_ROTATE`: `<2.5%` share (shows Amdahl bound, e.g. `1.4% -> 2x yields <= +0.7% E2E`).
  - `PRIORITY: ROOF_PRESSURE_ROTATE`: Estimated `>=85%` chip memory BW -> softly demoted *below* higher-headroom kernels, **NOT** hard-blocked; when targeting directly, pursue algorithmic/fusion/L2-retention/weight-repack angles rather than micro-tuning load width.

### Verb 2: `check` — `<0.5s` Cached CPU Pre-Gate (`dev-check` + `verify-sync` + `arch-check`)

Run on CPU **after every edit** before touching any GPU. Uses cached cubin ELF/resource metadata + entry-sliced PTX (skips `cuobjdump --dump-sass` unless `--sass` is explicitly passed), checks spills/baseline diffs, runs auto-gated Lachesis `verify-sync` (`verify_sync_gate`), and optionally runs cross-arch portability (`--target-arch` / `--target-chip`).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_120a --entry my_kernel \
  --baseline prev_check.json --state-file .cuda-xray/session_state.json --nvcc-flag "-O3"

# Include cross-arch portability verification (e.g. sm_120a -> sm_121a) in the same call
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_120a --target-arch sm_121a --entry my_kernel
```

- Exits `0` (`GO_TO_GPU`) or `2` (`FIX_BEFORE_GPU`). Flags predicated `@p bar.sync` and divergent `__syncthreads()` / early-return-before-barrier.
- Pass a previous `check`/`dev-check` `.json` or `.cu` to `--baseline` (raw `.ptx` lacks physical `ptxas` register counts and emits `BASELINE_PTX_NO_REGCOUNTS`).
- If `verify-sync` reports `EVTCHK_NOT_FOUND` (e.g., on ARM64 Linux hosts), run `CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --install-hint` or `./scripts/install_lachesis_arm64.sh`.

### Verb 3: `race` — 10-Second Inner Loop & One-Command `--graduate`

Iterate **5-15x in minutes** on isolated standalone shapes — **DO NOT** rebuild/reload the full engine per tweak! Relink the full engine (`build-fast`) ONLY after `race` confirms `>=10-15%` standalone speedup with clean parity.

```bash
# Scaffold a standalone harness (supports both fast inner-loop AND --grad-mode RUNNER_CONTRACT!)
cuda-xray race --scaffold my_kernel --out bench_base.cu

# Race 1v1 or N-way tournament (shared FP64 oracle + cold-L2 flush, repeatable or ';'-separated --shapes)
cuda-xray race --baseline bench_base.cu --candidate bench_cand.cu --arch sm_120a --entry my_kernel \
  --shapes "M=1,N=4096;M=4,N=4096"
cuda-xray race --tournament --baseline base.cu --variants v1.cu,v2.cu,v3.cu --arch sm_120a --entry my_kernel --json

# ONE-COMMAND GRADUATION (autotuned + fusion guard; --fuzz-odd-tails for odd tails)
cuda-xray race --graduate --baseline bench_base.cu --candidate bench_cand.cu \
  --entry my_kernel --arch sm_120a --baseline-kind autotuned --out grad_receipt.json
```

- `--graduate` automatically resolves base/substring `--entry` to the exact mangled PTX symbol, generates ephemeral `diff_spec.json`, runs `diff-test` + rotated cold-L2 ABBA `pick --auto-telemetry` + strict `verify-sync` + `graduate`, and writes the signed `GRADUATED` receipt in one command! Use `--dry-run-plan` on CPU to inspect the resolved symbol and ephemeral spec first.
- `pick` measures `power_drift_pct` **per variant across rounds** (no false `REJECTED_DRIFT` on prefill+decode swings or Tensor Core vs scalar arms) and logs cross-variant power & perf/watt deltas as informative telemetry.

### Verb 4: `ablate` — Warm-Server Multi-Knob / Multi-Kernel Attribution

Use for ANY `>3`-point toggle/policy/kernel combination test instead of manual E2E loops. Starts the server **ONCE**, runs all design rows (`loo`, `pb`, `pb-foldover`, `factorial`), tears down the server reliably in `finally:`, and tracks paired speculative-decoding metrics (`ms_per_round`, `tau`, `tok_s`, `wall_agg`).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray ablate plan --toggles a,b,c,d --design auto --out plan.json --json
cuda-xray ablate run --plan plan.json \
  --server-cmd './engine --serve --port 8080' --server-ready-url http://127.0.0.1:8080/health \
  --probe-cmd './probe --url http://127.0.0.1:8080 {exp_flags}' --replicates 2 --out results.json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate analyze --results results.json --ptx cand.ptx --assert-active my_kernel --nsys-sqlite trace.sqlite --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate emit-toggle-header --lang cpp --toggles a,b,c --out xray_exp.hpp
```

- Analyzes hardware `ms_per_round` independently from `tau` and `tok_s`, and automatically emits `NON_DETERMINISTIC_TAU_WARNING` when `CV(tau) > 2.5%` across repeated slots of the same arm or when `atom.global.add` / `red.global.add` appears in modified PTX.

---

## Incremental Relink & Specialist Commands (Run ONLY When Triggered)

- **Batched engine relink (CMake/Ninja, Zig `build.zig`, Make, Meson):**
  `CUDA_VISIBLE_DEVICES="" cuda-xray build-fast --build-dir build --tu src/kernels/foo.cu --plan --json`
- **All ~50 backward-compatible plumbing commands** (`next`, `dev-check`, `bench-kernel`, `graduate`, `verify-sync --from-ptx`, `arch-check`, `diff-test`, `pick`, `dossier --json-out dossier.json`, `evolve`, `experience`, `fuzz-spec`, `split-plan`, `attribute-nsys`, `topo-info`, `parallel-plan`, `fabric-info`, `comm-bench`, `analyze-comm`, `fleet`, `llmprobe`, `surrogate`) remain 100% supported — **do not run unless triggered by coach or needed for specialist verification**:
  - [`references/WORKFLOWS.md`](./references/WORKFLOWS.md) -- Engine profiling (`llama.cpp`/`vLLM`/`SGLang`/Triton), `nsys`/`ncu`, WSL2, capture/replay.
  - [`references/LACHESIS.md`](./references/LACHESIS.md) -- CPU-only `verify-sync --from-ptx` (Mode A + 5 litmus templates), ARM64/x86_64 `evtchk` install & `lean-proof`.
  - [`references/PLAYBOOK.md`](./references/PLAYBOOK.md) -- Occupancy cliffs, stall menu, `dossier` (`--json-out dossier.json`), `ERR_NVGPUCTRPERM`, capture caveats.
  - [`references/RUNNER_CONTRACT.md`](./references/RUNNER_CONTRACT.md) -- `--grad-mode`, `diff_spec.json`, wall receipts, telemetry & exit codes.
  - [`references/DISTRIBUTED.md`](./references/DISTRIBUTED.md) -- `fabric-info`, `comm-bench`, `analyze-comm`, `fleet` (incl. `fleet dispatch`), RoCEv2/NCCL & clock sync.
  - [`references/multi_gpu_tp_pp.md`](./references/multi_gpu_tp_pp.md) -- `topo-info`, `parallel-plan`, single-host `analyze-comm`, TP/PP/EP.
  - [`references/PORTABILITY.md`](./references/PORTABILITY.md) -- `arch-check` (`sm_120a`/`sm_120`, `sm_121a`/`sm_121`, host ELF ISA, GB10 UMA).

---

## Exit Codes & Honest Verification Rules

| Code | Meaning |
|---:|---|
| `0` | `KEEP` / `GO_TO_GPU` / `GRADUATED` / pass / healthy / authorized |
| `1` | Usage, missing file, invalid input, or cache miss |
| `2` | `REVERT` / `FIX_BEFORE_GPU` / `BLOCKED_FROM_GRADUATION` / sync or Lean fail / diff fail / drift / fabric / cross-arch mismatch |
| `3` | Policy or physics pre-gate block (`dossier` veto or `CROSS_SITE_COLLECTIVE_BLOCKED`) |

1. **No false greens:** `DECODED_NO_LITMUS_MATCH` means PTX decoded with 0 litmus templates (not sync-proved). `proof_linkage: "abstract_model_only"` means Lean checked model statements only. Never skip `diff-test` or `fuzz-spec`.
2. **Surgical `nsys` cadence:** Capture `2-3` traces per sprint (`baseline`, `mid-sprint` after batched `>=10%` winners, `final attribution`), not after every single-kernel edit.
