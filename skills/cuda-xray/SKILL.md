---
name: cuda-xray
description: >-
  Make local AI, inference engines, distributed RoCEv2/NCCL workloads, and CUDA
  kernels run faster on NVIDIA GPUs (sm_86, sm_89, sm_120/120a, sm_121/121a).
  Leads with the fast 4-step inner/outer loop (next -> bench-kernel + dev-check
  -> relink only on >=10-15% wins -> graduate) plus offline PTX/SASS forensics,
  CPU-only Lachesis sync verification, Nsight profiling, multi-GPU topology/fleet
  orchestration, and ABBA picking.
---

# CUDA X-Ray: Native Agent Kernel Optimizer

Use `cuda-xray` (on `$PATH`, or [`./scripts/cuda-xray`](./scripts/cuda-xray)). Supported GPUs: **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell (`sm_120`/`120a`, live-verified on RTX PRO 6000 Blackwell & RTX PRO 4500 Blackwell)**, **GB10 (`sm_121`/`121a`)** across **111 SKUs** (`sm_80`/`sm_90`/`sm_100`/`sm_103`/`sm_75` fail closed).

---

## The Fast 4-Step Inner/Outer Loop (Start Here)

Stop rebuilding 4-minute full engines and reloading 60 GB models for every kernel tweak, and stop tweaking CLI flags when time sits in 1-3 kernels.

### Step 1: Identify the `#1` Real Kernel (`cuda-xray next`)

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray next trace.sqlite --chip rtx_pro_6000_blackwell_workstation
CUDA_VISIBLE_DEVICES="" cuda-xray next cand.sqlite --compare baseline.sqlite --src-dir ./src
```

- Ingests `nsys` `.sqlite`, `ncu`/`nsys` `.csv`, or `cuda-xray` profile `.json`.
- Groups C++ template instantiations cleanly by base symbol and computes **Blackwell PDL-corrected non-overlapping critical-path time** alongside raw duration (so `pdl_wait()` never inflates rank).
- Prints an **Agent Action Card** with Amdahl speedup ceiling, exact **4-Tier Ladder** diagnosis, and your next `dev-check` command:
  - **TIER 0 (LAUNCH / SYNC / BATCHING):** GPU idle bubbles, `cudaStreamSynchronize`, ungraphed loops, sequential `M=1` calls -> capture CUDA Graph or batch/fuse launches.
  - **TIER 1 (MEMORY / L2 ROOFLINE):** Bandwidth/L2-bound GEMV/screen/attention, weights `<= L2` streamed repeatedly, software FP16/BF16 bit-loops, full-vocab streaming -> vectorize 128b/256b loads, use `L2::evict_first`/`evict_last` (keep L2-beneficial KV cache retained), shortlist, native `cvt`/MMA.
  - **TIER 2 (COMPUTE / SPILLS / OCCUPANCY):** `lmem > 0` spills, register/SMEM occupancy cliffs, grid `< SMs` -> eliminate spills, tune `__launch_bounds__`, add split-K.
  - **TIER 3 (KNOBS / FLAGS):** Allowed ONLY when no Tier 0/1/2 bottleneck dominates. Never sweep knobs on TIER 0/1/2 (**`STOP_SWEEPING_KNOBS`**).

### Step 2: 10-Second Inner Loop (`cuda-xray bench-kernel` + `dev-check`)

Iterate **5-10x in 2 minutes** on isolated shapes — **DO NOT** rebuild/reload the 60 GB engine per tweak!

```bash
# 1. Scaffold a ready-to-fill standalone .cu harness (CUDA events, L2 flush, FP64 dump):
cuda-xray bench-kernel --scaffold my_kernel --out bench_base.cu

# 2. Fast CPU pre-check (<5s warm PTX cache; reports ALL matched template entries worst-first):
CUDA_VISIBLE_DEVICES="" cuda-xray dev-check kernel.cu --arch sm_120a --entry my_kernel --baseline prev.cu --nvcc-flag "-O3"

# 3. 10-second inner loop: CPU dev-check pre-gate (aborts in ~3s on spills/sync bugs) -> compile -> warm median + parity -> KEEP/REVERT:
cuda-xray bench-kernel --baseline bench_base.cu --candidate bench_cand.cu --arch sm_120a --entry my_kernel --shapes N=32768 --warmup 5 --iters 30
CUDA_VISIBLE_DEVICES="" cuda-xray bench-kernel --baseline bench_base.cu --candidate bench_cand.cu --arch sm_120a --no-gpu
```

- `dev-check` checks registers, `lmem`/stack/spill bytes (reporting **all** matching template instantiations sorted worst-first), Blackwell anti-patterns, and auto-gated Lachesis `verify-sync` -> **`GO_TO_GPU`** (`0`) or **`FIX_BEFORE_GPU`** (`2`).
- `bench-kernel` prints a 5-line verdict: **`KEEP (+XX.X% standalone, max_abs=...)`** or **`REVERT (-X.X% / PARITY_FAIL)`**. Discard losers immediately!

### Step 3: Relink & Test Full Engine ONLY on `>= 10-15%` Standalone Wins

- Relink the full engine **ONLY** after `bench-kernel` confirms a `>= 10-15%` standalone kernel win with clean numeric parity (`max_abs`, `rel_l2`, `cos`).
- Run a fast 1-warmup + 1-turn engine check in `dev` mode (zero ceremony) to confirm real end-to-end gain and `KL = 0.0` before investing in full multi-context sweeps.

### Step 4: Ship Gate ONCE at Sprint End (`cuda-xray graduate`)

Run `graduate` **ONCE** at the end of a sprint for winning commits (`>= +3%` E2E/ABBA gain, `KL = 0.0` parity):

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray graduate --cu kernel.cu --arch sm_120a --entry my_kernel \
  --pick-json pick_result.json --diff-receipt diff_receipt.json --binary build/my_bin --out grad_receipt.json
```

- Pins git commit SHA, sliced PTX SHA-256, and binary SHA-256.
- Verifies strict `verify-sync`, ABBA timing (`winner_stats.speedup_pct`, `>= 2` rounds, clean drift), `KL=0.0` parity receipt, and auto-gated `lean-proof gate` (always reporting `proof_linkage: "abstract_model_only"` vs `"ptx_linked"`).
- Exits `0` (`GRADUATED`) or `2` (`BLOCKED_FROM_GRADUATION`).

---

## References (Read On Demand)

- [`references/WORKFLOWS.md`](./references/WORKFLOWS.md) -- Engine profiling (`llama.cpp`/`vLLM`/`SGLang`/Triton), `nsys`/`ncu`, WSL2, capture/replay.
- [`references/LACHESIS.md`](./references/LACHESIS.md) -- CPU-only `verify-sync` (Mode A + 5 litmus templates incl. `atomic-global-reduce`) & `lean-proof`.
- [`references/PLAYBOOK.md`](./references/PLAYBOOK.md) -- Occupancy cliffs, stall menu, 88% SOL pivots, `ERR_NVGPUCTRPERM`, capture caveats.
- [`references/RUNNER_CONTRACT.md`](./references/RUNNER_CONTRACT.md) -- `runner_spec.json`, `diff_spec.json`, wall receipts, telemetry & exit codes.
- [`references/DISTRIBUTED.md`](./references/DISTRIBUTED.md) -- `fabric-info`, `comm-bench`, `analyze-comm`, `fleet` (incl. `fleet dispatch`), RoCEv2/NCCL & clock sync.
- [`references/multi_gpu_tp_pp.md`](./references/multi_gpu_tp_pp.md) -- `topo-info`, `parallel-plan`, single-host `analyze-comm`, TP/PP/EP.
- [`references/PORTABILITY.md`](./references/PORTABILITY.md) -- `arch-check` (`sm_120a` on `sm_120`, `sm_121a` on `sm_121`, host ELF ISA, GB10 UMA).

---

## Power-User Commands (When Needed)

### Preflight, Profiling & Offline Forensics

`chip-info --live` prints a concise summary by default; pass `--full` only when you need the 362 KB SKU catalog.

```bash
cuda-xray worker-status --strict-inventory                    # Headless contention & reservation check
cuda-xray chip-info --live                                    # Concise live GPU SKU & clocks (add --full for catalog)
CUDA_VISIBLE_DEVICES="" cuda-xray toolchain --arch sm_120a    # Offline compiler & toolkit audit
cuda-xray profile --chip rtx_5090 --keep-sqlite trace.sqlite --out profile.json -- ./my_bench
CUDA_VISIBLE_DEVICES="" cuda-xray analyze kernel.cu --arch sm_120a --nvcc-flag "-O3" --kernel my_kernel --out analyze.json
CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --from-ptx kernel.ptx --entry my_kernel --out sync.json
```

- `analyze` emits `verify_sync_gate` (`applicable: false` skips pure ALU) and `lean_proof_eligible` (`graduation_only: true`).
- `verify-sync --from-ptx` emits explicit `verification_status`: `VERIFIED_LITMUS_CLEAN`, `DECODED_NO_LITMUS_MATCH` (`mode_b.all_clean: null`, never falsely `true`), `BLOCKED_UNSUPPORTED_OP`, or `LITMUS_FAILURE`.

### Pre-Gate Dossier, Correctness, ABBA Pick & E2E Proof

```bash
cuda-xray dossier --kernel my_kernel --chip rtx_5090 --source kernel.cu \
  --analysis-json analyze.json --next-json next.json --world-model world_model.json \
  --hypothesis "vectorize weight loads to 128b" --hypothesis-class structural --json-out dossier.json --out dossier.md
cuda-xray diff-test --spec diff_spec.json --expected-host-isa x86_64 --expected-chip rtx_5090 --out diff_receipt.json
cuda-xray pick --spec diff_spec.json --diff-receipt diff_receipt.json --allow-tolerance-parity \
  --auto-telemetry --rotate-schedule --rounds 3 --warmup 2 --l2-flush-mib 192 --out pick_result.json
cuda-xray llmprobe --baseline-cmd "<base>" --candidate-cmd "<cand>" --rounds 3 --out llmprobe.json
```

- `dossier` accepts `--next-json` as fallback when `ncu` (`--profile-json`) is blocked by `RmProfilingAdminOnly=1`.
- `pick --allow-tolerance-parity` authorizes `diff-test` receipts passed in `parity_mode: "tolerance"` with explicit `atol`/`rtol` bounds and zero non-finites.
- **88% SOL veto** blocks `structural` edits; **2-attempt cap** blocks after 2 failed structural edits in `world_model.json`.

### Multi-Kernel Parallel Experiments, Warm-Server Ablation & Fast Rebuilds

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray split-plan --sqlite trace.sqlite --src-dir ./src --max-slices 5 --json
CUDA_VISIBLE_DEVICES="" cuda-xray attribute-nsys --baseline base.sqlite --merged merged.sqlite --edited-kernels k1,k2 --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate plan --toggles a,b,c,d,e --design auto --out plan.json --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate analyze --results results.json --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate emit-toggle-header --lang cpp --toggles a,b,c --out xray_exp.hpp
CUDA_VISIBLE_DEVICES="" cuda-xray bench-kernel --tournament --baseline base.cu --variants v1.cu,v2.cu --arch sm_120a --dry-run --json
CUDA_VISIBLE_DEVICES="" cuda-xray build-fast --build-dir build --tu src/foo.cu --plan --json
```

- `split-plan` selects disjoint single-kernel slices (`<=50K` context, `15 min` target) and flags shared-TU `.cu` collisions.
- `attribute-nsys` attributes per-kernel deltas in 1 pass and flags untouched-neighbor spillover (`L2` / `pdl_wait()` shifts) -> escalates to `ablate`.
- `ablate` runs `loo` / `pb` / `pb-foldover` (Res IV) / `factorial` (`2^k`) on one warm server; flags `INTERACTION_DETECTED` when `Delta_int` > 1.5% and auto-emits Stage-2 plans.

### Multi-GPU, Distributed Fleet & Portability

```bash
cuda-xray topo-info --nccl-log nccl.log --out topo.json
CUDA_VISIBLE_DEVICES="" cuda-xray parallel-plan --topo-file topo.json --layers 80 --hidden-size 8192 --params-b 70 --quant-bits 4 --out plan.json
cuda-xray fabric-info --chip gb10 --require-roce --out fabric.json
cuda-xray fleet dispatch --fleet fleet.json --jobs jobs.json --out-dir fleet_dispatch_out
CUDA_VISIBLE_DEVICES="" cuda-xray arch-check --input kernel.ptx --source-chip rtx_5090 --target-chip rtx_pro_6000_blackwell_workstation
```

- Cross-site/WAN/TCP collectives fail closed before SSH (`CROSS_SITE_COLLECTIVE_BLOCKED`, exit `3`).

---

## Exit Codes & Honest Verification Rules

| Code | Meaning |
|---:|---|
| `0` | `KEEP` / `GO_TO_GPU` / `GRADUATED` / pass / healthy / authorized |
| `1` | Usage, missing file, invalid input, or cache miss |
| `2` | `REVERT` / `FIX_BEFORE_GPU` / `BLOCKED_FROM_GRADUATION` / sync or Lean fail / diff fail / drift / fabric / cross-arch mismatch |
| `3` | Policy or physics pre-gate block (`dossier` veto or `CROSS_SITE_COLLECTIVE_BLOCKED`) |

1. **No false greens:** `DECODED_NO_LITMUS_MATCH` means PTX decoded with 0 litmus templates (not sync-proved). `proof_linkage: "abstract_model_only"` means Lean checked model statements only. Never skip `diff-test`.
2. **Role split:** Optimizing agent iterates fast with `next` -> `bench-kernel` + `dev-check` -> relink on `>=10-15%` wins; independent verifier audits `graduate` receipts (`pick`, `diff-test`, `verify-sync`, `llmprobe`) before shipping.
