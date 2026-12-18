---
name: cuda-xray
description: >-
  Make local AI, inference engines, distributed RoCEv2/NCCL workloads, and CUDA
  kernels run faster on NVIDIA GPUs (sm_86, sm_89, sm_120/120a, sm_121/121a).
  Leads with the fast 4-step inner/outer loop (next -> bench-kernel + dev-check
  -> relink only on >=10-15% wins -> graduate) plus v0.5.2 multi-kernel
  tournaments/ablation, MAP-Elites evolve, experience DB, static PTX surrogate,
  fuzz-spec, Lachesis sync verification, Nsight profiling, and fleet/ABBA tools.
---

# CUDA X-Ray: Native Agent Kernel Optimizer

Use `cuda-xray` (on `$PATH`, or [`./scripts/cuda-xray`](./scripts/cuda-xray)). Supported GPUs: **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell (`sm_120`/`120a`, live-verified on RTX PRO 6000 Blackwell & RTX PRO 4500 Blackwell)**, **GB10 (`sm_121`/`121a`)** across **111 SKUs** (`sm_80`/`sm_90`/`sm_100`/`sm_103`/`sm_75` fail closed).

---

## The Fast 4-Step Inner/Outer Loop (Start Here)

Stop rebuilding full engines and reloading 60 GB models for every kernel tweak, or tweaking flags when time sits in 1-3 kernels.
- **Single-device default:** If a model fits on 1 GPU (`parallel-plan`), optimize single-device (`TP=1`) and run orthogonal tracks across spare GPUs; shard (`TP`/`PP`) ONLY on VRAM overflow or explicit multi-GPU latency requests.
- **Cross-model reuse first:** Before writing new kernels for a model, carry over proven fused kernels whose assumptions match.

### Step 1: Identify `#1` Kernel & Fusion / Parallel Plan (`next`, `split-plan`, `surrogate fusion-hints`)

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray next trace.sqlite --chip rtx_pro_6000_blackwell_workstation --decode-only --json-out next.json
CUDA_VISIBLE_DEVICES="" cuda-xray next cand.sqlite --compare baseline.sqlite --decode-only --src-dir ./src
CUDA_VISIBLE_DEVICES="" cuda-xray split-plan --sqlite trace.sqlite --src-dir ./src --max-slices 5 --json
CUDA_VISIBLE_DEVICES="" cuda-xray surrogate fusion-hints --sqlite trace.sqlite --arch sm_120a --json
```

- `next` ingests `nsys` `.sqlite`, `ncu`/`nsys` `.csv`, or profile `.json` (use `--decode-only`, `--nvtx-range`, `--after-kernel`, `--min-ts-ms`/`--max-ts-ms` to strip prefill bursts on `next` & `attribute-nsys`), groups C++ templates, computes **Blackwell PDL-corrected critical-path time**, and prints an **Agent Action Card** on the **4-Tier Ladder**:
  - **TIER 0 (LAUNCH/SYNC/BATCHING):** Idle bubbles, `cudaStreamSynchronize`, ungraphed loops -> CUDA Graph or fuse (`surrogate fusion-hints`).
  - **TIER 1 (MEMORY/L2 ROOFLINE):** BW/L2-bound GEMV/attention, repeated weight streaming, software FP16/BF16 loops -> 128b/256b loads, `L2::evict_first`/`evict_last` (retain KV cache), native `cvt`/MMA.
  - **TIER 2 (COMPUTE/SPILLS/OCCUPANCY):** `lmem > 0` spills, reg/SMEM cliffs, grid `< SMs` -> eliminate spills, tune `__launch_bounds__`, split-K.
  - **TIER 3 (KNOBS/FLAGS):** Allowed ONLY when no Tier 0/1/2 bottleneck dominates (`STOP_SWEEPING_KNOBS`).
- Use `split-plan` before fanning out parallel workers: emits disjoint single-kernel slices (`<=50K` context, `15 min` target) and flags shared-TU `.cu` collisions.

### Step 2: 10-Second Inner Loop (`bench-kernel`, `dev-check`, `surrogate`, `experience`, `evolve`, `fuzz-spec`)

Iterate **5-10x in 2 minutes** on isolated shapes — **DO NOT** rebuild/reload the full engine per tweak!

```bash
# Pre-screen before GPU (<1s CPU): query arch lessons + static PTX roofline + dev-check
CUDA_VISIBLE_DEVICES="" cuda-xray experience query --arch sm_120a --bottleneck memory_bound --family gemv --json
CUDA_VISIBLE_DEVICES="" cuda-xray surrogate score --ptx cand.ptx --baseline-ptx base.ptx --arch sm_120a --json
CUDA_VISIBLE_DEVICES="" cuda-xray dev-check kernel.cu --arch sm_120a --entry my_kernel --baseline prev.cu --nvcc-flag "-O3"

# Scaffold, race 1v1 or N-way tournament (shared FP64 oracle + cold-L2 flush), and fuzz edge shapes
cuda-xray bench-kernel --scaffold my_kernel --out bench_base.cu
cuda-xray bench-kernel --baseline bench_base.cu --candidate bench_cand.cu --arch sm_120a --entry my_kernel --shapes "M=1,N=4096;M=4,N=4096"
cuda-xray bench-kernel --tournament --baseline base.cu --variants v1.cu,v2.cu --arch sm_120a --entry my_kernel --json
CUDA_VISIBLE_DEVICES="" cuda-xray fuzz-spec --op gemv --shapes M=1,N=4096,K=4096 --emit-header fuzz_gemv.cuh --json

# Record diverse winners/losers into MAP-Elites archive & synthesize crossover/contrastive next ideas
CUDA_VISIBLE_DEVICES="" cuda-xray evolve record --archive .cuda-xray/archive/k.jsonl --variant-id v1 --source v1.cu --us 18.4 --regs 40 --smem-bytes 4096 --parity-pass --json
CUDA_VISIBLE_DEVICES="" cuda-xray evolve prompt --archive .cuda-xray/archive/k.jsonl --mode crossover --arch sm_120a --json
```

- `surrogate score` rejects dominated PTX in `<1s` (`PROMISING`/`NEUTRAL`/`DOMINATED_REJECT`); `dev-check` gates spills, Blackwell anti-patterns, and auto-gated `verify-sync` (`GO_TO_GPU` `0` / `FIX_BEFORE_GPU` `2`).
- `bench-kernel` (1v1 or `--tournament`, repeatable or `;`-separated `--shapes`) prints **`KEEP`** / **`REVERT`** (or tournament leaderboard); `fuzz-spec --emit-header` tests prime/odd tails, non-pow2 shapes, non-contiguous strides, and adversarial inputs.
- Use `evolve` (`record`/`grid`/`prompt`) across structural islands, and `experience add` to persist proven hardware lessons.

### Step 3: Fast Relink, 1-Pass Attribution & Warm-Server Ablation (`build-fast`, `attribute-nsys`, `ablate`)

- Relink the full engine **ONLY** after `bench-kernel` confirms a `>= 10-15%` standalone win with clean numeric parity (`max_abs`, `rel_l2`, `cos`).
- Use `build-fast` for single-TU `ccache` compile + incremental relink; verify 1-pass per-kernel deltas with `attribute-nsys` and resolve L2/`pdl_wait()` interactions on a warm server with `ablate` (`loo`/`pb`/`pb-foldover`/`factorial`):

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray build-fast --build-dir build --tu src/kernels/foo.cu --plan --json
CUDA_VISIBLE_DEVICES="" cuda-xray attribute-nsys --baseline base.sqlite --merged merged.sqlite --edited-kernels k1,k2 --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate plan --toggles a,b,c,d,e --design auto --out plan.json --json
cuda-xray ablate run --plan plan.json --cmd-template './bench_server {exp_flags}' --out results.json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate analyze --results results.json --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate emit-toggle-header --lang cpp --toggles a,b,c --out xray_exp.hpp
```

### Step 4: Ship Gate ONCE at Sprint End (`cuda-xray graduate`)

Run `graduate` **ONCE** at sprint end for winning commits (`>= +3%` E2E/ABBA gain, `KL = 0.0` parity):

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray graduate --cu kernel.cu --arch sm_120a --entry my_kernel \
  --pick-json pick_result.json --diff-receipt diff_receipt.json --binary build/my_bin --out grad_receipt.json
```

- Pins git commit SHA, sliced PTX SHA-256, and binary SHA-256; verifies strict `verify-sync`, ABBA timing (`winner_stats.speedup_pct`, `>= 2` rounds, clean drift), `KL=0.0` parity receipt, and auto-gated `lean-proof gate` (`proof_linkage: "abstract_model_only"` vs `"ptx_linked"`). Exits `0` (`GRADUATED`) or `2` (`BLOCKED_FROM_GRADUATION`).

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

### Preflight, Profiling, Dossier, Correctness & ABBA Pick

```bash
cuda-xray worker-status --strict-inventory                    # Headless contention & reservation check
cuda-xray chip-info --live                                    # Concise live GPU SKU & clocks (--full for catalog)
CUDA_VISIBLE_DEVICES="" cuda-xray toolchain --arch sm_120a    # Offline compiler & toolkit audit
cuda-xray profile --chip rtx_5090 --keep-sqlite trace.sqlite --out profile.json -- ./my_bench
CUDA_VISIBLE_DEVICES="" cuda-xray analyze kernel.cu --arch sm_120a --nvcc-flag "-O3" --kernel my_kernel --out analyze.json
CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --from-ptx kernel.ptx --entry my_kernel --out sync.json
cuda-xray dossier --kernel my_kernel --chip rtx_5090 --source kernel.cu \
  --analysis-json analyze.json --next-json next.json --world-model world_model.json \
  --hypothesis "vectorize weight loads to 128b" --hypothesis-class structural --json-out dossier.json --out dossier.md
cuda-xray diff-test --spec diff_spec.json --expected-host-isa x86_64 --expected-chip rtx_5090 --out diff_receipt.json
cuda-xray pick --spec diff_spec.json --diff-receipt diff_receipt.json --allow-tolerance-parity \
  --auto-telemetry --rotate-schedule --rounds 3 --warmup 2 --l2-flush-mib 192 --out pick_result.json
cuda-xray llmprobe --baseline-cmd "<base>" --candidate-cmd "<cand>" --rounds 3 --out llmprobe.json
```

- `analyze` emits `verify_sync_gate` (`applicable: false` skips pure ALU) and `lean_proof_eligible` (`graduation_only: true`).
- `pick --chip gb10` auto-applies GB10 SoC telemetry defaults (`clock 5%`, `power 50%`, `temp 10 C`, strict `2%` timing drift); on GB10 (`gb20b`), use `lts__d_sectors_fill_sysmem.sum*32` for NCU sysmem bytes (`dram__*` absent).
- `dossier` accepts `--next-json` when `ncu` is blocked; **88% SOL veto** blocks `structural` edits; **2-attempt cap** blocks after 2 failed structural edits in `world_model.json`.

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

1. **No false greens:** `DECODED_NO_LITMUS_MATCH` means PTX decoded with 0 litmus templates (not sync-proved). `proof_linkage: "abstract_model_only"` means Lean checked model statements only. Never skip `diff-test` or `fuzz-spec`.
2. **Role split:** Optimizing agent iterates fast with `next` -> `surrogate`/`dev-check` -> `bench-kernel` (`--tournament`) -> `build-fast`/`attribute-nsys`/`ablate`; independent verifier audits `graduate` receipts (`pick`, `diff-test`, `verify-sync`, `llmprobe`) before shipping.
