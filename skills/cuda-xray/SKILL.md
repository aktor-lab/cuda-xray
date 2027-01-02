---
name: cuda-xray
description: >-
  Profile and optimize inference engines, RoCEv2/NCCL collectives, and CUDA
  kernels on NVIDIA GPUs (sm_86, sm_89, sm_120a, sm_121a) via the 4-stage loop
  (inspect -> check -> race -> ablate) with batched factorial/PB screening,
  kl_tol parity, Lean 4 + Lachesis pre-gate, and doctor. Skip for engine ports,
  model quantization, or standalone quality/VRAM eval sweeps.
---

# CUDA X-Ray: 4-Stage Agent Kernel Optimizer

Use `cuda-xray` (on `$PATH`, or [`./scripts/cuda-xray`](./scripts/cuda-xray)) on **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell (`sm_120`/`120a`, RTX PRO 6000 Blackwell)**, and **GB10 (`sm_121`/`121a`)** across **111 SKUs**. Run `CUDA_VISIBLE_DEVICES=""
cuda-xray doctor --repo-dir . --json` once on a new host; skip ritual checklists and open `references/` only when triggered.

- **Single-device default:** Optimize `TP=1` on 1 GPU (`parallel-plan`); shard only for VRAM overflow or multi-GPU latency (**1 Worker per GPU**).
- **Cross-model reuse first:** Check proven patterns and local `experience` lessons before writing from scratch; keep explore rounds `<= 45 min` with `2-3` `nsys` traces per sprint.
- **2-Tier Verification & Hard Roofline-Stop:** Default parity is `kl_tol` (`max_kl=0.001`; `bit_exact` opt-in). Preserve fast parity-failing wins (`SALVAGE_CANDIDATE`) behind a toggle instead of reverting; `>= 85%` BW stops micro-tuning that kernel only,
  never fusion, PDL, drafters, or prefill dequant-once.
- **GB10 check:** Never copy `sm_120a` register-tight kernels verbatim to GB10 (`sm_121a`); verify GB10 `sm_121a` on CUDA 13.0 `ptxas -v` (13.1 can hide 4-32 B spills).

---

## The 4-Stage Loop (Start Here)

### Stage 1: `inspect` -- Profile & pick your path

Find what actually dominates wall time across decode, prefill (`--prefill`), all phases (`--all-phases`), or 1-pass trace attribution (`--baseline ... --merged ...`). When an external kernel library is configured, `inspect` automatically checks for matching
donors on high-priority bottlenecks.

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray inspect decode.sqlite --decode-only \
  --drafter-regex 'dfly|dflash' --drafter-bpw 6.0 --drafter-launches 120 \
  --state-file .cuda-xray/session_state.json --out next.json
CUDA_VISIBLE_DEVICES="" cuda-xray inspect prefill.sqlite --prefill \
  --prefill-tokens 2048 --active-params-b 20.0 --json
CUDA_VISIBLE_DEVICES="" cuda-xray inspect --baseline base.sqlite --merged merged.sqlite \
  --edited-kernels k1,k2 --decode-only --json
CUDA_VISIBLE_DEVICES="" cuda-xray inspect trace.sqlite --pdl --json
```

**4-Tier Ladder:**
- **TIER 0 (LAUNCH / FUSION / PDL):** Idle bubbles, host syncs, ungraphed loops, or fragmented launches -> megakernel fusion or PDL overlap.
- **Tier 1 (memory / L2 roofline):** BW/L2-bound GEMV/attention -> 128b/256b loads, L2 eviction hints, native `cvt`/MMA.
- **Tier 2 (compute / spills / occupancy):** Local spills, register/SMEM cliffs, or SM underfill -> cut spills, tune bounds, add split-K.
- **Tier 3 (knobs / flags):** Only after Tiers 0-2 are cleared; skip GPU micro-runs when a kernel's 2x Amdahl ceiling is `< 3%`.

**Branch Rule:**
- **1 dominant bottleneck** -> Stage 2 `check` -> Stage 3 `race`.
- **2+ high-ROI bottlenecks OR 3+ orthogonal edits (any tier)** -> bundle behind toggles (`split-plan` + `emit-toggle-header`) -> Stage 2 `check` -> Stage 4 `ablate` (Plackett-Burman / factorial on one warm server).

### Stage 2: `check` -- `<0.5s` CPU pre-gate

Run on CPU after every edit before touching a GPU. Checks spills, baseline register/spill diffs, divergent barriers, Lachesis `verify-sync` (`--from-ptx`, `verify_sync_gate`), Lean 4 `lean-proof` (auto-skips unprovable FP kernels), and optional cross-arch
`--target-arch`. Missing `lean`/`lake`/`evtchk` always warns loudly.

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_120a --entry my_kernel \
  --baseline prev_check.json --state-file .cuda-xray/session_state.json --nvcc-flag "-O3"
CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof gate --cu kernel.cu --arch sm_120a --entry my_kernel --graduation --json
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_120a --target-arch sm_121a --entry my_kernel
CUDA_VISIBLE_DEVICES="" cuda-xray check kernel.cu --arch sm_121a --ptxas-13-0 /usr/local/cuda-13.0/bin/ptxas --entry my_kernel
```

### Stage 3: `race` -- Fast isolated kernel loop & graduation

Use for single-bottleneck sprints. Scaffold a harness, compare 1v1 or batch `--tournament` variants against a shared oracle using `kl_tol` (`max_kl=0.001`) by default (`bit_exact` opt-in for integer/index/layout ops), salvage fast buggy winners
(`SALVAGE_CANDIDATE`) by isolating the first diff instead of flat reverting, and run `--graduate` once at sprint end.

```bash
cuda-xray race --scaffold my_kernel --out bench_base.cu
cuda-xray race --baseline bench_base.cu --candidate bench_cand.cu --arch sm_120a --entry my_kernel \
  --parity-mode kl_tol --shapes "M=1,N=4096;M=4,N=4096"
cuda-xray race --graduate --baseline bench_base.cu --candidate bench_cand.cu --entry my_kernel \
  --arch sm_120a --parity-mode kl_tol --max-kl 0.001 --baseline-kind autotuned --out grad_receipt.json
```

### Stage 4: `ablate` -- Batched multi-change warm-server screening

Screen multiple edits together on one warm server: `factorial` (2-3 factors), `pb` (4-5), `pb-foldover` (6+), or `loo` (verification). Tracks paired latency, acceptance rate (`tau`), throughput, `CONTROL_VARIANCE_DETECTED` (pin seed/depth and run replicated
ABBA rather than discarding), and paired comparators (`compare-prefill`, `compare-decode`, `compare-concurrency`, `compare-mixed-prefill`).

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray split-plan --sqlite base.sqlite --max-slices 4 --json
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

## Optional External Kernel Library (Pull -> Race -> Contribute Back)

Silent by default when unconfigured. When configured locally, `cuda-xray` bridges both read and write workflows:

1. **Find & pull donors:** `inspect` auto-queries on high-priority bottlenecks; inspect or export manually with `cuda-xray library match`, `show`, and `export` (always pass `--public-safe` in public repos).
2. **Contribute new winners:** Opt-in automatic write-back runs on executed `--tournament`, `ablate analyze`, and `--graduate --donor-id`; contribute brand-new graduated kernels with `cuda-xray library promote`.
3. **Log implementation troubles & traps:** Record reusable spill, sync, compiler, or parity pitfalls with `cuda-xray library record-trap`.

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray library match --arch sm_120a --op moe --public-safe --top 3 --json
CUDA_VISIBLE_DEVICES="" cuda-xray library show <kernel_id> --json
CUDA_VISIBLE_DEVICES="" cuda-xray library export <kernel_id> --out ./donors --with-bench --public-safe
CUDA_VISIBLE_DEVICES="" cuda-xray library promote <new_id> --source win.cu --arch sm_120a --op-family moe
CUDA_VISIBLE_DEVICES="" cuda-xray library record-trap <trap_id> --arch sm_120a --op moe --symptom "..." --why "..."
```

---

## Incremental Relink & Reference Map (Load ONLY When Triggered)

Incremental single-TU relink (CMake/Ninja, Zig, Make, Meson):
`CUDA_VISIBLE_DEVICES="" cuda-xray build-fast --build-dir build --tu src/kernels/foo.cu --plan --json`

| Reference | Load when you need... |
|---|---|
| [`references/VERDICTS_AND_GATES.md`](./references/VERDICTS_AND_GATES.md) | Full verdict/flag dictionary, exit codes, parity & salvage/variance playbooks, external library plugin protocol |
| [`references/WORKFLOWS.md`](./references/WORKFLOWS.md) | Engine profiling, `nsys`/`ncu`, WSL2, capture/replay |
| [`references/LACHESIS.md`](./references/LACHESIS.md) | CPU-only `verify-sync --from-ptx`, `evtchk`, and `lean-proof` |
| [`references/PLAYBOOK.md`](./references/PLAYBOOK.md) | Occupancy cliffs, stall menu, `dossier` (`--json-out dossier.json`), `ncu` permission fallback |
| [`references/RUNNER_CONTRACT.md`](./references/RUNNER_CONTRACT.md) | `--grad-mode`, `diff_spec.json`, wall receipts, telemetry |
| [`references/DISTRIBUTED.md`](./references/DISTRIBUTED.md) | `fabric-info`, `comm-bench`, `analyze-comm`, `fleet`, RoCEv2/NCCL |
| [`references/multi_gpu_tp_pp.md`](./references/multi_gpu_tp_pp.md) | `topo-info`, `parallel-plan`, single-host `analyze-comm`, TP/PP/EP |
| [`references/PORTABILITY.md`](./references/PORTABILITY.md) | `arch-check` (`sm_120a`/`sm_121a`, host ELF ISA, GB10 UMA) |

---

## Exit Codes (Summary)

- `0`: pass, keep, healthy, or graduated (`1`: usage, missing file, or invalid input).
- `2`: salvage candidate, control variance, pre-gate/parity/sync/Lean/drift failure, or unconfigured `library` action.
- `3`: policy or physics pre-gate block (`dossier` veto or cross-site collective block). See [`references/VERDICTS_AND_GATES.md`](./references/VERDICTS_AND_GATES.md) for the full table.
