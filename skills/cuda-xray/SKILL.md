---
name: cuda-xray
description: >-
  Engine-independent CUDA kernel optimization and verification runbook for NVIDIA GPUs
  (sm_86, sm_89, sm_120/120a, sm_121/121a). Use for offline compiler/SASS/PTX forensics,
  Nsight Compute/Systems profiling with ERR_NVGPUCTRPERM fallback, pre-gated <15 KB
  kernel dossiers for Gemini 4 Neon High optimization, dual-canary differential testing,
  warm palindromic ABBA variant picking with cold-L2 flushes, and independent Codex
  gpt-6.3-astra xhigh verification audits.
---

# CUDA X-Ray Optimization & Audit Runbook

Use [`./scripts/cuda-xray`](./scripts/cuda-xray) (or `cuda-xray` on `PATH`) as the engine-independent forensics, profiling, verification, and variant-selection gate across **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell consumer/workstation (`sm_120`/`sm_120a`)**, and **Blackwell GB10 unified memory (`sm_121`/`sm_121a`)**.

Adapted from and crediting [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray) by Jason Titus (MIT License).

---

## Role Split: Optimization vs. Independent Audit

| Role | Model / Effort | Scope & Hard Rules |
|---|---|---|
| **Kernel Optimizer** | **Gemini 4 Neon High** | Consumes `<15 KB` `cuda-xray dossier` only (never raw build trees or multi-thousand-line profiler logs). Tests **one bounded structural hypothesis per turn** grounded in SASS/PTX cliffs and `STALL_TO_TRANSFORM_MENU`. Respects the persistent **hard 2-attempt cap**. |
| **Independent Auditor** | **Codex gpt-6.3-astra xhigh** | Independently reviews the optimizer's diff, static `analyze` report, `diff-test` receipt, `pick` ABBA telemetry/CIs, and `world-model` log. Verifies no bypassed pre-gate, no missing odd-tail coverage, no warm-L2 bias, no clock/thermal drift, and no toolchain mismatch across A/B arms. |

---

## Step-by-Step Workflow (Engine-Independent)

### 1. Ground the Target Hardware & Toolchain (Offline Safe)

```bash
./scripts/cuda-xray chip-info --chip <sku_or_arch>
./scripts/cuda-xray toolchain --arch <sm_86|sm_89|sm_120|sm_120a|sm_121|sm_121a>
```

- Curated reference specs (`curated_reference`) and live queries (`live_query`, via `--live`) are strictly separated.
- Before any A/B comparison, record and compare toolchains (`cuda-xray toolchain --compare-parent ... --compare-candidate ...`) so you never measure a compiler change instead of a kernel change.

### 2. Rank Real Hotspots & Capture Shapes (`profile`, `capture`)

```bash
./scripts/cuda-xray profile --ncu-csv ncu.csv --nsys-csv nsys.csv --chip <sku> --ideal-bytes <bytes> --out profile.json
# Or capture launch shapes from any engine via LD_PRELOAD hook or cuda_xray_hook.h:
./scripts/cuda-xray capture --build-hook-so ./build/libcuda_xray_capture.so
./scripts/cuda-xray capture --ld-preload ./build/libcuda_xray_capture.so --out capture.json -- <engine_cmd>
```

- Inspect `timeline.top_kernels`, `timeline.host_gap_pct`, `timeline.cuda_graphs`, `kernel_metrics.sol_bw_pct`, `kernel_metrics.sol_compute_pct`, `kernel_metrics.top_stalls`, `kernel_metrics.roofline`.
- If `ncu` hits `ERR_NVGPUCTRPERM`, `profile` falls back to `--fallback-cmd` (CUDA events runner) and lists every unmeasured hardware counter in `missing_metrics`. **Never treat missing metrics as zero.**

### 3. Run Offline Compiler / SASS / PTX Forensics (`analyze`)

```bash
./scripts/cuda-xray analyze path/to/kernel.cu --arch sm_120a --block-threads 256 --out analyze.json
```

- Works on `.cu`, `.ptx`, and `.cubin` with zero GPU calls and without assuming `nvdisasm` is installed (gracefully falls back to PTX + `ptxas -v` + `cuobjdump --dump-resource-usage` when `nvdisasm` is absent).
- Check:
  - `registers`, `spill_stores`, `spill_loads`, `stack_bytes`, `smem_bytes`
  - `occupancy.next_register_cliff` and `occupancy.next_smem_cliff` — always inspect `other_constraints_blocking` before chasing register cuts that cannot unlock a block due to SMEM or warp limits.
  - `bar_sync_count` and every entry in `heuristics` (`kind == "heuristic"` — verify runtime behavior in Nsight Compute).
  - `fp8_nvfp4_isa_notes`: remember `sm_120`/`sm_121` do **not** have Hopper `wgmma` or datacenter `sm_100` `tcgen05`/TMEM, and block-scaled NVFP4 / TMA PTX requires the `a` suffix (`sm_120a` / `sm_121a`).

### 4. Enforce the Pre-Gate & Assemble the Neon High Dossier (`dossier`)

```bash
./scripts/cuda-xray dossier \
  --kernel <kernel_name> \
  --arch <sm_arch> \
  --chip <sku> \
  --source path/to/kernel.cu \
  --analysis-json analyze.json \
  --profile-json profile.json \
  --world-model world_model.json \
  --hypothesis "<one structural hypothesis>" \
  --out dossier.md
```

- **Hard Pre-Gate Rules:**
  - Must have `>= 15%` SOL headroom **OR** `>= 2%` E2E share (exclusive of overlap).
  - SOL `>= 88%` blocks `structural` micro-tweaks (switch to `byte_volume`, `fusion`, or `algorithmic`).
  - **Persistent hard 2-attempt cap:** once `failed_structural_attempts >= 2` in `world_model.json`, `dossier` exits with code 3 (`BLOCK_HARD_STOP_ATTEMPTS`). Do not retry micro-tweaks on that kernel.
- Record every completed attempt immediately:
  ```bash
  ./scripts/cuda-xray world-model add --file world_model.json --target <kernel> --id a1 \
    --kind structural --hypothesis "<hypothesis>" --status KEEP|REJECT --delta "<delta>" --why "<evidence>"
  ```

### 5. Mandatory Differential Verification Before Benchmarking (`diff-test`)

```bash
./scripts/cuda-xray diff-test --spec spec.json --out diff_receipt.json
```

- Tests **both aligned and odd M/N/K tail shapes** automatically.
- Wraps every output buffer in **leading AND trailing guard canaries** (`0xDEADBEEF` / `0xCAFEBABE`) plus **interior poison** (`0x7FC0BEEF` / `0x7E01` / `0xA5`).
- Hashes all read-only input buffers before and after execution (`INPUT_CORRUPTION` check).
- Rejects any canary corruption, unwritten poison, NaN/Inf, size mismatch, or tolerance/bitwise failure.
- Emits a tamper-evident `receipt_digest` bound to variant binary SHA-256s, device identity, and shapes.

### 6. Warm Palindromic ABBA Selection (`pick`, `read-pick`)

```bash
./scripts/cuda-xray pick \
  --spec spec.json \
  --diff-receipt diff_receipt.json \
  --rounds 3 --warmup 2 \
  --l2-flush-mib 192 \
  --cache ~/.cuda-xray/pick.json
```

- Refuses to run without a valid, matching `diff_receipt.json` (`REFUSED_DIFF_TEST`).
- Requires actual cold-L2 flush strictly `> 128 MiB` **and** strictly `> device L2` between every timed launch, verified from runner telemetry (`l2_flushed_bytes`).
- Rejects runs with SM clock drift, power drift, thermal drift, or ABBA baseline drift (`REJECTED_DRIFT`).
- Computes paired Student-t 95% CIs and anytime-valid Normal-Mixture SPRT CIs; persists winners per SM architecture in `pick.json`.
- Engines query winners at startup via `cuda-xray read-pick` (returns `null` on miss or hash mismatch — never guesses).

---

## Independent Audit Checklist (Codex gpt-6.3-astra xhigh)

Before accepting any optimization PR or winner entry, the independent auditor must verify:

1. **Pre-gate integrity:** `dossier` passed (`>= 15%` SOL headroom or `>= 2%` E2E share) and `world_model.json` reflects all failed structural attempts (`< 2`).
2. **Static soundness:** `analyze` shows zero unexpected register spills (`spill_stores == 0`, `spill_loads == 0`, `stack_bytes == 0`), valid SMEM within 99 KiB opt-in limit, and ISA instructions legal for the declared SM (`sm_86`, `sm_89`, `sm_120`/`120a`, `sm_121`/`121a`).
3. **Correctness receipt:** `diff_receipt.json` has `ok == true`, `parity_passed == true`, intact `receipt_digest`, both `has_aligned_case` and `has_odd_tail_case`, clean leading/trailing canaries, zero unwritten poison, zero NaN/Inf, and binary SHA-256 matching the benchmarked artifacts.
4. **Measurement validity:** `pick` ran warm palindromic ABBA with verified `l2_flushed_bytes > max(128 MiB, L2)`, `drift.ok == true`, matching A/B toolchains, and a statistically significant paired 95% CI excluding 0%.
5. **Scope & honesty:** Report exact SM targets tested vs. untested, explicit `missing_metrics` if `ERR_NVGPUCTRPERM` occurred, and never claim isolated microbench speedups as end-to-end engine gains without separate E2E confirmation.
