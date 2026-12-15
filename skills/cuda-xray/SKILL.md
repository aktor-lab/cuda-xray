---
name: cuda-xray
description: >-
  Make local AI, inference engines, and CUDA kernels run faster on NVIDIA GPUs
  (sm_86, sm_89, sm_120/120a, sm_121/121a). Use when profiling or optimizing
  llama.cpp, vLLM, SGLang, PyTorch, Triton, or custom CUDA kernels: GPU contention
  preflight, offline SASS/PTX compiler forensics, Nsight Compute/Systems profiling,
  hotspot-to-source mapping, pre-gated <15 KB kernel dossiers, dual-canary
  differential testing, cold-L2 ABBA variant picking, and end-to-end served-engine
  verification.
---

# CUDA X-Ray Optimization Runbook

Use [`./scripts/cuda-xray`](./scripts/cuda-xray) for every command below (resolves symlinks physically, prefers repo `.venv`, works on a clean `PATH`).

Supported: **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell (`sm_120`/`120a`, live-verified on RTX PRO 6000 Blackwell)**, and **Blackwell GB10 (`sm_121`/`121a`)** across **111 primary-source NVIDIA SKUs**. Datacenter `sm_80`/`sm_90`/`sm_100`/`sm_103` and Turing `sm_75` fail closed.

> **Read references on demand:**
> - [`references/WORKFLOWS.md`](./references/WORKFLOWS.md) -- End-to-end loops (`llama.cpp`, `vLLM`, `SGLang`, PyTorch/Triton, custom CUDA).
> - [`references/PLAYBOOK.md`](./references/PLAYBOOK.md) -- Occupancy cliffs, stall-to-transform menu, 88% SOL pivots, Linux `ERR_NVGPUCTRPERM`, capture caveats.
> - [`references/RUNNER_CONTRACT.md`](./references/RUNNER_CONTRACT.md) -- `runner_spec.json`, `diff_spec.json`, `cuda_generic_runner.cu`, `cuda-xray-app-wall-receipt/1`, runner JSON, telemetry, exit codes.

## Role Split: Optimizing Agent vs. Independent Verification

| Role | Scope & Hard Rules |
|---|---|
| **Optimizing Agent** | Runs preflight, profiles hotspots, consumes the `< 15 KB` pre-gated `dossier`, and tests **one bounded hypothesis per turn** grounded in SASS/PTX cliffs and measured stalls. Respects the **88% SOL saturation veto** and persistent **hard 2-attempt cap** on failed structural edits. |
| **Independent Verification** | Independently audits the diff, `analyze` report, `diff-test` manifest/receipt, `pick` ABBA raw samples/telemetry/CIs, `world-model` log, and E2E `llmprobe` results before accepting a speedup or cached winner. |

---

## Core Workflow (Engine-Independent)

### 1. Preflight GPU Contention, Hardware & Toolchain

Never dump raw `chip-info --list` (362 KB) or raw `chip-info --arch <sm>` (117 KB) into agent context. Always use `--live`, `--brief`, or a single `--chip <sku_key>`. Passing `--out <file>` writes full JSON to disk and prints a concise summary to stdout.

```bash
# Check for competing GPU processes or active locks before any timing
./scripts/cuda-xray worker-status

# Detect live GPU and match against the curated catalog (preferred on GPU hosts)
./scripts/cuda-xray chip-info --live

# Offline-safe compact lookups (CPU-only)
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --list --brief
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --arch sm_120a --brief
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --chip rtx_5090

# Verify CUDA/Nsight tools or compare A/B build toolchains (both flags required together)
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray toolchain --arch sm_120a
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray toolchain --compare-parent parent_tc.json --compare-candidate cand_tc.json
```

### 2. Profile Hotspots & Map to Source (`profile`, `analyze-trace`)

Run live profiling with bounded Nsight Compute launches and a verified wall-time receipt, or ingest traces captured manually:

```bash
# Live profiling with bounded NCU launches + verified same-run wall receipt
./scripts/cuda-xray profile \
  --chip rtx_5090 \
  --emit-wall-receipt wall_receipt.json \
  --keep-sqlite trace.sqlite \
  --launch-skip 10 --launch-count 20 \
  --out profile.json -- ./my_engine --prompt-len 512 --gen-len 128

# Map top-N profiled hotspots to .cu/.cubin/.ptx files and print analyze/dossier commands
./scripts/cuda-xray analyze-trace --profile-json profile.json --src-dir ./src --top-n 5 --out trace_map.json
```

**Manual Nsight producer commands:**

```bash
# Nsight Systems timeline (no admin counter privileges required)
nsys profile -t cuda,nvtx --stats=false -o trace_run -- ./my_engine --bench
nsys export --type sqlite --force-overwrite true -o trace.sqlite trace_run.nsys-rep

# Nsight Compute CSV (mangled names required for lossless C++ overload matching)
ncu --csv --kernel-name-base mangled --print-kernel-base mangled --rename-kernels 0 \
  --launch-skip 10 --launch-count 20 -- ./my_engine --bench > ncu.csv

# Offline ingestion
./scripts/cuda-xray profile --ncu-csv ncu.csv --nsys-sqlite trace.sqlite \
  --app-wall-receipt wall_receipt.json --chip rtx_5090 --out profile.json
```

- **Non-privileged Linux (`ERR_NVGPUCTRPERM`):** `nsys` needs no counter privileges (`profile --emit-wall-receipt --keep-sqlite ...` establishes verified E2E share `>= 2%`). Unlock `ncu` via `NVreg_RestrictProfilingToAdminUsers=0` (see `references/PLAYBOOK.md`).
- **WSL2 & locked-down fallback:** Linux `modprobe` does not apply on WSL2—enable `ncu` on Windows (**NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> Allow access to all users**), then run `wsl --shutdown`. If both `ncu` and `nsys` (`nsys_no_kernel_activity`) are blocked, stay in `cuda-xray`: `analyze` (PTX/SASS) + `profile --fallback-cmd` / `cuda_xray_hook.h` (`CUDA_XRAY_TIME_LAUNCH`) + `diff-test` + `pick` ABBA (see `references/WORKFLOWS.md`).
- **Shape capture & replay:** Prefer `--from-nsys-sqlite` over `LD_PRELOAD` (unsupported on static `cudart` / CUDA 13.1+ shared `<<<...>>>`), or include `src/cuda_xray/native/cuda_xray_hook.h`:
  ```bash
  ./scripts/cuda-xray capture --from-nsys-sqlite trace.sqlite --engine llama_cpp --out capture.json
  ./scripts/cuda-xray replay capture.json --out replay.json --kernel my_kernel -- \
    ./my_replay_harness --kernel {kernel} --shape-id {shape_id} --grid {grid} --block {block} --smem {shared_mem_bytes}
  ```

### 3. Run Offline Compiler Forensics (`analyze`)

```bash
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray analyze path/to/kernel.cu --arch sm_120a --block-threads 256 --out analyze.json
```

- Works on `.cu`, `.ptx`, and `.cubin` with zero GPU calls (`nvdisasm` optional).
- Models `cuda_occupancy.h` 1,024 B runtime SMEM reservation per CTA and CC 12.x hardware barrier caps (`24 / barriers_used`). Never fabricates registers/occupancy when compiler tools are absent (fields stay `null` in `unavailable_fields`).
- Skip closed-source vendor kernels (`cuBLAS`/`cuDNN`) for source edits; target your engine's own kernels or graph/fusion boundaries instead.

### 4. Enforce the Pre-Gate & Assemble Dossier (`dossier`, `world-model`)

```bash
./scripts/cuda-xray dossier \
  --kernel my_kernel \
  --chip rtx_5090 \
  --source path/to/kernel.cu \
  --analysis-json analyze.json \
  --profile-json profile.json \
  --world-model world_model.json \
  --hypothesis "vectorize weight loads to 128-bit ld.global.nc.v4" \
  --hypothesis-class structural \
  --json-out dossier.json \
  --out dossier.md
```

- **Auto-derived `--arch`:** Passing `--chip` derives `--arch` automatically and fails closed if an explicit `--arch` conflicts.
- **Repeated NCU launches:** Use `--ncu-launch-id <id>` to select a specific launch row, or let `dossier` apply conservative aggregation.
- **Pre-gate rules (exit code `3` when blocked):**
  - Requires measured NCU SOL headroom (`>= 15%`, or `> 15%` with `--strict-sol-headroom`) **OR** verified same-run whole-app E2E share `>= 2%` (GPU-only span is diagnostic only).
  - **88% SOL veto (`BLOCK_SOL_SATURATED`):** Blocks `structural` edits; pivot `--hypothesis-class` to `byte_volume`, `fusion`, or `algorithmic`.
  - **Hard 2-attempt cap (`BLOCK_HARD_STOP_ATTEMPTS`):** Blocks after 2 failed `structural` attempts in locked `world_model.json`.
  - **Degraded / manual modes never authorize:** `UNPRIVILEGED_TIMING_ONLY` (`--fallback-cmd` without SOL/E2E) and `--diagnostic-manual-override` keep `authorized=false` (exit `3`).
- **Record every attempt** (all hypothesis classes supported):
  ```bash
  ./scripts/cuda-xray world-model add --file world_model.json --target my_kernel --dossier-json dossier.json \
    --id a1 --kind structural --hypothesis "vectorize loads" --status KEEP --arch sm_120a --delta "+11.2%" --why "reduced lg_throttle"
  ```

### 5. Mandatory Differential Test Before Timing (`diff-test`)

Use the bundled generic CUDA Driver API runner (`src/cuda_xray/native/cuda_generic_runner.cu`, taking per-variant `--spec runner_spec.json` with `--validate-spec`, `--mode diff|bench`, `--device-info`) invoked from your experiment comparison `diff_spec.json` (see `references/RUNNER_CONTRACT.md`):

```bash
./scripts/cuda-xray diff-test --spec diff_spec.json --out diff_receipt.json
```

- Tests exact `base_shape`, warp-aligned (`% 32 == 0`), and every missing mod-4 residue `{1, 2, 3}` with dual guard canaries, interior poison, and read-only input readback.
- Emits a SHA-256 canonical manifest receipt (`cuda-xray-diff-receipt/3`) bound to binaries, scripts, workload, device UUID, and toolchain.

### 6. Cold-L2 ABBA Selection (`pick`, `read-pick`) & E2E Proof (`llmprobe`)

```bash
# Warm palindromic ABBA with built-in NVML/nvidia-smi telemetry and rotated schedules
./scripts/cuda-xray pick \
  --spec diff_spec.json \
  --diff-receipt diff_receipt.json \
  --auto-telemetry \
  --rotate-schedule \
  --rounds 3 --warmup 2 \
  --l2-flush-mib 192 \
  --cache ~/.cuda-xray/pick.json \
  --out pick_result.json

# Verified engine-side lookup of the cached winner
./scripts/cuda-xray read-pick --spec-id my_kernel.n1048576 --sm sm_120a \
  --spec diff_spec.json --workload-digest "<workload_digest>" --expected-sha256 "<winner_binary_sha256>" \
  --cache ~/.cuda-xray/pick.json

# End-to-end served-engine ABBA verification (OpenAI HTTP /v1/chat/completions or CLI e.g. llama-bench)
./scripts/cuda-xray llmprobe --baseline-cmd "<base_engine_cmd>" --candidate-cmd "<cand_engine_cmd>" --rounds 3 --out llmprobe.json
```

- Tied or inconclusive `pick` runs return `NO_WINNER` (`cache_written: false`) and leave `pick.json` byte-for-byte unchanged.
- Pass `--require-raw-telemetry` to enforce non-empty `telemetry_samples` and `binary_sha256` on every timed slot.

---

## Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Pass / authorized / valid match |
| `1` | Runtime, argument, usage, or cache-miss error |
| `2` | Differential test, telemetry, drift, toolchain, or verification gate failure |
| `3` | Blocked by `dossier` admissibility pre-gate (even with `--force`) |

## Independent Verification Checklist

Before accepting any optimization PR or cached winner, independently verify:

1. **Pre-gate integrity:** `dossier` exited `0` with `authorized == true` (no `--diagnostic-manual-override`), locked `world_model.json` reflects all attempts (`failed_structural_attempts < 2`), and target cleared measured SOL headroom (`>= 15%`) or verified same-run E2E share (`>= 2%`).
2. **Static soundness:** `analyze` shows `ok == true`, matching ELF SM target, zero unexpected register spills, valid `cuda_occupancy.h` resource accounting, and legal ISA for the target SM.
3. **Correctness receipt:** `diff_receipt.json` has `ok == true`, `eligible_for_pick == true`, valid `receipt_sha256`/`manifest_sha256`, aligned + odd-tail coverage, intact dual canaries, zero unwritten poison, and verified input readback.
4. **Measurement validity:** `worker-status` was clear, `pick` ran `>= 2` warm palindromic ABBA rounds with `l2_flushed_bytes > max(128 MiB, L2)`, complete UUID-matched in-window telemetry, `drift.ok == true`, matching A/B toolchains, and Holm-Bonferroni log-space paired Student-t significance.
5. **E2E & scope honesty:** Never claim isolated kernel timings as end-to-end engine gains without `llmprobe` E2E proof; report explicit `missing_metrics` whenever `ERR_NVGPUCTRPERM` occurred.
