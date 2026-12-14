# CUDA X-Ray (`cuda-xray`)

**Zero-dependency offline compiler forensics, Nsight profiling, dual-canary differential verification, and warm ABBA variant selection for NVIDIA CUDA kernels (`sm_86`, `sm_89`, `sm_120`/`120a`, `sm_121`/`121a`).**

Concept, workflow architecture, and MIT license adapted from and crediting [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray) by Jason Titus (`Copyright (c) 2026 Jason Titus`).

---

## Premise & Priors

1. **Source text does not predict CUDA occupancy or speed.** Registers allocate in 256-register warp chunks across 4 SM sub-partitions; shared memory allocates in 128-byte blocks against a 100 KiB SM pool after adding NVIDIA's **1,024 B runtime SMEM reservation per CTA** (matching `cuda_occupancy.h`); on CC 12.x (`sm_120`/`sm_121`), hardware barrier count (`24 / barriers_used`) also caps active CTAs per SM.
2. **Never authorize a benchmark or cache entry on stale or incomplete evidence.** Modern Ada and Blackwell GPUs carry 64–128 MiB L2 caches and dynamic boost clocks. Timing requires a verified `diff-test` receipt bound via an unkeyed SHA-256 canonical manifest to the exact on-disk binaries, runner executables, ordered variant roles, timed workload `base_shape`, device identity, and toolchain—plus verified cold-L2 flushes (`> 128 MiB` **and** `> actual device L2`) and fresh finite SM clock/power/temperature telemetry on every timed slot.
3. **Never burn optimization turns on unmeasured, saturated, or exhausted kernels.** `dossier` blocks when evidence is missing (`BLOCK_MISSING_EVIDENCE`), vetoes structural micro-tweaks at `>= 88%` SOL (`BLOCK_SOL_SATURATED`), requires `>= 15%` SOL headroom **OR** `>= 2%` E2E share, and enforces a persistent **hard 2-attempt cap** on failed structural hypotheses via a locked `world_model.json`.
4. **Separate curated reference specs from live hardware queries.** Offline analysis and CI never touch a GPU. Architecture-level occupancy constants are aligned with CUDA 13.1 `cuda_occupancy.h`; board-specific SKU datasheet fields (SM count, L2, BW, TDP) are explicitly tagged as `datasheet_estimate_fields` and kept separate from `--live` `nvidia-smi` / CUDA runtime queries.

---

## Core Intuition

CUDA kernel optimization runs as a **five-stage closed loop** with fail-closed gates between stages:

1. **Target & Ceiling (`chip-info`, `toolchain`)** — Inspect verified architecture limits (`--arch sm_86|sm_89|sm_120|sm_120a|sm_121|sm_121a`) or exact curated SKUs (`--chip rtx_5090`, `--chip gb10`), keeping live queries separate (`--live`) and verifying A/B compiler toolchains match.
2. **Offline Compiler Forensics (`analyze`)** — Analyze `.cu`, `.ptx`, or `.cubin` offline via `nvcc -Xptxas=-v`, `ptxas -v`, and `cuobjdump` (`--dump-elf`, `--dump-resource-usage`, `--dump-sass`, `--dump-ptx`). Verifies cubin ELF target agreement, normalizes `sm_120*`/`sm_121*` 1 KiB reserved SMEM once, reports unavailable counts explicitly as `null` when absent, and gracefully falls back to PTX when `nvdisasm` is not installed.
3. **Real Measurement (`profile`, `capture`, `replay`)** — Auto-discovers `ncu` and `nsys` in `PATH` and `/opt/nvidia/nsight-*`. Parses all three real Nsight Compute CSV formats (default labels, `--print-metric-name name --print-units base`, and `--page raw`) plus Nsight Systems `cuda_gpu_trace` CSV/text with per-device interval-sweep exclusive time. On `ERR_NVGPUCTRPERM`, falls back **only** to an explicit validated `--fallback-cmd` timing adapter while listing every missing hardware counter in `missing_metrics`.
4. **Pre-Gated Dossier (`dossier`, `world-model`)** — Combines matched static forensics, matched profiler stalls/SOL, and architecture-valid `STALL_TO_TRANSFORM_MENU` hints into a strict `< 15 KB` (`<= 14,999` bytes) packet backed by a required, lock-protected `--world-model` file. `--force` emits diagnostics only and still exits `3` when blocked.
5. **Diff-Test Before Pick (`diff-test` → `pick` → `read-pick`)** — Verifies the exact deployment `base_shape`, an aligned case, and real odd/vector-residue tail cases (`mod 4 in {1, 2, 3}` and `mod 32 != 0`) with leading & trailing guard canaries, interior poison (with dual-poison disambiguation for integer `u8` `0xA5`), and read-only input post-image immutability checks. Only a valid, matching receipt unlocks warm palindromic ABBA timing, cold-L2 flushes, telemetry/drift checks, fixed-horizon log-space paired Student-t 95% CIs with Holm-Bonferroni correction across multiple candidates, and per-SM `pick.json` caching.

---

## Quick Start

### Prerequisites

| Mode | Required Tools | Notes |
|---|---|---|
| **Offline CPU CLI & Tests** | Python `>= 3.9` (pure stdlib, `dependencies = []`), CUDA Toolkit `nvcc`/`ptxas`/`cuobjdump` (tested on CUDA 13.1.115 + GNU 15.2.0; `sm_120`/`sm_121` require CUDA 12.8+), C compiler (`cc`) for LD_PRELOAD hook | Zero GPU required; `nvdisasm` optional (PTX/resource fallback activates with explicit limitation when absent) |
| **Live GPU Profiling & Picking** | NVIDIA driver + GPU, `nvidia-smi`, optional Nsight Compute (`ncu`) / Nsight Systems (`nsys`) in `PATH` or `/opt/nvidia/nsight-*` | Without `ERR_NVGPUCTRPERM` counter privileges, supply `--fallback-cmd` for CUDA-event timing; unmeasured hardware counters stay explicit in `missing_metrics` |

### 1. Install (zero Python dependencies)

```bash
pip install -e .
# Or run directly via the symlink-safe wrapper on a clean PATH:
./skills/cuda-xray/scripts/cuda-xray --help
```

### 2. Inspect curated SM targets, SKUs & discovered toolchain (CPU-only)

```bash
cuda-xray chip-info --list
cuda-xray chip-info --arch sm_120a
cuda-xray chip-info --chip rtx_pro_6000_blackwell
cuda-xray chip-info --chip gb10
cuda-xray toolchain --arch sm_120a
```

### 3. Analyze `.cu`, `.ptx`, or `.cubin` offline

```bash
cuda-xray analyze src/cuda_xray/native/cuda_xray_runner.cu --arch sm_120a --block-threads 256 --out analyze.json
cuda-xray analyze kernel.ptx --arch sm_89 --block-threads 128 --out analyze_ptx.json
cuda-xray analyze kernel.cubin --arch sm_121a --block-threads 256 --out analyze_cubin.json
```

### 4. Profile, capture & replay arbitrary engines

```bash
# Parse saved Nsight Compute (labels, metric names, or raw page) and Nsight Systems exports offline
cuda-xray profile --ncu-csv ncu.csv --nsys-csv trace.csv --chip rtx_5090 --ideal-bytes 67108864 --out profile.json

# Live profiling with explicit CUDA-events fallback when ncu hits ERR_NVGPUCTRPERM
cuda-xray profile --chip rtx_5090 \
  --fallback-cmd "./cuda_xray_runner --mode bench --variant base --n 1048576 --l2-flush-mib 192" \
  --out profile.json -- ./my_engine

# Build LD_PRELOAD hook (CPU-only; target binary must use --cudart=shared) or ingest nsys CSV
cuda-xray capture --build-hook-so ./build/libcuda_xray_capture.so
cuda-xray capture --from-nsys trace.csv --out capture.json
cuda-xray replay capture.json -- ./my_replay_harness --kernel {kernel} --grid {grid} --block {block}
```

### 5. Build a pre-gated `< 15 KB` kernel dossier & track persistent attempts

```bash
cuda-xray dossier \
  --kernel example_axpy_vec4 \
  --arch sm_120a \
  --chip rtx_5090 \
  --analysis-json analyze.json \
  --profile-json profile.json \
  --world-model world_model.json \
  --out dossier.md

# Record a kept or rejected structural attempt (hard stop triggers at 2 failed structural attempts)
cuda-xray world-model add --file world_model.json --target example_axpy_vec4 --id a1 \
  --kind structural --hypothesis "vectorize loads to float4" --status KEEP --delta "+18.4%"
cuda-xray world-model add --file world_model.json --target example_axpy_vec4 --id a2 \
  --kind structural --hypothesis "unroll 8x with extra accumulators" --status REJECT --delta "-1.2%"
```

### 6. Build the executable CUDA runner & run `diff-test` → `pick` → `read-pick`

Build the bundled runner (CPU-only build; use `--cudart=shared` if testing `LD_PRELOAD`):

```bash
nvcc -O3 -arch=sm_120a src/cuda_xray/native/cuda_xray_runner.cu -o ./cuda_xray_runner
```

Write a complete `spec.json` with two `N`-element float inputs, exact deployment/timed `N`, guards, and runner commands (note: `pick` requires fresh finite `clock_sm_mhz`, `power_w`, and `temp_c` per timed slot—wrap `./cuda_xray_runner --mode bench` with an `nvidia-smi` telemetry sampler in live GPU runs):

```json
{
  "id": "example_axpy.n1048576",
  "output_dtype": "f32",
  "parity_mode": "bit_exact",
  "atol": 0.0,
  "rtol": 0.0,
  "canary_bytes": 256,
  "seed": 1337,
  "output_elements": "N",
  "base_shape": {"N": 1048576},
  "inputs": [
    {"name": "a", "elements": "N", "dtype": "f32", "init": "rand"},
    {"name": "b", "elements": "N", "dtype": "f32", "init": "rand"}
  ],
  "device": {
    "name": "NVIDIA GeForce RTX 5090",
    "sm_arch": "sm_120a",
    "l2_cache_mib": 96.0
  },
  "variants": [
    {
      "label": "base",
      "binary": "./cuda_xray_runner",
      "function_name": "example_axpy_base",
      "diff_cmd": ["./cuda_xray_runner", "--mode", "diff", "--variant", "base", "--input-a", "{input_a}", "--input-b", "{input_b}", "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}"],
      "bench_cmd": ["./bench_with_telemetry.sh", "--variant", "base", "--n", "{N}", "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}"]
    },
    {
      "label": "vec4",
      "binary": "./cuda_xray_runner",
      "function_name": "example_axpy_vec4",
      "diff_cmd": ["./cuda_xray_runner", "--mode", "diff", "--variant", "vec4", "--input-a", "{input_a}", "--input-b", "{input_b}", "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}"],
      "bench_cmd": ["./bench_with_telemetry.sh", "--variant", "vec4", "--n", "{N}", "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}"]
    }
  ]
}
```

Run verification, selection, and verified cache lookup:

```bash
cuda-xray diff-test --spec spec.json --out diff_receipt.json
cuda-xray pick --spec spec.json --diff-receipt diff_receipt.json --rounds 3 --warmup 2 --l2-flush-mib 192 --cache ~/.cuda-xray/pick.json --out pick_result.json

# Verified engine-side lookup requires workload_digest and expected winner binary SHA-256:
cuda-xray read-pick \
  --spec-id example_axpy.n1048576 \
  --sm sm_120a \
  --workload-digest "<workload_digest_from_pick_result>" \
  --expected-sha256 "<winner_binary_sha256>" \
  --cache ~/.cuda-xray/pick.json
```

**Expected failure examples (all fail closed with exit code 2 or 3 and zero cache writes):**
- Mutating `spec.json` (`base_shape`, `function_name`, `bench_cmd`, binary bytes) after `diff-test` → `pick` exits `2` with `REFUSED_DIFF_TEST`.
- Omitting clock/power/temperature telemetry or exceeding drift thresholds → `pick` exits `2` with `REFUSED_MISSING_TELEMETRY` or `REJECTED_DRIFT`.
- Passing `--l2-flush-mib 128` (or `<= device L2`) → `pick` exits `2` with `REFUSED_L2_FLUSH`.
- Running `dossier` with no SOL/E2E evidence or after 2 failed structural attempts → exits `3` (`BLOCK_MISSING_EVIDENCE` / `BLOCK_HARD_STOP_ATTEMPTS`, even with `--force`).

---

## Supported Target Architectures & Curated SKUs

| SM Target | Architecture | Curated Reference SKUs (`--chip`) | Max Warps / Blocks / Barriers per SM | SMEM / Block (Opt-In User + 1 KiB Rsvd) | Native FP8 / NVFP4 / TMA |
|---|---|---|---:|---:|---|
| `sm_86` | Ampere | `rtx_3090`, `rtx_3080` | 48 / 16 / 16 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | No FP8, no NVFP4, no TMA (`cp.async` + `mma.sync` FP16/BF16/INT8) |
| `sm_89` | Ada Lovelace | `rtx_4090`, `rtx_4080`, `rtx_6000_ada` | 48 / 24 / 24 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Native FP8 `mma.sync` k32 (`QMMA`); no NVFP4, no TMA |
| `sm_120` / `sm_120a` | Blackwell | `rtx_5090`, `rtx_pro_6000_blackwell`, `rtx_pro_4500_blackwell`, `rtx_5060_ti` | 48 / 24 / 24 (caps occ) | 99 KiB + 1 KiB (100 KiB/SM) | FP8 k32 & 1D TMA on base `sm_120`; block-scaled NVFP4 (`kind::mxf4nvf4`) requires `sm_120a`; no `wgmma`/`tcgen05` |
| `sm_121` / `sm_121a` | Blackwell (GB10) | `gb10` (~273 GB/s unified LPDDR5X) | 48 / 24 / 24 (caps occ) | 99 KiB + 1 KiB (100 KiB/SM) | FP8 k32 & 1D TMA on base `sm_121`; block-scaled NVFP4 (`kind::mxf4nvf4`) requires `sm_121a`; no `wgmma`/`tcgen05` |

---

## Agent Skill

Symlink `skills/cuda-xray` into your agent skill directory (the wrapper resolves symlinks physically via `readlink -f`, so it works even on a clean `PATH`):

```bash
mkdir -p ~/.agents/skills
ln -sfn "$(pwd)/skills/cuda-xray" ~/.agents/skills/cuda-xray
```

See [`skills/cuda-xray/SKILL.md`](skills/cuda-xray/SKILL.md) for the Gemini 4 Neon High optimization and Codex gpt-6.3-astra xhigh audit runbook.

---

## License & Attribution

Licensed under the MIT License — see [`LICENSE`](LICENSE).
Concept, workflow structure, and verification philosophy adapted from [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray), Copyright (c) 2026 Jason Titus.
