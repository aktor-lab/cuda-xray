# CUDA X-Ray (`cuda-xray`)

**Zero-dependency offline compiler forensics, Nsight profiling, dual-canary differential verification, and warm ABBA variant selection for NVIDIA CUDA kernels (`sm_86`, `sm_89`, `sm_120`/`120a`, `sm_121`/`121a`).**

Adapted from and crediting [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray) by Jason Titus (MIT License, Copyright (c) 2026 Jason Titus).

---

## Premise & Priors

1. **Source text does not predict CUDA occupancy or speed.** Register allocation happens in 256-register warp chunks across 4 SM sub-partitions; shared memory allocates in 128-byte blocks against a 100 KiB SM pool (99 KiB opt-in per CTA). Crossing a single register cliff (`40 -> 41` regs/thread) or SMEM cliff (`50 KiB -> 50.125 KiB`) can cut active warps on one SM generation while leaving another unchanged.
2. **Never trust a microbenchmark without cold L2, drift checks, and a bound diff-test.** Modern Ada and Blackwell GPUs carry 64–128 MiB L2 caches and aggressive boost clocks. Unflushed runs measure warm-L2 illusions; unbracketed runs measure thermal throttling; unchecked variants ship silent tail-bounds bugs.
3. **Never burn optimization turns on saturated or low-leverage kernels.** If a kernel is already near Speed-of-Light (`< 15%` SOL headroom) and accounts for `< 2%` of end-to-end GPU time—or has already failed two structural attempts—stop micro-tweaking and switch levers (fusion, byte-volume reduction, or the next bottleneck).
4. **Separate curated reference ceilings from live hardware queries.** Offline analysis and CI must never touch a GPU or conflate datasheet ceilings with live `nvidia-smi` / CUDA runtime queries.

---

## Core Intuition

CUDA kernel optimization is a **five-stage closed loop** with hard gates between every stage:

1. **Target & Ceiling (`chip-info`)** — Ground every kernel against curated architectural ceilings (`sm_86`, `sm_89`, `sm_120`/`120a`, `sm_121`/`121a`), keeping live `nvidia-smi` and CUDA device queries strictly separate (`--live`).
2. **Offline Compiler Forensics (`analyze`)** — Compile `.cu`/`.ptx` or inspect `.cubin` offline via `nvcc -Xptxas=-v`, `ptxas -v`, and `cuobjdump` (no GPU, no `nvdisasm` assumed). Report exact register/SMEM occupancy cliffs (with allocation granularity and competing constraints), `BAR.SYNC` counts, labeled local/coalescing/bank heuristics, and FP8/NVFP4 ISA notes.
3. **Real Measurement (`profile`, `capture`, `replay`)** — Auto-discover `ncu` and `nsys` across `PATH` and `/opt/nvidia/nsight-*`. Rank E2E top-N kernels, host/graph gaps, memory/compute SOL, top-5 warp stalls, achieved occupancy, L1/L2 hit rates, and DRAM bytes vs. roofline floor. On `ERR_NVGPUCTRPERM`, fall back to CUDA events/runner timing while listing every missing hardware counter explicitly.
4. **Pre-Gated Dossier (`dossier`, `world-model`)** — Fuse SASS/PTX forensics, profiler stalls, and architecture-valid prescriptions from `STALL_TO_TRANSFORM_MENU` into a `<15 KB` packet. Enforce `>= 15%` SOL headroom **OR** `>= 2%` E2E share and a persistent **hard 2-attempt cap** on failed structural hypotheses.
5. **Diff-Test Before Pick (`diff-test` → `pick` → `read-pick`)** — Prove parity on aligned **and** odd M/N/K tail shapes with actual leading & trailing output guard canaries, interior poison sentinels, immutable input SHA-256 hashes, and NaN/Inf/bitwise checks. Only a valid, tamper-evident diff receipt bound to the exact binaries, device, and shapes unlocks warm palindromic ABBA timing (`A, B, B, A`), mandatory cold-L2 flushes (`> 128 MiB` **and** `> device L2`), clock/power/thermal drift rejection, paired Student-t/SPRT CIs, and persistent per-SM `pick.json` caching.

---

## Quick Start

### 1. Install (pure Python 3 stdlib, zero pip dependencies)

```bash
pip install -e .
# Or run directly without installing:
PYTHONPATH=src python3 -m cuda_xray --help
```

### 2. Inspect curated SM targets & discovered toolchain (100% CPU-only)

```bash
cuda-xray chip-info --list
cuda-xray chip-info --chip rtx_pro_6000_blackwell
cuda-xray chip-info --chip gb10
cuda-xray toolchain --arch sm_120a
```

### 3. Analyze `.cu`, `.ptx`, or `.cubin` offline

```bash
cuda-xray analyze src/cuda_xray/native/cuda_xray_runner.cu --arch sm_120a --block-threads 256
cuda-xray analyze kernel.ptx --arch sm_89 --block-threads 128
cuda-xray analyze kernel.cubin --arch sm_121a --block-threads 256
```

### 4. Profile & capture arbitrary engines

```bash
# Parse saved Nsight Compute / Systems CSVs offline
cuda-xray profile --ncu-csv ncu.csv --nsys-csv nsys.csv --chip rtx_5090 --ideal-bytes 67108864

# Live profiling with automatic ERR_NVGPUCTRPERM fallback to CUDA events runner
cuda-xray profile --chip rtx_5090 --fallback-cmd "./cuda_xray_runner --mode bench --variant base" -- ./my_engine

# Build the LD_PRELOAD shape-capture hook (CPU-only) and capture an arbitrary engine
cuda-xray capture --build-hook-so ./build/libcuda_xray_capture.so
cuda-xray capture --ld-preload ./build/libcuda_xray_capture.so --out capture.json -- ./my_engine
cuda-xray replay capture.json -- ./my_replay_harness --kernel {kernel} --grid {grid} --block {block}
```

### 5. Build a pre-gated kernel dossier & track attempts

```bash
cuda-xray dossier \
  --kernel my_gemm \
  --arch sm_120a \
  --chip rtx_5090 \
  --analysis-json analyze.json \
  --profile-json profile.json \
  --world-model world_model.json \
  --out dossier.md

# Record a failed structural attempt (hard stop triggers at 2)
cuda-xray world-model add --file world_model.json --target my_gemm --id a1 \
  --kind structural --hypothesis "widen SMEM double buffer" --status REJECT --delta "-0.4%"
```

### 6. Mandatory diff-test → warm ABBA pick → engine `read-pick`

```bash
cuda-xray diff-test --spec spec.json --out diff_receipt.json
cuda-xray pick --spec spec.json --diff-receipt diff_receipt.json --rounds 3 --warmup 2 --cache ~/.cuda-xray/pick.json
cuda-xray read-pick --spec-id my_kernel.shape --sm sm_120a --cache ~/.cuda-xray/pick.json
```

### 7. Build the executable CUDA runner example (CPU-only build)

```bash
nvcc -O3 -arch=sm_120a src/cuda_xray/native/cuda_xray_runner.cu -o cuda_xray_runner
# On a GPU host:
./cuda_xray_runner --device-info
./cuda_xray_runner --mode bench --variant vec4 --l2-flush-mib 192
```

---

## Supported Target Architectures & Curated SKUs

| SM Target | Architecture | Curated Reference SKUs | Max Warps / Blocks per SM | SMEM / Block (Opt-In) | Native FP8 / NVFP4 MMA |
|---|---|---|---:|---:|---|
| `sm_86` | Ampere | RTX 3090 (82 SM), RTX 3080 (68 SM) | 48 / 16 | 99 KiB (100 KiB/SM) | No FP8, no NVFP4 (`mma.sync` FP16/BF16/INT8) |
| `sm_89` | Ada Lovelace | RTX 4090 (128 SM), RTX 4080 (76 SM), RTX 6000 Ada (142 SM) | 48 / 24 | 99 KiB (100 KiB/SM) | Native FP8 `mma.sync` k32 (`QMMA`); no NVFP4 |
| `sm_120` / `sm_120a` | Blackwell | RTX 5090 (170 SM), RTX PRO 6000 Blackwell (188 SM), RTX PRO 4500 Blackwell (82 SM), RTX 5060 Ti (36 SM) | 48 / 24 | 99 KiB (100 KiB/SM) | Native FP8 k32 + NVFP4 block-scaled k64 (`sm_120a`), TMA, PDL; no `wgmma`/`tcgen05` |
| `sm_121` / `sm_121a` | Blackwell (GB10) | GB10 Unified LPDDR5X (~273 GB/s, 48 SM, 128 GB unified) | 48 / 24 | 99 KiB (100 KiB/SM) | Native FP8 k32 + NVFP4 block-scaled k64 (`sm_121a`), TMA, PDL; no `wgmma`/`tcgen05` |

---

## Agent Skill

Install `skills/cuda-xray` for engine-independent **Gemini 4 Neon High** kernel optimization paired with independent **Codex gpt-6.3-astra xhigh** auditing:

```bash
mkdir -p ~/.agents/skills
ln -sfn "$(pwd)/skills/cuda-xray" ~/.agents/skills/cuda-xray
```

See [`skills/cuda-xray/SKILL.md`](skills/cuda-xray/SKILL.md) for the full optimization + audit runbook.

---

## License & Attribution

Licensed under the MIT License — see [`LICENSE`](LICENSE).
Concept, workflow structure, and verification philosophy adapted from [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray), Copyright (c) 2026 Jason Titus.
