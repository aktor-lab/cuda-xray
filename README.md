![cuda-xray — GPU Architecture & Memory-Hierarchy Micro-Benchmarker for NVIDIA Ampere, Ada & Blackwell](docs/assets/cuda-xray-banner.png)

# CUDA X-Ray (`cuda-xray`)

**Make NVIDIA CUDA kernels faster with zero-dependency offline compiler forensics, Nsight profiling, dual-canary differential verification, and warm palindromic ABBA variant selection.**

Drop in the included coding-agent skill ([`skills/cuda-xray/SKILL.md`](skills/cuda-xray/SKILL.md)) or run the CLI directly across **Ampere (`sm_86`)**, **Ada Lovelace (`sm_89`)**, **Blackwell consumer/workstation/server/laptop (`sm_120`/`sm_120a`)**, and **Blackwell GB10 unified memory (`sm_121`/`sm_121a`)** — plus a strictly partitioned read-only datacenter reference boundary for **`sm_80` (A100/A30)**, **`sm_90` (H100/H200)**, **`sm_100` (B200/GB200)**, and **`sm_103` (B300/GB300)**.

Concept, workflow architecture, and MIT license adapted from and crediting [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray) by Jason Titus (`Copyright (c) 2026 Jason Titus`).

---

## Quick Start

### 1. Prerequisites & zero-dependency install

`cuda-xray` ships with **zero Python dependencies** (`dependencies = []`, Python `>= 3.9` stdlib only):

| Mode | Required Tools | Not Required |
|---|---|---|
| **Offline CPU CLI & Tests** (`chip-info`, `toolchain`, `analyze`, offline `profile`/`capture`/`dossier`/`world-model`) | Python `>= 3.9`; optional CUDA Toolkit (`nvcc`/`ptxas`/`cuobjdump` for `.cu`/`.ptx`/`.cubin`; `sm_120`/`sm_120a` require CUDA 12.8+, `sm_121`/`sm_121a` (GB10) require CUDA 12.9+, tested on CUDA 13.1.115 + GNU 15.2.0) | Zero pip deps, no GPU required, `nvdisasm` optional |
| **Live GPU Profiling & Picking** (`chip-info --live`, live `profile`, `diff-test`, `pick`) | NVIDIA GPU + driver (`nvidia-smi`), optional Nsight Compute (`ncu`) and Nsight Systems (`nsys`) in `PATH` or `/opt/nvidia/nsight-*` | Zero pip deps; without `ERR_NVGPUCTRPERM` privileges, pass `--fallback-cmd` |

```bash
pip install -e .
# Or run directly via the symlink-safe launcher on a clean PATH (no install needed):
./skills/cuda-xray/scripts/cuda-xray --help
```

### 2. 30-second offline command (CPU-only, zero GPU access)

```bash
# Inspect an exact primary-source curated SKU (both 72 GB and 48 GB RTX PRO 5000 are 384-bit / 14,080 cores / 1,344 GB/s)
CUDA_VISIBLE_DEVICES="" cuda-xray chip-info --chip rtx_pro_5000_blackwell_72gb

# List all 111 supported + 15 reference-only curated SKUs, architecture limits, and documented gaps
CUDA_VISIBLE_DEVICES="" cuda-xray chip-info --list

# Inspect cuda_occupancy.h-aligned SM ceilings and compile targets for Blackwell
CUDA_VISIBLE_DEVICES="" cuda-xray chip-info --arch sm_120a

# Run offline compiler/SASS/PTX forensics on a CUDA kernel (uses nvcc/ptxas/cuobjdump on CPU)
CUDA_VISIBLE_DEVICES="" cuda-xray analyze src/cuda_xray/native/cuda_xray_runner.cu --arch sm_120a --block-threads 256 --out analyze.json
```

### 3. Drop-in coding-agent skill setup

Symlink `skills/cuda-xray` into your coding agent's skill folder (the bundled [`./scripts/cuda-xray`](skills/cuda-xray/scripts/cuda-xray) launcher resolves symlinks physically via `readlink -f`, so it works even on a clean `PATH`):

```bash
# Antigravity / .agents standard
mkdir -p ~/.agents/skills
ln -sfn "$(pwd)/skills/cuda-xray" ~/.agents/skills/cuda-xray

# Codex
mkdir -p ~/.codex/skills
ln -sfn "$(pwd)/skills/cuda-xray" ~/.codex/skills/cuda-xray
```

Then point your agent at a kernel or engine workload using [`skills/cuda-xray/SKILL.md`](skills/cuda-xray/SKILL.md):
- *"Use `cuda-xray` to inspect register and shared-memory occupancy cliffs on `sm_120a` for this kernel."*
- *"Use `cuda-xray` to ingest our Nsight Compute + Nsight Systems SQLite trace, build a pre-gated dossier, and verify a faster variant with `diff-test` and `pick`."*

---

## What It Does & GPU Families at a Glance

CUDA kernel optimization runs as a **five-stage fail-closed loop**:

1. **Target & Ceiling (`chip-info`, `toolchain`)** — Inspect `cuda_occupancy.h`-aligned architecture ceilings (`--arch`) and primary-source curated SKUs (`--chip`), strictly separated from conservative `--live` NVML/CUDA queries and A/B toolchain verification.
2. **Offline Compiler Forensics (`analyze`)** — Analyze `.cu`, `.ptx`, or `.cubin` offline via `nvcc -Xptxas=-v`, `ptxas -v`, and `cuobjdump` (or pre-dumped `--sass-file` / `--ptx-file` / `--ptxas-log`), computing exact register and SMEM occupancy cliffs, spill/stack checks, and architecture-valid FP8/NVFP4/TMA ISA notes.
3. **Real Measurement (`profile`, `capture`, `replay`)** — Auto-discover `ncu` and `nsys`, parse all three real Nsight Compute CSV layouts plus lossless Nsight Systems `.sqlite` (`CUPTI_ACTIVITY_KIND_KERNEL` + `StringIds` with `--app-wall-ms` or `--app-wall-receipt`), handle `ERR_NVGPUCTRPERM` explicitly via `--fallback-cmd`, and capture/replay launch shapes.
4. **Pre-Gated Dossier (`dossier`, `world-model`)** — Assemble a strict `< 15 KB` (`<= 14,999` bytes) optimization packet gated by measured Nsight Compute SOL headroom (`>= 15%`, or `> 15%` with `--strict-sol-headroom`) or verified same-run whole-application E2E share (`>= 2%`), an `88%` SOL structural saturation veto, lossless full C++ kernel identity resolution, and a lock-protected persistent hard 2-attempt cap.
5. **Diff-Test Before Pick (`diff-test` → `pick` → `read-pick`)** — Enforce dual-canary, interior-poison, alignment + odd-tail (`{1, 2, 3}` mod-4) differential parity bound via canonical SHA-256 manifest (`cuda-xray-diff-receipt/3`) before unlocking warm palindromic ABBA timing with cold-L2 flushes (`> max(128 MiB, L2)`), UUID-matched in-window hardware telemetry, drift guards, Holm-Bonferroni log-space paired Student-t 95% CIs, and verified per-SM `pick.json` caching.

### Supported Analysis Architectures vs. Reference-Only Boundary

`cuda-xray` catalogs **126 primary-source NVIDIA SKUs** partitioned into two strict tiers so unsupported architecture defaults are **never** projected into SM occupancy, SASS/PTX analysis, dossier gating, or ABBA picking:

| Tier | SM Target | Architecture Family | Curated SKUs | Max Warps / Blocks / Barriers per SM | SMEM / Block (Opt-In + 1 KiB Rsvd) | Analysis / ISA Capabilities |
|---|---|---|---:|---:|---:|---|
| **Supported** | `sm_86` | Ampere (GeForce, RTX Workstation, A40/A16/A10/A10G/A10M/A2, 30-Series Laptops) | **38** | 48 / 16 / 16 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Full analysis (`cp.async`, `mma.sync` FP16/BF16/INT8; no FP8/NVFP4/TMA) |
| **Supported** | `sm_89` | Ada Lovelace (GeForce, RTX Ada/5880/2000E, L40S/L40/L4/L20/L20 LC/L2, Laptops) | **38** | 48 / 24 / 24 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Full analysis (native FP8 `mma.sync` k32 `QMMA`; no NVFP4/TMA) |
| **Supported** | `sm_120` / `sm_120a` | Blackwell (RTX PRO, GeForce 50, Laptops) | **34** | 48 / 24 / 24 (caps occ) | 99 KiB + 1 KiB (100 KiB/SM) | Full analysis (FP8 k32 & 1D TMA on `sm_120`; NVFP4 `kind::mxf4nvf4` requires `sm_120a`; no `wgmma`/`tcgen05`) |
| **Supported** | `sm_121` / `sm_121a` | Blackwell GB10 SoC (DGX Spark 128 GB unified) | **1** | 48 / 24 / 24 (caps occ) | 99 KiB + 1 KiB (100 KiB/SM) | Full analysis (same SM ISA as `sm_120*`; ~273 GB/s unified LPDDR5x) |
| **Reference-only** | `sm_80` | Ampere Datacenter (`A100` 40/80 PCIe/SXM4, `A30`) | **5** | *Not projected* | *Not projected* | Read-only `chip-info --chip <sku>` (`architecture: null`); rejected by `analyze`/`dossier`/`pick` |
| **Reference-only** | `sm_90` | Hopper (`H100` SXM5/PCIe/NVL, `H200` SXM/NVL) | **5** | *Not projected* | *Not projected* | Read-only `chip-info --chip <sku>` (`architecture: null`); rejected by `analyze`/`dossier`/`pick` |
| **Reference-only** | `sm_100` | Blackwell Datacenter (`B200` HGX, `GB200`) — **distinct from `sm_120`** | **2** | *Not projected* | *Not projected* | Read-only `chip-info --chip <sku>` (`architecture: null`); rejected by `analyze`/`dossier`/`pick` |
| **Reference-only** | `sm_103` | Blackwell Ultra Datacenter (`B300` HGX, `GB300`, `GB300 DGX Station`) | **3** | *Not projected* | *Not projected* | Read-only `chip-info --chip <sku>` (`architecture: null`); rejected by `analyze`/`dossier`/`pick` |

**Totals:** **126 curated SKUs** = **111 supported** (35 Blackwell [`sm_120`/`sm_121`], 38 Ada Lovelace [`sm_89`], 38 Ampere [`sm_86`]) + **15 reference-only** (5 `sm_80`, 5 `sm_90`, 2 `sm_100`, 3 `sm_103`).

---

## Architecture & Methodology

### Premise & Priors

1. **Source text does not predict CUDA occupancy or speed.** Registers allocate in 256-register warp chunks across 4 SM sub-partitions; shared memory allocates in 128-byte blocks against a 100 KiB SM pool after adding NVIDIA's **1,024 B runtime SMEM reservation per CTA** (aligned with CUDA 13.1 `cuda_occupancy.h`); on CC 12.x (`sm_120`/`sm_121`), hardware barrier allocation (`EIATTR_NUM_BARRIERS`, capped by `24 / barriers_used`) also limits active CTAs per SM.
2. **Never authorize a benchmark or cache entry on stale, incomplete, or tied evidence.** `pick` requires a current-version (`cuda-xray-diff-receipt/3`), verified, bitwise-equal `diff-test` receipt bound via an unkeyed SHA-256 canonical manifest (stale-edit detection for honest local workflows, not cryptographic anti-tamper against a hostile local actor) to the exact on-disk binaries, POSIX `PATH`-resolved `argv[0]` executables, literal and shape-expanded scripts, ordered variant roles, exact timed workload (`base_shape`, `dtype`, `base_output_elements`), complete validated device identity (`device`, integer `device_index`, strict NVIDIA GPU/MIG `device_uuid`), and matching target-compatible toolchain — verified **before warmup** with zero runner calls on conflict. Every timed slot requires exact integral counts, matching `slot`, mandatory per-slot `run_nonce`, positive non-overlapping `[measurement_start_s, measurement_end_s]` wholly inside the controller invocation window (`+/- 5 ms` tolerance), positive `raw_samples_us` (medians and CIs recomputed solely from `raw_samples_us`), consistent cold-L2 flush (`l2_flushed_bytes > max(128 MiB, measured L2)`), and UUID-matched hardware telemetry with at least one complete acquisition `[t_req, t_ack]` wholly inside the measured interval. Tied or inconclusive runs return `NO_WINNER` (`winner_label: null`, `cache_written: false`) and leave any prior cached winner byte-for-byte unchanged.
3. **Never burn optimization turns on unmeasured, saturated, or exhausted kernels.** `dossier` blocks on missing authorizing evidence (`BLOCK_MISSING_EVIDENCE`), vetoes structural tweaks at `>= 88%` SOL (`BLOCK_SOL_SATURATED`), requires measured Nsight Compute SOL headroom (`>= 15%`, or strict `> 15%` with `--strict-sol-headroom`) **or** verified same-run whole-application E2E share `>= 2%` (GPU-only trace span share `gpu_span_share_pct` is diagnostic only), resolves one unified lossless full C++ kernel identity across analysis, Nsight Compute, Nsight Systems, replay, and lock-protected `world_model.json`, and enforces a persistent **hard 2-attempt cap** on failed structural hypotheses.
4. **Curated specs are strictly separated from live hardware queries — and never guess.** Offline analysis and tests never invoke a GPU. Unpublished datasheet fields are explicitly `null` (`unknown_fields`), exact mathematical derivations (e.g., `sm_count = cuda_cores // 128`) are documented with primary NVIDIA whitepaper citations, and multi-GPU boards (`a16`, `b200_hgx`, `b300_hgx`) separate per-GPU fields from board totals.

### Conservative SKU Keys & Live NVML/CUDA Resolution

- **Explicit SKU keys only (`--chip`):** Multi-variant products NEVER silently coerce to a default edition. Ambiguous names such as `rtx_pro_5000_blackwell`, `rtx_pro_6000_blackwell`, `rtx_pro_4500_blackwell`, `rtx_5060_ti`, `rtx_4070`, `rtx_4060_ti`, `rtx_3080`, `rtx_3060_ti`, `rtx_3060`, `rtx_3050`, `rtx_a2000`, `a100`, `h100`, `h200`, or bare `sm_120` are explicitly rejected with candidate keys.
- **Conservative live resolution (`resolve_live_device_profile`):** When `--live` queries `nvidia-smi` or a compiled CUDA runtime helper, every live device keeps its raw observed fields verbatim (zero invented properties) and receives a `profile_resolution` verdict (`matched`, `reference_only_matched`, `ambiguous`, `conflict`, or `unlisted`):
  - Requires exact normalized product name (never strips suffixes like `Ti`, `SUPER`, `D`, `D v2`, `SFF`, `Server`, `Max-Q`, `NVL`, `SXM`, `G`, `S`).
  - Strictly partitions laptop/mobile vs desktop/server GPUs (laptops never collapse to desktop SKUs; desktop `RTX PRO 6000 Blackwell Max-Q Workstation Edition` is explicitly distinguished).
  - Disambiguates multi-capacity variants via live VRAM allowing realistic reservations (`[93%, 102%]` non-ECC discrete, `[90%, 102%]` ECC discrete, `[85%, 102%]` unified `gb10`) — keeping all capacity tiers strictly disjoint and rejecting near-capacity conflicts (e.g., 60 GB PRO 5000, 11 GiB RTX 3080, 64 GB OEM GB10).
  - Disambiguates memory-type variants (`rtx_4070_gddr6x` vs `rtx_4070_gddr6`, `rtx_3060_ti_gddr6` vs `rtx_3060_ti_gddr6x`) strictly via `memory_type` (remaining `ambiguous` when unavailable, even if another field leaves only one surviving candidate).
  - Validates GPU ordinal, name, single-minor-digit compute capability (`X.Y`), requested CSV schema width (`5..9` columns, rejecting shifted/excess columns and non-decimal numeric literals such as `32_768`), and all supplied native CUDA/NVML property types and domains (rejecting booleans, fractions, negative/non-finite/overflowing values) across both `nvidia-smi` CSV and the CUDA helper before matching — distinguishing documented NVML unavailable markers (`N/A`, `[N/A]`, `[Not Supported]`, `[Unknown Error]`) from malformed/corrupted values, never inventing GPU ordinals, and retaining malformed rows in `invalid_devices` for diagnostics.
  - Cross-checks live compute capability / SM arch, memory bus width, memory type, SM count, and L2 cache whenever present; any contradiction or malformed field returns `conflict`, sets `analysis_supported: false`, and marks `target_consistency.consistent: false`.
  - Immediately marks OEM, Engineering Sample, `N1X` / `RTX Spark`, `GRID` / `vGPU`, unlisted suffixes, or unknown cards as `unlisted`, preserving raw live telemetry without inventing datasheet numbers.

---

## CLI Reference & End-to-End Examples

Every command emits structured JSON (and markdown for `dossier` unless `--json` is passed).

### `chip-info` & `toolchain`

```bash
# Full catalog (111 supported + 15 reference-only + documented gaps), zero GPU access
cuda-xray chip-info --list

# Supported SKU with exact primary-source provenance & unknown_fields
cuda-xray chip-info --chip rtx_pro_5000_blackwell_72gb
cuda-xray chip-info --chip rtx_pro_5000_blackwell_48gb
cuda-xray chip-info --chip rtx_pro_6000_blackwell_workstation
cuda-xray chip-info --chip gb10

# Reference-only datacenter SKU (read-only: architecture=null, analysis_supported=false)
cuda-xray chip-info --chip a100_80gb_sxm4
cuda-xray chip-info --chip b200_hgx

# Architecture ceiling & all supported SKUs on sm_120a
cuda-xray chip-info --arch sm_120a

# Optional separate live hardware query (never mutates curated specs)
cuda-xray chip-info --arch sm_120a --live --cuda-query-bin ./cuda_xray_runner

# Discover installed CUDA / Nsight tools or compare A/B toolchains
cuda-xray toolchain --arch sm_120a
cuda-xray toolchain --compare-parent parent_tc.json --compare-candidate cand_tc.json
```

### `analyze` (offline `.cu`, `.ptx`, `.cubin`, or pre-dumped sidecars)

```bash
cuda-xray analyze src/cuda_xray/native/cuda_xray_runner.cu --arch sm_120a --block-threads 256 --out analyze.json
cuda-xray analyze kernel.ptx --arch sm_89 --block-threads 128 --dynamic-smem 16384 --out analyze_ptx.json
cuda-xray analyze kernel.cubin --arch sm_121a --block-threads 256 --out analyze_cubin.json
cuda-xray analyze kernel.cu --arch sm_120a --kernel my_k --ptx-file k.ptx --sass-file k.sass --ptxas-log ptxas.log --out analyze.json
```

### `profile`, `capture`, & `replay`

```bash
# Offline ingestion of Nsight Compute CSV + Nsight Systems SQLite with verified same-run wall receipt
cuda-xray profile --ncu-csv ncu.csv --nsys-sqlite trace.sqlite --app-wall-receipt workload_wall_receipt.json \
  --chip rtx_5090 --ideal-bytes 67108864 --top-n 10 --out profile.json

# Live profiling with explicit CUDA-events fallback when ncu hits ERR_NVGPUCTRPERM
cuda-xray profile --chip rtx_5090 \
  --fallback-cmd "./cuda_xray_runner --mode bench --variant base --n 1048576 --l2-flush-mib 192" \
  --out profile.json -- ./my_engine

# Capture launch shapes from Nsight Systems CSV or JSONL (CUDA 13.1+ shared <<<...>>> is unsupported by LD_PRELOAD)
cuda-xray capture --from-nsys trace.csv --engine my_engine --out capture.json
cuda-xray capture --from-jsonl launches.jsonl --engine my_engine --out capture.json
cuda-xray replay capture.json -- ./my_replay_harness --kernel {kernel} --shape-id {shape_id} --grid {grid} --block {block} --smem {shared_mem_bytes}
```

### `dossier` & `world-model`

```bash
cuda-xray dossier \
  --kernel example_axpy_vec4 \
  --arch sm_120a \
  --chip rtx_5090 \
  --analysis-json analyze.json \
  --profile-json profile.json \
  --world-model world_model.json \
  --hypothesis "vectorize loads to float4" \
  --hypothesis-class structural \
  --json-out dossier.json \
  --out dossier.md

cuda-xray world-model add --file world_model.json --target example_axpy_vec4 --dossier-json dossier.json \
  --id a1 --kind structural --hypothesis "vectorize loads to float4" --status KEEP --arch sm_120a --delta "+18.4%"
cuda-xray world-model show --file world_model.json
```

### `diff-test` → `pick` → `read-pick`

Build the bundled CUDA runner (CPU-only build; use `nice -n 10 ionice -c 2 -n 7` on shared hosts):

```bash
nice -n 10 ionice -c 2 -n 7 nvcc -O3 -arch=sm_120a src/cuda_xray/native/cuda_xray_runner.cu -o ./cuda_xray_runner
```

Wrap live benchmarking in a per-slot telemetry adapter (`bench_adapter.py`) that maps `--device` through `CUDA_VISIBLE_DEVICES`, matches `nvidia-smi` readings by strict CUDA `device_uuid`, and verifies at least one complete acquisition `[t_req, t_ack]` wholly inside `[measurement_start_s, measurement_end_s]`:

<details>
<summary><strong>Example <code>bench_adapter.py</code> &amp; <code>spec.json</code></strong></summary>

```python
# bench_adapter.py (user-supplied live GPU telemetry wrapper bound to device UUID & complete in-interval acquisition)
import json, os, statistics, subprocess, sys, threading, time

args = sys.argv[1:]
cuda_idx = int(args[args.index("--device") + 1]) if "--device" in args else 0
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
smi_target = [x.strip() for x in vis.split(",") if x.strip()][cuda_idx] if vis else str(cuda_idx)

samples, stop = [], threading.Event()
def _poll():
    while not stop.is_set():
        t_req = time.time()
        line = subprocess.check_output(
            ["nvidia-smi", "-i", smi_target, "--query-gpu=uuid,clocks.current.sm,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()[0]
        t_ack = time.time()
        parts = [x.strip() for x in line.split(",")]
        samples.append((t_req, t_ack, parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
        stop.wait(0.01)

th = threading.Thread(target=_poll, daemon=True)
th.start()
try:
    out = json.loads(subprocess.check_output(["./cuda_xray_runner", "--mode", "bench", *args], text=True))
finally:
    stop.set(); th.join(timeout=2.0)

t0, t1, run_uuid = float(out["measurement_start_s"]), float(out["measurement_end_s"]), str(out["device_uuid"]).strip()
in_window = [s for s in samples if s[2] == run_uuid and t0 <= s[0] <= s[1] <= t1]
if not in_window:
    raise SystemExit(
        f"telemetry error: no complete nvidia-smi query for {run_uuid} wholly inside measured interval [{t0:.6f}, {t1:.6f}]"
    )
out.update(
    telemetry_device_uuid=run_uuid,
    telemetry_sample_intervals_s=[[s[0], s[1]] for s in in_window],
    telemetry_timestamps_s=[s[1] for s in in_window],
    telemetry_samples=[{"t_req_s": s[0], "t_ack_s": s[1], "uuid": s[2], "clock_sm_mhz": s[3], "power_w": s[4], "temp_c": s[5]} for s in in_window],
    clock_sm_mhz=statistics.median(s[3] for s in in_window),
    power_w=statistics.median(s[4] for s in in_window),
    temp_c=max(s[5] for s in in_window),
)
print(json.dumps(out))
```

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
  "device": {"name": "NVIDIA GeForce RTX 5090", "sm_arch": "sm_120a", "l2_cache_mib": 96.0},
  "toolchain": {"cuda_version": "13.1.115", "sm_arch": "sm_120a", "cxx_id": "GNU", "cxx_version": "15.2.0", "flags": ["-O3"]},
  "variants": [
    {
      "label": "base", "binary": "./cuda_xray_runner", "function_name": "example_axpy_base",
      "diff_cmd": ["./cuda_xray_runner", "--mode", "diff", "--device", "0", "--variant", "base", "--n", "{N}", "--input-a", "{input_a}", "--input-b", "{input_b}", "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}"],
      "bench_cmd": ["python3", "./bench_adapter.py", "--device", "0", "--variant", "base", "--n", "{N}", "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}", "--slot", "{slot}", "--run-nonce", "{run_nonce}"]
    },
    {
      "label": "vec4", "binary": "./cuda_xray_runner", "function_name": "example_axpy_vec4",
      "diff_cmd": ["./cuda_xray_runner", "--mode", "diff", "--device", "0", "--variant", "vec4", "--n", "{N}", "--input-a", "{input_a}", "--input-b", "{input_b}", "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}"],
      "bench_cmd": ["python3", "./bench_adapter.py", "--device", "0", "--variant", "vec4", "--n", "{N}", "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}", "--slot", "{slot}", "--run-nonce", "{run_nonce}"]
    }
  ]
}
```

</details>

```bash
cuda-xray diff-test --spec spec.json --out diff_receipt.json
cuda-xray pick --spec spec.json --diff-receipt diff_receipt.json --rounds 3 --warmup 2 \
  --l2-flush-mib 192 --cache ~/.cuda-xray/pick.json --out pick_result.json
cuda-xray read-pick --spec-id example_axpy.n1048576 --sm sm_120a --spec spec.json \
  --workload-digest "<workload_digest>" --expected-sha256 "<winner_binary_sha256>" --cache ~/.cuda-xray/pick.json
```

**Expected fail-closed behaviors (zero cache writes; prior winner stays byte-for-byte intact):**
- Tied or statistically inconclusive runs → `NO_WINNER` (`winner_label: null`, `cache_written: false`).
- Mutating `spec.json` or binaries after `diff-test` → exit `2` (`REFUSED_DIFF_TEST`).
- Missing/out-of-window telemetry, UUID mismatch, or clock/power/thermal/baseline drift → exit `2` (`REFUSED_RUNNER_MISMATCH` / `REFUSED_MISSING_TELEMETRY` / `REJECTED_DRIFT`).
- Under-flushed L2 (`--l2-flush-mib <= max(128, device L2)`) → exit `2` (`REFUSED_L2_FLUSH`).
- Missing SOL/E2E evidence or `>= 2` failed structural attempts in `dossier` → exit `3` (even with `--force`).

---

## Curated Reference Target Tables, Provenance & Documented Gaps

Every populated field in [`src/cuda_xray/sku_catalog.py`](src/cuda_xray/sku_catalog.py) — including GPU-level `memory_ecc` — carries field-level provenance (`field_provenance`) referencing **strictly primary NVIDIA sources** (official datasheet PDFs, architecture whitepapers, product briefs, official driver `supportedchips.html` tables, and official `nvidia.com` / `nvidia.cn` / `developer.nvidia.com` / `docs.nvidia.com` pages). Non-NVIDIA cloud/partner information (such as AWS EC2 G5 details for `a10g`) is kept strictly separate in `external_notes` and never promoted into curated NVIDIA facts. vGPU profile framebuffers (such as `L20-48C` or `L2-24C`) are never equated with physical GPU memory. `memory_ecc` tracks GPU-level ECC (GeForce RTX 50-series GDDR7 always-on on-die single-bit correction documented in RTX Blackwell Whitepaper v1.1 p. 14 does not by itself establish GPU-level ECC or a VRAM reservation). Any field omitted by primary NVIDIA sources — including GPU-level ECC when a document is silent rather than explicitly stating ECC — is recorded as `null` (`unknown`) and listed in `unknown_fields` (never inferred `false` from silence).

**Exact derivations documented in `field_provenance`:**
- `sm_count = cuda_cores // 128` for `sm_86` (Ampere GA102 Whitepaper v2.0 p. 14), `sm_89` (Ada Whitepaper p. 8), `sm_90` (H100 Whitepaper p. 18), `sm_120` (RTX Blackwell Whitepaper v1.1 pp. 10, 46), and `sm_121` (GB10 Whitepaper Table 4 p. 8); `sm_count = cuda_cores // 64` for `sm_80` (A100 Whitepaper p. 19).
- `A10` SM count (`72`) and CUDA cores (`9,216`) are derived from `72 RT Cores` (1 RT Core and 128 FP32 CUDA cores per GA10x SM; A10 Datasheet p. 1 & GA102 Whitepaper pp. 7, 14).
- **RTX PRO 5000 Blackwell (72 GB vs. 48 GB):** NVIDIA's official datasheet ([`workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf`](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-5000-blackwell/workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf), p. 3) shows **both** variants share 14,080 CUDA cores (110 SMs), 384-bit GDDR7 ECC, 1,344 GB/s bandwidth, and 300 W TDP; they are explicitly distinguished by capacity (`rtx_pro_5000_blackwell_72gb` vs. `rtx_pro_5000_blackwell_48gb`).

### Complete Curated SKU Tables (`--chip <sku_key>`)

<details>
<summary><strong>Blackwell Supported SKUs — 35 SKUs (<code>sm_120</code>: 34, <code>sm_121</code>: 1)</strong></summary>

| SKU Key (`--chip`) | Display Name | Arch | SM / Cores | Memory | Bus | Peak BW | L2 | Power |
|---|---|---|---:|---|---:|---:|---:|---:|
| `rtx_pro_6000_blackwell_workstation` | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | `sm_120` | 188 / 24064 | 96 GB GDDR7 ECC | 512-bit | 1792 GB/s | unknown | 600 W |
| `rtx_pro_6000_blackwell_max_q` | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | `sm_120` | 188 / 24064 | 96 GB GDDR7 ECC | 512-bit | 1792 GB/s | unknown | 300 W |
| `rtx_pro_6000_blackwell_server` | NVIDIA RTX PRO 6000 Blackwell Server Edition | `sm_120` | 188 / 24064 | 96 GB GDDR7 ECC | 512-bit | 1597 GB/s | unknown | 600 W |
| `rtx_pro_5500_blackwell_workstation` | NVIDIA RTX PRO 5500 Blackwell Workstation Edition | `sm_120` | 170 / 21760 | 84 GB GDDR7 ECC | 448-bit | 1398 GB/s | unknown | 600 W |
| `rtx_pro_5000_blackwell_72gb` | NVIDIA RTX PRO 5000 Blackwell (72 GB) | `sm_120` | 110 / 14080 | 72 GB GDDR7 ECC | 384-bit | 1344 GB/s | unknown | 300 W |
| `rtx_pro_5000_blackwell_48gb` | NVIDIA RTX PRO 5000 Blackwell (48 GB) | `sm_120` | 110 / 14080 | 48 GB GDDR7 ECC | 384-bit | 1344 GB/s | unknown | 300 W |
| `rtx_pro_4500_blackwell_workstation` | NVIDIA RTX PRO 4500 Blackwell Workstation Edition | `sm_120` | 82 / 10496 | 32 GB GDDR7 ECC | 256-bit | 896 GB/s | unknown | 200 W |
| `rtx_pro_4500_blackwell_server` | NVIDIA RTX PRO 4500 Blackwell Server Edition | `sm_120` | 82 / 10496 | 32 GB GDDR7 | 256-bit | 800 GB/s | unknown | 165 W |
| `rtx_pro_4000_blackwell` | NVIDIA RTX PRO 4000 Blackwell | `sm_120` | 70 / 8960 | 24 GB GDDR7 ECC | 192-bit | 672 GB/s | unknown | 145 W |
| `rtx_pro_4000_sff_blackwell` | NVIDIA RTX PRO 4000 Blackwell SFF Edition | `sm_120` | 70 / 8960 | 24 GB GDDR7 ECC | 192-bit | 432 GB/s | unknown | 70 W |
| `rtx_pro_2000_blackwell` | NVIDIA RTX PRO 2000 Blackwell | `sm_120` | 34 / 4352 | 16 GB GDDR7 ECC | 128-bit | 288 GB/s | unknown | 70 W |
| `rtx_5090` | NVIDIA GeForce RTX 5090 | `sm_120` | 170 / 21760 | 32 GB GDDR7 | 512-bit | 1792 GB/s | 96 MiB | 575 W |
| `rtx_5090_d` | NVIDIA GeForce RTX 5090 D | `sm_120` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `rtx_5090_d_v2` | NVIDIA GeForce RTX 5090 D v2 | `sm_120` | 170 / 21760 | 24 GB GDDR7 | 384-bit | unknown | unknown | 575 W |
| `rtx_5080` | NVIDIA GeForce RTX 5080 | `sm_120` | 84 / 10752 | 16 GB GDDR7 | 256-bit | 960 GB/s | 64 MiB | 360 W |
| `rtx_5070_ti` | NVIDIA GeForce RTX 5070 Ti | `sm_120` | 70 / 8960 | 16 GB GDDR7 | 256-bit | 896 GB/s | 48 MiB | 300 W |
| `rtx_5070` | NVIDIA GeForce RTX 5070 | `sm_120` | 48 / 6144 | 12 GB GDDR7 | 192-bit | 672 GB/s | 48 MiB | 250 W |
| `rtx_5060_ti_16gb` | NVIDIA GeForce RTX 5060 Ti (16 GB) | `sm_120` | 36 / 4608 | 16 GB GDDR7 | 128-bit | unknown | unknown | 180 W |
| `rtx_5060_ti_8gb` | NVIDIA GeForce RTX 5060 Ti (8 GB) | `sm_120` | 36 / 4608 | 8 GB GDDR7 | 128-bit | unknown | unknown | 180 W |
| `rtx_5060` | NVIDIA GeForce RTX 5060 | `sm_120` | 30 / 3840 | 8 GB GDDR7 | 128-bit | unknown | unknown | 145 W |
| `rtx_5050` | NVIDIA GeForce RTX 5050 | `sm_120` | 20 / 2560 | 8 GB GDDR6 | 128-bit | unknown | unknown | 130 W |
| `gb10` | NVIDIA GB10 Grace Blackwell Superchip (DGX Spark) | `sm_121` | 48 / 6144 | 128 GB LPDDR5x (unified) | 256-bit | 273 GB/s | 24 MiB | 140 W |
| `rtx_5090_laptop` | NVIDIA GeForce RTX 5090 Laptop GPU | `sm_120` | 82 / 10496 | 24 GB GDDR7 | 256-bit | unknown | unknown | 95-150 W |
| `rtx_5080_laptop` | NVIDIA GeForce RTX 5080 Laptop GPU | `sm_120` | 60 / 7680 | 16 GB GDDR7 | 256-bit | unknown | unknown | 80-150 W |
| `rtx_5070_ti_laptop` | NVIDIA GeForce RTX 5070 Ti Laptop GPU | `sm_120` | 46 / 5888 | 12 GB GDDR7 | 192-bit | unknown | unknown | 60-115 W |
| `rtx_5070_laptop_12gb` | NVIDIA GeForce RTX 5070 Laptop GPU (12 GB) | `sm_120` | 36 / 4608 | 12 GB GDDR7 | 128-bit | unknown | unknown | 50-100 W |
| `rtx_5070_laptop_8gb` | NVIDIA GeForce RTX 5070 Laptop GPU (8 GB) | `sm_120` | 36 / 4608 | 8 GB GDDR7 | 128-bit | unknown | unknown | 50-100 W |
| `rtx_5060_laptop` | NVIDIA GeForce RTX 5060 Laptop GPU | `sm_120` | 26 / 3328 | 8 GB GDDR7 | 128-bit | unknown | unknown | 45-100 W |
| `rtx_5050_laptop` | NVIDIA GeForce RTX 5050 Laptop GPU | `sm_120` | 20 / 2560 | 8 GB GDDR7 | 128-bit | unknown | unknown | 35-100 W |
| `rtx_pro_5000_blackwell_laptop` | NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU | `sm_120` | 82 / 10496 | 24 GB GDDR7 ECC | 256-bit | 896 GB/s | unknown | 95-175 W |
| `rtx_pro_4000_blackwell_laptop` | NVIDIA RTX PRO 4000 Blackwell Generation Laptop GPU | `sm_120` | 60 / 7680 | 16 GB GDDR7 ECC | 256-bit | 896 GB/s | unknown | 80-175 W |
| `rtx_pro_3000_blackwell_laptop` | NVIDIA RTX PRO 3000 Blackwell Generation Laptop GPU | `sm_120` | 46 / 5888 | 12 GB GDDR7 ECC | 192-bit | 672 GB/s | unknown | 60-140 W |
| `rtx_pro_2000_blackwell_laptop` | NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU | `sm_120` | 26 / 3328 | 8 GB GDDR7 | 128-bit | 384 GB/s | unknown | 45-115 W |
| `rtx_pro_1000_blackwell_laptop` | NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU | `sm_120` | 20 / 2560 | 8 GB GDDR7 | 128-bit | 384 GB/s | unknown | 35-115 W |
| `rtx_pro_500_blackwell_laptop` | NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU | `sm_120` | 14 / 1792 | 6 GB GDDR7 | 96-bit | 288 GB/s | unknown | 35-75 W |

</details>

<details>
<summary><strong>Ada Lovelace Supported SKUs — 38 SKUs (<code>sm_89</code>)</strong></summary>

| SKU Key (`--chip`) | Display Name | Arch | SM / Cores | Memory | Bus | Peak BW | L2 | Power |
|---|---|---|---:|---|---:|---:|---:|---:|
| `rtx_4090` | NVIDIA GeForce RTX 4090 | `sm_89` | 128 / 16384 | 24 GB GDDR6X | 384-bit | 1008 GB/s | 72 MiB | 450 W |
| `rtx_4090_d` | NVIDIA GeForce RTX 4090 D | `sm_89` | 114 / 14592 | 24 GB GDDR6X | 384-bit | unknown | unknown | 425 W |
| `rtx_4080_super` | NVIDIA GeForce RTX 4080 SUPER | `sm_89` | 80 / 10240 | 16 GB GDDR6X | 256-bit | unknown | unknown | 320 W |
| `rtx_4080` | NVIDIA GeForce RTX 4080 | `sm_89` | 76 / 9728 | 16 GB GDDR6X | 256-bit | 716.8 GB/s | 64 MiB | 320 W |
| `rtx_4070_ti_super` | NVIDIA GeForce RTX 4070 Ti SUPER | `sm_89` | 66 / 8448 | 16 GB GDDR6X | 256-bit | 672 GB/s | unknown | 285 W |
| `rtx_4070_ti` | NVIDIA GeForce RTX 4070 Ti | `sm_89` | 60 / 7680 | 12 GB GDDR6X | 192-bit | 504 GB/s | 48 MiB | 285 W |
| `rtx_4070_super` | NVIDIA GeForce RTX 4070 SUPER | `sm_89` | 56 / 7168 | 12 GB GDDR6X | 192-bit | unknown | unknown | 220 W |
| `rtx_4070_gddr6x` | NVIDIA GeForce RTX 4070 (GDDR6X) | `sm_89` | 46 / 5888 | 12 GB GDDR6X | 192-bit | 504 GB/s | 36 MiB | 200 W |
| `rtx_4070_gddr6` | NVIDIA GeForce RTX 4070 (GDDR6) | `sm_89` | 46 / 5888 | 12 GB GDDR6 | 192-bit | unknown | unknown | 200 W |
| `rtx_4060_ti_16gb` | NVIDIA GeForce RTX 4060 Ti (16 GB) | `sm_89` | 34 / 4352 | 16 GB GDDR6 | 128-bit | unknown | 32 MiB | 165 W |
| `rtx_4060_ti_8gb` | NVIDIA GeForce RTX 4060 Ti (8 GB) | `sm_89` | 34 / 4352 | 8 GB GDDR6 | 128-bit | unknown | 32 MiB | 160 W |
| `rtx_4060` | NVIDIA GeForce RTX 4060 | `sm_89` | 24 / 3072 | 8 GB GDDR6 | 128-bit | unknown | 24 MiB | 115 W |
| `rtx_6000_ada` | NVIDIA RTX 6000 Ada Generation | `sm_89` | 142 / 18176 | 48 GB GDDR6 ECC | 384-bit | 960 GB/s | unknown | 300 W |
| `rtx_5000_ada` | NVIDIA RTX 5000 Ada Generation | `sm_89` | 100 / 12800 | 32 GB GDDR6 ECC | 256-bit | 576 GB/s | unknown | 250 W |
| `rtx_4500_ada` | NVIDIA RTX 4500 Ada Generation | `sm_89` | 60 / 7680 | 24 GB GDDR6 ECC | 192-bit | 432 GB/s | unknown | 210 W |
| `rtx_4000_ada` | NVIDIA RTX 4000 Ada Generation | `sm_89` | 48 / 6144 | 20 GB GDDR6 ECC | 160-bit | 360 GB/s | unknown | 130 W |
| `rtx_4000_sff_ada` | NVIDIA RTX 4000 SFF Ada Generation | `sm_89` | 48 / 6144 | 20 GB GDDR6 ECC | 160-bit | 280 GB/s | unknown | 70 W |
| `rtx_2000_ada` | NVIDIA RTX 2000 Ada Generation | `sm_89` | unknown / unknown | 16 GB GDDR6 ECC | unknown | unknown | unknown | 70 W |
| `rtx_2000e_ada` | NVIDIA RTX 2000E Ada Generation | `sm_89` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `rtx_5880_ada` | NVIDIA RTX 5880 Ada Generation | `sm_89` | unknown / unknown | 48 GB GDDR6 ECC | unknown | unknown | unknown | 285 W |
| `l40s` | NVIDIA L40S | `sm_89` | 142 / 18176 | 48 GB GDDR6 ECC | unknown | 864 GB/s | unknown | 350 W |
| `l40` | NVIDIA L40 | `sm_89` | 142 / 18176 | 48 GB GDDR6 ECC | 384-bit | 864 GB/s | 96 MiB | 300 W |
| `l4` | NVIDIA L4 | `sm_89` | 58 / 7424 | 24 GB GDDR6 ECC | 192-bit | 300 GB/s | 48 MiB | 72 W |
| `l20` | NVIDIA L20 | `sm_89` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `l20_liquid_cooled` | NVIDIA L20 Liquid-Cooled | `sm_89` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `l2` | NVIDIA L2 | `sm_89` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `rtx_4090_laptop` | NVIDIA GeForce RTX 4090 Laptop GPU | `sm_89` | 76 / 9728 | 16 GB GDDR6 | 256-bit | unknown | unknown | 80-150 W |
| `rtx_4080_laptop` | NVIDIA GeForce RTX 4080 Laptop GPU | `sm_89` | 58 / 7424 | 12 GB GDDR6 | 192-bit | unknown | unknown | 60-150 W |
| `rtx_4070_laptop` | NVIDIA GeForce RTX 4070 Laptop GPU | `sm_89` | 36 / 4608 | 8 GB GDDR6 | 128-bit | unknown | unknown | 35-115 W |
| `rtx_4060_laptop` | NVIDIA GeForce RTX 4060 Laptop GPU | `sm_89` | 24 / 3072 | 8 GB GDDR6 | 128-bit | unknown | unknown | 35-115 W |
| `rtx_4050_laptop` | NVIDIA GeForce RTX 4050 Laptop GPU | `sm_89` | 20 / 2560 | 6 GB GDDR6 | 96-bit | unknown | unknown | 35-115 W |
| `rtx_5000_ada_laptop` | NVIDIA RTX 5000 Ada Generation Laptop GPU | `sm_89` | 76 / 9728 | 16 GB GDDR6 ECC | 256-bit | 576 GB/s | unknown | 80-175 W |
| `rtx_4000_ada_laptop` | NVIDIA RTX 4000 Ada Generation Laptop GPU | `sm_89` | 58 / 7424 | 12 GB GDDR6 ECC | 192-bit | 432 GB/s | unknown | 60-175 W |
| `rtx_3500_ada_laptop` | NVIDIA RTX 3500 Ada Generation Laptop GPU | `sm_89` | 40 / 5120 | 12 GB GDDR6 ECC | 192-bit | 432 GB/s | unknown | 60-140 W |
| `rtx_3000_ada_laptop` | NVIDIA RTX 3000 Ada Generation Laptop GPU | `sm_89` | 36 / 4608 | 8 GB GDDR6 ECC | 128-bit | 256 GB/s | unknown | 35-140 W |
| `rtx_2000_ada_laptop` | NVIDIA RTX 2000 Ada Generation Laptop GPU | `sm_89` | 24 / 3072 | 8 GB GDDR6 | 128-bit | 256 GB/s | unknown | 35-140 W |
| `rtx_1000_ada_laptop` | NVIDIA RTX 1000 Ada Generation Laptop GPU | `sm_89` | 20 / 2560 | 6 GB GDDR6 | 96-bit | 192 GB/s | unknown | 35-140 W |
| `rtx_500_ada_laptop` | NVIDIA RTX 500 Ada Generation Laptop GPU | `sm_89` | 16 / 2048 | 4 GB GDDR6 | 64-bit | 128 GB/s | unknown | 35-60 W |

</details>

<details>
<summary><strong>Ampere Supported SKUs — 38 SKUs (<code>sm_86</code>)</strong></summary>

| SKU Key (`--chip`) | Display Name | Arch | SM / Cores | Memory | Bus | Peak BW | L2 | Power |
|---|---|---|---:|---|---:|---:|---:|---:|
| `rtx_3090_ti` | NVIDIA GeForce RTX 3090 Ti | `sm_86` | 84 / 10752 | 24 GB GDDR6X | 384-bit | 1008 GB/s | 6 MiB | 450 W |
| `rtx_3090` | NVIDIA GeForce RTX 3090 | `sm_86` | 82 / 10496 | 24 GB GDDR6X | 384-bit | 936 GB/s | 6 MiB | 350 W |
| `rtx_3080_ti` | NVIDIA GeForce RTX 3080 Ti | `sm_86` | 80 / 10240 | 12 GB GDDR6X | 384-bit | 912 GB/s | 6 MiB | 350 W |
| `rtx_3080_12gb` | NVIDIA GeForce RTX 3080 (12 GB) | `sm_86` | 70 / 8960 | 12 GB GDDR6X | 384-bit | unknown | unknown | 350 W |
| `rtx_3080_10gb` | NVIDIA GeForce RTX 3080 (10 GB) | `sm_86` | 68 / 8704 | 10 GB GDDR6X | 320-bit | 760 GB/s | 5 MiB | 320 W |
| `rtx_3070_ti` | NVIDIA GeForce RTX 3070 Ti | `sm_86` | 48 / 6144 | 8 GB GDDR6X | 256-bit | 608 GB/s | 4 MiB | 290 W |
| `rtx_3070` | NVIDIA GeForce RTX 3070 | `sm_86` | 46 / 5888 | 8 GB GDDR6 | 256-bit | 448 GB/s | 4 MiB | 220 W |
| `rtx_3060_ti_gddr6` | NVIDIA GeForce RTX 3060 Ti (GDDR6) | `sm_86` | 38 / 4864 | 8 GB GDDR6 | 256-bit | unknown | unknown | 200 W |
| `rtx_3060_ti_gddr6x` | NVIDIA GeForce RTX 3060 Ti (GDDR6X) | `sm_86` | 38 / 4864 | 8 GB GDDR6X | 256-bit | unknown | unknown | 200 W |
| `rtx_3060_12gb` | NVIDIA GeForce RTX 3060 (12 GB) | `sm_86` | 28 / 3584 | 12 GB GDDR6 | 192-bit | unknown | unknown | 170 W |
| `rtx_3060_8gb` | NVIDIA GeForce RTX 3060 (8 GB) | `sm_86` | 28 / 3584 | 8 GB GDDR6 | 128-bit | unknown | unknown | 170 W |
| `rtx_3050_8gb` | NVIDIA GeForce RTX 3050 (8 GB) | `sm_86` | 20 / 2560 | 8 GB GDDR6 | 128-bit | unknown | unknown | 130 W |
| `rtx_3050_6gb` | NVIDIA GeForce RTX 3050 (6 GB) | `sm_86` | 18 / 2304 | 6 GB GDDR6 | 96-bit | unknown | unknown | 70 W |
| `rtx_a6000` | NVIDIA RTX A6000 | `sm_86` | 84 / 10752 | 48 GB GDDR6 ECC | 384-bit | 768 GB/s | 6 MiB | 300 W |
| `rtx_a5500` | NVIDIA RTX A5500 | `sm_86` | 80 / 10240 | 24 GB GDDR6 ECC | 384-bit | 768 GB/s | unknown | 230 W |
| `rtx_a5000` | NVIDIA RTX A5000 | `sm_86` | 64 / 8192 | 24 GB GDDR6 ECC | 384-bit | 768 GB/s | unknown | 230 W |
| `rtx_a4500` | NVIDIA RTX A4500 | `sm_86` | 56 / 7168 | 20 GB GDDR6 ECC | 320-bit | 640 GB/s | unknown | 200 W |
| `rtx_a4000` | NVIDIA RTX A4000 | `sm_86` | 48 / 6144 | 16 GB GDDR6 ECC | 256-bit | 448 GB/s | unknown | 140 W |
| `rtx_a4000h` | NVIDIA RTX A4000H | `sm_86` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `rtx_a2000_12gb` | NVIDIA RTX A2000 12GB | `sm_86` | 26 / 3328 | 12 GB GDDR6 ECC | 192-bit | 288 GB/s | unknown | 70 W |
| `rtx_a2000_6gb` | NVIDIA RTX A2000 (6 GB) | `sm_86` | 26 / 3328 | 6 GB GDDR6 ECC | 192-bit | 288 GB/s | unknown | 70 W |
| `rtx_a1000` | NVIDIA RTX A1000 | `sm_86` | 18 / 2304 | 8 GB GDDR6 | 128-bit | 192 GB/s | unknown | 50 W |
| `rtx_a400` | NVIDIA RTX A400 | `sm_86` | 6 / 768 | 4 GB GDDR6 | 64-bit | 96 GB/s | unknown | 50 W |
| `a40` | NVIDIA A40 | `sm_86` | 84 / 10752 | 48 GB GDDR6 ECC | 384-bit | 696 GB/s | 6 MiB | 300 W |
| `a16` | NVIDIA A16 (per-GPU; 4x GPUs per board) | `sm_86` | 10 / 1280 | 16 GB GDDR6 ECC | 128-bit | 200 GB/s | unknown | unknown (250 W board) |
| `a10` | NVIDIA A10 | `sm_86` | 72 / 9216 | 24 GB GDDR6 ECC | 384-bit | 600 GB/s | unknown | 150 W |
| `a10g` | NVIDIA A10G | `sm_86` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `a10m` | NVIDIA A10M | `sm_86` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `a2` | NVIDIA A2 | `sm_86` | 10 / 1280 | 16 GB GDDR6 ECC | 128-bit | 200 GB/s | unknown | 60 W |
| `rtx_3080_ti_laptop` | NVIDIA GeForce RTX 3080 Ti Laptop GPU | `sm_86` | 58 / 7424 | 16 GB GDDR6 | unknown | unknown | unknown | unknown |
| `rtx_3080_laptop_16gb` | NVIDIA GeForce RTX 3080 Laptop GPU (16 GB) | `sm_86` | 48 / 6144 | 16 GB GDDR6 | 256-bit | unknown | unknown | 80-150+ W |
| `rtx_3080_laptop_8gb` | NVIDIA GeForce RTX 3080 Laptop GPU (8 GB) | `sm_86` | 48 / 6144 | 8 GB GDDR6 | 256-bit | unknown | unknown | 80-150+ W |
| `rtx_3070_ti_laptop` | NVIDIA GeForce RTX 3070 Ti Laptop GPU | `sm_86` | 46 / 5888 | 8 GB GDDR6 | unknown | unknown | unknown | unknown |
| `rtx_3070_laptop` | NVIDIA GeForce RTX 3070 Laptop GPU | `sm_86` | 40 / 5120 | 8 GB GDDR6 | 256-bit | unknown | unknown | 80-125 W |
| `rtx_3060_laptop` | NVIDIA GeForce RTX 3060 Laptop GPU | `sm_86` | 30 / 3840 | 6 GB GDDR6 | 192-bit | unknown | unknown | 60-115 W |
| `rtx_3050_ti_laptop` | NVIDIA GeForce RTX 3050 Ti Laptop GPU | `sm_86` | 20 / 2560 | 4 GB GDDR6 | 128-bit | unknown | unknown | 35-80 W |
| `rtx_3050_laptop_4gb` | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB) | `sm_86` | 16 / 2048 | 4 GB GDDR6 | 128-bit | unknown | unknown | 35-80 W |
| `rtx_3050_laptop_6gb` | NVIDIA GeForce RTX 3050 Laptop GPU (6 GB) | `sm_86` | unknown / unknown | 6 GB GDDR6 | unknown | unknown | unknown | unknown |

</details>

<details>
<summary><strong>Reference-Only Datacenter Boundary — 15 SKUs (<code>sm_80</code>: 5, <code>sm_90</code>: 5, <code>sm_100</code>: 2, <code>sm_103</code>: 3)</strong></summary>

*Strictly excluded from SM occupancy, SASS/PTX analysis, dossier gating, and ABBA picking (`analysis_supported=false`, `architecture=null` in `chip-info`).*

| SKU Key (`--chip`) | Display Name | Arch | SM / Cores | Memory | Bus | Peak BW | L2 | Power |
|---|---|---|---:|---|---:|---:|---:|---:|
| `a100_40gb_pcie` | NVIDIA A100 40GB PCIe | `sm_80` | 108 / 6912 | 40 GB HBM2 ECC | 5120-bit | 1555 GB/s | 40 MiB | 250 W |
| `a100_40gb_sxm4` | NVIDIA A100 40GB SXM4 | `sm_80` | 108 / 6912 | 40 GB HBM2 ECC | 5120-bit | 1555 GB/s | 40 MiB | 400 W |
| `a100_80gb_pcie` | NVIDIA A100 80GB PCIe | `sm_80` | 108 / 6912 | 80 GB HBM2e ECC | 5120-bit | 1935 GB/s | 40 MiB | 300 W |
| `a100_80gb_sxm4` | NVIDIA A100 80GB SXM4 | `sm_80` | 108 / 6912 | 80 GB HBM2e ECC | 5120-bit | 2039 GB/s | 40 MiB | 400 W |
| `a30` | NVIDIA A30 | `sm_80` | unknown / unknown | 24 GB HBM2 ECC | 3072-bit | 933 GB/s | unknown | 165 W |
| `h100_sxm5_80gb` | NVIDIA H100 80GB SXM5 | `sm_90` | 132 / 16896 | 80 GB HBM3 ECC | 5120-bit | 3350 GB/s | 50 MiB | 700 W |
| `h100_pcie_80gb` | NVIDIA H100 80GB PCIe | `sm_90` | 114 / 14592 | 80 GB HBM2e ECC | 5120-bit | 2000 GB/s | 50 MiB | 350 W |
| `h100_nvl_94gb` | NVIDIA H100 NVL (94 GB) | `sm_90` | unknown / unknown | 94 GB HBM3 ECC | 6016-bit | 3938 GB/s | unknown | 400 W |
| `h200_sxm_141gb` | NVIDIA H200 SXM (141 GB) | `sm_90` | unknown / unknown | 141 GB HBM3e | unknown | 4800 GB/s | unknown | 700 W |
| `h200_nvl_141gb` | NVIDIA H200 NVL (141 GB) | `sm_90` | unknown / unknown | 141 GB HBM3e | unknown | 4800 GB/s | unknown | 600 W |
| `b200_hgx` | NVIDIA B200 (HGX B200 per-GPU) | `sm_100` | unknown / unknown | 180 GB HBM3e | unknown | 7700 GB/s | unknown | 1000 W |
| `gb200` | NVIDIA GB200 (NVL72 / NVL4 per-GPU) | `sm_100` | unknown / unknown | 186 GB HBM3e | unknown | 8000 GB/s | unknown | 1200 W |
| `b300_hgx` | NVIDIA B300 (HGX B300 per-GPU) | `sm_103` | unknown / unknown | 270 GB HBM3e | unknown | 7700 GB/s | unknown | 1100 W |
| `gb300` | NVIDIA GB300 (GB300 NVL72 per-GPU) | `sm_103` | unknown / unknown | 279 GB HBM3e | unknown | 8000 GB/s | unknown | 1400 W |
| `gb300_dgx_station` | NVIDIA GB300 (DGX Station) | `sm_103` | unknown / unknown | 252 GB HBM3e ECC | unknown | 7100 GB/s | unknown | unknown |

</details>

### Per-GPU vs. Multi-GPU Board Separation

| SKU Key | GPUs / Board | Per-GPU Memory | Board Memory | Per-GPU Peak BW | Board Aggregate BW | Per-GPU Power | Board Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| `a16` | 4 | 16 GB GDDR6 ECC | 64 GB | 200 GB/s | 800 GB/s | unknown | 250 W |
| `b200_hgx` | 8 | 180 GB HBM3e | 1.4 TB (1,400 GB) | 7.7 TB/s (7,700 GB/s) | 62 TB/s | up to 1,000 W | unknown |
| `b300_hgx` | 8 | 270 GB HBM3e | 2.1 TB (2,100 GB) | 7.7 TB/s (7,700 GB/s) | 62 TB/s | up to 1,100 W | unknown |

### Documented Catalog Gaps & Field Limitations

1. **GB10 OEM desktops (64 GB / partner variants) & RTX Spark N1X (`sm_121`):** Excluded from auto-matching so DGX Spark 128 GB / 48-SM specs are never silently projected onto OEM/N1X configurations.
2. **NVIDIA B100 (`sm_100`):** Superseded by HGX B200 and GB200 in NVIDIA's current Blackwell Datasheet and CUDA GPU table; no standalone current NVIDIA datasheet table is published.
3. **Ampere Workstation Laptop GPUs (`sm_86`, RTX A5500–A500 Laptop):** While GeForce RTX 30-series Laptop GPUs are curated from NVIDIA's official UK table (`nvidia.com/en-gb/geforce/laptops/30-series/`), NVIDIA's live workstation laptop comparison pages no longer serve per-SKU RTX A-series Laptop spec tables. Excluded rather than populated from third-party databases; live resolution preserves generic live properties without collapsing to desktop RTX A-series SKUs.
4. **Regional / Export & Specialized Datacenter/Laptop/Embedded Variants (`RTX 3050 A Laptop GPU`, `A100-SXM-64GB`, `A800` family, `H800`, `H20`/`H20-3e`, `GH200`, `VR NVL72`, Embedded MXM Modules):** Excluded; live resolution treats them as `unlisted` and preserves live properties.
5. **Unpublished per-SKU fields (NVIDIA-primary only):** Curated facts use NVIDIA-primary sources only and never equate vGPU framebuffers or non-NVIDIA cloud/partner specs with curated hardware facts: `l20`, `l20_liquid_cooled`, `l2` (vGPU framebuffer not equated to physical VRAM), `rtx_2000e_ada`, `rtx_5090_d` (original `nvidia.cn` URL redirects to `rtx-5090-d-v2`), `a10g` (AWS EC2 G5 details kept strictly in `external_notes`), `a10m`, and `rtx_a4000h` are curated as distinct official NVIDIA identities with unpublished physical fields explicitly `null` in `unknown_fields`. Workstation datasheets (`RTX PRO Blackwell`, `RTX Ada`, `RTX 5880 Ada`, `RTX 2000 Ada`, `RTX A5500–A400`) and several GeForce/datacenter sheets omit L2 cache, bandwidth, bus width, and/or SM counts (`A30`, `H200`, `B200`, `GB200`, `B300`, `GB300`, `RTX 3050 Laptop 6 GB`). All omitted fields stay `null` in `unknown_fields`; built-in `--live` queries (`nvidia-smi` / CUDA runtime helper) report observed VRAM, SM count, L2 cache, and compute capability when running on hardware, while fields not emitted by those queries (such as peak bandwidth or memory type) stay unmeasured unless supplied externally.

---

## Verification & Testing

Run the offline unit test suite (CPU-only, zero GPU queries):

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python3 -m unittest discover -s tests -v
```

For heavy native CUDA builds on shared hosts, bound CPU/I/O priority and concurrency:

```bash
nice -n 10 ionice -c 2 -n 7 nvcc -O3 -arch=sm_120a src/cuda_xray/native/cuda_xray_runner.cu -o ./cuda_xray_runner
```

---

## License & Attribution

Licensed under the MIT License — see [`LICENSE`](LICENSE).
Concept, workflow structure, and verification philosophy adapted from [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray), Copyright (c) 2026 Jason Titus.
