# CUDA X-Ray (`cuda-xray`)

**Zero-dependency offline compiler forensics, Nsight profiling, dual-canary differential verification, and warm ABBA variant selection for NVIDIA CUDA kernels (`sm_86`, `sm_89`, `sm_120`/`120a`, `sm_121`/`121a`).**

Concept, workflow architecture, and MIT license adapted from and crediting [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray) by Jason Titus (`Copyright (c) 2026 Jason Titus`).

---

## Premise & Priors

1. **Source text does not predict CUDA occupancy or speed.** Registers allocate in 256-register warp chunks across 4 SM sub-partitions; shared memory allocates in 128-byte blocks against a 100 KiB SM pool after adding NVIDIA's **1,024 B runtime SMEM reservation per CTA** (aligned with CUDA 13.1 `cuda_occupancy.h`); on CC 12.x (`sm_120`/`sm_121`), hardware barrier allocation (`EIATTR_NUM_BARRIERS`, capped by `24 / barriers_used`) also limits active CTAs per SM.
2. **Never authorize a benchmark or cache entry on stale, incomplete, or tied evidence.** Modern Ada and Blackwell GPUs carry large L2 caches and dynamic boost clocks. `pick` requires a current-version (`cuda-xray-diff-receipt/3`), verified, bitwise-equal `diff-test` receipt bound via an unkeyed SHA-256 canonical manifest (stale-edit detection for honest local workflows, not cryptographic anti-tamper against a hostile local actor) to the exact on-disk binaries, POSIX `PATH`-resolved `argv[0]` executables, literal and shape-expanded invoked scripts, ordered variant roles, exact timed workload (`base_shape`, `dtype`, `base_output_elements`), complete validated device identity (`device` name, exact integer CUDA ordinal `device_index`, and strict NVIDIA GPU/MIG `device_uuid`, with ALL supplied synonyms such as `device_index`/`index` and `device_uuid`/`uuid`, ALL redundant top-level receipt copies/digests, and FULL per-variant/per-case coverage, manifest-derived input hashes, single consistent reference baseline output per case across all arms/repeats, canaries, finite zero error maxima, and derived eligibility strictly verified against `canonical_manifest` **before warmup** with zero runner calls on conflict), and matching target-compatible toolchain. Every timed slot must supply exact integral counts (`N`/shape dims, explicit `output_elements`, `warmup`, `iters == len(raw_samples_us)`, `l2_cache_bytes`, `l2_flushed_bytes`), matching `slot`, mandatory per-slot `run_nonce`, a strictly positive non-overlapping measurement interval `[measurement_start_s, measurement_end_s]` wholly contained within the controller's actual invocation window (`+/- 5 ms` documented wall-clock precision tolerance), positive `raw_samples_us` (medians and CIs are recomputed **solely** from `raw_samples_us`), consistent measured `l2_cache_bytes` (`l2_flushed_bytes > max(128 MiB, measured L2)`), and fresh finite SM clock/power/temperature telemetry matched by strict CUDA `device_uuid` (accounting for `CUDA_VISIBLE_DEVICES` remapping, reconciling all telemetry UUID synonyms) with at least one complete acquisition interval `[t_req, t_ack]` (`telemetry_sample_intervals_s`) wholly inside `[measurement_start_s, measurement_end_s]`. Tied, near-tied, or inconclusive runs return explicit `NO_WINNER` (`winner_label: null`, `cache_written: false`) and leave any prior cached winner byte-for-byte unchanged.
3. **Never burn optimization turns on unmeasured, saturated, or exhausted kernels.** `dossier` blocks when authorizing evidence is missing (`BLOCK_MISSING_EVIDENCE`), vetoes structural micro-tweaks at `>= 88%` SOL (`BLOCK_SOL_SATURATED`), requires measured Nsight Compute SOL headroom (`>= 15%` general threshold, or strict `> 15%` with `--strict-sol-headroom` campaign policy) **OR** verified same-run whole-application E2E share `>= 2%` (`e2e_share_pct`, e.g., via `profile --nsys-sqlite ... --app-wall-ms ...` or explicit `--e2e-share-pct`; GPU-only trace span share `gpu_span_share_pct` is **diagnostic only** and never authorizes optimization), resolves **one unified lossless full C++ kernel identity** (preserving anonymous and spaced namespaces, NVCC anonymous translation-unit tags `_GLOBAL__N__<tu_tag>`, templates, complete overload signatures, exact case, SQLite/ELF-verified `mangledName` ↔ `demangledName` bindings persisted in `verified_symbol_map`, and reconciling unique complete global/namespace/template heads and transitive explicit alias chains in both directions while keeping local shorthand queries local and rejecting duplicate/conflicting equivalent source rows regardless of spelling or row order) across analysis, Nsight Compute, Nsight Systems, replay, and persistent transactionally-locked attempt history (`world_model.json`, keeping exact overloads and distinct anonymous TUs independent while blocking 2 failed structural attempts symmetrically across verified spellings and failing closed on ambiguity, alias cycles, uncertain parameterless targets when overloads exist, or cross-source conflicts), and enforces a persistent **hard 2-attempt cap** on failed structural hypotheses. Downstream enforcement of a passed dossier before editing code is procedural in the workflow harness.
4. **Separate curated reference specs from live hardware queries.** Offline analysis and tests never invoke a GPU. Architecture-level occupancy constants match CUDA 13.1 `cuda_occupancy.h`; board-specific SKU datasheet fields (SM count, L2, BW, TDP) are explicitly tagged as `datasheet_estimate_fields` (unverified until live hardware measurement) and kept separate from validated `--live` `nvidia-smi` / CUDA runtime queries (live consistency checks verify base SM architecture).

---

## Core Intuition

CUDA kernel optimization runs as a **five-stage closed loop** with fail-closed CLI gates between stages:

1. **Target & Ceiling (`chip-info`, `toolchain`)** — Inspect `cuda_occupancy.h`-aligned architecture limits (`--arch sm_86|sm_89|sm_120|sm_120a|sm_121|sm_121a`) or exact curated SKUs (`--chip rtx_5090`, `--chip gb10`), keeping validated live queries separate (`--live`) and verifying A/B compiler toolchains are known, matching, and compatible with the target SM.
2. **Offline Compiler Forensics (`analyze`)** — Analyze `.cu`, `.ptx`, or `.cubin` offline via `nvcc -Xptxas=-v`, `ptxas -v`, and `cuobjdump` (`--dump-elf`, `--dump-resource-usage`, `--dump-sass`, `--dump-ptx`). Verifies cubin ELF validity, target/symbol/register/SMEM/barrier agreement with any sidecars (`ptxas`, `SASS`, `PTX`), and `EIATTR_NUM_BARRIERS`; normalizes `sm_120*`/`sm_121*` 1 KiB reserved SMEM once; reports unavailable bare-cubin counts explicitly as `null`; and falls back to PTX/ELF when `nvdisasm` is not installed.
3. **Real Measurement (`profile`, `capture`, `replay`)** — Auto-discovers `ncu` and `nsys` in `PATH` and `/opt/nvidia/nsight-*`. Parses all three real Nsight Compute CSV formats (default labels, `--print-metric-name name --print-units base`, and `--page raw`) with per-kernel `missing_metrics` and complete read+write DRAM accounting (counter availability varies by board catalog), plus Nsight Systems `.sqlite` (`--nsys-sqlite`, reading `CUPTI_ACTIVITY_KIND_KERNEL` joined with `StringIds` for exact `mangledName`/`demangledName`/geometry linkage and computing verified same-run `app_e2e_share_pct` when `--app-wall-ms` is supplied) and `cuda_gpu_trace` CSV/text with per-device interval-sweep exclusive time (explicitly marking `gpu_span_share_pct` diagnostic-only and separating `gpu_trace_span_established` from `whole_application_e2e_established`, rejecting summary/multi-device spans for dossier gating). Capture ingestion reconciles EVERY recognized Nsight Systems CSV dimension (`GrdX..BlkZ`) and SMEM (`DymSMem`/`DynSMem`/`StcSMem`) column after unit conversion (rejecting duplicate or cross-column disagreements) and reconciles `block` vs `threads` and all dynamic SMEM aliases consistently across capture, manifest validation, and replay. **CUDA 13.1+ `LD_PRELOAD` limitation:** `nvcc --cudart=shared` `<<<...>>>` lowers to symbol-versioned internal `__cudaLaunchKernel@libcudart.so.13` taking opaque `cudaKernel_t` and is **unsupported** by `LD_PRELOAD` interposition (as are static `cudart_static` binaries); use Nsight Systems (`capture --from-nsys` / `profile --nsys-sqlite`) or compile-time `native/cuda_xray_hook.h` instead. Replay verification recomputes every entry's tensor-inclusive `shape_id` and `shapes_digest`, enforces full lossless kernel identity, and requires exact matching `shape_id` or explicit 3-axis `grid`/`block`, `shared_mem_bytes`, all semantic `shapes`, and `tensors` if captured, rejecting contradictions (including conflicting `block` vs `threads`). On `ERR_NVGPUCTRPERM`, discards partial failed CSVs and falls back **only** to an explicit validated `--fallback-cmd` timing adapter while listing every missing hardware counter in `missing_metrics`.
4. **Pre-Gated Dossier (`dossier`, `world-model`)** — Combines lossless qualified/mangled static forensics, verified matched profiler stalls/SOL (unrounded), and architecture-valid `STALL_TO_TRANSFORM_MENU` hints into a strict `< 15 KB` (`<= 14,999` bytes) packet with separately budgeted variable fields (preserving all 5 required sections) backed by a required, lock-protected, persisted `--world-model` file. `--force` emits diagnostics only and still exits `3` when blocked.
5. **Diff-Test Before Pick (`diff-test` → `pick` → `read-pick`)** — Verifies the exact deployment `base_shape`, a warp-aligned case (`% 32 == 0`), and every missing mod-4 residue `{1, 2, 3}` (`% 32 != 0`) per relevant dimension with leading & trailing guard canaries, interior poison (with fully validated dual-poison disambiguation for integer `u8` `0xA5`), affirmative runner identity/count receipts, and read-only input post-image immutability checks. Selection (`eligible_for_pick`) strictly requires bitwise equality and zero non-finites. Only a valid, matching receipt unlocks warm palindromic ABBA timing (recomputing all stats exclusively from `raw_samples_us`), consistent measured cold-L2 flushes, same-device & tested-vs-timed workload reconciliation, telemetry/drift checks, fixed-horizon log-space paired Student-t 95% CIs with Holm-Bonferroni correction across multiple candidates, and integrity-checked, manifest-bound per-SM `pick.json` caching. (Note: physical CUDA execution, cache eviction, live telemetry, real counter access, and empirical coverage under dependent hardware timings require live GPU Phase 2 validation.)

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
# Parse saved Nsight Compute (labels, metric names, or raw page) and Nsight Systems SQLite/CSV exports offline
# (--nsys-sqlite preserves exact mangledName <-> demangledName + per-geometry exclusive time;
#  --app-wall-receipt binds an external launch-to-exit wall receipt to SQLite PID/UUID/window and rejects
#  denominators shorter than GPU kernel, CUDA runtime API, or combined activity spans)
cuda-xray profile --ncu-csv ncu.csv --nsys-sqlite trace.sqlite --app-wall-receipt workload_wall_receipt.json --chip rtx_5090 --ideal-bytes 67108864 --out profile.json

# Live profiling with explicit CUDA-events fallback when ncu hits ERR_NVGPUCTRPERM
cuda-xray profile --chip rtx_5090 \
  --fallback-cmd "./cuda_xray_runner --mode bench --variant base --n 1048576 --l2-flush-mib 192" \
  --out profile.json -- ./my_engine

# Ingest nsys CSV (recommended for CUDA 13.1+; LD_PRELOAD does not support CUDA 13.1+ shared <<<...>>> __cudaLaunchKernel)
cuda-xray capture --from-nsys trace.csv --out capture.json
cuda-xray replay capture.json -- ./my_replay_harness --kernel {kernel} --shape-id {shape_id} --grid {grid} --block {block} --smem {shared_mem_bytes}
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
  --json-out dossier.json \
  --out dossier.md

# Record a kept or rejected structural attempt bound to the current resolved kernel identity
# (supply --profile-json / --dossier-json / --analysis-json or the exact full overload signature;
# hard stop triggers at 2 failed structural attempts)
cuda-xray world-model add --file world_model.json --target example_axpy_vec4 --dossier-json dossier.json --id a1 \
  --kind structural --hypothesis "vectorize loads to float4" --status KEEP --delta "+18.4%"
cuda-xray world-model add --file world_model.json --target example_axpy_vec4 --profile-json profile.json --id a2 \
  --kind structural --hypothesis "unroll 8x with extra accumulators" --status REJECT --delta "-1.2%"
```

### 6. Build the executable CUDA runner & run `diff-test` → `pick` → `read-pick`

Build the bundled runner (CPU-only build; use `--cudart=shared` if testing `LD_PRELOAD`):

```bash
nvcc -O3 -arch=sm_120a src/cuda_xray/native/cuda_xray_runner.cu -o ./cuda_xray_runner
```

Write a per-slot telemetry adapter (`bench_adapter.py`) that invokes `./cuda_xray_runner --mode bench --device <id>`, resolves `<id>` through `CUDA_VISIBLE_DEVICES` to the physical GPU for `nvidia-smi`, matches readings by strict CUDA `device_uuid`, and requires at least one **complete telemetry query acquisition `[t_req, t_ack]` wholly inside `[measurement_start_s, measurement_end_s]`**:

```python
# bench_adapter.py (user-supplied live GPU telemetry wrapper bound to device UUID & complete in-interval acquisition)
import json, os, statistics, subprocess, sys, threading, time

args = sys.argv[1:]
cuda_idx = int(args[args.index("--device") + 1]) if "--device" in args else 0

# Map CUDA ordinal through CUDA_VISIBLE_DEVICES to the physical GPU selector for nvidia-smi
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if vis:
    vis_list = [x.strip() for x in vis.split(",") if x.strip()]
    smi_target = vis_list[cuda_idx]
else:
    smi_target = str(cuda_idx)

samples = []  # (t_req, t_ack, uuid, clock_sm_mhz, power_w, temp_c)
stop = threading.Event()

def _poll():
    while not stop.is_set():
        t_req = time.time()
        line = subprocess.check_output(
            [
                "nvidia-smi", "-i", smi_target,
                "--query-gpu=uuid,clocks.current.sm,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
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
    stop.set()
    th.join(timeout=2.0)

t0 = float(out["measurement_start_s"])
t1 = float(out["measurement_end_s"])
run_uuid = str(out["device_uuid"]).strip()
in_window = [s for s in samples if s[2] == run_uuid and t0 <= s[0] <= s[1] <= t1]
if not in_window:
    raise SystemExit(
        f"telemetry error: no complete nvidia-smi query for {run_uuid} wholly inside measured interval [{t0:.6f}, {t1:.6f}]"
    )
out.update(
    telemetry_device_uuid=run_uuid,
    telemetry_sample_intervals_s=[[s[0], s[1]] for s in in_window],
    telemetry_timestamps_s=[s[1] for s in in_window],
    telemetry_samples=[
        {"t_req_s": s[0], "t_ack_s": s[1], "uuid": s[2], "clock_sm_mhz": s[3], "power_w": s[4], "temp_c": s[5]}
        for s in in_window
    ],
    clock_sm_mhz=statistics.median(s[3] for s in in_window),
    power_w=statistics.median(s[4] for s in in_window),
    temp_c=max(s[5] for s in in_window),
)
print(json.dumps(out))
```

Write a complete `spec.json` with two `N`-element float inputs, exact deployment/timed `N`, build `toolchain` metadata, guards, and runner commands (note: `cuda_xray_runner` requires explicit `--n` in both `diff` and `bench` modes):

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
  "toolchain": {
    "cuda_version": "13.1.115",
    "sm_arch": "sm_120a",
    "cxx_id": "GNU",
    "cxx_version": "15.2.0",
    "flags": ["-O3"]
  },
  "variants": [
    {
      "label": "base",
      "binary": "./cuda_xray_runner",
      "function_name": "example_axpy_base",
      "diff_cmd": ["./cuda_xray_runner", "--mode", "diff", "--device", "0", "--variant", "base", "--n", "{N}", "--input-a", "{input_a}", "--input-b", "{input_b}", "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}"],
      "bench_cmd": ["python3", "./bench_adapter.py", "--device", "0", "--variant", "base", "--n", "{N}", "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}", "--slot", "{slot}", "--run-nonce", "{run_nonce}"]
    },
    {
      "label": "vec4",
      "binary": "./cuda_xray_runner",
      "function_name": "example_axpy_vec4",
      "diff_cmd": ["./cuda_xray_runner", "--mode", "diff", "--device", "0", "--variant", "vec4", "--n", "{N}", "--input-a", "{input_a}", "--input-b", "{input_b}", "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}"],
      "bench_cmd": ["python3", "./bench_adapter.py", "--device", "0", "--variant", "vec4", "--n", "{N}", "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}", "--slot", "{slot}", "--run-nonce", "{run_nonce}"]
    }
  ]
}
```

Run verification, selection, and full-manifest verified cache lookup:

```bash
cuda-xray diff-test --spec spec.json --out diff_receipt.json
cuda-xray pick --spec spec.json --diff-receipt diff_receipt.json --rounds 3 --warmup 2 --l2-flush-mib 192 --cache ~/.cuda-xray/pick.json --out pick_result.json

# Verified engine-side lookup requires manifest_sha256 (or --spec), workload_digest, and expected winner binary SHA-256:
cuda-xray read-pick \
  --spec-id example_axpy.n1048576 \
  --sm sm_120a \
  --spec spec.json \
  --workload-digest "<workload_digest_from_pick_result>" \
  --expected-sha256 "<winner_binary_sha256>" \
  --cache ~/.cuda-xray/pick.json
```

**Expected failure & no-winner examples (zero cache writes; any prior winner stays byte-for-byte intact):**
- Tied, near-tied, or statistically inconclusive raw samples → `pick` returns `status: "NO_WINNER"` (`winner_label: null`, `cache_written: false`) and never creates or overwrites `pick.json`.
- Mutating `spec.json` (`base_shape`, `function_name`, `bench_cmd`, binary bytes) after `diff-test` → `pick` exits `2` with `REFUSED_DIFF_TEST`.
- Omitting telemetry, mismatched `device_uuid`, out-of-window telemetry timestamps, or exceeding drift thresholds → `pick` exits `2` with `REFUSED_RUNNER_MISMATCH`, `REFUSED_MISSING_TELEMETRY`, or `REJECTED_DRIFT`.
- Passing `--l2-flush-mib 128` (or `<= device L2`) → `pick` exits `2` with `REFUSED_L2_FLUSH`.
- Running `dossier` with no SOL/share evidence or after 2 failed structural attempts → exits `3` (`BLOCK_MISSING_EVIDENCE` / `BLOCK_HARD_STOP_ATTEMPTS`, even with `--force`).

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
