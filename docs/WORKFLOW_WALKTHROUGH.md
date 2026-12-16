# End-to-End Local Inference Optimization Walkthrough

This guide walks through a complete, reproducible `cuda-xray` optimization session on a local NVIDIA GPU (`sm_120a`, e.g., RTX 5090 / RTX PRO 6000 Blackwell) targeting a decode-path CUDA kernel in an inference engine such as `llama.cpp`, `vLLM`, `SGLang`, or a custom PyTorch/CUDA extension.

---

## Step 1: Preflight GPU Contention & Ground Hardware

Before profiling or timing anything, verify that no competing model server or background compute job is contending for the GPU, detect your hardware, and verify your CUDA/Nsight toolchain:

```bash
# 1. Confirm GPU is idle and no cuda-xray lock is held
cuda-xray worker-status

# 2. Detect live GPU and match conservatively against the 111-SKU catalog
cuda-xray chip-info --live

# 3. Verify nvcc, ptxas, cuobjdump, nsys, and ncu versions for sm_120a
cuda-xray toolchain --arch sm_120a
```

Check that `worker-status` reports no foreign compute PIDs and `chip-info --live` confirms a supported SM architecture (`sm_86`, `sm_89`, `sm_120*`, or `sm_121*`).

---

## Step 2: Profile the Target Engine Workload

Profile a short, representative decode workload with bounded Nsight Compute launches (`--launch-skip` / `--launch-count`) while retaining the Nsight Systems SQLite export and emitting a signed same-run wall-time receipt:

```bash
mkdir -p work

cuda-xray profile \
  --chip rtx_5090 \
  --emit-wall-receipt work/wall_receipt.json \
  --keep-sqlite work/trace.sqlite \
  --launch-skip 30 --launch-count 40 \
  --out work/profile.json -- \
  ./build/bin/llama-bench -m models/sample-8b-q4_k_m.gguf -p 0 -n 128 -r 1
```

Because `--out` is passed, `profile` writes the full JSON to `work/profile.json` and prints a compact summary to stdout.

### Troubleshooting Non-Root Linux & WSL2 (`ERR_NVGPUCTRPERM` / `nsys_no_kernel_activity`)

By default, NVIDIA drivers restrict hardware performance counters (`ncu`) to administrators.

1. **Native Linux — Zero-root path:** `nsys` timeline tracing does not require admin counters. The command above still records `work/trace.sqlite` and `work/wall_receipt.json`, establishing verified `app_e2e_share_pct` (`whole_application_e2e_established: true`). Any kernel consuming `>= 2.0%` of whole-application wall time passes `dossier` cleanly while `profile.json` explicitly lists unmeasured NCU counters in `missing_metrics`.
2. **Native Linux — Unlock full Nsight Compute SOL & warp-stall counters:**
   ```bash
   echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
   sudo update-initramfs -u   # Fedora/RHEL: sudo dracut --force
   # Reboot, then verify RmProfilingAdminOnly: 0
   cat /proc/driver/nvidia/params | grep RmProfilingAdminOnly
   ```
3. **WSL2 — Enable Windows host counters & check `nsys` prerequisites:**
   - Linux `modprobe` does **not** apply inside WSL2. On Windows, open **NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> Allow access to the GPU performance counters to all users**, then run `wsl --shutdown` in Windows PowerShell/CMD and reopen WSL2.
   - Run `cuda-xray toolchain` to verify WSL2 detection and ensure no native Linux `nvidia-driver` shadows `/usr/lib/wsl/lib/libcuda.so.1` (Windows host driver R525+ on Win11 / R545+ on Win10 is required for `nsys` CUDA tracing; `cuda-xray profile` automatically applies WSL2-safe flags and `NSYS_CONFIG_DIRECTIVES="CuptiUseRawGpuTimestamps=false"`).
4. **Locked-down WSL2 / container fallback (when both `ncu` and `nsys` are blocked):**
   - Run `cuda-xray analyze` (zero-GPU static PTX/SASS cliffs), `cuda-xray profile --fallback-cmd "<cuda_events_timing_cmd>"` (or `src/cuda_xray/native/cuda_xray_hook.h` `CUDA_XRAY_TIME_LAUNCH` -> `cuda-xray capture --from-jsonl`), `cuda-xray diff-test`, and `cuda-xray pick` (ABBA drift-gated benchmark). `profile` and `dossier` cleanly surface `UNPRIVILEGED_TIMING_ONLY` with explicit `missing_metrics`.

---

## Step 3: Map Top Hotspots to Source (`analyze-trace`) & Run Compiler Forensics (`analyze`)

Bridge the ranked hotspots in `work/profile.json` straight to your engine's `.cu`, `.cubin`, or `.ptx` files:

```bash
cuda-xray analyze-trace \
  --profile-json work/profile.json \
  --src-dir ./ggml/src/ggml-cuda \
  --top-n 5 \
  --out work/trace_map.json
```

`analyze-trace` ranks the top-5 GPU kernels, ignores closed-source vendor kernels (such as `cuBLAS`/`cuDNN`) where source is absent, matches owned kernels to files in `--src-dir`, and prints ready-to-run `analyze` and `dossier` commands.

Run offline compiler forensics on the top editable hotspot (CPU-only, zero GPU calls):

```bash
CUDA_VISIBLE_DEVICES="" cuda-xray analyze \
  ./ggml/src/ggml-cuda/norm.cu \
  --arch sm_120a \
  --block-threads 256 \
  -I ./ggml/include -I ./ggml/src/ggml-cuda \
  --kernel rms_norm_f32 \
  --out work/analyze.json
```

Inspect register counts, register spill bytes, SMEM (including the 1,024 B CUDA runtime reservation per CTA), CC 12.x hardware barriers (`24 / barriers_used`), and next occupancy-cliff deltas.

---

## Step 4: Enforce the Pre-Gate & Generate the `< 15 KB` Dossier (`dossier`)

Pass the static analysis, profile, and persistent world model to `dossier` (`--chip rtx_5090` automatically derives `--arch sm_120a` and fails closed if an explicit `--arch` conflicts):

```bash
cuda-xray dossier \
  --kernel rms_norm_f32 \
  --chip rtx_5090 \
  --source ./ggml/src/ggml-cuda/norm.cu \
  --analysis-json work/analyze.json \
  --profile-json work/profile.json \
  --world-model work/world_model.json \
  --hypothesis "vectorize fp32 loads to float4 and replace SMEM warp reduction with __shfl_xor_sync" \
  --hypothesis-class structural \
  --json-out work/dossier.json \
  --out work/dossier.md
```

- **Exit `0` (`authorized: true`):** Read `work/dossier.md` (`< 15 KB`) and implement **one bounded change** targeting the measured stall (e.g., `lg_throttle` / `short_scoreboard`).
- **Exit `3` (`BLOCK_SOL_SATURATED`):** The kernel is already `>= 88%` SOL. Do not burn turns micro-tuning unroll factors; pivot `--hypothesis-class` to `byte_volume`, `fusion` (e.g., fuse `RMSNorm + residual add`), or `algorithmic`.
- **Exit `3` (`BLOCK_HARD_STOP_ATTEMPTS`):** Two `structural` attempts have already failed on this target. Pivot class or move to the next hotspot in `work/trace_map.json`.
- **Repeated NCU launches:** If a kernel launched with multiple distinct geometries in `ncu.csv`, pass `--ncu-launch-id <id>` to target one specific launch.

---

## Step 5: Differential Correctness (`diff-test`) & Cold-L2 ABBA Picking (`pick`)

Compile your baseline and candidate `.cubin` (or `.ptx`) kernels and build the bundled generic CUDA Driver API runner once:

```bash
nice -n 10 ionice -c 2 -n 7 nvcc -std=c++17 -O3 -arch=sm_120a \
  src/cuda_xray/native/cuda_generic_runner.cu -lcuda -o ./cuda_generic_runner
```

Create a per-variant `work/runner_base.json` / `work/runner_cand.json` (each passed to `./cuda_generic_runner --spec work/runner_*.json --mode diff|bench`, dry-run verifiable offline with `--validate-spec`) and an experiment comparison `work/diff_spec.json` declaring `base_shape`, input/output tensors, device/toolchain metadata, and variant commands (see both schemas in [`skills/cuda-xray/references/RUNNER_CONTRACT.md`](../skills/cuda-xray/references/RUNNER_CONTRACT.md)).

### 5a. Mandatory Differential Test (Before Any Timing)

```bash
cuda-xray diff-test --spec work/diff_spec.json --out work/diff_receipt.json
```

`diff-test` automatically tests:
1. Exact deployment `base_shape`
2. Warp-aligned shape (`% 32 == 0`)
3. Every missing mod-4 odd-tail residue `{1, 2, 3}`
4. Leading/trailing guard canaries (`0xDEADBEEF` / `0xCAFEBABE`), interior poison, and read-only input readback

A passing run (`exit 0`) emits `work/diff_receipt.json` (`cuda-xray-diff-receipt/3`) with a SHA-256 canonical manifest bound to the on-disk binaries, workload, device UUID, and toolchain. Any parity mismatch or canary corruption exits `2` and blocks `pick`.

### 5b. Warm Palindromic ABBA Selection with Built-In Telemetry

```bash
cuda-xray pick \
  --spec work/diff_spec.json \
  --diff-receipt work/diff_receipt.json \
  --auto-telemetry \
  --rotate-schedule \
  --require-raw-telemetry \
  --rounds 3 --warmup 2 \
  --l2-flush-mib 192 \
  --cache ~/.cuda-xray/pick.json \
  --out work/pick_result.json
```

- `--auto-telemetry` collects in-window NVML / persistent `nvidia-smi` clock, power, and temperature samples with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and strict UUID matching.
- `--rotate-schedule` rotates palindromic ABBA ordering across rounds to cancel thermal ramp bias.
- Tied or inconclusive results return `NO_WINNER` (`cache_written: false`) without modifying `~/.cuda-xray/pick.json`.
- Any drift violation (`REJECTED_DRIFT`), stale receipt (`REFUSED_DIFF_TEST`), or under-flushed L2 (`REFUSED_L2_FLUSH`) exits `2` with zero cache writes.

### 5c. Record Attempt & Verify Cache Lookup

Log the attempt in `work/world_model.json` (whether kept or rejected):

```bash
cuda-xray world-model add \
  --file work/world_model.json \
  --target rms_norm_f32 \
  --dossier-json work/dossier.json \
  --id a1 \
  --kind structural \
  --hypothesis "vectorize fp32 loads to float4 and warp shuffle reduction" \
  --status KEEP \
  --arch sm_120a \
  --delta "+16.4%" \
  --why "eliminated lg_throttle and shared-memory bank stalls"
```

Verify engine-side cache lookup with `read-pick`:

```bash
cuda-xray read-pick \
  --spec-id rms_norm_f32.n1048576 \
  --sm sm_120a \
  --spec work/diff_spec.json \
  --workload-digest "<workload_digest>" \
  --expected-sha256 "<winner_binary_sha256>" \
  --cache ~/.cuda-xray/pick.json
```

---

## Step 6: End-to-End Served-Engine Verification (`llmprobe`)

Isolated kernel wins do not guarantee end-to-end token-rate gains (launch gaps, memory pressure, or graph capture can mask them). Confirm the real engine speedup with `llmprobe` in ABBA order:

```bash
# CLI engine build comparison (e.g., llama-bench baseline vs candidate)
cuda-xray llmprobe \
  --baseline-cmd "./build-base/bin/llama-bench -m models/sample-8b-q4_k_m.gguf -p 0 -n 128 -r 3 -o json" \
  --candidate-cmd "./build-cand/bin/llama-bench -m models/sample-8b-q4_k_m.gguf -p 0 -n 128 -r 3 -o json" \
  --rounds 3 \
  --out work/llmprobe.json

# Or OpenAI-compatible HTTP server comparison (vLLM, SGLang, llama-server)
cuda-xray llmprobe \
  --baseline-url http://127.0.0.1:8000/v1/chat/completions \
  --candidate-url http://127.0.0.1:8001/v1/chat/completions \
  --model sample-8b \
  --rounds 3 \
  --out work/llmprobe_http.json
```

Only merge or advertise the optimization once `diff-test` (`exit 0`), `pick` (`exit 0`, verified winner), and `llmprobe` (`exit 0`, statistically significant E2E gain with clean thermal/clock telemetry) all agree.
