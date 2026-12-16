# CUDA X-Ray End-to-End Workflows

Practical step-by-step optimization loops for local AI inference engines and custom CUDA workloads. All commands use `./scripts/cuda-xray` from `skills/cuda-xray/` (or `cuda-xray` if installed via `pip install -e .`).

---

## 1. Standard 7-Step Engine Optimization Loop

Use this loop whenever optimizing `llama.cpp`, `vLLM`, `SGLang`, PyTorch custom ops, Triton kernels, or standalone CUDA code.

### Step 0: Preflight GPU Contention & Ground Hardware

```bash
# Confirm no competing compute processes or stale GPU locks exist
./scripts/cuda-xray worker-status

# Identify live GPU and confirm supported architecture (sm_86, sm_89, sm_120/120a, sm_121/121a)
./scripts/cuda-xray chip-info --live

# Confirm nvcc, ptxas, cuobjdump, ncu, and nsys availability
./scripts/cuda-xray toolchain --arch sm_120a
```

Never run bare `chip-info --list` or `chip-info --arch <sm>` without `--brief` in an agent context; use `--brief` or `--chip <exact_sku_key>` instead.

### Step 1: Profile the Real Engine Workload

```bash
./scripts/cuda-xray profile \
  --chip rtx_5090 \
  --emit-wall-receipt artifacts/wall_receipt.json \
  --keep-sqlite artifacts/trace.sqlite \
  --launch-skip 20 --launch-count 40 \
  --out artifacts/profile.json -- \
  ./my_engine --model model.gguf --prompt-len 512 --gen-len 128
```

- `--emit-wall-receipt` wraps the child process, measures external monotonic wall time, binds child PID + binary SHA-256 + GPU UUID, and writes a signed `cuda-xray-app-wall-receipt/1` JSON.
- `--keep-sqlite` retains the Nsight Systems SQLite export so you can reuse it for `capture --from-nsys-sqlite` or offline `profile` re-runs.
- `--launch-skip` / `--launch-count` prevent `ncu` from replaying thousands of decode tokens for hours.

**Manual Nsight producer commands (for offline ingestion):**

```bash
# Nsight Systems timeline (no admin counter privileges required)
nsys profile -t cuda,nvtx --stats=false -o trace_run -- ./my_engine --bench
nsys export --type sqlite --force-overwrite true -o trace.sqlite trace_run.nsys-rep

# Nsight Compute CSV (mangled names required for lossless C++ overload matching)
ncu --csv --kernel-name-base mangled --print-kernel-base mangled --rename-kernels 0 \
  --launch-skip 10 --launch-count 20 -- ./my_engine --bench > ncu.csv

# Offline ingestion into cuda-xray profile
./scripts/cuda-xray profile --ncu-csv ncu.csv --nsys-sqlite trace.sqlite \
  --app-wall-receipt wall_receipt.json --chip rtx_5090 --out artifacts/profile.json
```

### Step 2: Bridge Hotspots to Source (`analyze-trace`)

```bash
./scripts/cuda-xray analyze-trace \
  --profile-json artifacts/profile.json \
  --src-dir ./src \
  --top-n 5 \
  --out artifacts/trace_map.json
```

`analyze-trace` ranks the top-N hotspots from `profile.json` (or an `nsys` trace), searches `--src-dir` for matching `.cu`, `.cubin`, or `.ptx` definitions, and emits ready-to-run `analyze` and `dossier` commands.

- **Vendor kernels (`cuBLAS`, `cuDNN`, `cutlass` binary blobs):** If a top hotspot is a closed-source library kernel you cannot edit, skip source-level edits on that kernel and inspect surrounding engine ops (quantization, dequantization, RMSNorm, RoPE, KV-cache copy, sampling) or fusion / CUDA Graph boundaries.

### Step 3: Offline Compiler Forensics (`analyze`)

```bash
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray analyze \
  src/kernels/rmsnorm.cu \
  --arch sm_120a \
  --block-threads 256 \
  --kernel rmsnorm_f16 \
  --out artifacts/analyze.json
```

Inspect register count, spill bytes, static/dynamic SMEM (with the 1,024 B CUDA runtime reservation), CC 12.x hardware barriers, and next-cliff headroom before editing code.

### Step 4: Pre-Gated Dossier (`dossier`) & World Model (`world-model`)

```bash
./scripts/cuda-xray dossier \
  --kernel rmsnorm_f16 \
  --chip rtx_5090 \
  --source src/kernels/rmsnorm.cu \
  --analysis-json artifacts/analyze.json \
  --profile-json artifacts/profile.json \
  --world-model artifacts/world_model.json \
  --hypothesis "vectorize fp16 loads to float4 and fuse residual add" \
  --hypothesis-class structural \
  --json-out artifacts/dossier.json \
  --out artifacts/dossier.md
```

- Exit `0`: Authorized. Read `artifacts/dossier.md` (`< 15 KB`) and apply **one bounded change**.
- Exit `3` (`BLOCK_SOL_SATURATED`): Target is `>= 88%` SOL. Do not tweak threads/unrolling; pivot `--hypothesis-class` to `byte_volume`, `fusion`, or `algorithmic` (see `PLAYBOOK.md`).
- Exit `3` (`BLOCK_HARD_STOP_ATTEMPTS`): Two `structural` attempts already failed on this target. Stop structural tweaks and either pivot class or move to the next hotspot.
- Exit `3` (`BLOCK_AMBIGUOUS_KERNEL`): Pass `--ncu-launch-id <id>` or the full C++ overload/mangled kernel name.

### Step 5: Differential Verification (`diff-test`)

Build the generic CUDA Driver API runner once (CPU-only build; use `nice`/`ionice` on shared hosts):

```bash
nice -n 10 ionice -c 2 -n 7 nvcc -std=c++17 -O3 -arch=sm_120a \
  src/cuda_xray/native/cuda_generic_runner.cu -lcuda -o ./cuda_generic_runner
```

Run mandatory differential verification using your experiment comparison `artifacts/diff_spec.json` (each variant invoking `./cuda_generic_runner --spec artifacts/runner_<variant>.json`):

```bash
./scripts/cuda-xray diff-test --spec artifacts/diff_spec.json --out artifacts/diff_receipt.json
```

### Step 6: Cold-L2 ABBA Selection (`pick`) & Engine Lookup (`read-pick`)

```bash
./scripts/cuda-xray pick \
  --spec artifacts/diff_spec.json \
  --diff-receipt artifacts/diff_receipt.json \
  --auto-telemetry \
  --rotate-schedule \
  --require-raw-telemetry \
  --rounds 3 --warmup 2 \
  --l2-flush-mib 192 \
  --cache ~/.cuda-xray/pick.json \
  --out artifacts/pick_result.json
```

Record the outcome in `world_model.json` whether kept or rejected:

```bash
./scripts/cuda-xray world-model add \
  --file artifacts/world_model.json \
  --target rmsnorm_f16 \
  --dossier-json artifacts/dossier.json \
  --id a1 \
  --kind structural \
  --hypothesis "vectorize fp16 loads to float4" \
  --status KEEP \
  --arch sm_120a \
  --delta "+14.8%" \
  --why "eliminated lg_throttle and halved global transactions"
```

Query the verified per-SM winner from your engine build or dispatcher:

```bash
./scripts/cuda-xray read-pick \
  --spec-id rmsnorm_f16.n1048576 \
  --sm sm_120a \
  --spec artifacts/diff_spec.json \
  --workload-digest "<workload_digest>" \
  --expected-sha256 "<winner_binary_sha256>" \
  --cache ~/.cuda-xray/pick.json
```

### Step 7: End-to-End Served-Engine Verification (`llmprobe`)

Never claim an isolated kernel speedup as an engine win until end-to-end throughput/latency improves under ABBA measurement:

```bash
# CLI engine mode (e.g., llama-bench baseline vs candidate build)
./scripts/cuda-xray llmprobe \
  --baseline-cmd "./build-base/bin/llama-bench -m model.gguf -p 512 -n 128 -r 3 -o json" \
  --candidate-cmd "./build-cand/bin/llama-bench -m model.gguf -p 512 -n 128 -r 3 -o json" \
  --rounds 3 \
  --out artifacts/llmprobe.json

# OpenAI-compatible HTTP server mode (e.g., vLLM, SGLang, llama-server)
./scripts/cuda-xray llmprobe \
  --baseline-url http://127.0.0.1:8000/v1/chat/completions \
  --candidate-url http://127.0.0.1:8001/v1/chat/completions \
  --model my-local-model \
  --rounds 3 \
  --out artifacts/llmprobe_http.json
```

---

## 2. Engine-Specific Recipes

### `llama.cpp` (`ggml-cuda`)

1. **Profile decode vs. prefill separately:** Decode (`-p 0 -n 128`) is overwhelmingly memory-bandwidth and launch-overhead bound (`mul_mat_vec_q`, `rms_norm`, `rope`, `flash_attn_vec`); prefill (`-p 1024 -n 1`) is compute/tile bound (`mul_mat_q`, `flash_attn_tile`).
2. **Capture profile:**
   ```bash
   ./scripts/cuda-xray profile --chip rtx_5090 --emit-wall-receipt wall.json --keep-sqlite llama.sqlite \
     --launch-skip 50 --launch-count 30 --out profile.json -- \
     ./build/bin/llama-bench -m model.gguf -p 0 -n 128 -r 1
   ```
3. **Map hotspots:** `./scripts/cuda-xray analyze-trace --profile-json profile.json --src-dir ./ggml/src/ggml-cuda --top-n 5`
4. **Analyze target `.cu`:** Pass `-I ./ggml/include -I ./ggml/src/ggml-cuda` and relevant `-D` defines to `analyze`.
5. **Verify E2E:** Run `llmprobe` comparing baseline vs. candidate `llama-bench` binaries (or `llama-server` HTTP endpoints).

### `vLLM` / `SGLang`

1. **Isolate steady-state decode or prefill** with a short offline driver script (avoid profiling model weight loading by setting `--launch-skip` past warmup steps, or trigger capture via CUDA profiler range).
2. **Inspect custom CUDA/Triton ops:** Map `csrc/` kernels via `analyze-trace --src-dir ./csrc`, or dump Triton-generated `.ptx`/`.cubin` from `~/.triton/cache/` and run `analyze path/to/kernel.cubin --arch <sm>`.
3. **Verify E2E:** Use `llmprobe` against baseline and candidate OpenAI-compatible `/v1/chat/completions` endpoints after confirming `worker-status` is idle.

### PyTorch / Triton / Custom CUDA Extensions

1. Wrap 1 warmup + N steady-state forward passes in a standalone Python script.
2. Profile with `profile --emit-wall-receipt wall.json --keep-sqlite torch.sqlite -- python3 bench_op.py`.
3. For Triton kernels, locate the compiled `.cubin` or `.ptx` in Triton's cache directory and pass it directly to `cuda-xray analyze`.
4. Compile baseline and candidate `.cubin` / `.ptx` targets and run `diff-test` + `pick --auto-telemetry` using `cuda_generic_runner.cu`.

---

## 3. Shape Capture & Replay Workflow

Use `nsys` SQLite export (recommended) or CSV/JSONL to record exact launch geometries (`grid`, `block`, `shared_mem_bytes`):

```bash
# Preferred: directly from Nsight Systems SQLite (works on CUDA 13.1+ and static cudart)
./scripts/cuda-xray capture --from-nsys-sqlite artifacts/trace.sqlite --engine llama_cpp --out artifacts/capture.json

# Alternative: from Nsight Systems CSV export
nsys stats --report cuda_gpu_trace --format csv artifacts/trace_run.nsys-rep > trace.csv
./scripts/cuda-xray capture --from-nsys trace.csv --engine llama_cpp --out artifacts/capture.json

# Replay every captured shape through a verification harness (optional --shape-id / --smem filters)
./scripts/cuda-xray replay artifacts/capture.json \
  --out artifacts/replay.json \
  --kernel rmsnorm_f16 -- \
  ./my_replay_harness --kernel {kernel} --shape-id {shape_id} --grid {grid} --block {block} --smem {shared_mem_bytes}
```

For compile-time launch logging inside your own C++/CUDA binary without `nsys`, include `src/cuda_xray/native/cuda_xray_hook.h` and ingest the resulting JSONL via `capture --from-jsonl launches.jsonl`.

---

## 4. Non-Privileged Linux & WSL2 Profiling Workflows

### 4a. Non-Privileged Native Linux (`ERR_NVGPUCTRPERM`)

When running as a non-root user on native Linux without `NVreg_RestrictProfilingToAdminUsers=0`:

1. `ncu` returns `ERR_NVGPUCTRPERM` (discarded cleanly; missing counters are listed explicitly in `missing_metrics`).
2. `nsys` timeline tracing still succeeds without root. Running:
   ```bash
   ./scripts/cuda-xray profile --chip rtx_5090 --emit-wall-receipt wall.json --keep-sqlite trace.sqlite \
     --out profile.json -- ./my_engine --bench
   ```
   produces `whole_application_e2e_established: true` with verified same-run `app_e2e_share_pct`.
3. Any kernel with `app_e2e_share_pct >= 2.0%` passes the `dossier` pre-gate honestly without needing manual overrides, using static `analyze` cliffs + E2E share to guide optimization.
4. For full SOL% and warp-stall counters, enable admin-free counters once on the host (see `references/PLAYBOOK.md`).

### 4b. WSL2 Setup & Zero-Admin Unprivileged Fallback

Under WSL2, GPUs are paravirtualized through the Windows host driver (`/usr/lib/wsl/lib`), so Linux `modprobe nvidia NVreg_RestrictProfilingToAdminUsers=0` does **not** apply. Run `./scripts/cuda-xray toolchain` first to inspect WSL2 status and check for shadowing native Linux `nvidia-driver` libraries.

**Unlocking full Nsight profiling on WSL2 (Windows host):**
1. **Nsight Compute (`ncu`) counters:** On Windows, open **NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> Allow access to the GPU performance counters to all users**, then run `wsl --shutdown` in Windows PowerShell/CMD and reopen WSL2.
2. **Nsight Systems (`nsys`) CUDA tracing:** Ensure the Windows host NVIDIA driver is **R525+ on Windows 11** (or **R545+ on Windows 10**) and that no native Linux `nvidia-driver` package shadows `/usr/lib/wsl/lib/libcuda.so.1`. `cuda-xray profile` automatically applies WSL2-safe flags (`--sample=none --cpuctxsw=none --backtrace=none --trace=cuda,nvtx,osrt`) and `NSYS_CONFIG_DIRECTIVES="CuptiUseRawGpuTimestamps=false"`, and classifies 0-kernel traces explicitly as `nsys_no_kernel_activity`.

**Zero-admin fallback inside `cuda-xray` (when BOTH `ncu` and `nsys` are blocked):**
Stay inside `cuda-xray` instead of writing ad-hoc timing scripts:
1. **Static PTX/SASS cliffs (zero GPU):**
   ```bash
   CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray analyze path/to/kernel.cu --arch sm_120a --block-threads 256 --out artifacts/analyze.json
   ```
2. **Zero-permission CUDA-event kernel timing (`--fallback-cmd` or `cuda_xray_hook.h`):**
   - Pass a CUDA-events timing command emitting `{"ok": true, "kernel": "...", "duration_us": ...}` (or use `CUDA_XRAY_PRINT_FALLBACK_TIMING` from `src/cuda_xray/native/cuda_xray_hook.h`):
     ```bash
     ./scripts/cuda-xray profile --chip rtx_5090 \
       --fallback-cmd "./my_cuda_events_bench --json" \
       --out artifacts/profile.json -- ./my_engine --bench
     ```
     This records `profile_mode: "UNPRIVILEGED_TIMING_ONLY"`, captures fallback `duration_us` + `external_wall_ms`, and passes cleanly into `dossier --force` (marked `UNPRIVILEGED_TIMING_ONLY`, `authorized: false`).
   - Or instrument launches with `CUDA_XRAY_TIME_LAUNCH(stream, "my_kernel", grid, block, smem, "\"N\":%d", N)` from `src/cuda_xray/native/cuda_xray_hook.h` (`CUDA_XRAY_CAPTURE_OUT=launches.jsonl`) and rank timed kernels via `./scripts/cuda-xray capture --from-jsonl launches.jsonl --out artifacts/capture.json`.
3. **Differential verification & cold-L2 ABBA selection (zero counter permissions required):**
   ```bash
   ./scripts/cuda-xray diff-test --spec artifacts/diff_spec.json --out artifacts/diff_receipt.json
   ./scripts/cuda-xray pick --spec artifacts/diff_spec.json --diff-receipt artifacts/diff_receipt.json \
     --auto-telemetry --rotate-schedule --rounds 3 --warmup 2 --out artifacts/pick.json
   ```
