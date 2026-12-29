# CUDA X-Ray Runner, Receipt & Telemetry Contracts

Exact JSON schemas and CLI contracts for `cuda_generic_runner.cu`, `diff-test`, `pick`, hardware telemetry, `cuda-xray-app-wall-receipt/1`, `replay`, and exit codes.

---

## 1. Bundled Generic CUDA Driver API Runner (`cuda_generic_runner.cu`)

Location: `src/cuda_xray/native/cuda_generic_runner.cu`

The generic runner loads arbitrary compiled `.cubin` or `.ptx` modules via the CUDA Driver API (`cuModuleLoad`, `cuModuleGetFunction`, `cuLaunchKernel`), manages declared typed buffers, dual-side output canaries, interior poison, read-only input readback, cold-L2 flushes, and warm CUDA-event timing without writing bespoke C++ harnesses per kernel.

### Build (CPU-only, no GPU required to compile)

```bash
nice -n 10 ionice -c 2 -n 7 nvcc -std=c++17 -O3 -arch=sm_120a \
  src/cuda_xray/native/cuda_generic_runner.cu -lcuda -o ./cuda_generic_runner
```

### Modes & CLI Flags

```bash
# Enumerate all visible CUDA GPUs (device name, index, UUID, sm_arch, L2 size)
./cuda_generic_runner --device-info

# CPU-only dry-run spec & dynamic shape/file validation (zero CUDA/cuInit calls)
CUDA_VISIBLE_DEVICES="" ./cuda_generic_runner --validate-spec --spec runner_spec.json \
  --mode diff --n 1027 --input-a a.bin --input-b b.bin --output-file out.bin

# Differential correctness check (dual canaries + interior poison + input readback)
./cuda_generic_runner --spec runner_spec.json --mode diff --variant base \
  --n 1048576 --input-a a.bin --input-b b.bin --output-file out.bin --canary-bytes 256

# Warm CUDA-event benchmark with cold-L2 scrub (> max(128 MiB, device L2))
./cuda_generic_runner --spec runner_spec.json --mode bench --variant base \
  --n 1048576 --warmup 2 --iters 40 --l2-flush-mib 192 --slot r1_s0_base --run-nonce <nonce>
```

Supported CLI overrides on `cuda_generic_runner`:
- `--spec <runner_spec.json>` (required for `diff`, `bench`, and `--validate-spec`)
- `--validate-spec` (CPU-only dry-run: resolves `--n`, `--grid`, `--block`, `--smem`, `--set-arg`, and input file sizes without calling `cuInit`)
- `--n <int>` (scales buffers/scalars with `"scale_with_n": true` or default 1D `"elements"` / `n` scalar, and auto-computes `grid.x = ceil(n / block.x)` when `"grid_mode": "auto_1d"` or `"grid": "auto"`)
- `--grid gx,gy,gz`, `--block bx,by,bz`, `--smem <bytes>`, `--set-arg name=value`
- `--input name=path`, `--input-a <path>`, `--input-b <path>`, `--output-file <path>` (aliases `--output`, `--out`)
- `--device <idx>`, `--variant <label>`, `--canary-bytes <bytes>`, `--warmup <n>`, `--iters <n>`, `--l2-flush-mib <mib>`, `--l2-flush-bytes <bytes>`, `--slot <id>`, `--run-nonce <nonce>`

### Per-Variant `runner_spec.json` Schema (Passed to `cuda_generic_runner --spec`)

Each variant gets its own per-kernel `runner_spec.json` (e.g., `runner_base.json`, `runner_vec4.json`) describing the `.cubin`/`.ptx` module, kernel symbol, launch policy, and typed arguments:

```json
{
  "module_path": "./kernels/base.cubin",
  "kernel": "kernel_base",
  "variant": "base",
  "grid_mode": "auto_1d",
  "block": [256, 1, 1],
  "shared_mem_bytes": 0,
  "warmup_iters": 2,
  "iters": 40,
  "args": [
    {"name": "a", "kind": "buffer", "role": "input", "dtype": "f32", "elements": 1048576, "scale_with_n": true},
    {"name": "b", "kind": "buffer", "role": "input", "dtype": "f32", "elements": 1048576, "scale_with_n": true},
    {"name": "out", "kind": "buffer", "role": "output", "dtype": "f32", "elements": 1048576, "scale_with_n": true},
    {"name": "n", "kind": "scalar", "dtype": "i32", "value": 1048576, "scale_with_n": true}
  ]
}
```

---

## 2. `diff_spec.json` Schema (`cuda-xray diff-test` & `cuda-xray pick`)

The experiment comparison spec (`diff_spec.json`) is passed to `cuda-xray diff-test --spec diff_spec.json` and `cuda-xray pick --spec diff_spec.json`. Each variant references its own per-variant `runner_spec.json` (`runner_base.json`, `runner_vec4.json`) and its on-disk `binary` (hashed into `canonical_manifest`):

```json
{
  "id": "rmsnorm_f16.n1048576",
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
      "binary": "./kernels/base.cubin",
      "function_name": "kernel_base",
      "diff_cmd": [
        "./cuda_generic_runner", "--spec", "runner_base.json", "--mode", "diff",
        "--device", "0", "--variant", "base",
        "--n", "{N}", "--input-a", "{input_a}", "--input-b", "{input_b}",
        "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}"
      ],
      "bench_cmd": [
        "./cuda_generic_runner", "--spec", "runner_base.json", "--mode", "bench",
        "--device", "0", "--variant", "base",
        "--n", "{N}", "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}",
        "--slot", "{slot}", "--run-nonce", "{run_nonce}"
      ]
    },
    {
      "label": "vec4",
      "binary": "./kernels/vec4.cubin",
      "function_name": "kernel_vec4",
      "diff_cmd": [
        "./cuda_generic_runner", "--spec", "runner_vec4.json", "--mode", "diff",
        "--device", "0", "--variant", "vec4",
        "--n", "{N}", "--input-a", "{input_a}", "--input-b", "{input_b}",
        "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}"
      ],
      "bench_cmd": [
        "./cuda_generic_runner", "--spec", "runner_vec4.json", "--mode", "bench",
        "--device", "0", "--variant", "vec4",
        "--n", "{N}", "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}",
        "--slot", "{slot}", "--run-nonce", "{run_nonce}"
      ]
    }
  ]
}
```

### Supported Placeholders in `diff_cmd` / `bench_cmd`

- Shape dimensions from `base_shape`: `{N}`, `{M}`, `{K}`, etc.
- Input binary file paths: `{input_<name>}` (e.g., `{input_a}`, `{input_b}`).
- Output guarded binary path: `{output_file}`.
- Canary size in bytes: `{canary_bytes}` (leading `0xDEADBEEF`, trailing `0xCAFEBABE`).
- Benchmark slot parameters: `{warmup}`, `{l2_flush_mib}`, `{slot}`, `{run_nonce}`.

### Parity & Tail Coverage Rules

- `diff-test` always evaluates: (1) exact `base_shape`, (2) warp-aligned (`% 32 == 0`), and (3) every missing mod-4 residue `{1, 2, 3}` per spatial dimension.
- `eligible_for_pick` requires `parity_mode: "bit_exact"` (or zero error within policy), zero NaN/Inf, intact leading/trailing canaries, zero remaining interior poison (with dual-poison disambiguation for `u8`), and `inputs_immutable: true` verified via device-to-host readback of every input file.

---

## 3. `diff-test` Subprocess Runner JSON Contract

A `diff_cmd` must write the post-execution guarded output to `{output_file}`, write read-back device input bytes back to each `{input_<name>}`, and print one JSON object on stdout:

```json
{
  "ok": true,
  "mode": "diff",
  "variant": "base",
  "device": "NVIDIA GeForce RTX 5090",
  "device_index": 0,
  "device_uuid": "GPU-12345678-1234-1234-1234-123456789abc",
  "sm_arch": "sm_120a",
  "dtype": "f32",
  "output_elements": 1048576,
  "output_bytes": 4194304,
  "canary_bytes": 256,
  "leading_canary_ok": true,
  "trailing_canary_ok": true,
  "interior_poison_remaining": 0,
  "inputs_immutable": true,
  "binary_sha256": "<64-hex-sha256-optional>"
}
```

Silent runners (exit `0` with no JSON) are refused. Device identity `(device, device_index, device_uuid)` must match across all variants and cases.

---

## 4. `pick` Subprocess Runner JSON & Telemetry Contract

### Runner Stdout JSON (`mode: "bench"`)

```json
{
  "ok": true,
  "mode": "bench",
  "variant": "vec4",
  "sm_arch": "sm_120a",
  "device": "NVIDIA GeForce RTX 5090",
  "device_index": 0,
  "device_uuid": "GPU-12345678-1234-1234-1234-123456789abc",
  "dtype": "f32",
  "output_elements": 1048576,
  "warmup": 2,
  "iters": 40,
  "median_us": 142.35,
  "measurement_start_s": 1765740000.120000,
  "measurement_end_s": 1765740000.285000,
  "l2_cache_bytes": 100663296,
  "l2_flushed_bytes": 201326592,
  "slot": "r1_s2_vec4",
  "run_nonce": "a9f3e1...",
  "binary_sha256": "<64-hex-sha256>",
  "raw_samples_us": [142.1, 142.4, "..."]
}
```

- `iters` must equal `len(raw_samples_us)`. `pick` recomputes medians, drift, and log-space paired Student-t + Holm-Bonferroni 95% CIs **solely from `raw_samples_us`**.
- `l2_flushed_bytes` must strictly exceed `max(128 MiB, l2_cache_bytes)`.
- `--require-raw-telemetry` additionally enforces non-empty `telemetry_samples` and matching `binary_sha256` on every warmup and timed slot.

### Built-In `--auto-telemetry` vs. Custom Telemetry Wrapper

Pass `--auto-telemetry` to `cuda-xray pick` so `pick` automatically attaches in-window hardware telemetry via NVML (`libnvidia-ml.so.1`) or persistent `nvidia-smi` polling with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and strict UUID matching.

If supplying telemetry from your own wrapper instead of `--auto-telemetry`:
1. **Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID`** in the runner environment on multi-GPU machines (CUDA defaults to `FASTEST_FIRST`, whereas `nvidia-smi` uses PCI bus order).
2. Match readings strictly by `telemetry_device_uuid == device_uuid`.
3. Ensure at least one complete acquisition `[t_req_s, t_ack_s]` lies wholly inside `[measurement_start_s, measurement_end_s]` (use NVML or a persistent `nvidia-smi --loop-ms=5` stream, since spawning fresh `nvidia-smi` subprocesses is too slow for sub-10 ms kernels).
4. Attach these fields to the runner JSON:
   ```json
   {
     "telemetry_device_uuid": "GPU-12345678-1234-1234-1234-123456789abc",
     "telemetry_sample_intervals_s": [[1765740000.130, 1765740000.132]],
     "telemetry_timestamps_s": [1765740000.132],
     "telemetry_samples": [
       {
         "t_req_s": 1765740000.130,
         "t_ack_s": 1765740000.132,
         "uuid": "GPU-12345678-1234-1234-1234-123456789abc",
         "clock_sm_mhz": 2610.0,
         "power_w": 312.4,
         "temp_c": 64.0
       }
     ],
     "clock_sm_mhz": 2610.0,
     "power_w": 312.4,
     "temp_c": 64.0
   }
   ```

Default drift gates: `--max-clock-drift-pct 2.0`, `--max-power-drift-pct 10.0`, `--max-temp-drift-c 5.0`, `--max-temp-c 85.0`, `--max-timing-drift-pct 2.0`.

---

## 5. `cuda-xray-app-wall-receipt/1` Schema (`profile` & `dossier`)

Generated automatically by `cuda-xray profile --emit-wall-receipt wall_receipt.json -- <cmd>`, and consumed by `profile --nsys-sqlite trace.sqlite --app-wall-receipt wall_receipt.json` (required by `dossier --require-same-run-e2e`).

```json
{
  "schema": "cuda-xray-app-wall-receipt/1",
  "ok": true,
  "run_id": "run-20261214-01",
  "child_returncode": 0,
  "child_argv": ["./my_engine", "--prompt-len", "512", "--gen-len", "128"],
  "child_workload": "decode_p512_g128",
  "child_iters": 1,
  "child_device_uuid": "GPU-12345678-1234-1234-1234-123456789abc",
  "child_pid": 48120,
  "child_binary_sha256": "<64-hex-sha256-of-child-executable>",
  "external_launch_epoch_s": 1765740000.000,
  "external_exit_epoch_s": 1765740001.420,
  "external_wall_ms": 1420.0,
  "child_internal_wall_ms": 1398.5,
  "receipt_sha256": "<sha256-of-compact-sorted-json-excluding-receipt_sha256>"
}
```

- `receipt_sha256` is `sha256(json.dumps(body_without_receipt_sha256, sort_keys=True, separators=(",", ":")).encode("utf-8"))`.
- `external_exit_epoch_s - external_launch_epoch_s` must agree with monotonic `external_wall_ms` within tolerance, and `child_internal_wall_ms` (if present) cannot exceed `external_wall_ms + 5.0 ms`.

---

## 6. `replay` Harness Verification Contract

When running `cuda-xray replay capture.json -- ./my_replay_harness ...`, emit JSON on stdout containing `ok: true` plus matching `shape_id` (or full `grid`, `block`, `shared_mem_bytes`, `shapes`, `tensors`):

```json
{
  "ok": true,
  "kernel": "rmsnorm_f16",
  "shape_id": 0,
  "grid": [1024, 1, 1],
  "block": [256, 1, 1],
  "shared_mem_bytes": 0
}
```

---

## 7. CLI Exit Codes

| Exit Code | Meaning | Typical Causes |
|---:|---|---|
| `0` | Success / Pass / Authorized | Command succeeded, `diff-test` passed, `pick` finished cleanly, or `dossier` authorized optimization (`authorized: true`). |
| `1` | Runtime / Argument / Lookup Error | Invalid CLI usage, missing input file, `profile` runtime failure, `replay` failure, or `read-pick` cache miss. |
| `2` | Verification / Telemetry / Gate Failure | `diff-test` mismatch/canary trip, `pick` drift/missing telemetry/stale receipt/under-flushed L2, `toolchain` mismatch, or `analyze` failure. |
| `3` | Blocked by Admissibility Pre-Gate (`dossier`) | `BLOCK_MISSING_EVIDENCE`, `BLOCK_SOL_SATURATED` (`>= 88%` SOL), `BLOCK_HARD_STOP_ATTEMPTS` (`>= 2` failed structural tries), `BLOCK_AMBIGUOUS_KERNEL`, or `--diagnostic-manual-override`. Even `--force` exits `3`. |

### Summary-only race and tournament runners

When paired output buffers are unavailable, include a finite, nonnegative
`max_abs` and an integer `nonfinite_count` for every candidate and shape.
A positive count or an explicit `parity_ok: false` fails the gate.

- `bit_exact` requires an explicit true `bitwise_match`, `all_bitwise_equal`
  or `bit_exact`. A conflicting flag, nonzero error or KL, or contradictory
  cosine similarity fails this check.
- `kl_tol` requires measured `kl_delta` or `kl_divergence` in the range
  from zero to `max_kl`. This summary path retains the conservative
  `max_abs <= atol` check. Supply paired buffers to evaluate per-element
  relative tolerances.

In either mode, aliases must agree. An explicit bitwise match conflicts
with nonzero `max_rel`, `mismatched_elements` or other measured errors.
KL mode can accept a reported bitwise mismatch within its tolerances.

Incomplete reports cannot win. Optional measurements that are not available
for every shape are reported as null in the aggregate.
