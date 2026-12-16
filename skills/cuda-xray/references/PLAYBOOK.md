# CUDA X-Ray Architecture & Optimization Playbook

Architecture-specific occupancy cliffs, stall-to-transform levers, saturation-veto pivots, Linux Nsight counter setup, and capture/replay caveats.

---

## 1. Supported Architecture Cliffs (`cuda_occupancy.h`-Aligned)

| SM Target | Architecture Family | Max Warps / SM | Max Blocks / SM | Max Barriers / SM | SMEM / Block (Opt-In + 1 KiB Rsvd) | Key ISA & Memory Notes |
|---|---|---:|---:|---:|---|---|
| `sm_86` | Ampere (RTX 30, RTX A-series, PCIe A40/A16/A10/A2) | 48 | 16 | 16 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Small 4–6 MiB L2; `cp.async` (`LDGSTS`), FP16/BF16/INT8 `mma.sync`. No FP8/NVFP4/TMA/PDL. |
| `sm_89` | Ada Lovelace (RTX 40, RTX Ada, PCIe L40S/L40/L4) | 48 | 24 | 24 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Large 24–96 MiB L2 (pin hot activations/scales); native FP8 `mma.sync.m16n8k32` (`QMMA`). No NVFP4/TMA/PDL. |
| `sm_120` / `sm_120a` | Blackwell (RTX 50, RTX PRO Blackwell, Laptops) | 48 | 24 | 24 (**caps occ**) | 99 KiB + 1 KiB (100 KiB/SM) | FP8 k32 + 1D TMA (`cp.async.bulk.tensor`) + PDL on `sm_120`; block-scaled NVFP4 (`kind::mxf4nvf4`) requires `sm_120a`. No `wgmma`/`tcgen05`/TMEM. |
| `sm_121` / `sm_121a` | Blackwell GB10 SoC (DGX Spark 128 GB) | 48 | 24 | 24 (**caps occ**) | 99 KiB + 1 KiB (100 KiB/SM) | Same SM ISA as `sm_120*` (48 SMs, 24 MiB L2), but ~273 GB/s unified LPDDR5x. Minimize DRAM bytes aggressively. |

### Key Resource Cliff Rules

1. **Registers:** Allocated in 256-register warp granules across 4 SM sub-partitions (`65,536` 32-bit regs/SM, max 255 regs/thread). Dropping from e.g. 65 regs to 64 regs or 41 regs to 40 regs can jump active warps/SM dramatically; inspect `analyze` next-cliff deltas rather than guessing.
2. **Shared Memory:** Allocated in 128-byte granules against a 100 KiB SM pool after adding NVIDIA's **1,024 B runtime SMEM reservation per CTA** (`cuda_occupancy.h`). A block requesting 48 KiB dynamic SMEM actually consumes `49 KiB`, fitting 2 blocks/SM (98 KiB <= 100 KiB), whereas 50 KiB drops occupancy to 1 block/SM.
3. **CC 12.x Hardware Barriers (`sm_120*`, `sm_121*`):** `EIATTR_NUM_BARRIERS` directly caps active CTAs/SM at `floor(24 / barriers_used)`. Using 9 named barriers caps you at 2 blocks/SM even if registers and SMEM permit 4.
4. **Unsupported Architectures (Fail-Closed):** Datacenter `sm_80` (A100/A30), `sm_90` (H100/H200), `sm_100`/`sm_103` (B200/B300), and Turing `sm_75` (RTX 20xx/T4) are out of scope and fail closed rather than projecting invalid occupancy limits.

---

## 2. Stall-to-Transform Menu

Match the dominant Nsight Compute warp stall (from `profile.json` / `dossier.md`) to one bounded hypothesis:

| Dominant Stall / Bottleneck | Architecture-Aware Transforms |
|---|---|
| `long_scoreboard` | **DRAM/L2 latency exposed:** Double-buffer global-to-SMEM loads (`cp.async` on `sm_86`/`sm_89`; `cp.async` or 1D TMA `bulk_g2s` on `sm_120*`/`sm_121*`), hoist weight loads above `pdl_wait()` (`sm_120+`), widen to 128-bit `ld.global.nc.v4`, or raise CTAs/SM via `__launch_bounds__(T, minB)`. On `sm_89` leverage large L2 persistence; on `sm_121` (GB10) cut DRAM traffic first. |
| `short_scoreboard` | **SMEM / MUFU latency:** Pad SMEM row stride (+1 word) or XOR-swizzle to eliminate 32-bank conflicts; replace SMEM warp reductions with `__shfl_xor_sync` butterfly shuffles; hoist `rsqrtf`/`expf` out of inner loops. |
| `barrier` | **`__syncthreads` imbalance:** Double-buffer tiles to cut sync frequency per tile, balance work across warps, or warp-specialize producer/consumer (`mbarrier` / named `bar.sync`, watching the CC 12.x 24-barrier cap). |
| `mio_throttle` | **MIO queue saturated (SMEM/shuffle/special ops):** Widen to `ld.shared.v4` (`LDS.128`), reduce once per tile instead of per element, and move small read-only LUTs to registers or `__constant__`. |
| `lg_throttle` | **LSU queue full of narrow global ops:** Coalesce to 128-bit `ld.global.nc.v4` or `cp.async.cg` / TMA bulk copies, batch per-thread loads, and eliminate per-element atomics. |
| `wait` | **Fixed-latency dependency chains:** Keep 2–4 independent accumulators (ILP), interleave MMA issue with memory loads, and unroll the inner K loop. |
| `not_selected` | **Issue-bound (healthy occupancy):** Cut total dynamic instructions (`dp4a`/`mma.sync` vs. scalar, strength-reduce index math). Raising occupancy alone will NOT help. |
| `math_pipe_throttle` | **FMA / tensor pipe saturated:** Move to wider `mma.sync` (FP16/BF16/INT8 on `sm_86`; native FP8 `m16n8k32` on `sm_89`+; NVFP4 `kind::mxf4nvf4` on `sm_120a`/`sm_121a`) or eliminate redundant dequant/scalar ops. |
| `sm_underfill` | **Grid < 1 wave of SMs:** Exact split-K or row-split to launch `>= 1` full wave of SMs (or persistent CTAs), gated dynamically by device `sm_count` (e.g., 48 SMs on GB10, 170 on RTX 5090). |
| `graph_launch_overhead` | **Host/graph launch gap:** Fuse adjacent micro-kernels, capture steady-state decode loops into CUDA Graphs, chain dependent launches with PDL (`sm_120+`), and remove in-loop `cudaStreamSynchronize`. |

---

## 3. Saturation-Veto Pivots (`>= 88%` SOL) & Attempt Cap

When `max(sol_bw_pct, sol_memory_pct, sol_compute_pct) >= 88%`, `dossier` blocks `structural` tweaks (`BLOCK_SOL_SATURATED`). The kernel is already near hardware roofline for the bytes/FLOPs it executes; micro-tuning block sizes or unrolling will burn turns for `< 2%` noise.

Pivot `--hypothesis-class` (and `world-model add --kind`) to one of:

1. **`byte_volume`:** Cut bytes moved over DRAM/LPDDR5x (for example, tighter weight quantization Q4/FP8/NVFP4, on-the-fly dequantization in registers instead of staging FP16 buffers, packing scales/zeros adjacent to weight blocks, or avoiding dead-store writes).
2. **`fusion`:** Fuse producer/consumer kernels so intermediate tensors stay in registers or SMEM instead of round-tripping through DRAM (for example, `RMSNorm + QKV/residual`, `RoPE + KV-cache write`, `SwiGLU (SiLU * gate)`, or `dequant + GEMV` during S=1 decode).
3. **`algorithmic`:** Change the algorithm or schedule (for example, FlashAttention online softmax tiling, split-K reduction for skinny GEMMs, persistent kernels, or CUDA Graph capture to remove host launch gaps).

**Hard 2-attempt cap:** After 2 failed `structural` attempts on a kernel (`world_model.json`), `dossier` blocks further `structural` edits (`BLOCK_HARD_STOP_ATTEMPTS`). Pivot to `byte_volume`/`fusion`/`algorithmic` or move to the next hotspot in `analyze-trace`.

---

## 4. Non-Privileged Linux Nsight Setup (`ERR_NVGPUCTRPERM`)

NVIDIA Linux drivers restrict GPU performance counters (`ncu`) to root / `CAP_SYS_ADMIN` by default, causing `ERR_NVGPUCTRPERM`.

### Option A: Enable Admin-Free Profiling Counters (Recommended on Dev Machines)

```bash
# Persist across reboots
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf

# Regenerate initramfs (Ubuntu/Debian) or dracut (Fedora/RHEL), then reboot:
sudo update-initramfs -u   # or: sudo dracut --force
```

Verify after reboot:

```bash
cat /proc/driver/nvidia/params | grep RmProfilingAdminOnly
# Expected: RmProfilingAdminOnly: 0
```

In Docker/containers, the host kernel parameter above controls access (or run the container with `--cap-add=SYS_ADMIN` when host policy permits).

### Option B: WSL2 Hosts (Windows NVIDIA Control Panel)

Under WSL2, GPU counters are controlled on the **Windows host**, NOT via Linux `modprobe` (`NVreg_RestrictProfilingToAdminUsers=0` and `/proc/driver/nvidia/params` do not apply inside WSL2):

1. On Windows, open **NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> Allow access to the GPU performance counters to all users**.
2. In Windows PowerShell or Command Prompt, run `wsl --shutdown`, then reopen your WSL2 shell.
3. For `nsys` CUDA kernel tracing under WSL2, confirm the Windows host NVIDIA driver is **R525+ on Windows 11** (or **R545+ on Windows 10**) and that no native Linux `nvidia-driver` package shadows `/usr/lib/wsl/lib/libcuda.so.1` (check with `cuda-xray toolchain`). `cuda-xray profile` automatically uses WSL2-safe flags (`--sample=none --cpuctxsw=none --backtrace=none --trace=cuda,nvtx,osrt`) with `NSYS_CONFIG_DIRECTIVES="CuptiUseRawGpuTimestamps=false"`.

### Option C: Zero-Root / Locked-Down Fallback (Native Linux & WSL2)

If you cannot modify host driver/counter settings:
1. On native Linux where `nsys` works: run `cuda-xray profile --emit-wall-receipt wall.json --keep-sqlite trace.sqlite -- <cmd>` to establish verified same-run `app_e2e_share_pct` (`>= 2%` passes `dossier` cleanly).
2. If **both** `ncu` (`ERR_NVGPUCTRPERM`) and `nsys` (`nsys_no_kernel_activity`) are blocked (e.g. locked-down WSL2/containers): stay inside `cuda-xray` using `analyze` (zero-GPU static PTX/SASS cliffs), `profile --fallback-cmd <cuda_events_cmd>` or `src/cuda_xray/native/cuda_xray_hook.h` (`CUDA_XRAY_TIME_LAUNCH` -> `capture --from-jsonl`), `diff-test`, and `pick` (ABBA drift-gated benchmarking). `profile` and `dossier` record `UNPRIVILEGED_TIMING_ONLY` with explicit `missing_metrics`; never treat unmeasured SOL counters as `0%`.

---

## 5. Capture & Replay Caveats

- **Shape-only capture (current scope):** `cuda-xray capture` records launch geometries (`grid`, `block`, `shared_mem_bytes`, stream/kernel identity). It does **not** snapshot live GPU weight buffers, KV-cache allocations, or produce a byte-for-byte buffer oracle yet. Use `diff-test` with deterministic inputs and dual canaries for bitwise correctness verification.
- **`LD_PRELOAD` limitations:**
  - Default `nvcc` links `libcudart_static.a`, which cannot be interposed by `LD_PRELOAD`.
  - On CUDA 13.1+, even `--cudart=shared` emits symbol-versioned `__cudaLaunchKernel@libcudart.so.13` taking opaque `cudaKernel_t`, which `LD_PRELOAD` cannot safely decode.
  - **Recommended:** Use `capture --from-nsys-sqlite trace.sqlite` (or `--from-nsys trace.csv`), or embed the compile-time header `src/cuda_xray/native/cuda_xray_hook.h` in your own engine build.
- **Unambiguous replay verification:** Always pass `--shape-id {shape_id}` and `--smem {shared_mem_bytes}` to your replay harness so `replay` can verify exact geometry correspondence without `--allow-unverified`.

---

## 6. Unified-Memory NCU Counters, 256-Bit Loads & Small-L2 Cache Policy (v0.3.1)

- **Unified-memory NCU calibration (`memory_counter_source: "lts_sysmem"`):** On coherent unified-memory SoCs (`sm_121`/`sm_121a`, GB10/GB20B), discrete `dram__*` counters return `0` or `n/a`. `cuda-xray profile --chip gb10` (or `--arch sm_121`) automatically queries `lts__d_sectors_fill_sysmem.sum` (`* 32` B for off-L2 reads -> `hbm_or_dram_bytes_read`), `lts__t_sectors_op_write.sum` (`* 32` B), `lts__t_sectors_evict_{first,last,normal}.sum`, and TMA bulk read sectors while keeping exact `dram__*` counters (`memory_counter_source: "dram"`) on all discrete GPUs.
- **Hidden stack-frame LMEM spills (`HIDDEN_STACK_FRAME_LMEM_RISK`):** `ptxas -v` can report `0 bytes spill loads, 0 bytes spill stores` alongside a non-zero stack frame (e.g., `16 bytes stack frame`) when a local array is indexed dynamically (`arr[idx]`). `cuda-xray analyze` escalates `stack_bytes > 0` with zero register spills as a high-severity hidden LMEM traffic risk; replace runtime local-array indexing with compile-time unrolled selection or registers.
- **Vector load width (`256b` bucket & `NARROW_VECTOR_LOAD_WARNING`):** `analyze` tracks `256b` (`LDG.256` / `STG.256` / `ld.global...v8.u32`) and PTX/SASS cache-policy hints (`L2::evict_first`, `L2::evict_last`, `L1::no_allocate`, `createpolicy.fractional.L2::evict_first`). On Blackwell cold-L2 streaming loads, benchmark 256-bit `ld.global.L1::no_allocate.L2::evict_first.v8.u32` against `cp.async`, which can plateau at a lower streaming bandwidth ceiling; force explicit `uint4`/`float4` (`LDG.128`) or `v8.u32` when vectorized loops lower to scalar `32b`/`64b` loads.
- **Small-L2 / unified cache discipline (`l2_cache_mib <= 32`):** Apply weight-only `L2::evict_first` only to cold streaming tiles exceeding `~67%` of L2 (e.g., `>= 16 MiB` on `24 MiB` L2); **never** apply `evict_first` to activations or warm intermediates. When using `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`, call `cuCtxResetPersistingL2Cache()` before large prefill GEMMs so stale `evict_last` lines do not starve GEMM working sets.
- **Pre-exec verification & workstation hygiene:** Run `worker-status --strict-inventory` on headless nodes (or `--strict-inventory --allow-gui-procs --max-gui-proc-mib 2048` on interactive workstations) before timing, and verify `diff-test` passes pre-exec host-ISA/CUDA-arch binding and reports exact `cases_total == cases_passed` before running `pick`.
