# CUDA X-Ray Cross-Architecture & Host ISA Portability Reference (v0.3.1)

Offline binary/PTX compatibility matrix, host ELF ISA inspection, hardware roofline/L2/wave-quantization shift modeling, GB10 unified-memory pressure checks, and v3 receipt binding for `sm_120`/`sm_120a`/`sm_120f` <-> `sm_121`/`sm_121a`.

---

## 1. Compatibility Matrix (`sm_120*` <-> `sm_121*`)

Verified offline against CUDA 13.1 `nvcc`/`ptxas`/`cuobjdump`:

| Source Artifact | Target `sm_120` | Target `sm_120a` | Target `sm_120f` | Target `sm_121` | Target `sm_121a` | Notes |
|---|---|---|---|---|---|---|
| `sm_120` PTX | OK | OK | OK | OK | OK | Forward-compatible PTX; rebuild native cubin for certified timing |
| `sm_120` cubin | OK | OK | -- | `WARN` (`CUBIN_MINOR_MISMATCH_RECOMPILE`) | `WARN` (`CUBIN_MINOR_MISMATCH_RECOMPILE`) | Recompile native `sm_121`/`sm_121a` cubin before timing |
| `sm_120a` PTX/cubin | **ERROR** (`ARCH_ACCEL_INCOMPATIBLE`) | OK | **ERROR** | **ERROR** | **ERROR** | Accelerated suffix `a` is strictly target-locked |
| `sm_120f` PTX | OK (`WARN`) | OK (`WARN`) | OK (`WARN`) | OK (`WARN`) | OK (`WARN`) | `FAMILY_PTX_DETECTED`: requires CUDA 13.1+ driver/toolkit & verified build provenance |
| `sm_121` PTX/cubin | **ERROR** (`ARCH_DOWNGRADE_INCOMPATIBLE`) | **ERROR** | **ERROR** | OK | OK | Minor downgrade `12.1 -> 12.0` is never valid |
| `sm_121a` PTX/cubin | **ERROR** (`ARCH_ACCEL_INCOMPATIBLE`) | **ERROR** | **ERROR** | **ERROR** | OK | Strictly locked to `sm_121a` |

**Important:** `arch-check` is strictly offline (`runtime_verified: false`). Even when `portable: true`, `requires_target_reverification: true` whenever source and target differ or an artifact/analysis is evaluated -- always run `diff-test` and `pick` on the target hardware before trusting timings or winners.

---

## 2. Host ELF ISA & Source Indicators

Cross-host moves between `x86_64` workstations (e.g., RTX 5090 / RTX PRO 6000) and `aarch64` systems (e.g., DGX Spark GB10) fail closed when host binaries or plugins target the wrong CPU ISA:

- **Host ISA normalization (`normalize_host_isa`):** `x86_64`/`amd64` -> `"x86_64"`, `aarch64`/`arm64` -> `"aarch64"`.
- **ELF inspection:** Reads 64-bit little-endian ELF `e_machine` (`62` -> `x86_64`, `183` -> `aarch64`, `190` -> `cuda_cubin`). Host mismatch emits `HOST_ISA_MISMATCH` (exit `2`) even if embedded device PTX/cubin images are compatible.
- **Fatbin / object per-entry coverage:** Uses `cuobjdump` (`-lelf -lptx`, `--dump-elf`, `-ptx`) to verify every kernel symbol (or `--entry <symbol>`) individually. Never guesses accelerated suffixes from ELF flags alone.
- **`.cu` source scan:** Flags `sm_120a`, `sm_121a`, `tcgen05`, `nvfp4`/`mxf4nvf4`, x86 intrinsics (`immintrin.h`, `__rdtsc`), and `-march=native` (`SOURCE_REBUILD_REQUIRED` / `HOST_ISA_MISMATCH` / `ARCH_INCOMPATIBLE`).

---

## 3. Hardware Shifts: Discrete Blackwell (`rtx_5090`) vs. Unified GB10 (`gb10`)

`arch-check` models architectural shifts using curated SKU specs without touching a GPU:

- **Roofline ridge-point shift (`ROOFLINE_REGIME_FLIP`):** Moving from `rtx_5090` (170 SMs, 1,792 GB/s discrete GDDR7) to `gb10` (48 SMs, 273 GB/s unified LPDDR5X) shifts the ridge point by ~`1.85x` -- compute-bound kernels on `rtx_5090` frequently flip to memory-bandwidth-bound on `gb10`.
- **L2 working-set cliff (`L2_WORKING_SET_CLIFF`):** `gb10` L2 capacity is `0.25x` of `rtx_5090` (`l2_capacity_ratio <= 0.5`). Kernels relying on L2 persistence can fall back to LPDDR5X traffic.
- **Wave quantization (`wave_quantization`):** Models `source_waves`/`source_eff_pct` vs. `target_waves`/`target_eff_pct` from `--grid-ctas` and `--resident-ctas-per-sm` (e.g., 192 CTAs is `56.5%` wave-efficient on 170-SM `rtx_5090` but `100%` on 48-SM `gb10`; 170 CTAs flips the reverse).
- **Dynamic SMEM feasibility (`INFEASIBLE_LAUNCH_CONFIG`):** Rejects `--dynamic-smem-bytes` exceeding target SMEM per-block limits (`101,376` B on CC 12.x) or non-positive residency/grid values.
- **GB10 unified-memory contention (`UNIFIED_MEMORY_CONTENTION` / `UNIFIED_MEMORY_PRESSURE`):** CPU, GPU, and NIC share the 273 GB/s LPDDR5X fabric on GB10. Passing `--mem-pressure-json` rejects any nonzero swap/reclaim/OOM counters or insufficient cgroup/available headroom for L2 flush + workspace.

---

## 4. CLI Usage (`arch-check`, schema `cuda-xray-arch-check/1`)

```bash
# 1. Check compiled binary/PTX/cubin/object portability for a specific entry symbol
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray arch-check \
  --input build/kernel.ptx \
  --entry my_gemm_kernel \
  --source-chip rtx_5090 --source-host-isa x86_64 \
  --target-chip gb10 --target-arch sm_121a --target-host-isa aarch64 \
  --grid-ctas 192 --resident-ctas-per-sm 1 --dynamic-smem-bytes 49152 \
  --out artifacts/arch_check.json

# 2. Validate a diff-test/pick/dossier receipt against a target host/GPU
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray arch-check \
  --receipt artifacts/diff_receipt.json \
  --target-chip gb10 --target-arch sm_121a --target-host-isa aarch64 \
  --target-device-uuid GPU-11111111-2222-3333-4444-555555555555

# 3. Check GB10 unified-memory pressure snapshot before timing
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray arch-check \
  --target-chip gb10 \
  --mem-pressure-json artifacts/mem_pressure.json

# 4. Run dual-ptxas 13.0/13.1 spill-clue & register-cliff diff on sm_121a
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray arch-check \
  --input build/kernel.ptx --target-arch sm_121a \
  --ptxas-diff --ptxas-13-0 /usr/local/cuda-13.0/bin/ptxas --ptxas-13-1 /usr/local/cuda-13.1/bin/ptxas
```

---

## 5. Receipt & Cache Target Binding (`diff-test`, `pick`, `read-pick`)

`cuda-xray-diff-receipt/3` and `pick.json` entries record `observed_host_isa` / `host_isa` and optional `observed_chip` / `chip` alongside `sm_arch`, `device_uuid`, `manifest_sha256`, and `workload_digest`:

```bash
# Bind diff-test and pick to explicit host ISA and curated chip SKU
./scripts/cuda-xray diff-test --spec diff_spec.json --expected-host-isa aarch64 --expected-chip gb10 --out diff_receipt.json

./scripts/cuda-xray pick --spec diff_spec.json --diff-receipt diff_receipt.json \
  --expected-host-isa aarch64 --expected-chip gb10 --expected-arch sm_121a \
  --auto-telemetry --rotate-schedule --out pick_result.json

# Fail-closed engine cache lookup (returns exit 1 / found: false on host ISA, chip, arch, or UUID mismatch)
./scripts/cuda-xray read-pick --spec-id my_kernel.n1048576 --sm sm_121a \
  --spec diff_spec.json --workload-digest "<digest>" --expected-sha256 "<sha256>" \
  --expected-host-isa aarch64 --expected-chip gb10
```

- Legacy v0.2 receipts and cache entries without `host_isa`/`chip` remain valid when `--expected-host-isa` / `--expected-chip` are omitted (100% backward compatible), and fail closed when explicitly requested.
- `pick` refuses cross-arch/cross-host receipts **before warmup** and leaves `pick.json` byte-for-byte unchanged.

---

## 6. Host / UMA Guardrails & Workstation GUI Admission (v0.3.1)

Pass `--host-diagnostics` to `arch-check` or `worker-status` for read-only, container-safe host & unified-memory diagnostics (missing sysfs/procfs paths stay `null` in `unavailable_fields`):

- **Heterogeneous CPU & L3 cluster topology (`HETEROGENEOUS_CPU_L3_TOPOLOGY`):** Inspects `/sys/devices/system/cpu/cpu*/cpu_capacity` and `cache/index3/{shared_cpu_list,size}` to identify asymmetric P/E cores and shared L3 clusters so latency-sensitive workers, IPC, and RDMA proxies stay within the larger shared L3 cluster without starving on smaller clusters.
- **64 KiB page kernels, UVM leaf packing & Order-13 fragmentation (`O13_FRAGMENTATION_WARNING`, `UVM_LEAF_PACKING_EXPANDABLE_SEGMENTS_WARNING`):** Checks `PAGESIZE`, `/sys/module/nvidia_uvm/parameters/uvm_pack_sysmem_leaf_tables`, and `/proc/buddyinfo` Order-13 (`512 MiB`) free share (`< 50%` warns of unified-memory DRAM bandwidth drift); warns if `PYTORCH_CUDA_ALLOC_CONF` enables `expandable_segments:True` alongside 64 KiB UVM leaf-table packing (prefer native `cudaMalloc`).
- **Thermal / EC SM clock-latch & RTC sync (`SM_CLOCK_LATCH_SUSPECTED`, `RTC_SYSTOHC_EC_MAILBOX_RISK`):** Flags `SM clock < 1,000 MHz` at `P0` with zero reported throttle reason, and warns when `STA_UNSYNC` is clear or `chrony` `rtcsync` is enabled (periodic kernel RTC writes can contend with ARM SoC EC thermal/power mailboxes).
- **Opt-in workstation GUI process admission (`worker-status`):** Headless `worker-status --strict-inventory` remains 100% fail-closed on any active GPU process by default, classifying every observed GPU process with `process_class` (`desktop_gui` vs `compute`) and emitting distinct strict denial codes (`DESKTOP_GUI_PROCESSES_DETECTED` vs `ACTIVE_COMPUTE_PROCESSES_DETECTED`). On interactive workstations, pass `--allow-gui-procs` (admitting known Wayland/Xorg/compositor/browser and generic Electron/Chromium `--type=gpu-process` helpers up to `--max-gui-proc-mib`, default `2048` MiB) and/or repeatable validated `--ignore-process-pattern <substr>`; admitted helpers are recorded transparently in `ignored_gui_procs`, while oversized GUI helpers or any unrecognized compute process still fail closed (exit `2`).
- **Pre-exec ELF/ISA safety gate in `diff-test` & toolkit `cuobjdump` fallback:** `diff-test` inspects local executable ELF binaries referenced by baseline/candidate commands (`--baseline` / `--candidate` or spec variants) for host-ISA, execute permission, and CUDA arch/chip binding compatibility **before** launching any subprocess (`HOST_ISA_MISMATCH` / `ARCH_COMPAT_BLOCKED` / `BINARY_NOT_EXECUTABLE`, zero subprocess execution attempted), and reports exact executed/passed `cases_total` and `cases_passed` in both receipts and CLI summaries. When `cuobjdump` is absent from a minimal `PATH`, `arch-check` automatically checks standard CUDA toolkit directories (e.g., `/usr/local/cuda/bin/cuobjdump`).
