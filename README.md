![CUDA X-Ray — Make local AI, inference engines, and CUDA GPU code run faster on NVIDIA Ampere, Ada & Blackwell](docs/assets/cuda-xray-banner.png)

# CUDA X-Ray (`cuda-xray`)

**Make local AI, inference engines, and CUDA GPU code run faster on NVIDIA Ampere, Ada Lovelace, and Blackwell GPUs.**

Point `cuda-xray` (or your coding agent via the bundled [`skills/cuda-xray`](skills/cuda-xray/SKILL.md) skill) at **`llama.cpp`**, **`vLLM`**, **`SGLang`**, **`PyTorch`**, **`Triton`**, multi-host **RoCEv2 / NCCL / `ibverbs`** workloads, or custom CUDA kernels. It checks GPU contention and reservation hooks, probes RDMA fabrics and fits communication rooflines, attributes multi-rank overlap/stragglers under a fail-closed clock-sync gate, orchestrates multi-host fleets with cross-site physics guardrails, checks `sm_120` (`x86_64`) <-> `sm_121` (`aarch64` GB10) portability offline, profiles real bottlenecks, maps hotspots back to `.cu`/`.cubin`/`.ptx` source, enforces differential correctness before timing, picks winning variants with cold-L2 ABBA stats, and verifies real end-to-end speedups on served engines.

Built by Lasse ([`@lasse_ai`](https://x.com/lasse_ai) / [`Maxrio9`](https://github.com/Maxrio9)) and Niklas Lenz ([`@niklaslenz_ai`](https://x.com/niklaslenz_ai) / [`Nipale-ai`](https://github.com/Nipale-ai)). Concept, workflow architecture, and MIT license adapted from and crediting [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray) by Jason Titus (`Copyright (c) 2026 Jason Titus`).

> **Supported GPUs & Scope (v0.7.0):** Supports **111 primary-source NVIDIA consumer, workstation, PCIe server, laptop, and DGX Spark GPUs** across `sm_86`, `sm_89`, `sm_120`/`sm_120a`, and `sm_121`/`sm_121a` ([full catalog](docs/SKU_CATALOG.md)). Datacenter SXM/PCIe Hopper/B200/A100 (`sm_80`, `sm_90`, `sm_100`, `sm_103`) and Turing (`sm_75`) fail closed, `capture`/`replay` is shape-only, and `arch-check` / `parallel-plan` / `ptxas-diff` are strictly offline (`runtime_verified: false`).

## What's New in v0.7.0

- **Metadata-paired PDL GPU timeline overlap auditor (`inspect --pdl` / `pdl-audit`):** Pairs dependent producer/consumer kernels strictly via Nsight Systems `.sqlite` or JSON metadata (explicit dependency edges, CUDA graph execution instances `(deviceId, contextId, streamId, graphId, correlationId, graphNodeId)`, or same-stream `cuLaunchKernelEx` / `cudaLaunchKernelEx*` / PDL markers with no intervening sync). Computes exact `max(0, min(endA, endB) - max(startA, startB))` overlap in microseconds and percent (handling partial, nested, and disjoint `0 us` intervals), emits `OVERLAPPED` / `SERIALIZED` (`0 us` is a valid measurement) / `INCONCLUSIVE`, and fails closed (exit `2`) on missing or ambiguous timestamps or pairing.
- **Dual-`ptxas` 13.0/13.1 toolchain & verbose-log diff (`ptxas-diff`, `arch-check --ptxas-diff`, `check --ptxas-13-0`):** Compares two `ptxas` binaries (e.g., CUDA 13.0 vs 13.1 on `sm_121a`) or pre-captured `ptxas -v` verbose logs per kernel across registers, `cmem`/`smem`, stack frame, `lmem`, spill stores/loads, and `cuda_occupancy.h`-aligned register cliffs in both human table and JSON output (`cuda-xray-ptxas-diff/1`). Surfaces compiler spill divergences strictly as unconfirmed diagnostic **spill clues** (`confirmed_runtime_spills: false`) requiring independent SASS (`LDL`/`STL`) or `ncu` local-memory confirmation.

### Earlier Highlights (v0.6.2)

- **`ablate --assert-active <kernel_substr>` (repeatable):** Checks captured `nsys` SQLite, CSV, or summary output (optionally scoped with `--decode-only`) and fails with `NOT_ACTIVE` (exit `2`) when any asserted kernel substring has `0` captured calls.
- **Divergent barrier lint in `check` & odd-tail fuzz in `race`:** `check` now emits `FIX_BEFORE_GPU` with exact line numbers for predicated `@p bar.sync`, divergent-guarded `__syncthreads()`, and divergent early `return;` before a barrier while allowing CTA-uniform loops. `race --fuzz-odd-tails` appends odd-block and non-power-of-2 shapes (`M=1,3,15,17`, odd `N>>7` including `384` and `202112`).
- **Autotuned baseline & fusion-boundary guard in `race --graduate` / `graduate`:** Adds `--baseline-kind autotuned|untuned|eager` and `--breaks-fusion`, emitting `PROVISIONAL_MICRO_ONLY` instead of silent `GRADUATED` unless proven against an autotuned production stack without breaking fusion.
- **CUTLASS/`b12x` op grouping & `ROOFLINE_STOP` in `inspect`:** Disambiguates mangled CUTLASS/`b12x` `_object_at_` symbols by `(op_name, grid_ctas, shared_mem_bytes, avg_us, nvtx_op)` and suppresses register-pressure / split-K rewrite hints when effective bandwidth is `>= 85%` of peak BW.

---

## 30-Second Quick Start

### 1. Install (Zero Python Dependencies)

`cuda-xray` requires only Python `>= 3.10` (stdlib only, `dependencies = []`). Offline commands need no GPU; live profiling and picking use your installed NVIDIA driver / CUDA Toolkit (`nvcc`, `ptxas`, `cuobjdump`, optional `nsys` / `ncu`).

```bash
pip install -e .

# Or run directly without installing via the symlink-safe, .venv-aware launcher:
./skills/cuda-xray/scripts/cuda-xray --help
```

### 2. Connect Your Coding Agent

Symlink `skills/cuda-xray` into your agent's skill directory:

```bash
# Antigravity (.agents standard)
mkdir -p ~/.agents/skills
ln -sfn "$(pwd)/skills/cuda-xray" ~/.agents/skills/cuda-xray

# Codex
mkdir -p ~/.codex/skills
ln -sfn "$(pwd)/skills/cuda-xray" ~/.codex/skills/cuda-xray

# Claude Code
mkdir -p ~/.claude/skills
ln -sfn "$(pwd)/skills/cuda-xray" ~/.claude/skills/cuda-xray
```

Then ask your agent in plain English:
- *"Use `cuda-xray` to profile our `llama.cpp` decode loop, map the top bottlenecks to CUDA source, and optimize the slowest kernel."*
- *"Use `cuda-xray` to check occupancy cliffs on `sm_120a` for this Triton/CUDA kernel, verify correctness with `diff-test`, and prove an end-to-end speedup with `llmprobe`."*

### 3. First Commands (Fast & Context-Safe)

```bash
# 1. Check for competing GPU workloads or active locks
cuda-xray worker-status

# 2. Detect your live NVIDIA GPU and match it against the curated catalog
cuda-xray chip-info --live

# 3. Offline CPU-only compact catalog & architecture ceilings (never dumps full 362 KB JSON)
CUDA_VISIBLE_DEVICES="" cuda-xray chip-info --list --brief
CUDA_VISIBLE_DEVICES="" cuda-xray chip-info --arch sm_120a --brief
CUDA_VISIBLE_DEVICES="" cuda-xray chip-info --chip rtx_5090

# 4. Run offline compiler/SASS/PTX forensics on a kernel (CPU-only)
CUDA_VISIBLE_DEVICES="" cuda-xray analyze src/cuda_xray/native/cuda_xray_runner.cu \
  --arch sm_120a --block-threads 256 --out analyze.json
```

> **Tip:** Passing `--out <file>` writes full JSON to disk and prints a concise summary to stdout. Use `--full` on `chip-info` only when you explicitly want the complete per-SKU provenance payload.

---

## Flagship 3-Command Agent Loop (`next` -> `dev-check` -> `graduate`)

- **`cuda-xray next <trace.sqlite|.csv|.json>`** — Hierarchical Amdahl priority engine: ranks the #1 bottleneck, classifies it onto a strict 4-tier ladder (`TIER 0 LAUNCH/SYNC` -> `TIER 1 MEMORY/L2` -> `TIER 2 COMPUTE/SPILLS` -> `TIER 3 KNOBS`), emits `STOP_SWEEPING_KNOBS` when `>50%` of time sits in `<=3` kernels, supports `--compare <baseline>`, and prints a compact Agent Action Card.
- **`cuda-xray dev-check <kernel.cu|.ptx>`** — Fast (`<5s` warm via `~/.cache/cuda-xray/ptx-cache`) zero-ceremony CPU inner-loop check after every edit: register/spill checks (plus `--baseline` regression detection), static Blackwell anti-pattern linter, and auto-gated `verify-sync` -> `GO_TO_GPU` or `FIX_BEFORE_GPU`.
- **`cuda-xray graduate`** requires the winning `--binary`, the complete `--pick-json` report and its original `--diff-receipt`. It checks the exact geometric gain against the ABBA samples, rehashes the binary and verifies the linked parity evidence. `race --graduate` supplies these files automatically. These checks detect inconsistent evidence. They do not authenticate its producer or prove which source produced a binary.

---

## How the Optimization Loop Works

`cuda-xray` enforces a fail-closed, measurement-first loop from live engine profile to end-to-end verification (see the complete step-by-step guide in [`docs/WORKFLOW_WALKTHROUGH.md`](docs/WORKFLOW_WALKTHROUGH.md)):

1. **Preflight & Hardware Grounding (`worker-status`, `chip-info`, `toolchain`)** -- Checks GPU contention, matches live NVML/CUDA properties conservatively against 111 primary-source SKUs, and verifies A/B compiler toolchains.
2. **Profile & Map to Source (`profile`, `analyze-trace`, `capture`, `replay`)** -- Runs bounded Nsight Systems (`nsys`) + Nsight Compute (`ncu` with mangled C++ names), emits a verified same-run wall receipt (`cuda-xray-app-wall-receipt/1`), and maps top-N hotspots straight to `.cu`/`.cubin`/`.ptx` files.
3. **Offline Compiler Forensics (`analyze`)** -- Computes `cuda_occupancy.h`-aligned register, SMEM (including the 1,024 B runtime reservation per CTA), and CC 12.x hardware barrier occupancy cliffs without touching a GPU.
4. **Pre-Gated Dossier (`dossier`, `world-model`)** -- Builds a strict `< 15 KB` optimization packet gated on measured SOL headroom (`>= 15%`) or verified same-run E2E share (`>= 2%`), with an `88%` SOL saturation veto (`structural` edits blocked; pivot to `byte_volume`, `fusion`, or `algorithmic`) and a persistent hard 2-attempt cap.
5. **Differential Verification Before Timing (`diff-test`)** -- Runs deployment, warp-aligned, and mod-4 `{1, 2, 3}` odd-tail shapes with leading/trailing guard canaries, interior poison, and read-only input readback using the bundled generic CUDA Driver API runner (`cuda_generic_runner.cu`), issuing a SHA-256 manifest receipt (`cuda-xray-diff-receipt/3`).
6. **Cold-L2 ABBA Selection & E2E Proof (`pick`, `read-pick`, `llmprobe`)** -- Runs rotated warm palindromic ABBA timing with cold-L2 flushes (`> max(128 MiB, L2)`), built-in `--auto-telemetry` NVML/`nvidia-smi` drift guards, Holm-Bonferroni log-space paired Student-t 95% CIs, verified per-SM cache lookups, and end-to-end served-engine ABBA verification (`llmprobe`).

---

## Supported Architectures & Verification Scope

| SM Target | Architecture Family | Curated SKUs | Max Warps / Blocks / Barriers per SM | SMEM / Block (Opt-In + 1 KiB Rsvd) | Verification Status |
|---|---|---:|---:|---:|---|
| `sm_86` | Ampere (RTX 30, RTX A-series, PCIe A40/A16/A10/A2, Laptops) | **38** | 48 / 16 / 16 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Offline compiler/SASS/PTX/occupancy verified |
| `sm_89` | Ada Lovelace (RTX 40, RTX Ada, PCIe L40S/L40/L4, Laptops) | **38** | 48 / 24 / 24 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Offline compiler/SASS/PTX/occupancy verified |
| `sm_120` / `sm_120a` | Blackwell (RTX PRO, GeForce RTX 50, Laptops) | **34** | 48 / 24 / 24 (caps occ) | 99 KiB + 1 KiB (100 KiB/SM) | **Offline + live end-to-end verified on `sm_120` (RTX PRO 6000 Blackwell; RTX PRO 4500 Blackwell fresh-clone `v0.2.0` @ `1286b002` — [receipt](receipts/rtxpro4500-sm120-v0.2.0-fresh-clone-20261215/README.md))** |
| `sm_121` / `sm_121a` | Blackwell GB10 SoC (DGX Spark 128 GB unified) | **1** | 48 / 24 / 24 (caps occ) | 99 KiB + 1 KiB (100 KiB/SM) | Offline compiler/SASS/PTX/occupancy verified |

Full 111-SKU tables, field provenance, live NVML resolution rules, and documented gaps live in [`docs/SKU_CATALOG.md`](docs/SKU_CATALOG.md). Toolkit minimum for Blackwell targets: **CUDA 12.8+** for `sm_120`/`sm_120a` and **CUDA 12.9+** for `sm_121`/`sm_121a`.

---

## CLI Reference

Every command emits structured JSON (and Markdown for `dossier` unless `--json` is passed).

### Preflight, Hardware & Toolchain

```bash
cuda-xray worker-status
cuda-xray chip-info --live
cuda-xray chip-info --list --brief
cuda-xray chip-info --arch sm_120a --brief
cuda-xray chip-info --chip rtx_pro_5000_blackwell_72gb
cuda-xray toolchain --arch sm_120a
cuda-xray toolchain --compare-parent parent_tc.json --compare-candidate cand_tc.json
```

### Live Profiling, Non-Root Linux (`ERR_NVGPUCTRPERM`) & Hotspot Mapping

```bash
# Live profiling with bounded Nsight Compute launches and a verified same-run wall receipt
cuda-xray profile \
  --chip rtx_5090 \
  --emit-wall-receipt wall_receipt.json \
  --keep-sqlite trace.sqlite \
  --launch-skip 20 --launch-count 40 \
  --out profile.json -- \
  ./build/bin/llama-bench -m model.gguf -p 0 -n 128 -r 1

# Rank top-N hotspots and map them to .cu / .cubin / .ptx files
cuda-xray analyze-trace --profile-json profile.json --src-dir ./ggml/src/ggml-cuda --top-n 5 --out trace_map.json

# Offline ingestion of pre-captured Nsight Compute CSV + Nsight Systems SQLite
cuda-xray profile --ncu-csv ncu.csv --nsys-sqlite trace.sqlite \
  --app-wall-receipt wall_receipt.json --chip rtx_5090 --out profile.json
```

**Non-privileged Linux & WSL2 hosts (`ERR_NVGPUCTRPERM` / `nsys_no_kernel_activity`):**
- **Native Linux:** `nsys` timeline tracing runs without root (`profile --emit-wall-receipt --keep-sqlite -- <cmd>` establishes verified `app_e2e_share_pct >= 2%`). To unlock full `ncu` SOL/stall counters without root, set `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/nvidia-profiling.conf` (see [`docs/WORKFLOW_WALKTHROUGH.md`](docs/WORKFLOW_WALKTHROUGH.md) or [`skills/cuda-xray/references/PLAYBOOK.md`](skills/cuda-xray/references/PLAYBOOK.md)).
- **WSL2:** Linux `modprobe` does not apply—enable `ncu` counters on Windows via **NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> Allow access to the GPU performance counters to all users**, then run `wsl --shutdown` in Windows PowerShell/CMD. Run `cuda-xray toolchain` to verify WSL2 status and confirm no native Linux `nvidia-driver` shadows `/usr/lib/wsl/lib` (Windows host driver R525+ Win11 / R545+ Win10 required for `nsys` CUDA tracing; `cuda-xray profile` automatically applies WSL2-safe `nsys` flags + `CuptiUseRawGpuTimestamps=false`).
- **Zero-admin fallback (when both `ncu` and `nsys` are blocked):** Stay inside `cuda-xray` with `cuda-xray analyze` (static PTX/SASS cliffs), `cuda-xray profile --fallback-cmd <cuda_events_cmd>` (records `UNPRIVILEGED_TIMING_ONLY`) or `src/cuda_xray/native/cuda_xray_hook.h` (`CUDA_XRAY_TIME_LAUNCH` -> `cuda-xray capture --from-jsonl`), `cuda-xray diff-test`, and `cuda-xray pick` (ABBA drift-gated benchmark). Always point `--fallback-cmd` at a timing adapter for the **actual target workload**.

### Capture & Replay (Shape-Only)

```bash
# Preferred: ingest Nsight Systems SQLite (works on static cudart and CUDA 13.1+)
cuda-xray capture --from-nsys-sqlite trace.sqlite --engine llama_cpp --out capture.json
cuda-xray capture --from-nsys trace.csv --engine llama_cpp --out capture.json
cuda-xray capture --from-jsonl launches.jsonl --engine custom_engine --out capture.json

# Replay captured launch geometries through a verification harness (optional --shape-id / --smem filters)
cuda-xray replay capture.json --out replay.json --kernel my_kernel -- \
  ./my_replay_harness --kernel {kernel} --shape-id {shape_id} --grid {grid} --block {block} --smem {shared_mem_bytes}
```

### Offline Forensics, Pre-Gated Dossier & World Model

```bash
cuda-xray analyze path/to/kernel.cu --arch sm_120a --block-threads 256 --out analyze.json

# --chip auto-derives --arch (and rejects conflicting --arch); use --ncu-launch-id for specific launches
cuda-xray dossier \
  --kernel my_kernel \
  --chip rtx_5090 \
  --source path/to/kernel.cu \
  --analysis-json analyze.json \
  --profile-json profile.json \
  --world-model world_model.json \
  --hypothesis "vectorize loads to 128-bit float4" \
  --hypothesis-class structural \
  --json-out dossier.json \
  --out dossier.md

# Log every kept or rejected attempt (structural | param | byte_volume | algorithmic | fusion)
cuda-xray world-model add --file world_model.json --target my_kernel --dossier-json dossier.json \
  --id a1 --kind structural --hypothesis "vectorize loads to 128-bit float4" \
  --status KEEP --arch sm_120a --delta "+14.2%"
cuda-xray world-model show --file world_model.json
```

> Manual `--sol-*` / `--e2e-share-pct` flags require `--diagnostic-manual-override`, which always marks `authorized: false` and never erases a real measured saturation veto.

### Generic Kernel Runner, `diff-test`, `pick` & `llmprobe`

For a race or tournament without paired output buffers, each candidate runner
must report `max_abs` and an integer `nonfinite_count` for every shape. A pass
requires zero nonfinite values. For `kl_tol`, include `kl_delta` or
`kl_divergence`. For `bit_exact`, report `bitwise_match: true` and a zero
absolute error. A bare `parity_ok: true` is insufficient.

Build the bundled generic CUDA Driver API runner once (CPU-only compile; loads per-variant `.cubin`/`.ptx` kernels declared in `runner_spec.json` and validates specs offline via `--validate-spec`, while `diff-test`/`pick` consume `diff_spec.json`; see both schemas in [`skills/cuda-xray/references/RUNNER_CONTRACT.md`](skills/cuda-xray/references/RUNNER_CONTRACT.md)):

```bash
nice -n 10 ionice -c 2 -n 7 nvcc -std=c++17 -O3 -arch=sm_120a \
  src/cuda_xray/native/cuda_generic_runner.cu -lcuda -o ./cuda_generic_runner

# Optional CPU-only dry-run check of your per-variant runner_spec.json (no GPU/cuInit)
CUDA_VISIBLE_DEVICES="" ./cuda_generic_runner --validate-spec --spec runner_spec.json --n 1027
```

Run differential verification, warm palindromic ABBA selection with built-in telemetry, verified cache lookup, and end-to-end served-engine benchmarking:

```bash
# 1. Mandatory differential test (deployment + aligned + mod-4 odd tails + dual canaries + input readback)
cuda-xray diff-test --spec diff_spec.json --out diff_receipt.json

# 2. Cold-L2 ABBA picker with built-in NVML/nvidia-smi telemetry & rotated schedules
cuda-xray pick \
  --spec diff_spec.json \
  --diff-receipt diff_receipt.json \
  --auto-telemetry \
  --rotate-schedule \
  --require-raw-telemetry \
  --rounds 3 --warmup 2 \
  --l2-flush-mib 192 \
  --cache ~/.cuda-xray/pick.json \
  --out pick_result.json

# 3. Verified per-SM cache lookup
cuda-xray read-pick --spec-id my_kernel.n1048576 --sm sm_120a --spec diff_spec.json \
  --workload-digest "<workload_digest>" --expected-sha256 "<winner_binary_sha256>" \
  --cache ~/.cuda-xray/pick.json

# 4. End-to-end served-engine ABBA verification (OpenAI HTTP /v1/chat/completions or CLI e.g. llama-bench)
cuda-xray llmprobe \
  --baseline-cmd "./build-base/bin/llama-bench -m model.gguf -p 512 -n 128 -r 3 -o json" \
  --candidate-cmd "./build-cand/bin/llama-bench -m model.gguf -p 512 -n 128 -r 3 -o json" \
  --rounds 3 --out llmprobe.json
```

### Intra-Node Multi-GPU Topology, TP/PP/EP Planning, Distributed RoCEv2/NCCL, Fleet & Portability (`v0.4.0`)

```bash
# 1. Intra-node multi-GPU topology, PCIe/NVLink/ACS/ReBAR/NUMA & P2P diagnostics
cuda-xray topo-info --nccl-log nccl_run.log --out topo.json

# 2. Offline analytical TP/PP/hybrid/EP parallelism planner (runtime_verified: false)
CUDA_VISIBLE_DEVICES="" cuda-xray parallel-plan --topo-file topo.json \
  --layers 80 --hidden-size 8192 --kv-heads 8 --params-b 70 --quant-bits 4 \
  --context-len 8192 --concurrency 4 --out parallel_plan.json
CUDA_VISIBLE_DEVICES="" cuda-xray parallel-plan --gpus rtx5090,rtx4090 \
  --layers 64 --hidden-size 5120 --kv-heads 8 --params-b 32 --quant-bits 4 --out hetero_plan.json

# 3. RoCEv2 / RDMA HCA, GPUDirect RDMA / GB10 unified-memory, PFC/ECN & NCCL preflight
cuda-xray fabric-info --chip gb10 --require-roce --policy-mode auto --out fabric.json

# 4. Communication roofline & transport verification (NCCL, rdma-perftest, DOCA, raw ibverbs ring)
cuda-xray comm-bench --tool nccl-allreduce --ranks 2 --fabric-json fabric.json \
  --nccl-log nccl_run.log --out comm_bench.json
cuda-xray comm-bench --compare-parent comm_parent.json --compare-candidate comm_cand.json

# 5. Multi-rank overlap, TP/PP/EP & straggler attribution (single-host fast path or multi-host clock-sync gate)
cuda-xray analyze-comm --single-host-sqlite multi_gpu.sqlite --topo-json topo.json --out comm_local.json
cuda-xray analyze-comm --rank-trace rank0=r0.sqlite --rank-trace rank1=r1.sqlite \
  --clock-sync-receipt clock_sync.json --fabric-json fabric.json --comm-bench-json comm_bench.json \
  --out comm_analysis.json

# 6. Multi-host & multi-GPU fleet discovery, topology, planning & intra-site collectives
cuda-xray fleet discover --host worker-0.example.internal --host worker-1.example.internal --out fleet.json
cuda-xray fleet validate --fleet fleet.json
cuda-xray fleet topo --fleet fleet.json --site site_a --out-dir fleet_topo
cuda-xray fleet plan --fleet fleet.json --cluster ws_4gpu --tp 2 --pp 2 --probed-rtt-ms 0.0
cuda-xray fleet status --fleet fleet.json --site site_a --out-dir fleet_status
# Independent, reservation-gated per-node picks. See docs/fleet-dispatch.md for the jobs file.
cuda-xray fleet dispatch --fleet fleet.json --jobs jobs.json --out-dir fleet_batch
cuda-xray fleet comm-bench --fleet fleet.json --cluster spark_roce_pair --tool nccl-allreduce --out-dir fleet_comm

# 7. Offline cross-arch & host ISA portability check (sm_120/120a/120f x86_64 <-> sm_121/121a aarch64)
CUDA_VISIBLE_DEVICES="" cuda-xray arch-check --input build/kernel.ptx --entry my_kernel \
  --source-chip rtx_5090 --source-host-isa x86_64 \
  --target-chip gb10 --target-arch sm_121a --target-host-isa aarch64 \
  --grid-ctas 192 --dynamic-smem-bytes 49152 --out arch_check.json

# 8. Optional CPU-only formal PTX decode & sync-litmus pre-gate (Lachesis + evtchk, zero Lean)
CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --ptx build/kernel.ptx --entry my_kernel --out sync.json
CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --template tma-mbarrier-ring --param consumer_parity=0
```

- **Intra-node topology & unusual CUDA configs:** `topo-info` detects non-power-of-two GPU counts (TP=3/5/6/7), asymmetric PCIe/NUMA topologies, heterogeneous VRAM & mixed compute capabilities, low-BW x1/x4 risers/eGPUs, downgraded links, PCIe ACS P2P blockers, NCCL SHM fallback, GPU-NIC NUMA mismatches, MIG/MPS/WSL2/vGPU/subsetted `CUDA_VISIBLE_DEVICES`, and UMA constraints.
- **TP=N / PP / EP diagnostics & single-host fast path:** `analyze-comm` admits single-host multi-GPU traces with `clock_sync_mode: "single_host_monotonic"` (while keeping multi-host clock sync strictly fail-closed), flags `<= 64 KiB` custom-P2P AllReduce opportunities, measures PP bubbles & stage skew vs GPipe, detects un-overlapped P2P handoffs, and flags MoE AllToAll EP load skew.
- **Fail-closed distributed & fleet guardrails:** Supports per-node `devices`, `node:gpu_index` intra-node `pcie`/`nvlink` clusters, opt-in workstation `allow_gui_procs`/`max_gui_mib`, safe `-J proxy_jump`/`-i identity_file`, N-rank placement metadata, and read-only `fleet discover` / `fleet topo`, while preserving cross-site/WAN/high-RTT blocking (`CROSS_SITE_COLLECTIVE_BLOCKED`, exit `3`) and verified PGID cleanup (`QUARANTINED`, exit `2`).
- **Cross-arch & receipt binding:** `arch-check` models `rtx_5090` <-> `gb10` roofline ridge-point flips, L2 cliffs, wave quantization, and GB10 unified-memory pressure (`runtime_verified: false`), while `diff-test`, `pick`, `read-pick`, and `dossier` support optional `--expected-host-isa` / `--expected-chip` binding.

### Multi-Kernel Experimentation, Interaction Attribution & Fast Iteration (`v0.5.0`)

```bash
# 1. Plan orthogonal parallel single-kernel slices (flags shared-TU collisions before dispatch)
CUDA_VISIBLE_DEVICES="" cuda-xray split-plan --sqlite trace.sqlite --src-dir ./src --max-slices 5 --json

# 2. 1-pass attribution across baseline vs merged nsys traces + untouched-kernel spillover detection
CUDA_VISIBLE_DEVICES="" cuda-xray attribute-nsys --baseline base.sqlite --merged merged.sqlite \
  --edited-kernels gemv_q4,attn_chunk --spillover-threshold-pct 2.0 --json

# 3. Runtime --exp warm-server ablation (LOO / Plackett-Burman / Resolution IV foldover / 2^k factorial)
CUDA_VISIBLE_DEVICES="" cuda-xray ablate plan --toggles k1,k2,k3,k4,k5 --design auto --out plan.json --json
cuda-xray ablate run --plan plan.json --cmd-template './bench_server {exp_flags}' --out results.json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate analyze --results results.json --json
CUDA_VISIBLE_DEVICES="" cuda-xray ablate emit-toggle-header --lang cpp --toggles k1,k2,k3 --out xray_exp.hpp

# 4. Multi-variant kernel tournament (CPU dev-check pre-gate + unified interleaved race + shared FP64 oracle)
CUDA_VISIBLE_DEVICES="" cuda-xray bench-kernel --tournament --baseline base.cu --variants v1.cu,v2.cu --arch sm_120a --dry-run --json

# 5. Fast incremental single-TU compile + relink planner (ccache detection + compile vs link timing log)
CUDA_VISIBLE_DEVICES="" cuda-xray build-fast --build-dir build --tu src/kernels/foo.cu --plan --json
```

### Evolutionary Archive, Experience Library, PTX Surrogate & Fuzz-Spec (`v0.5.0`)

```bash
# 1. MAP-Elites 3D behavioral archive (record, grid, crossover/mutate/contrastive prompt)
CUDA_VISIBLE_DEVICES="" cuda-xray evolve record --archive .cuda-xray/archive/gemv.jsonl \
  --variant-id v1_vec4 --source v1.cu --us 18.4 --regs 40 --smem-bytes 4096 --spills 0 --parity-pass --json
CUDA_VISIBLE_DEVICES="" cuda-xray evolve grid --archive .cuda-xray/archive/gemv.jsonl --json
CUDA_VISIBLE_DEVICES="" cuda-xray evolve prompt --archive .cuda-xray/archive/gemv.jsonl --mode crossover --arch sm_120a --json

# 2. Local hardware experience library (curated Blackwell/Ada/Ampere seeds + user JSONL, BM25/tag ranked)
CUDA_VISIBLE_DEVICES="" cuda-xray experience query --arch sm_120a --bottleneck memory_bound --family gemv --top-k 5 --json
CUDA_VISIBLE_DEVICES="" cuda-xray experience add --arch sm_120a --bottleneck memory_bound --family gemv \
  --title "Vectorized 128b LDG + L2 streaming" --do "Use float4 loads with evict_first on streaming weights" \
  --avoid "Scalar fp16 loads causing L1 sector amplification" --gain-pct 18.5 --json

# 3. <1s CPU-only static PTX roofline pre-screener & nsys uGraph CTA fusion detector
CUDA_VISIBLE_DEVICES="" cuda-xray surrogate score --ptx cand.ptx --baseline-ptx base.ptx --arch sm_120a --json
CUDA_VISIBLE_DEVICES="" cuda-xray surrogate fusion-hints --sqlite trace.sqlite --arch sm_120a --top-k 8 --json

# 4. KernelBench-style anti-reward-hacking fuzz suite & standalone C++/CUDA verification header
CUDA_VISIBLE_DEVICES="" cuda-xray fuzz-spec --op gemv --shapes M=1,N=4096,K=4096 --seed 42 --emit-header fuzz_gemv.cuh --json
```

### Exit Codes

| Exit Code | Meaning |
|---:|---|
| `0` | Pass / ok / healthy / authorized |
| `1` | Runtime, argument, usage, or cache-miss error |
| `2` | Differential test, telemetry, drift, toolchain, fabric/TCP-fallback, clock-skew, reservation, quarantine, or cross-arch mismatch |
| `3` | Policy / physics pre-gate block (`dossier` even with `--force`, or `CROSS_SITE_COLLECTIVE_BLOCKED`) |

---

## Documentation & References

- [`docs/WORKFLOW_WALKTHROUGH.md`](docs/WORKFLOW_WALKTHROUGH.md) -- Complete end-to-end local inference optimization walkthrough and Linux `ERR_NVGPUCTRPERM` troubleshooting.
- [`docs/SKU_CATALOG.md`](docs/SKU_CATALOG.md) -- Complete 111-SKU primary-source reference tables, live NVML resolution invariants, and documented catalog gaps.
- [`skills/cuda-xray/SKILL.md`](skills/cuda-xray/SKILL.md) -- Concise coding-agent runbook (`< 12 KB`).
- [`skills/cuda-xray/references/WORKFLOWS.md`](skills/cuda-xray/references/WORKFLOWS.md) -- Recipes for `llama.cpp`, `vLLM`, `SGLang`, PyTorch, Triton, WSL2/zero-admin fallback, and custom CUDA engines.
- [`skills/cuda-xray/references/DISTRIBUTED.md`](skills/cuda-xray/references/DISTRIBUTED.md) -- Complete reference for `fabric-info`, `comm-bench`, `analyze-comm`, `fleet`, `fleet.json`, and RoCEv2/NCCL/`ibverbs` workflows.
- [`skills/cuda-xray/references/multi_gpu_tp_pp.md`](skills/cuda-xray/references/multi_gpu_tp_pp.md) -- Complete reference for `topo-info`, `parallel-plan`, single-host `analyze-comm`, TP=N/PP/EP diagnostics, unusual multi-GPU configs, and `fleet topo`/`discover`.
- [`skills/cuda-xray/references/PORTABILITY.md`](skills/cuda-xray/references/PORTABILITY.md) -- Complete reference for `sm_120`/`sm_120a`/`sm_120f` <-> `sm_121`/`sm_121a`, host ELF `x86_64`/`aarch64`, roofline/L2/wave shifts, GB10 unified-memory pressure, and receipt binding.
- [`skills/cuda-xray/references/LACHESIS.md`](skills/cuda-xray/references/LACHESIS.md) -- Complete reference for CPU-only `verify-sync` (`lachesis-check`), parameterized sync-litmus templates, and the optional SM120 Lachesis patch (`patches/lachesis-sm120.patch`).
- [`skills/cuda-xray/references/PLAYBOOK.md`](skills/cuda-xray/references/PLAYBOOK.md) -- Occupancy cliffs, stall-to-transform menu, saturation-veto pivots, and capture caveats.
- [`skills/cuda-xray/references/RUNNER_CONTRACT.md`](skills/cuda-xray/references/RUNNER_CONTRACT.md) -- Complete `runner_spec.json` / `diff_spec.json`, `cuda_generic_runner.cu`, `cuda-xray-app-wall-receipt/1`, runner JSON, and telemetry schemas.

---

## Verification & Testing

See [Contributing](CONTRIBUTING.md) for reproducible reports, patch scope, and the CPU checks used in CI.

Run the offline unit test suite (CPU-only, zero GPU queries):

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Build the [optional Rust PTX and SASS parser](rust/README.md) to include
full Python/Rust output comparisons in this suite. The same guide covers
the single-threaded Linux CPU and peak RSS benchmark.

Public hardware verification receipts:
- [`receipts/rtxpro4500-sm120-v0.2.0-fresh-clone-20261215/README.md`](receipts/rtxpro4500-sm120-v0.2.0-fresh-clone-20261215/README.md) — NVIDIA RTX PRO 4500 Blackwell (`sm_120`) fresh-clone end-to-end verification on `v0.2.0` (`1286b002`; `nsys` + wall receipt + `diff-test` + cold-L2 `pick` `NO_WINNER` + fail-closed `worker-status` / `dossier` / strict-drift `pick`, honestly disclosing absent `ncu` / `cuobjdump`).

---

## Contributors

Thanks to the people who have helped harden and improve `cuda-xray`:

- **Zachary Blasczyk ([`@zacharyblasczyk`](https://github.com/zacharyblasczyk))** -- PRs #9-#14: contributor guide, dry-run plan guard, measured parity enforcement, graduate receipt binding, GPU-vs-app Amdahl scope separation, and split-plan input routing.
- **Oleksandr ([`@olekslev`](https://github.com/olekslev))** -- [PR #15](https://github.com/aktor-lab/cuda-xray/pull/15): `chip-info --live` `PATH` auto-discovery of `cuda_xray_runner` for unified-memory GPUs.

---

## License & Attribution

Licensed under the MIT License; see [`LICENSE`](LICENSE).

Created by Lasse ([`@lasse_ai`](https://x.com/lasse_ai) / [`Maxrio9`](https://github.com/Maxrio9)) and Niklas Lenz ([`@niklaslenz_ai`](https://x.com/niklaslenz_ai) / [`Nipale-ai`](https://github.com/Nipale-ai)). Concept, workflow structure, and verification philosophy adapted from [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray), Copyright (c) 2026 Jason Titus.
