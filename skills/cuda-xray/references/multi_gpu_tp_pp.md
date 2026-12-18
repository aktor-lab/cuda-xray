# Intra-Node Multi-GPU Topology, TP=N / PP / EP & Unusual CUDA Configs (`v0.4.0`)

This reference documents `cuda-xray topo-info`, `cuda-xray parallel-plan`, single-host `analyze-comm`, and the `v0.4.0` multi-GPU fleet upgrades (`fleet topo`, `fleet discover`, `node:gpu_index` clusters, and N-rank placement).

## 1. Intra-Node Topology & P2P Preflight (`topo-info`)

`cuda-xray topo-info` (`cuda-xray-topo/1`) is read-only and never launches CUDA kernels. It correlates:

- `nvidia-smi topo -m` (N×N GPU matrix: `NV1`..`NV18`, `NVB`, `PIX`, `PXB`, `PHB`, `NODE`, `SYS`, `X`, plus NIC/HCA affinity rows and CPU/NUMA affinity).
- `nvidia-smi --query-gpu=...` (index, UUID, name, PCI BDF, VRAM, PCIe current/max gen & width, compute capability, MIG mode, compute mode; handles `[N/A]` / `[Not Supported]` cleanly on consumer GPUs, WSL2, and UMA GPUs like GB10).
- `nvidia-smi nvlink -s` (active/inactive NVLink lanes and aggregate bandwidth).
- `/sys/bus/pci/devices/<bdf>/{numa_node,current_link_speed,current_link_width,max_link_speed,max_link_width}`, `/sys/kernel/iommu_groups`, `/sys/class/infiniband/<hca>/device/numa_node`.
- `lspci -vvv` for PCIe bridge **ACS (`ACSCtl: SrcValid+/ReqRedir+/CmpltRedir+`)** and **Resizable BAR** status.
- Optional `--nccl-log <file>` (`P2P/IPC`, `P2P/CUMEM`, `P2P/Direct`, `SHM/direct`, `NVLS`, `NET/IB`, `NET/Socket`) and `--p2p-matrix <file_or_json>` (`cudaDeviceCanAccessPeer`).

```bash
./scripts/cuda-xray topo-info --out topo.json
./scripts/cuda-xray topo-info --nccl-log nccl_debug.log --p2p-matrix p2p.json --out topo.json
```

### Unusual Configuration Diagnostic Codes

| Code | Trigger | Recommended Action |
|---|---|---|
| `NON_POWER_OF_TWO_GPU_COUNT` | 3, 5, 6, or 7 GPUs | Check KV-head/vocab divisibility by `N`; prefer `PP=N` or power-of-two TP subset if asymmetric |
| `ASYMMETRIC_PCIE_TOPOLOGY` | Mixed GPU-pair link tiers (e.g., 2x `PIX` + 1x `SYS`) | Order `CUDA_VISIBLE_DEVICES` for TP peers on fastest links; put PP boundary on slow hop |
| `MIXED_COMPUTE_CAPABILITY` | Different SMs (e.g., `12.0` + `8.9`) | Prefer heterogeneous PP over synchronous TP; check multi-arch fatbin & cross-gen P2P |
| `HETEROGENEOUS_VRAM` | Distinct GPU VRAM (>5% delta) | TP caps at `N * min_vram`; use PP with reported `proportional_pp_weights` |
| `HETEROGENEOUS_PCIE_LINKS` | Distinct PCIe gen/width across GPUs | Synchronous TP throttles to slowest link; isolate matching slots for TP |
| `LOW_BANDWIDTH_PCIE_LINK` | `width <= x4` or `< 8.0 GB/s` (x1/x4 risers, OCuLink, TB/USB4 eGPU) | Exclude narrow-link GPU from TP or use PP |
| `PCIE_LINK_DOWNGRADED` | `current_gen < max_gen` or `current_width < max_width` | Check slot bifurcation/riser seating and re-check under active GPU load |
| `PCIE_ACS_P2P_BLOCKED` | ACS enabled on PCIe bridge or P2P blocked on PCIe GPUs | Disable ACS in BIOS/UEFI (or via `setpci` on trusted bare metal) and verify peer access |
| `NCCL_P2P_FALLBACK_TO_SHM` | `via SHM/...` observed on P2P-capable hardware | Unset `NCCL_P2P_DISABLE`, disable ACS, verify ReBAR/IOMMU so P2P/IPC or CUMEM runs |
| `CROSS_NUMA_GPU_TOPOLOGY` | GPUs span multiple NUMA nodes (`SYS`/`NODE`) | Pin workers with `numactl --cpunodebind=<N> --membind=<N>` and keep TP intra-NUMA |
| `GPU_NIC_NUMA_MISMATCH` | RDMA HCA NUMA disagrees with GPU NUMA (`SYS`/`NODE`) | Bind each rank to its NUMA-local HCA via `NCCL_IB_HCA` |
| `MIG_ACTIVE` / `MPS_ACTIVE` / `WSL2_ENVIRONMENT` / `VGPU_ENVIRONMENT` / `CUDA_VISIBLE_DEVICES_SUBSET` | Virtualized, partitioned, or subsetted CUDA environment | Preserves physical indices and reports `unavailable_fields` cleanly |
| `UMA_MEMORY_ARCHITECTURE` / `MIXED_UMA_DISCRETE` | GB10/GB20B unified memory (or mixed UMA + discrete) | Subtract OS memory reserve; never mix UMA and discrete GPUs in synchronous TP |

---

## 2. Single-Host `analyze-comm`, TP=N, PP & EP Diagnostics

### Single-Host Monotonic Clock-Sync Fast Path

Multi-GPU traces captured on **one host** share a single monotonic clock domain and do not need a PTP/chrony receipt:

```bash
# Split one multi-GPU nsys SQLite file automatically by CUDA deviceId
./scripts/cuda-xray analyze-comm --single-host-sqlite multi_gpu.sqlite \
  --topo-json topo.json --nccl-log nccl_debug.log --tp 4 --out comm.json

# Independent rank captures require synchronization evidence
./scripts/cuda-xray analyze-comm --clock-sync-receipt clock.json \
  --rank-trace gpu0=g0.sqlite --rank-trace gpu1=g1.sqlite --out comm.json
```

- Splitting one SQLite capture by device gives `clock_sync_mode: "single_host_monotonic"`. Multiple source hosts or a rank with no positive-duration GPU activity prevent authorization. The Python API also accepts trusted in-memory traces with matching nonempty `host_id`, `capture_id` and `clock_domain` from the same capture. A hostname or `--single-host` alone cannot establish synchronization.
- The measured PP bubble requires all stages and verified global timing. Partial traces retain rank-local gap fractions. EP byte skew requires complete payload sizes across ranks.
- **Fail-closed multi-host guardrail:** If rank traces carry conflicting host IDs (or span multiple hosts without `--clock-sync-receipt` or `--barrier-nvtx`), `analyze-comm` still fails closed (`CLOCK_SKEW_UNVERIFIED`, exit `2`, `authorized_for_dossier: false`), even if `--single-host` was passed.

### Parallelism-Specific Diagnostics (`comm_diagnostics`)

- **TP=2/3/4/N:**
  - `NCCL_P2P_FALLBACK_TO_SHM`: SHM edges observed on P2P-capable hardware.
  - `SMALL_ALLREDUCE_CUSTOM_P2P_OPPORTUNITY`: frequent decode AllReduces `<= 64 KiB` -> switch from stock NCCL to custom one-shot/two-shot P2P AllReduce fused with RMSNorm/Residual-Add.
  - `NON_POWER_OF_TWO_TP_ASYMMETRY`: TP=3/5/6/7 with asymmetric wait spread, asymmetric PCIe/NUMA topology, or KV-head padding.
- **PP=2/3/4/N (`pipeline_analysis`):** Recognizes `ncclSendRecv`, `cudaMemcpyPeerAsync`, `[CUDA memcpy PtoP]`, and stage-handoff NVTX ranges. Computes per-stage compute/wait time, measured bubble vs GPipe `(p-1)/(m+p-1)`, and emits `PIPELINE_STAGE_IMBALANCE`, `PIPELINE_BUBBLE_HIGH`, and `PIPELINE_P2P_UNOVERLAPPED`.
- **EP/MoE (`expert_parallel_analysis`):** Recognizes `ncclAllToAll`, `AllToAll`, `moe_dispatch`, `moe_combine` and emits `EXPERT_PARALLEL_LOAD_SKEW` on compute or AllToAll byte skew.

---

## 3. Analytical Parallelism Advisor (`parallel-plan`)

Strictly offline and analytical (`cuda-xray-parallel-plan/1`, **`runtime_verified: false`**). Evaluates `single_gpu`, `tp`, `pp`, `hybrid_tp_pp`, and `tp_ep` (when `--moe-experts` is given), reporting per-GPU VRAM headroom, TP-vs-PP latency/throughput crossover, exact `CUDA_VISIBLE_DEVICES` peer ordering, proportional PP layer splits for heterogeneous GPUs, and KV-head/vocab divisibility for non-power-of-two TP. Defaults to `--optimize-for single_device_default` (prefers `single_gpu` `tp=1` whenever a model fits on one GPU and emits `parallel_utilization_advice` for spare GPUs); pass `--optimize-for multi_gpu_latency` only when explicitly sharding a fitting model for lower single-stream latency:

```bash
# From live/offline topo-info JSON
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray parallel-plan --topo-file topo.json \
  --layers 80 --hidden-size 8192 --kv-heads 8 --params-b 70 --quant-bits 4 \
  --context-len 8192 --concurrency 4 --out plan.json

# Purely offline via curated SKU catalog specs
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray parallel-plan --gpus rtx5090,rtx4090 \
  --layers 64 --hidden-size 5120 --kv-heads 8 --params-b 32 --quant-bits 4 \
  --context-len 8192 --concurrency 2 --out plan_hetero.json

CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray parallel-plan --gpus rtx4090:3 \
  --layers 80 --hidden-size 8192 --kv-heads 8 --params-b 70 --quant-bits 4 --out plan_tp3.json
```

---

The advisor preserves physical inventory in `physical_gpus` and limits candidates to the captured visibility mask. Use `recommended_cuda_visible_devices` for the chosen layout. Each candidate reports the estimated bottlenecks for its TP, PP and EP groups.

## 4. Multi-GPU Fleet Upgrades (`fleet`)

- **Multi-GPU nodes & intra-node clusters (`cuda-xray-fleet/1`):** Nodes accept an optional `devices` list (`gpu_index`, `device_uuid`, `chip`, `arch`, `vram_gb`). Clusters accept either `node_id` or `node_id:gpu_index` members, allowing single-host `pcie`/`nvlink` clusters (`expected_rtt_ms: 0`) while still rejecting duplicate physical GPUs and blocking cross-site/WAN collectives (`CROSS_SITE_COLLECTIVE_BLOCKED`, exit `3`).
- **Workstation GUI opt-in & safe SSH options:** Optional per-node `allow_gui_procs` (default `false`) and `max_gui_mib` forward `--allow-gui-procs` / `--max-gui-mib` to remote `worker-status` only when explicitly enabled. Optional token-validated `proxy_jump` (`-J`) and `identity_file` (`-i`) preserve `BatchMode=yes`, `ForwardAgent=no`, and `ClearAllForwardings=yes`.
- Indexed runs resolve and recheck each GPU index and UUID before launch. The UUID identifies the lock and the visible device. Declare permitted perftest addresses on cluster members as `host` or `rdma_fabric.ip`. Discovery excludes failed probes and leaves cross-host RTT unspecified until measured.
- **N-rank placement, remote topology & discovery:**

```bash
./scripts/cuda-xray fleet discover --host worker-0.example.internal --host worker-1.example.internal --out fleet.json
./scripts/cuda-xray fleet topo --fleet fleet.json --site site_a --out-dir fleet_topo
./scripts/cuda-xray fleet plan --fleet fleet.json --action comm-bench --cluster ws_4gpu --tp 2 --pp 2
```
