# CUDA X-Ray Distributed RoCEv2 / RDMA / NCCL & Fleet Reference (v0.3.1)

Fail-closed fabric preflight, communication roofline benchmarking, multi-rank overlap & straggler attribution, and multi-host SSH fleet orchestration. All probes and parsers are pure Python stdlib and offline-testable.

---

## 1. Fabric Preflight (`fabric-info`, schema `cuda-xray-fabric/1`)

Inspect local RDMA HCAs, active RoCEv2 Ethernet links, GID v2 entries, PFC/ECN congestion policy, GPUDirect RDMA (`nvidia-peermem` / DMA-BUF) vs. unified coherent memory (e.g., GB10 LPDDR5X), and NCCL environment settings. Missing OS/sysfs probes stay `null` and are listed in `unavailable_fields` (zero fabrication).

```bash
# Inspect local fabric (optional HCA filter, curated GPU SKU, policy mode)
./scripts/cuda-xray fabric-info --hca mlx5_0 --chip gb10 --policy-mode auto --out artifacts/fabric.json

# Fail closed (exit 2) if RoCEv2 Ethernet RDMA or GPUDirect/unified-coherent RDMA is unavailable
./scripts/cuda-xray fabric-info --require-roce --require-gdr --policy-mode lossless_pfc
```

**Flags:**
- `--hca <name>`: Filter to a specific RDMA HCA (e.g., `mlx5_0`).
- `--chip <sku>`: Curated GPU SKU (e.g., `gb10`, `rtx_5090`) to distinguish `discrete_gddr` vs. `unified_lpddr5x` memory models.
- `--require-roce`: Exit `2` unless an active RoCEv2 Ethernet RDMA port is verified.
- `--require-gdr`: Exit `2` unless GPUDirect RDMA (`nvidia-peermem` / DMA-BUF) or verified unified coherent memory is present.
- `--policy-mode auto|lossless_pfc|lossy_ecn`: Validate lossless PFC vs. explicitly approved lossy ECN congestion control.

**Health verdicts (`fabric_health`):** `HEALTHY` (exit `0`), `DEGRADED` or `UNAVAILABLE` (exit `2`).

### Universal RoCEv2, Dual-Path & NCCL Preflight Checks (v0.3.1)

`fabric-info` and `analyze-comm` also run read-only, injectable host and collective preflight checks (gracefully skipping unavailable procfs/sysctl paths in containers):

- **Bursty incast error counters:** `_ERROR_COUNTER_NAMES` tracks `roce_adp_retrans` and `rx_out_of_buffer` alongside `out_of_sequence` and `packet_seq_err` so bursty prefill drops are caught even when steady-state `perftest` looks healthy.
- **Shared-physical-port multi-function HCAs:** When a physical QSFP port exposes two PCIe functions (e.g., `rocep1s0f0` + `roceP2p1s0f0` sharing port/slot suffix `p1s0f0`), `fabric-info` records `shared_physical_port_groups`, emits `SINGLE_PATH_HALF_BW_RISK` if only one sibling function is active or configured (`--hca` / `NCCL_IB_HCA`), and warns **not** to sum duplicated physical-port wire byte counters (`port_rcv_data` / `port_xmit_data`) across sibling functions (`rx_out_of_buffer` remains per-function).
- **Linux `>= 7.0` Kexec Handover (`KHO_MISSING_OFF_RISK`):** Flags active RDMA hosts running Linux `>= 7.0` without `kho=off` in `/proc/cmdline` (`CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y` with `CMA=0` risks `ibv_reg_mr` `ENOMEM`).
- **NCCL & QoS preflight advisories:**
  - `CX7_PREPOST_WORK_REQUEST_HAZARD` (degrades `fabric_health`): flags `NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS=1` (fatal on ConnectX-7 HCAs).
  - `NCCL_PROTO_LL128_ROCE_RISK`: flags `NCCL_PROTO` allowing `LL128` without `^LL128` on RoCEv2/ring fabrics.
  - `NCCL_BUFFER_EXCEEDS_L2_WARNING`: warns when `nChannels * NCCL_BUFFSIZE` exceeds target GPU L2 capacity (e.g., `> 24 MiB` on unified small-L2 SoCs).
  - `PINNED_GID_INDEX_DRIFT_RISK`: warns when `NCCL_IB_GID_INDEX` / `NCCL_GID_INDEX` pins a static slot that can drift after peer reboots (prefer subnet auto-discovery).
  - `CONTROL_PLANE_WIFI_RISK`: warns when `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, or `TP_SOCKET_IFNAME` selects a wireless (`wl*`/`wlan*`/`wifi*`) interface.
  - `ROCE_TC_DSCP_MISALIGNMENT`: warns under `lossless_pfc` when `NCCL_IB_TC` is unset/0 or mismatched with `trust_mode` (e.g., use DSCP-aligned TC such as `106 = (26 << 2) | ECT(0)` for lossless PFC queues).

### Multi-Rank Collective Diagnostics (`analyze-comm`, `comm_diagnostics`)

- **`TINY_COLLECTIVE_FUSION_OPPORTUNITY` (`comm_opt`):** Flags excessive per-step tiny collectives (`<= 4 KiB` or frequent micro-collectives) and advises fusing verification, sampling, or metadata collectives into a single bucketed collective.
- **`PROXY_WAKEUP_GAP_SUSPECTED` (`comm_opt`):** Flags inter-collective idle gaps (`> 20 ms`) paired with elevated launch/host-wake tail latency, advising spin-hold window tuning (`20-200 ms`) and selective poll-busy mode during long prefill compute spans vs. futex parking during true idle.

---

## 2. Communication Roofline & Transport Verification (`comm-bench`, schema `cuda-xray-comm-bench/1`)

Measure or parse offline logs for **NCCL tests** (`nccl-allreduce`, `nccl-allgather`, `nccl-reducescatter`, `nccl-alltoall`, `nccl-broadcast`, `nccl-reduce`), **`rdma-perftest`** (`ib_write_bw`, `ib_write_lat`, `ib_read_bw`, `ib_send_bw`), **DOCA** (`doca_perftest`), and **raw `ibverbs` ring ledgers** (`ibverbs-ring`, no NCCL required). Fits the Hockney alpha-beta roofline (`alpha_us`, `beta_gbs`, `fit_r2`, `half_bw_msg_bytes`, `peak_busbw_gbs`, `line_rate_efficiency_pct`).

```bash
# Offline parse of nccl-tests output + NCCL_DEBUG=INFO log against fabric line rate
./scripts/cuda-xray comm-bench \
  --tool nccl-allreduce \
  --ranks 2 \
  --fabric-json artifacts/fabric.json \
  --nccl-log artifacts/nccl_allreduce.log \
  --out artifacts/comm_bench.json

# Offline parse of rdma-perftest or doca_perftest log
./scripts/cuda-xray comm-bench --tool ib_write_bw --perftest-log artifacts/ib_write_bw.log --fabric-json artifacts/fabric.json

# Offline parse of raw ibverbs ring ledger (cuda-xray-ibverbs-ledger/1, no NCCL required)
./scripts/cuda-xray comm-bench --tool ibverbs-ring --ledger-json artifacts/ring_ledger.json --fabric-json artifacts/fabric.json

# Fail-closed A/B comparison (rejects cross-tool, cross-collective, or cross-rank pairs with exit 2)
./scripts/cuda-xray comm-bench \
  --compare-parent artifacts/comm_parent.json \
  --compare-candidate artifacts/comm_cand.json
```

**Hard guardrails (exit `2`):**
- **TCP/Socket fallback detection:** Separates NCCL bootstrap/OOB channels from actual payload data edges. Silent fallback to `NET/Socket` fails closed (`transport_status: "socket"`, `tcp_fallback_detected: true`, exit `2`) unless `--allow-tcp` is passed explicitly.
- **No rate clipping:** Directional bandwidth exceeding 100% of verified fabric line rate is never clipped; it fails closed with `IMPOSSIBLE_DIRECTIONAL_RATE` (exit `2`).
- **Tool-family isolation:** `--compare-parent` / `--compare-candidate` rejects mixing `doca_perftest`, `rdma_perftest`, `nccl_tests`, or `ibverbs_ring` (`COMM_TOOL_MISMATCH`, exit `2`).

---

## 3. Multi-Rank Overlap, Straggler & Clock-Sync Analysis (`analyze-comm`, schema `cuda-xray-comm-analysis/1`)

Computes exact integer-nanosecond half-open `[start, end)` sweep-line interval unions and intersections (`|C intersect K| / |C|`, exposed comm `|C \ K|`) per rank with strict CUDA device/context/stream isolation, read-only SQLite ingestion (`?mode=ro`, rejecting pending WAL or dropped CUPTI records), victim vs. late-producer straggler attribution (`compute_skew` vs. `host_launch_delay`), and fail-closed cross-rank clock-sync gating.

```bash
./scripts/cuda-xray analyze-comm \
  --rank-trace rank0=artifacts/rank0.sqlite \
  --rank-trace rank1=artifacts/rank1.sqlite \
  --clock-sync-receipt artifacts/clock_sync.json \
  --max-skew-us 500 \
  --nic-counters rank0=artifacts/rank0_nic.csv \
  --nic-counters rank1=artifacts/rank1_nic.csv \
  --fabric-json artifacts/fabric.json \
  --comm-bench-json artifacts/comm_bench.json \
  --out artifacts/comm_analysis.json
```

**Clock-sync gate (`cuda-xray-clock-sync/1`):**
- Missing receipt, missing dispersion/bracket fields, backward clock steps (`step_detected: true`), pairwise uncertainty `eps_i + eps_j > max_skew_us`, or collective barrier causal inversions (`--barrier-nvtx`) set `authorized_for_dossier: false` and exit `2`.
- Rank-local overlap metrics still compute accurately; cross-rank `global_makespan_ms` and `straggler_rank` stay `null` when unverified.
- `--allow-unverified-skew` returns diagnostic exit `0`, but **never** sets `authorized_for_dossier: true`.

**Regimes (`comm_regime`):** `ROCE_FABRIC_DEGRADED`, `STRAGGLER_BOUND`, `COMM_BOUND`, `HOST_SYNC_BOUND`, `COMPUTE_OR_MEM_BOUND`, `UNVERIFIED`.

**Dossier integration:** Pass `--comm-json artifacts/comm_analysis.json --fabric-json artifacts/fabric.json` to `cuda-xray dossier` and use `--hypothesis-class comm_opt` or `topology` (also supported by `world-model add --kind`). Dossier fails closed (`BLOCK_COMM_EVIDENCE_INVALID` / `BLOCK_IDENTITY_MISMATCH`, exit `3`) on unverified comm reports, mismatched GPU UUIDs, or conflicting host ISAs.

---

## 4. Multi-Host Fleet Orchestration (`fleet`, schemas `cuda-xray-fleet/1`, `cuda-xray-fleet-plan/1`, `cuda-xray-fleet-run/1`)

Orchestrates read-only inventory (`status`, `fabric`), single-node supervised runs (`profile`, `pick`), and intra-site collective benchmarks (`comm-bench`) over hardened `ssh` (`BatchMode=yes`, `ForwardAgent=no`, `ClearAllForwardings=yes`, `ControlMaster=no`, `shell=False`).

### `fleet.json` Schema (`cuda-xray-fleet/1`)

Use RFC 5737 documentation IPs (`192.0.2.x`) or DNS names (`*.example.internal`) in templates and fixtures; never commit private/CGNAT IPs or credentials.

```json
{
  "schema": "cuda-xray-fleet/1",
  "policy": {
    "max_collective_rtt_ms": 0.5,
    "ssh_connect_timeout_s": 10,
    "command_timeout_s": 300,
    "require_reservation_clear": true,
    "allow_cross_site_collectives": false
  },
  "sites": {
    "site_a": { "interconnect_domain": "roce_tor_1" },
    "site_b": { "interconnect_domain": "roce_tor_2", "wan_rtt_ms": 18.0 }
  },
  "nodes": {
    "spark_1": {
      "site": "site_a",
      "host": "spark-1.example.internal",
      "port": 22,
      "host_isa": "aarch64",
      "chip": "gb10",
      "arch": "sm_121a",
      "device_uuid": "GPU-11111111-2222-3333-4444-555555555555",
      "cuda_xray_bin": "cuda-xray",
      "gpu_lock_path": "~/.cuda-xray/gpu.lock",
      "reservation_check_cmd": ["check-gpu-reservation", "--json"],
      "rdma_fabric": { "hca": "mlx5_0", "gid_index": 3, "link_gbps": 200 }
    },
    "spark_2": {
      "site": "site_a",
      "host": "spark-2.example.internal",
      "host_isa": "aarch64",
      "chip": "gb10",
      "arch": "sm_121a",
      "device_uuid": "GPU-22222222-3333-4444-5555-666666666666",
      "rdma_fabric": { "hca": "mlx5_0", "gid_index": 3, "link_gbps": 200 }
    }
  },
  "clusters": {
    "spark_roce_pair": {
      "site": "site_a",
      "nodes": ["spark_1", "spark_2"],
      "transport": "rocev2",
      "expected_rtt_ms": 0.05
    }
  }
}
```

### Fleet Commands & Safety Invariants

```bash
# 1. Validate fleet config fail-closed (strict ID/host allowlists, duplicate endpoint/UUID rejection)
./scripts/cuda-xray fleet validate --fleet fleet.json

# 2. Deterministic canonical plan + locality pre-gate (emits plan_sha256)
./scripts/cuda-xray fleet plan --fleet fleet.json --cluster spark_roce_pair --probed-rtt-ms 0.05

# 3. Remote read-only GPU status (strict inventory + reservation hook) and fabric probe
./scripts/cuda-xray fleet status --fleet fleet.json --site site_a --out-dir artifacts/fleet_status
./scripts/cuda-xray fleet fabric --fleet fleet.json --cluster spark_roce_pair --out-dir artifacts/fleet_fabric

# 4. Single-node supervised profile or pick (non-blocking prepare -> execute -> verified PGID cleanup)
./scripts/cuda-xray fleet profile --fleet fleet.json --node spark_1 --out artifacts/fleet_profile.json -- \
  --chip gb10 --launch-skip 10 --launch-count 20 -- ./bench_cmd
./scripts/cuda-xray fleet pick --fleet fleet.json --node spark_1 --spec diff_spec.json --diff-receipt diff_receipt.json

# 5. Intra-site collective comm-bench (concurrent launch after ordered claims; reverse rollback on denial)
./scripts/cuda-xray fleet comm-bench --fleet fleet.json --cluster spark_roce_pair --tool nccl-allreduce \
  --probed-rtt-ms 0.05 --out-dir artifacts/fleet_comm
```

- **Cross-site physics pre-gate (`CROSS_SITE_COLLECTIVE_BLOCKED`, exit `3`):** Blocks any collective whose members span sites, use non-RDMA/WAN transports (`wan`, `tcp`, `tailscale`, `overlay`), or exceed `max_collective_rtt_ms` (`expected_rtt_ms` or `--probed-rtt-ms`) before opening a single SSH connection.
- **Reservation & inventory guard:** `worker-status --strict-inventory --reservation-cmd '<json_argv>'` enforces complete GPU/process inventory and external reservation clearance (`RESERVATION_HELD` / `REMOTE_GPU_BUSY`, exit `2`).
- **Ordered claims & verified cleanup:** Every managed run executes `prepare -> execute -> cleanup` via `python3 -m cuda_xray.fleet` with non-blocking flock claims, reverse rollback on partial denial, and process-group termination proof (`QUARANTINED`, exit `2`, if cleanup cannot prove an empty process group).

### Multi-HCA Fleet Preflight, Paired Perftest Roles & Diagnostics (v0.3.1)

- **Multi-HCA `fleet fabric` coverage:** When a node declares multiple active HCAs in `rdma_fabric.hcas`, `fleet fabric` inspects all active HCAs by default instead of narrowing to only the first entry; pass explicit `--hca <hca1[,hca2]>` to narrow intentionally.
- **Paired two-host `comm-bench` & `fleet comm-bench` controls:** Use `--role <server|client>`, `--peer <host-or-ip>`, `--port <int>`, and comma-separated/repeatable `--hca` on `comm-bench` (or `--server-node`, `--port`, `--peer-map node=ip`, `--hca-map node=hca1,hca2` on `fleet comm-bench`) so paired two-host perftest runs assign distinct server/client roles, target peer IPs, and isolated ports without racing.
- **NCCL 2.28+ slash-form channels & interleaved logs:** `comm-bench` parses slash-form payload channel edges (`Channel 00/0 : 0[0] -> 1[0] [receive] via NET/IB/0`) as `NET/IB` and demuxes interleaved `NCCL INFO` / `NCCL WARN` lines that split `nccl-tests` data rows mid-line while preserving fail-closed rejection on genuinely malformed rows, `#wrong > 0`, or TCP/Socket fallback.
- **Dossier authorization honesty, policy visibility & `RLIMIT_MEMLOCK`:**
  - `comm-bench` never emits `authorized_for_dossier: true` without attached verified fabric evidence (`fabric_attached: false`, `FABRIC_REPORT_MISSING`).
  - `fabric-info` separates unprivileged unreadable QoS/ECN/switch-policy/DMA-BUF knobs (`POLICY_VISIBILITY_UNAVAILABLE`) from hard link-down or packet-drop failures while keeping dossier gating fail-closed.
  - Both `fabric-info` and `comm-bench` inspect `RLIMIT_MEMLOCK` (`memlock_soft_bytes`, `memlock_hard_bytes`, `memlock_unlimited`) and emit `LOW_MEMLOCK_LIMIT` whenever active RDMA HCAs exist and finite memlock is `< 64 MiB`.
  - When unconstrained OLS fitting yields `alpha_us < 0`, `roofline` preserves the raw value honestly, sets `alpha_physical_valid: false`, and emits `NON_PHYSICAL_NEGATIVE_INTERCEPT`.
