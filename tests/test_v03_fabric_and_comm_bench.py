"""Offline CPU-only unit & adversarial tests for v0.3.0 fabric.py.

Covers:
  - normalize_host_isa, OLS fit_alpha_beta, compute_collective_rates
  - 4-byte IB/RoCE port counter delta math, wrap recovery, boot/reset rejection,
    and impossible directional rate rejection (no clipping)
  - probe_fabric: healthy 200 GbE RoCEv2, down/down-speed link, MTU / QP path MTU
    violations, missing tools (unavailable_fields, zero fabrication), host-local
    GID & VLAN resolution, GB10 unified-coherent vs discrete nvidia_peermem/dmabuf,
    lossless PFC vs approved lossy ECN policy modes, switch_policy_verified=None
  - parse_nccl_debug_transport: Socket bootstrap + IB payload (PASS) vs IB init +
    one Socket data edge (FAIL), truncated/missing channels (unknown), unknown
    plugin, zero counter contradiction, local_only
  - parse_nccl_tests_output, parse_rdma_perftest_output (ib_write_bw/lat &
    doca_perftest), parse_ibverbs_ring_ledger (valid, failed CQE, missing
    receiver/sequence verification, stale generation, seq gaps/dupes, checksum)
  - run_comm_bench & compare_comm_benches: healthy 200 GbE, TCP fallback with
    and without --allow-tcp, degraded link (<60% / error counters), >100%
    impossible directional rate (never clipped!), COMM_TOOL_MISMATCH, injectable
    live run_fn
  - Public-repo hygiene checks on fabric.py and this test file
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from cuda_xray.fabric import (
    COMM_BENCH_SCHEMA,
    FABRIC_SCHEMA,
    IBVERBS_LEDGER_SCHEMA,
    compare_comm_benches,
    compute_collective_rates,
    compute_port_counter_delta,
    exit_code_for_comm_bench,
    exit_code_for_fabric,
    fit_alpha_beta,
    normalize_host_isa,
    parse_ibverbs_ring_ledger,
    parse_nccl_debug_transport,
    parse_nccl_tests_output,
    parse_rdma_perftest_output,
    probe_fabric,
    run_comm_bench,
)


# ---------------------------------------------------------------------------
# Reusable Offline Synthetic Fixtures (RFC 5737 192.0.2.x / *.example.internal)
# ---------------------------------------------------------------------------

HEALTHY_IBV_DEVINFO = """\
hca_id:\trocep1s0f0
\ttransport:\t\t\tInfiniBand (0)
\tport:\t1
\t\tstate:\t\t\tPORT_ACTIVE (4)
\t\tmax_mtu:\t\t4096 (5)
\t\tactive_mtu:\t\t4096 (5)
\t\tactive_width:\t\t4X (2)
\t\tactive_speed:\t\t50.0 Gbps (128)
\t\tphys_state:\t\tLINK_UP (5)
\t\tlink_layer:\t\tEthernet
"""

HEALTHY_RDMA_LINK_JSON = json.dumps([
    {
        "ifindex": 1,
        "ifname": "rocep1s0f0",
        "port": 1,
        "state": "ACTIVE",
        "physical_state": "LINK_UP",
        "netdev": "enp1s0f0np0",
    }
])

HEALTHY_IP_ADDR_JSON = json.dumps([
    {
        "ifname": "enp1s0f0np0",
        "mtu": 4200,
        "operstate": "UP",
        "addr_info": [
            {"family": "inet", "local": "192.0.2.10", "prefixlen": 24},
            {"family": "inet6", "local": "fe80::1", "prefixlen": 64},
        ],
    }
])

HEALTHY_ETHTOOL_200G = """\
Settings for enp1s0f0np0:
\tSupported link modes:   25000baseCR/Full
\t                        100000baseCR4/Full
\t                        200000baseCR4/Full
\tSpeed: 200000Mb/s
\tDuplex: Full
\tLink detected: yes
"""

HEALTHY_MLNX_QOS_PFC_ECN = """\
DCBX mode: OS controlled
Priority trust state: dscp
PFC configuration:
\tpriority    0   1   2   3   4   5   6   7
\tenabled     0   0   0   1   0   0   0   0
ECN enabled: true
"""

LOSSY_MLNX_QOS_NO_PFC = """\
DCBX mode: OS controlled
Priority trust state: dscp
PFC configuration:
\tpriority    0   1   2   3   4   5   6   7
\tenabled     0   0   0   0   0   0   0   0
ECN enabled: true
"""


def _make_sysfs_hooks(files: dict[str, str]):
    """Build deterministic read_file_fn and list_dir_fn from a virtual path dict."""
    norm_files = {k.rstrip("/"): v for k, v in files.items()}

    def read_file_fn(path: str) -> str | None:
        return norm_files.get(path.rstrip("/"))

    def list_dir_fn(path: str) -> list[str] | None:
        prefix = path.rstrip("/") + "/"
        children: set[str] = set()
        for fpath in norm_files:
            if fpath.startswith(prefix):
                rest = fpath[len(prefix):]
                first = rest.split("/", 1)[0]
                if first:
                    children.add(first)
        return sorted(children) if children else None

    return read_file_fn, list_dir_fn


def _healthy_200g_sysfs(
    *,
    hca: str = "rocep1s0f0",
    netdev: str = "enp1s0f0np0",
    gid_index: int = 3,
    state: str = "4: ACTIVE",
    rate: str = "200 Gb/sec (4X NDR)",
    active_mtu: str = "4096",
    gid_hex: str = "0000:0000:0000:0000:0000:ffff:c000:020a",
    proc_modules: str = "mlx5_core 1024 0 - Live 0x0\n",
    dmabuf: str | None = "1",
    extra_files: dict[str, str] | None = None,
) -> dict[str, str]:
    base = f"/sys/class/infiniband/{hca}/ports/1"
    files = {
        f"{base}/state": state,
        f"{base}/link_layer": "Ethernet",
        f"{base}/rate": rate,
        f"{base}/active_mtu": active_mtu,
        f"{base}/max_mtu": "4096",
        f"{base}/gids/0": "fe80:0000:0000:0000:0000:0000:0000:0001",
        f"{base}/gid_attrs/types/0": "IB/RoCE v1",
        f"{base}/gid_attrs/ndevs/0": netdev,
        f"{base}/gids/{gid_index}": gid_hex,
        f"{base}/gid_attrs/types/{gid_index}": "RoCE v2",
        f"{base}/gid_attrs/ndevs/{gid_index}": netdev,
        f"{base}/counters/port_xmit_data": "1000",
        f"{base}/counters/port_rcv_data": "1000",
        f"{base}/counters/port_rcv_errors": "0",
        "/proc/modules": proc_modules,
    }
    if dmabuf is not None:
        files["/sys/kernel/mm/dma_buf/supported"] = dmabuf
    if extra_files:
        files.update(extra_files)
    return files


def _make_run_fn(responses: dict[tuple[str, ...], tuple[int, str, str]]):
    def run_fn(cmd):
        key = tuple(cmd)
        if key in responses:
            return responses[key]
        return -1, "", f"command not mocked: {cmd}"

    return run_fn


HEALTHY_NCCL_LOG = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO Bootstrap : Using eth0:192.0.2.10<0>
node-a1.example.internal:1001:1001 [0] NCCL INFO NET/Socket : Using [0]eth0:192.0.2.10<0>
node-a1.example.internal:1001:1001 [0] NCCL INFO NET/IB : Using [0]rocep1s0f0:1/RoCE
node-a1.example.internal:1001:1001 [0] NCCL INFO Using network IB
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/02 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 01/02 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 1[0] -> 0[0] [receive] via NET/IB/0/GDRDMA
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 01 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 01 : 1[0] -> 0[0] [receive] via NET/IB/0/GDRDMA
#  Rank  0 Group  0 Pid 1001 on node-a1.example.internal device  0 [0000:01:00.0] NVIDIA GB10
#  Rank  1 Group  0 Pid 1002 on node-a2.example.internal device  0 [0000:01:00.0] NVIDIA GB10
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
        1024           256     float     sum      -1    15.10    0.07    0.07      0    14.85    0.07    0.07      0
     1048576        262144     float     sum      -1    65.20   16.08   16.08      0    62.70   16.72   16.72      0
    16777216       4194304     float     sum      -1   790.00   21.24   21.24      0   781.00   21.48   21.48      0
    67108864      16777216     float     sum      -1  3120.40   21.51   21.51      0  3080.00   21.79   21.79      0
"""


class TestHelpersAndMath(unittest.TestCase):
    def test_01_normalize_host_isa(self) -> None:
        self.assertEqual(normalize_host_isa("x86_64"), "x86_64")
        self.assertEqual(normalize_host_isa("AMD64"), "x86_64")
        self.assertEqual(normalize_host_isa("aarch64"), "aarch64")
        self.assertEqual(normalize_host_isa("arm64"), "aarch64")
        self.assertEqual(normalize_host_isa("RISCV64"), "riscv64")
        self.assertEqual(normalize_host_isa(None), "")

    def test_02_fit_alpha_beta_exact_linear_sweep(self) -> None:
        # Synthetic exact roofline: alpha=14.8 us, beta=21.9 GB/s
        alpha_true = 14.8
        beta_true = 21.9
        sizes = [1024, 16384, 262144, 4194304, 67108864]
        pts = [
            {"bytes": s, "time_us": alpha_true + s / (beta_true * 1000.0)}
            for s in sizes
        ]
        fit = fit_alpha_beta(pts)
        self.assertAlmostEqual(fit["alpha_us"], alpha_true, places=4)
        self.assertAlmostEqual(fit["beta_gbs"], beta_true, places=4)
        self.assertAlmostEqual(fit["fit_r2"], 1.0, places=6)
        self.assertEqual(fit["half_bw_msg_bytes"], round(alpha_true * beta_true * 1000.0))

    def test_03_fit_alpha_beta_edge_cases(self) -> None:
        # Single point -> all None
        single = fit_alpha_beta([{"bytes": 1024, "time_us": 10.0}])
        self.assertIsNone(single["alpha_us"])
        self.assertIsNone(single["beta_gbs"])
        self.assertIsNone(single["fit_r2"])
        self.assertIsNone(single["half_bw_msg_bytes"])
        # Non-positive slope -> beta_gbs None
        flat = fit_alpha_beta([
            {"bytes": 1024, "time_us": 20.0},
            {"bytes": 65536, "time_us": 10.0},
        ])
        self.assertIsNone(flat["beta_gbs"])
        self.assertIsNone(flat["half_bw_msg_bytes"])

    def test_04_compute_collective_rates_all_operations(self) -> None:
        # Case C10: 100 MB (decimal 100_000_000 B) in 5 ms (5000 us) -> algbw=20.0 GB/s
        r2 = compute_collective_rates("all_reduce", 2, 100_000_000, 5000.0)
        self.assertAlmostEqual(r2["algbw_gbs"], 20.0, places=6)
        self.assertAlmostEqual(r2["busbw_gbs"], 20.0, places=6)
        self.assertAlmostEqual(r2["busbw_factor"], 1.0, places=6)

        r4 = compute_collective_rates("all_reduce", 4, 100_000_000, 5000.0)
        self.assertAlmostEqual(r4["algbw_gbs"], 20.0, places=6)
        self.assertAlmostEqual(r4["busbw_gbs"], 30.0, places=6)
        self.assertAlmostEqual(r4["busbw_factor"], 1.5, places=6)

        ag4 = compute_collective_rates("all_gather", 4, 100_000_000, 5000.0)
        self.assertAlmostEqual(ag4["busbw_gbs"], 15.0, places=6)

        rs4 = compute_collective_rates("reduce_scatter", 4, 100_000_000, 5000.0)
        self.assertAlmostEqual(rs4["busbw_gbs"], 15.0, places=6)

        a2a4 = compute_collective_rates("all_to_all", 4, 100_000_000, 5000.0)
        self.assertAlmostEqual(a2a4["busbw_gbs"], 15.0, places=6)

        for op in ("broadcast", "reduce", "send_recv"):
            res = compute_collective_rates(op, 4, 100_000_000, 5000.0)
            self.assertAlmostEqual(res["busbw_gbs"], 20.0, places=6)

        with self.assertRaises(ValueError):
            compute_collective_rates("all_reduce", 1, 1024, 10.0)
        with self.assertRaises(ValueError):
            compute_collective_rates("all_reduce", True, 1024, 10.0)  # type: ignore[arg-type]

    def test_05_port_counter_delta_4byte_and_boot_reset_rejection(self) -> None:
        # Case C5: 25 million 4-byte units over 5 ms -> 100 MB -> 20.0 GB/s
        ok_res = compute_port_counter_delta(
            {"value": 1000, "boot_id": "boot-a", "reset_epoch": 1},
            {"value": 25_001_000, "boot_id": "boot-a", "reset_epoch": 1},
            unit_bytes=4,
            max_rate_gbs=25.0,
            elapsed_s=0.005,
        )
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["delta_units"], 25_000_000)
        self.assertEqual(ok_res["delta_bytes"], 100_000_000)
        self.assertAlmostEqual(ok_res["rate_gbs"], 20.0, places=6)

        # Boot-ID changed -> rejected
        boot_fail = compute_port_counter_delta(
            {"value": 1000, "boot_id": "boot-a"},
            {"value": 25_001_000, "boot_id": "boot-b"},
            unit_bytes=4,
            max_rate_gbs=25.0,
            elapsed_s=0.005,
        )
        self.assertFalse(boot_fail["ok"])
        self.assertEqual(boot_fail["reason"], "COUNTER_BOOT_ID_CHANGED")
        self.assertIsNone(boot_fail["rate_gbs"])

        # Reset epoch changed -> rejected
        reset_fail = compute_port_counter_delta(
            {"value": 1000, "reset_epoch": 1},
            {"value": 5000, "reset_epoch": 2},
            unit_bytes=4,
        )
        self.assertFalse(reset_fail["ok"])
        self.assertEqual(reset_fail["reason"], "COUNTER_RESET_DETECTED")

    def test_06_port_counter_delta_wrap_and_impossible_rate(self) -> None:
        # Unique single 32-bit wrap over 1 ms at 25 GB/s max
        wrap_ok = compute_port_counter_delta(
            {"value": (1 << 32) - 1000, "width_bits": 32},
            {"value": 500, "width_bits": 32},
            unit_bytes=4,
            max_rate_gbs=25.0,
            elapsed_s=0.001,
        )
        self.assertTrue(wrap_ok["ok"])
        self.assertTrue(wrap_ok["wrapped"])
        self.assertEqual(wrap_ok["delta_units"], 1500)
        self.assertEqual(wrap_ok["delta_bytes"], 6000)

        # Ambiguous wrap (10s window at 25 GB/s allows > 14 wraps of 32-bit 4-byte counter)
        wrap_ambig = compute_port_counter_delta(
            {"value": (1 << 32) - 1000, "width_bits": 32},
            {"value": 500, "width_bits": 32},
            unit_bytes=4,
            max_rate_gbs=25.0,
            elapsed_s=10.0,
        )
        self.assertFalse(wrap_ambig["ok"])
        self.assertEqual(wrap_ambig["reason"], "COUNTER_NEGATIVE_OR_AMBIGUOUS_WRAP")

        # Negative delta without width/bounds -> rejected
        neg_plain = compute_port_counter_delta(5000, 1000)
        self.assertFalse(neg_plain["ok"])
        self.assertEqual(neg_plain["reason"], "COUNTER_NEGATIVE_OR_AMBIGUOUS_WRAP")

        # Impossible rate (32 GB/s > 25 GB/s) -> rejected and NOT clipped!
        imp = compute_port_counter_delta(
            0,
            40_000_000,
            unit_bytes=4,
            max_rate_gbs=25.0,
            elapsed_s=0.005,
        )
        self.assertFalse(imp["ok"])
        self.assertTrue(imp["impossible_rate"])
        self.assertEqual(imp["reason"], "IMPOSSIBLE_DIRECTIONAL_RATE")
        self.assertAlmostEqual(imp["rate_gbs"], 32.0, places=4)


class TestProbeFabric(unittest.TestCase):
    def test_07_healthy_200g_rocev2_gb10_unified_memory(self) -> None:
        files = _healthy_200g_sysfs(gid_index=3, proc_modules="mlx5_core 1 0 - Live 0x0\n")
        read_fn, list_fn = _make_sysfs_hooks(files)
        run_fn = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, HEALTHY_IBV_DEVINFO, ""),
            ("rdma", "link", "show", "-j"): (0, HEALTHY_RDMA_LINK_JSON, ""),
            ("ip", "-j", "addr"): (0, HEALTHY_IP_ADDR_JSON, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
            ("mlnx_qos", "-i", "enp1s0f0np0"): (0, HEALTHY_MLNX_QOS_PFC_ECN, ""),
        })
        rep = probe_fabric(
            chip="gb10",
            require_roce=True,
            require_gdr=True,
            run_fn=run_fn,
            read_file_fn=read_fn,
            list_dir_fn=list_fn,
            env={"NCCL_GID_INDEX": "3"},
            find_library_fn=lambda name: f"/usr/lib/lib{name}.so" if name in ("nccl", "ibverbs") else None,
            host_isa="arm64",
        )
        self.assertEqual(rep["schema"], FABRIC_SCHEMA)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["exit_code"], 0)
        self.assertEqual(exit_code_for_fabric(rep), 0)
        self.assertEqual(rep["fabric_health"], "HEALTHY")
        self.assertEqual(rep["host_isa"], "aarch64")
        self.assertEqual(rep["chip"], "gb10")
        self.assertEqual(rep["memory_model"], "unified_coherent")
        self.assertEqual(rep["gpudirect_rdma"]["mode"], "unified_memory_coherent")
        self.assertTrue(rep["gpudirect_rdma"]["gdr_available"])
        self.assertTrue(any("273" in note for note in rep["gpudirect_rdma"]["notes"]))
        # Switch policy proof is never fabricated from host-local probes
        self.assertIsNone(rep["switch_policy_verified"])
        self.assertIn("switch_policy_verified", rep["unavailable_fields"])

        hca = rep["hcas"][0]
        self.assertEqual(hca["name"], "rocep1s0f0")
        self.assertEqual(hca["transport"], "RoCEv2")
        self.assertEqual(hca["active_speed_gbps"], 200.0)
        self.assertEqual(hca["max_speed_gbps"], 200.0)
        self.assertEqual(hca["theoretical_line_rate_gbs"], 25.0)
        self.assertEqual(hca["active_mtu"], 4096)
        self.assertEqual(hca["rocev2_gid_index"], 3)
        self.assertEqual(hca["ipv4"], "192.0.2.10")
        self.assertTrue(hca["pfc_enabled"])
        self.assertTrue(hca["ecn_enabled"])
        self.assertEqual(hca["degraded_reasons"], [])

    def test_08_down_link_and_down_speed_link_degraded(self) -> None:
        # Case A: Link DOWN
        files_down = _healthy_200g_sysfs(state="1: DOWN")
        r_fn, l_fn = _make_sysfs_hooks(files_down)
        run_fn = _make_run_fn({
            ("rdma", "link", "show", "-j"): (0, HEALTHY_RDMA_LINK_JSON, ""),
            ("ip", "-j", "addr"): (0, HEALTHY_IP_ADDR_JSON, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
        })
        rep_down = probe_fabric(
            run_fn=run_fn,
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={},
            find_library_fn=lambda _: None,
            host_isa="x86_64",
        )
        self.assertFalse(rep_down["ok"])
        self.assertEqual(rep_down["fabric_health"], "DEGRADED")
        self.assertEqual(rep_down["exit_code"], 2)
        self.assertTrue(any("LINK_NOT_ACTIVE" in r for r in rep_down["hcas"][0]["degraded_reasons"]))

        # Case B: Link down-speed (100 Gb/s on 200 Gb/s capable NIC)
        files_slow = _healthy_200g_sysfs(rate="100 Gb/sec (4X EDR)")
        r_fn2, l_fn2 = _make_sysfs_hooks(files_slow)
        rep_slow = probe_fabric(
            run_fn=run_fn,
            read_file_fn=r_fn2,
            list_dir_fn=l_fn2,
            env={},
            find_library_fn=lambda _: None,
            host_isa="x86_64",
        )
        self.assertFalse(rep_slow["ok"])
        self.assertEqual(rep_slow["fabric_health"], "DEGRADED")
        self.assertEqual(rep_slow["hcas"][0]["active_speed_gbps"], 100.0)
        self.assertEqual(rep_slow["hcas"][0]["max_speed_gbps"], 200.0)
        self.assertTrue(any("LINK_DOWN_SPEED" in r for r in rep_slow["hcas"][0]["degraded_reasons"]))

    def test_09_missing_tools_never_fabricates_metrics(self) -> None:
        # Minimal sysfs with NO rate, NO ibv_devinfo, NO ethtool, NO mlnx_qos, NO /proc/modules
        base = "/sys/class/infiniband/mlx5_0/ports/1"
        files = {
            f"{base}/state": "4: ACTIVE",
            f"{base}/link_layer": "Ethernet",
            f"{base}/active_mtu": "4096",
        }
        r_fn, l_fn = _make_sysfs_hooks(files)
        rep = probe_fabric(
            run_fn=lambda _cmd: (-1, "", "tool not found"),
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={},
            find_library_fn=lambda _: None,
            host_isa="x86_64",
        )
        hca = rep["hcas"][0]
        self.assertIsNone(hca["active_speed_gbps"])
        self.assertIsNone(hca["max_speed_gbps"])
        self.assertIsNone(hca["theoretical_line_rate_gbs"])
        self.assertIsNone(hca["pfc_enabled"])
        self.assertIsNone(hca["ecn_enabled"])
        self.assertIn("hca.mlx5_0.active_speed_gbps", rep["unavailable_fields"])
        self.assertIn("hca.mlx5_0.pfc_enabled", rep["unavailable_fields"])
        self.assertIn("hca.mlx5_0.ecn_enabled", rep["unavailable_fields"])
        self.assertIn("probe.ibv_devinfo", rep["unavailable_fields"])
        self.assertIsNone(rep["gpudirect_rdma"]["nvidia_peermem_loaded"])

    def test_10_discrete_gpu_nvidia_peermem_vs_dmabuf_vs_unavailable(self) -> None:
        run_fn = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, HEALTHY_IBV_DEVINFO, ""),
            ("rdma", "link", "show", "-j"): (0, HEALTHY_RDMA_LINK_JSON, ""),
            ("ip", "-j", "addr"): (0, HEALTHY_IP_ADDR_JSON, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
            ("mlnx_qos", "-i", "enp1s0f0np0"): (0, HEALTHY_MLNX_QOS_PFC_ECN, ""),
        })

        # Discrete with nvidia_peermem loaded
        f1 = _healthy_200g_sysfs(proc_modules="nvidia_peermem 16384 0 - Live 0x0\n", dmabuf="0")
        r1, l1 = _make_sysfs_hooks(f1)
        rep1 = probe_fabric(
            chip="rtx_pro_6000_blackwell_workstation",
            require_gdr=True,
            run_fn=run_fn,
            read_file_fn=r1,
            list_dir_fn=l1,
            env={},
            find_library_fn=lambda _: "/usr/lib/libibverbs.so",
            host_isa="x86_64",
        )
        self.assertTrue(rep1["ok"])
        self.assertEqual(rep1["memory_model"], "discrete")
        self.assertEqual(rep1["gpudirect_rdma"]["mode"], "nvidia_peermem")
        self.assertTrue(rep1["gpudirect_rdma"]["nvidia_peermem_loaded"])

        # Discrete without nvidia_peermem OR dmabuf -> require_gdr fails exit 2
        f2 = _healthy_200g_sysfs(proc_modules="mlx5_core 1024 0 - Live 0x0\n", dmabuf="0")
        r2, l2 = _make_sysfs_hooks(f2)
        rep2 = probe_fabric(
            chip="rtx_5090",
            require_gdr=True,
            run_fn=run_fn,
            read_file_fn=r2,
            list_dir_fn=l2,
            env={},
            find_library_fn=lambda _: "/usr/lib/libibverbs.so",
            host_isa="x86_64",
        )
        self.assertFalse(rep2["ok"])
        self.assertEqual(rep2["exit_code"], 2)
        self.assertEqual(rep2["gpudirect_rdma"]["mode"], "unavailable")
        self.assertTrue(any("REQUIRE_GDR_UNSATISFIED" in e for e in rep2["errors"]))

    def test_11_lossless_pfc_vs_lossy_ecn_policy_modes(self) -> None:
        files = _healthy_200g_sysfs()
        r_fn, l_fn = _make_sysfs_hooks(files)
        run_no_pfc = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, HEALTHY_IBV_DEVINFO, ""),
            ("rdma", "link", "show", "-j"): (0, HEALTHY_RDMA_LINK_JSON, ""),
            ("ip", "-j", "addr"): (0, HEALTHY_IP_ADDR_JSON, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
            ("mlnx_qos", "-i", "enp1s0f0np0"): (0, LOSSY_MLNX_QOS_NO_PFC, ""),
        })

        # Under lossy_ecn: PFC disabled is NOT an error!
        rep_lossy = probe_fabric(
            policy_mode="lossy_ecn",
            run_fn=run_no_pfc,
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={},
            find_library_fn=lambda _: None,
            host_isa="aarch64",
        )
        self.assertTrue(rep_lossy["ok"])
        self.assertEqual(rep_lossy["fabric_health"], "HEALTHY")
        self.assertFalse(rep_lossy["hcas"][0]["pfc_enabled"])
        self.assertTrue(rep_lossy["hcas"][0]["ecn_enabled"])
        self.assertIsNone(rep_lossy["switch_policy_verified"])

        # Under lossless_pfc: PFC disabled IS degraded!
        rep_lossless = probe_fabric(
            policy_mode="lossless_pfc",
            run_fn=run_no_pfc,
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={},
            find_library_fn=lambda _: None,
            host_isa="aarch64",
        )
        self.assertFalse(rep_lossless["ok"])
        self.assertEqual(rep_lossless["fabric_health"], "DEGRADED")
        self.assertEqual(rep_lossless["exit_code"], 2)
        self.assertIn("PFC_DISABLED_UNDER_LOSSLESS_POLICY", rep_lossless["hcas"][0]["degraded_reasons"])

    def test_12_mtu_and_qp_path_mtu_invariants(self) -> None:
        # Ethernet 1500 with verbs 4096 -> Case C3 violation!
        ip_1500 = json.dumps([
            {
                "ifname": "enp1s0f0np0",
                "mtu": 1500,
                "operstate": "UP",
                "addr_info": [{"family": "inet", "local": "192.0.2.10", "prefixlen": 24}],
            }
        ])
        files = _healthy_200g_sysfs(extra_files={
            "/sys/class/infiniband/rocep1s0f0/ports/1/qp_path_mtu": "4096",
        })
        r_fn, l_fn = _make_sysfs_hooks(files)
        run_1500 = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, HEALTHY_IBV_DEVINFO, ""),
            ("rdma", "link", "show", "-j"): (0, HEALTHY_RDMA_LINK_JSON, ""),
            ("ip", "-j", "addr"): (0, ip_1500, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
        })
        rep = probe_fabric(
            run_fn=run_1500, read_file_fn=r_fn, list_dir_fn=l_fn,
            env={}, find_library_fn=lambda _: None, host_isa="x86_64",
        )
        self.assertEqual(rep["fabric_health"], "DEGRADED")
        self.assertTrue(any("EXCEEDS_NET_MTU" in r for r in rep["hcas"][0]["degraded_reasons"]))

        # Ethernet 9000 + verbs 4096 -> valid coexistence!
        ip_9000 = json.dumps([
            {
                "ifname": "enp1s0f0np0",
                "mtu": 9000,
                "operstate": "UP",
                "addr_info": [{"family": "inet", "local": "192.0.2.10", "prefixlen": 24}],
            }
        ])
        run_9000 = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, HEALTHY_IBV_DEVINFO, ""),
            ("rdma", "link", "show", "-j"): (0, HEALTHY_RDMA_LINK_JSON, ""),
            ("ip", "-j", "addr"): (0, ip_9000, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
        })
        rep_ok = probe_fabric(
            run_fn=run_9000, read_file_fn=r_fn, list_dir_fn=l_fn,
            env={}, find_library_fn=lambda _: None, host_isa="x86_64",
        )
        self.assertTrue(rep_ok["ok"])
        self.assertEqual(rep_ok["hcas"][0]["net_mtu"], 9000)

        # qp_path_mtu > active_mtu -> degraded
        files_bad_qp = _healthy_200g_sysfs(
            active_mtu="2048",
            extra_files={"/sys/class/infiniband/rocep1s0f0/ports/1/qp_path_mtu": "4096"},
        )
        r_fn3, l_fn3 = _make_sysfs_hooks(files_bad_qp)
        rep_qp = probe_fabric(
            run_fn=run_9000, read_file_fn=r_fn3, list_dir_fn=l_fn3,
            env={}, find_library_fn=lambda _: None, host_isa="x86_64",
        )
        reasons = rep_qp["hcas"][0]["degraded_reasons"]
        self.assertTrue(any("ACTIVE_MTU_SUBOPTIMAL" in r for r in reasons))
        self.assertTrue(any("QP_PATH_MTU_EXCEEDS_ACTIVE_MTU" in r for r in reasons))

    def test_13_host_local_gid_vlan_and_text_rdma_fallback(self) -> None:
        # Host-local RoCEv2 GID at index 5 on VLAN 100 + rdma text fallback
        files = _healthy_200g_sysfs(
            netdev="enp1s0f0np0.100",
            gid_index=5,
            gid_hex="0000:0000:0000:0000:0000:ffff:c000:0214",  # 192.0.2.20
        )
        r_fn, l_fn = _make_sysfs_hooks(files)
        ip_vlan = json.dumps([
            {
                "ifname": "enp1s0f0np0.100",
                "mtu": 4200,
                "operstate": "UP",
                "linkinfo": {"info_kind": "vlan", "info_data": {"id": 100}},
                "addr_info": [{"family": "inet", "local": "192.0.2.20", "prefixlen": 24}],
            }
        ])
        run_fn = _make_run_fn({
            ("rdma", "link", "show", "-j"): (1, "", "json unsupported"),
            ("rdma", "link", "show"): (0, "link rocep1s0f0/1 state ACTIVE physical_state LINK_UP netdev enp1s0f0np0.100\n", ""),
            ("ip", "-j", "addr"): (0, ip_vlan, ""),
            ("ethtool", "enp1s0f0np0.100"): (0, HEALTHY_ETHTOOL_200G, ""),
        })
        rep = probe_fabric(
            run_fn=run_fn, read_file_fn=r_fn, list_dir_fn=l_fn,
            env={"NCCL_GID_INDEX": "5"},
            find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertTrue(rep["ok"])
        hca = rep["hcas"][0]
        self.assertEqual(hca["rocev2_gid_index"], 5)
        self.assertEqual(hca["ipv4"], "192.0.2.20")
        self.assertEqual(hca["vlan"], 100)

        # Pointing NCCL_GID_INDEX at index 0 (RoCE v1) -> degraded!
        rep_bad_gid = probe_fabric(
            run_fn=run_fn, read_file_fn=r_fn, list_dir_fn=l_fn,
            env={"NCCL_GID_INDEX": "0"},
            find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertEqual(rep_bad_gid["fabric_health"], "DEGRADED")
        self.assertTrue(any("NCCL_GID_INDEX_NOT_ROCEV2" in r for r in rep_bad_gid["hcas"][0]["degraded_reasons"]))

    def test_14_require_roce_fails_when_tcp_forced_or_unavailable(self) -> None:
        files = _healthy_200g_sysfs()
        r_fn, l_fn = _make_sysfs_hooks(files)
        run_fn = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, HEALTHY_IBV_DEVINFO, ""),
            ("rdma", "link", "show", "-j"): (0, HEALTHY_RDMA_LINK_JSON, ""),
            ("ip", "-j", "addr"): (0, HEALTHY_IP_ADDR_JSON, ""),
        })
        rep = probe_fabric(
            require_roce=True,
            run_fn=run_fn, read_file_fn=r_fn, list_dir_fn=l_fn,
            env={"NCCL_IB_DISABLE": "1"},
            find_library_fn=lambda _: None, host_isa="x86_64",
        )
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["exit_code"], 2)
        self.assertTrue(rep["nccl"]["tcp_fallback_risk"])
        self.assertTrue(any("REQUIRE_ROCE_UNSATISFIED" in e for e in rep["errors"]))

        # No HCAs at all -> UNAVAILABLE
        rep_none = probe_fabric(
            require_roce=True,
            run_fn=lambda _: (-1, "", "none"),
            read_file_fn=lambda _: None,
            list_dir_fn=lambda _: None,
            env={}, find_library_fn=lambda _: None, host_isa="x86_64",
        )
        self.assertEqual(rep_none["fabric_health"], "UNAVAILABLE")
        self.assertEqual(rep_none["exit_code"], 2)


class TestTransportAndLogParsers(unittest.TestCase):
    def test_15_nccl_socket_bootstrap_with_ib_payload_passes(self) -> None:
        # Case C1a: Socket bootstrap + ALL IB payload channels + positive counter delta -> rdma_verified
        parsed = parse_nccl_debug_transport(
            HEALTHY_NCCL_LOG,
            counter_deltas={"valid": True, "tx_bytes": 67_108_864, "rx_bytes": 67_108_864},
        )
        self.assertEqual(parsed["transport_status"], "rdma_verified")
        self.assertFalse(parsed["tcp_fallback_detected"])
        self.assertTrue(parsed["gdr_verified"])
        self.assertTrue(parsed["edge_coverage"]["complete"])
        self.assertEqual(parsed["edge_coverage"]["rdma_edges"], 4)
        self.assertEqual(parsed["edge_coverage"]["socket_edges"], 0)
        self.assertTrue(len(parsed["bootstrap_transports"]) >= 2)

    def test_16_nccl_ib_init_with_one_socket_data_edge_fails(self) -> None:
        # Case C1b: IB init + Channel 00 IB + ONE Channel 01 Socket payload edge -> mixed + tcp_fallback
        mixed_log = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO NET/IB : Using [0]rocep1s0f0:1/RoCE
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/02 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 01/02 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 01 : 0[0] -> 1[0] [send] via NET/Socket/0
"""
        parsed = parse_nccl_debug_transport(mixed_log)
        self.assertEqual(parsed["transport_status"], "mixed")
        self.assertTrue(parsed["tcp_fallback_detected"])
        self.assertEqual(parsed["edge_coverage"]["rdma_edges"], 1)
        self.assertEqual(parsed["edge_coverage"]["socket_edges"], 1)

    def test_17_nccl_missing_channel_truncated_and_zero_counter_return_unknown(self) -> None:
        # Case C2: Missing channel 01 from Channel 00/02
        missing_ch_log = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/02 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA
"""
        p_miss = parse_nccl_debug_transport(missing_ch_log)
        self.assertEqual(p_miss["transport_status"], "unknown")
        self.assertEqual(p_miss["missing_channels"], [1])

        # Discovery-only log (no payload edges) -> never guesses RDMA!
        discovery_only = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO NET/IB : Using [0]rocep1s0f0:1/RoCE
node-a1.example.internal:1001:1001 [0] NCCL INFO Using network IB
"""
        p_disc = parse_nccl_debug_transport(discovery_only)
        self.assertEqual(p_disc["transport_status"], "unknown")

        # Zero port counter delta contradicts IB edges -> unknown
        p_zero = parse_nccl_debug_transport(
            HEALTHY_NCCL_LOG,
            counter_deltas={"valid": True, "tx_bytes": 0, "rx_bytes": 0},
        )
        self.assertEqual(p_zero["transport_status"], "unknown")
        self.assertFalse(p_zero["counter_corroborated"])

        # Unknown network plugin -> unknown
        unk_plugin = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO Using network CustomVendorNet
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/01 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/CustomVendorNet/0
"""
        p_unk = parse_nccl_debug_transport(unk_plugin)
        self.assertEqual(p_unk["transport_status"], "unknown")

    def test_18_nccl_local_only_p2p_shm(self) -> None:
        local_log = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/01 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] via P2P/IPC
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 1[0] -> 0[0] via SHM/direct/direct
"""
        parsed = parse_nccl_debug_transport(local_log)
        self.assertEqual(parsed["transport_status"], "local_only")
        self.assertFalse(parsed["tcp_fallback_detected"])

    def test_19_parse_nccl_tests_output(self) -> None:
        pts = parse_nccl_tests_output(HEALTHY_NCCL_LOG, collective="all_reduce")
        self.assertEqual(len(pts), 4)
        self.assertEqual(pts[-1]["bytes"], 67108864)
        self.assertAlmostEqual(pts[-1]["time_us"], 3080.0)
        self.assertAlmostEqual(pts[-1]["busbw_gbs"], 21.79)
        self.assertTrue(pts[-1]["in_place"])
        self.assertEqual(pts[-1]["wrong_count"], 0)
        self.assertAlmostEqual(pts[-1]["out_of_place"]["busbw_gbs"], 21.51)

    def test_20_parse_rdma_perftest_ib_write_bw_and_lat(self) -> None:
        ib_bw_log = """\
---------------------------------------------------------------------------------------
                    RDMA_Write_BW Test
 Dual-port       : OFF          Device         : rocep1s0f0
---------------------------------------------------------------------------------------
 #bytes     #iterations    BW peak[MB/sec]    BW average[MB/sec]   MsgRate[Mpps]
 65536      5000           23500.00           23200.00             0.354004
 1048576    5000           24200.00           24000.00             0.022888
 16777216   1000           24300.00           24100.00             0.001436
---------------------------------------------------------------------------------------
"""
        pts = parse_rdma_perftest_output(ib_bw_log, mode="bw")
        self.assertEqual(len(pts), 3)
        self.assertEqual(pts[0]["tool_family"], "rdma_perftest")
        self.assertAlmostEqual(pts[-1]["busbw_gbs"], 24.1, places=4)
        self.assertGreater(pts[-1]["time_us"], 0.0)

        ib_lat_log = """\
---------------------------------------------------------------------------------------
                    RDMA_Write_Lat Test
---------------------------------------------------------------------------------------
 #bytes #iterations    t_min[usec]    t_max[usec]  t_typical[usec]    t_avg[usec]    t_stdev[usec]   99% percentile[usec]   99.9% percentile[usec]
 8       1000          1.42           4.10         1.50              1.54           0.18            1.88                   2.31
 64      1000          1.50           4.50         1.60              1.62           0.20            1.95                   2.40
"""
        lpts = parse_rdma_perftest_output(ib_lat_log, mode="lat")
        self.assertEqual(len(lpts), 2)
        self.assertEqual(lpts[0]["tool_family"], "rdma_perftest")
        self.assertAlmostEqual(lpts[0]["t_avg_us"], 1.54)
        self.assertAlmostEqual(lpts[0]["p99_us"], 1.88)

    def test_21_parse_doca_perftest_text_and_json(self) -> None:
        doca_txt = """\
DOCA Perftest (doca_perftest) - RDMA Write BW
 #bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]
 1048576    2000           192.00             188.00               0.0224
 16777216   500            195.00             192.00               0.0014
"""
        pts = parse_rdma_perftest_output(doca_txt, mode="bw")
        self.assertEqual(len(pts), 2)
        self.assertEqual(pts[0]["tool_family"], "doca_perftest")
        # 192 Gb/sec == 24.0 decimal GB/s
        self.assertAlmostEqual(pts[-1]["busbw_gbs"], 24.0, places=4)

        doca_json = json.dumps({
            "tool": "doca_perftest",
            "results": [
                {"bytes": 1048576, "iterations": 1000, "bw_gbps": 184.0},
                {"bytes": 16777216, "iterations": 500, "bw_gbps": 192.0},
            ],
        })
        jpts = parse_rdma_perftest_output(doca_json, mode="bw")
        self.assertEqual(len(jpts), 2)
        self.assertEqual(jpts[0]["tool_family"], "doca_perftest")
        self.assertAlmostEqual(jpts[-1]["busbw_gbs"], 24.0, places=4)


class TestIbverbsRingLedger(unittest.TestCase):
    def _valid_ledger(self) -> dict:
        return {
            "schema": IBVERBS_LEDGER_SCHEMA,
            "ranks": 2,
            "collective": "all_reduce",
            "qp_generation": 1,
            "operations": [
                {
                    "step": 0,
                    "rank": 0,
                    "peer": 1,
                    "opcode": "RDMA_WRITE_WITH_IMM",
                    "wr_seq": 0,
                    "qp_generation": 1,
                    "payload_bytes": 1048576,
                    "time_us": 60.0,
                    "completion_status": "IBV_WC_SUCCESS",
                    "receiver_verified": True,
                    "receiver_wr_seq": 0,
                    "checksum_ok": True,
                },
                {
                    "step": 0,
                    "rank": 1,
                    "peer": 0,
                    "opcode": "RDMA_WRITE_WITH_IMM",
                    "wr_seq": 0,
                    "qp_generation": 1,
                    "payload_bytes": 1048576,
                    "time_us": 62.0,
                    "completion_status": "IBV_WC_SUCCESS",
                    "receiver_verified": True,
                    "receiver_wr_seq": 0,
                    "checksum_ok": True,
                },
                {
                    "step": 1,
                    "rank": 0,
                    "peer": 1,
                    "opcode": "RDMA_WRITE_WITH_IMM",
                    "wr_seq": 1,
                    "qp_generation": 1,
                    "payload_bytes": 16777216,
                    "time_us": 760.0,
                    "completion_status": "IBV_WC_SUCCESS",
                    "receiver_verified": True,
                    "receiver_wr_seq": 1,
                    "checksum_ok": True,
                },
                {
                    "step": 1,
                    "rank": 1,
                    "peer": 0,
                    "opcode": "RDMA_WRITE_WITH_IMM",
                    "wr_seq": 1,
                    "qp_generation": 1,
                    "payload_bytes": 16777216,
                    "time_us": 770.0,
                    "completion_status": "IBV_WC_SUCCESS",
                    "receiver_verified": True,
                    "receiver_wr_seq": 1,
                    "checksum_ok": True,
                },
            ],
        }

    def test_22_ibverbs_ring_ledger_valid_without_nccl(self) -> None:
        # Case C6: valid raw ibverbs ring ledger works without any NCCL logs
        res = parse_ibverbs_ring_ledger(self._valid_ledger())
        self.assertTrue(res["ok"])
        self.assertEqual(res["tool_family"], "ibverbs_ring")
        self.assertEqual(res["transport_status"], "rdma_verified")
        self.assertEqual(res["verified_operations"], 4)
        self.assertEqual(len(res["points"]), 2)
        self.assertAlmostEqual(res["points"][1]["busbw_gbs"], 16777216 / (770.0 * 1000.0), places=4)

    def test_23_ibverbs_ring_ledger_missing_receiver_sequence_fails(self) -> None:
        # Case C6: remove receiver_wr_seq on one op -> rejected!
        bad_seq = self._valid_ledger()
        del bad_seq["operations"][1]["receiver_wr_seq"]
        res = parse_ibverbs_ring_ledger(bad_seq)
        self.assertFalse(res["ok"])
        self.assertEqual(res["transport_status"], "unknown")
        self.assertIn("IBVERBS_RECEIVER_SEQ_MISMATCH", res["codes"])

        # receiver_verified=False -> rejected!
        bad_unver = self._valid_ledger()
        bad_unver["operations"][0]["receiver_verified"] = False
        res2 = parse_ibverbs_ring_ledger(bad_unver)
        self.assertFalse(res2["ok"])
        self.assertIn("IBVERBS_RECEIVER_UNVERIFIED", res2["codes"])

    def test_24_ibverbs_ring_ledger_failed_cqe_and_stale_generation(self) -> None:
        # Failed CQE -> rejected!
        bad_cqe = self._valid_ledger()
        bad_cqe["operations"][2]["completion_status"] = "IBV_WC_RETRY_EXC_ERR"
        res_cqe = parse_ibverbs_ring_ledger(bad_cqe)
        self.assertFalse(res_cqe["ok"])
        self.assertIn("IBVERBS_FAILED_CQE", res_cqe["codes"])

        # Stale QP generation -> rejected!
        bad_gen = self._valid_ledger()
        bad_gen["operations"][3]["qp_generation"] = 0
        res_gen = parse_ibverbs_ring_ledger(bad_gen)
        self.assertFalse(res_gen["ok"])
        self.assertIn("IBVERBS_STALE_GENERATION", res_gen["codes"])

        # Sequence gap -> rejected!
        bad_gap = self._valid_ledger()
        bad_gap["operations"][2]["wr_seq"] = 5
        bad_gap["operations"][2]["receiver_wr_seq"] = 5
        res_gap = parse_ibverbs_ring_ledger(bad_gap)
        self.assertFalse(res_gap["ok"])
        self.assertIn("IBVERBS_WR_SEQ_GAP", res_gap["codes"])

        # Failed checksum -> rejected!
        bad_chk = self._valid_ledger()
        bad_chk["operations"][0]["checksum_ok"] = False
        res_chk = parse_ibverbs_ring_ledger(bad_chk)
        self.assertFalse(res_chk["ok"])
        self.assertIn("IBVERBS_CHECKSUM_FAILED", res_chk["codes"])


class TestRunCommBenchAndComparison(unittest.TestCase):
    def _healthy_fabric_200g(self) -> dict:
        return {
            "schema": FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [
                {
                    "name": "rocep1s0f0",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "netdev": "enp1s0f0np0",
                }
            ],
            "nccl": {"tcp_fallback_risk": False},
        }

    def test_25_comm_bench_healthy_nccl_allreduce_roofline(self) -> None:
        res = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=self._healthy_fabric_200g(),
            ranks=2,
            nccl_log_text=HEALTHY_NCCL_LOG,
            counter_before={"boot_id": "b1", "port_xmit_data": 1000, "port_rcv_errors": 0},
            counter_after={"boot_id": "b1", "port_xmit_data": 16_778_216, "port_rcv_errors": 0},
            elapsed_s=0.0031,
        )
        self.assertEqual(res["schema"], COMM_BENCH_SCHEMA)
        self.assertTrue(res["ok"])
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(exit_code_for_comm_bench(res), 0)
        self.assertEqual(res["tool_family"], "nccl_tests")
        self.assertEqual(res["transport_status"], "rdma_verified")
        self.assertTrue(res["authorized_for_dossier"])
        self.assertFalse(res["diagnostics"]["tcp_fallback_detected"])
        self.assertFalse(res["diagnostics"]["impossible_rate_detected"])
        self.assertAlmostEqual(res["roofline"]["fabric_line_rate_gbs"], 25.0)
        self.assertAlmostEqual(res["roofline"]["peak_busbw_gbs"], 21.79)
        self.assertAlmostEqual(res["roofline"]["line_rate_efficiency_pct"], 87.16, places=2)
        self.assertGreater(res["roofline"]["fit_r2"], 0.99)

    def test_26_comm_bench_tcp_fallback_strict_and_allow_tcp(self) -> None:
        socket_log = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/01 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/Socket/0
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
     1048576        262144     float     sum      -1   920.00    1.14    1.14      0   910.00    1.15    1.15      0
    16777216       4194304     float     sum      -1 14200.00    1.18    1.18      0 14000.00    1.20    1.20      0
"""
        strict = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=self._healthy_fabric_200g(),
            ranks=2,
            nccl_log_text=socket_log,
            allow_tcp=False,
        )
        self.assertFalse(strict["ok"])
        self.assertEqual(strict["exit_code"], 2)
        self.assertTrue(strict["diagnostics"]["tcp_fallback_detected"])
        self.assertIn("TCP_FALLBACK_DETECTED", strict["diagnostics"]["codes"])
        self.assertFalse(strict["authorized_for_dossier"])

        allowed = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=self._healthy_fabric_200g(),
            ranks=2,
            nccl_log_text=socket_log,
            allow_tcp=True,
        )
        self.assertTrue(allowed["ok"])
        self.assertEqual(allowed["exit_code"], 0)
        self.assertTrue(allowed["degraded"])
        self.assertFalse(allowed["authorized_for_dossier"])
        self.assertIn("TCP_FALLBACK_DETECTED", allowed["diagnostics"]["codes"])

    def test_27_comm_bench_impossible_directional_rate_never_clipped(self) -> None:
        # 30.0 GB/s on 25.0 GB/s 200 GbE link -> 120.0% efficiency, NEVER clipped to 100%!
        impossible_log = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/01 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
     1048576        262144     float     sum      -1    40.00   26.21   26.21      0    39.00   26.89   26.89      0
   100000000      25000000     float     sum      -1  5000.00   20.00   30.00      0  5000.00   20.00   30.00      0
"""
        res = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=self._healthy_fabric_200g(),
            ranks=4,
            nccl_log_text=impossible_log,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["exit_code"], 2)
        self.assertTrue(res["diagnostics"]["impossible_rate_detected"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res["diagnostics"]["codes"])
        # Must NOT clip to 100.0!
        self.assertAlmostEqual(res["roofline"]["line_rate_efficiency_pct"], 120.0, places=2)
        self.assertFalse(res["authorized_for_dossier"])

    def test_28_comm_bench_degraded_efficiency_and_error_counters(self) -> None:
        # 10.0 GB/s on 25.0 GB/s link (40% < 60% at >= 16 MiB) -> ROCE_FABRIC_DEGRADED
        slow_log = """\
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/01 :    0   1
node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
     1048576        262144     float     sum      -1   120.00    8.74    8.74      0   118.00    8.89    8.89      0
    16777216       4194304     float     sum      -1  1700.00    9.87    9.87      0  1677.72   10.00   10.00      0
"""
        res_slow = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=self._healthy_fabric_200g(),
            ranks=2,
            nccl_log_text=slow_log,
        )
        self.assertFalse(res_slow["ok"])
        self.assertEqual(res_slow["exit_code"], 2)
        self.assertTrue(res_slow["diagnostics"]["degraded_link_detected"])
        self.assertIn("ROCE_FABRIC_DEGRADED", res_slow["diagnostics"]["codes"])

        # Nonzero port_rcv_errors counter delta on otherwise fast run -> ROCE_FABRIC_DEGRADED
        res_err = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=self._healthy_fabric_200g(),
            ranks=2,
            nccl_log_text=HEALTHY_NCCL_LOG,
            counter_before={"boot_id": "b1", "port_xmit_data": 1000, "port_rcv_errors": 0},
            counter_after={"boot_id": "b1", "port_xmit_data": 16_778_216, "port_rcv_errors": 3},
            elapsed_s=0.0031,
        )
        self.assertFalse(res_err["ok"])
        self.assertEqual(res_err["exit_code"], 2)
        self.assertTrue(res_err["diagnostics"]["degraded_link_detected"])
        self.assertIn("ROCE_ERROR_COUNTERS_NONZERO", res_err["diagnostics"]["codes"])

    def test_29_compare_comm_benches_rejects_doca_vs_ib_write_bw_mismatch(self) -> None:
        ib_log = """\
                    RDMA_Write_BW Test
 #bytes     #iterations    BW peak[MB/sec]    BW average[MB/sec]   MsgRate[Mpps]
 1048576    2000           23200.00           23000.00             0.022
 16777216   500            23800.00           23500.00             0.0014
"""
        doca_log = """\
DOCA Perftest (doca_perftest) - RDMA Write BW
 #bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]
 1048576    2000           188.00             184.00               0.022
 16777216   500            194.00             192.00               0.0014
"""
        b_ib = run_comm_bench(
            tool="ib-write-bw",
            fabric_info=self._healthy_fabric_200g(),
            perftest_log_text=ib_log,
        )
        b_doca = run_comm_bench(
            tool="doca-perftest",
            fabric_info=self._healthy_fabric_200g(),
            perftest_log_text=doca_log,
        )
        self.assertTrue(b_ib["ok"])
        self.assertTrue(b_doca["ok"])
        self.assertEqual(b_ib["tool_family"], "rdma_perftest")
        self.assertEqual(b_doca["tool_family"], "doca_perftest")

        cmp_mismatch = compare_comm_benches(b_ib, b_doca)
        self.assertFalse(cmp_mismatch["ok"])
        self.assertFalse(cmp_mismatch["comparable"])
        self.assertEqual(cmp_mismatch["code"], "COMM_TOOL_MISMATCH")
        self.assertEqual(cmp_mismatch["exit_code"], 2)

        # Also passing doca log under tool="ib-write-bw" flags COMM_TOOL_MISMATCH directly
        b_wrong_tool = run_comm_bench(
            tool="ib-write-bw",
            fabric_info=self._healthy_fabric_200g(),
            perftest_log_text=doca_log,
        )
        self.assertFalse(b_wrong_tool["ok"])
        self.assertEqual(b_wrong_tool["exit_code"], 2)
        self.assertIn("COMM_TOOL_MISMATCH", b_wrong_tool["diagnostics"]["codes"])

    def test_30_compare_comm_benches_valid_same_family(self) -> None:
        ib_parent = """\
                    RDMA_Write_BW Test
 #bytes     #iterations    BW peak[MB/sec]    BW average[MB/sec]   MsgRate[Mpps]
 1048576    2000           20500.00           20000.00             0.019
 16777216   500            21500.00           21000.00             0.0012
"""
        ib_cand = """\
                    RDMA_Write_BW Test
 #bytes     #iterations    BW peak[MB/sec]    BW average[MB/sec]   MsgRate[Mpps]
 1048576    2000           22500.00           22000.00             0.021
 16777216   500            24000.00           23520.00             0.0014
"""
        p = run_comm_bench(tool="ib-write-bw", fabric_info=self._healthy_fabric_200g(), perftest_log_text=ib_parent)
        c = run_comm_bench(tool="ib-write-bw", fabric_info=self._healthy_fabric_200g(), perftest_log_text=ib_cand)
        cmp_ok = compare_comm_benches(p, c)
        self.assertTrue(cmp_ok["ok"])
        self.assertTrue(cmp_ok["comparable"])
        self.assertEqual(cmp_ok["exit_code"], 0)
        self.assertAlmostEqual(cmp_ok["peak_busbw_ratio"], 23.52 / 21.0, places=4)
        self.assertEqual(len(cmp_ok["per_size_deltas"]), 2)

    def test_31_comm_bench_ibverbs_ring_ledger_end_to_end(self) -> None:
        ledger = TestIbverbsRingLedger()._valid_ledger()
        res = run_comm_bench(
            tool="ibverbs-ring",
            fabric_info=self._healthy_fabric_200g(),
            ledger_obj=ledger,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["tool_family"], "ibverbs_ring")
        self.assertEqual(res["transport_status"], "rdma_verified")
        self.assertTrue(res["authorized_for_dossier"])
        self.assertIsNotNone(res["roofline"]["beta_gbs"])

        # Corrupt one CQE -> fails closed with exit 2
        ledger["operations"][0]["completion_status"] = "IBV_WC_WR_FLUSH_ERR"
        res_bad = run_comm_bench(
            tool="ibverbs-ring",
            fabric_info=self._healthy_fabric_200g(),
            ledger_obj=ledger,
        )
        self.assertFalse(res_bad["ok"])
        self.assertEqual(res_bad["exit_code"], 2)
        self.assertIn("IBVERBS_FAILED_CQE", res_bad["diagnostics"]["codes"])

    def test_32_comm_bench_injectable_live_run_fn_and_missing_fabric_info(self) -> None:
        captured_cmds: list[list[str]] = []

        def fake_run(cmd):
            captured_cmds.append(list(cmd))
            return 0, HEALTHY_NCCL_LOG, ""

        res = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=None,  # Unknown line rate -> must record unavailable_fields, zero fabrication
            min_bytes=1024,
            max_bytes=67108864,
            iters=10,
            warmup=2,
            ranks=2,
            launcher_cmd=["mpirun", "-np", "2"],
            run_fn=fake_run,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(captured_cmds[0][:3], ["mpirun", "-np", "2"])
        self.assertIn("all_reduce_perf", captured_cmds[0])
        self.assertIsNone(res["roofline"]["fabric_line_rate_gbs"])
        self.assertIsNone(res["roofline"]["line_rate_efficiency_pct"])
        self.assertIn("roofline.fabric_line_rate_gbs", res["unavailable_fields"])

    def test_33_public_repo_hygiene_in_fabric_and_tests(self) -> None:
        root = Path(__file__).resolve().parents[1]
        targets = [
            root / "src" / "cuda_xray" / "fabric.py",
            Path(__file__).resolve(),
        ]
        # Build forbidden regex patterns programmatically so the test itself does not embed literals
        forbidden = [
            re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),  # CGNAT
            re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"),  # RFC1918
            re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),  # RFC1918
            re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"),  # RFC1918
            re.compile(r"/ho" + r"me/[a-zA-Z0-9._-]+/"),  # personal home paths
        ]
        for path in targets:
            text = path.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(
                    pat.search(text),
                    f"Public repo hygiene violation ({pat.pattern}) found in {path.name}",
                )

    def test_34_counter_unit_mismatch_foreign_traffic_and_nccl_wrong_count(self) -> None:
        # Unit mismatch (4-byte vs octets) and foreign_traffic rejected
        u_mm = compute_port_counter_delta(
            {"value": 100, "units": "4byte"},
            {"value": 200, "units": "octets"},
        )
        self.assertFalse(u_mm["ok"])
        self.assertEqual(u_mm["reason"], "COUNTER_UNIT_MISMATCH")

        ft = compute_port_counter_delta(
            {"value": 100, "foreign_traffic": True},
            {"value": 200},
        )
        self.assertFalse(ft["ok"])
        self.assertEqual(ft["reason"], "COUNTER_FOREIGN_TRAFFIC")

        # nccl-tests #wrong > 0 fails closed with exit 2
        wrong_log = HEALTHY_NCCL_LOG.replace("3080.00   21.79   21.79      0", "3080.00   21.79   21.79      1")
        res = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=self._healthy_fabric_200g(),
            ranks=2,
            nccl_log_text=wrong_log,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["exit_code"], 2)
        self.assertIn("COLLECTIVE_VERIFICATION_WRONG", res["diagnostics"]["codes"])

    def test_35_strict_json_serialization_and_ledger_mr_key_guard(self) -> None:
        # Verify strict JSON (allow_nan=False) for fabric and comm_bench reports
        files = _healthy_200g_sysfs(extra_files={
            "/sys/class/net/enp1s0f0np0/ecn/roce_np/enable/3": "1",
        })
        r_fn, l_fn = _make_sysfs_hooks(files)
        run_fn = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, HEALTHY_IBV_DEVINFO, ""),
            ("rdma", "link", "show", "-j"): (0, HEALTHY_RDMA_LINK_JSON, ""),
            ("ip", "-j", "addr"): (0, HEALTHY_IP_ADDR_JSON, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
        })
        fab = probe_fabric(
            chip="gb10",
            hca_filter="rocep1s0f0",
            policy_mode="lossy_ecn",
            run_fn=run_fn, read_file_fn=r_fn, list_dir_fn=l_fn,
            env={}, find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertTrue(fab["ok"])
        self.assertTrue(fab["hcas"][0]["ecn_enabled"])
        dumped_fab = json.dumps(fab, allow_nan=False, sort_keys=True)
        self.assertIn(FABRIC_SCHEMA, dumped_fab)

        bench = run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=fab,
            ranks=2,
            nccl_log_text=HEALTHY_NCCL_LOG,
        )
        dumped_bench = json.dumps(bench, allow_nan=False, sort_keys=True)
        self.assertIn(COMM_BENCH_SCHEMA, dumped_bench)

        # Raw ibverbs ledger with leaked rkey rejected
        leaked = TestIbverbsRingLedger()._valid_ledger()
        leaked["operations"][0]["rkey"] = "0xdeadbeef"
        res_leak = parse_ibverbs_ring_ledger(leaked)
        self.assertFalse(res_leak["ok"])
        self.assertIn("IBVERBS_UNREDACTED_MR_FIELDS", res_leak["codes"])

    def test_36_p0_1_live_run_fn_verification_parity_with_offline(self) -> None:
        fab = self._healthy_fabric_200g()
        # 1. Live run_fn returning nccl-tests with #wrong = 1 must match offline rejection
        wrong_ip = HEALTHY_NCCL_LOG.rstrip()[:-1] + "1"
        res_offline = run_comm_bench(tool="nccl-allreduce", fabric_info=fab, nccl_log_text=wrong_ip)
        res_live = run_comm_bench(tool="nccl-allreduce", fabric_info=fab, run_fn=lambda _argv: (0, wrong_ip, ""))
        for r in (res_offline, res_live):
            self.assertFalse(r["ok"])
            self.assertEqual(r["exit_code"], 2)
            self.assertFalse(r["authorized_for_dossier"])
            self.assertIn("COLLECTIVE_VERIFICATION_WRONG", r["diagnostics"]["codes"])

        # 2. Out-of-place #wrong = 1 in live run_fn also fails closed
        wrong_oop = HEALTHY_NCCL_LOG.replace(
            "3120.40   21.51   21.51      0", "3120.40   21.51   21.51      2"
        )
        res_oop_live = run_comm_bench(tool="nccl-allreduce", fabric_info=fab, run_fn=lambda _argv: (0, wrong_oop, ""))
        self.assertFalse(res_oop_live["ok"])
        self.assertEqual(res_oop_live["exit_code"], 2)
        self.assertFalse(res_oop_live["authorized_for_dossier"])
        self.assertIn("COLLECTIVE_VERIFICATION_WRONG", res_oop_live["diagnostics"]["codes"])

        # 3. Live run_fn emitting DOCA output under ib-write-bw fails with COMM_TOOL_MISMATCH
        doca_log = (
            "DOCA Perftest (doca_perftest) - RDMA Write BW\n"
            " #bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]\n"
            " 16777216   500            194.00             192.00               0.0014\n"
        )
        res_doca_live = run_comm_bench(tool="ib-write-bw", fabric_info=fab, run_fn=lambda _argv: (0, doca_log, ""))
        self.assertFalse(res_doca_live["ok"])
        self.assertEqual(res_doca_live["exit_code"], 2)
        self.assertFalse(res_doca_live["authorized_for_dossier"])
        self.assertIn("COMM_TOOL_MISMATCH", res_doca_live["diagnostics"]["codes"])

        # 4. Live perftest with UNAVAILABLE fabric stays unverified (same as offline)
        ib_log = (
            "RDMA_Write_BW Test\n"
            "#bytes  #iterations  BW peak[MB/sec]   BW average[MB/sec]  MsgRate[Mpps]\n"
            "16777216  1000  24300.00  24100.00   0.001436\n"
        )
        unavail_fab = {**fab, "fabric_health": "UNAVAILABLE"}
        res_unavail = run_comm_bench(tool="ib-write-bw", fabric_info=unavail_fab, run_fn=lambda _argv: (0, ib_log, ""))
        self.assertEqual(res_unavail["transport_status"], "unknown")
        self.assertFalse(res_unavail["authorized_for_dossier"])

    def test_37_p0_2_impossible_rate_checked_across_all_series_and_fields(self) -> None:
        fab = self._healthy_fabric_200g()  # 25.0 GB/s line rate

        # 1. adversarial P0-2 exact case: out-of-place 32.00 GB/s (128%) masked behind in-place 21.79 GB/s
        oop_impossible = HEALTHY_NCCL_LOG.replace("3120.40   21.51   21.51", "2097.15   32.00   32.00")
        r_oop = run_comm_bench(tool="nccl-allreduce", fabric_info=fab, nccl_log_text=oop_impossible)
        self.assertFalse(r_oop["ok"])
        self.assertEqual(r_oop["exit_code"], 2)
        self.assertFalse(r_oop["authorized_for_dossier"])
        self.assertTrue(r_oop["diagnostics"]["impossible_rate_detected"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", r_oop["diagnostics"]["codes"])
        self.assertAlmostEqual(r_oop["roofline"]["peak_busbw_gbs"], 32.0, places=2)
        self.assertAlmostEqual(r_oop["roofline"]["line_rate_efficiency_pct"], 128.0, places=2)

        # 2. Impossible out-of-place algbw on all_reduce (busbw_factor >= 1.0) also fails closed
        oop_alg_impossible = HEALTHY_NCCL_LOG.replace("3120.40   21.51   21.51", "3120.40   28.00   21.51")
        r_alg = run_comm_bench(tool="nccl-allreduce", fabric_info=fab, nccl_log_text=oop_alg_impossible)
        self.assertFalse(r_alg["ok"])
        self.assertEqual(r_alg["exit_code"], 2)
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", r_alg["diagnostics"]["codes"])

        # 3. rdma-perftest with valid BW average (22.0 GB/s) but impossible BW peak (27.5 GB/s = 110%)
        ib_peak_over = (
            "RDMA_Write_BW Test\n"
            "#bytes  #iterations  BW peak[MB/sec]   BW average[MB/sec]  MsgRate[Mpps]\n"
            "16777216  1000  27500.00  22000.00   0.001436\n"
        )
        r_ib_peak = run_comm_bench(tool="ib-write-bw", fabric_info=fab, perftest_log_text=ib_peak_over)
        self.assertFalse(r_ib_peak["ok"])
        self.assertEqual(r_ib_peak["exit_code"], 2)
        self.assertFalse(r_ib_peak["authorized_for_dossier"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", r_ib_peak["diagnostics"]["codes"])
        self.assertAlmostEqual(r_ib_peak["roofline"]["line_rate_efficiency_pct"], 110.0, places=2)

        # 4. doca_perftest JSON with impossible bw_peak_gbps (220 Gbps = 27.5 GB/s > 25.0 GB/s)
        doca_json_over = json.dumps({
            "tool": "doca_perftest",
            "results": [{"bytes": 16777216, "iterations": 500, "bw_gbps": 180.0, "bw_peak_gbps": 220.0}],
        })
        r_doca_peak = run_comm_bench(tool="doca-perftest", fabric_info=fab, doca_log_text=doca_json_over)
        self.assertFalse(r_doca_peak["ok"])
        self.assertEqual(r_doca_peak["exit_code"], 2)
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", r_doca_peak["diagnostics"]["codes"])

        # 5. Legitimate 4-rank all_gather at 90% wire rate (busbw=22.5 GB/s, algbw=30.0 GB/s) must NOT false-positive
        ag_log = (
            "node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00/01 : 0 1 2 3\n"
            "node-a1.example.internal:1001:1001 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA\n"
            "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong\n"
            "    16777216       4194304     float    none      -1   560.00   29.96   22.47      0   559.24   30.00   22.50      0\n"
        )
        r_ag = run_comm_bench(tool="nccl-allgather", fabric_info=fab, ranks=4, nccl_log_text=ag_log)
        self.assertTrue(r_ag["ok"])
        self.assertEqual(r_ag["exit_code"], 0)
        self.assertFalse(r_ag["diagnostics"]["impossible_rate_detected"])

    def test_38_p0_3_strict_bidirectional_tool_family_isolation_and_compare_guards(self) -> None:
        fab = self._healthy_fabric_200g()
        rdma_log = (
            "RDMA_Write_BW Test\n"
            "#bytes  #iterations  BW peak[MB/sec]   BW average[MB/sec]  MsgRate[Mpps]\n"
            "16777216  1000  24300.00  24100.00   0.001436\n"
        )
        doca_log = (
            "DOCA Perftest (doca_perftest) - RDMA Write BW\n"
            "#bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]\n"
            "16777216   500            194.00             192.00               0.0014\n"
        )
        valid_ledger = TestIbverbsRingLedger()._valid_ledger()

        # All mismatched tool <-> input-source / content-banner combinations fail closed with COMM_TOOL_MISMATCH
        mismatches = [
            dict(tool="nccl-allreduce", perftest_log_text=rdma_log),
            dict(tool="nccl-allreduce", doca_log_text=doca_log),
            dict(tool="nccl-allreduce", ledger_obj=valid_ledger),
            dict(tool="nccl-allreduce", nccl_log_text=rdma_log),
            dict(tool="ib-write-bw", nccl_log_text=HEALTHY_NCCL_LOG),
            dict(tool="ib-write-bw", doca_log_text=doca_log),
            dict(tool="ib-write-bw", ledger_obj=valid_ledger),
            dict(tool="ib-write-bw", perftest_log_text=doca_log),
            dict(tool="ib-write-bw", perftest_log_text=HEALTHY_NCCL_LOG),
            dict(tool="doca-perftest", nccl_log_text=HEALTHY_NCCL_LOG),
            dict(tool="doca-perftest", perftest_log_text=rdma_log),
            dict(tool="doca-perftest", doca_log_text=rdma_log),
            dict(tool="doca-perftest", ledger_obj=valid_ledger),
            dict(tool="ibverbs-ring", nccl_log_text=HEALTHY_NCCL_LOG),
            dict(tool="ibverbs-ring", perftest_log_text=rdma_log),
            dict(tool="ibverbs-ring", doca_log_text=doca_log),
            # Multiple conflicting log sources simultaneously
            dict(tool="nccl-allreduce", nccl_log_text=HEALTHY_NCCL_LOG, perftest_log_text=rdma_log),
            dict(tool="doca-perftest", perftest_log_text=doca_log, doca_log_text=doca_log),
        ]
        for case in mismatches:
            with self.subTest(case=list(case.keys()), tool=case["tool"]):
                res = run_comm_bench(fabric_info=fab, **case)
                self.assertFalse(res["ok"])
                self.assertEqual(res["exit_code"], 2)
                self.assertFalse(res["authorized_for_dossier"])
                self.assertIn("COMM_TOOL_MISMATCH", res["diagnostics"]["codes"])
                self.assertEqual(res["points"], [])

        # Valid doca_log_text with doca-perftest succeeds
        good_doca = run_comm_bench(tool="doca-perftest", fabric_info=fab, doca_log_text=doca_log)
        self.assertTrue(good_doca["ok"])
        self.assertEqual(good_doca["exit_code"], 0)
        self.assertEqual(good_doca["tool_family"], "doca_perftest")

        # compare_comm_benches rejects:
        good_nccl = run_comm_bench(tool="nccl-allreduce", fabric_info=fab, nccl_log_text=HEALTHY_NCCL_LOG)
        bad_mix = run_comm_bench(tool="nccl-allreduce", fabric_info=fab, perftest_log_text=rdma_log)
        cmp_mix = compare_comm_benches(good_nccl, bad_mix)
        self.assertFalse(cmp_mix["ok"])
        self.assertFalse(cmp_mix["comparable"])
        self.assertEqual(cmp_mix["exit_code"], 2)
        self.assertEqual(cmp_mix["code"], "COMM_TOOL_MISMATCH")

        # Tampered report with mismatched point-level tool_family is rejected
        tampered = json.loads(json.dumps(good_nccl))
        tampered["points"][-1]["tool_family"] = "rdma_perftest"
        cmp_tampered = compare_comm_benches(good_nccl, tampered)
        self.assertFalse(cmp_tampered["ok"])
        self.assertFalse(cmp_tampered["comparable"])
        self.assertEqual(cmp_tampered["exit_code"], 2)
        self.assertEqual(cmp_tampered["code"], "COMM_TOOL_MISMATCH")

        # Failed/unauthorized report (wrong_count=1) is rejected from comparison
        wrong_nccl = run_comm_bench(
            tool="nccl-allreduce", fabric_info=fab, nccl_log_text=HEALTHY_NCCL_LOG.rstrip()[:-1] + "1"
        )
        cmp_wrong = compare_comm_benches(good_nccl, wrong_nccl)
        self.assertFalse(cmp_wrong["ok"])
        self.assertFalse(cmp_wrong["comparable"])
        self.assertEqual(cmp_wrong["exit_code"], 2)
        self.assertEqual(cmp_wrong["code"], "COMM_BENCH_UNVERIFIED")

    def test_39_json_p0_1_and_p0_2_measurement_and_row_family_isolation(self) -> None:
        fab = self._healthy_fabric_200g()  # 25.0 GB/s line rate

        # 1. Valid control JSON with explicit matching tool_family
        ctrl_json = json.dumps([{"bytes": 16777216, "bw_gbs": 24, "tool_family": "doca_perftest"}])
        ctrl = run_comm_bench(tool="doca-perftest", fabric_info=fab, doca_log_text=ctrl_json)
        self.assertTrue(ctrl["ok"])
        self.assertEqual(ctrl["exit_code"], 0)
        self.assertTrue(ctrl["authorized_for_dossier"])
        self.assertAlmostEqual(ctrl["roofline"]["peak_busbw_gbs"], 24.0, places=4)

        # 2. bw_avg_gbs / bw_avg_gbps / bw_avg_mbs parsed & checked against line rate (32 GB/s = 128%)
        for payload in (
            [{"bytes": 16777216, "bw_avg_gbs": 32}],
            [{"bytes": 16777216, "bw_avg_gbps": 256.0}],
            [{"bytes": 16777216, "bw_avg_mbs": 32000.0}],
            [{"bytes": 16777216, "bw_gbs": 20.0, "bw_avg_gbs": 32.0}],
        ):
            r_avg = run_comm_bench(tool="doca-perftest", fabric_info=fab, doca_log_text=json.dumps(payload))
            self.assertFalse(r_avg["ok"])
            self.assertEqual(r_avg["exit_code"], 2)
            self.assertFalse(r_avg["authorized_for_dossier"])
            self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", r_avg["diagnostics"]["codes"])
            self.assertAlmostEqual(r_avg["roofline"]["peak_busbw_gbs"], 32.0, places=2)
            self.assertAlmostEqual(r_avg["roofline"]["line_rate_efficiency_pct"], 128.0, places=2)
            cmp_avg = compare_comm_benches(ctrl, r_avg)
            self.assertFalse(cmp_avg["comparable"])
            self.assertEqual(cmp_avg["exit_code"], 2)

        # Valid bw_avg_gbs within line rate passes
        ok_avg = run_comm_bench(
            tool="ib-write-bw",
            fabric_info=fab,
            perftest_log_text=json.dumps([{"bytes": 16777216, "bw_avg_gbs": 22.0}]),
        )
        self.assertTrue(ok_avg["ok"])
        self.assertEqual(ok_avg["exit_code"], 0)
        self.assertAlmostEqual(ok_avg["roofline"]["peak_busbw_gbs"], 22.0, places=4)

        # 3. Measurement-less JSON rows are rejected (no null points appended, exit 2, unauthorized)
        for bad_rows in (
            [{"bytes": 16777216}],
            [{"bytes": 16777216, "unknown_metric": 99}],
            [{"bytes": 16777216, "bw_gbs": 0}],
            [{"bytes": 16777216, "bw_avg_gbs": -5}],
        ):
            for kw in (
                dict(tool="doca-perftest", doca_log_text=json.dumps(bad_rows)),
                dict(tool="ib-write-bw", perftest_log_text=json.dumps(bad_rows)),
                dict(tool="doca-perftest", run_fn=lambda _a, txt=json.dumps(bad_rows): (0, txt, "")),
            ):
                r_empty = run_comm_bench(fabric_info=fab, **kw)
                self.assertFalse(r_empty["ok"])
                self.assertEqual(r_empty["exit_code"], 2)
                self.assertFalse(r_empty["authorized_for_dossier"])
                self.assertEqual(r_empty["points"], [])
                self.assertIn("NO_BENCHMARK_POINTS", r_empty["diagnostics"]["codes"])
                cmp_e = compare_comm_benches(ctrl, r_empty)
                self.assertFalse(cmp_e["comparable"])
                self.assertEqual(cmp_e["exit_code"], 2)

        # Mixed valid + measurement-less JSON row also fails closed
        mixed_json = json.dumps([{"bytes": 16777216, "bw_gbs": 22.0}, {"bytes": 33554432}])
        r_mixed = run_comm_bench(tool="doca-perftest", fabric_info=fab, doca_log_text=mixed_json)
        self.assertFalse(r_mixed["ok"])
        self.assertEqual(r_mixed["exit_code"], 2)
        self.assertIn("INVALID_BENCHMARK_MEASUREMENT", r_mixed["diagnostics"]["codes"])

        # 4. Row-level and top-level JSON tool_family/tool/source/collective conflicts fail closed
        conflict_cases = [
            dict(tool="doca-perftest", doca_log_text=json.dumps([{"bytes": 16777216, "bw_gbs": 22, "tool_family": "rdma_perftest"}])),
            dict(tool="doca-perftest", doca_log_text=json.dumps({"tool": "doca_perftest", "results": [{"bytes": 16777216, "bw_gbs": 22, "tool_family": "rdma_perftest"}]})),
            dict(tool="doca-perftest", doca_log_text=json.dumps({"tool": "doca_perftest", "points": [{"bytes": 16777216, "bw_gbs": 22, "source": "ib_write_bw"}]})),
            dict(tool="doca-perftest", doca_log_text=json.dumps([{"bytes": 16777216, "bw_gbs": 22, "collective": "all_reduce"}])),
            dict(tool="ib-write-bw", perftest_log_text=json.dumps([{"bytes": 16777216, "bw_gbs": 22, "tool_family": "doca_perftest"}])),
            dict(tool="ib-write-bw", perftest_log_text=json.dumps({"tool": "ib_write_bw", "results": [{"bytes": 16777216, "bw_gbs": 22, "tool_family": "doca_perftest"}]})),
            dict(tool="ib-write-bw", perftest_log_text=json.dumps([{"bytes": 16777216, "bw_gbs": 22, "tool_family": "nccl_tests"}])),
            dict(tool="doca-perftest", run_fn=lambda _a: (0, json.dumps([{"bytes": 16777216, "bw_gbs": 22, "tool_family": "rdma_perftest"}]), "")),
        ]
        for case in conflict_cases:
            r_conf = run_comm_bench(fabric_info=fab, **case)
            self.assertFalse(r_conf["ok"])
            self.assertEqual(r_conf["exit_code"], 2)
            self.assertFalse(r_conf["authorized_for_dossier"])
            self.assertIn("COMM_TOOL_MISMATCH", r_conf["diagnostics"]["codes"])
            self.assertEqual(r_conf["points"], [])
            cmp_c = compare_comm_benches(ctrl, r_conf)
            self.assertFalse(cmp_c["comparable"])
            self.assertEqual(cmp_c["exit_code"], 2)
            self.assertEqual(cmp_c["code"], "COMM_TOOL_MISMATCH")

        # Direct parse_rdma_perftest_output preserves explicit row-level tool_family
        raw_pts = parse_rdma_perftest_output(
            json.dumps([{"bytes": 16777216, "bw_gbs": 22, "tool_family": "rdma_perftest"}]),
            tool_hint="doca-perftest",
        )
        self.assertEqual(len(raw_pts), 1)
        self.assertEqual(raw_pts[0]["tool_family"], "rdma_perftest")

        # 5. compare_comm_benches rejects hand-crafted reports with null measurements or peak_busbw_gbs=None
        null_report = json.loads(json.dumps(ctrl))
        null_report["points"][0]["busbw_gbs"] = None
        null_report["points"][0]["time_us"] = None
        null_report["roofline"]["peak_busbw_gbs"] = None
        cmp_null = compare_comm_benches(ctrl, null_report)
        self.assertFalse(cmp_null["ok"])
        self.assertFalse(cmp_null["comparable"])
        self.assertEqual(cmp_null["exit_code"], 2)
        self.assertEqual(cmp_null["code"], "INVALID_BENCHMARK_MEASUREMENT")

    def test_40_fix_a_conflicting_json_units_and_recomputed_time_rate(self) -> None:
        fab = self._healthy_fabric_200g()  # 25.0 GB/s line rate

        # Matching multi-unit control passes (24 GB/s == 192 Gb/s -> 96%)
        ctrl_payload = json.dumps([{"bytes": 16777216, "bw_avg_gbs": 24, "bw_avg_gbps": 192}])
        ctrl = run_comm_bench(tool="doca-perftest", fabric_info=fab, doca_log_text=ctrl_payload)
        self.assertTrue(ctrl["ok"])
        self.assertEqual(ctrl["exit_code"], 0)
        self.assertTrue(ctrl["authorized_for_dossier"])
        self.assertAlmostEqual(ctrl["roofline"]["peak_busbw_gbs"], 24.0, places=4)
        self.assertAlmostEqual(ctrl["roofline"]["line_rate_efficiency_pct"], 96.0, places=2)
        cmp_self = compare_comm_benches(ctrl, ctrl)
        self.assertTrue(cmp_self["comparable"])
        self.assertEqual(cmp_self["exit_code"], 0)
        self.assertAlmostEqual(cmp_self["peak_busbw_ratio"], 1.0, places=6)

        # Every conflicting multi-unit or conflicting time_us row fails closed at 32.0 GB/s (128%)
        impossible_rows = [
            [{"bytes": 16777216, "bw_avg_gbps": 256}],
            [{"bytes": 16777216, "bw_avg_gbs": 24, "bw_avg_gbps": 256}],
            [{"bytes": 16777216, "bw_avg_gbps": 256, "bw_avg_gbs": 24}],
            [{"bytes": 16777216, "bw_avg_gbs": 24, "bw_avg_mbs": 32000}],
            [{"bytes": 16777216, "bw_gbs": 24, "bw_gbps": 256}],
            [{"bytes": 16777216, "bw_peak_gbs": 24, "bw_peak_gbps": 256}],
            [{"bytes": 16777216, "bw_avg_gbs": 24, "time_us": 524.288}],
        ]
        for row_list in impossible_rows:
            raw_json = json.dumps(row_list)
            for kw in (
                dict(tool="doca-perftest", doca_log_text=raw_json),
                dict(tool="ib-write-bw", perftest_log_text=raw_json),
                dict(tool="doca-perftest", run_fn=lambda _a, txt=raw_json: (0, txt, "")),
            ):
                res = run_comm_bench(fabric_info=fab, **kw)
                self.assertFalse(res["ok"], row_list)
                self.assertEqual(res["exit_code"], 2, row_list)
                self.assertFalse(res["authorized_for_dossier"], row_list)
                self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res["diagnostics"]["codes"])
                self.assertAlmostEqual(res["roofline"]["peak_busbw_gbs"], 32.0, places=2)
                self.assertAlmostEqual(res["roofline"]["line_rate_efficiency_pct"], 128.0, places=2)
                cmp_res = compare_comm_benches(ctrl, res)
                self.assertFalse(cmp_res["comparable"])
                self.assertEqual(cmp_res["exit_code"], 2)

    def test_41_fix_c_connectx7_four_port_down_siblings_and_explicit_hca_filter(self) -> None:
        # Synthetic 4-port ConnectX-7: 2 ACTIVE 200Gb/s ports + 2 cableless DOWN ports reporting 40 Gb/s placeholder
        def _four_port_sysfs(*, active_mtu: str = "4096") -> dict[str, str]:
            files: dict[str, str] = {"/proc/modules": "mlx5_ib 500000 0 - Live 0x0\n"}
            for hca, ndev, state, rate, mtu, ip_last in (
                ("rocep1s0f0", "enp1s0f0np0", "4: ACTIVE", "200 Gb/sec (4X HDR)", active_mtu, "10"),
                ("rocep1s0f1", "enp1s0f1np1", "1: DOWN", "40 Gb/sec (4X QDR)", "4096", None),
                ("roceP2p1s0f0", "enP2p1s0f0np0", "4: ACTIVE", "200 Gb/sec (4X HDR)", active_mtu, "11"),
                ("roceP2p1s0f1", "enP2p1s0f1np1", "1: DOWN", "40 Gb/sec (4X QDR)", "4096", None),
            ):
                base = f"/sys/class/infiniband/{hca}/ports/1"
                files[f"{base}/state"] = f"{state}\n"
                files[f"{base}/rate"] = f"{rate}\n"
                files[f"{base}/link_layer"] = "Ethernet\n"
                files[f"{base}/active_mtu"] = f"{mtu}\n"
                files[f"{base}/max_mtu"] = "4096\n"
                files[f"{base}/gids/3"] = (
                    f"0000:0000:0000:0000:0000:ffff:c000:020{ip_last[-1]}\n"
                    if ip_last else "0000:0000:0000:0000:0000:0000:0000:0000\n"
                )
                files[f"{base}/gid_attrs/types/3"] = "RoCE v2\n"
                files[f"{base}/gid_attrs/ndevs/3"] = f"{ndev}\n"
                files[f"/sys/class/net/{ndev}/mtu"] = "4200\n" if active_mtu == "4096" else "1500\n"
            return files

        ibv_4p = "\n".join(
            f"hca_id:\t{hca}\n\tport:\t1\n\t\tstate:\t\t\t{'PORT_ACTIVE (4)' if active else 'PORT_DOWN (1)'}\n"
            f"\t\tmax_mtu:\t\t4096 (5)\n\t\tactive_mtu:\t\t{'4096 (5)' if active else '4096 (5)'}\n"
            f"\t\tlink_layer:\t\tEthernet\n"
            for hca, active in (
                ("rocep1s0f0", True),
                ("rocep1s0f1", False),
                ("roceP2p1s0f0", True),
                ("roceP2p1s0f1", False),
            )
        )
        rdma_4p = json.dumps([
            {"ifname": "rocep1s0f0", "port": 1, "state": "ACTIVE", "netdev": "enp1s0f0np0"},
            {"ifname": "rocep1s0f1", "port": 1, "state": "DOWN", "netdev": "enp1s0f1np1"},
            {"ifname": "roceP2p1s0f0", "port": 1, "state": "ACTIVE", "netdev": "enP2p1s0f0np0"},
            {"ifname": "roceP2p1s0f1", "port": 1, "state": "DOWN", "netdev": "enP2p1s0f1np1"},
        ])
        ethtool_down = "Settings for enp1s0f1np1:\n\tSupported link modes: 200000baseCR4/Full\n\tSpeed: Unknown!\n\tLink detected: no\n"
        run_fn = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, ibv_4p, ""),
            ("rdma", "link", "show", "-j"): (0, rdma_4p, ""),
            ("ip", "-j", "addr"): (0, HEALTHY_IP_ADDR_JSON, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
            ("ethtool", "enP2p1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
            ("ethtool", "enp1s0f1np1"): (0, ethtool_down, ""),
            ("ethtool", "enP2p1s0f1np1"): (0, ethtool_down, ""),
        })

        # 1. Healthy active ports + 2 cableless DOWN ports -> HEALTHY, unused_down_hcas populated, no LINK_DOWN_SPEED
        r_fn, l_fn = _make_sysfs_hooks(_four_port_sysfs(active_mtu="4096"))
        rep = probe_fabric(
            chip="gb10",
            run_fn=run_fn, read_file_fn=r_fn, list_dir_fn=l_fn,
            env={}, find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["fabric_health"], "HEALTHY")
        self.assertEqual(rep["exit_code"], 0)
        self.assertEqual(set(rep["unused_down_hcas"]), {"rocep1s0f1", "roceP2p1s0f1"})
        by_name = {h["name"]: h for h in rep["hcas"]}
        for down_name in ("rocep1s0f1", "roceP2p1s0f1"):
            self.assertIsNone(by_name[down_name]["active_speed_gbps"])
            self.assertIsNone(by_name[down_name]["theoretical_line_rate_gbs"])
            self.assertFalse(any("LINK_DOWN_SPEED" in r for r in by_name[down_name]["degraded_reasons"]))

        # 2. Real active-port MTU issue (1024 < 4096) STILL marks DEGRADED
        r_mtu, l_mtu = _make_sysfs_hooks(_four_port_sysfs(active_mtu="1024"))
        ibv_mtu = ibv_4p.replace("active_mtu:\t\t4096 (5)", "active_mtu:\t\t1024 (3)")
        run_fn_mtu = _make_run_fn({
            ("ibv_devinfo", "-v"): (0, ibv_mtu, ""),
            ("rdma", "link", "show", "-j"): (0, rdma_4p, ""),
            ("ip", "-j", "addr"): (0, HEALTHY_IP_ADDR_JSON, ""),
            ("ethtool", "enp1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
            ("ethtool", "enP2p1s0f0np0"): (0, HEALTHY_ETHTOOL_200G, ""),
            ("ethtool", "enp1s0f1np1"): (0, ethtool_down, ""),
            ("ethtool", "enP2p1s0f1np1"): (0, ethtool_down, ""),
        })
        rep_mtu = probe_fabric(
            chip="gb10",
            run_fn=run_fn_mtu, read_file_fn=r_mtu, list_dir_fn=l_mtu,
            env={}, find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertFalse(rep_mtu["ok"])
        self.assertEqual(rep_mtu["fabric_health"], "DEGRADED")
        self.assertEqual(rep_mtu["exit_code"], 2)
        self.assertTrue(
            any("ACTIVE_MTU_SUBOPTIMAL" in r for r in next(h for h in rep_mtu["hcas"] if h["name"] == "rocep1s0f0")["degraded_reasons"])
        )

        # 3. Explicit --hca targeting a DOWN port STILL fails closed as DEGRADED
        rep_pin_down = probe_fabric(
            chip="gb10",
            hca_filter="rocep1s0f1",
            run_fn=run_fn, read_file_fn=r_fn, list_dir_fn=l_fn,
            env={}, find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertFalse(rep_pin_down["ok"])
        self.assertEqual(rep_pin_down["fabric_health"], "DEGRADED")
        self.assertEqual(rep_pin_down["exit_code"], 2)
        self.assertEqual(rep_pin_down["unused_down_hcas"], [])

    def test_comm_bench_explicit_down_or_unknown_hca_fails_closed(self):
        files = _healthy_200g_sysfs(
            hca="roceA",
            netdev="ethA",
            extra_files={"/sys/class/net/ethA/ecn/roce_np/enable/3": "1"},
        )
        files.update(_healthy_200g_sysfs(hca="roceB", netdev="ethB", state="1: DOWN", rate="40 Gb/sec (4X QDR)"))
        r_fn, l_fn = _make_sysfs_hooks(files)
        log24 = '[{"bytes": 16777216, "bw_avg_gbs": 24}]'
        log32 = '[{"bytes": 16777216, "bw_avg_gbs": 32}]'

        fab_unfiltered = probe_fabric(
            chip="gb10", hca_filter=None, run_fn=_make_run_fn({}),
            read_file_fn=r_fn, list_dir_fn=l_fn, env={},
            find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertEqual(fab_unfiltered["fabric_health"], "HEALTHY")
        self.assertEqual(fab_unfiltered["unused_down_hcas"], ["roceB"])

        fab_pinned_down = probe_fabric(
            chip="gb10", hca_filter="roceB", run_fn=_make_run_fn({}),
            read_file_fn=r_fn, list_dir_fn=l_fn, env={},
            find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertEqual(fab_pinned_down["fabric_health"], "DEGRADED")

        # Control: active sibling passes at 24 GB/s and fails rate cap at 32 GB/s
        ok_active = run_comm_bench(
            tool="doca-perftest", doca_log_text=log24, fabric_info=fab_unfiltered, hca="roceA",
        )
        self.assertEqual(ok_active["exit_code"], 0, ok_active)
        self.assertTrue(ok_active["ok"])
        self.assertTrue(ok_active["authorized_for_dossier"])
        bad_active_rate = run_comm_bench(
            tool="doca-perftest", doca_log_text=log32, fabric_info=fab_unfiltered, hca="ethA",
        )
        self.assertEqual(bad_active_rate["exit_code"], 2)
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", bad_active_rate["diagnostics"]["codes"])

        # Explicit DOWN HCA name, DOWN netdev, or unknown HCA MUST fail closed
        for fab in (fab_unfiltered, fab_pinned_down):
            for target_hca in ("roceB", "ethB", "roceZ"):
                for log_txt in (log24, log32):
                    res = run_comm_bench(
                        tool="doca-perftest", doca_log_text=log_txt, fabric_info=fab, hca=target_hca,
                    )
                    self.assertEqual(res["exit_code"], 2, (fab["fabric_health"], target_hca, res))
                    self.assertFalse(res["ok"])
                    self.assertFalse(res["authorized_for_dossier"])
                    self.assertIn("ROCE_FABRIC_DEGRADED", res["diagnostics"]["codes"])
                    cmp = compare_comm_benches(ok_active, res)
                    self.assertEqual(cmp["exit_code"], 2)
                    self.assertFalse(cmp["comparable"])

    def test_missing_port_state_clears_placeholder_rate(self):
        files = _healthy_200g_sysfs(hca="roceU", netdev="ethU", rate="40 Gb/sec (4X QDR)")
        files.pop("/sys/class/infiniband/roceU/ports/1/state")
        r_fn, l_fn = _make_sysfs_hooks(files)
        rep = probe_fabric(
            chip="gb10", run_fn=_make_run_fn({}),
            read_file_fn=r_fn, list_dir_fn=l_fn, env={},
            find_library_fn=lambda _: None, host_isa="aarch64",
        )
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["fabric_health"], "DEGRADED")
        self.assertEqual(rep["exit_code"], 2)
        hca = rep["hcas"][0]
        self.assertIsNone(hca["state"])
        self.assertIsNone(hca["active_speed_gbps"])
        self.assertIsNone(hca["theoretical_line_rate_gbs"])
        self.assertIn("LINK_STATE_UNKNOWN", hca["degraded_reasons"])
        self.assertFalse(any("LINK_DOWN_SPEED" in r for r in hca["degraded_reasons"]))


if __name__ == "__main__":
    unittest.main()
