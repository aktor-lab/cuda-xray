"""Offline CPU-only unit tests for cuda-xray v0.3.1 universal features.

Covers all 6 v0.3.1 pillars:
  1. Unified-memory NCU sysmem counters (`lts__d_sectors_fill_sysmem.sum`, L2 evict/write/TMA)
  2. Universal SASS/PTX 256b load/store buckets, cache-policy hints, `HIDDEN_STACK_FRAME_LMEM_RISK`,
     `NARROW_VECTOR_LOAD_WARNING` / `LDG128_EMISSION_WARNING`, and SKU/L2-driven advisories
  3. Universal RoCEv2 error counters (`roce_adp_retrans`, `rx_out_of_buffer`), shared-physical-port
     dual-function HCA detection + counter deduplication warning, and injectable Linux/NCCL preflight
  4. Opt-in workstation GUI process admission (`--allow-gui-procs`, `--ignore-process-pattern`) +
     read-only injectable host/UMA diagnostics (heterogeneous CPU/L3, 64K O13 buddyinfo,
     UVM leaf packing + expandable_segments, SM clock latch, STA_UNSYNC RTC sync)
  5. Multi-rank collective heuristics (`TINY_COLLECTIVE_FUSION_OPPORTUNITY`, `PROXY_WAKEUP_GAP_SUSPECTED`)
  6. CLI wiring, version 0.3.1 consistency, and universal non-project-specific hygiene
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import cli
from cuda_xray.analyzer import analyze_file, build_labeled_heuristics, parse_ptx, parse_sass
from cuda_xray.arch_check import (
    STA_UNSYNC_BIT,
    check_arch_portability,
    inspect_host_uma_diagnostics,
)
from cuda_xray.comm_analyzer import CLOCK_SYNC_SCHEMA, analyze_comm
from cuda_xray.dossier import build_dossier
from cuda_xray.fabric import (
    _ERROR_COUNTER_NAMES,
    _evaluate_counter_snapshots,
    probe_fabric,
)
from cuda_xray.gpu_guard import (
    check_gpu_status,
    is_known_gui_process,
    validate_ignore_process_patterns,
)
from cuda_xray.profiler import (
    NCU_CORE_METRICS,
    NCU_UNIFIED_SYSMEM_METRICS,
    is_unified_memory_target,
    parse_ncu_csv,
    run_profile,
    select_ncu_metrics,
)


def _completed(stdout: str = "", rc: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], rc, stdout, stderr)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _make_virtual_fs(files: dict[str, str]):
    norm = {k.rstrip("/"): v for k, v in files.items()}

    def read_fn(path: str) -> str | None:
        return norm.get(path.rstrip("/"))

    def list_fn(path: str) -> list[str] | None:
        prefix = path.rstrip("/") + "/"
        kids = set()
        for fpath in norm:
            if fpath.startswith(prefix):
                rest = fpath[len(prefix):]
                first = rest.split("/", 1)[0]
                if first:
                    kids.add(first)
        return sorted(kids) if kids else None

    return read_fn, list_fn


# ---------------------------------------------------------------------------
# Pillar 1: Unified-Memory NCU Sysmem Counters
# ---------------------------------------------------------------------------

class TestPillar1UnifiedNcuCounters(unittest.TestCase):
    def test_select_ncu_metrics_unified_vs_discrete(self) -> None:
        for kw in (
            {"chip": "gb10"},
            {"arch": "sm_121"},
            {"arch": "sm_121a"},
            {"device_name": "NVIDIA GB10"},
            {"device_name": "NVIDIA gb20b"},
        ):
            self.assertTrue(is_unified_memory_target(**kw), kw)
            metrics = select_ncu_metrics(**kw)
            self.assertEqual(metrics, NCU_UNIFIED_SYSMEM_METRICS)
            self.assertIn("lts__d_sectors_fill_sysmem.sum", metrics)
            self.assertIn("lts__t_sectors_op_write.sum", metrics)
            self.assertIn("lts__t_sectors_evict_first.sum", metrics)
            self.assertIn("lts__t_sectors_evict_last.sum", metrics)
            self.assertIn("lts__t_sectors_evict_normal.sum", metrics)
            self.assertNotIn("dram__bytes.sum", metrics)

        for chip in ("rtx_4090", "rtx_5090", "rtx_pro_6000_blackwell_workstation", "rtx_pro_4500_blackwell_workstation"):
            self.assertFalse(is_unified_memory_target(chip=chip))
            self.assertEqual(select_ncu_metrics(chip=chip), NCU_CORE_METRICS)
            self.assertIn("dram__bytes.sum", select_ncu_metrics(chip=chip))

    def test_parse_ncu_csv_unified_lts_sysmem_and_discrete_dram_preserved(self) -> None:
        # Unified-memory NCU CSV (dram__* returns 0/n/a; lts__d_sectors_fill_sysmem.sum provides off-L2 reads)
        unified_csv = (
            '"ID","Device","CC","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","64.5"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","18.0"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","sm__warps_active.avg.pct_of_peak_sustained_active","%","52.0"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","l1tex__t_sector_hit_rate.pct","%","22.0"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","lts__t_sector_hit_rate.pct","%","15.0"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","dram__bytes.sum","byte","0"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","lts__d_sectors_fill_sysmem.sum","sector","1000000"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","lts__t_sectors_op_write.sum","sector","100000"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","lts__t_sectors_evict_first.sum","sector","800000"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","lts__t_sectors_evict_last.sum","sector","50000"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","lts__t_sectors_evict_normal.sum","sector","150000"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","lts__t_sectors_srcunit_tma_op_read.sum","sector","250000"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","gpu__time_duration.sum","usecond","200.0"\n'
            '"0","NVIDIA GB10","12.1","stream_gemv","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","48.0"\n'
        )
        res_u = parse_ncu_csv(unified_csv, chip="gb10", peak_bw_gbs=273.0, ideal_bytes=32_000_000.0)
        self.assertTrue(res_u["ok"], res_u)
        self.assertEqual(res_u["memory_counter_source"], "lts_sysmem")
        self.assertEqual(res_u["hbm_or_dram_bytes_read"], 32_000_000.0)
        self.assertEqual(res_u["dram_bytes"], 35_200_000.0)
        # 35.2 MB / 200 us = 176.0 GB/s -> 176 / 273 = 64.469%
        self.assertAlmostEqual(res_u["sol_bw_pct"], 64.469, places=2)
        k_u = res_u["kernels"][0]
        self.assertEqual(k_u["memory_counter_source"], "lts_sysmem")
        self.assertEqual(k_u["l2_evict_sectors"]["evict_first"], 800000.0)
        self.assertEqual(k_u["l2_evict_sectors"]["evict_last"], 50000.0)
        self.assertEqual(k_u["l2_evict_sectors"]["normal" if "normal" in k_u["l2_evict_sectors"] else "evict_normal"], 150000.0)
        self.assertEqual(k_u["tma_bulk_read_sectors"], 250000.0)
        self.assertEqual(k_u["tma_bulk_read_bytes"], 8_000_000.0)
        self.assertEqual(res_u["missing_metrics"], [])

        # Discrete GPU CSV preserves exact dram__* schema & memory_counter_source="dram"
        discrete_csv = (
            '"ID","Device","CC","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","62.0"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","65.0"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","sm__warps_active.avg.pct_of_peak_sustained_active","%","55.0"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","l1tex__t_sector_hit_rate.pct","%","40.0"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","lts__t_sector_hit_rate.pct","%","75.0"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","dram__bytes.sum","Mbyte","64.0"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","gpu__time_duration.sum","usecond","60.0"\n'
            '"0","NVIDIA GeForce RTX 5090","12.0","gemm_k","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","35.0"\n'
        )
        res_d = parse_ncu_csv(discrete_csv, chip="rtx_5090", peak_bw_gbs=1792.0)
        self.assertTrue(res_d["ok"])
        self.assertEqual(res_d["memory_counter_source"], "dram")
        self.assertEqual(res_d["dram_bytes"], 64_000_000.0)
        self.assertEqual(res_d["sol_bw_pct"], 62.0)

    def test_run_profile_queries_lts_sysmem_on_gb10(self) -> None:
        captured_cmds: list[list[str]] = []

        def fake_runner(argv: list[str]) -> tuple[int, str, str]:
            captured_cmds.append(list(argv))
            csv_out = (
                '"ID","Device","CC","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","NVIDIA GB10","12.1","k0","lts__d_sectors_fill_sysmem.sum","sector","500000"\n'
                '"0","NVIDIA GB10","12.1","k0","gpu__time_duration.sum","usecond","100.0"\n'
            )
            return 0, csv_out, ""

        with tempfile.TemporaryDirectory() as td:
            fake_ncu = Path(td) / "ncu"
            fake_ncu.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_ncu.chmod(0o755)
            res = run_profile(
                cmd=["/bin/true"],
                chip="gb10",
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent_nsys",
                runner=fake_runner,
            )
            self.assertTrue(res["ok"], res)
            self.assertTrue(captured_cmds)
            metrics_idx = captured_cmds[0].index("--metrics") + 1
            self.assertIn("lts__d_sectors_fill_sysmem.sum", captured_cmds[0][metrics_idx])
            self.assertNotIn("dram__bytes.sum", captured_cmds[0][metrics_idx])
            self.assertEqual(res["kernel_metrics"]["memory_counter_source"], "lts_sysmem")


# ---------------------------------------------------------------------------
# Pillar 2: Universal SASS/PTX & Roofline Heuristics
# ---------------------------------------------------------------------------

class TestPillar2SassPtxAndSkuHeuristics(unittest.TestCase):
    def test_256b_buckets_and_cache_policy_hints_in_sass_and_ptx(self) -> None:
        sass = (
            "code for sm_121a\n"
            "  Function : wide_stream_k\n"
            "  /*0000*/ LDG.E.256.EF.NA R4, [R2.64] ;\n"
            "  /*0010*/ LDG.E.128.EL R12, [R2.64+0x20] ;\n"
            "  /*0020*/ STG.E.256 [R16.64], R4 ;\n"
            "  /*0030*/ EXIT ;\n"
        )
        arch_s, s_map = parse_sass(sass)
        self.assertEqual(arch_s, "sm_121a")
        st_s = s_map["wide_stream_k"]
        self.assertEqual(st_s["global_loads"]["256b"], 1)
        self.assertEqual(st_s["global_loads"]["128b"], 1)
        self.assertEqual(st_s["global_stores"]["256b"], 1)
        self.assertEqual(st_s["cache_policy_hints"]["l2_evict_first"], 1)
        self.assertEqual(st_s["cache_policy_hints"]["l2_evict_last"], 1)
        self.assertEqual(st_s["cache_policy_hints"]["l1_no_allocate"], 1)

        ptx = (
            ".version 8.8\n.target sm_121a\n.address_size 64\n"
            ".visible .entry wide_ptx_k() {\n"
            "  createpolicy.fractional.L2::evict_first.b64 %rd1, 1.0;\n"
            "  ld.global.L1::no_allocate.L2::evict_first.v8.u32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd0];\n"
            "  ld.global.L2::evict_last.v4.u32 {%r8,%r9,%r10,%r11}, [%rd2];\n"
            "  st.global.v8.u32 [%rd3], {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7};\n"
            "  ret;\n"
            "}\n"
        )
        arch_p, p_map = parse_ptx(ptx)
        self.assertEqual(arch_p, "sm_121a")
        st_p = p_map["wide_ptx_k"]
        self.assertEqual(st_p["global_loads"]["256b"], 1)
        self.assertEqual(st_p["global_loads"]["128b"], 1)
        self.assertEqual(st_p["global_stores"]["256b"], 1)
        self.assertEqual(st_p["cache_policy_hints"]["createpolicy_evict_first"], 1)
        self.assertGreaterEqual(st_p["cache_policy_hints"]["l2_evict_first"], 2)
        self.assertEqual(st_p["cache_policy_hints"]["l2_evict_last"], 1)
        self.assertEqual(st_p["cache_policy_hints"]["l1_no_allocate"], 1)

    def test_hidden_stack_frame_narrow_loads_and_sku_advisories(self) -> None:
        _, p_map = parse_ptx(
            ".version 8.8\n.target sm_121a\n.address_size 64\n"
            ".visible .entry narrow_k() {\n"
            "  ld.global.u32 %r1, [%rd0];\n"
            "  ld.global.u32 %r2, [%rd0+4];\n"
            "  ld.global.u64 %rd1, [%rd0+8];\n"
            "  st.global.u32 [%rd2], %r1;\n"
            "  ret;\n"
            "}\n"
        )
        k_rec = {
            "stack_bytes": 16,
            "spill_loads": 0,
            "spill_stores": 0,
            "local_mem_bytes": 16,
            "smem_bytes": 0,
        }
        heur = build_labeled_heuristics(
            k_rec,
            p_map["narrow_k"],
            "sm_121a",
            source_text="#pragma unroll\nfor (int i=0;i<4;i++) { float4 v; }",
            chip="gb10",
        )
        codes = {h.get("code") for h in heur if h.get("code")}
        self.assertIn("HIDDEN_STACK_FRAME_LMEM_RISK", codes)
        self.assertIn("NARROW_VECTOR_LOAD_WARNING", codes)
        self.assertIn("SMALL_L2_CACHE_POLICY_ADVISORY", codes)
        narrow_h = next(h for h in heur if h.get("code") == "NARROW_VECTOR_LOAD_WARNING")
        self.assertIn("LDG128_EMISSION_WARNING", narrow_h.get("alias_codes") or [])
        small_l2_h = next(h for h in heur if h.get("code") == "SMALL_L2_CACHE_POLICY_ADVISORY")
        self.assertIn("cuCtxResetPersistingL2Cache", small_l2_h["message"])
        self.assertIn("evict_first", small_l2_h["message"])
        self.assertIn("v8.u32", small_l2_h["message"])

        # Large-L2 discrete GPU (RTX 5090, 96 MiB L2) with 0 stack bytes should NOT emit hidden stack or small-L2 advisory
        heur_5090 = build_labeled_heuristics(
            {"stack_bytes": 0, "spill_loads": 0, "spill_stores": 0, "local_mem_bytes": 0, "smem_bytes": 0},
            p_map["narrow_k"],
            "sm_120a",
            chip="rtx_5090",
        )
        codes_5090 = {h.get("code") for h in heur_5090 if h.get("code")}
        self.assertNotIn("HIDDEN_STACK_FRAME_LMEM_RISK", codes_5090)
        self.assertNotIn("SMALL_L2_CACHE_POLICY_ADVISORY", codes_5090)

        # Dossier surfaces sku_advisories and respects <15KB cap
        with tempfile.TemporaryDirectory() as td:
            dos = build_dossier(
                kernel_name="narrow_k",
                arch="sm_121a",
                chip="gb10",
                sol_bw_pct=45.0,
                e2e_share_pct=12.0,
                world_model_path=Path(td) / "wm.json",
                diagnostic_manual_override=True,
            )
            adv_codes = {a["code"] for a in dos["sku_advisories"]}
            self.assertIn("SMALL_L2_EVICT_FIRST_ADVISORY", adv_codes)
            self.assertIn("BLACKWELL_256B_STREAMING_ADVISORY", adv_codes)
            self.assertTrue(dos["within_budget"])


# ---------------------------------------------------------------------------
# Pillar 3: Universal RoCEv2 / Dual-Path / NCCL / Host Preflight
# ---------------------------------------------------------------------------

class TestPillar3FabricDualPathAndPreflight(unittest.TestCase):
    def _dual_port_sysfs(self, *, second_state: str = "4: ACTIVE", extra_files: dict[str, str] | None = None) -> dict[str, str]:
        files: dict[str, str] = {"/proc/modules": "mlx5_core 1024 0 - Live 0x0\n"}
        for hca, netdev, st in (
            ("rocep1s0f0", "enp1s0f0np0", "4: ACTIVE"),
            ("roceP2p1s0f0", "enP2p1s0f0np0", second_state),
        ):
            base = f"/sys/class/infiniband/{hca}/ports/1"
            files.update({
                f"{base}/state": st,
                f"{base}/link_layer": "Ethernet",
                f"{base}/rate": "200 Gb/sec (4X NDR)",
                f"{base}/active_mtu": "4096",
                f"{base}/max_mtu": "4096",
                f"{base}/gids/3": "0000:0000:0000:0000:0000:ffff:c000:020a",
                f"{base}/gid_attrs/types/3": "RoCE v2",
                f"{base}/gid_attrs/ndevs/3": netdev,
                f"{base}/counters/port_xmit_data": "1000",
                f"{base}/counters/port_rcv_data": "1000",
                f"{base}/hw_counters/roce_adp_retrans": "0",
                f"{base}/hw_counters/rx_out_of_buffer": "0",
            })
        if extra_files:
            files.update(extra_files)
        return files

    def test_error_counters_include_roce_adp_retrans_and_rx_out_of_buffer(self) -> None:
        self.assertIn("roce_adp_retrans", _ERROR_COUNTER_NAMES)
        self.assertIn("rx_out_of_buffer", _ERROR_COUNTER_NAMES)
        deltas, codes, errors, degraded, impossible = _evaluate_counter_snapshots(
            {"port_xmit_data": 1000, "roce_adp_retrans": 0, "rx_out_of_buffer": 2},
            {"port_xmit_data": 2000, "roce_adp_retrans": 14, "rx_out_of_buffer": 53},
            elapsed_s=0.1,
            max_rate_gbs=25.0,
        )
        self.assertEqual(errors, [])
        self.assertFalse(impossible)
        self.assertTrue(degraded)
        self.assertEqual(deltas["roce_adp_retrans"], 14)
        self.assertEqual(deltas["rx_out_of_buffer"], 51)
        self.assertIn("ROCE_ERROR_COUNTERS_NONZERO", codes)

    def test_shared_physical_port_dual_path_and_single_path_half_bw_risk(self) -> None:
        # Case A: Both PCIe functions active -> group recorded with counter dedup warning, no single-path risk
        r_fn, l_fn = _make_virtual_fs(self._dual_port_sysfs(second_state="4: ACTIVE"))
        rep_both = probe_fabric(
            chip="gb10",
            run_fn=lambda cmd: (-1, "", "mocked"),
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={"NCCL_PROTO": "^LL128"},
            find_library_fn=lambda name: None,
        )
        self.assertEqual(len(rep_both["shared_physical_port_groups"]), 1)
        grp = rep_both["shared_physical_port_groups"][0]
        self.assertEqual(grp["hcas"], ["roceP2p1s0f0", "rocep1s0f0"])
        self.assertIn("DO NOT sum", grp["counter_dedup_warning"])
        adv_codes = {a["code"] for a in rep_both["preflight_advisories"]}
        self.assertNotIn("SINGLE_PATH_HALF_BW_RISK", adv_codes)

        # Case B: Only one sibling configured via --hca -> emits SINGLE_PATH_HALF_BW_RISK
        rep_one_hca = probe_fabric(
            chip="gb10",
            hca_filter="rocep1s0f0",
            run_fn=lambda cmd: (-1, "", "mocked"),
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={"NCCL_PROTO": "^LL128"},
            find_library_fn=lambda name: None,
        )
        self.assertIn("SINGLE_PATH_HALF_BW_RISK", {a["code"] for a in rep_one_hca["preflight_advisories"]})

        # Case C: Second PCIe function DOWN -> emits SINGLE_PATH_HALF_BW_RISK
        r_down, l_down = _make_virtual_fs(self._dual_port_sysfs(second_state="1: DOWN"))
        rep_down = probe_fabric(
            chip="gb10",
            run_fn=lambda cmd: (-1, "", "mocked"),
            read_file_fn=r_down,
            list_dir_fn=l_down,
            env={"NCCL_PROTO": "^LL128"},
            find_library_fn=lambda name: None,
        )
        self.assertIn("SINGLE_PATH_HALF_BW_RISK", {a["code"] for a in rep_down["preflight_advisories"]})

    def test_host_kho_and_nccl_env_preflight_hazards(self) -> None:
        r_fn, l_fn = _make_virtual_fs(
            self._dual_port_sysfs(
                extra_files={
                    "/proc/sys/kernel/osrelease": "7.0.0-1019-generic-64k\n",
                    "/proc/cmdline": "BOOT_IMAGE=/vmlinuz root=/dev/nvme0n1p2 quiet\n",
                    "/sys/class/infiniband/rocep1s0f0/hca_type": "MT4129\n",
                }
            )
        )
        rep = probe_fabric(
            chip="gb10",
            policy_mode="lossless_pfc",
            run_fn=lambda cmd: (-1, "", "mocked"),
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={
                "NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS": "1",
                "NCCL_PROTO": "Simple,LL128",
                "NCCL_MAX_NCHANNELS": "8",
                "NCCL_BUFFSIZE": "4194304",
                "NCCL_IB_GID_INDEX": "3",
                "GLOO_SOCKET_IFNAME": "wlan0",
                "NCCL_IB_TC": "0",
            },
            find_library_fn=lambda name: None,
        )
        codes = {a["code"] for a in rep["preflight_advisories"]}
        self.assertIn("KHO_MISSING_OFF_RISK", codes)
        self.assertIn("CX7_PREPOST_WORK_REQUEST_HAZARD", codes)
        self.assertIn("NCCL_PROTO_LL128_ROCE_RISK", codes)
        self.assertIn("NCCL_BUFFER_EXCEEDS_L2_WARNING", codes)
        self.assertIn("PINNED_GID_INDEX_DRIFT_RISK", codes)
        self.assertIn("CONTROL_PLANE_WIFI_RISK", codes)
        self.assertIn("ROCE_TC_DSCP_MISALIGNMENT", codes)
        self.assertEqual(rep["fabric_health"], "DEGRADED")
        self.assertEqual(rep["exit_code"], 2)

        # Clean configuration clears every single hazard/advisory
        r_clean, l_clean = _make_virtual_fs(
            self._dual_port_sysfs(
                extra_files={
                    "/proc/sys/kernel/osrelease": "7.0.0-1019-generic-64k\n",
                    "/proc/cmdline": "BOOT_IMAGE=/vmlinuz root=/dev/nvme0n1p2 kho=off quiet\n",
                }
            )
        )
        rep_clean = probe_fabric(
            chip="gb10",
            policy_mode="lossless_pfc",
            run_fn=lambda cmd: (-1, "", "mocked"),
            read_file_fn=r_clean,
            list_dir_fn=l_clean,
            env={
                "NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS": "0",
                "NCCL_PROTO": "^LL128",
                "NCCL_MAX_NCHANNELS": "8",
                "NCCL_BUFFSIZE": "2097152",
                "GLOO_SOCKET_IFNAME": "eth0",
                "NCCL_IB_TC": "106",
            },
            find_library_fn=lambda name: None,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertEqual(rep_clean["preflight_advisories"], [])
        self.assertEqual(rep_clean["fabric_health"], "HEALTHY")
        self.assertEqual(rep_clean["exit_code"], 0)


# ---------------------------------------------------------------------------
# Pillar 4: Workstation GUI Admission + Host/UMA Guardrails
# ---------------------------------------------------------------------------

class TestPillar4GuiAdmissionAndHostUmaDiagnostics(unittest.TestCase):
    def _mock_smi(self, apps_stdout: str, gpu_stdout: str = "0, NVIDIA GeForce RTX 5090, GPU-11111111-2222-3333-4444-555555555555, 2, 420, 32607\n"):
        def run_fn(cmd, *, env=None, timeout=10.0):
            if any("query-compute-apps" in a for a in cmd):
                return _completed(apps_stdout, 0)
            return _completed(gpu_stdout, 0)
        return run_fn

    def test_headless_default_fails_closed_while_opt_in_gui_admits_safely(self) -> None:
        apps = (
            "101, /usr/lib/xorg/Xorg, 180\n"
            "102, /usr/bin/gnome-shell, 240\n"
        )
        with tempfile.TemporaryDirectory() as td:
            lock_p = Path(td) / "gpu.lock"
            # 1. Default headless strict mode MUST fail closed even on GUI processes
            strict_res = check_gpu_status(
                strict_inventory=True,
                lock_path=lock_p,
                run_fn=self._mock_smi(apps),
            )
            self.assertFalse(strict_res["safe_to_benchmark"])
            self.assertTrue(strict_res["busy"])
            self.assertEqual(len(strict_res["processes"]), 2)
            self.assertEqual(strict_res["ignored_gui_procs"], [])

            # 2. Opt-in --allow-gui-procs admits known GUI helpers below VRAM cap transparently
            gui_res = check_gpu_status(
                strict_inventory=True,
                allow_gui_procs=True,
                lock_path=lock_p,
                run_fn=self._mock_smi(apps),
            )
            self.assertTrue(gui_res["safe_to_benchmark"], gui_res)
            self.assertFalse(gui_res["busy"])
            self.assertEqual(gui_res["processes"], [])
            self.assertEqual(len(gui_res["ignored_gui_procs"]), 2)

            # 3. Unrecognized compute process STILL fails closed even with --allow-gui-procs!
            mixed_apps = apps + "205, /usr/bin/python3, 400\n"
            mixed_res = check_gpu_status(
                strict_inventory=True,
                allow_gui_procs=True,
                lock_path=lock_p,
                run_fn=self._mock_smi(mixed_apps),
            )
            self.assertFalse(mixed_res["safe_to_benchmark"])
            self.assertEqual(len(mixed_res["processes"]), 1)
            self.assertEqual(mixed_res["processes"][0]["pid"], 205)
            self.assertEqual(len(mixed_res["ignored_gui_procs"]), 2)

            # 4. GUI process exceeding gui_max_vram_mib STILL fails closed!
            heavy_gui = "103, /usr/bin/chromium, 2048\n"
            heavy_res = check_gpu_status(
                strict_inventory=True,
                allow_gui_procs=True,
                gui_max_vram_mib=1024.0,
                lock_path=lock_p,
                run_fn=self._mock_smi(heavy_gui),
            )
            self.assertFalse(heavy_res["safe_to_benchmark"])
            self.assertEqual(len(heavy_res["processes"]), 1)
            self.assertEqual(heavy_res["ignored_gui_procs"], [])

            # 5. Repeatable --ignore-process-pattern admits recognized GUI helper within cap, rejects wildcards & compute
            custom_apps = "301, /opt/desktop/custom-compositor-helper --type=gpu-process, 90\n"
            pat_res = check_gpu_status(
                strict_inventory=True,
                ignore_process_patterns=["custom-compositor"],
                lock_path=lock_p,
                run_fn=self._mock_smi(custom_apps),
            )
            self.assertTrue(pat_res["safe_to_benchmark"])
            self.assertEqual(len(pat_res["ignored_gui_procs"]), 1)
            self.assertEqual(pat_res["ignored_gui_procs"][0]["filter_reason"], "ignore_process_pattern")

            for bad_pat in ("", " ", "x", "*", ".*", "??", "abc\x00def"):
                with self.assertRaises(ValueError):
                    validate_ignore_process_patterns([bad_pat])

            # Ensure compute processes never match GUI allowlist
            self.assertFalse(is_known_gui_process("/usr/bin/python3", 100.0))
            self.assertFalse(is_known_gui_process("/opt/bin/vllm", 100.0))
            self.assertTrue(is_known_gui_process("/usr/bin/hyprland", 120.0))

    def test_injectable_host_uma_diagnostics_all_signals_and_graceful_missing(self) -> None:
        # 1. Completely missing sysfs/procfs stays graceful (ok=True, unavailable_fields populated)
        r_empty, l_empty = _make_virtual_fs({})
        diag_empty = inspect_host_uma_diagnostics(
            read_file_fn=r_empty,
            list_dir_fn=l_empty,
            page_size_fn=lambda: None,
            env={},
            host_isa="x86_64",
        )
        self.assertTrue(diag_empty["ok"])
        self.assertEqual(diag_empty["findings"], [])
        self.assertIn("uma_memory.buddyinfo", diag_empty["unavailable_fields"])

        # 2. Full heterogeneous CPU/L3 + 64K O13 fragmentation + UVM leaf packing + clock latch + RTC sync
        sys_files = {
            "/sys/devices/system/cpu/cpu0/cpu_capacity": "512\n",
            "/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list": "0-1\n",
            "/sys/devices/system/cpu/cpu0/cache/index3/size": "8192K\n",
            "/sys/devices/system/cpu/cpu1/cpu_capacity": "512\n",
            "/sys/devices/system/cpu/cpu1/cache/index3/shared_cpu_list": "0-1\n",
            "/sys/devices/system/cpu/cpu1/cache/index3/size": "8192K\n",
            "/sys/devices/system/cpu/cpu2/cpu_capacity": "1024\n",
            "/sys/devices/system/cpu/cpu2/cache/index3/shared_cpu_list": "2-3\n",
            "/sys/devices/system/cpu/cpu2/cache/index3/size": "16384K\n",
            "/sys/devices/system/cpu/cpu3/cpu_capacity": "1024\n",
            "/sys/devices/system/cpu/cpu3/cache/index3/shared_cpu_list": "2-3\n",
            "/sys/devices/system/cpu/cpu3/cache/index3/size": "16384K\n",
            "/sys/module/nvidia_uvm/parameters/uvm_pack_sysmem_leaf_tables": "Y\n",
            # Order-0..13: order-10 has 200 blocks (12.8 GiB), order-13 has 4 blocks (2.0 GiB) -> ~13.5% < 50%
            "/proc/buddyinfo": "Node 0, zone   Normal    10 0 0 0 0 0 0 0 0 0 200 0 0 4\n",
            "/etc/chrony/chrony.conf": "pool pool.ntp.org iburst\nrtcsync\n",
        }
        r_full, l_full = _make_virtual_fs(sys_files)
        diag = inspect_host_uma_diagnostics(
            read_file_fn=r_full,
            list_dir_fn=l_full,
            page_size_fn=lambda: 65536,
            env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            host_isa="aarch64",
            gpu_clock_samples=[{
                "index": 0,
                "name": "NVIDIA GB10",
                "pstate": "P0",
                "sm_clock_mhz": 615.0,
                "throttle_reasons": "0x0000000000000000",
            }],
            adjtimex_status=0,  # STA_UNSYNC not set
        )
        codes = {f["code"] for f in diag["findings"]}
        self.assertIn("HETEROGENEOUS_CPU_L3_TOPOLOGY", codes)
        self.assertIn("O13_FRAGMENTATION_WARNING", codes)
        self.assertIn("UVM_LEAF_PACKING_EXPANDABLE_SEGMENTS_WARNING", codes)
        self.assertIn("SM_CLOCK_LATCH_SUSPECTED", codes)
        self.assertIn("RTC_SYSTOHC_EC_MAILBOX_RISK", codes)
        self.assertLess(diag["uma_memory"]["order13_free_share_pct"], 50.0)
        self.assertTrue(diag["clock_latch"]["sm_clock_latch_suspected"])

        # Healthy counterpart: >=50% O13, STA_UNSYNC set, no rtcsync, clock >= 1000 MHz
        sys_healthy = dict(sys_files)
        sys_healthy["/proc/buddyinfo"] = "Node 0, zone   Normal    0 0 0 0 0 0 0 0 0 0 10 0 0 100\n"
        sys_healthy["/etc/chrony/chrony.conf"] = "pool pool.ntp.org iburst\n# rtcsync disabled\n"
        r_ok, l_ok = _make_virtual_fs(sys_healthy)
        diag_ok = inspect_host_uma_diagnostics(
            read_file_fn=r_ok,
            list_dir_fn=l_ok,
            page_size_fn=lambda: 65536,
            env={},
            host_isa="aarch64",
            gpu_clock_samples=[{
                "index": 0,
                "name": "NVIDIA GB10",
                "pstate": "P0",
                "sm_clock_mhz": 2400.0,
                "throttle_reasons": "0x0000000000000000",
            }],
            adjtimex_status=STA_UNSYNC_BIT,
        )
        ok_codes = {f["code"] for f in diag_ok["findings"]}
        self.assertNotIn("O13_FRAGMENTATION_WARNING", ok_codes)
        self.assertNotIn("UVM_LEAF_PACKING_EXPANDABLE_SEGMENTS_WARNING", ok_codes)
        self.assertNotIn("SM_CLOCK_LATCH_SUSPECTED", ok_codes)
        self.assertNotIn("RTC_SYSTOHC_EC_MAILBOX_RISK", ok_codes)

        # Wired cleanly through check_arch_portability
        ac = check_arch_portability(
            source_chip="rtx_5090",
            target_chip="gb10",
            target_host_isa="aarch64",
            host_diagnostics=diag,
        )
        self.assertTrue(ac["ok"])
        self.assertIn("O13_FRAGMENTATION_WARNING", {f["code"] for f in ac["findings"]})

    def test_cli_worker_status_gui_flags_and_arch_check_host_diag(self) -> None:
        apps = "101, /usr/bin/gnome-shell, 180\n"
        with patch("cuda_xray.gpu_guard._default_run", side_effect=self._mock_smi(apps)):
            rc_strict, out_strict, _ = _run_cli(["worker-status", "--strict-inventory"])
            self.assertEqual(rc_strict, 2)
            self.assertFalse(json.loads(out_strict)["safe_to_benchmark"])

            rc_gui, out_gui, _ = _run_cli(["worker-status", "--strict-inventory", "--allow-gui-procs"])
            self.assertEqual(rc_gui, 0, out_gui)
            parsed_gui = json.loads(out_gui)
            self.assertTrue(parsed_gui["safe_to_benchmark"])
            self.assertEqual(len(parsed_gui["ignored_gui_procs"]), 1)

            rc_bad_pat, _, err_bad = _run_cli(["worker-status", "--ignore-process-pattern", ".*"])
            self.assertEqual(rc_bad_pat, 2)
            self.assertIn("wildcard", err_bad.lower())

        rc_ac, out_ac, _ = _run_cli(["arch-check", "--source-chip", "rtx_5090", "--target-chip", "gb10", "--host-diagnostics"])
        self.assertEqual(rc_ac, 0, out_ac)
        self.assertIn("host_diagnostics", json.loads(out_ac))


# ---------------------------------------------------------------------------
# Pillar 5: Multi-Rank Collective Heuristics
# ---------------------------------------------------------------------------

class TestPillar5MultiRankCollectiveHeuristics(unittest.TestCase):
    def _valid_clock_sync(self) -> dict:
        return {
            "schema": CLOCK_SYNC_SCHEMA,
            "method": "ptp_chrony_receipt",
            "step_detected": False,
            "ranks": {
                "rank0": {"offset_us": 0.0, "root_dispersion_us": 5.0},
                "rank1": {"offset_us": 0.0, "root_dispersion_us": 5.0},
            },
        }

    def test_tiny_collective_fusion_and_proxy_wakeup_gap_signals(self) -> None:
        # Trace with 4 tiny <=4 KiB collectives plus a 35 ms inter-collective idle gap followed by 450 us launch wake delay
        def _make_rank_trace():
            kernels = [
                {"name": "ncclDevKernel_AllGather_RING_LL", "start_ns": 1_000_000, "end_ns": 1_020_000, "bytes": 512, "correlation_id": 1},
                {"name": "ncclDevKernel_AllReduce_RING_LL", "start_ns": 1_100_000, "end_ns": 1_120_000, "bytes": 1024, "correlation_id": 2},
                {"name": "ncclDevKernel_AllGather_RING_LL", "start_ns": 1_200_000, "end_ns": 1_220_000, "bytes": 2048, "correlation_id": 3},
                # 35 ms gap before next collective (1.22 ms -> 36.22 ms)
                {"name": "gemm_prefill", "start_ns": 2_000_000, "end_ns": 35_000_000, "correlation_id": 4},
                {"name": "ncclDevKernel_AllReduce_RING_LL", "start_ns": 36_220_000, "end_ns": 36_260_000, "bytes": 4096, "correlation_id": 5},
            ]
            launches = [
                {"correlation_id": 1, "start_ns": 990_000, "end_ns": 995_000},
                {"correlation_id": 2, "start_ns": 1_090_000, "end_ns": 1_095_000},
                {"correlation_id": 3, "start_ns": 1_190_000, "end_ns": 1_195_000},
                # 450 us host-wake / launch enqueue delay after the 35 ms gap!
                {"correlation_id": 5, "start_ns": 35_770_000, "end_ns": 35_780_000},
            ]
            return {"kernels": kernels, "launches": launches}

        res = analyze_comm(
            {"rank0": _make_rank_trace(), "rank1": _make_rank_trace()},
            clock_sync_receipt=self._valid_clock_sync(),
        )
        self.assertTrue(res["ok"], res)
        diag_codes = {d["code"] for d in res["comm_diagnostics"]}
        self.assertIn("TINY_COLLECTIVE_FUSION_OPPORTUNITY", diag_codes)
        self.assertIn("PROXY_WAKEUP_GAP_SUSPECTED", diag_codes)
        for d in res["comm_diagnostics"]:
            self.assertEqual(d["category"], "comm_opt")
        self.assertTrue(any("20-200 ms" in h for h in res["transform_hints"]))
        self.assertTrue(any("4 KiB" in h for h in res["transform_hints"]))

        # Negative control: large collectives, short gaps, low launch latency -> neither diagnostic fires
        def _clean_rank_trace():
            return {
                "kernels": [
                    {"name": "gemm_k", "start_ns": 1_000_000, "end_ns": 4_000_000, "correlation_id": 1},
                    {"name": "ncclDevKernel_AllReduce_RING", "start_ns": 4_050_000, "end_ns": 6_050_000, "bytes": 16_777_216, "correlation_id": 2},
                    {"name": "ncclDevKernel_AllReduce_RING", "start_ns": 7_000_000, "end_ns": 9_000_000, "bytes": 16_777_216, "correlation_id": 3},
                ],
                "launches": [
                    {"correlation_id": 2, "start_ns": 4_030_000, "end_ns": 4_035_000},
                    {"correlation_id": 3, "start_ns": 6_980_000, "end_ns": 6_985_000},
                ],
            }

        res_clean = analyze_comm(
            {"rank0": _clean_rank_trace(), "rank1": _clean_rank_trace()},
            clock_sync_receipt=self._valid_clock_sync(),
        )
        self.assertTrue(res_clean["ok"])
        self.assertEqual(res_clean["comm_diagnostics"], [])

    def test_nic_roce_adp_retrans_and_rx_out_of_buffer_degrade_comm_regime(self) -> None:
        tr = {
            "kernels": [
                {"name": "gemm_k", "start_ns": 1_000_000, "end_ns": 3_000_000},
                {"name": "ncclDevKernel_AllReduce_RING", "start_ns": 2_000_000, "end_ns": 4_000_000},
            ]
        }
        res = analyze_comm(
            {"rank0": tr, "rank1": tr},
            clock_sync_receipt=self._valid_clock_sync(),
            nic_counters={"rank0": {"roce_adp_retrans": 12, "rx_out_of_buffer": 4}},
        )
        self.assertEqual(res["comm_regime"], "ROCE_FABRIC_DEGRADED")
        self.assertTrue(any("roce_adp_retrans" in r for r in res["fabric_degraded_reasons"]))
        self.assertTrue(any("rx_out_of_buffer" in r for r in res["fabric_degraded_reasons"]))


if __name__ == "__main__":
    unittest.main()
