"""Offline CPU-only unit, CLI, and fixture regression tests for cuda-xray v0.4.0:
  - Part A: Intra-node multi-GPU topology, P2P/ACS/ReBAR/NUMA, unusual CUDA configs (`topo.py` + `topo-info`)
  - Part B5: Analytical parallelism advisor (`parallelism.py` + `parallel-plan`) & `dossier.py` cross-links

100% offline CPU-only (zero GPU execution, zero remote SSH calls).
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import cli, dossier, fabric, parallelism, topo


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _make_fake_env(
    *,
    query_csv: str = "",
    topo_text: str = "",
    nvlink_text: str = "",
    lspci_text: str = "",
    files: dict[str, str] | None = None,
    dirs: dict[str, list[str]] | None = None,
    env: dict[str, str] | None = None,
):
    files_map = dict(files or {})
    dirs_map = dict(dirs or {})

    def run_fn(cmd):
        if cmd[:1] == ["nvidia-smi"]:
            if any(str(a).startswith("--query-gpu=") for a in cmd):
                return (0, query_csv, "") if query_csv else (1, "", "nvidia-smi unavailable")
            if cmd[1:3] == ["topo", "-m"]:
                return (0, topo_text, "") if topo_text else (1, "", "topo unavailable")
            if cmd[1:3] == ["nvlink", "-s"]:
                return (0, nvlink_text, "") if nvlink_text else (1, "", "nvlink not supported")
        if cmd[:1] == ["lspci"]:
            return (0, lspci_text, "") if lspci_text else (127, "", "lspci not found")
        return (127, "", f"unexpected cmd: {cmd}")

    def read_file_fn(path: str) -> str | None:
        return files_map.get(path)

    def list_dir_fn(path: str) -> list[str] | None:
        return dirs_map.get(path)

    return run_fn, read_file_fn, list_dir_fn, dict(env or {})


class TestV040TopologyAndUnusualConfigs(unittest.TestCase):
    def test_non_power_of_two_and_asymmetric_pcie_topology(self) -> None:
        query_csv = "\n".join([
            "0, GPU-00000000-0000-0000-0000-000000000000, NVIDIA GeForce RTX 4090, 00000000:01:00.0, 24564, 4, 4, 16, 16, 8.9, Disabled, Default",
            "1, GPU-00000000-0000-0000-0000-000000000001, NVIDIA GeForce RTX 4090, 00000000:02:00.0, 24564, 4, 4, 16, 16, 8.9, Disabled, Default",
            "2, GPU-00000000-0000-0000-0000-000000000002, NVIDIA GeForce RTX 4090, 00000000:81:00.0, 24564, 4, 4, 16, 16, 8.9, Disabled, Default",
        ])
        topo_text = (
            "\tGPU0\tGPU1\tGPU2\tCPU Affinity\tNUMA Affinity\n"
            "GPU0\t X \tPIX\tSYS\t0-31\t0\n"
            "GPU1\tPIX\t X \tSYS\t0-31\t0\n"
            "GPU2\tSYS\tSYS\t X \t32-63\t1\n"
        )
        run_fn, rf, ld, env = _make_fake_env(
            query_csv=query_csv,
            topo_text=topo_text,
            files={
                "/sys/bus/pci/devices/0000:01:00.0/numa_node": "0\n",
                "/sys/bus/pci/devices/0000:02:00.0/numa_node": "0\n",
                "/sys/bus/pci/devices/0000:81:00.0/numa_node": "1\n",
            },
            dirs={"/sys/kernel/iommu_groups": ["1", "2"]},
        )
        res = topo.probe_topology(run_fn=run_fn, read_file_fn=rf, list_dir_fn=ld, env=env)
        self.assertEqual(res["schema"], topo.TOPO_SCHEMA)
        self.assertTrue(res["ok"])
        self.assertEqual(res["gpu_count"], 3)
        codes = set(res["diagnostic_codes"])
        self.assertIn("NON_POWER_OF_TWO_GPU_COUNT", codes)
        self.assertIn("ASYMMETRIC_PCIE_TOPOLOGY", codes)
        self.assertIn("CROSS_NUMA_GPU_TOPOLOGY", codes)
        # Optimal ordering puts GPU0 & GPU1 (PIX pair) adjacent first
        ordered = res["recommended_ordering"]["ordered_indices"]
        self.assertEqual(set(ordered[:2]), {0, 1})
        self.assertEqual(ordered[2], 2)

    def test_heterogeneous_vram_mixed_cc_and_pcie_links(self) -> None:
        query_csv = "\n".join([
            "0, GPU-aaaa0000-0000-0000-0000-000000000001, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 00000000:01:00.0, 97887, 5, 5, 16, 16, 12.0, [N/A], Default",
            "1, GPU-aaaa0000-0000-0000-0000-000000000002, NVIDIA GeForce RTX 4090, 00000000:02:00.0, 24564, 4, 4, 8, 16, 8.9, [N/A], Default",
        ])
        topo_text = (
            "\tGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\n"
            "GPU0\t X \tPHB\t0-15\t0\n"
            "GPU1\tPHB\t X \t0-15\t0\n"
        )
        run_fn, rf, ld, env = _make_fake_env(query_csv=query_csv, topo_text=topo_text)
        res = topo.probe_topology(run_fn=run_fn, read_file_fn=rf, list_dir_fn=ld, env=env)
        codes = set(res["diagnostic_codes"])
        self.assertIn("MIXED_COMPUTE_CAPABILITY", codes)
        self.assertIn("HETEROGENEOUS_VRAM", codes)
        self.assertIn("HETEROGENEOUS_PCIE_LINKS", codes)
        self.assertIn("PCIE_LINK_DOWNGRADED", codes)
        hv = next(d for d in res["diagnostics"] if d["code"] == "HETEROGENEOUS_VRAM")
        # 96 GiB + 24 GiB -> proportional PP weights ~0.80 / 0.20, TP ceiling ~2 * 24 GiB
        self.assertAlmostEqual(hv["evidence"]["proportional_pp_weights"]["GPU0"], 0.7994, places=2)
        self.assertAlmostEqual(hv["evidence"]["proportional_pp_weights"]["GPU1"], 0.2006, places=2)
        self.assertLess(hv["evidence"]["tp_usable_vram_gib"], 50.0)

    def test_low_bw_riser_egpu_and_downgraded_pcie(self) -> None:
        query_csv = "\n".join([
            "0, GPU-bbbb0000-0000-0000-0000-000000000001, NVIDIA GeForce RTX 5090, 00000000:01:00.0, 32607, 5, 5, 16, 16, 12.0, [N/A], Default",
            "1, GPU-bbbb0000-0000-0000-0000-000000000002, NVIDIA GeForce RTX 5090, 00000000:05:00.0, 32607, 3, 5, 4, 16, 12.0, [N/A], Default",
        ])
        run_fn, rf, ld, env = _make_fake_env(query_csv=query_csv)
        res = topo.probe_topology(run_fn=run_fn, read_file_fn=rf, list_dir_fn=ld, env=env)
        codes = set(res["diagnostic_codes"])
        self.assertIn("LOW_BANDWIDTH_PCIE_LINK", codes)
        self.assertIn("PCIE_LINK_DOWNGRADED", codes)
        self.assertEqual(res["recommended_ordering"]["tp_excluded_low_bw_indices"], [1])
        self.assertEqual(res["recommended_ordering"]["tp_eligible_indices"], [0])

    def test_acs_p2p_blocker_rebar_and_nccl_shm_fallback_plus_negative_control(self) -> None:
        query_csv = "\n".join([
            "0, GPU-cccc0000-0000-0000-0000-000000000001, NVIDIA GeForce RTX 5090, 00000000:01:00.0, 32607, 5, 5, 16, 16, 12.0, [N/A], Default",
            "1, GPU-cccc0000-0000-0000-0000-000000000002, NVIDIA GeForce RTX 5090, 00000000:02:00.0, 32607, 5, 5, 16, 16, 12.0, [N/A], Default",
        ])
        topo_text = (
            "\tGPU0\tGPU1\tNIC0\tCPU Affinity\tNUMA Affinity\n"
            "GPU0\t X \tPIX\tPIX\t0-15\t0\n"
            "GPU1\tPIX\t X \tSYS\t0-15\t0\n"
            "NIC0\tPIX\tSYS\t X \n"
            "NIC Legend:\n"
            "  NIC0: mlx5_0\n"
        )
        lspci_acs_on = (
            "0000:00:01.0 PCI bridge: Root Port\n"
            "\tBus: primary=00, secondary=01, subordinate=03, sec-latency=0\n"
            "\tCapabilities: [180 v1] Access Control Services\n"
            "\t\tACSCap: SrcValid+ TransBlk+ ReqRedir+ CmpltRedir+ UpstreamFwd+ EgressCtrl- DirectTrans-\n"
            "\t\tACSCtl: SrcValid+ TransBlk- ReqRedir+ CmpltRedir+ UpstreamFwd+ EgressCtrl- DirectTrans-\n"
            "0000:01:00.0 VGA compatible controller: NVIDIA RTX 5090\n"
            "\tCapabilities: [bb0 v1] Physical Resizable BAR\n"
            "\t\tBAR 1: current size: 32GB, supported: 256MB 512MB 1GB 2GB 4GB 8GB 16GB 32GB\n"
        )
        nccl_shm_log = (
            "ws01:100:100 [0] NCCL INFO Channel 00/02 : 0 1\n"
            "ws01:100:100 [0] NCCL INFO Channel 00 : 0[0] -> 1[1] via SHM/direct/direct\n"
            "ws01:100:100 [0] NCCL INFO Channel 01 : 0[0] -> 1[1] via SHM/direct/direct\n"
        )
        run_fn, rf, ld, env = _make_fake_env(
            query_csv=query_csv,
            topo_text=topo_text,
            lspci_text=lspci_acs_on,
            files={"/sys/class/infiniband/mlx5_0/device/numa_node": "1\n", "/sys/bus/pci/devices/0000:01:00.0/numa_node": "0\n"},
            dirs={"/sys/kernel/iommu_groups": ["0", "1"], "/sys/class/infiniband": ["mlx5_0"]},
        )
        res = topo.probe_topology(
            run_fn=run_fn,
            read_file_fn=rf,
            list_dir_fn=ld,
            env=env,
            nccl_log_text=nccl_shm_log,
            p2p_matrix=[[1, 0], [0, 1]],
        )
        codes = set(res["diagnostic_codes"])
        self.assertIn("PCIE_ACS_P2P_BLOCKED", codes)
        self.assertIn("NCCL_P2P_FALLBACK_TO_SHM", codes)
        self.assertIn("GPU_NIC_NUMA_MISMATCH", codes)
        self.assertEqual(res["p2p_status"], "shm_fallback")
        self.assertTrue(res["gpus"][0]["resizable_bar"]["enabled"])
        self.assertEqual(res["gpus"][0]["resizable_bar"]["size"], "32GB")

        # Negative control: ACS disabled, P2P/CUMEM active, matching NUMA -> clean pcie_p2p!
        lspci_acs_off = lspci_acs_on.replace(
            "ACSCtl: SrcValid+ TransBlk- ReqRedir+ CmpltRedir+ UpstreamFwd+",
            "ACSCtl: SrcValid- TransBlk- ReqRedir- CmpltRedir- UpstreamFwd-",
        )
        nccl_p2p_log = (
            "ws01:100:100 [0] NCCL INFO Channel 00/02 : 0 1\n"
            "ws01:100:100 [0] NCCL INFO Channel 00 : 0[0] -> 1[1] via P2P/CUMEM\n"
            "ws01:100:100 [0] NCCL INFO Channel 01 : 0[0] -> 1[1] via P2P/IPC\n"
        )
        topo_clean = "\tGPU0\tGPU1\nGPU0\t X \tPIX\nGPU1\tPIX\t X \n"
        run_fn2, rf2, ld2, env2 = _make_fake_env(
            query_csv=query_csv, topo_text=topo_clean, lspci_text=lspci_acs_off
        )
        res_clean = topo.probe_topology(
            run_fn=run_fn2, read_file_fn=rf2, list_dir_fn=ld2, env=env2,
            nccl_log_text=nccl_p2p_log, p2p_matrix=[[1, 1], [1, 1]],
        )
        self.assertNotIn("PCIE_ACS_P2P_BLOCKED", res_clean["diagnostic_codes"])
        self.assertNotIn("NCCL_P2P_FALLBACK_TO_SHM", res_clean["diagnostic_codes"])
        self.assertEqual(res_clean["p2p_status"], "pcie_p2p")
        self.assertEqual(res_clean["nccl_transports"]["breakdown"]["p2p_cumem"], 1)
        self.assertEqual(res_clean["nccl_transports"]["breakdown"]["p2p_ipc"], 1)

    def test_nvlink_and_nvls_parsing(self) -> None:
        query_csv = "\n".join([
            "0, GPU-dddd0000-0000-0000-0000-000000000001, NVIDIA GeForce RTX 3090, 00000000:01:00.0, 24576, 4, 4, 16, 16, 8.6, Disabled, Default",
            "1, GPU-dddd0000-0000-0000-0000-000000000002, NVIDIA GeForce RTX 3090, 00000000:02:00.0, 24576, 4, 4, 16, 16, 8.6, Disabled, Default",
        ])
        topo_text = "\tGPU0\tGPU1\nGPU0\t X \tNV4\nGPU1\tNV4\t X \n"
        nvlink_text = (
            "GPU 0: NVIDIA GeForce RTX 3090 (UUID: GPU-dddd0000-0000-0000-0000-000000000001)\n"
            "\t Link 0: 14.062 GB/s\n"
            "\t Link 1: 14.062 GB/s\n"
            "\t Link 2: 14.062 GB/s\n"
            "\t Link 3: 14.062 GB/s\n"
            "GPU 1: NVIDIA GeForce RTX 3090 (UUID: GPU-dddd0000-0000-0000-0000-000000000002)\n"
            "\t Link 0: 14.062 GB/s\n"
            "\t Link 1: <inactive>\n"
        )
        nccl_nvls = "ws01:10:10 [0] NCCL INFO Channel 00 : 0[0] -> 1[1] via NVLS\n"
        run_fn, rf, ld, env = _make_fake_env(query_csv=query_csv, topo_text=topo_text, nvlink_text=nvlink_text)
        res = topo.probe_topology(run_fn=run_fn, read_file_fn=rf, list_dir_fn=ld, env=env, nccl_log_text=nccl_nvls)
        self.assertEqual(res["p2p_status"], "nvlink")
        self.assertEqual(res["gpus"][0]["nvlink"]["active_links"], 4)
        self.assertEqual(res["gpus"][1]["nvlink"]["inactive_links"], 1)
        self.assertTrue(res["nccl_transports"]["nvls_detected"])
        # Also verify fabric.parse_nccl_debug_transport classifies NVLS cleanly
        fab_nccl = fabric.parse_nccl_debug_transport(nccl_nvls)
        self.assertTrue(fab_nccl["nvls_detected"])
        self.assertEqual(fab_nccl["local_transport_breakdown"]["nvls"], 1)

    def test_mig_mps_wsl2_vgpu_cvd_subset_and_uma_degradation(self) -> None:
        # WSL2 + MIG + MPS + vGPU + CUDA_VISIBLE_DEVICES subset + missing lspci/sysfs
        query_csv = "\n".join([
            "0, GPU-eeee0000-0000-0000-0000-000000000001, GRID RTX6000-8Q, 00000000:01:00.0, [N/A], [N/A], [N/A], [N/A], [N/A], 8.9, Enabled, Default",
            "1, GPU-eeee0000-0000-0000-0000-000000000002, NVIDIA GB10, 00000000:02:00.0, [Not Supported], [N/A], [N/A], [N/A], [N/A], 12.1, Disabled, Default",
        ])
        run_fn, rf, ld, env = _make_fake_env(
            query_csv=query_csv,
            files={
                "/proc/version": "Linux version 5.15.153.1-microsoft-standard-WSL2",
                "/proc/meminfo": "MemTotal:       134217728 kB\n",
            },
            env={
                "WSL_DISTRO_NAME": "Ubuntu",
                "CUDA_MPS_PIPE_DIRECTORY": "/tmp/nvidia-mps",
                "CUDA_VISIBLE_DEVICES": "1",
            },
        )
        res = topo.probe_topology(run_fn=run_fn, read_file_fn=rf, list_dir_fn=ld, env=env)
        self.assertTrue(res["ok"])
        codes = set(res["diagnostic_codes"])
        self.assertIn("MIG_ACTIVE", codes)
        self.assertIn("MPS_ACTIVE", codes)
        self.assertIn("WSL2_ENVIRONMENT", codes)
        self.assertIn("VGPU_ENVIRONMENT", codes)
        self.assertIn("CUDA_VISIBLE_DEVICES_SUBSET", codes)
        self.assertIn("MIXED_UMA_DISCRETE", codes)
        # Physical indices preserved even when CUDA_VISIBLE_DEVICES="1"
        self.assertEqual([g["index"] for g in res["gpus"]], [0, 1])
        # GB10 UMA picked up MemTotal fallback (128 GiB)
        self.assertAlmostEqual(res["gpus"][1]["memory_total_gib"], 128.0, places=1)
        # Restricted tools/sysfs explicitly listed in unavailable_fields
        self.assertIn("lspci_vvv", res["unavailable_fields"])
        self.assertIn("sysfs_iommu_groups", res["unavailable_fields"])
        self.assertIn("sysfs_pci_devices", res["unavailable_fields"])

    def test_cli_topo_info_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nccl_f = root / "nccl.log"
            nccl_f.write_text("h:1:1 [0] NCCL INFO Channel 00 : 0[0] -> 1[1] via P2P/Direct\n", encoding="utf-8")
            p2p_f = root / "p2p.json"
            p2p_f.write_text(json.dumps([[1, 1], [1, 1]]), encoding="utf-8")
            out_f = root / "topo.json"
            fake_report = topo.probe_topology(
                run_fn=_make_fake_env(
                    query_csv="0, GPU-1, NVIDIA GeForce RTX 5090, 00000000:01:00.0, 32607, 5, 5, 16, 16, 12.0, Disabled, Default\n"
                              "1, GPU-2, NVIDIA GeForce RTX 5090, 00000000:02:00.0, 32607, 5, 5, 16, 16, 12.0, Disabled, Default\n",
                    topo_text="\tGPU0\tGPU1\nGPU0\t X \tPIX\nGPU1\tPIX\t X \n",
                )[0],
                read_file_fn=lambda _: None,
                list_dir_fn=lambda _: None,
                env={},
                nccl_log_text=nccl_f.read_text(encoding="utf-8"),
                p2p_matrix=p2p_f.read_text(encoding="utf-8"),
                out_path=out_f,
            )
            with patch.object(cli, "probe_topology", return_value=fake_report):
                rc, out, _ = _run_cli([
                    "topo-info", "--nccl-log", str(nccl_f), "--p2p-matrix", str(p2p_f), "--out", str(out_f)
                ])
            self.assertEqual(rc, 0, out)
            summ = json.loads(out)
            self.assertEqual(summ["schema"], topo.TOPO_SCHEMA)
            self.assertEqual(summ["gpu_count"], 2)
            self.assertEqual(summ["p2p_status"], "pcie_p2p")


class TestV040ParallelismAdvisorAndDossierCrossLink(unittest.TestCase):
    def test_offline_gpu_specs_and_runtime_verified_false(self) -> None:
        for spec, expected_n in (
            ("rtx5090:2", 2),
            ("rtx5090,rtx4090", 2),
            ("rtx4090:3", 3),
            ("rtx-pro-6000-blackwell-workstation:2", 2),
            ("dgx-spark:4", 4),
        ):
            with self.subTest(spec=spec):
                plan = parallelism.plan_parallelism(
                    gpus_spec=spec,
                    layers=64,
                    hidden_size=5120,
                    kv_heads=8,
                    params_b=32.0,
                    quant_bits=4.0,
                    context_len=4096,
                    concurrency=2,
                )
                self.assertEqual(plan["schema"], parallelism.PARALLEL_PLAN_SCHEMA)
                self.assertFalse(plan["runtime_verified"])
                self.assertEqual(plan["gpu_count"], expected_n)
                self.assertIsNotNone(plan["recommended"])
                self.assertTrue(plan["recommended"]["fits"])

    def test_non_power_of_two_tp3_kv_head_divisibility(self) -> None:
        # kv_heads=8 is NOT divisible by TP=3 -> divisibility warning + replication multiplier
        p_bad = parallelism.plan_parallelism(
            gpus_spec="rtx4090:3",
            layers=80,
            hidden_size=8192,
            kv_heads=8,
            params_b=70.0,
            quant_bits=4.0,
            context_len=4096,
            concurrency=1,
        )
        tp3 = next(c for c in p_bad["candidates"] if c["layout"] == "tp" and c["tp"] == 3)
        self.assertFalse(tp3["divisibility"]["tp_power_of_two"])
        self.assertFalse(tp3["divisibility"]["kv_heads_divisible"])
        self.assertGreater(tp3["divisibility"]["kv_memory_multiplier"], 1.0)
        self.assertTrue(any("not divisible by TP=3" in w for w in tp3["warnings"]))

        # kv_heads=6 IS divisible by TP=3 -> clean KV divisibility
        p_good = parallelism.plan_parallelism(
            gpus_spec="rtx4090:3",
            layers=80,
            hidden_size=8192,
            kv_heads=6,
            vocab_size=120000,
            params_b=70.0,
            quant_bits=4.0,
            context_len=4096,
            concurrency=1,
        )
        tp3_ok = next(c for c in p_good["candidates"] if c["layout"] == "tp" and c["tp"] == 3)
        self.assertTrue(tp3_ok["divisibility"]["kv_heads_divisible"])
        self.assertEqual(tp3_ok["divisibility"]["kv_heads_per_rank"], 2)

    def test_heterogeneous_proportional_pp_split_vs_tp_ceiling(self) -> None:
        # 96 GiB + 32 GiB = 128 GiB aggregate; 105B @ 8-bit (~103 GiB) cannot fit single_gpu (96 GiB)
        # OR symmetric TP=2 (capped at 2*31=62 GiB), but DOES fit proportional PP=2 (~75% / 25% layers)!
        plan = parallelism.plan_parallelism(
            gpus_spec="rtx-pro-6000-blackwell-workstation,rtx5090",
            layers=80,
            hidden_size=8192,
            kv_heads=8,
            params_b=105.0,
            quant_bits=8.0,
            context_len=4096,
            concurrency=1,
        )
        single = next(c for c in plan["candidates"] if c["layout"] == "single_gpu")
        tp2 = next(c for c in plan["candidates"] if c["layout"] == "tp" and c["tp"] == 2)
        pp2 = next(c for c in plan["candidates"] if c["layout"] == "pp" and c["pp"] == 2)
        self.assertFalse(single["fits"])
        self.assertFalse(tp2["fits"])
        self.assertTrue(pp2["fits"])
        self.assertEqual(sum(pp2["layer_split"]), 80)
        self.assertGreater(pp2["layer_split"][0], pp2["layer_split"][1] * 2)
        self.assertEqual(plan["recommended"]["layout"], "pp")
        self.assertIn("HETEROGENEOUS_VRAM", plan["warning_codes"])

    def test_topo_file_low_bw_riser_and_moe_tp_ep_and_cli(self) -> None:
        query_csv = "\n".join([
            "0, GPU-f1, NVIDIA GeForce RTX 5090, 00000000:01:00.0, 32607, 5, 5, 16, 16, 12.0, Disabled, Default",
            "1, GPU-f2, NVIDIA GeForce RTX 5090, 00000000:02:00.0, 32607, 5, 5, 16, 16, 12.0, Disabled, Default",
            "2, GPU-f3, NVIDIA GeForce RTX 5090, 00000000:03:00.0, 32607, 5, 5, 16, 16, 12.0, Disabled, Default",
            "3, GPU-f4, NVIDIA GeForce RTX 5090, 00000000:04:00.0, 32607, 3, 5, 4, 16, 12.0, Disabled, Default",
        ])
        topo_text = (
            "\tGPU0\tGPU1\tGPU2\tGPU3\n"
            "GPU0\t X \tPIX\tPHB\tSYS\n"
            "GPU1\tPIX\t X \tPHB\tSYS\n"
            "GPU2\tPHB\tPHB\t X \tSYS\n"
            "GPU3\tSYS\tSYS\tSYS\t X \n"
        )
        run_fn, rf, ld, env = _make_fake_env(query_csv=query_csv, topo_text=topo_text)
        topo_rep = topo.probe_topology(run_fn=run_fn, read_file_fn=rf, list_dir_fn=ld, env=env)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            topo_p = root / "topo.json"
            topo_p.write_text(json.dumps(topo_rep), encoding="utf-8")
            out_p = root / "plan.json"
            rc, out, _ = _run_cli([
                "parallel-plan",
                "--topo-file", str(topo_p),
                "--layers", "64",
                "--hidden-size", "4096",
                "--kv-heads", "8",
                "--params-b", "110",
                "--quant-bits", "4",
                "--context-len", "8192",
                "--concurrency", "8",
                "--moe-experts", "8",
                "--active-experts", "2",
                "--out", str(out_p),
            ])
            self.assertEqual(rc, 0, out)
            summ = json.loads(out)
            self.assertFalse(summ["runtime_verified"])
            full = json.loads(out_p.read_text(encoding="utf-8"))
            layouts = {c["layout"] for c in full["candidates"]}
            self.assertTrue({"single_gpu", "tp", "pp", "hybrid_tp_pp", "tp_ep"}.issubset(layouts))
            self.assertIn("LOW_BANDWIDTH_PCIE_LINK", full["warning_codes"])
            self.assertEqual(full["tp_excluded_low_bw_gpu_indices"], [3])
            self.assertIsNotNone(full["tp_vs_pp_crossover"])

            # Verify dossier attaches non-authorizing topo_summary & parallel_plan_summary cleanly
            wm = root / "wm.json"
            dos = dossier.build_dossier(
                kernel_name="my_gemm",
                chip="rtx_5090",
                world_model_path=wm,
                topo_info=topo_rep,
                parallel_plan=full,
                hypothesis="test cross-link",
            )
            # Still blocks because no measured profile evidence (parallel_plan NEVER authorizes!)
            self.assertFalse(dos["authorized"])
            self.assertEqual(dos["topo_summary"]["gpu_count"], 4)
            self.assertFalse(dos["parallel_plan_summary"]["runtime_verified"])


if __name__ == "__main__":
    unittest.main()
