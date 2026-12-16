"""Offline CPU-only unit, CLI, and fixture regression tests for cuda-xray v0.4.0:
  - Part B1-B4: Single-host clock-sync fast path, TP=2/3/4/N, PP=2/3/4/N, EP/MoE diagnostics (`comm_analyzer.py`)
  - Part C: Multi-GPU-per-node `devices`, intra-node `node:gpu_index` clusters, `fleet topo`,
    per-node `allow_gui_procs`/`max_gui_mib`, safe `-J proxy_jump`/`-i identity_file`,
    N-rank placement metadata, and `fleet discover` (`fleet.py` + `cli.py`)

100% offline CPU-only (zero GPU execution, zero remote SSH calls).
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shlex
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import cli, comm_analyzer, fleet, gpu_guard


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _completed(data: str | dict, rc: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    out = data if isinstance(data, str) else json.dumps(data)
    return subprocess.CompletedProcess([], rc, out, stderr)


def _write_multi_gpu_sqlite(path: Path, *, include_p2p_memcpy: bool = False) -> None:
    con = sqlite3.connect(str(path))
    cur = con.cursor()
    cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    cur.execute(
        "CREATE TABLE TARGET_INFO_GPU (id INTEGER, uuid TEXT)"
    )
    cur.execute(
        'CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER, streamId INTEGER, shortName INTEGER)'
    )
    cur.execute(
        'CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER, streamId INTEGER, copyKind INTEGER, bytes INTEGER, srcDeviceId INTEGER, dstDeviceId INTEGER)'
    )
    cur.executemany("INSERT INTO StringIds VALUES (?, ?)", [
        (1, "gemm_f16_kernel"),
        (2, "ncclDevKernel_AllReduce_RING_LL"),
    ])
    cur.executemany("INSERT INTO TARGET_INFO_GPU VALUES (?, ?)", [
        (0, "GPU-11111111-1111-1111-1111-111111111111"),
        (1, "GPU-22222222-2222-2222-2222-222222222222"),
    ])
    if include_p2p_memcpy:
        # Staggered PP=2 pipeline on GPU0 & GPU1 with P2P memcpy handoffs
        cur.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)", [
            (1_000_000, 3_000_000, 0, 1, 7, 1),
            (3_500_000, 7_500_000, 1, 2, 7, 1),
        ])
        cur.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            (3_000_000, 3_500_000, 0, 1, 8, 10, 65536, 0, 1),
            (3_000_000, 3_500_000, 1, 2, 8, 10, 65536, 0, 1),
        ])
    else:
        # TP=2 compute + AllReduce on GPU0 & GPU1 (GPU1 starts AllReduce 500 us later -> straggler)
        cur.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)", [
            (1_000_000, 2_000_000, 0, 1, 7, 1),
            (2_000_000, 4_000_000, 0, 1, 8, 2),
            (1_000_000, 2_500_000, 1, 2, 7, 1),
            (2_500_000, 4_000_000, 1, 2, 8, 2),
        ])
    con.commit()
    con.close()


class TestV040CommAnalyzerSingleHostTpPpEp(unittest.TestCase):
    def test_single_host_fast_path_matching_host_and_multi_host_fail_closed(self) -> None:
        r0 = {
            "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-local-01",
            "kernels": [
                {"start_ns": 1_000_000, "end_ns": 2_000_000, "name": "gemm_f16"},
                {"start_ns": 2_000_000, "end_ns": 4_000_000, "name": "ncclDevKernel_AllReduce_RING_LL"},
            ],
        }
        r1 = {
            "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-local-01",
            "kernels": [
                {"start_ns": 1_000_000, "end_ns": 2_400_000, "name": "gemm_f16"},
                {"start_ns": 2_400_000, "end_ns": 4_000_000, "name": "ncclDevKernel_AllReduce_RING_LL"},
            ],
        }
        res = comm_analyzer.analyze_comm({"gpu0": r0, "gpu1": r1})
        self.assertTrue(res["ok"])
        self.assertTrue(res["authorized_for_dossier"])
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["clock_sync_mode"], "single_host_monotonic")
        self.assertEqual(res["clock_sync"]["clock_sync_mode"], "single_host_monotonic")
        self.assertTrue(res["clock_sync"]["verified"])
        self.assertEqual(res["summary"]["straggler_rank"], "gpu1")

        # Strict fail-closed: different host_ids MUST fail closed even if single_host=True!
        r1_other_host = dict(r1, host_id="ws-remote-02")
        res_multi = comm_analyzer.analyze_comm({"gpu0": r0, "gpu1": r1_other_host}, single_host=True)
        self.assertFalse(res_multi["ok"])
        self.assertFalse(res_multi["authorized_for_dossier"])
        self.assertEqual(res_multi["exit_code"], 2)
        self.assertEqual(res_multi["clock_sync"]["code"], "CLOCK_SKEW_UNVERIFIED")
        self.assertEqual(res_multi["comm_regime"], "UNVERIFIED")

        # Strict fail-closed: no host_id, no receipt, single_host=False -> fails closed
        r0_plain = {"kernels": r0["kernels"]}
        r1_plain = {"kernels": r1["kernels"]}
        res_unv = comm_analyzer.analyze_comm({"rank0": r0_plain, "rank1": r1_plain})
        self.assertFalse(res_unv["ok"])
        self.assertEqual(res_unv["exit_code"], 2)
        self.assertEqual(res_unv["clock_sync"]["code"], "CLOCK_SKEW_UNVERIFIED")

    def test_single_host_sqlite_split_by_device_id_via_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "multi.sqlite"
            _write_multi_gpu_sqlite(db, include_p2p_memcpy=False)
            rc, out, _ = _run_cli(["analyze-comm", "--single-host-sqlite", str(db)])
            self.assertEqual(rc, 0, out)
            d = json.loads(out)
            self.assertEqual(d["ranks"], 2)
            self.assertEqual(d["clock_sync_mode"], "single_host_monotonic")
            self.assertTrue(d["authorized_for_dossier"])
            self.assertEqual(d["summary"]["straggler_rank"], "gpu1")

    def test_tp_diagnostics_shm_fallback_small_allreduce_and_non_power_of_two(self) -> None:
        # 3 ranks (TP=3), 6 small 16 KiB AllReduces per step + asymmetric wait on gpu2 + SHM log
        def _make_rank(extra_wait_ns: int, pad: bool = False):
            kernels = []
            t = 1_000_000
            for i in range(6):
                comp_dur = 200_000 + (extra_wait_ns if i >= 0 else 0)
                kernels.append({"start_ns": t, "end_ns": t + comp_dur, "name": "pad_heads_gemm" if pad else "gemm_f16"})
                t += comp_dur
                kernels.append({
                    "start_ns": t,
                    "end_ns": t + 40_000,
                    "name": "ncclDevKernel_AllReduce_RING_LL",
                    "payload_bytes": 16384,
                })
                t += 50_000
            return {"capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-tp3", "kernels": kernels}

        topo_info = {
            "schema": "cuda-xray-topo/1",
            "p2p_status": "pcie_p2p",
            "topology_matrix": {
                "GPU0": {"GPU0": "X", "GPU1": "PIX", "GPU2": "SYS"},
                "GPU1": {"GPU0": "PIX", "GPU1": "X", "GPU2": "SYS"},
                "GPU2": {"GPU0": "SYS", "GPU1": "SYS", "GPU2": "X"},
            },
            "diagnostic_codes": ["NON_POWER_OF_TWO_GPU_COUNT", "ASYMMETRIC_PCIE_TOPOLOGY"],
        }
        nccl_shm = (
            "ws-tp3:1:1 [0] NCCL INFO Channel 00 : 0[0] -> 1[1] via SHM/direct/direct\n"
            "ws-tp3:1:1 [0] NCCL INFO Channel 00 : 1[1] -> 2[2] via SHM/direct/direct\n"
        )
        res = comm_analyzer.analyze_comm(
            {"gpu0": _make_rank(0), "gpu1": _make_rank(0), "gpu2": _make_rank(30_000, pad=True)},
            topo_info=topo_info,
            nccl_log_text=nccl_shm,
            tp_size=3,
        )
        self.assertTrue(res["ok"])
        diag_codes = {d["code"] for d in res["comm_diagnostics"]}
        self.assertIn("NCCL_P2P_FALLBACK_TO_SHM", diag_codes)
        self.assertIn("SMALL_ALLREDUCE_CUSTOM_P2P_OPPORTUNITY", diag_codes)
        self.assertIn("NON_POWER_OF_TWO_TP_ASYMMETRY", diag_codes)

        # Negative control: large 16 MiB AllReduces on symmetric TP=2 with P2P/CUMEM -> none of those 3 fire!
        big_r0 = {
            "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-tp2",
            "kernels": [
                {"start_ns": 1_000_000, "end_ns": 3_000_000, "name": "gemm_f16"},
                {"start_ns": 3_000_000, "end_ns": 4_000_000, "name": "ncclDevKernel_AllReduce_RING_LL", "payload_bytes": 16_777_216},
            ],
        }
        big_r1 = {
            "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-tp2",
            "kernels": [
                {"start_ns": 1_000_000, "end_ns": 3_000_000, "name": "gemm_f16"},
                {"start_ns": 3_000_000, "end_ns": 4_000_000, "name": "ncclDevKernel_AllReduce_RING_LL", "payload_bytes": 16_777_216},
            ],
        }
        res_neg = comm_analyzer.analyze_comm(
            {"gpu0": big_r0, "gpu1": big_r1},
            topo_info={"schema": "cuda-xray-topo/1", "p2p_status": "pcie_p2p", "diagnostic_codes": []},
            nccl_log_text="ws-tp2:1:1 [0] NCCL INFO Channel 00 : 0[0] -> 1[1] via P2P/CUMEM\n",
            tp_size=2,
        )
        neg_codes = {d["code"] for d in res_neg["comm_diagnostics"]}
        self.assertNotIn("NCCL_P2P_FALLBACK_TO_SHM", neg_codes)
        self.assertNotIn("SMALL_ALLREDUCE_CUSTOM_P2P_OPPORTUNITY", neg_codes)
        self.assertNotIn("NON_POWER_OF_TWO_TP_ASYMMETRY", neg_codes)

    def test_pipeline_parallelism_diagnostics_and_sqlite_ptop_no_false_inversion(self) -> None:
        # Staggered PP=3: stage0 runs 0..2ms, SendRecv 2..2.5ms; stage1 runs 2.5..6.5ms (imbalanced!), SendRecv 6.5..7ms; stage2 runs 7..9ms
        # Must NOT trigger CAUSAL_INVERSION_DETECTED!
        s0 = {
            "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-pp",
            "kernels": [
                {"start_ns": 0, "end_ns": 2_000_000, "name": "stage0_mlp"},
                {"start_ns": 2_000_000, "end_ns": 2_500_000, "name": "ncclDevKernel_SendRecv"},
            ],
        }
        s1 = {
            "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-pp",
            "kernels": [
                {"start_ns": 2_000_000, "end_ns": 2_500_000, "name": "cudaMemcpyPeerAsync"},
                {"start_ns": 2_500_000, "end_ns": 6_500_000, "name": "stage1_mlp"},
                {"start_ns": 6_500_000, "end_ns": 7_000_000, "name": "ncclSendRecv"},
            ],
        }
        s2 = {
            "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-pp",
            "kernels": [
                {"start_ns": 6_500_000, "end_ns": 7_000_000, "name": "[CUDA memcpy PtoP]"},
                {"start_ns": 7_000_000, "end_ns": 9_000_000, "name": "stage2_mlp"},
            ],
        }
        res = comm_analyzer.analyze_comm({"s0": s0, "s1": s1, "s2": s2}, pp_size=3, microbatches=1)
        self.assertTrue(res["ok"])
        self.assertTrue(res["clock_sync"]["verified"])
        self.assertNotEqual(res["clock_sync"].get("code"), "CAUSAL_INVERSION_DETECTED")
        pp = res["pipeline_analysis"]
        self.assertEqual(pp["stages"], 3)
        self.assertAlmostEqual(pp["gpipe_theoretical_bubble_fraction"], 2.0 / 3.0, places=3)
        self.assertGreater(pp["measured_bubble_fraction"], 0.20)
        codes = {d["code"] for d in res["comm_diagnostics"]}
        self.assertIn("PIPELINE_STAGE_IMBALANCE", codes)
        self.assertIn("PIPELINE_BUBBLE_HIGH", codes)
        self.assertIn("PIPELINE_P2P_UNOVERLAPPED", codes)

        # Also test SQLite CUPTI_ACTIVITY_KIND_MEMCPY PtoP extraction
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "pp_sqlite.sqlite"
            _write_multi_gpu_sqlite(db, include_p2p_memcpy=True)
            res_sq = comm_analyzer.analyze_comm(single_host_sqlite=db, pp_size=2, microbatches=1)
            self.assertTrue(res_sq["ok"])
            self.assertIn("pipeline_analysis", res_sq)
            self.assertGreater(res_sq["pipeline_analysis"]["p2p_handoff_total_ms"], 0.0)
            sq_codes = {d["code"] for d in res_sq["comm_diagnostics"]}
            self.assertIn("PIPELINE_STAGE_IMBALANCE", sq_codes)
            self.assertIn("PIPELINE_P2P_UNOVERLAPPED", sq_codes)

    def test_expert_parallel_alltoall_load_skew_and_balanced_negative_control(self) -> None:
        # Skewed MoE EP=4: rank2 gets 3x tokens (compute & AllToAll bytes)
        traces_skew = {}
        for i in range(4):
            mult = 3 if i == 2 else 1
            traces_skew[f"ep{i}"] = {
                "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-ep",
                "kernels": [
                    {"start_ns": 1_000_000, "end_ns": 1_000_000 + 200_000 * mult, "name": "ncclDevKernel_AllToAll", "payload_bytes": 262_144 * mult},
                    {"start_ns": 2_000_000, "end_ns": 2_000_000 + 1_000_000 * mult, "name": "moe_expert_ffn"},
                ],
            }
        res_skew = comm_analyzer.analyze_comm(traces_skew, ep_size=4)
        self.assertTrue(res_skew["ok"])
        self.assertIn("expert_parallel_analysis", res_skew)
        codes = {d["code"] for d in res_skew["comm_diagnostics"]}
        self.assertIn("EXPERT_PARALLEL_LOAD_SKEW", codes)
        ev = next(d["evidence"] for d in res_skew["comm_diagnostics"] if d["code"] == "EXPERT_PARALLEL_LOAD_SKEW")
        self.assertEqual(ev["hottest_rank"], "ep2")

        # Negative control: perfectly balanced EP=4
        traces_bal = {}
        for i in range(4):
            traces_bal[f"ep{i}"] = {
                "capture_id": "step-1", "clock_domain": "monotonic", "host_id": "ws-ep",
                "kernels": [
                    {"start_ns": 1_000_000, "end_ns": 1_200_000, "name": "ncclAllToAll", "payload_bytes": 262_144},
                    {"start_ns": 1_200_000, "end_ns": 2_200_000, "name": "moe_expert_ffn"},
                ],
            }
        res_bal = comm_analyzer.analyze_comm(traces_bal, ep_size=4)
        self.assertNotIn("EXPERT_PARALLEL_LOAD_SKEW", {d["code"] for d in res_bal["comm_diagnostics"]})


class TestV040FleetControlPlaneUpgrades(unittest.TestCase):
    def _multi_gpu_fleet(self) -> dict:
        return {
            "schema": fleet.FLEET_SCHEMA,
            "sites": {"site_a": {"interconnect_domain": "local_a"}, "site_b": {"interconnect_domain": "remote_b"}},
            "nodes": {
                "ws1": {
                    "site": "site_a",
                    "host": "ws1.example.internal",
                    "host_isa": "x86_64",
                    "allow_gui_procs": True,
                    "max_gui_mib": 1536,
                    "proxy_jump": "bastion.example.internal",
                    "identity_file": "~/.ssh/id_ed25519_lab",
                    "devices": [
                        {"gpu_index": 0, "device_uuid": "GPU-1000", "chip": "rtx_5090", "arch": "sm_120a", "vram_gb": 32},
                        {"gpu_index": 1, "device_uuid": "GPU-1001", "chip": "rtx_5090", "arch": "sm_120a", "vram_gb": 32},
                        {"gpu_index": 2, "device_uuid": "GPU-1002", "chip": "rtx_5090", "arch": "sm_120a", "vram_gb": 32},
                        {"gpu_index": 3, "device_uuid": "GPU-1003", "chip": "rtx_5090", "arch": "sm_120a", "vram_gb": 32},
                    ],
                },
                "headless_b": {
                    "site": "site_b",
                    "host": "node-b.example.internal",
                    "host_isa": "aarch64",
                    "chip": "gb10",
                    "arch": "sm_121a",
                    "device_uuid": "GPU-2000",
                },
            },
            "clusters": {
                "ws1_4gpu": {
                    "site": "site_a",
                    "nodes": ["ws1:0", "ws1:1", "ws1:2", "ws1:3"],
                    "transport": "pcie",
                    "expected_rtt_ms": 0,
                },
            },
        }

    def test_multi_gpu_devices_intra_node_cluster_and_duplicate_gpu_rejection(self) -> None:
        cfg = self._multi_gpu_fleet()
        loaded = fleet.load_fleet_config(cfg)
        self.assertEqual(len(loaded["nodes"]["ws1"]["devices"]), 4)
        gate = fleet.validate_cluster_locality(cfg, "ws1_4gpu")
        self.assertTrue(gate["ok"])

        # Duplicate physical GPU in intra-node cluster rejected
        bad_dup = self._multi_gpu_fleet()
        bad_dup["clusters"]["ws1_4gpu"]["nodes"] = ["ws1:0", "ws1:0"]
        with self.assertRaises(ValueError):
            fleet.load_fleet_config(bad_dup)

        # Duplicate gpu_index within node.devices rejected
        bad_dev = self._multi_gpu_fleet()
        bad_dev["nodes"]["ws1"]["devices"][1]["gpu_index"] = 0
        with self.assertRaises(ValueError):
            fleet.load_fleet_config(bad_dev)

        # Cross-site cluster STILL fails closed exit 3 CROSS_SITE_COLLECTIVE_BLOCKED
        bad_cross = self._multi_gpu_fleet()
        bad_cross["clusters"]["cross"] = {
            "site": "site_a",
            "nodes": ["ws1:0", "headless_b"],
            "transport": "rocev2",
            "expected_rtt_ms": 0.05,
        }
        gate_x = fleet.validate_cluster_locality(bad_cross, "cross")
        self.assertFalse(gate_x["ok"])
        self.assertEqual((gate_x["code"], gate_x["exit_code"]), ("CROSS_SITE_COLLECTIVE_BLOCKED", 3))

    def test_allow_gui_procs_max_gui_mib_and_proxy_jump_identity_file_safety(self) -> None:
        cfg = self._multi_gpu_fleet()
        seen_argvs: dict[str, list[str]] = {}

        def fake_ssh(argv, **_kw):
            target = argv[-2]
            seen_argvs[target] = list(argv)
            return _completed({"ok": True, "safe_to_benchmark": True, "reservation_blocked": False})

        res = fleet.run_fleet_status(cfg, exec_fn=fake_ssh)
        self.assertTrue(res["ok"], res)
        ws1_argv = seen_argvs["ws1.example.internal"]
        hb_argv = seen_argvs["node-b.example.internal"]

        # Safe SSH flags preserved + -J and -i present on ws1
        self.assertIn("BatchMode=yes", ws1_argv)
        self.assertIn("ForwardAgent=no", ws1_argv)
        self.assertIn("ClearAllForwardings=yes", ws1_argv)
        self.assertEqual(ws1_argv[ws1_argv.index("-J") + 1], "bastion.example.internal")
        self.assertEqual(ws1_argv[ws1_argv.index("-i") + 1], "~/.ssh/id_ed25519_lab")
        # Remote worker-status gets --allow-gui-procs & --max-gui-mib ONLY on ws1, NOT headless_b!
        ws1_remote = shlex.split(ws1_argv[-1])
        hb_remote = shlex.split(hb_argv[-1])
        self.assertIn("--allow-gui-procs", ws1_remote)
        self.assertIn("--max-gui-mib", ws1_remote)
        self.assertIn("1536", ws1_remote)
        self.assertNotIn("--allow-gui-procs", hb_remote)
        self.assertNotIn("--max-gui-mib", hb_remote)

        # Injection payloads rejected fail-closed on proxy_jump & identity_file
        for bad_val in ("-oProxyCommand=id", "bastion;id", "a b", "$(id)", "hop,-evil"):
            bad = self._multi_gpu_fleet()
            bad["nodes"]["ws1"]["proxy_jump"] = bad_val
            with self.assertRaises(ValueError):
                fleet.load_fleet_config(bad)
        for bad_id in ("-oBad", "/tmp/key;id", "path with space", "key\0x"):
            bad = self._multi_gpu_fleet()
            bad["nodes"]["ws1"]["identity_file"] = bad_id
            with self.assertRaises(ValueError):
                fleet.load_fleet_config(bad)

        # Also verify worker-status CLI accepts --max-gui-mib alias
        with patch.object(cli, "check_gpu_status", return_value={"safe_to_benchmark": True}) as mock_ws:
            rc_ws, _, _ = _run_cli(["worker-status", "--allow-gui-procs", "--max-gui-mib", "1536"])
        self.assertEqual(rc_ws, 0)
        self.assertEqual(mock_ws.call_args.kwargs["max_gui_proc_mib"], 1536.0)

    def test_n_rank_placement_metadata_in_fleet_plan(self) -> None:
        cfg = self._multi_gpu_fleet()
        plan = fleet.plan_fleet_action(
            cfg,
            "comm-bench",
            cluster="ws1_4gpu",
            port=29600,
            tp=2,
            pp=2,
        )
        self.assertTrue(plan["ok"])
        pl = plan["placement"]
        self.assertEqual(pl["world_size"], 4)
        self.assertEqual(pl["master_addr"], "ws1.example.internal")
        self.assertEqual(pl["master_port"], 29600)
        self.assertEqual(pl["parallelism"], {"tp": 2, "pp": 2, "ep": 1})
        self.assertEqual([r["rank"] for r in pl["ranks"]], [0, 1, 2, 3])
        self.assertEqual([r["cuda_visible_devices"] for r in pl["ranks"]], ["0", "1", "2", "3"])
        self.assertEqual(pl["ranks"][0]["tp_group"], [0, 1])
        self.assertEqual(pl["ranks"][2]["tp_group"], [2, 3])
        self.assertEqual(pl["ranks"][0]["pp_group"], [0, 2])
        self.assertEqual(pl["ranks"][1]["pp_group"], [1, 3])

        # Mismatched tp*pp*ep != world_size fails closed
        with self.assertRaises(ValueError):
            fleet.plan_fleet_action(cfg, "comm-bench", cluster="ws1_4gpu", tp=3, pp=1)

    def test_fleet_topo_and_fleet_discover_end_to_end(self) -> None:
        cfg = self._multi_gpu_fleet()
        topo_ws1 = {
            "schema": "cuda-xray-topo/1",
            "ok": True,
            "host_isa": "x86_64",
            "gpu_count": 2,
            "p2p_status": "pcie_p2p",
            "diagnostic_codes": [],
            "recommended_ordering": {"cuda_visible_devices": "0,1"},
            "hca_numa_map": {"mlx5_0": 0},
            "gpus": [
                {"index": 0, "uuid": "GPU-1000", "chip": "rtx_5090", "memory_total_gib": 32.0},
                {"index": 1, "uuid": "GPU-1001", "chip": "rtx_5090", "memory_total_gib": 32.0},
            ],
        }
        topo_hb = {
            "schema": "cuda-xray-topo/1",
            "ok": True,
            "host_isa": "aarch64",
            "gpu_count": 1,
            "p2p_status": "single_gpu",
            "diagnostic_codes": ["UMA_MEMORY_ARCHITECTURE"],
            "recommended_ordering": {"cuda_visible_devices": "0"},
            "hca_numa_map": {"rocep1s0f0": 0},
            "gpus": [
                {"index": 0, "uuid": "GPU-2000", "chip": "gb10", "memory_total_gib": 128.0},
            ],
        }

        def fake_ssh(argv, **_kw):
            target = argv[-2]
            cmd = shlex.split(argv[-1])
            self.assertEqual(cmd[1], "topo-info")
            if "ws1" in target:
                return _completed(topo_ws1)
            return _completed(topo_hb)

        # 1. fleet topo aggregation
        res_topo = fleet.run_fleet_topo(cfg, exec_fn=fake_ssh)
        self.assertTrue(res_topo["ok"], res_topo)
        ts = res_topo["topology_summary"]
        self.assertEqual(ts["total_gpus"], 3)
        self.assertEqual(ts["nodes_probed"], 2)
        self.assertIn("UMA_MEMORY_ARCHITECTURE", ts["diagnostic_codes"])

        # 2. fleet discover emitting validated cuda-xray-fleet/1 JSON (intra-node PCIe + intra-site RoCEv2!)
        disc = fleet.discover_fleet(
            ["ws1.example.internal", "node-b.example.internal"],
            site="site_a",
            proxy_jump="bastion.example.internal",
            identity_file="~/.ssh/id_ed25519_lab",
            exec_fn=fake_ssh,
        )
        self.assertTrue(disc["ok"], disc)
        draft = disc["fleet"]
        self.assertEqual(draft["schema"], fleet.FLEET_SCHEMA)
        # Re-validate through strict loader
        validated = fleet.load_fleet_config(draft)
        self.assertEqual(len(validated["nodes"]), 2)
        self.assertIn("ws1.example.internal_local", validated["clusters"])
        self.assertEqual(validated["clusters"]["ws1.example.internal_local"]["transport"], "pcie")
        self.assertIn("site_a_rdma", validated["clusters"])
        self.assertEqual(validated["clusters"]["site_a_rdma"]["transport"], "rocev2")

        # 3. CLI fleet discover --out writes validated draft JSON directly
        with tempfile.TemporaryDirectory() as tmp:
            out_f = Path(tmp) / "discovered_fleet.json"
            with patch.object(cli, "discover_fleet", return_value=disc):
                rc, out, _ = _run_cli([
                    "fleet", "discover",
                    "--host", "ws1.example.internal",
                    "--host", "node-b.example.internal",
                    "--out", str(out_f),
                ])
            self.assertEqual(rc, 0, out)
            self.assertTrue(out_f.is_file())
            written = fleet.load_fleet_config(out_f)
            self.assertEqual(len(written["nodes"]), 2)


if __name__ == "__main__":
    unittest.main()
