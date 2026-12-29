"""Offline CPU tests for Amdahl E2E Impact Gate and Megakernel/Launch-Fusion Detector.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU calls, Python 3.10+ compatible.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from cuda_xray import agent_workflow, cli


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _build_sqlite_trace(
    db_path: Path,
    *,
    num_layers: int = 16,
    kernel_dur_ns: int = 8_000,
    gap_ns: int = 2_000,
    with_pdl_overlap: bool = False,
) -> None:
    """Create a synthetic nsys SQLite trace for megakernel / PDL overlap detector tests."""
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        cur.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER,
                end INTEGER,
                deviceId INTEGER,
                contextId INTEGER,
                streamId INTEGER,
                mangledName INTEGER,
                demangledName INTEGER,
                shortName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                staticSharedMemory INTEGER,
                dynamicSharedMemory INTEGER,
                graphId INTEGER,
                graphNodeId INTEGER,
                registersPerThread INTEGER,
                localMemoryPerThread INTEGER,
                localMemoryTotal INTEGER
            )
            """
        )
        strings = {
            1: "_Z14rmsnorm_kernelPKfPfi",
            2: "rmsnorm_kernel",
            3: "_Z16exl3_moe_gemv_k4PKfPfi",
            4: "exl3_moe_gemv_k4",
            5: "_Z17swiglu_epilogue_kPKfPfi",
            6: "swiglu_epilogue_k",
        }
        cur.executemany("INSERT INTO StringIds (id, value) VALUES (?, ?)", list(strings.items()))

        rows: list[tuple] = []
        t = 1_000_000
        for _ in range(num_layers):
            s1 = t
            e1 = s1 + kernel_dur_ns
            rows.append((s1, e1, 0, 1, 7, 1, 2, 2, 64, 1, 1, 256, 1, 1, 0, 0, 1, 10, 32, 0, 0))
            s2 = (e1 - kernel_dur_ns // 2) if with_pdl_overlap else (e1 + gap_ns)
            e2 = s2 + kernel_dur_ns * 2
            rows.append((s2, e2, 0, 1, 7, 3, 4, 4, 128, 1, 1, 256, 1, 1, 0, 0, 1, 11, 48, 0, 0))
            s3 = (e2 - kernel_dur_ns // 2) if with_pdl_overlap else (e2 + gap_ns)
            e3 = s3 + kernel_dur_ns
            rows.append((s3, e3, 0, 1, 7, 5, 6, 6, 64, 1, 1, 256, 1, 1, 0, 0, 1, 12, 32, 0, 0))
            t = e3 + gap_ns

        cur.executemany(
            """
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        con.commit()
    finally:
        con.close()


class TestAmdahlE2EImpactGate(unittest.TestCase):
    def test_amdahl_formula_accuracy_and_clamping(self) -> None:
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(-10.0), 0.0, places=6)
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(0.0), 0.0, places=6)
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(50.0), 33.333333, places=4)
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(100.0), 100.0, places=6)
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(150.0), 100.0, places=6)

        below = agent_workflow.compute_max_e2e_gain_2x_pct(5.825)
        above = agent_workflow.compute_max_e2e_gain_2x_pct(5.826)
        self.assertLess(below, 3.0)
        self.assertGreaterEqual(above, 3.0)

    def test_inspect_amdahl_gate_tagging_structural_levers_and_backcompat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trace_json = root / "amdahl_trace.json"
            payload = {
                "chip": "rtx_pro_6000_blackwell_workstation",
                "wall_span_us": 10000.0,
                "gpu_busy_us": 10000.0,
                "kernels": [
                    {"kernel": "heavy_moe_gemm", "short_name": "heavy_moe_gemm", "calls": 2, "total_us": 8500.0, "exclusive_us": 8500.0},
                    {"kernel": "borderline_above", "short_name": "borderline_above", "calls": 2, "total_us": 600.0, "exclusive_us": 600.0},
                    {"kernel": "micro_mid_4pct", "short_name": "micro_mid_4pct", "calls": 2, "total_us": 400.0, "exclusive_us": 400.0},
                    {"kernel": "micro_small_3pct", "short_name": "micro_small_3pct", "calls": 2, "total_us": 300.0, "exclusive_us": 300.0},
                    {"kernel": "tiny_2pct", "short_name": "tiny_2pct", "calls": 2, "total_us": 200.0, "exclusive_us": 200.0},
                ],
            }
            trace_json.write_text(json.dumps(payload), encoding="utf-8")

            rc, out, err = _run_cli(["inspect", str(trace_json), "--json"])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)

            for key in (
                "schema", "ok", "summary", "bottleneck", "tier", "diagnosis",
                "rewrite_hint", "top_kernels", "roi_ranked_kernels",
                "phase_breakdown", "coach", "recommended_next_command", "action_card",
            ):
                self.assertIn(key, res)

            by_name = {k["short_name"]: k for k in res["top_kernels"]}

            self.assertAlmostEqual(by_name["heavy_moe_gemm"]["max_kernel_gain_2x_pct"], 73.913, places=2)
            self.assertFalse(by_name["heavy_moe_gemm"]["amdahl_skip_micro"])
            self.assertIsNone(by_name["heavy_moe_gemm"]["amdahl_tag"])

            self.assertAlmostEqual(by_name["borderline_above"]["max_kernel_gain_2x_pct"], 3.0928, places=3)
            self.assertFalse(by_name["borderline_above"]["amdahl_skip_micro"])
            self.assertIsNone(by_name["borderline_above"]["amdahl_tag"])

            self.assertAlmostEqual(by_name["micro_mid_4pct"]["max_kernel_gain_2x_pct"], 2.0408, places=3)
            self.assertTrue(by_name["micro_mid_4pct"]["amdahl_skip_micro"])
            self.assertEqual(by_name["micro_mid_4pct"]["amdahl_tag"], "PRIORITY: AMDAHL_SKIP_MICRO")
            self.assertEqual(by_name["micro_mid_4pct"]["priority"], "PRIORITY: AMDAHL_SKIP_MICRO")
            self.assertIn("megakernel fusion", by_name["micro_mid_4pct"]["amdahl_advice"].lower())

            self.assertAlmostEqual(by_name["tiny_2pct"]["max_kernel_gain_2x_pct"], 1.0101, places=3)
            self.assertTrue(by_name["tiny_2pct"]["amdahl_skip_micro"])
            self.assertEqual(by_name["tiny_2pct"]["amdahl_tag"], "PRIORITY: AMDAHL_SKIP_MICRO")
            self.assertEqual(by_name["tiny_2pct"]["priority"], "PRIORITY: LOW_SHARE_ROTATE")

            ag = res["amdahl_gate"]
            self.assertEqual(ag["threshold_gain_2x_pct"], 3.0)
            self.assertEqual(ag["skipped_micro_count"], 3)
            lever_ids = [lv["id"] for lv in ag["elevated_structural_levers"]]
            self.assertEqual(
                lever_ids,
                [
                    "megakernel_fusion",
                    "pdl_overlap",
                    "speculative_tau_hybrid_suffix_drafter",
                    "pcie_offload_staging",
                ],
            )
            self.assertIn("PRIORITY: AMDAHL_SKIP_MICRO", res["action_card"])
            self.assertIn("megakernel fusion", res["action_card"])
            self.assertIn("PDL overlap", res["action_card"])
            self.assertIn("hybrid suffix drafter", res["action_card"])
            self.assertIn("PCIe offload staging", res["action_card"])


class TestMegaFusionDetector(unittest.TestCase):
    def test_triggers_on_high_launch_density_and_zero_pdl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "dense_no_pdl.sqlite"
            _build_sqlite_trace(db, num_layers=20, kernel_dur_ns=8_000, gap_ns=2_000, with_pdl_overlap=False)

            rc, out, err = _run_cli(["inspect", str(db), "--chip", "gb10", "--json"])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            det = res["mega_fusion_detector"]
            self.assertTrue(det["triggered"])
            self.assertEqual(det["code"], "MEGA_FUSION_CANDIDATE")
            self.assertGreater(det["launches_per_ms"], 50.0)
            self.assertEqual(det["pdl_overlap_kernels_detected"], 0)
            self.assertIn("high_launch_density", det["triggers"])
            self.assertIn("zero_pdl_repeated_layers", det["triggers"])

            cands = res["mega_fusion_candidates"]
            self.assertEqual(len(cands), 1)
            c0 = cands[0]
            self.assertEqual(c0["code"], "MEGA_FUSION_CANDIDATE")
            self.assertNotIn("vault_matches", c0)
            self.assertIn("[MEGA_FUSION_CANDIDATE]", res["action_card"])
            self.assertNotIn("Vault Cross-Ref:", res["action_card"])

    def test_triggers_on_high_launch_density_even_with_pdl_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "dense_with_pdl.sqlite"
            _build_sqlite_trace(db, num_layers=20, kernel_dur_ns=8_000, gap_ns=2_000, with_pdl_overlap=True)

            res = agent_workflow.run_next(db, chip="rtx_pro_6000_blackwell_workstation")
            det = res["mega_fusion_detector"]
            self.assertGreater(res["summary"]["pdl_overlap_kernels_detected"], 0)
            self.assertGreater(det["launches_per_ms"], 50.0)
            self.assertTrue(det["triggered"])
            self.assertEqual(det["triggers"], ["high_launch_density"])
            self.assertEqual(len(res["mega_fusion_candidates"]), 1)

    def test_triggers_on_zero_pdl_repeated_layers_even_at_low_launch_density(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "slow_repeated_no_pdl.sqlite"
            _build_sqlite_trace(db, num_layers=12, kernel_dur_ns=100_000, gap_ns=10_000, with_pdl_overlap=False)

            res = agent_workflow.run_next(db, chip="rtx_pro_6000_blackwell_workstation")
            det = res["mega_fusion_detector"]
            self.assertLessEqual(det["launches_per_ms"], 50.0)
            self.assertEqual(det["pdl_overlap_kernels_detected"], 0)
            self.assertTrue(det["repeated_layer_blocks_detected"])
            self.assertTrue(det["triggered"])
            self.assertEqual(det["triggers"], ["zero_pdl_repeated_layers"])
            self.assertNotIn("vault_matches", res["mega_fusion_candidates"][0])

    def test_non_trigger_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_ok = root / "slow_repeated_with_pdl.sqlite"
            _build_sqlite_trace(db_ok, num_layers=12, kernel_dur_ns=100_000, gap_ns=10_000, with_pdl_overlap=True)
            res_ok = agent_workflow.run_next(db_ok, chip="rtx_pro_6000_blackwell_workstation")
            self.assertGreater(res_ok["summary"]["pdl_overlap_kernels_detected"], 0)
            self.assertLessEqual(res_ok["mega_fusion_detector"]["launches_per_ms"], 50.0)
            self.assertFalse(res_ok["mega_fusion_detector"]["triggered"])
            self.assertEqual(res_ok["mega_fusion_candidates"], [])
            self.assertNotIn("[MEGA_FUSION_CANDIDATE]", res_ok["action_card"])

            trace_json = root / "simple_trace.json"
            trace_json.write_text(
                json.dumps({
                    "chip": "rtx_pro_6000_blackwell_workstation",
                    "wall_span_us": 10000.0,
                    "gpu_busy_us": 10000.0,
                    "kernels": [
                        {"kernel": "single_gemm", "short_name": "single_gemm", "calls": 2, "total_us": 10000.0, "exclusive_us": 10000.0},
                    ],
                }),
                encoding="utf-8",
            )
            res_simple = agent_workflow.run_next(trace_json)
            self.assertFalse(res_simple["mega_fusion_detector"]["triggered"])
            self.assertEqual(res_simple["mega_fusion_candidates"], [])
            self.assertNotIn("[MEGA_FUSION_CANDIDATE]", res_simple["action_card"])


if __name__ == "__main__":
    unittest.main()
