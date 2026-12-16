"""Offline tests for `cuda-xray dossier`, STALL_TO_TRANSFORM_MENU per arch, pre-gate, and persistent 2-attempt cap."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from cuda_xray.dossier import (
    build_dossier,
    count_failed_structural_attempts,
    evaluate_pre_gate,
    get_arch_stall_menu,
    record_attempt,
)


class TestDossierAndPreGate(unittest.TestCase):
    def test_arch_specific_stall_menus_respect_isa_limits(self) -> None:
        m86 = get_arch_stall_menu("sm_86")
        m89 = get_arch_stall_menu("sm_89")
        m120 = get_arch_stall_menu("sm_120a")
        m121 = get_arch_stall_menu("sm_121a")

        self.assertIn("no TMA on sm_86", m86["lg_throttle"])
        self.assertIn("no native FP8/NVFP4", m86["math_pipe_throttle"])
        self.assertIn("native FP8", m89["math_pipe_throttle"])
        self.assertIn("no native NVFP4", m89["math_pipe_throttle"])
        self.assertIn("nvfp4", m120["math_pipe_throttle"].lower())
        self.assertIn("unified coherent memory", m121["long_scoreboard"].lower())
        self.assertIn("evict_first", m121["long_scoreboard"])

    def test_pre_gate_headroom_or_e2e_share_rules(self) -> None:
        # >=15% SOL headroom passes even with small E2E share
        g1 = evaluate_pre_gate(sol_bw_pct=70.0, e2e_share_pct=1.0)
        self.assertTrue(g1["passed"])
        self.assertEqual(g1["status"], "PASS")

        # <15% SOL headroom (14%) BUT >=2% E2E share (5%) passes
        g2 = evaluate_pre_gate(sol_bw_pct=86.0, e2e_share_pct=5.0)
        self.assertTrue(g2["passed"])
        self.assertEqual(g2["status"], "PASS")

        # <15% SOL headroom (14%) AND <2% E2E share (1.2%) blocks
        g3 = evaluate_pre_gate(sol_bw_pct=86.0, e2e_share_pct=1.2)
        self.assertFalse(g3["passed"])
        self.assertEqual(g3["status"], "BLOCK_INSUFFICIENT_ROI")

        # Overlap ratio converts raw 2.5% / 1.5 -> 1.667% < 2% -> blocks when headroom < 15%
        g3b = evaluate_pre_gate(sol_bw_pct=86.0, e2e_share_pct=2.5, overlap_ratio=1.5)
        self.assertFalse(g3b["passed"])
        self.assertEqual(g3b["status"], "BLOCK_INSUFFICIENT_ROI")

        # SOL saturated (>=88%) blocks structural tweaks, allows byte_volume lever with >=2% share
        g4 = evaluate_pre_gate(sol_bw_pct=92.0, e2e_share_pct=10.0, hypothesis_class="structural")
        self.assertFalse(g4["passed"])
        self.assertEqual(g4["status"], "BLOCK_SOL_SATURATED")

        g5 = evaluate_pre_gate(sol_bw_pct=92.0, e2e_share_pct=10.0, hypothesis_class="byte_volume")
        self.assertTrue(g5["passed"])

    def test_persistent_hard_two_attempt_cap_and_dossier_assembly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wm_path = Path(td) / "world_model.json"
            profile = {
                "ok": True,
                "kernel_metrics": {
                    "ok": True,
                    "kernel": "my_gemm",
                    "sol_bw_pct": 58.0,
                    "sol_compute_pct": 30.0,
                    "achieved_occupancy_pct": 50.0,
                    "l1_hit_pct": 40.0,
                    "l2_hit_pct": 70.0,
                    "duration_us": 110.0,
                    "top_stalls": [
                        {"stall": "long_scoreboard", "value": 42.0, "unit": "%"},
                        {"stall": "barrier", "value": 15.0, "unit": "%"},
                    ],
                    "roofline": {"dram_bytes_measured": 64e6, "roofline_floor_us": 36.0, "roofline_gap_ratio": 3.05, "dram_amplification_ratio": 1.1},
                },
                "timeline": {
                    "ok": True,
                    "gpu_trace_span_established": True,
                    "whole_application_e2e_established": False,
                    "multi_device": False,
                    "host_gap_pct": 14.0,
                    "overlap_ratio": 1.1,
                    "top_kernels": [{"kernel": "my_gemm", "short_name": "my_gemm", "exclusive_share_pct": 18.0}],
                },
                "missing_metrics": [],
            }
            analysis = {
                "kernels": [{
                    "kernel": "my_gemm",
                    "short_name": "my_gemm",
                    "registers": 44,
                    "smem_bytes": 16384,
                    "dynamic_smem_bytes": 0,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "stack_bytes": 0,
                    "bar_sync_count": 3,
                    "instructions": {"source": "sass"},
                    "occupancy": {
                        "effective_registers_per_thread": 48,
                        "theoretical_occupancy_pct": 83.33,
                        "active_blocks_per_sm": 5,
                        "active_warps_per_sm": 40,
                        "max_warps_per_sm": 48,
                        "limiting_factors": ["registers"],
                        "next_register_cliff": {"note": "Cutting regs 44->40 (-4) raises occupancy 83.33%->100.0%."},
                        "next_smem_cliff": {"note": "Not SMEM-limited."},
                    },
                    "heuristics": [{"kind": "heuristic", "severity": "ok", "message": "Heuristic (local/spill): clean."}],
                    "fp8_nvfp4_isa_notes": [],
                }]
            }

            # Attempt 0: passes
            d0 = build_dossier(
                kernel_name="my_gemm", arch="sm_120a", chip="rtx_5090",
                analysis=analysis, profile=profile, world_model_path=wm_path,
                grid_ctas=120, hypothesis="double buffer weights",
            )
            self.assertTrue(d0["ok"])
            self.assertTrue(d0["within_budget"])
            self.assertLessEqual(d0["dossier_bytes"], 15000)
            hint_keys = {h["key"] for h in d0["transform_hints"]}
            self.assertIn("long_scoreboard", hint_keys)
            self.assertIn("barrier", hint_keys)
            self.assertIn("sm_underfill", hint_keys)
            self.assertIn("graph_launch_overhead", hint_keys)

            # Record 1st failed structural attempt + 1 param reject (param does NOT count toward structural cap)
            record_attempt(wm_path, target="my_gemm", attempt_id="a1", kind="structural", hypothesis="h1", status="REJECT")
            record_attempt(wm_path, target="my_gemm", attempt_id="p1", kind="param", hypothesis="tile=64", status="REJECT")
            d1 = build_dossier(kernel_name="my_gemm", arch="sm_120a", profile=profile, world_model_path=wm_path)
            self.assertTrue(d1["ok"])
            self.assertEqual(d1["failed_structural_attempts"], 1)

            # Record 2nd failed structural attempt -> PERSISTENT HARD STOP!
            record_attempt(wm_path, target="my_gemm", attempt_id="a2", kind="structural", hypothesis="h2", status="FAIL")
            d2 = build_dossier(kernel_name="my_gemm", arch="sm_120a", profile=profile, world_model_path=wm_path)
            self.assertFalse(d2["ok"])
            self.assertEqual(d2["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            self.assertEqual(d2["failed_structural_attempts"], 2)


if __name__ == "__main__":
    unittest.main()
