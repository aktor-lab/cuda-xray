"""Offline CPU unit and regression tests for Fixes 1-3, 494f54ac/68696f29 reconciliation, and SKILL.md budget.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU calls, pure Python stdlib.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from cuda_xray import agent_workflow, chip_profiles, cli


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _create_sqlite_trace(
    db_path: Path,
    *,
    gpu_name: str = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    sm_count: int = 188,
    clock_hz: int = 2617000000,
    kernel_rows: list[tuple[int, int, str, int, int, int]],
) -> None:
    """Create a minimal read-only Nsight Systems SQLite fixture.

    Each tuple in `kernel_rows` is: `(start_ns, end_ns, name, grid_x, graph_id, corr_id)`.
    """
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    cur.execute(
        "CREATE TABLE TARGET_INFO_GPU ("
        "id INTEGER, name TEXT, smCount INTEGER, l2CacheSize INTEGER, clockRate INTEGER, chipName TEXT)"
    )
    cur.execute(
        "INSERT INTO TARGET_INFO_GPU VALUES (0, ?, ?, ?, ?, ?)",
        (gpu_name, sm_count, 134217728, clock_hz, "GB202"),
    )
    cur.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ("
        "start INTEGER, end INTEGER, deviceId INTEGER, contextId INTEGER, streamId INTEGER, "
        "correlationId INTEGER, shortName INTEGER, demangledName INTEGER, mangledName INTEGER, "
        "gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, "
        "staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, localMemoryPerThread INTEGER, "
        "localMemoryTotal INTEGER, registersPerThread INTEGER, graphId INTEGER, graphNodeId INTEGER)"
    )
    str_ids: dict[str, int] = {}
    for _st, _en, name, _gx, _gid, _cid in kernel_rows:
        if name not in str_ids:
            sid = len(str_ids) + 1
            str_ids[name] = sid
            cur.execute("INSERT INTO StringIds VALUES (?, ?)", (sid, name))
    for idx, (st, en, name, gx, gid, cid) in enumerate(kernel_rows, start=1):
        sid = str_ids[name]
        cur.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES "
            "(?, ?, 0, 1, 7, ?, ?, ?, ?, ?, 1, 1, 256, 1, 1, 0, 0, 0, 0, 48, ?, ?)",
            (st, en, cid, sid, sid, sid, gx, gid, idx if gid else 0),
        )
    con.commit()
    con.close()


class TestFix1Tier0AndRooflineNonVeto(unittest.TestCase):
    def test_high_launch_density_classifies_tier0_never_tier3_with_vault_coach(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "dense_decode.sqlite"
            # 12 distinct balanced kernels x 50 launches = 600 launches in ~6.0 ms -> ~100 launches/ms > 50
            rows: list[tuple[int, int, str, int, int, int]] = []
            t = 1_000_000
            for step in range(50):
                for k_i in range(12):
                    rows.append((t, t + 9_000, f"misc_balanced_op_{k_i}", 256, 10, step + 1))
                    t += 10_000
            _create_sqlite_trace(db, kernel_rows=rows)

            res = agent_workflow.run_next(db, chip="rtx_pro_6000_blackwell_workstation")
            self.assertEqual(res["tier"], agent_workflow.TIER_0)
            self.assertIn("LAUNCH / FUSION / PDL", res["tier"])
            self.assertNotEqual(res["tier"], agent_workflow.TIER_3)
            self.assertTrue(res["tier0_fusion_pdl"])
            self.assertEqual(res["coach"]["recommended_verb"], "vault")
            self.assertIn("cuda-xray vault match", res["recommended_next_command"])
            self.assertNotIn("ablate plan", res["recommended_next_command"])
            self.assertIn("megakernel fusion", res["rewrite_hint"].lower())
            self.assertIn("pdl", res["rewrite_hint"].lower())

    def test_zero_pdl_blackwell_500_launches_classifies_tier0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "zero_pdl_500.sqlite"
            # 10 kernels x 60 calls = 600 launches at 50 us each (~30 ms -> 20 launches/ms <= 50), 0 PDL overlap
            rows: list[tuple[int, int, str, int, int, int]] = []
            t = 1_000_000
            for step in range(60):
                for k_i in range(10):
                    rows.append((t, t + 48_000, f"balanced_op_{k_i}", 256, 12, step + 1))
                    t += 50_000
            _create_sqlite_trace(db, kernel_rows=rows)

            res = agent_workflow.run_next(db, chip="rtx_pro_6000_blackwell_workstation")
            self.assertLessEqual(res["summary"]["launches_per_ms"], 50.0)
            self.assertEqual(res["summary"]["pdl_overlap_kernels_detected"], 0)
            self.assertGreaterEqual(res["summary"]["total_launches"], 500)
            self.assertEqual(res["tier"], agent_workflow.TIER_0)
            self.assertIn("zero Blackwell PDL overlap", res["diagnosis"])
            self.assertIn("cuda-xray vault match", res["recommended_next_command"])

    def test_other_glue_10pct_500_calls_classifies_tier0_even_with_pdl_and_non_blackwell(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_json = Path(td) / "glue_heavy.json"
            # 10 balanced MoE-Linear/Attn kernels + 600 Other micro-calls totaling 15% share
            # Total time = 40,000 us -> 650 launches / 40 ms = 16.25 launches/ms (<= 50)
            kernels = [
                {
                    "kernel": f"balanced_moe_block_{i}",
                    "short_name": f"balanced_moe_block_{i}",
                    "calls": 10,
                    "graph_calls": 10,
                    "total_us": 3400.0,
                    "exclusive_us": 3400.0,
                    "avg_us": 340.0,
                    "grid_ctas": 256,
                }
                for i in range(10)
            ]
            kernels.append({
                "kernel": "vectorized_elementwise_kernel",
                "short_name": "vectorized_elementwise_kernel",
                "calls": 600,
                "graph_calls": 600,
                "total_us": 6000.0,
                "exclusive_us": 6000.0,
                "avg_us": 10.0,
                "grid_ctas": 256,
            })
            trace_json.write_text(
                json.dumps({
                    "chip": "rtx_4090",
                    "wall_span_us": 40000.0,
                    "gpu_busy_us": 40000.0,
                    "kernels": kernels,
                }),
                encoding="utf-8",
            )
            res = agent_workflow.run_next(trace_json)
            self.assertEqual(res["tier"], agent_workflow.TIER_0)
            self.assertIn("unfused Other glue share", res["diagnosis"])
            self.assertIn("cuda-xray vault match", res["recommended_next_command"])

    def test_roofline_stop_non_veto_guard_surfaces_in_json_and_action_card(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_json = Path(td) / "roof_non_veto.json"
            # Top-1 GEMV hits 91% BW (ROOFLINE_STOP), but trace also has >50 launches/ms and >=10% Other glue
            payload = {
                "chip": "rtx_pro_6000_blackwell_workstation",
                "wall_span_us": 10000.0,
                "gpu_busy_us": 10000.0,
                "kernels": [
                    {
                        "kernel": "exl3_trellis_gemv_k6",
                        "short_name": "exl3_trellis_gemv_k6",
                        "calls": 200,
                        "graph_calls": 200,
                        "total_us": 5500.0,
                        "exclusive_us": 5500.0,
                        "avg_us": 27.5,
                        "grid_ctas": 512,
                        "sol_bw_pct": 91.0,
                    },
                    {
                        "kernel": "hy41_moe_stage1_gemv",
                        "short_name": "hy41_moe_stage1_gemv",
                        "calls": 100,
                        "graph_calls": 100,
                        "total_us": 2500.0,
                        "exclusive_us": 2500.0,
                        "avg_us": 25.0,
                        "grid_ctas": 512,
                        "sol_bw_pct": 88.0,
                    },
                    {
                        "kernel": "vectorized_elementwise_kernel",
                        "short_name": "vectorized_elementwise_kernel",
                        "calls": 600,
                        "graph_calls": 600,
                        "total_us": 2000.0,
                        "exclusive_us": 2000.0,
                        "avg_us": 3.33,
                        "grid_ctas": 256,
                    },
                ],
            }
            trace_json.write_text(json.dumps(payload), encoding="utf-8")

            res = agent_workflow.run_next(trace_json)
            self.assertTrue(res["roofline_stop"])
            self.assertTrue(res["roofline_stop_overridden"])
            self.assertIsNotNone(res["roofline_stop_override_note"])
            self.assertIn("do NOT veto", res["roofline_stop_override_note"])
            self.assertEqual(res["tier"], agent_workflow.TIER_0)
            self.assertIn("[ROOFLINE_STOP Non-Veto]", res["action_card"])
            self.assertIn("cuda-xray vault match", res["recommended_next_command"])


class TestFix2PrefillDequantAndSmUnderfill(unittest.TestCase):
    def test_prefill_and_all_phases_preserve_bursts_and_detect_dequant_tc_and_sm_underfill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "prefill_m2048.sqlite"
            rows: list[tuple[int, int, str, int, int, int]] = []
            t = 1_000_000
            # Heavy prefill burst (~800 ms total -> ~20% TC SOL on 503.8 TFLOPS RTX PRO 6000):
            # sw-dequant MoE + trellis prefill (with _tc_ in name) + 128-CTA MLA attn
            for i in range(80):
                rows.append((t, t + 4_500_000, "hy41_moe_tc_stage1_m64_k4_fused", 7680, 89, 1))
                t += 4_510_000
                rows.append((t, t + 4_200_000, "exl3_trellis_prefill_tc_m128_k6", 512, 89, 1))
                t += 4_210_000
                rows.append((t, t + 1_850_000, "hy41_mla_indexed_fp8_attn_tc_mqa16_bf16", 128, 89, 1))
                t += 1_860_000
                # Healthy 170-CTA kernel (>= 0.85 * 188 = 159.8) -> MUST NOT trigger SM_UNDERFILL
                rows.append((t, t + 500_000, "hy41_mla_healthy_full_sm_kernel", 170, 89, 1))
                t += 510_000
            _create_sqlite_trace(db, sm_count=188, kernel_rows=rows)

            rc, out, err = _run_cli([
                "inspect", str(db),
                "--prefill",
                "--prefill-tokens", "2048",
                "--active-params-b", "20.0",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            self.assertEqual(res["inspect_mode"], "prefill")
            # Prefill kernels preserved (not stripped)
            self.assertEqual(res["bottleneck"]["short_name"], "hy41_moe_tc_stage1_m64_k4_fused")

            # PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE catches _tc_ sw-dequant kernels AND low TC SOL < 30%
            pdo = res["prefill_dequant_once_cublas"]
            self.assertTrue(pdo["triggered"])
            self.assertEqual(pdo["code"], "PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE")
            self.assertIn("sw_dequant_in_mma_loop_prefill", pdo["triggers"])
            self.assertIn("low_prefill_tc_sol", pdo["triggers"])
            self.assertLess(pdo["effective_tc_sol_pct"], 30.0)
            flagged_names = {k["short_name"] for k in pdo["flagged_kernels"]}
            self.assertIn("hy41_moe_tc_stage1_m64_k4_fused", flagged_names)
            self.assertIn("exl3_trellis_prefill_tc_m128_k6", flagged_names)
            self.assertIn("cuBLASLt/CUTLASS", pdo["recommendation"])
            self.assertIn("[PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE]", res["action_card"])

            # SM_UNDERFILL catches 128 < 188 * 0.85 on hy41_mla_indexed_fp8_attn_tc_mqa16_bf16
            smu = res["sm_underfill_detector"]
            self.assertTrue(smu["triggered"])
            self.assertEqual(smu["code"], "SM_UNDERFILL")
            self.assertEqual(smu["sm_count"], 188)
            self.assertAlmostEqual(smu["threshold_ctas"], 159.8, places=1)
            uf_names = {f["short_name"] for f in res["sm_underfill_findings"]}
            self.assertIn("hy41_mla_indexed_fp8_attn_tc_mqa16_bf16", uf_names)
            self.assertNotIn("hy41_mla_healthy_full_sm_kernel", uf_names)
            self.assertIn("[SM_UNDERFILL]", res["action_card"])
            self.assertIn("128 < 188 SMs", res["action_card"])

            # --all-phases also preserves prefill bursts
            rc_all, out_all, err_all = _run_cli(["inspect", str(db), "--all-phases", "--json"])
            self.assertEqual(rc_all, 0, err_all)
            res_all = json.loads(out_all)
            self.assertEqual(res_all["inspect_mode"], "all_phases")
            self.assertEqual(res_all["bottleneck"]["short_name"], "hy41_moe_tc_stage1_m64_k4_fused")

            # Mutual exclusion check: --decode-only + --prefill fails cleanly
            rc_bad, _, _ = _run_cli(["inspect", str(db), "--decode-only", "--prefill"])
            self.assertNotEqual(rc_bad, 0)

    def test_chip_profiles_peak_tc_and_sm_underfill_threshold(self) -> None:
        rtx = chip_profiles.resolve_chip_profile("rtx_pro_6000_blackwell_workstation")
        gb10 = chip_profiles.resolve_chip_profile("gb10")
        self.assertAlmostEqual(chip_profiles.sm_underfill_threshold(188), 159.8, places=1)
        self.assertGreater(chip_profiles.estimate_peak_tc_bf16_tflops(chip=rtx) or 0.0, 400.0)
        self.assertGreater(chip_profiles.estimate_peak_tc_bf16_tflops(chip=gb10) or 0.0, 100.0)


class TestFix3DrafterAuditAndPackedGraphParsing(unittest.TestCase):
    def test_expanded_phase_draft_regex_matches_all_new_tokens(self) -> None:
        for name in (
            "_dfly21_fuse012_kernel",
            "dflash_grouped_proj",
            "prepared_logprobs_kernel",
            "confidence_head_gemv",
        ):
            ph = agent_workflow._classify_kernel_phase({"short_name": name, "base_name": name, "kernel": name})
            self.assertEqual(ph, "Draft", f"Expected Draft for {name}, got {ph}")

    def test_packed_cuda_graph_drafter_attribution_and_drafter_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "packed_d3.sqlite"
            rows: list[tuple[int, int, str, int, int, int]] = []
            t = 1_000_000
            # Build 2 packed graph launches (graphId=101):
            # - 65 drafter kernels starting with _dfly21_fuse012_kernel (total ~1.5 ms per step -> ~12% share)
            # - 40 main-model MoE/iHC kernels (total ~11 ms per step)
            for step in range(2):
                cid = step + 1
                rows.append((t, t + 5_000, "_dfly21_fuse012_kernel", 12, 101, cid))
                t += 6_000
                for _ in range(63):
                    rows.append((t, t + 20_000, "exl3_trellis_gemv_prehad_sk_mr1_k6", 256, 101, cid))
                    t += 21_000
                rows.append((t, t + 260_000, "exl3_trellis_gemv_mr3_k8_f32", 944, 101, cid))
                t += 265_000
                for _ in range(20):
                    rows.append((t, t + 10_000, "hy41_ihc_reduce_rmsnorm_768f4", 256, 101, cid))
                    t += 11_000
                    rows.append((t, t + 540_000, "hy41_exl3_moe_stage1_k4_ks2_tiled4", 1536, 101, cid))
                    t += 545_000
            _create_sqlite_trace(db, kernel_rows=rows)

            rc, out, err = _run_cli([
                "inspect", str(db),
                "--drafter-bpw", "6.0",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)

            # Packed graph drafter attributed (~3.0 ms total, NOT 0.0 ms!)
            phases = res["phase_breakdown"]["by_phase"]
            self.assertIn("Draft", phases)
            self.assertGreater(phases["Draft"]["time_ms"], 2.5)
            self.assertGreater(phases["Draft"]["share_pct"], 8.0)

            da = res["drafter_audit"]
            self.assertTrue(da["detected"])
            self.assertEqual(da["code"], "DRAFTER_AUDIT")
            self.assertEqual(da["attribution_method"], "cuda_graph_phase_parse")
            self.assertEqual(da["draft_launches"], 65)
            self.assertTrue(da["unfused_drafter"])
            self.assertTrue(da["oversized_drafter"])
            self.assertIn("UNFUSED_DRAFTER", da["flags"])
            self.assertIn("OVERSIZED_DRAFTER", da["flags"])
            self.assertTrue(any("vault match" in r for r in da["recommendations"]))
            self.assertTrue(any("M1" in r and "3.0-4.0 bpw" in r for r in da["recommendations"]))
            self.assertGreater(len(da["vault_matches"]), 0)
            self.assertIn("[DRAFTER_AUDIT]", res["action_card"])
            self.assertIn("Drafter Vault Cross-Ref:", res["action_card"])

    def test_drafter_cli_regex_bpw_and_launches_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_json = Path(td) / "custom_drafter.json"
            trace_json.write_text(
                json.dumps({
                    "chip": "rtx_pro_6000_blackwell_workstation",
                    "wall_span_us": 10000.0,
                    "gpu_busy_us": 10000.0,
                    "kernels": [
                        {"kernel": "target_main_gemv", "short_name": "target_main_gemv", "calls": 20, "total_us": 8800.0, "exclusive_us": 8800.0},
                        {"kernel": "custom_spec_head_op", "short_name": "custom_spec_head_op", "calls": 10, "total_us": 1200.0, "exclusive_us": 1200.0},
                    ],
                }),
                encoding="utf-8",
            )
            rc, out, err = _run_cli([
                "inspect", str(trace_json),
                "--drafter-regex", "custom_spec_head",
                "--drafter-bpw", "5.5",
                "--drafter-launches", "72",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            da = res["drafter_audit"]
            self.assertTrue(da["detected"])
            self.assertEqual(da["draft_launches"], 72)
            self.assertEqual(da["drafter_bpw"], 5.5)
            self.assertAlmostEqual(da["draft_share_pct"], 12.0, places=1)
            self.assertTrue(da["unfused_drafter"])
            self.assertTrue(da["oversized_drafter"])


class TestPreservationAndSkillBudget(unittest.TestCase):
    def test_494f54ac_ablate_comparators_and_68696f29_vault_preserved(self) -> None:
        parser = cli.build_parser()
        # 494f54ac additions
        ns_dec = parser.parse_args(["ablate", "compare-decode", "--receipts", "/tmp/r", "--capped-abba", "/tmp/p.json"])
        self.assertEqual(ns_dec.ablate_cmd, "compare-decode")
        self.assertEqual(ns_dec.capped_abba, "/tmp/p.json")

        ns_pre = parser.parse_args(["ablate", "compare-prefill", "--baseline", "b.json", "--candidate", "c.json", "--long-context"])
        self.assertTrue(ns_pre.long_context)

        ns_con = parser.parse_args([
            "ablate", "compare-concurrency",
            "--cache-mode", "warm",
            "--timing-refresh-sensitivity",
            "--baseline", "b.json",
            "--candidate", "c.json",
        ])
        self.assertEqual(ns_con.cache_mode, "warm")
        self.assertTrue(ns_con.timing_refresh_sensitivity)

        # 68696f29 vault CLI preserved
        rc_v, out_v, err_v = _run_cli(["vault", "list", "--json"])
        self.assertEqual(rc_v, 0, err_v)
        v_obj = json.loads(out_v)
        self.assertTrue(v_obj["ok"])
        self.assertGreaterEqual(v_obj["count"], 50)

    def test_skill_md_strictly_under_12000_bytes_and_documents_new_surface(self) -> None:
        skill_path = REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md"
        raw = skill_path.read_bytes()
        self.assertLess(len(raw), 12000, f"SKILL.md is {len(raw)} bytes (>= 12,000 limit)")
        text = raw.decode("utf-8")
        for needle in (
            "compare-prefill",
            "compare-decode",
            "--prefill",
            "--all-phases",
            "--prefill-tokens",
            "--active-params-b",
            "--drafter-regex",
            "--drafter-bpw",
            "--drafter-launches",
            "PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE",
            "SM_UNDERFILL",
            "DRAFTER_AUDIT",
            "TIER 0 (LAUNCH / FUSION / PDL)",
        ):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
