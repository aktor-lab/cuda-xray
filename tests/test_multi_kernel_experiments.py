"""CPU-only unit tests for Item 84 PR 1:
  - `cuda-xray split-plan` & `cuda-xray attribute-nsys` (`multi_kernel.py`)
  - `cuda-xray ablate` (`ablate.py`: LOO, PB N=8/N=12, PB-foldover Res IV, 2^k factorial, headers)
  - `cuda-xray bench-kernel --tournament` (`tournament.py` + backward compat)
  - `cuda-xray build-fast` (`build_fast.py`)

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero GPU execution, zero remote SSH.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import ablate, bench_kernel, build_fast, cli, multi_kernel, tournament

_KLIB_WB_PATCHER = None


def setUpModule() -> None:
    global _KLIB_WB_PATCHER
    _KLIB_WB_PATCHER = patch.dict(os.environ, {"CUDA_XRAY_KLIB_WRITEBACK": "0"})
    _KLIB_WB_PATCHER.start()


def tearDownModule() -> None:
    if _KLIB_WB_PATCHER is not None:
        _KLIB_WB_PATCHER.stop()


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


def _create_synthetic_nsys_sqlite(
    path: Path,
    events: list[tuple[int, int, int, str, str, str]],
) -> None:
    """Create a synthetic nsys SQLite trace from `(start_ns, end_ns, stream_id, mangled, demangled, short)` tuples."""
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    con.execute(
        """
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, deviceId INTEGER, contextId INTEGER,
            streamId INTEGER, mangledName INTEGER, demangledName INTEGER, shortName INTEGER,
            gridX INTEGER, gridY INTEGER, gridZ INTEGER,
            blockX INTEGER, blockY INTEGER, blockZ INTEGER,
            staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
            graphId INTEGER, graphNodeId INTEGER, registersPerThread INTEGER,
            localMemoryPerThread INTEGER, localMemoryTotal INTEGER
        )
        """
    )
    str_to_id: dict[str, int] = {}

    def _sid(val: str) -> int:
        if val not in str_to_id:
            nid = len(str_to_id) + 1
            str_to_id[val] = nid
            con.execute("INSERT INTO StringIds VALUES (?, ?)", (nid, val))
        return str_to_id[val]

    rows = []
    for idx, (st, en, stream_id, mangled, demangled, short) in enumerate(events, start=1):
        rows.append((
            int(st),
            int(en),
            0,
            1,
            int(stream_id),
            _sid(mangled),
            _sid(demangled),
            _sid(short),
            64,
            1,
            1,
            256,
            1,
            1,
            0,
            0,
            1,
            idx,
            64,
            0,
            0,
        ))
    con.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    con.commit()
    con.close()


class TestMultiKernelSplitPlanAndAttributeNsys(unittest.TestCase):
    def test_split_plan_from_sqlite_detects_shared_tu_collision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "src"
            src_dir.mkdir()
            # Two kernels share `attn.cu`; two others live in disjoint TUs `gemv.cu` and `norm.cu`
            (src_dir / "gemv.cu").write_text(
                "__global__ void gemv_q4_kernel(const float* a, float* b) {}\n",
                encoding="utf-8",
            )
            (src_dir / "attn.cu").write_text(
                "__global__ void attn_prefill_kernel(float* x) {}\n\n"
                "__global__ void attn_decode_kernel(float* x) {}\n",
                encoding="utf-8",
            )
            (src_dir / "norm.cu").write_text(
                "__global__ void rmsnorm_kernel(float* x) {}\n",
                encoding="utf-8",
            )

            sq = root / "trace.sqlite"
            _create_synthetic_nsys_sqlite(
                sq,
                [
                    (0, 500_000, 7, "gemv_q4_kernel", "void gemv_q4_kernel(const float*, float*)", "gemv_q4_kernel"),
                    (500_000, 800_000, 7, "attn_prefill_kernel", "void attn_prefill_kernel(float*)", "attn_prefill_kernel"),
                    (800_000, 1_000_000, 7, "attn_decode_kernel", "void attn_decode_kernel(float*)", "attn_decode_kernel"),
                    (1_000_000, 1_100_000, 7, "rmsnorm_kernel", "void rmsnorm_kernel(float*)", "rmsnorm_kernel"),
                ],
            )

            rc, out, err = _run_cli([
                "split-plan",
                "--sqlite", str(sq),
                "--src-dir", str(src_dir),
                "--max-slices", "5",
                "--context-budget-tokens", "40000",
                "--timeout-min", "15",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            self.assertTrue(res["ok"])
            self.assertEqual(res["schema"], multi_kernel.SPLIT_PLAN_SCHEMA)
            # Only 3 orthogonal slices (attn_decode_kernel collides on attn.cu with attn_prefill_kernel!)
            self.assertEqual(res["slice_count"], 3)
            self.assertEqual(res["collision_count"], 1)
            self.assertTrue(res["disjoint_ownership_verified"])

            slice_names = [s["short_name"] for s in res["slices"]]
            self.assertEqual(slice_names, ["gemv_q4_kernel", "attn_prefill_kernel", "rmsnorm_kernel"])

            col = res["shared_tu_collisions"][0]
            self.assertEqual(col["conflicting_kernel"], "attn_decode_kernel")
            self.assertEqual(col["owner_kernel"], "attn_prefill_kernel")
            self.assertTrue(col["shared_tu"].endswith("attn.cu"))

            # Verify disjoint file ownership & forbidden_files on every slice
            for sl in res["slices"]:
                self.assertEqual(sl["budget"]["context_budget_tokens"], 40000)
                self.assertEqual(sl["budget"]["timeout_min"], 15)
                owned = set(sl["file_ownership"]["owned_files"])
                forbidden = set(sl["file_ownership"]["forbidden_files"])
                self.assertEqual(len(owned), 1)
                self.assertEqual(len(forbidden), 2)
                self.assertTrue(owned.isdisjoint(forbidden))
                self.assertIn("bench-kernel", sl["commands"]["bench_kernel"])

    def test_split_plan_from_next_json_and_anon_ns_tu_hint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            next_json = Path(td) / "next.json"
            payload = {
                "schema": "cuda-xray-next/1",
                "ok": True,
                "arch": "sm_120a",
                "chip": "rtx_pro_6000_blackwell_workstation",
                "top_kernels": [
                    {
                        "rank": 1,
                        "kernel": "_ZN6engine45_GLOBAL__N__1234abcd_12_attn_core_cu_9999aaaa11attn_stage1Ev",
                        "mangled_name": "_ZN6engine45_GLOBAL__N__1234abcd_12_attn_core_cu_9999aaaa11attn_stage1Ev",
                        "short_name": "attn_stage1",
                        "base_name": "attn_stage1",
                        "critical_path_us": 600.0,
                        "kernel_share_pct": 60.0,
                        "calls": 10,
                    },
                    {
                        "rank": 2,
                        "kernel": "_ZN6engine45_GLOBAL__N__1234abcd_12_attn_core_cu_9999aaaa11attn_stage2Ev",
                        "mangled_name": "_ZN6engine45_GLOBAL__N__1234abcd_12_attn_core_cu_9999aaaa11attn_stage2Ev",
                        "short_name": "attn_stage2",
                        "base_name": "attn_stage2",
                        "critical_path_us": 300.0,
                        "kernel_share_pct": 30.0,
                        "calls": 10,
                    },
                    {
                        "rank": 3,
                        "kernel": "_ZN6engine45_GLOBAL__N__5678ef01_10_rope_ops_cu_1111bbbb11rope_kernelEv",
                        "mangled_name": "_ZN6engine45_GLOBAL__N__5678ef01_10_rope_ops_cu_1111bbbb11rope_kernelEv",
                        "short_name": "rope_kernel",
                        "base_name": "rope_kernel",
                        "critical_path_us": 100.0,
                        "kernel_share_pct": 10.0,
                        "calls": 10,
                    },
                ],
            }
            next_json.write_text(json.dumps(payload), encoding="utf-8")
            res = multi_kernel.build_split_plan(next_json_path=next_json, max_slices=5)
            self.assertTrue(res["ok"])
            self.assertEqual([s["short_name"] for s in res["slices"]], ["attn_stage1", "rope_kernel"])
            self.assertEqual(res["collision_count"], 1)
            self.assertEqual(res["shared_tu_collisions"][0]["shared_tu"], "attn_core.cu")

    def test_attribute_nsys_clean_vs_spillover_and_pdl_shift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_sq = root / "base.sqlite"
            clean_sq = root / "merged_clean.sqlite"
            spill_sq = root / "merged_spill.sqlite"
            pdl_sq = root / "merged_pdl.sqlite"

            # Baseline: gemv=400us, attn=300us, neighbor_norm=200us, neighbor_rope=100us (total 1000us)
            _create_synthetic_nsys_sqlite(
                base_sq,
                [
                    (0, 400_000, 7, "gemv_q4", "void gemv_q4()", "gemv_q4"),
                    (400_000, 700_000, 7, "attn_dec", "void attn_dec()", "attn_dec"),
                    (700_000, 900_000, 7, "neighbor_norm", "void neighbor_norm()", "neighbor_norm"),
                    (900_000, 1_000_000, 7, "neighbor_rope", "void neighbor_rope()", "neighbor_rope"),
                ],
            )
            # Clean merged: gemv=300us (-100), attn=240us (-60), neighbors identical (200us, 100us)
            _create_synthetic_nsys_sqlite(
                clean_sq,
                [
                    (0, 300_000, 7, "gemv_q4", "void gemv_q4()", "gemv_q4"),
                    (300_000, 540_000, 7, "attn_dec", "void attn_dec()", "attn_dec"),
                    (540_000, 740_000, 7, "neighbor_norm", "void neighbor_norm()", "neighbor_norm"),
                    (740_000, 840_000, 7, "neighbor_rope", "void neighbor_rope()", "neighbor_rope"),
                ],
            )
            # Spillover merged: gemv faster (-100us), attn faster (-60us), BUT untouched neighbor_norm regresses +40us (+20%!)
            _create_synthetic_nsys_sqlite(
                spill_sq,
                [
                    (0, 300_000, 7, "gemv_q4", "void gemv_q4()", "gemv_q4"),
                    (300_000, 540_000, 7, "attn_dec", "void attn_dec()", "attn_dec"),
                    (540_000, 780_000, 7, "neighbor_norm", "void neighbor_norm()", "neighbor_norm"),
                    (780_000, 880_000, 7, "neighbor_rope", "void neighbor_rope()", "neighbor_rope"),
                ],
            )
            # PDL shift merged: untouched neighbor_norm starts early on same stream 7 during attn_dec -> 80us pdl_wait!
            _create_synthetic_nsys_sqlite(
                pdl_sq,
                [
                    (0, 300_000, 7, "gemv_q4", "void gemv_q4()", "gemv_q4"),
                    (300_000, 540_000, 7, "attn_dec", "void attn_dec()", "attn_dec"),
                    (460_000, 740_000, 7, "neighbor_norm", "void neighbor_norm()", "neighbor_norm"),
                    (740_000, 840_000, 7, "neighbor_rope", "void neighbor_rope()", "neighbor_rope"),
                ],
            )

            # 1) Clean merge -> interaction_detected == False
            rc_c, out_c, err_c = _run_cli([
                "attribute-nsys",
                "--baseline", str(base_sq),
                "--merged", str(clean_sq),
                "--edited-kernels", "gemv_q4,attn_dec",
                "--spillover-threshold-pct", "2.0",
                "--json",
            ])
            self.assertEqual(rc_c, 0, err_c)
            res_c = json.loads(out_c)
            self.assertTrue(res_c["ok"])
            self.assertAlmostEqual(res_c["totals"]["delta_us"], -160.0, places=2)
            self.assertAlmostEqual(res_c["totals"]["edited_delta_us"], -160.0, places=2)
            self.assertAlmostEqual(res_c["totals"]["untouched_delta_us"], 0.0, places=2)
            self.assertFalse(res_c["spillover"]["interaction_detected"])

            # 2) Spillover merge -> interaction_detected == True, names neighbor_norm, recommends ablate
            rc_s, out_s, err_s = _run_cli([
                "attribute-nsys",
                "--baseline", str(base_sq),
                "--merged", str(spill_sq),
                "--edited-kernels", "gemv_q4,attn_dec",
                "--spillover-threshold-pct", "2.0",
                "--json",
            ])
            self.assertEqual(rc_s, 0, err_s)
            res_s = json.loads(out_s)
            self.assertTrue(res_s["spillover"]["interaction_detected"])
            self.assertAlmostEqual(res_s["spillover"]["unexplained_delta_pct"], 4.0, places=2)
            self.assertIn("neighbor_norm", res_s["spillover"]["regressed_neighbor_names"])
            self.assertEqual(res_s["spillover"]["recommended_action"], "RUN_ABLATE")
            self.assertIn("cuda-xray ablate plan", res_s["spillover"]["recommended_command"])

            # 3) PDL wait shift merge -> interaction_detected == True and detects pdl_wait shift
            res_p = multi_kernel.attribute_nsys(
                baseline_sqlite=base_sq,
                merged_sqlite=pdl_sq,
                edited_kernels=["gemv_q4", "attn_dec"],
                spillover_threshold_pct=2.0,
            )
            self.assertTrue(res_p["spillover"]["interaction_detected"])
            self.assertIn("neighbor_norm", res_p["spillover"]["pdl_shifted_neighbor_names"])
            self.assertIn("pdl_wait()", res_p["spillover"]["diagnosis"])

            # 4) Verify rounds normalization for us/round attribution
            res_r = multi_kernel.attribute_nsys(
                baseline_sqlite=base_sq,
                merged_sqlite=clean_sq,
                edited_kernels=["gemv_q4", "attn_dec"],
                rounds_baseline=10,
                rounds_merged=10,
            )
            self.assertAlmostEqual(res_r["totals"]["baseline_us_per_round"], 100.0, places=2)
            self.assertAlmostEqual(res_r["totals"]["merged_us_per_round"], 84.0, places=2)
            self.assertAlmostEqual(res_r["totals"]["delta_us_per_round"], -16.0, places=2)


class TestAblateExperimentalDesignAndMath(unittest.TestCase):
    def test_plackett_burman_matrices_are_strictly_orthogonal_and_balanced(self) -> None:
        for k, expected_n in ((7, 8), (11, 12)):
            n, mat = ablate._plackett_burman_matrix(k)
            self.assertEqual(n, expected_n)
            self.assertEqual(len(mat), expected_n)
            for col in range(k):
                # Balance: equal count of +1 and -1
                self.assertEqual(sum(row[col] for row in mat), 0)
                # Orthogonality with every other column
                for col2 in range(col + 1, k):
                    dot = sum(row[col] * row[col2] for row in mat)
                    self.assertEqual(dot, 0, f"PB N={expected_n} cols {col},{col2} not orthogonal (dot={dot})")

    def test_synthetic_additive_ground_truth_across_all_designs(self) -> None:
        # Ground truth: y(x) = 100 - 8*x1 - 5*x2 + 3*x3 - 2*x4 (lower is better; beneficial = [a, b, d])
        toggles = ["a", "b", "c", "d"]
        b0 = 100.0
        betas = [-8.0, -5.0, 3.0, -2.0]

        def _eval(x: list[int]) -> float:
            return b0 + sum(bi * xi for bi, xi in zip(betas, x))

        for design in ("loo", "pb", "pb-foldover", "factorial"):
            plan = ablate.plan_ablation(toggles, design=design, direction="lower")
            runs = []
            for r in plan["runs"]:
                rec = dict(r)
                y = _eval(r["x"])
                rec["metric"] = y
                rec["samples"] = [y]
                runs.append(rec)
            res_payload = {
                "toggles": toggles,
                "k": len(toggles),
                "design": plan["design"],
                "direction": "lower",
                "runs": runs,
            }
            an = ablate.analyze_ablation(res_payload)
            self.assertTrue(an["ok"], design)
            self.assertEqual(an["classification"], "ORTHOGONAL_ADDITIVE", f"{design}: {an['additivity']}")
            self.assertFalse(an["interaction_detected"], design)
            self.assertFalse(an["stage2_needed"], design)
            self.assertAlmostEqual(an["additivity"]["delta_int"], 0.0, places=6)
            for idx, me in enumerate(an["main_effects"]):
                self.assertAlmostEqual(me["beta_i"], betas[idx], places=6, msg=f"{design} factor {idx}")
                self.assertAlmostEqual(me["main_effect"], 2.0 * betas[idx], places=6, msg=f"{design} E_{idx}")
            self.assertEqual(an["recommendation"]["winning_toggles"], ["a", "b", "d"], design)

    def test_pb_n12_for_nine_toggles_additive(self) -> None:
        toggles = [f"k{i}" for i in range(1, 10)]
        betas = [-6.0, -4.0, 2.0, -3.0, 0.0, -1.5, 4.0, -2.5, 1.0]
        plan = ablate.plan_ablation(toggles, design="auto", direction="lower")
        self.assertEqual(plan["design"], "pb")
        self.assertEqual(plan["pb_n"], 12)
        self.assertEqual(plan["run_count"], 14)  # 12 PB + 2 anchors
        for r in plan["runs"]:
            r["metric"] = 200.0 + sum(b * x for b, x in zip(betas, r["x"]))
            r["samples"] = [r["metric"]]
        an = ablate.analyze_ablation(plan)
        self.assertEqual(an["classification"], "ORTHOGONAL_ADDITIVE")
        for idx, me in enumerate(an["main_effects"]):
            self.assertAlmostEqual(me["beta_i"], betas[idx], places=6)

    def test_two_factor_interaction_detection_and_exact_recovery(self) -> None:
        # Synthetic ground truth with strong 2-factor interference between t1 and t2:
        # y = 100 - 10*x1 - 8*x2 - 2*x3 + 6*x1*x2
        toggles = ["t1", "t2", "t3"]
        b0 = 100.0
        b1, b2, b3 = -10.0, -8.0, -2.0
        b12 = 6.0  # positive beta_12 for lower=better => INTERFERENCE (L2/PDL clash)

        def _eval(x: list[int]) -> float:
            return b0 + b1 * x[0] + b2 * x[1] + b3 * x[2] + b12 * x[0] * x[1]

        # 1) PB screen MUST flag INTERACTION_DETECTED and emit Stage-2 plan!
        pb_plan = ablate.plan_ablation(toggles, design="pb", direction="lower")
        for r in pb_plan["runs"]:
            r["metric"] = _eval(r["x"])
            r["samples"] = [r["metric"]]
        pb_an = ablate.analyze_ablation(pb_plan)
        self.assertEqual(pb_an["classification"], "INTERACTION_DETECTED")
        self.assertTrue(pb_an["interaction_detected"])
        self.assertTrue(pb_an["stage2_needed"])
        self.assertIsNotNone(pb_an["stage2_plan"])
        self.assertIn("cuda-xray ablate plan", pb_an["stage2_recommended_command"])

        # 2) LOO screen MUST ALSO flag INTERACTION_DETECTED!
        loo_plan = ablate.plan_ablation(toggles, design="loo", direction="lower")
        for r in loo_plan["runs"]:
            r["metric"] = _eval(r["x"])
            r["samples"] = [r["metric"]]
        loo_an = ablate.analyze_ablation(loo_plan)
        self.assertEqual(loo_an["classification"], "INTERACTION_DETECTED")
        self.assertTrue(loo_an["stage2_needed"])

        # 3) Full 2^k factorial AND pb-foldover MUST recover exact b1, b2, b3, b12 to < 1e-6!
        for res4_design in ("factorial", "pb-foldover"):
            plan = ablate.plan_ablation(toggles, design=res4_design, direction="lower")
            for r in plan["runs"]:
                r["metric"] = _eval(r["x"])
                r["samples"] = [r["metric"]]
            an = ablate.analyze_ablation(plan)
            self.assertEqual(an["classification"], "INTERACTION_DETECTED", res4_design)
            self.assertTrue(an["pairwise_identifiable"], res4_design)
            self.assertFalse(an["stage2_needed"], res4_design)
            self.assertAlmostEqual(an["intercept_beta_0"], b0, delta=1e-6)
            me_map = {m["toggle"]: m["beta_i"] for m in an["main_effects"]}
            self.assertAlmostEqual(me_map["t1"], b1, delta=1e-6)
            self.assertAlmostEqual(me_map["t2"], b2, delta=1e-6)
            self.assertAlmostEqual(me_map["t3"], b3, delta=1e-6)
            pw_map = {tuple(p["pair"]): p for p in an["pairwise_interactions"]}
            self.assertAlmostEqual(pw_map[("t1", "t2")]["beta_ij"], b12, delta=1e-6)
            self.assertEqual(pw_map[("t1", "t2")]["kind"], "interference")
            self.assertAlmostEqual(pw_map[("t1", "t3")]["beta_ij"], 0.0, delta=1e-6)
            self.assertAlmostEqual(pw_map[("t2", "t3")]["beta_ij"], 0.0, delta=1e-6)

        # 4) Verify 5-factor PB flags INTERACTION_DETECTED and recommends pb-foldover + targeted factorial
        t5 = ["f1", "f2", "f3", "f4", "f5"]
        p5 = ablate.plan_ablation(t5, design="pb", direction="lower")
        for r in p5["runs"]:
            x = r["x"]
            r["metric"] = 100.0 - 9.0 * x[0] - 7.0 * x[1] - 4.0 * x[2] - 1.0 * x[3] - 0.5 * x[4] + 8.0 * x[0] * x[1]
            r["samples"] = [r["metric"]]
        an5 = ablate.analyze_ablation(p5)
        self.assertEqual(an5["classification"], "INTERACTION_DETECTED")
        self.assertEqual(an5["stage2_plan"]["design"], "pb-foldover")
        self.assertIsNotNone(an5["stage2_targeted_factorial"])
        self.assertEqual(an5["stage2_targeted_factorial"]["design"], "factorial")
        self.assertLessEqual(an5["stage2_targeted_factorial"]["k"], 3)

        # 5) Verify pb-foldover de-aliases ALL 5 main effects to < 1e-6 even when strong 2FI exists!
        pf5 = ablate.plan_ablation(t5, design="pb-foldover", direction="lower")
        for r in pf5["runs"]:
            x = r["x"]
            r["metric"] = 100.0 - 9.0 * x[0] - 7.0 * x[1] - 4.0 * x[2] - 1.0 * x[3] - 0.5 * x[4] + 8.0 * x[0] * x[1]
            r["samples"] = [r["metric"]]
        an_pf5 = ablate.analyze_ablation(pf5)
        me5 = {m["toggle"]: m["beta_i"] for m in an_pf5["main_effects"]}
        self.assertAlmostEqual(me5["f1"], -9.0, delta=1e-6)
        self.assertAlmostEqual(me5["f2"], -7.0, delta=1e-6)
        self.assertAlmostEqual(me5["f3"], -4.0, delta=1e-6)
        self.assertAlmostEqual(me5["f4"], -1.0, delta=1e-6)
        self.assertAlmostEqual(me5["f5"], -0.5, delta=1e-6)

        # 6) Verify k=2 PB catches symmetric 2FI (y = b0 + b1*x1 + b2*x2 + b12*x1*x2) via curvature/LOF
        p2 = ablate.plan_ablation(["x1", "x2"], design="pb", direction="lower")
        for r in p2["runs"]:
            x = r["x"]
            r["metric"] = 100.0 - 10.0 * x[0] - 8.0 * x[1] + 6.0 * x[0] * x[1]
            r["samples"] = [r["metric"]]
        an_p2 = ablate.analyze_ablation(p2)
        self.assertEqual(an_p2["classification"], "INTERACTION_DETECTED")
        self.assertTrue(an_p2["stage2_needed"])
        self.assertEqual(an_p2["stage2_plan"]["design"], "factorial")

    def test_ablate_end_to_end_cli_mock_command_and_replicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mock_srv = root / "mock_server.py"
            # Mock warm server: y = 50 - 6*x_a - 4*x_b + 5*x_a*x_b (+ tiny rep noise)
            mock_srv.write_text(
                "import json, sys\n"
                "args = sys.argv[1:]\n"
                "on = set()\n"
                "rep = 1\n"
                "i = 0\n"
                "while i < len(args):\n"
                "    if args[i] == '--exp' and i + 1 < len(args):\n"
                "        on = {t for t in args[i + 1].split(',') if t}\n"
                "        i += 2\n"
                "    elif args[i] == '--rep' and i + 1 < len(args):\n"
                "        rep = int(args[i + 1])\n"
                "        i += 2\n"
                "    else:\n"
                "        i += 1\n"
                "xa = 1 if 'a' in on else -1\n"
                "xb = 1 if 'b' in on else -1\n"
                "noise = 0.01 if rep == 1 else -0.01\n"
                "y = 50.0 - 6.0 * xa - 4.0 * xb + 5.0 * xa * xb + noise\n"
                "print(json.dumps({'ok': True, 'median_us': y}))\n",
                encoding="utf-8",
            )
            plan_p = root / "plan.json"
            res_p = root / "results.json"

            rc1, _, err1 = _run_cli([
                "ablate", "plan",
                "--toggles", "a,b",
                "--design", "factorial",
                "--replicates", "2",
                "--out", str(plan_p),
                "--json",
            ])
            self.assertEqual(rc1, 0, err1)

            cmd_tpl = f"{sys.executable} {mock_srv} {{exp_flags}} --rep {{replicate}}"
            rc2, out2, err2 = _run_cli([
                "ablate", "run",
                "--plan", str(plan_p),
                "--cmd-template", cmd_tpl,
                "--out", str(res_p),
                "--json",
            ])
            self.assertEqual(rc2, 0, err2)
            run_obj = json.loads(out2)
            self.assertTrue(run_obj["ok"])
            self.assertEqual(len(run_obj["runs"]), 4)

            rc3, out3, err3 = _run_cli([
                "ablate", "analyze",
                "--results", str(res_p),
                "--json",
            ])
            self.assertEqual(rc3, 0, err3)
            an = json.loads(out3)
            self.assertEqual(an["classification"], "INTERACTION_DETECTED")
            self.assertGreater(an["pure_error_df"], 0)
            me = {m["toggle"]: m for m in an["main_effects"]}
            self.assertAlmostEqual(me["a"]["beta_i"], -6.0, delta=1e-6)
            self.assertAlmostEqual(me["b"]["beta_i"], -4.0, delta=1e-6)
            self.assertIsNotNone(me["a"]["se"])
            self.assertIsNotNone(me["a"]["t_stat"])
            self.assertAlmostEqual(an["pairwise_interactions"][0]["beta_ij"], 5.0, delta=1e-6)
            self.assertEqual(an["pairwise_interactions"][0]["kind"], "interference")
            # Because beta_ab=+5 interference outweighs b=-4 when a is ON:
            # y(a=ON, b=OFF) = 50 - 6 + 4 - 5 = 43.0 < y(a=ON, b=ON) = 50 - 6 - 4 + 5 = 45.0!
            self.assertEqual(an["recommendation"]["winning_toggles"], ["a"])
            self.assertAlmostEqual(an["recommendation"]["predicted_metric"], 43.0, delta=1e-5)

    def test_ablate_analyze_csv_and_emit_toggle_headers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_p = root / "ablate.csv"
            # Synergy case for direction=higher (tok/s): y = 100 + 10*x1 + 5*x2 + 4*x1*x2
            csv_p.write_text(
                "run_id,a,b,metric\n"
                "r0,-1,-1,89\n"
                "r1,1,-1,101\n"
                "r2,-1,1,91\n"
                "r3,1,1,119\n",
                encoding="utf-8",
            )
            an = ablate.analyze_ablation(csv_p, design="factorial", direction="higher")
            self.assertEqual(an["classification"], "INTERACTION_DETECTED")
            self.assertEqual(an["pairwise_interactions"][0]["kind"], "synergy")
            self.assertAlmostEqual(an["pairwise_interactions"][0]["beta_ij"], 4.0, delta=1e-6)
            self.assertEqual(an["recommendation"]["winning_toggles"], ["a", "b"])

            # Emit C++ and Zig toggle headers
            cpp_out = root / "xray_exp.hpp"
            zig_out = root / "xray_exp.zig"
            rc_cpp, _, err_cpp = _run_cli([
                "ablate", "emit-toggle-header",
                "--lang", "cpp",
                "--toggles", "fast_gemv,pdl_attn,fused_norm",
                "--out", str(cpp_out),
                "--json",
            ])
            self.assertEqual(rc_cpp, 0, err_cpp)
            cpp_txt = cpp_out.read_text(encoding="utf-8")
            self.assertIn("FAST_GEMV = 1ULL << 0", cpp_txt)
            self.assertIn("inline bool enabled(Flag f)", cpp_txt)
            self.assertIn("--exp", cpp_txt)

            rc_zig, _, err_zig = _run_cli([
                "ablate", "emit-toggle-header",
                "--lang", "zig",
                "--toggles", "fast_gemv,pdl_attn",
                "--out", str(zig_out),
                "--json",
            ])
            self.assertEqual(rc_zig, 0, err_zig)
            zig_txt = zig_out.read_text(encoding="utf-8")
            self.assertIn("pub const Flag = enum(u64)", zig_txt)
            self.assertIn("pub inline fn enabled(flag: Flag) bool", zig_txt)
            self.assertIn("--exp", zig_txt)


class TestBenchKernelTournamentAndCompat(unittest.TestCase):
    def test_backward_compat_single_scaffold_and_tournament_scaffold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            single_cu = root / "single.cu"
            rc1, _, err1 = _run_cli([
                "bench-kernel",
                "--scaffold", "my_gemv",
                "--out", str(single_cu),
                "--json",
            ])
            self.assertEqual(rc1, 0, err1)
            self.assertIn("__global__ void my_gemv(", single_cu.read_text(encoding="utf-8"))

            tourn_cu = root / "tournament.cu"
            rc2, out2, err2 = _run_cli([
                "bench-kernel",
                "--scaffold", "my_gemv",
                "--tournament",
                "--variants", "v1_vec4,v2_smem",
                "--out", str(tourn_cu),
                "--json",
            ])
            self.assertEqual(rc2, 0, err2)
            obj2 = json.loads(out2)
            self.assertEqual(obj2["schema"], tournament.TOURNAMENT_SCAFFOLD_SCHEMA)
            code = tourn_cu.read_text(encoding="utf-8")
            self.assertIn("_xray_l2_flush_kernel", code)
            self.assertIn("check_fp64_oracle", code)
            self.assertIn("std::shuffle", code)
            self.assertIn("my_gemv_v1_vec4", code)
            self.assertIn("my_gemv_v2_smem", code)

    def test_tournament_cpu_pregate_rejects_spilling_and_sync_broken_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_cu = root / "base.cu"
            v_good = root / "v_good.cu"
            v_spill = root / "v_spill.cu"
            v_sync = root / "v_sync_bug.cu"
            for p in (base_cu, v_good, v_spill, v_sync):
                p.write_text("__global__ void k() {}\n", encoding="utf-8")

            def _fake_dev_check(target_path: Path, **_kwargs: object) -> dict[str, object]:
                name = Path(target_path).name
                if "spill" in name:
                    return {
                        "ok": False,
                        "verdict": "FIX_BEFORE_GPU",
                        "blockers": [{"code": "LOCAL_MEM_SPILLS", "message": "32 B/thread local-memory spills"}],
                    }
                if "sync" in name:
                    return {
                        "ok": False,
                        "verdict": "FIX_BEFORE_GPU",
                        "blockers": [{"code": "VERIFY_SYNC_FAILED", "message": "LITMUS_FAILURE missing bar.sync"}],
                        "verify_sync": {"status": "LITMUS_FAILURE"},
                    }
                return {"ok": True, "verdict": "GO_TO_GPU", "blockers": [], "resources": {"registers": 40}}

            harness_p = root / "unified_tourn.cu"
            res = tournament.run_bench_tournament(
                baseline=base_cu,
                variants=[str(v_good), str(v_spill), str(v_sync)],
                arch="sm_120a",
                entry="k",
                dry_run=True,
                harness_out=harness_p,
                dev_check_fn=_fake_dev_check,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], "dry_run_cpu")
            self.assertEqual(res["survived_pregate_count"], 1)
            self.assertEqual(res["rejected_pregate_count"], 2)
            self.assertTrue(harness_p.is_file())
            self.assertIn("v_good", harness_p.read_text(encoding="utf-8"))
            self.assertNotIn("v_spill", harness_p.read_text(encoding="utf-8"))

            lb_by_name = {r["variant"]: r for r in res["leaderboard"]}
            self.assertEqual(lb_by_name["v_good"]["status"], "SURVIVED_PREGATE")
            self.assertEqual(lb_by_name["v_spill"]["status"], "REJECTED_PREGATE")
            self.assertIn("LOCAL_MEM_SPILLS", lb_by_name["v_spill"]["rejection_reason"])
            self.assertEqual(lb_by_name["v_sync_bug"]["status"], "REJECTED_PREGATE")
            self.assertIn("LITMUS_FAILURE", lb_by_name["v_sync_bug"]["rejection_reason"])

            # All variants rejected -> exit_code 2, winner None
            res_all_rej = tournament.run_bench_tournament(
                baseline=base_cu,
                variants=[str(v_spill), str(v_sync)],
                arch="sm_120a",
                entry="k",
                dry_run=True,
                dev_check_fn=_fake_dev_check,
            )
            self.assertFalse(res_all_rej["ok"])
            self.assertEqual(res_all_rej["exit_code"], 2)
            self.assertEqual(res_all_rej["mode"], "all_rejected_pregate")
            self.assertIsNone(res_all_rej["winner"])

            # CLI --tournament --dry-run --skip-dev-check smoke check
            rc_cli, out_cli, err_cli = _run_cli([
                "bench-kernel",
                "--tournament",
                "--baseline", str(base_cu),
                "--variants", f"{v_good},{v_spill}",
                "--arch", "sm_120a",
                "--dry-run",
                "--skip-dev-check",
                "--json",
            ])
            self.assertEqual(rc_cli, 0, err_cli)
            obj_cli = json.loads(out_cli)
            self.assertEqual(obj_cli["schema"], tournament.TOURNAMENT_SCHEMA)
            self.assertEqual(obj_cli["survived_pregate_count"], 2)

    def test_tournament_executes_interleaved_race_with_shared_fp64_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vdir = root / "variants"
            vdir.mkdir()
            base_cu = root / "base.cu"
            v_fast = vdir / "v_fast.cu"
            v_slow = vdir / "v_slow.cu"
            v_bad_parity = vdir / "v_bad_parity.cu"
            for p in (base_cu, v_fast, v_slow, v_bad_parity):
                p.write_text("__global__ void k() {}\n", encoding="utf-8")

            mock_runner = root / "mock_runner.py"
            mock_runner.write_text(
                "import array, json, pathlib, sys\n"
                "variant = sys.argv[1]\n"
                "out_bin = pathlib.Path(sys.argv[2])\n"
                "if variant == 'baseline':\n"
                "    us, vals = 100.0, [1.0, 2.0, 3.0, 4.0]\n"
                "elif variant == 'v_fast':\n"
                "    us, vals = 70.0, [1.0, 2.0, 3.0, 4.0]\n"
                "elif variant == 'v_slow':\n"
                "    us, vals = 120.0, [1.0, 2.0, 3.0, 4.0]\n"
                "else:\n"
                "    us, vals = 50.0, [1.0, 2.0, 9.5, 4.0]  # faster but parity fail!\n"
                "arr = array.array('d', vals)\n"
                "out_bin.write_bytes(arr.tobytes())\n"
                "print(json.dumps({'ok': True, 'median_us': us, "
                "'l2_eviction_method': 'clean_read', 'l2_eviction_checksum': 42}))\n",
                encoding="utf-8",
            )

            res = tournament.run_bench_tournament(
                baseline=base_cu,
                variants_dir=vdir,
                runner=f"{sys.executable} {mock_runner} {{variant}} {{out_bin}}",
                shapes=["N=1024", "N=4096"],
                arch="sm_120a",
                skip_dev_check=True,
                seed=7,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["winner"], "v_fast")
            self.assertEqual(res["eviction_slots"], [
                {"shape": shape, "variant": arm, "l2_eviction_method": "clean_read",
                 "l2_eviction_checksum": 42}
                for shape, arms in res["executed_interleaved_orders"].items() for arm in arms
            ])
            lb = {r["variant"]: r for r in res["leaderboard"]}
            self.assertTrue(lb["v_fast"]["parity_pass"])
            self.assertAlmostEqual(lb["v_fast"]["speedup_vs_base_pct"], 30.0, places=1)
            self.assertFalse(lb["v_bad_parity"]["parity_pass"])
            self.assertEqual(lb["v_bad_parity"]["status"], "PARITY_FAIL")
            self.assertIn("PARITY_FAIL", lb["v_bad_parity"]["rejection_reason"])
            self.assertEqual(set(res["executed_interleaved_orders"]["N=1024"]), {"baseline", "v_fast", "v_slow", "v_bad_parity"})


class TestBuildFastIncrementalHelper(unittest.TestCase):
    def test_build_fast_compile_commands_ninja_ccache_and_timing_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "build"
            bdir.mkdir()
            (bdir / "CMakeCache.txt").write_text(
                "CMAKE_GENERATOR:INTERNAL=Ninja\n"
                "CMAKE_CUDA_COMPILER_LAUNCHER:STRING=\n",
                encoding="utf-8",
            )
            (bdir / "compile_commands.json").write_text(
                json.dumps([
                    {
                        "directory": str(bdir),
                        "file": "src/kernels/attn.cu",
                        "arguments": [
                            "/usr/local/cuda/bin/nvcc",
                            "-O3",
                            "-arch=sm_120a",
                            "-c",
                            "src/kernels/attn.cu",
                            "-o",
                            "CMakeFiles/engine.dir/src/kernels/attn.cu.o",
                        ],
                    }
                ]),
                encoding="utf-8",
            )
            (bdir / "build.ninja").write_text(
                "build CMakeFiles/engine.dir/src/kernels/attn.cu.o: CUDA_COMPILER__engine src/kernels/attn.cu\n"
                "build engine_bin: CUDA_EXECUTABLE_LINKER__engine CMakeFiles/engine.dir/src/kernels/attn.cu.o\n",
                encoding="utf-8",
            )

            # Plan mode with fake ccache available -> wraps single-TU compile command with ccache
            def _fake_which(name: str) -> str | None:
                return {"ccache": "/usr/bin/ccache", "ninja": "/usr/bin/ninja"}.get(name)

            plan = build_fast.run_build_fast(
                build_dir=bdir,
                tu="attn.cu",
                dry_run=True,
                which_fn=_fake_which,
            )
            self.assertTrue(plan["ok"])
            self.assertEqual(plan["mode"], "plan_dry_run")
            self.assertTrue(plan["ccache"]["available"])
            self.assertTrue(plan["ccache"]["wrapped_compile_step"])
            self.assertEqual(plan["compile_step"]["argv"][0], "ccache")
            self.assertEqual(plan["relink_step"]["target"], "engine_bin")
            self.assertIn("engine_bin", plan["relink_step"]["cmd"])

            # Execute mode with mocked runner -> logs compile vs relink seconds to JSONL
            calls: list[list[str]] = []

            def _fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, "", "")

            exec_res = build_fast.run_build_fast(
                build_dir=bdir,
                tu="attn.cu",
                dry_run=False,
                execute=True,
                which_fn=_fake_which,
                run_fn=_fake_run,
            )
            self.assertTrue(exec_res["ok"])
            self.assertEqual(exec_res["mode"], "executed")
            self.assertEqual(len(calls), 2)
            self.assertIsNotNone(exec_res["timing"])
            self.assertTrue(Path(exec_res["timing_log_path"]).is_file())
            self.assertEqual(exec_res["history_summary"]["runs_logged"], 1)

            # CLI --plan check
            rc, out, err = _run_cli([
                "build-fast",
                "--build-dir", str(bdir),
                "--tu", "attn.cu",
                "--plan",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            cli_obj = json.loads(out)
            self.assertEqual(cli_obj["schema"], build_fast.BUILD_FAST_SCHEMA)
            self.assertEqual(cli_obj["relink_step"]["target"], "engine_bin")

    def test_build_fast_zig_and_already_enabled_ccache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zdir = Path(td) / "zig_proj"
            zdir.mkdir()
            (zdir / "build.zig").write_text("const std = @import(\"std\");\n", encoding="utf-8")
            res = build_fast.run_build_fast(build_dir=zdir, dry_run=True)
            self.assertTrue(res["ok"])
            self.assertIn("zig", res["detected_build_systems"])
            self.assertEqual(res["compile_step"]["kind"], "zig_incremental")

            # Already-enabled ccache in CMakeCache.txt must not double-wrap compile_step
            cdir = Path(td) / "cmake_ccache"
            cdir.mkdir()
            (cdir / "CMakeCache.txt").write_text(
                "CMAKE_GENERATOR:INTERNAL=Ninja\n"
                "CMAKE_CUDA_COMPILER_LAUNCHER:STRING=ccache\n",
                encoding="utf-8",
            )
            (cdir / "build.ninja").write_text(
                "build obj/gemv.cu.o: CUDA_COMPILER src/gemv.cu\n"
                "build app: CUDA_LINKER obj/gemv.cu.o\n",
                encoding="utf-8",
            )
            res_ninja = build_fast.run_build_fast(
                build_dir=cdir,
                tu="gemv.cu",
                dry_run=True,
                which_fn=lambda name: f"/usr/bin/{name}" if name in ("ccache", "ninja") else None,
            )
            self.assertTrue(res_ninja["ok"])
            self.assertTrue(res_ninja["ccache"]["already_enabled"])
            self.assertFalse(res_ninja["ccache"]["wrapped_compile_step"])
            self.assertEqual(res_ninja["compile_step"]["kind"], "ninja_tu")
            self.assertIn("obj/gemv.cu.o", res_ninja["compile_step"]["cmd"])
            self.assertEqual(res_ninja["relink_step"]["target"], "app")


if __name__ == "__main__":
    unittest.main()
