"""Permanent anti-regression test suite for cuda-xray v0.6 methodology restoration.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`) and 100% self-contained on sanitized fixtures
(zero hardcoded host paths). Optionally exercises live campaign receipts when the
`CUDA_XRAY_HY41_RECEIPTS_DIR` environment variable is set.
"""
from __future__ import annotations

import array
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

_KLIB_WB_PATCHER = None


def setUpModule() -> None:
    global _KLIB_WB_PATCHER
    _KLIB_WB_PATCHER = patch.dict(os.environ, {"CUDA_XRAY_KLIB_WRITEBACK": "0"})
    _KLIB_WB_PATCHER.start()


def tearDownModule() -> None:
    if _KLIB_WB_PATCHER is not None:
        _KLIB_WB_PATCHER.stop()

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import backtest_hy41_methodology as backtest
from cuda_xray import (
    ablate,
    agent_workflow,
    analyzer,
    bench_kernel,
    cli,
    diff_tester,
    doctor,
    lachesis,
    lean_proof,
    methodology,
    tournament,
)


class TestMethodologyRegressionSuite(unittest.TestCase):
    """Enforces all 5 historical regression cases plus permanent CLI/doctor/toolchain contracts."""

    def test_backtest_all_5_cases_on_sanitized_fixtures(self) -> None:
        report = backtest.run_backtest(receipts_dir=None)
        self.assertEqual(report["source_mode"], "sanitized_fixtures")
        self.assertEqual(report["cases_total"], 5)
        self.assertEqual(report["cases_passed"], 5, json.dumps(report, indent=2))
        self.assertTrue(report["ok"], json.dumps(report, indent=2))
        self.assertEqual(report["cases"]["case1_salvage_fast_buggy_prefill"]["verdict"], "SALVAGE_CANDIDATE")
        self.assertEqual(report["cases"]["case2_clean_kl_matched_graduation"]["verdict"], "BLOCKED_FROM_GRADUATION")
        self.assertEqual(report["cases"]["case3_b12_control_variance_detected"]["graduate_verdict"], "CONTROL_VARIANCE_DETECTED")
        self.assertEqual(report["cases"]["case3_b12_control_variance_detected"]["ablate_verdict"], "CONTROL_VARIANCE_DETECTED")
        self.assertTrue(report["cases"]["case4_multibottleneck_batched_coach"]["batched_screening"])
        self.assertTrue(report["cases"]["case5_permanent_contracts"]["ok"])

    def test_optional_live_hy41_receipts_hook(self) -> None:
        raw_dir = os.environ.get("CUDA_XRAY_HY41_RECEIPTS_DIR")
        if not raw_dir:
            self.skipTest("CUDA_XRAY_HY41_RECEIPTS_DIR not set")
        rdir = Path(raw_dir)
        self.assertTrue(rdir.is_dir(), f"Receipt directory not found: {rdir}")
        report = backtest.run_backtest(receipts_dir=rdir)
        self.assertEqual(report["source_mode"], "live_receipts")
        self.assertTrue(report["matched_receipt_files"])
        self.assertTrue(report["ok"], json.dumps(report, indent=2))

    def test_kl_tol_default_vs_bit_exact_opt_in_and_telemetry(self) -> None:
        # BF16/FP16 small reassociation drift passes kl_tol and reports bitwise_match=False as telemetry
        for dt, delta in (("bf16", 0.008), ("f16", 0.001), ("f32", 1e-5)):
            base = diff_tester.pack_elements([1.0, 2.0, -0.5, 0.25], dt)
            cand = diff_tester.pack_elements([1.0 + delta, 2.0 - delta, -0.5, 0.25], dt)
            r_kl = diff_tester.compare_outputs(base, cand, dtype=dt)
            self.assertTrue(r_kl["ok"], (dt, r_kl))
            self.assertEqual(r_kl["parity_mode"], "kl_tol")
            self.assertFalse(r_kl["bitwise_match"])
            self.assertIn("max_abs_diff", r_kl)
            self.assertIn("max_rel_diff", r_kl)
            self.assertIn("kl_delta", r_kl)
            self.assertIn("top1_match", r_kl)

            r_bit = diff_tester.compare_outputs(base, cand, dtype=dt, parity_mode="bit_exact")
            self.assertFalse(r_bit["ok"])
            self.assertEqual(r_bit["error_code"], "BITWISE_MISMATCH")

        # NaN / Inf and poison ALWAYS fail even in kl_tol mode
        base_f32 = diff_tester.pack_elements([1.0, 2.0, 3.0, 4.0], "f32")
        nan_f32 = diff_tester.pack_elements([1.0, float("nan"), 3.0, 4.0], "f32")
        r_nan = diff_tester.compare_outputs(base_f32, nan_f32, dtype="f32", parity_mode="kl_tol")
        self.assertFalse(r_nan["ok"])
        self.assertEqual(r_nan["error_code"], "NAN_OR_INF")

        # Huge KL drift fails kl_tol with KL_TOLERANCE_EXCEEDED
        bad_logits = diff_tester.pack_elements([0.0, 0.0, 10.0, -5.0], "f32")
        r_kl_fail = diff_tester.compare_outputs(base_f32, bad_logits, dtype="f32", parity_mode="kl_tol", max_kl=0.001)
        self.assertFalse(r_kl_fail["ok"])
        self.assertEqual(r_kl_fail["error_code"], "KL_TOLERANCE_EXCEEDED")

    def test_salvage_candidate_in_race_and_ablate(self) -> None:
        # Standalone race with +25% speedup and parity failure -> SALVAGE_CANDIDATE (never flat REVERT)
        salv = methodology.evaluate_salvage_candidate(
            speedup_pct=25.0,
            parity_ok=False,
            bug_category="VALUE_OR_LAYOUT_MISMATCH",
            candidate_label="fast_moe_v2",
        )
        self.assertTrue(salv["is_salvage_candidate"])
        self.assertEqual(salv["verdict"], "SALVAGE_CANDIDATE")
        self.assertTrue(salv["preserve_branch"])
        self.assertTrue(salv["branch_metadata"]["do_not_revert"])

        # Slow buggy candidate (+2% standalone) -> NOT salvage
        no_salv = methodology.evaluate_salvage_candidate(speedup_pct=2.0, parity_ok=False)
        self.assertFalse(no_salv["is_salvage_candidate"])

        # Ablation with +12% E2E gain and parity fail -> SALVAGE_CANDIDATE
        ab_res = ablate.analyze_ablation({
            "toggles": ["opt_a"],
            "design": "loo",
            "direction": "higher",
            "parity_passed": False,
            "kl_delta": 0.02,
            "runs": [
                {"run_id": "anchor_off", "role": "anchor_off", "x": [-1], "metric": 3000.0, "samples": [3000.0]},
                {"run_id": "anchor_on", "role": "anchor_on", "x": [1], "metric": 3400.0, "samples": [3400.0]},
            ],
        })
        self.assertEqual(ab_res["verdict"], "SALVAGE_CANDIDATE")
        self.assertTrue(ab_res["preserve_branch"])
        self.assertIn("salvage_guidance", ab_res)

    def test_coach_batched_screening_across_all_tiers_and_single_bottleneck_serial(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Multi-bottleneck Tier 1 trace (4 high-ROI kernels -> PB screening)
            t1_multi = root / "tier1_multi.json"
            t1_multi.write_text(json.dumps({
                "chip": "rtx_pro_6000_blackwell_workstation",
                "wall_span_us": 100000.0,
                "gpu_busy_us": 99500.0,
                "kernels": [
                    {"kernel": "moe_stage1_kernel", "short_name": "moe_stage1_kernel", "calls": 40, "total_us": 30000.0, "exclusive_us": 30000.0},
                    {"kernel": "moe_stage2_kernel", "short_name": "moe_stage2_kernel", "calls": 40, "total_us": 25000.0, "exclusive_us": 25000.0},
                    {"kernel": "mla_splitkv_kernel", "short_name": "mla_splitkv_kernel", "calls": 40, "total_us": 25000.0, "exclusive_us": 25000.0},
                    {"kernel": "router_topk_kernel", "short_name": "router_topk_kernel", "calls": 40, "total_us": 19500.0, "exclusive_us": 19500.0},
                ],
            }), encoding="utf-8")
            res_multi = agent_workflow.run_next(t1_multi)
            self.assertTrue(res_multi["coach"]["batched_screening"])
            self.assertEqual(res_multi["coach"]["recommended_verb"], "ablate")
            self.assertEqual(res_multi["coach"]["screening_design"], "pb")
            self.assertTrue(res_multi["coach"]["lean_proof_targets"])

            # 2-factor multi-bottleneck Tier 2 trace (spills -> factorial screening)
            t2_multi = root / "tier2_multi.json"
            t2_multi.write_text(json.dumps({
                "chip": "rtx_pro_6000_blackwell_workstation",
                "wall_span_us": 100000.0,
                "gpu_busy_us": 99500.0,
                "kernels": [
                    {"kernel": "spilly_gemm_a", "short_name": "spilly_gemm_a", "calls": 20, "total_us": 55000.0, "exclusive_us": 55000.0, "local_mem_per_thread": 64},
                    {"kernel": "spilly_gemm_b", "short_name": "spilly_gemm_b", "calls": 20, "total_us": 44500.0, "exclusive_us": 44500.0, "local_mem_per_thread": 32},
                ],
            }), encoding="utf-8")
            res_t2 = agent_workflow.run_next(t2_multi)
            self.assertIn("TIER 2", res_t2["tier"])
            self.assertTrue(res_t2["coach"]["batched_screening"])
            self.assertEqual(res_t2["coach"]["screening_design"], "factorial")

            # Single-bottleneck trace -> serial single-kernel `check`
            single = root / "single.json"
            single.write_text(json.dumps({
                "chip": "rtx_pro_6000_blackwell_workstation",
                "wall_span_us": 100000.0,
                "gpu_busy_us": 99500.0,
                "kernels": [
                    {"kernel": "dominant_gemv", "short_name": "dominant_gemv", "calls": 100, "total_us": 97000.0, "exclusive_us": 97000.0},
                    {"kernel": "tiny_epilogue", "short_name": "tiny_epilogue", "calls": 100, "total_us": 2500.0, "exclusive_us": 2500.0},
                ],
            }), encoding="utf-8")
            res_single = agent_workflow.run_next(single)
            self.assertFalse(res_single["coach"]["batched_screening"])
            self.assertEqual(res_single["coach"]["recommended_verb"], "check")

    def test_doctor_detects_drift_missing_tools_and_healthy_install(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            repo = root / "repo"
            (repo / "skills" / "cuda-xray").mkdir(parents=True)
            skill_content = "# test skill\n"
            (repo / "skills" / "cuda-xray" / "SKILL.md").write_text(skill_content, encoding="utf-8")
            subprocess.check_call(["git", "init", "-q", str(repo)])
            subprocess.check_call(["git", "-C", str(repo), "config", "user.email", "test@example.com"])
            subprocess.check_call(["git", "-C", str(repo), "config", "user.name", "Test"])
            subprocess.check_call(["git", "-C", str(repo), "add", "."])
            subprocess.check_call(["git", "-C", str(repo), "commit", "-q", "-m", "init"])
            head_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            # 1. Empty home -> catches missing install, skill roots, Lean 4, and evtchk
            env_empty = {"HOME": str(home), "PATH": ""}
            d_bad = doctor.run_doctor(repo_dir=repo, env=env_empty)
            self.assertFalse(d_bad["ok"])
            self.assertEqual(d_bad["exit_code"], 2)
            codes = {f["code"] for f in d_bad["findings"]}
            self.assertIn("LIVE_INSTALL_MISSING", codes)
            self.assertIn("SKILL_ROOT_MISSING", codes)
            self.assertIn("LEAN_TOOLCHAIN_MISSING", codes)
            self.assertIn("EVTCHK_NOT_FOUND", codes)

            # 2. Stale install snapshot (different SHA) -> catches LIVE_INSTALL_DRIFT
            stale_dir = home / ".local" / "opt" / "cuda-xray-deadbee12345"
            (stale_dir / "skills" / "cuda-xray" / "scripts").mkdir(parents=True)
            (stale_dir / "skills" / "cuda-xray" / "SKILL.md").write_text("# stale\n", encoding="utf-8")
            stale_cli = stale_dir / "skills" / "cuda-xray" / "scripts" / "cuda-xray"
            stale_cli.write_text("#!/bin/sh\n", encoding="utf-8")
            stale_cli.chmod(0o755)
            (home / ".local" / "bin").mkdir(parents=True)
            (home / ".local" / "bin" / "cuda-xray").symlink_to(stale_cli)
            d_drift = doctor.run_doctor(repo_dir=repo, env=env_empty)
            drift_codes = {f["code"] for f in d_drift["findings"]}
            self.assertIn("LIVE_INSTALL_DRIFT", drift_codes)

            # 3. Healthy install matching HEAD + 4 skill roots + Lean/Lachesis stubs -> HEALTHY (exit 0)
            good_dir = home / ".local" / "opt" / f"cuda-xray-{head_sha[:12]}"
            (good_dir / "skills" / "cuda-xray" / "scripts").mkdir(parents=True)
            (good_dir / "skills" / "cuda-xray" / "SKILL.md").write_text(skill_content, encoding="utf-8")
            good_cli = good_dir / "skills" / "cuda-xray" / "scripts" / "cuda-xray"
            good_cli.write_text("#!/bin/sh\n", encoding="utf-8")
            good_cli.chmod(0o755)
            (home / ".local" / "bin" / "cuda-xray").unlink()
            (home / ".local" / "bin" / "cuda-xray").symlink_to(good_cli)

            for sroot in (
                home / ".agents" / "skills" / "cuda-xray",
                home / ".gemini" / "config" / "skills" / "cuda-xray",
                home / ".codex" / "skills" / "cuda-xray",
                home / ".local" / "share" / "cuda-xray",
            ):
                sroot.parent.mkdir(parents=True, exist_ok=True)
                sroot.symlink_to(good_dir / "skills" / "cuda-xray")

            elan_bin = home / ".local" / "opt" / "elan" / "bin"
            (home / ".local" / "opt" / "elan" / "toolchains").mkdir(parents=True)
            elan_bin.mkdir(parents=True)
            for tool, ver in (("elan", "elan 4.5.0"), ("lean", "Lean 4.35.0"), ("lake", "Lake 5.0.0")):
                p = elan_bin / tool
                p.write_text(f"#!/bin/sh\necho '{ver}'\n", encoding="utf-8")
                p.chmod(0o755)
                (home / ".local" / "bin" / tool).symlink_to(p)

            lach = home / ".local" / "opt" / "lachesis" / "Lachesis"
            (lach / ".lake" / "build" / "lib" / "lean").mkdir(parents=True)
            (lach / ".lake" / "build" / "bin").mkdir(parents=True)
            (lach / "lakefile.toml").write_text('name = "Lachesis"\n', encoding="utf-8")
            (lach / ".lake" / "build" / "lib" / "lean" / "Lachesis.olean").write_bytes(b"stub")
            evt = lach / ".lake" / "build" / "bin" / "evtchk"
            evt.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            evt.chmod(0o755)
            (home / ".local" / "bin" / "evtchk").symlink_to(evt)

            d_ok = doctor.run_doctor(repo_dir=repo, env=env_empty)
            self.assertTrue(d_ok["ok"], json.dumps(d_ok, indent=2))
            self.assertEqual(d_ok["verdict"], "HEALTHY")
            self.assertEqual(d_ok["exit_code"], 0)
            self.assertTrue(d_ok["toolchain"]["ok"])
            self.assertTrue(d_ok["skill_roots"]["ok"])

    def test_cli_accepts_parity_mode_and_doctor(self) -> None:
        parser = cli.build_parser()
        ns_gr = parser.parse_args(["graduate", "--ptx", "k.ptx"])
        self.assertEqual(ns_gr.parity_mode, "kl_tol")
        self.assertAlmostEqual(ns_gr.max_kl, 0.001)

        ns_rc = parser.parse_args(["race", "--baseline", "a.cu", "--candidate", "b.cu", "--parity-mode", "bit_exact"])
        self.assertEqual(ns_rc.parity_mode, "bit_exact")

        ns_ab = parser.parse_args(["ablate", "analyze", "--results", "r.json"])
        self.assertEqual(ns_ab.parity_mode, "kl_tol")
        self.assertAlmostEqual(ns_ab.max_kl, 0.001)

        ns_doc = parser.parse_args(["doctor", "--repo-dir", ".", "--json"])
        self.assertEqual(ns_doc.repo_dir, ".")
        self.assertTrue(ns_doc.as_json)

    def test_lachesis_sm120_patch_headers_valid(self) -> None:
        # Ensure patches/lachesis-sm120.patch has valid unified-diff hunk line counts
        patch_text = (REPO_ROOT / "patches" / "lachesis-sm120.patch").read_text(encoding="utf-8")
        self.assertIn("@@ -104,6 +104,11 @@", patch_text)
        self.assertIn("@@ -136,6 +141,11 @@", patch_text)
        self.assertIn("@@ -243,9 +253,26 @@", patch_text)

    def test_p0_2_bench_kernel_and_tournament_enforce_bit_exact_and_kl_tol(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_bin = root / "base.bin"
            cand_bin = root / "cand.bin"
            base_bin.write_bytes(b"bin")
            cand_bin.write_bytes(b"bin")

            def _make_runner(cand_us: float):
                def _run(cmd, **_kw):
                    dump_idx = cmd.index("--dump-out") + 1
                    is_base = "base.bin" in cmd[0]
                    vals = [1.0, 2.0, 3.0, 4.0] if is_base else [1.0 + 1e-5, 2.0 - 1e-5, 3.0, 4.0]
                    Path(cmd[dump_idx]).write_bytes(array.array("d", vals).tobytes())
                    med = 50.0 if is_base else cand_us
                    payload = json.dumps({"ok": True, "median_us": med, "raw_samples_us": [med] * 5})
                    return subprocess.CompletedProcess(cmd, 0, payload + "\n", "")
                return _run

            # 1. run_bench_kernel(..., parity_mode="bit_exact") on 1e-5 float diff MUST NOT return KEEP/ok=True/rc=0
            r_bit_fast = bench_kernel.run_bench_kernel(
                baseline=base_bin,
                candidate=cand_bin,
                shapes=["N=4"],
                atol=1e-4,
                rtol=1e-4,
                parity_mode="bit_exact",
                run_fn=_make_runner(30.0),
            )
            self.assertFalse(r_bit_fast["ok"])
            self.assertNotEqual(r_bit_fast["verdict"], "KEEP")
            self.assertEqual(r_bit_fast["verdict"], "SALVAGE_CANDIDATE")
            self.assertEqual(r_bit_fast["exit_code"], 2)

            r_bit_slow = bench_kernel.run_bench_kernel(
                baseline=base_bin,
                candidate=cand_bin,
                shapes=["N=4"],
                atol=1e-4,
                rtol=1e-4,
                parity_mode="bit_exact",
                run_fn=_make_runner(48.0),
            )
            self.assertFalse(r_bit_slow["ok"])
            self.assertEqual(r_bit_slow["verdict"], "REVERT")
            self.assertEqual(r_bit_slow["exit_code"], 2)

            # 2. run_bench_kernel(..., parity_mode="kl_tol", max_kl=1e-12) on 1e-5 float diff MUST NOT return KEEP/ok=True/rc=0
            r_kl_tight = bench_kernel.run_bench_kernel(
                baseline=base_bin,
                candidate=cand_bin,
                shapes=["N=4"],
                atol=1e-4,
                rtol=1e-4,
                parity_mode="kl_tol",
                max_kl=1e-12,
                run_fn=_make_runner(30.0),
            )
            self.assertFalse(r_kl_tight["ok"])
            self.assertNotEqual(r_kl_tight["verdict"], "KEEP")
            self.assertEqual(r_kl_tight["verdict"], "SALVAGE_CANDIDATE")
            self.assertEqual(r_kl_tight["exit_code"], 2)

            # Control: same 1e-5 float diff PASSES default kl_tol (max_kl=0.001)
            r_kl_default = bench_kernel.run_bench_kernel(
                baseline=base_bin,
                candidate=cand_bin,
                shapes=["N=4"],
                atol=1e-4,
                rtol=1e-4,
                parity_mode="kl_tol",
                max_kl=0.001,
                run_fn=_make_runner(30.0),
            )
            self.assertTrue(r_kl_default["ok"])
            self.assertEqual(r_kl_default["verdict"], "KEEP")
            self.assertEqual(r_kl_default["exit_code"], 0)

            # 3. run_bench_tournament under bit_exact AND kl_tol(max_kl=1e-12) MUST NOT elect failing variant
            for mode, mkl in (("bit_exact", 0.0), ("kl_tol", 1e-12)):
                t_res = tournament.run_bench_tournament(
                    baseline=base_bin,
                    variants=[str(cand_bin)],
                    shapes=["N=4"],
                    atol=1e-4,
                    rtol=1e-4,
                    parity_mode=mode,
                    max_kl=mkl,
                    skip_dev_check=True,
                    run_fn=_make_runner(30.0),
                )
                self.assertFalse(t_res["ok"], (mode, t_res))
                self.assertNotEqual(t_res["winner"], "cand", (mode, t_res))
                self.assertEqual(t_res["exit_code"], 2, (mode, t_res))

    def test_p0_3_ablate_bit_exact_rejection_and_control_variance_exit_code(self) -> None:
        base_runs = [
            {"run_id": "anchor_off", "role": "anchor_off", "x": [-1], "metric": 100.0, "samples": [100.0]},
            {"run_id": "anchor_on", "role": "anchor_on", "x": [1], "metric": 98.0, "samples": [98.0]},
        ]
        # Under bit_exact, bitwise_match=False / all_bitwise_equal=False / bit_exact=False MUST reject even with kl_delta omitted or 0.0
        for flag_key in ("bitwise_match", "all_bitwise_equal", "bit_exact"):
            for kl_extra in ({}, {"kl_delta": 0.0}):
                payload = {
                    "toggles": ["opt_a"],
                    "design": "loo",
                    "direction": "lower",
                    "parity_passed": True,
                    flag_key: False,
                    **kl_extra,
                    "runs": base_runs,
                }
                res = ablate.analyze_ablation(payload, parity_mode="bit_exact")
                self.assertFalse(res["ok"], (flag_key, kl_extra, res))
                self.assertEqual(res["exit_code"], 2, (flag_key, kl_extra, res))

        # CONTROL_VARIANCE_DETECTED MUST return ok=False and exit_code=2
        res_cv = ablate.analyze_ablation({
            "toggles": ["b12_fusion"],
            "design": "loo",
            "direction": "lower",
            "metric_name": "verif_rounds",
            "runs": [
                {"run_id": "anchor_off", "role": "anchor_off", "x": [-1], "metric": 78.0, "samples": [77.0, 79.0]},
                {"run_id": "anchor_on", "role": "anchor_on", "x": [1], "metric": 81.0, "samples": [81.0]},
            ],
        })
        self.assertEqual(res_cv["verdict"], "CONTROL_VARIANCE_DETECTED")
        self.assertFalse(res_cv["ok"])
        self.assertEqual(res_cv["exit_code"], 2)

        # P1 cleanup: run_ablation forwards parity_mode/max_kl and _extract_kl_divergence parses inf/nan strings
        plan = ablate.plan_ablation(["opt_a"], design="loo")
        run_res = ablate.run_ablation(
            plan=plan,
            cmd_template="echo 10.0",
            parity_mode="bit_exact",
            max_kl=0.002,
            run_fn=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, '{"metric": 10.0}\n', ""),
        )
        self.assertEqual(run_res["parity_mode"], "bit_exact")
        self.assertEqual(run_res["max_kl"], 0.0)
        self.assertTrue(math.isinf(agent_workflow._extract_kl_divergence({"kl_delta": "inf"})))
        self.assertTrue(math.isnan(agent_workflow._extract_kl_divergence({"kl_delta": "nan"})))

    def test_p0_1_public_hygiene_contract(self) -> None:
        host_tokens = ("think" + "station", "sp" + "ark1", "sp" + "ark2", "site-" + "a")
        path_tokens = ("~/" + "Work/", "~/" + "orca/", "/" + "home/[A-Za-z0-9._-]+/")
        forbidden_hosts = re.compile("(" + "|".join(host_tokens) + ")", re.IGNORECASE)
        forbidden_paths = re.compile("(" + "|".join(path_tokens) + ")")
        forbidden_jobs = re.compile(r"\bjob-[0-9a-f]{6,}\b", re.IGNORECASE)
        targets = (
            REPO_ROOT / "src" / "cuda_xray" / "klib_hook.py",
            REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md",
            REPO_ROOT / "tests" / "test_amdahl_megafusion.py",
            REPO_ROOT / "tests" / "test_klib_hook_and_cleanup.py",
        )
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(forbidden_hosts.search(text), f"Internal hostname leaked in {path.name}")
            self.assertIsNone(forbidden_paths.search(text), f"Private local path leaked in {path.name}")
            self.assertIsNone(forbidden_jobs.search(text), f"Internal job ID leaked in {path.name}")


if __name__ == "__main__":
    unittest.main()
