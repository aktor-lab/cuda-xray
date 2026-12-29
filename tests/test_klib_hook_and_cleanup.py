"""Offline CPU tests for silent external kernel library hook, vault removal, and Lean proof linkage.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU calls, pure Python stdlib.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import agent_workflow, cli, klib_hook, lean_proof, tournament


REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_fake_klib(script_path: Path, body: str) -> Path:
    script_path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script_path


def _write_trace(path: Path, kernels: list[dict], *, chip: str = "rtx_pro_6000_blackwell_workstation") -> Path:
    total = sum(float(k.get("total_us", 0.0)) for k in kernels)
    payload = {
        "chip": chip,
        "wall_span_us": total,
        "gpu_busy_us": total,
        "kernels": kernels,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestSilentExternalKlibHook(unittest.TestCase):
    def test_silent_when_unconfigured_no_subprocess_no_key_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_home = root / "empty_home"
            empty_home.mkdir()
            trace = _write_trace(
                root / "high_prio.json",
                [
                    {
                        "kernel": "moe_stage1_gemv",
                        "short_name": "moe_stage1_gemv",
                        "calls": 100,
                        "graph_calls": 100,
                        "total_us": 9000.0,
                        "exclusive_us": 9000.0,
                        "avg_us": 90.0,
                    },
                ],
            )

            clean_env = {"HOME": str(empty_home), "PATH": os.environ.get("PATH", "")}
            with patch.dict(os.environ, clean_env, clear=True):
                with patch.object(subprocess, "run", side_effect=AssertionError("must not invoke subprocess")) as mock_run:
                    res = agent_workflow.run_next(trace)
            mock_run.assert_not_called()
            self.assertTrue(res["ok"])
            self.assertNotIn("external_library_hits", res)
            self.assertNotIn("External Library Hits", res["action_card"])
            self.assertNotIn("klib", res["action_card"].lower())
            self.assertNotIn("kernel-library", res["action_card"].lower())

    def test_invokes_fake_klib_via_env_and_via_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args_log = root / "klib_args.json"
            fake_klib = _write_fake_klib(
                root / "fake_klib.py",
                (
                    "import json, sys\n"
                    f"open({str(args_log)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n"
                    "print(json.dumps({'matches': [\n"
                    "  {'id': 'lib-moe-01', 'title': 'Fused MoE GEMV', 'status': 'verified', 'score': 0.95},\n"
                    "  {'id': 'lib-moe-02', 'title': 'Vectorized MoE', 'status': 'verified', 'score': 0.88},\n"
                    "]}))\n"
                ),
            )
            trace = _write_trace(
                root / "high_moe.json",
                [
                    {
                        "kernel": "moe_stage1_gemv",
                        "short_name": "moe_stage1_gemv",
                        "calls": 100,
                        "graph_calls": 100,
                        "total_us": 9000.0,
                        "exclusive_us": 9000.0,
                        "avg_us": 90.0,
                    },
                ],
            )

            # 1. Configured via environment variables (CUDA_XRAY_KLIB_BIN + CUDA_XRAY_KLIB_ROOT)
            empty_home = root / "home_env"
            empty_home.mkdir()
            env_cfg = {
                "HOME": str(empty_home),
                "PATH": os.environ.get("PATH", ""),
                "CUDA_XRAY_KLIB_BIN": str(fake_klib),
                "CUDA_XRAY_KLIB_ROOT": "/opt/custom-klib",
            }
            with patch.dict(os.environ, env_cfg, clear=True):
                res_env = agent_workflow.run_next(trace)

            self.assertIn("external_library_hits", res_env)
            self.assertEqual(len(res_env["external_library_hits"]), 2)
            self.assertEqual(res_env["external_library_hits"][0]["id"], "lib-moe-01")
            self.assertIn("External Library Hits: lib-moe-01", res_env["action_card"])
            argv_seen = json.loads(args_log.read_text(encoding="utf-8"))
            self.assertEqual(
                argv_seen,
                [
                    "match", "--backend", "cuda", "--arch", res_env["arch"],
                    "--op", "moe", "--top", "3", "--json", "--root", "/opt/custom-klib",
                ],
            )

            # 2. Configured via ~/.config/cuda-xray/klib.json (without env vars)
            args_log.unlink()
            cfg_home = root / "home_cfg"
            cfg_file = cfg_home / ".config" / "cuda-xray" / "klib.json"
            cfg_file.parent.mkdir(parents=True)
            cfg_file.write_text(
                json.dumps({"bin": str(fake_klib), "root": "/srv/klib-store"}),
                encoding="utf-8",
            )
            env_file_only = {"HOME": str(cfg_home), "PATH": os.environ.get("PATH", "")}
            with patch.dict(os.environ, env_file_only, clear=True):
                res_cfg = agent_workflow.run_next(trace)

            self.assertIn("external_library_hits", res_cfg)
            self.assertEqual(res_cfg["external_library_hits"][0]["id"], "lib-moe-01")
            argv_cfg = json.loads(args_log.read_text(encoding="utf-8"))
            self.assertEqual(
                argv_cfg,
                [
                    "match", "--backend", "cuda", "--arch", res_cfg["arch"],
                    "--op", "moe", "--top", "3", "--json", "--root", "/srv/klib-store",
                ],
            )

    def test_gating_respects_priority_high_skips_amdahl_tier3_and_non_fusion_roofline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            called_flag = root / "called.txt"
            fake_klib = _write_fake_klib(
                root / "fake_klib_gate.py",
                (
                    "import json, sys\n"
                    f"open({str(called_flag)!r}, 'a', encoding='utf-8').write(' '.join(sys.argv[1:]) + '\\n')\n"
                    "print(json.dumps({'matches': [{'id': 'hit-1', 'title': 'Hit', 'status': 'verified'}]}))\n"
                ),
            )
            env_cfg = {
                "HOME": str(root / "h"),
                "PATH": os.environ.get("PATH", ""),
                "CUDA_XRAY_KLIB_BIN": str(fake_klib),
            }

            # Case A: AMDAHL_SKIP_MICRO (25 equal 4% kernels -> every kernel has 2x E2E ceiling 2.04% < 3%)
            # Keep total launches low (25 calls over 25 ms -> 1 launch/ms) so Tier 0 fusion doesn't trigger
            amdahl_kernels = [
                {
                    "kernel": f"micro_op_{i}",
                    "short_name": f"micro_op_{i}",
                    "calls": 1,
                    "graph_calls": 1,
                    "total_us": 1000.0,
                    "exclusive_us": 1000.0,
                    "avg_us": 1000.0,
                }
                for i in range(25)
            ]
            t_amdahl = _write_trace(root / "amdahl_only.json", amdahl_kernels)
            with patch.dict(os.environ, env_cfg, clear=True):
                res_a = agent_workflow.run_next(t_amdahl)
            self.assertEqual(res_a["bottleneck"]["amdahl_tag"], "PRIORITY: AMDAHL_SKIP_MICRO")
            self.assertNotIn("external_library_hits", res_a)
            self.assertFalse(called_flag.exists(), "klib must not run on AMDAHL_SKIP_MICRO")

            # Case B: Tier 3 flag sweep (balanced 10-kernel trace, non-memory-named, low launch density)
            t3_kernels = [
                {
                    "kernel": f"balanced_stage_{i}",
                    "short_name": f"balanced_stage_{i}",
                    "calls": 2,
                    "graph_calls": 2,
                    "total_us": 1000.0,
                    "exclusive_us": 1000.0,
                    "avg_us": 500.0,
                    "grid_ctas": 256,
                }
                for i in range(10)
            ]
            t_tier3 = _write_trace(root / "tier3.json", t3_kernels)
            with patch.dict(os.environ, env_cfg, clear=True):
                res_t3 = agent_workflow.run_next(t_tier3)
            self.assertEqual(res_t3["tier"], agent_workflow.TIER_3)
            self.assertNotIn("external_library_hits", res_t3)
            self.assertFalse(called_flag.exists(), "klib must not run on TIER 3 flag sweeps")

            # Case C: ROOFLINE_STOP on plain GEMV (op='gemv', not fusion/megakernel/pdl) -> skipped
            t_roof_gemv = _write_trace(
                root / "roof_gemv.json",
                [
                    {
                        "kernel": "dense_gemv_k4",
                        "short_name": "dense_gemv_k4",
                        "calls": 4,
                        "graph_calls": 4,
                        "total_us": 9000.0,
                        "exclusive_us": 9000.0,
                        "avg_us": 2250.0,
                        "grid_ctas": 512,
                        "sol_bw_pct": 91.0,
                    },
                ],
            )
            with patch.dict(os.environ, env_cfg, clear=True):
                res_rg = agent_workflow.run_next(t_roof_gemv)
            self.assertTrue(res_rg["roofline_stop"])
            self.assertNotIn("external_library_hits", res_rg)
            self.assertFalse(called_flag.exists(), "klib must not run on non-fusion ROOFLINE_STOP")

            # Case D: ROOFLINE_STOP with fusion/megakernel/pdl op -> ALLOWED
            t_roof_fusion = _write_trace(
                root / "roof_fusion.json",
                [
                    {
                        "kernel": "fused_sandwich_gemv",
                        "short_name": "fused_sandwich_gemv",
                        "calls": 4,
                        "graph_calls": 4,
                        "total_us": 9000.0,
                        "exclusive_us": 9000.0,
                        "avg_us": 2250.0,
                        "grid_ctas": 512,
                        "sol_bw_pct": 91.0,
                    },
                ],
            )
            with patch.dict(os.environ, env_cfg, clear=True):
                res_rf = agent_workflow.run_next(t_roof_fusion)
            self.assertTrue(res_rf["roofline_stop"])
            self.assertIn("external_library_hits", res_rf)
            self.assertTrue(called_flag.exists())
            self.assertIn("--op fusion", called_flag.read_text(encoding="utf-8"))

    def test_fail_open_on_missing_binary_timeout_bad_json_and_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trace = _write_trace(
                root / "high.json",
                [
                    {
                        "kernel": "moe_gemv_k4",
                        "short_name": "moe_gemv_k4",
                        "calls": 100,
                        "graph_calls": 100,
                        "total_us": 9000.0,
                        "exclusive_us": 9000.0,
                        "avg_us": 90.0,
                    },
                ],
            )

            # 1. Missing binary
            with patch.dict(
                os.environ,
                {"HOME": str(root / "h"), "CUDA_XRAY_KLIB_BIN": str(root / "nonexistent_klib")},
                clear=True,
            ):
                res_miss = agent_workflow.run_next(trace)
            self.assertTrue(res_miss["ok"])
            self.assertNotIn("external_library_hits", res_miss)

            # 2. Invalid JSON
            bad_json_klib = _write_fake_klib(root / "bad_json.py", "print('{not valid json')")
            with patch.dict(
                os.environ,
                {"HOME": str(root / "h"), "CUDA_XRAY_KLIB_BIN": str(bad_json_klib)},
                clear=True,
            ):
                res_bad = agent_workflow.run_next(trace)
            self.assertTrue(res_bad["ok"])
            self.assertNotIn("external_library_hits", res_bad)

            # 3. Non-zero exit
            fail_klib = _write_fake_klib(root / "fail_exit.py", "import sys; sys.exit(1)")
            with patch.dict(
                os.environ,
                {"HOME": str(root / "h"), "CUDA_XRAY_KLIB_BIN": str(fail_klib)},
                clear=True,
            ):
                res_fail = agent_workflow.run_next(trace)
            self.assertTrue(res_fail["ok"])
            self.assertNotIn("external_library_hits", res_fail)

            # 4. Timeout (hard 2s timeout, tested fast via mocked TimeoutExpired + real short timeout)
            def _raise_timeout(*_args, **kwargs):
                self.assertLessEqual(kwargs.get("timeout", 99.0), 2.0)
                raise subprocess.TimeoutExpired(cmd=["klib"], timeout=2.0)

            hits_to = klib_hook.query_external_library(
                arch="sm_120a",
                bottleneck={"short_name": "moe_gemv", "priority": "PRIORITY: HIGH", "amdahl_skip_micro": False},
                tier=agent_workflow.TIER_1,
                env={"CUDA_XRAY_KLIB_BIN": "/fake/klib"},
                run_fn=_raise_timeout,
            )
            self.assertIsNone(hits_to)


class TestVaultRemovalAndPublicHygiene(unittest.TestCase):
    def test_vault_removed_from_repo_and_cli_and_skill_md_clean(self) -> None:
        self.assertFalse((REPO_ROOT / "src" / "cuda_xray" / "vault.py").exists())
        self.assertFalse((REPO_ROOT / "src" / "cuda_xray" / "vault_index.json").exists())

        # CLI parser has no `vault` subcommand and `--help` mentions neither vault nor klib/Aktor engines
        parser = cli.build_parser()
        help_text = parser.format_help().lower()
        for forbidden in ("vault", "klib", "kernel-library", "hyperflare", "basalt", "tensorfold", "rosetta"):
            self.assertNotIn(forbidden, help_text, f"Forbidden token {forbidden!r} in CLI --help")

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["vault", "list"])
        self.assertNotEqual(ctx.exception.code, 0)

        # SKILL.md contains zero Aktor/vault/klib references and stays within byte budget
        skill_raw = (REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md").read_bytes()
        self.assertLessEqual(len(skill_raw), 12288)
        skill_text = skill_raw.decode("utf-8").lower()
        for forbidden in ("hyperflare", "basalt", "tensorfold", "rosetta", "vault", "klib", "kernel-library"):
            self.assertNotIn(forbidden, skill_text, f"Forbidden token {forbidden!r} in SKILL.md")


class TestLeanProofLinkageAndSymlinkFix(unittest.TestCase):
    def test_detect_proof_linkage_ignores_import_lines(self) -> None:
        # Scaffolded sync_safety / discrete_exact files import Tools.Check / Tools.Exact
        # but must stay `abstract_model_only` until PTX/Lachesis semantics are actually used.
        abstract_sync = (
            "import Model.Syntax\n"
            "import Model.Model\n"
            "import Front.Prog\n"
            "import Tools.Check\n\n"
            "open Lachesis Lachesis.Front\n\n"
            "theorem my_sync_safety (a b : Nat) (h : a < b) : a < b := h\n"
        )
        linkage, _ = lean_proof.detect_proof_linkage(abstract_sync)
        self.assertEqual(linkage, lean_proof.PROOF_LINKAGE_ABSTRACT)

        abstract_discrete = (
            "import Model.Syntax\n"
            "import Front.Prog\n"
            "import Tools.Exact\n\n"
            "theorem my_exact (x : Nat) : x = x := rfl\n"
        )
        linkage_d, _ = lean_proof.detect_proof_linkage(abstract_discrete)
        self.assertEqual(linkage_d, lean_proof.PROOF_LINKAGE_ABSTRACT)

        ptx_linked = (
            "import Lachesis\n"
            "import Tools.Check\n\n"
            "theorem real_ptx_link : decodeKernelText \"\" = none := by\n"
            "  rfl\n"
        )
        linkage_p, _ = lean_proof.detect_proof_linkage(ptx_linked)
        self.assertEqual(linkage_p, lean_proof.PROOF_LINKAGE_PTX)

    def test_detect_elan_home_follows_symlinked_lake_binary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            custom_elan = root / "custom_elan"
            (custom_elan / "toolchains").mkdir(parents=True)
            (custom_elan / "bin").mkdir(parents=True)
            real_lake = custom_elan / "bin" / "lake"
            real_lake.write_text("#!/bin/sh\n", encoding="utf-8")
            real_lake.chmod(0o755)

            user_bin = root / "user_bin"
            user_bin.mkdir()
            sym_lake = user_bin / "lake"
            sym_lake.symlink_to(real_lake)

            detected = lean_proof._detect_elan_home_from_bin(user_bin, None, bin_path=sym_lake)
            self.assertEqual(detected, str(custom_elan.resolve()))


class TestKlibPrecisionAndParallelTournament(unittest.TestCase):
    def test_op_and_quant_inference_prefers_specific_ops(self) -> None:
        self.assertEqual(
            klib_hook.infer_external_op({"short_name": "hy41_moe_tc_stage1_m64_k4_fused"}),
            "moe",
        )
        self.assertEqual(
            klib_hook.infer_external_op({"short_name": "exl3_trellis_prefill_tc_m128_k6"}),
            "quant",
        )
        self.assertEqual(
            klib_hook.infer_external_quant({"short_name": "exl3_trellis_prefill_tc_m128_k6"}),
            "exl3",
        )
        self.assertEqual(
            klib_hook.infer_external_op(
                {"short_name": "generic_kernel"},
                mega_fusion_candidates=[{"triggers": ["zero_pdl_repeated_layers"]}],
            ),
            "pdl",
        )
        self.assertEqual(
            klib_hook.infer_external_op(
                {"short_name": "generic_kernel"},
                tier0_fusion_pdl=True,
            ),
            "megakernel",
        )

    def test_multi_query_dedup_quant_fallback_and_tournament_tip(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            calls.append(list(cmd))
            if "--op" in cmd and cmd[cmd.index("--op") + 1] == "moe" and "--quant" in cmd:
                # Force retry without --quant
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"hits": []}), stderr="")
            if "--op" in cmd and cmd[cmd.index("--op") + 1] == "moe":
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps({"hits": [
                        {"id": "k_moe_1", "arch_status": "verified_gpu", "regs": 48, "lmem_spill_bytes": 0, "score": 90},
                        {"id": "k_shared", "arch_status": "cpu_verified", "regs": 56, "lmem_spill_bytes": 0, "score": 70},
                    ]}),
                    stderr="",
                )
            if "--op" in cmd and cmd[cmd.index("--op") + 1] == "speculative":
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps({"hits": [
                        {"id": "k_shared", "arch_status": "cpu_verified", "regs": 56, "lmem_spill_bytes": 0, "score": 70},
                        {"id": "k_spec_1", "arch_status": "cpu_verified", "regs": 64, "lmem_spill_bytes": 0, "score": 85},
                    ]}),
                    stderr="",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"hits": []}), stderr="")

        hits = klib_hook.query_external_library(
            arch="sm_120a",
            bottleneck={"short_name": "hy41_exl3_moe_stage1_fused", "priority": "PRIORITY: HIGH", "amdahl_skip_micro": False},
            tier=agent_workflow.TIER_1,
            top_kernels=[
                {"short_name": "hy41_exl3_moe_stage1_fused", "priority": "PRIORITY: HIGH", "amdahl_skip_micro": False},
                {"short_name": "tiny_micro", "priority": "PRIORITY: AMDAHL_SKIP_MICRO", "amdahl_skip_micro": True},
            ],
            drafter_audit={"detected": True, "flags": ["UNFUSED_DRAFTER"]},
            env={"CUDA_XRAY_KLIB_BIN": "/fake/klib"},
            run_fn=fake_run,
        )
        assert hits is not None
        ids = [h["id"] for h in hits]
        self.assertEqual(ids, ["k_moe_1", "k_shared", "k_spec_1"])
        # Verify --quant exl3 was tried and fell back to no --quant
        self.assertTrue(any("--quant" in c and "exl3" in c for c in calls))
        self.assertTrue(any("--op" in c and "moe" in c and "--quant" not in c for c in calls))
        self.assertTrue(any("--op" in c and "speculative" in c for c in calls))

        line_multi = klib_hook.format_external_library_hits_line(hits)
        assert line_multi is not None
        self.assertIn("cuda-xray race --tournament --variants", line_multi)
        self.assertIn("48r/0sp", line_multi)

        line_single = klib_hook.format_external_library_hits_line(hits[:1])
        assert line_single is not None
        self.assertNotIn("tournament", line_single)

    def test_tournament_parallel_pregate_preserves_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base.cu"
            base.write_text("__global__ void k() {}\n", encoding="utf-8")
            variants = []
            for i in range(4):
                vp = root / f"v{i}.cu"
                vp.write_text(f"// variant {i}\n__global__ void k() {{}}\n", encoding="utf-8")
                variants.append(vp)

            def fake_dc(path, **_kwargs):
                name = Path(path).stem
                if name == "v2":
                    return {"ok": False, "verdict": "FIX_BEFORE_GPU", "blockers": [{"code": "SPILL", "message": "64B spill"}]}
                return {"ok": True, "verdict": "GO_TO_GPU"}

            res = tournament.run_bench_tournament(
                baseline=base,
                variants=[str(p) for p in variants],
                arch="sm_120a",
                entry="k",
                dry_run=True,
                dev_check_fn=fake_dc,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["survived_pregate_count"], 3)
            self.assertEqual(res["rejected_pregate_count"], 1)
            surv_names = [row["variant"] for row in res["leaderboard"] if row["status"] == "SURVIVED_PREGATE"]
            self.assertEqual(surv_names, ["v0", "v1", "v3"])
            self.assertEqual(res["rejected"][0]["variant"], "v2")

    def test_writeback_inert_by_default_and_fires_when_opted_in(self) -> None:
        sample_tour = {
            "mode": "executed",
            "runtime_verified": True,
            "arch": "sm_120a",
            "leaderboard": [{"variant": "v1", "status": "PASSED", "speedup_vs_base_pct": 20.0, "parity_pass": True}],
        }
        sample_ablate = {
            "arch": "sm_120a",
            "pairwise_interactions": [{"pair": ["a", "b"], "beta_ij": 1.2, "binary_beta_ij": 4.8, "kind": "synergy"}],
        }

        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            cfg = home / ".config" / "cuda-xray" / "klib.json"
            cfg.parent.mkdir(parents=True)
            cfg.write_text(json.dumps({"bin": "/fake/klib", "root": "/srv/klib"}), encoding="utf-8")

            # Unconfigured or writeback omitted -> zero calls
            with patch.dict(os.environ, {"HOME": str(home), "PATH": ""}, clear=True):
                self.assertIsNone(
                    klib_hook.writeback_external_tournament(
                        sample_tour,
                        run_fn=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run")),
                    )
                )
                self.assertIsNone(
                    klib_hook.writeback_external_ablate(
                        sample_ablate,
                        run_fn=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run")),
                    )
                )

            # Opt-in writeback=true -> invokes ingest-tournament & ingest-ablate with --donor-map
            cfg.write_text(json.dumps({"bin": "/fake/klib", "root": "/srv/klib", "writeback": True}), encoding="utf-8")
            seen_cmds: list[list[str]] = []

            def fake_wb(cmd, **_kwargs):
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"ok": True, "receipts_recorded": 1}), stderr="")

            with patch.dict(os.environ, {"HOME": str(home), "PATH": ""}, clear=True):
                wb_t = klib_hook.writeback_external_tournament(sample_tour, donor_map_path="/tmp/dm.json", run_fn=fake_wb)
                wb_a = klib_hook.writeback_external_ablate(sample_ablate, donor_map_path="/tmp/fm.json", run_fn=fake_wb)
                wb_g = klib_hook.writeback_external_graduate(
                    {"verdict": "GRADUATED", "arch": "sm_120a", "pick_result": {"speedup_pct": 12.5}},
                    donor_id="my_donor",
                    run_fn=fake_wb,
                )

            self.assertEqual(wb_t, {"ok": True, "receipts_recorded": 1})
            self.assertEqual(wb_a, {"ok": True, "receipts_recorded": 1})
            self.assertEqual(wb_g, {"ok": True, "receipts_recorded": 1})
            self.assertEqual(seen_cmds[0][1], "ingest-tournament")
            self.assertIn("--donor-map", seen_cmds[0])
            self.assertEqual(seen_cmds[1][1], "ingest-ablate")
            self.assertIn("--donor-map", seen_cmds[1])
            self.assertEqual(seen_cmds[2][1], "record-receipt")
            self.assertIn("my_donor", seen_cmds[2])

            # Fail-open on nonzero exit
            def fake_fail(cmd, **_kwargs):
                return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom")

            with patch.dict(os.environ, {"HOME": str(home), "PATH": ""}, clear=True):
                self.assertIsNone(klib_hook.writeback_external_tournament(sample_tour, run_fn=fake_fail))

    def test_tournament_marks_fast_parity_fail_as_salvage_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base.bin"
            cand = root / "v_fast_ulp.bin"
            base.write_text("", encoding="utf-8")
            cand.write_text("", encoding="utf-8")

            def fake_run(cmd, **_kwargs):
                cmd_s = " ".join(str(x) for x in cmd)
                if "v_fast_ulp.bin" in cmd_s:
                    payload = {
                        "median_us": 86.12,
                        "parity_ok": False,
                        "nonfinite_count": 0,
                        "bitwise_match": False,
                        "max_abs": 2.0,
                        "rel_l2": 0.00304,
                        "cos": 0.999995,
                        "kl_delta": 0.0,
                    }
                else:
                    payload = {
                        "median_us": 100.0,
                        "parity_ok": True,
                        "nonfinite_count": 0,
                        "bitwise_match": True,
                        "max_abs": 0.0,
                        "rel_l2": 0.0,
                        "cos": 1.0,
                        "kl_delta": 0.0,
                    }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

            with patch.dict(os.environ, {"HOME": str(root)}):
                res = tournament.run_bench_tournament(
                    baseline=base,
                    variants=[str(cand)],
                    runner="{binary} --shape {shape} --warmup {warmup} --iters {iters}",
                    shapes=["M=128"],
                    arch="sm_120a",
                    parity_mode="kl_tol",
                    max_kl=0.001,
                    skip_dev_check=True,
                    run_fn=fake_run,
                )
            self.assertEqual(res["winner"], "baseline")
            self.assertFalse(res["ok"])
            self.assertEqual(len(res["salvage_candidates"]), 1)
            sc = res["salvage_candidates"][0]
            self.assertEqual(sc["variant"], "v_fast_ulp")
            self.assertEqual(sc["status"], "SALVAGE_CANDIDATE")
            self.assertTrue(sc["salvage"]["is_salvage_candidate"])
            self.assertIn("SALVAGE_CANDIDATE", res["summary_text"])

    def test_race_cli_accepts_donor_map_and_donor_id(self) -> None:
        args = cli.build_parser().parse_args(
            ["race", "--tournament", "--donor-map", "dm.json", "--donor-id", "k1"]
        )
        self.assertEqual(args.donor_map, "dm.json")
        self.assertEqual(args.donor_id, "k1")


class TestTwoWayLibraryBridgeAndTips(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            rc = cli.main(argv)
        return rc, buf_out.getvalue(), buf_err.getvalue()

    def test_silent_unconfigured_and_explicit_library_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_home = root / "home"
            empty_home.mkdir()
            clean_env = {"HOME": str(empty_home), "PATH": os.environ.get("PATH", "")}

            # Simple PTX for check
            ptx = root / "k.ptx"
            ptx.write_text(
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry k_ok() { ret; }\n",
                encoding="utf-8",
            )
            trace = _write_trace(
                root / "t.json",
                [{"kernel": "moe_stage1", "short_name": "moe_stage1", "calls": 10, "graph_calls": 10, "total_us": 5000.0, "exclusive_us": 5000.0}],
            )
            with patch.dict(os.environ, clean_env, clear=True):
                rc_st, out_st, _ = self._run_cli(["library", "status", "--json"])
                self.assertEqual(rc_st, 0)
                st_obj = json.loads(out_st)
                self.assertFalse(st_obj["configured"])

                rc_m, out_m, err_m = self._run_cli(["library", "match", "--arch", "sm_120a", "--json"])
                self.assertEqual(rc_m, 2)
                m_obj = json.loads(err_m)
                self.assertFalse(m_obj["ok"])
                self.assertIn("CUDA_XRAY_KLIB_BIN", m_obj["error"])
                self.assertEqual(out_m, "")

                rc_m_txt, _, err_m_txt = self._run_cli(["library", "match", "--arch", "sm_120a"])
                self.assertEqual(rc_m_txt, 2)
                self.assertIn("CUDA_XRAY_KLIB_BIN", err_m_txt)
                self.assertIn("klib.json", err_m_txt)

                # Silent across inspect / check / race / ablate
                r_insp = agent_workflow.run_next(trace)
                self.assertNotIn("External Library", r_insp["action_card"])
                r_chk = agent_workflow.run_check(ptx, arch="sm_120a", env=clean_env)
                self.assertNotIn("External Library", r_chk["summary_text"])
                from cuda_xray import ablate as ab_mod
                r_ab = ab_mod.plan_ablation(["a", "b"], design="factorial")
                self.assertNotIn("External Library", r_ab["summary_text"])

                # Race dry-run silent too
                from cuda_xray import bench_kernel as bk_mod
                r_rc = bk_mod.run_bench_kernel(baseline=ptx, candidate=ptx, arch="sm_120a", no_gpu=True)
                self.assertNotIn("External Library", r_rc["summary_text"])

    def test_all_six_library_subcommands_forward_exact_argv_and_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_file = root / "argv_log.jsonl"
            fake_plugin = _write_fake_klib(
                root / "fake_plugin.py",
                (
                    "import json, os, sys\n"
                    f"with open({str(log_file)!r}, 'a', encoding='utf-8') as fh:\n"
                    "    fh.write(json.dumps({'argv': sys.argv[1:], 'cuda_vis': os.environ.get('CUDA_VISIBLE_DEVICES')}) + '\\n')\n"
                    "print(json.dumps({'ok': True, 'cmd': sys.argv[1], 'args': sys.argv[2:]}))\n"
                ),
            )
            env_cfg = {
                "HOME": str(root / "h"),
                "PATH": os.environ.get("PATH", ""),
                "CUDA_XRAY_KLIB_BIN": str(fake_plugin),
                "CUDA_XRAY_KLIB_ROOT": "/srv/mock-root",
            }
            with patch.dict(os.environ, env_cfg, clear=True):
                rc0, out0, _ = self._run_cli(["library", "status", "--json"])
                self.assertEqual(rc0, 0)
                st = json.loads(out0)
                self.assertTrue(st["configured"])
                self.assertEqual(st["bin"], str(fake_plugin))
                self.assertEqual(st["root"], "/srv/mock-root")
                self.assertFalse(st["writeback"])

                cases = [
                    (
                        [
                            "library", "match", "--backend", "cuda", "--arch", "sm_121a",
                            "--op", "moe", "--quant", "exl3", "--m", "1",
                            "--phase", "decode", "--query", "fused", "--public-safe",
                            "--top", "2", "--json",
                        ],
                        [
                            "match", "--backend", "cuda", "--arch", "sm_121a",
                            "--op", "moe", "--quant", "exl3", "--m", "1",
                            "--phase", "decode", "--query", "fused", "--public-safe",
                            "--top", "2", "--json", "--root", "/srv/mock-root",
                        ],
                    ),
                    (
                        ["library", "show", "donor_01", "--json"],
                        ["show", "donor_01", "--json", "--root", "/srv/mock-root"],
                    ),
                    (
                        ["library", "export", "donor_01", "--out", "/tmp/out_d", "--with-bench", "--public-safe", "--json"],
                        ["export", "donor_01", "--out", "/tmp/out_d", "--with-bench", "--public-safe", "--json", "--root", "/srv/mock-root"],
                    ),
                    (
                        [
                            "library", "promote", "win_01", "--source", "win.cu",
                            "--arch", "sm_120a", "--op-family", "moe",
                            "--bench-file", "bench.cu", "--abi", "void k()", "--regs", "48", "--json",
                        ],
                        [
                            "promote-winner", "win_01", "--source", "win.cu",
                            "--arch", "sm_120a", "--op-family", "moe",
                            "--bench-file", "bench.cu", "--abi", "void k()", "--regs", "48",
                            "--json", "--root", "/srv/mock-root",
                        ],
                    ),
                    (
                        [
                            "library", "record-trap", "trap_01", "--arch", "sm_121a",
                            "--op", "moe", "--symptom", "spill on 13.1",
                            "--why", "hidden lmem", "--related", "donor_01", "--json",
                        ],
                        [
                            "record-trap", "trap_01", "--arch", "sm_121a",
                            "--op", "moe", "--symptom", "spill on 13.1",
                            "--why", "hidden lmem", "--related", "donor_01",
                            "--json", "--root", "/srv/mock-root",
                        ],
                    ),
                ]
                for argv, expected_forwarded in cases:
                    rc, out, err = self._run_cli(argv)
                    self.assertEqual(rc, 0, f"{argv} failed: {err}")
                    parsed = json.loads(out)
                    self.assertTrue(parsed["ok"])
                    self.assertEqual(parsed["cmd"], expected_forwarded[0])

            recorded = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(recorded), 5)
            for rec, (_argv, expected_forwarded) in zip(recorded, cases):
                self.assertEqual(rec["argv"], expected_forwarded)
                self.assertEqual(rec["cuda_vis"], "")

    def test_three_guidance_tips_only_when_configured(self) -> None:
        from cuda_xray import bench_kernel as bk_mod

        hits = [{"id": "d_top", "matched_op": "moe", "arch_status": "verified_gpu"}]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_home = root / "empty"
            empty_home.mkdir()
            unconfigured = {"HOME": str(empty_home), "PATH": os.environ.get("PATH", "")}
            configured = {
                "HOME": str(empty_home),
                "PATH": os.environ.get("PATH", ""),
                "CUDA_XRAY_KLIB_BIN": "/fake/plugin",
            }

            # Tip 1: Pull hint in format_external_library_hits_line
            with patch.dict(os.environ, unconfigured, clear=True):
                line_off = klib_hook.format_external_library_hits_line(hits)
            with patch.dict(os.environ, configured, clear=True):
                line_on = klib_hook.format_external_library_hits_line(hits)
            assert line_off is not None and line_on is not None
            self.assertNotIn("cuda-xray library show", line_off)
            self.assertIn("cuda-xray library show d_top", line_on)
            self.assertIn("cuda-xray library export d_top", line_on)

            # Tip 2: Promote hint on GRADUATED without --donor-id
            ptx = root / "alu.ptx"
            ptx.write_text(
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry my_win() { ret; }\n",
                encoding="utf-8",
            )
            pick_p = root / "pick.json"
            pick_p.write_text(json.dumps({"ok": True, "status": "PICKED", "winner_selected": True, "winner_label": "c", "speedup_pct": 15.0, "rounds": 3, "drift": {"ok": True}}), encoding="utf-8")
            diff_p = root / "diff.json"
            diff_p.write_text(json.dumps({"ok": True, "parity_passed": True, "kl_delta": 0.0, "bug_category": "NONE"}), encoding="utf-8")
            g_off = agent_workflow.run_graduate(ptx_path=ptx, arch="sm_120a", entry="my_win", pick_json=pick_p, diff_receipt=diff_p, env=unconfigured)
            g_on = agent_workflow.run_graduate(ptx_path=ptx, arch="sm_120a", entry="my_win", pick_json=pick_p, diff_receipt=diff_p, env=configured)
            g_donor = agent_workflow.run_graduate(ptx_path=ptx, arch="sm_120a", entry="my_win", pick_json=pick_p, diff_receipt=diff_p, donor_id="d1", env=configured)
            self.assertEqual(g_off["verdict"], "GRADUATED")
            self.assertEqual(g_on["verdict"], "GRADUATED")
            self.assertNotIn("cuda-xray library promote", g_off["summary_text"])
            self.assertIn("cuda-xray library promote my_win", g_on["summary_text"])
            self.assertNotIn("cuda-xray library promote", g_donor["summary_text"])

            # Tip 3a: Trap hint on FIX_BEFORE_GPU in check (predicated bar.sync blocker)
            bad_ptx = root / "bad.ptx"
            bad_ptx.write_text(
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry bad_k() {\n"
                "  .reg .pred %p<2>;\n"
                "  setp.eq.u32 %p1, 1, 1;\n"
                "  @%p1 bar.sync 0;\n"
                "  ret;\n"
                "}\n",
                encoding="utf-8",
            )
            c_off = agent_workflow.run_check(bad_ptx, arch="sm_120a", entry="bad_k", env=unconfigured)
            c_on = agent_workflow.run_check(bad_ptx, arch="sm_120a", entry="bad_k", env=configured)
            self.assertEqual(c_off["verdict"], "FIX_BEFORE_GPU")
            self.assertNotIn("cuda-xray library record-trap", c_off["summary_text"])
            self.assertIn("cuda-xray library record-trap", c_on["summary_text"])

            # Tip 3b: Trap hint on SALVAGE_CANDIDATE in race
            b_bin = root / "b.bin"
            c_bin = root / "c.bin"
            b_bin.write_text("", encoding="utf-8")
            c_bin.write_text("", encoding="utf-8")

            def _fake_race_run(cmd, **_kwargs):
                is_cand = "c.bin" in " ".join(str(x) for x in cmd)
                out = (
                    {"median_us": 50.0, "parity_ok": False, "nonfinite_count": 0, "kl_delta": 0.0, "max_abs": 1.0, "rel_l2": 0.1, "cos": 0.9}
                    if is_cand
                    else {"median_us": 100.0, "parity_ok": True, "max_abs": 0.0, "rel_l2": 0.0, "cos": 1.0}
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out), stderr="")

            with patch.dict(os.environ, unconfigured, clear=True):
                r_off = bk_mod.run_bench_kernel(
                    baseline=b_bin, candidate=c_bin, runner="{binary}",
                    arch="sm_120a", skip_dev_check=True, run_fn=_fake_race_run,
                )
            with patch.dict(os.environ, configured, clear=True):
                r_on = bk_mod.run_bench_kernel(
                    baseline=b_bin, candidate=c_bin, runner="{binary}",
                    arch="sm_120a", skip_dev_check=True, run_fn=_fake_race_run,
                )
            self.assertEqual(r_off["verdict"], "SALVAGE_CANDIDATE")
            self.assertNotIn("cuda-xray library record-trap", r_off["summary_text"])
            self.assertIn("cuda-xray library record-trap", r_on["summary_text"])

    def test_public_hygiene_across_new_and_edited_files(self) -> None:
        host_re = re.compile(r"(think" + r"station|sp" + r"ark1|sp" + r"ark2|site-" + r"[ab])", re.IGNORECASE)
        home_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+/")
        private_re = re.compile(r"aktor-" + r"kernel-library", re.IGNORECASE)
        job_re = re.compile(r"\bjob-[0-9a-f]{6,}\b", re.IGNORECASE)
        files = (
            REPO_ROOT / "src" / "cuda_xray" / "klib_hook.py",
            REPO_ROOT / "src" / "cuda_xray" / "cli.py",
            REPO_ROOT / "src" / "cuda_xray" / "agent_workflow.py",
            REPO_ROOT / "src" / "cuda_xray" / "bench_kernel.py",
            REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md",
            REPO_ROOT / "skills" / "cuda-xray" / "references" / "VERDICTS_AND_GATES.md",
            REPO_ROOT / "tests" / "test_klib_hook_and_cleanup.py",
        )
        for p in files:
            txt = p.read_text(encoding="utf-8")
            self.assertIsNone(host_re.search(txt), f"Hostname leak in {p}")
            self.assertIsNone(home_re.search(txt), f"/home path leak in {p}")
            self.assertIsNone(private_re.search(txt), f"Private repo name leak in {p}")
            self.assertIsNone(job_re.search(txt), f"Job ID leak in {p}")

    def test_tournament_decouples_benchmark_run_fn_from_writeback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_home = root / "home"
            cfg_path = cfg_home / ".config" / "cuda-xray" / "klib.json"
            cfg_path.parent.mkdir(parents=True)
            cfg_path.write_text(
                json.dumps({"bin": "/fake/klib", "root": "/srv/fake", "writeback": True}),
                encoding="utf-8",
            )
            base = root / "base.bin"
            cand = root / "v1.bin"
            base.write_text("", encoding="utf-8")
            cand.write_text("", encoding="utf-8")

            bench_cmds: list[list[str]] = []
            wb_cmds: list[list[str]] = []

            def mock_bench(cmd, **_kwargs):
                cmd_list = [str(x) for x in cmd]
                bench_cmds.append(cmd_list)
                self.assertNotIn("ingest-tournament", cmd_list, "mock_bench must never be invoked as klib")
                is_cand = "v1.bin" in " ".join(cmd_list)
                payload = {
                    "median_us": 70.0 if is_cand else 100.0,
                    "parity_ok": True,
                    "nonfinite_count": 0,
                    "bitwise_match": True,
                    "max_abs": 0.0,
                    "rel_l2": 0.0,
                    "cos": 1.0,
                    "kl_delta": 0.0,
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

            def mock_wb(cmd, **_kwargs):
                cmd_list = [str(x) for x in cmd]
                wb_cmds.append(cmd_list)
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"ok": True, "receipts_recorded": 1}), stderr="")

            cfg_env = {"HOME": str(cfg_home), "PATH": os.environ.get("PATH", "")}
            res_wb = tournament.run_bench_tournament(
                baseline=base,
                variants=[str(cand)],
                runner="{binary}",
                shapes=["M=1"],
                arch="sm_120a",
                skip_dev_check=True,
                run_fn=mock_bench,
                writeback_run_fn=mock_wb,
                env=cfg_env,
            )
            self.assertTrue(res_wb["ok"])
            self.assertGreaterEqual(len(bench_cmds), 2)
            self.assertTrue(all("ingest-tournament" not in c for c in bench_cmds))
            self.assertEqual(len(wb_cmds), 1)
            self.assertEqual(wb_cmds[0][1], "ingest-tournament")

            # Also verify default writeback_run_fn=None never falls back to benchmark run_fn
            bench_cmds.clear()
            with patch.object(subprocess, "run", side_effect=OSError("no real klib")):
                res_default = tournament.run_bench_tournament(
                    baseline=base,
                    variants=[str(cand)],
                    runner="{binary}",
                    shapes=["M=1"],
                    arch="sm_120a",
                    skip_dev_check=True,
                    run_fn=mock_bench,
                    env=cfg_env,
                )
            self.assertTrue(res_default["ok"])
            self.assertTrue(all("ingest-tournament" not in c for c in bench_cmds))
            self.assertNotIn("external_library_writeback", res_default)

    def test_graduate_donor_id_forwarding_and_writeback(self) -> None:
        from cuda_xray import bench_kernel as bk_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_home = root / "home"
            cfg_file = cfg_home / ".config" / "cuda-xray" / "klib.json"
            cfg_file.parent.mkdir(parents=True)
            wb_log = root / "wb_log.jsonl"
            fake_klib = _write_fake_klib(
                root / "fake_klib_grad.py",
                (
                    "import json, sys\n"
                    f"open({str(wb_log)!r}, 'a', encoding='utf-8').write(json.dumps(sys.argv[1:]) + '\\n')\n"
                    "print(json.dumps({'ok': True, 'receipts_recorded': 1}))\n"
                ),
            )
            cfg_file.write_text(
                json.dumps({"bin": str(fake_klib), "root": "/srv/fake", "writeback": True}),
                encoding="utf-8",
            )
            ptx = root / "win.ptx"
            ptx.write_text(
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry win_k() { ret; }\n",
                encoding="utf-8",
            )
            pick_p = root / "pick.json"
            pick_p.write_text(
                json.dumps({"ok": True, "status": "PICKED", "winner_selected": True, "winner_label": "c", "speedup_pct": 12.0, "rounds": 3, "drift": {"ok": True}}),
                encoding="utf-8",
            )
            diff_p = root / "diff.json"
            diff_p.write_text(
                json.dumps({"ok": True, "parity_passed": True, "kl_delta": 0.0, "bug_category": "NONE"}),
                encoding="utf-8",
            )
            out_p = root / "grad_out.json"
            env_cfg = {"HOME": str(cfg_home), "PATH": os.environ.get("PATH", "")}
            with patch.dict(os.environ, env_cfg, clear=True):
                rc, out, err = self._run_cli([
                    "graduate",
                    "--ptx", str(ptx),
                    "--arch", "sm_120a",
                    "--entry", "win_k",
                    "--pick-json", str(pick_p),
                    "--diff-receipt", str(diff_p),
                    "--donor-id", "donor_win_1",
                    "--out", str(out_p),
                    "--json",
                ])
            self.assertEqual(rc, 0, err)
            parsed = json.loads(out)
            self.assertEqual(parsed["verdict"], "GRADUATED")
            self.assertNotIn("cuda-xray library promote", parsed["summary_text"])
            self.assertEqual(parsed["external_library_writeback"], {"ok": True, "receipts_recorded": 1})
            self.assertEqual(json.loads(out_p.read_text(encoding="utf-8"))["external_library_writeback"], {"ok": True, "receipts_recorded": 1})
            logged = [json.loads(line) for line in wb_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(logged), 1)
            self.assertEqual(logged[0][:3], ["record-receipt", "donor_win_1", "--arch"])

            # Verify run_bench_kernel_graduate forwards donor_id into run_graduate
            base_cu = root / "b.cu"
            cand_cu = root / "c.cu"
            base_cu.write_text("__global__ void win_k() {}\n", encoding="utf-8")
            cand_cu.write_text("__global__ void win_k() {}\n", encoding="utf-8")
            seen_donor: list[str | None] = []

            def fake_run_grad(**kwargs):
                seen_donor.append(kwargs.get("donor_id"))
                return {
                    "ok": True,
                    "verdict": "GRADUATED",
                    "summary_text": "GRADUATED",
                }

            fake_pick = {
                "ok": True,
                "status": "PICKED",
                "winner_selected": True,
                "winner_label": "candidate",
                "winner_stats": {"speedup_pct": 10.0},
                "raw_samples": [],
            }
            with patch.object(agent_workflow, "run_graduate", side_effect=fake_run_grad), \
                 patch.dict(os.environ, env_cfg, clear=True):
                bk_mod.run_bench_kernel_graduate(
                    baseline=base_cu,
                    candidate=cand_cu,
                    entry="win_k",
                    arch="sm_120a",
                    donor_id="donor_fwd_9",
                    analyze_fn=lambda *_a, **_k: {"ok": True, "kernels": [{"kernel": "win_k"}]},
                    compile_fn=lambda p, **_k: (Path(p), None, False),
                    diff_fn=lambda *_a, **_k: {"ok": True, "parity_passed": True},
                    pick_fn=lambda *_a, **_k: fake_pick,
                )
            self.assertEqual(seen_donor, ["donor_fwd_9"])

    def test_library_export_json_wraps_plaintext_plugin_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_plugin = _write_fake_klib(
                root / "fake_export.py",
                "print('exported d1 -> /tmp/out_d/kernel.cuh')\n",
            )
            env_cfg = {
                "HOME": str(root / "h"),
                "PATH": os.environ.get("PATH", ""),
                "CUDA_XRAY_KLIB_BIN": str(fake_plugin),
            }
            with patch.dict(os.environ, env_cfg, clear=True):
                rc, out, err = self._run_cli(["library", "export", "d1", "--out", "/tmp/out_d", "--json"])
            self.assertEqual(rc, 0, err)
            parsed = json.loads(out)
            self.assertEqual(parsed, {"ok": True, "output": "exported d1 -> /tmp/out_d/kernel.cuh"})


if __name__ == "__main__":
    unittest.main()
