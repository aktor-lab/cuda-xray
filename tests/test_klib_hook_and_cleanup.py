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

from cuda_xray import agent_workflow, cli, klib_hook, lean_proof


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
        self.assertLessEqual(len(skill_raw), 11776)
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


if __name__ == "__main__":
    unittest.main()
