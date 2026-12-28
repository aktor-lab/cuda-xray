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


if __name__ == "__main__":
    unittest.main()
