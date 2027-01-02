"""Comprehensive CPU-only tests for cuda-xray v0.6.0:

  1. 4-Verb Agent Surface (`inspect`, `check`, `race`, `ablate`), Stateful Coach,
     Soft ROI Priority Rotation (NO hard 85% BW stop veto), and Phase Grouping.
  2. Unified One-Command `bench-kernel --graduate` / `race --graduate` and
     `--grad-mode` RUNNER_CONTRACT scaffolds.
  3. Warm-Server `ablate run` lifecycle (`--server-cmd`, `--server-ready-url`,
     `--server-ready-regex`, guaranteed `finally:` teardown) + Paired
     `{ms_per_round, tau, tok_s, wall_agg}` multi-metric analysis &
     `NON_DETERMINISTIC_TAU_WARNING`.
  4. All 3 Trust Bug Fixes + Surrogate calibration:
     - Multi-phase `next --decode-only` interleaved prefill burst exclusion
     - Fast `<0.5s` entry-scoped cached `dev-check` (cubin_meta cache, skip SASS,
       single-pass sliced PTX, dev-check JSON baseline + raw PTX warning)
     - Per-variant across-round `pick` power drift + cross-variant perf/watt telemetry
     - Calibrated `surrogate` SSA liveness & `ptxas_registers` override
  5. Multi-Build-System `build-fast` (`cmake`/`ninja`, `zig`, `make`, `meson`) &
     Portable ARM64/x86_64 `verify-sync --install-hint` + installer script.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU calls, Python 3.9+ compatible.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import cuda_xray

_KLIB_WB_PATCHER = None


def setUpModule() -> None:
    global _KLIB_WB_PATCHER
    _KLIB_WB_PATCHER = patch.dict(os.environ, {"CUDA_XRAY_KLIB_WRITEBACK": "0"})
    _KLIB_WB_PATCHER.start()


def tearDownModule() -> None:
    if _KLIB_WB_PATCHER is not None:
        _KLIB_WB_PATCHER.stop()
from cuda_xray import (
    ablate,
    agent_workflow,
    analyzer,
    bench_kernel,
    build_fast,
    cli,
    pick,
    ptx_cache,
    surrogate,
    tournament,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _build_multiphase_nsys_sqlite(db_path: Path) -> None:
    """Create a realistic multi-phase warmup + interleaved timed prefill + steady-state decode trace."""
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
            1: "_Z18prefill_gemm_big_kPKfPfii",
            2: "prefill_gemm_big_k",
            3: "_Z16decode_gemv_kernPKfPfii",
            4: "decode_gemv_kern",
            5: "_Z16decode_attn_kernPKfPfii",
            6: "decode_attn_kern",
            7: "_Z13draft_step_fnPKfPfii",
            8: "draft_step_fn",
            9: "_Z15rollback_kv_posPii",
            10: "rollback_kv_pos",
            11: "_Z14argmax_sample_fPKfPi",
            12: "argmax_sample_f",
        }
        cur.executemany("INSERT INTO StringIds (id, value) VALUES (?, ?)", list(strings.items()))

        rows: list[tuple] = []
        t = 1_000_000_000  # 1000 ms

        # Phase 0: Warmup eager prefill burst (30 kernels, 60 ms)
        for _ in range(30):
            rows.append((t, t + 2_000_000, 0, 1, 7, 1, 2, 2, 128, 1, 1, 256, 1, 1, 0, 0, 0, 0, 64, 0, 0))
            t += 2_010_000

        # Phase 1: Warmup CUDA Graph decode burst (12 kernels, 0.36 ms)
        for _ in range(6):
            rows.append((t, t + 40_000, 0, 1, 7, 3, 4, 4, 128, 1, 1, 256, 1, 1, 0, 0, 10, 100, 48, 0, 0))
            t += 42_000
            rows.append((t, t + 20_000, 0, 1, 7, 5, 6, 6, 64, 1, 1, 128, 1, 1, 0, 0, 10, 101, 40, 0, 0))
            t += 22_000

        # Phase 2: INTERLEAVED TIMED 8K PREFILL BURST after first CUDA Graph! (40 eager kernels, 120 ms)
        for _ in range(40):
            rows.append((t, t + 3_000_000, 0, 1, 7, 1, 2, 2, 256, 1, 1, 256, 1, 1, 0, 0, 0, 0, 64, 0, 0))
            t += 3_010_000

        # Phase 3: Steady-state CUDA Graph decode bursts + tiny 1-kernel eager glue (`argmax_sample_f`)
        for _step in range(15):
            for _ in range(4):
                rows.append((t, t + 50_000, 0, 1, 7, 3, 4, 4, 128, 1, 1, 256, 1, 1, 0, 0, 11, 200, 48, 0, 0))
                t += 52_000
                rows.append((t, t + 25_000, 0, 1, 7, 5, 6, 6, 64, 1, 1, 128, 1, 1, 0, 0, 11, 201, 40, 0, 0))
                t += 27_000
            rows.append((t, t + 15_000, 0, 1, 7, 7, 8, 8, 32, 1, 1, 128, 1, 1, 0, 0, 11, 202, 32, 0, 0))
            t += 16_000
            rows.append((t, t + 8_000, 0, 1, 7, 9, 10, 10, 8, 1, 1, 128, 1, 1, 0, 0, 11, 203, 24, 0, 0))
            t += 9_000
            # Tiny 1-kernel eager glue between graph steps (must NOT be misclassified as prefill)
            rows.append((t, t + 5_000, 0, 1, 7, 11, 12, 12, 1, 1, 1, 128, 1, 1, 0, 0, 0, 0, 20, 0, 0))
            t += 6_000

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


class TestV060FourVerbSurfaceCoachAndRoiRotation(unittest.TestCase):
    def test_inspect_verb_decode_only_excludes_interleaved_prefill_and_groups_phases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "multiphase.sqlite"
            state_f = root / "session_state.json"
            _build_multiphase_nsys_sqlite(db)

            rc, out, err = _run_cli([
                "inspect", str(db),
                "--decode-only",
                "--chip", "rtx_pro_6000_blackwell_workstation",
                "--state-file", str(state_f),
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            self.assertTrue(res["ok"])

            win = res["window"]
            self.assertEqual(win["method"], "decode_only:cuda_graph_steady_state")
            self.assertEqual(win["excluded_prefill_bursts"], 2)
            self.assertEqual(win["kept_decode_bursts"], 2)
            self.assertEqual(win["excluded_prefill_kernels"], 70)

            # Interleaved prefill kernel MUST NOT be #1!
            self.assertEqual(res["bottleneck"]["short_name"], "decode_gemv_kern")
            self.assertNotIn("prefill_gemm_big_k", [k["short_name"] for k in res["top_kernels"]])

            # Stateful coach + RECOMMENDED_NEXT_COMMAND (multi-bottleneck trace -> batched screening)
            self.assertIn("RECOMMENDED_NEXT_COMMAND:", res["action_card"])
            self.assertTrue(res["coach"]["batched_screening"])
            self.assertIn("cuda-xray ablate plan ", res["recommended_next_command"])
            self.assertTrue(state_f.is_file())
            st = json.loads(state_f.read_text(encoding="utf-8"))
            self.assertEqual(st["last_inspect"]["top1_kernel"], "decode_gemv_kern")

            # Spec-decode / engine phase breakdown
            phases = {p["phase"]: p for p in res["phase_breakdown"]["phases"]}
            self.assertIn("MoE-Linear", phases)
            self.assertIn("Attention", phases)
            self.assertIn("Draft", phases)
            self.assertIn("Rollback", phases)
            self.assertIn("Phases:", res["action_card"])

            # Verify plain-text inspect output includes RECOMMENDED_NEXT_COMMAND
            rc_txt, out_txt, _ = _run_cli(["inspect", str(db), "--decode-only"])
            self.assertEqual(rc_txt, 0)
            self.assertIn("RECOMMENDED_NEXT_COMMAND:", out_txt)

    def test_soft_roi_rotation_demotes_roof_pressure_and_low_share_without_hard_veto(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trace_json = root / "trace.json"
            state_f = root / "state.json"
            # #1 kernel is 45% share at 92% BW (ROOF_PRESSURE_ROTATE -> roi=45*0.35=15.75)
            # #2 kernel is 53.6% share at 40% BW (HIGH -> roi=53.6*1.0=53.6) -> single high-ROI target promoted to ROI #1!
            # #3 kernel is 1.4% share (LOW_SHARE_ROTATE -> Amdahl 2x <= +0.7% GPU kernel time)
            payload = {
                "chip": "rtx_pro_6000_blackwell_workstation",
                "wall_span_us": 10000.0,
                "gpu_busy_us": 10000.0,
                "kernels": [
                    {
                        "kernel": "saturated_gemv",
                        "short_name": "saturated_gemv",
                        "calls": 100,
                        "total_us": 5500.0,
                        "exclusive_us": 5500.0,
                        "sol_bw_pct": 92.0,
                    },
                    {
                        "kernel": "headroom_attention",
                        "short_name": "headroom_attention",
                        "calls": 100,
                        "total_us": 4360.0,
                        "exclusive_us": 4360.0,
                        "sol_bw_pct": 40.0,
                    },
                    {
                        "kernel": "tiny_router_topk",
                        "short_name": "tiny_router_topk",
                        "calls": 100,
                        "total_us": 140.0,
                        "exclusive_us": 140.0,
                        "sol_bw_pct": 10.0,
                    },
                ],
            }
            trace_json.write_text(json.dumps(payload), encoding="utf-8")

            res = agent_workflow.run_next(trace_json, state_file=state_f)
            self.assertTrue(res["ok"])
            self.assertEqual(res["exit_code"], 0)  # NO hard 85% BW stop veto!

            by_name = {k["short_name"]: k for k in res["top_kernels"]}
            self.assertEqual(by_name["saturated_gemv"]["priority"], "PRIORITY: ROOF_PRESSURE_ROTATE")
            self.assertIn("algorithmic/fusion/L2-retention/weight-repack", by_name["saturated_gemv"]["rotation_advice"])
            self.assertEqual(by_name["headroom_attention"]["priority"], "PRIORITY: HIGH")
            self.assertEqual(by_name["tiny_router_topk"]["priority"], "PRIORITY: LOW_SHARE_ROTATE")
            self.assertIn("<= +0.7% GPU kernel time", by_name["tiny_router_topk"]["roi_note"])

            # Soft ROI rotation promotes `headroom_attention` above `saturated_gemv`
            self.assertEqual(res["roi_ranked_kernels"][0]["short_name"], "headroom_attention")
            self.assertTrue(res["coach"]["rotated_from_raw_top1"])
            self.assertEqual(res["coach"]["target_kernel"], "headroom_attention")
            self.assertIn("--entry headroom_attention", res["recommended_next_command"])

            # Once state_file records `headroom_attention` passed `check`, coach advances to `race`!
            st = json.loads(state_f.read_text(encoding="utf-8"))
            st["checked_kernels"]["headroom_attention"] = "GO_TO_GPU"
            state_f.write_text(json.dumps(st), encoding="utf-8")
            res2 = agent_workflow.run_next(trace_json, state_file=state_f)
            self.assertEqual(res2["coach"]["recommended_verb"], "race")
            self.assertIn("cuda-xray race ", res2["recommended_next_command"])

    def test_inspect_routes_merged_attribution_and_check_includes_arch_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_db = root / "base.sqlite"
            merged_db = root / "merged.sqlite"
            _build_multiphase_nsys_sqlite(base_db)
            _build_multiphase_nsys_sqlite(merged_db)

            # 1. `cuda-xray inspect --baseline ... --merged ...` delegates to attribute-nsys
            rc, out, err = _run_cli([
                "inspect",
                "--baseline", str(base_db),
                "--merged", str(merged_db),
                "--edited-kernels", "decode_gemv_kern",
                "--decode-only",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            attr = json.loads(out)
            self.assertTrue(attr["ok"])
            self.assertIn("edited_attribution", attr)

            # 2. `cuda-xray check` runs dev-check + optional `--target-arch` arch-check
            ptx_f = root / "k.ptx"
            ptx_f.write_text(
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry vec_add(.param .u64 a) {\n"
                "  .reg .f32 %f<4>;\n  add.f32 %f1, %f2, %f3;\n  ret;\n}\n",
                encoding="utf-8",
            )
            rc_c, out_c, err_c = _run_cli([
                "check", str(ptx_f),
                "--arch", "sm_120a",
                "--target-arch", "sm_121a",
                "--entry", "vec_add",
                "--json",
            ])
            self.assertIn(rc_c, (0, 2), err_c)
            chk = json.loads(out_c)
            self.assertIn("arch_check", chk)
            self.assertEqual(chk["arch_check"]["target"]["arch"], "sm_121a")


class TestV060UnifiedBenchKernelGraduate(unittest.TestCase):
    def test_scaffolds_support_grad_mode_runner_contract_fields(self) -> None:
        code_1v1 = bench_kernel.render_bench_scaffold("my_gemv_kernel")
        for field in (
            "--grad-mode",
            "device_uuid",
            "l2_cache_bytes",
            "l2_flushed_bytes",
            "measurement_start_s",
            "measurement_end_s",
            "run_nonce",
            "binary_sha256",
            "canary_ok",
        ):
            self.assertIn(field, code_1v1, f"bench scaffold missing {field}")

        code_tourney = tournament.render_tournament_harness(
            kernel_name="my_gemv_kernel",
            variant_names=("v1", "v2"),
        )
        for field in (
            "--grad-mode",
            "device_uuid",
            "l2_cache_bytes",
            "l2_flushed_bytes",
            "measurement_start_s",
            "measurement_end_s",
            "run_nonce",
            "binary_sha256",
            "canary_ok",
        ):
            self.assertIn(field, code_tourney, f"tournament scaffold missing {field}")

    def test_race_graduate_dry_run_plan_auto_resolves_mangled_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_ptx = root / "base.ptx"
            cand_ptx = root / "cand.ptx"
            mangled = "_Z15fast_gemv_entryILi128EEvPKfPfi"
            ptx_src = (
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                f".visible .entry {mangled}(.param .u64 a) {{\n"
                "  .reg .f32 %f<4>;\n  add.f32 %f1, %f2, %f3;\n  ret;\n}\n"
            )
            base_ptx.write_text(ptx_src, encoding="utf-8")
            cand_ptx.write_text(ptx_src, encoding="utf-8")
            out_json = root / "grad_plan.json"

            rc, out, err = _run_cli([
                "race", "--graduate", "--dry-run-plan",
                "--baseline", str(base_ptx),
                "--candidate", str(cand_ptx),
                "--entry", "fast_gemv_entry",
                "--arch", "sm_120a",
                "--shapes", "N=4096",
                "--out", str(out_json),
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            plan = json.loads(out)
            self.assertEqual(plan["verdict"], "DRY_RUN_PLAN")
            self.assertEqual(plan["resolved_entry"], mangled)
            self.assertEqual(plan["ephemeral_diff_spec"]["variants"][1]["function_name"], mangled)
            self.assertIn("--grad-mode", plan["ephemeral_diff_spec"]["variants"][1]["bench_cmd"])
            self.assertTrue(out_json.is_file())

    def test_bench_kernel_graduate_mocked_pipeline_emits_graduated_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_cu = root / "base.cu"
            cand_cu = root / "cand.cu"
            base_bin = root / "base.bin"
            cand_bin = root / "cand.bin"
            base_cu.write_text("// base\n", encoding="utf-8")
            cand_cu.write_text("// cand\n", encoding="utf-8")
            base_bin.write_bytes(b"\x7fELFbase")
            cand_bin.write_bytes(b"\x7fELFcand")
            grad_out = root / "grad_receipt.json"

            mangled = "_Z12my_opt_entryPKfPfi"
            calls: list[str] = []

            def fake_analyze(*args, **kwargs):
                calls.append("analyze")
                return {"ok": True, "kernels": [{"kernel": mangled}]}

            def fake_compile(cu_path, **kwargs):
                calls.append(f"compile:{Path(cu_path).name}")
                return (base_bin if "base" in str(cu_path) else cand_bin), None, False

            def fake_diff(spec_obj, *, out_path):
                calls.append("diff_test")
                self.assertEqual(spec_obj["variants"][0]["function_name"], mangled)
                return {"ok": True, "parity_passed": True, "bug_category": "NONE", "kl_divergence": 0.0}

            def fake_pick(spec_obj, *, diff_receipt, out_path):
                calls.append("pick")
                return {
                    "ok": True,
                    "status": "PICKED",
                    "winner_selected": True,
                    "winner_label": "candidate",
                    "rounds": 3,
                    "drift": {"ok": True},
                    "winner_stats": {"speedup_pct": 18.4},
                }

            def fake_grad(**kwargs):
                calls.append("graduate")
                self.assertEqual(kwargs["entry"], mangled)
                return {"ok": True, "verdict": "GRADUATED", "entry": mangled}

            res = bench_kernel.run_bench_kernel_graduate(
                baseline=base_cu,
                candidate=cand_cu,
                entry="my_opt_entry",
                arch="sm_120a",
                out_path=grad_out,
                analyze_fn=fake_analyze,
                compile_fn=fake_compile,
                diff_fn=fake_diff,
                pick_fn=fake_pick,
                graduate_fn=fake_grad,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["verdict"], "GRADUATED")
            self.assertEqual(res["exit_code"], 0)
            self.assertEqual(res["resolved_entry"], mangled)
            self.assertEqual(calls, ["analyze", "compile:base.cu", "compile:cand.cu", "diff_test", "pick", "graduate"])
            self.assertTrue(grad_out.is_file())


class TestV060WarmServerAblateAndPairedMetrics(unittest.TestCase):
    def test_warm_server_lifecycle_starts_once_and_tears_down_even_on_error(self) -> None:
        plan = ablate.plan_ablation(["a", "b"], design="factorial", direction="lower")

        class FakeProc:
            def __init__(self, lines: list[str]) -> None:
                self.stdout = io.StringIO("".join(lines))
                self.terminated = False
                self.killed = False
                self._rc: int | None = None

            def poll(self):
                return self._rc

            def terminate(self):
                self.terminated = True
                self._rc = 0

            def wait(self, timeout=None):
                self._rc = 0
                return 0

            def kill(self):
                self.killed = True
                self._rc = -9

        # 1. Happy path with --server-ready-regex + paired metrics
        spawned_procs: list[FakeProc] = []

        def fake_popen(argv, **kwargs):
            p = FakeProc(["loading weights...\n", "SERVER_READY on :8080\n"])
            spawned_procs.append(p)
            return p

        def fake_probe(argv, **kwargs):
            # Vary ms_per_round deterministically by toggles, vary tau wildly on All-ON
            cmd_s = " ".join(argv)
            ms = 10.0 - (1.5 if "a" in cmd_s else 0.0) - (0.8 if "b" in cmd_s else 0.0)
            tau = 2.0 if "rep=1" in cmd_s else (2.6 if ("a" in cmd_s and "b" in cmd_s) else 2.02)
            tok_s = (tau / ms) * 1000.0
            payload = {"ok": True, "ms_per_round": ms, "tau": tau, "tok_s": tok_s, "wall_agg": tok_s * 0.95}
            return subprocess.CompletedProcess(argv, 0, json.dumps(payload) + "\n", "")

        res = ablate.run_ablation(
            plan=plan,
            server_cmd="mock-server --port 8080",
            server_ready_regex=r"SERVER_READY",
            probe_cmd="mock-probe rep={replicate} {exp_flags}",
            replicates=2,
            metric_key="ms_per_round",
            popen_fn=fake_popen,
            run_fn=fake_probe,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(len(spawned_procs), 1)
        self.assertTrue(spawned_procs[0].terminated)
        self.assertTrue(res["warm_server"]["managed"])
        self.assertEqual(res["warm_server"]["ready"]["method"], "regex")

        # Analyze paired metrics -> independent ms_per_round + tau + tok_s + NON_DETERMINISTIC_TAU_WARNING!
        an = ablate.analyze_ablation(res)
        self.assertTrue(an["ok"])
        self.assertIn("paired_metrics", an)
        self.assertIn("ms_per_round", an["paired_metrics"]["analyses"])
        self.assertIn("tau", an["paired_metrics"]["analyses"])
        self.assertIn("tok_s", an["paired_metrics"]["analyses"])
        self.assertTrue(an["paired_metrics"]["non_deterministic_tau"])
        warn_codes = [w["code"] for w in an.get("warnings") or []]
        self.assertIn("NON_DETERMINISTIC_TAU_WARNING", warn_codes)

        # 2. Error path with --server-ready-url: server MUST still be torn down in finally:
        err_procs: list[FakeProc] = []
        url_calls = {"n": 0}

        def fake_popen_url(argv, **kwargs):
            p = FakeProc([])
            err_procs.append(p)
            return p

        def fake_url_check(url: str) -> bool:
            url_calls["n"] += 1
            return url_calls["n"] >= 2

        def boom_probe(argv, **kwargs):
            raise RuntimeError("simulated probe crash")

        with self.assertRaises(RuntimeError):
            ablate.run_ablation(
                plan=plan,
                server_cmd="mock-server --port 8081",
                server_ready_url="http://127.0.0.1:8081/health",
                probe_cmd="mock-probe {exp_flags}",
                popen_fn=fake_popen_url,
                url_check_fn=fake_url_check,
                run_fn=boom_probe,
            )
        self.assertEqual(len(err_procs), 1)
        self.assertTrue(err_procs[0].terminated)

    def test_ablate_analyze_warns_on_atomic_global_add_in_ptx(self) -> None:
        plan = ablate.plan_ablation(["a", "b"], design="factorial", direction="lower")
        for r in plan["runs"]:
            r["metric"] = 10.0 - (1.0 if r["x"][0] > 0 else 0.0)
            r["samples"] = [r["metric"]]
        ptx_atomic = ".visible .entry k() { atom.global.add.f32 %f1, [%rd1], %f2; ret; }\n"
        an = ablate.analyze_ablation(plan, ptx_text=ptx_atomic)
        self.assertTrue(an["paired_metrics"]["atomic_global_add_detected"])
        self.assertTrue(any(w["code"] == "NON_DETERMINISTIC_TAU_WARNING" for w in an.get("warnings") or []))


class TestV060FastDevCheckPickDriftAndSurrogate(unittest.TestCase):
    def test_dev_check_caches_cubin_meta_skips_sass_and_supports_json_or_ptx_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_d = root / "cache"
            cu_f = root / "multi.cu"
            cu_f.write_text("__global__ void target_k() {}\n__global__ void other_k() {}\n", encoding="utf-8")

            # Seed cubin + ptx + ptxas log in cache AND verify cubin_meta caches cuobjdump ELF/RU
            ptx_text = (
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry _Z8target_kv() {\n"
                "  .reg .f32 %f<8>;\n  add.f32 %f1, %f2, %f3;\n  ret;\n}\n"
                ".visible .entry _Z7other_kv() {\n"
                "  .reg .f32 %f<8>;\n  mul.f32 %f1, %f2, %f3;\n  ret;\n}\n"
            )
            ptxas_log = (
                "ptxas info    : Compiling entry function '_Z8target_kv' for 'sm_120a'\n"
                "ptxas info    : Used 40 registers, 0 bytes smem, 0 bytes lmem\n"
                "ptxas info    : Compiling entry function '_Z7other_kv' for 'sm_120a'\n"
                "ptxas info    : Used 64 registers, 0 bytes smem, 0 bytes lmem\n"
            )
            cuobjdump_calls: list[list[str]] = []

            def fake_subproc(cmd, **kwargs):
                cuobjdump_calls.append(list(cmd))
                c0 = Path(cmd[0]).name
                if c0 == "nvcc" and "-cubin" in cmd:
                    out_p = Path(cmd[cmd.index("-o") + 1])
                    out_p.write_bytes(b"\x7fELF" + b"\x00" * 64)
                    return subprocess.CompletedProcess(cmd, 0, "", ptxas_log)
                if c0 == "nvcc" and "-ptx" in cmd:
                    out_p = Path(cmd[cmd.index("-o") + 1])
                    out_p.write_text(ptx_text, encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                if c0 == "cuobjdump" and "--dump-elf" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "flags = 0x7800078\n", "")
                if c0 == "cuobjdump" and "--dump-resource-usage" in cmd:
                    return subprocess.CompletedProcess(
                        cmd, 0, "Function _Z8target_kv:\n REG:40 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:0\n", ""
                    )
                if c0 == "cuobjdump" and "--dump-sass" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "Function : _Z8target_kv\n /*0000*/ FADD R0, R1, R2;\n", "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with (
                patch("cuda_xray.analyzer.discover_cuda_tool", side_effect=lambda name, explicit=None: f"/usr/bin/{name}"),
                patch("cuda_xray.analyzer.subprocess.run", side_effect=fake_subproc),
                patch("cuda_xray.ptx_cache._nvcc_version_fingerprint", return_value="nvcc-test"),
            ):
                # Run 1 (cold): compiles cubin/ptx + runs cuobjdump --dump-elf & --dump-resource-usage, SKIPS --dump-sass!
                dc1 = agent_workflow.run_dev_check(cu_f, arch="sm_120a", entry="target_k", cache_dir=cache_d)
                self.assertEqual(dc1["verdict"], "GO_TO_GPU")
                self.assertEqual(dc1["resources"]["registers"], 40)
                self.assertFalse(any("--dump-sass" in c for c in cuobjdump_calls))

                # Run 2 (100% cached): ZERO nvcc calls, ZERO cuobjdump calls, <0.5s!
                cuobjdump_calls.clear()
                t0 = time.perf_counter()
                dc2 = agent_workflow.run_dev_check(cu_f, arch="sm_120a", entry="target_k", cache_dir=cache_d)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(dc2["verdict"], "GO_TO_GPU")
                self.assertTrue(dc2["cache_hits"]["cubin"])
                self.assertTrue(dc2["cache_hits"]["cubin_meta"])
                self.assertTrue(dc2["cache_hits"]["ptx"])
                self.assertEqual(cuobjdump_calls, [], "Expected ZERO subprocesses on 100% cached dev-check!")
                self.assertLess(dt_ms, 500.0, f"Cached dev-check took {dt_ms:.1f} ms (>= 500 ms)")

                # Run 3 (--sass explicitly requested): invokes cuobjdump --dump-sass -fun _Z8target_kv!
                cuobjdump_calls.clear()
                dc3 = agent_workflow.run_dev_check(cu_f, arch="sm_120a", entry="target_k", cache_dir=cache_d, include_sass=True)
                self.assertEqual(dc3["verdict"], "GO_TO_GPU")
                sass_cmds = [c for c in cuobjdump_calls if "--dump-sass" in c]
                self.assertEqual(len(sass_cmds), 1)
                self.assertIn("-fun", sass_cmds[0])
                self.assertIn("_Z8target_kv", sass_cmds[0])

                # Baseline diff against previous dev-check JSON works cleanly
                prev_json = root / "prev_dc.json"
                dc_prev = dict(dc2)
                dc_prev["resources"] = dict(dc2["resources"], registers=24)
                dc_prev["matched_entries"] = [dict(dc2["matched_entries"][0], registers=24)]
                prev_json.write_text(json.dumps(dc_prev), encoding="utf-8")
                dc4 = agent_workflow.run_dev_check(
                    cu_f, arch="sm_120a", entry="target_k", baseline_path=prev_json, cache_dir=cache_d
                )
                self.assertEqual(dc4["baseline_diff"]["baseline_registers"], 24)
                self.assertEqual(dc4["baseline_diff"]["register_delta"], 16)

            # Raw .ptx baseline without ptxas regcounts emits BASELINE_PTX_NO_REGCOUNTS warning
            raw_ptx = root / "base.ptx"
            raw_ptx.write_text(ptx_text, encoding="utf-8")
            with patch("cuda_xray.analyzer.discover_cuda_tool", return_value=None):
                dc_ptx = agent_workflow.run_dev_check(raw_ptx, arch="sm_120a", entry="target_k", baseline_path=raw_ptx)
            warn_codes = [w["code"] for w in dc_ptx.get("warnings") or []]
            self.assertIn("BASELINE_PTX_NO_REGCOUNTS", warn_codes)

    def test_pick_per_variant_across_round_power_drift_and_paired_metrics(self) -> None:
        # 1. Multi-phase E2E intra-slot swing (46.4 W decode + 81.7 W prefill inside EVERY slot)
        #    AND cross-arm power delta (base 55 W vs cand 68 W) -> 0% per-variant across-round drift -> PASS!
        samples_ok = [
            {
                "slot": "r1_a0",
                "variant": "base",
                "median_us": 100.0,
                "telemetry_samples": [
                    {"clock_sm_mhz": 2400.0, "power_w": 81.7, "temp_c": 72.0},
                    {"clock_sm_mhz": 2400.0, "power_w": 46.4, "temp_c": 73.0},
                ],
                "paired_metrics": {"ms_per_round": 4.2, "tau": 2.1, "tok_s": 500.0},
            },
            {
                "slot": "r1_b0",
                "variant": "cand",
                "median_us": 60.0,
                "telemetry_samples": [
                    {"clock_sm_mhz": 2400.0, "power_w": 95.0, "temp_c": 73.0},
                    {"clock_sm_mhz": 2400.0, "power_w": 55.0, "temp_c": 74.0},
                ],
                "paired_metrics": {"ms_per_round": 3.5, "tau": 2.0, "tok_s": 571.4},
            },
            {
                "slot": "r2_a0",
                "variant": "base",
                "median_us": 100.2,
                "telemetry_samples": [
                    {"clock_sm_mhz": 2400.0, "power_w": 82.0, "temp_c": 73.0},
                    {"clock_sm_mhz": 2400.0, "power_w": 46.5, "temp_c": 73.5},
                ],
                "paired_metrics": {"ms_per_round": 4.21, "tau": 2.11, "tok_s": 501.2},
            },
            {
                "slot": "r2_b0",
                "variant": "cand",
                "median_us": 60.1,
                "telemetry_samples": [
                    {"clock_sm_mhz": 2400.0, "power_w": 95.4, "temp_c": 74.0},
                    {"clock_sm_mhz": 2400.0, "power_w": 55.2, "temp_c": 74.5},
                ],
                "paired_metrics": {"ms_per_round": 3.51, "tau": 2.65, "tok_s": 755.0},
            },
        ]
        drift = pick.evaluate_telemetry_drift(samples_ok, max_power_drift_pct=10.0)
        self.assertTrue(drift["ok"], drift)
        self.assertEqual(drift["power_drift_scope"], "per_variant_across_rounds")
        self.assertLess(drift["power_drift_pct"], 1.0)
        self.assertGreater(drift["cross_variant_power_delta_w"]["cand"], 10.0)
        self.assertGreater(drift["perf_per_watt_delta_pct"]["cand"], 30.0)

        # Paired metrics in pick detect noisy tau on `cand` (2.0 vs 2.65 -> CV > 2.5%)
        pm = pick.summarize_paired_metrics(samples_ok, base_label="base")
        self.assertTrue(pm["non_deterministic_tau"])
        self.assertTrue(any(w["code"] == "NON_DETERMINISTIC_TAU_WARNING" for w in pm["warnings"]))
        self.assertGreater(pm["deltas_vs_baseline"]["cand"]["hw_speedup_pct"], 15.0)

        # 2. Genuine within-variant across-round power throttling (100 W -> 70 W on `base`) MUST reject!
        samples_bad = [
            {"slot": "r1_a0", "variant": "base", "clock_sm_mhz": 2400.0, "power_w": 100.0, "temp_c": 72.0},
            {"slot": "r2_a0", "variant": "base", "clock_sm_mhz": 2400.0, "power_w": 70.0, "temp_c": 73.0},
        ]
        drift_bad = pick.evaluate_telemetry_drift(samples_bad, max_power_drift_pct=10.0)
        self.assertFalse(drift_bad["ok"])
        self.assertGreater(drift_bad["power_drift_pct"], 30.0)

    def test_surrogate_ssa_liveness_avoids_255_reg_overestimate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ptx_f = Path(td) / "real_ssa.ptx"
            # 400 SSA virtual regs declared, 50 instructions with short live ranges (~12 simultaneously live)
            body_lines = [
                f"    fma.rn.f32 %f{i + 1}, %f{i}, %f{i}, %f0;"
                for i in range(1, 51)
            ]
            ptx_f.write_text(
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry heavy_ssa(.param .u64 a) {\n"
                "    .reg .b32 %r<260>;\n"
                "    .reg .f32 %f<160>;\n"
                + "\n".join(body_lines)
                + "\n    ret;\n}\n",
                encoding="utf-8",
            )
            feat = surrogate.extract_ptx_features(ptx_f, arch="sm_120a")
            self.assertEqual(feat["reg_estimate_method"], "ptx_liveness_proxy")
            self.assertLess(feat["est_physical_regs_per_thread"], 64)

            feat_exact = surrogate.extract_ptx_features(ptx_f, arch="sm_120a", ptxas_registers=72)
            self.assertEqual(feat_exact["reg_estimate_method"], "ptxas_exact")
            self.assertEqual(feat_exact["est_physical_regs_per_thread"], 72)


class TestV060BuildFastMultiSystemAndArm64Evtchk(unittest.TestCase):
    def test_build_fast_detects_zig_make_meson_and_cmake(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Zig (`build.zig`) with CUDA `.cu` TU -> single-CU nvcc precheck + incremental `zig build`
            zig_dir = root / "zig_proj"
            zig_dir.mkdir()
            (zig_dir / "build.zig").write_text(
                'pub fn build(b: *std.Build) void {\n'
                '  const sm = b.option([]const u8, "sm", "CUDA arch");\n'
                '  const step = b.step("serve", "Build server");\n'
                '}\n',
                encoding="utf-8",
            )
            (zig_dir / "kernels").mkdir()
            (zig_dir / "kernels" / "gemv.cu").write_text("__global__ void gemv() {}\n", encoding="utf-8")
            rz = build_fast.run_build_fast(
                build_dir=zig_dir,
                tu="kernels/gemv.cu",
                target="serve",
                which_fn=lambda name: f"/usr/bin/{name}" if name in ("zig", "nvcc") else None,
            )
            self.assertTrue(rz["ok"], rz)
            self.assertIn("zig", rz["detected_build_systems"])
            self.assertEqual(rz["compile_step"]["kind"], "zig_cuda_tu_precheck")
            self.assertEqual(rz["relink_step"]["kind"], "zig_relink")
            self.assertIn("zig build serve", rz["relink_step"]["cmd"])

            # 2. Make (`Makefile`)
            mk_dir = root / "make_proj"
            mk_dir.mkdir()
            (mk_dir / "Makefile").write_text("all: app\nfoo.o: foo.cu\n\tnvcc -c foo.cu -o foo.o\n", encoding="utf-8")
            rm = build_fast.run_build_fast(
                build_dir=mk_dir,
                tu="foo.cu",
                target="app",
                which_fn=lambda name: f"/usr/bin/{name}" if name == "make" else None,
            )
            self.assertTrue(rm["ok"], rm)
            self.assertIn("make", rm["detected_build_systems"])
            self.assertEqual(rm["compile_step"]["kind"], "make_tu")
            self.assertEqual(rm["relink_step"]["kind"], "make_relink")

            # 3. Meson (`meson-info`)
            ms_dir = root / "meson_build"
            (ms_dir / "meson-info").mkdir(parents=True)
            rms = build_fast.run_build_fast(
                build_dir=ms_dir,
                target="engine",
                which_fn=lambda name: f"/usr/bin/{name}" if name == "meson" else None,
            )
            self.assertTrue(rms["ok"], rms)
            self.assertIn("meson", rms["detected_build_systems"])
            self.assertEqual(rms["relink_step"]["kind"], "meson_relink")
            self.assertIn("meson compile", rms["relink_step"]["cmd"])

    def test_verify_sync_install_hint_and_arm64_script(self) -> None:
        script = REPO_ROOT / "scripts" / "install_lachesis_arm64.sh"
        self.assertTrue(script.is_file())
        rc, out, err = _run_cli(["verify-sync", "--install-hint"])
        self.assertEqual(rc, 0, err)
        res = json.loads(out)
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "install_hint")
        self.assertEqual(res["script"], "scripts/install_lachesis_arm64.sh")
        self.assertGreaterEqual(len(res["steps"]), 3)

    def test_v060_version_and_skill_budget(self) -> None:
        self.assertEqual(cuda_xray.__version__, "0.7.0")
        skill_raw = (REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md").read_bytes()
        self.assertLessEqual(len(skill_raw), 11776, f"SKILL.md is {len(skill_raw)} B (> 11.5 KB)")
        skill_txt = skill_raw.decode("utf-8")
        for verb in ("inspect", "check", "race", "ablate"):
            self.assertIn(verb, skill_txt)


class TestV060P0Regressions(unittest.TestCase):
    def test_p0_1_non_mocked_ephemeral_diff_spec_and_grad_mode_contract(self) -> None:
        import sys
        from cuda_xray import diff_tester, tournament

        # 1. Verify --grad-mode scaffolds emit inputs_immutable, slot, and real diff-test CLI flags
        scaf = bench_kernel.render_bench_scaffold("demo_k")
        for tok in (
            "--slot",
            "--shape-json",
            "--input-x",
            "--output-file",
            "--canary-bytes",
            "--output-bytes",
            '\\"inputs_immutable\\": true',
            '\\"slot\\": \\"%s\\"',
        ):
            self.assertIn(tok, scaf, f"Missing {tok!r} in render_bench_scaffold")

        t_scaf = tournament.render_tournament_harness(kernel_name="demo_k", variant_names=["v1"])
        for tok in ("--slot", '\\"slot\\": \\"%s\\"', '\\"inputs_immutable\\": true'):
            self.assertIn(tok, t_scaf, f"Missing {tok!r} in render_tournament_harness")

        # 2. Create two real executable --grad-mode stub runners (baseline & faster candidate)
        stub_src = """#!{py}
import json, math, os, struct, sys, time

def parse_dims(shape, shape_json):
    if shape_json:
        return {{str(k): int(v) for k, v in json.loads(shape_json).items()}}
    dims = {{}}
    for part in (shape or "N=1024").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            dims[k.strip()] = int(v.strip())
    return dims or {{"N": 1024}}

args = sys.argv[1:]
kv = {{}}
i = 0
while i < len(args):
    a = args[i]
    if a == "--grad-mode":
        kv["grad_mode"] = True
        i += 1
    elif a.startswith("--") and i + 1 < len(args):
        kv[a[2:]] = args[i + 1]
        i += 2
    else:
        i += 1

mode = kv.get("mode", "bench")
variant = kv.get("variant", "baseline")
slot = kv.get("slot", "r0_s0_" + variant)
run_nonce = kv.get("run-nonce", "")
bsha = kv.get("binary-sha256", "")
warmup = int(kv.get("warmup", "1"))
iters = int(kv.get("iters", "5"))
l2_flush_mib = int(kv.get("l2-flush-mib", "0"))
canary_bytes = int(kv.get("canary-bytes", "256"))
dims = parse_dims(kv.get("shape", ""), kv.get("shape-json", ""))
n = 1
for v in dims.values():
    n *= int(v)
output_bytes = int(kv.get("output-bytes", str(n * 4)))
dev_uuid = "GPU-11111111-2222-3333-4444-555555555555"

if mode == "diff":
    with open(kv["input-x"], "rb") as fin:
        raw_x = fin.read()
    xs = struct.unpack("<" + "f" * n, raw_x[: n * 4])
    ys = [x * 1.0001 + 0.25 for x in xs]
    payload = struct.pack("<" + "f" * n, *ys)
    with open(kv["output-file"], "rb") as fpre:
        pre = fpre.read()
    lead = pre[:canary_bytes]
    trail = pre[canary_bytes + output_bytes : canary_bytes + output_bytes + canary_bytes]
    with open(kv["output-file"], "wb") as fout:
        fout.write(lead + payload + trail)
    out = {{
        "ok": True,
        "mode": "diff",
        "variant": variant,
        "slot": slot,
        "inputs_immutable": True,
        "kernel": "demo_k",
        "function_name": "demo_k",
        "device": "Synthetic Blackwell Test GPU",
        "device_index": 0,
        "device_uuid": dev_uuid,
        "sm_arch": "sm_120a",
        "dtype": "f32",
        "shape": dims,
        "output_elements": n,
        "output_bytes": output_bytes,
        "canary_bytes": canary_bytes,
        "binary_sha256": bsha,
        "canary_ok": True,
    }}
    print(json.dumps(out))
    sys.exit(0)

t_start = time.time()
time.sleep(0.004)
t_req = time.time()
time.sleep(0.002)
t_ack = time.time()
time.sleep(0.004)
t_end = time.time()
base_val = {med_us}
samples = [round(base_val + 0.01 * k, 6) for k in range(iters)]
med = sorted(samples)[iters // 2] if iters % 2 == 1 else 0.5 * (sorted(samples)[iters // 2 - 1] + sorted(samples)[iters // 2])
out = {{
    "ok": True,
    "mode": "bench",
    "variant": variant,
    "slot": slot,
    "inputs_immutable": True,
    "kernel": "demo_k",
    "function_name": "demo_k",
    "device": "Synthetic Blackwell Test GPU",
    "device_index": 0,
    "device_uuid": dev_uuid,
    "sm_arch": "sm_120a",
    "dtype": "f32",
    "shape": dims,
    "output_elements": n,
    "warmup": warmup,
    "warmup_executed": warmup,
    "iters": iters,
    "l2_cache_bytes": 96 * 1024 * 1024,
    "l2_flushed_bytes": l2_flush_mib * 1024 * 1024,
    "measurement_start_s": t_start,
    "measurement_end_s": t_end,
    "run_nonce": run_nonce,
    "binary_sha256": bsha,
    "canary_ok": True,
    "clock_sm_mhz": 2400.0,
    "power_w": 250.0,
    "temp_c": 62.0,
    "telemetry_device_uuid": dev_uuid,
    "telemetry_sample_intervals_s": [[t_req, t_ack]],
    "telemetry_samples": [
        {{"t_req_s": t_req, "t_ack_s": t_ack, "device_uuid": dev_uuid, "clock_sm_mhz": 2400.0, "power_w": 250.0, "temp_c": 62.0}}
    ],
    "median_us": med,
    "raw_samples_us": samples,
}}
print(json.dumps(out))
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_bin = root / "base_runner.py"
            cand_bin = root / "cand_runner.py"
            base_bin.write_text(stub_src.format(py=sys.executable, med_us=100.0), encoding="utf-8")
            cand_bin.write_text(stub_src.format(py=sys.executable, med_us=70.0), encoding="utf-8")
            base_bin.chmod(0o755)
            cand_bin.chmod(0o755)

            spec = bench_kernel._build_ephemeral_diff_spec(
                baseline_bin=base_bin,
                candidate_bin=cand_bin,
                resolved_entry="demo_k",
                arch="sm_120a",
                base_shape={"N": 1024},
                output_elements=1024,
                warmup=1,
                iters=5,
                l2_flush_mib=192,
                atol=1e-4,
                rtol=1e-4,
            )

            # 3. Non-mocked `build_canonical_spec_manifest` + `run_diff_test` + `run_pick`!
            manifest = diff_tester.build_canonical_spec_manifest(spec)
            self.assertEqual(manifest["device"]["sm_arch"], "sm_120a")
            self.assertEqual(manifest["base_output_elements"], 1024)
            self.assertEqual(len(manifest["variants"]), 2)

            diff_rec_path = root / "diff_receipt.json"
            diff_res = diff_tester.run_diff_test(spec, out_path=diff_rec_path)
            self.assertTrue(diff_res["ok"], diff_res)
            self.assertTrue(diff_rec_path.is_file())

            pick_res = pick.run_pick(
                spec,
                diff_receipt=diff_rec_path,
                rounds=2,
                warmup=1,
                l2_flush_mib=192,
                rotate_schedule=True,
                auto_telemetry=False,
                allow_tolerance_parity=True,
                write_cache=False,
            )
            self.assertTrue(pick_res["ok"], pick_res)
            self.assertTrue(pick_res["winner_selected"], pick_res)
            self.assertEqual(pick_res["winner_label"], "candidate")

            # 4. Non-mocked end-to-end `run_bench_kernel_graduate` (ZERO mocking of diff_fn or pick_fn!)
            grad_out = root / "grad_receipt.json"
            grad_res = bench_kernel.run_bench_kernel_graduate(
                baseline=base_bin,
                candidate=cand_bin,
                entry="demo_k",
                arch="sm_120a",
                shapes=["N=1024"],
                rounds=2,
                warmup=1,
                iters=5,
                l2_flush_mib=192,
                auto_telemetry=False,
                out_path=grad_out,
                graduate_fn=lambda **kw: {
                    "ok": True,
                    "verdict": "GRADUATED",
                    "entry": kw["entry"],
                    "pick_json": str(kw["pick_json"]),
                    "diff_receipt": str(kw["diff_receipt"]),
                },
            )
            self.assertTrue(grad_res["ok"], grad_res)
            self.assertEqual(grad_res["verdict"], "GRADUATED")
            self.assertTrue(grad_res["stages"]["diff_test"]["ok"])
            self.assertTrue(grad_res["stages"]["pick"]["ok"])
            self.assertEqual(grad_res["stages"]["pick"]["winner_label"], "candidate")
            self.assertTrue(grad_out.is_file())

    def test_p0_2_sqlite_ts_bounds_pushdown_trims_memcpy_memset_and_extras(self) -> None:
        from cuda_xray import profiler

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "windowed_leak_check.sqlite"
            con = sqlite3.connect(str(db_path))
            try:
                cur = con.cursor()
                cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
                cur.execute(
                    """
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                        start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER,
                        streamId INTEGER, mangledName INTEGER, demangledName INTEGER, shortName INTEGER,
                        gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                        blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                        staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
                        graphId INTEGER, graphNodeId INTEGER, registersPerThread INTEGER,
                        globalPid INTEGER, correlationId INTEGER,
                        localMemoryPerThread INTEGER, localMemoryTotal INTEGER
                    )
                    """
                )
                cur.execute(
                    'CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, "end" INTEGER, deviceId INTEGER, globalPid INTEGER)'
                )
                cur.execute(
                    'CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start INTEGER, "end" INTEGER, deviceId INTEGER, globalPid INTEGER)'
                )
                cur.execute(
                    'CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INTEGER, "end" INTEGER)'
                )
                cur.execute(
                    'CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, "end" INTEGER, nameId INTEGER, correlationId INTEGER)'
                )
                strings = [
                    (1, "pre_kernel"),
                    (2, "in_kernel"),
                    (3, "post_kernel"),
                    (4, "cudaDeviceSynchronize"),
                    (5, "cudaStreamSynchronize"),
                ]
                cur.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)

                ms = 1_000_000
                # Kernels: 1 pre-window [1, 2]ms, 2 in-window [12, 13]ms & [14, 15]ms, 1 post-window [30, 32]ms
                kernels = [
                    (1 * ms, 2 * ms, 0, 1, 1, 1, 1, 1, 16, 1, 1, 128, 1, 1, 0, 0, 0, 0, 32, 100, 1, 0, 0),
                    (12 * ms, 13 * ms, 0, 1, 1, 2, 2, 2, 16, 1, 1, 128, 1, 1, 0, 0, 0, 0, 32, 100, 2, 0, 0),
                    (14 * ms, 15 * ms, 0, 1, 1, 2, 2, 2, 16, 1, 1, 128, 1, 1, 0, 0, 0, 0, 32, 100, 3, 0, 0),
                    (30 * ms, 32 * ms, 0, 1, 1, 3, 3, 3, 16, 1, 1, 128, 1, 1, 0, 0, 0, 0, 32, 100, 4, 0, 0),
                ]
                cur.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    kernels,
                )
                # MEMCPY: pre [2, 5]ms (3000 us), in-window [10.5, 11.0]ms (500 us), post [25, 29]ms (4000 us)
                cur.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?)",
                    [
                        (2 * ms, 5 * ms, 0, 100),
                        (10_500_000, 11_000_000, 0, 100),
                        (25 * ms, 29 * ms, 0, 100),
                    ],
                )
                # MEMSET: pre [5, 7]ms (2000 us), in-window [16.0, 16.2]ms (200 us), post [35, 38]ms (3000 us)
                cur.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?, ?, ?, ?)",
                    [
                        (5 * ms, 7 * ms, 0, 100),
                        (16_000_000, 16_200_000, 0, 100),
                        (35 * ms, 38 * ms, 0, 100),
                    ],
                )
                # SYNCHRONIZATION & RUNTIME syncs: 1 pre, 1 in-window, 1 post
                cur.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (?, ?)",
                    [
                        (3 * ms, 4 * ms),
                        (13_000_000, 13_500_000),
                        (28 * ms, 29 * ms),
                    ],
                )
                cur.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)",
                    [
                        (3 * ms, 4 * ms, 4, 1),
                        (13_000_000, 13_500_000, 5, 2),
                        (28 * ms, 29 * ms, 4, 4),
                    ],
                )
                con.commit()
            finally:
                con.close()

            # 1. Two-sided window [10, 20] ms
            tl = profiler.parse_nsys_sqlite(db_path, min_ts_ms=10.0, max_ts_ms=20.0)
            self.assertTrue(tl["ok"], tl)
            win = tl["window"]
            self.assertTrue(win["trimmed"])
            self.assertEqual(win["kept_kernels"], 2)
            self.assertEqual(win["dropped_kernels"], 2)
            self.assertEqual(win["original_start_ms"], 1.0)
            self.assertEqual(win["original_end_ms"], 32.0)

            top_names = [k["kernel"] for k in tl["top_kernels"]]
            self.assertEqual(top_names, ["in_kernel"])

            mem_by_name = {m["name"]: m["total_us"] for m in tl["memory_ops"]}
            self.assertAlmostEqual(mem_by_name.get("[CUDA memcpy]", 0.0), 500.0, places=2)
            self.assertAlmostEqual(mem_by_name.get("[CUDA memset]", 0.0), 200.0, places=2)

            # 2. One-sided --min-ts-ms 10.0 excludes pre-window kernel + pre-window memcpy/memset
            tl_lo = profiler.parse_nsys_sqlite(db_path, min_ts_ms=10.0)
            self.assertTrue(tl_lo["window"]["trimmed"])
            self.assertEqual(tl_lo["window"]["dropped_kernels"], 1)
            mem_lo = {m["name"]: m["total_us"] for m in tl_lo["memory_ops"]}
            self.assertAlmostEqual(mem_lo.get("[CUDA memcpy]", 0.0), 4500.0, places=2)
            self.assertAlmostEqual(mem_lo.get("[CUDA memset]", 0.0), 3200.0, places=2)

            # 3. One-sided --max-ts-ms 20.0 excludes post-window kernel + post-window memcpy/memset
            tl_hi = profiler.parse_nsys_sqlite(db_path, max_ts_ms=20.0)
            self.assertTrue(tl_hi["window"]["trimmed"])
            self.assertEqual(tl_hi["window"]["dropped_kernels"], 1)
            mem_hi = {m["name"]: m["total_us"] for m in tl_hi["memory_ops"]}
            self.assertAlmostEqual(mem_hi.get("[CUDA memcpy]", 0.0), 3500.0, places=2)
            self.assertAlmostEqual(mem_hi.get("[CUDA memset]", 0.0), 2200.0, places=2)

            # 4. `_load_trace_summary` & `run_next` SQLite extras MUST also respect [10, 20] ms bounds (no out-of-window sync leakage!)
            summary = agent_workflow._load_trace_summary(db_path, min_ts_ms=10.0, max_ts_ms=20.0)
            self.assertTrue(summary["window"]["trimmed"])
            self.assertEqual(summary["window"]["dropped_kernels"], 2)
            self.assertEqual(summary["sync_events_count"], 1)
            self.assertEqual(summary["host_sync_calls"], 1)

            nxt = agent_workflow.run_next(db_path, min_ts_ms=10.0, max_ts_ms=20.0)
            self.assertTrue(nxt["ok"], nxt)
            self.assertTrue(nxt["window"]["trimmed"])
            self.assertEqual(nxt["window"]["dropped_kernels"], 2)
            self.assertEqual(nxt["summary"]["host_sync_calls"], 1)

    def test_p0_3_bench_kernel_graduate_with_chip_resolves_chip_profile(self) -> None:
        from cuda_xray import diff_tester

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_cu = root / "base.cu"
            cand_cu = root / "cand.cu"
            base_cu.write_text("__global__ void demo_k(float* x) {}\n", encoding="utf-8")
            cand_cu.write_text("__global__ void demo_k(float* x) {}\n", encoding="utf-8")

            # 1. Direct `_build_ephemeral_diff_spec` with `--chip` on both sm_120a workstation & sm_121a gb10
            spec_ws = bench_kernel._build_ephemeral_diff_spec(
                baseline_bin=base_cu,
                candidate_bin=cand_cu,
                resolved_entry="demo_k",
                arch="sm_120a",
                base_shape={"N": 1024},
                output_elements=1024,
                warmup=1,
                iters=5,
                l2_flush_mib=192,
                atol=1e-4,
                rtol=1e-4,
                chip="rtx_pro_6000_blackwell_workstation",
            )
            self.assertEqual(spec_ws["device"]["chip"], "rtx_pro_6000_blackwell_workstation")
            man_ws = diff_tester.build_canonical_spec_manifest(spec_ws)
            self.assertEqual(man_ws["device"]["chip"], "rtx_pro_6000_blackwell_workstation")

            spec_5090 = bench_kernel._build_ephemeral_diff_spec(
                baseline_bin=base_cu,
                candidate_bin=cand_cu,
                resolved_entry="demo_k",
                arch="sm_120a",
                base_shape={"N": 1024},
                output_elements=1024,
                warmup=1,
                iters=5,
                l2_flush_mib=192,
                atol=1e-4,
                rtol=1e-4,
                chip="rtx_5090",
            )
            self.assertEqual(spec_5090["device"]["chip"], "rtx_5090")
            self.assertGreater(spec_5090["device"]["l2_cache_mib"], 0.0)
            man_5090 = diff_tester.build_canonical_spec_manifest(spec_5090)
            self.assertEqual(man_5090["device"]["chip"], "rtx_5090")

            spec_gb10 = bench_kernel._build_ephemeral_diff_spec(
                baseline_bin=base_cu,
                candidate_bin=cand_cu,
                resolved_entry="demo_k",
                arch="sm_121a",
                base_shape={"N": 1024},
                output_elements=1024,
                warmup=1,
                iters=5,
                l2_flush_mib=192,
                atol=1e-4,
                rtol=1e-4,
                chip="gb10",
            )
            self.assertEqual(spec_gb10["device"]["chip"], "gb10")
            man_gb10 = diff_tester.build_canonical_spec_manifest(spec_gb10)
            self.assertEqual(man_gb10["device"]["chip"], "gb10")

            # 2. `run_bench_kernel_graduate(..., chip=..., dry_run_plan=True)` resolves cleanly without errors
            plan = bench_kernel.run_bench_kernel_graduate(
                baseline=base_cu,
                candidate=cand_cu,
                entry="demo_k",
                arch="sm_120a",
                chip="rtx_pro_6000_blackwell_workstation",
                shapes=["N=1024"],
                dry_run_plan=True,
                analyze_fn=lambda *a, **k: {"ok": True, "entries": ["_Z6demo_kPf"]},
            )
            self.assertTrue(plan["ok"], plan)
            self.assertEqual(plan["ephemeral_diff_spec"]["device"]["chip"], "rtx_pro_6000_blackwell_workstation")


if __name__ == "__main__":
    unittest.main()
