"""Offline CPU-only unit and live integration tests for `cuda-xray lean-proof`.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero GPU execution.
Read-only reuse of any pre-built Lachesis `.olean` cache.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import analyzer, cli, lean_proof


_DISCOVERED_LACHESIS = lean_proof.discover_lachesis_toolchain()
LACHESIS_SM120_ROOT = (
    Path(_DISCOVERED_LACHESIS["lachesis_root"])
    if _DISCOVERED_LACHESIS.get("ok") and _DISCOVERED_LACHESIS.get("lachesis_root")
    else Path("/scratch/lachesis-sm120-patch/Lachesis")
)
LACHESIS_KERNELS_DIR = Path("/scratch/lachesis-sm120-patch/kernels")
EVAL_PTX_DIR = Path("/scratch/lachesis-eval/ptx")


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


PURE_ALU_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry vec_add_alu(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c,
    .param .u32 n
)
{
    .reg .pred %p<2>;
    .reg .f32 %f<4>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [n];
    setp.ge.s32 %p1, %r4, %r5;
    @%p1 bra $L_DONE;
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_c];
    mul.wide.s32 %rd4, %r4, 4;
    add.s64 %rd5, %rd1, %rd4;
    add.s64 %rd6, %rd2, %rd4;
    add.s64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f3, %f1, %f2, %f1;
    st.global.f32 [%rd7], %f3;
$L_DONE:
    ret;
}
"""

SPLITKV_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry splitkv_merge(
    .param .u64 p_buf,
    .param .u64 p_cnt
)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_buf];
    ld.param.u64 %rd2, [p_cnt];
    st.global.u32 [%rd1], %r1;
    membar.gl;
    atom.global.add.u32 %r2, [%rd2], 1;
    membar.gl;
    ld.global.u32 %r3, [%rd1];
    ret;
}
"""

TMA_MBARRIER_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry tma_ring_gemm(
    .param .u64 p_desc
)
{
    .shared .align 8 .b64 smem_bar;
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    mbarrier.init.shared::cta.b64 [smem_bar], 1;
    bar.sync 0;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [smem_bar], 128;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd1], 128, [smem_bar];
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [smem_bar], 0;
    ret;
}
"""

ONLINE_SOFTMAX_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry online_softmax_kernel(
    .param .u64 p_x
)
{
    .reg .f32 %f<6>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_x];
    ld.global.f32 %f1, [%rd1];
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff;
    max.f32 %f3, %f1, %f2;
    sub.f32 %f4, %f1, %f3;
    ex2.approx.ftz.f32 %f5, %f4;
    st.global.f32 [%rd1], %f5;
    ret;
}
"""

RMSNORM_ROPE_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry rmsnorm_rope_kernel(
    .param .u64 p_x
)
{
    .reg .f32 %f<6>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [p_x];
    ld.global.f32 %f1, [%rd1];
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff;
    add.f32 %f3, %f1, %f2;
    rsqrt.approx.ftz.f32 %f4, %f3;
    mul.f32 %f5, %f1, %f4;
    st.global.f32 [%rd1], %f5;
    ret;
}
"""

DISCRETE_ROUTER_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry moe_topk_router(
    .param .u64 p_logits,
    .param .u64 p_idx
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_logits];
    ld.param.u64 %rd2, [p_idx];
    ld.global.u32 %r1, [%rd1];
    redux.sync.max.u32 %r2, %r1, 0xffffffff;
    setp.eq.u32 %p1, %r1, %r2;
    vote.sync.ballot.b32 %r3, %p1, 0xffffffff;
    popc.b32 %r4, %r3;
    bfe.u32 %r5, %r1, 4, 4;
    bfi.b32 %r6, %r5, %r4, 0, 8;
    st.global.u32 [%rd2], %r6;
    ret;
}
"""


def _fake_toolchain_ok() -> dict:
    return {
        "ok": True,
        "code": "OK",
        "lachesis_root": "/tmp/fake_lachesis",
        "lachesis_root_source": "cli_flag",
        "olean_cache_dir": "/tmp/fake_lachesis/.lake/build/lib/lean",
        "olean_cache_ready": True,
        "cached_module_count": 12,
        "cached_modules": [
            "Lachesis",
            "Model.Syntax",
            "Model.Model",
            "Model.Approx",
            "Model.Numerics",
            "Front.Prog",
            "Front.Kernel",
            "Tools.Check",
            "Tools.Exact",
        ],
        "lake_bin": "/tmp/fake_elan/bin/lake",
        "lean_bin": "/tmp/fake_elan/bin/lean",
        "elan_home": "/tmp/fake_elan",
        "toolchain_source": "PATH",
        "error": None,
    }


def _fake_toolchain_missing() -> dict:
    return {
        "ok": False,
        "code": "LEAN_TOOLCHAIN_NOT_FOUND",
        "lachesis_root": None,
        "lachesis_root_source": None,
        "olean_cache_dir": None,
        "olean_cache_ready": False,
        "cached_module_count": 0,
        "cached_modules": [],
        "lake_bin": None,
        "lean_bin": None,
        "elan_home": None,
        "toolchain_source": None,
        "error": "Lachesis Lean project root (lakefile.toml) not found",
    }


class TestLeanProofOfflineUnit(unittest.TestCase):
    """100% offline unit tests (no Lean toolchain or GPU required)."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _write(self, name: str, text: str) -> Path:
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def test_kernel_classification_high_payoff_vs_pure_alu(self) -> None:
        alu = lean_proof.classify_kernel_for_lean_proof(PURE_ALU_PTX)
        self.assertFalse(alu["high_payoff"])
        self.assertIsNone(alu["primary_class"])
        self.assertEqual(alu["matched_classes"], [])

        splitkv = lean_proof.classify_kernel_for_lean_proof(SPLITKV_PTX)
        self.assertTrue(splitkv["high_payoff"])
        self.assertIn("complex_sync_oob", splitkv["matched_classes"])
        self.assertEqual(splitkv["recommended_kind"], "sync_safety")

        tma = lean_proof.classify_kernel_for_lean_proof(TMA_MBARRIER_PTX)
        self.assertTrue(tma["high_payoff"])
        self.assertIn("complex_sync_oob", tma["matched_classes"])

        soft = lean_proof.classify_kernel_for_lean_proof(ONLINE_SOFTMAX_PTX)
        self.assertTrue(soft["high_payoff"])
        self.assertIn("fused_fp_bound", soft["matched_classes"])
        self.assertEqual(soft["recommended_kind"], "fp_bound")

        rms = lean_proof.classify_kernel_for_lean_proof(RMSNORM_ROPE_PTX)
        self.assertTrue(rms["high_payoff"])
        self.assertIn("fused_fp_bound", rms["matched_classes"])

        router = lean_proof.classify_kernel_for_lean_proof(DISCRETE_ROUTER_PTX)
        self.assertTrue(router["high_payoff"])
        self.assertIn("discrete_exact", router["matched_classes"])
        self.assertEqual(router["recommended_kind"], "discrete_exact")

    def test_agent_tier_resolution_frontier_vs_standard(self) -> None:
        # Unidentified defaults conservatively to standard
        r0 = lean_proof.resolve_agent_tier(agent_tier="auto", env={})
        self.assertFalse(r0["ok"])
        self.assertEqual(r0["tier"], "standard")

        # Small/flash/mini models never auto-enter
        for small_model in ("gemini-2.5-flash", "gemini-flash-lite", "gpt-5-mini", "o4-mini", "llama-3-8b"):
            rs = lean_proof.resolve_agent_tier(agent_tier="auto", env={"ORCA_AGENT_MODEL": small_model})
            self.assertFalse(rs["ok"], f"{small_model} should not be frontier")
            self.assertEqual(rs["tier"], "standard")

        # Frontier models auto-qualify
        for frontier_model in ("gemini-2.5-pro", "gemini-4-neon", "gpt-5", "o3-pro", "deepseek-r1"):
            rf = lean_proof.resolve_agent_tier(agent_tier="auto", env={"ORCA_AGENT_MODEL": frontier_model})
            self.assertTrue(rf["ok"], f"{frontier_model} should be frontier")
            self.assertEqual(rf["tier"], "frontier")

        # Explicit env tier and CLI flag
        re_ok = lean_proof.resolve_agent_tier(agent_tier="auto", env={"CUDA_XRAY_AGENT_TIER": "frontier"})
        self.assertTrue(re_ok["ok"])
        cli_ok = lean_proof.resolve_agent_tier(agent_tier="frontier", env={})
        self.assertTrue(cli_ok["ok"])
        cli_no = lean_proof.resolve_agent_tier(agent_tier="unknown", env={"CUDA_XRAY_AGENT_TIER": "frontier"})
        self.assertFalse(cli_no["ok"])

    def test_gate_all_four_checks_and_receipt_graduation(self) -> None:
        ptx_router = self._write("router.ptx", DISCRETE_ROUTER_PTX)
        ptx_alu = self._write("alu.ptx", PURE_ALU_PTX)
        pick_ok = self._write("pick_ok.json", json.dumps({
            "schema": "cuda-xray-pick/1",
            "ok": True,
            "status": "PICKED",
            "winner_selected": True,
            "winner_label": "cand_v2",
        }))
        pick_fail = self._write("pick_fail.json", json.dumps({
            "schema": "cuda-xray-pick/1",
            "ok": False,
            "status": "NO_WINNER",
            "winner_selected": False,
        }))
        diff_ok = self._write("diff_ok.json", json.dumps({
            "schema": "cuda-xray-diff-receipt/3",
            "ok": True,
            "parity_passed": True,
            "bug_category": "NONE",
        }))
        diff_fail = self._write("diff_fail.json", json.dumps({
            "schema": "cuda-xray-diff-receipt/3",
            "ok": False,
            "parity_passed": False,
            "bug_category": "MISMATCH",
        }))

        with patch.object(lean_proof, "discover_lachesis_toolchain", return_value=_fake_toolchain_ok()):
            # 1. Inner loop rejected cleanly (exit 0, eligible=false, SKIP_INNER_LOOP)
            r_inner = lean_proof.evaluate_lean_proof_gate(
                ptx_path=ptx_router, entry="moe_topk_router", agent_tier="frontier"
            )
            self.assertEqual(r_inner["exit_code"], 0)
            self.assertFalse(r_inner["eligible"])
            self.assertFalse(r_inner["stage_ok"])
            self.assertEqual(r_inner["reason_code"], "SKIP_INNER_LOOP")
            self.assertEqual(r_inner["budget"]["max_attempts"], 3)
            self.assertEqual(r_inner["budget"]["max_wall_seconds"], 300)
            self.assertTrue(r_inner["budget"]["require_zero_sorry"])
            self.assertEqual(r_inner["budget"]["fallback"], "verify-sync + diff-test")

            # 2. Failed pick or diff receipt -> SKIP_INNER_LOOP
            r_bad_pick = lean_proof.evaluate_lean_proof_gate(
                ptx_path=ptx_router, pick_json=pick_fail, diff_receipt=diff_ok, agent_tier="frontier"
            )
            self.assertFalse(r_bad_pick["eligible"])
            self.assertEqual(r_bad_pick["reason_code"], "SKIP_INNER_LOOP")

            r_bad_diff = lean_proof.evaluate_lean_proof_gate(
                ptx_path=ptx_router, pick_json=pick_ok, diff_receipt=diff_fail, agent_tier="frontier"
            )
            self.assertFalse(r_bad_diff["eligible"])
            self.assertEqual(r_bad_diff["reason_code"], "SKIP_INNER_LOOP")

            # 3. Pure ALU at graduation -> SKIP_LOW_PAYOFF_KERNEL
            r_alu = lean_proof.evaluate_lean_proof_gate(
                ptx_path=ptx_alu, graduation=True, agent_tier="frontier"
            )
            self.assertEqual(r_alu["exit_code"], 0)
            self.assertFalse(r_alu["eligible"])
            self.assertTrue(r_alu["stage_ok"])
            self.assertFalse(r_alu["kernel_class_ok"])
            self.assertEqual(r_alu["reason_code"], "SKIP_LOW_PAYOFF_KERNEL")

            # 4. Weak/unidentified model -> SKIP_MODEL_TIER
            r_tier = lean_proof.evaluate_lean_proof_gate(
                ptx_path=ptx_router, graduation=True, agent_tier="auto", env={"ORCA_AGENT_MODEL": "gemini-2.5-flash"}
            )
            self.assertEqual(r_tier["exit_code"], 0)
            self.assertFalse(r_tier["eligible"])
            self.assertFalse(r_tier["agent_tier_ok"])
            self.assertEqual(r_tier["reason_code"], "SKIP_MODEL_TIER")

            # 5. All 4 checks pass via --pick-json + --diff-receipt
            r_pass = lean_proof.evaluate_lean_proof_gate(
                ptx_path=ptx_router,
                entry="moe_topk_router",
                pick_json=pick_ok,
                diff_receipt=diff_ok,
                agent_tier="auto",
                env={"ORCA_AGENT_MODEL": "gemini-4-neon"},
            )
            self.assertEqual(r_pass["exit_code"], 0)
            self.assertTrue(r_pass["eligible"])
            self.assertEqual(r_pass["reason_code"], "ELIGIBLE")
            self.assertTrue(r_pass["stage_ok"] and r_pass["kernel_class_ok"] and r_pass["agent_tier_ok"] and r_pass["toolchain_ok"])
            self.assertEqual(len(r_pass["recommended_commands"]), 2)

        # 6. Missing toolchain -> LEAN_TOOLCHAIN_NOT_FOUND (graceful, never crashes)
        with patch.object(lean_proof, "discover_lachesis_toolchain", return_value=_fake_toolchain_missing()):
            r_notool = lean_proof.evaluate_lean_proof_gate(
                ptx_path=ptx_router, graduation=True, agent_tier="frontier"
            )
            self.assertEqual(r_notool["exit_code"], 0)
            self.assertFalse(r_notool["eligible"])
            self.assertFalse(r_notool["toolchain_ok"])
            self.assertEqual(r_notool["reason_code"], "LEAN_TOOLCHAIN_NOT_FOUND")

        # 7. Missing PTX file -> exit 1
        r_miss = lean_proof.evaluate_lean_proof_gate(ptx_path=self.root / "missing.ptx", graduation=True)
        self.assertEqual(r_miss["exit_code"], 1)
        self.assertFalse(r_miss["ok"])

    def test_analyze_emits_additive_lean_proof_eligible_hint(self) -> None:
        alu_ptx = self._write("alu_hint.ptx", PURE_ALU_PTX)
        soft_ptx = self._write("soft_hint.ptx", ONLINE_SOFTMAX_PTX)

        with patch.object(analyzer, "discover_cuda_tool", return_value=None):
            res_alu = analyzer.analyze_file(alu_ptx, arch="sm_120a")
            self.assertTrue(res_alu["ok"])
            self.assertFalse(res_alu["lean_proof_eligible"]["high_payoff_kernel"])
            self.assertTrue(res_alu["lean_proof_eligible"]["graduation_only"])
            self.assertFalse(res_alu["kernels"][0]["lean_proof_eligible"]["high_payoff_kernel"])

            res_soft = analyzer.analyze_file(soft_ptx, arch="sm_120a")
            self.assertTrue(res_soft["ok"])
            self.assertTrue(res_soft["lean_proof_eligible"]["high_payoff_kernel"])
            self.assertTrue(res_soft["lean_proof_eligible"]["graduation_only"])
            self.assertEqual(res_soft["lean_proof_eligible"]["primary_class"], "fused_fp_bound")
            self.assertTrue(res_soft["lean_proof_eligible"]["gate_commands"])
            self.assertIn("lean-proof gate", res_soft["lean_proof_eligible"]["gate_commands"][0])

            out_an = self.root / "analyze_soft.json"
            rc_an, out_s, _ = _run_cli(["analyze", str(soft_ptx), "--arch", "sm_120a", "--out", str(out_an)])
            self.assertEqual(rc_an, 0, out_s)
            summ_an = json.loads(out_s)
            self.assertTrue(summ_an["lean_proof_eligible"]["high_payoff_kernel"])
            self.assertTrue(summ_an["lean_proof_eligible"]["graduation_only"])
            self.assertTrue(summ_an["kernels"][0]["lean_proof_high_payoff"])

    def test_static_escape_hatch_scanner_ignores_comments_and_catches_code(self) -> None:
        clean_with_comments = (
            "-- sorry admit axiom unsafe implemented_by\n"
            "/- outer /- nested sorry axiom -/ admit -/\n"
            "/-- doc comment mentioning sorry and unsafe -/\n"
            'def note : String := "sorry axiom admit unsafe implemented_by"\n'
            "theorem ok_thm (n : Nat) : n = n := rfl\n"
        )
        scan_clean = lean_proof.scan_lean_escape_hatches(clean_with_comments)
        self.assertFalse(scan_clean["has_sorry"])
        self.assertFalse(scan_clean["has_forbidden_escape_hatch"])
        self.assertEqual(scan_clean["sorry_count"], 0)

        with_sorry = "theorem t : True := by\n  sorry\n"
        scan_sorry = lean_proof.scan_lean_escape_hatches(with_sorry)
        self.assertTrue(scan_sorry["has_sorry"])
        self.assertFalse(scan_sorry["has_forbidden_escape_hatch"])
        self.assertEqual(scan_sorry["sorry_count"], 1)

        for keyword, snippet in (
            ("admit", "theorem t : True := by\n  admit\n"),
            ("axiom", "axiom cheat : False\n"),
            ("unsafe", "unsafe def bad : Nat := 0\n"),
            ("implemented_by", "@[implemented_by foo]\ndef bar : Nat := 0\n"),
            ("sorryAx", "theorem t : False := sorryAx False false\n"),
        ):
            sc = lean_proof.scan_lean_escape_hatches(snippet)
            self.assertTrue(sc["has_forbidden_escape_hatch"], f"missed {keyword}")
            self.assertEqual(sc["escape_hatches"][0]["kind"], keyword)

    def test_scaffold_and_circuit_breaker_attempt_and_wall_limits(self) -> None:
        ptx_tma = self._write("tma.ptx", TMA_MBARRIER_PTX)
        out_lean = self.root / "proofs" / "tma_proof.lean"

        with patch.object(lean_proof, "discover_lachesis_toolchain", return_value=_fake_toolchain_ok()):
            sc = lean_proof.scaffold_lean_proof(
                out_path=out_lean, ptx_path=ptx_tma, entry="tma_ring_gemm", kind="auto"
            )
        self.assertEqual(sc["exit_code"], 0)
        self.assertTrue(sc["ok"])
        self.assertEqual(sc["kind"], "sync_safety")
        self.assertTrue(out_lean.is_file())
        state_file = Path(sc["state_file"])
        self.assertTrue(state_file.is_file())
        state_data = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertEqual(state_data["attempts"], 0)
        self.assertEqual(state_data["max_attempts"], 3)
        self.assertEqual(state_data["max_wall_seconds"], 300.0)

        # Scaffolded file contains `sorry` -> rejected (SORRY_REMAINING, exit 2)
        c1 = lean_proof.check_lean_proof(lean_path=out_lean, state_path=state_file)
        self.assertEqual(c1["exit_code"], 2)
        self.assertEqual(c1["verdict"], "SORRY_REMAINING")
        self.assertEqual(c1["attempts_used"], 1)

        # Replace with axiom -> FORBIDDEN_ESCAPE_HATCH (exit 2), attempt 2
        out_lean.write_text("axiom fake_safe : True\n", encoding="utf-8")
        c2 = lean_proof.check_lean_proof(lean_path=out_lean, state_path=state_file)
        self.assertEqual(c2["exit_code"], 2)
        self.assertEqual(c2["verdict"], "FORBIDDEN_ESCAPE_HATCH")
        self.assertEqual(c2["attempts_used"], 2)

        # Clean syntax, mocked compile error -> COMPILE_ERROR (exit 2), attempt 3
        out_lean.write_text("theorem bad_proof : 1 = 2 := rfl\n", encoding="utf-8")
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(cmd[1:3], ["env", "lean"])
            return subprocess.CompletedProcess(cmd, 1, "", "error: type mismatch")

        with patch.object(lean_proof, "discover_lachesis_toolchain", return_value=_fake_toolchain_ok()):
            c3 = lean_proof.check_lean_proof(lean_path=out_lean, state_path=state_file, run_fn=fake_run)
        self.assertEqual(c3["exit_code"], 2)
        self.assertEqual(c3["verdict"], "COMPILE_ERROR")
        self.assertEqual(c3["attempts_used"], 3)
        self.assertEqual(len(calls), 1)

        # Attempt 4 -> LEAN_BUDGET_EXCEEDED (exit 2) WITHOUT invoking lean!
        def must_not_run(*_args, **_kwargs):
            raise AssertionError("lean must not be invoked after budget exhaustion")

        with patch.object(lean_proof, "discover_lachesis_toolchain", return_value=_fake_toolchain_ok()):
            c4 = lean_proof.check_lean_proof(lean_path=out_lean, state_path=state_file, run_fn=must_not_run)
        self.assertEqual(c4["exit_code"], 2)
        self.assertEqual(c4["verdict"], "LEAN_BUDGET_EXCEEDED")
        self.assertEqual(c4["fallback_recommendation"], "verify-sync + diff-test")

        # Wall-clock exhaustion also fails closed without invoking lean!
        wall_state = self._write("wall.state.json", json.dumps({
            "schema": lean_proof.LEAN_PROOF_STATE_SCHEMA,
            "lean_file": str(out_lean),
            "attempts": 0,
            "max_attempts": 3,
            "started_at": 1000.0,
            "max_wall_seconds": 300.0,
            "history": [],
        }))
        with patch.object(lean_proof, "discover_lachesis_toolchain", return_value=_fake_toolchain_ok()):
            cw = lean_proof.check_lean_proof(
                lean_path=out_lean,
                state_path=wall_state,
                now_fn=lambda: 1305.0,
                run_fn=must_not_run,
            )
        self.assertEqual(cw["exit_code"], 2)
        self.assertEqual(cw["verdict"], "LEAN_BUDGET_EXCEEDED")

    def test_check_graceful_missing_toolchain_and_cli_roundtrip(self) -> None:
        clean_lean = self._write("clean.lean", "theorem t : 1 + 1 = 2 := rfl\n")
        ptx_soft = self._write("soft.ptx", ONLINE_SOFTMAX_PTX)
        gate_out = self.root / "gate.json"
        chk_out = self.root / "check.json"

        with patch.object(lean_proof, "discover_lachesis_toolchain", return_value=_fake_toolchain_missing()):
            rc_g, out_g, _ = _run_cli([
                "lean-proof", "gate",
                "--ptx", str(ptx_soft), "--entry", "online_softmax_kernel",
                "--graduation", "--agent-tier", "frontier",
                "--out", str(gate_out),
            ])
            self.assertEqual(rc_g, 0, out_g)
            g_summ = json.loads(out_g)
            self.assertFalse(g_summ["eligible"])
            self.assertEqual(g_summ["reason_code"], "LEAN_TOOLCHAIN_NOT_FOUND")
            self.assertTrue(gate_out.is_file())

            rc_c, out_c, _ = _run_cli([
                "lean-proof", "check",
                "--lean", str(clean_lean),
                "--out", str(chk_out),
            ])
            self.assertEqual(rc_c, 1, out_c)
            c_summ = json.loads(out_c)
            self.assertEqual(c_summ["verdict"], "LEAN_TOOLCHAIN_NOT_FOUND")
            self.assertTrue(chk_out.is_file())


@unittest.skipUnless(
    LACHESIS_SM120_ROOT.is_dir()
    and (LACHESIS_SM120_ROOT / ".lake" / "build" / "lib" / "lean" / "Lachesis.olean").is_file(),
    "Pre-built Lachesis .olean cache not present on this host",
)
class TestLeanProofLiveCPU(unittest.TestCase):
    """Live 100% CPU-only E2E verification against the read-only pre-built Lachesis .olean cache."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_live_gate_on_real_production_ptx_kernels(self) -> None:
        # 1. Real MoE router (fi-routing-dsv3.ptx) -> discrete_exact, ELIGIBLE at graduation on frontier
        router_ptx = LACHESIS_KERNELS_DIR / "fi-routing-dsv3.ptx"
        if router_ptx.is_file():
            r_router = lean_proof.evaluate_lean_proof_gate(
                ptx_path=router_ptx,
                graduation=True,
                agent_tier="frontier",
                lachesis_root=LACHESIS_SM120_ROOT,
            )
            self.assertEqual(r_router["exit_code"], 0)
            self.assertTrue(r_router["eligible"], r_router)
            self.assertIn("discrete_exact", r_router["checks"]["kernel_class"]["matched_classes"])

        # 2. Real FlashAttention TMA+mbarrier+online softmax (fa4-1cta.ptx) -> complex_sync_oob + fused_fp_bound
        fa4_ptx = LACHESIS_KERNELS_DIR / "fa4-1cta.ptx"
        if fa4_ptx.is_file():
            r_fa4 = lean_proof.evaluate_lean_proof_gate(
                ptx_path=fa4_ptx,
                graduation=True,
                agent_tier="frontier",
                lachesis_root=LACHESIS_SM120_ROOT,
            )
            self.assertEqual(r_fa4["exit_code"], 0)
            self.assertTrue(r_fa4["eligible"], r_fa4)
            matched = r_fa4["checks"]["kernel_class"]["matched_classes"]
            self.assertIn("complex_sync_oob", matched)
            self.assertIn("fused_fp_bound", matched)

        # 3. Real RMSNorm (basalt_row_norm.sm_120a.ptx) -> fused_fp_bound
        norm_ptx = EVAL_PTX_DIR / "basalt_row_norm.sm_120a.ptx"
        if norm_ptx.is_file():
            r_norm = lean_proof.evaluate_lean_proof_gate(
                ptx_path=norm_ptx,
                entry="rms_norm_rows_kernel",
                graduation=True,
                agent_tier="frontier",
                lachesis_root=LACHESIS_SM120_ROOT,
            )
            self.assertEqual(r_norm["exit_code"], 0, r_norm)
            self.assertTrue(r_norm["eligible"], r_norm)
            self.assertIn("fused_fp_bound", r_norm["checks"]["kernel_class"]["matched_classes"])

        # 4. Real pure-ALU kernel (cuda_xray_runner.sm_120a.ptx) -> SKIP_LOW_PAYOFF_KERNEL
        runner_ptx = EVAL_PTX_DIR / "cuda_xray_runner.sm_120a.ptx"
        if runner_ptx.is_file():
            r_alu = lean_proof.evaluate_lean_proof_gate(
                ptx_path=runner_ptx,
                entry="example_axpy_base",
                graduation=True,
                agent_tier="frontier",
                lachesis_root=LACHESIS_SM120_ROOT,
            )
            self.assertEqual(r_alu["exit_code"], 0, r_alu)
            self.assertTrue(r_alu["ok"])
            self.assertFalse(r_alu["eligible"])
            self.assertEqual(r_alu["reason_code"], "SKIP_LOW_PAYOFF_KERNEL")

    def test_live_scaffold_check_proved_sorry_escape_hatch_and_budget(self) -> None:
        ptx_path = self.root / "online_softmax.ptx"
        ptx_path.write_text(ONLINE_SOFTMAX_PTX, encoding="utf-8")
        proof_file = self.root / "softmax_proof.lean"
        state_file = self.root / "softmax_proof.state.json"

        # Step 1: Scaffold via CLI
        rc_sc, out_sc, _ = _run_cli([
            "lean-proof", "scaffold",
            "--ptx", str(ptx_path),
            "--entry", "online_softmax_kernel",
            "--kind", "auto",
            "--out", str(proof_file),
            "--state-out", str(state_file),
            "--lachesis-root", str(LACHESIS_SM120_ROOT),
        ])
        self.assertEqual(rc_sc, 0, out_sc)
        sc_data = json.loads(out_sc)
        self.assertEqual(sc_data["kind"], "fp_bound")
        self.assertIn("Model.Approx", sc_data["imports"])

        # Step 2: Check scaffolded file containing `sorry` -> SORRY_REMAINING (exit 2)
        rc_s, out_s, _ = _run_cli([
            "lean-proof", "check",
            "--lean", str(proof_file),
            "--state", str(state_file),
            "--lachesis-root", str(LACHESIS_SM120_ROOT),
        ])
        self.assertEqual(rc_s, 2, out_s)
        d_s = json.loads(out_s)
        self.assertEqual(d_s["verdict"], "SORRY_REMAINING")
        self.assertEqual(d_s["sorry_count"], 1)
        self.assertEqual(d_s["attempts_used"], 1)

        # Step 3: Sneak in `axiom` / `admit` -> FORBIDDEN_ESCAPE_HATCH (exit 2)
        original_text = proof_file.read_text(encoding="utf-8")
        proof_file.write_text(
            original_text.replace("sorry", "admit") + "\naxiom sneak_cheat : False\n",
            encoding="utf-8",
        )
        rc_a, out_a, _ = _run_cli([
            "lean-proof", "check",
            "--lean", str(proof_file),
            "--state", str(state_file),
            "--lachesis-root", str(LACHESIS_SM120_ROOT),
        ])
        self.assertEqual(rc_a, 2, out_a)
        d_a = json.loads(out_a)
        self.assertEqual(d_a["verdict"], "FORBIDDEN_ESCAPE_HATCH")
        self.assertEqual(d_a["attempts_used"], 2)

        # Step 4: Replace `sorry` with real zero-sorry Lean 4 proof -> PROVED (exit 0)!
        real_proof = (
            "  calc errAcc + eps ≤ n * eps + eps := Nat.add_le_add_right h_step eps\n"
            "    _ = (n + 1) * eps := by rw [Nat.add_mul, Nat.one_mul]"
        )
        proof_file.write_text(original_text.replace("  sorry", real_proof), encoding="utf-8")
        receipt_out = self.root / "proved_receipt.json"
        rc_ok, out_ok, _ = _run_cli([
            "lean-proof", "check",
            "--lean", str(proof_file),
            "--state", str(state_file),
            "--lachesis-root", str(LACHESIS_SM120_ROOT),
            "--out", str(receipt_out),
        ])
        self.assertEqual(rc_ok, 0, out_ok)
        d_ok = json.loads(receipt_out.read_text(encoding="utf-8"))
        self.assertTrue(d_ok["ok"])
        self.assertEqual(d_ok["verdict"], "PROVED")
        self.assertEqual(d_ok["sorry_count"], 0)
        self.assertEqual(d_ok["attempts_used"], 3)
        self.assertGreater(d_ok["elapsed_s"], 0.0)
        self.assertLess(d_ok["elapsed_s"], 60.0)

        # Step 5: 4th check on exhausted 3-attempt budget -> LEAN_BUDGET_EXCEEDED (exit 2)
        rc_b, out_b, _ = _run_cli([
            "lean-proof", "check",
            "--lean", str(proof_file),
            "--state", str(state_file),
            "--lachesis-root", str(LACHESIS_SM120_ROOT),
        ])
        self.assertEqual(rc_b, 2, out_b)
        d_b = json.loads(out_b)
        self.assertEqual(d_b["verdict"], "LEAN_BUDGET_EXCEEDED")
        self.assertEqual(d_b["fallback_recommendation"], "verify-sync + diff-test")


if __name__ == "__main__":
    unittest.main()
