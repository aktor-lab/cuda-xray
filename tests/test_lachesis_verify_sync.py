"""Offline CPU-only unit and integration tests for Lachesis + evtchk verify-sync pre-gate.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero GPU execution.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import cli, lachesis


REPO_ROOT = Path(__file__).resolve().parent.parent
UNPATCHED_EVTCHK = Path("/scratch/lachesis-eval/Lachesis/Lachesis/.lake/build/bin/evtchk")
PATCHED_EVTCHK = Path("/scratch/lachesis-sm120-patch/Lachesis/.lake/build/bin/evtchk")
EVAL_PTX_DIR = Path("/scratch/lachesis-eval/ptx")


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


SAMPLE_MULTI_ENTRY_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.global .align 4 .u32 g_flag;

/* Block comment with misleading braces { .entry fake() { } } */
// Line comment with brace {

.func (.param .b32 func_retval0) helper_leaf (.param .b32 a)
{
    .reg .b32 %r<2>;
    ld.param.u32 %r1, [a];
    st.param.b32 [func_retval0+0], %r1;
    ret;
}

.func (.param .b32 func_retval0) helper_mid (.param .b32 a)
{
    .reg .b32 %r<2>;
    {
        .param .b32 param0;
        .param .b32 retval0;
        call.uni (retval0), helper_leaf, (param0);
    }
    ret;
}

.func helper_unused ()
{
    ret;
}

.visible .entry _ZN4demo10kern_alphaEPf(
    .param .u64 _param_0
)
.reqntid 128, 1, 1
{
    .reg .b32 %r<4>;
    {
        .param .b32 param0;
        .param .b32 retval0;
        call.uni (retval0), helper_mid, (param0);
    }
    ret;
}

.visible .entry _ZN4demo9kern_betaEPf(
    .param .u64 _param_0
)
{
    .reg .b32 %r<4>;
    ret;
}
"""

SAMPLE_BLACKWELL_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry bw_test(
    .param .u64 p0
)
{
    .reg .pred %p<4>;
    .reg .b16 %rs<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p0];
    ld.global.nc.L1::no_allocate.v4.u32 {%r1,%r2,%r3,%r4}, [%rd1];
    bar.red.or.pred %p2, 0, %p1;
    bar.red.popc.u32 %r15, 0, !%p1;
    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%r10,%r11,%r12,%r13}, {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%r10,%r11,%r12,%r13}, {%r7}, {%rs1,%rs1}, {%r8}, {%rs1,%rs1};
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%r10,%r11,%r12,%r13}, {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%r10,%r11,%r12,%r13}, {%r7}, {%rs1,%rs1}, {%r8}, {%rs1,%rs1};
    mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%r10,%r11,%r12,%r13}, {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%r10,%r11,%r12,%r13};
    ret;
}
"""


class TestLachesisUnitOffline(unittest.TestCase):
    """100% offline unit tests (run even when evtchk is not installed)."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_ptx_entry_listing_and_slicing_with_transitive_funcs(self) -> None:
        entries = lachesis.list_ptx_entries(SAMPLE_MULTI_ENTRY_PTX)
        self.assertEqual(entries, ["_ZN4demo10kern_alphaEPf", "_ZN4demo9kern_betaEPf"])

        # Omitting --entry on multi-entry module fails closed
        multi = lachesis.slice_ptx_entry(SAMPLE_MULTI_ENTRY_PTX, entry=None)
        self.assertFalse(multi["ok"])
        self.assertEqual(multi["code"], "MULTIPLE_ENTRIES")
        self.assertEqual(multi["available_entries"], entries)

        # Unambiguous substring selects kern_alpha and includes transitive helpers only
        sl = lachesis.slice_ptx_entry(SAMPLE_MULTI_ENTRY_PTX, entry="kern_alpha")
        self.assertTrue(sl["ok"], sl)
        self.assertEqual(sl["entry"], "_ZN4demo10kern_alphaEPf")
        self.assertEqual(sorted(sl["included_funcs"]), ["helper_leaf", "helper_mid"])
        self.assertIn(".version 8.7", sl["ptx"])
        self.assertIn(".global .align 4 .u32 g_flag;", sl["ptx"])
        self.assertIn("helper_mid", sl["ptx"])
        self.assertIn("helper_leaf", sl["ptx"])
        self.assertNotIn("helper_unused", sl["ptx"])
        self.assertNotIn("kern_beta", sl["ptx"])

        # kern_beta calls no helpers -> zero funcs included
        sl_b = lachesis.slice_ptx_entry(SAMPLE_MULTI_ENTRY_PTX, entry="_ZN4demo9kern_betaEPf")
        self.assertTrue(sl_b["ok"])
        self.assertEqual(sl_b["included_funcs"], [])
        self.assertNotIn("helper_mid", sl_b["ptx"])

        # Ambiguous substring fails closed
        amb = lachesis.slice_ptx_entry(SAMPLE_MULTI_ENTRY_PTX, entry="kern_")
        self.assertFalse(amb["ok"])
        self.assertEqual(amb["code"], "AMBIGUOUS_ENTRY")

        # Missing entry fails closed
        miss = lachesis.slice_ptx_entry(SAMPLE_MULTI_ENTRY_PTX, entry="does_not_exist")
        self.assertFalse(miss["ok"])
        self.assertEqual(miss["code"], "ENTRY_NOT_FOUND")

    def test_blackwell_normalization_pass_preserves_dependencies_and_receipts(self) -> None:
        norm_ptx, meta = lachesis.normalize_blackwell_ptx(SAMPLE_BLACKWELL_PTX)
        self.assertTrue(meta["shims_applied"])
        self.assertEqual(meta["stripped_cache_hints"], {"L1::no_allocate": 1})
        self.assertEqual(meta["bar_red_count"], 2)
        self.assertEqual(meta["bar_red_mode"], "shim_bar_sync_dep")
        self.assertEqual(meta["block_scaled_mma_count"], 2)
        self.assertEqual(meta["int8_mma_count"], 1)
        self.assertEqual(meta["opaque_mma_count"], 3)

        non_comment = "\n".join(
            ln for ln in norm_ptx.splitlines() if not ln.lstrip().startswith("//")
        )
        self.assertNotIn(".L1::no_allocate", non_comment)
        self.assertNotIn("bar.red.", non_comment)
        self.assertNotIn("mma.sync.aligned.kind::", non_comment)
        self.assertNotIn("mma.sync.aligned.m16n8k32", non_comment)
        self.assertIn("bar.sync 0;", non_comment)
        self.assertIn("or.pred %p2, %p1, %p1;", non_comment)
        self.assertIn("selp.u32 %r15, 0, 1, %p1;", non_comment)
        self.assertIn("xor.b32 %r10, %r10, %r1;", non_comment)

    def test_evtchk_output_parsers_and_strict_bra_uni(self) -> None:
        p_ok = lachesis.parse_evtchk_ptx_output(
            "DECODED\tk.ptx\t-\twarning: 3 guarded bra.uni read as bra (D-UNI)\t"
            "warning: 12 floating-point add, sub or mul without a rounding modifier read as unfused .rn"
        )
        self.assertEqual(p_ok["status"], "DECODED")
        self.assertEqual(p_ok["warning_counts"]["guarded_bra_uni"], 3)
        self.assertEqual(p_ok["warning_counts"]["unfused_float"], 12)

        p_ref = lachesis.parse_evtchk_ptx_output(
            "REFUSED\tk.ptx\t-\trefused: bar.red / barrier.red (S:26675)"
        )
        self.assertEqual(p_ref["status"], "REFUSED")
        self.assertIn("bar.red", p_ref["refusal_reason"])

        lit_bad = lachesis.parse_evtchk_litmus_output(
            "MISS\tt.litmus\tforbidden,program clean\t"
            "bad [race, leftover], outcome admitted, search stopped at the witness\t"
            "execs 1\tprograms 1\t62 ms\tchecked\toutcome checked 10 ms, race checked 10 ms\t"
            "race thread 0 instruction 0 (st) / thread 1 instruction 4 (ld)"
        )
        self.assertEqual(lit_bad["verdict"], "bad")
        self.assertEqual(lit_bad["faults"], ["race", "leftover"])
        self.assertEqual(lit_bad["checked_status"], "checked")
        self.assertEqual(lit_bad["race_witness"], "thread 0 instruction 0 (st) / thread 1 instruction 4 (ld)")
        self.assertEqual(lit_bad["execs"], 1)
        self.assertEqual(lit_bad["evtchk_ms"], 62)

        lit_audit = lachesis.parse_evtchk_litmus_output(
            "AUDIT\tt.litmus\tprograms 2\tcandidates 10\tagreed 10\tdisagreements 0\tgap none\t45 ms",
            audit=True,
        )
        self.assertEqual(lit_audit["verdict"], "clean")
        self.assertEqual(lit_audit["audit"]["disagreements"], 0)
        self.assertEqual(lit_audit["evtchk_ms"], 45)

    def test_evtchk_not_found_graceful_handling_and_zero_mutation(self) -> None:
        ptx_file = self.root / "sample.ptx"
        ptx_file.write_text(SAMPLE_MULTI_ENTRY_PTX, encoding="utf-8")
        orig_sha = hashlib.sha256(ptx_file.read_bytes()).hexdigest()

        # Explicit missing binary -> structured EVTCHK_NOT_FOUND, exit 1
        rc, out, _ = _run_cli([
            "verify-sync", "--ptx", str(ptx_file), "--entry", "kern_alpha",
            "--evtchk-bin", str(self.root / "no_such_evtchk"),
        ])
        self.assertEqual(rc, 1)
        data = json.loads(out)
        self.assertFalse(data["ok"])
        self.assertEqual(data["code"], lachesis.EVTCHK_NOT_FOUND_CODE)
        self.assertEqual(data["verification_scope"], "sync_and_decode_only")
        self.assertFalse(data["numerical_equivalence_verified"])

        # Auto-discovery missing everywhere -> structured EVTCHK_NOT_FOUND, exit 1
        with patch.object(lachesis, "DEFAULT_EVTCHK_CANDIDATES", ()):
            res = lachesis.verify_litmus_sync(
                template="cta-barsync",
                env={"PATH": ""},
            )
        self.assertEqual(res["exit_code"], 1)
        self.assertEqual(res["code"], lachesis.EVTCHK_NOT_FOUND_CODE)

        # --list-templates and --list-entries still succeed without evtchk
        rc_lt, out_lt, _ = _run_cli(["verify-sync", "--list-templates"])
        self.assertEqual(rc_lt, 0)
        lt = json.loads(out_lt)
        self.assertEqual(lt["template_count"], 4)
        self.assertEqual(
            {t["name"] for t in lt["templates"]},
            {"cta-barsync", "cpasync-ring", "tma-mbarrier-ring", "splitkv-cross-cta"},
        )

        rc_le, out_le, _ = _run_cli(["verify-sync", "--ptx", str(ptx_file), "--list-entries"])
        self.assertEqual(rc_le, 0)
        self.assertEqual(json.loads(out_le)["entries"], ["_ZN4demo10kern_alphaEPf", "_ZN4demo9kern_betaEPf"])

        # User PTX file was never modified
        self.assertEqual(hashlib.sha256(ptx_file.read_bytes()).hexdigest(), orig_sha)

    def test_mocked_evtchk_enforces_cpu_only_env_and_strict_bra_uni(self) -> None:
        ptx_file = self.root / "sample.ptx"
        ptx_file.write_text(SAMPLE_MULTI_ENTRY_PTX, encoding="utf-8")
        fake_bin = self.root / "fake_evtchk"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)

        seen_envs: list[dict[str, str]] = []

        def fake_run(cmd, **kwargs):
            seen_envs.append(dict(kwargs.get("env") or {}))
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout="DECODED\tk.ptx\t-\twarning: 2 guarded bra.uni read as bra\n",
                stderr="",
            )

        r_ok = lachesis.verify_ptx_sync(
            ptx_path=ptx_file, entry="kern_alpha", evtchk_bin=fake_bin, run_fn=fake_run
        )
        self.assertTrue(r_ok["ok"])
        self.assertEqual(r_ok["exit_code"], 0)
        self.assertEqual(seen_envs[-1].get("CUDA_VISIBLE_DEVICES"), "")

        r_strict = lachesis.verify_ptx_sync(
            ptx_path=ptx_file, entry="kern_alpha", strict_bra_uni=True, evtchk_bin=fake_bin, run_fn=fake_run
        )
        self.assertFalse(r_strict["ok"])
        self.assertEqual(r_strict["exit_code"], 2)
        self.assertEqual(r_strict["code"], "STRICT_BRA_UNI_VIOLATION")

    def test_cli_alias_out_summary_and_params_json(self) -> None:
        out_file = self.root / "sync_report.json"
        rc, out, _ = _run_cli(["lachesis-check", "--list-templates", "--out", str(out_file)])
        self.assertEqual(rc, 0)
        summ = json.loads(out)
        self.assertTrue(summ["ok"])
        self.assertEqual(summ["out"], str(out_file))
        self.assertTrue(out_file.is_file())
        self.assertEqual(json.loads(out_file.read_text(encoding="utf-8"))["template_count"], 4)

        # Invalid template param fails with exit 1
        fake_bin = self.root / "fake_evtchk"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        rc_bad, out_bad, _ = _run_cli([
            "verify-sync", "--template", "cta-barsync",
            "--param", "unknown_key=1", "--evtchk-bin", str(fake_bin),
        ])
        self.assertEqual(rc_bad, 1)
        self.assertEqual(json.loads(out_bad)["code"], "INVALID_TEMPLATE_PARAM")

    def test_skill_md_budget_and_lachesis_reference_doc(self) -> None:
        skill_path = REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md"
        raw = skill_path.read_bytes()
        self.assertLess(len(raw), 12000, f"SKILL.md is {len(raw)} bytes (>= 12000)")
        text = raw.decode("utf-8")
        self.assertIn("references/LACHESIS.md", text)
        self.assertIn("verify-sync", text)
        ref_path = REPO_ROOT / "skills" / "cuda-xray" / "references" / "LACHESIS.md"
        self.assertTrue(ref_path.is_file())
        ref_text = ref_path.read_text(encoding="utf-8")
        self.assertIn("diff-test", ref_text)
        self.assertIn("tma-mbarrier-ring", ref_text)


class TestLachesisLiveCpuIntegration(unittest.TestCase):
    """Live CPU-only integration tests against local evtchk binary (skipped if absent)."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        cls.evtchk_bin, cls.evtchk_src = lachesis.discover_evtchk()

    def setUp(self) -> None:
        if not self.evtchk_bin:
            self.skipTest("Lachesis evtchk binary not installed in this environment")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_all_four_litmus_templates_clean_and_buggy_twins(self) -> None:
        # 1. cta-barsync
        r_clean = lachesis.verify_litmus_sync(template="cta-barsync", evtchk_bin=self.evtchk_bin)
        self.assertTrue(r_clean["ok"], r_clean)
        self.assertEqual(r_clean["exit_code"], 0)
        self.assertEqual(r_clean["verdict"], "clean")

        r_bug = lachesis.verify_litmus_sync(
            template="cta-barsync", params={"barrier": False}, evtchk_bin=self.evtchk_bin
        )
        self.assertFalse(r_bug["ok"])
        self.assertEqual(r_bug["exit_code"], 2)
        self.assertEqual(r_bug["verdict"], "bad")
        self.assertIn("race", r_bug["faults"])
        self.assertEqual(r_bug["checked_status"], "checked")
        self.assertTrue(r_bug["race_witness"])

        # 2. cpasync-ring (2-stage + 3-stage clean, off-by-one + no-warp-sync buggy)
        r_cp_clean = lachesis.verify_litmus_sync(
            template="cpasync-ring", params={"stages": 2, "wait_group": 1}, evtchk_bin=self.evtchk_bin
        )
        self.assertTrue(r_cp_clean["ok"], r_cp_clean)
        self.assertEqual(r_cp_clean["verdict"], "clean")

        r_cp_bug = lachesis.verify_litmus_sync(
            template="cpasync-ring", params={"stages": 2, "wait_group": 2}, evtchk_bin=self.evtchk_bin
        )
        self.assertFalse(r_cp_bug["ok"])
        self.assertEqual(r_cp_bug["exit_code"], 2)
        self.assertIn("race", r_cp_bug["faults"])
        self.assertEqual(r_cp_bug["checked_status"], "checked")
        self.assertIn("cpAsync", r_cp_bug["race_witness"] or "")

        # 3. tma-mbarrier-ring (clean vs parity flip, missing expect_tx, wrong expect_tx hang, no init barrier)
        r_tma_clean = lachesis.verify_litmus_sync(
            template="tma-mbarrier-ring", evtchk_bin=self.evtchk_bin, check_s=3
        )
        self.assertTrue(r_tma_clean["ok"], r_tma_clean)
        self.assertEqual(r_tma_clean["verdict"], "clean")

        r_tma_parity = lachesis.verify_litmus_sync(
            template="tma-mbarrier-ring", params={"consumer_parity": 1}, evtchk_bin=self.evtchk_bin, check_s=3
        )
        self.assertFalse(r_tma_parity["ok"])
        self.assertEqual(r_tma_parity["exit_code"], 2)
        self.assertIn("race", r_tma_parity["faults"])
        self.assertIn("cpBulk", r_tma_parity["race_witness"] or "")

        r_tma_hang = lachesis.verify_litmus_sync(
            template="tma-mbarrier-ring", params={"expect_tx_bytes": 32}, evtchk_bin=self.evtchk_bin, check_s=2
        )
        self.assertFalse(r_tma_hang["ok"])
        self.assertEqual(r_tma_hang["exit_code"], 2)
        self.assertIn("hang", r_tma_hang["faults"])

        # 4. splitkv-cross-cta (gl + before_fence clean vs cta + racy_early buggy)
        r_skv_clean = lachesis.verify_litmus_sync(
            template="splitkv-cross-cta",
            params={"fence_scope": "gl", "reset_order": "before_fence"},
            evtchk_bin=self.evtchk_bin,
        )
        self.assertTrue(r_skv_clean["ok"], r_skv_clean)
        self.assertEqual(r_skv_clean["verdict"], "clean")

        r_skv_bug = lachesis.verify_litmus_sync(
            template="splitkv-cross-cta", params={"fence_scope": "cta"}, evtchk_bin=self.evtchk_bin
        )
        self.assertFalse(r_skv_bug["ok"])
        self.assertEqual(r_skv_bug["exit_code"], 2)
        self.assertIn("race", r_skv_bug["faults"])
        self.assertEqual(r_skv_bug["checked_status"], "checked")
        self.assertTrue(r_skv_bug["race_witness"])

    def test_blackwell_ptx_fixture_native_and_shimmed_decode(self) -> None:
        bw_file = self.root / "bw_fixture.ptx"
        bw_file.write_text(SAMPLE_BLACKWELL_PTX, encoding="utf-8")

        # Unpatched evtchk + --allow-blackwell-shims decodes cleanly with full receipt transparency
        if UNPATCHED_EVTCHK.is_file():
            r_raw = lachesis.verify_ptx_sync(
                ptx_path=bw_file, allow_blackwell_shims=False, evtchk_bin=UNPATCHED_EVTCHK
            )
            self.assertFalse(r_raw["ok"])
            self.assertEqual(r_raw["exit_code"], 2)
            self.assertIn("hint", r_raw)

            r_shim = lachesis.verify_ptx_sync(
                ptx_path=bw_file, allow_blackwell_shims=True, evtchk_bin=UNPATCHED_EVTCHK
            )
            self.assertTrue(r_shim["ok"], r_shim)
            self.assertEqual(r_shim["status"], "DECODED")
            self.assertTrue(r_shim["shims_applied"])
            self.assertEqual(r_shim["opaque_mma_count"], 3)
            self.assertEqual(r_shim["stripped_cache_hints"], {"L1::no_allocate": 1})
            self.assertEqual(r_shim["bar_red_mode"], "shim_bar_sync_dep")
            self.assertFalse(r_shim["numerical_equivalence_verified"])

        # Patched SM120 evtchk decodes natively without Python shims
        if PATCHED_EVTCHK.is_file():
            r_nat = lachesis.verify_ptx_sync(
                ptx_path=bw_file, allow_blackwell_shims=False, evtchk_bin=PATCHED_EVTCHK
            )
            self.assertTrue(r_nat["ok"], r_nat)
            self.assertEqual(r_nat["status"], "DECODED")
            self.assertFalse(r_nat["shims_applied"])
            self.assertEqual(r_nat["opaque_mma_count"], 3)
            self.assertEqual(r_nat["bar_red_mode"], "native_havoc")
            self.assertEqual(r_nat["verification_scope"], "sync_and_decode_only")
            self.assertFalse(r_nat["numerical_equivalence_verified"])

    def test_real_blackwell_kernels_from_eval_corpus(self) -> None:
        if not EVAL_PTX_DIR.is_dir():
            self.skipTest("Local /scratch/lachesis-eval/ptx corpus not present")
        targets = [
            ("basalt_fp8_gemm.sm_120a.ptx", "11gemm_kernelILb0EEEv"),
            ("basalt_fp4_dense.sm_120a.ptx", "6kernelILb0ELb0ELb0EEEv"),
            ("basalt_mla.sm_120a.ptx", "13attend_kernelINS2_6RowF32ELi8EEEv"),
            ("tf_fitq_dec.sm_120a.ptx", "tf_fitq_dec_t3_1("),
            ("tf_staged_gemv.sm_120a.ptx", None),
        ]
        for fname, entry in targets:
            ptx_p = EVAL_PTX_DIR / fname
            if not ptx_p.is_file():
                continue
            if PATCHED_EVTCHK.is_file():
                res = lachesis.verify_ptx_sync(
                    ptx_path=ptx_p, entry=entry, allow_blackwell_shims=False, evtchk_bin=PATCHED_EVTCHK
                )
                self.assertTrue(res["ok"], f"Native decode failed for {fname}: {res}")
                self.assertEqual(res["status"], "DECODED")
            if UNPATCHED_EVTCHK.is_file():
                res_s = lachesis.verify_ptx_sync(
                    ptx_path=ptx_p, entry=entry, allow_blackwell_shims=True, evtchk_bin=UNPATCHED_EVTCHK
                )
                self.assertTrue(res_s["ok"], f"Shimmed decode failed for {fname}: {res_s}")
                self.assertEqual(res_s["status"], "DECODED")

    def test_cu_compile_and_litmus_audit_cpu_only(self) -> None:
        # 1. --litmus + --audit round-trip via --emit-litmus
        emitted = self.root / "emitted_splitkv.litmus"
        rc_emit, out_emit, _ = _run_cli([
            "verify-sync", "--template", "splitkv-cross-cta",
            "--param", "fence_scope=gl",
            "--emit-litmus", str(emitted),
            "--evtchk-bin", str(self.evtchk_bin),
        ])
        self.assertEqual(rc_emit, 0, out_emit)
        self.assertTrue(emitted.is_file())

        rc_aud, out_aud, _ = _run_cli([
            "verify-sync", "--litmus", str(emitted), "--audit",
            "--evtchk-bin", str(self.evtchk_bin),
        ])
        self.assertEqual(rc_aud, 0, out_aud)
        aud_data = json.loads(out_aud)
        self.assertTrue(aud_data["ok"])
        self.assertEqual(aud_data["audit"]["disagreements"], 0)

        # 2. CPU-only --cu compilation + single-entry decode (skipped if nvcc absent)
        from cuda_xray.toolchain import discover_cuda_tool
        if not discover_cuda_tool("nvcc"):
            self.skipTest("nvcc not installed")
        runner_cu = REPO_ROOT / "src" / "cuda_xray" / "native" / "cuda_xray_runner.cu"
        rc_cu, out_cu, _ = _run_cli([
            "verify-sync", "--cu", str(runner_cu), "--arch", "sm_120a",
            "--entry", "example_axpy_vec4", "--evtchk-bin", str(self.evtchk_bin),
        ])
        self.assertEqual(rc_cu, 0, out_cu)
        cu_data = json.loads(out_cu)
        self.assertTrue(cu_data["ok"])
        self.assertEqual(cu_data["status"], "DECODED")
        self.assertEqual(cu_data["entry"], "example_axpy_vec4")
        self.assertEqual(cu_data["compile"]["arch"], "sm_120a")


if __name__ == "__main__":
    unittest.main()
