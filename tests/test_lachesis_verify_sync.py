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

from cuda_xray import analyzer, cli, lachesis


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
        self.assertEqual(lt["template_count"], 5)
        self.assertEqual(
            {t["name"] for t in lt["templates"]},
            {"cta-barsync", "cpasync-ring", "tma-mbarrier-ring", "splitkv-cross-cta", "atomic-global-reduce"},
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
        self.assertEqual(json.loads(out_file.read_text(encoding="utf-8"))["template_count"], 5)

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
        self.assertIn("--from-ptx", text)
        self.assertIn("verify_sync_gate", text)
        ref_path = REPO_ROOT / "skills" / "cuda-xray" / "references" / "LACHESIS.md"
        self.assertTrue(ref_path.is_file())
        ref_text = ref_path.read_text(encoding="utf-8")
        self.assertIn("diff-test", ref_text)
        self.assertIn("tma-mbarrier-ring", ref_text)
        self.assertIn("--from-ptx", ref_text)
        self.assertIn("heuristic_ptx_pattern_to_litmus", ref_text)

    def test_analyze_pure_alu_kernel_emits_applicable_false(self) -> None:
        pure_alu_ptx = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry pure_axpy(
    .param .u64 a,
    .param .u64 b
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.global.b32 %r1, [%rd1];
    fma.rn.f32 %r2, %r1, 0f40000000, %r1;
    st.global.b32 [%rd2], %r2;
    bra.uni $L__END;
$L__END:
    ret;
}
"""
        ptx_path = self.root / "pure_alu.ptx"
        ptx_path.write_text(pure_alu_ptx, encoding="utf-8")
        res = analyzer.analyze_file(
            ptx_path,
            arch="sm_120a",
            ptxas_path="/nonexistent/ptxas",
            cuobjdump_path="/nonexistent/cuobjdump",
        )
        self.assertTrue(res["ok"], res)
        self.assertFalse(res["verify_sync_applicable"])
        self.assertFalse(res["verify_sync_gate"]["applicable"])
        self.assertIn("pure ALU", res["verify_sync_gate"]["reason"])
        self.assertEqual(res["verify_sync_gate"]["detected_primitives"], [])
        self.assertEqual(res["verify_sync_gate"]["recommended_templates"], [])
        self.assertEqual(res["verify_sync_gate"]["recommended_commands"], [])
        k0 = res["kernels"][0]
        self.assertFalse(k0["verify_sync_applicable"])
        self.assertFalse(k0["verify_sync_gate"]["applicable"])
        self.assertEqual(k0["verify_sync_gate"]["primitive_counts"].get("unguarded_bra_uni"), 1)

        # Guarded bra.uni MUST trigger applicable: true with --strict-bra-uni recommendation
        guarded_ptx = pure_alu_ptx.replace("bra.uni $L__END;", "@%p1 bra.uni $L__END;")
        g_path = self.root / "guarded_bra.ptx"
        g_path.write_text(guarded_ptx, encoding="utf-8")
        res_g = analyzer.analyze_file(
            g_path,
            arch="sm_120a",
            ptxas_path="/nonexistent/ptxas",
            cuobjdump_path="/nonexistent/cuobjdump",
        )
        self.assertTrue(res_g["verify_sync_applicable"])
        self.assertIn("bra.uni", res_g["verify_sync_gate"]["detected_primitives"])
        self.assertTrue(
            any("--from-ptx" in c and "--strict-bra-uni" in c for c in res_g["verify_sync_gate"]["recommended_commands"])
        )

    def test_extract_litmus_params_all_four_patterns_and_override_refusal(self) -> None:
        # 1. cp.async 2-stage kernel (clean wait_group 1 vs mutated wait_group 2)
        cp_ptx = """\
.version 8.7
.target sm_120a
.address_size 64
.visible .entry cp2_kern(.param .u64 p0) {
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    cp.async.cg.shared.global [%r1], [%rd1], 16;
    cp.async.commit_group;
    cp.async.cg.shared.global [%r2], [%rd2], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bar.warp.sync -1;
    ld.shared.b32 %r3, [%r1];
    ret;
}
"""
        ext_ok = lachesis.extract_litmus_params_from_ptx(cp_ptx)
        self.assertTrue(ext_ok["applicable"])
        self.assertEqual(ext_ok["extraction_scope"], "heuristic_ptx_pattern_to_litmus")
        self.assertEqual(ext_ok["matched_templates"], ["cpasync-ring"])
        self.assertEqual(ext_ok["extracted_params"]["cpasync-ring"]["params"]["stages"], 2)
        self.assertEqual(ext_ok["extracted_params"]["cpasync-ring"]["params"]["wait_group"], 1)
        self.assertTrue(ext_ok["extracted_params"]["cpasync-ring"]["params"]["warp_sync"])
        self.assertEqual(ext_ok["extracted_params"]["cpasync-ring"]["confidence"], "inferred")
        self.assertTrue(ext_ok["extracted_params"]["cpasync-ring"]["extraction_notes"])

        ext_bug = lachesis.extract_litmus_params_from_ptx(
            cp_ptx.replace("cp.async.wait_group 1;", "cp.async.wait_group 2;")
        )
        self.assertEqual(ext_bug["extracted_params"]["cpasync-ring"]["params"]["stages"], 2)
        self.assertEqual(ext_bug["extracted_params"]["cpasync-ring"]["params"]["wait_group"], 2)

        # 2. splitkv-cross-cta (membar.gl + after_fence vs membar.cta + before_fence)
        skv_ptx = """\
.version 8.7
.target sm_120a
.address_size 64
.visible .entry skv_kern(.param .u64 p0) {
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    st.global.b32 [%rd1], %r1;
    membar.gl;
    atom.global.add.u32 %r2, [%rd2], 1;
    membar.gl;
    st.global.b32 [%rd2], 0;
    ld.global.b32 %r3, [%rd1];
    ret;
}
"""
        ext_skv = lachesis.extract_litmus_params_from_ptx(skv_ptx)
        self.assertEqual(ext_skv["matched_templates"], ["splitkv-cross-cta"])
        self.assertEqual(
            ext_skv["extracted_params"]["splitkv-cross-cta"]["params"],
            {"fence_scope": "gl", "consumer_fence_scope": "gl", "reset_order": "after_fence"},
        )
        self.assertEqual(ext_skv["extracted_params"]["splitkv-cross-cta"]["confidence"], "exact")

        # 3. tma-mbarrier-ring (literal parity 1 + missing expect_tx)
        tma_bug_ptx = """\
.version 8.7
.target sm_120a
.address_size 64
.visible .entry tma_kern(.param .u64 p0) {
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    mbarrier.init.shared::cta.b64 [%r1], 1;
    bar.sync 0;
    mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd1], 16, [%r1];
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r1], 1;
    ret;
}
"""
        ext_tma = lachesis.extract_litmus_params_from_ptx(tma_bug_ptx)
        self.assertEqual(ext_tma["matched_templates"], ["tma-mbarrier-ring"])
        tma_p = ext_tma["extracted_params"]["tma-mbarrier-ring"]["params"]
        self.assertTrue(tma_p["init_barrier"])
        self.assertEqual(tma_p["expect_tx_bytes"], 0)
        self.assertEqual(tma_p["consumer_parity"], 1)

        # 4. Hand-typed overrides are REFUSED by default with --from-ptx
        skv_file = self.root / "skv.ptx"
        skv_file.write_text(skv_ptx, encoding="utf-8")
        rc_ref, out_ref, _ = _run_cli([
            "verify-sync", "--from-ptx", str(skv_file),
            "--param", "fence_scope=gl",
        ])
        self.assertEqual(rc_ref, 1)
        ref_data = json.loads(out_ref)
        self.assertFalse(ref_data["ok"])
        self.assertEqual(ref_data["code"], "PARAM_OVERRIDE_REFUSED")
        self.assertEqual(ref_data["extraction_scope"], "heuristic_ptx_pattern_to_litmus")
        self.assertFalse(ref_data["numerical_equivalence_verified"])

        # 5. Missing evtchk on --from-ptx returns graceful EVTCHK_NOT_FOUND exit 1
        rc_nf, out_nf, _ = _run_cli([
            "verify-sync", "--from-ptx", str(skv_file),
            "--evtchk-bin", str(self.root / "no_evtchk"),
        ])
        self.assertEqual(rc_nf, 1)
        nf_data = json.loads(out_nf)
        self.assertEqual(nf_data["code"], lachesis.EVTCHK_NOT_FOUND_CODE)
        self.assertEqual(nf_data["extraction_scope"], "heuristic_ptx_pattern_to_litmus")

        # 6. analyze --out summary includes verify_sync_gate
        an_out = self.root / "analyze_skv.json"
        rc_an, out_an, _ = _run_cli([
            "analyze", str(skv_file), "--arch", "sm_120a", "--out", str(an_out),
        ])
        self.assertEqual(rc_an, 0, out_an)
        an_summ = json.loads(out_an)
        self.assertTrue(an_summ["verify_sync_applicable"])
        self.assertTrue(an_summ["verify_sync_gate"]["applicable"])
        self.assertIn("splitkv-cross-cta", an_summ["verify_sync_gate"]["recommended_templates"])
        self.assertTrue(any("--from-ptx" in c for c in an_summ["verify_sync_gate"]["recommended_commands"]))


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

        # 3. CPU-only --cu --extract-templates on a real .cu kernel with __syncthreads
        cu_sync = self.root / "shared_red.cu"
        cu_sync.write_text(
            "extern \"C\" __global__ void shared_red_kernel(const float* x, float* out) {\n"
            "  __shared__ float buf[64];\n"
            "  int t = threadIdx.x;\n"
            "  buf[t] = x[t];\n"
            "  __syncthreads();\n"
            "  if (t < 32) out[t] = buf[t] + buf[t + 32];\n"
            "}\n",
            encoding="utf-8",
        )
        rc_ex, out_ex, _ = _run_cli([
            "verify-sync", "--cu", str(cu_sync), "--arch", "sm_120a",
            "--entry", "shared_red_kernel", "--extract-templates",
            "--evtchk-bin", str(self.evtchk_bin),
        ])
        self.assertEqual(rc_ex, 0, out_ex)
        ex_data = json.loads(out_ex)
        self.assertTrue(ex_data["ok"])
        self.assertEqual(ex_data["mode"], "from_ptx")
        self.assertEqual(ex_data["extraction_scope"], "heuristic_ptx_pattern_to_litmus")
        self.assertFalse(ex_data["numerical_equivalence_verified"])
        self.assertEqual(ex_data["matched_templates"], ["cta-barsync"])
        self.assertTrue(ex_data["extracted_params"]["cta-barsync"]["params"]["barrier"])
        self.assertTrue(ex_data["mode_a"]["ok"])
        self.assertTrue(ex_data["mode_b"]["all_clean"])

    def test_analyze_auto_gate_and_from_ptx_on_real_eval_kernels_and_injected_bugs(self) -> None:
        if not EVAL_PTX_DIR.is_dir():
            self.skipTest("Local /scratch/lachesis-eval/ptx corpus not present")
        # 1. Pure ALU kernels in real corpus -> analyze emits applicable: false
        runner_ptx = EVAL_PTX_DIR / "cuda_xray_runner.sm_120a.ptx"
        if runner_ptx.is_file():
            an_alu = analyzer.analyze_file(
                runner_ptx,
                arch="sm_120a",
                ptxas_path="/nonexistent/ptxas",
                cuobjdump_path="/nonexistent/cuobjdump",
            )
            self.assertTrue(an_alu["ok"])
            self.assertFalse(an_alu["verify_sync_applicable"])
            self.assertFalse(an_alu["verify_sync_gate"]["applicable"])

        # 2. Four real sync kernels -> analyze emits applicable: true with right primitives/templates,
        #    AND --from-ptx extracts real params + passes Mode A & Mode B!
        real_cases = [
            (
                "basalt_row_norm.sm_120a.ptx",
                "rms_norm_rows_kernel",
                "bar.sync",
                "cta-barsync",
                {"barrier": True, "placement": "between"},
            ),
            (
                "tf_staged_gemv.sm_120a.ptx",
                "drama3_staged_gemv",
                "cp.async.wait_group",
                "cpasync-ring",
                {"stages": 3, "wait_group": 2, "warp_sync": True},
            ),
            (
                "basalt_fp4_dense.sm_120a.ptx",
                "6kernelILb0ELb0ELb0EEEv",
                "cp.async.bulk",
                "tma-mbarrier-ring",
                {"init_barrier": True, "expect_tx_bytes": 16, "consumer_parity": 0},
            ),
            (
                "basalt_mla.sm_120a.ptx",
                "13attend_kernelINS2_6RowF32ELi8EEEv",
                "membar.gl",
                "splitkv-cross-cta",
                {"fence_scope": "gl", "consumer_fence_scope": "gl", "reset_order": "before_fence"},
            ),
        ]
        use_shims = not PATCHED_EVTCHK.is_file()
        for fname, entry, expected_prim, expected_tpl, expected_subset in real_cases:
            ptx_p = EVAL_PTX_DIR / fname
            if not ptx_p.is_file():
                continue
            an = analyzer.analyze_file(
                ptx_p,
                arch="sm_120a",
                kernel_filter=entry,
                ptxas_path="/nonexistent/ptxas",
                cuobjdump_path="/nonexistent/cuobjdump",
            )
            self.assertTrue(an["ok"], an)
            self.assertTrue(an["verify_sync_applicable"], f"{fname} {entry} should be applicable")
            gate = an["verify_sync_gate"]
            self.assertIn(expected_prim, gate["detected_primitives"])
            self.assertIn(expected_tpl, gate["recommended_templates"])
            self.assertTrue(any("--from-ptx" in c for c in gate["recommended_commands"]))

            cli_args = [
                "verify-sync", "--from-ptx", str(ptx_p), "--entry", entry,
                "--evtchk-bin", str(self.evtchk_bin),
            ]
            if use_shims:
                cli_args.append("--allow-blackwell-shims")
            rc, out, _ = _run_cli(cli_args)
            self.assertEqual(rc, 0, f"--from-ptx failed for {fname} {entry}: {out}")
            res = json.loads(out)
            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], "from_ptx")
            self.assertEqual(res["extraction_scope"], "heuristic_ptx_pattern_to_litmus")
            self.assertFalse(res["numerical_equivalence_verified"])
            self.assertIn(expected_tpl, res["matched_templates"])
            actual_params = res["extracted_params"][expected_tpl]["params"]
            for k, v in expected_subset.items():
                self.assertEqual(actual_params[k], v, f"{fname} param {k}: {actual_params}")
            self.assertTrue(res["mode_a"]["ok"])
            self.assertTrue(res["mode_b"]["all_clean"])

        # 3. Injected bug #1: mutate basalt_mla membar.gl -> membar.cta => caught (exit 2, race)
        mla_p = EVAL_PTX_DIR / "basalt_mla.sm_120a.ptx"
        if mla_p.is_file():
            mut_mla = self.root / "basalt_mla_buggy_cta.ptx"
            mut_mla.write_text(
                mla_p.read_text(encoding="utf-8").replace("membar.gl;", "membar.cta;"),
                encoding="utf-8",
            )
            args_mla = [
                "verify-sync", "--from-ptx", str(mut_mla),
                "--entry", "13attend_kernelINS2_6RowF32ELi8EEEv",
                "--evtchk-bin", str(self.evtchk_bin),
            ]
            if use_shims:
                args_mla.append("--allow-blackwell-shims")
            rc_m, out_m, _ = _run_cli(args_mla)
            self.assertEqual(rc_m, 2, out_m)
            dm = json.loads(out_m)
            self.assertFalse(dm["ok"])
            self.assertEqual(dm["extracted_params"]["splitkv-cross-cta"]["params"]["fence_scope"], "cta")
            self.assertIn("splitkv-cross-cta", dm["mode_b"]["failed_templates"])
            self.assertIn("race", dm["mode_b"]["results"]["splitkv-cross-cta"]["faults"])
            self.assertTrue(dm["mode_b"]["results"]["splitkv-cross-cta"]["race_witness"])

        # 4. Injected bug #2: mutate tf_staged_gemv wait_group 2 -> wait_group 3 => caught (exit 2, race)
        gemv_p = EVAL_PTX_DIR / "tf_staged_gemv.sm_120a.ptx"
        if gemv_p.is_file():
            mut_gemv = self.root / "tf_staged_gemv_buggy_wg.ptx"
            mut_gemv.write_text(
                gemv_p.read_text(encoding="utf-8").replace("cp.async.wait_group 2;", "cp.async.wait_group 3;"),
                encoding="utf-8",
            )
            out_file = self.root / "gemv_bug_report.json"
            rc_g, out_g, _ = _run_cli([
                "verify-sync", "--from-ptx", str(mut_gemv),
                "--evtchk-bin", str(self.evtchk_bin),
                "--out", str(out_file),
            ])
            self.assertEqual(rc_g, 2, out_g)
            summ_g = json.loads(out_g)
            self.assertFalse(summ_g["ok"])
            self.assertEqual(summ_g["failed_templates"], ["cpasync-ring"])
            full_g = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(full_g["extracted_params"]["cpasync-ring"]["params"]["wait_group"], 3)
            self.assertIn("race", full_g["mode_b"]["results"]["cpasync-ring"]["faults"])

        # 5. Injected bug #3: delete bar.sync 0 from basalt_row_norm rms_norm_rows_kernel => caught (exit 2, race)
        rn_p = EVAL_PTX_DIR / "basalt_row_norm.sm_120a.ptx"
        if rn_p.is_file():
            mut_rn = self.root / "basalt_row_norm_nobar.ptx"
            mut_rn.write_text(
                rn_p.read_text(encoding="utf-8").replace("bar.sync \t0;", "// deleted bar.sync"),
                encoding="utf-8",
            )
            an_rn = analyzer.analyze_file(
                mut_rn,
                arch="sm_120a",
                kernel_filter="rms_norm_rows_kernel",
                ptxas_path="/nonexistent/ptxas",
                cuobjdump_path="/nonexistent/cuobjdump",
            )
            self.assertTrue(an_rn["verify_sync_applicable"])
            self.assertIn("cta-barsync", an_rn["verify_sync_gate"]["recommended_templates"])

            rc_rn, out_rn, _ = _run_cli([
                "verify-sync", "--from-ptx", str(mut_rn),
                "--entry", "rms_norm_rows_kernel",
                "--evtchk-bin", str(self.evtchk_bin),
            ])
            self.assertEqual(rc_rn, 2, out_rn)
            drn = json.loads(out_rn)
            self.assertFalse(drn["ok"])
            self.assertFalse(drn["extracted_params"]["cta-barsync"]["params"]["barrier"])
            self.assertIn("cta-barsync", drn["mode_b"]["failed_templates"])
            self.assertIn("race", drn["mode_b"]["results"]["cta-barsync"]["faults"])

        # 6. Injected bug #4: 2-stage cp.async wait_group 1 -> wait_group 2 => caught (exit 2, race)
        cp2_bug_file = self.root / "cp2_buggy.ptx"
        cp2_bug_file.write_text(
            ".version 8.7\n.target sm_120a\n.address_size 64\n"
            ".visible .entry cp2_bug(.param .u64 p0) {\n"
            "  .reg .b32 %r<8>;\n"
            "  .reg .b64 %rd<4>;\n"
            "  ld.param.u64 %rd1, [p0];\n"
            "  cp.async.ca.shared.global [%r1], [%rd1], 4;\n"
            "  cp.async.commit_group;\n"
            "  cp.async.ca.shared.global [%r2], [%rd1+4], 4;\n"
            "  cp.async.commit_group;\n"
            "  cp.async.wait_group 2;\n"
            "  bar.warp.sync 0xffffffff;\n"
            "  ld.shared.u32 %r3, [%r1];\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        rc_cp2, out_cp2, _ = _run_cli([
            "verify-sync", "--from-ptx", str(cp2_bug_file),
            "--evtchk-bin", str(self.evtchk_bin),
        ])
        self.assertEqual(rc_cp2, 2, out_cp2)
        dcp2 = json.loads(out_cp2)
        self.assertEqual(dcp2["extracted_params"]["cpasync-ring"]["params"]["stages"], 2)
        self.assertEqual(dcp2["extracted_params"]["cpasync-ring"]["params"]["wait_group"], 2)
        self.assertIn("race", dcp2["mode_b"]["results"]["cpasync-ring"]["faults"])


if __name__ == "__main__":
    unittest.main()
