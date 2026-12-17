"""CPU-only unit and offline integration tests for:
  - Flagship Native Agent Workflow (`cuda-xray next`, `dev-check`, `graduate`)
  - All 6 DFly2-QSA dogfooding fixes (honest zero-template verification_status,
    5 Blackwell PTX ops + atomic-global-reduce template, content-hashed PTX/index
    caching, tightened Lean classification, upgraded Lean scaffolds, and explicit
    proof_linkage).

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero GPU execution.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest

from cuda_xray import agent_workflow, cli, lachesis, lean_proof, ptx_cache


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

.visible .entry pure_alu_kernel(
    .param .u64 p_a,
    .param .u64 p_b
)
{
    .reg .f32 %f<4>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.global.f32 %f1, [%rd1];
    fma.rn.f32 %f2, %f1, %f1, %f1;
    st.global.f32 [%rd2], %f2;
    ret;
}
"""

UNGUARDED_SMEM_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry racy_smem_kernel(
    .param .u64 p_out
)
{
    .shared .align 4 .u32 sbuf[64];
    .reg .b32 %r<4>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [p_out];
    mov.u32 %r1, %tid.x;
    st.shared.u32 [sbuf], %r1;
    ld.shared.u32 %r2, [sbuf+4];
    st.global.u32 [%rd1], %r2;
    ret;
}
"""

CLEAN_SMEM_BAR_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry clean_smem_kernel(
    .param .u64 p_out
)
{
    .shared .align 4 .u32 sbuf[64];
    .reg .b32 %r<4>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [p_out];
    mov.u32 %r1, %tid.x;
    st.shared.u32 [sbuf], %r1;
    bar.sync 0;
    ld.shared.u32 %r2, [sbuf+4];
    st.global.u32 [%rd1], %r2;
    ret;
}
"""

Q8_AMAX_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry q8_amax_kernel(
    .param .u64 p_in,
    .param .u64 p_out
)
{
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.global.s32 %r1, [%rd1];
    abs.s32 %r2, %r1;
    atom.global.max.u32 %r3, [%rd2], %r2;
    ret;
}
"""

BLACKWELL_FIVE_OPS_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry bw_five_ops_kernel(
    .param .u64 p_in,
    .param .u64 p_out
)
{
    .reg .b8 b0, b1, b2, b3;
    .reg .b32 %r<24>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.global.u32 %r1, [%rd1];
    mov.b32 {b0, b1, b2, b3}, %r1;
    cvt.rn.f16x2.e2m1x2 %r2, b0;
    abs.s32 %r3, %r2;
    dp4a.s32.s32 %r4, %r1, %r2, %r3;
    mov.b32 %f1, %r4;
    cvt.rmi.f32.f32 %f2, %f1;
    mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%r10,%r11,%r12,%r13}, {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%r10,%r11,%r12,%r13};
    st.global.u32 [%rd2], %r10;
    ret;
}
"""

PURE_SHUFFLE_ROT_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry tf_fitq_rot_pair_multi_4096_32(
    .param .u64 p_x
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<12>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [p_x];
    mov.u32 %r1, %tid.x;
    setp.lt.s32 %p1, %r1, 32;
    setp.ge.s32 %p2, %r1, 0;
    and.b32 %r2, %r1, 1;
    setp.eq.u32 %p3, %r2, 0;
    ld.global.f32 %f1, [%rd1];
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;
    selp.f32 %f4, %f2, %f3, %p3;
    selp.f32 %f5, %f3, %f2, %p3;
    prmt.b32 %r3, %r1, %r2, 0x3210;
    prmt.b32 %r4, %r2, %r1, 0x1032;
    st.global.f32 [%rd1], %f4;
    ret;
}
"""

MMA_DEQUANT_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry tf_fitq_dec_t6_4v(
    .param .u64 p_x
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [p_x];
    mov.u32 %r1, %tid.x;
    setp.lt.s32 %p1, %r1, 64;
    setp.gt.s32 %p2, %r1, 0;
    shfl.sync.bfly.b32 %r2, %r1, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r3, %r2, 8, 31, 0xffffffff;
    selp.b32 %r4, %r2, %r3, %p1;
    selp.b32 %r5, %r3, %r2, %p2;
    prmt.b32 %r6, %r4, %r5, 0x3210;
    prmt.b32 %r7, %r5, %r4, 0x1032;
    mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%r10,%r11,%r12,%r13}, {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%r10,%r11,%r12,%r13};
    st.global.u32 [%rd1], %r10;
    ret;
}
"""

REAL_ARGMAX_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry q80_screen_final_kernel(
    .param .u64 p_scores,
    .param .u64 p_idx
)
{
    .reg .pred %p<6>;
    .reg .f32 %f<8>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_scores];
    ld.param.u64 %rd2, [p_idx];
    ld.global.f32 %f1, [%rd1];
    mov.u32 %r1, %tid.x;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r2, %r1, 16, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f1;
    selp.f32 %f1, %f2, %f1, %p1;
    selp.b32 %r1, %r2, %r1, %p1;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r3, %r1, 8, 31, 0xffffffff;
    setp.gt.f32 %p2, %f3, %f1;
    selp.f32 %f1, %f3, %f1, %p2;
    selp.b32 %r1, %r3, %r1, %p2;
    st.global.u32 [%rd2], %r1;
    ret;
}
"""

BIT_PACK_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry bit_pack_roundtrip_kernel(
    .param .u64 p_in,
    .param .u64 p_out
)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.global.u32 %r1, [%rd1];
    bfe.u32 %r2, %r1, 0, 4;
    bfe.u32 %r3, %r1, 4, 4;
    bfi.b32 %r4, %r3, %r2, 4, 4;
    st.global.u32 [%rd2], %r4;
    ret;
}
"""


def _make_synthetic_nsys_sqlite(
    db_path: Path,
    *,
    kernels: list[dict],
    runtime_apis: list[tuple[str, int, int]] | None = None,
) -> Path:
    """Create a realistic minimal Nsight Systems `.sqlite` trace fixture on CPU."""
    con = sqlite3.connect(str(db_path))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT, uuid TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, deviceId INTEGER, contextId INTEGER,
            streamId INTEGER, correlationId INTEGER, globalPid INTEGER,
            demangledName INTEGER, shortName INTEGER, mangledName INTEGER,
            registersPerThread INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER,
            blockX INTEGER, blockY INTEGER, blockZ INTEGER,
            staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
            localMemoryPerThread INTEGER, localMemoryTotal INTEGER,
            graphId INTEGER, graphNodeId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER, globalTid INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (
            start INTEGER, end INTEGER, syncType INTEGER
        );
        """
    )
    con.execute("INSERT INTO TARGET_INFO_GPU VALUES (0, 'RTX PRO 6000 Blackwell', 'GPU-11111111-2222-3333-4444-555555555555')")

    str_map: dict[str, int] = {}

    def _sid(s: str) -> int:
        if s not in str_map:
            str_map[s] = len(str_map) + 1
            con.execute("INSERT INTO StringIds VALUES (?, ?)", (str_map[s], s))
        return str_map[s]

    corr = 1
    for k in kernels:
        sid = _sid(k["name"])
        start_ns = int(k["start_ns"])
        dur_ns = int(k["dur_ns"])
        gap_ns = int(k.get("gap_ns", 0))
        calls = int(k.get("calls", 1))
        for _ in range(calls):
            con.execute(
                """INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                   (?, ?, 0, 1, ?, ?, 100, ?, ?, ?, ?, ?, 1, 1, 256, 1, 1, ?, 0, ?, ?, ?, ?)""",
                (
                    start_ns,
                    start_ns + dur_ns,
                    int(k.get("stream", 7)),
                    corr,
                    sid,
                    sid,
                    sid,
                    int(k.get("regs", 48)),
                    int(k.get("grid_x", 256)),
                    int(k.get("smem", 4096)),
                    int(k.get("lmem_per_thread", 0)),
                    int(k.get("lmem_per_thread", 0)) * 256,
                    int(k.get("graph_id", 0)),
                    int(k.get("graph_node_id", 0)),
                ),
            )
            start_ns += dur_ns + gap_ns
            corr += 1

    t_rt = 1_000_000
    for api_name, count, dur_ns_each in runtime_apis or []:
        aid = _sid(api_name)
        for _ in range(count):
            con.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, 100)",
                (t_rt, t_rt + dur_ns_each, aid, corr),
            )
            if "Synchronize" in api_name:
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (?, ?, 1)", (t_rt, t_rt + dur_ns_each))
            t_rt += dur_ns_each + 1000
            corr += 1

    con.commit()
    con.close()
    return db_path


class TestSixDogfoodingFixes(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_honest_verification_status_and_zero_template_all_clean_none(self) -> None:
        ptx_alu = self.root / "alu.ptx"
        ptx_alu.write_text(PURE_ALU_PTX, encoding="utf-8")
        fake_bin = self.root / "fake_evtchk"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)

        def fake_decoded(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout="DECODED\tk.ptx\t-\t\n", stderr="")

        res = lachesis.verify_sync_from_ptx(ptx_path=ptx_alu, evtchk_bin=fake_bin, run_fn=fake_decoded)
        self.assertTrue(res["ok"])
        self.assertEqual(res["verification_status"], "DECODED_NO_LITMUS_MATCH")
        self.assertFalse(res["mode_b"]["ran"])
        self.assertIsNone(res["mode_b"]["all_clean"])
        self.assertEqual(res["mode_b"]["status"], "NO_TEMPLATE_MATCH")

        def fake_notcov(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout="NOTCOV\tk.ptx\t-\tnot in the table: foo\n", stderr="")

        res_blk = lachesis.verify_sync_from_ptx(ptx_path=ptx_alu, evtchk_bin=fake_bin, run_fn=fake_notcov)
        self.assertFalse(res_blk["ok"])
        self.assertEqual(res_blk["verification_status"], "BLOCKED_UNSUPPORTED_OP")
        self.assertEqual(res_blk["exit_code"], 2)

    def test_blackwell_five_ops_shims_and_atomic_global_reduce_template(self) -> None:
        insp = lachesis.inspect_blackwell_ops(BLACKWELL_FIVE_OPS_PTX)
        self.assertEqual(insp["dp4a_count"], 1)
        self.assertEqual(insp["cvt_float_irnd_count"], 1)
        self.assertEqual(insp["abs_int_count"], 1)
        self.assertEqual(insp["int8_mma_count"], 1)
        self.assertEqual(insp["mov_vec4_unpack_count"], 1)
        self.assertEqual(insp["cvt_fp4_packed_count"], 1)

        norm_ptx, meta = lachesis.normalize_blackwell_ptx(BLACKWELL_FIVE_OPS_PTX)
        self.assertTrue(meta["shims_applied"])
        norm_code = "\n".join(ln.split("//", 1)[0] for ln in norm_ptx.splitlines())
        self.assertNotIn("dp4a.s32.s32", norm_code)
        self.assertNotIn("cvt.rmi.f32.f32", norm_code)
        self.assertNotIn("abs.s32", norm_code)
        self.assertNotIn("m16n8k64", norm_code)
        self.assertIn("neg.s32 %r3, %r2;", norm_code)
        self.assertIn("xor.b32", norm_code)

        # Q8 amax PTX extracts atomic-global-reduce automatically
        ext = lachesis.extract_litmus_params_from_ptx(Q8_AMAX_PTX)
        self.assertTrue(ext["applicable"])
        self.assertIn("atomic-global-reduce", ext["matched_templates"])
        self.assertEqual(ext["extracted_params"]["atomic-global-reduce"]["params"]["atomic_op"], "max")
        self.assertTrue(ext["extracted_params"]["atomic-global-reduce"]["params"]["use_atomic"])

        # Live patched evtchk check if present on host
        evtchk_bin, _ = lachesis.discover_evtchk()
        if evtchk_bin:
            p_five = self.root / "five_ops.ptx"
            p_five.write_text(BLACKWELL_FIVE_OPS_PTX, encoding="utf-8")
            r_dec = lachesis.verify_ptx_sync(ptx_path=p_five, evtchk_bin=evtchk_bin)
            self.assertTrue(r_dec["ok"], r_dec)
            self.assertEqual(r_dec["status"], "DECODED")

            r_clean = lachesis.verify_litmus_sync(template="atomic-global-reduce", evtchk_bin=evtchk_bin)
            self.assertTrue(r_clean["ok"], r_clean)
            self.assertEqual(r_clean["verdict"], "clean")

            r_bug = lachesis.verify_litmus_sync(
                template="atomic-global-reduce",
                params={"atomic_op": "max", "use_atomic": False},
                evtchk_bin=evtchk_bin,
            )
            self.assertFalse(r_bug["ok"])
            self.assertIn("race", r_bug["faults"])

            p_amax = self.root / "amax.ptx"
            p_amax.write_text(Q8_AMAX_PTX, encoding="utf-8")
            r_amax = lachesis.verify_sync_from_ptx(ptx_path=p_amax, evtchk_bin=evtchk_bin)
            self.assertTrue(r_amax["ok"], r_amax)
            self.assertEqual(r_amax["verification_status"], "VERIFIED_LITMUS_CLEAN")
            self.assertTrue(r_amax["mode_b"]["all_clean"])

    def test_ptx_and_index_content_hash_caching(self) -> None:
        cdir = self.root / "cache"
        big_ptx = PURE_ALU_PTX + "\n" + CLEAN_SMEM_BAR_PTX.replace(".version 8.7\n.target sm_120a\n.address_size 64\n", "")
        p1 = lachesis.parse_ptx_module(big_ptx, cache_dir=cdir)
        self.assertFalse(p1["index_cache_hit"])
        p2 = lachesis.parse_ptx_module(big_ptx, cache_dir=cdir)
        self.assertTrue(p2["index_cache_hit"])
        self.assertEqual(
            [e["name"] for e in p1["entries"]],
            [e["name"] for e in p2["entries"]],
        )

        # Store and lookup PTX compile cache + invalidation on file edit
        cu_file = self.root / "kern.cu"
        cu_file.write_text("__global__ void k(float* x) { x[0] = 1.0f; }\n", encoding="utf-8")
        k1 = ptx_cache.compute_cu_cache_key(cu_file, arch="sm_120a", kind="ptx")
        ptx_cache.store_cached_ptx(k1, PURE_ALU_PTX, cache_dir=cdir)
        hit = ptx_cache.lookup_cached_ptx(k1, cache_dir=cdir)
        self.assertIsNotNone(hit)
        self.assertIn("pure_alu_kernel", hit[0])

        cu_file.write_text("__global__ void k(float* x) { x[0] = 2.0f; }\n", encoding="utf-8")
        k2 = ptx_cache.compute_cu_cache_key(cu_file, arch="sm_120a", kind="ptx")
        self.assertNotEqual(k1, k2)
        self.assertIsNone(ptx_cache.lookup_cached_ptx(k2, cache_dir=cdir))

    def test_tightened_lean_classification_upgraded_scaffolds_and_proof_linkage(self) -> None:
        # Pure shuffle/rotation & MMA dequant must NOT be over-flagged as discrete_exact
        cls_rot = lean_proof.classify_kernel_for_lean_proof(PURE_SHUFFLE_ROT_PTX)
        self.assertFalse(cls_rot["high_payoff"], cls_rot)
        self.assertNotIn("discrete_exact", cls_rot["matched_classes"])

        cls_mma = lean_proof.classify_kernel_for_lean_proof(MMA_DEQUANT_PTX)
        self.assertFalse(cls_mma["high_payoff"], cls_mma)
        self.assertNotIn("discrete_exact", cls_mma["matched_classes"])

        # Real argmax/screen IS flagged discrete_exact with subtype argmax_screen
        cls_arg = lean_proof.classify_kernel_for_lean_proof(REAL_ARGMAX_PTX)
        self.assertTrue(cls_arg["high_payoff"])
        self.assertIn("discrete_exact", cls_arg["matched_classes"])
        self.assertEqual(cls_arg["discrete_subtype"], "argmax_screen")

        # Real bit-pack IS flagged discrete_exact with subtype bit_pack
        cls_pack = lean_proof.classify_kernel_for_lean_proof(BIT_PACK_PTX)
        self.assertTrue(cls_pack["high_payoff"])
        self.assertEqual(cls_pack["discrete_subtype"], "bit_pack")

        # Upgraded scaffolds model real invariants (NOT trivial `lane % width < width`)
        p_arg = self.root / "argmax.ptx"
        p_arg.write_text(REAL_ARGMAX_PTX, encoding="utf-8")
        out_arg = self.root / "argmax_proof.lean"
        sc_arg = lean_proof.scaffold_lean_proof(out_path=out_arg, ptx_path=p_arg)
        self.assertTrue(sc_arg["ok"])
        self.assertEqual(sc_arg["proof_linkage"], "abstract_model_only")
        txt_arg = out_arg.read_text(encoding="utf-8")
        self.assertNotIn("lane % width < width", txt_arg)
        self.assertIn("winner_member", txt_arg)
        self.assertIn("winner_dominates", txt_arg)
        self.assertIn("tiebreak_smaller_id", txt_arg)

        p_pack = self.root / "pack.ptx"
        p_pack.write_text(BIT_PACK_PTX, encoding="utf-8")
        out_pack = self.root / "pack_proof.lean"
        sc_pack = lean_proof.scaffold_lean_proof(out_path=out_pack, ptx_path=p_pack)
        self.assertTrue(sc_pack["ok"])
        txt_pack = out_pack.read_text(encoding="utf-8")
        self.assertIn("pack_roundtrip", txt_pack)

        # Proof linkage detection: abstract vs ptx_linked
        self.assertEqual(lean_proof.detect_proof_linkage("theorem t : 1 = 1 := rfl")[0], "abstract_model_only")
        self.assertEqual(
            lean_proof.detect_proof_linkage("def k := decodeKernelText \"\"")[0],
            "ptx_linked",
        )


class TestFlagshipAgentWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_next_tier0_tier1_tier2_tier3_compare_and_stop_sweeping(self) -> None:
        # 1. TIER 0 (high idle gap + host syncs + eager launches) + --compare
        db_cand = _make_synthetic_nsys_sqlite(
            self.root / "cand.sqlite",
            kernels=[
                {"name": "gqa_trunk_opt_splitk_kernel", "start_ns": 1_000_000, "dur_ns": 15_000, "gap_ns": 80_000, "calls": 300},
                {"name": "q80_screen_score_kernel", "start_ns": 35_000_000, "dur_ns": 20_000, "gap_ns": 40_000, "calls": 100},
            ],
            runtime_apis=[("cudaStreamSynchronize_v3020", 120, 50_000)],
        )
        db_base = _make_synthetic_nsys_sqlite(
            self.root / "base.sqlite",
            kernels=[
                {"name": "q80_screen_score_kernel", "start_ns": 1_000_000, "dur_ns": 20_000, "gap_ns": 5_000, "calls": 50},
            ],
            runtime_apis=[("cudaStreamSynchronize_v3020", 10, 10_000)],
        )
        rc, out, err = _run_cli([
            "next", str(db_cand), "--compare", str(db_base),
            "--chip", "rtx_pro_6000_blackwell_workstation", "--json",
        ])
        self.assertEqual(rc, 0, err)
        d0 = json.loads(out)
        self.assertTrue(d0["ok"])
        self.assertEqual(d0["tier"], agent_workflow.TIER_0)
        self.assertTrue(d0["stop_sweeping_knobs"])
        self.assertIn("STOP_SWEEPING_KNOBS", d0["action_card"])
        self.assertEqual(d0["bottleneck"]["short_name"], "gqa_trunk_opt_splitk_kernel")
        self.assertGreater(d0["compare"]["delta_host_sync_ms"], 0.0)
        self.assertEqual(d0["compare"]["top_regressions"][0]["short_name"], "gqa_trunk_opt_splitk_kernel")

        # 2. TIER 2 (spills: localMemoryPerThread > 0)
        db_spill = _make_synthetic_nsys_sqlite(
            self.root / "spill.sqlite",
            kernels=[
                {"name": "heavy_spill_kernel", "start_ns": 1_000_000, "dur_ns": 200_000, "gap_ns": 1_000, "calls": 20, "lmem_per_thread": 128, "graph_id": 1},
            ],
        )
        r2 = agent_workflow.run_next(db_spill)
        self.assertEqual(r2["tier"], agent_workflow.TIER_2)
        self.assertTrue(r2["stop_sweeping_knobs"])
        self.assertIn("local-memory spills", r2["diagnosis"])

        # 3. TIER 1 (memory / L2 roofline via profile JSON with high sol_bw_pct)
        prof_json = self.root / "mem_prof.json"
        prof_json.write_text(json.dumps({
            "chip": "rtx_5090",
            "kernels": [
                {"kernel": "q80_screen_score_kernel", "calls": 100, "total_us": 80000.0, "exclusive_us": 80000.0, "avg_us": 800.0, "graph_calls": 100, "sol_bw_pct": 82.0, "l2_hit_pct": 22.0},
                {"kernel": "helper_add", "calls": 100, "total_us": 5000.0, "exclusive_us": 5000.0, "avg_us": 50.0, "graph_calls": 100},
            ],
        }), encoding="utf-8")
        r1 = agent_workflow.run_next(prof_json)
        self.assertEqual(r1["tier"], agent_workflow.TIER_1)
        self.assertTrue(r1["stop_sweeping_knobs"])

        # 4. TIER 3 (flat profile, 10 small balanced kernels, no sync/spill/bw bottleneck)
        flat_json = self.root / "flat.json"
        flat_json.write_text(json.dumps({
            "kernels": [
                {"kernel": f"misc_op_{i}", "calls": 10, "total_us": 1000.0, "exclusive_us": 1000.0, "avg_us": 100.0, "graph_calls": 10}
                for i in range(10)
            ],
        }), encoding="utf-8")
        r3 = agent_workflow.run_next(flat_json)
        self.assertEqual(r3["tier"], agent_workflow.TIER_3)
        self.assertFalse(r3["stop_sweeping_knobs"])

    def test_dev_check_go_to_gpu_fix_before_gpu_and_baseline_spill_regression(self) -> None:
        # 1. Pure ALU -> GO_TO_GPU (exit 0, skips verify-sync)
        p_alu = self.root / "alu.ptx"
        p_alu.write_text(PURE_ALU_PTX, encoding="utf-8")
        rc_alu, out_alu, err_alu = _run_cli(["dev-check", str(p_alu), "--arch", "sm_120a", "--json"])
        self.assertEqual(rc_alu, 0, err_alu)
        d_alu = json.loads(out_alu)
        self.assertEqual(d_alu["verdict"], "GO_TO_GPU")
        self.assertEqual(d_alu["verify_sync"]["status"], "SKIPPED_PURE_ALU")

        # 2. Unguarded shared memory -> FIX_BEFORE_GPU (exit 2)
        p_racy = self.root / "racy.ptx"
        p_racy.write_text(UNGUARDED_SMEM_PTX, encoding="utf-8")
        rc_racy, out_racy, _ = _run_cli(["dev-check", str(p_racy), "--arch", "sm_120a", "--json"])
        self.assertEqual(rc_racy, 2)
        d_racy = json.loads(out_racy)
        self.assertEqual(d_racy["verdict"], "FIX_BEFORE_GPU")
        self.assertTrue(any(b["code"] == "UNGUARDED_SMEM_HAZARD" for b in d_racy["blockers"]))

        # 3. Clean smem + bar.sync -> GO_TO_GPU (VERIFIED_LITMUS_CLEAN if evtchk present)
        p_clean = self.root / "clean.ptx"
        p_clean.write_text(CLEAN_SMEM_BAR_PTX, encoding="utf-8")
        rc_cl, out_cl, err_cl = _run_cli(["dev-check", str(p_clean), "--arch", "sm_120a", "--json"])
        self.assertEqual(rc_cl, 0, err_cl)
        d_cl = json.loads(out_cl)
        self.assertEqual(d_cl["verdict"], "GO_TO_GPU")

        # 4. Baseline spill regression check (baseline 0 spills -> candidate 16 B spills)
        base_an = self.root / "base_analyze.json"
        base_an.write_text(json.dumps({
            "kernels": [{"kernel": "pure_alu_kernel", "registers": 16, "local_mem_bytes": 0, "spill_stores": 0, "spill_loads": 0}]
        }), encoding="utf-8")
        # Baseline clean vs clean -> GO_TO_GPU
        r_ok = agent_workflow.run_dev_check(p_alu, arch="sm_120a", baseline_path=base_an)
        self.assertEqual(r_ok["verdict"], "GO_TO_GPU")
        self.assertFalse(r_ok["baseline_diff"]["spill_regression"])

        # Software FP16 bit-loop linter check
        blockers, warns = agent_workflow._lint_blackwell_antipatterns(
            source_text="uint32_t e = (bits & 0x7c00) >> 10; uint32_t m = bits & 0x03ff;",
            ptx_text=None,
            arch="sm_120a",
            kernel_rec={"local_mem_bytes": 0, "spill_stores": 0, "spill_loads": 0, "registers": 32},
        )
        self.assertEqual(blockers, [])
        self.assertTrue(any(w["code"] == "SW_FP16_BIT_LOOP" for w in warns))

    def test_graduate_strict_ship_gate_winners_only(self) -> None:
        p_alu = self.root / "win.ptx"
        p_alu.write_text(PURE_ALU_PTX, encoding="utf-8")
        fake_bin = self.root / "my_engine"
        fake_bin.write_bytes(b"\x7fELFfakebinary")

        pick_win = self.root / "pick_win.json"
        pick_win.write_text(json.dumps({
            "ok": True, "status": "PICKED", "winner_selected": True,
            "winner_label": "cand", "speedup_pct": 6.4, "rounds": 3, "drift": {"ok": True},
        }), encoding="utf-8")
        pick_small = self.root / "pick_small.json"
        pick_small.write_text(json.dumps({
            "ok": True, "status": "PICKED", "winner_selected": True,
            "winner_label": "cand", "speedup_pct": 1.1, "rounds": 3, "drift": {"ok": True},
        }), encoding="utf-8")
        diff_ok = self.root / "diff_ok.json"
        diff_ok.write_text(json.dumps({
            "ok": True, "parity_passed": True, "bug_category": "NONE", "kl_divergence": 0.0,
        }), encoding="utf-8")
        diff_kl_bad = self.root / "diff_kl_bad.json"
        diff_kl_bad.write_text(json.dumps({
            "ok": True, "parity_passed": True, "bug_category": "NONE", "kl_divergence": 0.05,
        }), encoding="utf-8")

        # 1. Clean winner (>= +3%, KL=0.0, pinned binary SHA) -> GRADUATED (exit 0)
        rc, out, err = _run_cli([
            "graduate", "--ptx", str(p_alu), "--arch", "sm_120a",
            "--pick-json", str(pick_win), "--diff-receipt", str(diff_ok),
            "--binary", str(fake_bin), "--json",
        ])
        self.assertEqual(rc, 0, err)
        dg = json.loads(out)
        self.assertEqual(dg["verdict"], "GRADUATED")
        self.assertIsNotNone(dg["provenance"]["binary_sha256"])
        self.assertIsNotNone(dg["provenance"]["ptx_sha256"])
        self.assertFalse(dg["gates"]["lean_proof"]["eligible"])
        self.assertEqual(dg["gates"]["lean_proof"]["proof_linkage"], "abstract_model_only")

        # 2. Sub-3% gain -> BLOCKED_FROM_GRADUATION (exit 2)
        rc_sm, out_sm, _ = _run_cli([
            "graduate", "--ptx", str(p_alu), "--arch", "sm_120a",
            "--pick-json", str(pick_small), "--diff-receipt", str(diff_ok), "--json",
        ])
        self.assertEqual(rc_sm, 2)
        self.assertEqual(json.loads(out_sm)["verdict"], "BLOCKED_FROM_GRADUATION")

        # 3. Non-zero KL -> BLOCKED_FROM_GRADUATION (exit 2)
        rc_kl, out_kl, _ = _run_cli([
            "graduate", "--ptx", str(p_alu), "--arch", "sm_120a",
            "--pick-json", str(pick_win), "--diff-receipt", str(diff_kl_bad), "--json",
        ])
        self.assertEqual(rc_kl, 2)
        self.assertEqual(json.loads(out_kl)["verdict"], "BLOCKED_FROM_GRADUATION")


if __name__ == "__main__":
    unittest.main()
