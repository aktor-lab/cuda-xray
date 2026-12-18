"""CPU-only unit & CLI integration tests for SOTA evolutionary kernel optimization modules:

- `cuda-xray evolve` (MAP-Elites multi-island archive, crossover + contrastive reflection prompts)
- `cuda-xray experience` (local hardware experience library + BM25/tag ranking)
- `cuda-xray surrogate` (static PTX roofline pre-screen + nsys SQLite uGraph CTA fusion hints)
- `cuda-xray fuzz-spec` (anti-reward-hacking fuzz specs + standalone C++/CUDA header emission)

Strictly 100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU execution.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import unittest

from cuda_xray import cli, evolution, experience, fuzz_harness, surrogate


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


_PTX_BASELINE = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry gemv_kernel(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c
)
.maxntid 256, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<48>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<8>;

    ld.global.f32 %f1, [%rd1];
    ld.global.f32 %f2, [%rd2];
    ld.global.f32 %f3, [%rd3];
    ld.global.f32 %f4, [%rd4];
    fma.rn.f32 %f5, %f1, %f2, %f3;
    fma.rn.f32 %f6, %f4, %f2, %f5;
    bar.sync 0;
    st.global.f32 [%rd5], %f6;
    ret;
}
"""

_PTX_SPILL_BAD = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry gemv_kernel(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c
)
.maxntid 256, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<140>;
    .reg .f32 %f<64>;
    .reg .b64 %rd<16>;
    .shared .align 16 .b8 smem_buf[32768];

    st.local.f32 [%rd1], %f1;
    ld.local.f32 %f2, [%rd1];
    st.local.f32 [%rd2], %f3;
    ld.local.f32 %f4, [%rd2];
    ld.global.f32 %f5, [%rd3];
    ld.global.f32 %f6, [%rd4];
    ld.global.f32 %f7, [%rd5];
    ld.global.f32 %f8, [%rd6];
    fma.rn.f32 %f9, %f5, %f6, %f7;
    bar.sync 0;
    bar.sync 1;
    st.global.f32 [%rd7], %f9;
    ret;
}
"""

_PTX_DOMINATED_NO_SPILL = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry gemv_kernel(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c
)
.maxntid 256, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<140>;
    .reg .f32 %f<64>;
    .reg .b64 %rd<12>;

    ld.global.f32 %f1, [%rd1];
    ld.global.f32 %f2, [%rd2];
    ld.global.f32 %f3, [%rd3];
    ld.global.f32 %f4, [%rd4];
    ld.global.f32 %f5, [%rd5];
    fma.rn.f32 %f6, %f1, %f2, %f3;
    fma.rn.f32 %f7, %f4, %f5, %f6;
    fma.rn.f32 %f8, %f7, %f2, %f6;
    bar.sync 0;
    bar.sync 1;
    st.global.f32 [%rd6], %f8;
    ret;
}
"""

_PTX_PROMISING_VEC = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry gemv_kernel(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c
)
.maxntid 256, 1, 1
{
    .reg .pred %p<4>;
    .reg .b32 %r<28>;
    .reg .f32 %f<12>;
    .reg .b64 %rd<6>;

    griddepcontrol.wait;
    ld.global.L2::evict_first.v4.u32 {%r1, %r2, %r3, %r4}, [%rd1];
    ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd2];
    fma.rn.f32 %f1, %f2, %f3, %f4;
    fma.rn.f32 %f5, %f1, %f3, %f4;
    shfl.sync.bfly.b32 %r9, %r1, 16, 31, 0xffffffff;
    st.global.v4.u32 [%rd3], {%r1, %r2, %r3, %r4};
    griddepcontrol.launch_dependents;
    ret;
}
"""


def _build_synthetic_nsys_sqlite(db_path: Path) -> None:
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
                streamId INTEGER,
                mangledName INTEGER,
                demangledName INTEGER,
                shortName INTEGER
            )
            """
        )
        strings = {
            1: "_Z11rmsnorm_fwdPKfPfii",
            2: "rmsnorm_fwd",
            3: "_Z17apply_rope_kernelPfPKfii",
            4: "apply_rope_kernel",
            5: "_Z19fp8_quantize_kernelPKfPhii",
            6: "fp8_quantize_kernel",
            7: "_Z18cutlass_gemm_bf16v",
            8: "cutlass_gemm_bf16",
            9: "_Z19add_residual_kernelPfPKfi",
            10: "add_residual_kernel",
            11: "_Z15silu_mul_kernelPKfPfi",
            12: "silu_mul_kernel",
        }
        for sid, val in strings.items():
            cur.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (sid, val))

        rows: list[tuple[int, int, int, int, int, int, int]] = []
        t_ns = 1_000_000  # 1000 us

        # Repeat 4 transformer layers with two distinct fusible chains + heavy GEMM + isolated large-gap op
        for _layer in range(4):
            # Chain A: rmsnorm_fwd (12us) -> gap 4us -> apply_rope_kernel (9us) -> gap 5us -> fp8_quantize_kernel (8us)
            rows.append((t_ns, t_ns + 12_000, 0, 7, 1, 2, 2))
            t_ns += 12_000 + 4_000
            rows.append((t_ns, t_ns + 9_000, 0, 7, 3, 4, 4))
            t_ns += 9_000 + 5_000
            rows.append((t_ns, t_ns + 8_000, 0, 7, 5, 6, 6))
            t_ns += 8_000 + 3_000

            # Heavy compute GEMM (240us) - must NOT be fused!
            rows.append((t_ns, t_ns + 240_000, 0, 7, 7, 8, 8))
            t_ns += 240_000 + 3_000

            # Chain B: add_residual_kernel (7us) -> gap 3us -> rmsnorm_fwd (11us)
            rows.append((t_ns, t_ns + 7_000, 0, 7, 9, 10, 10))
            t_ns += 7_000 + 3_000
            rows.append((t_ns, t_ns + 11_000, 0, 7, 1, 2, 2))
            t_ns += 11_000 + 60_000  # 60us host gap (>15us) breaks chain!

            # Isolated silu_mul_kernel followed by 50us gap before next layer
            rows.append((t_ns, t_ns + 8_000, 0, 7, 11, 12, 12))
            t_ns += 8_000 + 50_000

        cur.executemany(
            """
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
            (start, end, deviceId, streamId, mangledName, demangledName, shortName)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        con.commit()
    finally:
        con.close()


class TestEvolutionMapElites(unittest.TestCase):
    def test_bucketing_and_island_auto_classification(self) -> None:
        self.assertEqual(evolution.bucket_registers(32), "<=32")
        self.assertEqual(evolution.bucket_registers(33), "33-64")
        self.assertEqual(evolution.bucket_registers(64), "33-64")
        self.assertEqual(evolution.bucket_registers(96), "65-96")
        self.assertEqual(evolution.bucket_registers(128), "97-128")
        self.assertEqual(evolution.bucket_registers(160), ">128")

        self.assertEqual(evolution.bucket_smem(0), "0KB")
        self.assertEqual(evolution.bucket_smem(16384), "1-16KB")
        self.assertEqual(evolution.bucket_smem(49152), "17-48KB")
        self.assertEqual(evolution.bucket_smem(65536), ">48KB")

        self.assertEqual(
            evolution.classify_strategy_island("asm volatile(\"griddepcontrol.wait;\");"),
            "pdl_fused",
        )
        self.assertEqual(
            evolution.classify_strategy_island("cp.async.bulk.tensor.2d ... mbarrier"),
            "tma_pipeline",
        )
        self.assertEqual(
            evolution.classify_strategy_island("val += __shfl_xor_sync(0xffffffff, val, 16);"),
            "warp_shuffle",
        )
        self.assertEqual(
            evolution.classify_strategy_island("float4 v = reinterpret_cast<const float4*>(x)[i];"),
            "vectorized_ldst",
        )
        self.assertEqual(
            evolution.classify_strategy_island("__shared__ float tile[256];", smem_bytes=1024),
            "tiling",
        )

    def test_map_elites_niche_replacement_and_crossover_contrastive_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = root / "archive" / "gqa_decode.jsonl"
            src_a = root / "v1_shfl.cu"
            src_a.write_text(
                "__global__ void gqa() {\n  float v = __shfl_xor_sync(0xffffffff, x, 16);\n}\n",
                encoding="utf-8",
            )
            src_b = root / "v2_vec4.cu"
            src_b.write_text(
                "__global__ void gqa() {\n  float4 v = reinterpret_cast<const float4*>(p)[tid];\n}\n",
                encoding="utf-8",
            )
            src_bad = root / "v3_spill_fail.cu"
            src_bad.write_text(
                "__global__ void gqa() {\n  float tmp[64];\n  float v = __shfl_xor_sync(0xffffffff, tmp[tid], 16);\n}\n",
                encoding="utf-8",
            )

            # 1. Insert first warp_shuffle elite (48 regs, 0B smem, 42.0 us)
            rc, out, err = _run_cli([
                "evolve", "record",
                "--archive", str(archive),
                "--variant-id", "v1_shfl",
                "--source", str(src_a),
                "--us", "42.0",
                "--regs", "48",
                "--smem-bytes", "0",
                "--spills", "0",
                "--parity-pass",
                "--notes", "baseline warp shuffle reduction",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            r1 = json.loads(out)
            self.assertEqual(r1["action"], "inserted_new_niche")
            self.assertEqual(r1["niche"]["island"], "warp_shuffle")
            self.assertEqual(r1["niche"]["niche_key"], "warp_shuffle|33-64|0KB")

            # 2. Faster verified candidate in SAME niche replaces occupant
            rc, out, err = _run_cli([
                "evolve", "record",
                "--archive", str(archive),
                "--variant-id", "v1_shfl_fast",
                "--source", str(src_a),
                "--us", "31.5",
                "--regs", "44",
                "--smem-bytes", "0",
                "--spills", "0",
                "--parity-pass",
                "--notes", "unrolled warp shuffle",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            r2 = json.loads(out)
            self.assertEqual(r2["action"], "replaced_niche_elite")
            self.assertEqual(r2["current_elite"]["variant_id"], "v1_shfl_fast")
            self.assertAlmostEqual(r2["speedup_vs_prev_pct"], 25.0, places=2)

            # 3. Slower verified candidate in SAME niche does NOT displace occupant
            rc, out, err = _run_cli([
                "evolve", "record",
                "--archive", str(archive),
                "--variant-id", "v1_shfl_slow",
                "--source", str(src_a),
                "--us", "39.0",
                "--regs", "56",
                "--smem-bytes", "0",
                "--spills", "0",
                "--parity-pass",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            r3 = json.loads(out)
            self.assertEqual(r3["action"], "kept_as_contrastive_slower")
            self.assertEqual(r3["current_elite"]["variant_id"], "v1_shfl_fast")

            # 4. Parity-FAIL candidate NEVER replaces occupant even if faster!
            rc, out, err = _run_cli([
                "evolve", "record",
                "--archive", str(archive),
                "--variant-id", "v3_spill_fail",
                "--source", str(src_bad),
                "--us", "19.0",
                "--regs", "60",
                "--smem-bytes", "0",
                "--spills", "48",
                "--parity-fail",
                "--notes", "dynamic local array spilled and failed parity",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            r4 = json.loads(out)
            self.assertEqual(r4["action"], "kept_as_contrastive_failure")
            self.assertEqual(r4["current_elite"]["variant_id"], "v1_shfl_fast")

            # 5. Distinct island (vectorized_ldst) occupies a second MAP-Elites cell
            rc, out, err = _run_cli([
                "evolve", "record",
                "--archive", str(archive),
                "--variant-id", "v2_vec4",
                "--source", str(src_b),
                "--us", "34.0",
                "--regs", "28",
                "--smem-bytes", "4096",
                "--spills", "0",
                "--parity-pass",
                "--notes", "128-bit float4 pipeline",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            r5 = json.loads(out)
            self.assertEqual(r5["action"], "inserted_new_niche")
            self.assertEqual(r5["niche"]["island"], "vectorized_ldst")
            self.assertEqual(r5["archive_stats"]["occupied_cells"], 2)

            # 6. Inspect MAP-Elites grid
            rc, out, err = _run_cli(["evolve", "grid", "--archive", str(archive), "--json"])
            self.assertEqual(rc, 0, err)
            grid = json.loads(out)
            self.assertEqual(grid["occupied_cells"], 2)
            self.assertEqual(grid["best_overall"]["variant_id"], "v1_shfl_fast")
            self.assertIn("warp_shuffle", grid["island_champions"])
            self.assertIn("vectorized_ldst", grid["island_champions"])
            self.assertGreater(len(grid["unexplored_niches"]), 0)
            self.assertEqual(grid["parity_fail_count"], 1)

            # 7. Generate crossover + contrastive reflection prompt
            rc, out, err = _run_cli([
                "evolve", "prompt",
                "--archive", str(archive),
                "--mode", "crossover",
                "--arch", "sm_120a",
                "--family", "gqa",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            pr = json.loads(out)
            self.assertEqual(pr["pairing_kind"], "cross_island")
            self.assertEqual(pr["parents"]["elite_a"]["variant_id"], "v1_shfl_fast")
            self.assertEqual(pr["parents"]["elite_b"]["variant_id"], "v2_vec4")
            self.assertNotEqual(
                pr["parents"]["elite_a"]["island"],
                pr["parents"]["elite_b"]["island"],
            )
            cref = pr["contrastive_reflection"]
            self.assertIsNotNone(cref)
            self.assertEqual(cref["loser"]["variant_id"], "v3_spill_fail")
            self.assertTrue(any("Parity verification FAILED" in d for d in cref["diagnosis"]))
            self.assertTrue(any("Register spills regressed" in d for d in cref["diagnosis"]))
            self.assertIn("float tmp[64]", cref["source_diff"])
            self.assertGreater(len(pr["experience_tricks"]), 0)
            self.assertIn("Multi-Island Crossover Parents", pr["prompt_text"])
            self.assertIn("Contrastive Reflection", pr["prompt_text"])

            # 8. Plain-text CLI modes for grid & prompt
            rc_t, out_t, _ = _run_cli(["evolve", "grid", "--archive", str(archive)])
            self.assertEqual(rc_t, 0)
            self.assertIn("MAP-Elites Archive:", out_t)
            rc_p, out_p, _ = _run_cli(["evolve", "prompt", "--archive", str(archive), "--mode", "contrastive", "--arch", "sm_121a"])
            self.assertEqual(rc_p, 0)
            self.assertIn("CONTRASTIVE", out_p)


class TestExperienceLibrary(unittest.TestCase):
    def test_builtin_blackwell_ranking_and_add_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            user_db = Path(td) / "experience.jsonl"

            # 1. Built-in Blackwell sm_120a GQA memory_bound query
            rc, out, err = _run_cli([
                "experience", "query",
                "--arch", "sm_120a",
                "--bottleneck", "memory_bound",
                "--family", "gqa",
                "--top-k", "5",
                "--db", str(user_db),
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            self.assertEqual(len(res["results"]), 5)
            top_ids = [r["id"] for r in res["results"]]
            self.assertEqual(top_ids[0], "bw-gqa-qrows4-batched")

            # 2. Built-in GB10 sm_121a UMA bandwidth-first ranking
            rc2, out2, err2 = _run_cli([
                "experience", "query",
                "--arch", "sm_121a",
                "--bottleneck", "memory_bound",
                "--family", "gemv",
                "--top-k", "5",
                "--db", str(user_db),
                "--json",
            ])
            self.assertEqual(rc2, 0, err2)
            res2 = json.loads(out2)
            ids_gb10 = [r["id"] for r in res2["results"]]
            self.assertIn("gb10-uma-bandwidth-first", ids_gb10[:3])
            self.assertIn("bw-fp4-fp8-fused-dequant-gemv", ids_gb10[:3])

            # 3. Add a custom user lesson and verify deterministic query round-trip
            rc_add, out_add, err_add = _run_cli([
                "experience", "add",
                "--arch", "sm_120a",
                "--bottleneck", "sync_bound",
                "--family", "rope",
                "--title", "Fuse cos/sin RoPE table lookup into warp registers",
                "--do", "Preload rotary cos/sin pair once per warp and share via __shfl_sync",
                "--avoid", "Reloading cos/sin from global memory inside every head loop",
                "--gain-pct", "28.5",
                "--evidence", "Measured on sm_120a decode microbench",
                "--db", str(user_db),
                "--json",
            ])
            self.assertEqual(rc_add, 0, err_add)
            added = json.loads(out_add)
            self.assertTrue(added["ok"])
            self.assertTrue(user_db.is_file())
            added_id = added["entry"]["id"]

            rc_q, out_q, err_q = _run_cli([
                "experience", "query",
                "--arch", "sm_120a",
                "--bottleneck", "sync_bound",
                "--family", "rope",
                "--query", "rotary cos sin",
                "--top-k", "3",
                "--db", str(user_db),
                "--json",
            ])
            self.assertEqual(rc_q, 0, err_q)
            q_res = json.loads(out_q)
            self.assertEqual(q_res["results"][0]["id"], added_id)
            self.assertEqual(q_res["results"][0]["source"], "user")

            # Plain-text output works cleanly
            rc_txt, out_txt, _ = _run_cli([
                "experience", "query",
                "--arch", "sm_120a",
                "--bottleneck", "latency_bound",
                "--db", str(user_db),
            ])
            self.assertEqual(rc_txt, 0)
            self.assertIn("Experience Library", out_txt)
            self.assertIn("DO:", out_txt)


class TestStaticSurrogateAndFusionHints(unittest.TestCase):
    def test_ptx_surrogate_rejects_spills_and_passes_vectorized_ptx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_ptx = root / "base.ptx"
            bad_spill_ptx = root / "bad_spill.ptx"
            bad_dom_ptx = root / "bad_dom.ptx"
            good_vec_ptx = root / "good_vec.ptx"

            base_ptx.write_text(_PTX_BASELINE, encoding="utf-8")
            bad_spill_ptx.write_text(_PTX_SPILL_BAD, encoding="utf-8")
            bad_dom_ptx.write_text(_PTX_DOMINATED_NO_SPILL, encoding="utf-8")
            good_vec_ptx.write_text(_PTX_PROMISING_VEC, encoding="utf-8")

            # 1. Spill regression vs baseline -> DOMINATED_REJECT
            rc, out, err = _run_cli([
                "surrogate", "score",
                "--ptx", str(bad_spill_ptx),
                "--baseline-ptx", str(base_ptx),
                "--arch", "sm_120a",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            s_bad = json.loads(out)
            self.assertEqual(s_bad["verdict"], "DOMINATED_REJECT")
            self.assertEqual(s_bad["candidate"]["spills"]["local_spill_ops"], 4)
            self.assertEqual(s_bad["deltas"]["delta_local_spill_ops"], 4)

            # 2. Vectorized + PDL + zero-spill candidate vs scalar baseline -> PROMISING
            rc, out, err = _run_cli([
                "surrogate", "score",
                "--ptx", str(good_vec_ptx),
                "--baseline-ptx", str(base_ptx),
                "--arch", "sm_120a",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            s_good = json.loads(out)
            self.assertEqual(s_good["verdict"], "PROMISING")
            self.assertEqual(s_good["candidate"]["spills"]["local_spill_ops"], 0)
            self.assertGreater(s_good["candidate"]["memory"]["vectorized_global_ratio"], 0.9)
            self.assertGreater(s_good["deltas"]["delta_vectorized_global_ratio"], 0.5)
            self.assertEqual(s_good["candidate"]["sync"]["pdl_count"], 2)

            # 3. Pareto-dominated (no spills, worse occ + worse score + more insts vs good_vec) -> DOMINATED_REJECT
            rc, out, err = _run_cli([
                "surrogate", "score",
                "--ptx", str(bad_dom_ptx),
                "--baseline-ptx", str(good_vec_ptx),
                "--arch", "sm_121a",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            s_dom = json.loads(out)
            self.assertEqual(s_dom["verdict"], "DOMINATED_REJECT")
            self.assertLess(s_dom["deltas"]["delta_occupancy_pct"], 0.0)
            self.assertLess(s_dom["deltas"]["delta_vectorized_global_ratio"], 0.0)

            # 4. Standalone screening (no baseline)
            r_stand_bad = surrogate.score_ptx(bad_spill_ptx, arch="sm_120a")
            self.assertEqual(r_stand_bad["verdict"], "DOMINATED_REJECT")
            r_stand_good = surrogate.score_ptx(good_vec_ptx, arch="sm_121a")
            self.assertEqual(r_stand_good["verdict"], "PROMISING")

    def test_nsys_sqlite_fusion_hints_detects_rmsnorm_rope_quant_chain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "decode_trace.sqlite"
            _build_synthetic_nsys_sqlite(db_path)

            rc, out, err = _run_cli([
                "surrogate", "fusion-hints",
                "--sqlite", str(db_path),
                "--min-gap-us", "15",
                "--top-k", "8",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            rep = json.loads(out)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["distinct_fusion_chains_found"], 2)
            cands = rep["candidates"]
            self.assertEqual(len(cands), 2)

            # #1 ranked chain should be the 3-op rmsnorm -> rope -> quantize chain
            top = cands[0]
            self.assertEqual(top["kernels"], ["rmsnorm_fwd", "apply_rope_kernel", "fp8_quantize_kernel"])
            self.assertEqual(top["fusion_pattern"], "rmsnorm_rope_quant_fusion")
            self.assertEqual(top["occurrences"], 4)
            self.assertGreater(top["est_saved_us_per_round"], 10.0)
            self.assertGreater(top["est_total_saved_us"], cands[1]["est_total_saved_us"])
            self.assertGreater(top["est_reclaimable_dram_bytes_per_round"], 0)

            # #2 ranked chain should be add_residual -> rmsnorm
            second = cands[1]
            self.assertEqual(second["kernels"], ["add_residual_kernel", "rmsnorm_fwd"])
            self.assertEqual(second["fusion_pattern"], "residual_rmsnorm_fusion")
            self.assertEqual(second["occurrences"], 4)

            # Heavy GEMM and isolated >15us-gap kernel must never appear in fusion chains
            all_fused_kernels = {k for c in cands for k in c["kernels"]}
            self.assertNotIn("cutlass_gemm_bf16", all_fused_kernels)
            self.assertNotIn("silu_mul_kernel", all_fused_kernels)

            # Plain-text output check
            rc_t, out_t, _ = _run_cli([
                "surrogate", "fusion-hints",
                "--sqlite", str(db_path),
                "--min-gap-us", "15",
            ])
            self.assertEqual(rc_t, 0)
            self.assertIn("rmsnorm_rope_quant_fusion", out_t)


class TestAntiRewardHackingFuzzSpec(unittest.TestCase):
    def test_deterministic_reproducibility_coverage_and_header_emission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hdr_path = Path(td) / "gemv_fuzz.cuh"

            rc1, out1, err1 = _run_cli([
                "fuzz-spec",
                "--op", "gemv",
                "--shapes", "1,4096,14336",
                "--seed", "42",
                "--emit-header", str(hdr_path),
                "--json",
            ])
            self.assertEqual(rc1, 0, err1)
            spec1 = json.loads(out1)

            # Repeat with identical seed -> byte-identical cases & digest
            spec2 = fuzz_harness.generate_fuzz_spec(op="gemv", shapes="1,4096,14336", seed=42)
            self.assertEqual(spec1["deterministic_spec_digest"], spec2["deterministic_spec_digest"])
            self.assertEqual(spec1["cases"], spec2["cases"])

            # Different seed -> different digest and case seeds
            spec3 = fuzz_harness.generate_fuzz_spec(op="gemv", shapes="1,4096,14336", seed=99)
            self.assertNotEqual(spec1["deterministic_spec_digest"], spec3["deterministic_spec_digest"])

            # Verify all 8 prime/odd tails covered
            tail_ids = {c["case_id"] for c in spec1["cases"] if c["category"] == "prime_odd_tail"}
            for tail in (1, 3, 7, 17, 63, 127, 255, 257):
                self.assertIn(f"tail_prime_odd_{tail}", tail_ids)

            # Verify all 5 adversarial distributions covered
            dists = {c["distribution"] for c in spec1["cases"]}
            for req_d in (
                "all_zeros",
                "subnormals",
                "large_magnitude_fp16_edge",
                "alternating_sign_cancellation",
                "randomized_seed_hashes",
            ):
                self.assertIn(req_d, dists)

            # Verify non-contiguous strides and non-power-of-two cases exist
            self.assertTrue(any(not c["strides"]["contiguous"] for c in spec1["cases"]))
            self.assertTrue(any(c["category"] == "non_power_of_two" for c in spec1["cases"]))

            # Verify emitted C++/CUDA header exists and has required anti-cheating primitives
            self.assertTrue(hdr_path.is_file())
            hdr_text = hdr_path.read_text(encoding="utf-8")
            for sym in (
                "#pragma once",
                "namespace cuda_xray_fuzz",
                "splitmix64",
                "fill_distribution",
                "check_canary_guards",
                "compute_checksum_f64",
                "verify_against_fp64_ref",
                "kFuzzCases",
            ):
                self.assertIn(sym, hdr_text)

            # CPU-only host C++ syntax check if g++ is available (never invokes nvcc/GPU)
            gxx = shutil.which("g++")
            if gxx:
                proc = subprocess.run(
                    [gxx, "-std=c++17", "-x", "c++", "-fsyntax-only", str(hdr_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"g++ syntax check failed:\n{proc.stderr}")

    def test_all_supported_ops_parse_cleanly(self) -> None:
        op_shapes = {
            "gemv": "1,4096,4096",
            "gemm": "128,4096,4096",
            "gqa": "32,2048,128",
            "moe": "64,4096,14336",
            "norm": "2,128,4096",
            "elementwise": "64,4096,1",
        }
        for op_name, shape_str in op_shapes.items():
            spec = fuzz_harness.generate_fuzz_spec(op=op_name, shapes=shape_str, seed=7)
            self.assertTrue(spec["ok"])
            self.assertEqual(spec["op"], op_name)
            self.assertGreaterEqual(spec["case_count"], 17)


if __name__ == "__main__":
    unittest.main()
