"""Unit tests for cuda-xray v0.6.2 overnight post-mortem fixes (CPU-only)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import types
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

import cuda_xray
from cuda_xray.ablate import (
    analyze_ablation,
    check_assert_active_kernels,
    plan_ablation,
    run_ablation,
)
from cuda_xray.agent_workflow import (
    _classify_bottleneck_tier,
    _clean_kernel_display_name,
    _group_kernels_by_base_symbol,
    _lint_blackwell_antipatterns,
    _lint_divergent_syncthreads_source,
    _lint_predicated_bar_sync_ptx,
    format_dev_check_summary,
    run_dev_check,
    run_graduate,
    run_next,
)
from cuda_xray.bench_kernel import (
    generate_odd_tail_fuzz_shapes,
    run_bench_kernel,
    run_bench_kernel_graduate,
)
from cuda_xray.cli import build_parser


def _create_min_nsys_sqlite(path: Path, kernel_rows: list[tuple[str, int, int, int]]) -> None:
    """Create a minimal CUPTI_ACTIVITY_KIND_KERNEL sqlite db for CPU unit tests.

    kernel_rows: list of (name, calls, dur_ns_each, grid_x).
    """
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        con.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER,
                end INTEGER,
                deviceId INTEGER,
                contextId INTEGER,
                streamId INTEGER,
                correlationId INTEGER,
                globalPid INTEGER,
                demangledName INTEGER,
                shortName INTEGER,
                gridX INTEGER,
                gridY INTEGER,
                gridZ INTEGER,
                blockX INTEGER,
                blockY INTEGER,
                blockZ INTEGER,
                registersPerThread INTEGER,
                staticSharedMemory INTEGER,
                dynamicSharedMemory INTEGER,
                localMemoryPerThread INTEGER,
                localMemoryTotal INTEGER,
                graphNodeId INTEGER
            )
            """
        )
        t_cur = 1_000_000
        str_id = 1
        corr = 1
        for name, calls, dur_ns, grid_x in kernel_rows:
            con.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (str_id, name))
            for _ in range(calls):
                con.execute(
                    """
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL (
                        start, end, deviceId, contextId, streamId, correlationId, globalPid,
                        demangledName, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ,
                        registersPerThread, staticSharedMemory, dynamicSharedMemory,
                        localMemoryPerThread, localMemoryTotal, graphNodeId
                    ) VALUES (?, ?, 0, 1, 7, ?, 1, ?, ?, ?, 1, 1, 128, 1, 1, 64, 16384, 0, 0, 0, 1)
                    """,
                    (t_cur, t_cur + dur_ns, corr, str_id, str_id, grid_x),
                )
                t_cur += dur_ns + 1_000
                corr += 1
            str_id += 1
        con.commit()
    finally:
        con.close()


class TestV062Version(unittest.TestCase):
    def test_version_is_062(self) -> None:
        self.assertEqual(cuda_xray.__version__, "0.7.0")


class TestV062AblateAssertActive(unittest.TestCase):
    def test_check_assert_active_sqlite_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "ablate.sqlite"
            _create_min_nsys_sqlite(
                db,
                [
                    ("exl3_kv_pair_k4_1launch_had128", 0, 5000, 16),
                    ("muse_head_norm_rope_qk_kernel", 48, 1500, 64),
                ],
            )
            ok_pass, rep_pass = check_assert_active_kernels(
                ["muse_head_norm_rope"],
                nsys_sqlite=db,
            )
            self.assertTrue(ok_pass)
            self.assertEqual(rep_pass["verdict"], "ACTIVE")
            self.assertEqual(rep_pass["counts"]["muse_head_norm_rope"], 48)
            self.assertEqual(rep_pass["missing"], [])

            ok_fail, rep_fail = check_assert_active_kernels(
                ["muse_head_norm_rope", "exl3_kv_pair_k4_1launch_had128"],
                nsys_sqlite=db,
            )
            self.assertFalse(ok_fail)
            self.assertEqual(rep_fail["verdict"], "NOT_ACTIVE")
            self.assertEqual(rep_fail["missing"], ["exl3_kv_pair_k4_1launch_had128"])

    def test_check_assert_active_csv_json_and_text_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "kern.csv"
            csv_p.write_text(
                "Name,Instances,Total Time (ns)\n"
                "muse_head_norm_rope_qk_kernel,120,180000\n"
                "other_kernel,10,5000\n",
                encoding="utf-8",
            )
            ok_c, rep_c = check_assert_active_kernels(["muse_head_norm_rope"], nsys_csv=csv_p)
            self.assertTrue(ok_c)
            self.assertEqual(rep_c["counts"]["muse_head_norm_rope"], 120)

            json_p = Path(td) / "summary.json"
            json_p.write_text(
                json.dumps({"top_kernels": [{"short_name": "active_gemv", "calls": 32}]}),
                encoding="utf-8",
            )
            ok_j, rep_j = check_assert_active_kernels(["active_gemv"], nsys_summary=json_p)
            self.assertTrue(ok_j)
            self.assertEqual(rep_j["counts"]["active_gemv"], 32)

            txt_p = Path(td) / "stats.txt"
            txt_p.write_text(
                " Time (%)  Total Time (ns)  Instances   Avg (ns)  Name\n"
                "     45.0        500000000         64       7812  active_gemv_k4\n",
                encoding="utf-8",
            )
            ok_t, rep_t = check_assert_active_kernels(["active_gemv_k4"], nsys_summary=txt_p)
            self.assertTrue(ok_t)
            self.assertEqual(rep_t["counts"]["active_gemv_k4"], 64)

            ok_miss, rep_miss = check_assert_active_kernels(["unwired_kernel"], nsys_summary=txt_p)
            self.assertFalse(ok_miss)
            self.assertEqual(rep_miss["verdict"], "NOT_ACTIVE")
            self.assertEqual(rep_miss["missing"], ["unwired_kernel"])

    def test_check_assert_active_without_trace_source_fails_closed(self) -> None:
        ok, rep = check_assert_active_kernels(["some_kernel"])
        self.assertFalse(ok)
        self.assertEqual(rep["verdict"], "NOT_ACTIVE")
        self.assertEqual(rep["reason"], "NO_TRACE_SOURCE")

    def test_run_ablation_backward_compat_and_assert_active_failure(self) -> None:
        plan = plan_ablation(["a", "b"], design="loo", direction="lower")

        def _fake_runner(argv, **kwargs):
            return types.SimpleNamespace(returncode=0, stdout="12.3\n", stderr="")

        # Omitted --assert-active stays backward compatible
        res_bc = run_ablation(plan=plan, cmd_template="./bench {exp_flags}", run_fn=_fake_runner)
        self.assertTrue(res_bc["ok"])
        self.assertEqual(res_bc["exit_code"], 0)
        self.assertNotIn("assert_active", res_bc)

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "trace.sqlite"
            _create_min_nsys_sqlite(db, [("other_kernel", 5, 1000, 8)])
            res_na = run_ablation(
                plan=plan,
                cmd_template="./bench {exp_flags}",
                assert_active=["exl3_kv_pair_k4_1launch_had128"],
                nsys_sqlite=db,
                run_fn=_fake_runner,
            )
            self.assertFalse(res_na["ok"])
            self.assertEqual(res_na["verdict"], "NOT_ACTIVE")
            self.assertEqual(res_na["exit_code"], 2)
            self.assertEqual(res_na["assert_active"]["missing"], ["exl3_kv_pair_k4_1launch_had128"])

    def test_analyze_ablation_assert_active_sets_not_active(self) -> None:
        plan = plan_ablation(["a", "b"], design="loo", direction="lower")
        results = {
            "schema": "cuda-xray-ablate-results/1",
            "toggles": ["a", "b"],
            "design": "loo",
            "direction": "lower",
            "runs": [
                {**r, "metric": 10.0 - idx * 0.5, "samples": [10.0 - idx * 0.5]}
                for idx, r in enumerate(plan["runs"])
            ],
            "kernel_counts": {"unrelated_kernel": 10},
        }
        an = analyze_ablation(results, assert_active=["missing_fused_kernel"])
        self.assertFalse(an["ok"])
        self.assertEqual(an["verdict"], "NOT_ACTIVE")
        self.assertEqual(an["exit_code"], 2)
        self.assertIn("[NOT_ACTIVE]", an["summary_text"])

    def test_cli_ablate_accepts_repeatable_assert_active(self) -> None:
        parser = build_parser()
        args_run = parser.parse_args([
            "ablate", "run",
            "--plan", "plan.json",
            "--cmd-template", "./probe {exp_flags}",
            "--assert-active", "k_alpha",
            "--assert-active", "k_beta",
            "--nsys-sqlite", "trace.sqlite",
            "--decode-only",
        ])
        self.assertEqual(args_run.assert_active, ["k_alpha", "k_beta"])
        self.assertEqual(args_run.nsys_sqlite, "trace.sqlite")
        self.assertTrue(args_run.decode_only)


class TestV062SyncLintAndOddTailFuzz(unittest.TestCase):
    def test_odd_block_lm_head_n202112_divergent_syncthreads_fails(self) -> None:
        # Synthetic regression mimicking odd-block lm_head N=202112 deadlock
        bad_src_guarded = """
__global__ void exl3_trellis_gemv_k6_lmhead_quad_argmax(const float* x, float* out, int N) {
    int n_blk = blockIdx.x;
    bool active = (n_blk < (N >> 7));
    if (active) {
        float acc = x[threadIdx.x];
        __syncthreads();
        out[n_blk] = acc;
    }
}
"""
        blockers = _lint_divergent_syncthreads_source(bad_src_guarded)
        self.assertTrue(len(blockers) >= 1)
        self.assertEqual(blockers[0]["code"], "DIVERGENT_SYNCTHREADS")
        self.assertEqual(blockers[0]["line"], 7)
        self.assertEqual(blockers[0]["location"], "line 7")

        # Also test divergent early return before __syncthreads()
        bad_src_early_ret = """
__global__ void lmhead_early_ret(const float* x, float* out, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    __syncthreads();
    out[row] = x[row];
}
"""
        ret_blockers = _lint_divergent_syncthreads_source(bad_src_early_ret)
        self.assertTrue(len(ret_blockers) >= 1)
        self.assertEqual(ret_blockers[0]["code"], "DIVERGENT_SYNCTHREADS")
        self.assertEqual(ret_blockers[0]["line"], 5)

        # Verify through _lint_blackwell_antipatterns + summary formatting
        all_b, _ = _lint_blackwell_antipatterns(
            source_text=bad_src_guarded,
            ptx_text=None,
            arch="sm_120a",
            kernel_rec={"registers": 64, "local_mem_bytes": 0, "spill_stores": 0, "spill_loads": 0},
        )
        self.assertTrue(any(b["code"] == "DIVERGENT_SYNCTHREADS" for b in all_b))
        summary = format_dev_check_summary({
            "verdict": "FIX_BEFORE_GPU",
            "short_name": "lmhead_quad_argmax",
            "arch": "sm_120a",
            "input": "lmhead.cu",
            "blockers": all_b,
            "warnings": [],
        })
        self.assertIn("FIX_BEFORE_GPU", summary)
        self.assertIn("line 7", summary)

    def test_predicated_ptx_bar_sync_fails(self) -> None:
        ptx = """
.visible .entry lmhead_bad() {
    .reg .pred %p<2>;
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 bar.sync 0;
    ret;
}
"""
        blockers = _lint_predicated_bar_sync_ptx(ptx)
        self.assertEqual(len(blockers), 1)
        self.assertEqual(blockers[0]["code"], "PREDICATED_BAR_SYNC")
        self.assertEqual(blockers[0]["line"], 5)
        self.assertEqual(blockers[0]["location"], "line 5")

    def test_clean_cta_uniform_n_blk_base_loop_passes(self) -> None:
        clean_src = """
__global__ void exl3_trellis_gemv_k6_lmhead_clean(const float* x, float* out, int N, int n_blk_base) {
    int tid = threadIdx.x;
    for (int n_blk = blockIdx.x; n_blk < n_blk_base; n_blk += gridDim.x) {
        bool active = (n_blk < (N >> 7));
        float acc = 0.0f;
        if (active) {
            acc = x[tid] * 2.0f;
        }
        __syncthreads();
        if (active) {
            out[n_blk] = acc;
        }
    }
}
"""
        blockers = _lint_divergent_syncthreads_source(clean_src)
        self.assertEqual(blockers, [])

        all_b, _ = _lint_blackwell_antipatterns(
            source_text=clean_src,
            ptx_text=".entry k() {\n    bar.sync 0;\n    ret;\n}\n",
            arch="sm_120a",
            kernel_rec={"registers": 64, "local_mem_bytes": 0, "spill_stores": 0, "spill_loads": 0},
        )
        self.assertEqual(all_b, [])

    def test_odd_tail_fuzz_shapes_and_race_cli(self) -> None:
        shapes = generate_odd_tail_fuzz_shapes(["M=1,N=4096,K=512"])
        for m in (1, 3, 15, 17):
            self.assertIn(f"M={m},N=384,K=512", shapes)
            self.assertIn(f"M={m},N=202112,K=512", shapes)
        # Confirm odd N>>7
        self.assertEqual((384 >> 7) % 2, 1)
        self.assertEqual((202112 >> 7) % 2, 1)

        parser = build_parser()
        args = parser.parse_args([
            "race",
            "--baseline", "b.cu",
            "--candidate", "c.cu",
            "--fuzz-odd-tails",
            "--no-gpu",
        ])
        self.assertTrue(args.fuzz_odd_tails)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base.cu"
            cand = Path(td) / "cand.cu"
            base.write_text("__global__ void k() {}\n", encoding="utf-8")
            cand.write_text("__global__ void k() {}\n", encoding="utf-8")
            res = run_bench_kernel(
                baseline=base,
                candidate=cand,
                shapes=["M=1,N=4096"],
                no_gpu=True,
                fuzz_odd_tails=True,
                skip_dev_check=True,
            )
            self.assertIn("M=17,N=202112", res["shapes"])
            self.assertIn("M=3,N=384", res["shapes"])

    def test_p0_1_graduate_fuzz_odd_tails_populates_ephemeral_diff_spec_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_cu = Path(td) / "base.cu"
            cand_cu = Path(td) / "cand.cu"
            base_cu.write_text("__global__ void my_k() {}\n", encoding="utf-8")
            cand_cu.write_text("__global__ void my_k() {}\n", encoding="utf-8")

            captured_specs: list[dict] = []

            def _fake_analyze(*args, **kwargs):
                return {"ok": True, "kernels": [{"kernel": "my_k"}]}

            def _fake_compile(p, **kwargs):
                return p, None, {}

            def _fake_diff_pass(spec, out_path=None):
                captured_specs.append(spec)
                cases = spec.get("cases") or []
                return {
                    "ok": True,
                    "parity_passed": True,
                    "cases_executed": len(cases),
                    "cases_tested": [{"label": c["label"], "shape": c["shape"]} for c in cases],
                }

            def _fake_diff_missing(spec, out_path=None):
                return {
                    "ok": True,
                    "parity_passed": True,
                    "cases_executed": 1,
                    "cases_tested": [{"label": "deployment", "shape": spec["base_shape"]}],
                }

            def _fake_pick(spec, diff_receipt=None, out_path=None):
                return {"ok": True, "winner_selected": True, "status": "WINNER", "winner_label": "candidate"}

            def _fake_grad(**kwargs):
                return {"ok": True, "verdict": "GRADUATED"}

            # 1. dry_run_plan populates ephemeral_diff_spec['cases'] with all 12 odd-tail shapes
            plan_res = run_bench_kernel_graduate(
                baseline=base_cu,
                candidate=cand_cu,
                entry="my_k",
                arch="sm_120a",
                shapes=["M=1,N=4096"],
                fuzz_odd_tails=True,
                dry_run_plan=True,
                analyze_fn=_fake_analyze,
            )
            self.assertTrue(plan_res["odd_tail_fuzz_enabled"])
            plan_cases = plan_res["ephemeral_diff_spec"].get("cases") or []
            self.assertEqual(len(plan_cases), 12)
            plan_shapes = [c["shape"] for c in plan_cases]
            self.assertIn({"M": 17, "N": 202112}, plan_shapes)
            self.assertIn({"M": 3, "N": 384}, plan_shapes)

            # 2. Live run passes all 12 cases to diff-test and succeeds when all executed
            ok_res = run_bench_kernel_graduate(
                baseline=base_cu,
                candidate=cand_cu,
                entry="my_k",
                arch="sm_120a",
                shapes=["M=1,N=4096"],
                fuzz_odd_tails=True,
                analyze_fn=_fake_analyze,
                compile_fn=_fake_compile,
                diff_fn=_fake_diff_pass,
                pick_fn=_fake_pick,
                graduate_fn=_fake_grad,
            )
            self.assertTrue(ok_res["ok"])
            self.assertTrue(ok_res["odd_tail_fuzz_enabled"])
            self.assertEqual(len(captured_specs[0].get("cases") or []), 12)

            # 3. Fails closed when diff-test did not execute all fuzz cases
            fail_res = run_bench_kernel_graduate(
                baseline=base_cu,
                candidate=cand_cu,
                entry="my_k",
                arch="sm_120a",
                shapes=["M=1,N=4096"],
                fuzz_odd_tails=True,
                analyze_fn=_fake_analyze,
                compile_fn=_fake_compile,
                diff_fn=_fake_diff_missing,
                pick_fn=_fake_pick,
                graduate_fn=_fake_grad,
            )
            self.assertFalse(fail_res["ok"])
            self.assertEqual(fail_res["exit_code"], 2)
            self.assertEqual(fail_res["failed_stage"], "diff_test_odd_tail_fuzz")
            self.assertFalse(fail_res["odd_tail_fuzz_enabled"])

    def test_p0_2_divergent_syncthreads_no_leak_across_namespace_and_extern_c(self) -> None:
        src = """
namespace muse {
extern "C" {
__device__ float helper_clamp(const float* x, int idx, int n) {
    if (idx >= n) return 0.0f;
    return x[idx];
}

__global__ void clean_sibling_kernel(const float* x, float* out, int n) {
    float v = helper_clamp(x, threadIdx.x, n);
    __syncthreads();
    out[threadIdx.x] = v;
}

__global__ void bad_sibling_kernel(const float* x, float* out, int n) {
    if (threadIdx.x >= n) return;
    __syncthreads();
    out[threadIdx.x] = x[threadIdx.x];
}
}
}
"""
        blockers = _lint_divergent_syncthreads_source(src)
        # Only bad_sibling_kernel should be flagged; clean_sibling_kernel must NOT fail
        self.assertEqual(len(blockers), 1)
        self.assertEqual(blockers[0]["code"], "DIVERGENT_SYNCTHREADS")
        self.assertEqual(blockers[0]["line"], 17)

    def test_p0_3_nsys_csv_instances_zero_fails_not_active(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "nsys_zero.csv"
            csv_p.write_text(
                "Time (%),Total Time (ns),Instances,Avg (ns),Name\n"
                "0.0,0,0,0,exl3_kv_pair_k4_1launch_had128\n"
                "100.0,500000,10,50000,other_active_kernel\n",
                encoding="utf-8",
            )
            ok, rep = check_assert_active_kernels(
                ["exl3_kv_pair_k4_1launch_had128"],
                nsys_csv=csv_p,
            )
            self.assertFalse(ok)
            self.assertEqual(rep["verdict"], "NOT_ACTIVE")
            self.assertEqual(rep["counts"]["exl3_kv_pair_k4_1launch_had128"], 0)
            self.assertEqual(rep["missing"], ["exl3_kv_pair_k4_1launch_had128"])


class TestV062GraduateBaselineAndFusionGuard(unittest.TestCase):
    def _make_fake_graduate_inputs(self, td: Path) -> tuple[Path, Path, Path, Path]:
        base_cu = td / "base.cu"
        cand_cu = td / "cand.cu"
        ptx = td / "cand.ptx"
        pick_p = td / "pick.json"
        diff_p = td / "diff.json"
        base_cu.write_text("__global__ void my_k() {}\n", encoding="utf-8")
        cand_cu.write_text("__global__ void my_k() {}\n", encoding="utf-8")
        ptx.write_text(".visible .entry my_k() { ret; }\n", encoding="utf-8")
        pick_p.write_text(
            json.dumps({"ok": True, "winner_selected": True, "speedup_pct": 12.5}),
            encoding="utf-8",
        )
        diff_p.write_text(
            json.dumps({"ok": True, "parity_passed": True, "kl_divergence": 0.0}),
            encoding="utf-8",
        )
        return base_cu, cand_cu, pick_p, diff_p

    def test_graduate_blocks_untuned_eager_and_breaks_fusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_cu, cand_cu, pick_p, diff_p = self._make_fake_graduate_inputs(Path(td))
            ptx = Path(td) / "cand.ptx"

            res_untuned = run_graduate(
                ptx_path=ptx,
                arch="sm_120a",
                entry="my_k",
                pick_json=pick_p,
                diff_receipt=diff_p,
                baseline_kind="untuned",
            )
            self.assertFalse(res_untuned["ok"])
            self.assertEqual(res_untuned["exit_code"], 2)
            self.assertEqual(res_untuned["baseline_kind"], "untuned")
            self.assertIn("PROVISIONAL_MICRO_ONLY", json.dumps(res_untuned["failed_gates"]))
            self.assertIn("ablate run --assert-active", str(res_untuned["graduation_guard"]["recommended_action"]))

            res_fusion = run_graduate(
                ptx_path=ptx,
                arch="sm_120a",
                entry="my_k",
                pick_json=pick_p,
                diff_receipt=diff_p,
                baseline_kind="autotuned",
                breaks_fusion=True,
            )
            self.assertFalse(res_fusion["ok"])
            self.assertEqual(res_fusion["exit_code"], 2)
            self.assertTrue(res_fusion["breaks_fusion"])
            self.assertFalse(res_fusion["graduation_guard"]["allowed_graduate"])

            # Verify bench-kernel --graduate guard emits PROVISIONAL_MICRO_ONLY
            def _fake_analyze(*args, **kwargs):
                return {"ok": True, "kernels": [{"kernel": "my_k"}]}

            def _fake_compile(p, **kwargs):
                return p, None, {}

            def _fake_diff(spec, out_path=None):
                return {"ok": True, "parity_passed": True}

            def _fake_pick(spec, diff_receipt=None, out_path=None):
                return {"ok": True, "winner_selected": True, "status": "WINNER", "winner_label": "candidate"}

            def _fake_grad(**kwargs):
                return {"ok": True, "verdict": "GRADUATED"}

            res_bg = run_bench_kernel_graduate(
                baseline=base_cu,
                candidate=cand_cu,
                entry="my_k",
                arch="sm_120a",
                baseline_kind="eager",
                breaks_fusion=True,
                analyze_fn=_fake_analyze,
                compile_fn=_fake_compile,
                diff_fn=_fake_diff,
                pick_fn=_fake_pick,
                graduate_fn=_fake_grad,
            )
            self.assertFalse(res_bg["ok"])
            self.assertEqual(res_bg["verdict"], "PROVISIONAL_MICRO_ONLY")
            self.assertEqual(res_bg["exit_code"], 2)
            self.assertEqual(res_bg["baseline_kind"], "eager")
            self.assertTrue(res_bg["breaks_fusion"])
            self.assertIn("PROVISIONAL_MICRO_ONLY", res_bg["summary_text"])
            self.assertIn("ablate run --assert-active", res_bg["summary_text"])

    def test_cli_race_and_graduate_parse_baseline_kind_and_breaks_fusion(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "race", "--graduate",
            "--baseline", "b.cu",
            "--candidate", "c.cu",
            "--baseline-kind", "untuned",
            "--breaks-fusion",
            "--dry-run-plan",
        ])
        self.assertEqual(args.baseline_kind, "untuned")
        self.assertTrue(args.breaks_fusion)


class TestV062CutlassGroupingAndRooflineStop(unittest.TestCase):
    def test_cutlass_b12x_mangled_names_disambiguated(self) -> None:
        # Modeled on real xray_df2_c1.json top kernels
        kernels = [
            {
                "kernel": "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a16kernelgemmW4A16GemmKernel_object_at__tensorptrf16gmemalign16o1_tensorptrf16gmemalign16o1_tensorptri32gmemalign16o166133761_tensorptrf16gmem_0",
                "calls": 12636,
                "total_us": 668000.032,
                "exclusive_us": 668000.032,
                "critical_path_us": 668000.032,
                "avg_us": 52.865,
                "grid_ctas": 156,
                "shared_mem_bytes": 26624,
                "registers_per_thread": 255,
                "nvtx_op": "q_proj",
            },
            {
                "kernel": "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a16kernelgemmW4A16GemmKernel_object_at__tensorptrf16gmemalign16o1_tensorptrf16gmemalign16o1_tensorptri32gmemalign16o34078721_tensorptrf16gmema_0",
                "calls": 12634,
                "total_us": 197748.887,
                "exclusive_us": 197748.887,
                "critical_path_us": 197748.887,
                "avg_us": 15.652,
                "grid_ctas": 128,
                "shared_mem_bytes": 34816,
                "registers_per_thread": 198,
            },
            {
                "kernel": "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a16kernelgemmW4A16GemmKernel_object_at__tensorptrf16gmemalign16o1_tensorptrf16gmemalign16o1_tensorptri32gmemalign16o2129921_tensorptrf16gmemal_0",
                "calls": 8422,
                "total_us": 119943.922,
                "exclusive_us": 119943.922,
                "critical_path_us": 119943.922,
                "avg_us": 14.242,
                "grid_ctas": 8,
                "shared_mem_bytes": 34816,
                "registers_per_thread": 96,
            },
            {
                "kernel": "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a16kernelgemmW4A16GemmKernel_object_at__tensorptrf16gmemalign16o1_tensorptrf16gmemalign16o1_tensorptri32gmemalign16o2522357761_tensorptrf16gme_0",
                "calls": 159,
                "total_us": 100117.25,
                "exclusive_us": 100117.25,
                "critical_path_us": 100117.25,
                "avg_us": 629.668,
                "grid_ctas": 376,
                "shared_mem_bytes": 43008,
                "registers_per_thread": 130,
            },
            {
                "kernel": "kernel_cutlass_kernel_nwarp_b12xgemmblockscaled_nvfp4_tc_gemvNVFP4MultiRowTCGemvKernel_object_at__tensorptrbf16gmemalign16oi641_ptri8gmemalign16_ptri8gmemalign16_ptrf32gmem_tensorptrbf16g_0",
                "calls": 1254,
                "total_us": 76260.989,
                "exclusive_us": 76260.989,
                "critical_path_us": 76260.989,
                "avg_us": 60.814,
                "grid_ctas": 624,
                "shared_mem_bytes": 16400,
                "registers_per_thread": 64,
            },
        ]
        # Display name extraction should yield concise op names
        sn0, bn0 = _clean_kernel_display_name(
            mangled=kernels[0]["kernel"],
            demangled=kernels[0]["kernel"],
            short_name=kernels[0]["kernel"],
            kernel=kernels[0]["kernel"],
        )
        self.assertEqual(sn0, "W4A16GemmKernel")
        self.assertEqual(bn0, "W4A16GemmKernel")

        # Grouping must keep all 5 distinct kernels separate with readable distinct labels
        grouped = _group_kernels_by_base_symbol(kernels)
        self.assertEqual(len(grouped), 5)
        labels = [g["short_name"] for g in grouped]
        self.assertEqual(len(set(labels)), 5)
        self.assertIn("q_proj", labels[0])
        self.assertIn("g156", labels[0])
        self.assertIn("g128", labels[1])
        self.assertIn("g8", labels[2])
        self.assertIn("g376", labels[3])
        self.assertTrue(labels[4].startswith("NVFP4MultiRowTCGemvKernel["))
        for lbl in labels:
            self.assertLess(len(lbl), 80)

    def test_roofline_stop_suppresses_register_pressure_hint_at_85pct_bw(self) -> None:
        trace = {"gpu_idle_pct": 5.0, "host_sync_calls": 0, "eager_launches": 0, "total_launches": 100}
        roof_kernel = {
            "short_name": "lm_head_6bpw",
            "calls": 100,
            "avg_us": 500.0,
            "graph_calls": 100,
            "registers_per_thread": 255,
            "local_mem_per_thread": 0,
            "shared_mem_bytes": 32768,
            "grid_ctas": 156,
            "est_bw_pct": 89.3,
        }
        res_roof = _classify_bottleneck_tier(trace, roof_kernel, 70.0, None)
        self.assertTrue(res_roof["roofline_stop"])
        self.assertIn("ROOFLINE_STOP", res_roof["rewrite_hint"])
        self.assertNotIn("cut register pressure", res_roof["rewrite_hint"].lower())
        self.assertNotIn("increase split-k", res_roof["rewrite_hint"].lower())

        low_bw_kernel = dict(roof_kernel, short_name="q_proj", est_bw_pct=47.5)
        res_low = _classify_bottleneck_tier(trace, low_bw_kernel, 70.0, None)
        self.assertFalse(res_low["roofline_stop"])
        self.assertIn("cut register pressure", res_low["rewrite_hint"].lower())


if __name__ == "__main__":
    unittest.main()
