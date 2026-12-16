"""Permanent adversarial regression tests covering all 5 P0, 8 P1, and P2 findings from Review 1.

100% CPU-only (zero GPU calls, zero network calls). Maps each review finding directly to
assertions proving invalid evidence can never authorize timing, dossiers, or cache writes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest

from cuda_xray.analyzer import analyze_file, parse_ptx
from cuda_xray.capture import capture_from_nsys_csv, replay_capture
from cuda_xray.chip_profiles import (
    TARGET_ARCHS,
    build_chip_info,
    compute_occupancy,
    resolve_chip_profile,
)
from cuda_xray.cli import main as cli_main
from cuda_xray.diff_tester import (
    compare_outputs,
    pack_elements,
    run_diff_test,
    verify_diff_receipt,
)
from cuda_xray.dossier import build_dossier, evaluate_pre_gate, record_attempt
from cuda_xray.pick import read_pick, run_pick
from cuda_xray.profiler import parse_ncu_csv, parse_nsys_timeline, run_profile
from cuda_xray.stats import holm_bonferroni_adjust, paired_speedup_stats, student_t_two_sided_p
from cuda_xray.toolchain import check_ab_toolchains, discover_cuda_tool

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"


def _stub_diff_ok(variant, shape, inputs, guarded_out, cbytes, out_bytes):
    return True, guarded_out[:cbytes] + b"\x00" * out_bytes + guarded_out[-cbytes:], dict(inputs), ""


def _make_base_spec(tmp: Path) -> dict:
    art = tmp / "artifact.bin"
    art.write_text("v1", encoding="utf-8")
    diff_script = tmp / "diff_runner.py"
    diff_script.write_text("print('ok')\n", encoding="utf-8")
    bench_script = tmp / "bench_runner.py"
    bench_script.write_text("print('ok')\n", encoding="utf-8")
    return {
        "id": "target",
        "device": {
            "name": "NVIDIA GeForce RTX 5090", "sm_arch": "sm_120a", "l2_cache_mib": 96.0,
            "device_index": 0, "device_uuid": "GPU-11111111-2222-3333-4444-555555555555",
        },
        "toolchain": {"cuda_version": "13.1.115", "sm_arch": "sm_120a", "cxx_id": "GNU", "cxx_version": "15.2.0", "flags": ["-O3"]},
        "base_shape": {"N": 4096},
        "output_dtype": "f32",
        "output_elements": "N",
        "atol": 0.0,
        "rtol": 0.0,
        "seed": 1337,
        "inputs": [
            {"name": "a", "elements": "N", "dtype": "f32", "init": "rand"},
            {"name": "b", "elements": "N", "dtype": "f32", "init": "rand"},
        ],
        "variants": [
            {
                "label": "A",
                "binary": str(art),
                "function_name": "A",
                "diff_cmd": [sys.executable, str(diff_script), "A"],
                "bench_cmd": [sys.executable, str(bench_script), "A"],
            },
            {
                "label": "B",
                "binary": str(art),
                "function_name": "B",
                "diff_cmd": [sys.executable, str(diff_script), "B"],
                "bench_cmd": [sys.executable, str(bench_script), "B"],
            },
        ],
    }


class TestP0_1_ReceiptStalenessAndMutations(unittest.TestCase):
    """P0-1: Every spec/receipt/artifact mutation MUST fail closed with zero benchmark calls and zero cache writes."""

    def test_all_spec_and_receipt_mutations_rejected_zero_bench_zero_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_base_spec(tmp)
            receipt = run_diff_test(spec, exec_fn=_stub_diff_ok)
            self.assertTrue(receipt["ok"])
            # Exact deployment N=4096 must be tested (not collapsed to 256!)
            tested_ns = {c["shape"]["N"] for c in receipt["cases_tested"]}
            self.assertIn(4096, tested_ns)
            # Vector residues 1, 2, 3 must all be covered for 1D N!
            residues = {c["shape"]["N"] % 4 for c in receipt["cases_tested"] if c["kind"] == "odd_tail"}
            self.assertEqual(residues, {1, 2, 3})

            mutations = [
                ("id", {**spec, "id": "other"}),
                ("base_shape", {**spec, "base_shape": {"N": 8192}}),
                ("output_dtype", {**spec, "output_dtype": "i8"}),
                ("atol", {**spec, "atol": 1e-3}),
                ("seed", {**spec, "seed": 99}),
                ("inputs", {**spec, "inputs": [spec["inputs"][0]]}),
                ("output_elements", {**spec, "output_elements": "N//2"}),
                ("variant_order", {**spec, "variants": list(reversed(spec["variants"]))}),
            ]
            for field in ("bench_cmd", "function_name", "diff_cmd"):
                m = deepcopy(spec)
                m["variants"][1][field] = "OTHER" if field == "function_name" else ["other_cmd"]
                mutations.append((f"variant_{field}", m))

            bench_calls = 0

            def forbid_bench(*_args):
                nonlocal bench_calls
                bench_calls += 1
                raise AssertionError("benchmark must never be called when diff receipt is stale/invalid")

            cache_path = tmp / "pick.json"
            for name, mut_spec in mutations:
                ok, errs = verify_diff_receipt(receipt, spec=mut_spec)
                self.assertFalse(ok, f"Mutation {name} unexpectedly passed verify_diff_receipt")
                res = run_pick(mut_spec, diff_receipt=receipt, bench_fn=forbid_bench, cache_path=cache_path)
                self.assertFalse(res["ok"], f"Mutation {name} unexpectedly passed run_pick")
                self.assertEqual(res["status"], "REFUSED_DIFF_TEST")

            # Editing ANY receipt field (device, cases_tested, tolerance, canary_bytes) invalidates receipt_sha256
            for rfield, rval in (("device", {}), ("cases_tested", []), ("tolerance", {}), ("canary_bytes_each_side", 0)):
                edited = deepcopy(receipt)
                edited[rfield] = rval
                ok, _ = verify_diff_receipt(edited, spec=spec)
                self.assertFalse(ok, f"Edited receipt field {rfield} unexpectedly verified")

            # Editing on-disk binary AND pinning old binary_sha256 MUST still fail!
            (tmp / "artifact.bin").write_text("v2_modified", encoding="utf-8")
            pinned_spec = deepcopy(spec)
            for v in pinned_spec["variants"]:
                v["binary_sha256"] = receipt["binaries"][v["label"]]["binary_sha256"]
            ok_pin, _ = verify_diff_receipt(pinned_spec and receipt, spec=pinned_spec)
            self.assertFalse(ok_pin)

            # Editing invoked bench_runner.py script MUST also invalidate receipt!
            (tmp / "artifact.bin").write_text("v1", encoding="utf-8")
            (tmp / "bench_runner.py").write_text("print('tampered_runner')\n", encoding="utf-8")
            ok_run, _ = verify_diff_receipt(receipt, spec=spec)
            self.assertFalse(ok_run)

            # Missing artifact file MUST refuse (never fall back to metadata hash)
            (tmp / "artifact.bin").unlink()
            ok_miss, _ = verify_diff_receipt(receipt, spec=spec)
            self.assertFalse(ok_miss)

            self.assertEqual(bench_calls, 0)
            self.assertFalse(cache_path.exists())


class TestP0_2_InputIntegritySizesAndTails(unittest.TestCase):
    """P0-2: Reject zero outputs, missing/deleted inputs, runner ok=false/wrong variant, and degenerate tails."""

    def test_zero_output_missing_inputs_and_subprocess_sabotage_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_base_spec(tmp)

            # Zero output elements rejected up front
            with self.assertRaises(ValueError):
                run_diff_test({**spec, "output_elements": 0}, exec_fn=_stub_diff_ok)

            # Missing/omitted post-execution inputs rejected
            r_miss = run_diff_test(spec, exec_fn=lambda *a: (*_stub_diff_ok(*a)[:2], {}, ""))
            self.assertFalse(r_miss["ok"])
            self.assertEqual(r_miss["bug_category"], "INPUT_MISSING_OR_DELETED")

            # Identical shapes bug: base_shape={"size": 128} MUST produce distinct aligned AND odd tail cases
            sz_spec = {
                **spec,
                "base_shape": {"size": 128},
                "output_elements": "size",
                "inputs": [{"name": "a", "elements": "size", "dtype": "f32", "init": "rand"}],
            }
            r_sz = run_diff_test(sz_spec, exec_fn=_stub_diff_ok)
            self.assertTrue(r_sz["ok"])
            aligned_shapes = [c["shape"] for c in r_sz["cases_tested"] if c["kind"] == "aligned"]
            odd_shapes = [c["shape"] for c in r_sz["cases_tested"] if c["kind"] == "odd_tail"]
            self.assertTrue(aligned_shapes and odd_shapes)
            self.assertNotEqual(aligned_shapes[0], odd_shapes[0])
            self.assertEqual({s["size"] % 4 for s in odd_shapes}, {1, 2, 3})

            # Subprocess repro: runner deletes input A and emits {"ok": false, "variant": "wrong"} with exit 0 -> MUST FAIL!
            sabotage = tmp / "sabotage.py"
            sabotage.write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                "out_f, in_a, lbl = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]\n"
                "d = out_f.read_bytes()\n"
                "out_f.write_bytes(d[:256] + in_a.read_bytes() + d[-256:])\n"
                "if lbl == 'B': in_a.unlink()\n"
                "print(json.dumps({'ok': False, 'variant': 'somethingElse'}))\n",
                encoding="utf-8",
            )
            sub_spec = deepcopy(spec)
            sub_spec["inputs"] = [{"name": "a", "elements": "N", "dtype": "f32", "init": "rand"}]
            for v in sub_spec["variants"]:
                v["diff_cmd"] = [sys.executable, str(sabotage), "{output_file}", "{input_a}", "{variant}"]
            r_sab = run_diff_test(sub_spec)
            self.assertFalse(r_sab["ok"])


class TestP0_3_TimingIntegrityAndDrift(unittest.TestCase):
    """P0-3: Reject wrong SM/device/variant/N, under-flushed reported L2, missing telemetry, and across-round drift."""

    def test_runner_mismatch_underflushed_l2_missing_telemetry_and_across_round_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_base_spec(tmp)
            receipt = run_diff_test(spec, exec_fn=_stub_diff_ok)
            cache = tmp / "pick.json"

            # 1. Repro from review: runner reports sm_86, wrong device/variant/n, L2=256 MiB, flush=160 MiB -> REFUSED
            def bad_runner(v, slot, warm, mib):
                return dict(
                    ok=True, median_us=100.0 if v["label"] == "A" else 80.0,
                    l2_flushed_bytes=mib << 20, l2_cache_bytes=256 << 20,
                    sm_arch="sm_86", device="wrong", variant="not_tested", n=1234,
                )

            r_bad = run_pick(spec, diff_receipt=receipt, bench_fn=bad_runner, cache_path=cache)
            self.assertFalse(r_bad["ok"])
            self.assertEqual(r_bad["status"], "REFUSED_RUNNER_MISMATCH")
            self.assertFalse(cache.exists())

            # 2. Matching identity, but runner reports 256 MiB L2 while only flushing 160 MiB -> REFUSED_L2_FLUSH_UNVERIFIED
            def _base_slot(v, slot, med, l2_b, flush_b, *, with_telem=True, run_nonce=None):
                t0 = time.time()
                time.sleep(0.001)
                t1 = time.time()
                ta = t0 + (t1 - t0) * 0.25
                tb = t0 + (t1 - t0) * 0.75
                d = dict(
                    ok=True, mode="bench", dtype="f32", output_elements=4096,
                    median_us=med, raw_samples_us=[med, med, med], iters=3,
                    l2_flushed_bytes=flush_b, l2_cache_bytes=l2_b,
                    sm_arch="sm_120a", device="NVIDIA GeForce RTX 5090", device_index=0,
                    device_uuid="GPU-11111111-2222-3333-4444-555555555555",
                    variant=v["label"], n=4096,
                    slot=slot, warmup=2,
                    run_nonce=run_nonce or os.environ.get("CUDA_XRAY_RUN_NONCE", ""),
                    measurement_start_s=t0, measurement_end_s=t1, timestamp=t1,
                )
                if with_telem:
                    d.update(
                        telemetry_device_uuid="GPU-11111111-2222-3333-4444-555555555555",
                        telemetry_sample_intervals_s=[[ta, tb]],
                        telemetry_timestamps_s=[tb],
                        clock_sm_mhz=2500.0, power_w=300.0, temp_c=60.0,
                    )
                return d

            def underflush_runner(v, slot, warm, mib):
                med = 100.0 if v["label"] == "A" else 80.0
                return _base_slot(v, slot, med, 256 << 20, 160 << 20)

            r_l2 = run_pick(spec, diff_receipt=receipt, l2_flush_mib=160, bench_fn=underflush_runner, cache_path=cache)
            self.assertFalse(r_l2["ok"])
            self.assertEqual(r_l2["status"], "REFUSED_L2_FLUSH_UNVERIFIED")
            self.assertFalse(cache.exists())

            # 3. Missing hardware telemetry (null clock/power/temp) -> REFUSED_MISSING_TELEMETRY
            def no_telem_runner(v, slot, warm, mib):
                med = 100.0 if v["label"] == "A" else 80.0
                return _base_slot(v, slot, med, 96 << 20, mib << 20, with_telem=False)

            r_nt = run_pick(spec, diff_receipt=receipt, l2_flush_mib=192, bench_fn=no_telem_runner, cache_path=cache)
            self.assertFalse(r_nt["ok"])
            self.assertEqual(r_nt["status"], "REFUSED_MISSING_TELEMETRY")
            self.assertFalse(cache.exists())

            # 4. Across-round baseline step (round 0: A=100,100; round 1: A=110,110 -> within-round drift 0%, across-round 9.5%) -> REJECTED_DRIFT
            a_times = iter([100.0, 100.0, 110.0, 110.0, 110.0, 110.0])

            def step_runner(v, slot, warm, mib):
                dur = 100.0 if warm else (next(a_times) if v["label"] == "A" else 80.0)
                return _base_slot(v, slot, dur, 96 << 20, mib << 20)

            r_step = run_pick(spec, diff_receipt=receipt, rounds=3, l2_flush_mib=192, bench_fn=step_runner, cache_path=cache)
            self.assertFalse(r_step["ok"])
            self.assertEqual(r_step["status"], "REJECTED_DRIFT")
            self.assertGreater(r_step["drift"]["across_round_timing_drift_pct"], 2.0)
            self.assertFalse(cache.exists())


class TestP0_4_DossierGateAndConcurrency(unittest.TestCase):
    """P0-4: Block unmeasured/wrong-target/ambiguous/malformed/forced/concurrent bypasses."""

    def test_block_missing_evidence_wrong_target_malformed_force_and_concurrency(self) -> None:
        # Missing evidence -> BLOCK_MISSING_EVIDENCE (never PASS_UNMEASURED!)
        g_empty = evaluate_pre_gate()
        self.assertFalse(g_empty["passed"])
        self.assertEqual(g_empty["status"], "BLOCK_MISSING_EVIDENCE")

        # Out-of-range / NaN percentages rejected
        with self.assertRaises(ValueError):
            evaluate_pre_gate(sol_bw_pct=float("nan"))
        with self.assertRaises(ValueError):
            evaluate_pre_gate(sol_bw_pct=120.0)

        # Unrounded threshold check: 85.001% SOL -> headroom 14.999% < 15.0% -> BLOCK!
        g_edge = evaluate_pre_gate(sol_bw_pct=85.001, e2e_share_pct=1.999)
        self.assertFalse(g_edge["passed"])

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wm = tmp / "wm.json"

            # Wrong-target NCU mismatch: A=30%, B=98% -> B MUST get B's 98% (BLOCK_SOL_SATURATED), NOT A's 30%!
            ncu = parse_ncu_csv(
                '"ID","Kernel Name","Metric Name","Metric Value"\n'
                '"1","A","sol_bw_pct","30"\n'
                '"2","B","sol_bw_pct","98"\n'
            )
            d_b = build_dossier(kernel_name="B", profile={"kernel_metrics": ncu}, world_model_path=wm)
            self.assertFalse(d_b["ok"])
            self.assertEqual(d_b["gate"]["status"], "BLOCK_SOL_SATURATED")

            # Unmatched target C -> BLOCK_MISSING_EVIDENCE (never borrows kernels[0])
            d_c = build_dossier(kernel_name="C", profile={"kernel_metrics": ncu}, world_model_path=wm)
            self.assertFalse(d_c["ok"])
            self.assertEqual(d_c["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

            # Missing world_model_path -> BLOCK_MISSING_WORLD_MODEL
            d_nowm = build_dossier(kernel_name="A", sol_bw_pct=50.0, e2e_share_pct=20.0, world_model_path=None)
            self.assertFalse(d_nowm["ok"])
            self.assertEqual(d_nowm["gate"]["status"], "BLOCK_MISSING_WORLD_MODEL")

            # Malformed world_model (missing 'attempts') -> BLOCK_INVALID_WORLD_MODEL (never silently reset!)
            bad_wm = tmp / "bad_wm.json"
            bad_wm.write_text('{"schema": "cuda-xray-world-model/1"}', encoding="utf-8")
            d_badwm = build_dossier(kernel_name="A", sol_bw_pct=50.0, e2e_share_pct=20.0, world_model_path=bad_wm)
            self.assertFalse(d_badwm["ok"])
            self.assertEqual(d_badwm["gate"]["status"], "BLOCK_INVALID_WORLD_MODEL")

            # Concurrent locked world-model writes must never lose attempts
            conc_wm = tmp / "conc_wm.json"

            def _add(i: int):
                record_attempt(conc_wm, target="k_conc", attempt_id=f"id_{i}", kind="param", hypothesis=f"h{i}", status="REJECT")

            with ThreadPoolExecutor(max_workers=6) as ex:
                list(ex.map(_add, range(12)))
            saved = json.loads(conc_wm.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["attempts"]), 12)

            # --force after 2 structural failures MUST still exit 3!
            wm2 = tmp / "wm2.json"
            record_attempt(wm2, target="k_stop", attempt_id="s1", kind="structural", hypothesis="h1", status="FAIL")
            record_attempt(wm2, target="k_stop", attempt_id="s2", kind="structural", hypothesis="h2", status="FAIL")
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_force = cli_main([
                    "dossier", "--kernel", "k_stop", "--arch", "sm_120a",
                    "--sol-bw-pct", "40", "--e2e-share-pct", "30",
                    "--world-model", str(wm2), "--force", "--json",
                ])
            self.assertEqual(rc_force, 3)
            out_force = json.loads(buf.getvalue())
            self.assertFalse(out_force["ok"])
            self.assertFalse(out_force["authorized"])
            self.assertEqual(out_force["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")


class TestP0_5_StatisticalRigor(unittest.TestCase):
    """P0-5: Log-space CI consistency, reject single/invalid pairs, exact p-values, Holm multiplicity."""

    def test_log_space_ci_consistency_and_invalid_pair_rejection(self) -> None:
        # Exact Review 1 case: [100,100,100] vs [90,86,78] -> log-space CI lower is ~ -1.34% -> NOT significant!
        st = paired_speedup_stats([100.0, 100.0, 100.0], [90.0, 86.0, 78.0], lower_is_better=True)
        self.assertTrue(st["ok"])
        self.assertLess(st["ci_low_pct"], 0.0)
        self.assertGreater(st["p_value"], 0.05)
        self.assertFalse(st["statistically_significant"])

        # Single pair [100] vs [80] -> NEVER significant!
        st1 = paired_speedup_stats([100.0], [80.0])
        self.assertFalse(st1["ok"])
        self.assertFalse(st1["statistically_significant"])

        # Invalid zero slots [100, 0, 110] vs [80, 88, 0] -> MUST NOT silently drop & pair!
        st_zero = paired_speedup_stats([100.0, 0.0, 110.0], [80.0, 88.0, 0.0])
        self.assertFalse(st_zero["ok"])
        self.assertFalse(st_zero["statistically_significant"])

        # Exact Student-t p-value sanity against known critical t(df=2, alpha=0.05)=4.30265
        self.assertAlmostEqual(student_t_two_sided_p(4.30265, 2.0), 0.05, places=4)

        # Holm-Bonferroni correction suppresses borderline single-look p=0.04 across 3 candidates
        hb = holm_bonferroni_adjust({"c1": 0.04, "c2": 0.20, "c3": 0.50}, alpha=0.05)
        self.assertFalse(hb["c1"]["holm_significant"])


class TestP1_NumericalOccupancyAnalyzerNsightCaptureCacheCurated(unittest.TestCase):
    """P1-1 through P1-8 + P2 adversarial regression coverage."""

    def test_p1_1_numerical_policy_nonfinite_nan_tol_and_u8_a5_dual_poison(self) -> None:
        # NaN tolerance raises ValueError
        with self.assertRaises(ValueError):
            compare_outputs(pack_elements([1.0], "f32"), pack_elements([99.0], "f32"), dtype="f32", atol=float("nan"))

        # Even with allow_nonfinite=True, finite 1.0 vs Inf MUST FAIL!
        res_inf = compare_outputs(
            pack_elements([1.0], "f32"), pack_elements([float("inf")], "f32"),
            dtype="f32", atol=1e-6, allow_nonfinite=True,
        )
        self.assertFalse(res_inf["ok"])
        self.assertEqual(res_inf["error_code"], "NAN_OR_INF")

        # Valid u8 value 0xA5 must NOT false-positive as poison thanks to dual-poison disambiguation!
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_base_spec(tmp)
            spec["output_dtype"] = "u8"
            spec["base_shape"] = {"N": 32}
            spec["inputs"] = [{"name": "a", "elements": "N", "dtype": "u8", "init": "rand"}]

            def write_a5(v, shape, ins, guarded, cbytes, obytes):
                return True, guarded[:cbytes] + (b"\xa5" * obytes) + guarded[-cbytes:], dict(ins), ""

            r_a5 = run_diff_test(spec, exec_fn=write_a5)
            self.assertTrue(r_a5["ok"], r_a5)

            # Whereas truly leaving buffer untouched (no-op kernel) MUST still fail UNWRITTEN_OUTPUT_POISON!
            def noop_kernel(v, shape, ins, guarded, cbytes, obytes):
                return True, guarded, dict(ins), ""

            r_noop = run_diff_test(spec, exec_fn=noop_kernel)
            self.assertFalse(r_noop["ok"])
            self.assertEqual(r_noop["bug_category"], "UNWRITTEN_OUTPUT_POISON")

    def test_p1_2_cuda_occupancy_h_exact_boundaries(self) -> None:
        # Matches /usr/local/cuda/include/cuda_occupancy.h exact reference output on sm_86/89/120/121
        for arch in ("sm_86", "sm_89", "sm_120", "sm_121"):
            self.assertEqual(compute_occupancy(arch, registers=32, dynamic_smem_bytes=16384, block_threads=256)["active_blocks_per_sm"], 5)
            self.assertEqual(compute_occupancy(arch, registers=32, dynamic_smem_bytes=50176, block_threads=256)["active_blocks_per_sm"], 2)
            self.assertEqual(compute_occupancy(arch, registers=32, dynamic_smem_bytes=50177, block_threads=256)["active_blocks_per_sm"], 1)
            self.assertEqual(compute_occupancy(arch, registers=32, dynamic_smem_bytes=51200, block_threads=256)["active_blocks_per_sm"], 1)
            self.assertEqual(compute_occupancy(arch, registers=32, dynamic_smem_bytes=101376, block_threads=256)["active_blocks_per_sm"], 1)
            # 128 regs x 1024 threads -> 131072 > 65536 regs/block -> valid_launch=False, active_blocks=0
            o_inv = compute_occupancy(arch, registers=128, block_threads=1024)
            self.assertFalse(o_inv["valid_launch"])
            self.assertEqual(o_inv["active_blocks_per_sm"], 0)
        # 4 barriers, 64 threads: 24/4 = 6 blocks on sm_120/sm_121, 16 on sm_86, 24 on sm_89!
        self.assertEqual(compute_occupancy("sm_120", registers=4, block_threads=64, barriers=4)["active_blocks_per_sm"], 6)
        self.assertEqual(compute_occupancy("sm_121", registers=4, block_threads=64, barriers=4)["active_blocks_per_sm"], 6)
        self.assertEqual(compute_occupancy("sm_86", registers=4, block_threads=64, barriers=4)["active_blocks_per_sm"], 16)
        self.assertEqual(compute_occupancy("sm_89", registers=4, block_threads=64, barriers=4)["active_blocks_per_sm"], 24)

    def test_p1_3_analyzer_bad_cubin_arch_mismatch_fp4_tma_and_unknowns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bad = tmp / "bad.cubin"
            bad.write_text("not_an_elf", encoding="utf-8")
            self.assertFalse(analyze_file(bad, arch="sm_120a")["ok"])

            # Real sm_86 cubin rejected when analyzed as sm_120a; succeeds on sm_86 with unavailable spills=None
            cu = tmp / "k.cu"
            cu.write_text('extern "C" __global__ void k(float* x){ __shared__ float s[1024]; s[threadIdx.x]=x[threadIdx.x]; __syncthreads(); x[threadIdx.x]=s[threadIdx.x]; }', encoding="utf-8")
            nvcc = discover_cuda_tool("nvcc")
            if nvcc:
                c86 = tmp / "k86.cubin"
                c120 = tmp / "k120.cubin"
                subprocess.run([nvcc, "-cubin", "-arch=sm_86", str(cu), "-o", str(c86)], check=True, capture_output=True)
                subprocess.run([nvcc, "-cubin", "-arch=sm_120a", str(cu), "-o", str(c120)], check=True, capture_output=True)

                self.assertFalse(analyze_file(c86, arch="sm_120a")["ok"])
                r86 = analyze_file(c86, arch="sm_86")
                r120 = analyze_file(c120, arch="sm_120a")
                self.assertTrue(r86["ok"] and r120["ok"])
                # Both normalize to exact 4096 B user SMEM (sm_120a subtracts 1024 B runtime reservation once!)
                self.assertEqual(r86["kernels"][0]["smem_bytes"], 4096)
                self.assertEqual(r120["kernels"][0]["smem_bytes"], 4096)
                # Without ptxas log on bare cubin, spill_loads MUST be None (not fake 0!)
                self.assertIsNone(r86["kernels"][0]["spill_loads"])
                self.assertIn("spill_loads", r86["kernels"][0]["unavailable_fields"])

            # Real NVFP4 PTX with :: modifiers and TMA PTX separating copy from commit/wait
            fp4_ptx = (
                ".version 9.1\n.target sm_120a\n.address_size 64\n.visible .entry test() {\n"
                ".reg .b32 %r<12>; .reg .b16 %h<4>; .reg .f32 %f<4>;\n"
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%f0,%f1,%f2,%f3}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f0,%f1,%f2,%f3}, %r6, {%h0,%h1}, %r7, {%h2,%h3};\n"
                "ret;\n}\n"
            )
            _, fp4_parsed = parse_ptx(fp4_ptx)
            self.assertEqual(fp4_parsed["test"]["nvfp4_ops"], 1)

            tma_ptx = (
                ".version 9.1\n.target sm_120\n.address_size 64\n.visible .entry tma(.param .u64 p) {\n"
                ".reg .b64 %rd; .reg .b32 %r; ld.param.u64 %rd, [p]; mov.u32 %r, 0;\n"
                "cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group [%rd, {%r}], [%r];\n"
                "cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;\nret;\n}\n"
            )
            _, tma_parsed = parse_ptx(tma_ptx)
            self.assertEqual(tma_parsed["tma"]["tma_count"], 1)
            self.assertEqual(tma_parsed["tma"]["tma_control_count"], 2)

    def test_p1_4_and_p1_5_real_nsight_formats_nested_overlap_and_fallback_rejections(self) -> None:
        # Empty CSV must return ok=False
        self.assertFalse(parse_ncu_csv("")["ok"])

        # Real Nsight Compute label format with duplicate "Memory Throughput" (% vs Gbyte/s)
        ncu_labels = (
            '"ID","Kernel Name","Section Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","transpose","GPU Speed Of Light Throughput","Memory Throughput","%","90.23"\n'
            '"0","transpose","GPU Speed Of Light Throughput","DRAM Throughput","%","61.92"\n'
            '"0","transpose","GPU Speed Of Light Throughput","Compute (SM) Throughput","%","22.60"\n'
            '"0","transpose","GPU Speed Of Light Throughput","Duration","ms","1.42"\n'
            '"0","transpose","Memory Workload Analysis","Memory Throughput","Gbyte/s","376.12"\n'
            '"0","transpose","Occupancy","Achieved Occupancy","%","93.89"\n'
        )
        r_lbl = parse_ncu_csv(ncu_labels)
        self.assertTrue(r_lbl["ok"])
        self.assertEqual(r_lbl["sol_memory_pct"], 90.23)
        self.assertEqual(r_lbl["sol_bw_pct"], 61.92)
        self.assertEqual(r_lbl["duration_us"], 1420.0)

        # Real raw-page format with row-2 units & stall sample counts (must NOT label raw counts as "%")
        ncu_raw = (
            '"ID","Kernel Name","gpu__time_duration.sum","dram__bytes.sum","dram__throughput.avg.pct_of_peak_sustained_elapsed","smsp__pcsamp_warps_issue_stalled_mio_throttle"\n'
            '"","","ms","Mbyte","%","warp"\n'
            '"0","transpose","1.420832","534.398464","61.92","43130"\n'
        )
        r_raw = parse_ncu_csv(ncu_raw)
        self.assertTrue(r_raw["ok"])
        self.assertEqual(len(r_raw["kernels"]), 1)
        self.assertAlmostEqual(r_raw["duration_us"], 1420.832, places=3)
        self.assertEqual(r_raw["top_stalls"][0]["unit"], "warp")

        # ERR_NVGPUCTRPERM without explicit --fallback-cmd MUST fail (not re-run original cmd!)
        res_nofb = run_profile(
            cmd=["dummy"],
            runner=lambda c: (1, "", "ERR_NVGPUCTRPERM") if c[0] != "dummy" else (0, '{"ok":false,"median_us":-4}', ""),
        )
        self.assertFalse(res_nofb["ok"])

        # ERR_NVGPUCTRPERM with explicit fallback emitting ok=false or negative duration MUST fail!
        res_badfb = run_profile(
            cmd=["dummy"],
            fallback_cmd=["fb_bad"],
            runner=lambda c: (1, "", "ERR_NVGPUCTRPERM") if c[0] != "fb_bad" else (0, '{"ok":false,"median_us":-4}', ""),
        )
        self.assertFalse(res_badfb["ok"])

        # Real Nsight Systems CSV with Processing preamble + nested overlap + memcpy separation
        nsys_csv = (
            "Processing [tr.sqlite] with [/opt/nvidia/nsight-systems/2025.5.2/reports/cuda_gpu_trace.py]...\n"
            "Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB),Bytes (MB),Throughput (MB/s),SrcMemKd,DstMemKd,Device,Ctx,GreenCtx,Strm,Name\n"
            "0,100000,1,1,1,1,256,1,1,32,0.001,0.000,,,,,0,1,1,1,foo\n"
            "1000,3000,2,1,1,1,256,1,1,32,0.000,0.000,,,,,0,1,1,2,bar\n"
            "110000,20000,3,,,,,,,0,0,0,1.0,50.0,Pageable,Device,0,1,1,1,[CUDA memcpy HtoD]\n"
        )
        tl = parse_nsys_timeline(nsys_csv)
        self.assertTrue(tl["ok"])
        by_k = {k["kernel"]: k for k in tl["top_kernels"]}
        self.assertEqual(by_k["bar"]["exclusive_share_pct"], 0.0)  # Wholly nested inside foo -> 0% exclusive!
        self.assertEqual(len(tl["memory_ops"]), 1)
        self.assertFalse(tl["cuda_graphs"]["available"])
        self.assertIsNone(tl["cuda_graphs"]["uses_cuda_graphs"])

    def test_p1_6_p1_7_p1_8_p2_capture_cache_aliases_budget_and_symlink_install(self) -> None:
        # P1-6: replay rejects ok=false manifest, unresolved {N}, and unverified echo; capture --from-nsys works
        r_bad_m = replay_capture({"ok": False, "entries": [{"kernel": "foo"}]}, replay_cmd_template=["/bin/echo", "{N}"])
        self.assertFalse(r_bad_m["ok"])

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            nsys_f = tmp / "tr.csv"
            nsys_f.write_text(
                "Processing [tr.sqlite]...\n"
                "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,StcSMem (MB),DymSMem (MB),SrcMemKd,DstMemKd,Device,Strm,Name\n"
                "0,50000,16,1,1,256,1,1,0.004,0.000,,,0,1,gemm_k\n",
                encoding="utf-8",
            )
            cap = capture_from_nsys_csv(nsys_f)
            self.assertTrue(cap["ok"])
            self.assertEqual(cap["entries"][0]["kernel"], "gemm_k")
            # Unresolved {M} rejected before execution!
            rep_unres = replay_capture(cap, replay_cmd_template=["/bin/echo", "{M}"])
            self.assertFalse(rep_unres["ok"])
            self.assertIn("unresolved", rep_unres["results"][0]["error"])
            # Exit-0 /bin/echo without JSON verification fails when require_json_verification=True
            rep_echo = replay_capture(cap, replay_cmd_template=["/bin/echo", "{kernel}"])
            self.assertFalse(rep_echo["ok"])
            self.assertFalse(rep_echo["verified"])

            # P1-7: Empty toolchains never match
            tc_empty = check_ab_toolchains({}, {})
            self.assertFalse(tc_empty["ok"])
            self.assertEqual(tc_empty["status"], "unknown")

            # P1-8: Ambiguous/unknown chip aliases & bare sm_120 rejected by resolve_chip_profile; ok=false helper rejected
            for bad_name in ("RTX", "sm_120", "NVIDIA GeForce RTX 3090 Super", "RTX PRO 5000 Blackwell", "RTX 5060 Ti"):
                with self.assertRaises(ValueError):
                    resolve_chip_profile(bad_name)
            live_bad = build_chip_info(
                arch="sm_120", live=True, nvidia_smi_path="/nonexistent",
                cuda_query_cmd=["/fake/runner", "--device-info"],
                runner=lambda cmd: (0, '{"ok": false, "error": "no device"}', ""),
            )
            self.assertFalse(live_bad["live_query"]["cuda_query"]["available"])

            # P2: Dossier strict < 15000 bytes with oversized Unicode kernel source preserves required sections
            big_cu = tmp / "big.cu"
            big_cu.write_text(
                '__global__ void big_k() {\n' + ('  // café naïve — αβγδ ' * 20 + '\n') * 300 + '}\n',
                encoding="utf-8",
            )
            wm_p = tmp / "wm_big.json"
            dos = build_dossier(
                kernel_name="big_k", arch="sm_120a", source_path=big_cu,
                sol_bw_pct=50.0, e2e_share_pct=10.0, world_model_path=wm_p, max_bytes=20000,
            )
            self.assertLess(dos["dossier_bytes"], 15000)
            self.assertIn("## 1. Pre-Gate", dos["markdown"])
            self.assertIn("## 5. Persistent World-Model", dos["markdown"])

            # P2: Symlink install smoke test on clean PATH!
            sym_dir = tmp / "skills_install" / "cuda-xray"
            sym_dir.parent.mkdir(parents=True, exist_ok=True)
            sym_dir.symlink_to(REPO_ROOT / "skills" / "cuda-xray")
            clean_env = {"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": ""}
            proc = subprocess.run(
                [str(sym_dir / "scripts" / "cuda-xray"), "chip-info", "--arch", "sm_120a"],
                env=clean_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["curated_reference"]["requested_arch"], "sm_120a")


if __name__ == "__main__":
    unittest.main()
