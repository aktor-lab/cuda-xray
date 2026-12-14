"""Offline tests for diff-test corruptions/canaries, paired stats, warm ABBA pick, drift rejection, and CLI."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
import unittest

from cuda_xray.cli import main as cli_main
from cuda_xray.diff_tester import (
    DEFAULT_CANARY_BYTES,
    pack_elements,
    run_diff_test,
    unpack_elements,
    verify_diff_receipt,
)
from cuda_xray.pick import read_pick, run_pick
from cuda_xray.stats import paired_speedup_stats, required_reps_for_mde, student_t_critical


def _make_spec(tmp: Path, *, dtype: str = "f32", atol: float = 0.0, rtol: float = 0.0) -> dict:
    b0 = tmp / "base.cubin"
    b1 = tmp / "cand.cubin"
    b0.write_bytes(b"FAKE_BASE_CUBIN_V1")
    b1.write_bytes(b"FAKE_CAND_CUBIN_V1")
    return {
        "id": "demo_axpy.shape",
        "output_dtype": dtype,
        "atol": atol,
        "rtol": rtol,
        "output_elements": "M*N",
        "base_shape": {"M": 64, "N": 64, "K": 32},
        "inputs": [
            {"name": "a", "elements": "M*N", "dtype": dtype, "init": "rand"},
            {"name": "b", "elements": "M*N", "dtype": dtype, "init": "rand"},
        ],
        "device": {
            "name": "NVIDIA GeForce RTX 5090", "sm_arch": "sm_120a", "l2_cache_mib": 96.0,
            "device_index": 0, "device_uuid": "GPU-50901111-2222-3333-4444-555555555555",
        },
        "toolchain": {"cuda_version": "13.1.115", "sm_arch": "sm_120a", "cxx_id": "GNU", "cxx_version": "15.2.0", "flags": ["-O3"]},
        "variants": [
            {"label": "base", "binary": str(b0), "function_name": "axpy_base"},
            {"label": "vec4", "binary": str(b1), "function_name": "axpy_vec4"},
        ],
    }


def _good_exec(variant, shape, inputs, guarded_out, canary_bytes, out_bytes, *, dtype="f32"):
    a = unpack_elements(inputs["a"], dtype)
    b = unpack_elements(inputs["b"], dtype)
    vals = [float(x) * 1.25 + float(y) for x, y in zip(a, b)]
    payload = pack_elements(vals, dtype)
    out = guarded_out[:canary_bytes] + payload + guarded_out[canary_bytes + out_bytes :]
    return True, out, dict(inputs), ""


class TestStats(unittest.TestCase):
    def test_paired_speedup_stats_significant_vs_noise_vs_drift(self) -> None:
        self.assertAlmostEqual(student_t_critical(4, alpha=0.05), 2.77645, places=4)
        # Significant ~15% speedup (100 us -> 87 us)
        s_win = paired_speedup_stats([100.0, 100.4, 99.8, 100.2], [87.0, 87.3, 86.9, 87.1], lower_is_better=True)
        self.assertTrue(s_win["statistically_significant"])
        self.assertGreater(s_win["ci_low_pct"], 10.0)
        self.assertLess(s_win["p_value"], 0.01)

        # Noisy / zero gain
        s_noise = paired_speedup_stats([100.0, 101.0, 99.0, 100.5], [100.2, 100.6, 99.4, 100.3], lower_is_better=True)
        self.assertFalse(s_noise["statistically_significant"])

        # Heavy drift inflates SE and hides tiny gain
        s_drift = paired_speedup_stats([100.0, 100.1, 99.9], [98.8, 98.9, 98.7], lower_is_better=True, drift_pct=4.0)
        self.assertFalse(s_drift["statistically_significant"])

        self.assertGreaterEqual(required_reps_for_mde(sigma_pct=1.5, mde_pct=2.0), 5)


class TestDiffTesterCorruptions(unittest.TestCase):
    def test_positive_aligned_and_odd_tail_f32_and_bf16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for dtype in ("f32", "bf16"):
                spec = _make_spec(tmp, dtype=dtype, atol=0.0, rtol=0.0)
                rec = run_diff_test(spec, exec_fn=lambda *a, _d=dtype: _good_exec(*a, dtype=_d))
                self.assertTrue(rec["ok"], rec)
                self.assertTrue(rec["parity_passed"])
                self.assertTrue(rec["has_aligned_case"])
                self.assertTrue(rec["has_odd_tail_case"])
                ok, errs = verify_diff_receipt(rec, spec=spec)
                self.assertTrue(ok, errs)
                for case in rec["variants"][0]["cases"]:
                    self.assertTrue(case["inputs_immutable"])
                    self.assertTrue(case["candidate_canaries"]["leading_ok"])
                    self.assertTrue(case["candidate_canaries"]["trailing_ok"])
                    self.assertTrue(case["comparison"]["bitwise_equal"])

    def test_reject_leading_and_trailing_canary_corruptions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spec = _make_spec(Path(td))

            def corrupt_lead(variant, shape, inputs, guarded, cbytes, obytes):
                ok, out, ina, err = _good_exec(variant, shape, inputs, guarded, cbytes, obytes)
                if variant["label"] == "vec4":
                    b = bytearray(out)
                    b[cbytes - 1] ^= 0xFF  # underflow right before output start
                    out = bytes(b)
                return ok, out, ina, err

            r_lead = run_diff_test(spec, exec_fn=corrupt_lead)
            self.assertFalse(r_lead["ok"])
            self.assertEqual(r_lead["bug_category"], "CANARY_CORRUPTION_LEADING")

            def corrupt_trail(variant, shape, inputs, guarded, cbytes, obytes):
                ok, out, ina, err = _good_exec(variant, shape, inputs, guarded, cbytes, obytes)
                if variant["label"] == "vec4":
                    b = bytearray(out)
                    b[cbytes + obytes] ^= 0xFF  # overflow right past output end
                    out = bytes(b)
                return ok, out, ina, err

            r_trail = run_diff_test(spec, exec_fn=corrupt_trail)
            self.assertFalse(r_trail["ok"])
            self.assertEqual(r_trail["bug_category"], "CANARY_CORRUPTION_TRAILING")

    def test_reject_unwritten_poison_nan_inf_input_mutation_and_odd_tail_bug(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spec = _make_spec(Path(td), atol=1e-5, rtol=1e-5)

            # 1. Unwritten interior poison (kernel forgets last element!)
            def forget_last(variant, shape, inputs, guarded, cbytes, obytes):
                ok, out, ina, err = _good_exec(variant, shape, inputs, guarded, cbytes, obytes)
                if variant["label"] == "vec4":
                    b = bytearray(out)
                    # Leave final f32 untouched from initial guarded interior poison
                    b[cbytes + obytes - 4 : cbytes + obytes] = guarded[cbytes + obytes - 4 : cbytes + obytes]
                    out = bytes(b)
                return ok, out, ina, err

            r_poison = run_diff_test(spec, exec_fn=forget_last)
            self.assertFalse(r_poison["ok"])
            self.assertEqual(r_poison["bug_category"], "UNWRITTEN_OUTPUT_POISON")

            # 2. NaN / Inf injection
            def emit_nan(variant, shape, inputs, guarded, cbytes, obytes):
                ok, out, ina, err = _good_exec(variant, shape, inputs, guarded, cbytes, obytes)
                if variant["label"] == "vec4":
                    b = bytearray(out)
                    b[cbytes : cbytes + 4] = struct.pack("<f", float("inf"))
                    out = bytes(b)
                return ok, out, ina, err

            r_inf = run_diff_test(spec, exec_fn=emit_nan)
            self.assertFalse(r_inf["ok"])
            self.assertEqual(r_inf["bug_category"], "NAN_OR_INF")

            # 3. Input buffer corruption
            def mutate_input(variant, shape, inputs, guarded, cbytes, obytes):
                ok, out, ina, err = _good_exec(variant, shape, inputs, guarded, cbytes, obytes)
                if variant["label"] == "vec4":
                    ba = bytearray(ina["a"])
                    ba[0] ^= 0x01
                    ina["a"] = bytes(ba)
                return ok, out, ina, err

            r_in = run_diff_test(spec, exec_fn=mutate_input)
            self.assertFalse(r_in["ok"])
            self.assertEqual(r_in["bug_category"], "INPUT_CORRUPTION")

            # 4. Aligned passes, odd M/N/K tail fails -> TAIL_BOUNDS_MASK_BUG
            def odd_tail_bug(variant, shape, inputs, guarded, cbytes, obytes):
                ok, out, ina, err = _good_exec(variant, shape, inputs, guarded, cbytes, obytes)
                if variant["label"] == "vec4" and (shape["M"] % 32 != 0 or shape["N"] % 32 != 0):
                    b = bytearray(out)
                    b[cbytes : cbytes + 4] = struct.pack("<f", 9999.0)
                    out = bytes(b)
                return ok, out, ina, err

            r_tail = run_diff_test(spec, exec_fn=odd_tail_bug)
            self.assertFalse(r_tail["ok"])
            self.assertEqual(r_tail["bug_category"], "TAIL_BOUNDS_MASK_BUG")


class TestPickABBAAndCache(unittest.TestCase):
    def test_pick_mandatory_diff_receipt_l2_flush_drift_and_per_sm_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_spec(tmp)
            receipt = run_diff_test(spec, exec_fn=_good_exec)
            self.assertTrue(receipt["ok"])
            cache_file = tmp / "pick.json"

            def steady_bench(variant, slot, is_warmup, flush_mib):
                base_us = 100.0 if variant["label"] == "base" else 82.0
                t0 = time.time()
                time.sleep(0.001)
                t1 = time.time()
                ta = t0 + (t1 - t0) * 0.25
                tb = t0 + (t1 - t0) * 0.75
                uid = "GPU-50901111-2222-3333-4444-555555555555"
                return {
                    "ok": True,
                    "mode": "bench",
                    "variant": variant["label"],
                    "sm_arch": "sm_120",
                    "device": "NVIDIA GeForce RTX 5090",
                    "device_index": 0,
                    "device_uuid": uid,
                    "dtype": "f32",
                    "M": 64,
                    "N": 64,
                    "K": 32,
                    "output_elements": 64 * 64,
                    "slot": slot,
                    "warmup": 2,
                    "iters": 3,
                    "run_nonce": os.environ.get("CUDA_XRAY_RUN_NONCE", ""),
                    "measurement_start_s": t0,
                    "measurement_end_s": t1,
                    "timestamp": t1,
                    "median_us": base_us,
                    "raw_samples_us": [base_us, base_us, base_us],
                    "l2_cache_bytes": 96 * 1024 * 1024,
                    "l2_flushed_bytes": flush_mib * 1024 * 1024,
                    "telemetry_device_uuid": uid,
                    "telemetry_sample_intervals_s": [[ta, tb]],
                    "telemetry_timestamps_s": [tb],
                    "clock_sm_mhz": 2520.0,
                    "power_w": 310.0,
                    "temp_c": 62.0,
                }

            # Negative 1: missing diff receipt -> refused
            r_no_diff = run_pick(spec, diff_receipt=None, bench_fn=steady_bench, cache_path=cache_file)
            self.assertFalse(r_no_diff["ok"])
            self.assertEqual(r_no_diff["status"], "REFUSED_DIFF_TEST")

            # Negative 2: tampered diff receipt -> refused
            bad_rec = dict(receipt)
            bad_rec["spec_id"] = "tampered"
            r_tamp = run_pick(spec, diff_receipt=bad_rec, bench_fn=steady_bench, cache_path=cache_file)
            self.assertFalse(r_tamp["ok"])
            self.assertEqual(r_tamp["status"], "REFUSED_DIFF_TEST")

            # Negative 3: binary mutated after diff-test -> refused
            (tmp / "cand.cubin").write_bytes(b"MODIFIED_AFTER_DIFF_TEST")
            r_stale = run_pick(spec, diff_receipt=receipt, bench_fn=steady_bench, cache_path=cache_file)
            self.assertFalse(r_stale["ok"])
            self.assertEqual(r_stale["status"], "REFUSED_DIFF_TEST")
            # Restore original binary bytes
            (tmp / "cand.cubin").write_bytes(b"FAKE_CAND_CUBIN_V1")

            # Negative 4: L2 flush <= 128 MiB -> refused
            r_small_l2 = run_pick(spec, diff_receipt=receipt, l2_flush_mib=128, bench_fn=steady_bench, cache_path=cache_file)
            self.assertFalse(r_small_l2["ok"])
            self.assertEqual(r_small_l2["status"], "REFUSED_L2_FLUSH")

            # Negative 5: runner lies/under-flushes L2 -> refused
            def short_flush_bench(variant, slot, is_warmup, flush_mib):
                d = steady_bench(variant, slot, is_warmup, flush_mib)
                d["l2_flushed_bytes"] = 64 * 1024 * 1024
                return d

            r_unver = run_pick(spec, diff_receipt=receipt, l2_flush_mib=160, bench_fn=short_flush_bench, cache_path=cache_file)
            self.assertFalse(r_unver["ok"])
            self.assertEqual(r_unver["status"], "REFUSED_L2_FLUSH_UNVERIFIED")

            # Negative 6: clock/thermal drift -> REJECTED_DRIFT
            clk_vals = iter([2520.0, 2520.0, 2200.0, 2200.0] * 10)

            def drift_bench(variant, slot, is_warmup, flush_mib):
                d = steady_bench(variant, slot, is_warmup, flush_mib)
                if not is_warmup:
                    d["clock_sm_mhz"] = next(clk_vals)
                return d

            r_drift = run_pick(spec, diff_receipt=receipt, rounds=2, l2_flush_mib=160, bench_fn=drift_bench, cache_path=cache_file)
            self.assertFalse(r_drift["ok"])
            self.assertEqual(r_drift["status"], "REJECTED_DRIFT")
            self.assertFalse(cache_file.exists())

            # Positive: warm palindromic ABBA -> picks vec4 and persists per-SM pick.json
            r_ok = run_pick(spec, diff_receipt=receipt, rounds=3, warmup=2, l2_flush_mib=192, bench_fn=steady_bench, cache_path=cache_file)
            self.assertTrue(r_ok["ok"], r_ok)
            self.assertEqual(r_ok["status"], "PICKED")
            self.assertEqual(r_ok["winner_label"], "vec4")
            self.assertEqual(r_ok["execution_order"], ["base", "vec4", "vec4", "base"] * 3)
            self.assertTrue(r_ok["cold_l2_verified"])
            self.assertTrue(r_ok["winner_stats"]["statistically_significant"])

            # Verify read_pick matches sm_120a with exact manifest + workload_digest + binary SHA and returns None for uncached sm_86
            cached = read_pick(
                spec_id=spec["id"],
                sm_arch="sm_120a",
                workload_digest=r_ok["workload_digest"],
                expected_winner_sha256=r_ok["winner_binary_sha256"],
                manifest_sha256=r_ok["manifest_sha256"],
                cache_path=cache_file,
            )
            self.assertIsNotNone(cached)
            self.assertEqual(cached["winner_label"], "vec4")
            self.assertIsNone(
                read_pick(
                    spec_id=spec["id"],
                    sm_arch="sm_86",
                    workload_digest=r_ok["workload_digest"],
                    expected_winner_sha256=r_ok["winner_binary_sha256"],
                    manifest_sha256=r_ok["manifest_sha256"],
                    cache_path=cache_file,
                )
            )

            # CLI smoke check for chip-info & read-pick (offline)
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["chip-info", "--chip", "gb10"]), 0)
                self.assertEqual(
                    cli_main([
                        "read-pick",
                        "--spec-id", spec["id"],
                        "--sm", "sm_120a",
                        "--workload-digest", r_ok["workload_digest"],
                        "--expected-sha256", r_ok["winner_binary_sha256"],
                        "--manifest-sha256", r_ok["manifest_sha256"],
                        "--cache", str(cache_file),
                    ]),
                    0,
                )


if __name__ == "__main__":
    unittest.main()
