"""End-to-end offline CLI tests and additional negative edge cases for diff-test, pick, and profiler."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import unittest

from cuda_xray.diff_tester import pack_elements, run_diff_test, unpack_elements, verify_diff_receipt
from cuda_xray.pick import run_pick
from cuda_xray.profiler import run_profile
from cuda_xray.toolchain import discover_cuda_tool

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"


def _make_simple_spec(tmp: Path, *, dtype: str = "f16", atol: float = 0.0, rtol: float = 0.0) -> dict:
    b0 = tmp / "v0.bin"
    b1 = tmp / "v1.bin"
    b0.write_bytes(b"BIN_V0")
    b1.write_bytes(b"BIN_V1")
    return {
        "id": "edge_kernel.shape",
        "output_dtype": dtype,
        "atol": atol,
        "rtol": rtol,
        "output_elements": "M*N",
        "base_shape": {"M": 32, "N": 64, "K": 32},
        "inputs": [{"name": "a", "elements": "M*N", "dtype": dtype, "init": "rand"}],
        "device": {
            "name": "NVIDIA RTX PRO 6000 Blackwell", "sm_arch": "sm_120a", "l2_cache_mib": 128.0,
            "device_index": 0, "device_uuid": "GPU-60000000-0000-0000-0000-000000000000",
        },
        "toolchain": {"cuda_version": "13.1.115", "sm_arch": "sm_120a", "cxx_id": "GNU", "cxx_version": "15.2.0", "flags": ["-O3"]},
        "variants": [
            {"label": "v0", "binary": str(b0), "function_name": "k0"},
            {"label": "v1", "binary": str(b1), "function_name": "k1"},
        ],
    }


def _copy_exec(variant, shape, inputs, guarded_out, cbytes, obytes, *, dtype="f16"):
    payload = inputs["a"]
    return True, guarded_out[:cbytes] + payload + guarded_out[cbytes + obytes :], dict(inputs), ""


class TestAdditionalNegativePaths(unittest.TestCase):
    def test_diff_test_bitwise_mismatch_size_mismatch_and_receipt_binding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # f16 & i32 positive
            for dt in ("f16", "i32"):
                spec = _make_simple_spec(tmp, dtype=dt)
                rec = run_diff_test(spec, exec_fn=lambda *a, _d=dt: _copy_exec(*a, dtype=_d))
                self.assertTrue(rec["ok"], rec)

            # Bitwise mismatch (tiny 1-ULP delta rejected in explicit bit_exact mode, accepted as telemetry in kl_tol default)
            spec_f32 = _make_simple_spec(tmp, dtype="f32", atol=0.0, rtol=0.0)

            def ulp_diff(variant, shape, inputs, guarded_out, cbytes, obytes):
                ok, out, ina, err = _copy_exec(variant, shape, inputs, guarded_out, cbytes, obytes, dtype="f32")
                if variant["label"] == "v1":
                    vals = list(unpack_elements(inputs["a"], "f32"))
                    vals[0] = float(vals[0]) + 1e-6
                    payload = pack_elements(vals, "f32")
                    out = guarded_out[:cbytes] + payload + guarded_out[cbytes + obytes :]
                return ok, out, ina, err

            r_kl = run_diff_test(spec_f32, exec_fn=ulp_diff)
            self.assertTrue(r_kl["ok"])
            self.assertEqual(r_kl["parity_mode"], "kl_tol")
            self.assertFalse(r_kl["bitwise_match"])

            r_bit = run_diff_test(spec_f32, exec_fn=ulp_diff, parity_mode="bit_exact")
            self.assertFalse(r_bit["ok"])
            self.assertEqual(r_bit["bug_category"], "BITWISE_MISMATCH")

            # Output size mismatch
            def short_out(variant, shape, inputs, guarded_out, cbytes, obytes):
                if variant["label"] == "v1":
                    return True, b"\x00" * 16, dict(inputs), ""
                return _copy_exec(variant, shape, inputs, guarded_out, cbytes, obytes, dtype="f32")

            r_sz = run_diff_test(spec_f32, exec_fn=short_out)
            self.assertFalse(r_sz["ok"])
            self.assertEqual(r_sz["bug_category"], "OUTPUT_SIZE_MISMATCH")

            # Device & shape binding verification
            good_rec = run_diff_test(spec_f32, exec_fn=lambda *a: _copy_exec(*a, dtype="f32"))
            ok_dev, errs_dev = verify_diff_receipt(
                good_rec, spec=spec_f32, device={"name": "Other GPU", "sm_arch": "sm_89", "l2_cache_mib": 72.0}
            )
            self.assertFalse(ok_dev)
            self.assertTrue(any("device" in e.lower() for e in errs_dev))

            spec_other_shape = dict(spec_f32)
            spec_other_shape["base_shape"] = {"M": 128, "N": 128, "K": 64}
            ok_shp, errs_shp = verify_diff_receipt(good_rec, spec=spec_other_shape)
            self.assertFalse(ok_shp)
            self.assertTrue(any("base_shape" in e or "workload_digest" in e for e in errs_shp))

    def test_pick_power_thermal_timing_drift_and_3variant_palindrome(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_simple_spec(tmp, dtype="f32")
            rec = run_diff_test(spec, exec_fn=lambda *a: _copy_exec(*a, dtype="f32"))

            def _mk_slot(v, s, fm, *, median_us=100.0, power_w=300.0, temp_c=65.0, warmup=2):
                t0 = time.time()
                time.sleep(0.001)
                t1 = time.time()
                ta = t0 + (t1 - t0) * 0.25
                tb = t0 + (t1 - t0) * 0.75
                uid = "GPU-60000000-0000-0000-0000-000000000000"
                return {
                    "ok": True,
                    "mode": "bench",
                    "variant": v["label"],
                    "sm_arch": "sm_120",
                    "device": "NVIDIA RTX PRO 6000 Blackwell",
                    "device_index": 0,
                    "device_uuid": uid,
                    "dtype": "f32",
                    "M": 32, "N": 64, "K": 32,
                    "output_elements": 32 * 64,
                    "slot": s, "warmup": warmup, "iters": 3,
                    "run_nonce": os.environ.get("CUDA_XRAY_RUN_NONCE", ""),
                    "measurement_start_s": t0, "measurement_end_s": t1, "timestamp": t1,
                    "median_us": median_us,
                    "raw_samples_us": [median_us, median_us, median_us],
                    "l2_cache_bytes": 128 * 1024 * 1024,
                    "l2_flushed_bytes": fm * 1024 * 1024,
                    "telemetry_device_uuid": uid,
                    "telemetry_sample_intervals_s": [[ta, tb]],
                    "telemetry_timestamps_s": [tb],
                    "clock_sm_mhz": 2500.0, "power_w": power_w, "temp_c": temp_c,
                }

            # Power drift rejection
            pwrs = iter([300.0, 300.0, 380.0, 380.0] * 10)
            r_pwr = run_pick(
                spec, diff_receipt=rec, rounds=2, l2_flush_mib=256, write_cache=False,
                bench_fn=lambda v, s, w, fm: _mk_slot(v, s, fm, power_w=300.0 if w else next(pwrs)),
            )
            self.assertFalse(r_pwr["ok"])
            self.assertEqual(r_pwr["status"], "REJECTED_DRIFT")

            # Thermal ceiling rejection (>85C)
            r_hot = run_pick(
                spec, diff_receipt=rec, rounds=2, l2_flush_mib=256, write_cache=False,
                bench_fn=lambda v, s, w, fm: _mk_slot(v, s, fm, temp_c=88.5),
            )
            self.assertFalse(r_hot["ok"])
            self.assertEqual(r_hot["status"], "REJECTED_DRIFT")

            # ABBA baseline timing drift rejection (v0 goes 100 -> 110 within round)
            seq_us = iter([100.0, 90.0, 90.0, 110.0] * 5)
            r_tdrift = run_pick(
                spec, diff_receipt=rec, rounds=2, l2_flush_mib=256, write_cache=False,
                bench_fn=lambda v, s, w, fm: _mk_slot(v, s, fm, median_us=100.0 if w else next(seq_us)),
            )
            self.assertFalse(r_tdrift["ok"])
            self.assertEqual(r_tdrift["status"], "REJECTED_DRIFT")

            # 3-variant palindromic order & PRO 6000 Blackwell L2=128 MiB requiring flush > 128 MiB
            b2 = tmp / "v2.bin"
            b2.write_bytes(b"BIN_V2")
            spec3 = dict(spec)
            spec3["variants"] = [*spec["variants"], {"label": "v2", "binary": str(b2), "function_name": "k2"}]
            rec3 = run_diff_test(spec3, exec_fn=lambda *a: _copy_exec(*a, dtype="f32"))
            r3 = run_pick(
                spec3, diff_receipt=rec3, rounds=2, warmup=1, l2_flush_mib=256, write_cache=False,
                bench_fn=lambda v, s, w, fm: _mk_slot(
                    v, s, fm,
                    median_us={"v0": 100.0, "v1": 99.9, "v2": 75.0}[v["label"]],
                    temp_c=64.0,
                    warmup=1,
                ),
            )
            self.assertTrue(r3["ok"], r3)
            self.assertEqual(r3["execution_order"], ["v0", "v1", "v2", "v2", "v1", "v0"] * 2)
            self.assertEqual(r3["winner_label"], "v2")

    def test_fake_ncu_and_nsys_positive_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            opt = Path(td)
            fake_ncu = opt / "nsight-compute" / "2025.4.1" / "ncu"
            fake_nsys = opt / "nsight-systems" / "2025.5.2" / "bin" / "nsys"
            fake_ncu.parent.mkdir(parents=True, exist_ok=True)
            fake_nsys.parent.mkdir(parents=True, exist_ok=True)
            fake_ncu.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","demo_k","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","55.0"\n'
                '"0","demo_k","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","58.0"\n'
                '"0","demo_k","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","28.0"\n'
                '"0","demo_k","sm__warps_active.avg.pct_of_peak_sustained_active","%","60.0"\n'
                '"0","demo_k","l1tex__t_sector_hit_rate.pct","%","45.0"\n'
                '"0","demo_k","lts__t_sector_hit_rate.pct","%","80.0"\n'
                '"0","demo_k","dram__bytes.sum","Mbyte","32.0"\n'
                '"0","demo_k","gpu__time_duration.sum","usecond","80.0"\n'
                '"0","demo_k","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","38.0"\n'
                "EOF\n",
                encoding="utf-8",
            )
            fake_nsys.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "Start (ns),End (ns),Name,Graph\n"
                "0,80000,demo_k,1\n"
                "100000,180000,demo_k,1\n"
                "EOF\n",
                encoding="utf-8",
            )
            fake_ncu.chmod(fake_ncu.stat().st_mode | stat.S_IXUSR)
            fake_nsys.chmod(fake_nsys.stat().st_mode | stat.S_IXUSR)

            res = run_profile(
                cmd=["/bin/true"],
                chip="rtx_5090",
                ideal_bytes=32 * 1024 * 1024,
                ncu_path=str(fake_ncu),
                nsys_path=str(fake_nsys),
                opt_root=opt,
            )
            self.assertTrue(res["ok"], res)
            self.assertFalse(res["fallback"]["triggered"])
            self.assertEqual(res["missing_metrics"], [])
            self.assertEqual(res["kernel_metrics"]["sol_bw_pct"], 55.0)
            self.assertTrue(res["timeline"]["cuda_graphs"]["uses_cuda_graphs"])


class TestCLISubprocessEndToEnd(unittest.TestCase):
    def test_wrapper_script_cli_workflow_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. chip-info & toolchain
            p_ci = subprocess.run([str(WRAPPER), "chip-info", "--chip", "rtx_3090"], capture_output=True, text=True, check=False)
            self.assertEqual(p_ci.returncode, 0, p_ci.stderr)
            ci_json = json.loads(p_ci.stdout)
            self.assertEqual(ci_json["curated_reference"]["chip"]["arch"], "sm_86")
            self.assertFalse(ci_json["live_query"]["queried"])

            p_tc = subprocess.run([str(WRAPPER), "toolchain", "--arch", "sm_120a"], capture_output=True, text=True, check=False)
            self.assertEqual(p_tc.returncode, 0, p_tc.stderr)
            tc_json = json.loads(p_tc.stdout)
            self.assertIn("nvcc", tc_json["tools"])
            if discover_cuda_tool("nvcc"):
                self.assertIsNotNone(tc_json["tools"]["nvcc"])
            else:
                self.assertIsNone(tc_json["tools"]["nvcc"])

            # 2. diff-test & pick via real subprocess mock runner scripts (no GPU)
            diff_runner = tmp / "mock_diff_runner.py"
            diff_runner.write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                "lbl, in_a, out_f, cbytes = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])\n"
                "g = bytearray(out_f.read_bytes())\n"
                "a = in_a.read_bytes()\n"
                "g[cbytes:cbytes+len(a)] = a\n"
                "out_f.write_bytes(bytes(g))\n"
                "print(json.dumps({'ok': True, 'mode': 'diff', 'variant': lbl, 'sm_arch': 'sm_120', "
                "'device': 'NVIDIA GeForce RTX 5090', 'device_index': 0, "
                "'device_uuid': 'GPU-50900000-0000-0000-0000-000000000000', 'dtype': 'f32', 'output_elements': len(a)//4, "
                "'output_bytes': len(a), 'canary_bytes': cbytes, 'inputs_immutable': True}))\n",
                encoding="utf-8",
            )
            bench_runner = tmp / "mock_bench_runner.py"
            bench_runner.write_text(
                "import json, os, sys, time\n"
                "lbl, fm, w, slot = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]\n"
                "med = 100.0 if lbl == 'base' else 80.0\n"
                "t0 = time.time()\n"
                "time.sleep(0.002)\n"
                "t1 = time.time()\n"
                "uid = 'GPU-50900000-0000-0000-0000-000000000000'\n"
                "print(json.dumps({'ok': True, 'mode': 'bench', 'variant': lbl, 'sm_arch': 'sm_120', "
                "'device': 'NVIDIA GeForce RTX 5090', 'device_index': 0, 'device_uuid': uid, "
                "'dtype': 'f32', 'M': 32, 'N': 32, 'K': 32, "
                "'output_elements': 1024, 'slot': slot, 'warmup': w, 'iters': 3, "
                "'run_nonce': os.environ.get('CUDA_XRAY_RUN_NONCE', ''), "
                "'measurement_start_s': t0, 'measurement_end_s': t1, 'timestamp': t1, "
                "'median_us': med, 'raw_samples_us': [med, med, med], "
                "'l2_cache_bytes': 96 * 1024 * 1024, 'l2_flushed_bytes': fm * 1024 * 1024, "
                "'telemetry_device_uuid': uid, 'telemetry_sample_intervals_s': [[t0 + (t1 - t0) * 0.25, t0 + (t1 - t0) * 0.75]], "
                "'telemetry_timestamps_s': [(t0 + t1) / 2.0], "
                "'clock_sm_mhz': 2500.0, 'power_w': 300.0, 'temp_c': 62.0}))\n",
                encoding="utf-8",
            )
            b0 = tmp / "b0.bin"
            b1 = tmp / "b1.bin"
            b0.write_bytes(b"B0")
            b1.write_bytes(b"B1")
            spec = {
                "id": "cli_smoke.shape",
                "output_dtype": "f32",
                "atol": 0.0,
                "rtol": 0.0,
                "output_elements": "M*N",
                "base_shape": {"M": 32, "N": 32, "K": 32},
                "inputs": [{"name": "a", "elements": "M*N", "dtype": "f32", "init": "rand"}],
                "device": {"name": "NVIDIA GeForce RTX 5090", "sm_arch": "sm_120a", "l2_cache_mib": 96.0},
                "toolchain": {"cuda_version": "13.1.115", "sm_arch": "sm_120a", "cxx_id": "GNU", "cxx_version": "15.2.0", "flags": ["-O3"]},
                "variants": [
                    {
                        "label": "base", "binary": str(b0), "function_name": "k_base",
                        "diff_cmd": [sys.executable, str(diff_runner), "{variant}", "{input_a}", "{output_file}", "{canary_bytes}"],
                        "bench_cmd": [sys.executable, str(bench_runner), "{variant}", "{l2_flush_mib}", "{warmup}", "{slot}"],
                    },
                    {
                        "label": "opt", "binary": str(b1), "function_name": "k_opt",
                        "diff_cmd": [sys.executable, str(diff_runner), "{variant}", "{input_a}", "{output_file}", "{canary_bytes}"],
                        "bench_cmd": [sys.executable, str(bench_runner), "{variant}", "{l2_flush_mib}", "{warmup}", "{slot}"],
                    },
                ],
            }
            spec_p = tmp / "spec.json"
            receipt_p = tmp / "receipt.json"
            cache_p = tmp / "pick.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")

            p_dt = subprocess.run([str(WRAPPER), "diff-test", "--spec", str(spec_p), "--out", str(receipt_p)], capture_output=True, text=True, check=False)
            self.assertEqual(p_dt.returncode, 0, p_dt.stderr)

            p_pk = subprocess.run(
                [str(WRAPPER), "pick", "--spec", str(spec_p), "--diff-receipt", str(receipt_p), "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "192", "--cache", str(cache_p)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_pk.returncode, 0, p_pk.stderr)
            pk_json = json.loads(p_pk.stdout)
            self.assertEqual(pk_json["winner_label"], "opt")

            # 3. world-model hard 2-attempt cap via CLI -> dossier returns exit code 3
            wm_p = tmp / "wm.json"
            for aid in ("a1", "a2"):
                p_wm = subprocess.run(
                    [str(WRAPPER), "world-model", "add", "--file", str(wm_p), "--target", "k_opt", "--id", aid,
                     "--kind", "structural", "--hypothesis", f"hyp {aid}", "--status", "REJECT"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_wm.returncode, 0, p_wm.stderr)
            p_dos = subprocess.run(
                [str(WRAPPER), "dossier", "--kernel", "k_opt", "--arch", "sm_120a", "--sol-bw-pct", "50", "--e2e-share-pct", "25", "--world-model", str(wm_p), "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_dos.returncode, 3)
            self.assertEqual(json.loads(p_dos.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")


if __name__ == "__main__":
    unittest.main()
