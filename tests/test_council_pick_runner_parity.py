"""Offline tests for Wave 1 Worker 3 council fixes & v0.2 parity deliverables.

Covers:
  - telemetry_collector (NVML ctypes mock, persistent nvidia-smi streaming mock, UUID filtering,
    CUDA_DEVICE_ORDER=PCI_BUS_ID, compute_file_sha256 / resolve_binary_sha256)
  - pick.py auto_telemetry + binary_sha256 with require_raw_telemetry, shlex.split,
    rotate_schedule, unrounded stats selection, multi-candidate tie policy, Windows fcntl guard,
    and GPU preflight integration
  - diff_tester.py shlex.split & CUDA_DEVICE_ORDER=PCI_BUS_ID
  - stats.py full-precision unrounded Holm-Bonferroni & paired_speedup_stats
  - gpu_guard.py contention detection, stale-PID recovery, cross-platform locking
  - llmprobe.py real local HTTP SSE mock server & local CLI command swap ABBA gate
  - Native CUDA source sanity & offline nvcc compilation checks (zero GPU execution)
"""
from __future__ import annotations

import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from cuda_xray import pick as pick_mod
from cuda_xray.diff_tester import (
    _cmd_tokens,
    pack_elements,
    run_diff_test,
    unpack_elements,
)
from cuda_xray.gpu_guard import (
    acquire_gpu_lock,
    check_gpu_status,
    inspect_gpu_lock,
    release_gpu_lock,
)
from cuda_xray.llmprobe import run_llmprobe
from cuda_xray.pick import (
    build_palindromic_schedule,
    read_pick,
    run_pick,
)
from cuda_xray.stats import holm_bonferroni_adjust, paired_speedup_stats
from cuda_xray.telemetry_collector import (
    CUDA_DEVICE_ORDER_PCI,
    NVML_CLOCK_MEM,
    NVML_CLOCK_SM,
    NVML_SUCCESS,
    TelemetryCollector,
    build_slot_telemetry_payload,
    compute_file_sha256,
    decode_throttle_reasons,
    ensure_pci_bus_id_env,
    parse_nvidia_smi_csv_line,
    resolve_binary_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GPU0_UUID = "GPU-11111111-2222-3333-4444-555555555555"
GPU1_UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


class _FakeNvmlLib:
    """Pure-Python mock implementing the ctypes NVML ABI for offline tests."""

    def __init__(self, devices: list[dict]) -> None:
        self._devices = devices
        self.initialized = False
        self.shutdown_called = False

    def nvmlInit_v2(self) -> int:
        self.initialized = True
        return NVML_SUCCESS

    def nvmlShutdown(self) -> int:
        self.shutdown_called = True
        self.initialized = False
        return NVML_SUCCESS

    def nvmlDeviceGetCount_v2(self, cnt_ptr) -> int:
        cnt_ptr._obj.value = len(self._devices)
        return NVML_SUCCESS

    def nvmlDeviceGetHandleByIndex_v2(self, idx_val, handle_ptr) -> int:
        idx = int(idx_val.value)
        if idx < 0 or idx >= len(self._devices):
            return 1
        handle_ptr._obj.value = idx + 100
        return NVML_SUCCESS

    def _dev(self, handle) -> dict | None:
        idx = int(handle.value) - 100
        if 0 <= idx < len(self._devices):
            return self._devices[idx]
        return None

    def nvmlDeviceGetUUID(self, handle, buf, _length) -> int:
        d = self._dev(handle)
        if d is None:
            return 1
        raw = d["uuid"].encode("utf-8")
        ctypes.memmove(buf, raw, len(raw))
        buf[len(raw)] = b"\x00"
        return NVML_SUCCESS

    def nvmlDeviceGetClockInfo(self, handle, clock_type, out_ptr) -> int:
        d = self._dev(handle)
        if d is None:
            return 1
        ct = int(clock_type.value)
        out_ptr._obj.value = int(d["sm_mhz"] if ct == NVML_CLOCK_SM else d.get("mem_mhz", 9500))
        return NVML_SUCCESS

    def nvmlDeviceGetTemperature(self, handle, _sensor, out_ptr) -> int:
        d = self._dev(handle)
        if d is None:
            return 1
        out_ptr._obj.value = int(d["temp_c"])
        return NVML_SUCCESS

    def nvmlDeviceGetPowerUsage(self, handle, out_ptr) -> int:
        d = self._dev(handle)
        if d is None:
            return 1
        out_ptr._obj.value = int(round(d["power_w"] * 1000.0))
        return NVML_SUCCESS

    def nvmlDeviceGetUtilizationRates(self, handle, util_ptr) -> int:
        d = self._dev(handle)
        if d is None:
            return 1
        util_ptr._obj.gpu = int(d.get("util_gpu", 85))
        util_ptr._obj.memory = int(d.get("util_mem", 40))
        return NVML_SUCCESS

    def nvmlDeviceGetCurrentClocksEventReasons(self, handle, thr_ptr) -> int:
        d = self._dev(handle)
        if d is None:
            return 1
        thr_ptr._obj.value = int(d.get("throttle", 0))
        return NVML_SUCCESS


def _make_pick_spec(tmp: Path, *, num_cands: int = 1) -> dict:
    variants = []
    b0 = tmp / "base.bin"
    b0.write_bytes(b"BASE_BIN_PAYLOAD_V1")
    variants.append({"label": "base", "binary": str(b0), "function_name": "k_base"})
    for idx in range(num_cands):
        bc = tmp / f"cand{idx}.bin"
        bc.write_bytes(f"CAND_{idx}_BIN_PAYLOAD_V1".encode("ascii"))
        variants.append({"label": f"c{idx + 1}", "binary": str(bc), "function_name": f"k_c{idx + 1}"})
    return {
        "id": "parity_test.axpy",
        "output_dtype": "f32",
        "atol": 0.0,
        "rtol": 0.0,
        "output_elements": "N",
        "base_shape": {"N": 128},
        "inputs": [
            {"name": "a", "elements": "N", "dtype": "f32", "init": "rand"},
            {"name": "b", "elements": "N", "dtype": "f32", "init": "rand"},
        ],
        "device": {
            "name": "NVIDIA GeForce RTX 5090",
            "sm_arch": "sm_120a",
            "l2_cache_mib": 96.0,
            "device_index": 0,
            "device_uuid": GPU0_UUID,
        },
        "toolchain": {
            "cuda_version": "13.1.115",
            "sm_arch": "sm_120a",
            "cxx_id": "GNU",
            "cxx_version": "15.2.0",
            "flags": ["-O3"],
        },
        "variants": variants,
    }


def _good_diff_exec(variant, shape, inputs, guarded_out, canary_bytes, out_bytes):
    a = unpack_elements(inputs["a"], "f32")
    b = unpack_elements(inputs["b"], "f32")
    vals = [float(x) * 1.25 + float(y) for x, y in zip(a, b)]
    payload = pack_elements(vals, "f32")
    out = guarded_out[:canary_bytes] + payload + guarded_out[canary_bytes + out_bytes :]
    return True, out, dict(inputs), ""


class TestTelemetryCollector(unittest.TestCase):
    def test_nvml_ctypes_collector_and_uuid_filtering(self) -> None:
        fake_lib = _FakeNvmlLib([
            {"uuid": GPU0_UUID, "sm_mhz": 2610, "mem_mhz": 14000, "temp_c": 61, "power_w": 325.5, "util_gpu": 92, "throttle": 0x04},
            {"uuid": GPU1_UUID, "sm_mhz": 1800, "mem_mhz": 10000, "temp_c": 42, "power_w": 80.0, "util_gpu": 5, "throttle": 0x01},
        ])
        with TelemetryCollector(
            device_uuid=GPU0_UUID,
            poll_interval_ms=2,
            backend="nvml",
            nvml_lib=fake_lib,
        ) as tc:
            self.assertEqual(tc.active_backend, "nvml")
            t0 = time.time()
            time.sleep(0.025)
            t1 = time.time()
            payload = tc.build_slot_payload(measurement_start_s=t0, measurement_end_s=t1, device_uuid=GPU0_UUID)
            self.assertIsNotNone(payload)
            assert payload is not None
            self.assertEqual(payload["telemetry_device_uuid"], GPU0_UUID)
            self.assertGreaterEqual(payload["telemetry_sample_count"], 1)
            self.assertAlmostEqual(payload["clock_sm_mhz"], 2610.0)
            self.assertAlmostEqual(payload["power_w"], 325.5)
            self.assertAlmostEqual(payload["temp_c"], 61.0)
            # Wrong GPU UUID must return None (strict UUID matching)
            self.assertIsNone(tc.build_slot_payload(measurement_start_s=t0, measurement_end_s=t1, device_uuid=GPU1_UUID))
        self.assertTrue(fake_lib.shutdown_called)
        self.assertEqual(decode_throttle_reasons(0x04 | 0x40), ["sw_power_cap", "hw_thermal_slowdown"])

    def test_streaming_nvidia_smi_fallback_and_pci_bus_id_env(self) -> None:
        captured_cmd: list[str] = []
        captured_env: dict[str, str] = {}

        class _FakeProc:
            def __init__(self) -> None:
                self.stdout = self._gen()
                self.terminated = False

            def _gen(self):
                for _ in range(8):
                    yield f"2026/12/14 21:00:00.001, 0, {GPU0_UUID}, 2520, 58, 290.5, 88\n"
                    yield f"2026/12/14 21:00:00.002, 1, {GPU1_UUID}, 1500, 40, 55.0, 2\n"
                    time.sleep(0.004)

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout=None) -> int:
                return 0

        def fake_popen(cmd, **kwargs):
            captured_cmd.extend(cmd)
            captured_env.update(kwargs.get("env") or {})
            return _FakeProc()

        with TelemetryCollector(
            device_uuid=GPU0_UUID,
            poll_interval_ms=5,
            backend="nvidia-smi",
            popen_fn=fake_popen,
        ) as tc:
            self.assertEqual(tc.active_backend, "nvidia-smi-stream")
            self.assertEqual(captured_env.get("CUDA_DEVICE_ORDER"), CUDA_DEVICE_ORDER_PCI)
            self.assertIn("--loop-ms=5", captured_cmd)
            t0 = time.time() - 0.002
            time.sleep(0.04)
            t1 = time.time() + 0.002
            payload = tc.build_slot_payload(measurement_start_s=t0, measurement_end_s=t1, device_uuid=GPU0_UUID)
            self.assertIsNotNone(payload)
            assert payload is not None
            self.assertEqual(payload["telemetry_device_uuid"], GPU0_UUID)
            self.assertAlmostEqual(payload["clock_sm_mhz"], 2520.0)
            self.assertAlmostEqual(payload["power_w"], 290.5)
            self.assertAlmostEqual(payload["temp_c"], 58.0)

        # Direct CSV line parser check
        parsed = parse_nvidia_smi_csv_line(
            f"2026/12/14 21:00:00.001, 0, {GPU0_UUID}, 2400, 63, 300.0, 95",
            t_req_s=100.0,
            t_ack_s=100.001,
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["uuid"], GPU0_UUID)
        self.assertEqual(ensure_pci_bus_id_env({})["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_compute_and_resolve_binary_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "bin.cubin"
            f.write_bytes(b"TEST_BINARY_BYTES")
            h = compute_file_sha256(f)
            self.assertEqual(len(h), 64)
            ok_sha, err = resolve_binary_sha256(f, reported_sha256=h)
            self.assertIsNone(err)
            self.assertEqual(ok_sha, h)
            bad_sha, bad_err = resolve_binary_sha256(f, reported_sha256="0" * 64)
            self.assertIsNone(bad_sha)
            self.assertIn("conflicts", bad_err or "")


class TestPickStatsAndDiffParity(unittest.TestCase):
    def test_auto_telemetry_and_binary_sha256_under_require_raw_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_pick_spec(tmp)
            receipt = run_diff_test(spec, exec_fn=_good_diff_exec)
            self.assertTrue(receipt["ok"], receipt)
            cache_file = tmp / "pick.json"

            fake_lib = _FakeNvmlLib([
                {"uuid": GPU0_UUID, "sm_mhz": 2520, "mem_mhz": 14000, "temp_c": 60, "power_w": 300.0, "util_gpu": 90},
            ])

            # Runner intentionally omits BOTH binary_sha256 and telemetry_* fields!
            def bare_runner(variant, slot, is_warmup, flush_mib):
                dur = 100.0 if variant["label"] == "base" else 80.0
                t0 = time.time()
                time.sleep(0.015)
                t1 = time.time()
                return {
                    "ok": True,
                    "mode": "bench",
                    "variant": variant["label"],
                    "sm_arch": "sm_120",
                    "device": "NVIDIA GeForce RTX 5090",
                    "device_index": 0,
                    "device_uuid": GPU0_UUID,
                    "dtype": "f32",
                    "N": 128,
                    "output_elements": 128,
                    "slot": slot,
                    "run_nonce": os.environ.get("CUDA_XRAY_RUN_NONCE", ""),
                    "warmup": 2,
                    "iters": 4,
                    "median_us": dur,
                    "raw_samples_us": [dur, dur, dur, dur],
                    "measurement_start_s": t0,
                    "measurement_end_s": t1,
                    "timestamp": t1,
                    "l2_cache_bytes": 96 * 1024 * 1024,
                    "l2_flushed_bytes": flush_mib * 1024 * 1024,
                    "l2_eviction_method": "clean_read",
                    "l2_eviction_checksum": len(slot) + 1,
                }

            with TelemetryCollector(
                device_uuid=GPU0_UUID,
                poll_interval_ms=2,
                backend="nvml",
                nvml_lib=fake_lib,
            ) as collector:
                res = run_pick(
                    spec,
                    diff_receipt=receipt,
                    rounds=2,
                    warmup=1,
                    l2_flush_mib=192,
                    cache_path=cache_file,
                    require_raw_telemetry=True,
                    auto_telemetry=True,
                    telemetry_collector=collector,
                    bench_fn=bare_runner,
                )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["status"], "PICKED")
            self.assertEqual(res["winner_label"], "c1")
            self.assertTrue(res["eviction_audit"]["ok"], res["eviction_audit"])
            for s in res["raw_samples"]:
                self.assertEqual(s["l2_eviction_method"], "clean_read")
                self.assertEqual(s["l2_eviction_checksum"], len(s["slot"]) + 1)
                self.assertTrue(s["telemetry_provenance_ok"])
                self.assertGreaterEqual(s["telemetry_sample_count"], 1)
                self.assertEqual(len(s["binary_sha256"]), 64)

    def test_shlex_split_paths_with_spaces_and_pci_bus_id_in_diff_and_pick(self) -> None:
        self.assertEqual(
            _cmd_tokens('"/tmp/path with spaces/runner" --flag "hello world"'),
            ["/tmp/path with spaces/runner", "--flag", "hello world"],
        )
        with tempfile.TemporaryDirectory() as td:
            spaced_dir = Path(td) / "dir with spaces"
            spaced_dir.mkdir()
            script = spaced_dir / "runner script.py"
            env_log = Path(td) / "env_log.jsonl"
            script.write_text(
                "import json, os, sys, time, struct\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "mode = args[args.index('--mode') + 1]\n"
                "variant = args[args.index('--variant') + 1]\n"
                f"with open({str(env_log)!r}, 'a', encoding='utf-8') as f:\n"
                "    f.write(json.dumps({'mode': mode, 'order': os.environ.get('CUDA_DEVICE_ORDER')}) + '\\n')\n"
                "if mode == 'diff':\n"
                "    ia = Path(args[args.index('--input-a') + 1]).read_bytes()\n"
                "    ib = Path(args[args.index('--input-b') + 1]).read_bytes()\n"
                "    op = Path(args[args.index('--output-file') + 1])\n"
                "    cb = int(args[args.index('--canary-bytes') + 1])\n"
                "    n = len(ia) // 4\n"
                "    va = struct.unpack(f'<{n}f', ia)\n"
                "    vb = struct.unpack(f'<{n}f', ib)\n"
                "    pay = struct.pack(f'<{n}f', *[x * 1.25 + y for x, y in zip(va, vb)])\n"
                "    g = op.read_bytes()\n"
                "    op.write_bytes(g[:cb] + pay + g[cb + len(pay):])\n"
                "    print(json.dumps({'ok': True, 'mode': 'diff', 'variant': variant, 'inputs_immutable': True,\n"
                f"        'device': 'NVIDIA GeForce RTX 5090', 'device_index': 0, 'device_uuid': {GPU0_UUID!r},\n"
                "        'sm_arch': 'sm_120', 'dtype': 'f32', 'output_elements': n, 'output_bytes': len(pay), 'canary_bytes': cb}))\n"
                "else:\n"
                "    t0 = time.time(); time.sleep(0.002); t1 = time.time()\n"
                "    ta, tb = t0 + (t1 - t0) * 0.25, t0 + (t1 - t0) * 0.75\n"
                "    dur = 100.0 if variant == 'base' else 75.0\n"
                "    print(json.dumps({'ok': True, 'mode': 'bench', 'variant': variant, 'sm_arch': 'sm_120',\n"
                f"        'device': 'NVIDIA GeForce RTX 5090', 'device_index': 0, 'device_uuid': {GPU0_UUID!r},\n"
                "        'dtype': 'f32', 'N': 128, 'output_elements': 128, 'slot': os.environ['CUDA_XRAY_SLOT'],\n"
                "        'run_nonce': os.environ['CUDA_XRAY_RUN_NONCE'], 'warmup': 1, 'iters': 3,\n"
                "        'median_us': dur, 'raw_samples_us': [dur, dur, dur],\n"
                "        'measurement_start_s': t0, 'measurement_end_s': t1, 'timestamp': t1,\n"
                "        'l2_cache_bytes': 96*1024*1024, 'l2_flushed_bytes': 192*1024*1024,\n"
                f"        'telemetry_device_uuid': {GPU0_UUID!r}, 'telemetry_sample_intervals_s': [[ta, tb]],\n"
                "        'telemetry_timestamps_s': [tb], 'clock_sm_mhz': 2500.0, 'power_w': 300.0, 'temp_c': 60.0}))\n",
                encoding="utf-8",
            )
            spec = _make_pick_spec(Path(td))
            diff_cmd = (
                f'"{sys.executable}" "{script}" --mode diff --variant {{variant}} '
                '--input-a {input_a} --input-b {input_b} --output-file {output_file} --canary-bytes {canary_bytes}'
            )
            bench_cmd = f'"{sys.executable}" "{script}" --mode bench --variant {{variant}}'
            for v in spec["variants"]:
                v["diff_cmd"] = diff_cmd
                v["bench_cmd"] = bench_cmd

            rec = run_diff_test(spec)
            self.assertTrue(rec["ok"], rec)
            pk = run_pick(spec, diff_receipt=rec, rounds=2, warmup=1, l2_flush_mib=192, write_cache=False)
            self.assertTrue(pk["ok"], pk)
            self.assertEqual(pk["winner_label"], "c1")

            logged = [json.loads(ln) for ln in env_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(any(x["mode"] == "diff" for x in logged))
            self.assertTrue(any(x["mode"] == "bench" for x in logged))
            for entry in logged:
                self.assertEqual(entry["order"], "PCI_BUS_ID")

    def test_rotate_schedule_and_multi_candidate_tie_handling(self) -> None:
        self.assertEqual(
            build_palindromic_schedule(["A", "B"], 3, rotate=True),
            [["A", "B", "B", "A"], ["B", "A", "A", "B"], ["A", "B", "B", "A"]],
        )
        self.assertEqual(
            build_palindromic_schedule(["A", "B", "C"], 3, rotate=True),
            [
                ["A", "B", "C", "C", "B", "A"],
                ["B", "C", "A", "A", "C", "B"],
                ["C", "A", "B", "B", "A", "C"],
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_pick_spec(tmp, num_cands=2)
            rec = run_diff_test(spec, exec_fn=_good_diff_exec)
            self.assertTrue(rec["ok"], rec)

            def tied_bench(variant, slot, is_warmup, flush_mib):
                dur = 100.0 if variant["label"] == "base" else 82.0  # c1 and c2 tie at 82 us
                t0 = time.time()
                time.sleep(0.001)
                t1 = time.time()
                ta, tb = t0 + (t1 - t0) * 0.25, t0 + (t1 - t0) * 0.75
                return {
                    "ok": True, "mode": "bench", "variant": variant["label"], "sm_arch": "sm_120",
                    "device": "NVIDIA GeForce RTX 5090", "device_index": 0, "device_uuid": GPU0_UUID,
                    "dtype": "f32", "N": 128, "output_elements": 128, "slot": slot,
                    "run_nonce": os.environ.get("CUDA_XRAY_RUN_NONCE", ""), "warmup": 1, "iters": 3,
                    "median_us": dur, "raw_samples_us": [dur, dur, dur],
                    "measurement_start_s": t0, "measurement_end_s": t1, "timestamp": t1,
                    "l2_cache_bytes": 96 * 1024 * 1024, "l2_flushed_bytes": flush_mib * 1024 * 1024,
                    "telemetry_device_uuid": GPU0_UUID, "telemetry_sample_intervals_s": [[ta, tb]],
                    "telemetry_timestamps_s": [tb], "clock_sm_mhz": 2500.0, "power_w": 300.0, "temp_c": 60.0,
                }

            res = run_pick(
                spec,
                diff_receipt=rec,
                rounds=3,
                warmup=1,
                l2_flush_mib=192,
                rotate_schedule=True,
                write_cache=False,
                bench_fn=tied_bench,
            )
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["rotate_schedule"])
            self.assertEqual(res["winner_label"], "c1")
            self.assertEqual(res["tied_candidates"], ["c1", "c2"])
            self.assertEqual(res["tie_policy"], "first_in_spec_order_among_significant_winners")
            # Confirm rotation occurred across the 3 rounds
            self.assertEqual(res["execution_order"][:6], ["base", "c1", "c2", "c2", "c1", "base"])
            self.assertEqual(res["execution_order"][6:12], ["c1", "c2", "base", "base", "c2", "c1"])

    def test_unrounded_stats_precision_in_holm_and_paired_speedup(self) -> None:
        # Both round to 0.025000 at 6 decimals, but exact floats are strictly below vs above alpha/2 = 0.025
        hb = holm_bonferroni_adjust({"just_below": 0.0249999, "just_above": 0.0250001}, alpha=0.05)
        self.assertTrue(hb["just_below"]["holm_significant"])
        self.assertAlmostEqual(hb["just_below"]["raw_p_value_exact"], 0.0249999, places=7)
        # Step 2 compares 0.0250001 against alpha/1 = 0.05, so also rejected after step 1 rejects!
        self.assertTrue(hb["just_above"]["holm_significant"])

        # Now flip: smallest is 0.0250001 (> 0.025) -> fails step 1 even though rounded is 0.025000
        hb2 = holm_bonferroni_adjust({"a": 0.0250001, "b": 0.03}, alpha=0.05)
        self.assertFalse(hb2["a"]["holm_significant"])
        self.assertFalse(hb2["b"]["holm_significant"])

        st = paired_speedup_stats([100.0, 100.2, 99.8], [85.0, 85.1, 84.9])
        self.assertIn("p_value_exact", st)
        self.assertIn("geom_speedup_pct_exact", st)
        self.assertIsInstance(st["p_value_exact"], float)
        self.assertIsInstance(st["geom_speedup_pct_exact"], float)

    def test_windows_fcntl_none_cache_fallback_and_no_stale_comment(self) -> None:
        pick_src = (REPO_ROOT / "src" / "cuda_xray" / "pick.py").read_text(encoding="utf-8")
        self.assertNotIn("synthetic-loop", pick_src)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec = _make_pick_spec(tmp)
            rec = run_diff_test(spec, exec_fn=_good_diff_exec)
            cache_file = tmp / "pick_win.json"

            def steady(variant, slot, is_warmup, flush_mib):
                dur = 100.0 if variant["label"] == "base" else 78.0
                t0 = time.time(); time.sleep(0.001); t1 = time.time()
                ta, tb = t0 + (t1 - t0) * 0.25, t0 + (t1 - t0) * 0.75
                return {
                    "ok": True, "mode": "bench", "variant": variant["label"], "sm_arch": "sm_120",
                    "device": "NVIDIA GeForce RTX 5090", "device_index": 0, "device_uuid": GPU0_UUID,
                    "dtype": "f32", "N": 128, "output_elements": 128, "slot": slot,
                    "run_nonce": os.environ.get("CUDA_XRAY_RUN_NONCE", ""), "warmup": 1, "iters": 3,
                    "median_us": dur, "raw_samples_us": [dur, dur, dur],
                    "measurement_start_s": t0, "measurement_end_s": t1, "timestamp": t1,
                    "l2_cache_bytes": 96 * 1024 * 1024, "l2_flushed_bytes": flush_mib * 1024 * 1024,
                    "telemetry_device_uuid": GPU0_UUID, "telemetry_sample_intervals_s": [[ta, tb]],
                    "telemetry_timestamps_s": [tb], "clock_sm_mhz": 2500.0, "power_w": 300.0, "temp_c": 60.0,
                }

            with mock.patch.object(pick_mod, "fcntl", None):
                r = run_pick(spec, diff_receipt=rec, rounds=2, warmup=1, l2_flush_mib=192, cache_path=cache_file, bench_fn=steady)
                self.assertTrue(r["ok"], r)
                cached = read_pick(
                    spec_id=spec["id"],
                    sm_arch="sm_120a",
                    workload_digest=r["workload_digest"],
                    expected_winner_sha256=r["winner_binary_sha256"],
                    manifest_sha256=r["manifest_sha256"],
                    cache_path=cache_file,
                )
                self.assertIsNotNone(cached)


class TestGpuGuard(unittest.TestCase):
    def test_check_gpu_status_idle_busy_and_pick_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_p = Path(td) / "gpu.lock"
            seen_envs: list[dict] = []

            def fake_run_idle(cmd, *, env, timeout=10.0):
                seen_envs.append(dict(env))
                if any("compute-apps" in c for c in cmd):
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=f"0, {GPU0_UUID}, 3, 256, 32768\n", stderr="")

            idle = check_gpu_status(device_index=0, lock_path=lock_p, run_fn=fake_run_idle)
            self.assertTrue(idle["ok"])
            self.assertFalse(idle["busy"])
            self.assertFalse(idle["lock_held"])
            self.assertTrue(idle["safe_to_benchmark"])
            self.assertTrue(all(e.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" for e in seen_envs))

            def fake_run_busy(cmd, *, env, timeout=10.0):
                if any("compute-apps" in c for c in cmd):
                    return subprocess.CompletedProcess(cmd, 0, stdout="4242, llama-server, 18432\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=f"0, {GPU0_UUID}, 88, 19000, 32768\n", stderr="")

            busy = check_gpu_status(device_index=0, lock_path=lock_p, run_fn=fake_run_busy)
            self.assertTrue(busy["busy"])
            self.assertFalse(busy["safe_to_benchmark"])
            self.assertEqual(busy["processes"][0]["pid"], 4242)

            # Ignoring PID 4242 + raising util threshold -> safe
            ignored = check_gpu_status(
                device_index=0, lock_path=lock_p, ignore_pids=[4242], max_util_pct=95.0, run_fn=fake_run_busy
            )
            self.assertTrue(ignored["safe_to_benchmark"])

            # Wire into run_pick preflight refusal
            spec = _make_pick_spec(Path(td))
            rec = run_diff_test(spec, exec_fn=_good_diff_exec)
            refused = run_pick(
                spec,
                diff_receipt=rec,
                rounds=2,
                warmup=1,
                l2_flush_mib=192,
                check_gpu_preflight=True,
                gpu_preflight_fn=lambda: busy,
                write_cache=False,
            )
            self.assertFalse(refused["ok"])
            self.assertEqual(refused["status"], "REFUSED_GPU_BUSY")

    def test_lock_acquire_release_and_stale_pid_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_p = Path(td) / "gpu.lock"
            # Write stale lock owned by dead PID 999999
            lock_p.write_text(json.dumps({"pid": 999999, "holder": "crashed"}), encoding="utf-8")
            st = inspect_gpu_lock(lock_p, pid_alive_fn=lambda pid: pid == os.getpid())
            self.assertTrue(st["lock_stale"])
            self.assertFalse(st["lock_held"])

            acq = acquire_gpu_lock(lock_p, holder="worker-3", pid_alive_fn=lambda pid: pid == os.getpid())
            self.assertTrue(acq["acquired"])
            self.assertTrue(acq["stale_recovered"])

            # Second acquisition by different live PID fails
            acq2 = acquire_gpu_lock(
                lock_p,
                holder="other",
                current_pid=os.getpid() + 1,
                pid_alive_fn=lambda _pid: True,
            )
            self.assertFalse(acq2["acquired"])

            # Wrong PID cannot release without force=True
            rel_bad = release_gpu_lock(lock_p, expected_pid=os.getpid() + 1)
            self.assertFalse(rel_bad["released"])

            # Owner releases cleanly
            rel_ok = release_gpu_lock(lock_p)
            self.assertTrue(rel_ok["released"])
            self.assertFalse(lock_p.exists())


class TestLlmProbe(unittest.TestCase):
    def test_http_sse_streaming_abba_and_swap(self) -> None:
        class _SseHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if "/slow" in self.path:
                    delay = 0.008
                    tokens = ["CUDA ", "warps ", "execute ", "32 ", "threads ", "in ", "lockstep."]
                elif "/fast" in self.path:
                    delay = 0.0012
                    tokens = ["CUDA ", "warps ", "execute ", "32 ", "threads ", "in ", "lockstep."]
                else:
                    delay = 0.0012
                    tokens = ["DIFFERENT ", "OUTPUT ", "TEXT."]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for idx, tok in enumerate(tokens):
                    time.sleep(delay)
                    chunk = {
                        "id": "chatcmpl-test",
                        "choices": [{"index": 0, "delta": {"content": tok}}],
                    }
                    if idx == len(tokens) - 1:
                        chunk["usage"] = {"completion_tokens": len(tokens)}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _SseHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            slow_url = f"http://127.0.0.1:{port}/slow/v1/chat/completions"
            fast_url = f"http://127.0.0.1:{port}/fast/v1/chat/completions"
            diff_url = f"http://127.0.0.1:{port}/diff/v1/chat/completions"

            res_fast = run_llmprobe(
                baseline_url=slow_url,
                candidate_url=fast_url,
                model="test-model",
                prompts=["Explain warps."],
                warmup=1,
                blocks=3,
                max_timing_drift_pct=40.0,
                require_exact_output_match=True,
            )
            self.assertTrue(res_fast["ok"], res_fast)
            self.assertEqual(res_fast["status"], "CANDIDATE_FASTER")
            self.assertEqual(res_fast["primary_metric"], "decode_tok_s")
            self.assertTrue(res_fast["output_parity"]["all_match"])
            self.assertGreater(res_fast["primary_stats"]["geom_speedup_pct"], 50.0)

            # Swapping baseline and candidate MUST invert to CANDIDATE_SLOWER!
            res_slow = run_llmprobe(
                baseline_url=fast_url,
                candidate_url=slow_url,
                model="test-model",
                prompts=["Explain warps."],
                warmup=1,
                blocks=3,
                max_timing_drift_pct=40.0,
                require_exact_output_match=True,
            )
            self.assertTrue(res_slow["ok"], res_slow)
            self.assertEqual(res_slow["status"], "CANDIDATE_SLOWER")

            # Exact output mismatch gate
            res_mis = run_llmprobe(
                baseline_url=slow_url,
                candidate_url=diff_url,
                model="test-model",
                prompts=["Explain warps."],
                warmup=0,
                blocks=2,
                max_timing_drift_pct=40.0,
                require_exact_output_match=True,
            )
            self.assertFalse(res_mis["ok"])
            self.assertEqual(res_mis["status"], "REJECTED_OUTPUT_MISMATCH")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cli_command_abba_swap_and_pci_bus_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "mock_engine.py"
            script.write_text(
                "import json, os, sys\n"
                "assert os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'\n"
                "arm = sys.argv[1]\n"
                "if arm == 'base':\n"
                "    print(json.dumps({'wall_ms': 100.0, 'ttft_ms': 20.0, 'decode_tok_s': 80.0, 'output_text': 'ok'}))\n"
                "else:\n"
                "    print(json.dumps({'wall_ms': 75.0, 'ttft_ms': 15.0, 'decode_tok_s': 110.0, 'output_text': 'ok'}))\n",
                encoding="utf-8",
            )
            base_cmd = f'"{sys.executable}" "{script}" base'
            cand_cmd = f'"{sys.executable}" "{script}" cand'

            r1 = run_llmprobe(
                baseline_cmd=base_cmd,
                candidate_cmd=cand_cmd,
                warmup=1,
                blocks=3,
                rotate_schedule=True,
                require_exact_output_match=True,
            )
            self.assertTrue(r1["ok"], r1)
            self.assertEqual(r1["status"], "CANDIDATE_FASTER")
            self.assertEqual(r1["execution_order"][:4], ["baseline", "candidate", "candidate", "baseline"])
            self.assertEqual(r1["execution_order"][4:8], ["candidate", "baseline", "baseline", "candidate"])

            r2 = run_llmprobe(
                baseline_cmd=cand_cmd,
                candidate_cmd=base_cmd,
                warmup=1,
                blocks=3,
                require_exact_output_match=True,
            )
            self.assertTrue(r2["ok"], r2)
            self.assertEqual(r2["status"], "CANDIDATE_SLOWER")


class TestNativeCudaSourcesSanity(unittest.TestCase):
    def test_runner_and_hook_and_generic_runner_sources(self) -> None:
        runner_cu = (REPO_ROOT / "src" / "cuda_xray" / "native" / "cuda_xray_runner.cu").read_text(encoding="utf-8")
        hook_h = (REPO_ROOT / "src" / "cuda_xray" / "native" / "cuda_xray_hook.h").read_text(encoding="utf-8")
        generic_cu = (REPO_ROOT / "src" / "cuda_xray" / "native" / "cuda_generic_runner.cu").read_text(encoding="utf-8")

        # cuda_xray_runner.cu checks
        self.assertIn("for (int d = 0; d < count; ++d)", runner_cu)
        self.assertIn("binary_sha256", runner_cu)
        self.assertIn("fill_deterministic_varied_f32", runner_cu)
        self.assertNotIn("h_a(n_sz, 1.0f)", runner_cu)
        self.assertIn("explicit positive --n is required in both diff and bench modes", runner_cu)

        # cuda_xray_hook.h checks
        self.assertIn("C++11/CUDA", hook_h)
        self.assertIn("CUDA_XRAY_RECORD_GRAPH_LAUNCH", hook_h)
        self.assertNotIn("Zero runtime overhead", hook_h)

        # cuda_generic_runner.cu checks
        for tok in (
            "cuModuleLoadData",
            "cuModuleGetFunction",
            "cuLaunchKernel",
            "module_path",
            "shared_mem_bytes",
            "l2_flush_bytes",
            "warmup_iters",
            "elapsed_ms_samples",
            "output_sha256",
            "binary_sha256",
            "device_uuid",
        ):
            self.assertIn(tok, generic_cu)

        # Offline nvcc syntax/dryrun compilation check if nvcc is in PATH (ZERO GPU execution)
        nvcc = shutil.which("nvcc")
        if nvcc:
            with tempfile.TemporaryDirectory() as td:
                for src_name in ("cuda_xray_runner.cu", "cuda_generic_runner.cu"):
                    src_p = REPO_ROOT / "src" / "cuda_xray" / "native" / src_name
                    obj_p = Path(td) / f"{src_p.stem}.o"
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = ""
                    proc = subprocess.run(
                        [nvcc, "-std=c++17", "-O2", "-c", str(src_p), "-o", str(obj_p)],
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, f"{src_name} compile failed:\n{proc.stderr}")

    @unittest.skipUnless(shutil.which("nvcc"), "nvcc not found in PATH")
    def test_compiled_generic_runner_o3_validate_spec_and_dynamic_shapes_offline(self) -> None:
        """Compile cuda_generic_runner.cu with nvcc -std=c++17 -O3 -arch=sm_120a -lcuda and exercise
        the REAL binary offline (CUDA_VISIBLE_DEVICES='') via --validate-spec (P0-1 UAF & P0-2 CLI parity).
        """
        nvcc = shutil.which("nvcc")
        assert nvcc is not None
        src_p = REPO_ROOT / "src" / "cuda_xray" / "native" / "cuda_generic_runner.cu"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""

        with tempfile.TemporaryDirectory(prefix="cuda_xray_generic_o3_") as td:
            tmp = Path(td)
            bin_p = tmp / "cuda_generic_runner"
            comp = subprocess.run(
                [nvcc, "-std=c++17", "-O3", "-arch=sm_120a", str(src_p), "-lcuda", "-o", str(bin_p)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"nvcc -O3 compile failed:\n{comp.stderr}")

            mod_p = tmp / "kernel_base.ptx"
            mod_p.write_text(".version 8.7\n.target sm_120a\n.entry kernel_base() { ret; }\n", encoding="utf-8")

            runner_spec = {
                "module_path": str(mod_p),
                "kernel": "kernel_base",
                "variant": "base",
                "grid_mode": "auto_1d",
                "block": [256, 1, 1],
                "shared_mem_bytes": 0,
                "warmup_iters": 2,
                "iters": 40,
                "args": [
                    {"name": "a", "kind": "buffer", "role": "input", "dtype": "f32", "elements": 1024, "scale_with_n": True},
                    {"name": "b", "kind": "buffer", "role": "input", "dtype": "f32", "elements": 1024, "scale_with_n": True},
                    {"name": "out", "kind": "buffer", "role": "output", "dtype": "f32", "elements": 1024, "scale_with_n": True},
                    {"name": "alpha", "kind": "scalar", "dtype": "f32", "value": 1.25},
                    {"name": "n", "kind": "scalar", "dtype": "i32", "value": 1024, "scale_with_n": True},
                ],
            }
            spec_p = tmp / "runner_spec.json"
            spec_p.write_text(json.dumps(runner_spec, indent=2), encoding="utf-8")

            # 1. Valid runner_spec.json at default N=1024 (proves JsonParser UAF under -O3 is gone)
            p_base = subprocess.run(
                [str(bin_p), "--validate-spec", "--spec", str(spec_p)],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertEqual(p_base.returncode, 0, p_base.stderr)
            d_base = json.loads(p_base.stdout)
            self.assertTrue(d_base["ok"])
            self.assertEqual(d_base["mode"], "validate-spec")
            self.assertEqual(d_base["grid"], [4, 1, 1])
            self.assertEqual(d_base["block"], [256, 1, 1])
            self.assertEqual(d_base["args"][0]["payload_bytes"], 1024 * 4)
            self.assertEqual(d_base["args"][4]["value"], 1024)

            # 2. Odd-tail --n 1027 with --input-a / --input-b / --out + --set-arg + --smem
            in_a_1027 = tmp / "in_a_1027.bin"
            in_b_1027 = tmp / "in_b_1027.bin"
            in_a_1027.write_bytes(b"\x00" * (1027 * 4))
            in_b_1027.write_bytes(b"\x00" * (1027 * 4))
            p_odd = subprocess.run(
                [
                    str(bin_p), "--validate-spec", "--mode", "diff", "--spec", str(spec_p),
                    "--n", "1027",
                    "--input-a", str(in_a_1027), "--input-b", str(in_b_1027),
                    "--out", str(tmp / "out_1027.bin"),
                    "--set-arg", "alpha=2.5",
                    "--smem", "2048",
                    "--canary-bytes", "256",
                ],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertEqual(p_odd.returncode, 0, p_odd.stderr)
            d_odd = json.loads(p_odd.stdout)
            self.assertEqual(d_odd["n"], 1027)
            self.assertEqual(d_odd["grid"], [5, 1, 1])  # ceil(1027 / 256) == 5
            self.assertEqual(d_odd["shared_mem_bytes"], 2048)
            self.assertEqual(d_odd["args"][0]["payload_bytes"], 1027 * 4)
            self.assertEqual(d_odd["args"][0]["file_size_bytes"], 1027 * 4)
            self.assertEqual(d_odd["args"][1]["payload_bytes"], 1027 * 4)
            self.assertEqual(d_odd["args"][2]["total_bytes"], 1027 * 4 + 512)
            self.assertAlmostEqual(d_odd["args"][3]["value"], 2.5, places=5)
            self.assertEqual(d_odd["args"][4]["value"], 1027)

            # 3. Aligned --n 1024 with --input name=path + explicit --grid/--block/--output
            in_a_1024 = tmp / "in_a_1024.bin"
            in_b_1024 = tmp / "in_b_1024.bin"
            in_a_1024.write_bytes(b"\x00" * (1024 * 4))
            in_b_1024.write_bytes(b"\x00" * (1024 * 4))
            p_aln = subprocess.run(
                [
                    str(bin_p), "--validate-spec", "--mode", "diff", "--spec", str(spec_p),
                    "--n", "1024",
                    "--input", f"a={in_a_1024}", "--input", f"b={in_b_1024}",
                    "--output", str(tmp / "out_1024.bin"),
                    "--grid", "8,1,1", "--block", "128,1,1",
                ],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertEqual(p_aln.returncode, 0, p_aln.stderr)
            d_aln = json.loads(p_aln.stdout)
            self.assertEqual(d_aln["grid"], [8, 1, 1])
            self.assertEqual(d_aln["block"], [128, 1, 1])
            self.assertEqual(d_aln["args"][0]["payload_bytes"], 4096)
            self.assertEqual(d_aln["args"][1]["file_size_bytes"], 4096)

            # 4. Negative controls: mismatched input size, invalid --n 0, unknown --set-arg fail closed
            p_bad_sz = subprocess.run(
                [str(bin_p), "--validate-spec", "--spec", str(spec_p), "--n", "1027", "--input-a", str(in_a_1024)],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertNotEqual(p_bad_sz.returncode, 0)
            self.assertIn("size mismatch", p_bad_sz.stderr)

            p_bad_n = subprocess.run(
                [str(bin_p), "--validate-spec", "--spec", str(spec_p), "--n", "0"],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertNotEqual(p_bad_n.returncode, 0)

            p_bad_arg = subprocess.run(
                [str(bin_p), "--validate-spec", "--spec", str(spec_p), "--set-arg", "nonexistent=1"],
                capture_output=True, text=True, env=env, check=False,
            )
            self.assertNotEqual(p_bad_arg.returncode, 0)


if __name__ == "__main__":
    unittest.main()
