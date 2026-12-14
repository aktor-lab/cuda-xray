"""Permanent offline CPU-only adversarial regressions for preflight v4 readiness.

Reproduces EVERY P0 and P1 finding from /tmp/xray-phase2-v3-audit-SGJIzWOb/review.md
with paired valid controls, launch counters, portable synthetic fixtures (always run),
and explicit unittest.skipTest() guards for external v4 workspace integration tests.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cuda_xray.chip_profiles import compute_occupancy
from cuda_xray.diff_tester import run_diff_test
from cuda_xray.dossier import build_dossier, evaluate_pre_gate
from cuda_xray.pick import run_pick
from cuda_xray.profiler import (
    compute_app_wall_receipt_sha256,
    parse_ncu_csv,
    parse_nsys_sqlite,
    run_profile,
    verify_app_wall_receipt,
)

def _env_path(name: str) -> Path | None:
    val = os.environ.get(name)
    return Path(val) if val else None


V4_DIR: Path | None = _env_path("CUDA_XRAY_TEST_V4_DIR")
GPU0_UUID = "GPU-8990478f-91ee-1f6c-881d-9a42e95fe4c6"
GPU1_UUID = "GPU-79cc115e-9e78-7d28-ef83-ea91389a769d"
MANGLED_40 = (
    "_ZN6basalt7kernels46_GLOBAL__N__58495016_13_iq_kernels_cu_ff8f9ae9"
    "17mmvq_multi_kernelILi40ELi8ELb0EEEvPKhmPK10block_q8_1Pfiii"
)
DEMANGLED_40 = (
    "void basalt::kernels::<unnamed>::mmvq_multi_kernel<(int)40, (int)8, (bool)0>"
    "(const unsigned char *, unsigned long, const block_q8_1 *, float *, int, int, int)"
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-m", "cuda_xray", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _make_receipt(
    *,
    child_pid: int = 5050,
    external_wall_ms: float = 110.6018,
    launch_s: float = 1797225000.0,
    exit_s: float | None = None,
    device_uuid: str = GPU0_UUID,
    workload: str = "basalt_dense_window_app_v4",
    iters: int = 3000,
    returncode: int = 0,
    run_id: str = "v4_test_run",
    binary_sha256: str = "b" * 64,
) -> dict:
    rec = {
        "schema": "cuda-xray-app-wall-receipt/1",
        "ok": True,
        "run_id": run_id,
        "wrapper_pid": 99999,
        "child_pid": child_pid,
        "child_binary": "/fake/basalt_dense_window_app_v4",
        "child_binary_sha256": binary_sha256,
        "child_argv": ["/fake/basalt_dense_window_app_v4", "--device", "0", "--iters", str(iters)],
        "child_returncode": returncode,
        "child_workload": workload,
        "child_iters": iters,
        "child_warmup": 3,
        "child_device_uuid": device_uuid,
        "external_launch_epoch_s": launch_s,
        "external_exit_epoch_s": exit_s if exit_s is not None else (launch_s + external_wall_ms / 1000.0),
        "external_wall_ms": external_wall_ms,
        "child_internal_wall_ms": external_wall_ms * 0.96,
    }
    rec["receipt_sha256"] = compute_app_wall_receipt_sha256(rec)
    return rec


def _build_synthetic_3003_sqlite(
    db_path: Path,
    *,
    pid_4352: int = 5050,
    pid_1280: int = 5050,
    dev_4352: int = 0,
    dev_1280: int = 0,
    include_1280: bool = True,
    strip_pid: bool = False,
    strip_gpu_tables: bool = False,
    strip_session_time: bool = False,
    session_start_s: float = 1797225000.0,
) -> None:
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    con.execute(
        'CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ('
        'start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, '
        'demangledName INTEGER, shortName INTEGER, mangledName INTEGER, '
        'gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, '
        'staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, registersPerThread INTEGER, graphId INTEGER)'
    )
    con.execute(
        'CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME ('
        'start INTEGER, "end" INTEGER, globalTid INTEGER, correlationId INTEGER)'
    )
    if not strip_gpu_tables:
        con.execute("CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT, uuid TEXT)")
        con.execute("CREATE TABLE TARGET_INFO_CUDA_DEVICE (gpuId INTEGER, cudaId INTEGER, pid INTEGER)")
        con.execute("INSERT INTO TARGET_INFO_GPU VALUES (0, 'RTX PRO 6000', ?)", (GPU0_UUID.removeprefix("GPU-"),))
        con.execute("INSERT INTO TARGET_INFO_GPU VALUES (1, 'T400', ?)", (GPU1_UUID.removeprefix("GPU-"),))
        con.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 0, 5050)")
    if not strip_session_time:
        con.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)")
        con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)", (int(session_start_s * 1e9),))
    con.execute("INSERT INTO StringIds VALUES (1, ?), (2, ?), (3, 'mmvq_multi_kernel')", (MANGLED_40, DEMANGLED_40))

    # 3,003 launches of 4352x1x1 (5 us each = 15,015 us total exclusive -> 13.5757% of 110.6018 ms)
    gp_4352 = None if strip_pid else (pid_4352 << 24)
    gp_1280 = None if strip_pid else (pid_1280 << 24)
    rows = []
    t_ns = 5_000_000  # +5 ms from session start
    for _ in range(3003):
        rows.append((t_ns, t_ns + 5000, dev_4352, 1, gp_4352, 2, 3, 1, 4352, 1, 1, 32, 4, 1, 0, 0, 72, None))
        t_ns += 6000
    if include_1280:
        for _ in range(3003):
            rows.append((t_ns, t_ns + 4000, dev_1280, 1, gp_1280, 2, 3, 1, 1280, 1, 1, 32, 4, 1, 0, 0, 72, None))
            t_ns += 5000
    con.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    if not strip_pid:
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,1)", (1_000_000, t_ns + 1_000_000, 5050 << 24))
    con.commit()
    con.close()


class TestPreflightV4_P0_2_PerLaunchProvenanceAndDualGeometryGate(unittest.TestCase):
    """P0-2: Reproduces every Astra checks/{good,different_process,different_device,missing_second,stale_3s,missing_all,receipt_wall,probe390} control."""

    def test_all_eight_provenance_and_dual_geometry_controls(self) -> None:
        req_geoms = [
            {"grid": [4352, 1, 1], "block": [32, 4, 1], "smem": 0, "calls": 3003, "role": "target"},
            {"grid": [1280, 1, 1], "block": [32, 4, 1], "smem": 0, "calls": 3003, "role": "companion"},
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            wm = tdp / "wm.json"

            # 1. GOOD control: exact 3,003 + 3,003 child launches, 15,015 us / 110.6018 ms = 13.5757% (target-only, NOT summed with 1280!)
            db_good = tdp / "good.sqlite"
            _build_synthetic_3003_sqlite(db_good)
            rec_good = _make_receipt()
            rec_good_p = tdp / "rec_good.json"
            rec_good_p.write_text(json.dumps(rec_good), encoding="utf-8")
            prof_good = run_profile(nsys_sqlite_path=db_good, app_wall_receipt_path=rec_good_p)
            self.assertTrue(prof_good["ok"])
            self.assertTrue(prof_good["timeline"]["provenance_bound"])
            self.assertTrue(prof_good["timeline"]["app_wall_receipt_verified"])

            d_good = build_dossier(
                kernel_name=MANGLED_40,
                profile=prof_good,
                world_model_path=wm,
                require_same_run_e2e=True,
                required_geometries=req_geoms,
            )
            self.assertTrue(d_good["ok"], d_good)
            tgg = d_good["gate"]["target_geometry_gate"]
            self.assertAlmostEqual(tgg["geometry_app_e2e_share_pct"], 13.5757, places=3)
            self.assertEqual(len(tgg["required_geometries"]), 2)
            # CLI --required-geometry check as well!
            prof_good_p = tdp / "prof_good.json"
            prof_good_p.write_text(json.dumps(prof_good), encoding="utf-8")
            c_good = _cli([
                "dossier", "--kernel", MANGLED_40, "--arch", "sm_120a",
                "--profile-json", str(prof_good_p), "--world-model", str(wm),
                "--require-same-run-e2e",
                "--required-geometry", "grid=4352x1x1,block=32x4x1,smem=0,calls=3003,role=target",
                "--required-geometry", "grid=1280x1x1,block=32x4x1,smem=0,calls=3003,role=companion",
                "--json",
            ])
            self.assertEqual(c_good.returncode, 0, c_good.stdout)

            # 2. different_process: moving EVERY 4352 launch to PID 123456 MUST BLOCK!
            db_pid = tdp / "diff_pid.sqlite"
            _build_synthetic_3003_sqlite(db_pid, pid_4352=123456, pid_1280=5050)
            prof_pid = run_profile(nsys_sqlite_path=db_pid, app_wall_receipt_path=rec_good_p)
            d_pid = build_dossier(
                kernel_name=MANGLED_40,
                profile=prof_pid,
                world_model_path=wm,
                require_same_run_e2e=True,
                required_geometries=req_geoms,
            )
            self.assertFalse(d_pid["ok"], "Moving all 4352 launches to PID 123456 MUST BLOCK!")
            self.assertEqual(d_pid["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

            # 3. different_device: moving all launches to deviceId=1 while keeping (5050, 0)->gpuId=0 MUST REJECT!
            db_dev = tdp / "diff_dev.sqlite"
            _build_synthetic_3003_sqlite(db_dev, dev_4352=1, dev_1280=1)
            with self.assertRaises(ValueError):
                parse_nsys_sqlite(db_dev, app_wall_receipt=rec_good)

            # 4. missing_second: deleting all 1280 launches MUST BLOCK!
            db_no1280 = tdp / "no1280.sqlite"
            _build_synthetic_3003_sqlite(db_no1280, include_1280=False)
            prof_no1280 = run_profile(nsys_sqlite_path=db_no1280, app_wall_receipt_path=rec_good_p)
            d_no1280 = build_dossier(
                kernel_name=MANGLED_40,
                profile=prof_no1280,
                world_model_path=wm,
                require_same_run_e2e=True,
                required_geometries=req_geoms,
            )
            self.assertFalse(d_no1280["ok"], "Deleting companion 1280 launches MUST BLOCK!")
            self.assertEqual(d_no1280["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

            # 5. stale_3s: shifting child receipt window 3 seconds earlier MUST REJECT!
            rec_stale = _make_receipt(launch_s=1797225000.0 - 3.0)
            with self.assertRaises(ValueError):
                parse_nsys_sqlite(db_good, app_wall_receipt=rec_stale)

            # 6. missing_all: stripping PID, GPU tables, and session time MUST REJECT!
            db_strip = tdp / "missing_all.sqlite"
            _build_synthetic_3003_sqlite(db_strip, strip_pid=True, strip_gpu_tables=True, strip_session_time=True)
            with self.assertRaises(ValueError):
                parse_nsys_sqlite(db_strip, app_wall_receipt=rec_good)

            # 7. receipt_wall: contradictory wall endpoints (5s epoch span vs 110.6 ms monotonic, OR 10 ms vs 110.6 ms) MUST REJECT!
            rec_bad_wall1 = _make_receipt(launch_s=1797225000.0, exit_s=1797225005.0, external_wall_ms=110.6018)
            rec_bad_wall2 = _make_receipt(launch_s=1797225000.0, exit_s=1797225000.010, external_wall_ms=110.6018)
            with self.assertRaises(ValueError):
                verify_app_wall_receipt(rec_bad_wall1)
            with self.assertRaises(ValueError):
                verify_app_wall_receipt(rec_bad_wall2)

            # 8. probe390: bare denominator (--app-wall-ms 390, NO receipt) MUST BLOCK under --require-same-run-e2e!
            prof_bare = run_profile(nsys_sqlite_path=db_good, app_wall_ms=390.0)
            self.assertFalse(prof_bare["timeline"]["app_wall_receipt_verified"])
            d_bare = build_dossier(
                kernel_name=MANGLED_40,
                profile=prof_bare,
                world_model_path=wm,
                require_same_run_e2e=True,
                required_geometries=req_geoms,
            )
            self.assertFalse(d_bare["ok"], "Bare denominator with no receipt MUST BLOCK under --require-same-run-e2e!")
            self.assertEqual(d_bare["gate"]["status"], "BLOCK_MISSING_EVIDENCE")


class TestPreflightV4_P1_1_WarmupQ8BindingAndRejectedSlotArchival(unittest.TestCase):
    """P1-1 & P1-3: Wrong warmup Q8_1 refuses BEFORE timed slots; refused raw slot archived in rejected_slots."""

    def test_warmup_wrong_q8_stops_before_timed_slots_and_preserves_cache_and_rejected_slot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            b0, b1 = tdp / "base.bin", tdp / "cand.bin"
            b0.write_bytes(b"base-v4")
            b1.write_bytes(b"cand-v4")
            sha0, sha1 = _sha256_file(b0), _sha256_file(b1)

            good_th = {
                "raw_input_a_sha256": "1" * 64,
                "raw_input_b_sha256": "2" * 64,
                "weights_sha256": "3" * 64,
                "prequant_x_sha256": "4" * 64,
                "quantized_xq_sha256": "5" * 64,
                "input_digest_sha256": "6" * 64,
            }
            diff_runner = tdp / "diff_runner.py"
            diff_runner.write_text(
                f"#!/usr/bin/env python3\nimport json, sys\n"
                f"TH = {good_th!r}\n"
                f"SHAS = {{'base': {sha0!r}, 'cand': {sha1!r}}}\n"
                "def g(f): return sys.argv[sys.argv.index(f)+1]\n"
                "var = g('--variant'); n = int(g('--n')); cb = int(g('--canary-bytes')); outf = g('--output-file')\n"
                "buf = bytearray(open(outf, 'rb').read())\n"
                "for i in range(n): buf[cb + 4*i : cb + 4*(i+1)] = b'\\x00\\x00\\x80\\x3f'\n"
                "open(outf, 'wb').write(bytes(buf))\n"
                f"print(json.dumps({{'ok':True,'mode':'diff','variant':var,'binary_sha256':SHAS[var],'sm_arch':'sm_120a',"
                f"'device':'RTX PRO 6000','device_index':0,'device_uuid':'{GPU0_UUID}','dtype':'f32','output_elements':n,'n':n,'inputs_immutable':True, **TH}}))\n",
                encoding="utf-8",
            )
            diff_runner.chmod(0o755)
            spec = {
                "id": "v4_warmup_q8_test",
                "output_dtype": "f32",
                "parity_mode": "bit_exact",
                "atol": 0.0,
                "rtol": 0.0,
                "canary_bytes": 256,
                "seed": 1337,
                "output_elements": "N",
                "base_shape": {"N": 64},
                "inputs": [{"name": "a", "elements": "N", "dtype": "f32"}],
                "device": {"name": "RTX PRO 6000", "sm_arch": "sm_120a", "device_index": 0, "device_uuid": GPU0_UUID, "l2_cache_mib": 128.0},
                "toolchain": {"cuda_version": "13.1.115", "sm_arch": "sm_120a", "cxx_id": "GNU", "cxx_version": "15.2.0", "flags": ["-O3"]},
                "variants": [
                    {
                        "label": "base", "binary": str(b0), "function_name": "k_base",
                        "diff_cmd": [sys.executable, str(diff_runner), "--variant", "base", "--n", "{N}", "--canary-bytes", "{canary_bytes}", "--output-file", "{output_file}"],
                    },
                    {
                        "label": "cand", "binary": str(b1), "function_name": "k_cand",
                        "diff_cmd": [sys.executable, str(diff_runner), "--variant", "cand", "--n", "{N}", "--canary-bytes", "{canary_bytes}", "--output-file", "{output_file}"],
                    },
                ],
            }

            rec_p = tdp / "diff_rec.json"
            diff_res = run_diff_test(spec, out_path=rec_p)
            self.assertTrue(diff_res["eligible_for_pick"], diff_res)

            # Seed a valid cache first!
            cache_p = tdp / "pick_cache.json"
            seen_env_q8: list[str] = []

            def _make_bench(mode: str, counters: dict[str, int]):
                def _bench(variant: dict, slot: str, is_w: bool, fm: int, run_nonce: str = "") -> dict:
                    counters["warmup" if is_w else "timed"] += 1
                    seen_env_q8.append(os.environ.get("CUDA_XRAY_EXPECTED_QUANTIZED_XQ_SHA256", ""))
                    t0 = time.time()
                    time.sleep(0.002)
                    t1 = time.time()
                    t_req, t_ack = t0 + (t1 - t0) * 0.25, t0 + (t1 - t0) * 0.75
                    is_base = variant["label"] == "base"
                    med = 100.0 if is_base else 75.0
                    th = dict(good_th)
                    if mode == "wrong_warmup_q8" and is_w and variant["label"] == "cand":
                        th["quantized_xq_sha256"] = "f" * 64
                    telem_samples = [
                        {"t_req_s": t_req, "t_ack_s": t_ack, "uuid": GPU0_UUID, "clock_sm_mhz": 2500.0, "power_w": 180.0, "temp_c": 52.0}
                    ]
                    if mode == "raw_bad_timed" and (not is_w) and counters["timed"] == 1:
                        telem_samples = [
                            {"t_req_s": t_req, "t_ack_s": t_ack, "uuid": GPU1_UUID, "clock_sm_mhz": 2500.0, "power_w": 180.0, "temp_c": 52.0}
                        ]
                    return {
                        "ok": True,
                        "mode": "bench",
                        "variant": variant["label"],
                        "binary_sha256": sha0 if is_base else sha1,
                        "sm_arch": "sm_120a",
                        "device": "RTX PRO 6000",
                        "device_index": 0,
                        "device_uuid": GPU0_UUID,
                        "n": 64,
                        "dtype": "f32",
                        "output_elements": 64,
                        "warmup": 2,
                        "iters": 5,
                        "slot": slot,
                        "run_nonce": run_nonce,
                        "l2_cache_bytes": 128 * 1024 * 1024,
                        "l2_flushed_bytes": fm * 1024 * 1024,
                        "measurement_start_s": t0,
                        "measurement_end_s": t1,
                        "median_us": med,
                        "raw_samples_us": [med] * 5,
                        "telemetry_device_uuid": GPU0_UUID,
                        "telemetry_sample_intervals_s": [[t_req, t_ack]],
                        "telemetry_timestamps_s": [t_ack],
                        "telemetry_samples": telem_samples,
                        "clock_sm_mhz": 2500.0,
                        "power_w": 180.0,
                        "temp_c": 52.0,
                        **th,
                    }
                return _bench

            c_ok = {"warmup": 0, "timed": 0}
            r_ok = run_pick(
                spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                cache_path=cache_p, require_raw_telemetry=True, bench_fn=_make_bench("good", c_ok),
            )
            self.assertTrue(r_ok["ok"], r_ok)
            self.assertEqual(r_ok["status"], "PICKED")
            self.assertTrue(all(x == good_th["quantized_xq_sha256"] for x in seen_env_q8), "Expected Q8_1 env var on EVERY slot!")
            cache_sha = _sha256_file(cache_p)

            # Control 1 (pick_warm): wrong warmup Q8_1 MUST refuse BEFORE ANY timed slot runs!
            c_warm = {"warmup": 0, "timed": 0}
            r_warm = run_pick(
                spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                cache_path=cache_p, require_raw_telemetry=True, bench_fn=_make_bench("wrong_warmup_q8", c_warm),
            )
            self.assertFalse(r_warm["ok"], r_warm)
            self.assertEqual(r_warm["status"], "REFUSED_RUNNER_MISMATCH")
            self.assertEqual(c_warm["timed"], 0, "Wrong warmup Q8_1 MUST NOT reach any timed slot!")
            self.assertTrue(r_warm["cache_preserved_byte_for_byte"])
            self.assertEqual(_sha256_file(cache_p), cache_sha)
            self.assertEqual(len(r_warm.get("rejected_slots") or []), 1)
            self.assertEqual(r_warm["rejected_slots"][0]["raw_response"]["quantized_xq_sha256"], "f" * 64)

            # Control 2 (pick_rawbad): bad raw telemetry on timed slot preserves exact refused raw slot in rejected_slots!
            c_rb = {"warmup": 0, "timed": 0}
            r_rb = run_pick(
                spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                cache_path=cache_p, require_raw_telemetry=True, bench_fn=_make_bench("raw_bad_timed", c_rb),
            )
            self.assertFalse(r_rb["ok"], r_rb)
            self.assertEqual(c_rb["timed"], 1)
            self.assertTrue(r_rb["cache_preserved_byte_for_byte"])
            self.assertEqual(_sha256_file(cache_p), cache_sha)
            self.assertEqual(len(r_rb.get("rejected_slots") or []), 1)
            self.assertEqual(r_rb["rejected_slots"][0]["raw_response"]["telemetry_samples"][0]["uuid"], GPU1_UUID)


class TestPreflightV4_P1_2_MemorySubsystemSolVetoAndUnmatchedNcu(unittest.TestCase):
    """P1-2: 91.5% memory-subsystem SOL vetoes structural tweaks; unmatched short-only NCU row fails closed."""

    def test_memory_only_saturation_veto_and_unmatched_short_ncu_row(self) -> None:
        # 1. Direct pre-gate check: 91.5% memory SOL, 29% DRAM, 30% SM at 1.951% share -> BLOCK_SOL_SATURATED!
        g = evaluate_pre_gate(
            sol_bw_pct=29.0,
            sol_memory_pct=91.5,
            sol_compute_pct=30.0,
            e2e_share_pct=1.951,
            sol_headroom_strict=True,
        )
        self.assertFalse(g["passed"], g)
        self.assertEqual(g["status"], "BLOCK_SOL_SATURATED")
        self.assertAlmostEqual(g["max_sol_pct"], 91.5, places=3)
        self.assertAlmostEqual(g["sol_headroom_pct"], 8.5, places=3)

        # 2. Full NCU CSV -> dossier check (memoryOnly fixture + short-only unmatched NCU row)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            wm = tdp / "wm.json"
            db = tdp / "good.sqlite"
            _build_synthetic_3003_sqlite(db)
            rec_p = tdp / "rec.json"
            rec_p.write_text(json.dumps(_make_receipt()), encoding="utf-8")

            # memoryOnly CSV with full mangled name -> BLOCK_SOL_SATURATED!
            ncu_mem_csv = tdp / "memory_only.csv"
            ncu_mem_csv.write_text(
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                f'"0","{MANGLED_40}","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","91.5"\n'
                f'"0","{MANGLED_40}","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","29.0"\n'
                f'"0","{MANGLED_40}","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","30.0"\n',
                encoding="utf-8",
            )
            prof_mem = run_profile(ncu_csv_path=ncu_mem_csv, nsys_sqlite_path=db, app_wall_receipt_path=rec_p)
            d_mem = build_dossier(
                kernel_name=MANGLED_40,
                profile=prof_mem,
                world_model_path=wm,
                sol_headroom_strict=True,
                require_same_run_e2e=True,
            )
            self.assertFalse(d_mem["ok"], d_mem)
            self.assertEqual(d_mem["gate"]["status"], "BLOCK_SOL_SATURATED")
            self.assertAlmostEqual(d_mem["gate"]["max_sol_pct"], 91.5, places=3)

            # Short-only unmatched NCU CSV row MUST fail closed under require_same_run_e2e (never silently dropped)!
            ncu_short_csv = tdp / "short_only.csv"
            ncu_short_csv.write_text(
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","mmvq_multi_kernel","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","91.5"\n',
                encoding="utf-8",
            )
            prof_short = run_profile(ncu_csv_path=ncu_short_csv, nsys_sqlite_path=db, app_wall_receipt_path=rec_p)
            d_short = build_dossier(
                kernel_name=MANGLED_40,
                profile=prof_short,
                world_model_path=wm,
                sol_headroom_strict=True,
                require_same_run_e2e=True,
            )
            self.assertFalse(d_short["ok"], "Short-only unmatched NCU row MUST NOT silently pass!")
            self.assertEqual(d_short["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

            # Valid control: full mangled NCU row with 70% memory, 68% DRAM, 30% SM -> PASSES!
            ncu_ok_csv = tdp / "ok_ncu.csv"
            ncu_ok_csv.write_text(
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                f'"0","{MANGLED_40}","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","70.0"\n'
                f'"0","{MANGLED_40}","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","68.0"\n'
                f'"0","{MANGLED_40}","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","30.0"\n',
                encoding="utf-8",
            )
            prof_ok = run_profile(ncu_csv_path=ncu_ok_csv, nsys_sqlite_path=db, app_wall_receipt_path=rec_p)
            d_ok = build_dossier(
                kernel_name=MANGLED_40,
                profile=prof_ok,
                world_model_path=wm,
                sol_headroom_strict=True,
                require_same_run_e2e=True,
            )
            self.assertTrue(d_ok["ok"], d_ok)
            self.assertAlmostEqual(d_ok["gate"]["max_sol_pct"], 70.0, places=3)


class TestPreflightV4_P1_4_Cta256OccupancyMath(unittest.TestCase):
    """P1-4: Verify cand2_smem_act 256-thread occupancy (4 blocks/SM, next reg cliff 48) vs cand1_reg64 128-thread (8 blocks, cliff 56)."""

    def test_cand1_128t_and_cand2_256t_occupancy_cliffs(self) -> None:
        occ_c1 = compute_occupancy("sm_120a", registers=64, block_threads=128, smem_bytes=0)
        self.assertEqual(occ_c1["active_blocks_per_sm"], 8)
        self.assertAlmostEqual(occ_c1["theoretical_occupancy_pct"], 66.67, places=2)
        self.assertEqual(occ_c1["next_register_cliff"]["target_registers"], 56)

        occ_c2 = compute_occupancy("sm_120a", registers=61, block_threads=256, smem_bytes=4608)
        self.assertEqual(occ_c2["active_blocks_per_sm"], 4)
        self.assertAlmostEqual(occ_c2["theoretical_occupancy_pct"], 66.67, places=2)
        self.assertEqual(occ_c2["next_register_cliff"]["target_registers"], 48)


class TestPreflightV4_ExternalV4WorkspaceOrchestrationAndControls(unittest.TestCase):
    """External v4 workspace integration: reproduces ALL Astra v3-audit controls with launch counters + valid full mock orchestration."""

    def test_v4_wrapper_manifest_ncu_parity_loop_and_visibility_controls(self) -> None:
        if V4_DIR is None:
            self.skipTest("CUDA_XRAY_TEST_V4_DIR not set; external v4 workspace unavailable")
        orig_script = V4_DIR / "run_qualified_phase2_gpu0_v4.sh"
        wrapper = V4_DIR / "scripts" / "run_profiled_workload_v4.py"
        loop_script = V4_DIR / "scripts" / "run_synthetic_loop_v4.py"
        verifier = V4_DIR / "scripts" / "verify_phase2_evidence_v4.py"
        if not (orig_script.is_file() and wrapper.is_file() and loop_script.is_file() and verifier.is_file()):
            self.skipTest(f"External v4 workspace unavailable: {V4_DIR}")

        # Verify P1-4 frozen CTA analysis & addendum wording in v4 workspace
        c2_ana = json.loads((V4_DIR / "specs" / "runner_v4_cand2_256t_analyze.json").read_text(encoding="utf-8"))
        c2_k = [k for k in c2_ana["kernels"] if "smem_act" in k["kernel"]][0]
        self.assertEqual(c2_ana["block_threads"], 256)
        self.assertEqual(c2_k["occupancy"]["active_blocks_per_sm"], 4)
        self.assertEqual(c2_k["occupancy"]["next_register_cliff"]["target_registers"], 48)
        addendum_txt = (V4_DIR / "CORRECTION_ADDENDUM_V4.md").read_text(encoding="utf-8")
        self.assertIn("0.411%", addendum_txt)
        self.assertNotIn("<0.4%", addendum_txt)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Isolated temp copy adapting legacy ambiguous --chip key without touching archived v4 bundle
            orig_text = orig_script.read_text(encoding="utf-8")
            adapted_text = orig_text.replace("--chip rtx_pro_6000_blackwell", "--chip rtx_pro_6000_blackwell_workstation")
            self.assertNotEqual(adapted_text, orig_text)
            script = tdp / orig_script.name
            script.write_text(adapted_text, encoding="utf-8")
            script.chmod(0o755)
            counts_p = tdp / "launch_counts.json"

            def _reset_counts() -> None:
                counts_p.write_text(json.dumps({"nsys": 0, "ncu": 0, "diff": 0, "parity": 0, "bench": 0, "loop": 0}), encoding="utf-8")

            def _read_counts() -> dict[str, int]:
                return json.loads(counts_p.read_text(encoding="utf-8"))

            # Build mock tools that increment exact launch counters in counts_p
            mock_smi = tdp / "mock_nvidia_smi.py"
            mock_smi.write_text(
                "#!/usr/bin/env python3\nimport os, sys\n"
                "busy = os.environ.get('MOCK_BUSY_GPU', '0') == '1'\n"
                "if any('compute-apps' in a for a in sys.argv):\n"
                "    sys.exit(0)\n"
                "print('index, name, uuid, utilization.gpu [%], memory.used [MiB], temperature.gpu, clocks.current.sm [MHz]')\n"
                f"u = '{GPU0_UUID}'\n"
                "if busy:\n"
                "    print(f'0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {u}, 85, 900, 55, 2400')\n"
                "else:\n"
                "    print(f'0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {u}, 0, 120, 40, 210')\n",
                encoding="utf-8",
            )
            mock_smi.chmod(0o755)

            mock_workload = tdp / "mock_workload.py"
            mock_workload.write_text(
                "#!/usr/bin/env python3\nimport hashlib, json, os, sys, time\n"
                "iters = int(sys.argv[sys.argv.index('--iters') + 1]) if '--iters' in sys.argv else 10\n"
                "warmup = int(sys.argv[sys.argv.index('--warmup') + 1]) if '--warmup' in sys.argv else 3\n"
                "run_id = sys.argv[sys.argv.index('--run-id') + 1] if '--run-id' in sys.argv else ''\n"
                "exp_u = sys.argv[sys.argv.index('--expected-uuid') + 1] if '--expected-uuid' in sys.argv else ''\n"
                "t0 = time.monotonic(); e0 = time.time(); time.sleep(0.06)\n"
                "ms = (time.monotonic() - t0) * 1000.0; e1 = time.time()\n"
                "sha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "wl_name = os.environ.get('MOCK_BAD_WORKLOAD', 'basalt_dense_window_app_v4')\n"
                "rep_iters = int(os.environ.get('MOCK_BAD_ITERS', str(iters)))\n"
                "print(json.dumps({'ok':True,'workload':wl_name,'run_id':run_id,'expected_uuid':exp_u,'pid':os.getpid(),"
                "'binary_sha256':sha,'argv':sys.argv,'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition',"
                f"'device_index':0,'device_uuid':'{GPU0_UUID}','sm_arch':'sm_120a','iters':rep_iters,'warmup':warmup,"
                "'whole_process_wall_ms':ms,'wall_start_epoch_s':e0,'wall_end_epoch_s':e1}))\n",
                encoding="utf-8",
            )
            mock_workload.chmod(0o755)

            # Negative P0-2 wrapper controls: wrong workload & wrong iters (77 vs 10) MUST fail!
            for env_ov in ({"MOCK_BAD_WORKLOAD": "unrelated_bench"}, {"MOCK_BAD_ITERS": "77"}):
                ev = dict(os.environ, **env_ov)
                p_badw = subprocess.run(
                    [
                        sys.executable, str(wrapper),
                        "--receipt-out", str(tdp / "bad_w.json"),
                        "--stdout-log", str(tdp / "bad_w.out"),
                        "--stderr-log", str(tdp / "bad_w.err"),
                        "--run-id", "r_neg",
                        "--expected-workload", "basalt_dense_window_app_v4",
                        "--expected-iters", "10",
                        "--expected-uuid", GPU0_UUID,
                        "--expected-binary-sha256", _sha256_file(mock_workload),
                        "--", str(mock_workload), "--device", "0", "--iters", "10", "--warmup", "3",
                        "--run-id", "r_neg", "--expected-uuid", GPU0_UUID,
                    ],
                    env=ev, capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(p_badw.returncode, 0, f"Wrapper MUST reject {env_ov}!")

            mock_nsys = tdp / "mock_nsys.py"
            mock_nsys.write_text(
                f"#!/usr/bin/env python3\nimport json, os, sqlite3, subprocess, sys, time\n"
                f"COUNTS = '{counts_p}'\n"
                "def bump(k):\n"
                "    d = json.loads(open(COUNTS).read()); d[k] += 1; open(COUNTS,'w').write(json.dumps(d))\n"
                "sub = sys.argv[1]\n"
                "if sub == 'profile':\n"
                "    bump('nsys')\n"
                "    out_base = sys.argv[sys.argv.index('-o') + 1]\n"
                "    idx = sys.argv.index('python3')\n"
                "    t_sess = time.time()\n"
                "    rc = subprocess.run(sys.argv[idx:], check=False).returncode\n"
                "    if rc != 0: sys.exit(rc)\n"
                "    rec_path = sys.argv[sys.argv.index('--receipt-out') + 1]\n"
                "    rec = json.loads(open(rec_path).read())\n"
                "    open(out_base + '.nsys-rep', 'w').write(json.dumps({'pid': rec['child_pid'], 't_sess': t_sess, 't_launch': float(rec['external_launch_epoch_s']), 'calls': int(rec['child_iters']) + int(rec['child_warmup'])}))\n"
                "    sys.exit(0)\n"
                "if sub == 'export':\n"
                "    out_sq = sys.argv[sys.argv.index('-o') + 1]\n"
                "    rep = json.loads(open(sys.argv[-1]).read())\n"
                "    pid, t_sess, calls = int(rep['pid']), float(rep['t_sess']), int(rep['calls'])\n"
                "    off_ns = max(1_000_000, int((float(rep['t_launch']) - t_sess) * 1e9) + 2_000_000)\n"
                "    con = sqlite3.connect(out_sq)\n"
                "    con.execute('CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)')\n"
                "    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, \"end\" INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, demangledName INTEGER, shortName INTEGER, mangledName INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, registersPerThread INTEGER, graphId INTEGER)')\n"
                "    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, \"end\" INTEGER, globalTid INTEGER)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT, uuid TEXT)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_CUDA_DEVICE (gpuId INTEGER, cudaId INTEGER, pid INTEGER)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)')\n"
                f"    con.execute('INSERT INTO StringIds VALUES (1, ?), (2, ?), (3, \"mmvq_multi_kernel\")', ({MANGLED_40!r}, {DEMANGLED_40!r}))\n"
                f"    con.execute('INSERT INTO TARGET_INFO_GPU VALUES (0, \"RTX PRO 6000\", ?)', ({GPU0_UUID.removeprefix('GPU-')!r},))\n"
                "    con.execute('INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 0, ?)', (pid,))\n"
                "    con.execute('INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)', (int(t_sess * 1e9),))\n"
                "    gp = pid << 24; cur_ns = off_ns + 500_000\n"
                "    for _ in range(calls):\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)', (cur_ns, cur_ns + 500_000, gp))\n"
                "        cur_ns += 600_000\n"
                "    for _ in range(calls):\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,1280,1,1,32,4,1,0,0,72,NULL)', (cur_ns, cur_ns + 300_000, gp))\n"
                "        cur_ns += 400_000\n"
                "    con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)', (off_ns, cur_ns + 500_000, gp))\n"
                "    con.commit(); con.close(); sys.exit(0)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            mock_nsys.chmod(0o755)

            mock_ncu = tdp / "mock_ncu.py"
            mock_ncu.write_text(
                f"#!/usr/bin/env python3\nimport json, os, sys\n"
                f"COUNTS = '{counts_p}'\n"
                "d = json.loads(open(COUNTS).read()); d['ncu'] += 1; open(COUNTS,'w').write(json.dumps(d))\n"
                "mode = os.environ.get('MOCK_NCU_MODE', 'deny')\n"
                "if mode == 'deny':\n"
                "    sys.stderr.write('==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters\\n')\n"
                "    sys.exit(1)\n"
                "if mode == 'bad_opt':\n"
                "    sys.stderr.write('==ERROR== Unrecognized option --bogus-flag\\n')\n"
                "    sys.exit(29)\n"
                "if mode == 'no_kernels':\n"
                "    sys.stdout.write('==WARNING== No kernels were profiled.\\n')\n"
                "    sys.exit(0)\n"
                "if mode == 'mem_veto':\n"
                "    print('\"ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"')\n"
                f"    print('\"0\",\"{MANGLED_40}\",\"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"91.5\"')\n"
                f"    print('\"0\",\"{MANGLED_40}\",\"gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"29.0\"')\n"
                f"    print('\"0\",\"{MANGLED_40}\",\"sm__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"30.0\"')\n"
                "    sys.exit(0)\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            mock_ncu.chmod(0o755)

            tb = json.loads((V4_DIR / "specs" / "tensor_binding_v4.json").read_text(encoding="utf-8"))
            q8_sha = hashlib.sha256(b"mock_q8_v4").hexdigest()
            in_dig = hashlib.sha256(f"{tb['weights_sha256']}:{tb['prequant_x_sha256']}:{q8_sha}".encode()).hexdigest()

            mock_runner = tdp / "mock_runner.py"
            mock_runner.write_text(
                f"#!/usr/bin/env python3\nimport hashlib, json, os, sys, time\n"
                f"COUNTS = '{counts_p}'\n"
                f"TB = {tb!r}\n"
                f"Q8 = {q8_sha!r}\n"
                f"IND = {in_dig!r}\n"
                "def bump(k):\n"
                "    d = json.loads(open(COUNTS).read()); d[k] += 1; open(COUNTS,'w').write(json.dumps(d))\n"
                "def g(f, d=''): return sys.argv[sys.argv.index(f)+1] if f in sys.argv else d\n"
                "mode, var = g('--mode'), g('--variant', 'base')\n"
                "bsha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "exp_u = g('--expected-uuid')\n"
                f"if exp_u != '{GPU0_UUID}':\n"
                "    sys.stderr.write(f'ERROR: expected-uuid mismatch {exp_u}\\n'); sys.exit(4)\n"
                "th = {'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "      'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'],\n"
                "      'quantized_xq_sha256': Q8, 'input_digest_sha256': IND}\n"
                "if mode == 'diff':\n"
                "    bump('diff')\n"
                "    n, nc, cb = int(g('--n')), int(g('--ncols', '8')), int(g('--canary-bytes', '256'))\n"
                "    outf = g('--output-file'); buf = bytearray(open(outf, 'rb').read())\n"
                "    for i in range(n * nc): buf[cb + 4*i : cb + 4*(i+1)] = b'\\x00\\x00\\x80\\x3f'\n"
                "    open(outf, 'wb').write(bytes(buf))\n"
                "    print(json.dumps({'ok':True,'mode':'diff','variant':var,'binary_sha256':bsha,'sm_arch':'sm_120a',\n"
                f"      'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':'{GPU0_UUID}',\n"
                "      'dtype':'f32','n':n*nc,'output_elements':n*nc,'inputs_immutable':True, **th}))\n"
                "    sys.exit(0)\n"
                "if mode == 'guarded-tail-parity':\n"
                "    bump('parity')\n"
                "    bad_par = os.environ.get('MOCK_BAD_PARITY_EXIT0', '0') == '1'\n"
                "    n_outs = [37, 38, 39, 17408]; n_colss = [1, 3, 5, 7, 8, 9, 11, 16]\n"
                "    cases = []\n"
                "    for no in n_outs:\n"
                "        for nc in n_colss:\n"
                "            is_dep = (no == 17408 and nc == 8)\n"
                "            exp_p = ('tail_fallback_only' if nc < 8 else ('exact8_reg64' if var == 'cand1_reg64' else 'exact8_smem_act') + ('+tail_fallback' if nc % 8 else ''))\n"
                "            bd = 1 if (bad_par and is_dep and var == 'cand1_reg64') else 0\n"
                "            cases.append({'n_out':no,'ncols':nc,'base_path':'basalt_iq_mmvq_base','cand_path':exp_p,'expected_cand_path':exp_p,\n"
                "                          'out_elems':no*nc,'is_deployment_shape':is_dep,'lead_canary_ok':True,'trail_canary_ok':True,\n"
                "                          'inputs_immutable':True,'poison_remaining':0,'dual_poison_and_canaries_ok':True,'bit_diffs':bd,'max_abs_err':0.0,'ok':(bd==0)})\n"
                "    tot_bd = sum(c['bit_diffs'] for c in cases)\n"
                "    print(json.dumps({'ok':True,'mode':'guarded-tail-parity','variant':var,'binary_sha256':bsha,\n"
                f"      'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':'{GPU0_UUID}',\n"
                "      'n_in':5120,'canary_bytes':256,'cases_total':len(cases),'cases_passed':sum(1 for c in cases if c['ok']),\n"
                "      'cases':cases,'deployment_tensor_hashes':th,'total_bit_diffs':tot_bd,'total_guard_failures':0}))\n"
                "    sys.exit(0)\n"
                "if mode == 'bench':\n"
                "    bump('bench')\n"
                "    eq8 = g('--expected-quantized-xq-sha256')\n"
                "    if eq8 != Q8: sys.stderr.write('ERROR: Q8 mismatch before prewarm\\n'); sys.exit(2)\n"
                "    t0 = time.time(); time.sleep(0.004); t1 = time.time()\n"
                "    med = {'base': 100.0, 'cand1_reg64': 92.0, 'cand2_smem_act': 85.0}[var]\n"
                "    it = int(g('--iters', '10')); w = int(g('--warmup', '2')); fm = int(g('--l2-flush-mib', '256'))\n"
                "    print(json.dumps({'ok':True,'mode':'bench','variant':var,'binary_sha256':bsha,'sm_arch':'sm_120a',\n"
                f"      'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':'{GPU0_UUID}',\n"
                "      'n':17408,'output_elements':17408*8,'dtype':'f32','warmup':w,'warmup_executed':80,'prewarm_iters_executed':80,'iters':it,\n"
                "      'slot':g('--slot'),'run_nonce':g('--run-nonce'),'l2_cache_bytes':128*1024*1024,'l2_flushed_bytes':fm*1024*1024,\n"
                "      'measurement_start_s':t0,'measurement_end_s':t1,'median_us':med,'raw_samples_us':[med]*it, **th}))\n"
                "    sys.exit(0)\n"
                "if mode == 'synthetic-loop':\n"
                "    bump('loop')\n"
                "    t0 = time.time(); time.sleep(0.004); t1 = time.time()\n"
                "    wall = {'base': 22.0, 'cand1_reg64': 20.5, 'cand2_smem_act': 19.0}[var]\n"
                "    nl, es = int(g('--n-layers','4')), int(g('--e2e-steps','64'))\n"
                "    rep_mode = os.environ.get('MOCK_BAD_LOOP_MODE', 'synthetic-loop')\n"
                "    rep_proj = int(os.environ.get('MOCK_BAD_LOOP_PROJS', str(nl * es)))\n"
                "    print(json.dumps({'ok':True,'mode':rep_mode,'variant':var,'binary_sha256':bsha,'sm_arch':'sm_120a',\n"
                f"      'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':'{GPU0_UUID}',\n"
                "      'slot':g('--slot'),'run_nonce':g('--run-nonce'),'diff_receipt_sha256':g('--diff-receipt-sha256'),\n"
                "      'manifest_sha256':g('--manifest-sha256'),'n_layers':nl,'e2e_steps':es,'total_projections':rep_proj,\n"
                "      'measurement_start_s':t0,'measurement_end_s':t1,'total_wall_ms':wall,'per_projection_us':wall*1000.0/max(1,rep_proj), **th}))\n"
                "    sys.exit(0)\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            mock_runner.chmod(0o755)

            mock_adapter = tdp / "mock_adapter.py"
            mock_adapter.write_text(
                "#!/usr/bin/env python3\nimport json, os, subprocess, sys\n"
                f"DEFAULT_R = '{mock_runner}'\n"
                "raw = sys.argv[1:]; rbin = DEFAULT_R; rmode = 'bench'; p = []; i = 0\n"
                "while i < len(raw):\n"
                "    if raw[i] == '--runner-bin': rbin = raw[i+1]; i += 2\n"
                "    elif raw[i] == '--runner-mode': rmode = raw[i+1]; i += 2\n"
                "    else: p.append(raw[i]); i += 1\n"
                "if '--expected-quantized-xq-sha256' not in p and os.environ.get('CUDA_XRAY_EXPECTED_QUANTIZED_XQ_SHA256'):\n"
                "    p.extend(['--expected-quantized-xq-sha256', os.environ['CUDA_XRAY_EXPECTED_QUANTIZED_XQ_SHA256']])\n"
                "if '--expected-uuid' not in p and os.environ.get('CUDA_XRAY_EXPECTED_DEVICE_UUID'):\n"
                "    p.extend(['--expected-uuid', os.environ['CUDA_XRAY_EXPECTED_DEVICE_UUID']])\n"
                "proc = subprocess.run([rbin, '--mode', rmode, *p], capture_output=True, text=True, check=False)\n"
                "if proc.returncode != 0: sys.stderr.write(proc.stderr or proc.stdout); sys.exit(proc.returncode)\n"
                "out = json.loads(proc.stdout.strip().splitlines()[-1])\n"
                "t0, t1 = float(out['measurement_start_s']), float(out['measurement_end_s'])\n"
                "r0, r1 = t0 + (t1 - t0)*0.25, t0 + (t1 - t0)*0.75\n"
                "smp = [{'t_req_s': round(r0, 6), 't_ack_s': round(r1, 6), 'uuid': out['device_uuid'], 'clock_sm_mhz': 2500.0, 'power_w': 180.0, 'temp_c': 52.0}]\n"
                "bad_sum = os.environ.get('MOCK_BAD_TELEM_SUMMARY', '0') == '1'\n"
                "out.update({'telemetry_device_uuid': out['device_uuid'], 'telemetry_sample_intervals_s': [[smp[0]['t_req_s'], smp[0]['t_ack_s']]],\n"
                "            'telemetry_timestamps_s': [smp[0]['t_ack_s']], 'telemetry_samples': smp, 'telemetry_sample_count': 1,\n"
                "            'clock_sm_mhz': 1200.0 if bad_sum else 2500.0, 'power_w': 180.0, 'temp_c': 52.0})\n"
                "print(json.dumps(out))\n",
                encoding="utf-8",
            )
            mock_adapter.chmod(0o755)

            spec_obj = json.loads((V4_DIR / "specs" / "spec_3arm_v4.json").read_text(encoding="utf-8"))
            for v in spec_obj["variants"]:
                v["binary"] = str(mock_runner)
                v["diff_cmd"][0] = str(mock_runner)
                v["bench_cmd"][1] = str(mock_adapter)
                for idx_tok, tok in enumerate(v["bench_cmd"]):
                    if tok == "300":
                        v["bench_cmd"][idx_tok] = "10"
            spec_p = tdp / "mock_spec_v4.json"
            spec_p.write_text(json.dumps(spec_obj, indent=2), encoding="utf-8")

            base_env = dict(os.environ)
            base_env.pop("CUDA_VISIBLE_DEVICES", None)
            base_env.pop("CUDA_DEVICE_ORDER", None)
            base_env.update({
                "MOCK_MODE": "1",
                "PREP_DIR": str(V4_DIR),
                "REPO_DIR": str(ROOT),
                "XRAY_BIN": str(ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"),
                "NVIDIA_SMI_BIN": str(mock_smi),
                "NSYS_BIN": str(mock_nsys),
                "NCU_BIN": str(mock_ncu),
                "WORKLOAD_BIN": str(mock_workload),
                "RUNNER_BIN": str(mock_runner),
                "ADAPTER_SCRIPT": str(mock_adapter),
                "SPEC_PATH": str(spec_p),
                "WORKLOAD_ITERS": "10",
                "WORKLOAD_WARMUP": "3",
                "PICK_ROUNDS": "2",
                "LOOP_ROUNDS": "2",
                "SKIP_GIT_CHECK": "1",
                "SKIP_MANIFEST_CHECK": "1",
            })

            # --- P0-1 Control A: conflicting inherited CUDA_VISIBLE_DEVICES=1 -> REFUSED with 0 nsys launches! ---
            _reset_counts()
            ev_vis = dict(base_env, CUDA_VISIBLE_DEVICES="1", RUN_DIR=str(tdp / "run_vis"))
            p_vis = subprocess.run(["bash", str(script)], env=ev_vis, capture_output=True, text=True, check=False)
            self.assertNotEqual(p_vis.returncode, 0, "Inherited CUDA_VISIBLE_DEVICES=1 MUST fail closed!")
            self.assertEqual(_read_counts()["nsys"], 0)

            # --- P0-1 Control B: busy GPU (85% util, 900 MiB) under PYTHONOPTIMIZE=1 -> REFUSED with 0 nsys launches! ---
            _reset_counts()
            ev_busy = dict(base_env, MOCK_BUSY_GPU="1", PYTHONOPTIMIZE="1", RUN_DIR=str(tdp / "run_busy_opt"))
            p_busy = subprocess.run(["bash", str(script)], env=ev_busy, capture_output=True, text=True, check=False)
            self.assertNotEqual(p_busy.returncode, 0, "Busy GPU under PYTHONOPTIMIZE=1 MUST fail closed!")
            self.assertEqual(_read_counts()["nsys"], 0)

            # --- P1-2 Control A & B: NCU rc 29 unrecognized option & rc 0 'No kernels were profiled' -> FAIL CLOSED! ---
            for ncu_m in ("bad_opt", "no_kernels"):
                _reset_counts()
                ev_ncu = dict(base_env, MOCK_NCU_MODE=ncu_m, RUN_DIR=str(tdp / f"run_ncu_{ncu_m}"))
                p_ncu = subprocess.run(["bash", str(script)], env=ev_ncu, capture_output=True, text=True, check=False)
                self.assertNotEqual(p_ncu.returncode, 0, f"NCU mode {ncu_m} MUST NOT be treated as fallback!")
                self.assertEqual(_read_counts()["diff"], 0)

            # --- P1-2 Control C: NCU 91.5% memory-subsystem SOL veto -> exit 3, 0 diff launches, archived! ---
            _reset_counts()
            run_mem = tdp / "run_ncu_mem_veto"
            ev_mem = dict(base_env, MOCK_NCU_MODE="mem_veto", RUN_DIR=str(run_mem))
            p_mem = subprocess.run(["bash", str(script)], env=ev_mem, capture_output=True, text=True, check=False)
            self.assertEqual(p_mem.returncode, 3, p_mem.stderr)
            self.assertEqual(_read_counts()["diff"], 0)
            self.assertEqual(json.loads((run_mem / "dossier_v4.json").read_text())["gate"]["status"], "BLOCK_SOL_SATURATED")
            self.assertTrue((run_mem / "POST_RUN_MANIFEST.sha256").is_file())

            # --- P0-3 Control A (bad_par_run): mock tail parity returning exit 0 with 1 bit diff -> BLOCKED BEFORE PICK! ---
            _reset_counts()
            run_bp = tdp / "run_bad_par"
            ev_bp = dict(base_env, MOCK_BAD_PARITY_EXIT0="1", RUN_DIR=str(run_bp))
            p_bp = subprocess.run(["bash", str(script)], env=ev_bp, capture_output=True, text=True, check=False)
            self.assertNotEqual(p_bp.returncode, 0, "Exit-0 tail parity with 1 bit diff MUST block before pick!")
            self.assertEqual(_read_counts()["bench"], 0, "pick MUST NOT launch on failed tail parity!")
            self.assertFalse((run_bp / "pick_cache_v4.json").exists())

            # --- P1-3 Control: Wrong pinned manifest root digest -> FAIL CLOSED with 0 nsys launches! ---
            _reset_counts()
            ev_pin = dict(base_env, SKIP_MANIFEST_CHECK="0", EXPECTED_MANIFEST_SHA256="0" * 64, RUN_DIR=str(tdp / "run_bad_pin"))
            p_pin = subprocess.run(["bash", str(script)], env=ev_pin, capture_output=True, text=True, check=False)
            self.assertNotEqual(p_pin.returncode, 0, "Wrong manifest root digest MUST fail closed!")
            self.assertEqual(_read_counts()["nsys"], 0)

            # --- FULL POSITIVE MOCK ORCHESTRATION (v4) ---
            _reset_counts()
            run_pos = tdp / "run_pos_v4"
            ev_pos = dict(base_env, RUN_DIR=str(run_pos))
            p_pos = subprocess.run(["bash", str(script)], env=ev_pos, capture_output=True, text=True, check=False)
            self.assertEqual(p_pos.returncode, 0, f"Positive v4 orchestration failed:\nSTDOUT:\n{p_pos.stdout}\nSTDERR:\n{p_pos.stderr}")
            man_txt = (run_pos / "POST_RUN_MANIFEST.sha256").read_text(encoding="utf-8")
            for req_f in (
                "basalt_dense_window_app_v4.nsys-rep",
                "basalt_dense_window_app_v4.sqlite",
                "preflight.rc",
                "preflight.stderr.log",
                "read_pick.rc",
                "read_pick.stderr.log",
                "gpu0_pre_idle.csv",
                "gpu0_post_idle.csv",
            ):
                self.assertIn(req_f, man_txt, f"POST_RUN_MANIFEST.sha256 missing {req_f}")

            # --- P0-3 Loop Pre-Launch & Slot Refusal Controls (ALL with launch counter == 0 for pre-launch!) ---
            good_rec_p = run_pos / "diff_receipt_v4.json"
            good_pk_p = run_pos / "pick_3arm_v4.json"
            good_rp_p = run_pos / "read_pick_v4.json"
            good_cache_p = run_pos / "pick_cache_v4.json"
            par1_p = run_pos / "guarded_tail_parity_cand1_reg64_v4.json"
            par2_p = run_pos / "guarded_tail_parity_cand2_smem_act_v4.json"

            def _run_loop(
                *,
                par_paths: list[Path],
                pk_path: Path = good_pk_p,
                runner_path: Path = mock_runner,
                adapter_path: Path = mock_adapter,
                extra_env: dict[str, str] | None = None,
                out_name: str,
            ) -> tuple[int, dict, int]:
                _reset_counts()
                out_p = tdp / out_name
                ev = dict(os.environ, **(extra_env or {}))
                ev["PYTHONPATH"] = str(SRC) + (os.pathsep + ev["PYTHONPATH"] if ev.get("PYTHONPATH") else "")
                cmd = [
                    sys.executable, str(loop_script),
                    "--prep-dir", str(V4_DIR), "--skip-manifest",
                    "--spec", str(spec_p),
                    "--diff-receipt", str(good_rec_p),
                    "--pick-result", str(pk_path),
                    "--read-pick", str(good_rp_p),
                    "--pick-cache", str(good_cache_p),
                    "--tensor-binding", str(V4_DIR / "specs" / "tensor_binding_v4.json"),
                    "--adapter-cmd", str(adapter_path),
                    "--runner-bin", str(runner_path),
                    "--expected-uuid", GPU0_UUID,
                    "--input-a", str(V4_DIR / "inputs" / "deployment_input_a.bin"),
                    "--input-b", str(V4_DIR / "inputs" / "deployment_input_b.bin"),
                    "--rounds", "2", "--n-layers", "4", "--e2e-steps", "64", "--device", "0",
                    "--out", str(out_p),
                ]
                for pp in par_paths:
                    cmd.extend(["--parity-report", str(pp)])
                proc = subprocess.run(cmd, env=ev, capture_output=True, text=True, check=False)
                return proc.returncode, json.loads(out_p.read_text(encoding="utf-8")), _read_counts()["loop"]

            # 1. dup-par: two copies of cand1_reg64 -> 0 loop launches!
            rc, obj, cnt = _run_loop(par_paths=[par1_p, par1_p], out_name="dup_par.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"dup-par launched {cnt} slots!")

            # 2. wrong-par: wrong UUID + failed case -> 0 loop launches!
            wp = json.loads(par2_p.read_text(encoding="utf-8"))
            wp["device_uuid"] = GPU1_UUID
            wp["cases"][0]["ok"] = False
            wp_p = tdp / "wrong_par.json"
            wp_p.write_text(json.dumps(wp), encoding="utf-8")
            rc, obj, cnt = _run_loop(par_paths=[par1_p, wp_p], out_name="wrong_par_out.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"wrong-par launched {cnt} slots!")

            # 3. bad-pick-data: pick with altered Q8_1 hash in a timed slot -> 0 loop launches!
            bp = json.loads(good_pk_p.read_text(encoding="utf-8"))
            bp["raw_samples"][0]["quantized_xq_sha256"] = "e" * 64
            bp_p = tdp / "bad_pick_data.json"
            bp_p.write_text(json.dumps(bp), encoding="utf-8")
            rc, obj, cnt = _run_loop(par_paths=[par1_p, par2_p], pk_path=bp_p, out_name="bad_pick_out.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"bad-pick-data launched {cnt} slots!")

            # 4. rejected-pick: rejected pick retaining only 2 matching links -> 0 loop launches!
            rp_bad = {
                "ok": False,
                "status": "REJECTED_DRIFT",
                "diff_receipt_sha256": bp["diff_receipt_sha256"],
                "manifest_sha256": bp["manifest_sha256"],
            }
            rp_bad_p = tdp / "rejected_pick.json"
            rp_bad_p.write_text(json.dumps(rp_bad), encoding="utf-8")
            rc, obj, cnt = _run_loop(par_paths=[par1_p, par2_p], pk_path=rp_bad_p, out_name="rejected_pick_out.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"rejected-pick launched {cnt} slots!")

            # 5. wrong-runner: different runner binary -> 0 loop launches!
            other_r = tdp / "other_runner.py"
            other_r.write_text(mock_runner.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
            other_r.chmod(0o755)
            rc, obj, cnt = _run_loop(par_paths=[par1_p, par2_p], runner_path=other_r, out_name="wrong_runner_out.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"wrong-runner launched {cnt} slots!")

            # 6. wrong-adapter: different adapter script -> 0 loop launches!
            other_a = tdp / "other_adapter.py"
            other_a.write_text(mock_adapter.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
            other_a.chmod(0o755)
            rc, obj, cnt = _run_loop(par_paths=[par1_p, par2_p], adapter_path=other_a, out_name="wrong_adapter_out.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"wrong-adapter launched {cnt} slots!")

            # 7. wrong-slot: contradictory mode, projection count, or telemetry summary -> refused on slot 1!
            for extra_ev, oname in (
                ({"MOCK_BAD_LOOP_MODE": "bench"}, "wrong_slot_mode.json"),
                ({"MOCK_BAD_LOOP_PROJS": "999"}, "wrong_slot_projs.json"),
                ({"MOCK_BAD_TELEM_SUMMARY": "1"}, "wrong_slot_telem.json"),
            ):
                rc, obj, cnt = _run_loop(par_paths=[par1_p, par2_p], extra_env=extra_ev, out_name=oname)
                self.assertNotEqual(rc, 0, f"wrong-slot {extra_ev} MUST refuse!")
                self.assertFalse(obj["ok"])
                self.assertEqual(cnt, 1, f"wrong-slot {extra_ev} should stop immediately after first bad slot!")


if __name__ == "__main__":
    unittest.main()
