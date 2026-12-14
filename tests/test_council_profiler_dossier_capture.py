"""Comprehensive offline tests for Wave 1 Worker 1 council fixes & v0.2 parity:
  - profiler.py: C03, C05, C07, C08, Missed #3
  - dossier.py: C06, C09, C10-dossier, C16, Missed #1, C31-fcntl
  - trace_analyzer.py: C25 (`analyze_trace`)
  - capture.py: C25 (`capture_from_nsys_sqlite`)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
import time
import unittest
from unittest import mock

from cuda_xray.capture import (
    capture_from_nsys_sqlite,
    parse_nsys_capture_sqlite,
    replay_capture,
    validate_capture_manifest,
)
from cuda_xray.dossier import (
    _locked_world_model,
    build_dossier,
    evaluate_pre_gate,
    extract_kernel_source,
    extract_unqualified_kernel_base,
)
from cuda_xray.profiler import (
    APP_WALL_RECEIPT_SCHEMA,
    EXPECTED_NCU_METRICS,
    emit_app_wall_receipt,
    parse_ncu_csv,
    parse_nsys_sqlite,
    run_profile,
    verify_app_wall_receipt,
)
from cuda_xray.trace_analyzer import SCHEMA as TRACE_SCHEMA, analyze_trace


def _create_nsys_sqlite(
    db_path: Path,
    *,
    pid: int = 4242,
    gpu_uuid: str = "GPU-11111111-2222-3333-4444-555555555555",
    session_epoch_s: float | None = None,
    kernels: list[dict] | None = None,
) -> Path:
    """Create a realistic minimal Nsight Systems SQLite database for offline tests."""
    if session_epoch_s is None:
        session_epoch_s = time.time() - 0.05
    if kernels is None:
        kernels = [
            {
                "mangled": "_ZN2ns9my_reduceIfEEvPKT_PS1_i",
                "demangled": "void ns::my_reduce<float>(const float*, float*, int)",
                "short": "my_reduce",
                "start_ns": 1_000_000,
                "end_ns": 6_000_000,
                "grid": (64, 1, 1),
                "block": (256, 1, 1),
                "static_smem": 1024,
                "dynamic_smem": 4096,
                "graph_id": 1,
            },
            {
                "mangled": "_Z9my_helperi",
                "demangled": "void my_helper(int)",
                "short": "my_helper",
                "start_ns": 7_000_000,
                "end_ns": 8_000_000,
                "grid": (16, 1, 1),
                "block": (128, 1, 1),
                "static_smem": 0,
                "dynamic_smem": 0,
                "graph_id": 0,
            },
        ]

    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        cur.execute("CREATE TABLE TARGET_INFO_GPU (id INTEGER, uuid TEXT)")
        cur.execute("CREATE TABLE TARGET_INFO_CUDA_DEVICE (gpuId INTEGER, cudaId INTEGER, pid INTEGER)")
        cur.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)")
        cur.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER,
                streamId INTEGER, mangledName INTEGER, demangledName INTEGER, shortName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
                graphId INTEGER, graphNodeId INTEGER, registersPerThread INTEGER, globalPid INTEGER
            )
            """
        )
        cur.execute("INSERT INTO TARGET_INFO_GPU (id, uuid) VALUES (?, ?)", (0, gpu_uuid))
        cur.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE (gpuId, cudaId, pid) VALUES (?, ?, ?)", (0, 0, pid))
        cur.execute(
            "INSERT INTO TARGET_INFO_SESSION_START_TIME (utcEpochNs) VALUES (?)",
            (int(round(session_epoch_s * 1e9)),),
        )

        str_ids: dict[str, int] = {}

        def _sid(val: str) -> int:
            if val not in str_ids:
                nid = len(str_ids) + 1
                str_ids[val] = nid
                cur.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (nid, val))
            return str_ids[val]

        gpid = pid << 24
        for k in kernels:
            gx, gy, gz = k["grid"]
            bx, by, bz = k["block"]
            cur.execute(
                """
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    k["start_ns"],
                    k["end_ns"],
                    0,
                    1,
                    7,
                    _sid(k["mangled"]),
                    _sid(k["demangled"]),
                    _sid(k["short"]),
                    gx, gy, gz,
                    bx, by, bz,
                    k.get("static_smem", 0),
                    k.get("dynamic_smem", 0),
                    k.get("graph_id", 0),
                    0,
                    32,
                    gpid,
                ),
            )
        con.commit()
    finally:
        con.close()
    return db_path


class TestProfilerCouncilFixes(unittest.TestCase):
    def test_c07_expected_metrics_includes_sol_memory_and_csv_groups_by_device_pid_cc(self) -> None:
        self.assertIn("sol_memory_pct", EXPECTED_NCU_METRICS)

        # Colliding ID=0 on Device 0 (20% SOL) vs Device 1 (96% SOL) MUST NOT merge!
        csv_text = (
            '"ID","Process ID","Device","CC","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","1001","0","8.9","my_kern","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","20.0"\n'
            '"0","1001","0","8.9","my_kern","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","22.0"\n'
            '"0","2002","1","12.0","my_kern","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","96.0"\n'
            '"0","2002","1","12.0","my_kern","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","94.0"\n'
        )
        parsed = parse_ncu_csv(csv_text)
        self.assertTrue(parsed["ok"])
        self.assertEqual(len(parsed["kernels"]), 2)
        by_dev = {k["device"]: k for k in parsed["kernels"]}
        self.assertEqual(by_dev["0"]["sol_compute_pct"], 20.0)
        self.assertEqual(by_dev["0"]["process_id"], "1001")
        self.assertEqual(by_dev["0"]["cc"], "8.9")
        self.assertEqual(by_dev["1"]["sol_compute_pct"], 96.0)
        self.assertEqual(by_dev["1"]["process_id"], "2002")
        self.assertEqual(by_dev["1"]["cc"], "12.0")
        # Both rows omitted sol_memory_pct -> reported honestly in missing_metrics!
        self.assertIn("sol_memory_pct", parsed["missing_metrics"])

        # Adding sol_memory_pct clears it from missing_metrics
        csv_with_mem = csv_text + (
            '"0","1001","0","8.9","my_kern","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","25.0"\n'
            '"0","2002","1","12.0","my_kern","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","95.0"\n'
        )
        parsed2 = parse_ncu_csv(csv_with_mem)
        self.assertNotIn("sol_memory_pct", parsed2["missing_metrics"])
        by_dev2 = {k["device"]: k for k in parsed2["kernels"]}
        self.assertEqual(by_dev2["0"]["sol_memory_pct"], 25.0)
        self.assertEqual(by_dev2["1"]["sol_memory_pct"], 95.0)

    def test_c05_classify_ncu_probe_output_wired_separate_streams(self) -> None:
        valid_csv = (
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","_Z3fooPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","35.0"\n'
        )
        with tempfile.TemporaryDirectory() as td:
            fake_ncu = Path(td) / "ncu"
            fake_ncu.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_ncu.chmod(fake_ncu.stat().st_mode | stat.S_IXUSR)

            # 1. Stderr-only metrics (even with rc=0!) MUST NEVER be accepted as measured counters!
            res_stderr = run_profile(
                cmd=["/bin/true"],
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent/nsys",
                fallback_cmd=["/bin/fb"],
                runner=lambda c: (0, "", valid_csv) if c[0] == str(fake_ncu) else (0, '{"ok": true, "duration_us": 10.0}', ""),
            )
            self.assertFalse(res_stderr["ok"])
            self.assertFalse(res_stderr["kernel_metrics"]["ok"])
            self.assertEqual(res_stderr["kernel_metrics"]["probe_classification"], "FAIL_CONTRADICTORY_OUTPUT")
            self.assertEqual(res_stderr["kernel_metrics"]["kernels"], [])
            self.assertIsNone(res_stderr["kernel_metrics"]["sol_compute_pct"])
            self.assertFalse(res_stderr["fallback"]["triggered"])

            # 2. Competing error + ERR_NVGPUCTRPERM MUST NOT be misclassified as clean PERM_DENIED!
            res_comp = run_profile(
                cmd=["/bin/true"],
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent/nsys",
                fallback_cmd=["/bin/fb"],
                runner=lambda c: (
                    (29, "", "==ERROR== unknown option --bogus\n==ERROR== ERR_NVGPUCTRPERM\n")
                    if c[0] == str(fake_ncu)
                    else (0, '{"ok": true, "duration_us": 10.0}', "")
                ),
            )
            self.assertFalse(res_comp["ok"])
            self.assertEqual(res_comp["kernel_metrics"]["probe_classification"], "FAIL_CONTRADICTORY_OUTPUT")
            self.assertIsNone(res_comp["kernel_metrics"]["permission_error"])
            self.assertFalse(res_comp["fallback"]["triggered"])

            # 3. Clean ==ERROR== ERR_NVGPUCTRPERM triggers fallback and records fallback_argv provenance!
            fb_cmd = ["/usr/bin/env", "python3", "my_runner.py", "--iters", "5"]
            res_perm = run_profile(
                cmd=["/bin/true"],
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent/nsys",
                fallback_cmd=fb_cmd,
                runner=lambda c: (
                    (1, "", "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters\n")
                    if c[0] == str(fake_ncu)
                    else (0, '{"ok": true, "duration_us": 42.5}', "")
                ),
            )
            self.assertTrue(res_perm["ok"])
            self.assertEqual(res_perm["kernel_metrics"]["probe_classification"], "PERM_DENIED")
            self.assertTrue(res_perm["fallback"]["triggered"])
            self.assertTrue(res_perm["fallback"]["ok"])
            self.assertEqual(res_perm["fallback"]["fallback_argv"], fb_cmd)
            self.assertEqual(res_perm["fallback"]["argv"], fb_cmd)

    def test_c08_live_ncu_passes_mangled_flags_and_launch_bounds(self) -> None:
        valid_csv = (
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","_Z3fooPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","35.0"\n'
        )
        seen_cmds: list[list[str]] = []

        def _capture_runner(cmd: list[str]) -> tuple[int, str, str]:
            seen_cmds.append(list(cmd))
            return 0, valid_csv, ""

        with tempfile.TemporaryDirectory() as td:
            fake_ncu = Path(td) / "ncu"
            fake_ncu.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_ncu.chmod(fake_ncu.stat().st_mode | stat.S_IXUSR)

            # Default: launch_skip=0, launch_count=10, mangled flags present
            res_def = run_profile(
                cmd=["./engine", "--run"],
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent/nsys",
                runner=_capture_runner,
            )
            self.assertTrue(res_def["ok"])
            c0 = seen_cmds[-1]
            self.assertIn("--kernel-name-base", c0)
            self.assertEqual(c0[c0.index("--kernel-name-base") + 1], "mangled")
            self.assertIn("--print-kernel-base", c0)
            self.assertEqual(c0[c0.index("--print-kernel-base") + 1], "mangled")
            self.assertIn("--rename-kernels", c0)
            self.assertEqual(c0[c0.index("--rename-kernels") + 1], "0")
            self.assertEqual(c0[c0.index("--launch-skip") + 1], "0")
            self.assertEqual(c0[c0.index("--launch-count") + 1], "10")

            # Custom launch_skip=3, launch_count=25
            run_profile(
                cmd=["./engine"],
                launch_skip=3,
                launch_count=25,
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent/nsys",
                runner=_capture_runner,
            )
            c1 = seen_cmds[-1]
            self.assertEqual(c1[c1.index("--launch-skip") + 1], "3")
            self.assertEqual(c1[c1.index("--launch-count") + 1], "25")

            # Unbounded launch_count=0 omits --launch-count
            run_profile(
                cmd=["./engine"],
                launch_skip=2,
                launch_count=0,
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent/nsys",
                runner=_capture_runner,
            )
            c2 = seen_cmds[-1]
            self.assertEqual(c2[c2.index("--launch-skip") + 1], "2")
            self.assertNotIn("--launch-count", c2)

            with self.assertRaises(ValueError):
                run_profile(cmd=["./engine"], launch_skip=-1, ncu_path=str(fake_ncu), nsys_path="/nonexistent/nsys")
            with self.assertRaises(ValueError):
                run_profile(cmd=["./engine"], launch_count=-5, ncu_path=str(fake_ncu), nsys_path="/nonexistent/nsys")

    def test_c03_emit_app_wall_receipt_live_nsys_keep_sqlite_and_non_priv_dossier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            child_bin = tmp / "fake_engine_bin"
            child_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            child_bin.chmod(child_bin.stat().st_mode | stat.S_IXUSR)

            # Direct emit_app_wall_receipt round-trip
            t0 = time.time() - 0.025
            t1 = t0 + 0.025
            rec_path = tmp / "direct_receipt.json"
            rec = emit_app_wall_receipt(
                rec_path,
                child_argv=[str(child_bin), "--steps", "1"],
                child_pid=4242,
                child_device_uuid="GPU-11111111-2222-3333-4444-555555555555",
                external_wall_ms=25.0,
                external_launch_epoch_s=t0,
                external_exit_epoch_s=t1,
            )
            self.assertEqual(rec["schema"], APP_WALL_RECEIPT_SCHEMA)
            self.assertTrue(rec_path.is_file())
            verified = verify_app_wall_receipt(rec_path)
            self.assertEqual(verified["receipt_sha256"], rec["receipt_sha256"])
            expected_bsha = hashlib.sha256(child_bin.read_bytes()).hexdigest()
            self.assertEqual(verified["child_binary_sha256"], expected_bsha)

            # Full non-privileged live nsys + ERR_NVGPUCTRPERM ncu -> keep_sqlite + emit_wall_receipt -> strict dossier PASS!
            fake_ncu = tmp / "ncu"
            fake_nsys = tmp / "nsys"
            fake_ncu.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            fake_nsys.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_ncu.chmod(fake_ncu.stat().st_mode | stat.S_IXUSR)
            fake_nsys.chmod(fake_nsys.stat().st_mode | stat.S_IXUSR)

            kept_sqlite = tmp / "kept" / "trace.sqlite"
            emitted_rec = tmp / "kept" / "wall_receipt.json"

            def _live_runner(cmd: list[str]) -> tuple[int, str, str]:
                if cmd[0] == str(fake_nsys) and cmd[1] == "profile":
                    rep_base = Path(cmd[cmd.index("-o") + 1])
                    # Sleep 25ms so monotonic external_wall_ms covers the 8ms SQLite activity cleanly
                    session_t0 = time.time()
                    time.sleep(0.025)
                    rep_base.with_suffix(".nsys-rep").write_bytes(b"NSYSREP")
                    _create_nsys_sqlite(
                        rep_base.with_suffix(".sqlite"),
                        pid=4242,
                        session_epoch_s=session_t0,
                    )
                    return 0, "", ""
                if cmd[0] == str(fake_nsys) and cmd[1] == "stats":
                    return 0, "", ""
                if cmd[0] == str(fake_ncu):
                    return 1, "", "==ERROR== ERR_NVGPUCTRPERM - permission denied\n"
                return 1, "", "unexpected"

            prof = run_profile(
                cmd=[str(child_bin), "--bench"],
                keep_sqlite_path=kept_sqlite,
                emit_wall_receipt_path=emitted_rec,
                ncu_path=str(fake_ncu),
                nsys_path=str(fake_nsys),
                runner=_live_runner,
            )
            self.assertTrue(prof["ok"], prof)
            self.assertTrue(kept_sqlite.is_file())
            self.assertTrue(emitted_rec.is_file())
            self.assertEqual(prof["sqlite_path"], str(kept_sqlite))
            self.assertEqual(prof["app_wall_receipt_path"], str(emitted_rec))
            self.assertGreater(prof["external_wall_ms"], 10.0)
            self.assertTrue(prof["timeline"]["whole_application_e2e_established"])
            self.assertTrue(prof["timeline"]["app_wall_receipt_verified"])
            self.assertTrue(prof["timeline"]["provenance_bound"])

            # Non-privileged profile now completes strict --require-same-run-e2e dossier!
            wm = tmp / "wm.json"
            dos = build_dossier(
                kernel_name="_ZN2ns9my_reduceIfEEvPKT_PS1_i",
                chip="rtx_5090",
                profile=prof,
                world_model_path=wm,
                require_same_run_e2e=True,
            )
            self.assertTrue(dos["ok"], dos["gate"])
            self.assertTrue(dos["authorized"])
            self.assertEqual(dos["gate"]["status"], "PASS")

    def test_missed3_nsys_csv_rejects_app_wall_ms_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "trace.csv"
            csv_p.write_text("Start (ns),Duration (ns),Name\n0,100000,foo\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "--nsys-sqlite"):
                run_profile(nsys_csv_path=csv_p, app_wall_ms=10.0)
            with self.assertRaisesRegex(ValueError, "--nsys-sqlite"):
                run_profile(nsys_csv_path=csv_p, app_wall_receipt_path=Path(td) / "rec.json")


class TestDossierCouncilFixes(unittest.TestCase):
    def test_c06_repeated_ncu_launches_aggregation_selector_and_distinct_ambiguity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wm = tmp / "wm.json"

            # Repeated launches of the SAME kernel on same (Device, PID, CC, Kernel Name): 40%, 65%, 55%
            csv_multi = (
                '"ID","Process ID","Device","CC","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","500","0","12.0","_Z4gemmPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"\n'
                '"0","500","0","12.0","_Z4gemmPf","gpu__time_duration.sum","us","100.0"\n'
                '"1","500","0","12.0","_Z4gemmPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","65.0"\n'
                '"1","500","0","12.0","_Z4gemmPf","gpu__time_duration.sum","us","120.0"\n'
                '"2","500","0","12.0","_Z4gemmPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","55.0"\n'
                '"2","500","0","12.0","_Z4gemmPf","gpu__time_duration.sum","us","110.0"\n'
            )
            prof_multi = {"ok": True, "kernel_metrics": parse_ncu_csv(csv_multi)}
            dos = build_dossier(kernel_name="_Z4gemmPf", profile=prof_multi, world_model_path=wm)
            self.assertTrue(dos["ok"], dos["gate"])
            self.assertTrue(dos["authorized"])
            self.assertEqual(dos["ncu_launch_count"], 3)
            self.assertEqual(dos["ncu_launch_ids"], ["0", "1", "2"])
            # Conservative max SOL = 65% -> headroom = 35%
            self.assertAlmostEqual(dos["gate"]["max_sol_pct"], 65.0, places=2)
            self.assertAlmostEqual(dos["gate"]["sol_headroom_pct"], 35.0, places=2)

            # One saturated launch (ID=1 at 94%) -> conservative max SOL vetoes whole kernel!
            csv_sat = (
                '"ID","Process ID","Device","CC","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","500","0","12.0","_Z4gemmPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"\n'
                '"1","500","0","12.0","_Z4gemmPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","94.0"\n'
            )
            prof_sat = {"ok": True, "kernel_metrics": parse_ncu_csv(csv_sat)}
            dos_sat = build_dossier(kernel_name="_Z4gemmPf", profile=prof_sat, world_model_path=wm)
            self.assertFalse(dos_sat["ok"])
            self.assertEqual(dos_sat["gate"]["status"], "BLOCK_SOL_SATURATED")
            self.assertAlmostEqual(dos_sat["gate"]["max_sol_pct"], 94.0, places=2)
            self.assertEqual(dos_sat["ncu_launch_count"], 2)

            # Explicit ncu_launch_id="0" selects only launch 0 (40% SOL -> PASS); "1" selects 94% -> BLOCK!
            dos_l0 = build_dossier(kernel_name="_Z4gemmPf", profile=prof_sat, world_model_path=wm, ncu_launch_id="0")
            self.assertTrue(dos_l0["ok"])
            self.assertEqual(dos_l0["ncu_launch_count"], 1)
            self.assertEqual(dos_l0["ncu_launch_ids"], ["0"])
            self.assertAlmostEqual(dos_l0["gate"]["max_sol_pct"], 40.0, places=2)

            dos_l1 = build_dossier(kernel_name="_Z4gemmPf", profile=prof_sat, world_model_path=wm, ncu_launch_id="1")
            self.assertFalse(dos_l1["ok"])
            self.assertEqual(dos_l1["gate"]["status"], "BLOCK_SOL_SATURATED")

            # Distinct devices / CCs MUST still fail closed with BLOCK_AMBIGUOUS_KERNEL!
            csv_diff_dev = (
                '"ID","Process ID","Device","CC","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","500","0","8.9","_Z4gemmPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"\n'
                '"1","500","1","12.0","_Z4gemmPf","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","94.0"\n'
            )
            prof_diff = {"ok": True, "kernel_metrics": parse_ncu_csv(csv_diff_dev)}
            dos_amb = build_dossier(kernel_name="_Z4gemmPf", profile=prof_diff, world_model_path=wm)
            self.assertFalse(dos_amb["ok"])
            self.assertEqual(dos_amb["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

    def test_c09_manual_sol_never_overwrites_measured_and_diagnostic_override_non_authorizing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            csv_96 = (
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","sat_k","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","96.0"\n'
                '"0","sat_k","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","91.0"\n'
            )
            prof_96 = {"ok": True, "kernel_metrics": parse_ncu_csv(csv_96)}

            # Manual sol_compute_pct=20 / sol_memory_pct=15 MUST NOT erase measured 96% saturation veto!
            for diag_flag in (False, True):
                d_try = build_dossier(
                    kernel_name="sat_k",
                    profile=prof_96,
                    sol_compute_pct=20.0,
                    sol_memory_pct=15.0,
                    diagnostic_manual_override=diag_flag,
                    world_model_path=wm,
                )
                self.assertFalse(d_try["ok"])
                self.assertFalse(d_try["authorized"])
                self.assertEqual(d_try["gate"]["status"], "BLOCK_SOL_SATURATED")
                self.assertAlmostEqual(d_try["gate"]["max_sol_pct"], 96.0, places=2)

            # Manual SOL / E2E without measured profile and diagnostic_manual_override=False -> BLOCK_MISSING_EVIDENCE
            d_unmeas = build_dossier(
                kernel_name="unmeas_k",
                sol_bw_pct=30.0,
                e2e_share_pct=25.0,
                world_model_path=wm,
            )
            self.assertFalse(d_unmeas["ok"])
            self.assertFalse(d_unmeas["authorized"])
            self.assertEqual(d_unmeas["gate"]["status"], "BLOCK_MISSING_EVIDENCE")
            self.assertIn("--diagnostic-manual-override", d_unmeas["gate"]["reason"])

            # With diagnostic_manual_override=True -> DIAGNOSTIC_ONLY, authorized=False, ok=False
            d_diag = build_dossier(
                kernel_name="unmeas_k",
                sol_bw_pct=30.0,
                e2e_share_pct=25.0,
                diagnostic_manual_override=True,
                world_model_path=wm,
            )
            self.assertFalse(d_diag["authorized"])
            self.assertFalse(d_diag["ok"])
            self.assertTrue(d_diag["diagnostic_only"])
            self.assertTrue(d_diag["manual_override_used"])
            self.assertEqual(d_diag["gate"]["status"], "DIAGNOSTIC_ONLY")
            self.assertTrue(d_diag["gate"]["diagnostic_passed"])

    def test_c10_arch_derived_from_chip_and_conflict_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            prof = {"ok": True, "kernel_metrics": parse_ncu_csv(
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","k1","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"\n'
            )}
            d_4090 = build_dossier(kernel_name="k1", chip="rtx_4090", profile=prof, world_model_path=wm)
            self.assertTrue(d_4090["ok"])
            self.assertEqual(d_4090["arch"], "sm_89")
            self.assertIn("`sm_89`", d_4090["markdown"])
            self.assertNotIn("sm_120a", d_4090["markdown"])

            d_3090 = build_dossier(kernel_name="k1", chip="rtx_3090", profile=prof, world_model_path=wm)
            self.assertEqual(d_3090["arch"], "sm_86")

            d_default = build_dossier(kernel_name="k1", profile=prof, world_model_path=wm)
            self.assertEqual(d_default["arch"], "sm_120a")

            d_5090_a = build_dossier(kernel_name="k1", chip="rtx_5090", arch="sm_120a", profile=prof, world_model_path=wm)
            self.assertEqual(d_5090_a["arch"], "sm_120a")

            with self.assertRaisesRegex(ValueError, "Conflicting chip and arch"):
                build_dossier(kernel_name="k1", chip="rtx_4090", arch="sm_120a", profile=prof, world_model_path=wm)

    def test_c16_blocked_error_text_cites_real_cli_flags(self) -> None:
        g = evaluate_pre_gate(gpu_span_share_pct=12.0)
        self.assertFalse(g["passed"])
        self.assertEqual(g["status"], "BLOCK_MISSING_EVIDENCE")
        combined = g["reason"] + " " + " ".join(g["warnings"])
        self.assertIn("--app-wall-ms", combined)
        self.assertIn("--app-wall-receipt", combined)
        self.assertIn("--e2e-share-pct", combined)
        self.assertIn("--diagnostic-manual-override", combined)
        # Never cite the nonexistent bare `--e2e-share` flag
        self.assertNotRegex(combined, r"--e2e-share(?![-\w])")

    def test_missed1_extract_kernel_source_mangled_templated_namespaced_and_global_preference(self) -> None:
        self.assertEqual(extract_unqualified_kernel_base("ns::my_reduce<float>(float const*, float*, int)"), "my_reduce")
        self.assertEqual(extract_unqualified_kernel_base("_ZN2ns9my_reduceIfEEvPKT_PS1_i"), "my_reduce")
        self.assertEqual(extract_unqualified_kernel_base("my_reduce<float>"), "my_reduce")
        self.assertEqual(extract_unqualified_kernel_base("void (anonymous namespace)::inner::k_foo<int, 32>(int*)"), "k_foo")

        # Pure-Python Itanium fallback even when c++filt is unavailable
        with mock.patch("cuda_xray.dossier.shutil.which", return_value=None):
            from cuda_xray.dossier import _demangle_full
            _demangle_full.cache_clear()
            self.assertEqual(extract_unqualified_kernel_base("_ZN2ns9my_reduceIfEEvPKT_PS1_i"), "my_reduce")
            self.assertEqual(extract_unqualified_kernel_base("_Z9my_helperi"), "my_helper")
            _demangle_full.cache_clear()

        with tempfile.TemporaryDirectory() as td:
            cu = Path(td) / "kernels.cu"
            cu.write_text(
                "namespace ns {\n"
                "template <typename T>\n"
                "__global__ void my_reduce(const T* a, T* b, int n) {\n"
                "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                "    if (i < n) b[i] = a[i];\n"
                "}\n"
                "}\n"
                "void host_caller(int n) {\n"
                "    my_helper(n); if (n > 0) { /* decoy brace */ }\n"
                "}\n"
                "__global__ void my_helper(int n) {\n"
                "    int tid = threadIdx.x;\n"
                "    if (tid < n) { /* real kernel */ }\n"
                "}\n",
                encoding="utf-8",
            )
            for sym in (
                "ns::my_reduce<float>(float const*, float*, int)",
                "_ZN2ns9my_reduceIfEEvPKT_PS1_i",
                "my_reduce<float>",
            ):
                ext = extract_kernel_source(cu, sym)
                self.assertTrue(ext["found"], sym)
                self.assertTrue(ext["is_global_kernel"])
                self.assertIn("__global__ void my_reduce", ext["code"])

            ext_h = extract_kernel_source(cu, "my_helper")
            self.assertTrue(ext_h["found"])
            self.assertTrue(ext_h["is_global_kernel"])
            self.assertIn("__global__ void my_helper", ext_h["code"])
            self.assertNotIn("decoy brace", ext_h["code"])

    def test_c31_windows_fcntl_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "win_wm.json"
            with mock.patch("cuda_xray.dossier.fcntl", None):
                with _locked_world_model(wm):
                    wm.write_text('{"ok": true}', encoding="utf-8")
            self.assertTrue(wm.is_file())


class TestTraceAnalyzerAndSqliteCapture(unittest.TestCase):
    def test_c25_analyze_trace_sqlite_profile_csv_and_source_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src_root = tmp / "src"
            src_root.mkdir()
            cu_file = src_root / "reduce.cu"
            cu_file.write_text(
                "namespace ns {\n"
                "template <typename T>\n"
                "__global__ void my_reduce(const T* a, T* b, int n) {\n"
                "    if (threadIdx.x < n) b[threadIdx.x] = a[threadIdx.x];\n"
                "}\n"
                "}\n",
                encoding="utf-8",
            )
            ptx_file = src_root / "helper.ptx"
            ptx_file.write_text(
                ".version 8.5\n.target sm_120\n.visible .entry _Z9my_helperi(.param .u32 n) { ret; }\n",
                encoding="utf-8",
            )
            cubin_file = src_root / "bundle.cubin"
            cubin_file.write_bytes(b"\x7fELF\x00\x00_ZN2ns9my_reduceIfEEvPKT_PS1_i\x00")

            db = _create_nsys_sqlite(tmp / "trace.sqlite")
            out_json = tmp / "trace_analysis.json"

            res_sql = analyze_trace(
                nsys_sqlite_path=db,
                source_root=src_root,
                chip="rtx_4090",
                top_n=5,
                out_path=out_json,
            )
            self.assertTrue(res_sql["ok"], res_sql)
            self.assertEqual(res_sql["schema"], TRACE_SCHEMA)
            self.assertEqual(res_sql["arch"], "sm_89")
            self.assertTrue(out_json.is_file())
            self.assertEqual(res_sql["hotspot_count"], 2)
            self.assertEqual(res_sql["matched_hotspot_count"], 2)

            h0 = res_sql["hotspots"][0]
            self.assertEqual(h0["rank"], 1)
            self.assertEqual(h0["base_name"], "my_reduce")
            self.assertEqual(h0["source_matches"]["preferred_source_cu"], str(cu_file))
            self.assertEqual(len(h0["source_matches"]["cubin_files"]), 1)
            self.assertIn("cuda-xray analyze", h0["analyze_cmd"])
            self.assertIn(str(cu_file), h0["analyze_cmd"])
            self.assertIn("cuda-xray dossier", h0["dossier_cmd"])
            self.assertIn("--source", h0["dossier_argv"])

            h1 = res_sql["hotspots"][1]
            self.assertEqual(h1["base_name"], "my_helper")
            self.assertEqual(len(h1["source_matches"]["ptx_files"]), 1)
            self.assertIn(str(ptx_file), h1["analyze_cmd"])

            # Profile JSON ingestion
            prof_obj = run_profile(nsys_sqlite_path=db, chip="rtx_5090")
            prof_p = tmp / "profile.json"
            prof_p.write_text(json.dumps(prof_obj), encoding="utf-8")
            res_prof = analyze_trace(profile_json_path=prof_p, source_root=src_root, top_n=1)
            self.assertTrue(res_prof["ok"])
            self.assertEqual(res_prof["arch"], "sm_120")
            self.assertEqual(res_prof["hotspot_count"], 1)
            self.assertIn("--profile-json", res_prof["hotspots"][0]["dossier_argv"])

            # CSV ingestion + fail-closed validation
            csv_p = tmp / "trace.csv"
            csv_p.write_text("Start (ns),Duration (ns),Name\n0,500000,my_reduce\n600000,100000,my_helper\n", encoding="utf-8")
            res_csv = analyze_trace(nsys_csv_path=csv_p, source_root=src_root, top_n=2)
            self.assertTrue(res_csv["ok"])
            self.assertEqual(res_csv["hotspots"][0]["base_name"], "my_reduce")

            with self.assertRaises(ValueError):
                analyze_trace(nsys_csv_path=csv_p, app_wall_ms=10.0)
            with self.assertRaises(ValueError):
                analyze_trace()
            with self.assertRaises(ValueError):
                analyze_trace(nsys_sqlite_path=db, chip="rtx_4090", arch="sm_120a")

    def test_c25_capture_from_nsys_sqlite_and_replay_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _create_nsys_sqlite(
                tmp / "cap.sqlite",
                kernels=[
                    {
                        "mangled": "_ZN2ns9my_reduceIfEEvPKT_PS1_i",
                        "demangled": "void ns::my_reduce<float>(const float*, float*, int)",
                        "short": "my_reduce",
                        "start_ns": 1_000,
                        "end_ns": 51_000,
                        "grid": (64, 2, 1),
                        "block": (256, 1, 1),
                        "static_smem": 512,
                        "dynamic_smem": 4096,
                        "graph_id": 1,
                    },
                    {
                        "mangled": "_ZN2ns9my_reduceIfEEvPKT_PS1_i",
                        "demangled": "void ns::my_reduce<float>(const float*, float*, int)",
                        "short": "my_reduce",
                        "start_ns": 60_000,
                        "end_ns": 120_000,
                        "grid": (64, 2, 1),
                        "block": (256, 1, 1),
                        "static_smem": 512,
                        "dynamic_smem": 4096,
                        "graph_id": 1,
                    },
                    {
                        "mangled": "_Z9my_helperi",
                        "demangled": "void my_helper(int)",
                        "short": "my_helper",
                        "start_ns": 200_000,
                        "end_ns": 210_000,
                        "grid": (8, 1, 1),
                        "block": (128, 1, 1),
                        "static_smem": 0,
                        "dynamic_smem": 0,
                        "graph_id": 0,
                    },
                ],
            )
            out_cap = tmp / "capture.json"
            cap = capture_from_nsys_sqlite(db, engine="cuda13-static-engine", out_path=out_cap)
            self.assertTrue(cap["ok"], cap)
            self.assertTrue(out_cap.is_file())
            self.assertEqual(cap["capture_scope"], "shape_only")
            self.assertFalse(cap["buffer_digests_captured"])
            self.assertEqual(cap["total_launches"], 3)
            self.assertEqual(cap["unique_shapes"], 2)
            self.assertEqual(validate_capture_manifest(cap), [])

            e0 = cap["entries"][0]
            self.assertEqual(e0["kernel"], "_ZN2ns9my_reduceIfEEvPKT_PS1_i")
            self.assertEqual(e0["call_count"], 2)
            self.assertEqual(e0["graph_call_count"], 2)
            self.assertEqual(e0["grid"], [64, 2, 1])
            self.assertEqual(e0["block"], [256, 1, 1])
            self.assertEqual(e0["shared_mem_bytes"], 4096)
            self.assertEqual(e0["static_shared_mem_bytes"], 512)
            self.assertEqual(e0["mangled_name"], "_ZN2ns9my_reduceIfEEvPKT_PS1_i")

            # Filtered capture matches demangled/short name too
            cap_filt = capture_from_nsys_sqlite(db, kernel_filter="my_helper")
            self.assertTrue(cap_filt["ok"])
            self.assertEqual(cap_filt["unique_shapes"], 1)
            self.assertEqual(cap_filt["entries"][0]["kernel"], "_Z9my_helperi")

            # Valid replay_capture round-trip
            replayer = tmp / "replayer.py"
            replayer.write_text(
                "import json, sys\n"
                "a = sys.argv[1:]\n"
                "def g(f): return a[a.index(f)+1]\n"
                "print(json.dumps({'ok': True, 'kernel': g('--kernel'), 'shape_id': g('--shape-id')}))\n",
                encoding="utf-8",
            )
            rep = replay_capture(
                out_cap,
                replay_cmd_template=[sys.executable, str(replayer), "--kernel", "{kernel}", "--shape-id", "{shape_id}"],
            )
            self.assertTrue(rep["ok"], rep)
            self.assertTrue(rep["verified"])
            self.assertEqual(rep["verified_count"], 2)

            # Fail closed on missing file or missing tables
            bad_cap = capture_from_nsys_sqlite(tmp / "missing.sqlite")
            self.assertFalse(bad_cap["ok"])
            self.assertEqual(bad_cap["capture_scope"], "shape_only")
            self.assertIsNone(bad_cap["shapes_digest"])

            empty_db = tmp / "empty.sqlite"
            sqlite3.connect(str(empty_db)).close()
            with self.assertRaises(ValueError):
                parse_nsys_capture_sqlite(empty_db)


if __name__ == "__main__":
    unittest.main()
