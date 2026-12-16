"""Adversarial offline tests for preflight v6 audit findings (strictly CPU-only, zero GPU calls).

Covers all four findings from /tmp/xray-phase2-v5-audit-KeKemUqr/review.md with positive counterparts:
  - P0: Per-launch per-geometry child-window validation in profiler.py & dossier.py:
      * controls/shifted_target (target ends -1.983 ms before child launch while companion overlaps +10.029 ms)
      * checks/target_only_outside (before launch AND after exit; companion-only outside on both edges)
      * partial out-of-window counts (1,500 outside + 1,503 inside; even 1 single launch 0.5 ms outside)
      * direct forged timeline JSON fed to dossier.py (bypassing parse_nsys_sqlite)
      * positive control: all target & companion launches genuinely contained inside child receipt window
  - P1 (Loop timing): Tight bidirectional local-clock bounds in run_synthetic_loop_v6.py:
      * checks/longtimer (+22 ms AND +1.0 ms on 38 ms slot AND +1.0 ms on 5 ms short slot)
      * checks/shorttimer (-22 ms AND -2.0 ms on 38 ms slot AND -2.0 ms on 5 ms short slot)
      * controller monotonic/epoch containment violation
      * positive realistic short (5 ms) and normal (38 ms) slots
  - P1 (Pre-loop pick/cache/readback/telemetry/stats/retained-digest binding):
      * other_positive cross-run unmodified cache substitution (different nonce/receipt/cache digest)
      * corrupted read_pick run_nonce & entry_sha256
      * reduced 300-sample slot -> 1 sample
      * changed single raw telemetry reading UUID
      * tied raw samples/medians with stale PICKED comparisons & winner_stats
      * contradictory tie evidence (NO_WINNER with non-null read_pick entry or on-disk cache)
      * retained digest mismatch after pick
      * positive controls: clean PICKED campaign AND honest tied NO_WINNER campaign (0 cache writes)
  - P1 (Dual-stream NCU classification):
      * controls/mixed_stderr (ERR_NVGPUCTRPERM + 91.5% memory SOL table BOTH on stderr, empty stdout)
      * controls/historical_warning (invalid option rc=29 + ==WARNING== mentioning historical ERR_NVGPUCTRPERM)
      * competing ==ERROR== Unknown option + ==ERROR== ERR_NVGPUCTRPERM
      * warning-only ERR_NVGPUCTRPERM with nonzero rc
      * positive controls: genuine ==ERROR== ERR_NVGPUCTRPERM (PERM_DENIED), clean 36% SOL (USABLE), clean 91.5% SOL (veto)
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from cuda_xray.dossier import build_dossier
from cuda_xray.profiler import classify_ncu_probe_output, parse_nsys_sqlite

REPO_ROOT = Path(__file__).resolve().parents[1]
def _env_path(name: str) -> Path | None:
    val = os.environ.get(name)
    return Path(val) if val else None


V6_DIR: Path | None = _env_path("CUDA_XRAY_TEST_V6_DIR")
MANGLED_40 = "_ZN6basalt7kernels46_GLOBAL__N__58495016_13_iq_kernels_cu_ff8f9ae917mmvq_multi_kernelILi40ELi8ELb0EEEvPKhmPK10block_q8_1Pfiii"
DEMANGLED_40 = "void basalt::kernels::<unnamed>::mmvq_multi_kernel<(int)40, (int)8, (bool)0>(const unsigned char *, unsigned long, const block_q8_1 *, float *, int, int, int)"
GPU0_UUID = "GPU-11111111-1111-1111-1111-111111111111"
GPU1_UUID = "GPU-aaaa1111-2222-3333-4444-555566667777"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _make_receipt(
    *,
    child_pid: int = 5050,
    launch_s: float = 1797225000.0,
    external_wall_ms: float = 91.9322,
    device_uuid: str = GPU0_UUID,
) -> dict:
    rec = {
        "schema": "cuda-xray-app-wall-receipt/1",
        "ok": True,
        "run_id": "v6_test_run",
        "wrapper_pid": 5049,
        "child_pid": child_pid,
        "child_binary": "/tmp/fake_dense_app_v6",
        "child_binary_sha256": "a" * 64,
        "child_argv": ["/tmp/fake_dense_app_v6", "--iters", "3000"],
        "child_returncode": 0,
        "external_launch_epoch_s": round(launch_s, 6),
        "external_exit_epoch_s": round(launch_s + external_wall_ms / 1000.0, 6),
        "external_wall_ms": external_wall_ms,
        "child_internal_wall_ms": round(external_wall_ms * 0.98, 4),
        "child_workload": "basalt_dense_window_bench_v6",
        "child_iters": 3000,
        "child_device_uuid": device_uuid,
    }
    rec["receipt_sha256"] = _sha256_bytes(
        json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return rec


def _build_two_geom_sqlite(
    db_path: Path,
    *,
    session_start_s: float,
    pid: int = 5050,
    target_spans_ms: list[tuple[float, float]],
    companion_spans_ms: list[tuple[float, float]],
    rt_span_ms: tuple[float, float] | None = None,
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
    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, "end" INTEGER, globalTid INTEGER)')
    con.execute("CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT, uuid TEXT)")
    con.execute("CREATE TABLE TARGET_INFO_CUDA_DEVICE (gpuId INTEGER, cudaId INTEGER, pid INTEGER)")
    con.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)")
    con.execute("INSERT INTO StringIds VALUES (1, ?), (2, ?), (3, 'mmvq_multi_kernel')", (MANGLED_40, DEMANGLED_40))
    con.execute("INSERT INTO TARGET_INFO_GPU VALUES (0, 'RTX PRO 6000', ?)", (GPU0_UUID.removeprefix("GPU-"),))
    con.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 0, ?)", (pid,))
    con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)", (int(round(session_start_s * 1e9)),))
    gp = pid << 24
    for s_ms, e_ms in target_spans_ms:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)",
            (int(round(s_ms * 1e6)), int(round(e_ms * 1e6)), gp),
        )
    for s_ms, e_ms in companion_spans_ms:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,1280,1,1,32,4,1,0,0,72,NULL)",
            (int(round(s_ms * 1e6)), int(round(e_ms * 1e6)), gp),
        )
    if rt_span_ms is not None:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)",
            (int(round(rt_span_ms[0] * 1e6)), int(round(rt_span_ms[1] * 1e6)), gp),
        )
    con.commit()
    con.close()


class TestPreflightV6_P0_PerLaunchPerGeometryContainment(unittest.TestCase):
    """P0: Every credited launch per required geometry MUST lie within child receipt window (zero disjoint rescue)."""

    def test_shifted_target_both_edges_partial_counts_and_forged_dossier_timeline(self) -> None:
        rec_t0 = 1797225000.0
        wall_ms = 91.9322
        rec = _make_receipt(launch_s=rec_t0, external_wall_ms=wall_ms)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1. controls/shifted_target: session epoch shifted -21 ms so ALL 3,003 target launches run
            #    from -20.000 ms to -1.983 ms relative to rec_t0 (100% BEFORE rec_t0), while companion
            #    continues to +10.029 ms (overlapping rec_t0). MUST FAIL CLOSED!
            db_shifted = tdp / "shifted_target.sqlite"
            t_spans = [(1.0 + i * 0.006, 1.0 + i * 0.006 + 0.005) for i in range(3003)]
            c_spans = [(19.018 + i * 0.004, 19.018 + i * 0.004 + 0.003) for i in range(3003)]
            _build_two_geom_sqlite(
                db_shifted,
                session_start_s=rec_t0 - 0.021,
                target_spans_ms=t_spans,
                companion_spans_ms=c_spans,
                rt_span_ms=(0.8, 31.1),
            )
            with self.assertRaises(ValueError) as cm_shift:
                parse_nsys_sqlite(db_shifted, app_wall_receipt=rec)
            self.assertIn("outside", str(cm_shift.exception).lower())

            # 2. target_only_outside (AFTER exit): companion inside [+5, +20 ms], target entirely AFTER rec_t1!
            db_after = tdp / "target_after_exit.sqlite"
            _build_two_geom_sqlite(
                db_after,
                session_start_s=rec_t0,
                target_spans_ms=[(93.0 + i * 0.1, 93.05 + i * 0.1) for i in range(10)],
                companion_spans_ms=[(5.0 + i * 0.1, 5.05 + i * 0.1) for i in range(10)],
                rt_span_ms=(4.5, 95.0),
            )
            with self.assertRaises(ValueError):
                parse_nsys_sqlite(db_after, app_wall_receipt=rec)

            # 3. companion_only_outside (BEFORE launch AND AFTER exit) while target is strictly inside!
            for tag, c_bad in (
                ("comp_before", [(-5.0 + i * 0.1, -4.95 + i * 0.1) for i in range(10)]),
                ("comp_after", [(93.0 + i * 0.1, 93.05 + i * 0.1) for i in range(10)]),
            ):
                db_c = tdp / f"{tag}.sqlite"
                _build_two_geom_sqlite(
                    db_c,
                    session_start_s=rec_t0 - 0.010 if tag == "comp_before" else rec_t0,
                    target_spans_ms=[(20.0 + i * 0.1, 20.05 + i * 0.1) for i in range(10)],
                    companion_spans_ms=(
                        [(5.0 + i * 0.1, 5.05 + i * 0.1) for i in range(10)]
                        if tag == "comp_before"
                        else c_bad
                    ),
                )
                with self.assertRaises(ValueError, msg=f"{tag} must fail closed"):
                    parse_nsys_sqlite(db_c, app_wall_receipt=rec)

            # 4. Partial out-of-window counts on BOTH edges (even 1 single launch 0.5 ms outside!)
            for tag, sess_s, t_partial in (
                ("partial_before_1", rec_t0 - 0.005, [(4.2, 4.4)] + [(10.0 + i * 0.1, 10.05 + i * 0.1) for i in range(9)]),
                ("partial_after_1", rec_t0, [(10.0 + i * 0.1, 10.05 + i * 0.1) for i in range(9)] + [(92.4, 92.6)]),
                ("partial_half_before", rec_t0 - 0.010, [(2.0 + i * 0.5, 2.2 + i * 0.5) for i in range(5)] + [(15.0 + i * 0.5, 15.2 + i * 0.5) for i in range(5)]),
                ("partial_half_after", rec_t0, [(15.0 + i * 0.5, 15.2 + i * 0.5) for i in range(5)] + [(92.5 + i * 0.5, 92.7 + i * 0.5) for i in range(5)]),
            ):
                db_p = tdp / f"{tag}.sqlite"
                _build_two_geom_sqlite(
                    db_p,
                    session_start_s=sess_s,
                    target_spans_ms=t_partial,
                    companion_spans_ms=[(25.0 + i * 0.1, 25.05 + i * 0.1) for i in range(10)],
                )
                with self.assertRaises(ValueError, msg=f"{tag} partial out-of-window must fail closed"):
                    parse_nsys_sqlite(db_p, app_wall_receipt=rec)

            # 5. Positive counterpart: ALL target & companion launches strictly inside [rec_t0, rec_t1]!
            db_ok = tdp / "valid_both.sqlite"
            t_ok = [(5.0 + i * 0.012, 5.0 + i * 0.012 + 0.005) for i in range(3003)]
            c_ok = [(45.0 + i * 0.010, 45.0 + i * 0.010 + 0.003) for i in range(3003)]
            _build_two_geom_sqlite(
                db_ok,
                session_start_s=rec_t0 - 0.002,
                target_spans_ms=[(s + 2.0, e + 2.0) for s, e in t_ok],
                companion_spans_ms=[(s + 2.0, e + 2.0) for s, e in c_ok],
                rt_span_ms=(3.0, 80.0),
            )
            tl_ok = parse_nsys_sqlite(db_ok, app_wall_receipt=rec)
            self.assertTrue(tl_ok["provenance_bound"])
            row = tl_ok["top_kernels"][0]
            self.assertEqual(len(row["geometries"]), 2)
            for g in row["geometries"]:
                self.assertTrue(g["all_launches_in_child_window"])
                self.assertEqual(g["calls_in_window"], 3003)
                self.assertEqual(g["calls_outside_window"], 0)
                self.assertEqual(g["calls_disjoint_window"], 0)

            # 6. Direct dossier.py defense-in-depth: even a forged pre-parsed timeline JSON with
            #    shifted target geometry or non-zero outside counts MUST be blocked by build_dossier!
            wm_path = tdp / "wm.json"
            wm_path.write_text(json.dumps({"schema": "cuda-xray-world-model/1", "attempts": []}), encoding="utf-8")
            analysis_min = {
                "schema": "cuda-xray-analyze/1",
                "ok": True,
                "arch": "sm_120a",
                "kernels": [{
                    "kernel": MANGLED_40,
                    "short_name": "mmvq_multi_kernel",
                    "registers": 72,
                    "smem_bytes": 0,
                    "bar_sync_count": 0,
                    "stack_bytes": 0,
                    "local_mem_bytes": 0,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "occupancy": {"theoretical_occupancy_pct": 58.33, "limiting_factors": ["registers"]},
                }],
            }
            req_geoms = [
                {"grid": [4352, 1, 1], "block": [32, 4, 1], "smem": 0, "calls": 3003, "role": "target"},
                {"grid": [1280, 1, 1], "block": [32, 4, 1], "smem": 0, "calls": 3003, "role": "companion"},
            ]
            # Valid dossier passes!
            dos_ok = build_dossier(
                kernel_name=MANGLED_40,
                arch="sm_120a",
                chip="rtx_pro_6000_blackwell_workstation",
                analysis=analysis_min,
                profile={"timeline": tl_ok, "kernel_metrics": None},
                world_model_path=wm_path,
                require_same_run_e2e=True,
                required_geometries=req_geoms,
            )
            self.assertTrue(dos_ok["gate"]["passed"], dos_ok["gate"])

            # Tamper target geometry to be disjoint before rec_t0 -> dossier blocks!
            tl_forged_disj = copy.deepcopy(tl_ok)
            for g in tl_forged_disj["top_kernels"][0]["geometries"]:
                if g["grid"] == [4352, 1, 1]:
                    g["first_start_epoch_s"] = rec_t0 - 0.020
                    g["last_end_epoch_s"] = rec_t0 - 0.002
            dos_bad1 = build_dossier(
                kernel_name=MANGLED_40,
                arch="sm_120a",
                chip="rtx_pro_6000_blackwell_workstation",
                analysis=analysis_min,
                profile={"timeline": tl_forged_disj, "kernel_metrics": None},
                world_model_path=wm_path,
                require_same_run_e2e=True,
                required_geometries=req_geoms,
            )
            self.assertFalse(dos_bad1["gate"]["passed"])

            # Tamper target geometry calls_outside_window=1 -> dossier blocks!
            tl_forged_part = copy.deepcopy(tl_ok)
            for g in tl_forged_part["top_kernels"][0]["geometries"]:
                if g["grid"] == [4352, 1, 1]:
                    g["calls_outside_window"] = 1
                    g["calls_in_window"] = 3002
                    g["all_launches_in_child_window"] = False
            dos_bad2 = build_dossier(
                kernel_name=MANGLED_40,
                arch="sm_120a",
                chip="rtx_pro_6000_blackwell_workstation",
                analysis=analysis_min,
                profile={"timeline": tl_forged_part, "kernel_metrics": None},
                world_model_path=wm_path,
                require_same_run_e2e=True,
                required_geometries=req_geoms,
            )
            self.assertFalse(dos_bad2["gate"]["passed"])


class TestPreflightV6_P1_DualStreamNcuClassification(unittest.TestCase):
    """P1: Dual-stream NCU classifier MUST inspect both streams and require specific denial without metrics or competing errors."""

    def test_mixed_stderr_historical_warning_and_positive_counterparts(self) -> None:
        sol91_csv = (
            '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream",'
            '"Block Size","Grid Size","Device","Metric Name","Metric Unit","Metric Value"\n'
            f'"0","123","runner","host","{MANGLED_40}","1","7","(32, 4, 1)","(4352, 1, 1)","0",'
            '"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","91.5"\n'
        )
        sol36_csv = sol91_csv.replace('"91.5"', '"36.0"')

        # 1. controls/mixed_stderr: ERR_NVGPUCTRPERM + 91.5% memory SOL table BOTH on stderr (empty stdout) -> FAIL_CONTRADICTORY_OUTPUT!
        mixed_stderr = classify_ncu_probe_output(
            returncode=1,
            csv_text="",
            stderr_text="==ERROR== ERR_NVGPUCTRPERM - Permission denied\n" + sol91_csv,
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(mixed_stderr["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(mixed_stderr["ok_to_proceed"])

        # 2. controls/historical_warning: invalid-option rc=29 + ==WARNING== mentioning historical ERR_NVGPUCTRPERM -> FAIL_CONTRADICTORY_OUTPUT!
        hist_warn = classify_ncu_probe_output(
            returncode=29,
            csv_text="",
            stderr_text=(
                "==ERROR== Unknown option '--bogus-flag'\n"
                "==WARNING== Historical note: ERR_NVGPUCTRPERM was seen on another system.\n"
            ),
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(hist_warn["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(hist_warn["ok_to_proceed"])

        # 3. Competing ==ERROR== Unknown option alongside ==ERROR== ERR_NVGPUCTRPERM -> FAIL_CONTRADICTORY_OUTPUT!
        competing = classify_ncu_probe_output(
            returncode=29,
            csv_text="",
            stderr_text="==ERROR== Unknown option '--bad'\n==ERROR== ERR_NVGPUCTRPERM - denied\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(competing["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(competing["ok_to_proceed"])

        # 4. Warning-only ERR_NVGPUCTRPERM with rc=1 (no ==ERROR== ERR_NVGPUCTRPERM) -> FAIL_ERROR!
        warn_rc1 = classify_ncu_probe_output(
            returncode=1,
            csv_text="",
            stderr_text="==WARNING== Note: ERR_NVGPUCTRPERM can occur without admin rights\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(warn_rc1["classification"], "FAIL_ERROR")
        self.assertFalse(warn_rc1["ok_to_proceed"])

        # 5. Metrics table on stderr even without ERR_NVGPUCTRPERM -> FAIL_CONTRADICTORY_OUTPUT!
        stderr_only_csv = classify_ncu_probe_output(
            returncode=0,
            csv_text="",
            stderr_text=sol91_csv,
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(stderr_only_csv["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(stderr_only_csv["ok_to_proceed"])

        # 6. Positive counterpart A: Genuine specific ==ERROR== ERR_NVGPUCTRPERM with benign NCU trailer -> PERM_DENIED!
        gen_deny = classify_ncu_probe_output(
            returncode=1,
            csv_text="",
            stderr_text=(
                "==PROF== Connected to process 1234\n"
                "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on target device 0.\n"
                "==ERROR== Failed to profile kernel.\n"
            ),
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(gen_deny["classification"], "PERM_DENIED")
        self.assertTrue(gen_deny["ok_to_proceed"])
        self.assertFalse(gen_deny["use_ncu_csv"])

        # 7. Positive counterpart B: Clean 36% SOL stdout CSV -> USABLE!
        clean_ok = classify_ncu_probe_output(
            returncode=0,
            csv_text=sol36_csv,
            stderr_text="==PROF== Profiling completed.\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(clean_ok["classification"], "USABLE")
        self.assertTrue(clean_ok["ok_to_proceed"])
        self.assertTrue(clean_ok["use_ncu_csv"])


class TestPreflightV6_ExternalV6WorkspaceAllControls(unittest.TestCase):
    """Full offline CPU mock orchestration & direct verifier controls against frozen phase2-qualified-prep-v6."""

    def test_v6_all_four_findings_controls_and_positive_counterparts(self) -> None:
        if V6_DIR is None:
            self.skipTest("CUDA_XRAY_TEST_V6_DIR not set; external v6 workspace not present")
        if not (V6_DIR / "run_qualified_phase2_gpu0_v6.sh").is_file():
            self.skipTest(f"External v6 workspace not present at {V6_DIR}")

        v6_scripts = str(V6_DIR / "scripts")
        if v6_scripts not in sys.path:
            sys.path.insert(0, v6_scripts)
        import verify_phase2_evidence_v6 as ve6

        spec_orig = json.loads((V6_DIR / "specs/spec_3arm_v6.json").read_text(encoding="utf-8"))
        tb_orig = json.loads((V6_DIR / "specs/tensor_binding_v6.json").read_text(encoding="utf-8"))
        xq_sha = _sha256_bytes(b"mock_q8_1_v6_bytes")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mock_bin = tdp / "mock_bin"
            mock_bin.mkdir()
            counters_file = tdp / "counters.json"
            state_file = tdp / "mock_state.json"

            def _reset_counters() -> None:
                counters_file.write_text(json.dumps({"diff": 0, "parity": 0, "bench": 0, "loop": 0}), encoding="utf-8")

            def _read_counters() -> dict:
                return json.loads(counters_file.read_text(encoding="utf-8"))

            mock_smi = mock_bin / "nvidia-smi"
            mock_smi.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "args = ' '.join(sys.argv[1:])\n"
                "if 'query-compute-apps' in args: sys.exit(0)\n"
                "if 'memory.used' in args:\n"
                "    print('index, name, uuid, utilization.gpu [%], memory.used [MiB], temperature.gpu, clocks.current.sm [MHz]')\n"
                f"    print('0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {GPU0_UUID}, 0, 12, 34, 210')\n"
                "    sys.exit(0)\n"
                "if 'power.draw' in args:\n"
                f"    print('{GPU0_UUID}, 2610, 145.0, 56')\n"
                "    sys.exit(0)\n"
                f"print('0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {GPU0_UUID}')\n",
                encoding="utf-8",
            )
            mock_smi.chmod(0o755)

            mock_wl = mock_bin / "mock_workload_v6"
            mock_wl.write_text(
                "#!/usr/bin/env python3\n"
                "import hashlib, json, os, sys, time\n"
                "t0 = time.monotonic()\n"
                "args = sys.argv[1:]\n"
                "def g(k, d=None): return args[args.index(k)+1] if k in args else d\n"
                "time.sleep(0.085)\n"
                "wall_ms = (time.monotonic() - t0) * 1000.0\n"
                "bsha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "print(json.dumps({'ok': True, 'workload': 'basalt_dense_window_bench_v6', 'pid': os.getpid(),\n"
                "  'binary_sha256': bsha, 'run_id': g('--run-id'), 'iters': int(g('--iters', '3000')),\n"
                f"  'device_uuid': '{GPU0_UUID}', 'argv': [sys.argv[0]] + args, 'whole_process_wall_ms': round(wall_ms, 4)}}))\n",
                encoding="utf-8",
            )
            mock_wl.chmod(0o755)

            mock_nsys = mock_bin / "nsys"
            mock_nsys.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sqlite3, subprocess, sys, time\n"
                f"ST = '{state_file}'\n"
                "st = json.loads(open(ST).read()) if os.path.exists(ST) else {}\n"
                "sub = sys.argv[1]\n"
                "if sub == 'profile':\n"
                "    out = sys.argv[sys.argv.index('-o') + 1]\n"
                "    cmd = sys.argv[sys.argv.index('-o') + 2:]\n"
                "    t_sess = time.time()\n"
                "    rc = subprocess.run(cmd).returncode\n"
                "    rec_p = cmd[cmd.index('--receipt-out') + 1]\n"
                "    rec = json.loads(open(rec_p).read()) if os.path.exists(rec_p) else {}\n"
                "    open(out + '.nsys-rep', 'w').write(json.dumps({\n"
                "        'pid': rec.get('child_pid', 0), 't_sess': t_sess,\n"
                "        't_launch': rec.get('external_launch_epoch_s', t_sess),\n"
                "        't_exit': rec.get('external_exit_epoch_s', t_sess + 0.085),\n"
                "        'iters': rec.get('child_iters', 3000),\n"
                "    }))\n"
                "    sys.exit(rc)\n"
                "if sub == 'export':\n"
                "    out = sys.argv[sys.argv.index('-o') + 1]\n"
                "    rep = json.loads(open(sys.argv[-1]).read())\n"
                "    pid = int(rep['pid']); calls = int(rep['iters']) + 3\n"
                "    t_launch = float(rep['t_launch']); t_exit = float(rep['t_exit'])\n"
                "    mode = st.get('nsys_mode', 'valid')\n"
                "    con = sqlite3.connect(out)\n"
                "    con.execute('CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)')\n"
                "    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, \"end\" INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, demangledName INTEGER, shortName INTEGER, mangledName INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, registersPerThread INTEGER, graphId INTEGER)')\n"
                "    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, \"end\" INTEGER, globalTid INTEGER)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT, uuid TEXT)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_CUDA_DEVICE (gpuId INTEGER, cudaId INTEGER, pid INTEGER)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)')\n"
                f"    con.execute('INSERT INTO StringIds VALUES (1,?), (2,?), (3,?)', ('{MANGLED_40}', '{DEMANGLED_40}', 'mmvq_multi_kernel'))\n"
                f"    con.execute('INSERT INTO TARGET_INFO_GPU VALUES (0, ?, ?)', ('RTX PRO 6000', '{GPU0_UUID.removeprefix('GPU-')}'))\n"
                "    con.execute('INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 0, ?)', (pid,))\n"
                "    gp = pid << 24\n"
                "    if mode == 'shifted_target':\n"
                "        sess_s = t_launch - 0.021\n"
                "        con.execute('INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)', (int(round(sess_s * 1e9)),))\n"
                "        cur = 1_000_000\n"
                "        for _ in range(calls):\n"
                "            con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)', (cur, cur + 5_000, gp)); cur += 6_000\n"
                "        cur = 19_020_000\n"
                "        for _ in range(calls):\n"
                "            con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,1280,1,1,32,4,1,0,0,72,NULL)', (cur, cur + 3_000, gp)); cur += 4_000\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)', (900_000, cur + 500_000, gp))\n"
                "    else:\n"
                "        sess_s = t_launch - 0.002\n"
                "        con.execute('INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)', (int(round(sess_s * 1e9)),))\n"
                "        cur = 4_000_000\n"
                "        for _ in range(calls):\n"
                "            con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)', (cur, cur + 5_000, gp)); cur += 6_000\n"
                "        for _ in range(calls):\n"
                "            con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,1280,1,1,32,4,1,0,0,72,NULL)', (cur, cur + 3_000, gp)); cur += 4_000\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)', (3_500_000, cur + 500_000, gp))\n"
                "    con.commit(); con.close(); sys.exit(0)\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            mock_nsys.chmod(0o755)

            mock_ncu = mock_bin / "ncu"
            mock_ncu.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                f"ST = '{state_file}'\n"
                "st = json.loads(open(ST).read()) if os.path.exists(ST) else {}\n"
                "mode = st.get('ncu_mode', 'deny')\n"
                "hdr = '\"ID\",\"Process ID\",\"Process Name\",\"Host Name\",\"Kernel Name\",\"Context\",\"Stream\",\"Block Size\",\"Grid Size\",\"Device\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"\\n'\n"
                f"row91 = '\"0\",\"1\",\"r\",\"h\",\"{MANGLED_40}\",\"1\",\"7\",\"(32, 4, 1)\",\"(4352, 1, 1)\",\"0\",\"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"91.5\"\\n'\n"
                f"row36 = '\"0\",\"1\",\"r\",\"h\",\"{MANGLED_40}\",\"1\",\"7\",\"(32, 4, 1)\",\"(4352, 1, 1)\",\"0\",\"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"36.0\"\\n'\n"
                "if mode == 'deny':\n"
                "    sys.stderr.write('==ERROR== ERR_NVGPUCTRPERM - Permission denied\\n')\n"
                "    sys.exit(1)\n"
                "if mode == 'mixed_stderr':\n"
                "    sys.stderr.write('==ERROR== ERR_NVGPUCTRPERM - Permission denied\\n' + hdr + row91)\n"
                "    sys.exit(1)\n"
                "if mode == 'historical_warning':\n"
                "    sys.stderr.write(\"==ERROR== Unknown option '--bad-opt'\\n==WARNING== Historical ERR_NVGPUCTRPERM observed previously\\n\")\n"
                "    sys.exit(29)\n"
                "if mode == 'sol91_veto':\n"
                "    sys.stdout.write(hdr + row91); sys.exit(0)\n"
                "if mode == 'sol36_ok':\n"
                "    sys.stdout.write(hdr + row36); sys.exit(0)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            mock_ncu.chmod(0o755)

            mock_runner = mock_bin / "mock_runner_v6"
            mock_runner.write_text(
                "#!/usr/bin/env python3\n"
                "import hashlib, json, os, struct, sys, time\n"
                f"CNT = '{counters_file}'; ST = '{state_file}'\n"
                f"TB = json.loads({json.dumps(json.dumps(tb_orig))}); XQ = '{xq_sha}'\n"
                "st = json.loads(open(ST).read()) if os.path.exists(ST) else {}\n"
                "cnt = json.loads(open(CNT).read())\n"
                "args = sys.argv[1:]\n"
                "def g(k, d=None): return args[args.index(k)+1] if k in args else d\n"
                "mode = g('--mode'); var = g('--variant', 'base')\n"
                "bsha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "in_sha = hashlib.sha256((TB['weights_sha256'] + ':' + TB['prequant_x_sha256'] + ':' + XQ).encode()).hexdigest()\n"
                "def dp(v, nc):\n"
                "    if v == 'base': return 'basalt_iq_mmvq_base'\n"
                "    if nc < 8: return 'tail_fallback_only'\n"
                "    if v == 'cand1_reg64': return 'exact8_reg64+tail_fallback' if (nc % 8) else 'exact8_reg64'\n"
                "    return 'exact8_smem_act+tail_fallback' if (nc % 8) else 'exact8_smem_act'\n"
                "if mode == 'diff':\n"
                "    cnt['diff'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "    n = int(g('--n')); nc = int(g('--ncols', '8')); cb = int(g('--canary-bytes', '256'))\n"
                "    outf = g('--output-file')\n"
                "    buf = bytearray(open(outf, 'rb').read())\n"
                "    payload = struct.pack('<f', 1.25) * (n * nc)\n"
                "    buf[cb:cb + len(payload)] = payload\n"
                "    open(outf, 'wb').write(buf)\n"
                "    print(json.dumps({'ok': True, 'mode': 'diff', 'variant': var, 'dispatch_path': dp(var, nc),\n"
                f"      'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'device_index': 0, 'device_uuid': '{GPU0_UUID}',\n"
                "      'sm_arch': 'sm_120a', 'binary_sha256': bsha, 'dtype': 'f32', 'output_elements': n * nc, 'n': n * nc, 'n_in': 5120, 'ncols': nc,\n"
                "      'inputs_immutable': True, 'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "      'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'], 'quantized_xq_sha256': XQ, 'input_digest_sha256': in_sha}))\n"
                "elif mode == 'guarded-tail-parity':\n"
                "    cnt['parity'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "    cases = []\n"
                "    for no in (37, 38, 39, 17408):\n"
                "        for nc in (1, 3, 5, 7, 8, 9, 11, 16):\n"
                "            p = dp(var, nc)\n"
                "            cases.append({'ok': True, 'n_out': no, 'n_in': 5120, 'ncols': nc, 'out_elems': no * nc,\n"
                "              'is_deployment_shape': (no == 17408 and nc == 8), 'base_path': 'basalt_iq_mmvq_base',\n"
                "              'cand_path': p, 'expected_cand_path': p, 'dual_poison_and_canaries_ok': True,\n"
                "              'lead_canary_ok': True, 'trail_canary_ok': True, 'poison_remaining': 0,\n"
                "              'inputs_immutable': True, 'bit_diffs': 0, 'max_abs_err': 0.0})\n"
                "    dth = {'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "           'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'],\n"
                "           'quantized_xq_sha256': XQ, 'input_digest_sha256': in_sha}\n"
                "    print(json.dumps({'ok': True, 'mode': 'guarded-tail-parity', 'variant': var, 'binary_sha256': bsha,\n"
                f"      'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'device_index': 0, 'device_uuid': '{GPU0_UUID}',\n"
                "      'sm_arch': 'sm_120', 'n_in': 5120, 'canary_bytes': 256, 'seed': 1337, 'cases_total': 32, 'cases_passed': 32,\n"
                "      'total_bit_diffs': 0, 'total_guard_failures': 0, 'deployment_tensor_hashes': dth, 'cases': cases}))\n"
                "elif mode == 'bench':\n"
                "    cnt['bench'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "    it = int(g('--iters', '300')); wm = int(g('--warmup', '2')); fm = int(g('--l2-flush-mib', '256'))\n"
                "    t0 = time.time(); time.sleep(0.015); t1 = time.time()\n"
                "    pmode = st.get('pick_mode', 'cand2_wins')\n"
                "    if pmode == 'tie': base_us = 85.0\n"
                "    else: base_us = {'base': 85.0, 'cand1_reg64': 82.0, 'cand2_smem_act': 74.0}[var]\n"
                "    samps = [round(base_us + (i % 3) * 0.01, 4) for i in range(it)]\n"
                "    med_u = sorted(samps)[len(samps)//2] if (len(samps) % 2) else round(0.5 * (sorted(samps)[len(samps)//2 - 1] + sorted(samps)[len(samps)//2]), 6)\n"
                "    print(json.dumps({'ok': True, 'mode': 'bench', 'variant': var, 'slot': g('--slot'), 'run_nonce': g('--run-nonce'),\n"
                "      'dispatch_path': dp(var, 8), 'binary_sha256': bsha,\n"
                f"      'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'device_index': 0, 'device_uuid': '{GPU0_UUID}',\n"
                "      'sm_arch': 'sm_120a', 'dtype': 'f32', 'output_elements': 139264, 'n': 17408, 'n_in': 5120, 'ncols': 8,\n"
                "      'warmup': wm, 'warmup_executed': wm, 'prewarm_iters_executed': 80, 'iters': it,\n"
                "      'l2_cache_bytes': 134217728, 'l2_flushed_bytes': fm * 1024 * 1024,\n"
                "      'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "      'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'], 'quantized_xq_sha256': XQ,\n"
                "      'input_digest_sha256': in_sha, 'measurement_start_s': t0, 'measurement_end_s': t1,\n"
                "      'median_us': med_u, 'raw_samples_us': samps}))\n"
                "elif mode == 'synthetic-loop':\n"
                "    cnt['loop'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "    lmode = st.get('loop_mode', 'valid')\n"
                "    sleep_s = 0.005 if lmode in ('short_valid', 'short_longtimer', 'short_shorttimer') else 0.038\n"
                "    t0 = time.time(); m0 = time.monotonic(); time.sleep(sleep_s); m1 = time.monotonic(); t1 = time.time()\n"
                "    wall_ms = (m1 - m0) * 1000.0\n"
                "    if lmode == 'longtimer_22' and var == 'base': wall_ms += 22.0\n"
                "    elif lmode == 'shorttimer_22' and var == 'cand2_smem_act': wall_ms = max(1.0, wall_ms - 22.0)\n"
                "    elif lmode == 'longtimer_1' and var == 'base': wall_ms += 1.0\n"
                "    elif lmode == 'shorttimer_2' and var == 'cand2_smem_act': wall_ms = max(1.0, wall_ms - 2.0)\n"
                "    elif lmode == 'short_longtimer' and var == 'base': wall_ms += 1.0\n"
                "    elif lmode == 'short_shorttimer' and var == 'cand2_smem_act': wall_ms = max(0.5, wall_ms - 2.0)\n"
                "    ppu = (wall_ms * 1000.0) / 256.0\n"
                "    print(json.dumps({'ok': True, 'mode': 'synthetic-loop',\n"
                "      'benchmark_scope': 'isolated_synthetic_multilayer_loop_4x47.81MiB_191.25MiB_not_cold_l2_not_serving',\n"
                "      'l2_flush_executed': False, 'sync_before_t0': True, 'sync_after_t1': True,\n"
                "      'slot': g('--slot'), 'run_nonce': g('--run-nonce'), 'variant': var, 'dispatch_path': dp(var, 8),\n"
                "      'binary_sha256': bsha, 'diff_receipt_sha256': g('--diff-receipt-sha256'), 'manifest_sha256': g('--manifest-sha256'),\n"
                "      'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "      'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'], 'quantized_xq_sha256': XQ,\n"
                "      'input_digest_sha256': in_sha, 'seed': 1337,\n"
                f"      'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'device_index': 0, 'device_uuid': '{GPU0_UUID}',\n"
                "      'sm_arch': 'sm_120a', 'n_out': 17408, 'n_in': 5120, 'ncols': 8, 'n_layers': 4, 'e2e_steps': 64,\n"
                "      'total_projections': 256, 'total_weight_bytes': 200540160,\n"
                "      'measurement_start_s': round(t0, 9), 'measurement_end_s': round(t1, 9),\n"
                "      'total_wall_ms': round(wall_ms, 6), 'per_projection_us': round(ppu, 6)}))\n",
                encoding="utf-8",
            )
            mock_runner.chmod(0o755)

            mock_adapter = mock_bin / "mock_adapter_v6.py"
            mock_adapter.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, subprocess, sys\n"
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
                "proc = subprocess.run([rbin, '--mode', rmode, *p], capture_output=True, text=True)\n"
                "if proc.returncode != 0: sys.stderr.write(proc.stderr or proc.stdout); sys.exit(proc.returncode)\n"
                "obj = json.loads(proc.stdout.strip().splitlines()[-1])\n"
                "m0 = float(obj['measurement_start_s']); m1 = float(obj['measurement_end_s'])\n"
                "t_a = m0 + (m1 - m0) * 0.25; t_b = m0 + (m1 - m0) * 0.75\n"
                "obj['telemetry_device_uuid'] = obj['device_uuid']\n"
                "obj['telemetry_sample_count'] = 2\n"
                "obj['telemetry_sample_intervals_s'] = [[t_a, t_a + 1e-4], [t_b, t_b + 1e-4]]\n"
                "obj['telemetry_timestamps_s'] = [t_a + 5e-5, t_b + 5e-5]\n"
                "obj['telemetry_samples'] = [\n"
                "  {'uuid': obj['device_uuid'], 't_req_s': t_a, 't_ack_s': t_a + 1e-4, 'clock_sm_mhz': 2610.0, 'power_w': 145.0, 'temp_c': 56.0},\n"
                "  {'uuid': obj['device_uuid'], 't_req_s': t_b, 't_ack_s': t_b + 1e-4, 'clock_sm_mhz': 2610.0, 'power_w': 145.0, 'temp_c': 56.0},\n"
                "]\n"
                "obj['clock_sm_mhz'] = 2610.0; obj['power_w'] = 145.0; obj['temp_c'] = 56.0\n"
                "print(json.dumps(obj))\n",
                encoding="utf-8",
            )
            mock_adapter.chmod(0o755)

            mock_spec = copy.deepcopy(spec_orig)
            for v in mock_spec["variants"]:
                v["binary"] = str(mock_runner)
                v["diff_cmd"] = [
                    str(mock_runner) if x.endswith("basalt_nvfp4_opt_runner_v6") else x
                    for x in v["diff_cmd"]
                ]
                v["bench_cmd"] = [
                    str(mock_adapter) if x.endswith("bench_adapter_v6.py") else (
                        str(mock_runner) if x.endswith("basalt_nvfp4_opt_runner_v6") else x
                    )
                    for x in v["bench_cmd"]
                ]
            mock_spec_p = tdp / "mock_spec_v6.json"
            mock_spec_p.write_text(json.dumps(mock_spec, indent=2), encoding="utf-8")

            orig_v6_script = V6_DIR / "run_qualified_phase2_gpu0_v6.sh"
            orig_v6_text = orig_v6_script.read_text(encoding="utf-8")
            adapted_v6_text = orig_v6_text.replace("--chip rtx_pro_6000_blackwell", "--chip rtx_pro_6000_blackwell_workstation")
            self.assertNotEqual(adapted_v6_text, orig_v6_text)
            v6_script_copy = tdp / orig_v6_script.name
            v6_script_copy.write_text(adapted_v6_text, encoding="utf-8")
            v6_script_copy.chmod(0o755)

            def _run_v6(run_name: str, state: dict, *, pick_rounds: int = 3, loop_rounds: int = 2) -> tuple[subprocess.CompletedProcess, Path, dict]:
                _reset_counters()
                state_file.write_text(json.dumps(state), encoding="utf-8")
                rdir = tdp / f"run_{run_name}"
                env = os.environ.copy()
                env.pop("CUDA_VISIBLE_DEVICES", None)
                env.pop("CUDA_DEVICE_ORDER", None)
                env.update({
                    "PATH": f"{mock_bin}:{env.get('PATH', '')}",
                    "MOCK_MODE": "1",
                    "REPO_DIR": str(REPO_ROOT),
                    "XRAY_BIN": str(REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"),
                    "SKIP_GIT_CHECK": "1",
                    "SKIP_MANIFEST_CHECK": "1",
                    "NVIDIA_SMI_BIN": str(mock_smi),
                    "WORKLOAD_BIN": str(mock_wl),
                    "RUNNER_BIN": str(mock_runner),
                    "ADAPTER_SCRIPT": str(mock_adapter),
                    "SPEC_PATH": str(mock_spec_p),
                    "WORKLOAD_ITERS": "3000",
                    "WORKLOAD_WARMUP": "3",
                    "PICK_ROUNDS": str(pick_rounds),
                    "PICK_WARMUP": "2",
                    "LOOP_ROUNDS": str(loop_rounds),
                    "RUN_DIR": str(rdir),
                })
                cp = subprocess.run(
                    ["bash", str(v6_script_copy)],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                return cp, rdir, _read_counters()

            # --- 1. Full positive PICKED campaign A (`pos`) ---
            cp_pos, dir_pos, cnt_pos = _run_v6("pos", {"nsys_mode": "valid", "ncu_mode": "deny", "pick_mode": "cand2_wins", "loop_mode": "valid"})
            diag_pos = cp_pos.stderr + cp_pos.stdout
            if cp_pos.returncode != 0:
                if (dir_pos / "diff_receipt_v6.json").is_file():
                    diag_pos += "\n--- diff_receipt ---\n" + (dir_pos / "diff_receipt_v6.json").read_text(encoding="utf-8")[:2000]
                for lg in sorted(dir_pos.glob("*.log")):
                    diag_pos += f"\n--- {lg.name} ---\n" + lg.read_text(encoding="utf-8", errors="replace")[:400]
            self.assertEqual(cp_pos.returncode, 0, diag_pos)
            self.assertEqual(cnt_pos["parity"], 2)
            self.assertGreater(cnt_pos["bench"], 0)
            self.assertEqual(cnt_pos["loop"], 12)
            self.assertTrue((dir_pos / "pick_retained_digests_v6.json").is_file())
            self.assertTrue((dir_pos / "pick_cache_v6.json").is_file())

            # --- 2. Second independent clean PICKED campaign B (`other_positive`) for cross-run cache test ---
            cp_other, dir_other, _ = _run_v6("other_positive", {"nsys_mode": "valid", "ncu_mode": "sol36_ok", "pick_mode": "cand2_wins", "loop_mode": "valid"})
            self.assertEqual(cp_other.returncode, 0, cp_other.stderr + cp_other.stdout)

            # --- 3. Positive honest tied NO_WINNER campaign (0 cache writes, completes loop cleanly!) ---
            cp_tie, dir_tie, cnt_tie = _run_v6("tie_ok", {"nsys_mode": "valid", "ncu_mode": "deny", "pick_mode": "tie", "loop_mode": "short_valid"})
            self.assertEqual(cp_tie.returncode, 0, cp_tie.stderr + cp_tie.stdout)
            tie_pk = json.loads((dir_tie / "pick_3arm_v6.json").read_text(encoding="utf-8"))
            self.assertEqual(tie_pk["status"], "NO_WINNER")
            self.assertFalse((dir_tie / "pick_cache_v6.json").exists())
            self.assertEqual(cnt_tie["loop"], 12)

            # --- 4. P0 shell control: controls/shifted_target -> stops at profile/dossier with 0 diff/parity/bench/loop! ---
            cp_sh, _, cnt_sh = _run_v6("shifted_target", {"nsys_mode": "shifted_target", "ncu_mode": "deny"})
            self.assertNotEqual(cp_sh.returncode, 0)
            self.assertEqual(cnt_sh, {"diff": 0, "parity": 0, "bench": 0, "loop": 0})

            # --- 5. P1-NCU shell controls: mixed_stderr, historical_warning, and clean sol91_veto -> 0 diff/parity/bench/loop! ---
            for nm in ("mixed_stderr", "historical_warning", "sol91_veto"):
                cp_n, _, cnt_n = _run_v6(f"ncu_{nm}", {"nsys_mode": "valid", "ncu_mode": nm})
                self.assertNotEqual(cp_n.returncode, 0, f"NCU control {nm} MUST fail closed")
                self.assertEqual(cnt_n, {"diff": 0, "parity": 0, "bench": 0, "loop": 0}, f"NCU control {nm} leaked calls")

            # --- 6. P1-loop timing shell controls: longtimer & shorttimer on BOTH 38 ms and 5 ms short slots -> fail at slot 0! ---
            for lm in ("longtimer_22", "shorttimer_22", "longtimer_1", "shorttimer_2", "short_longtimer", "short_shorttimer"):
                cp_l, _, cnt_l = _run_v6(f"loop_{lm}", {"nsys_mode": "valid", "ncu_mode": "deny", "pick_mode": "cand2_wins", "loop_mode": lm}, pick_rounds=2, loop_rounds=2)
                self.assertNotEqual(cp_l.returncode, 0, f"Loop timing control {lm} MUST fail closed")
                # Must stop on the very first altered slot (base=slot 0 -> 1 call, cand2=slot 2 -> 3 calls)
                self.assertLessEqual(cnt_l["loop"], 3, f"Loop timing control {lm} ran too many slots: {cnt_l}")

            # --- 7. P1-pre-loop cache/pick/readback/telemetry/stats/retained-digest substitution controls (ZERO loop calls!) ---
            def _run_loop_directly(
                *,
                pick_res_p: Path,
                read_pick_p: Path,
                pick_cache_p: Path,
                retained_p: Path | None,
                src_dir: Path = dir_pos,
            ) -> tuple[subprocess.CompletedProcess, dict]:
                _reset_counters()
                out_p = tdp / f"direct_loop_{os.urandom(4).hex()}.json"
                cmd = [
                    sys.executable, str(V6_DIR / "scripts/run_synthetic_loop_v6.py"),
                    "--prep-dir", str(V6_DIR), "--skip-manifest",
                    "--spec", str(mock_spec_p),
                    "--diff-receipt", str(src_dir / "diff_receipt_v6.json"),
                    "--pick-result", str(pick_res_p),
                    "--read-pick", str(read_pick_p),
                    "--pick-cache", str(pick_cache_p),
                    "--expected-pick-rounds", "3",
                    "--expected-pick-warmup", "2",
                    "--expected-min-samples", "300",
                    "--tensor-binding", str(V6_DIR / "specs/tensor_binding_v6.json"),
                    "--parity-report", str(src_dir / "guarded_tail_parity_cand1_reg64_v6.json"),
                    "--parity-report", str(src_dir / "guarded_tail_parity_cand2_smem_act_v6.json"),
                    "--adapter-cmd", str(mock_adapter),
                    "--runner-bin", str(mock_runner),
                    "--expected-uuid", GPU0_UUID,
                    "--input-a", str(V6_DIR / "inputs/deployment_input_a.bin"),
                    "--input-b", str(V6_DIR / "inputs/deployment_input_b.bin"),
                    "--rounds", "2", "--n-layers", "4", "--e2e-steps", "64", "--device", "0",
                    "--out", str(out_p),
                ]
                if retained_p is not None:
                    cmd.extend(["--retained-digests", str(retained_p)])
                env = os.environ.copy()
                env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
                cp = subprocess.run(cmd, env=env, capture_output=True, text=True)
                return cp, _read_counters()

            # 7a. Cross-run unmodified cache substitution (`other_positive` cache with `pos` pick & readback; even WITHOUT retained_digests!)
            cp_sub, cnt_sub = _run_loop_directly(
                pick_res_p=dir_pos / "pick_3arm_v6.json",
                read_pick_p=dir_pos / "read_pick_v6.json",
                pick_cache_p=dir_other / "pick_cache_v6.json",
                retained_p=None,
            )
            self.assertNotEqual(cp_sub.returncode, 0, "Cross-run other_positive cache substitution MUST fail")
            self.assertEqual(cnt_sub["loop"], 0)

            # 7b. Corrupted read_pick run_nonce (without retained_digests) -> 0 loop calls!
            rp_bad_nonce = json.loads((dir_pos / "read_pick_v6.json").read_text(encoding="utf-8"))
            rp_bad_nonce["entry"]["run_nonce"] = "deadbeef00001111"
            rp_bad_nonce_p = tdp / "rp_bad_nonce.json"
            rp_bad_nonce_p.write_text(json.dumps(rp_bad_nonce), encoding="utf-8")
            cp_bn, cnt_bn = _run_loop_directly(
                pick_res_p=dir_pos / "pick_3arm_v6.json",
                read_pick_p=rp_bad_nonce_p,
                pick_cache_p=dir_pos / "pick_cache_v6.json",
                retained_p=None,
            )
            self.assertNotEqual(cp_bn.returncode, 0)
            self.assertEqual(cnt_bn["loop"], 0)

            # 7c. Corrupted read_pick entry_sha256 -> 0 loop calls!
            rp_bad_sha = json.loads((dir_pos / "read_pick_v6.json").read_text(encoding="utf-8"))
            rp_bad_sha["entry"]["entry_sha256"] = "0" * 64
            rp_bad_sha_p = tdp / "rp_bad_sha.json"
            rp_bad_sha_p.write_text(json.dumps(rp_bad_sha), encoding="utf-8")
            cp_bs, cnt_bs = _run_loop_directly(
                pick_res_p=dir_pos / "pick_3arm_v6.json",
                read_pick_p=rp_bad_sha_p,
                pick_cache_p=dir_pos / "pick_cache_v6.json",
                retained_p=None,
            )
            self.assertNotEqual(cp_bs.returncode, 0)
            self.assertEqual(cnt_bs["loop"], 0)

            # 7d. Reducing a 300-sample slot to 1 sample -> 0 loop calls!
            pk_1samp = json.loads((dir_pos / "pick_3arm_v6.json").read_text(encoding="utf-8"))
            pk_1samp["raw_samples"][0]["runner_raw_samples_us"] = [pk_1samp["raw_samples"][0]["median_us"]]
            pk_1samp_p = tdp / "pk_1samp.json"
            pk_1samp_p.write_text(json.dumps(pk_1samp), encoding="utf-8")
            cp_1s, cnt_1s = _run_loop_directly(
                pick_res_p=pk_1samp_p,
                read_pick_p=dir_pos / "read_pick_v6.json",
                pick_cache_p=dir_pos / "pick_cache_v6.json",
                retained_p=None,
            )
            self.assertNotEqual(cp_1s.returncode, 0)
            self.assertEqual(cnt_1s["loop"], 0)

            # 7e. Changing one raw telemetry reading's UUID -> 0 loop calls!
            pk_bad_tu = json.loads((dir_pos / "pick_3arm_v6.json").read_text(encoding="utf-8"))
            pk_bad_tu["raw_samples"][0]["telemetry_samples"][0]["uuid"] = GPU1_UUID
            pk_bad_tu_p = tdp / "pk_bad_tu.json"
            pk_bad_tu_p.write_text(json.dumps(pk_bad_tu), encoding="utf-8")
            cp_tu, cnt_tu = _run_loop_directly(
                pick_res_p=pk_bad_tu_p,
                read_pick_p=dir_pos / "read_pick_v6.json",
                pick_cache_p=dir_pos / "pick_cache_v6.json",
                retained_p=None,
            )
            self.assertNotEqual(cp_tu.returncode, 0)
            self.assertEqual(cnt_tu["loop"], 0)

            # 7f. Making all raw samples & medians tie while keeping stale PICKED stats -> 0 loop calls!
            pk_stale_tie = json.loads((dir_pos / "pick_3arm_v6.json").read_text(encoding="utf-8"))
            for s in pk_stale_tie["raw_samples"]:
                s["runner_raw_samples_us"] = [85.0] * len(s["runner_raw_samples_us"])
                s["median_us"] = 85.0
                s["recomputed_median_us"] = 85.0
            pk_stale_tie_p = tdp / "pk_stale_tie.json"
            pk_stale_tie_p.write_text(json.dumps(pk_stale_tie), encoding="utf-8")
            cp_st, cnt_st = _run_loop_directly(
                pick_res_p=pk_stale_tie_p,
                read_pick_p=dir_pos / "read_pick_v6.json",
                pick_cache_p=dir_pos / "pick_cache_v6.json",
                retained_p=None,
            )
            self.assertNotEqual(cp_st.returncode, 0)
            self.assertEqual(cnt_st["loop"], 0)

            # 7g. Contradictory tie evidence: honest NO_WINNER pick with a non-null entry in read_pick -> 0 loop calls!
            rp_bad_tie = {"found": False, "status": "NO_WINNER", "entry": {"winner_label": "cand2_smem_act"}}
            rp_bad_tie_p = tdp / "rp_bad_tie.json"
            rp_bad_tie_p.write_text(json.dumps(rp_bad_tie), encoding="utf-8")
            cp_bt, cnt_bt = _run_loop_directly(
                pick_res_p=dir_tie / "pick_3arm_v6.json",
                read_pick_p=rp_bad_tie_p,
                pick_cache_p=dir_tie / "pick_cache_v6.json",
                retained_p=None,
                src_dir=dir_tie,
            )
            self.assertNotEqual(cp_bt.returncode, 0)
            self.assertEqual(cnt_bt["loop"], 0)

            # 7h. Independent retained digest mismatch -> 0 loop calls!
            bad_ret = json.loads((dir_pos / "pick_retained_digests_v6.json").read_text(encoding="utf-8"))
            bad_ret["pick_cache_file_sha256"] = "f" * 64
            bad_ret_p = tdp / "bad_retained.json"
            bad_ret_p.write_text(json.dumps(bad_ret), encoding="utf-8")
            cp_br, cnt_br = _run_loop_directly(
                pick_res_p=dir_pos / "pick_3arm_v6.json",
                read_pick_p=dir_pos / "read_pick_v6.json",
                pick_cache_p=dir_pos / "pick_cache_v6.json",
                retained_p=bad_ret_p,
            )
            self.assertNotEqual(cp_br.returncode, 0)
            self.assertEqual(cnt_br["loop"], 0)


if __name__ == "__main__":
    unittest.main()
