"""Permanent offline CPU-only adversarial regressions for preflight v5 readiness.

Reproduces EVERY P0 and P1 finding from /tmp/xray-phase2-v4-audit-IQ0oQBHx/review.md
with paired valid controls (including an honest tied NO_WINNER pick), automated field
consistency checks, launch counters, portable synthetic fixtures (always run), and
explicit unittest.skipTest() guards for external v5 workspace integration tests.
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

from cuda_xray.dossier import build_dossier
from cuda_xray.pick import validate_slot_telemetry
from cuda_xray.profiler import (
    classify_ncu_probe_output,
    compute_app_wall_receipt_sha256,
    parse_nsys_sqlite,
    run_profile,
)

def _env_path(name: str) -> Path | None:
    val = os.environ.get(name)
    return Path(val) if val else None


V5_DIR: Path | None = _env_path("CUDA_XRAY_TEST_V5_DIR")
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


def _make_receipt(
    *,
    child_pid: int = 5050,
    external_wall_ms: float = 85.7501,
    launch_s: float = 1797225000.0,
    device_uuid: str = GPU0_UUID,
    iters: int = 3000,
) -> dict:
    rec = {
        "schema": "cuda-xray-app-wall-receipt/1",
        "ok": True,
        "run_id": "v5_test_run",
        "wrapper_pid": 99999,
        "child_pid": child_pid,
        "child_binary": "/fake/basalt_dense_window_app_v5",
        "child_binary_sha256": "c" * 64,
        "child_argv": ["/fake/basalt_dense_window_app_v5", "--device", "0", "--iters", str(iters)],
        "child_returncode": 0,
        "child_workload": "basalt_dense_window_app_v5",
        "child_iters": iters,
        "child_warmup": 3,
        "child_device_uuid": device_uuid,
        "external_launch_epoch_s": launch_s,
        "external_exit_epoch_s": launch_s + external_wall_ms / 1000.0,
        "external_wall_ms": external_wall_ms,
        "child_internal_wall_ms": external_wall_ms * 0.96,
    }
    rec["receipt_sha256"] = compute_app_wall_receipt_sha256(rec)
    return rec


def _build_sqlite(
    db_path: Path,
    *,
    pid: int = 5050,
    session_start_s: float = 1797225000.0,
    rt_start_ms: float = 5.0,
    kern_start_ms: float = 10.0,
    kern_end_ms: float = 40.0,
    rt_end_ms: float = 45.0,
    cuda_device_rows: list[tuple[int, int, int]] | None = None,
    gpu_rows: list[tuple[int, str, str]] | None = None,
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
    for r in (gpu_rows or [(0, "RTX PRO 6000", GPU0_UUID.removeprefix("GPU-")), (1, "T400", GPU1_UUID.removeprefix("GPU-"))]):
        con.execute("INSERT INTO TARGET_INFO_GPU VALUES (?,?,?)", r)
    for r in (cuda_device_rows if cuda_device_rows is not None else [(0, 0, pid)]):
        con.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (?,?,?)", r)
    con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)", (int(session_start_s * 1e9),))
    con.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)",
        (int(kern_start_ms * 1e6), int(kern_end_ms * 1e6), pid << 24),
    )
    con.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)",
        (int(rt_start_ms * 1e6), int(rt_end_ms * 1e6), pid << 24),
    )
    con.commit()
    con.close()


class TestPreflightV5_P0_1_ContainmentAndOrderIndependentMappings(unittest.TestCase):
    """P0-1: Reject disjoint receipts unconditionally, enforce +/-25ms containment, and reject conflicting GPU/CUDA mappings in any row order."""

    def test_disjoint_receipts_and_tight_containment(self) -> None:
        sess_s = 1797225000.0
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1. archived_stale: child exited at session +220 ms (390 ms wall), RT starts at +249.751 ms, kernel at +499.088 ms -> DISJOINT!
            db_arch = tdp / "archived_stale.sqlite"
            _build_sqlite(
                db_arch,
                session_start_s=sess_s,
                rt_start_ms=249.751,
                kern_start_ms=499.088,
                kern_end_ms=520.118,
                rt_end_ms=530.0,
            )
            rec_arch_stale = _make_receipt(launch_s=sess_s - 0.170, external_wall_ms=390.0)
            with self.assertRaises(ValueError) as cm1:
                parse_nsys_sqlite(db_arch, app_wall_receipt=rec_arch_stale)
            self.assertIn("disjoint", str(cm1.exception).lower())

            # 2. stale_0.3: 85.7501 ms receipt shifted 300 ms earlier -> DISJOINT!
            db_ok = tdp / "ok.sqlite"
            _build_sqlite(db_ok, session_start_s=sess_s, rt_start_ms=5.0, kern_start_ms=10.0, kern_end_ms=40.0, rt_end_ms=45.0)
            rec_stale_03 = _make_receipt(launch_s=sess_s - 0.300, external_wall_ms=85.7501)
            with self.assertRaises(ValueError) as cm2:
                parse_nsys_sqlite(db_ok, app_wall_receipt=rec_stale_03)
            self.assertIn("disjoint", str(cm2.exception).lower())

            # 3. Overlapping but exceeding +/-25ms containment (ends 60ms after receipt exit) -> REJECTED!
            db_over = tdp / "over60ms.sqlite"
            _build_sqlite(db_over, session_start_s=sess_s, rt_start_ms=5.0, kern_start_ms=10.0, kern_end_ms=40.0, rt_end_ms=146.0)
            rec_85 = _make_receipt(launch_s=sess_s, external_wall_ms=85.7501)
            with self.assertRaises(ValueError):
                parse_nsys_sqlite(db_over, app_wall_receipt=rec_85)

            # 4. Valid contained control -> PASSES!
            tl_ok = parse_nsys_sqlite(db_ok, app_wall_receipt=rec_85)
            self.assertTrue(tl_ok["provenance_bound"])
            self.assertTrue(tl_ok["app_wall_receipt_verified"])
            self.assertAlmostEqual(tl_ok["provenance_window_tolerance_s"], 0.001, places=6)
            self.assertAlmostEqual(tl_ok["provenance_launch_tolerance_s"], 0.0001, places=6)

    def test_order_independent_conflicting_gpu_and_cuda_device_mappings(self) -> None:
        sess_s = 1797225000.0
        rec = _make_receipt(launch_s=sess_s, external_wall_ms=85.7501)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Both insertion orders for conflicting (pid=5050, cudaId=0) -> gpuId 0 vs 1 MUST reject!
            for tag, rows in (
                ("dupcuda_01", [(0, 0, 5050), (1, 0, 5050)]),
                ("dupcuda_10", [(1, 0, 5050), (0, 0, 5050)]),
            ):
                db = tdp / f"{tag}.sqlite"
                _build_sqlite(db, session_start_s=sess_s, cuda_device_rows=rows)
                with self.assertRaises(ValueError, msg=f"{tag} MUST fail closed regardless of row order!"):
                    parse_nsys_sqlite(db, app_wall_receipt=rec)

            # Both insertion orders for conflicting TARGET_INFO_GPU id=0 -> GPU0 vs GPU1 MUST reject!
            for tag, grows in (
                ("dupgpu_01", [(0, "A", GPU0_UUID.removeprefix("GPU-")), (0, "B", GPU1_UUID.removeprefix("GPU-"))]),
                ("dupgpu_10", [(0, "B", GPU1_UUID.removeprefix("GPU-")), (0, "A", GPU0_UUID.removeprefix("GPU-"))]),
            ):
                db = tdp / f"{tag}.sqlite"
                _build_sqlite(db, session_start_s=sess_s, gpu_rows=grows)
                with self.assertRaises(ValueError, msg=f"{tag} MUST fail closed regardless of row order!"):
                    parse_nsys_sqlite(db, app_wall_receipt=rec)


class TestPreflightV5_P1_1_And_P1_3_SharedTelemetryAndNcuClassification(unittest.TestCase):
    """P1-1 & P1-3: Shared telemetry validator catches count/timestamp/UUID mismatch; NCU classifier never discards veto on mixed output."""

    def test_shared_telemetry_validator_rejects_count_timestamp_and_uuid_contradictions(self) -> None:
        t0 = 1797225000.0
        t1 = 1797225000.100
        s0, s1 = t0 + 0.020, t0 + 0.025
        base_slot = {
            "telemetry_device_uuid": GPU0_UUID,
            "telemetry_sample_intervals_s": [[s0, s1]],
            "telemetry_timestamps_s": [s1],
            "telemetry_sample_count": 1,
            "telemetry_samples": [{"t_req_s": s0, "t_ack_s": s1, "uuid": GPU0_UUID, "clock_sm_mhz": 2500.0, "power_w": 180.0, "temp_c": 52.0}],
            "clock_sm_mhz": 2500.0,
            "power_w": 180.0,
            "temp_c": 52.0,
        }
        errs_ok, prov_ok, derived = validate_slot_telemetry(
            base_slot, slot="s0", expected_device_uuid=GPU0_UUID,
            measurement_start_s=t0, measurement_end_s=t1, invocation_start_s=t0 - 0.005, invocation_end_s=t1 + 0.005,
            require_raw_telemetry=True,
        )
        self.assertEqual(errs_ok, [])
        self.assertTrue(prov_ok)
        self.assertEqual(derived["clock_sm_mhz"], 2500.0)

        # Control 1: telemetry_sample_count=5 vs 1 reading
        bad_cnt = dict(base_slot, telemetry_sample_count=5)
        errs_c, _, _ = validate_slot_telemetry(
            bad_cnt, slot="s0", expected_device_uuid=GPU0_UUID,
            measurement_start_s=t0, measurement_end_s=t1, invocation_start_s=t0 - 0.005, invocation_end_s=t1 + 0.005,
            require_raw_telemetry=True,
        )
        self.assertTrue(errs_c, "telemetry_sample_count=5 vs 1 reading MUST fail!")

        # Control 2: unrelated telemetry_timestamps_s inside [t0, t1] but outside [s0, s1]
        bad_ts = dict(base_slot, telemetry_timestamps_s=[t0 + 0.090])
        errs_ts, _, _ = validate_slot_telemetry(
            bad_ts, slot="s0", expected_device_uuid=GPU0_UUID,
            measurement_start_s=t0, measurement_end_s=t1, invocation_start_s=t0 - 0.005, invocation_end_s=t1 + 0.005,
            require_raw_telemetry=True,
        )
        self.assertTrue(errs_ts, "Unrelated telemetry_timestamps_s outside reading interval MUST fail!")

        # Control 3: wrong summary telemetry_device_uuid
        bad_u = dict(base_slot, telemetry_device_uuid=GPU1_UUID)
        errs_u, _, _ = validate_slot_telemetry(
            bad_u, slot="s0", expected_device_uuid=GPU0_UUID,
            measurement_start_s=t0, measurement_end_s=t1, invocation_start_s=t0 - 0.005, invocation_end_s=t1 + 0.005,
            require_raw_telemetry=True,
        )
        self.assertTrue(errs_u, "Wrong summary telemetry_device_uuid MUST fail!")

    def test_ncu_classifier_rejects_mixed_counter_denial_and_preserves_veto(self) -> None:
        veto_csv = (
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            f'"0","{MANGLED_40}","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","91.5"\n'
            f'"0","{MANGLED_40}","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","29.0"\n'
            f'"0","{MANGLED_40}","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","30.0"\n'
        )
        # 1. mixed_counter3003: warning mentioning ERR_NVGPUCTRPERM alongside valid 91.5% memory SOL CSV -> FAIL_CONTRADICTORY_OUTPUT!
        mixed = classify_ncu_probe_output(
            returncode=0,
            csv_text=veto_csv,
            stderr_text="==WARNING== Note: historical ERR_NVGPUCTRPERM observed on another node\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(mixed["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(mixed["ok_to_proceed"])

        # 2. Warning-only mention with empty CSV (no ==ERROR==, rc=0) -> FAIL_EMPTY (not PERM_DENIED!)
        warn_only = classify_ncu_probe_output(
            returncode=0,
            csv_text="",
            stderr_text="==WARNING== ERR_NVGPUCTRPERM documentation note\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(warn_only["classification"], "FAIL_EMPTY")
        self.assertFalse(warn_only["ok_to_proceed"])

        # 3. Genuine ERR_NVGPUCTRPERM denial (rc=1, ==ERROR==, empty CSV) -> PERM_DENIED!
        deny = classify_ncu_probe_output(
            returncode=1,
            csv_text="",
            stderr_text="==ERROR== ERR_NVGPUCTRPERM - The user does not have permission\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(deny["classification"], "PERM_DENIED")
        self.assertTrue(deny["ok_to_proceed"])
        self.assertFalse(deny["use_ncu_csv"])

        # 4. Pure 91.5% memory SOL CSV -> USABLE!
        ok_csv = classify_ncu_probe_output(
            returncode=0,
            csv_text=veto_csv,
            stderr_text="",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(ok_csv["classification"], "USABLE")
        self.assertTrue(ok_csv["use_ncu_csv"])


class TestPreflightV5_ExternalV5WorkspaceAllControls(unittest.TestCase):
    """External v5 workspace integration: reproduces ALL named v4-audit controls + automated parity matrix + honest tie + full mock."""

    def test_v5_all_named_controls_ties_and_positive_mock_orchestration(self) -> None:
        if V5_DIR is None:
            self.skipTest("CUDA_XRAY_TEST_V5_DIR not set; external v5 workspace unavailable")
        orig_script = V5_DIR / "run_qualified_phase2_gpu0_v5.sh"
        loop_script = V5_DIR / "scripts" / "run_synthetic_loop_v5.py"
        verifier = V5_DIR / "scripts" / "verify_phase2_evidence_v5.py"
        if not (orig_script.is_file() and loop_script.is_file() and verifier.is_file()):
            self.skipTest(f"External v5 workspace unavailable: {V5_DIR}")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Isolated temp copy adapting legacy ambiguous --chip key without touching archived v5 bundle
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

            mock_smi = tdp / "mock_nvidia_smi.py"
            mock_smi.write_text(
                "#!/usr/bin/env python3\nimport sys\n"
                "if any('compute-apps' in a for a in sys.argv): sys.exit(0)\n"
                "print('index, name, uuid, utilization.gpu [%], memory.used [MiB], temperature.gpu, clocks.current.sm [MHz]')\n"
                f"print('0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {GPU0_UUID}, 0, 120, 40, 210')\n",
                encoding="utf-8",
            )
            mock_smi.chmod(0o755)

            mock_workload = tdp / "mock_workload.py"
            mock_workload.write_text(
                "#!/usr/bin/env python3\nimport hashlib, json, os, sys, time\n"
                "iters = int(sys.argv[sys.argv.index('--iters') + 1])\n"
                "warmup = int(sys.argv[sys.argv.index('--warmup') + 1])\n"
                "run_id = sys.argv[sys.argv.index('--run-id') + 1]\n"
                "exp_u = sys.argv[sys.argv.index('--expected-uuid') + 1]\n"
                "t0 = time.monotonic(); e0 = time.time(); time.sleep(0.06)\n"
                "ms = (time.monotonic() - t0) * 1000.0; e1 = time.time()\n"
                "sha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "print(json.dumps({'ok':True,'workload':'basalt_dense_window_app_v5','run_id':run_id,'expected_uuid':exp_u,'pid':os.getpid(),"
                "'binary_sha256':sha,'argv':sys.argv,'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition',"
                f"'device_index':0,'device_uuid':'{GPU0_UUID}','sm_arch':'sm_120a','iters':iters,'warmup':warmup,"
                "'whole_process_wall_ms':ms,'wall_start_epoch_s':e0,'wall_end_epoch_s':e1}))\n",
                encoding="utf-8",
            )
            mock_workload.chmod(0o755)

            mock_nsys = tdp / "mock_nsys.py"
            mock_nsys.write_text(
                f"#!/usr/bin/env python3\nimport json, sqlite3, subprocess, sys, time\n"
                f"COUNTS = '{counts_p}'\n"
                "def bump(k): d=json.loads(open(COUNTS).read()); d[k]+=1; open(COUNTS,'w').write(json.dumps(d))\n"
                "sub = sys.argv[1]\n"
                "if sub == 'profile':\n"
                "    bump('nsys'); out_base = sys.argv[sys.argv.index('-o') + 1]; idx = sys.argv.index('python3')\n"
                "    t_sess = time.time(); rc = subprocess.run(sys.argv[idx:], check=False).returncode\n"
                "    if rc != 0: sys.exit(rc)\n"
                "    rec = json.loads(open(sys.argv[sys.argv.index('--receipt-out') + 1]).read())\n"
                "    open(out_base + '.nsys-rep', 'w').write(json.dumps({'pid': rec['child_pid'], 't_sess': t_sess, 't_launch': float(rec['external_launch_epoch_s']), 'calls': int(rec['child_iters']) + int(rec['child_warmup'])}))\n"
                "    sys.exit(0)\n"
                "if sub == 'export':\n"
                "    out_sq = sys.argv[sys.argv.index('-o') + 1]; rep = json.loads(open(sys.argv[-1]).read())\n"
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
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)', (cur_ns, cur_ns + 500_000, gp)); cur_ns += 600_000\n"
                "    for _ in range(calls):\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,1280,1,1,32,4,1,0,0,72,NULL)', (cur_ns, cur_ns + 300_000, gp)); cur_ns += 400_000\n"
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
                "    sys.stderr.write('==ERROR== ERR_NVGPUCTRPERM - Permission denied\\n'); sys.exit(1)\n"
                "if mode == 'mixed_counter3003':\n"
                "    sys.stderr.write('==WARNING== Historical ERR_NVGPUCTRPERM note\\n')\n"
                "    print('\"ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"')\n"
                f"    print('\"0\",\"{MANGLED_40}\",\"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"91.5\"')\n"
                f"    print('\"0\",\"{MANGLED_40}\",\"gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"29.0\"')\n"
                f"    print('\"0\",\"{MANGLED_40}\",\"sm__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"30.0\"')\n"
                "    sys.exit(0)\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            mock_ncu.chmod(0o755)

            tb = json.loads((V5_DIR / "specs" / "tensor_binding_v5.json").read_text(encoding="utf-8"))
            q8_sha = hashlib.sha256(b"mock_q8_v5").hexdigest()
            in_dig = hashlib.sha256(f"{tb['weights_sha256']}:{tb['prequant_x_sha256']}:{q8_sha}".encode()).hexdigest()

            mock_runner = tdp / "mock_runner.py"
            mock_runner.write_text(
                f"#!/usr/bin/env python3\nimport hashlib, json, os, sys, time\n"
                f"COUNTS = '{counts_p}'\nTB = {tb!r}\nQ8 = {q8_sha!r}\nIND = {in_dig!r}\n"
                "def bump(k): d=json.loads(open(COUNTS).read()); d[k]+=1; open(COUNTS,'w').write(json.dumps(d))\n"
                "def g(f, d=''): return sys.argv[sys.argv.index(f)+1] if f in sys.argv else d\n"
                "mode, var = g('--mode'), g('--variant', 'base')\n"
                "bsha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "th = {'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "      'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'],\n"
                "      'quantized_xq_sha256': Q8, 'input_digest_sha256': IND}\n"
                "if mode == 'diff':\n"
                "    bump('diff'); n, nc, cb = int(g('--n')), int(g('--ncols', '8')), int(g('--canary-bytes', '256'))\n"
                "    outf = g('--output-file'); buf = bytearray(open(outf, 'rb').read())\n"
                "    for i in range(n * nc): buf[cb + 4*i : cb + 4*(i+1)] = b'\\x00\\x00\\x80\\x3f'\n"
                "    open(outf, 'wb').write(bytes(buf))\n"
                "    print(json.dumps({'ok':True,'mode':'diff','variant':var,'binary_sha256':bsha,'sm_arch':'sm_120a',\n"
                f"      'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':'{GPU0_UUID}',\n"
                "      'dtype':'f32','n':n*nc,'output_elements':n*nc,'inputs_immutable':True, **th})); sys.exit(0)\n"
                "if mode == 'guarded-tail-parity':\n"
                "    bump('parity'); fault = os.environ.get('MOCK_PARITY_FAULT', '')\n"
                "    cases = []\n"
                "    for no in (37, 38, 39, 17408):\n"
                "        for nc in (1, 3, 5, 7, 8, 9, 11, 16):\n"
                "            is_dep = (no == 17408 and nc == 8)\n"
                "            exp_p = ('tail_fallback_only' if nc < 8 else ('exact8_reg64' if var == 'cand1_reg64' else 'exact8_smem_act') + ('+tail_fallback' if nc % 8 else ''))\n"
                "            oe = 1 if (fault == 'wrong_pay' and is_dep and var == 'cand1_reg64') else (no * nc)\n"
                "            bp = 'exact8_reg64' if (fault == 'wrong_dis' and is_dep and var == 'cand1_reg64') else 'basalt_iq_mmvq_base'\n"
                "            cases.append({'n_out':no,'ncols':nc,'base_path':bp,'cand_path':exp_p,'expected_cand_path':exp_p,\n"
                "                          'out_elems':oe,'is_deployment_shape':is_dep,'lead_canary_ok':True,'trail_canary_ok':True,\n"
                "                          'inputs_immutable':True,'poison_remaining':0,'dual_poison_and_canaries_ok':True,'bit_diffs':0,'max_abs_err':0.0,'ok':True})\n"
                "    print(json.dumps({'ok':True,'mode':'guarded-tail-parity','variant':var,'binary_sha256':bsha,\n"
                f"      'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':'{GPU0_UUID}',\n"
                "      'n_in':5120,'canary_bytes':256,'cases_total':32,'cases_passed':32,\n"
                "      'cases':cases,'deployment_tensor_hashes':th,'total_bit_diffs':0,'total_guard_failures':0})); sys.exit(0)\n"
                "if mode == 'bench':\n"
                "    bump('bench'); t0 = time.time(); time.sleep(0.004); t1 = time.time()\n"
                "    tie = os.environ.get('MOCK_TIE_PICK', '0') == '1'\n"
                "    med = 100.0 if tie else {'base': 100.0, 'cand1_reg64': 92.0, 'cand2_smem_act': 85.0}[var]\n"
                "    it = int(g('--iters', '10')); w = int(g('--warmup', '2')); fm = int(g('--l2-flush-mib', '256'))\n"
                "    print(json.dumps({'ok':True,'mode':'bench','variant':var,'binary_sha256':bsha,'sm_arch':'sm_120a',\n"
                f"      'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':'{GPU0_UUID}',\n"
                "      'n':17408,'output_elements':17408*8,'dtype':'f32','warmup':w,'warmup_executed':80,'prewarm_iters_executed':80,'iters':it,\n"
                "      'slot':g('--slot'),'run_nonce':g('--run-nonce'),'l2_cache_bytes':128*1024*1024,'l2_flushed_bytes':fm*1024*1024,\n"
                "      'measurement_start_s':t0,'measurement_end_s':t1,'median_us':med,'raw_samples_us':[med]*it, **th})); sys.exit(0)\n"
                "if mode == 'synthetic-loop':\n"
                "    bump('loop'); fault = os.environ.get('MOCK_LOOP_FAULT', '')\n"
                "    t0 = time.time(); time.sleep(0.020); t1 = time.time()\n"
                "    meas_ms = (t1 - t0) * 1000.0\n"
                "    nl, es = int(g('--n-layers','4')), int(g('--e2e-steps','64'))\n"
                "    projs = nl * es\n"
                "    wall = 3000.0 if fault == 'bad_time' else meas_ms\n"
                "    ppu = 0.1 if fault == 'bad_time' else (wall * 1000.0 / projs)\n"
                "    dpath = 'tail_fallback_only' if fault == 'loop_shape' else {'base':'basalt_iq_mmvq_base','cand1_reg64':'exact8_reg64','cand2_smem_act':'exact8_smem_act'}[var]\n"
                "    n_out = 999 if fault == 'loop_shape_dim' else 17408\n"
                "    flushed = True if fault == 'loop_flag' else False\n"
                "    print(json.dumps({'ok':True,'mode':'synthetic-loop',\n"
                "      'benchmark_scope':'isolated_synthetic_multilayer_loop_4x47.81MiB_191.25MiB_not_cold_l2_not_serving',\n"
                "      'l2_flush_executed':flushed,'sync_before_t0':True,'sync_after_t1':True,\n"
                "      'slot':g('--slot'),'run_nonce':g('--run-nonce'),'variant':var,'dispatch_path':dpath,\n"
                "      'binary_sha256':bsha,'diff_receipt_sha256':g('--diff-receipt-sha256'),'manifest_sha256':g('--manifest-sha256'),\n"
                "      'seed':1337,'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,\n"
                f"      'device_uuid':'{GPU0_UUID}','sm_arch':'sm_120a','n_out':n_out,'n_in':5120,'ncols':8,\n"
                "      'n_layers':nl,'e2e_steps':es,'total_projections':projs,'total_weight_bytes':TB['weights_bytes']*nl,\n"
                "      'measurement_start_s':t0,'measurement_end_s':t1,'total_wall_ms':wall,'per_projection_us':ppu, **th})); sys.exit(0)\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            mock_runner.chmod(0o755)

            mock_adapter = tdp / "mock_adapter.py"
            mock_adapter.write_text(
                f"#!/usr/bin/env python3\nimport json, os, subprocess, sys\n"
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
                "fault = os.environ.get('MOCK_LOOP_FAULT', '')\n"
                "out.update({\n"
                f"  'telemetry_device_uuid': '{GPU1_UUID}' if fault == 'loop_count_uuid' else out['device_uuid'],\n"
                "  'telemetry_sample_intervals_s': [[smp[0]['t_req_s'], smp[0]['t_ack_s']]],\n"
                "  'telemetry_timestamps_s': [round(t1 - 0.0005, 6)] if fault == 'loop_count_ts' else [smp[0]['t_ack_s']],\n"
                "  'telemetry_samples': smp,\n"
                "  'telemetry_sample_count': 5 if fault == 'loop_count' else 1,\n"
                "  'clock_sm_mhz': 2500.0, 'power_w': 180.0, 'temp_c': 52.0,\n"
                "})\n"
                "print(json.dumps(out))\n",
                encoding="utf-8",
            )
            mock_adapter.chmod(0o755)

            spec_obj = json.loads((V5_DIR / "specs" / "spec_3arm_v5.json").read_text(encoding="utf-8"))
            for v in spec_obj["variants"]:
                v["binary"] = str(mock_runner)
                v["diff_cmd"][0] = str(mock_runner)
                v["bench_cmd"][1] = str(mock_adapter)
                for idx_tok, tok in enumerate(v["bench_cmd"]):
                    if tok == "300":
                        v["bench_cmd"][idx_tok] = "10"
            spec_p = tdp / "mock_spec_v5.json"
            spec_p.write_text(json.dumps(spec_obj, indent=2), encoding="utf-8")

            base_env = dict(os.environ)
            base_env.pop("CUDA_VISIBLE_DEVICES", None)
            base_env.pop("CUDA_DEVICE_ORDER", None)
            base_env.update({
                "MOCK_MODE": "1",
                "PREP_DIR": str(V5_DIR),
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

            # --- P0-2 Controls: wrong_pay & wrong_dis MUST refuse BEFORE pick with 0 bench & 0 loop launches! ---
            for pf in ("wrong_pay", "wrong_dis"):
                _reset_counts()
                rdir = tdp / f"run_{pf}"
                p = subprocess.run(["bash", str(script)], env=dict(base_env, MOCK_PARITY_FAULT=pf, RUN_DIR=str(rdir)), capture_output=True, text=True, check=False)
                self.assertNotEqual(p.returncode, 0, f"{pf} MUST fail before pick!")
                c = _read_counts()
                self.assertEqual(c["bench"], 0, f"{pf} ran {c['bench']} bench slots!")
                self.assertEqual(c["loop"], 0, f"{pf} ran {c['loop']} loop slots!")
                self.assertFalse((rdir / "pick_cache_v5.json").exists())

            # --- P1-3 Control: mixed_counter3003 MUST fail closed at NCU probe (0 diff/bench launches, never discards veto)! ---
            _reset_counts()
            r_mix = tdp / "run_mixed_counter"
            p_mix = subprocess.run(["bash", str(script)], env=dict(base_env, MOCK_NCU_MODE="mixed_counter3003", RUN_DIR=str(r_mix)), capture_output=True, text=True, check=False)
            self.assertNotEqual(p_mix.returncode, 0, "mixed_counter3003 MUST fail closed!")
            self.assertEqual((r_mix / "ncu_probe_class.txt").read_text().strip(), "FAIL_CONTRADICTORY_OUTPUT")
            self.assertEqual(_read_counts()["diff"], 0)

            # --- POSITIVE Control 1: Full PICKED mock orchestration ---
            _reset_counts()
            run_pos = tdp / "run_pos_v5"
            p_pos = subprocess.run(["bash", str(script)], env=dict(base_env, RUN_DIR=str(run_pos)), capture_output=True, text=True, check=False)
            self.assertEqual(p_pos.returncode, 0, f"Positive v5 mock failed:\nSTDOUT:\n{p_pos.stdout}\nSTDERR:\n{p_pos.stderr}")
            self.assertTrue((run_pos / "POST_RUN_MANIFEST.sha256").is_file())
            self.assertEqual(json.loads((run_pos / "pick_3arm_v5.json").read_text())["status"], "PICKED")
            self.assertTrue(json.loads((run_pos / "synthetic_loop_abccba_v5.json").read_text())["ok"])

            # --- POSITIVE Control 2: Honest tied NO_WINNER pick (no winner, no cache, valid schedule -> loop completes!) ---
            _reset_counts()
            run_tie = tdp / "run_tie_v5"
            p_tie = subprocess.run(["bash", str(script)], env=dict(base_env, MOCK_TIE_PICK="1", RUN_DIR=str(run_tie)), capture_output=True, text=True, check=False)
            self.assertEqual(p_tie.returncode, 0, f"Honest tie v5 mock failed:\nSTDOUT:\n{p_tie.stdout}\nSTDERR:\n{p_tie.stderr}")
            pk_tie = json.loads((run_tie / "pick_3arm_v5.json").read_text())
            self.assertEqual(pk_tie["status"], "NO_WINNER")
            self.assertIsNone(pk_tie["winner_label"])
            self.assertFalse(pk_tie["cache_written"])
            self.assertFalse((run_tie / "pick_cache_v5.json").exists())

            # --- Loop & Pick Completeness + Automated Parity Field Matrix ---
            good_rec_p = run_pos / "diff_receipt_v5.json"
            good_pk_p = run_pos / "pick_3arm_v5.json"
            good_rp_p = run_pos / "read_pick_v5.json"
            good_cache_p = run_pos / "pick_cache_v5.json"
            par1_p = run_pos / "guarded_tail_parity_cand1_reg64_v5.json"
            par2_p = run_pos / "guarded_tail_parity_cand2_smem_act_v5.json"

            def _run_loop(*, par_paths: list[Path] | None = None, pk_path: Path = good_pk_p, extra_env: dict[str, str] | None = None, out_name: str) -> tuple[int, dict, int]:
                _reset_counts()
                out_p = tdp / out_name
                ev = dict(os.environ, **(extra_env or {}))
                ev["PYTHONPATH"] = str(SRC) + (os.pathsep + ev["PYTHONPATH"] if ev.get("PYTHONPATH") else "")
                cmd = [
                    sys.executable, str(loop_script),
                    "--prep-dir", str(V5_DIR), "--skip-manifest",
                    "--spec", str(spec_p),
                    "--diff-receipt", str(good_rec_p),
                    "--pick-result", str(pk_path),
                    "--read-pick", str(good_rp_p),
                    "--pick-cache", str(good_cache_p),
                    "--expected-pick-rounds", "2",
                    "--expected-pick-warmup", "2",
                    "--tensor-binding", str(V5_DIR / "specs" / "tensor_binding_v5.json"),
                    "--adapter-cmd", str(mock_adapter),
                    "--runner-bin", str(mock_runner),
                    "--expected-uuid", GPU0_UUID,
                    "--input-a", str(V5_DIR / "inputs" / "deployment_input_a.bin"),
                    "--input-b", str(V5_DIR / "inputs" / "deployment_input_b.bin"),
                    "--rounds", "2", "--n-layers", "4", "--e2e-steps", "64", "--device", "0",
                    "--out", str(out_p),
                ]
                for pp in (par_paths or [par1_p, par2_p]):
                    cmd.extend(["--parity-report", str(pp)])
                proc = subprocess.run(cmd, env=ev, capture_output=True, text=True, check=False)
                return proc.returncode, json.loads(out_p.read_text(encoding="utf-8")), _read_counts()["loop"]

            # Automated parity field consistency checks (EVERY field mutation MUST block with 0 loop launches!)
            par1_orig = json.loads(par1_p.read_text(encoding="utf-8"))
            dep_idx = [i for i, c in enumerate(par1_orig["cases"]) if c["n_out"] == 17408 and c["ncols"] == 8][0]
            parity_mutations = [
                ("mut_n_in", lambda d: d.__setitem__("n_in", 4096)),
                ("mut_canary", lambda d: d.__setitem__("canary_bytes", 128)),
                ("mut_dev_idx", lambda d: d.__setitem__("device_index", 1)),
                ("mut_dev_name", lambda d: d.__setitem__("device", "Wrong GPU")),
                ("mut_dep_flag", lambda d: d["cases"][dep_idx].__setitem__("is_deployment_shape", False)),
                ("mut_nondep_flag", lambda d: d["cases"][0].__setitem__("is_deployment_shape", True)),
                ("mut_out_elems", lambda d: d["cases"][dep_idx].__setitem__("out_elems", 1)),
                ("mut_base_path", lambda d: d["cases"][dep_idx].__setitem__("base_path", "exact8_reg64")),
                ("mut_lead_canary", lambda d: d["cases"][0].__setitem__("lead_canary_ok", False)),
                ("mut_immut", lambda d: d["cases"][0].__setitem__("inputs_immutable", False)),
            ]
            for mname, mfn in parity_mutations:
                mut = json.loads(json.dumps(par1_orig))
                mfn(mut)
                mp = tdp / f"{mname}.json"
                mp.write_text(json.dumps(mut), encoding="utf-8")
                rc, _, cnt = _run_loop(par_paths=[mp, par2_p], out_name=f"{mname}_out.json")
                self.assertNotEqual(rc, 0, f"Parity mutation {mname} MUST be refused!")
                self.assertEqual(cnt, 0, f"Parity mutation {mname} ran {cnt} loop slots!")

            # P1-2 Controls: shortpick, winnerdisagreement, duplicate slot nonce -> ALL 0 loop launches!
            pk_orig = json.loads(good_pk_p.read_text(encoding="utf-8"))
            sp_mut = json.loads(json.dumps(pk_orig))
            sp_mut["warmup_runs"] = sp_mut["warmup_runs"][:1]
            sp_mut["raw_samples"] = sp_mut["raw_samples"][:1]
            sp_p = tdp / "shortpick.json"
            sp_p.write_text(json.dumps(sp_mut), encoding="utf-8")
            rc, _, cnt = _run_loop(pk_path=sp_p, out_name="shortpick_out.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"shortpick ran {cnt} loop slots!")

            wd_mut = json.loads(json.dumps(pk_orig))
            wd_mut["status"] = "NO_WINNER"
            wd_p = tdp / "winnerdisagreement.json"
            wd_p.write_text(json.dumps(wd_mut), encoding="utf-8")
            rc, _, cnt = _run_loop(pk_path=wd_p, out_name="winnerdisagreement_out.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"winnerdisagreement ran {cnt} loop slots!")

            dn_mut = json.loads(json.dumps(pk_orig))
            dn_mut["raw_samples"][1]["run_nonce"] = dn_mut["raw_samples"][0]["run_nonce"]
            dn_p = tdp / "dupnonce.json"
            dn_p.write_text(json.dumps(dn_mut), encoding="utf-8")
            rc, _, cnt = _run_loop(pk_path=dn_p, out_name="dupnonce_out.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(cnt, 0, f"dupnonce ran {cnt} loop slots!")

            # P1-1 Loop Controls: bad_time, loop_shape, loop_shape_dim, loop_flag, loop_count, loop_count_ts, loop_count_uuid -> refuse on slot 1!
            for lfault in ("bad_time", "loop_shape", "loop_shape_dim", "loop_flag", "loop_count", "loop_count_ts", "loop_count_uuid"):
                rc, obj, cnt = _run_loop(extra_env={"MOCK_LOOP_FAULT": lfault}, out_name=f"{lfault}_out.json")
                self.assertNotEqual(rc, 0, f"Loop fault {lfault} MUST refuse!")
                self.assertFalse(obj["ok"])
                self.assertEqual(cnt, 1, f"Loop fault {lfault} should stop on slot 1, ran {cnt}")


if __name__ == "__main__":
    unittest.main()
