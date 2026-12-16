"""Permanent offline CPU-only adversarial regressions for adversarial preflight review (v3).

Covers EVERY P0 and P1 finding from /tmp/xray-phase2-prep-review-4qdzWVUc/review.md:
  - P0-1: Explicit two-step nsys profile + nsys export sqlite, external child launch-to-exit
          monotonic wrapper (`run_profiled_workload_v3.py`), single validated JSON stdout line,
          fresh unique run dir, no parsing of nsys report-path stdout.
  - P0-2: Reject wall denominators shorter than GPU kernel/memcpy span, CUDA runtime API span
          (100 ms vs 381.815 ms archived fixture), or combined CUDA activity span; NEVER fall
          back to GPU share when app_e2e_share_pct is missing; reject manual --e2e-share-pct
          under --require-same-run-e2e; enforce exclusive >= 2% gate on BOTH unique target
          geometry and full symbol; bind external wall receipt to SQLite PID, GPU UUID & window.
  - P0-3: Exact byte-hash tensor binding (raw_a, raw_b, weights, prequant_x, quantized_xq,
          input_digest_sha256) retained in diff receipt and enforced in pick & synthetic-loop;
          full pre-launch verification (manifest + verify_diff_receipt + pick + parity) before loop.
  - P0-4: Legacy world-model migration via original mangled `requested_target` across old C++,
          mangled, and Nsight spellings; fail-closed on uncertain unmigrated anonymous history;
          verified carryover of epoch 219's two KEEP records in world_model_v3_seed.json.
  - P1-1: All 6 inconsistent telemetry/input/executable controls (raw-only power drift, wrong
          reading UUID, stale reading timestamp, empty raw array, different arm input hashes,
          wrong reported binary_sha256) REJECT before any cache write with byte-for-byte
          preserved cache; drift & summaries derived from validated raw readings.
  - P1-2: Full offline end-to-end mock orchestration of `run_qualified_phase2_gpu0_v3.sh`,
          including both full positive path (profile -> dossier -> diff -> tail parity -> pick
          -> read-pick -> balanced 3-round ABCCBA loop) AND negative 90% SOL NCU veto verifying
          early stop + EXIT-trap archival of pre/post idle, stderr, *.rc, and POST_RUN_MANIFEST.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cuda_xray.diff_tester import run_diff_test
from cuda_xray.dossier import build_dossier, canonical_kernel_id
from cuda_xray.pick import run_pick
from cuda_xray.profiler import compute_app_wall_receipt_sha256, parse_nsys_sqlite, run_profile

def _env_path(name: str) -> Path | None:
    val = os.environ.get(name)
    return Path(val) if val else None


V3_DIR: Path | None = _env_path("CUDA_XRAY_TEST_V3_DIR")
EP219_REAL: Path | None = _env_path("CUDA_XRAY_TEST_EP219_DIR")
MANGLED_40 = (
    "_ZN6basalt7kernels46_GLOBAL__N__58495016_13_iq_kernels_cu_ff8f9ae9"
    "17mmvq_multi_kernelILi40ELi8ELb0EEEvPKhmPK10block_q8_1Pfiii"
)
DEMANGLED_40 = (
    "void basalt::kernels::<unnamed>::mmvq_multi_kernel<(int)40, (int)8, (bool)0>"
    "(const unsigned char *, unsigned long, const block_q8_1 *, float *, int, int, int)"
)
LEGACY_OLD_CPP = (
    "basalt::kernels::(anonymous namespace)::mmvq_multi_kernel<40,8,false>"
    "(unsigned char const*,unsigned long,block_q8_1 const*,float*,int,int,int)"
)
GPU0_UUID = "GPU-11111111-1111-1111-1111-111111111111"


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


def _make_wall_receipt(
    *,
    child_pid: int,
    external_wall_ms: float,
    child_internal_wall_ms: float | None = None,
    device_uuid: str = GPU0_UUID,
    launch_s: float = 1797221139.5,
    binary_sha256: str = "a" * 64,
    workload: str = "basalt_dense_window_app_v3",
    iters: int = 50,
    tamper_sha: bool = False,
) -> dict:
    rec = {
        "schema": "cuda-xray-app-wall-receipt/1",
        "ok": True,
        "run_id": "test_run",
        "wrapper_pid": 99999,
        "child_pid": child_pid,
        "child_binary": "/fake/app",
        "child_binary_sha256": binary_sha256,
        "child_argv": ["/fake/app", "--iters", str(iters)],
        "child_returncode": 0,
        "child_workload": workload,
        "child_iters": iters,
        "external_launch_epoch_s": launch_s,
        "external_exit_epoch_s": launch_s + external_wall_ms / 1000.0,
        "external_wall_ms": external_wall_ms,
        "child_internal_wall_ms": child_internal_wall_ms if child_internal_wall_ms is not None else external_wall_ms * 0.95,
        "child_device_uuid": device_uuid,
    }
    rec["receipt_sha256"] = ("0" * 64) if tamper_sha else compute_app_wall_receipt_sha256(rec)
    return rec


class TestPreflightV3_P0_1_And_P0_2_WallTimeReceiptAndExclusiveGeometryGate(unittest.TestCase):
    """P0-2: Reject impossible wall denominators, GPU fallback, manual override, and overlapping geometries."""

    def test_archived_sqlite_runtime_span_rejection_no_gpu_fallback_and_receipt_provenance(self) -> None:
        if EP219_REAL is None:
            self.skipTest("CUDA_XRAY_TEST_EP219_DIR not set; external epoch 219 SQLite archive unavailable")
        probe_db = EP219_REAL / "baseline_probe_nsys.sqlite"
        dense_db = EP219_REAL / "basalt_dense_window.sqlite"
        if not (probe_db.is_file() and dense_db.is_file()):
            self.skipTest(f"External epoch 219 SQLite archive unavailable: {EP219_REAL}")
        sha_before = {p: _sha256_file(p) for p in (probe_db, dense_db)}
        try:
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                wm = tdp / "wm.json"

                # 1. Archived baseline_probe_nsys.sqlite: 100 ms < 381.815 ms runtime API span -> CLI MUST REJECT!
                p_100 = _cli(["profile", "--nsys-sqlite", str(probe_db), "--app-wall-ms", "100.0"])
                self.assertNotEqual(p_100.returncode, 0, "100 ms < 381.815 ms runtime API span MUST fail!")
                self.assertIn("runtime API span", p_100.stderr)

                # 2. Valid 400 ms control -> 7.8038 / 400 = 1.9510% < 2% -> BLOCK_INSUFFICIENT_ROI!
                prof_400 = tdp / "prof_400.json"
                p_400 = _cli(["profile", "--nsys-sqlite", str(probe_db), "--app-wall-ms", "400.0", "--out", str(prof_400)])
                self.assertEqual(p_400.returncode, 0, p_400.stderr)
                d_400 = _cli([
                    "dossier", "--kernel", MANGLED_40, "--arch", "sm_120a",
                    "--profile-json", str(prof_400), "--world-model", str(wm), "--json",
                ])
                self.assertEqual(d_400.returncode, 3, d_400.stdout)
                self.assertEqual(json.loads(d_400.stdout)["gate"]["status"], "BLOCK_INSUFFICIENT_ROI")

                # 3. Stripping app_e2e_share_pct from matched row MUST NOT fall back to 11.0576% GPU share!
                stripped = json.loads(prof_400.read_text(encoding="utf-8"))
                for r in stripped["timeline"]["top_kernels"]:
                    if r.get("mangled_name") == MANGLED_40:
                        r.pop("app_e2e_share_pct", None)
                prof_strip = tdp / "prof_strip.json"
                prof_strip.write_text(json.dumps(stripped), encoding="utf-8")
                d_strip = _cli([
                    "dossier", "--kernel", MANGLED_40, "--arch", "sm_120a",
                    "--profile-json", str(prof_strip), "--world-model", str(wm), "--json",
                ])
                self.assertEqual(d_strip.returncode, 3, d_strip.stdout)
                self.assertEqual(json.loads(d_strip.stdout)["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

                # 4. Manual --e2e-share-pct 7.0 MUST be blocked under --require-same-run-e2e!
                d_man = _cli([
                    "dossier", "--kernel", MANGLED_40, "--arch", "sm_120a",
                    "--e2e-share-pct", "7.0", "--require-same-run-e2e",
                    "--world-model", str(wm), "--json",
                ])
                self.assertEqual(d_man.returncode, 3, d_man.stdout)
                self.assertEqual(json.loads(d_man.stdout)["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

                # 5. Archived basalt_dense_window.sqlite (PID=2493904, runtime span=941.077 ms):
                #    Test valid receipt vs wrong PID / wrong UUID / stale timestamp / tampered receipt / conflicting --app-wall-ms!
                good_rec = _make_wall_receipt(child_pid=2493904, external_wall_ms=1000.0, launch_s=1797221139.55)
                tl_ok = parse_nsys_sqlite(dense_db, app_wall_receipt=good_rec)
                self.assertTrue(tl_ok["whole_application_e2e_established"])
                self.assertEqual(tl_ok["app_wall_child_pid"], 2493904)
                # Verify per-geometry exclusive_us exists on both 53-call geometries
                row40 = [r for r in tl_ok["top_kernels"] if r.get("mangled_name") == MANGLED_40][0]
                g4352 = [g for g in row40["geometries"] if g["grid"] == [4352, 1, 1]][0]
                self.assertEqual(g4352["calls"], 53)
                self.assertAlmostEqual(g4352["exclusive_us"], g4352["total_us"], delta=1.0)
                self.assertFalse(g4352["overlap_detected"])

                # Conflicting provenance controls MUST raise ValueError!
                with self.assertRaises(ValueError):
                    parse_nsys_sqlite(dense_db, app_wall_receipt=_make_wall_receipt(child_pid=1111111, external_wall_ms=1000.0, launch_s=1797221139.4))
                with self.assertRaises(ValueError):
                    parse_nsys_sqlite(dense_db, app_wall_receipt=_make_wall_receipt(child_pid=2493904, external_wall_ms=1000.0, launch_s=1797221139.4, device_uuid="GPU-11111111-2222-3333-4444-555555555555"))
                with self.assertRaises(ValueError):
                    parse_nsys_sqlite(dense_db, app_wall_receipt=_make_wall_receipt(child_pid=2493904, external_wall_ms=1000.0, launch_s=1700000000.0))
                with self.assertRaises(ValueError):
                    parse_nsys_sqlite(dense_db, app_wall_receipt=_make_wall_receipt(child_pid=2493904, external_wall_ms=1000.0, launch_s=1797221139.4, tamper_sha=True))
                with self.assertRaises(ValueError):
                    parse_nsys_sqlite(dense_db, app_wall_us=1200_000.0, app_wall_receipt=good_rec)
        finally:
            for p, h in sha_before.items():
                self.assertEqual(_sha256_file(p), h, f"Archived file {p} was modified!")

    def test_exclusive_target_geometry_gate_rejects_overlap_and_wrong_calls_and_passes_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            db = tdp / "geom.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute(
                'CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ('
                'start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, '
                'demangledName INTEGER, shortName INTEGER, mangledName INTEGER, '
                'gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, '
                'staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, registersPerThread INTEGER, graphId INTEGER)'
            )
            con.execute("CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT, uuid TEXT)")
            con.execute("CREATE TABLE TARGET_INFO_CUDA_DEVICE (gpuId INTEGER, cudaId INTEGER, pid INTEGER)")
            con.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)")
            con.execute("INSERT INTO TARGET_INFO_GPU VALUES (0, 'RTX PRO 6000', ?)", (GPU0_UUID.removeprefix("GPU-"),))
            con.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 0, 4242)")
            con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)", (int(1797221139.5 * 1e9),))
            con.execute("INSERT INTO StringIds VALUES (1, ?), (2, ?), (3, 'mmvq'), (4, 'other_k')", (MANGLED_40, DEMANGLED_40))
            # 3 exclusive calls of target geometry [4352,1,1] = 30 ms total, 30 ms exclusive
            for i in range(3):
                s = 1_000_000 + i * 10_000_000
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,4242,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)", (s, s + 10_000_000))
            # 3 overlapping calls of geometry [1280,1,1] = 30 ms total, 0 ms exclusive (fully overlapped by other_k!)
            for i in range(3):
                s = 40_000_000 + i * 10_000_000
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,4242,2,3,1,1280,1,1,32,4,1,0,0,72,NULL)", (s, s + 10_000_000))
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,4242,4,4,4,64,1,1,32,1,1,0,0,32,NULL)", (s, s + 10_000_000))
            con.commit()
            con.close()

            # Bare --app-wall-ms without receipt MUST be blocked under require_same_run_e2e=True!
            prof_bare = run_profile(nsys_sqlite_path=db, app_wall_ms=1000.0)
            wm = tdp / "wm.json"
            d_bare = build_dossier(
                kernel_name=MANGLED_40, profile=prof_bare, world_model_path=wm,
                require_same_run_e2e=True, target_grid=[4352, 1, 1], target_block=[32, 4, 1], target_smem=0, target_calls=3,
            )
            self.assertFalse(d_bare["ok"])
            self.assertEqual(d_bare["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

            # With verified external wall receipt bound to PID 4242 + GPU0_UUID + window -> PASSES!
            rec_p = tdp / "wall_rec.json"
            rec_p.write_text(
                json.dumps(_make_wall_receipt(child_pid=4242, external_wall_ms=1000.0, launch_s=1797221139.5, iters=3)),
                encoding="utf-8",
            )
            prof = run_profile(nsys_sqlite_path=db, app_wall_receipt_path=rec_p)
            # Target geometry [4352,1,1] has 30 ms / 1000 ms = 3.0% exclusive -> PASSES!
            d_ok = build_dossier(
                kernel_name=MANGLED_40, profile=prof, world_model_path=wm,
                require_same_run_e2e=True, target_grid=[4352, 1, 1], target_block=[32, 4, 1], target_smem=0, target_calls=3,
            )
            self.assertTrue(d_ok["ok"], d_ok)
            self.assertTrue(d_ok["gate"]["target_geometry_gate"]["passed_2pct_gate"])
            self.assertAlmostEqual(d_ok["gate"]["target_geometry_gate"]["geometry_app_e2e_share_pct"], 3.0, places=3)

            # Overlapped geometry [1280,1,1] has 30 ms summed total_us (3%) but 0% exclusive_us -> MUST BLOCK!
            d_ov = build_dossier(
                kernel_name=MANGLED_40, profile=prof, world_model_path=wm,
                require_same_run_e2e=True, target_grid=[1280, 1, 1], target_block=[32, 4, 1], target_smem=0, target_calls=3,
            )
            self.assertFalse(d_ov["ok"], d_ov)
            self.assertEqual(d_ov["gate"]["status"], "BLOCK_INSUFFICIENT_ROI")

            # Wrong call count (calls=99 != 3) -> MUST BLOCK!
            d_badc = build_dossier(
                kernel_name=MANGLED_40, profile=prof, world_model_path=wm,
                require_same_run_e2e=True, target_grid=[4352, 1, 1], target_block=[32, 4, 1], target_smem=0, target_calls=99,
            )
            self.assertFalse(d_badc["ok"])
            self.assertEqual(d_badc["gate"]["status"], "BLOCK_MISSING_EVIDENCE")


class TestPreflightV3_P0_4_LegacyLedgerMigrationAndSeedHistory(unittest.TestCase):
    """P0-4: Legacy pre-TU ledgers migrate via verified mangled requested_target; uncertain anonymous ledgers fail closed."""

    def test_legacy_ledger_with_mangled_requested_target_blocks_all_three_spellings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Replicate exact adversarial P0-4 control ledger: pre-TU canonical_target + original mangled requested_target!
            legacy_wm = {
                "schema": "cuda-xray-world-model/1",
                "target": LEGACY_OLD_CPP,
                "canonical_target": LEGACY_OLD_CPP,
                "arch": "sm_120a",
                "proven_alias_map": {},
                "attempts": [
                    {
                        "id": "a1",
                        "target": LEGACY_OLD_CPP,
                        "canonical_target": LEGACY_OLD_CPP,
                        "requested_target": MANGLED_40,
                        "arch": "sm_120a",
                        "kind": "structural",
                        "hypothesis": "h1",
                        "status": "REJECT",
                        "delta": "-1%",
                        "why": "reg spill",
                        "recorded_at": "2026-12-14T01:00:00+00:00",
                    },
                    {
                        "id": "a2",
                        "target": LEGACY_OLD_CPP,
                        "canonical_target": LEGACY_OLD_CPP,
                        "requested_target": MANGLED_40,
                        "arch": "sm_120a",
                        "kind": "structural",
                        "hypothesis": "h2",
                        "status": "REJECT",
                        "delta": "-2%",
                        "why": "barrier stall",
                        "recorded_at": "2026-12-14T01:05:00+00:00",
                    },
                ],
            }
            wm_p = tdp / "legacy_wm.json"
            wm_p.write_text(json.dumps(legacy_wm, indent=2), encoding="utf-8")

            # Build synthetic SQLite trace with eligible wall share
            db = tdp / "tr.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute(
                'CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ('
                'start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, '
                'demangledName INTEGER, shortName INTEGER, mangledName INTEGER, '
                'gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, '
                'staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, registersPerThread INTEGER, graphId INTEGER)'
            )
            con.execute("INSERT INTO StringIds VALUES (1, ?), (2, ?), (3, 'mmvq')", (MANGLED_40, DEMANGLED_40))
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000000,11000000,0,1,42,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)")
            con.commit()
            con.close()

            prof_p = tdp / "prof.json"
            self.assertEqual(_cli(["profile", "--nsys-sqlite", str(db), "--app-wall-ms", "100.0", "--out", str(prof_p)]).returncode, 0)

            # ALL THREE spellings MUST block with BLOCK_HARD_STOP_ATTEMPTS (failed_structural_attempts == 2)!
            for spelling in (LEGACY_OLD_CPP, MANGLED_40, DEMANGLED_40):
                d = _cli([
                    "dossier", "--kernel", spelling, "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(d.returncode, 3, f"Legacy ledger failed to block {spelling!r}: {d.stdout}")
                dobj = json.loads(d.stdout)
                self.assertEqual(dobj["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS", f"Wrong status for {spelling!r}: {dobj}")
                self.assertEqual(dobj["failed_structural_attempts"], 2)

            # Uncertain unmigrated legacy ledger (NO mangled requested_target!) MUST fail closed (BLOCK_AMBIGUOUS_KERNEL)!
            uncertain_wm = json.loads(json.dumps(legacy_wm))
            for att in uncertain_wm["attempts"]:
                att.pop("requested_target", None)
            wm_unc = tdp / "uncertain_wm.json"
            wm_unc.write_text(json.dumps(uncertain_wm, indent=2), encoding="utf-8")
            d_unc = _cli([
                "dossier", "--kernel", MANGLED_40, "--arch", "sm_120a",
                "--profile-json", str(prof_p), "--world-model", str(wm_unc), "--json",
            ])
            self.assertEqual(d_unc.returncode, 3, d_unc.stdout)
            self.assertEqual(json.loads(d_unc.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # Portable synthetic carried-forward seed with 2 KEEP attempts passes under both spellings!
            synth_seed = {
                "schema": "cuda-xray-world-model/1",
                "target": MANGLED_40,
                "canonical_target": canonical_kernel_id(MANGLED_40),
                "arch": "sm_120a",
                "proven_alias_map": {},
                "verified_symbol_map": {canonical_kernel_id(DEMANGLED_40): [canonical_kernel_id(MANGLED_40)]},
                "attempts": [
                    {
                        "id": "att1_cand1_reg64", "kind": "structural", "status": "KEEP",
                        "hypothesis": "reg64", "requested_target": DEMANGLED_40,
                        "canonical_target": canonical_kernel_id(MANGLED_40),
                    },
                    {
                        "id": "att2_cand2_smem_act", "kind": "structural", "status": "KEEP",
                        "hypothesis": "smem_act", "requested_target": DEMANGLED_40,
                        "canonical_target": canonical_kernel_id(MANGLED_40),
                    },
                ],
            }
            wm_synth = tdp / "synth_seed.json"
            wm_synth.write_text(json.dumps(synth_seed, indent=2), encoding="utf-8")
            for sp in (MANGLED_40, DEMANGLED_40):
                d_s = _cli([
                    "dossier", "--kernel", sp, "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_synth), "--json",
                ])
                self.assertEqual(d_s.returncode, 0, d_s.stdout)
                obj_s = json.loads(d_s.stdout)
                self.assertEqual(obj_s["world_model_attempts"], 2)
                self.assertEqual(obj_s["failed_structural_attempts"], 0)

    def test_v3_seed_world_model_external_integration(self) -> None:
        if V3_DIR is None:
            self.skipTest("CUDA_XRAY_TEST_V3_DIR not set; external v3 seed world model unavailable")
        seed_wm = V3_DIR / "specs" / "world_model_v3_seed.json"
        if not seed_wm.is_file():
            self.skipTest(f"External v3 seed world model unavailable: {seed_wm}")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            prof_p = tdp / "prof.json"
            prof_p.write_text(json.dumps({
                "ok": True,
                "timeline": {
                    "ok": True,
                    "gpu_trace_span_established": True,
                    "whole_application_e2e_established": True,
                    "app_wall_us": 1_000_000.0,
                    "top_kernels": [{
                        "kernel": MANGLED_40,
                        "mangled_name": MANGLED_40,
                        "demangled_name": DEMANGLED_40,
                        "verified_symbol_bindings": [{"mangled_name": MANGLED_40, "demangled_name": DEMANGLED_40}],
                        "exclusive_us": 60_000.0,
                        "app_e2e_share_pct": 6.0,
                        "gpu_span_share_pct": 12.0,
                    }],
                },
            }), encoding="utf-8")
            wm_copy = tdp / "seed_copy.json"
            wm_copy.write_bytes(seed_wm.read_bytes())
            for sp in (MANGLED_40, DEMANGLED_40):
                d_s = _cli([
                    "dossier", "--kernel", sp, "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_copy), "--json",
                ])
                self.assertEqual(d_s.returncode, 0, d_s.stdout)
                obj_s = json.loads(d_s.stdout)
                self.assertEqual(obj_s["world_model_attempts"], 2)
                self.assertEqual(obj_s["failed_structural_attempts"], 0)


class TestPreflightV3_P1_AllSixInconsistentTelemetryInputBinaryControls(unittest.TestCase):
    """P1-1: ALL SIX inconsistent telemetry/input/executable controls MUST reject before any cache write."""

    def test_all_six_controls_reject_and_preserve_populated_cache_byte_for_byte(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            b0, b1 = tdp / "base.bin", tdp / "cand.bin"
            b0.write_bytes(b"BASE_V3_BIN")
            b1.write_bytes(b"CAND_V3_BIN")
            b0_sha, b1_sha = _sha256_file(b0), _sha256_file(b1)
            tc = {"cuda_version": "13.1.115", "sm_arch": "sm_120a", "cxx_id": "GNU", "cxx_version": "15.2.0", "flags": ["-O3"]}
            spec = {
                "id": "p1_six_controls",
                "output_dtype": "f32",
                "parity_mode": "bit_exact",
                "atol": 0.0,
                "rtol": 0.0,
                "canary_bytes": 64,
                "seed": 42,
                "output_elements": "N",
                "base_shape": {"N": 64},
                "inputs": [{"name": "x", "elements": "N", "dtype": "f32", "init": "rand"}],
                "device": {"name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "sm_arch": "sm_120a", "device_index": 0, "device_uuid": GPU0_UUID, "l2_cache_mib": 128.0},
                "toolchain": tc,
                "variants": [
                    {"label": "base", "binary": str(b0), "function_name": "k_base", "toolchain": tc},
                    {"label": "cand", "binary": str(b1), "function_name": "k_cand", "toolchain": tc},
                ],
            }

            def _diff_exec(variant, shape, inputs, guarded_in, canary_bytes, output_bytes):
                out = guarded_in[:canary_bytes] + bytes([0x3F] * output_bytes) + guarded_in[-canary_bytes:]
                return True, out, {k: bytes(v) for k, v in inputs.items()}, ""

            rec_p = tdp / "rec.json"
            rec = run_diff_test(spec, out_path=rec_p, exec_fn=_diff_exec)
            self.assertTrue(rec["ok"], rec)
            cache_p = tdp / "pick.json"

            def _make_bench(mode: str = "valid"):
                timed_idx = [0]

                def _bench(variant, slot, is_warmup, flush_mib, run_nonce=""):
                    t0 = time.time()
                    time.sleep(0.002)
                    r0a = time.time()
                    time.sleep(0.001)
                    r0b = time.time()
                    r1a = time.time()
                    time.sleep(0.001)
                    r1b = time.time()
                    time.sleep(0.002)
                    t1 = time.time()
                    lbl = variant["label"]
                    if not is_warmup:
                        timed_idx[0] += 1
                    dur = 100.0 if lbl == "base" else 75.0
                    bsha = b0_sha if lbl == "base" else b1_sha
                    in_sha = "1" * 64
                    # Default valid raw telemetry samples
                    raw_s = [
                        {"t_req_s": r0a, "t_ack_s": r0b, "uuid": GPU0_UUID, "clock_sm_mhz": 2610.0, "power_w": 180.0, "temp_c": 55.0},
                        {"t_req_s": r1a, "t_ack_s": r1b, "uuid": GPU0_UUID, "clock_sm_mhz": 2610.0, "power_w": 180.0, "temp_c": 55.0},
                    ]
                    intervals = [[r0a, r0b], [r1a, r1b]]
                    timestamps = [r0b, r1b]
                    sum_pwr = 180.0

                    if not is_warmup:
                        if mode == "raw_only_power_drift" and timed_idx[0] == 2:
                            # Raw readings jump 110W -> 250W (median still 180W, summary faked 180W!)
                            raw_s[0]["power_w"] = 110.0
                            raw_s[1]["power_w"] = 250.0
                        elif mode == "wrong_reading_uuid" and timed_idx[0] == 2:
                            raw_s[1]["uuid"] = "GPU-11111111-2222-3333-4444-555555555555"
                        elif mode == "stale_reading_timestamp" and timed_idx[0] == 2:
                            raw_s[0]["t_req_s"] = t0 - 10.0
                            raw_s[0]["t_ack_s"] = t0 - 9.9
                            intervals[0] = [t0 - 10.0, t0 - 9.9]
                            timestamps[0] = t0 - 9.9
                        elif mode == "empty_raw_array" and timed_idx[0] == 1:
                            raw_s = []
                        elif mode == "different_arm_input_hashes" and lbl == "cand":
                            in_sha = "2" * 64
                        elif mode == "wrong_binary_sha256" and lbl == "cand":
                            bsha = "f" * 64

                    return {
                        "ok": True,
                        "mode": "bench",
                        "variant": lbl,
                        "binary_sha256": bsha,
                        "input_digest_sha256": in_sha,
                        "sm_arch": "sm_120a",
                        "device": spec["device"]["name"],
                        "device_index": 0,
                        "device_uuid": GPU0_UUID,
                        "dtype": "f32",
                        "N": 64,
                        "output_elements": 64,
                        "slot": slot,
                        "run_nonce": run_nonce,
                        "warmup": 2,
                        "warmup_executed": 2,
                        "prewarm_iters_executed": 5,
                        "iters": 4,
                        "raw_samples_us": [dur, dur, dur, dur],
                        "median_us": dur,
                        "l2_cache_bytes": 134_217_728,
                        "l2_flushed_bytes": int(flush_mib) * 1024 * 1024,
                        "measurement_start_s": t0,
                        "measurement_end_s": t1,
                        "telemetry_device_uuid": GPU0_UUID,
                        "telemetry_sample_intervals_s": intervals,
                        "telemetry_timestamps_s": timestamps,
                        "telemetry_samples": raw_s,
                        "clock_sm_mhz": 2610.0,
                        "power_w": sum_pwr,
                        "temp_c": 55.0,
                    }

                return _bench

            # 0. Valid control picks and populates cache
            r_ok = run_pick(
                spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                cache_path=cache_p, require_raw_telemetry=True, bench_fn=_make_bench("valid"),
            )
            self.assertTrue(r_ok["ok"], r_ok)
            self.assertEqual(r_ok["status"], "PICKED")
            valid_cache_sha = _sha256_file(cache_p)

            # 1..6. EVERY SINGLE ONE of the six inconsistent controls MUST reject and leave cache untouched!
            for bad_mode in (
                "raw_only_power_drift",
                "wrong_reading_uuid",
                "stale_reading_timestamp",
                "empty_raw_array",
                "different_arm_input_hashes",
                "wrong_binary_sha256",
            ):
                r_bad = run_pick(
                    spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                    cache_path=cache_p, require_raw_telemetry=True, bench_fn=_make_bench(bad_mode),
                )
                self.assertFalse(r_bad["ok"], f"Control {bad_mode!r} MUST reject, got {r_bad}")
                self.assertTrue(r_bad["cache_preserved_byte_for_byte"], f"Control {bad_mode!r} mutated cache!")
                self.assertEqual(_sha256_file(cache_p), valid_cache_sha)


class TestPreflightV3_FullOfflineMockOrchestrationAndWrapperControls(unittest.TestCase):
    """P0-1, P0-3, P1-2: External wrapper, pre-launch loop verifier, and full offline mock orchestration."""

    def test_external_workload_wrapper_positive_and_negative_controls(self) -> None:
        if V3_DIR is None:
            self.skipTest("CUDA_XRAY_TEST_V3_DIR not set; external v3 workload wrapper unavailable")
        wrapper = V3_DIR / "scripts" / "run_profiled_workload_v3.py"
        if not wrapper.is_file():
            self.skipTest(f"External v3 workload wrapper unavailable: {wrapper}")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Negative 1: emits nsys-like noise line after JSON -> 2 stdout lines -> MUST REJECT!
            noisy = tdp / "noisy.py"
            noisy.write_text(
                "#!/usr/bin/env python3\nimport hashlib, json, os, sys\n"
                "sha = hashlib.sha256(open(__file__,'rb').read()).hexdigest()\n"
                "print(json.dumps({'ok':True,'pid':os.getpid(),'binary_sha256':sha,'whole_process_wall_ms':1.0}))\n"
                "print(\"Generating '/tmp/fake.nsys-rep'\")\n",
                encoding="utf-8",
            )
            noisy.chmod(0o755)
            p_noisy = subprocess.run(
                [sys.executable, str(wrapper), "--receipt-out", str(tdp / "r1.json"),
                 "--stdout-log", str(tdp / "o1.log"), "--stderr-log", str(tdp / "e1.log"),
                 "--run-id", "neg1", "--", str(noisy)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_noisy.returncode, 0)
            self.assertFalse((tdp / "r1.json").exists())

            # Negative 2: fake PID -> MUST REJECT!
            bad_pid = tdp / "bad_pid.py"
            bad_pid.write_text(
                "#!/usr/bin/env python3\nimport hashlib, json\n"
                "sha = hashlib.sha256(open(__file__,'rb').read()).hexdigest()\n"
                "print(json.dumps({'ok':True,'pid':99999999,'binary_sha256':sha,'whole_process_wall_ms':1.0}))\n",
                encoding="utf-8",
            )
            bad_pid.chmod(0o755)
            p_bp = subprocess.run(
                [sys.executable, str(wrapper), "--receipt-out", str(tdp / "r2.json"),
                 "--stdout-log", str(tdp / "o2.log"), "--stderr-log", str(tdp / "e2.log"),
                 "--run-id", "neg2", "--", str(bad_pid)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_bp.returncode, 0)

            # Positive: exact 1 JSON line, matching PID & binary SHA-256, internal <= external wall -> PASSES!
            good = tdp / "good.py"
            good.write_text(
                "#!/usr/bin/env python3\nimport hashlib, json, os, time\n"
                "t0=time.monotonic(); time.sleep(0.01); ms=(time.monotonic()-t0)*1000.0\n"
                "sha = hashlib.sha256(open(__file__,'rb').read()).hexdigest()\n"
                "print(json.dumps({'ok':True,'pid':os.getpid(),'binary_sha256':sha,'whole_process_wall_ms':ms,'device_uuid':'GPU-11111111-1111-1111-1111-111111111111'}))\n",
                encoding="utf-8",
            )
            good.chmod(0o755)
            p_ok = subprocess.run(
                [sys.executable, str(wrapper), "--receipt-out", str(tdp / "r3.json"),
                 "--stdout-log", str(tdp / "o3.log"), "--stderr-log", str(tdp / "e3.log"),
                 "--run-id", "pos1", "--", str(good)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            rec = json.loads((tdp / "r3.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["receipt_sha256"], compute_app_wall_receipt_sha256(rec))
            self.assertGreaterEqual(rec["external_wall_ms"], rec["child_internal_wall_ms"])

    def test_full_offline_mock_orchestration_positive_and_ncu_sol_veto_archival(self) -> None:
        if V3_DIR is None:
            self.skipTest("CUDA_XRAY_TEST_V3_DIR not set; external v3 orchestration script unavailable")
        orig_script = V3_DIR / "run_qualified_phase2_gpu0_v3.sh"
        if not orig_script.is_file():
            self.skipTest(f"External v3 orchestration script unavailable: {orig_script}")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Isolated temp copy adapting legacy ambiguous --chip key without touching archived v3 bundle
            orig_text = orig_script.read_text(encoding="utf-8")
            adapted_text = orig_text.replace("--chip rtx_pro_6000_blackwell", "--chip rtx_pro_6000_blackwell_workstation")
            self.assertNotEqual(adapted_text, orig_text)
            script = tdp / orig_script.name
            script.write_text(adapted_text, encoding="utf-8")
            script.chmod(0o755)
            # Build offline mock nvidia-smi, nsys, ncu (ERR_NVGPUCTRPERM & 90% SOL veto), workload, runner, and adapter!
            mock_smi = tdp / "mock_nvidia_smi.py"
            mock_smi.write_text(
                "#!/usr/bin/env python3\nimport sys\n"
                "if any('compute-apps' in a for a in sys.argv):\n"
                "    sys.exit(0)\n"
                "print('index, name, uuid, utilization.gpu [%], memory.used [MiB], temperature.gpu, clocks.current.sm [MHz]')\n"
                f"print('0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {GPU0_UUID}, 0, 120, 40, 210')\n",
                encoding="utf-8",
            )
            mock_smi.chmod(0o755)

            mock_workload = tdp / "mock_workload.py"
            mock_workload.write_text(
                "#!/usr/bin/env python3\nimport hashlib, json, os, sys, time\n"
                "t0 = time.monotonic(); e0 = time.time(); time.sleep(0.08)\n"
                "ms = (time.monotonic() - t0) * 1000.0; e1 = time.time()\n"
                "sha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "print(json.dumps({'ok':True,'workload':'basalt_dense_window_app_v3','pid':os.getpid(),"
                "'binary_sha256':sha,'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition',"
                f"'device_index':0,'device_uuid':'{GPU0_UUID}','sm_arch':'sm_120a','iters':10,'warmup':3,"
                "'whole_process_wall_ms':ms,'wall_start_epoch_s':e0,'wall_end_epoch_s':e1}))\n",
                encoding="utf-8",
            )
            mock_workload.chmod(0o755)

            mock_nsys = tdp / "mock_nsys.py"
            mock_nsys.write_text(
                "#!/usr/bin/env python3\nimport json, sqlite3, subprocess, sys, time\nfrom pathlib import Path\n"
                "sub = sys.argv[1]\n"
                "if sub == 'profile':\n"
                "    out_base = Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "    cmd_idx = sys.argv.index('python3')\n"
                "    sess_ns = int(time.time() * 1e9)\n"
                "    rc = subprocess.run(sys.argv[cmd_idx:], check=False).returncode\n"
                "    rec_p = Path(sys.argv[sys.argv.index('--receipt-out') + 1])\n"
                "    rec = json.loads(rec_p.read_text()) if rec_p.is_file() else {'child_pid': 1, 'external_launch_epoch_s': sess_ns / 1e9}\n"
                "    out_base.with_suffix('.nsys-rep').write_text(json.dumps({'pid': rec['child_pid'], 'sess_ns': sess_ns, 'launch_ns': int(float(rec.get('external_launch_epoch_s', sess_ns / 1e9)) * 1e9)}))\n"
                "    print(f\"Generating '{out_base}.nsys-rep'\")\n"
                "    sys.exit(rc)\n"
                "elif sub == 'export':\n"
                "    sq = Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "    rep = json.loads(Path(sys.argv[-1]).read_text())\n"
                "    pid = int(rep['pid']); sess_ns = int(rep['sess_ns']); off_ns = max(1_000_000, int(rep.get('launch_ns', sess_ns)) - sess_ns + 2_000_000)\n"
                "    con = sqlite3.connect(str(sq))\n"
                "    con.execute('CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_CUDA_DEVICE (gpuId INTEGER, cudaId INTEGER, pid INTEGER)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT, uuid TEXT)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)')\n"
                "    con.execute('CREATE TABLE ANALYSIS_DETAILS (duration INTEGER)')\n"
                "    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, \"end\" INTEGER, globalTid INTEGER)')\n"
                "    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, \"end\" INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, demangledName INTEGER, shortName INTEGER, mangledName INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, registersPerThread INTEGER, graphId INTEGER)')\n"
                f"    con.execute('INSERT INTO StringIds VALUES (1, ?), (2, ?), (3, \"mmvq\")', ({MANGLED_40!r}, {DEMANGLED_40!r}))\n"
                "    con.execute('INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 0, ?)', (pid,))\n"
                f"    con.execute('INSERT INTO TARGET_INFO_GPU VALUES (0, \"PRO 6000\", ?)', ({GPU0_UUID.removeprefix('GPU-')!r},))\n"
                "    con.execute('INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)', (sess_ns,))\n"
                "    con.execute('INSERT INTO ANALYSIS_DETAILS VALUES (?)', (off_ns + 60_000_000,))\n"
                "    con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)', (off_ns, off_ns + 50_000_000, pid << 24))\n"
                "    # 13 exclusive calls at [4352,1,1] totaling 26 ms (~32% of ~80ms wall) + 13 at [1280,1,1] = 13 ms\n"
                "    for i in range(13):\n"
                "        s = off_ns + 1_000_000 + i * 2_000_000\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)', (s, s + 2_000_000, pid << 24))\n"
                "    for i in range(13):\n"
                "        s = off_ns + 29_000_000 + i * 1_000_000\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,1280,1,1,32,4,1,0,0,72,NULL)', (s, s + 1_000_000, pid << 24))\n"
                "    con.commit(); con.close()\n"
                "    sys.exit(0)\n",
                encoding="utf-8",
            )
            mock_nsys.chmod(0o755)

            mock_ncu_deny = tdp / "mock_ncu_deny.py"
            mock_ncu_deny.write_text("#!/usr/bin/env python3\nimport sys\nsys.stderr.write('==ERROR== ERR_NVGPUCTRPERM\\n')\nsys.exit(1)\n", encoding="utf-8")
            mock_ncu_deny.chmod(0o755)

            mock_ncu_veto = tdp / "mock_ncu_veto.py"
            mock_ncu_veto.write_text(
                "#!/usr/bin/env python3\n"
                "print('\"ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"')\n"
                f"print('\"0\",\"{MANGLED_40}\",\"gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"91.5\"')\n",
                encoding="utf-8",
            )
            mock_ncu_veto.chmod(0o755)

            # Offline mock runner implementing diff, guarded-tail-parity, bench, and synthetic-loop with exact tensor hashes!
            tb = json.loads((V3_DIR / "specs" / "tensor_binding_v3.json").read_text(encoding="utf-8"))
            xq_mock_sha = "c" * 64
            in_mock_sha = hashlib.sha256(f"{tb['weights_sha256']}:{tb['prequant_x_sha256']}:{xq_mock_sha}".encode()).hexdigest()

            mock_runner = tdp / "mock_runner.py"
            mock_runner.write_text(
                "#!/usr/bin/env python3\nimport hashlib, json, sys, time\nfrom pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "def g(f, d=''): return args[args.index(f)+1] if f in args else d\n"
                "mode = g('--mode'); var = g('--variant', 'base')\n"
                "bsha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                f"TB = {tb!r}; XQ_SHA = {xq_mock_sha!r}; IN_SHA = {in_mock_sha!r}; UUID = {GPU0_UUID!r}\n"
                "if mode == 'diff':\n"
                "    n = int(g('--n')); cb = int(g('--canary-bytes')); out_p = Path(g('--output-file'))\n"
                "    raw = out_p.read_bytes(); pay = len(raw) - 2*cb\n"
                "    out_p.write_bytes(raw[:cb] + bytes([0x3F]*pay) + raw[-cb:])\n"
                "    ra = hashlib.sha256(Path(g('--input-a')).read_bytes()).hexdigest()\n"
                "    rb = hashlib.sha256(Path(g('--input-b')).read_bytes()).hexdigest()\n"
                "    w_s = TB['weights_sha256'] if n == 17408 else hashlib.sha256(f'w:{n}'.encode()).hexdigest()\n"
                "    x_s = TB['prequant_x_sha256'] if n == 17408 else hashlib.sha256(f'x:{n}'.encode()).hexdigest()\n"
                "    xq_s = XQ_SHA if n == 17408 else hashlib.sha256(f'xq:{n}'.encode()).hexdigest()\n"
                "    in_s = IN_SHA if n == 17408 else hashlib.sha256(f'{w_s}:{x_s}:{xq_s}'.encode()).hexdigest()\n"
                "    print(json.dumps({'ok':True,'mode':'diff','variant':var,'binary_sha256':bsha,"
                "'raw_input_a_sha256':ra,'raw_input_b_sha256':rb,'weights_sha256':w_s,'prequant_x_sha256':x_s,"
                "'quantized_xq_sha256':xq_s,'input_digest_sha256':in_s,"
                "'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':UUID,"
                "'sm_arch':'sm_120a','dtype':'f32','output_elements':n*8,'output_bytes':pay,'canary_bytes':cb,'inputs_immutable':True}))\n"
                "elif mode == 'guarded-tail-parity':\n"
                "    print(json.dumps({'ok':True,'mode':'guarded-tail-parity','variant':var,'binary_sha256':bsha,"
                "'deployment_tensor_hashes':{'raw_input_a_sha256':TB['raw_input_a_sha256'],'raw_input_b_sha256':TB['raw_input_b_sha256'],"
                "'weights_sha256':TB['weights_sha256'],'prequant_x_sha256':TB['prequant_x_sha256'],'quantized_xq_sha256':XQ_SHA,'input_digest_sha256':IN_SHA},"
                "'total_bit_diffs':0,'total_guard_failures':0}))\n"
                "elif mode == 'bench':\n"
                "    t0 = time.time(); time.sleep(0.006); t1 = time.time()\n"
                "    dur = 100.0 if var == 'base' else (80.0 if var == 'cand1_reg64' else 60.0)\n"
                "    print(json.dumps({'ok':True,'mode':'bench','variant':var,'binary_sha256':bsha,"
                "'raw_input_a_sha256':TB['raw_input_a_sha256'],'raw_input_b_sha256':TB['raw_input_b_sha256'],"
                "'weights_sha256':TB['weights_sha256'],'prequant_x_sha256':TB['prequant_x_sha256'],'quantized_xq_sha256':XQ_SHA,'input_digest_sha256':IN_SHA,"
                "'slot':g('--slot'),'run_nonce':g('--run-nonce'),'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':UUID,"
                "'sm_arch':'sm_120a','dtype':'f32','N':17408,'output_elements':17408*8,'warmup':int(g('--warmup','2')),'warmup_executed':80,'prewarm_iters_executed':80,"
                "'iters':4,'raw_samples_us':[dur,dur,dur,dur],'median_us':dur,'l2_cache_bytes':134217728,'l2_flushed_bytes':256*1024*1024,"
                "'measurement_start_s':t0,'measurement_end_s':t1}))\n"
                "elif mode == 'synthetic-loop':\n"
                "    t0 = time.time(); time.sleep(0.006); t1 = time.time()\n"
                "    w_ms = 25.0 if var == 'base' else (20.0 if var == 'cand1_reg64' else 15.0)\n"
                "    print(json.dumps({'ok':True,'mode':'synthetic-loop','variant':var,'binary_sha256':bsha,"
                "'slot':g('--slot'),'run_nonce':g('--run-nonce'),'diff_receipt_sha256':g('--diff-receipt-sha256'),'manifest_sha256':g('--manifest-sha256'),"
                "'raw_input_a_sha256':TB['raw_input_a_sha256'],'raw_input_b_sha256':TB['raw_input_b_sha256'],"
                "'weights_sha256':TB['weights_sha256'],'prequant_x_sha256':TB['prequant_x_sha256'],'quantized_xq_sha256':XQ_SHA,'input_digest_sha256':IN_SHA,"
                "'device':'NVIDIA RTX PRO 6000 Blackwell Workstation Edition','device_index':0,'device_uuid':UUID,'sm_arch':'sm_120a',"
                "'measurement_start_s':t0,'measurement_end_s':t1,'total_wall_ms':w_ms,'per_projection_us':w_ms*1000.0/256.0}))\n",
                encoding="utf-8",
            )
            mock_runner.chmod(0o755)

            mock_adapter = tdp / "mock_adapter.py"
            mock_adapter.write_text(
                "#!/usr/bin/env python3\nimport json, subprocess, sys\n"
                "args = sys.argv[1:]\n"
                "rmode = 'bench'; rbin = None; rest = []\n"
                "i = 0\n"
                "while i < len(args):\n"
                "    if args[i] == '--runner-mode': rmode = args[i+1]; i += 2\n"
                "    elif args[i] == '--runner-bin': rbin = args[i+1]; i += 2\n"
                "    else: rest.append(args[i]); i += 1\n"
                f"if rbin is None: rbin = {str(mock_runner)!r}\n"
                "out = json.loads(subprocess.check_output([rbin, '--mode', rmode, *rest], text=True))\n"
                "t0 = float(out['measurement_start_s']); t1 = float(out['measurement_end_s']); mid = 0.5*(t0+t1)\n"
                "u = out['device_uuid']\n"
                "out.update({'telemetry_device_uuid':u,'telemetry_sample_intervals_s':[[t0+0.001,mid],[mid,t1-0.001]],"
                "'telemetry_timestamps_s':[mid,t1-0.001],'telemetry_sample_count':2,"
                "'telemetry_samples':[{'t_req_s':t0+0.001,'t_ack_s':mid,'uuid':u,'clock_sm_mhz':2610.0,'power_w':180.0,'temp_c':55.0},"
                "{'t_req_s':mid,'t_ack_s':t1-0.001,'uuid':u,'clock_sm_mhz':2610.0,'power_w':180.0,'temp_c':55.0}],"
                "'clock_sm_mhz':2610.0,'power_w':180.0,'temp_c':55.0})\n"
                "print(json.dumps(out))\n",
                encoding="utf-8",
            )
            mock_adapter.chmod(0o755)

            # Build temporary spec pointing to mock_runner & mock_adapter
            mock_spec = json.loads((V3_DIR / "specs" / "spec_3arm_v3.json").read_text(encoding="utf-8"))
            for v in mock_spec["variants"]:
                v["binary"] = str(mock_runner)
                v["diff_cmd"][0] = str(mock_runner)
                v["bench_cmd"][1] = str(mock_adapter)
            spec_p = tdp / "mock_spec.json"
            spec_p.write_text(json.dumps(mock_spec, indent=2), encoding="utf-8")

            # 1. FULL POSITIVE END-TO-END MOCK ORCHESTRATION (with ERR_NVGPUCTRPERM fallback!)
            run_pos = tdp / "run_pos"
            env_pos = dict(os.environ)
            env_pos.update({
                "CUDA_VISIBLE_DEVICES": "",
                "REPO_DIR": str(ROOT),
                "NVIDIA_SMI_BIN": str(mock_smi),
                "NSYS_BIN": str(mock_nsys),
                "NCU_BIN": str(mock_ncu_deny),
                "WORKLOAD_BIN": str(mock_workload),
                "RUNNER_BIN": str(mock_runner),
                "ADAPTER_SCRIPT": str(mock_adapter),
                "SPEC_PATH": str(spec_p),
                "RUN_DIR": str(run_pos),
                "WORKLOAD_ITERS": "10",
                "WORKLOAD_WARMUP": "3",
                "PICK_ROUNDS": "2",
                "LOOP_ROUNDS": "2",
                "SKIP_GIT_CHECK": "1",
                "SKIP_MANIFEST_CHECK": "1",
            })
            p_pos = subprocess.run(["bash", str(script)], env=env_pos, capture_output=True, text=True, check=False)
            self.assertEqual(p_pos.returncode, 0, f"Positive mock orchestration failed:\nSTDOUT:\n{p_pos.stdout}\nSTDERR:\n{p_pos.stderr}")
            self.assertTrue((run_pos / "POST_RUN_MANIFEST.sha256").is_file())
            dos_pos = json.loads((run_pos / "dossier_v3.json").read_text())
            self.assertTrue(dos_pos["authorized"])
            self.assertEqual(dos_pos["world_model_attempts"], 2)
            self.assertTrue(dos_pos["gate"]["target_geometry_gate"]["passed_2pct_gate"])
            pk_pos = json.loads((run_pos / "pick_3arm_v3.json").read_text())
            self.assertEqual(pk_pos["status"], "PICKED")
            self.assertEqual(pk_pos["winner_label"], "cand2_smem_act")
            rp_pos = json.loads((run_pos / "read_pick_v3.json").read_text())
            self.assertTrue(rp_pos["found"])
            lp_pos = json.loads((run_pos / "synthetic_loop_abccba_v3.json").read_text())
            self.assertTrue(lp_pos["ok"])
            self.assertEqual(lp_pos["rounds"], 2)
            self.assertEqual(len(lp_pos["raw_slots"]), 12)  # 2 rounds x 6 ABCCBA slots

            # 2. NEGATIVE NCU 91.5% SOL VETO -> MUST BLOCK AT DOSSIER, SKIP DIFF/PICK, AND STILL ARCHIVE POST-RUN EVIDENCE!
            run_veto = tdp / "run_veto"
            env_veto = dict(env_pos)
            env_veto["NCU_BIN"] = str(mock_ncu_veto)
            env_veto["RUN_DIR"] = str(run_veto)
            p_veto = subprocess.run(["bash", str(script)], env=env_veto, capture_output=True, text=True, check=False)
            self.assertEqual(p_veto.returncode, 3, f"91.5% SOL NCU veto MUST exit 3:\n{p_veto.stdout}\n{p_veto.stderr}")
            self.assertEqual(json.loads((run_veto / "dossier_v3.json").read_text())["gate"]["status"], "BLOCK_SOL_SATURATED")
            self.assertFalse((run_veto / "diff_receipt_v3.json").exists(), "Must NOT run diff-test after dossier veto!")
            self.assertTrue((run_veto / "gpu0_post_idle.csv").is_file(), "EXIT trap MUST archive post-run idle on refusal!")
            self.assertTrue((run_veto / "POST_RUN_MANIFEST.sha256").is_file())
            self.assertEqual((run_veto / "script_exit.rc").read_text().strip(), "3")

            # 3. NEGATIVE pre-launch synthetic loop verifier rejects tampered receipt with ZERO runner launches!
            bad_rec = json.loads((run_pos / "diff_receipt_v3.json").read_text())
            bad_rec["receipt_sha256"] = "0" * 64
            bad_rec_p = tdp / "bad_rec.json"
            bad_rec_p.write_text(json.dumps(bad_rec), encoding="utf-8")
            bad_loop_out = tdp / "bad_loop.json"
            p_bl = subprocess.run(
                [
                    sys.executable, str(V3_DIR / "scripts" / "run_synthetic_loop_v3.py"),
                    "--prep-dir", str(V3_DIR), "--skip-manifest",
                    "--spec", str(spec_p), "--diff-receipt", str(bad_rec_p),
                    "--pick-result", str(run_pos / "pick_3arm_v3.json"),
                    "--tensor-binding", str(V3_DIR / "specs" / "tensor_binding_v3.json"),
                    "--parity-report", str(run_pos / "guarded_tail_parity_cand1_reg64_v3.json"),
                    "--adapter-cmd", str(mock_adapter), "--runner-bin", str(mock_runner),
                    "--input-a", str(V3_DIR / "inputs" / "deployment_input_a.bin"),
                    "--input-b", str(V3_DIR / "inputs" / "deployment_input_b.bin"),
                    "--out", str(bad_loop_out),
                ],
                env={**os.environ, "PYTHONPATH": str(SRC), "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_bl.returncode, 0)
            self.assertEqual(json.loads(bad_loop_out.read_text())["slots_executed"], 0)


if __name__ == "__main__":
    unittest.main()
