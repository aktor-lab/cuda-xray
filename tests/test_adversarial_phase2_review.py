"""Permanent offline CPU-only adversarial regressions for Astra Phase 2 Review blockers.

Covers every P0 and P1 finding without touching any GPU:
  - P0-1: GPU-only trace span is DIAGNOSTIC ONLY and never authorizes optimization; require
          verified same-run whole-application E2E share >= 2% (--app-wall-ms / --e2e-share-pct)
          OR measured NCU SOL headroom (>= 15% general; strict > 15% under --strict-sol-headroom).
  - P0-2: Nsight Systems SQLite (`CUPTI_ACTIVITY_KIND_KERNEL` + `StringIds`) links `mangledName`,
          `demangledName`, and per-geometry breakdown directly to analyzed cubins and persistent
          world_model.json (`verified_symbol_map`), blocking 2 structural failures symmetrically
          under EITHER spelling while keeping distinct overloads and anonymous TUs isolated and
          failing closed on ambiguous multi-TU anonymous names. Includes read-only regression on
          archived epoch219 SQLite/analyze artifacts when present.
  - P1-2 / P1-3: `pick` retains raw per-reading NVML telemetry (`telemetry_samples`), raw
          acquisition intervals, controller windows, true warmup counts (`warmup_requested`,
          `warmup_executed`, `prewarm_iters_executed`), and emits complete immutable provenance
          digests + pre/post cache SHA-256 hashes on ALL returns including `REJECTED_DRIFT`,
          `NO_WINNER`, and `REFUSED_*`.
  - P1-4: CUDA 13.1+ shared-runtime `<<<...>>>` (`__cudaLaunchKernel@libcudart.so.13`) is
          explicitly documented as unsupported by `LD_PRELOAD` capture, directing users to
          `nsys` (`--from-nsys` / `profile --nsys-sqlite`) or `native/cuda_xray_hook.h`.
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

from cuda_xray.capture import capture_from_command
from cuda_xray.diff_tester import run_diff_test
from cuda_xray.dossier import build_dossier, canonical_kernel_id, evaluate_pre_gate, record_attempt
from cuda_xray.pick import run_pick
from cuda_xray.profiler import parse_nsys_sqlite, parse_nsys_timeline, run_profile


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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_synthetic_nsys_sqlite(
    db_path: Path,
    kernels: list[tuple[int, int, str, str, str, tuple[int, int, int], tuple[int, int, int], int, int]],
) -> None:
    """Create a minimal Nsight Systems-compatible SQLite file with StringIds and CUPTI_ACTIVITY_KIND_KERNEL."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER,
                "end" INTEGER,
                deviceId INTEGER,
                contextId INTEGER,
                streamId INTEGER,
                correlationId INTEGER,
                globalPid INTEGER,
                demangledName INTEGER,
                shortName INTEGER,
                mangledName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                staticSharedMemory INTEGER,
                dynamicSharedMemory INTEGER,
                registersPerThread INTEGER,
                graphId INTEGER
            )
            """
        )
        str_ids: dict[str, int] = {}

        def _sid(val: str) -> int:
            if val not in str_ids:
                nid = len(str_ids) + 1
                str_ids[val] = nid
                conn.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (nid, val))
            return str_ids[val]

        for idx, (st, en, mangled, demangled, short, grid, block, dev_id, dyn_smem) in enumerate(kernels, start=1):
            conn.execute(
                """
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (
                    ?, ?, ?, 1, 7, ?, 1234, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 64, NULL
                )
                """,
                (
                    st, en, dev_id, idx,
                    _sid(demangled), _sid(short), _sid(mangled),
                    grid[0], grid[1], grid[2],
                    block[0], block[1], block[2],
                    dyn_smem,
                ),
            )
        conn.commit()
    finally:
        conn.close()


MANGLED_40 = (
    "_ZN6basalt7kernels46_GLOBAL__N__58495016_13_iq_kernels_cu_ff8f9ae9"
    "17mmvq_multi_kernelILi40ELi8ELb0EEEvPKhmPK10block_q8_1Pfiii"
)
DEMANGLED_40 = (
    "void basalt::kernels::<unnamed>::mmvq_multi_kernel<(int)40, (int)8, (bool)0>"
    "(const unsigned char *, unsigned long, const block_q8_1 *, float *, int, int, int)"
)
MANGLED_40_TU2 = (
    "_ZN6basalt7kernels46_GLOBAL__N__99999999_13_other_unit_cu_12345678"
    "17mmvq_multi_kernelILi40ELi8ELb0EEEvPKhmPK10block_q8_1Pfiii"
)
MANGLED_8 = (
    "_ZN6basalt7kernels46_GLOBAL__N__58495016_13_iq_kernels_cu_ff8f9ae9"
    "17mmvq_multi_kernelILi8ELi8ELb0EEEvPKhmPK10block_q8_1Pfiii"
)
DEMANGLED_8 = (
    "void basalt::kernels::<unnamed>::mmvq_multi_kernel<(int)8, (int)8, (bool)0>"
    "(const unsigned char *, unsigned long, const block_q8_1 *, float *, int, int, int)"
)


class TestPhase2Review_P0_1_EligibilityAndCampaignPolicy(unittest.TestCase):
    """P0-1: GPU-only trace span is diagnostic only; require verified same-run app E2E or measured SOL headroom."""

    def test_gpu_only_span_blocks_via_api_and_cli_while_same_run_app_wall_authorizes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            db = tdp / "trace.sqlite"
            _create_synthetic_nsys_sqlite(
                db,
                [
                    (1_000_000, 11_000_000, MANGLED_40, DEMANGLED_40, "mmvq_multi_kernel", (4352, 1, 1), (32, 4, 1), 0, 0),
                    (11_000_000, 21_000_000, MANGLED_8, DEMANGLED_8, "mmvq_multi_kernel", (1280, 1, 1), (32, 4, 1), 0, 0),
                ],
            )
            # 1. SQLite WITHOUT --app-wall-ms -> GPU-only span (50%), diagnostic only -> dossier MUST BLOCK!
            prof_gpu_only = tdp / "prof_gpu.json"
            p1 = _cli(["profile", "--nsys-sqlite", str(db), "--out", str(prof_gpu_only)])
            self.assertEqual(p1.returncode, 0, p1.stderr)
            pg = json.loads(prof_gpu_only.read_text(encoding="utf-8"))
            self.assertTrue(pg["timeline"]["gpu_trace_span_established"])
            self.assertFalse(pg["timeline"]["whole_application_e2e_established"])

            wm = tdp / "wm.json"
            d1 = _cli([
                "dossier", "--kernel", MANGLED_40, "--arch", "sm_120a",
                "--profile-json", str(prof_gpu_only), "--world-model", str(wm), "--json",
            ])
            self.assertEqual(d1.returncode, 3, d1.stdout)
            d1_obj = json.loads(d1.stdout)
            self.assertFalse(d1_obj["ok"])
            self.assertEqual(d1_obj["gate"]["status"], "BLOCK_MISSING_EVIDENCE")
            self.assertEqual(d1_obj["gate"]["share_scope"], "gpu_trace_span_diagnostic_only")
            self.assertAlmostEqual(d1_obj["gate"]["gpu_span_share_pct"], 50.0, places=3)
            self.assertIsNone(d1_obj["gate"]["e2e_share_pct"])

            # 2. Invalid --app-wall-ms smaller than GPU span (10 ms < 20 ms) -> MUST FAIL!
            p_bad = _cli(["profile", "--nsys-sqlite", str(db), "--app-wall-ms", "10.0"])
            self.assertNotEqual(p_bad.returncode, 0)

            # 3. Same-run --app-wall-ms 200.0 ms -> target exclusive 10 ms / 200 ms = 5.0% >= 2% -> PASSES!
            prof_app = tdp / "prof_app.json"
            p2 = _cli(["profile", "--nsys-sqlite", str(db), "--app-wall-ms", "200.0", "--out", str(prof_app)])
            self.assertEqual(p2.returncode, 0, p2.stderr)
            pa = json.loads(prof_app.read_text(encoding="utf-8"))
            self.assertTrue(pa["timeline"]["whole_application_e2e_established"])
            self.assertAlmostEqual(pa["timeline"]["top_kernels"][0]["app_e2e_share_pct"], 5.0, places=3)
            self.assertAlmostEqual(pa["timeline"]["top_kernels"][0]["gpu_span_share_pct"], 50.0, places=3)

            d2 = _cli([
                "dossier", "--kernel", MANGLED_40, "--arch", "sm_120a",
                "--profile-json", str(prof_app), "--world-model", str(wm), "--json",
            ])
            self.assertEqual(d2.returncode, 0, d2.stdout)
            d2_obj = json.loads(d2.stdout)
            self.assertTrue(d2_obj["ok"])
            self.assertEqual(d2_obj["gate"]["share_scope"], "application_e2e")
            self.assertAlmostEqual(d2_obj["gate"]["e2e_share_pct"], 5.0, places=3)
            self.assertAlmostEqual(d2_obj["gate"]["gpu_span_share_pct"], 50.0, places=3)

            # 4. Same-run --app-wall-ms 1000.0 ms -> target exclusive 10 ms / 1000 ms = 1.0% < 2% -> BLOCKS!
            prof_low = tdp / "prof_low.json"
            p3 = _cli(["profile", "--nsys-sqlite", str(db), "--app-wall-ms", "1000.0", "--out", str(prof_low)])
            self.assertEqual(p3.returncode, 0, p3.stderr)
            d3 = _cli([
                "dossier", "--kernel", MANGLED_40, "--arch", "sm_120a",
                "--profile-json", str(prof_low), "--world-model", str(wm), "--json",
            ])
            self.assertEqual(d3.returncode, 3, d3.stdout)
            self.assertEqual(json.loads(d3.stdout)["gate"]["status"], "BLOCK_INSUFFICIENT_ROI")

    def test_sol_headroom_general_ge15_vs_campaign_strict_gt15(self) -> None:
        # Exactly 15.0% headroom (85.0% SOL): general >=15% PASSES, campaign strict >15% BLOCKS!
        g_gen = evaluate_pre_gate(sol_bw_pct=85.0, sol_headroom_strict=False)
        self.assertTrue(g_gen["passed"])
        self.assertEqual(g_gen["sol_headroom_comparator"], ">=")

        g_strict_eq = evaluate_pre_gate(sol_bw_pct=85.0, sol_headroom_strict=True)
        self.assertFalse(g_strict_eq["passed"])
        self.assertEqual(g_strict_eq["status"], "BLOCK_INSUFFICIENT_ROI")
        self.assertEqual(g_strict_eq["sol_headroom_comparator"], ">")

        g_strict_ok = evaluate_pre_gate(sol_bw_pct=84.99, sol_headroom_strict=True)
        self.assertTrue(g_strict_ok["passed"])

        # CLI verification of --strict-sol-headroom (using measured NCU profile evidence per C09)
        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            prof_85 = Path(td) / "prof_85.json"
            prof_85.write_text(
                json.dumps({"ok": True, "kernel_metrics": {"ok": True, "kernels": [{"kernel": "k_edge", "sol_bw_pct": 85.0}]}}),
                encoding="utf-8",
            )
            prof_849 = Path(td) / "prof_849.json"
            prof_849.write_text(
                json.dumps({"ok": True, "kernel_metrics": {"ok": True, "kernels": [{"kernel": "k_edge", "sol_bw_pct": 84.9}]}}),
                encoding="utf-8",
            )
            r_gen = _cli(["dossier", "--kernel", "k_edge", "--arch", "sm_120a", "--profile-json", str(prof_85), "--world-model", str(wm), "--json"])
            self.assertEqual(r_gen.returncode, 0, r_gen.stdout)
            r_strict = _cli([
                "dossier", "--kernel", "k_edge", "--arch", "sm_120a",
                "--profile-json", str(prof_85), "--strict-sol-headroom", "--world-model", str(wm), "--json",
            ])
            self.assertEqual(r_strict.returncode, 3, r_strict.stdout)
            self.assertEqual(json.loads(r_strict.stdout)["gate"]["status"], "BLOCK_INSUFFICIENT_ROI")
            r_strict_ok = _cli([
                "dossier", "--kernel", "k_edge", "--arch", "sm_120a",
                "--profile-json", str(prof_849), "--strict-sol-headroom", "--world-model", str(wm), "--json",
            ])
            self.assertEqual(r_strict_ok.returncode, 0, r_strict_ok.stdout)


class TestPhase2Review_P0_2_SqliteMangledLinkageAndUnifiedAttempts(unittest.TestCase):
    """P0-2: SQLite mangledName <-> cubin linkage and symmetric 2-attempt cap across spellings."""

    def _make_analysis(self, mangled_list: list[str]) -> dict:
        return {
            "ok": True,
            "arch": "sm_120a",
            "kernels": [
                {
                    "kernel": m,
                    "registers": 64,
                    "smem_bytes": 1024,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "stack_bytes": 0,
                    "bar_sync_count": 1,
                    "occupancy": {"theoretical_occupancy_pct": 50.0, "active_blocks_per_sm": 6},
                    "instructions": {"source": "sass"},
                    "heuristics": [],
                    "fp8_nvfp4_isa_notes": [],
                }
                for m in mangled_list
            ],
        }

    def test_symmetric_attempt_cap_across_mangled_and_nsight_spellings_and_overload_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            db = tdp / "trace.sqlite"
            _create_synthetic_nsys_sqlite(
                db,
                [
                    (1_000_000, 11_000_000, MANGLED_40, DEMANGLED_40, "mmvq_multi_kernel", (4352, 1, 1), (32, 4, 1), 0, 0),
                    (12_000_000, 17_000_000, MANGLED_40, DEMANGLED_40, "mmvq_multi_kernel", (1280, 1, 1), (32, 4, 1), 0, 0),
                    (18_000_000, 28_000_000, MANGLED_8, DEMANGLED_8, "mmvq_multi_kernel", (1280, 1, 1), (32, 4, 1), 0, 0),
                ],
            )
            prof_p = tdp / "prof.json"
            ana_p = tdp / "ana.json"
            ana_p.write_text(json.dumps(self._make_analysis([MANGLED_40, MANGLED_8])), encoding="utf-8")
            p_pr = _cli(["profile", "--nsys-sqlite", str(db), "--app-wall-ms", "100.0", "--out", str(prof_p)])
            self.assertEqual(p_pr.returncode, 0, p_pr.stderr)
            prof_obj = json.loads(prof_p.read_text(encoding="utf-8"))
            # Verify per-geometry breakdown is retained on MANGLED_40
            row_40 = [r for r in prof_obj["timeline"]["top_kernels"] if r["mangled_name"] == MANGLED_40][0]
            self.assertEqual(len(row_40["geometries"]), 2)
            self.assertEqual(row_40["geometries"][0]["grid"], [4352, 1, 1])

            # Direction A: 2 REJECTs recorded under MANGLED_40 -> blocks BOTH MANGLED_40 AND DEMANGLED_40!
            wm_a = tdp / "wm_a.json"
            # Verify static analysis attaches to dossier under BOTH spellings before cap
            d_init = _cli([
                "dossier", "--kernel", DEMANGLED_40, "--arch", "sm_120a",
                "--analysis-json", str(ana_p), "--profile-json", str(prof_p),
                "--world-model", str(wm_a), "--json",
            ])
            self.assertEqual(d_init.returncode, 0, d_init.stdout)
            d_init_obj = json.loads(d_init.stdout)
            self.assertIn("regs=`64`", d_init_obj["markdown"])
            self.assertEqual(d_init_obj["canonical_kernel"], canonical_kernel_id(MANGLED_40))

            for aid in ("a1", "a2"):
                r_add = _cli([
                    "world-model", "add", "--file", str(wm_a), "--target", MANGLED_40,
                    "--profile-json", str(prof_p), "--id", aid, "--kind", "structural",
                    "--hypothesis", f"hyp {aid}", "--status", "REJECT",
                ])
                self.assertEqual(r_add.returncode, 0, r_add.stderr)

            for spelling in (MANGLED_40, DEMANGLED_40):
                d_blk = _cli([
                    "dossier", "--kernel", spelling, "--arch", "sm_120a",
                    "--analysis-json", str(ana_p), "--profile-json", str(prof_p),
                    "--world-model", str(wm_a), "--json",
                ])
                self.assertEqual(d_blk.returncode, 3, f"Direction A failed to block {spelling!r}: {d_blk.stdout}")
                self.assertEqual(json.loads(d_blk.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # Distinct overload <8,8,0> STILL PASSES (zero false transfer!)
            d_other = _cli([
                "dossier", "--kernel", DEMANGLED_8, "--arch", "sm_120a",
                "--analysis-json", str(ana_p), "--profile-json", str(prof_p),
                "--world-model", str(wm_a), "--json",
            ])
            self.assertEqual(d_other.returncode, 0, d_other.stdout)

            # Direction B: 2 REJECTs recorded directly under DEMANGLED_40 (without profile!) ->
            # once SQLite profile links DEMANGLED_40 <-> MANGLED_40, BOTH spellings MUST BLOCK!
            wm_b = tdp / "wm_b.json"
            for aid in ("b1", "b2"):
                r_add = _cli([
                    "world-model", "add", "--file", str(wm_b), "--target", DEMANGLED_40,
                    "--id", aid, "--kind", "structural", "--hypothesis", f"hyp {aid}", "--status", "REJECT",
                ])
                self.assertEqual(r_add.returncode, 0, r_add.stderr)

            for spelling in (MANGLED_40, DEMANGLED_40):
                d_blk_b = _cli([
                    "dossier", "--kernel", spelling, "--arch", "sm_120a",
                    "--analysis-json", str(ana_p), "--profile-json", str(prof_p),
                    "--world-model", str(wm_b), "--json",
                ])
                self.assertEqual(d_blk_b.returncode, 3, f"Direction B failed to block {spelling!r}: {d_blk_b.stdout}")
                self.assertEqual(json.loads(d_blk_b.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

    def test_ambiguous_multi_tu_anonymous_namespace_fails_closed(self) -> None:
        # Two distinct translation units with the same Nsight <unnamed> demangled spelling MUST fail closed!
        self.assertNotEqual(canonical_kernel_id(MANGLED_40), canonical_kernel_id(MANGLED_40_TU2))
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            db = tdp / "two_tu.sqlite"
            _create_synthetic_nsys_sqlite(
                db,
                [
                    (1_000_000, 11_000_000, MANGLED_40, DEMANGLED_40, "mmvq_multi_kernel", (4352, 1, 1), (32, 4, 1), 0, 0),
                    (12_000_000, 22_000_000, MANGLED_40_TU2, DEMANGLED_40, "mmvq_multi_kernel", (4352, 1, 1), (32, 4, 1), 0, 0),
                ],
            )
            prof = run_profile(nsys_sqlite_path=db, app_wall_ms=100.0)
            wm = tdp / "wm_tu.json"
            # Querying ambiguous demangled <unnamed> spelling MUST BLOCK with BLOCK_AMBIGUOUS_KERNEL!
            d_amb = build_dossier(kernel_name=DEMANGLED_40, profile=prof, world_model_path=wm)
            self.assertFalse(d_amb["ok"])
            self.assertEqual(d_amb["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # Historical attempt under ambiguous <unnamed> blocks attributing to TU1!
            wm_hist = tdp / "wm_hist.json"
            record_attempt(wm_hist, target=DEMANGLED_40, attempt_id="h1", kind="structural", hypothesis="x", status="REJECT")
            d_hist_amb = build_dossier(kernel_name=MANGLED_40, profile=prof, world_model_path=wm_hist)
            self.assertFalse(d_hist_amb["ok"])
            self.assertEqual(d_hist_amb["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # Clean exact mangled query for TU1 (no ambiguous history) stays isolated and PASSES!
            wm_clean = tdp / "wm_clean.json"
            d_tu1 = build_dossier(kernel_name=MANGLED_40, profile=prof, world_model_path=wm_clean)
            self.assertTrue(d_tu1["ok"], d_tu1)

    def test_archived_epoch219_readonly_regression(self) -> None:
        ep_env = os.environ.get("CUDA_XRAY_TEST_EP219_DIR")
        ep_dir = Path(ep_env) if ep_env else None
        if ep_dir is None:
            self.skipTest("CUDA_XRAY_TEST_EP219_DIR not set; external epoch 219 archive unavailable")
        probe_db = ep_dir / "baseline_probe_nsys.sqlite"
        dense_db = ep_dir / "basalt_dense_window.sqlite"
        ana_file = ep_dir / "iq_mmvq_analyze.json"
        if not (probe_db.is_file() and dense_db.is_file() and ana_file.is_file()):
            self.skipTest(f"External epoch 219 archive unavailable: {ep_dir}")

        sha_before = {p: _sha256_file(p) for p in (probe_db, dense_db, ana_file)}
        try:
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                # 1. baseline_probe_nsys.sqlite without app-wall-ms -> GPU span ~11.06% MUST NOT authorize!
                prof_probe = run_profile(nsys_sqlite_path=probe_db)
                self.assertTrue(prof_probe["ok"])
                self.assertTrue(prof_probe["timeline"]["gpu_trace_span_established"])
                self.assertFalse(prof_probe["timeline"]["whole_application_e2e_established"])
                ana_obj = json.loads(ana_file.read_text(encoding="utf-8"))
                wm = tdp / "wm_ep.json"
                d_probe = build_dossier(
                    kernel_name=DEMANGLED_40,
                    arch="sm_120a",
                    analysis=ana_obj,
                    profile=prof_probe,
                    world_model_path=wm,
                )
                self.assertFalse(d_probe["ok"])
                self.assertEqual(d_probe["gate"]["status"], "BLOCK_MISSING_EVIDENCE")
                self.assertIn("regs=`72`", d_probe["markdown"])
                self.assertIn("Cutting regs 72->64", d_probe["markdown"])
                self.assertEqual(d_probe["canonical_kernel"], canonical_kernel_id(MANGLED_40))

                # 2. basalt_dense_window.sqlite separates (4352,1,1) vs (1280,1,1) geometries & links cubin!
                tl_dense = parse_nsys_sqlite(dense_db)
                self.assertTrue(tl_dense["ok"])
                row_40 = [r for r in tl_dense["top_kernels"] if r["mangled_name"] == MANGLED_40][0]
                grids = {tuple(g["grid"]): g["calls"] for g in row_40["geometries"]}
                self.assertEqual(grids.get((4352, 1, 1)), 53)
                self.assertEqual(grids.get((1280, 1, 1)), 53)

                # 3. Impossible app_wall_ms (100 ms < 381.815 ms runtime API span) MUST be rejected!
                with self.assertRaises(ValueError):
                    run_profile(nsys_sqlite_path=probe_db, app_wall_ms=100.0)

                # 4. 2 historical REJECTs under mangled block Nsight spelling on archived data!
                record_attempt(wm, target=MANGLED_40, attempt_id="a1", kind="structural", hypothesis="h1", status="REJECT")
                record_attempt(wm, target=MANGLED_40, attempt_id="a2", kind="structural", hypothesis="h2", status="REJECT")
                prof_with_app = run_profile(nsys_sqlite_path=probe_db, app_wall_ms=390.0)
                for sp in (MANGLED_40, DEMANGLED_40):
                    d_cap = build_dossier(
                        kernel_name=sp, arch="sm_120a", analysis=ana_obj, profile=prof_with_app, world_model_path=wm
                    )
                    self.assertFalse(d_cap["ok"])
                    self.assertEqual(d_cap["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
        finally:
            for p, h in sha_before.items():
                self.assertEqual(_sha256_file(p), h, f"Archived epoch219 file {p} MUST remain immutable!")


class TestPhase2Review_P1_TelemetryRetentionAndImmutableDigests(unittest.TestCase):
    """P1-2 & P1-3: Retain raw NVML readings/intervals/controller windows/warmups & immutable digests on ALL returns."""

    def _make_spec_and_receipt(self, tdp: Path) -> tuple[dict, Path]:
        b0 = tdp / "base.bin"
        b1 = tdp / "cand.bin"
        b0.write_bytes(b"BASE_BIN_V2")
        b1.write_bytes(b"CAND_BIN_V2")
        uuid = "GPU-8990478f-91ee-1f6c-881d-9a42e95fe4c6"
        tc = {"cuda_version": "13.1.115", "sm_arch": "sm_120a", "cxx_id": "GNU", "cxx_version": "15.2.0", "flags": ["-O3"]}
        spec = {
            "id": "p1_audit_spec",
            "output_dtype": "f32",
            "parity_mode": "bit_exact",
            "atol": 0.0,
            "rtol": 0.0,
            "canary_bytes": 64,
            "seed": 42,
            "output_elements": "N",
            "base_shape": {"N": 64},
            "inputs": [{"name": "x", "elements": "N", "dtype": "f32", "init": "rand"}],
            "device": {"name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "sm_arch": "sm_120a", "device_index": 0, "device_uuid": uuid, "l2_cache_mib": 128.0},
            "toolchain": tc,
            "variants": [
                {"label": "base", "binary": str(b0), "function_name": "k_base", "toolchain": tc},
                {"label": "cand", "binary": str(b1), "function_name": "k_cand", "toolchain": tc},
            ],
        }

        def _diff_exec(variant, shape, inputs, guarded_in, canary_bytes, output_bytes):
            # Bitwise-identical deterministic output wrapped in the exact leading & trailing canaries
            lead = guarded_in[:canary_bytes]
            trail = guarded_in[-canary_bytes:]
            out = lead + bytes([0x3F] * output_bytes) + trail
            return True, out, {k: bytes(v) for k, v in inputs.items()}, ""

        rec_p = tdp / "diff_receipt.json"
        rec = run_diff_test(spec, out_path=rec_p, exec_fn=_diff_exec)
        self.assertTrue(rec["ok"], rec)
        return spec, rec_p

    def test_raw_telemetry_retention_and_immutable_digests_on_picked_drift_nowinner_and_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            spec, rec_p = self._make_spec_and_receipt(tdp)
            cache_p = tdp / "pick.json"
            uuid = spec["device"]["device_uuid"]

            def _make_bench(*, cand_us: float, drift_temp: bool = False, bad_warmup_exec: bool = False):
                slot_idx = [0]

                def _bench(variant, slot, is_warmup, flush_mib, run_nonce=""):
                    t0 = time.time()
                    time.sleep(0.002)
                    t_req = time.time()
                    time.sleep(0.001)
                    t_ack = time.time()
                    time.sleep(0.002)
                    t1 = time.time()
                    if not is_warmup:
                        slot_idx[0] += 1
                    temp_v = 55.0 + (12.0 if (drift_temp and not is_warmup and slot_idx[0] > 3) else 0.0)
                    dur = 100.0 if variant["label"] == "base" else cand_us
                    return {
                        "ok": True,
                        "mode": "bench",
                        "variant": variant["label"],
                        "sm_arch": "sm_120a",
                        "device": spec["device"]["name"],
                        "device_index": 0,
                        "device_uuid": uuid,
                        "dtype": "f32",
                        "N": 64,
                        "output_elements": 64,
                        "slot": slot,
                        "run_nonce": run_nonce,
                        "warmup": 2,
                        "warmup_executed": 0 if bad_warmup_exec else 2,
                        "prewarm_iters_executed": 5,
                        "iters": 4,
                        "raw_samples_us": [dur, dur, dur, dur],
                        "median_us": dur,
                        "l2_cache_bytes": 134_217_728,
                        "l2_flushed_bytes": int(flush_mib) * 1024 * 1024,
                        "measurement_start_s": t0,
                        "measurement_end_s": t1,
                        "telemetry_device_uuid": uuid,
                        "telemetry_sample_intervals_s": [[t_req, t_ack]],
                        "telemetry_timestamps_s": [t_ack],
                        "telemetry_samples": [
                            {"t_req_s": t_req, "t_ack_s": t_ack, "uuid": uuid, "clock_sm_mhz": 2610.0, "power_w": 180.0, "temp_c": temp_v}
                        ],
                        "clock_sm_mhz": 2610.0,
                        "power_w": 180.0,
                        "temp_c": temp_v,
                        "input_digest_sha256": "a" * 64,
                    }

                return _bench

            # 1. PICKED run: retains raw telemetry_samples, controller windows, warmup fields, and pre/post cache hashes
            r_pick = run_pick(
                spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                cache_path=cache_p, bench_fn=_make_bench(cand_us=80.0),
            )
            self.assertTrue(r_pick["ok"], r_pick)
            self.assertEqual(r_pick["status"], "PICKED")
            self.assertFalse(r_pick["cache_existed_before"])
            self.assertTrue(r_pick["cache_existed_after"])
            self.assertEqual(r_pick["cache_sha256_after"], _sha256_file(cache_p))
            self.assertFalse(r_pick["cache_preserved_byte_for_byte"])
            self.assertEqual(len(r_pick["warmup_runs"]), 4)
            s0 = r_pick["raw_samples"][0]
            self.assertEqual(len(s0["telemetry_samples"]), 1)
            self.assertEqual(len(s0["telemetry_sample_intervals_s"]), 1)
            self.assertEqual(s0["telemetry_device_uuid"], uuid)
            self.assertLessEqual(s0["controller_start_s"], s0["controller_end_s"])
            self.assertEqual(s0["warmup_requested"], 2)
            self.assertEqual(s0["warmup_executed"], 2)
            self.assertEqual(s0["prewarm_iters_executed"], 5)
            self.assertEqual(s0["input_digest_sha256"], "a" * 64)

            cache_sha_valid = _sha256_file(cache_p)

            # 2. REJECTED_DRIFT run: emits full immutable digests + raw telemetry + proves cache untouched!
            r_drift = run_pick(
                spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                cache_path=cache_p, bench_fn=_make_bench(cand_us=80.0, drift_temp=True),
            )
            self.assertFalse(r_drift["ok"])
            self.assertEqual(r_drift["status"], "REJECTED_DRIFT")
            self.assertTrue(r_drift["manifest_sha256"])
            self.assertTrue(r_drift["workload_digest"])
            self.assertTrue(r_drift["shapes_digest"])
            self.assertTrue(r_drift["diff_receipt_sha256"])
            self.assertEqual(set(r_drift["variant_hashes"].keys()), {"base", "cand"})
            self.assertEqual(len(r_drift["raw_samples"][0]["telemetry_samples"]), 1)
            self.assertEqual(r_drift["cache_sha256_before"], cache_sha_valid)
            self.assertEqual(r_drift["cache_sha256_after"], cache_sha_valid)
            self.assertTrue(r_drift["cache_preserved_byte_for_byte"])
            self.assertEqual(_sha256_file(cache_p), cache_sha_valid)

            # 3. NO_WINNER run: emits full immutable digests + proves cache untouched!
            r_tie = run_pick(
                spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                cache_path=cache_p, bench_fn=_make_bench(cand_us=100.0),
            )
            self.assertTrue(r_tie["ok"])
            self.assertEqual(r_tie["status"], "NO_WINNER")
            self.assertTrue(r_tie["cache_preserved_byte_for_byte"])
            self.assertEqual(r_tie["cache_sha256_before"], cache_sha_valid)
            self.assertEqual(r_tie["cache_sha256_after"], cache_sha_valid)
            self.assertEqual(len(r_tie["raw_samples"][0]["telemetry_samples"]), 1)

            # 4. Dishonest warmup_executed=0 < warmup=2 -> REFUSED_RUNNER_MISMATCH with digests & untouched cache!
            r_bad_w = run_pick(
                spec, diff_receipt=rec_p, rounds=3, warmup=2, l2_flush_mib=256,
                cache_path=cache_p, bench_fn=_make_bench(cand_us=80.0, bad_warmup_exec=True),
            )
            self.assertFalse(r_bad_w["ok"])
            self.assertEqual(r_bad_w["status"], "REFUSED_RUNNER_MISMATCH")
            self.assertTrue(r_bad_w["manifest_sha256"])
            self.assertTrue(r_bad_w["cache_preserved_byte_for_byte"])


class TestPhase2Review_P1_4_Cuda131CaptureLimitationDocs(unittest.TestCase):
    """P1-4: Explicitly document CUDA 13.1 __cudaLaunchKernel@libcudart.so.13 LD_PRELOAD unsupported status."""

    def test_capture_reports_cuda131_limitation_and_recommends_nsys(self) -> None:
        res = capture_from_command(
            ["true"],
            ld_preload="/fake/libcuda_xray_capture.so",
            runner=lambda cmd, env: (0, "", ""),
        )
        self.assertFalse(res["ok"])
        self.assertIn("__cudaLaunchKernel@libcudart.so.13", res.get("interposition_limitations", ""))
        self.assertIn("UNSUPPORTED", res.get("interposition_limitations", ""))
        self.assertIn("--nsys-sqlite", res.get("interposition_limitations", ""))
        self.assertIn("__cudaLaunchKernel@libcudart.so.13", res.get("error", ""))
        self.assertIn("--from-nsys", res.get("error", ""))


if __name__ == "__main__":
    unittest.main()
