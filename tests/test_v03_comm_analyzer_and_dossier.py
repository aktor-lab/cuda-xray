"""Offline CPU-only unit & adversarial tests for `comm_analyzer.py` and `dossier.py` comm regimes (v0.3.0 W2)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from cuda_xray.comm_analyzer import (
    CLOCK_SYNC_SCHEMA,
    COMM_ANALYSIS_SCHEMA,
    analyze_comm,
    extract_rank_trace,
    interval_difference_ns,
    interval_intersection_ns,
    interval_union_ns,
    merge_intervals,
    normalize_host_isa,
    verify_clock_sync,
)
from cuda_xray.dossier import (
    ALLOWED_HYPOTHESIS_CLASSES,
    STRICT_MAX_DOSSIER_BYTES,
    VALID_ATTEMPT_KINDS,
    build_dossier,
    record_attempt,
)


def _create_nsys_sqlite(
    path: Path,
    *,
    kernels: list[tuple[int, int, str, int, int, int]] | None = None,
    nvtx: list[tuple[int, int, str]] | None = None,
    syncs: list[tuple[int, int, int, int]] | None = None,
    runtime: list[tuple[int, int, str, int | None]] | None = None,
    gpu_uuid: str | None = None,
    dropped_count: int = 0,
    lost_records_meta: int = 0,
    omit_kernel_table: bool = False,
) -> Path:
    """Create a realistic synthetic Nsight Systems SQLite database for offline testing."""
    con = sqlite3.connect(str(path))
    try:
        cur = con.cursor()
        cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        str_map: dict[str, int] = {}

        def _sid(text: str) -> int:
            if text not in str_map:
                nxt = len(str_map) + 1
                str_map[text] = nxt
                cur.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (nxt, text))
            return str_map[text]

        if not omit_kernel_table:
            cur.execute(
                """
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                    start INTEGER,
                    "end" INTEGER,
                    deviceId INTEGER,
                    contextId INTEGER,
                    streamId INTEGER,
                    correlationId INTEGER,
                    shortName INTEGER,
                    demangledName INTEGER,
                    mangledName INTEGER
                )
                """
            )
            for idx, (st, en, name, dev_id, ctx_id, strm_id) in enumerate(kernels or [], start=1):
                sid = _sid(name)
                cur.execute(
                    """
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
                    (start, "end", deviceId, contextId, streamId, correlationId, shortName, demangledName, mangledName)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (st, en, dev_id, ctx_id, strm_id, idx, sid, sid, sid),
                )

        if nvtx is not None:
            cur.execute(
                """
                CREATE TABLE NVTX_EVENTS (
                    start INTEGER,
                    "end" INTEGER,
                    text TEXT,
                    textId INTEGER
                )
                """
            )
            for st, en, txt in nvtx:
                cur.execute(
                    'INSERT INTO NVTX_EVENTS (start, "end", text, textId) VALUES (?, ?, ?, ?)',
                    (st, en, txt, _sid(txt)),
                )

        if syncs is not None:
            cur.execute(
                """
                CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (
                    start INTEGER,
                    "end" INTEGER,
                    contextId INTEGER,
                    streamId INTEGER
                )
                """
            )
            for st, en, ctx_id, strm_id in syncs:
                cur.execute(
                    'INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start, "end", contextId, streamId) VALUES (?, ?, ?, ?)',
                    (st, en, ctx_id, strm_id),
                )

        if runtime is not None:
            cur.execute(
                """
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                    start INTEGER,
                    "end" INTEGER,
                    nameId INTEGER,
                    correlationId INTEGER
                )
                """
            )
            for st, en, rname, corr_id in runtime:
                cur.execute(
                    'INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start, "end", nameId, correlationId) VALUES (?, ?, ?, ?)',
                    (st, en, _sid(rname), corr_id),
                )

        if gpu_uuid is not None:
            cur.execute("CREATE TABLE TARGET_INFO_GPU (id INTEGER, uuid TEXT)")
            cur.execute("INSERT INTO TARGET_INFO_GPU (id, uuid) VALUES (0, ?)", (gpu_uuid,))

        if dropped_count > 0:
            cur.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_DROPPED (numDropped INTEGER)")
            cur.execute("INSERT INTO CUPTI_ACTIVITY_KIND_DROPPED (numDropped) VALUES (?)", (dropped_count,))

        if lost_records_meta > 0:
            cur.execute("CREATE TABLE ANALYSIS_DETAILS (lost_records INTEGER)")
            cur.execute("INSERT INTO ANALYSIS_DETAILS (lost_records) VALUES (?)", (lost_records_meta,))

        con.commit()
    finally:
        con.close()
    return path


def _make_sync_receipt(
    ranks: dict[str, dict[str, object]],
    *,
    method: str = "ptp_chrony_receipt",
    schema: str = CLOCK_SYNC_SCHEMA,
) -> dict[str, object]:
    return {
        "schema": schema,
        "method": method,
        "ranks": ranks,
    }


def _make_passing_profile(
    *,
    kernel: str = "my_gemm",
    sol_bw_pct: float = 60.0,
    sol_compute_pct: float = 35.0,
    app_e2e_share_pct: float | None = 20.0,
    device_uuid: str | None = "GPU-11111111-2222-3333-4444-555555555555",
) -> dict[str, object]:
    tl: dict[str, object] = {
        "ok": True,
        "gpu_trace_span_established": True,
        "whole_application_e2e_established": app_e2e_share_pct is not None,
        "multi_device": False,
        "host_gap_pct": 4.0,
        "overlap_ratio": 1.0,
        "app_wall_us": 10000.0 if app_e2e_share_pct is not None else None,
        "attributed_device_uuid": device_uuid,
        "observed_device_uuids": [device_uuid] if device_uuid else [],
        "top_kernels": [
            {
                "kernel": kernel,
                "short_name": kernel,
                "exclusive_us": (app_e2e_share_pct * 100.0) if app_e2e_share_pct is not None else 2000.0,
                "exclusive_share_pct": 25.0,
                "gpu_span_share_pct": 25.0,
                "app_e2e_share_pct": app_e2e_share_pct,
            }
        ],
    }
    return {
        "ok": True,
        "device_uuid": device_uuid,
        "kernel_metrics": {
            "ok": True,
            "kernel": kernel,
            "sol_bw_pct": sol_bw_pct,
            "sol_compute_pct": sol_compute_pct,
            "achieved_occupancy_pct": 55.0,
            "l1_hit_pct": 45.0,
            "l2_hit_pct": 75.0,
            "duration_us": 120.0,
            "top_stalls": [{"stall": "long_scoreboard", "value": 35.0, "unit": "%"}],
            "roofline": {
                "dram_bytes_measured": 64e6,
                "roofline_floor_us": 36.0,
                "roofline_gap_ratio": 3.3,
                "dram_amplification_ratio": 1.1,
            },
        },
        "timeline": tl,
        "missing_metrics": [],
    }


class TestIntervalSweepLineEngine(unittest.TestCase):
    def test_exact_overlapping_intervals_4_over_15(self) -> None:
        # Astra C7: C = [0,10) U [5,15), K = [8,12) -> |C|=15, |C n K|=4, |C \ K|=11, overlap=4/15
        c = [(0, 10), (5, 15)]
        k = [(8, 12)]
        self.assertEqual(merge_intervals(c), [(0, 15)])
        self.assertEqual(interval_union_ns(c), 15)
        self.assertEqual(interval_intersection_ns(c, k), 4)
        self.assertEqual(interval_difference_ns(c, k), 11)
        self.assertAlmostEqual(interval_intersection_ns(c, k) / interval_union_ns(c), 4.0 / 15.0, places=12)

    def test_interval_engine_contiguous_degenerate_and_type_rejection(self) -> None:
        self.assertEqual(merge_intervals([(10, 10), (15, 5), (0, 5), (5, 10), (20, 25)]), [(0, 10), (20, 25)])
        self.assertEqual(interval_union_ns([]), 0)
        self.assertEqual(interval_intersection_ns([(0, 10)], [(10, 20)]), 0)
        with self.assertRaises(ValueError):
            merge_intervals([(0.0, 10.0)])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            merge_intervals([(False, True)])  # type: ignore[list-item]

    def test_normalize_host_isa(self) -> None:
        self.assertEqual(normalize_host_isa("x86_64"), "x86_64")
        self.assertEqual(normalize_host_isa("AMD64"), "x86_64")
        self.assertEqual(normalize_host_isa("aarch64"), "aarch64")
        self.assertEqual(normalize_host_isa("arm64"), "aarch64")
        self.assertEqual(normalize_host_isa("riscv64"), "riscv64")


class TestTraceExtractionSQLiteAndCSV(unittest.TestCase):
    def test_sqlite_read_only_extraction_and_nccl_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = _create_nsys_sqlite(
                Path(td) / "rank0.sqlite",
                kernels=[
                    (0, 10_000, "ncclDevKernel_AllReduce_Sum_f16", 0, 1, 7),
                    (5_000, 15_000, "ncclAllGather_ring", 0, 1, 8),
                    (8_000, 12_000, "ampere_fp16_gemm", 0, 1, 9),
                ],
                gpu_uuid="GPU-11111111-2222-3333-4444-555555555555",
            )
            # Mark file read-only to prove safe ?mode=ro opening never writes!
            os.chmod(db, 0o444)
            try:
                tr = extract_rank_trace(db, rank_id="rank0")
                self.assertTrue(tr["ok"])
                self.assertEqual(len(tr["comm_events"]), 2)
                self.assertEqual(len(tr["compute_events"]), 1)
                self.assertEqual(tr["device_uuids"], ["GPU-11111111-2222-3333-4444-555555555555"])

                res = analyze_comm({"rank0": db})
                self.assertTrue(res["ok"])
                self.assertEqual(res["schema"], COMM_ANALYSIS_SCHEMA)
                r0 = res["per_rank"][0]
                self.assertEqual(r0["comm_union_ns"], 15_000)
                self.assertEqual(r0["overlap_ns"], 4_000)
                self.assertEqual(r0["exposed_comm_ns"], 11_000)
                self.assertAlmostEqual(r0["comm_compute_overlap_ratio"], 4.0 / 15.0, places=12)
            finally:
                os.chmod(db, 0o644)

    def test_sqlite_custom_ibverbs_roce_doca_nvtx_no_nccl_kernels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = _create_nsys_sqlite(
                Path(td) / "verbs_r0.sqlite",
                kernels=[
                    (0, 6_000_000, "custom_gemm_kernel", 0, 1, 1),
                    (8_000_000, 10_000_000, "custom_epilogue_kernel", 0, 1, 1),
                ],
                nvtx=[
                    (4_000_000, 8_000_000, "ibv_post_send_ring_allreduce"),
                    (1_000_000, 2_000_000, "unrelated_dataload_marker"),
                ],
            )
            res = analyze_comm({"rank0": db})
            self.assertTrue(res["ok"])
            r0 = res["per_rank"][0]
            # Comm NVTX [4ms, 8ms) overlaps compute [0, 6ms) on [4ms, 6ms) = 2ms / 4ms = 50%
            self.assertEqual(r0["comm_union_ns"], 4_000_000)
            self.assertEqual(r0["overlap_ns"], 2_000_000)
            self.assertEqual(r0["exposed_comm_ns"], 2_000_000)
            self.assertAlmostEqual(r0["comm_compute_overlap_pct"], 50.0, places=3)
            self.assertEqual(res["comm_regime"], "COMM_BOUND")  # 2ms / 10ms = 20% exposed >= 15%

    def test_sqlite_rejects_missing_corrupt_and_missing_tables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1. Missing DB
            r_miss = analyze_comm({"rank0": tdp / "does_not_exist.sqlite"})
            self.assertFalse(r_miss["ok"])
            self.assertFalse(r_miss["authorized_for_dossier"])
            self.assertEqual(r_miss["exit_code"], 2)

            # 2. Corrupt non-SQLite DB
            corrupt = tdp / "corrupt.sqlite"
            corrupt.write_bytes(b"not a valid sqlite database payload!!")
            r_cor = analyze_comm({"rank0": corrupt})
            self.assertFalse(r_cor["ok"])
            self.assertFalse(r_cor["authorized_for_dossier"])

            # 3. Missing CUPTI_ACTIVITY_KIND_KERNEL table
            no_kern = _create_nsys_sqlite(tdp / "no_kern.sqlite", omit_kernel_table=True)
            r_nk = analyze_comm({"rank0": no_kern})
            self.assertFalse(r_nk["ok"])
            self.assertFalse(r_nk["authorized_for_dossier"])

    def test_sqlite_rejects_lost_records_and_pending_wal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1. CUPTI_ACTIVITY_KIND_DROPPED > 0
            db_drop = _create_nsys_sqlite(
                tdp / "dropped.sqlite",
                kernels=[(0, 1_000_000, "gemm", 0, 1, 1)],
                dropped_count=3,
            )
            r1 = analyze_comm({"rank0": db_drop})
            self.assertFalse(r1["ok"])
            self.assertFalse(r1["authorized_for_dossier"])
            self.assertTrue(any("dropped" in e.lower() or "lost" in e.lower() for e in r1["errors"]))

            # 2. ANALYSIS_DETAILS.lost_records > 0
            db_lost = _create_nsys_sqlite(
                tdp / "lost.sqlite",
                kernels=[(0, 1_000_000, "gemm", 0, 1, 1)],
                lost_records_meta=7,
            )
            r2 = analyze_comm({"rank0": db_lost})
            self.assertFalse(r2["ok"])
            self.assertTrue(any("lost_records" in e for e in r2["errors"]))

            # 3. Pending non-empty -wal file
            db_wal = _create_nsys_sqlite(
                tdp / "pending.sqlite",
                kernels=[(0, 1_000_000, "gemm", 0, 1, 1)],
            )
            Path(f"{db_wal}-wal").write_bytes(b"\x00" * 64)
            r3 = analyze_comm({"rank0": db_wal})
            self.assertFalse(r3["ok"])
            self.assertTrue(any("wal" in e.lower() for e in r3["errors"]))

    def test_context_and_stream_isolation_prevents_false_overlap(self) -> None:
        # Astra C11: reused streamId=7 in two distinct CUDA contexts MUST NOT overlap!
        with tempfile.TemporaryDirectory() as td:
            db = _create_nsys_sqlite(
                Path(td) / "ctx_iso.sqlite",
                kernels=[
                    (0, 10_000_000, "ncclDevKernel_AllReduce", 0, 1, 7),
                    (0, 10_000_000, "compute_gemm", 0, 2, 7),
                ],
            )
            res = analyze_comm({"rank0": db})
            self.assertTrue(res["ok"])
            r0 = res["per_rank"][0]
            self.assertTrue(r0["context_isolation_enforced"])
            self.assertTrue(r0["multi_context_isolated"])
            self.assertEqual(r0["overlap_ns"], 0)
            self.assertEqual(r0["exposed_comm_ns"], 10_000_000)
            self.assertEqual(r0["comm_compute_overlap_pct"], 0.0)

    def test_csv_cuda_gpu_trace_fixture(self) -> None:
        csv_text = (
            "Processing [trace.sqlite] with [cuda_gpu_trace.py]...\n"
            "Start (ns),Duration (ns),Device,Context,Strm,Name\n"
            "0,10000000,0,1,7,ncclDevKernel_AllReduce_Sum\n"
            "5000000,10000000,0,1,8,ncclAllReduce_ring\n"
            "8000000,4000000,0,1,9,gemm_fp16\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rank0.csv"
            p.write_text(csv_text, encoding="utf-8")
            res = analyze_comm({"rank0": p})
            self.assertTrue(res["ok"])
            r0 = res["per_rank"][0]
            self.assertEqual(r0["source_kind"], "csv")
            self.assertEqual(r0["comm_union_ns"], 15_000_000)
            self.assertEqual(r0["overlap_ns"], 4_000_000)
            self.assertAlmostEqual(r0["comm_compute_overlap_ratio"], 4.0 / 15.0, places=12)
            self.assertIn("rank0.nvtx_events", res["unavailable_fields"])

    def test_zero_comm_yields_null_overlap_not_fabricated_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = _create_nsys_sqlite(
                Path(td) / "compute_only.sqlite",
                kernels=[(0, 10_000_000, "pure_gemm", 0, 1, 1)],
            )
            res = analyze_comm({"rank0": db})
            self.assertTrue(res["ok"])
            self.assertIsNone(res["summary"]["comm_compute_overlap_pct"])
            self.assertIsNone(res["per_rank"][0]["comm_compute_overlap_ratio"])
            self.assertIn("summary.comm_compute_overlap_pct", res["unavailable_fields"])
            self.assertEqual(res["comm_regime"], "COMPUTE_OR_MEM_BOUND")


class TestClockSyncGateAndBarriers(unittest.TestCase):
    def test_missing_receipt_computes_local_overlap_but_blocks_global(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r0 = _create_nsys_sqlite(
                Path(td) / "r0.sqlite",
                kernels=[
                    (0, 10_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                    (5_000, 15_000, "ncclDevKernel_AllReduce", 0, 1, 2),
                    (8_000, 12_000, "gemm", 0, 1, 3),
                ],
            )
            r1 = _create_nsys_sqlite(
                Path(td) / "r1.sqlite",
                kernels=[
                    (0, 10_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                    (5_000, 15_000, "ncclDevKernel_AllReduce", 0, 1, 2),
                    (8_000, 12_000, "gemm", 0, 1, 3),
                ],
            )
            res = analyze_comm({"rank0": r0, "rank1": r1})
            self.assertFalse(res["ok"])
            self.assertFalse(res["authorized_for_dossier"])
            self.assertEqual(res["exit_code"], 2)
            self.assertEqual(res["clock_sync"]["code"], "CLOCK_SKEW_UNVERIFIED")
            self.assertEqual(res["comm_regime"], "UNVERIFIED")
            # Global cross-host metrics MUST remain None
            self.assertIsNone(res["summary"]["global_makespan_ms"])
            self.assertIsNone(res["summary"]["straggler_imbalance_pct"])
            self.assertIsNone(res["summary"]["straggler_rank"])
            # Local overlap STILL computed accurately!
            self.assertAlmostEqual(res["per_rank"][0]["comm_compute_overlap_ratio"], 4.0 / 15.0, places=12)
            self.assertAlmostEqual(res["summary"]["comm_compute_overlap_pct"], 100.0 * 4.0 / 15.0, places=3)

    def test_3ms_clock_skew_rejected_preserves_local_4_over_15(self) -> None:
        # Astra C7: C=[0,10)U[5,15), K=[8,12), clock skew 3 ms -> local overlap 4/15, no uncalibrated global ratio
        with tempfile.TemporaryDirectory() as td:
            r0 = _create_nsys_sqlite(
                Path(td) / "r0.sqlite",
                kernels=[
                    (0, 10_000_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                    (5_000_000, 15_000_000, "ncclDevKernel_AllReduce", 0, 1, 2),
                    (8_000_000, 12_000_000, "gemm", 0, 1, 3),
                ],
            )
            r1 = _create_nsys_sqlite(
                Path(td) / "r1.sqlite",
                kernels=[
                    (3_000_000, 13_000_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                    (8_000_000, 18_000_000, "ncclDevKernel_AllReduce", 0, 1, 2),
                    (11_000_000, 15_000_000, "gemm", 0, 1, 3),
                ],
            )
            receipt = _make_sync_receipt({
                "rank0": {"offset_us": 0.0, "root_dispersion_us": 20.0},
                "rank1": {"offset_us": 3000.0, "root_dispersion_us": 20.0},
            })
            res = analyze_comm({"rank0": r0, "rank1": r1}, clock_sync_receipt=receipt)
            self.assertFalse(res["ok"])
            self.assertFalse(res["authorized_for_dossier"])
            self.assertEqual(res["exit_code"], 2)
            self.assertEqual(res["clock_sync"]["code"], "CLOCK_SKEW_EXCEEDED")
            self.assertGreater(res["clock_sync"]["pairwise_bound_us"], 3000.0)
            self.assertIsNone(res["summary"]["global_makespan_ms"])
            self.assertIsNone(res["summary"]["straggler_rank"])
            self.assertAlmostEqual(res["per_rank"][0]["comm_compute_overlap_ratio"], 4.0 / 15.0, places=12)
            self.assertAlmostEqual(res["per_rank"][1]["comm_compute_overlap_ratio"], 4.0 / 15.0, places=12)

    def test_allow_unverified_skew_diagnostic_exit_0_still_unauthorized(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r0 = _create_nsys_sqlite(Path(td) / "r0.sqlite", kernels=[(0, 5_000_000, "ncclAllReduce", 0, 1, 1)])
            r1 = _create_nsys_sqlite(Path(td) / "r1.sqlite", kernels=[(0, 5_000_000, "ncclAllReduce", 0, 1, 1)])
            res = analyze_comm({"rank0": r0, "rank1": r1}, allow_unverified_skew=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["exit_code"], 0)
            self.assertFalse(res["authorized_for_dossier"])
            self.assertEqual(res["comm_regime"], "UNVERIFIED")
            self.assertIsNone(res["summary"]["global_makespan_ms"])
            self.assertIsNone(res["summary"]["straggler_rank"])

    def test_phase_bound_1us_passes_and_1_001us_rejected(self) -> None:
        # Astra C8: 20 us phase -> 5% bound = 1.0 us. Pairwise 1.0 us passes; 1.001 us fails!
        rec_pass = _make_sync_receipt({
            "rank0": {"half_width_us": 0.5},
            "rank1": {"half_width_us": 0.5},
        })
        cs_pass = verify_clock_sync(rec_pass, ["rank0", "rank1"], shortest_phase_us=20.0)
        self.assertTrue(cs_pass["verified"])
        self.assertTrue(cs_pass["authorized_for_dossier"])
        self.assertEqual(cs_pass["exit_code"], 0)
        self.assertAlmostEqual(cs_pass["tolerance_us"], 1.0, places=6)

        rec_fail = _make_sync_receipt({
            "rank0": {"half_width_us": 0.5005},
            "rank1": {"half_width_us": 0.5005},
        })
        cs_fail = verify_clock_sync(rec_fail, ["rank0", "rank1"], shortest_phase_us=20.0)
        self.assertFalse(cs_fail["verified"])
        self.assertFalse(cs_fail["authorized_for_dossier"])
        self.assertEqual(cs_fail["exit_code"], 2)
        self.assertEqual(cs_fail["code"], "CLOCK_SKEW_EXCEEDED")

    def test_drift_ppm_elapsed_s_expansion_pushes_over_bound(self) -> None:
        rec = _make_sync_receipt({
            "rank0": {"half_width_us": 0.3, "drift_ppm": 5.0, "elapsed_s": 0.1},
            "rank1": {"half_width_us": 0.3, "drift_ppm": 5.0, "elapsed_s": 0.1},
        })
        # Each rank eps = 0.3 + 0.5 = 0.8 us -> pairwise = 1.6 us > 1.0 us
        cs = verify_clock_sync(rec, ["rank0", "rank1"], shortest_phase_us=20.0)
        self.assertFalse(cs["verified"])
        self.assertEqual(cs["code"], "CLOCK_SKEW_EXCEEDED")
        self.assertAlmostEqual(cs["pairwise_bound_us"], 1.6, places=6)

    def test_backward_clock_step_and_missing_bracket_or_dispersion_rejected(self) -> None:
        # 1. Backward clock step
        rec_step = _make_sync_receipt({
            "rank0": {"offset_us": 2.0, "root_dispersion_us": 5.0},
            "rank1": {"offset_us": 2.0, "root_dispersion_us": 5.0, "step_detected": True},
        })
        cs_step = verify_clock_sync(rec_step, ["rank0", "rank1"])
        self.assertFalse(cs_step["verified"])
        self.assertEqual(cs_step["code"], "CLOCK_STEP_DETECTED")

        # 2. Missing root_dispersion_us
        rec_nodisp = _make_sync_receipt({
            "rank0": {"offset_us": 2.0},
            "rank1": {"offset_us": 2.0, "root_dispersion_us": 5.0},
        })
        cs_nd = verify_clock_sync(rec_nodisp, ["rank0", "rank1"])
        self.assertFalse(cs_nd["verified"])
        self.assertEqual(cs_nd["code"], "CLOCK_SKEW_UNVERIFIED")

        # 3. Missing closing bracket (only 1 bracket sample)
        rec_1br = _make_sync_receipt({
            "rank0": {"brackets": [{"t1_us": 0.0, "t2_us": 1.0, "t3_us": 1.2, "t4_us": 2.0}]},
            "rank1": {"brackets": [
                {"t1_us": 0.0, "t2_us": 1.0, "t3_us": 1.2, "t4_us": 2.0},
                {"t1_us": 100.0, "t2_us": 101.0, "t3_us": 101.2, "t4_us": 102.0},
            ]},
        })
        cs_1br = verify_clock_sync(rec_1br, ["rank0", "rank1"])
        self.assertFalse(cs_1br["verified"])
        self.assertEqual(cs_1br["code"], "CLOCK_SKEW_UNVERIFIED")

        # 4. Valid pre + post brackets pass!
        rec_2br = _make_sync_receipt({
            "rank0": {"brackets": [
                {"t1_us": 0.0, "t2_us": 0.4, "t3_us": 0.5, "t4_us": 0.9},
                {"t1_us": 1000.0, "t2_us": 1000.4, "t3_us": 1000.5, "t4_us": 1000.9},
            ]},
            "rank1": {"brackets": [
                {"t1_us": 0.0, "t2_us": 0.4, "t3_us": 0.5, "t4_us": 0.9},
                {"t1_us": 1000.0, "t2_us": 1000.4, "t3_us": 1000.5, "t4_us": 1000.9},
            ]},
        })
        cs_2br = verify_clock_sync(rec_2br, ["rank0", "rank1"], shortest_phase_us=20.0)
        self.assertTrue(cs_2br["verified"])
        self.assertLessEqual(cs_2br["pairwise_bound_us"], 1.0)

        # 5. Missing rank in receipt
        rec_missing_rank = _make_sync_receipt({"rank0": {"offset_us": 1.0, "root_dispersion_us": 2.0}})
        cs_mr = verify_clock_sync(rec_missing_rank, ["rank0", "rank1"])
        self.assertFalse(cs_mr["verified"])
        self.assertEqual(cs_mr["code"], "CLOCK_SKEW_UNVERIFIED")

    def test_barrier_nvtx_monotonicity_and_causal_inversion_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Valid synchronized barrier NVTX (no receipt needed when barrier_nvtx supplied)
            r0_ok = _create_nsys_sqlite(
                tdp / "b0_ok.sqlite",
                kernels=[(0, 5_000_000, "gemm", 0, 1, 1), (5_000_000, 10_000_000, "ncclAllReduce", 0, 1, 1)],
                nvtx=[(5_000_000, 10_000_000, "allreduce_barrier")],
            )
            r1_ok = _create_nsys_sqlite(
                tdp / "b1_ok.sqlite",
                kernels=[(0, 5_000_000, "gemm", 0, 1, 1), (5_000_000, 10_010_000, "ncclAllReduce", 0, 1, 1)],
                nvtx=[(5_000_000, 10_010_000, "allreduce_barrier")],
            )
            res_ok = analyze_comm({"rank0": r0_ok, "rank1": r1_ok}, barrier_nvtx="allreduce_barrier")
            self.assertTrue(res_ok["ok"])
            self.assertTrue(res_ok["clock_sync"]["verified"])
            self.assertEqual(res_ok["clock_sync"]["method"], "barrier_nvtx")

            # Causal inversion: rank0 finishes collective at 2.0 ms BEFORE rank1 even enters at 4.0 ms!
            r0_inv = _create_nsys_sqlite(
                tdp / "b0_inv.sqlite",
                kernels=[(0, 2_000_000, "ncclAllReduce", 0, 1, 1)],
                nvtx=[(0, 2_000_000, "allreduce_barrier")],
            )
            r1_inv = _create_nsys_sqlite(
                tdp / "b1_inv.sqlite",
                kernels=[(4_000_000, 6_000_000, "ncclAllReduce", 0, 1, 1)],
                nvtx=[(4_000_000, 6_000_000, "allreduce_barrier")],
            )
            # Rejected both via barrier_nvtx AND even if a nominal receipt was supplied!
            res_inv1 = analyze_comm({"rank0": r0_inv, "rank1": r1_inv}, barrier_nvtx="allreduce_barrier")
            self.assertFalse(res_inv1["ok"])
            self.assertEqual(res_inv1["clock_sync"]["code"], "CAUSAL_INVERSION_DETECTED")
            self.assertFalse(res_inv1["authorized_for_dossier"])

            good_rec = _make_sync_receipt({
                "rank0": {"offset_us": 0.0, "root_dispersion_us": 5.0},
                "rank1": {"offset_us": 0.0, "root_dispersion_us": 5.0},
            })
            res_inv2 = analyze_comm({"rank0": r0_inv, "rank1": r1_inv}, clock_sync_receipt=good_rec)
            self.assertFalse(res_inv2["ok"])
            self.assertEqual(res_inv2["clock_sync"]["code"], "CAUSAL_INVERSION_DETECTED")
            self.assertFalse(res_inv2["authorized_for_dossier"])


class TestAttributionAndRegimes(unittest.TestCase):
    def test_straggler_victim_vs_late_producer_compute_skew(self) -> None:
        # Astra C9a: Rank 3 producer late by 8 ms due to compute skew; ranks 0-2 poll 9 ms in NCCL (victims!)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            traces = {}
            for rk in ("rank0", "rank1", "rank2"):
                traces[rk] = _create_nsys_sqlite(
                    tdp / f"{rk}.sqlite",
                    kernels=[
                        (0, 1_000_000, "fwd_gemm", 0, 1, 1),
                        (1_000_000, 10_000_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                    ],
                )
            traces["rank3"] = _create_nsys_sqlite(
                tdp / "rank3.sqlite",
                kernels=[
                    (0, 9_000_000, "fwd_gemm_skewed", 0, 1, 1),
                    (9_000_000, 10_000_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                ],
            )
            receipt = _make_sync_receipt({
                rk: {"offset_us": 1.0, "root_dispersion_us": 3.0} for rk in traces
            })
            res = analyze_comm(traces, clock_sync_receipt=receipt)
            self.assertTrue(res["ok"])
            self.assertTrue(res["authorized_for_dossier"])
            self.assertEqual(res["comm_regime"], "STRAGGLER_BOUND")
            self.assertEqual(res["summary"]["straggler_rank"], "rank3")
            self.assertEqual(res["summary"]["straggler_cause"], "compute_skew")
            self.assertIn("rank0", res["summary"]["victim_ranks"])
            self.assertNotIn("rank3", res["summary"]["victim_ranks"])
            self.assertAlmostEqual(res["summary"]["straggler_imbalance_pct"], 80.0, places=2)

    def test_straggler_host_launch_delay_not_network_or_compute(self) -> None:
        # Astra C9b: Rank 3 finishes compute at 1 ms, then has 8 ms host-enqueue/sync stall before collective!
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            traces = {}
            for rk in ("rank0", "rank1", "rank2"):
                traces[rk] = _create_nsys_sqlite(
                    tdp / f"{rk}.sqlite",
                    kernels=[
                        (0, 1_000_000, "fwd_gemm", 0, 1, 1),
                        (1_000_000, 10_000_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                    ],
                )
            traces["rank3"] = _create_nsys_sqlite(
                tdp / "rank3.sqlite",
                kernels=[
                    (0, 1_000_000, "fwd_gemm", 0, 1, 1),
                    (9_000_000, 10_000_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                ],
                runtime=[
                    (1_000_000, 9_000_000, "cudaStreamSynchronize", None),
                ],
            )
            receipt = _make_sync_receipt({
                rk: {"offset_us": 1.0, "root_dispersion_us": 3.0} for rk in traces
            })
            res = analyze_comm(traces, clock_sync_receipt=receipt)
            self.assertTrue(res["ok"])
            self.assertEqual(res["comm_regime"], "STRAGGLER_BOUND")
            self.assertEqual(res["summary"]["straggler_rank"], "rank3")
            self.assertEqual(res["summary"]["straggler_cause"], "host_launch_delay")
            self.assertNotEqual(res["comm_regime"], "COMM_BOUND")

    def test_comm_bound_balanced_exposed_collectives(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            traces = {}
            for rk in ("rank0", "rank1"):
                traces[rk] = _create_nsys_sqlite(
                    tdp / f"{rk}.sqlite",
                    kernels=[
                        (0, 6_000_000, "gemm", 0, 1, 1),
                        (6_000_000, 10_000_000, "ncclDevKernel_AllReduce", 0, 1, 1),
                    ],
                )
            receipt = _make_sync_receipt({rk: {"offset_us": 2.0, "root_dispersion_us": 3.0} for rk in traces})
            res = analyze_comm(traces, clock_sync_receipt=receipt)
            self.assertTrue(res["ok"])
            self.assertTrue(res["authorized_for_dossier"])
            self.assertEqual(res["comm_regime"], "COMM_BOUND")
            self.assertAlmostEqual(res["summary"]["exposed_comm_pct"], 40.0, places=2)
            self.assertIsNone(res["summary"]["straggler_rank"])

    def test_host_sync_bound_without_comm_bottleneck(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            traces = {}
            for rk in ("rank0", "rank1"):
                traces[rk] = _create_nsys_sqlite(
                    tdp / f"{rk}.sqlite",
                    kernels=[
                        (0, 3_000_000, "gemm_a", 0, 1, 1),
                        (7_000_000, 10_000_000, "gemm_b", 0, 1, 1),
                    ],
                    syncs=[(3_000_000, 7_000_000, 1, 1)],
                    runtime=[(3_000_000, 7_000_000, "cudaDeviceSynchronize", None)],
                )
            receipt = _make_sync_receipt({rk: {"offset_us": 2.0, "root_dispersion_us": 3.0} for rk in traces})
            res = analyze_comm(traces, clock_sync_receipt=receipt)
            self.assertTrue(res["ok"])
            self.assertEqual(res["comm_regime"], "HOST_SYNC_BOUND")
            self.assertAlmostEqual(res["summary"]["host_sync_exposed_pct"], 40.0, places=2)

    def test_compute_or_mem_bound_well_overlapped_comm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            traces = {}
            for rk in ("rank0", "rank1"):
                traces[rk] = _create_nsys_sqlite(
                    tdp / f"{rk}.sqlite",
                    kernels=[
                        (0, 10_000_000, "big_gemm", 0, 1, 1),
                        (1_000_000, 5_000_000, "ncclDevKernel_AllReduce", 0, 1, 2),
                    ],
                )
            receipt = _make_sync_receipt({rk: {"offset_us": 2.0, "root_dispersion_us": 3.0} for rk in traces})
            res = analyze_comm(traces, clock_sync_receipt=receipt)
            self.assertTrue(res["ok"])
            self.assertEqual(res["comm_regime"], "COMPUTE_OR_MEM_BOUND")
            self.assertAlmostEqual(res["summary"]["comm_compute_overlap_pct"], 100.0, places=2)
            self.assertAlmostEqual(res["summary"]["exposed_comm_pct"], 0.0, places=2)

    def test_roce_fabric_degraded_priority_over_straggler_and_comm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            traces = {
                "rank0": _create_nsys_sqlite(
                    tdp / "r0.sqlite",
                    kernels=[(0, 1_000_000, "gemm", 0, 1, 1), (1_000_000, 10_000_000, "ncclAllReduce", 0, 1, 1)],
                ),
                "rank1": _create_nsys_sqlite(
                    tdp / "r1.sqlite",
                    kernels=[(0, 9_000_000, "gemm", 0, 1, 1), (9_000_000, 10_000_000, "ncclAllReduce", 0, 1, 1)],
                ),
            }
            receipt = _make_sync_receipt({rk: {"offset_us": 1.0, "root_dispersion_us": 2.0} for rk in traces})

            # 1. fabric_info DEGRADED overrides STRAGGLER_BOUND
            r_fab = analyze_comm(
                traces,
                clock_sync_receipt=receipt,
                fabric_info={"schema": "cuda-xray-fabric/1", "ok": False, "fabric_health": "DEGRADED"},
            )
            self.assertEqual(r_fab["comm_regime"], "ROCE_FABRIC_DEGRADED")

            # 2. comm_bench TCP fallback
            r_tcp = analyze_comm(
                traces,
                clock_sync_receipt=receipt,
                comm_bench={
                    "schema": "cuda-xray-comm-bench/1",
                    "ok": False,
                    "transport_status": "socket",
                    "diagnostics": {"tcp_fallback_detected": True},
                },
            )
            self.assertEqual(r_tcp["comm_regime"], "ROCE_FABRIC_DEGRADED")

            # 3. comm_bench impossible directional rate (>100%)
            r_imp = analyze_comm(
                traces,
                clock_sync_receipt=receipt,
                comm_bench={
                    "schema": "cuda-xray-comm-bench/1",
                    "ok": True,
                    "roofline": {"line_rate_efficiency_pct": 120.0},
                    "diagnostics": {"impossible_rate_detected": True},
                },
            )
            self.assertEqual(r_imp["comm_regime"], "ROCE_FABRIC_DEGRADED")

            # 4. NIC counter CSV with port_rcv_errors > 0
            nic_csv = tdp / "nic0.csv"
            nic_csv.write_text("counter,start,end\nport_rcv_errors,10,15\n", encoding="utf-8")
            r_nic = analyze_comm(traces, clock_sync_receipt=receipt, nic_counters={"rank0": nic_csv})
            self.assertEqual(r_nic["comm_regime"], "ROCE_FABRIC_DEGRADED")

            # 5. NIC counter boot change recorded as unavailable, not fabricated error
            r_boot = analyze_comm(
                traces,
                clock_sync_receipt=receipt,
                nic_counters={"rank0": {"start_boot_id": "boot-a", "end_boot_id": "boot-b", "port_rcv_errors": 0}},
            )
            self.assertEqual(r_boot["comm_regime"], "STRAGGLER_BOUND")
            self.assertIn("rank0.nic_counters_boot_changed", r_boot["unavailable_fields"])

    def test_analyze_comm_out_path_and_string_rank_spec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            r0 = _create_nsys_sqlite(tdp / "r0.sqlite", kernels=[(0, 5_000_000, "gemm", 0, 1, 1)])
            out_file = tdp / "comm_analysis.json"
            res = analyze_comm([f"rank0={r0}"], out_path=out_file)
            self.assertTrue(res["ok"])
            self.assertTrue(out_file.is_file())
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema"], COMM_ANALYSIS_SCHEMA)

    def test_repeated_straggler_evidence_and_comm_bound_overlap_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            receipt = _make_sync_receipt({
                "rank0": {"offset_us": 1.0, "root_dispersion_us": 2.0},
                "rank1": {"offset_us": 1.0, "root_dispersion_us": 2.0},
            })
            # 1. Alternating tie across 2 collectives -> no single straggler_rank fabricated (falls through to COMM_BOUND)
            r0_tie = _create_nsys_sqlite(
                tdp / "tie0.sqlite",
                kernels=[
                    (0, 1_000_000, "gemm", 0, 1, 1),
                    (1_000_000, 5_000_000, "ncclAllReduce", 0, 1, 1),
                    (5_000_000, 9_000_000, "gemm", 0, 1, 1),
                    (9_000_000, 10_000_000, "ncclAllReduce", 0, 1, 1),
                ],
            )
            r1_tie = _create_nsys_sqlite(
                tdp / "tie1.sqlite",
                kernels=[
                    (0, 4_000_000, "gemm", 0, 1, 1),
                    (4_000_000, 5_000_000, "ncclAllReduce", 0, 1, 1),
                    (5_000_000, 6_000_000, "gemm", 0, 1, 1),
                    (6_000_000, 10_000_000, "ncclAllReduce", 0, 1, 1),
                ],
            )
            res_tie = analyze_comm({"rank0": r0_tie, "rank1": r1_tie}, clock_sync_receipt=receipt)
            self.assertTrue(res_tie["ok"])
            self.assertIsNone(res_tie["summary"]["straggler_rank"])
            self.assertEqual(res_tie["comm_regime"], "COMM_BOUND")

            # 2. Boundary rule: exposed_comm_pct=12% (>=10% and <15%) with overlap_pct=25% (<50%) -> COMM_BOUND
            r0_bnd = _create_nsys_sqlite(
                tdp / "bnd0.sqlite",
                kernels=[
                    (0, 8_800_000, "gemm", 0, 1, 1),
                    (8_400_000, 10_000_000, "ncclAllReduce", 0, 1, 2),
                ],
            )
            r1_bnd = _create_nsys_sqlite(
                tdp / "bnd1.sqlite",
                kernels=[
                    (0, 8_800_000, "gemm", 0, 1, 1),
                    (8_400_000, 10_000_000, "ncclAllReduce", 0, 1, 2),
                ],
            )
            res_bnd = analyze_comm({"rank0": r0_bnd, "rank1": r1_bnd}, clock_sync_receipt=receipt)
            self.assertTrue(res_bnd["ok"])
            self.assertAlmostEqual(res_bnd["summary"]["comm_compute_overlap_pct"], 25.0, places=2)
            self.assertAlmostEqual(res_bnd["summary"]["exposed_comm_pct"], 12.0, places=2)
            self.assertEqual(res_bnd["comm_regime"], "COMM_BOUND")

    def test_bracket_empty_intersection_rejected(self) -> None:
        # Pre bracket says offset in [0.1, 0.4], post bracket says offset in [10.1, 10.4] -> disjoint!
        rec = _make_sync_receipt({
            "rank0": {"brackets": [
                {"t1_us": 0.0, "t2_us": 0.4, "t3_us": 0.5, "t4_us": 0.4},
                {"t1_us": 100.0, "t2_us": 110.4, "t3_us": 110.5, "t4_us": 100.4},
            ]},
            "rank1": {"brackets": [
                {"t1_us": 0.0, "t2_us": 0.4, "t3_us": 0.5, "t4_us": 0.4},
                {"t1_us": 100.0, "t2_us": 100.4, "t3_us": 100.5, "t4_us": 100.4},
            ]},
        })
        cs = verify_clock_sync(rec, ["rank0", "rank1"])
        self.assertFalse(cs["verified"])
        self.assertEqual(cs["code"], "CLOCK_SKEW_UNVERIFIED")


class TestDossierCommRegimesAndFailClosed(unittest.TestCase):
    def test_allowed_hypothesis_classes_and_backward_compatibility(self) -> None:
        self.assertIn("comm_opt", ALLOWED_HYPOTHESIS_CLASSES)
        self.assertIn("topology", ALLOWED_HYPOTHESIS_CLASSES)
        self.assertIn("comm_opt", VALID_ATTEMPT_KINDS)
        self.assertIn("topology", VALID_ATTEMPT_KINDS)

        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            d = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                chip="rtx_5090",
                profile=_make_passing_profile(),
                world_model_path=wm,
            )
            self.assertTrue(d["ok"])
            self.assertTrue(d["authorized"])
            self.assertNotIn("comm_regime", d)
            self.assertNotIn("## 3b. Distributed / Comm Regime", d["markdown"])

    def test_dossier_never_upgrades_blocked_legacy_dossier_with_comm_json(self) -> None:
        # Astra C12: Attach valid high-busbw comm_analysis to blocked legacy dossiers -> MUST STAY BLOCKED!
        valid_comm = {
            "schema": COMM_ANALYSIS_SCHEMA,
            "ok": True,
            "authorized_for_dossier": True,
            "ranks": 2,
            "clock_sync": {"verified": True, "method": "ptp_chrony_receipt", "max_skew_us": 12.0, "tolerance_us": 500.0},
            "summary": {
                "step_wall_ms": 10.0,
                "comm_compute_overlap_pct": 25.0,
                "exposed_comm_pct": 35.0,
                "exposed_comm_ms": 3.5,
                "host_sync_exposed_pct": 1.0,
                "straggler_imbalance_pct": 0.5,
                "straggler_rank": None,
            },
            "comm_regime": "COMM_BOUND",
            "transform_hints": ["Overlap AllReduce with compute."],
            "device_uuids": ["GPU-11111111-2222-3333-4444-555555555555"],
        }
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Case A: BLOCK_MISSING_EVIDENCE
            d_miss = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile={"ok": True, "missing_metrics": ["sol_bw_pct"]},
                world_model_path=tdp / "wm_a.json",
                comm_analysis=valid_comm,
            )
            self.assertFalse(d_miss["authorized"])
            self.assertFalse(d_miss["ok"])
            self.assertEqual(d_miss["gate"]["status"], "BLOCK_MISSING_EVIDENCE")
            self.assertIsNone(d_miss["gate"]["max_sol_pct"])

            # Case B: BLOCK_SOL_SATURATED (structural)
            d_sat = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(sol_bw_pct=93.0, app_e2e_share_pct=15.0),
                world_model_path=tdp / "wm_b.json",
                hypothesis_class="structural",
                comm_analysis=valid_comm,
            )
            self.assertFalse(d_sat["authorized"])
            self.assertEqual(d_sat["gate"]["status"], "BLOCK_SOL_SATURATED")

            # Case C: BLOCK_INSUFFICIENT_ROI (<15% headroom AND <2% E2E share)
            d_roi = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(sol_bw_pct=87.0, app_e2e_share_pct=1.0),
                world_model_path=tdp / "wm_c.json",
                comm_analysis=valid_comm,
            )
            self.assertFalse(d_roi["authorized"])
            self.assertEqual(d_roi["gate"]["status"], "BLOCK_INSUFFICIENT_ROI")

            # Case D: BLOCK_HARD_STOP_ATTEMPTS (2 failed structural attempts)
            wm_d = tdp / "wm_d.json"
            record_attempt(wm_d, target="my_gemm", attempt_id="s1", kind="structural", hypothesis="h1", status="REJECT")
            record_attempt(wm_d, target="my_gemm", attempt_id="s2", kind="structural", hypothesis="h2", status="FAIL")
            d_stop = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(),
                world_model_path=wm_d,
                comm_analysis=valid_comm,
            )
            self.assertFalse(d_stop["authorized"])
            self.assertEqual(d_stop["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

    def test_dossier_blocks_invalid_or_unverified_comm_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            bad_comm = {
                "schema": COMM_ANALYSIS_SCHEMA,
                "ok": False,
                "authorized_for_dossier": False,
                "ranks": 2,
                "clock_sync": {"verified": False, "method": "none", "reason": "CLOCK_SKEW_EXCEEDED"},
                "summary": {},
                "comm_regime": "UNVERIFIED",
                "errors": [],
            }
            d1 = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(),
                world_model_path=wm,
                comm_analysis=bad_comm,
            )
            self.assertFalse(d1["authorized"])
            self.assertFalse(d1["ok"])
            self.assertEqual(d1["gate"]["status"], "BLOCK_COMM_EVIDENCE_INVALID")

            # Also reject ok=True but authorized_for_dossier=False (e.g. --allow-unverified-skew output!)
            diag_only_comm = dict(bad_comm, ok=True, authorized_for_dossier=False)
            d2 = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(),
                world_model_path=wm,
                comm_analysis=diag_only_comm,
            )
            self.assertFalse(d2["authorized"])
            self.assertEqual(d2["gate"]["status"], "BLOCK_COMM_EVIDENCE_INVALID")

    def test_dossier_blocks_uuid_mismatch_and_host_isa_mismatch(self) -> None:
        valid_comm = {
            "schema": COMM_ANALYSIS_SCHEMA,
            "ok": True,
            "authorized_for_dossier": True,
            "ranks": 2,
            "clock_sync": {"verified": True, "method": "ptp_chrony_receipt", "max_skew_us": 5.0, "tolerance_us": 500.0},
            "summary": {"exposed_comm_pct": 25.0, "comm_compute_overlap_pct": 30.0},
            "comm_regime": "COMM_BOUND",
            "profile_uuid": "GPU-AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE",
        }
        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            # 1. Mismatched profile_uuid vs profile's GPU-11111111-...
            d_uuid = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(device_uuid="GPU-11111111-2222-3333-4444-555555555555"),
                world_model_path=wm,
                comm_analysis=valid_comm,
            )
            self.assertFalse(d_uuid["authorized"])
            self.assertEqual(d_uuid["gate"]["status"], "BLOCK_IDENTITY_MISMATCH")

            # 2. Mismatched host ISA (x86_64 vs aarch64)
            d_isa = build_dossier(
                kernel_name="my_gemm",
                arch="sm_121a",
                chip="gb10",
                profile=_make_passing_profile(),
                world_model_path=wm,
                expected_host_isa="aarch64",
                observed_host_isa="x86_64",
            )
            self.assertFalse(d_isa["authorized"])
            self.assertEqual(d_isa["gate"]["status"], "BLOCK_IDENTITY_MISMATCH")

            # 3. Matching host ISA with alias normalization (arm64 == aarch64) passes!
            d_isa_ok = build_dossier(
                kernel_name="my_gemm",
                arch="sm_121a",
                chip="gb10",
                profile=_make_passing_profile(),
                world_model_path=wm,
                expected_host_isa="aarch64",
                observed_host_isa="arm64",
            )
            self.assertTrue(d_isa_ok["authorized"])
            self.assertEqual(d_isa_ok["gate"]["status"], "PASS")

    def test_dossier_valid_comm_regime_section_and_strict_15kb_budget(self) -> None:
        valid_comm = {
            "schema": COMM_ANALYSIS_SCHEMA,
            "ok": True,
            "authorized_for_dossier": True,
            "ranks": 2,
            "clock_sync": {"verified": True, "method": "ptp_chrony_receipt", "max_skew_us": 18.4, "tolerance_us": 500.0},
            "summary": {
                "step_wall_ms": 14.2,
                "comm_compute_overlap_pct": 33.33,
                "exposed_comm_pct": 23.24,
                "exposed_comm_ms": 3.3,
                "host_sync_exposed_pct": 4.1,
                "straggler_imbalance_pct": 1.8,
                "straggler_rank": None,
                "straggler_cause": None,
            },
            "comm_regime": "COMM_BOUND",
            "transform_hints": ["Overlap collective with compute on a dedicated CUDA stream."],
            "device_uuids": ["GPU-11111111-2222-3333-4444-555555555555"],
        }
        fabric = {
            "schema": "cuda-xray-fabric/1",
            "ok": True,
            "host_isa": "aarch64",
            "chip": "gb10",
            "memory_model": "unified_coherent",
            "hcas": [{"name": "rocep1s0f0", "state": "ACTIVE"}],
            "fabric_health": "HEALTHY",
        }
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Create a huge 350-line CUDA file to stress-test the < 15 KB budget!
            src = tdp / "big_kernel.cu"
            body = "\n".join(f"    acc += a[idx + {i}] * b[idx + {i}] + {i}.0f; // padding line to stress 15KB cap" for i in range(350))
            src.write_text(f"__global__ void my_gemm(const float* a, const float* b, float* c) {{\n    int idx = threadIdx.x;\n    float acc = 0.0f;\n{body}\n    c[idx] = acc;\n}}\n", encoding="utf-8")

            d = build_dossier(
                kernel_name="my_gemm",
                arch="sm_121a",
                chip="gb10",
                profile=_make_passing_profile(),
                source_path=src,
                world_model_path=tdp / "wm.json",
                hypothesis="Pipeline GEMM tiles with AllReduce on dedicated comm stream",
                hypothesis_class="comm_opt",
                comm_analysis=valid_comm,
                fabric_info=fabric,
                expected_host_isa="aarch64",
                observed_host_isa="aarch64",
            )
            self.assertTrue(d["ok"])
            self.assertTrue(d["authorized"])
            self.assertEqual(d["comm_regime"], "COMM_BOUND")
            self.assertIn("## 3b. Distributed / Comm Regime", d["markdown"])
            self.assertIn("`COMM_BOUND`", d["markdown"])
            self.assertIn("## 1. Pre-Gate & Hard Attempt Cap", d["markdown"])
            self.assertIn("## 5. Persistent World-Model", d["markdown"])
            self.assertTrue(d["within_budget"])
            self.assertLessEqual(d["dossier_bytes"], STRICT_MAX_DOSSIER_BYTES)

    def test_comm_opt_exempt_from_88_veto_only_when_comm_active_and_e2e_met(self) -> None:
        valid_comm = {
            "schema": COMM_ANALYSIS_SCHEMA,
            "ok": True,
            "authorized_for_dossier": True,
            "ranks": 2,
            "clock_sync": {"verified": True, "method": "ptp_chrony_receipt", "max_skew_us": 8.0, "tolerance_us": 500.0},
            "summary": {"exposed_comm_pct": 30.0, "comm_compute_overlap_pct": 20.0},
            "comm_regime": "COMM_BOUND",
            "device_uuids": ["GPU-11111111-2222-3333-4444-555555555555"],
        }
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Without comm_analysis, saturated 92% SOL blocks comm_opt (100% legacy behavior)
            d_no_comm = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(sol_bw_pct=92.0, app_e2e_share_pct=10.0),
                world_model_path=tdp / "wm1.json",
                hypothesis_class="comm_opt",
            )
            self.assertFalse(d_no_comm["authorized"])
            self.assertEqual(d_no_comm["gate"]["status"], "BLOCK_SOL_SATURATED")

            # With valid active COMM_BOUND + >=2% verified E2E share, comm_opt is exempt from 88% structural veto
            d_with_comm = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(sol_bw_pct=92.0, app_e2e_share_pct=10.0),
                world_model_path=tdp / "wm2.json",
                hypothesis_class="comm_opt",
                comm_analysis=valid_comm,
            )
            self.assertTrue(d_with_comm["authorized"])
            self.assertEqual(d_with_comm["gate"]["status"], "PASS")
            # Ensure SOL% and E2E share% were NOT mutated by comm_analysis
            self.assertEqual(d_with_comm["gate"]["max_sol_pct"], 92.0)
            self.assertEqual(d_with_comm["gate"]["e2e_share_pct"], 10.0)

            # Still blocks if E2E share < 2% (no standalone comm authorization!)
            d_low_e2e = build_dossier(
                kernel_name="my_gemm",
                arch="sm_120a",
                profile=_make_passing_profile(sol_bw_pct=92.0, app_e2e_share_pct=1.0),
                world_model_path=tdp / "wm3.json",
                hypothesis_class="comm_opt",
                comm_analysis=valid_comm,
            )
            self.assertFalse(d_low_e2e["authorized"])
            self.assertEqual(d_low_e2e["gate"]["status"], "BLOCK_INSUFFICIENT_ROI")


if __name__ == "__main__":
    unittest.main()
