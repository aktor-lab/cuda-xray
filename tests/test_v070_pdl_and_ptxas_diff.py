"""Comprehensive CPU-only unit, CLI, and compatibility tests for cuda-xray v0.7.0.

Covers:
  1. Metadata-paired PDL producer/consumer GPU timeline overlap auditor
     (synthetic nsys SQLite + structured JSON + CLI `inspect --pdl` & `pdl-audit`).
  2. Dual-ptxas 13.0/13.1 toolchain & verbose-log diff auditor
     (registers, cmem/smem, stack, lmem, spill stores/loads, register cliffs,
     unconfirmed spill clues, human table + JSON, CLI `ptxas-diff`, `arch-check`, `check`).
  3. Cross-subsystem compatibility with `inspect`, `check`, `race`, `ablate`,
     `lean-proof` (Lean 4), and `verify-sync` (Lachesis).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import time
import unittest

import cuda_xray
from cuda_xray import arch_check, cli, pdl_audit, ptxas_diff, trace_analyzer


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _create_nsys_sqlite(
    path: Path,
    *,
    kernels: list[dict],
    runtimes: list[tuple[int, str, int]] | None = None,
    syncs: list[tuple[int, int, int, int]] | None = None,
    graph_deps: list[tuple[int | None, int, int]] | None = None,
    omit_kernel_table: bool = False,
) -> Path:
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        str_to_id: dict[str, int] = {}

        def _sid(s: str | None) -> int | None:
            if s is None:
                return None
            if s not in str_to_id:
                nid = len(str_to_id) + 1
                str_to_id[s] = nid
                con.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (nid, s))
            return str_to_id[s]

        if not omit_kernel_table:
            con.execute(
                """
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                    start INTEGER,
                    "end" INTEGER,
                    deviceId INTEGER,
                    contextId INTEGER,
                    streamId INTEGER,
                    correlationId INTEGER,
                    graphId INTEGER,
                    graphNodeId INTEGER,
                    demangledName INTEGER,
                    shortName INTEGER,
                    mangledName INTEGER,
                    gridX INTEGER,
                    gridY INTEGER,
                    gridZ INTEGER,
                    blockX INTEGER,
                    blockY INTEGER,
                    blockZ INTEGER,
                    staticSharedMemory INTEGER,
                    dynamicSharedMemory INTEGER,
                    qmdPreexitDone INTEGER,
                    qmdBulkReleaseDone INTEGER,
                    qmdLastCtaDone INTEGER
                )
                """
            )
            for k in kernels:
                con.execute(
                    """
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        k.get("start"),
                        k.get("end"),
                        k.get("deviceId"),
                        k.get("contextId"),
                        k.get("streamId"),
                        k.get("correlationId"),
                        k.get("graphId"),
                        k.get("graphNodeId"),
                        _sid(k.get("demangledName") or k.get("name")),
                        _sid(k.get("shortName") or k.get("name")),
                        _sid(k.get("mangledName") or k.get("name")),
                        k.get("gridX", 128),
                        k.get("gridY", 1),
                        k.get("gridZ", 1),
                        k.get("blockX", 256),
                        k.get("blockY", 1),
                        k.get("blockZ", 1),
                        k.get("staticSharedMemory", 0),
                        k.get("dynamicSharedMemory", 0),
                        k.get("qmdPreexitDone"),
                        k.get("qmdBulkReleaseDone"),
                        k.get("qmdLastCtaDone"),
                    ),
                )

        if runtimes is not None:
            con.execute(
                """
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                    correlationId INTEGER,
                    nameId INTEGER,
                    start INTEGER
                )
                """
            )
            for corr_id, api_name, rt_start in runtimes:
                con.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)",
                    (corr_id, _sid(api_name), rt_start),
                )

        if syncs is not None:
            con.execute(
                """
                CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (
                    start INTEGER,
                    "end" INTEGER,
                    deviceId INTEGER,
                    streamId INTEGER
                )
                """
            )
            for s0, s1, dev_id, str_id in syncs:
                con.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (?,?,?,?)",
                    (s0, s1, dev_id, str_id),
                )

        if graph_deps is not None:
            con.execute(
                """
                CREATE TABLE CUDA_GRAPH_NODE_DEPENDENCIES (
                    graphId INTEGER,
                    fromGraphNodeId INTEGER,
                    toGraphNodeId INTEGER
                )
                """
            )
            for gid, src_nid, dst_nid in graph_deps:
                con.execute(
                    "INSERT INTO CUDA_GRAPH_NODE_DEPENDENCIES VALUES (?,?,?)",
                    (gid, src_nid, dst_nid),
                )
        con.commit()
    finally:
        con.close()
    return path


_LOG_13_0_HIDDEN_SPILL = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z14fitq_rot_gemv_v' for 'sm_121a'
ptxas info    : Function properties for _Z14fitq_rot_gemv_v
    16 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 4096 bytes smem, 360 bytes cmem[0], 16 bytes cmem[2], 24 bytes lmem
ptxas info    : Compile time = 18.500 ms
"""

_LOG_13_1_HIDDEN_SPILL = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z14fitq_rot_gemv_v' for 'sm_121a'
ptxas info    : Function properties for _Z14fitq_rot_gemv_v
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 4096 bytes smem, 368 bytes cmem[0], 16 bytes cmem[2], 0 bytes lmem
ptxas info    : Compile time = 16.250 ms
"""

_LOG_13_0_REG_CLIFF = """\
ptxas info    : Compiling entry function 'moe_grouped_kernel' for 'sm_121a'
ptxas info    : Function properties for moe_grouped_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 8192 bytes smem, 384 bytes cmem[0]
"""

_LOG_13_1_REG_CLIFF = """\
ptxas info    : Compiling entry function 'moe_grouped_kernel' for 'sm_121a'
ptxas info    : Function properties for moe_grouped_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 72 registers, used 1 barriers, 8192 bytes smem, 384 bytes cmem[0]
"""

_MINIMAL_PTX = """\
.version 8.8
.target sm_121a
.address_size 64

.visible .entry sample_pdl_kernel(
    .param .u64 p_out
)
{
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [p_out];
    ret;
}
"""


class TestV070PdlOverlapAuditor(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_reexports_and_version_070(self) -> None:
        self.assertEqual(cuda_xray.__version__, "0.7.0")
        self.assertIs(trace_analyzer.audit_pdl_overlap, pdl_audit.audit_pdl_overlap)
        self.assertIs(trace_analyzer.PDL_AUDIT_SCHEMA, pdl_audit.PDL_AUDIT_SCHEMA)
        self.assertIs(arch_check.diff_ptxas_logs, ptxas_diff.diff_ptxas_logs)
        self.assertIs(arch_check.diff_ptxas_toolchains, ptxas_diff.diff_ptxas_toolchains)
        self.assertIs(arch_check.PTXAS_DIFF_SCHEMA, ptxas_diff.PTXAS_DIFF_SCHEMA)

    def test_sqlite_partial_nested_and_disjoint_exact_overlap_math(self) -> None:
        # Graph execution 1: partial overlap, B inside A, A inside B, disjoint 0 us,
        # plus unrelated concurrent kernel on stream 2 (must be ignored!).
        db = _create_nsys_sqlite(
            self.root / "pdl_matrix.sqlite",
            kernels=[
                # Pair 1: partial overlap: A=[1000, 5000] (4us), B=[4000, 12000] (8us) -> ov=1.0us
                {"start": 1000, "end": 5000, "deviceId": 0, "contextId": 1, "streamId": 7, "correlationId": 100, "graphId": 1, "graphNodeId": 10, "name": "rot_in"},
                {"start": 4000, "end": 12000, "deviceId": 0, "contextId": 1, "streamId": 7, "correlationId": 100, "graphId": 1, "graphNodeId": 11, "name": "gemv_p1"},
                # Pair 2: B nested inside A: A=[20000, 30000] (10us), B=[23000, 26000] (3us) -> ov=3.0us (100% shorter, 30% prod)
                {"start": 20000, "end": 30000, "deviceId": 0, "contextId": 1, "streamId": 7, "correlationId": 100, "graphId": 1, "graphNodeId": 20, "name": "rot_nested_outer"},
                {"start": 23000, "end": 26000, "deviceId": 0, "contextId": 1, "streamId": 7, "correlationId": 100, "graphId": 1, "graphNodeId": 21, "name": "gemv_nested_inner"},
                # Pair 3: A nested inside B: A=[43000, 46000] (3us), B=[40000, 50000] (10us) -> ov=3.0us (100% shorter, 30% cons)
                {"start": 43000, "end": 46000, "deviceId": 0, "contextId": 1, "streamId": 7, "correlationId": 100, "graphId": 1, "graphNodeId": 30, "name": "rot_nested_inner"},
                {"start": 40000, "end": 50000, "deviceId": 0, "contextId": 1, "streamId": 7, "correlationId": 100, "graphId": 1, "graphNodeId": 31, "name": "gemv_nested_outer"},
                # Pair 4: disjoint 0 us: A=[60000, 64000], B=[64250, 70000] -> ov=0.0us, gap=0.25us (SERIALIZED)
                {"start": 60000, "end": 64000, "deviceId": 0, "contextId": 1, "streamId": 7, "correlationId": 100, "graphId": 1, "graphNodeId": 40, "name": "rot_disjoint"},
                {"start": 64250, "end": 70000, "deviceId": 0, "contextId": 1, "streamId": 7, "correlationId": 100, "graphId": 1, "graphNodeId": 41, "name": "gemv_disjoint"},
                # Unrelated concurrent kernel on stream 8 overlapping in time with Pair 1 (must NOT be paired)
                {"start": 2000, "end": 9000, "deviceId": 0, "contextId": 1, "streamId": 8, "correlationId": 101, "graphId": None, "graphNodeId": None, "name": "unrelated_stream8"},
            ],
            graph_deps=[
                (1, 10, 11),
                (1, 20, 21),
                (1, 30, 31),
                (1, 40, 41),
            ],
        )

        res = pdl_audit.audit_pdl_overlap(db)
        self.assertTrue(res["ok"])
        self.assertEqual(res["schema"], pdl_audit.PDL_AUDIT_SCHEMA)
        self.assertEqual(res["verdict"], "OVERLAPPED")
        self.assertEqual(res["exit_code"], 0)
        s = res["summary"]
        self.assertEqual(s["paired_count"], 4)
        self.assertEqual(s["overlapped_count"], 3)
        self.assertEqual(s["serialized_count"], 1)
        self.assertEqual(s["nested_count"], 2)
        self.assertEqual(s["inconclusive_count"], 0)
        self.assertAlmostEqual(s["total_overlap_us"], 7.0, places=6)

        by_prod = {p["producer"]["short_name"]: p for p in res["pairs"]}
        p1 = by_prod["rot_in"]
        self.assertEqual(p1["verdict"], "OVERLAPPED")
        self.assertAlmostEqual(p1["overlap_us"], 1.0, places=6)
        self.assertAlmostEqual(p1["overlap_pct"], 25.0, places=4)
        self.assertAlmostEqual(p1["overlap_pct_of_producer"], 25.0, places=4)
        self.assertAlmostEqual(p1["overlap_pct_of_consumer"], 12.5, places=4)
        self.assertFalse(p1["nested"])

        p2 = by_prod["rot_nested_outer"]
        self.assertEqual(p2["verdict"], "OVERLAPPED")
        self.assertAlmostEqual(p2["overlap_us"], 3.0, places=6)
        self.assertAlmostEqual(p2["overlap_pct"], 100.0, places=4)
        self.assertAlmostEqual(p2["overlap_pct_of_producer"], 30.0, places=4)
        self.assertAlmostEqual(p2["overlap_pct_of_consumer"], 100.0, places=4)
        self.assertTrue(p2["nested"])

        p3 = by_prod["rot_nested_inner"]
        self.assertEqual(p3["verdict"], "OVERLAPPED")
        self.assertAlmostEqual(p3["overlap_us"], 3.0, places=6)
        self.assertAlmostEqual(p3["overlap_pct"], 100.0, places=4)
        self.assertAlmostEqual(p3["overlap_pct_of_producer"], 100.0, places=4)
        self.assertAlmostEqual(p3["overlap_pct_of_consumer"], 30.0, places=4)
        self.assertTrue(p3["nested"])

        p4 = by_prod["rot_disjoint"]
        self.assertEqual(p4["verdict"], "SERIALIZED")
        self.assertAlmostEqual(p4["overlap_us"], 0.0, places=6)
        self.assertAlmostEqual(p4["overlap_pct"], 0.0, places=4)
        self.assertAlmostEqual(p4["gap_us"], 0.25, places=6)
        self.assertFalse(p4["nested"])

    def test_sqlite_serialized_zero_overlap_is_valid_exit_0(self) -> None:
        db = _create_nsys_sqlite(
            self.root / "pdl_serialized.sqlite",
            kernels=[
                {"start": 1000, "end": 5000, "deviceId": 0, "contextId": 1, "streamId": 13, "correlationId": 50, "name": "rot_a"},
                {"start": 5300, "end": 15300, "deviceId": 0, "contextId": 1, "streamId": 13, "correlationId": 51, "name": "gemv_b"},
            ],
            runtimes=[
                (50, "cuLaunchKernelEx", 500),
                (51, "cuLaunchKernelEx", 600),
            ],
        )
        res = pdl_audit.audit_pdl_overlap(db)
        self.assertTrue(res["ok"])
        self.assertEqual(res["verdict"], "SERIALIZED")
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["summary"]["paired_count"], 1)
        self.assertEqual(res["summary"]["serialized_count"], 1)
        self.assertAlmostEqual(res["summary"]["total_overlap_us"], 0.0, places=6)

    def test_sqlite_unrelated_launches_and_intervening_sync_not_falsely_paired(self) -> None:
        # 1. Plain cuLaunchKernel launches (no PDL launch API, no graph) -> NOT falsely paired
        db_plain = _create_nsys_sqlite(
            self.root / "plain.sqlite",
            kernels=[
                {"start": 1000, "end": 5000, "deviceId": 0, "contextId": 1, "streamId": 1, "correlationId": 1, "name": "k1"},
                {"start": 4000, "end": 9000, "deviceId": 0, "contextId": 1, "streamId": 1, "correlationId": 2, "name": "k2"},
                # Concurrent kernel on another stream
                {"start": 1500, "end": 6000, "deviceId": 0, "contextId": 1, "streamId": 2, "correlationId": 3, "name": "k3"},
            ],
            runtimes=[
                (1, "cuLaunchKernel", 100),
                (2, "cuLaunchKernel", 200),
                (3, "cuLaunchKernel", 250),
            ],
        )
        res_plain = pdl_audit.audit_pdl_overlap(db_plain)
        self.assertFalse(res_plain["ok"])
        self.assertEqual(res_plain["verdict"], "INCONCLUSIVE")
        self.assertEqual(res_plain["exit_code"], 2)
        self.assertEqual(res_plain["summary"]["paired_count"], 0)

        # 2. Intervening synchronization breaks same-stream PDL pairing
        db_sync = _create_nsys_sqlite(
            self.root / "synced.sqlite",
            kernels=[
                {"start": 1000, "end": 5000, "deviceId": 0, "contextId": 1, "streamId": 1, "correlationId": 10, "name": "rot_a"},
                {"start": 8000, "end": 12000, "deviceId": 0, "contextId": 1, "streamId": 1, "correlationId": 11, "name": "gemv_b"},
            ],
            runtimes=[
                (10, "cuLaunchKernelEx", 500),
                (11, "cuLaunchKernelEx", 600),
            ],
            syncs=[(5100, 7500, 0, 1)],
        )
        res_sync = pdl_audit.audit_pdl_overlap(db_sync)
        self.assertEqual(res_sync["verdict"], "INCONCLUSIVE")
        self.assertEqual(res_sync["summary"]["paired_count"], 0)
        self.assertGreaterEqual(res_sync["summary"]["unrelated_ignored_count"], 1)

    def test_fail_closed_missing_or_ambiguous_timestamps_and_pairing_sqlite_and_json(self) -> None:
        # 1. Missing timestamp (NULL end) in SQLite -> INCONCLUSIVE (exit 2)
        db_null = _create_nsys_sqlite(
            self.root / "null_ts.sqlite",
            kernels=[
                {"start": 1000, "end": 5000, "deviceId": 0, "contextId": 1, "streamId": 1, "correlationId": 10, "name": "rot_a"},
                {"start": 4000, "end": None, "deviceId": 0, "contextId": 1, "streamId": 1, "correlationId": 11, "name": "gemv_b"},
            ],
            runtimes=[(10, "cuLaunchKernelEx", 100), (11, "cuLaunchKernelEx", 200)],
        )
        r_null = pdl_audit.audit_pdl_overlap(db_null)
        self.assertEqual(r_null["verdict"], "INCONCLUSIVE")
        self.assertEqual(r_null["exit_code"], 2)
        self.assertIn("CONSUMER_MISSING_OR_INVALID_TIMESTAMPS", [f["code"] for f in r_null["findings"]])

        # 2. Duplicate graphNodeId in same graph execution -> AMBIGUOUS_GRAPH_NODE_ID -> INCONCLUSIVE
        db_dup_gn = _create_nsys_sqlite(
            self.root / "dup_gn.sqlite",
            kernels=[
                {"start": 1000, "end": 5000, "deviceId": 0, "contextId": 1, "streamId": 5, "correlationId": 99, "graphId": 2, "graphNodeId": 77, "name": "k_a"},
                {"start": 4000, "end": 8000, "deviceId": 0, "contextId": 1, "streamId": 5, "correlationId": 99, "graphId": 2, "graphNodeId": 77, "name": "k_b"},
            ],
        )
        r_dup_gn = pdl_audit.audit_pdl_overlap(db_dup_gn)
        self.assertEqual(r_dup_gn["verdict"], "INCONCLUSIVE")
        self.assertEqual(r_dup_gn["exit_code"], 2)
        self.assertIn("AMBIGUOUS_GRAPH_NODE_ID", [f["code"] for f in r_dup_gn["findings"]])

        # 3. Missing CUPTI_ACTIVITY_KIND_KERNEL table -> INCONCLUSIVE
        db_empty = _create_nsys_sqlite(self.root / "empty.sqlite", kernels=[], omit_kernel_table=True)
        r_empty = pdl_audit.audit_pdl_overlap(db_empty)
        self.assertEqual(r_empty["verdict"], "INCONCLUSIVE")
        self.assertEqual(r_empty["exit_code"], 2)
        self.assertIn("MISSING_KERNEL_TABLE", [f["code"] for f in r_empty["findings"]])

        # 4. JSON ambiguous bare timestamps without timestamp_unit -> INCONCLUSIVE
        j_amb_ts = self.root / "amb_ts.json"
        j_amb_ts.write_text(json.dumps({
            "kernels": [
                {"id": "p1", "name": "rot", "start": 100, "end": 500, "device_id": 0, "stream_id": 1},
                {"id": "c1", "name": "gemv", "start": 400, "end": 900, "device_id": 0, "stream_id": 1, "depends_on": "p1"},
            ]
        }), encoding="utf-8")
        r_amb_ts = pdl_audit.audit_pdl_overlap(j_amb_ts)
        self.assertEqual(r_amb_ts["verdict"], "INCONCLUSIVE")
        self.assertEqual(r_amb_ts["exit_code"], 2)
        self.assertIn("PRODUCER_AMBIGUOUS_TIMESTAMP_UNITS", [f["code"] for f in r_amb_ts["findings"]])

        # 5. JSON conflicting start_ns vs start_us -> INCONCLUSIVE
        j_conf = self.root / "conf_ts.json"
        j_conf.write_text(json.dumps({
            "kernels": [
                {"id": "p1", "name": "rot", "start_ns": 1000, "end_ns": 5000, "start_us": 99.0, "end_us": 105.0, "device_id": 0, "stream_id": 1},
                {"id": "c1", "name": "gemv", "start_ns": 4000, "end_ns": 9000, "device_id": 0, "stream_id": 1, "depends_on": "p1"},
            ]
        }), encoding="utf-8")
        r_conf = pdl_audit.audit_pdl_overlap(j_conf)
        self.assertEqual(r_conf["verdict"], "INCONCLUSIVE")
        self.assertIn("PRODUCER_CONFLICTING_TIMESTAMPS", [f["code"] for f in r_conf["findings"]])

        # 6. JSON ambiguous duplicate producer ID -> pairing_status="unknown", INCONCLUSIVE
        j_amb_pair = self.root / "amb_pair.json"
        j_amb_pair.write_text(json.dumps({
            "kernels": [
                {"id": "p1", "name": "rot", "start_ns": 1000, "end_ns": 5000, "device_id": 0, "stream_id": 1},
                {"id": "p1", "name": "rot", "start_ns": 2000, "end_ns": 6000, "device_id": 0, "stream_id": 1},
                {"id": "c1", "name": "gemv", "start_ns": 4000, "end_ns": 9000, "device_id": 0, "stream_id": 1},
            ],
            "dependencies": [{"producer_id": "p1", "consumer_id": "c1"}],
        }), encoding="utf-8")
        r_amb_pair = pdl_audit.audit_pdl_overlap(j_amb_pair)
        self.assertEqual(r_amb_pair["verdict"], "INCONCLUSIVE")
        self.assertEqual(r_amb_pair["exit_code"], 2)
        self.assertEqual(r_amb_pair["inconclusive_pairs"][0]["pairing_status"], "unknown")
        self.assertEqual(r_amb_pair["inconclusive_pairs"][0]["reason"], "AMBIGUOUS_PAIRING")

        # 7. JSON cross-stream explicit dependency -> pairing_status="unknown", INCONCLUSIVE
        j_xstream = self.root / "xstream.json"
        j_xstream.write_text(json.dumps({
            "pdl_pairs": [
                {
                    "pair_id": "cross1",
                    "producer": {"name": "rot", "start_us": 1.0, "end_us": 5.0, "device_id": 0, "stream_id": 1},
                    "consumer": {"name": "gemv", "start_us": 3.0, "end_us": 9.0, "device_id": 0, "stream_id": 2},
                }
            ]
        }), encoding="utf-8")
        r_xs = pdl_audit.audit_pdl_overlap(j_xstream)
        self.assertEqual(r_xs["verdict"], "INCONCLUSIVE")
        self.assertEqual(r_xs["inconclusive_pairs"][0]["pairing_status"], "unknown")
        self.assertEqual(r_xs["inconclusive_pairs"][0]["reason"], "CROSS_STREAM_PAIR_INVALID")

    def test_json_pdl_pairs_and_cli_inspect_pdl_and_pdl_audit(self) -> None:
        j_path = self.root / "pdl_trace.json"
        j_path.write_text(json.dumps({
            "kernels": [
                {"id": "a", "name": "tf_fitq_rot_in", "start_us": 10.0, "end_us": 15.0, "device_id": 0, "context_id": 1, "stream_id": 13},
                {"id": "b", "name": "tf_fitq_gemv", "start_us": 12.5, "end_us": 32.5, "device_id": 0, "context_id": 1, "stream_id": 13, "depends_on": "a"},
            ]
        }), encoding="utf-8")
        out_json = self.root / "pdl_out.json"

        # CLI: `inspect --pdl --json --out`
        rc, out, err = _run_cli([
            "inspect", str(j_path), "--pdl",
            "--pdl-producer", "rot_in", "--pdl-consumer", "gemv",
            "--out", str(out_json), "--json",
        ])
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data["verdict"], "OVERLAPPED")
        self.assertAlmostEqual(data["summary"]["mean_overlap_us"], 2.5, places=6)
        self.assertAlmostEqual(data["summary"]["mean_overlap_pct"], 50.0, places=4)
        self.assertAlmostEqual(data["summary"]["mean_overlap_pct_of_consumer"], 12.5, places=4)
        self.assertTrue(out_json.is_file())

        # CLI: standalone `pdl-audit` human mode
        rc_h, out_h, err_h = _run_cli(["pdl-audit", str(j_path)])
        self.assertEqual(rc_h, 0, err_h)
        self.assertIn("PDL Overlap Audit: OVERLAPPED", out_h)
        self.assertIn("tf_fitq_rot_in -> tf_fitq_gemv", out_h)

        # CLI: missing file -> exit 1
        rc_miss, _, _ = _run_cli(["pdl-audit", str(self.root / "does_not_exist.sqlite")])
        self.assertEqual(rc_miss, 1)


class TestV070DualPtxasDiffAuditor(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_verbose_log_diff_hidden_spill_clue_and_cmem_smem_stack_lmem(self) -> None:
        res = ptxas_diff.diff_ptxas_logs(
            _LOG_13_0_HIDDEN_SPILL,
            _LOG_13_1_HIDDEN_SPILL,
            arch="sm_121a",
            label_a="cuda-13.0",
            label_b="cuda-13.1",
            block_threads=256,
        )
        self.assertEqual(res["schema"], ptxas_diff.PTXAS_DIFF_SCHEMA)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "SPILL_CLUE")
        self.assertEqual(res["exit_code"], 2)
        # Must NEVER claim confirmed runtime spills
        self.assertFalse(res["confirmed_runtime_spills"])
        self.assertEqual(res["evidence_level"], "compiler_diagnostic_clue_only")
        self.assertTrue(res["independent_confirmation_required"])

        self.assertEqual(res["summary"]["kernels_matched"], 1)
        self.assertEqual(res["summary"]["kernels_with_spill_clues"], 1)
        self.assertEqual(res["summary"]["kernels_with_hidden_spill_clues"], 1)

        k = res["kernels"][0]
        self.assertEqual(k["a"]["registers"], 64)
        self.assertEqual(k["b"]["registers"], 64)
        self.assertEqual(k["a"]["cmem_bytes"], 376)  # 360 + 16
        self.assertEqual(k["b"]["cmem_bytes"], 384)  # 368 + 16
        self.assertEqual(k["delta"]["cmem_bytes"], 8)
        self.assertEqual(k["a"]["smem_bytes"], 4096)
        self.assertEqual(k["a"]["stack_bytes"], 16)
        self.assertEqual(k["b"]["stack_bytes"], 0)
        self.assertEqual(k["a"]["local_mem_bytes"], 24)
        self.assertEqual(k["b"]["local_mem_bytes"], 0)
        self.assertEqual(k["a"]["spill_stores"], 8)
        self.assertEqual(k["a"]["spill_loads"], 12)
        self.assertEqual(k["b"]["spill_stores"], 0)
        self.assertEqual(k["b"]["spill_loads"], 0)
        self.assertEqual(k["spill_clues"][0]["code"], "SPILL_CLUE_HIDDEN_IN_B")
        self.assertFalse(k["spill_clues"][0]["confirmed"])
        self.assertIn("UNCONFIRMED compiler diagnostic clues only", res["summary_text"])

    def test_verbose_log_diff_register_cliff_regression_and_improvement(self) -> None:
        # 64 -> 72 registers on sm_121a at 256 threads crosses an occupancy cliff!
        res_reg = ptxas_diff.diff_ptxas_logs(
            _LOG_13_0_REG_CLIFF,
            _LOG_13_1_REG_CLIFF,
            arch="sm_121a",
            block_threads=256,
        )
        self.assertFalse(res_reg["ok"])
        self.assertEqual(res_reg["verdict"], "REGRESSION")
        self.assertEqual(res_reg["exit_code"], 2)
        self.assertEqual(res_reg["summary"]["kernels_with_register_cliff_regressions"], 1)
        k = res_reg["kernels"][0]
        self.assertTrue(k["register_cliff_crossed"])
        self.assertFalse(k["register_cliff_improved"])
        self.assertLess(k["delta"]["theoretical_occupancy_pct"], 0.0)
        self.assertLess(k["delta"]["active_blocks_per_sm"], 0)
        self.assertIn("REGISTER_CLIFF_REGRESSION", [r["code"] for r in k["regressions"]])
        self.assertIn("[CLIFF!]", res_reg["summary_text"])

        # Reversing A and B (72 -> 64 regs) crosses upward -> IMPROVED (exit 0)
        res_imp = ptxas_diff.diff_ptxas_logs(
            _LOG_13_1_REG_CLIFF,
            _LOG_13_0_REG_CLIFF,
            arch="sm_121a",
            block_threads=256,
        )
        self.assertTrue(res_imp["ok"])
        self.assertEqual(res_imp["verdict"], "IMPROVED")
        self.assertEqual(res_imp["exit_code"], 0)
        self.assertTrue(res_imp["kernels"][0]["register_cliff_improved"])

        # Identical clean logs -> CLEAN (exit 0)
        res_clean = ptxas_diff.diff_ptxas_logs(
            _LOG_13_0_REG_CLIFF,
            _LOG_13_0_REG_CLIFF,
            arch="sm_121a",
            block_threads=256,
        )
        self.assertTrue(res_clean["ok"])
        self.assertEqual(res_clean["verdict"], "CLEAN")
        self.assertEqual(res_clean["exit_code"], 0)

        # Empty/unparseable logs -> INCONCLUSIVE (exit 2)
        res_empty = ptxas_diff.diff_ptxas_logs("", "", arch="sm_121a")
        self.assertFalse(res_empty["ok"])
        self.assertEqual(res_empty["verdict"], "INCONCLUSIVE")
        self.assertEqual(res_empty["exit_code"], 2)

    def test_dual_toolchain_mode_fake_binaries_cli_human_and_json_under_1s(self) -> None:
        ptx_path = self.root / "sample.ptx"
        ptx_path.write_text(_MINIMAL_PTX, encoding="utf-8")

        fake_13_0 = self.root / "ptxas_13_0"
        fake_13_0.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ]; then\n'
            '  echo "ptxas: Cuda compilation tools, release 13.0, V13.0.88"\n'
            '  echo "Build cuda_13.0.r13.0/compiler.35000000_0"\n'
            "  exit 0\n"
            "fi\n"
            "cat >&2 <<'EOF'\n"
            "ptxas info    : Compiling entry function 'sample_pdl_kernel' for 'sm_121a'\n"
            "ptxas info    : Function properties for sample_pdl_kernel\n"
            "    32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
            "ptxas info    : Used 64 registers, used 1 barriers, 2048 bytes smem, 360 bytes cmem[0], 32 bytes lmem\n"
            "EOF\n"
            "exit 0\n",
            encoding="utf-8",
        )
        fake_13_0.chmod(fake_13_0.stat().st_mode | stat.S_IXUSR)

        fake_13_1 = self.root / "ptxas_13_1"
        fake_13_1.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ]; then\n'
            '  echo "ptxas: Cuda compilation tools, release 13.1, V13.1.115"\n'
            '  echo "Build cuda_13.1.r13.1/compiler.37061995_0"\n'
            "  exit 0\n"
            "fi\n"
            "cat >&2 <<'EOF'\n"
            "ptxas info    : Compiling entry function 'sample_pdl_kernel' for 'sm_121a'\n"
            "ptxas info    : Function properties for sample_pdl_kernel\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 72 registers, used 1 barriers, 2048 bytes smem, 360 bytes cmem[0], 0 bytes lmem\n"
            "EOF\n"
            "exit 0\n",
            encoding="utf-8",
        )
        fake_13_1.chmod(fake_13_1.stat().st_mode | stat.S_IXUSR)

        t0 = time.perf_counter()
        rc, out, err = _run_cli([
            "ptxas-diff", str(ptx_path),
            "--arch", "sm_121a",
            "--ptxas-13-0", str(fake_13_0),
            "--ptxas-13-1", str(fake_13_1),
            "--json",
        ])
        elapsed_s = time.perf_counter() - t0
        self.assertLess(elapsed_s, 1.0, f"Dual-ptxas diff exceeded 1.0s CPU budget ({elapsed_s:.3f}s)")
        self.assertEqual(rc, 2, err)
        data = json.loads(out)
        self.assertEqual(data["verdict"], "REGRESSION_AND_SPILL_CLUE")
        self.assertEqual(data["toolchain_a"]["cuda_version"], "13.0.88")
        self.assertEqual(data["toolchain_b"]["cuda_version"], "13.1.115")
        self.assertFalse(data["confirmed_runtime_spills"])
        self.assertTrue(data["kernels"][0]["register_cliff_crossed"])
        self.assertEqual(data["kernels"][0]["spill_clues"][0]["code"], "SPILL_CLUE_HIDDEN_IN_B")

        # Human output via CLI + --out
        out_file = self.root / "ptxas_diff.json"
        rc_h, out_h, err_h = _run_cli([
            "ptxas-diff", str(ptx_path),
            "--arch", "sm_121a",
            "--ptxas-13-0", str(fake_13_0),
            "--ptxas-13-1", str(fake_13_1),
            "--out", str(out_file),
        ])
        self.assertEqual(rc_h, 2, err_h)
        self.assertIn("Dual-ptxas Diff: REGRESSION_AND_SPILL_CLUE", out_h)
        self.assertIn("sample_pdl_kernel", out_h)
        self.assertIn("UNCONFIRMED compiler diagnostic clues only", out_h)
        self.assertTrue(out_file.is_file())

        # Identical binary for both sides fails closed -> INCONCLUSIVE (exit 2)
        rc_same, out_same, _ = _run_cli([
            "ptxas-diff", str(ptx_path),
            "--arch", "sm_121a",
            "--ptxas-13-0", str(fake_13_1),
            "--ptxas-13-1", str(fake_13_1),
            "--json",
        ])
        self.assertEqual(rc_same, 2)
        self.assertEqual(json.loads(out_same)["verdict"], "INCONCLUSIVE")
        self.assertEqual(json.loads(out_same)["findings"][0]["code"], "IDENTICAL_PTXAS_BINARY")

    def test_cli_ptxas_diff_verbose_log_files_and_arch_check_integration(self) -> None:
        la = self.root / "log_13_0.txt"
        lb = self.root / "log_13_1.txt"
        la.write_text(_LOG_13_0_HIDDEN_SPILL, encoding="utf-8")
        lb.write_text(_LOG_13_1_HIDDEN_SPILL, encoding="utf-8")

        rc, out, err = _run_cli([
            "ptxas-diff", "--log-13-0", str(la), "--log-13-1", str(lb),
            "--arch", "sm_121a", "--json",
        ])
        self.assertEqual(rc, 2, err)
        d = json.loads(out)
        self.assertEqual(d["verdict"], "SPILL_CLUE")
        self.assertFalse(d["confirmed_runtime_spills"])

        # arch-check integration with --ptxas-log-13-0/--ptxas-log-13-1
        rc_ac, out_ac, err_ac = _run_cli([
            "arch-check",
            "--source-arch", "sm_120a",
            "--target-chip", "gb10",
            "--target-arch", "sm_121a",
            "--ptxas-log-13-0", str(la),
            "--ptxas-log-13-1", str(lb),
        ])
        self.assertEqual(rc_ac, 0, err_ac)  # spill clue is WARN (unconfirmed clue, does not falsely block portability)
        ac_data = json.loads(out_ac)
        self.assertIn("ptxas_diff", ac_data)
        self.assertEqual(ac_data["ptxas_diff"]["verdict"], "SPILL_CLUE")
        self.assertFalse(ac_data["ptxas_diff"]["confirmed_runtime_spills"])
        self.assertIn("SPILL_CLUE_HIDDEN_IN_B", [f["code"] for f in ac_data["findings"]])


class TestV070CrossSubsystemCompatibility(unittest.TestCase):
    """Verify v0.7.0 preserves inspect/check/race/ablate/Lean4/Lachesis compatibility."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_inspect_check_race_ablate_lean4_lachesis_compatibility(self) -> None:
        # 1. `inspect` without --pdl continues to produce standard Action Card JSON
        db = _create_nsys_sqlite(
            self.root / "compat.sqlite",
            kernels=[
                {"start": 1000, "end": 50000, "deviceId": 0, "contextId": 1, "streamId": 1, "correlationId": 1, "name": "gemv_main"},
                {"start": 51000, "end": 100000, "deviceId": 0, "contextId": 1, "streamId": 1, "correlationId": 2, "name": "gemv_main"},
            ],
        )
        rc_i, out_i, err_i = _run_cli(["inspect", str(db), "--json"])
        self.assertEqual(rc_i, 0, err_i)
        insp = json.loads(out_i)
        self.assertTrue(insp["ok"])
        self.assertIn("bottleneck", insp)

        # 2. `check` with --ptxas-log-13-0/--ptxas-log-13-1 integrates cleanly on a .ptx file
        ptx_file = self.root / "compat.ptx"
        ptx_file.write_text(_MINIMAL_PTX, encoding="utf-8")
        la = self.root / "l130.txt"
        lb = self.root / "l131.txt"
        la.write_text(
            _LOG_13_0_HIDDEN_SPILL.replace("_Z14fitq_rot_gemv_v", "sample_pdl_kernel"),
            encoding="utf-8",
        )
        lb.write_text(
            _LOG_13_1_HIDDEN_SPILL.replace("_Z14fitq_rot_gemv_v", "sample_pdl_kernel"),
            encoding="utf-8",
        )
        rc_c, out_c, _ = _run_cli([
            "check", str(ptx_file), "--arch", "sm_121a", "--entry", "sample_pdl_kernel",
            "--ptxas-log-13-0", str(la), "--ptxas-log-13-1", str(lb), "--json",
        ])
        self.assertIn(rc_c, (0, 2))
        chk = json.loads(out_c)
        self.assertIn("ptxas_diff", chk)
        self.assertEqual(chk["ptxas_diff"]["verdict"], "SPILL_CLUE")
        self.assertFalse(chk["ptxas_diff"]["confirmed_runtime_spills"])
        self.assertIn("verify_sync", chk)

        # 3. `race --scaffold` still works cleanly on CPU
        scaf_cu = self.root / "bench_compat.cu"
        rc_r, out_r, err_r = _run_cli(["race", "--scaffold", "compat_kernel", "--out", str(scaf_cu)])
        self.assertEqual(rc_r, 0, err_r)
        self.assertTrue(scaf_cu.is_file())

        # 4. `ablate plan` + `ablate emit-toggle-header` still work cleanly on CPU
        plan_json = self.root / "plan.json"
        rc_ab, out_ab, err_ab = _run_cli([
            "ablate", "plan", "--toggles", "pdl,splitk,vec4", "--design", "factorial",
            "--out", str(plan_json), "--json",
        ])
        self.assertEqual(rc_ab, 0, err_ab)
        self.assertTrue(json.loads(out_ab)["ok"])
        hdr_h = self.root / "toggles.h"
        rc_hdr, _, err_hdr = _run_cli([
            "ablate", "emit-toggle-header", "--lang", "cpp", "--toggles", "pdl,splitk",
            "--out", str(hdr_h),
        ])
        self.assertEqual(rc_hdr, 0, err_hdr)
        self.assertTrue(hdr_h.is_file())

        # 5. Lachesis `verify-sync --from-ptx` still works cleanly on CPU
        rc_vs, out_vs, _ = _run_cli([
            "verify-sync", "--from-ptx", str(ptx_file), "--entry", "sample_pdl_kernel",
        ])
        self.assertIn(rc_vs, (0, 2))
        vs_data = json.loads(out_vs)
        self.assertEqual(vs_data["schema"], "cuda-xray-verify-sync/1")

        # 6. Lean 4 `lean-proof gate` still works cleanly on CPU
        rc_lp, out_lp, _ = _run_cli([
            "lean-proof", "gate", "--ptx", str(ptx_file), "--entry", "sample_pdl_kernel",
            "--graduation", "--json",
        ])
        self.assertIn(rc_lp, (0, 2))
        lp_data = json.loads(out_lp)
        self.assertEqual(lp_data["schema"], "cuda-xray-lean-proof-gate/1")


if __name__ == "__main__":
    unittest.main()
