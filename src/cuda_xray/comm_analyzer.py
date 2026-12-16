"""Multi-rank communication/compute timeline analyzer, fail-closed clock-sync gate, and regime classifier.

Pure stdlib (Python >= 3.9), offline CPU-only, zero GPU/SSH/network side effects.

Hard invariants:
  - Exact integer-nanosecond half-open `[start, end)` sweep-line interval engine so local overlap
    `|C ∩ K| / |C|` and exposed comm `|C \\ K|` remain exact even with overlapping streams.
  - Safe read-only SQLite access (`?mode=ro`), rejecting missing/corrupt DBs, missing required tables,
    pending WAL files, and `lost_records > 0` / `CUPTI_ACTIVITY_KIND_DROPPED` flags.
  - Strict device/context/stream isolation: intervals are NEVER merged across mismatched CUDA contexts.
  - Fail-closed cross-rank clock-sync gate: missing receipt, missing bracket/dispersion fields,
    backward clock steps (`step_detected=True`), excessive pairwise uncertainty (`ε_i + ε_j`),
    or collective causal inversions block global attribution (`authorized_for_dossier=False`, exit `2`),
    while rank-local overlap metrics STILL compute accurately and global makespan/straggler stay `None`.
  - Victim vs late-producer attribution: the rank waiting longest inside a collective is the victim;
    the rank entering latest is the straggler, further separated into `compute_skew` vs `host_launch_delay`.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Any, Mapping, Sequence
from urllib.parse import quote as _url_quote

from .fabric import classify_nccl_transport_subtype, parse_nccl_debug_transport

COMM_ANALYSIS_SCHEMA = "cuda-xray-comm-analysis/1"
CLOCK_SYNC_SCHEMA = "cuda-xray-clock-sync/1"

DEFAULT_COMM_NVTX_REGEX = (
    r"(?i)(nccl|ibv_|rdma|roce|doca_rdma|ring_allreduce"
    r"|alltoall|all_to_all|moe_dispatch|moe_combine|expert_dispatch|expert_combine"
    r"|p2p_handoff|pp_send|pp_recv|stage_handoff|cudaMemcpyPeer)"
)
DEFAULT_NCCL_KERNEL_REGEX = (
    r"(?i)(?:ncclDevKernel_|ncclKernel_|ncclAllReduce|ncclAllGather"
    r"|ncclReduceScatter|ncclBroadcast|ncclSendRecv|ncclAllToAll"
    r"|cudaMemcpyPeer|cudaMemcpyPeerAsync|\[CUDA\s+memcpy\s+PtoP\]"
    r"|p2p_allreduce|custom_allreduce)"
)
DEFAULT_MAX_SKEW_US = 500.0
DEFAULT_HOST_GAP_THRESHOLD_NS = 50_000  # 50 us minimum unlabeled GPU idle gap counted as host-enqueue stall
TINY_COLLECTIVE_MAX_BYTES = 4096
TINY_COLLECTIVE_MAX_DURATION_NS = 50_000  # 50 us fallback when payload bytes are absent from trace
SMALL_ALLREDUCE_MAX_BYTES = 65_536  # 64 KiB decode AllReduce custom-P2P opportunity ceiling
SMALL_ALLREDUCE_MIN_COUNT = 4
PIPELINE_BUBBLE_HIGH_THRESHOLD = 0.20  # 20% measured pipeline bubble
PIPELINE_STAGE_SKEW_THRESHOLD_PCT = 15.0
PIPELINE_P2P_OVERLAP_MIN_PCT = 25.0
EP_LOAD_SKEW_THRESHOLD_RATIO = 1.25
PROXY_WAKEUP_GAP_THRESHOLD_NS = 20_000_000  # 20 ms inter-collective idle gap
PROXY_WAKEUP_TAIL_LATENCY_US = 200.0  # 200 us elevated launch/host-wake tail latency

_ALLREDUCE_RE = re.compile(r"(?i)(?:allreduce|all_reduce)")
_P2P_HANDOFF_RE = re.compile(
    r"(?i)(?:sendrecv|send_recv|cudamemcpypeer|memcpy\s+ptop|p2p_handoff|pp_send|pp_recv|stage_handoff)"
)
_ALLTOALL_EP_RE = re.compile(
    r"(?i)(?:alltoall|all_to_all|moe_dispatch|moe_combine|expert_dispatch|expert_combine)"
)
_HEAD_PAD_RE = re.compile(r"(?i)(?:head_pad|pad_heads|kv_head_pad|tp_pad)")

COMM_REGIMES: tuple[str, ...] = (
    "ROCE_FABRIC_DEGRADED",
    "STRAGGLER_BOUND",
    "COMM_BOUND",
    "HOST_SYNC_BOUND",
    "COMPUTE_OR_MEM_BOUND",
    "UNVERIFIED",
)

_HOST_SYNC_API_RE = re.compile(
    r"(?i)\b(?:cudaStreamSynchronize|cudaDeviceSynchronize|cudaEventSynchronize|cuCtxSynchronize|cuStreamSynchronize)\b"
)
_LAUNCH_API_RE = re.compile(
    r"(?i)\b(?:cudaLaunchKernel|cudaLaunchCooperativeKernel|cuLaunchKernel)\b"
)
_NIC_ERROR_COUNTER_KEYS: frozenset[str] = frozenset({
    "port_rcv_errors",
    "port_xmit_discards",
    "port_rcv_remote_physical_errors",
    "port_rcv_switch_relay_errors",
    "link_downed",
    "link_error_recovery",
    "symbol_error",
    "local_link_integrity_errors",
    "excessive_buffer_overrun_errors",
    "vl15_dropped",
    "out_of_sequence",
    "packet_seq_err",
    "rnr_nak_retry_err",
    "implied_nak_seq_err",
    "rx_crc_errors",
    "rx_discards",
    "roce_adp_retrans",
    "rx_out_of_buffer",
})
_LOST_RECORD_COL_NAMES: frozenset[str] = frozenset({
    "lost_records",
    "lostrecords",
    "dropped_records",
    "droppedrecords",
    "numdropped",
    "num_dropped",
    "dropped_events",
    "lost_events",
})


# --------------------------------------------------------------------------- Shared Normalization & Validation Helpers

def normalize_host_isa(raw: str | None) -> str:
    """Normalize host ISA strings (`x86_64`/`amd64` -> `x86_64`, `aarch64`/`arm64` -> `aarch64`)."""
    s = str(raw or "").strip().lower()
    if s in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if s in ("aarch64", "arm64"):
        return "aarch64"
    return s


def _norm_cuda_uuid(raw: str | None) -> str | None:
    s = str(raw or "").strip()
    if not s:
        return None
    up = s.upper()
    if up.startswith("GPU-"):
        body = up[4:]
        if re.fullmatch(r"[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}", body):
            return f"GPU-{body}"
        return None
    if up.startswith("MIG-"):
        if len(up) >= 12 and re.fullmatch(r"MIG-[0-9A-F-]+", up):
            return up
        return None
    if re.fullmatch(r"[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}", up):
        return f"GPU-{up}"
    return None


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        s = str(val).strip().replace(",", "")
        if not s:
            return None
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _strict_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        return int(val)
    try:
        s = str(val).strip().replace(",", "")
        if not s:
            return None
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        f = float(s)
        if math.isfinite(f) and f.is_integer():
            return int(f)
        return None
    except ValueError:
        return None


def _load_json_or_dict(obj: Mapping[str, Any] | Path | str | None, label: str) -> tuple[dict[str, Any] | None, str | None]:
    if obj is None:
        return None, None
    if isinstance(obj, Mapping):
        return dict(obj), None
    if isinstance(obj, (str, Path)):
        p = Path(obj)
        if not p.is_file():
            return None, f"{label} file not found: {p}"
        try:
            parsed = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"Malformed {label} JSON {p}: {exc}"
        if not isinstance(parsed, dict):
            return None, f"{label} JSON {p} must be a JSON object"
        return parsed, None
    return None, f"{label} must be a dict or JSON file path"


# --------------------------------------------------------------------------- Exact Integer-ns Sweep-Line Engine

def merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge half-open integer-nanosecond intervals `[start, end)` into sorted disjoint spans.

    Degenerate intervals (`end <= start`) are ignored. Raises `ValueError` on bool or non-integer endpoints.
    """
    cleaned: list[tuple[int, int]] = []
    for item in intervals:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"Interval must be a 2-tuple (start_ns, end_ns), got {item!r}")
        s_raw, e_raw = item[0], item[1]
        if isinstance(s_raw, bool) or isinstance(e_raw, bool):
            raise ValueError(f"Interval endpoints must be integer ns (not bool), got {item!r}")
        if not isinstance(s_raw, int) or not isinstance(e_raw, int):
            raise ValueError(f"Interval endpoints must be exact int ns, got {item!r}")
        if e_raw > s_raw:
            cleaned.append((s_raw, e_raw))
    if not cleaned:
        return []
    cleaned.sort()
    merged: list[tuple[int, int]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def interval_union_ns(intervals: Sequence[tuple[int, int]]) -> int:
    """Return exact total duration in integer nanoseconds covered by the union of `[start, end)` intervals."""
    return sum(e - s for s, e in merge_intervals(intervals))


def interval_intersection_ns(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> int:
    """Return exact integer-nanosecond intersection `|A ∩ B|` of two interval collections."""
    ma = merge_intervals(a)
    mb = merge_intervals(b)
    if not ma or not mb:
        return 0
    i = 0
    j = 0
    total = 0
    na = len(ma)
    nb = len(mb)
    while i < na and j < nb:
        lo = ma[i][0] if ma[i][0] >= mb[j][0] else mb[j][0]
        hi = ma[i][1] if ma[i][1] <= mb[j][1] else mb[j][1]
        if hi > lo:
            total += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def interval_difference_ns(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> int:
    """Return exact integer-nanosecond exposed duration `|A \\ B| = |A| - |A ∩ B|`."""
    return interval_union_ns(a) - interval_intersection_ns(a, b)


def _clip_intervals_ns(intervals: Sequence[tuple[int, int]], win_start: int, win_end: int) -> list[tuple[int, int]]:
    if win_end <= win_start or not intervals:
        return []
    out: list[tuple[int, int]] = []
    for s, e in intervals:
        cs = s if s >= win_start else win_start
        ce = e if e <= win_end else win_end
        if ce > cs:
            out.append((cs, ce))
    return out


# --------------------------------------------------------------------------- Trace Extraction (SQLite Read-Only + CSV + Dict)

def _read_text_maybe_gz(path: Path) -> str:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


def _classify_nccl_kernel(name: str, nccl_re: re.Pattern[str]) -> bool:
    return bool(name and nccl_re.search(name))


def _classify_comm_kind(name: str) -> str:
    """Classify a communication event name into ``allreduce``, ``sendrecv_p2p``, ``alltoall_ep``, or ``other``."""
    s = (name or "").strip()
    if _P2P_HANDOFF_RE.search(s):
        return "sendrecv_p2p"
    if _ALLTOALL_EP_RE.search(s):
        return "alltoall_ep"
    if _ALLREDUCE_RE.search(s):
        return "allreduce"
    return "other"


def _is_memory_op_name(name: str) -> bool:
    low = (name or "").strip().lower()
    if "ptop" in low or "peer" in low:
        return False
    return low.startswith(("[cuda memcpy", "[cuda memset", "cuda memcpy", "cuda memset"))


def _extract_sqlite_trace(
    path: Path,
    *,
    rank_id: str,
    comm_nvtx_re: re.Pattern[str],
    nccl_kernel_re: re.Pattern[str],
    barrier_nvtx_re: re.Pattern[str] | None,
) -> dict[str, Any]:
    if not path.is_file():
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "sqlite",
            "source_path": str(path),
            "error_code": "TRACE_NOT_FOUND",
            "error": f"Rank {rank_id}: SQLite trace not found: {path}",
        }

    # Reject pending uncheckpointed WAL files (incomplete export or concurrent writer)
    wal_path = Path(f"{path}-wal")
    if wal_path.is_file():
        try:
            if wal_path.stat().st_size > 0:
                return {
                    "ok": False,
                    "rank": rank_id,
                    "source_kind": "sqlite",
                    "source_path": str(path),
                    "error_code": "TRACE_INCOMPLETE_WAL",
                    "error": f"Rank {rank_id}: SQLite trace has non-empty pending WAL file ({wal_path.name}); export is incomplete.",
                }
        except OSError:
            pass

    uri = f"file:{_url_quote(str(path.resolve()), safe='/:')}?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "sqlite",
            "source_path": str(path),
            "error_code": "CORRUPT_SQLITE_DB",
            "error": f"Rank {rank_id}: failed to open SQLite trace read-only ({path}): {exc}",
        }

    unavailable_fields: list[str] = []
    try:
        cur = con.cursor()
        # Basic integrity / schema read (catches corrupt/non-SQLite files immediately)
        tables = {
            str(r[0])
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if r and r[0]
        }

        # 1. Check for lost/dropped records across standard metadata & CUPTI dropped tables
        if "CUPTI_ACTIVITY_KIND_DROPPED" in tables:
            d_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_DROPPED)").fetchall()}
            drop_col = next((c for c in d_cols if c.lower() in _LOST_RECORD_COL_NAMES), None)
            if drop_col:
                row = cur.execute(f'SELECT COALESCE(SUM("{drop_col}"), 0) FROM CUPTI_ACTIVITY_KIND_DROPPED').fetchone()
                dropped = int(row[0]) if row and row[0] is not None else 0
            else:
                row = cur.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_DROPPED").fetchone()
                dropped = int(row[0]) if row and row[0] is not None else 0
            if dropped > 0:
                return {
                    "ok": False,
                    "rank": rank_id,
                    "source_kind": "sqlite",
                    "source_path": str(path),
                    "error_code": "TRACE_LOST_RECORDS",
                    "error": f"Rank {rank_id}: SQLite trace reports {dropped} dropped/lost CUPTI records in CUPTI_ACTIVITY_KIND_DROPPED.",
                }

        for tbl in sorted(tables):
            if tbl.startswith("sqlite_"):
                continue
            t_cols = {str(r[1]) for r in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()}
            for col in sorted(t_cols):
                if col.lower() in _LOST_RECORD_COL_NAMES:
                    row = cur.execute(f'SELECT MAX("{col}") FROM "{tbl}" WHERE "{col}" IS NOT NULL').fetchone()
                    if row and row[0] is not None:
                        lost_val = _finite_float(row[0])
                        if lost_val is not None and lost_val > 0:
                            return {
                                "ok": False,
                                "rank": rank_id,
                                "source_kind": "sqlite",
                                "source_path": str(path),
                                "error_code": "TRACE_LOST_RECORDS",
                                "error": f"Rank {rank_id}: SQLite table {tbl}.{col} reports lost_records={int(lost_val)} > 0.",
                            }

        # 2. Validate required tables
        missing_req = [t for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "StringIds") if t not in tables]
        if missing_req:
            return {
                "ok": False,
                "rank": rank_id,
                "source_kind": "sqlite",
                "source_path": str(path),
                "error_code": "MISSING_REQUIRED_TABLES",
                "error": f"Rank {rank_id}: SQLite trace {path} lacks required table(s): {', '.join(missing_req)}.",
            }

        # 3. Extract device UUID mapping (fail closed on contradictory mappings)
        gpu_id_to_uuid: dict[int, str] = {}
        if "TARGET_INFO_GPU" in tables:
            g_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(TARGET_INFO_GPU)").fetchall()}
            if {"id", "uuid"}.issubset(g_cols):
                for gid_v, u_raw in cur.execute("SELECT id, uuid FROM TARGET_INFO_GPU").fetchall():
                    if gid_v is None:
                        continue
                    gid_i = int(gid_v)
                    nu = _norm_cuda_uuid(u_raw)
                    if nu is None:
                        continue
                    if gid_i in gpu_id_to_uuid and gpu_id_to_uuid[gid_i] != nu:
                        return {
                            "ok": False,
                            "rank": rank_id,
                            "source_kind": "sqlite",
                            "source_path": str(path),
                            "error_code": "CONFLICTING_DEVICE_MAPPING",
                            "error": f"Rank {rank_id}: TARGET_INFO_GPU id={gid_i} maps to conflicting UUIDs.",
                        }
                    gpu_id_to_uuid[gid_i] = nu

        # 4. Extract kernels with strict (device_id, context_id, stream_id) isolation
        k_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()}
        if not {"start", "end"}.issubset(k_cols):
            return {
                "ok": False,
                "rank": rank_id,
                "source_kind": "sqlite",
                "source_path": str(path),
                "error_code": "INVALID_KERNEL_SCHEMA",
                "error": f"Rank {rank_id}: CUPTI_ACTIVITY_KIND_KERNEL missing start/end columns.",
            }

        has_m = "mangledName" in k_cols
        has_d = "demangledName" in k_cols
        has_s = "shortName" in k_cols
        has_plain = "name" in k_cols
        if not (has_m or has_d or has_s or has_plain):
            return {
                "ok": False,
                "rank": rank_id,
                "source_kind": "sqlite",
                "source_path": str(path),
                "error_code": "INVALID_KERNEL_SCHEMA",
                "error": f"Rank {rank_id}: CUPTI_ACTIVITY_KIND_KERNEL lacks any kernel name column.",
            }

        sel_dev = "k.deviceId" if "deviceId" in k_cols else "0"
        sel_ctx = "k.contextId" if "contextId" in k_cols else "0"
        sel_strm = "k.streamId" if "streamId" in k_cols else "0"
        sel_corr = "k.correlationId" if "correlationId" in k_cols else "NULL"
        sel_m = "s_m.value" if has_m else "NULL"
        sel_d = "s_d.value" if has_d else "NULL"
        sel_s = "s_s.value" if has_s else "NULL"
        sel_p = "k.name" if has_plain else "NULL"

        joins = []
        if has_m:
            joins.append("LEFT JOIN StringIds s_m ON k.mangledName = s_m.id")
        if has_d:
            joins.append("LEFT JOIN StringIds s_d ON k.demangledName = s_d.id")
        if has_s:
            joins.append("LEFT JOIN StringIds s_s ON k.shortName = s_s.id")

        k_rows = cur.execute(
            f"""
            SELECT k.start, k."end", {sel_dev}, {sel_ctx}, {sel_strm}, {sel_corr},
                   {sel_m}, {sel_d}, {sel_s}, {sel_p}
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            {' '.join(joins)}
            ORDER BY k.start ASC
            """
        ).fetchall()

        compute_events: list[dict[str, Any]] = []
        comm_events: list[dict[str, Any]] = []
        observed_device_ids: set[int] = set()

        for row in k_rows:
            st = _strict_int(row[0])
            en = _strict_int(row[1])
            dev_id = _strict_int(row[2])
            if dev_id is None:
                dev_id = 0
            ctx_id = _strict_int(row[3])
            if ctx_id is None:
                ctx_id = 0
            strm_id = _strict_int(row[4])
            if strm_id is None:
                strm_id = 0
            corr_id = _strict_int(row[5])
            observed_device_ids.add(dev_id)
            if st is None or en is None or en <= st:
                continue

            names = [str(x).strip() for x in (row[6], row[7], row[8], row[9]) if x is not None and str(x).strip()]
            primary_name = names[0] if names else "<unknown>"
            is_comm = any(_classify_nccl_kernel(nm, nccl_kernel_re) for nm in names)
            ev = {
                "start_ns": st,
                "end_ns": en,
                "name": primary_name,
                "device_id": dev_id,
                "context_id": ctx_id,
                "stream_id": strm_id,
                "correlation_id": corr_id,
                "source": "nccl_kernel" if is_comm else "cuda_kernel",
            }
            if is_comm:
                comm_events.append(ev)
            else:
                compute_events.append(ev)

        # 5. Extract NVTX_EVENTS (optional; required for custom ibverbs/RoCE/DOCA rings & barrier verification)
        nvtx_comm_events: list[dict[str, Any]] = []
        barrier_events: list[dict[str, Any]] = []
        if "NVTX_EVENTS" in tables:
            n_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(NVTX_EVENTS)").fetchall()}
            if {"start", "end"}.issubset(n_cols):
                has_text = "text" in n_cols
                has_tid = "textId" in n_cols
                sel_nt = "n.text" if has_text else "NULL"
                sel_ns = "s_n.value" if has_tid else "NULL"
                sel_ndev = "n.deviceId" if "deviceId" in n_cols else "NULL"
                sel_nctx = "n.contextId" if "contextId" in n_cols else "NULL"
                sel_nstrm = "n.streamId" if "streamId" in n_cols else "NULL"
                join_n = "LEFT JOIN StringIds s_n ON n.textId = s_n.id" if has_tid else ""
                n_rows = cur.execute(
                    f"""
                    SELECT n.start, n."end", {sel_nt}, {sel_ns}, {sel_ndev}, {sel_nctx}, {sel_nstrm}
                    FROM NVTX_EVENTS n
                    {join_n}
                    WHERE n.start IS NOT NULL AND n."end" IS NOT NULL
                    ORDER BY n.start ASC
                    """
                ).fetchall()
                for row in n_rows:
                    st = _strict_int(row[0])
                    en = _strict_int(row[1])
                    if st is None or en is None or en <= st:
                        continue
                    txt = str(row[2] or "").strip() or str(row[3] or "").strip()
                    if not txt:
                        continue
                    ndev = _strict_int(row[4])
                    nctx = _strict_int(row[5])
                    nstrm = _strict_int(row[6])
                    if barrier_nvtx_re is not None and barrier_nvtx_re.search(txt):
                        barrier_events.append({
                            "start_ns": st,
                            "end_ns": en,
                            "name": txt,
                            "device_id": ndev,
                            "context_id": nctx,
                        })
                    if comm_nvtx_re.search(txt):
                        nvtx_comm_events.append({
                            "start_ns": st,
                            "end_ns": en,
                            "name": txt,
                            "device_id": ndev,
                            "context_id": nctx,
                            "stream_id": nstrm,
                            "correlation_id": None,
                            "source": "nvtx",
                        })
        else:
            unavailable_fields.append(f"{rank_id}.nvtx_events")

        # 6. Extract CUPTI_ACTIVITY_KIND_SYNCHRONIZATION
        sync_events: list[dict[str, Any]] = []
        if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables:
            sy_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION)").fetchall()}
            if {"start", "end"}.issubset(sy_cols):
                sel_sctx = "contextId" if "contextId" in sy_cols else "NULL"
                sel_sstrm = "streamId" if "streamId" in sy_cols else "NULL"
                sel_scorr = "correlationId" if "correlationId" in sy_cols else "NULL"
                for row in cur.execute(
                    f'SELECT start, "end", {sel_sctx}, {sel_sstrm}, {sel_scorr} FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION ORDER BY start ASC'
                ).fetchall():
                    st = _strict_int(row[0])
                    en = _strict_int(row[1])
                    if st is None or en is None or en <= st:
                        continue
                    sync_events.append({
                        "start_ns": st,
                        "end_ns": en,
                        "name": "cupti_sync",
                        "context_id": _strict_int(row[2]),
                        "stream_id": _strict_int(row[3]),
                        "correlation_id": _strict_int(row[4]),
                        "source": "cupti_sync",
                    })
        else:
            unavailable_fields.append(f"{rank_id}.synchronization_table")

        # 7. Extract CUPTI_ACTIVITY_KIND_RUNTIME (host sync API calls + launch correlation timestamps)
        runtime_sync_events: list[dict[str, Any]] = []
        launch_by_corr: dict[int, tuple[int, int]] = {}
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            rt_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)").fetchall()}
            if {"start", "end"}.issubset(rt_cols):
                has_nid = "nameId" in rt_cols
                has_rn = "name" in rt_cols
                sel_rn = "s_r.value" if has_nid else ("r.name" if has_rn else "NULL")
                sel_rcorr = "r.correlationId" if "correlationId" in rt_cols else "NULL"
                join_r = "LEFT JOIN StringIds s_r ON r.nameId = s_r.id" if has_nid else ""
                for row in cur.execute(
                    f'SELECT r.start, r."end", {sel_rn}, {sel_rcorr} FROM CUPTI_ACTIVITY_KIND_RUNTIME r {join_r} ORDER BY r.start ASC'
                ).fetchall():
                    st = _strict_int(row[0])
                    en = _strict_int(row[1])
                    if st is None or en is None or en <= st:
                        continue
                    rname = str(row[2] or "").strip()
                    rcorr = _strict_int(row[3])
                    if _HOST_SYNC_API_RE.search(rname):
                        runtime_sync_events.append({
                            "start_ns": st,
                            "end_ns": en,
                            "name": rname,
                            "context_id": None,
                            "stream_id": None,
                            "correlation_id": rcorr,
                            "source": "runtime_sync",
                        })
                    elif rcorr is not None and _LAUNCH_API_RE.search(rname):
                        launch_by_corr[rcorr] = (st, en)
        else:
            unavailable_fields.append(f"{rank_id}.runtime_table")

        # 7b. Extract P2P memcpy events from CUPTI_ACTIVITY_KIND_MEMCPY (e.g. cudaMemcpyPeerAsync / PtoP)
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            m_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMCPY)").fetchall()}
            if {"start", "end"}.issubset(m_cols):
                sel_mdev = "deviceId" if "deviceId" in m_cols else "0"
                sel_mctx = "contextId" if "contextId" in m_cols else "0"
                sel_mstrm = "streamId" if "streamId" in m_cols else "0"
                sel_mcorr = "correlationId" if "correlationId" in m_cols else "NULL"
                sel_mkind = "copyKind" if "copyKind" in m_cols else "NULL"
                sel_mbytes = "bytes" if "bytes" in m_cols else "NULL"
                sel_msrc = "srcDeviceId" if "srcDeviceId" in m_cols else "NULL"
                sel_mdst = "dstDeviceId" if "dstDeviceId" in m_cols else "NULL"
                for row in cur.execute(
                    f"""
                    SELECT start, "end", {sel_mdev}, {sel_mctx}, {sel_mstrm}, {sel_mcorr},
                           {sel_mkind}, {sel_mbytes}, {sel_msrc}, {sel_mdst}
                    FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    ORDER BY start ASC
                    """
                ).fetchall():
                    st = _strict_int(row[0])
                    en = _strict_int(row[1])
                    ck = row[6]
                    src_d = _strict_int(row[8])
                    dst_d = _strict_int(row[9])
                    is_p2p = (
                        (isinstance(ck, int) and ck == 10)
                        or (isinstance(ck, str) and ("ptop" in ck.lower() or "peer" in ck.lower()))
                        or (src_d is not None and dst_d is not None and src_d != dst_d)
                    )
                    if not is_p2p:
                        continue
                    dev_id = _strict_int(row[2])
                    if dev_id is None:
                        dev_id = 0
                    observed_device_ids.add(dev_id)
                    if st is None or en is None or en <= st:
                        continue
                    comm_events.append({
                        "start_ns": st,
                        "end_ns": en,
                        "name": "[CUDA memcpy PtoP]",
                        "device_id": dev_id,
                        "context_id": _strict_int(row[3]) or 0,
                        "stream_id": _strict_int(row[4]) or 0,
                        "correlation_id": _strict_int(row[5]),
                        "payload_bytes": _strict_int(row[7]),
                        "source": "cupti_p2p_memcpy",
                    })

        # A merged capture must not inherit the identity of its first target.
        hosts: set[str] = set()
        targets: set[str] = set()
        for table in sorted(tables):
            if not table.upper().startswith("TARGET_INFO_") or not re.fullmatch(r"[A-Za-z0-9_]+", table):
                continue
            for col in cur.execute(f'PRAGMA table_info("{table}")').fetchall():
                name = col[1]
                key = name.lower().replace("_", "")
                if key in ("host", "hostname") or (table.upper() == "TARGET_INFO_HOST" and key == "name"):
                    values = hosts
                elif key == "hostid" or (table.upper() == "TARGET_INFO_HOST" and key == "id"):
                    values = targets
                else:
                    continue
                for (value,) in cur.execute(f'SELECT DISTINCT "{name}" FROM "{table}"'):
                    if value is None or not str(value).strip():
                        return {"ok": False, "error": f"Rank {rank_id}: incomplete SQLite host identity"}
                    values.add(str(value).strip().lower())
        if len(hosts) > 1 or len(targets) > 1:
            return {"ok": False, "error": f"Rank {rank_id}: multiple SQLite source hosts"}
        sqlite_host_id = next(iter(hosts or targets), None)

        device_uuids = sorted({gpu_id_to_uuid[d] for d in observed_device_ids if d in gpu_id_to_uuid})
        if not device_uuids and gpu_id_to_uuid:
            device_uuids = sorted(set(gpu_id_to_uuid.values()))

        return {
            "ok": True,
            "rank": rank_id,
            "source_kind": "sqlite",
            "source_path": str(path),
            "host_id": sqlite_host_id,
            "observed_device_ids": sorted(observed_device_ids),
            "gpu_id_to_uuid": dict(gpu_id_to_uuid),
            "compute_events": compute_events,
            "comm_events": comm_events,
            "nvtx_comm_events": nvtx_comm_events,
            "barrier_events": barrier_events,
            "sync_events": sync_events + runtime_sync_events,
            "launch_by_corr": launch_by_corr,
            "device_uuids": device_uuids,
            "unavailable_fields": unavailable_fields,
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "sqlite",
            "source_path": str(path),
            "error_code": "CORRUPT_SQLITE_DB",
            "error": f"Rank {rank_id}: SQLite query failed ({path}): {exc}",
        }
    finally:
        con.close()


def _extract_csv_trace(
    path: Path,
    *,
    rank_id: str,
    nccl_kernel_re: re.Pattern[str],
    comm_nvtx_re: re.Pattern[str],
) -> dict[str, Any]:
    if not path.is_file():
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "csv",
            "source_path": str(path),
            "error_code": "TRACE_NOT_FOUND",
            "error": f"Rank {rank_id}: CSV trace not found: {path}",
        }
    try:
        raw = _read_text_maybe_gz(path)
    except OSError as exc:
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "csv",
            "source_path": str(path),
            "error_code": "TRACE_READ_ERROR",
            "error": f"Rank {rank_id}: failed to read CSV trace {path}: {exc}",
        }

    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    header_idx: int | None = None
    for idx, ln in enumerate(lines):
        low = ln.lower()
        if "," in ln and any(tok in low for tok in ("start (ns)", "start_ns", "start (us)", "start_us", "start,")):
            header_idx = idx
            break
    if header_idx is None:
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "csv",
            "source_path": str(path),
            "error_code": "INVALID_CSV_TRACE",
            "error": f"Rank {rank_id}: CSV trace {path} lacks recognizable cuda_gpu_trace header.",
        }

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    low_map = {k.strip().lower(): k for k in (reader.fieldnames or []) if k}
    name_col = low_map.get("name") or low_map.get("kernel name") or low_map.get("kernel")
    start_col = low_map.get("start (ns)") or low_map.get("start_ns") or low_map.get("start (us)") or low_map.get("start_us") or low_map.get("start")
    end_col = low_map.get("end (ns)") or low_map.get("end_ns") or low_map.get("end (us)") or low_map.get("end_us") or low_map.get("end")
    dur_col = low_map.get("duration (ns)") or low_map.get("duration_ns") or low_map.get("duration (us)") or low_map.get("duration_us") or low_map.get("duration")
    dev_col = low_map.get("device") or low_map.get("gpu")
    ctx_col = low_map.get("context") or low_map.get("ctx") or low_map.get("contextid")
    strm_col = low_map.get("strm") or low_map.get("stream") or low_map.get("streamid")

    if not name_col or not start_col or (not end_col and not dur_col):
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "csv",
            "source_path": str(path),
            "error_code": "INVALID_CSV_TRACE",
            "error": f"Rank {rank_id}: CSV trace {path} missing required Name/Start/Duration(or End) columns.",
        }

    is_us = "us" in start_col.lower() or (dur_col is not None and "us" in dur_col.lower()) or (end_col is not None and "us" in end_col.lower())
    scale = 1000.0 if is_us else 1.0

    compute_events: list[dict[str, Any]] = []
    comm_events: list[dict[str, Any]] = []
    for row in reader:
        kname = str(row.get(name_col) or "").strip()
        if not kname or _is_memory_op_name(kname):
            continue
        sv = _finite_float(row.get(start_col))
        if sv is None:
            continue
        st_ns = int(round(sv * scale))
        if end_col and row.get(end_col) not in (None, ""):
            ev_v = _finite_float(row.get(end_col))
            if ev_v is None:
                continue
            en_ns = int(round(ev_v * scale))
        else:
            dv = _finite_float(row.get(dur_col)) if dur_col else None
            if dv is None:
                continue
            en_ns = st_ns + int(round(dv * scale))
        if en_ns <= st_ns:
            continue
        dev_raw = str(row.get(dev_col) or "0").strip() if dev_col else "0"
        m_dev = re.search(r"(\d+)", dev_raw)
        dev_id = int(m_dev.group(1)) if m_dev else 0
        ctx_id = _strict_int(row.get(ctx_col)) if ctx_col else 0
        if ctx_id is None:
            ctx_id = 0
        strm_id = _strict_int(row.get(strm_col)) if strm_col else 0
        if strm_id is None:
            strm_id = 0

        is_comm = _classify_nccl_kernel(kname, nccl_kernel_re) or bool(comm_nvtx_re.search(kname))
        ev = {
            "start_ns": st_ns,
            "end_ns": en_ns,
            "name": kname,
            "device_id": dev_id,
            "context_id": ctx_id,
            "stream_id": strm_id,
            "correlation_id": None,
            "source": "nccl_kernel" if is_comm else "cuda_kernel",
        }
        if is_comm:
            comm_events.append(ev)
        else:
            compute_events.append(ev)

    return {
        "ok": True,
        "rank": rank_id,
        "source_kind": "csv",
        "source_path": str(path),
        "compute_events": compute_events,
        "comm_events": comm_events,
        "nvtx_comm_events": [],
        "barrier_events": [],
        "sync_events": [],
        "launch_by_corr": {},
        "device_uuids": [],
        "unavailable_fields": [f"{rank_id}.nvtx_events", f"{rank_id}.synchronization_table", f"{rank_id}.runtime_table"],
    }


_BYTE_HINT_RE = re.compile(r"\b(\d+)\s*(KiB|KB|B)\b", re.IGNORECASE)


def _extract_payload_bytes(ev: Mapping[str, Any], name: str = "") -> int | None:
    for key in ("bytes", "payload_bytes", "msg_bytes", "size_bytes"):
        if key in ev and ev[key] is not None:
            iv = _strict_int(ev[key])
            if iv is not None and iv >= 0:
                return iv
    if name:
        m = _BYTE_HINT_RE.search(name)
        if m:
            num = int(m.group(1))
            unit = m.group(2).lower()
            if unit == "kib":
                return num * 1024
            if unit == "kb":
                return num * 1000
            return num
    return None


def _extract_dict_trace(
    data: Mapping[str, Any],
    *,
    rank_id: str,
    comm_nvtx_re: re.Pattern[str],
    nccl_kernel_re: re.Pattern[str],
    barrier_nvtx_re: re.Pattern[str] | None,
) -> dict[str, Any]:
    lost = _finite_float(data.get("lost_records"))
    if lost is not None and lost > 0:
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "dict",
            "source_path": None,
            "error_code": "TRACE_LOST_RECORDS",
            "error": f"Rank {rank_id}: trace fixture reports lost_records={int(lost)} > 0.",
        }

    compute_events: list[dict[str, Any]] = []
    comm_events: list[dict[str, Any]] = []
    nvtx_comm_events: list[dict[str, Any]] = []
    barrier_events: list[dict[str, Any]] = []
    sync_events: list[dict[str, Any]] = []
    launch_by_corr: dict[int, tuple[int, int]] = {}

    for lev in data.get("launches") or []:
        if not isinstance(lev, Mapping):
            continue
        cid = _strict_int(lev.get("correlation_id"))
        lst = _strict_int(lev.get("start_ns"))
        len_ns = _strict_int(lev.get("end_ns"))
        if cid is not None and lst is not None and len_ns is not None and len_ns >= lst:
            launch_by_corr[cid] = (lst, len_ns)

    for ev in data.get("kernels") or []:
        st = _strict_int(ev.get("start_ns"))
        en = _strict_int(ev.get("end_ns"))
        if st is None or en is None or en <= st:
            continue
        name = str(ev.get("name") or "<unknown>").strip()
        is_comm = bool(ev.get("is_comm")) if "is_comm" in ev else _classify_nccl_kernel(name, nccl_kernel_re)
        rec = {
            "start_ns": st,
            "end_ns": en,
            "name": name,
            "device_id": _strict_int(ev.get("device_id")) or 0,
            "context_id": _strict_int(ev.get("context_id")) or 0,
            "stream_id": _strict_int(ev.get("stream_id")) or 0,
            "correlation_id": _strict_int(ev.get("correlation_id")),
            "payload_bytes": _extract_payload_bytes(ev, name),
            "launch_delay_us": _finite_float(ev.get("launch_delay_us", ev.get("host_wake_latency_us"))),
            "source": "nccl_kernel" if is_comm else "cuda_kernel",
        }
        (comm_events if is_comm else compute_events).append(rec)

    for ev in data.get("nvtx") or []:
        st = _strict_int(ev.get("start_ns"))
        en = _strict_int(ev.get("end_ns"))
        if st is None or en is None or en <= st:
            continue
        txt = str(ev.get("text") or ev.get("name") or "").strip()
        if not txt:
            continue
        ndev = _strict_int(ev.get("device_id"))
        nctx = _strict_int(ev.get("context_id"))
        if barrier_nvtx_re is not None and barrier_nvtx_re.search(txt):
            barrier_events.append({"start_ns": st, "end_ns": en, "name": txt, "device_id": ndev, "context_id": nctx})
        if comm_nvtx_re.search(txt):
            nvtx_comm_events.append({
                "start_ns": st,
                "end_ns": en,
                "name": txt,
                "device_id": ndev,
                "context_id": nctx,
                "stream_id": _strict_int(ev.get("stream_id")),
                "correlation_id": _strict_int(ev.get("correlation_id")),
                "payload_bytes": _extract_payload_bytes(ev, txt),
                "launch_delay_us": _finite_float(ev.get("launch_delay_us", ev.get("host_wake_latency_us"))),
                "source": "nvtx",
            })

    for ev in data.get("syncs") or []:
        st = _strict_int(ev.get("start_ns"))
        en = _strict_int(ev.get("end_ns"))
        if st is None or en is None or en <= st:
            continue
        sync_events.append({
            "start_ns": st,
            "end_ns": en,
            "name": str(ev.get("name") or "sync"),
            "context_id": _strict_int(ev.get("context_id")),
            "stream_id": _strict_int(ev.get("stream_id")),
            "correlation_id": _strict_int(ev.get("correlation_id")),
            "source": "sync",
        })

    uuids: list[str] = []
    if data.get("device_uuid"):
        nu = _norm_cuda_uuid(str(data["device_uuid"]))
        if nu:
            uuids.append(nu)
    for u in data.get("device_uuids") or []:
        nu = _norm_cuda_uuid(str(u))
        if nu and nu not in uuids:
            uuids.append(nu)

    aliases = [data[k] for k in ("host_id", "host", "hostname") if k in data]
    hosts = {h.strip().lower() for h in aliases if isinstance(h, str)}
    if aliases and (len(hosts) != 1 or "" in hosts or not all(isinstance(h, str) for h in aliases)):
        return {"ok": False, "error": f"Rank {rank_id}: invalid or contradictory host identity"}
    host_id = next(iter(hosts), None)

    return {
        "ok": True,
        "rank": rank_id,
        "source_kind": "dict",
        "source_path": None,
        "host_id": host_id,
        "capture_id": data.get("capture_id"),
        "clock_domain": data.get("clock_domain"),
        "head_padding_detected": bool(data.get("head_padding_detected", False)),
        "microbatches": _strict_int(data.get("microbatches")),
        "compute_events": compute_events,
        "comm_events": comm_events,
        "nvtx_comm_events": nvtx_comm_events,
        "barrier_events": barrier_events,
        "sync_events": sync_events,
        "launch_by_corr": launch_by_corr,
        "device_uuids": sorted(uuids),
        "unavailable_fields": [],
    }


def split_single_host_sqlite_trace(
    path: Path | str,
    *,
    comm_nvtx_regex: str = DEFAULT_COMM_NVTX_REGEX,
    barrier_nvtx: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Split a single-host multi-GPU ``nsys`` SQLite trace by CUDA ``deviceId`` into per-GPU rank traces."""
    p = Path(path)
    tr = extract_rank_trace(
        p,
        rank_id="host",
        comm_nvtx_regex=comm_nvtx_regex,
        barrier_nvtx=barrier_nvtx,
    )
    if tr.get("ok") and tr.get("source_kind") != "sqlite":
        return [], "Single-host split requires an SQLite capture."
    if not tr.get("ok"):
        return [], str(tr.get("error") or f"Failed to extract single-host SQLite trace {p}")

    dev_ids: set[int] = set(int(d) for d in (tr.get("observed_device_ids") or []))
    for ev in (tr.get("compute_events") or []) + (tr.get("comm_events") or []):
        if ev.get("device_id") is not None:
            dev_ids.add(int(ev["device_id"]))
    if not dev_ids:
        dev_ids.add(0)

    resolved_host = tr.get("host_id") or f"single_host_sqlite:{p.resolve()}"
    gpu_id_to_uuid = dict(tr.get("gpu_id_to_uuid") or {})
    out_traces: list[dict[str, Any]] = []
    for dev in sorted(dev_ids):
        rk = f"gpu{dev}"
        comp_d = [e for e in (tr.get("compute_events") or []) if int(e.get("device_id", 0)) == dev]
        comm_d = [e for e in (tr.get("comm_events") or []) if int(e.get("device_id", 0)) == dev]
        nvtx_d = [
            e for e in (tr.get("nvtx_comm_events") or [])
            if e.get("device_id") is None or int(e["device_id"]) == dev
        ]
        barr_d = [
            e for e in (tr.get("barrier_events") or [])
            if e.get("device_id") is None or int(e["device_id"]) == dev
        ]
        dev_ctxs = {int(e.get("context_id", 0)) for e in comp_d + comm_d}
        sync_d = [
            e for e in (tr.get("sync_events") or [])
            if e.get("context_id") is None or int(e["context_id"]) in dev_ctxs
        ]
        duuids = [gpu_id_to_uuid[dev]] if dev in gpu_id_to_uuid else []
        out_traces.append({
            "ok": True,
            "rank": rk,
            "source_kind": "sqlite",
            "source_path": str(p),
            "host_id": resolved_host,
            "same_single_host_sqlite": True,
            "compute_events": comp_d,
            "comm_events": comm_d,
            "nvtx_comm_events": nvtx_d,
            "barrier_events": barr_d,
            "sync_events": sync_d,
            "launch_by_corr": dict(tr.get("launch_by_corr") or {}),
            "device_uuids": duuids,
            "unavailable_fields": list(tr.get("unavailable_fields") or []),
        })
    return out_traces, None


def extract_rank_trace(
    source: Any,
    *,
    rank_id: str,
    comm_nvtx_regex: str = DEFAULT_COMM_NVTX_REGEX,
    barrier_nvtx: str | None = None,
) -> dict[str, Any]:
    """Extract per-rank comm, compute, NVTX, barrier, and sync intervals from SQLite (read-only), CSV, or dict."""
    try:
        comm_nvtx_re = re.compile(comm_nvtx_regex)
    except re.error as exc:
        return {
            "ok": False,
            "rank": rank_id,
            "source_kind": "unknown",
            "source_path": None,
            "error_code": "INVALID_REGEX",
            "error": f"Invalid comm_nvtx_regex {comm_nvtx_regex!r}: {exc}",
        }
    nccl_kernel_re = re.compile(DEFAULT_NCCL_KERNEL_REGEX)
    barrier_nvtx_re: re.Pattern[str] | None = None
    if barrier_nvtx:
        try:
            barrier_nvtx_re = re.compile(barrier_nvtx)
        except re.error as exc:
            return {
                "ok": False,
                "rank": rank_id,
                "source_kind": "unknown",
                "source_path": None,
                "error_code": "INVALID_REGEX",
                "error": f"Invalid barrier_nvtx regex {barrier_nvtx!r}: {exc}",
            }

    if isinstance(source, Mapping):
        return _extract_dict_trace(
            source,
            rank_id=rank_id,
            comm_nvtx_re=comm_nvtx_re,
            nccl_kernel_re=nccl_kernel_re,
            barrier_nvtx_re=barrier_nvtx_re,
        )

    p = Path(source)
    suf = p.suffix.lower()
    if suf in (".csv", ".gz", ".txt"):
        return _extract_csv_trace(p, rank_id=rank_id, nccl_kernel_re=nccl_kernel_re, comm_nvtx_re=comm_nvtx_re)
    return _extract_sqlite_trace(
        p,
        rank_id=rank_id,
        comm_nvtx_re=comm_nvtx_re,
        nccl_kernel_re=nccl_kernel_re,
        barrier_nvtx_re=barrier_nvtx_re,
    )


# --------------------------------------------------------------------------- Fail-Closed Cross-Rank Clock-Sync Gate

def _evaluate_rank_uncertainty_us(rank_id: str, entry: Mapping[str, Any]) -> tuple[float | None, float, str | None, str | None]:
    """Compute per-rank uncertainty half-width `ε_i` (in us) and midpoint offset (in us).

    Returns `(eps_us, offset_us, error_code, error_reason)`.
    Rejects backward clock steps, missing bracket/dispersion fields, inverted brackets, and invalid numbers.
    """
    if not isinstance(entry, Mapping):
        return None, 0.0, "CLOCK_SKEW_UNVERIFIED", f"Rank {rank_id}: clock sync entry must be an object."

    if entry.get("step_detected") is True or entry.get("backward_step") is True or entry.get("clock_step_detected") is True:
        return (
            None,
            0.0,
            "CLOCK_STEP_DETECTED",
            f"Rank {rank_id}: backward/discontinuous clock step detected during capture.",
        )

    if entry.get("bracket_verified") is False or entry.get("bracket_missing") is True:
        return (
            None,
            0.0,
            "CLOCK_SKEW_UNVERIFIED",
            f"Rank {rank_id}: clock-sync bracketing calibration missing or unverified.",
        )

    # Optional drift term: drift_ppm * elapsed_s has exact units of microseconds (1 ppm * 1 s = 1 us)
    drift_us = 0.0
    has_drift = entry.get("drift_ppm") is not None
    has_elapsed = entry.get("elapsed_s") is not None
    if has_drift or has_elapsed:
        if not (has_drift and has_elapsed):
            return (
                None,
                0.0,
                "CLOCK_SKEW_UNVERIFIED",
                f"Rank {rank_id}: both drift_ppm and elapsed_s are required when specifying drift expansion.",
            )
        drift_ppm = _finite_float(entry.get("drift_ppm"))
        elapsed_s = _finite_float(entry.get("elapsed_s"))
        if drift_ppm is None or elapsed_s is None or drift_ppm < 0.0 or elapsed_s < 0.0:
            return (
                None,
                0.0,
                "CLOCK_SKEW_UNVERIFIED",
                f"Rank {rank_id}: invalid drift_ppm={entry.get('drift_ppm')!r} or elapsed_s={entry.get('elapsed_s')!r}.",
            )
        drift_us = drift_ppm * elapsed_s

    mapping_us = 0.0
    if entry.get("mapping_uncertainty_us") is not None:
        m_val = _finite_float(entry.get("mapping_uncertainty_us"))
        if m_val is None or m_val < 0.0:
            return (
                None,
                0.0,
                "CLOCK_SKEW_UNVERIFIED",
                f"Rank {rank_id}: invalid mapping_uncertainty_us={entry.get('mapping_uncertainty_us')!r}.",
            )
        mapping_us = m_val

    # Representation 1: explicit bracket exchange list [pre, post] with (t1_us, t2_us, t3_us, t4_us)
    if "brackets" in entry and entry["brackets"] is not None:
        brackets = entry["brackets"]
        if not isinstance(brackets, list) or len(brackets) < 2:
            return (
                None,
                0.0,
                "CLOCK_SKEW_UNVERIFIED",
                f"Rank {rank_id}: bracketing calibration requires at least 2 brackets (pre and post).",
            )
        intervals_off: list[tuple[float, float]] = []
        for b_idx, br in enumerate(brackets):
            if not isinstance(br, Mapping):
                return None, 0.0, "CLOCK_SKEW_UNVERIFIED", f"Rank {rank_id}: malformed bracket[{b_idx}]."
            t1 = _finite_float(br.get("t1_us"))
            t2 = _finite_float(br.get("t2_us"))
            t3 = _finite_float(br.get("t3_us"))
            t4 = _finite_float(br.get("t4_us"))
            if None in (t1, t2, t3, t4):
                return None, 0.0, "CLOCK_SKEW_UNVERIFIED", f"Rank {rank_id}: bracket[{b_idx}] missing t1_us..t4_us."
            assert t1 is not None and t2 is not None and t3 is not None and t4 is not None
            if t4 < t1 or t3 < t2:
                return None, 0.0, "CLOCK_SKEW_UNVERIFIED", f"Rank {rank_id}: bracket[{b_idx}] has inverted timestamps."
            lo = t3 - t4
            hi = t2 - t1
            if lo > hi:
                return None, 0.0, "CLOCK_SKEW_UNVERIFIED", f"Rank {rank_id}: bracket[{b_idx}] offset interval is empty."
            intervals_off.append((lo - drift_us, hi + drift_us))
        inter_lo = max(lo for lo, _ in intervals_off)
        inter_hi = min(hi for _, hi in intervals_off)
        if inter_lo > inter_hi:
            return (
                None,
                0.0,
                "CLOCK_SKEW_UNVERIFIED",
                f"Rank {rank_id}: bracketing offset intervals have empty intersection (clock jump or excessive drift).",
            )
        mid = 0.5 * (inter_lo + inter_hi)
        hw = 0.5 * (inter_hi - inter_lo) + mapping_us
        return hw, mid, None, None

    # Representation 2: explicit half_width_us
    if entry.get("half_width_us") is not None:
        hw_val = _finite_float(entry.get("half_width_us"))
        if hw_val is None or hw_val < 0.0:
            return (
                None,
                0.0,
                "CLOCK_SKEW_UNVERIFIED",
                f"Rank {rank_id}: invalid half_width_us={entry.get('half_width_us')!r}.",
            )
        off_val = _finite_float(entry.get("offset_us")) if entry.get("offset_us") is not None else 0.0
        if off_val is None:
            return None, 0.0, "CLOCK_SKEW_UNVERIFIED", f"Rank {rank_id}: invalid offset_us={entry.get('offset_us')!r}."
        eps = hw_val + drift_us + mapping_us
        return eps, off_val, None, None

    # Representation 3: PTP / chrony offset_us + root_dispersion_us (BOTH required)
    off_raw = entry.get("offset_us")
    disp_raw = entry.get("root_dispersion_us")
    if off_raw is None or disp_raw is None:
        return (
            None,
            0.0,
            "CLOCK_SKEW_UNVERIFIED",
            f"Rank {rank_id}: missing required clock-sync dispersion/bracket fields "
            "(need offset_us + root_dispersion_us, half_width_us, or brackets).",
        )
    off_val = _finite_float(off_raw)
    disp_val = _finite_float(disp_raw)
    if off_val is None or disp_val is None or disp_val < 0.0:
        return (
            None,
            0.0,
            "CLOCK_SKEW_UNVERIFIED",
            f"Rank {rank_id}: invalid offset_us={off_raw!r} or root_dispersion_us={disp_raw!r}.",
        )
    eps = abs(off_val) + disp_val + drift_us + mapping_us
    return eps, off_val, None, None


def _verify_barrier_monotonicity(
    barrier_events_by_rank: Mapping[str, Sequence[Mapping[str, Any]]],
    rank_ids: Sequence[str],
    *,
    tolerance_us: float,
    per_rank_offset_us: Mapping[str, float] | None = None,
) -> tuple[bool, float | None, str | None, str]:
    """Verify matched collective/barrier NVTX intervals across ranks have no causal inversions.

    A causal inversion occurs when rank A finishes a blocking collective/barrier before rank B
    enters the same barrier by more than `tolerance_us` (`start_B - end_A > tolerance_us`).
    """
    counts = {r: len(barrier_events_by_rank.get(r) or ()) for r in rank_ids}
    if any(c == 0 for c in counts.values()):
        missing = [r for r, c in counts.items() if c == 0]
        return False, None, "CLOCK_SKEW_UNVERIFIED", f"Missing matched barrier NVTX markers on rank(s): {', '.join(missing)}."
    unique_counts = set(counts.values())
    if len(unique_counts) != 1:
        return False, None, "CLOCK_SKEW_UNVERIFIED", f"Mismatched barrier NVTX counts across ranks: {counts}."

    n_barriers = next(iter(unique_counts))
    tol_ns = int(round(tolerance_us * 1000.0))
    max_exit_spread_ns = 0
    max_inversion_ns = 0

    for idx in range(n_barriers):
        cal_starts: dict[str, int] = {}
        cal_ends: dict[str, int] = {}
        for r in rank_ids:
            ev = barrier_events_by_rank[r][idx]
            off_ns = int(round((per_rank_offset_us or {}).get(r, 0.0) * 1000.0))
            cal_starts[r] = int(ev["start_ns"]) - off_ns
            cal_ends[r] = int(ev["end_ns"]) - off_ns

        # Causal inversion: any rank B starts after any rank A finishes by > tol_ns
        min_end_r = min(cal_ends, key=lambda r: cal_ends[r])
        max_start_r = max(cal_starts, key=lambda r: cal_starts[r])
        inversion_ns = cal_starts[max_start_r] - cal_ends[min_end_r]
        if inversion_ns > max_inversion_ns:
            max_inversion_ns = inversion_ns
        if inversion_ns > tol_ns:
            return (
                False,
                round(inversion_ns / 1000.0, 4),
                "CAUSAL_INVERSION_DETECTED",
                (
                    f"Causal inversion at barrier[{idx}]: {min_end_r} finished {inversion_ns / 1000.0:.3f} us "
                    f"before {max_start_r} entered (exceeds tolerance {tolerance_us:.3f} us)."
                ),
            )
        exit_spread_ns = max(cal_ends.values()) - min(cal_ends.values())
        if exit_spread_ns > max_exit_spread_ns:
            max_exit_spread_ns = exit_spread_ns

    if max_exit_spread_ns > tol_ns:
        return (
            False,
            round(max_exit_spread_ns / 1000.0, 4),
            "CLOCK_SKEW_EXCEEDED",
            (
                f"Barrier exit spread {max_exit_spread_ns / 1000.0:.3f} us exceeds "
                f"tolerance {tolerance_us:.3f} us."
            ),
        )
    return (
        True,
        round(max_exit_spread_ns / 1000.0, 4),
        None,
        f"Verified {n_barriers} matched barrier(s) with max exit spread {max_exit_spread_ns / 1000.0:.3f} us <= {tolerance_us:.3f} us.",
    )


def verify_clock_sync(
    clock_sync_receipt: Mapping[str, Any] | Path | str | None,
    rank_ids: Sequence[str],
    *,
    max_skew_us: float = DEFAULT_MAX_SKEW_US,
    shortest_phase_us: float | None = None,
    strict_phase_bound: bool = True,
    allow_unverified_skew: bool = False,
    barrier_events_by_rank: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    barrier_nvtx: str | None = None,
    single_host: bool = False,
    rank_hosts: Mapping[str, str | None] | None = None,
    rank_captures: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Fail-closed cross-rank clock-sync gate enforcing pairwise uncertainty `ε_i + ε_j` and barrier monotonicity.

    The monotonic fast path requires a shared capture, clock domain and host.
    The single_host flag alone is never evidence of synchronization.

    When `shortest_phase_us` is supplied (and `strict_phase_bound=True`), the effective tolerance is
    `min(max_skew_us, 0.05 * shortest_phase_us)`.
    """
    ranks = [str(r) for r in rank_ids]
    max_skew_f = _finite_float(max_skew_us)
    if max_skew_f is None or max_skew_f <= 0.0:
        return {
            "verified": False,
            "method": "none",
            "clock_sync_mode": "unverified",
            "max_skew_us": None,
            "pairwise_bound_us": None,
            "tolerance_us": DEFAULT_MAX_SKEW_US,
            "reason": f"Invalid max_skew_us={max_skew_us!r}; must be positive finite number.",
            "code": "CLOCK_SKEW_UNVERIFIED",
            "per_rank_uncertainty_us": {},
            "per_rank_offset_us": {},
            "allow_unverified_skew": bool(allow_unverified_skew),
            "exit_code": 0 if allow_unverified_skew else 2,
            "authorized_for_dossier": False,
        }

    effective_tol_us = max_skew_f
    if shortest_phase_us is not None and strict_phase_bound:
        sp_f = _finite_float(shortest_phase_us)
        if sp_f is None or sp_f <= 0.0:
            return {
                "verified": False,
                "method": "none",
                "clock_sync_mode": "unverified",
                "max_skew_us": None,
                "pairwise_bound_us": None,
                "tolerance_us": max_skew_f,
                "reason": f"Invalid shortest_phase_us={shortest_phase_us!r}; must be strictly positive.",
                "code": "CLOCK_SKEW_UNVERIFIED",
                "per_rank_uncertainty_us": {},
                "per_rank_offset_us": {},
                "allow_unverified_skew": bool(allow_unverified_skew),
                "exit_code": 0 if allow_unverified_skew else 2,
                "authorized_for_dossier": False,
            }
        effective_tol_us = min(max_skew_f, 0.05 * sp_f)

    if len(ranks) <= 1:
        return {
            "verified": True,
            "method": "single_rank",
            "clock_sync_mode": "single_rank",
            "max_skew_us": 0.0,
            "pairwise_bound_us": 0.0,
            "tolerance_us": round(effective_tol_us, 6),
            "reason": "Single-rank trace requires no cross-rank clock synchronization.",
            "code": None,
            "per_rank_uncertainty_us": {r: 0.0 for r in ranks},
            "per_rank_offset_us": {r: 0.0 for r in ranks},
            "allow_unverified_skew": bool(allow_unverified_skew),
            "exit_code": 0,
            "authorized_for_dossier": True,
        }

    def _fail(code: str, reason: str, *, method: str = "none", max_skew: float | None = None,
              pairwise: float | None = None, per_eps: dict[str, float] | None = None,
              per_off: dict[str, float] | None = None) -> dict[str, Any]:
        return {
            "verified": False,
            "method": method,
            "clock_sync_mode": "unverified",
            "max_skew_us": round(max_skew, 6) if max_skew is not None else None,
            "pairwise_bound_us": round(pairwise, 6) if pairwise is not None else None,
            "tolerance_us": round(effective_tol_us, 6),
            "reason": reason,
            "code": code,
            "per_rank_uncertainty_us": per_eps or {},
            "per_rank_offset_us": per_off or {},
            "allow_unverified_skew": bool(allow_unverified_skew),
            "exit_code": 0 if allow_unverified_skew else 2,
            "authorized_for_dossier": False,
        }

    # Path A: clock_sync_receipt provided
    if clock_sync_receipt is not None:
        rec_obj, load_err = _load_json_or_dict(clock_sync_receipt, "clock_sync_receipt")
        if load_err or rec_obj is None:
            return _fail("CLOCK_SKEW_UNVERIFIED", load_err or "Malformed clock_sync_receipt.")
        if rec_obj.get("schema") != CLOCK_SYNC_SCHEMA:
            return _fail(
                "CLOCK_SKEW_UNVERIFIED",
                f"Invalid clock_sync_receipt schema: expected {CLOCK_SYNC_SCHEMA!r}, got {rec_obj.get('schema')!r}.",
            )
        method = str(rec_obj.get("method") or "ptp_chrony_receipt").strip() or "ptp_chrony_receipt"
        if rec_obj.get("step_detected") is True or rec_obj.get("backward_step") is True:
            return _fail(
                "CLOCK_STEP_DETECTED",
                "Global backward/discontinuous clock step detected in clock_sync_receipt.",
                method=method,
            )

        raw_ranks = rec_obj.get("ranks")
        rank_map: dict[str, Mapping[str, Any]] = {}
        if isinstance(raw_ranks, Mapping):
            for k, v in raw_ranks.items():
                if isinstance(v, Mapping):
                    rank_map[str(k)] = v
        elif isinstance(raw_ranks, list):
            for item in raw_ranks:
                if isinstance(item, Mapping) and item.get("rank") is not None:
                    rank_map[str(item["rank"])] = item
        else:
            return _fail("CLOCK_SKEW_UNVERIFIED", "clock_sync_receipt missing 'ranks' map.", method=method)

        missing_ranks = [r for r in ranks if r not in rank_map]
        if missing_ranks:
            return _fail(
                "CLOCK_SKEW_UNVERIFIED",
                f"clock_sync_receipt missing rank(s): {', '.join(missing_ranks)}.",
                method=method,
            )

        per_eps: dict[str, float] = {}
        per_off: dict[str, float] = {}
        for r in ranks:
            eps_i, off_i, err_code, err_msg = _evaluate_rank_uncertainty_us(r, rank_map[r])
            if err_code is not None or eps_i is None:
                return _fail(
                    err_code or "CLOCK_SKEW_UNVERIFIED",
                    err_msg or f"Rank {r}: clock-sync verification failed.",
                    method=method,
                )
            per_eps[r] = eps_i
            per_off[r] = off_i

        # Worst-case pairwise uncertainty ε_i + ε_j across all distinct rank pairs (i, j)
        pairwise_bound = 0.0
        for i in range(len(ranks)):
            for j in range(i + 1, len(ranks)):
                cand = per_eps[ranks[i]] + per_eps[ranks[j]]
                if cand > pairwise_bound:
                    pairwise_bound = cand

        # Small floating-point epsilon (1e-12) avoids rejecting exact decimal equality like 0.3 + 0.7 <= 1.0
        if pairwise_bound > effective_tol_us + 1e-12:
            return _fail(
                "CLOCK_SKEW_EXCEEDED",
                (
                    f"Worst-case pairwise clock uncertainty {pairwise_bound:.4f} us exceeds "
                    f"effective tolerance {effective_tol_us:.4f} us."
                ),
                method=method,
                max_skew=pairwise_bound,
                pairwise=pairwise_bound,
                per_eps=per_eps,
                per_off=per_off,
            )

        # If barrier NVTX events are also provided, verify no causal inversion contradicts the receipt
        if barrier_events_by_rank is not None and barrier_nvtx:
            b_ok, b_skew, b_code, b_reason = _verify_barrier_monotonicity(
                barrier_events_by_rank,
                ranks,
                tolerance_us=effective_tol_us + pairwise_bound,
                per_rank_offset_us=per_off,
            )
            if not b_ok:
                return _fail(
                    b_code or "CAUSAL_INVERSION_DETECTED",
                    b_reason,
                    method=f"{method}+barrier_nvtx",
                    max_skew=b_skew if b_skew is not None else pairwise_bound,
                    pairwise=pairwise_bound,
                    per_eps=per_eps,
                    per_off=per_off,
                )

        return {
            "verified": True,
            "method": method,
            "clock_sync_mode": method,
            "max_skew_us": round(pairwise_bound, 6),
            "pairwise_bound_us": round(pairwise_bound, 6),
            "tolerance_us": round(effective_tol_us, 6),
            "reason": (
                f"Clock sync verified via {method}: worst-case pairwise uncertainty "
                f"{pairwise_bound:.4f} us <= {effective_tol_us:.4f} us."
            ),
            "code": None,
            "per_rank_uncertainty_us": {r: round(v, 6) for r, v in per_eps.items()},
            "per_rank_offset_us": {r: round(v, 6) for r, v in per_off.items()},
            "allow_unverified_skew": bool(allow_unverified_skew),
            "exit_code": 0,
            "authorized_for_dossier": True,
        }

    # Path B: Matched collective barrier NVTX monotonicity verification (when no receipt provided)
    if barrier_events_by_rank is not None and barrier_nvtx:
        b_ok, b_skew, b_code, b_reason = _verify_barrier_monotonicity(
            barrier_events_by_rank,
            ranks,
            tolerance_us=effective_tol_us,
        )
        if not b_ok:
            return _fail(
                b_code or "CLOCK_SKEW_EXCEEDED",
                b_reason,
                method="barrier_nvtx",
                max_skew=b_skew,
                pairwise=b_skew,
            )
        return {
            "verified": True,
            "method": "barrier_nvtx",
            "clock_sync_mode": "barrier_nvtx",
            "max_skew_us": b_skew,
            "pairwise_bound_us": b_skew,
            "tolerance_us": round(effective_tol_us, 6),
            "reason": b_reason,
            "code": None,
            "per_rank_uncertainty_us": {r: round((b_skew or 0.0) * 0.5, 6) for r in ranks},
            "per_rank_offset_us": {r: 0.0 for r in ranks},
            "allow_unverified_skew": bool(allow_unverified_skew),
            "exit_code": 0,
            "authorized_for_dossier": True,
        }

    # Path B2: Single-host monotonic clock-sync fast path (strictly gated against multi-host spans!)
    norm_hosts: dict[str, str | None] = {}
    if rank_hosts is not None:
        for r in ranks:
            raw_h = rank_hosts.get(r)
            hs = (raw_h.strip().lower() or None) if isinstance(raw_h, str) else None
            norm_hosts[r] = hs
    distinct_hosts = {h for h in norm_hosts.values() if h is not None}
    if len(distinct_hosts) > 1:
        return _fail(
            "CLOCK_SKEW_UNVERIFIED",
            (
                f"Ranks span multiple hosts ({', '.join(sorted(distinct_hosts))}): "
                "single-host monotonic fast path is prohibited; supply clock_sync_receipt or barrier_nvtx."
            ),
            method="none",
        )
    all_ranks_same_host = bool(ranks) and len(distinct_hosts) == 1 and all(norm_hosts.get(r) is not None for r in ranks)
    captures = [(rank_captures or {}).get(r) for r in ranks]
    common_capture = all(
        isinstance(c, tuple) and len(c) == 2 and all(isinstance(v, str) and v.strip() for v in c)
        and c == captures[0] for c in captures
    )
    if all_ranks_same_host and common_capture:
        host_desc = next(iter(distinct_hosts)) if distinct_hosts else "single_host"
        return {
            "verified": True,
            "method": "single_host_monotonic",
            "clock_sync_mode": "single_host_monotonic",
            "max_skew_us": 0.0,
            "pairwise_bound_us": 0.0,
            "tolerance_us": round(effective_tol_us, 6),
            "reason": (
                f"Single-host multi-GPU monotonic clock domain verified ({host_desc}; "
                f"{len(ranks)} local GPUs, zero cross-host ranks)."
            ),
            "code": None,
            "per_rank_uncertainty_us": {r: 0.0 for r in ranks},
            "per_rank_offset_us": {r: 0.0 for r in ranks},
            "allow_unverified_skew": bool(allow_unverified_skew),
            "exit_code": 0,
            "authorized_for_dossier": True,
        }

    # Path C: Neither clock_sync_receipt nor barrier_nvtx nor single-host proof -> fail closed
    return _fail(
        "CLOCK_SKEW_UNVERIFIED",
        "Multi-rank cross-host clock sync unverified: supply clock_sync_receipt (cuda-xray-clock-sync/1) or matched barrier_nvtx.",
        method="none",
    )


# --------------------------------------------------------------------------- NIC Counters, Fabric & Comm-Bench Checks

def _parse_nic_counter_source(rank_id: str, src: Any) -> tuple[dict[str, int], list[str], list[str]]:
    """Parse per-rank NIC counter deltas (dict or CSV path).

    Returns `(deltas_by_counter, degraded_reasons, unavailable_fields)`.
    Detects counter resets / boot changes without fabricating rates.
    """
    deltas: dict[str, int] = {}
    degraded: list[str] = []
    unavailable: list[str] = []

    if isinstance(src, Mapping):
        if src.get("boot_changed") is True or (
            src.get("start_boot_id") is not None
            and src.get("end_boot_id") is not None
            and str(src.get("start_boot_id")) != str(src.get("end_boot_id"))
        ):
            unavailable.append(f"{rank_id}.nic_counters_boot_changed")
            return {}, degraded, unavailable
        if src.get("counter_reset") is True:
            unavailable.append(f"{rank_id}.nic_counters_reset")
            return {}, degraded, unavailable

        raw_deltas = src.get("deltas") if isinstance(src.get("deltas"), Mapping) else src
        for k, v in raw_deltas.items():
            kl = str(k).strip().lower()
            if kl in ("boot_changed", "start_boot_id", "end_boot_id", "counter_reset", "rank", "hca", "port"):
                continue
            iv = _strict_int(v)
            if iv is None:
                continue
            if iv < 0:
                unavailable.append(f"{rank_id}.nic_counter_reset.{kl}")
                continue
            deltas[kl] = iv
            if kl in _NIC_ERROR_COUNTER_KEYS and iv > 0:
                degraded.append(f"NIC error counter delta on {rank_id}: {kl}=+{iv}")
        return deltas, degraded, unavailable

    if isinstance(src, (str, Path)):
        p = Path(src)
        if not p.is_file():
            unavailable.append(f"{rank_id}.nic_counters_missing")
            return {}, degraded, unavailable
        try:
            text = _read_text_maybe_gz(p)
        except OSError:
            unavailable.append(f"{rank_id}.nic_counters_unreadable")
            return {}, degraded, unavailable
        reader = csv.DictReader(io.StringIO(text))
        low_cols = {c.strip().lower(): c for c in (reader.fieldnames or []) if c}
        c_col = low_cols.get("counter") or low_cols.get("name")
        d_col = low_cols.get("delta")
        s_col = low_cols.get("start") or low_cols.get("before")
        e_col = low_cols.get("end") or low_cols.get("after")
        if not c_col:
            unavailable.append(f"{rank_id}.nic_counters_invalid_csv")
            return {}, degraded, unavailable
        for row in reader:
            cname = str(row.get(c_col) or "").strip().lower()
            if not cname:
                continue
            delta_v: int | None = None
            if d_col and row.get(d_col) not in (None, ""):
                delta_v = _strict_int(row.get(d_col))
            elif s_col and e_col:
                sv = _strict_int(row.get(s_col))
                ev = _strict_int(row.get(e_col))
                if sv is not None and ev is not None:
                    delta_v = ev - sv
            if delta_v is None:
                continue
            if delta_v < 0:
                unavailable.append(f"{rank_id}.nic_counter_reset.{cname}")
                continue
            deltas[cname] = delta_v
            if cname in _NIC_ERROR_COUNTER_KEYS and delta_v > 0:
                degraded.append(f"NIC error counter delta on {rank_id}: {cname}=+{delta_v}")
        return deltas, degraded, unavailable

    unavailable.append(f"{rank_id}.nic_counters_invalid")
    return {}, degraded, unavailable


def _check_fabric_degradation(
    *,
    fabric_info: Mapping[str, Any] | Path | str | None,
    comm_bench: Mapping[str, Any] | Path | str | None,
    nic_counters: Mapping[str | int, Any] | None,
) -> tuple[list[str], list[str], list[str]]:
    """Inspect `fabric_info`, `comm_bench`, and `nic_counters` for any fabric/transport degradation.

    Returns `(degraded_reasons, unavailable_fields, errors)`.
    """
    reasons: list[str] = []
    unavailable: list[str] = []
    errors: list[str] = []

    fab_obj, fab_err = _load_json_or_dict(fabric_info, "fabric_info")
    if fab_err:
        errors.append(fab_err)
    elif fab_obj is not None:
        health = str(fab_obj.get("fabric_health") or "").strip().upper()
        if health and health != "HEALTHY":
            reasons.append(f"fabric_info.fabric_health={health}")
        elif fab_obj.get("ok") is False:
            reasons.append("fabric_info.ok=False")
        nccl = fab_obj.get("nccl")
        if isinstance(nccl, Mapping) and nccl.get("tcp_fallback_risk") is True:
            reasons.append("fabric_info.nccl.tcp_fallback_risk=True")
        for hca in fab_obj.get("hcas") or []:
            if isinstance(hca, Mapping):
                h_state = str(hca.get("state") or "").strip().upper()
                if h_state and h_state != "ACTIVE":
                    reasons.append(f"HCA {hca.get('name') or 'unknown'} state={h_state}")
                for dr in hca.get("degraded_reasons") or []:
                    reasons.append(f"HCA {hca.get('name') or 'unknown'}: {dr}")

    cb_obj, cb_err = _load_json_or_dict(comm_bench, "comm_bench")
    if cb_err:
        errors.append(cb_err)
    elif cb_obj is not None:
        t_status = str(cb_obj.get("transport_status") or "").strip().lower()
        if t_status in ("socket", "mixed"):
            reasons.append(f"comm_bench.transport_status={t_status}")
        diag = cb_obj.get("diagnostics")
        if isinstance(diag, Mapping):
            if diag.get("tcp_fallback_detected") is True:
                reasons.append("comm_bench.diagnostics.tcp_fallback_detected=True")
            if diag.get("degraded_link_detected") is True:
                reasons.append("comm_bench.diagnostics.degraded_link_detected=True")
            if diag.get("impossible_rate_detected") is True:
                reasons.append("comm_bench.diagnostics.impossible_rate_detected=True")
            c_deltas = diag.get("counter_deltas")
            if isinstance(c_deltas, Mapping):
                for ck, cv in c_deltas.items():
                    ckl = str(ck).strip().lower()
                    iv = _strict_int(cv)
                    if ckl in _NIC_ERROR_COUNTER_KEYS and iv is not None and iv > 0:
                        reasons.append(f"comm_bench.counter_deltas.{ckl}=+{iv}")
        roof = cb_obj.get("roofline")
        if isinstance(roof, Mapping):
            eff_pct = _finite_float(roof.get("line_rate_efficiency_pct"))
            if eff_pct is not None and eff_pct > 100.0 + 1e-6:
                reasons.append(f"comm_bench.roofline.line_rate_efficiency_pct={eff_pct:.2f}% (>100% impossible directional rate)")
        if cb_obj.get("ok") is False and not reasons:
            reasons.append("comm_bench.ok=False")

    if nic_counters:
        for rk, rsrc in nic_counters.items():
            _, r_deg, r_unavail = _parse_nic_counter_source(str(rk), rsrc)
            reasons.extend(r_deg)
            unavailable.extend(r_unavail)

    return reasons, unavailable, errors


# --------------------------------------------------------------------------- Per-Rank Local Metrics & Straggler Attribution

def _compute_rank_local_metrics(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Compute exact integer-ns rank-local comm/compute overlap and host-sync metrics with context isolation."""
    rank_id = str(trace["rank"])
    compute_events: list[dict[str, Any]] = list(trace.get("compute_events") or [])
    comm_events: list[dict[str, Any]] = list(trace.get("comm_events") or [])
    nvtx_comm_events: list[dict[str, Any]] = list(trace.get("nvtx_comm_events") or [])
    sync_events: list[dict[str, Any]] = list(trace.get("sync_events") or [])
    launch_by_corr: dict[int, tuple[int, int]] = dict(trace.get("launch_by_corr") or {})

    # Partition GPU kernel events strictly by (device_id, context_id) so distinct contexts NEVER merge!
    ctx_compute: dict[tuple[int, int], list[tuple[int, int]]] = {}
    ctx_comm: dict[tuple[int, int], list[tuple[int, int]]] = {}

    for ev in compute_events:
        key = (int(ev["device_id"]), int(ev["context_id"]))
        ctx_compute.setdefault(key, []).append((int(ev["start_ns"]), int(ev["end_ns"])))
    for ev in comm_events:
        key = (int(ev["device_id"]), int(ev["context_id"]))
        ctx_comm.setdefault(key, []).append((int(ev["start_ns"]), int(ev["end_ns"])))

    all_ctx_keys = sorted(set(ctx_compute.keys()) | set(ctx_comm.keys()))
    unscoped_nvtx_comm: list[tuple[int, int]] = []
    unavailable_local: list[str] = list(trace.get("unavailable_fields") or [])

    for ev in nvtx_comm_events:
        ndev = ev.get("device_id")
        nctx = ev.get("context_id")
        iv = (int(ev["start_ns"]), int(ev["end_ns"]))
        if ndev is not None and nctx is not None:
            key = (int(ndev), int(nctx))
            ctx_comm.setdefault(key, []).append(iv)
            if key not in all_ctx_keys:
                all_ctx_keys.append(key)
        elif len(all_ctx_keys) == 1:
            # Sole CUDA context on this rank: bind NVTX comm range to it (e.g. custom ibverbs/DOCA ring)
            ctx_comm.setdefault(all_ctx_keys[0], []).append(iv)
        elif len(all_ctx_keys) == 0:
            key = (0, 0)
            ctx_comm.setdefault(key, []).append(iv)
            all_ctx_keys.append(key)
        else:
            # Multiple distinct CUDA contexts and NVTX lacks contextId: do NOT fabricate cross-context overlap!
            unscoped_nvtx_comm.append(iv)
            if f"{rank_id}.nvtx_context_unscoped" not in unavailable_local:
                unavailable_local.append(f"{rank_id}.nvtx_context_unscoped")

    all_ctx_keys = sorted(set(all_ctx_keys))
    per_context_stats: list[dict[str, Any]] = []
    comm_union_ns = 0
    compute_union_ns = 0
    overlap_ns = 0
    exposed_comm_ns = 0
    all_gpu_intervals: list[tuple[int, int]] = []

    for ckey in all_ctx_keys:
        c_ivs = ctx_comm.get(ckey, [])
        k_ivs = ctx_compute.get(ckey, [])
        c_u = interval_union_ns(c_ivs)
        k_u = interval_union_ns(k_ivs)
        ov = interval_intersection_ns(c_ivs, k_ivs)
        exp_c = c_u - ov
        comm_union_ns += c_u
        compute_union_ns += k_u
        overlap_ns += ov
        exposed_comm_ns += exp_c
        all_gpu_intervals.extend(c_ivs)
        all_gpu_intervals.extend(k_ivs)
        per_context_stats.append({
            "device_id": ckey[0],
            "context_id": ckey[1],
            "comm_union_ns": c_u,
            "compute_union_ns": k_u,
            "overlap_ns": ov,
            "exposed_comm_ns": exp_c,
        })

    if unscoped_nvtx_comm:
        u_c = interval_union_ns(unscoped_nvtx_comm)
        comm_union_ns += u_c
        exposed_comm_ns += u_c
        all_gpu_intervals.extend(unscoped_nvtx_comm)

    sync_intervals = [(int(ev["start_ns"]), int(ev["end_ns"])) for ev in sync_events]
    all_step_intervals = all_gpu_intervals + sync_intervals
    if all_step_intervals:
        step_start_ns = min(s for s, _ in all_step_intervals)
        step_end_ns = max(e for _, e in all_step_intervals)
        step_wall_ns = max(0, step_end_ns - step_start_ns)
    else:
        step_start_ns = None
        step_end_ns = None
        step_wall_ns = 0

    # Exposed host-sync time: explicit sync calls outside GPU activity + large unlabeled host-enqueue GPU idle gaps
    explicit_sync_exposed_ns = interval_difference_ns(sync_intervals, all_gpu_intervals) if sync_intervals else 0
    merged_gpu = merge_intervals(all_gpu_intervals)
    unlabeled_gap_intervals: list[tuple[int, int]] = []
    for idx in range(1, len(merged_gpu)):
        g_start = merged_gpu[idx - 1][1]
        g_end = merged_gpu[idx][0]
        if g_end - g_start >= DEFAULT_HOST_GAP_THRESHOLD_NS:
            unlabeled_gap_intervals.append((g_start, g_end))
    # Union explicit sync exposed intervals with large GPU idle gaps (no double-counting!)
    host_sync_union_ivs = list(sync_intervals) + unlabeled_gap_intervals
    host_sync_exposed_ns = interval_difference_ns(host_sync_union_ivs, all_gpu_intervals) if host_sync_union_ivs else 0

    # Compute launch enqueue latency stats if runtime correlation IDs or direct launch_delay_us are available
    launch_delays_ns: list[int] = []
    for ev in compute_events + comm_events + nvtx_comm_events:
        cid = ev.get("correlation_id")
        if cid is not None and cid in launch_by_corr:
            rt_s, _ = launch_by_corr[cid]
            if ev["start_ns"] >= rt_s:
                launch_delays_ns.append(int(ev["start_ns"]) - int(rt_s))
        elif ev.get("launch_delay_us") is not None and float(ev["launch_delay_us"]) >= 0.0:
            launch_delays_ns.append(int(round(float(ev["launch_delay_us"]) * 1000.0)))

    overlap_ratio = (overlap_ns / comm_union_ns) if comm_union_ns > 0 else None
    overlap_pct = round(100.0 * overlap_ns / comm_union_ns, 4) if comm_union_ns > 0 else None
    exposed_comm_pct = round(100.0 * exposed_comm_ns / step_wall_ns, 4) if step_wall_ns > 0 else None
    host_sync_exposed_pct = round(100.0 * host_sync_exposed_ns / step_wall_ns, 4) if step_wall_ns > 0 else None

    # Build ordered list of collective spans (prefer NCCL kernels; fall back to NVTX comm ranges for verbs/DOCA rings)
    raw_collectives = comm_events if comm_events else nvtx_comm_events
    tiny_collective_count = 0
    tiny_collective_bytes_known_count = 0
    allreduce_count = 0
    small_allreduce_count = 0
    small_allreduce_bytes_known_count = 0
    small_allreduce_bytes_list: list[int] = []
    p2p_handoff_events: list[dict[str, Any]] = []
    alltoall_ep_events: list[dict[str, Any]] = []
    head_padding_detected = bool(trace.get("head_padding_detected", False))

    for ev in compute_events + comm_events + nvtx_comm_events:
        if _HEAD_PAD_RE.search(str(ev.get("name") or "")):
            head_padding_detected = True

    for ev in raw_collectives:
        ev_name = str(ev.get("name") or "")
        ckind = _classify_comm_kind(ev_name)
        pb = ev.get("payload_bytes")
        if pb is None:
            pb = _extract_payload_bytes(ev, ev_name)
        dur_ns = max(0, int(ev["end_ns"]) - int(ev["start_ns"]))
        if pb is not None:
            if pb <= TINY_COLLECTIVE_MAX_BYTES:
                tiny_collective_count += 1
                tiny_collective_bytes_known_count += 1
        elif dur_ns <= TINY_COLLECTIVE_MAX_DURATION_NS:
            tiny_collective_count += 1

        if ckind == "allreduce":
            allreduce_count += 1
            if pb is not None and pb <= SMALL_ALLREDUCE_MAX_BYTES:
                small_allreduce_count += 1
                small_allreduce_bytes_known_count += 1
                small_allreduce_bytes_list.append(int(pb))
            elif pb is None and dur_ns <= TINY_COLLECTIVE_MAX_DURATION_NS:
                small_allreduce_count += 1
        elif ckind == "sendrecv_p2p":
            p2p_handoff_events.append({
                "start_ns": int(ev["start_ns"]),
                "end_ns": int(ev["end_ns"]),
                "name": ev_name,
                "payload_bytes": pb,
            })
        elif ckind == "alltoall_ep":
            alltoall_ep_events.append({
                "start_ns": int(ev["start_ns"]),
                "end_ns": int(ev["end_ns"]),
                "name": ev_name,
                "payload_bytes": pb,
            })

    compute_intervals_all = [(int(e["start_ns"]), int(e["end_ns"])) for e in compute_events]
    p2p_intervals = [(int(e["start_ns"]), int(e["end_ns"])) for e in p2p_handoff_events]
    p2p_union_ns = interval_union_ns(p2p_intervals) if p2p_intervals else 0
    p2p_overlap_ns = interval_intersection_ns(p2p_intervals, compute_intervals_all) if p2p_intervals else 0
    p2p_exposed_ns = max(0, p2p_union_ns - p2p_overlap_ns)

    ep_intervals = [(int(e["start_ns"]), int(e["end_ns"])) for e in alltoall_ep_events]
    ep_union_ns = interval_union_ns(ep_intervals) if ep_intervals else 0
    ep_bytes_vals = [int(e["payload_bytes"]) for e in alltoall_ep_events if e.get("payload_bytes") is not None]
    ep_total_bytes = sum(ep_bytes_vals) if ep_bytes_vals and len(ep_bytes_vals) == len(alltoall_ep_events) else None

    def _event_launch_delay_us(ev: Mapping[str, Any]) -> float | None:
        cid = ev.get("correlation_id")
        if cid is not None and cid in launch_by_corr:
            rt_s, _ = launch_by_corr[cid]
            if int(ev["start_ns"]) >= rt_s:
                return (int(ev["start_ns"]) - int(rt_s)) / 1000.0
        dl = ev.get("launch_delay_us")
        if dl is not None and float(dl) >= 0.0:
            return float(dl)
        return None

    merged_collectives: list[dict[str, Any]] = []
    if raw_collectives:
        # Merge overlapping comm spans into logical collective phases on this rank
        ordered_c = sorted(raw_collectives, key=lambda e: (int(e["start_ns"]), int(e["end_ns"])))
        cur = {
            "start_ns": int(ordered_c[0]["start_ns"]),
            "end_ns": int(ordered_c[0]["end_ns"]),
            "name": str(ordered_c[0]["name"]),
            "source": str(ordered_c[0]["source"]),
            "launch_delay_us": _event_launch_delay_us(ordered_c[0]),
        }
        for ev in ordered_c[1:]:
            s, e = int(ev["start_ns"]), int(ev["end_ns"])
            ev_ld = _event_launch_delay_us(ev)
            if s <= cur["end_ns"]:
                if e > cur["end_ns"]:
                    cur["end_ns"] = e
                if ev_ld is not None and (cur["launch_delay_us"] is None or ev_ld > cur["launch_delay_us"]):
                    cur["launch_delay_us"] = ev_ld
            else:
                merged_collectives.append(cur)
                cur = {
                    "start_ns": s,
                    "end_ns": e,
                    "name": str(ev["name"]),
                    "source": str(ev["source"]),
                    "launch_delay_us": ev_ld,
                }
        merged_collectives.append(cur)

    # Inter-collective idle gap & post-gap wakeup tail metrics
    inter_coll_gaps_ns: list[int] = []
    post_gap_launch_delays_us: list[float] = []
    post_gap_durs_us: list[float] = []
    all_coll_durs_us = [(int(c["end_ns"]) - int(c["start_ns"])) / 1000.0 for c in merged_collectives]
    for idx in range(1, len(merged_collectives)):
        gap_ns = int(merged_collectives[idx]["start_ns"]) - int(merged_collectives[idx - 1]["end_ns"])
        if gap_ns > 0:
            inter_coll_gaps_ns.append(gap_ns)
        if gap_ns > PROXY_WAKEUP_GAP_THRESHOLD_NS:
            post_ld = merged_collectives[idx].get("launch_delay_us")
            if post_ld is not None:
                post_gap_launch_delays_us.append(float(post_ld))
            post_gap_durs_us.append((int(merged_collectives[idx]["end_ns"]) - int(merged_collectives[idx]["start_ns"])) / 1000.0)
    gaps_over_20ms_count = sum(1 for g in inter_coll_gaps_ns if g > PROXY_WAKEUP_GAP_THRESHOLD_NS)
    max_inter_coll_gap_ms = round(max(inter_coll_gaps_ns) / 1e6, 3) if inter_coll_gaps_ns else None
    median_coll_dur_us = float(statistics.median(all_coll_durs_us)) if all_coll_durs_us else None
    max_post_gap_dur_us = round(max(post_gap_durs_us), 3) if post_gap_durs_us else None
    max_post_gap_launch_delay_us = round(max(post_gap_launch_delays_us), 3) if post_gap_launch_delays_us else None

    return {
        "rank": rank_id,
        "source_kind": trace.get("source_kind"),
        "device_uuids": list(trace.get("device_uuids") or []),
        "contexts_observed": [[d, c] for d, c in all_ctx_keys],
        "context_isolation_enforced": True,
        "multi_context_isolated": len(all_ctx_keys) > 1,
        "step_start_ns": step_start_ns,
        "step_end_ns": step_end_ns,
        "step_wall_ns": step_wall_ns,
        "step_wall_ms": round(step_wall_ns / 1e6, 4) if step_wall_ns > 0 else None,
        "comm_union_ns": comm_union_ns,
        "comm_union_ms": round(comm_union_ns / 1e6, 4),
        "compute_union_ns": compute_union_ns,
        "compute_union_ms": round(compute_union_ns / 1e6, 4),
        "overlap_ns": overlap_ns,
        "overlap_ms": round(overlap_ns / 1e6, 4),
        "comm_compute_overlap_ratio": overlap_ratio,
        "comm_compute_overlap_pct": overlap_pct,
        "exposed_comm_ns": exposed_comm_ns,
        "exposed_comm_ms": round(exposed_comm_ns / 1e6, 4),
        "exposed_comm_pct": exposed_comm_pct,
        "explicit_sync_exposed_ns": explicit_sync_exposed_ns,
        "host_sync_exposed_ns": host_sync_exposed_ns,
        "host_sync_exposed_pct": host_sync_exposed_pct,
        "max_launch_delay_us": round(max(launch_delays_ns) / 1000.0, 3) if launch_delays_ns else None,
        "collective_count": len(merged_collectives),
        "allreduce_count": allreduce_count,
        "small_allreduce_count": small_allreduce_count,
        "small_allreduce_bytes_known_count": small_allreduce_bytes_known_count,
        "p2p_handoff_count": len(p2p_handoff_events),
        "p2p_handoff_ms": round(p2p_union_ns / 1e6, 4),
        "p2p_overlap_ms": round(p2p_overlap_ns / 1e6, 4),
        "p2p_exposed_ms": round(p2p_exposed_ns / 1e6, 4),
        "alltoall_ep_count": len(alltoall_ep_events),
        "alltoall_ep_ms": round(ep_union_ns / 1e6, 4),
        "alltoall_ep_bytes": ep_total_bytes,
        "tiny_collective_count": tiny_collective_count,
        "tiny_collective_bytes_known_count": tiny_collective_bytes_known_count,
        "max_inter_collective_gap_ms": max_inter_coll_gap_ms,
        "gaps_over_20ms_count": gaps_over_20ms_count,
        "max_post_gap_launch_delay_us": max_post_gap_launch_delay_us,
        "per_context": per_context_stats,
        "_collectives": merged_collectives,
        "_sync_collectives": [c for c in merged_collectives if _classify_comm_kind(str(c.get("name") or "")) != "sendrecv_p2p"],
        "_small_allreduce_bytes": small_allreduce_bytes_list,
        "_p2p_union_ns": p2p_union_ns,
        "_p2p_overlap_ns": p2p_overlap_ns,
        "_p2p_exposed_ns": p2p_exposed_ns,
        "_ep_union_ns": ep_union_ns,
        "_ep_total_bytes": ep_total_bytes,
        "_head_padding_detected": head_padding_detected,
        "_microbatches": trace.get("microbatches"),
        "_median_collective_dur_us": median_coll_dur_us,
        "_max_post_gap_dur_us": max_post_gap_dur_us,
        "_compute_intervals": compute_intervals_all,
        "_sync_intervals": sync_intervals,
        "_unavailable_fields": unavailable_local,
    }


def _attribute_cross_rank_collectives(
    rank_metrics: Sequence[dict[str, Any]],
    *,
    per_rank_offset_us: Mapping[str, float],
    per_rank_eps_us: Mapping[str, float],
    tolerance_us: float,
    step_wall_ns: int,
) -> dict[str, Any]:
    """Run causal monotonicity check, aligned makespan bounds, and victim vs late-producer straggler attribution.

    Called ONLY when cross-rank clock sync is verified (`len(rank_metrics) >= 2`).
    """
    rank_ids = [r["rank"] for r in rank_metrics]
    by_rank = {r["rank"]: r for r in rank_metrics}

    # Aligned global makespan bounds (using per-rank offset and half-width ε_i)
    cal_step_starts_lo: list[int] = []
    cal_step_starts_hi: list[int] = []
    cal_step_ends_lo: list[int] = []
    cal_step_ends_hi: list[int] = []
    cal_step_starts_mid: list[int] = []
    cal_step_ends_mid: list[int] = []

    for r in rank_ids:
        rm = by_rank[r]
        if rm["step_start_ns"] is None or rm["step_end_ns"] is None:
            continue
        off_ns = int(round(per_rank_offset_us.get(r, 0.0) * 1000.0))
        eps_ns = int(round(per_rank_eps_us.get(r, 0.0) * 1000.0))
        s_mid = int(rm["step_start_ns"]) - off_ns
        e_mid = int(rm["step_end_ns"]) - off_ns
        cal_step_starts_mid.append(s_mid)
        cal_step_ends_mid.append(e_mid)
        cal_step_starts_lo.append(s_mid - eps_ns)
        cal_step_starts_hi.append(s_mid + eps_ns)
        cal_step_ends_lo.append(e_mid - eps_ns)
        cal_step_ends_hi.append(e_mid + eps_ns)

    global_makespan_ms: float | None = None
    aligned_bounds_ms: list[float] | None = None
    global_start_mid_ns: int | None = None
    if cal_step_starts_mid and cal_step_ends_mid:
        global_start_mid_ns = min(cal_step_starts_mid)
        global_end_mid_ns = max(cal_step_ends_mid)
        global_makespan_ms = round(max(0, global_end_mid_ns - global_start_mid_ns) / 1e6, 4)
        lo_ns = max(0, max(cal_step_ends_lo) - min(cal_step_starts_hi))
        hi_ns = max(0, max(cal_step_ends_hi) - min(cal_step_starts_lo))
        aligned_bounds_ms = [round(lo_ns / 1e6, 4), round(hi_ns / 1e6, 4)]

    # Match synchronous all-rank collectives across all ranks by sequence index
    # (point-to-point SendRecv / cudaMemcpyPeerAsync pipeline handoffs are analyzed separately).
    coll_counts = [len(by_rank[r].get("_sync_collectives", by_rank[r]["_collectives"])) for r in rank_ids]
    n_matched = min(coll_counts) if coll_counts else 0
    if n_matched == 0:
        return {
            "causal_inversion": False,
            "causal_inversion_reason": None,
            "causal_inversion_us": None,
            "global_makespan_ms": global_makespan_ms,
            "aligned_makespan_bounds_ms": aligned_bounds_ms,
            "straggler_imbalance_pct": 0.0,
            "straggler_rank": None,
            "straggler_cause": None,
            "victim_ranks": [],
            "collectives_analyzed": 0,
        }

    # Worst-case pairwise uncertainty in ns
    pairwise_ns = 0
    for i in range(len(rank_ids)):
        for j in range(i + 1, len(rank_ids)):
            cand = int(round((per_rank_eps_us.get(rank_ids[i], 0.0) + per_rank_eps_us.get(rank_ids[j], 0.0)) * 1000.0))
            if cand > pairwise_ns:
                pairwise_ns = cand
    inversion_tol_ns = max(int(round(tolerance_us * 1000.0)), pairwise_ns)

    prev_coll_end_by_rank: dict[str, int] = {
        r: (global_start_mid_ns if global_start_mid_ns is not None else int(by_rank[r]["step_start_ns"] or 0))
        for r in rank_ids
    }

    total_entry_spread_ns = 0
    late_votes: dict[str, int] = {}
    cause_votes: dict[tuple[str, str], int] = {}
    victim_set: set[str] = set()
    imbalanced_count = 0

    for idx in range(n_matched):
        starts: dict[str, int] = {}
        ends: dict[str, int] = {}
        for r in rank_ids:
            ev = by_rank[r].get("_sync_collectives", by_rank[r]["_collectives"])[idx]
            off_ns = int(round(per_rank_offset_us.get(r, 0.0) * 1000.0))
            starts[r] = int(ev["start_ns"]) - off_ns
            ends[r] = int(ev["end_ns"]) - off_ns

        # Check causal monotonicity: rank A cannot finish a blocking collective before rank B enters by > tolerance
        min_end_r = min(ends, key=lambda r: ends[r])
        max_start_r = max(starts, key=lambda r: starts[r])
        inv_ns = starts[max_start_r] - ends[min_end_r]
        if inv_ns > inversion_tol_ns:
            return {
                "causal_inversion": True,
                "causal_inversion_us": round(inv_ns / 1000.0, 4),
                "causal_inversion_reason": (
                    f"Causal inversion in collective[{idx}]: {min_end_r} finished {inv_ns / 1000.0:.3f} us "
                    f"before {max_start_r} entered (exceeds tolerance {inversion_tol_ns / 1000.0:.3f} us)."
                ),
                "global_makespan_ms": None,
                "aligned_makespan_bounds_ms": None,
                "straggler_imbalance_pct": None,
                "straggler_rank": None,
                "straggler_cause": None,
                "victim_ranks": [],
                "collectives_analyzed": idx,
            }

        earliest_r = min(starts, key=lambda r: starts[r])
        latest_r = max(starts, key=lambda r: starts[r])
        spread_ns = starts[latest_r] - starts[earliest_r]
        total_entry_spread_ns += spread_ns

        # Significant entry spread above 2x pairwise clock uncertainty
        sig_threshold_ns = max(2 * pairwise_ns, 10_000)  # >= max(2 * uncertainty, 10 us)
        if spread_ns > sig_threshold_ns:
            imbalanced_count += 1
            late_votes[latest_r] = late_votes.get(latest_r, 0) + 1
            for r in rank_ids:
                if r != latest_r and (starts[latest_r] - starts[r]) > sig_threshold_ns:
                    victim_set.add(r)

            # Classify late producer cause on `latest_r`: compute_skew vs host_launch_delay
            pre_comp: dict[str, int] = {}
            pre_idle: dict[str, int] = {}
            pre_sync_explicit: dict[str, int] = {}
            for r in rank_ids:
                off_ns = int(round(per_rank_offset_us.get(r, 0.0) * 1000.0))
                w_start = prev_coll_end_by_rank[r]
                w_end = starts[r]
                cal_comp = [(s - off_ns, e - off_ns) for s, e in by_rank[r]["_compute_intervals"]]
                cal_sync = [(s - off_ns, e - off_ns) for s, e in by_rank[r]["_sync_intervals"]]
                comp_in_win = interval_union_ns(_clip_intervals_ns(cal_comp, w_start, w_end))
                sync_in_win = interval_union_ns(_clip_intervals_ns(cal_sync, w_start, w_end))
                win_len = max(0, w_end - w_start)
                pre_comp[r] = comp_in_win
                pre_idle[r] = max(0, win_len - comp_in_win)
                pre_sync_explicit[r] = sync_in_win

            peers = [r for r in rank_ids if r != latest_r]
            peer_med_comp = statistics.median([pre_comp[r] for r in peers]) if peers else 0.0
            peer_med_idle = statistics.median([pre_idle[r] for r in peers]) if peers else 0.0
            comp_excess = pre_comp[latest_r] - peer_med_comp
            idle_excess = pre_idle[latest_r] - peer_med_idle

            if idle_excess > comp_excess or (pre_sync_explicit[latest_r] > comp_excess and idle_excess > 0):
                cause = "host_launch_delay"
            else:
                cause = "compute_skew"
            cause_votes[(latest_r, cause)] = cause_votes.get((latest_r, cause), 0) + 1

        for r in rank_ids:
            prev_coll_end_by_rank[r] = ends[r]

    denom_ns = step_wall_ns if step_wall_ns > 0 else (int(round(global_makespan_ms * 1e6)) if global_makespan_ms else 0)
    imbalance_pct = round(min(100.0, 100.0 * total_entry_spread_ns / denom_ns), 4) if denom_ns > 0 else None

    straggler_rank: str | None = None
    straggler_cause: str | None = None
    if late_votes and imbalanced_count > 0:
        ordered_votes = sorted(late_votes.items(), key=lambda kv: (-kv[1], kv[0]))
        top_rank, top_cnt = ordered_votes[0]
        # Require strict majority (>50%) and unique leader for repeated producer-late attribution
        is_tie = len(ordered_votes) > 1 and ordered_votes[1][1] == top_cnt
        if not is_tie and top_cnt > imbalanced_count * 0.5:
            straggler_rank = top_rank
            c_comp = cause_votes.get((top_rank, "compute_skew"), 0)
            c_host = cause_votes.get((top_rank, "host_launch_delay"), 0)
            straggler_cause = "host_launch_delay" if c_host > c_comp else "compute_skew"

    return {
        "causal_inversion": False,
        "causal_inversion_reason": None,
        "causal_inversion_us": None,
        "global_makespan_ms": global_makespan_ms,
        "aligned_makespan_bounds_ms": aligned_bounds_ms,
        "straggler_imbalance_pct": imbalance_pct,
        "straggler_rank": straggler_rank,
        "straggler_cause": straggler_cause,
        "victim_ranks": sorted(victim_set - ({straggler_rank} if straggler_rank else set())),
        "collectives_analyzed": n_matched,
    }


def _detect_comm_opt_diagnostics(rank_metrics: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Detect universal multi-rank `comm_opt` signals: tiny-collective fusion & same-rank proxy wakeup gaps."""
    diagnostics: list[dict[str, Any]] = []
    if not rank_metrics:
        return diagnostics

    max_tiny = max((int(rm.get("tiny_collective_count") or 0) for rm in rank_metrics), default=0)
    max_tiny_bytes_known = max((int(rm.get("tiny_collective_bytes_known_count") or 0) for rm in rank_metrics), default=0)
    max_total = max((int(rm.get("collective_count") or 0) for rm in rank_metrics), default=0)
    if max_tiny_bytes_known >= 3 or (max_total >= 12 and max_tiny >= 6):
        diagnostics.append({
            "code": "TINY_COLLECTIVE_FUSION_OPPORTUNITY",
            "category": "comm_opt",
            "severity": "WARN",
            "evidence": {
                "max_per_step_tiny_collectives": max_tiny,
                "max_per_step_tiny_le_4kib_known": max_tiny_bytes_known,
                "max_per_step_collectives": max_total,
                "tiny_threshold_bytes": TINY_COLLECTIVE_MAX_BYTES,
            },
            "message": (
                f"Detected {max_tiny} tiny collectives/step (<= 4 KiB / micro-collectives out of {max_total}/step). "
                "Where adjacent collective operations share compatible communicators and data dependencies, "
                "consider fusing tiny verification, sampling, or metadata collectives into a single collective "
                "to eliminate redundant per-step network roundtrips."
            ),
        })

    # Same-rank correlation ONLY: a rank triggers PROXY_WAKEUP_GAP_SUSPECTED only when that same rank
    # exhibits an inter-collective gap > 20 ms paired with elevated post-gap launch delay or duration spike.
    affected_ranks: list[str] = []
    affected_gaps_cnt = 0
    affected_gap_vals: list[float] = []
    affected_post_ld_vals: list[float] = []
    affected_all_ld_vals: list[float] = []
    post_dur_tail_us: float | None = None

    for rm in rank_metrics:
        r_gaps = int(rm.get("gaps_over_20ms_count") or 0)
        if r_gaps <= 0:
            continue
        r_post_ld = rm.get("max_post_gap_launch_delay_us")
        r_all_ld = rm.get("max_launch_delay_us")
        med_d = rm.get("_median_collective_dur_us")
        post_d = rm.get("_max_post_gap_dur_us")

        r_dur_spike = (
            med_d is not None
            and post_d is not None
            and float(post_d) >= max(2.0 * float(med_d), float(med_d) + 100.0)
        )
        r_post_ld_elev = r_post_ld is not None and float(r_post_ld) >= PROXY_WAKEUP_TAIL_LATENCY_US

        # Require direct post-gap correlation (never infer from an unrelated same-rank max_launch_delay_us)
        if r_post_ld_elev or r_dur_spike:
            affected_ranks.append(str(rm.get("rank") or "unknown"))
            affected_gaps_cnt += r_gaps
            if rm.get("max_inter_collective_gap_ms") is not None:
                affected_gap_vals.append(float(rm["max_inter_collective_gap_ms"]))
            if r_post_ld is not None:
                affected_post_ld_vals.append(float(r_post_ld))
            if r_all_ld is not None:
                affected_all_ld_vals.append(float(r_all_ld))
            if r_dur_spike and post_d is not None:
                post_dur_tail_us = max(post_dur_tail_us or 0.0, float(post_d))

    if affected_ranks:
        max_gap_ms = max(affected_gap_vals) if affected_gap_vals else 20.0
        max_post_ld_us = max(affected_post_ld_vals) if affected_post_ld_vals else None
        max_ld_us = max(affected_all_ld_vals) if affected_all_ld_vals else None
        diagnostics.append({
            "code": "PROXY_WAKEUP_GAP_SUSPECTED",
            "category": "comm_opt",
            "severity": "WARN",
            "evidence": {
                "affected_ranks": affected_ranks,
                "max_inter_collective_gap_ms": max_gap_ms,
                "gaps_over_20ms_count": affected_gaps_cnt,
                "max_launch_delay_us": max_ld_us,
                "max_post_gap_launch_delay_us": max_post_ld_us,
                "post_gap_duration_tail_us": round(post_dur_tail_us, 3) if post_dur_tail_us is not None else None,
            },
            "message": (
                f"Detected same-rank inter-collective idle gap(s) > 20 ms on {', '.join(affected_ranks)} "
                f"(max={max_gap_ms:.2f} ms, count={affected_gaps_cnt}) paired with elevated post-gap "
                "launch/host-wake tail latency. Tune RDMA/collective proxy spin-hold window (20-200 ms) "
                "to avoid premature mid-burst futex parking, and consider selective poll-busy mode during "
                "long compute phases vs futex park during true idle."
            ),
        })
    return diagnostics


def _topo_supports_p2p(topo_info: Mapping[str, Any] | None) -> bool:
    if not isinstance(topo_info, Mapping):
        return False
    p2p_st = str(topo_info.get("p2p_status") or "").lower()
    if p2p_st in ("nvlink", "pcie_p2p", "shm_fallback"):
        return True
    if "NCCL_P2P_FALLBACK_TO_SHM" in (topo_info.get("diagnostic_codes") or []):
        return True
    mat = topo_info.get("topology_matrix")
    if isinstance(mat, Mapping):
        for r_lbl, row in mat.items():
            if not isinstance(row, Mapping):
                continue
            for c_lbl, code in row.items():
                if r_lbl == c_lbl:
                    continue
                up = str(code or "").strip().upper()
                if up.startswith(("NV", "PIX", "PXB", "PHB")):
                    return True
    p2p_m = topo_info.get("p2p_matrix")
    if isinstance(p2p_m, Mapping) and p2p_m.get("enabled_pairs"):
        return True
    return False


def _detect_tp_and_transport_diagnostics(
    rank_metrics: Sequence[Mapping[str, Any]],
    *,
    straggler_imbalance_pct: float | None = None,
    topo_info: Mapping[str, Any] | None = None,
    nccl_transport_info: Mapping[str, Any] | None = None,
    tp_size: int | None = None,
    single_host_verified: bool = False,
) -> list[dict[str, Any]]:
    """Detect TP=2/3/4/N diagnostics: SHM P2P fallback, small decode AllReduce custom-P2P, and non-power-of-two TP asymmetry."""
    diags: list[dict[str, Any]] = []
    if not rank_metrics:
        return diags

    # 1. NCCL_P2P_FALLBACK_TO_SHM
    shm_edges: list[dict[str, Any]] = []
    breakdown: dict[str, int] = {}
    if isinstance(nccl_transport_info, Mapping):
        breakdown = dict(nccl_transport_info.get("local_transport_breakdown") or {})
        for e in nccl_transport_info.get("edges") or []:
            st = str(e.get("subtype") or classify_nccl_transport_subtype(str(e.get("via") or "")))
            if st == "shm":
                shm_edges.append({
                    "src": e.get("src"),
                    "dst": e.get("dst"),
                    "channel": e.get("channel"),
                    "via": e.get("via"),
                })
    shm_detected = bool(
        shm_edges
        or (isinstance(nccl_transport_info, Mapping) and nccl_transport_info.get("shm_fallback_detected"))
        or (isinstance(topo_info, Mapping) and "NCCL_P2P_FALLBACK_TO_SHM" in (topo_info.get("diagnostic_codes") or []))
    )
    hw_p2p = _topo_supports_p2p(topo_info) or (single_host_verified and len(rank_metrics) >= 2 and topo_info is None)
    if shm_detected and hw_p2p:
        diags.append({
            "code": "NCCL_P2P_FALLBACK_TO_SHM",
            "category": "topology",
            "severity": "ERROR",
            "evidence": {
                "shm_edge_count": len(shm_edges),
                "shm_edges": shm_edges[:12],
                "local_transport_breakdown": breakdown,
                "topo_p2p_capable": _topo_supports_p2p(topo_info),
            },
            "message": (
                "NCCL fell back to host shared memory (SHM) on P2P-capable multi-GPU hardware. "
                "Verify NCCL_P2P_DISABLE is unset, disable PCIe ACS on bridges, and check IOMMU/Resizable BAR "
                "so intra-node channels run via P2P/IPC, P2P/CUMEM, P2P/Direct, or NVLS."
            ),
        })

    # 2. SMALL_ALLREDUCE_CUSTOM_P2P_OPPORTUNITY (decode AllReduces <= 64 KiB and frequent)
    max_small_ar_known = max((int(rm.get("small_allreduce_bytes_known_count") or 0) for rm in rank_metrics), default=0)
    max_small_ar = max((int(rm.get("small_allreduce_count") or 0) for rm in rank_metrics), default=0)
    max_ar_total = max((int(rm.get("allreduce_count") or 0) for rm in rank_metrics), default=0)
    all_small_bytes = [
        int(b)
        for rm in rank_metrics
        for b in (rm.get("_small_allreduce_bytes") or [])
    ]
    if max_small_ar_known >= SMALL_ALLREDUCE_MIN_COUNT or (max_ar_total >= 12 and max_small_ar >= 8):
        med_bytes = int(statistics.median(all_small_bytes)) if all_small_bytes else None
        diags.append({
            "code": "SMALL_ALLREDUCE_CUSTOM_P2P_OPPORTUNITY",
            "category": "comm_opt",
            "severity": "WARN",
            "evidence": {
                "max_per_step_small_allreduces": max_small_ar,
                "max_per_step_small_allreduces_bytes_known": max_small_ar_known,
                "max_per_step_allreduces": max_ar_total,
                "median_small_allreduce_bytes": med_bytes,
                "threshold_bytes": SMALL_ALLREDUCE_MAX_BYTES,
            },
            "message": (
                f"Detected frequent small decode AllReduces (<= 64 KiB; up to {max_small_ar}/step out of {max_ar_total} AllReduces). "
                "Stock NCCL launch and ring/tree protocol latency dominates at small message sizes; "
                "use a custom one-shot/two-shot P2P AllReduce fused with RMSNorm/Residual-Add."
            ),
        })

    # 3. NON_POWER_OF_TWO_TP_ASYMMETRY (TP=3, 5, 6, 7 with wait/topology/head-padding asymmetry)
    n_ranks = len(rank_metrics)
    inferred_tp = tp_size if (tp_size is not None and tp_size > 0) else (n_ranks if max_ar_total > 0 else 0)
    if inferred_tp >= 3 and (inferred_tp & (inferred_tp - 1)) != 0:
        comm_durs = [int(rm.get("comm_union_ns") or 0) for rm in rank_metrics]
        mean_comm = (sum(comm_durs) / len(comm_durs)) if comm_durs else 0.0
        comm_spread_pct = (100.0 * (max(comm_durs) - min(comm_durs)) / mean_comm) if mean_comm > 0 else 0.0
        topo_codes = set((topo_info or {}).get("diagnostic_codes") or []) if isinstance(topo_info, Mapping) else set()
        topo_asym = bool(topo_codes & {"ASYMMETRIC_PCIE_TOPOLOGY", "HETEROGENEOUS_PCIE_LINKS", "CROSS_NUMA_GPU_TOPOLOGY"})
        head_pad = any(bool(rm.get("_head_padding_detected")) for rm in rank_metrics)
        wait_asym = (straggler_imbalance_pct is not None and float(straggler_imbalance_pct) >= 2.0) or (comm_spread_pct >= 10.0)
        if wait_asym or topo_asym or head_pad:
            diags.append({
                "code": "NON_POWER_OF_TWO_TP_ASYMMETRY",
                "category": "topology",
                "severity": "WARN",
                "evidence": {
                    "tp_degree": inferred_tp,
                    "straggler_imbalance_pct": straggler_imbalance_pct,
                    "comm_duration_spread_pct": round(comm_spread_pct, 3),
                    "topo_asymmetry": topo_asym,
                    "head_padding_detected": head_pad,
                },
                "message": (
                    f"Non-power-of-two Tensor Parallelism (TP={inferred_tp}) exhibits asymmetric wait/topology "
                    "or KV-head padding overhead. Verify KV-head/vocab divisibility, pin TP peers on symmetric links, "
                    "or evaluate PP or power-of-two TP subsets."
                ),
            })

    return diags


def _analyze_pipeline_parallelism(
    rank_metrics: Sequence[Mapping[str, Any]],
    *,
    global_makespan_ns: int | None,
    clock_verified: bool,
    pp_size: int | None = None,
    microbatches: int | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Analyze Pipeline Parallelism (PP=2/3/4/N) stage compute/wait balance, bubble fraction, and P2P handoff overlap."""
    total_p2p_count = sum(int(rm.get("p2p_handoff_count") or 0) for rm in rank_metrics)
    if total_p2p_count == 0 and (pp_size is None or pp_size < 2):
        return None, []
    if not rank_metrics or (len(rank_metrics) < 2 and not pp_size):
        return None, []

    p_stages = int(pp_size) if (pp_size is not None and pp_size >= 2) else len(rank_metrics)
    diags: list[dict[str, Any]] = []

    coverage_complete = p_stages == len(rank_metrics)
    global_window = bool(coverage_complete and clock_verified and global_makespan_ns
                         and global_makespan_ns > 0)
    makespan_ns = global_makespan_ns if global_window else 0
    if not coverage_complete:
        diags.append({
            "code": "PIPELINE_STAGE_COVERAGE_INCOMPLETE", "category": "topology", "severity": "WARN",
            "message": "A verified one-to-one trace for every pipeline stage is required for global bubble attribution.",
            "evidence": {"expected_stages": p_stages, "observed_ranks": len(rank_metrics)},
        })

    stage_rows: list[dict[str, Any]] = []
    stage_comp_ns_list: list[int] = []
    total_p2p_ns = 0
    total_p2p_ov_ns = 0
    total_p2p_exp_ns = 0
    handoff_counts: list[int] = []
    explicit_m: int | None = microbatches

    for rm in rank_metrics:
        if explicit_m is None and rm.get("_microbatches") is not None:
            explicit_m = int(rm["_microbatches"])
        c_ns = int(rm.get("compute_union_ns") or 0)
        p2p_ns = int(rm.get("_p2p_union_ns") or 0)
        p2p_ov = int(rm.get("_p2p_overlap_ns") or 0)
        p2p_exp = int(rm.get("_p2p_exposed_ns") or 0)
        wait_ns = max(0, makespan_ns - c_ns) if makespan_ns > 0 else 0
        util_pct = round(100.0 * c_ns / makespan_ns, 3) if makespan_ns > 0 else None
        stage_comp_ns_list.append(c_ns)
        total_p2p_ns += p2p_ns
        total_p2p_ov_ns += p2p_ov
        total_p2p_exp_ns += p2p_exp
        hc = int(rm.get("p2p_handoff_count") or 0)
        if hc > 0:
            handoff_counts.append(hc)
        stage_rows.append({
            "rank": rm["rank"],
            "compute_ms": round(c_ns / 1e6, 4),
            "wait_ms": round(wait_ns / 1e6, 4) if global_window else None,
            "rank_local_gap_fraction": (
                round(max(0.0, 1 - c_ns / rm["step_wall_ns"]), 4) if rm.get("step_wall_ns") else None
            ),
            "p2p_handoff_count": hc,
            "p2p_handoff_ms": round(p2p_ns / 1e6, 4),
            "p2p_overlap_ms": round(p2p_ov / 1e6, 4),
            "p2p_exposed_ms": round(p2p_exp / 1e6, 4),
            "stage_utilization_pct": util_pct,
        })

    # Measured pipeline bubble fraction = 1 - sum(stage_compute) / (P * makespan)
    measured_bubble: float | None = None
    if makespan_ns > 0 and stage_comp_ns_list:
        denom = float(len(stage_comp_ns_list) * makespan_ns)
        measured_bubble = round(max(0.0, min(1.0, 1.0 - (sum(stage_comp_ns_list) / denom))), 4)

    # Infer microbatches m if not explicitly supplied
    inferred_m = explicit_m
    if inferred_m is None:
        if handoff_counts:
            # Interior stages perform ~2 handoffs per microbatch (recv + send) or 1 in forward-only decode
            inferred_m = max(1, int(round(statistics.median(handoff_counts))))
        else:
            inferred_m = 1
    if inferred_m <= 0:
        raise ValueError("microbatches must be positive")
    gpipe_theoretical_bubble = round((p_stages - 1) / float(inferred_m + p_stages - 1), 4)

    # Stage balance skew
    stage_skew_pct: float | None = None
    max_to_min_ratio: float | None = None
    positive_comps = [c for c in stage_comp_ns_list if c > 0]
    if len(stage_comp_ns_list) >= 2 and sum(stage_comp_ns_list) > 0:
        mean_c = sum(stage_comp_ns_list) / float(len(stage_comp_ns_list))
        max_c = max(stage_comp_ns_list)
        min_c = min(stage_comp_ns_list)
        stage_skew_pct = round(100.0 * (max_c - min_c) / mean_c, 3) if mean_c > 0 else 0.0
        if min_c > 0:
            max_to_min_ratio = round(max_c / float(min_c), 3)
        elif positive_comps:
            max_to_min_ratio = None

    p2p_overlap_pct = round(100.0 * total_p2p_ov_ns / total_p2p_ns, 3) if total_p2p_ns > 0 else None
    p2p_exposed_pct = (
        round(100.0 * total_p2p_exp_ns / float(len(rank_metrics) * makespan_ns), 3)
        if makespan_ns > 0 and total_p2p_ns > 0
        else None
    )

    if stage_skew_pct is not None and (
        stage_skew_pct >= PIPELINE_STAGE_SKEW_THRESHOLD_PCT
        or (max_to_min_ratio is not None and max_to_min_ratio >= 1.20)
    ):
        slowest_stage = max(stage_rows, key=lambda r: r["compute_ms"])["rank"]
        fastest_stage = min(stage_rows, key=lambda r: r["compute_ms"])["rank"]
        diags.append({
            "code": "PIPELINE_STAGE_IMBALANCE",
            "category": "topology",
            "severity": "WARN",
            "evidence": {
                "stages": p_stages,
                "stage_compute_skew_pct": stage_skew_pct,
                "max_to_min_compute_ratio": max_to_min_ratio,
                "slowest_stage": slowest_stage,
                "fastest_stage": fastest_stage,
            },
            "message": (
                f"Pipeline stage compute imbalance detected (skew={stage_skew_pct:.1f}%, "
                f"slowest={slowest_stage}, fastest={fastest_stage}). Rebalance transformer layers "
                "(and embedding/LM-head weight) across PP stages proportionally to GPU compute/VRAM."
            ),
        })

    if measured_bubble is not None and measured_bubble >= PIPELINE_BUBBLE_HIGH_THRESHOLD:
        diags.append({
            "code": "PIPELINE_BUBBLE_HIGH",
            "category": "comm_opt",
            "severity": "WARN",
            "evidence": {
                "stages": p_stages,
                "microbatches_assumed": inferred_m,
                "measured_bubble_fraction": measured_bubble,
                "gpipe_theoretical_bubble_fraction": gpipe_theoretical_bubble,
                "threshold": PIPELINE_BUBBLE_HIGH_THRESHOLD,
            },
            "message": (
                f"High pipeline bubble overhead measured ({measured_bubble * 100.0:.1f}% vs GPipe "
                f"theoretical {gpipe_theoretical_bubble * 100.0:.1f}% for P={p_stages}, m={inferred_m}). "
                "Increase microbatch/concurrent-request count, use 1F1B/interleaved scheduling, or switch low-concurrency decode to TP."
            ),
        })

    if (
        total_p2p_ns > 0
        and p2p_overlap_pct is not None
        and p2p_overlap_pct < PIPELINE_P2P_OVERLAP_MIN_PCT
        and (total_p2p_exp_ns >= 50_000 or (p2p_exposed_pct is not None and p2p_exposed_pct >= 3.0))
    ):
        diags.append({
            "code": "PIPELINE_P2P_UNOVERLAPPED",
            "category": "comm_opt",
            "severity": "WARN",
            "evidence": {
                "p2p_overlap_pct": p2p_overlap_pct,
                "p2p_exposed_pct": p2p_exposed_pct,
                "total_p2p_ms": round(total_p2p_ns / 1e6, 4),
                "total_p2p_exposed_ms": round(total_p2p_exp_ns / 1e6, 4),
            },
            "message": (
                f"Pipeline P2P stage handoffs (SendRecv/cudaMemcpyPeerAsync) are largely un-overlapped "
                f"(overlap={p2p_overlap_pct:.1f}%). Issue async P2P copies on a dedicated comm stream "
                "with CUDA events and double-buffer activation handoffs across microbatches."
            ),
        })

    pp_summary = {
        "stages": min(len(rank_metrics), p_stages),
        "expected_stages": p_stages,
        "stage_coverage_complete": coverage_complete,
        "microbatches_assumed": inferred_m,
        "clock_sync_verified": bool(clock_verified),
        "makespan_ms": round(makespan_ns / 1e6, 4) if makespan_ns > 0 else None,
        "measured_bubble_fraction": measured_bubble,
        "gpipe_theoretical_bubble_fraction": gpipe_theoretical_bubble,
        "stage_compute_skew_pct": stage_skew_pct,
        "max_to_min_compute_ratio": max_to_min_ratio,
        "p2p_handoff_total_ms": round(total_p2p_ns / 1e6, 4),
        "p2p_overlap_pct": p2p_overlap_pct,
        "p2p_exposed_pct": p2p_exposed_pct,
        "per_stage": stage_rows,
    }
    return pp_summary, diags


def _analyze_expert_parallelism(
    rank_metrics: Sequence[Mapping[str, Any]],
    *,
    ep_size: int | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Analyze Expert Parallelism (EP/MoE) AllToAll dispatch/combine collectives and rank load skew."""
    total_ep_count = sum(int(rm.get("alltoall_ep_count") or 0) for rm in rank_metrics)
    if total_ep_count == 0 and (ep_size is None or ep_size < 2):
        return None, []
    if len(rank_metrics) < 2:
        return None, []

    diags: list[dict[str, Any]] = []
    comp_ms_by_rank = {str(rm["rank"]): round(int(rm.get("compute_union_ns") or 0) / 1e6, 4) for rm in rank_metrics}
    ep_ms_by_rank = {str(rm["rank"]): round(int(rm.get("_ep_union_ns") or 0) / 1e6, 4) for rm in rank_metrics}
    ep_bytes_by_rank = {
        str(rm["rank"]): int(rm["_ep_total_bytes"])
        for rm in rank_metrics
        if rm.get("_ep_total_bytes") is not None
    }

    comp_vals = [v for v in comp_ms_by_rank.values() if v > 0]
    comp_ratio: float | None = None
    comp_skew_pct: float | None = None
    hot_comp_rank: str | None = None
    if len(comp_vals) >= 2:
        med_c = float(statistics.median(comp_vals))
        mean_c = sum(comp_vals) / float(len(comp_vals))
        max_c = max(comp_vals)
        min_c = min(comp_vals)
        if med_c > 0:
            comp_ratio = round(max_c / med_c, 3)
        if mean_c > 0:
            comp_skew_pct = round(100.0 * (max_c - min_c) / mean_c, 3)
        hot_comp_rank = max(comp_ms_by_rank.items(), key=lambda kv: kv[1])[0]

    byte_ratio: float | None = None
    byte_skew_pct: float | None = None
    hot_byte_rank: str | None = None
    if len(ep_bytes_by_rank) == len(rank_metrics) and (ep_size is None or ep_size == len(rank_metrics)):
        b_vals = [v for v in ep_bytes_by_rank.values() if v > 0]
        if len(b_vals) >= 2:
            med_b = float(statistics.median(b_vals))
            mean_b = sum(b_vals) / float(len(b_vals))
            max_b = max(b_vals)
            min_b = min(b_vals)
            if med_b > 0:
                byte_ratio = round(max_b / med_b, 3)
            if mean_b > 0:
                byte_skew_pct = round(100.0 * (max_b - min_b) / mean_b, 3)
            hot_byte_rank = max(ep_bytes_by_rank.items(), key=lambda kv: kv[1])[0]

    skew_triggered = (
        (comp_ratio is not None and comp_ratio >= EP_LOAD_SKEW_THRESHOLD_RATIO)
        or (byte_ratio is not None and byte_ratio >= EP_LOAD_SKEW_THRESHOLD_RATIO)
    )
    if skew_triggered:
        hot_rank = hot_byte_rank if (byte_ratio is not None and byte_ratio >= EP_LOAD_SKEW_THRESHOLD_RATIO) else hot_comp_rank
        diags.append({
            "code": "EXPERT_PARALLEL_LOAD_SKEW",
            "category": "comm_opt",
            "severity": "WARN",
            "evidence": {
                "ep_ranks": int(ep_size) if (ep_size is not None and ep_size >= 2) else len(rank_metrics),
                "compute_max_to_median_ratio": comp_ratio,
                "compute_skew_pct": comp_skew_pct,
                "bytes_max_to_median_ratio": byte_ratio,
                "bytes_skew_pct": byte_skew_pct,
                "hottest_rank": hot_rank,
                "per_rank_compute_ms": comp_ms_by_rank,
                "per_rank_alltoall_bytes": ep_bytes_by_rank,
            },
            "message": (
                f"Expert Parallel (EP/MoE) load skew detected on rank `{hot_rank}` "
                f"(compute max/median={comp_ratio}, AllToAll bytes max/median={byte_ratio}). "
                "Rebalance expert placement, enable redundant hot-expert replication or auxiliary load-balancing loss, "
                "and fuse/overlap AllToAll dispatch/combine with shared-expert compute."
            ),
        })

    ep_summary = {
        "ep_ranks": int(ep_size) if (ep_size is not None and ep_size >= 2) else len(rank_metrics),
        "total_alltoall_events": total_ep_count,
        "compute_max_to_median_ratio": comp_ratio,
        "compute_skew_pct": comp_skew_pct,
        "bytes_max_to_median_ratio": byte_ratio,
        "bytes_skew_pct": byte_skew_pct,
        "per_rank_compute_ms": comp_ms_by_rank,
        "per_rank_alltoall_ms": ep_ms_by_rank,
        "per_rank_alltoall_bytes": ep_bytes_by_rank,
    }
    return ep_summary, diags


# --------------------------------------------------------------------------- Transform Hints & Main Entrypoint

def _build_comm_transform_hints(
    comm_regime: str,
    *,
    straggler_rank: str | None = None,
    straggler_cause: str | None = None,
    fabric_degraded_reasons: Sequence[str] = (),
    comm_diagnostics: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
    if comm_regime == "ROCE_FABRIC_DEGRADED":
        detail = f" ({'; '.join(fabric_degraded_reasons[:2])})" if fabric_degraded_reasons else ""
        hints = [
            f"Fix degraded RoCEv2/RDMA fabric before kernel tuning{detail}: verify HCA ACTIVE rate, GID index, PFC/ECN policy, and eliminate TCP socket fallback.",
            "Re-run `cuda-xray fabric-info --require-roce` and `cuda-xray comm-bench` to verify clean RDMA line-rate efficiency.",
        ]
    elif comm_regime == "STRAGGLER_BOUND":
        rk = straggler_rank or "late rank"
        if straggler_cause == "host_launch_delay":
            hints = [
                f"Eliminate host launch/enqueue stall on late producer `{rk}` (NOT waiting victim ranks): capture steady-state loops in CUDA Graphs and remove host syncs/CPU stalls before collective launch.",
                "Audit CPU thread pinning, GIL/Python dispatch overhead, and NUMA affinity on the straggler host.",
            ]
        else:
            hints = [
                f"Balance compute/data shard load on late producer `{rk}` (ranks waiting longest in NCCL are victims, not the straggler).",
                "Profile the late producer rank's pre-collective kernels for dynamic shape skew, thermal/clock throttling, or uneven token/batch partitioning.",
            ]
    elif comm_regime == "COMM_BOUND":
        hints = [
            "Overlap collectives with independent compute on a dedicated high-priority CUDA stream or chunk/pipeline GEMM + AllReduce/ReduceScatter.",
            "Reduce collective byte volume (FP8/NVFP4 quantization, gradient/activation compression) or fuse small collectives into bucketed transfers.",
        ]
    elif comm_regime == "HOST_SYNC_BOUND":
        hints = [
            "Remove exposed `cudaStreamSynchronize`/`cudaDeviceSynchronize` calls from the hot step loop and replace with async CUDA events or CUDA Graphs.",
            "Reduce host-to-GPU launch gaps by batching micro-launches and avoiding synchronous CPU RDMA polling stalls.",
        ]
    elif comm_regime == "UNVERIFIED":
        hints = [
            "Cross-rank clock synchronization is unverified or exceeded tolerance: collect a valid `cuda-xray-clock-sync/1` PTP/chrony receipt or matched barrier NVTX markers before making multi-rank regime decisions.",
        ]
    else:
        hints = [
            "Communication is well-hidden or negligible; proceed with single-GPU NCU SOL and roofline optimization (`cuda-xray dossier`).",
        ]
    for diag in comm_diagnostics:
        msg = str(diag.get("message") or "").strip()
        if msg and msg not in hints:
            hints.append(msg)
    return hints


def _normalize_rank_traces_input(rank_traces: Mapping[str | int, Any] | Sequence[Any]) -> tuple[list[tuple[str, Any]], str | None]:
    pairs: list[tuple[str, Any]] = []
    if isinstance(rank_traces, Mapping):
        for k, v in rank_traces.items():
            rk = str(k).strip()
            if not rk:
                return [], "Empty rank ID in rank_traces mapping."
            pairs.append((rk, v))
        return pairs, None
    if isinstance(rank_traces, Sequence) and not isinstance(rank_traces, (str, bytes)):
        for idx, item in enumerate(rank_traces):
            if isinstance(item, str) and "=" in item:
                rk, path_s = item.split("=", 1)
                rk = rk.strip()
                if not rk or not path_s.strip():
                    return [], f"Invalid rank_traces entry {item!r}; expected 'rank_id=path'."
                pairs.append((rk, path_s.strip()))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                rk = str(item[0]).strip()
                if not rk:
                    return [], f"Empty rank ID at index {idx}."
                pairs.append((rk, item[1]))
            else:
                pairs.append((f"rank{idx}", item))
        return pairs, None
    return [], "rank_traces must be a mapping or sequence of (rank_id, path/dict) pairs."


def analyze_comm(
    rank_traces: Mapping[str | int, Any] | Sequence[Any] = (),
    *,
    clock_sync_receipt: Mapping[str, Any] | Path | str | None = None,
    max_skew_us: float = DEFAULT_MAX_SKEW_US,
    shortest_phase_us: float | None = None,
    strict_phase_bound: bool = False,
    allow_unverified_skew: bool = False,
    comm_nvtx_regex: str = DEFAULT_COMM_NVTX_REGEX,
    nic_counters: Mapping[str | int, Any] | None = None,
    fabric_info: Mapping[str, Any] | Path | str | None = None,
    comm_bench: Mapping[str, Any] | Path | str | None = None,
    barrier_nvtx: str | None = None,
    single_host: bool = False,
    single_host_sqlite: Path | str | None = None,
    topo_info: Mapping[str, Any] | Path | str | None = None,
    nccl_log_text: str | None = None,
    tp_size: int | None = None,
    pp_size: int | None = None,
    ep_size: int | None = None,
    microbatches: int | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Analyze multi-rank CUDA/NCCL/RDMA timelines into a `cuda-xray-comm-analysis/1` report."""
    # Support single-host multi-GPU SQLite split by CUDA deviceId
    extracted_traces: list[dict[str, Any]] = []
    rank_ids: list[str] = []
    errors: list[str] = []
    unavailable_fields: list[str] = []
    pairs: list[tuple[str, Any]] = []
    parse_err: str | None = None

    if single_host_sqlite is not None and rank_traces:
        parse_err = "Use either single_host_sqlite or individual rank traces."
    elif single_host_sqlite is not None:
        split_traces, split_err = split_single_host_sqlite_trace(
            single_host_sqlite,
            comm_nvtx_regex=comm_nvtx_regex,
            barrier_nvtx=barrier_nvtx,
        )
        if split_err or not split_traces:
            parse_err = split_err or "Failed to split single-host SQLite trace."
        else:
            extracted_traces = split_traces
            rank_ids = [str(tr["rank"]) for tr in extracted_traces]
    else:
        pairs, parse_err = _normalize_rank_traces_input(rank_traces)

    if (parse_err or (not pairs and not extracted_traces)):
        res_err: dict[str, Any] = {
            "schema": COMM_ANALYSIS_SCHEMA,
            "ok": False,
            "authorized_for_dossier": False,
            "exit_code": 1,
            "ranks": 0,
            "clock_sync_mode": "unverified",
            "clock_sync": {
                "verified": False,
                "method": "none",
                "clock_sync_mode": "unverified",
                "max_skew_us": None,
                "pairwise_bound_us": None,
                "tolerance_us": float(max_skew_us),
                "reason": parse_err or "No rank traces supplied.",
                "code": "NO_RANK_TRACES",
            },
            "summary": {
                "step_wall_ms": None,
                "global_makespan_ms": None,
                "aligned_makespan_bounds_ms": None,
                "comm_union_ms": None,
                "compute_union_ms": None,
                "overlap_ms": None,
                "comm_compute_overlap_pct": None,
                "exposed_comm_ms": None,
                "exposed_comm_pct": None,
                "host_sync_exposed_pct": None,
                "straggler_imbalance_pct": None,
                "straggler_rank": None,
                "straggler_cause": None,
                "victim_ranks": [],
            },
            "comm_regime": "UNVERIFIED",
            "fabric_degraded_reasons": [],
            "comm_diagnostics": [],
            "per_rank": [],
            "device_uuids": [],
            "transform_hints": [],
            "unavailable_fields": [],
            "errors": [parse_err or "No rank traces supplied."],
        }
        return res_err

    # 1. Extract all rank traces safely (read-only SQLite / CSV / dict)
    if not extracted_traces:
        seen_ranks: set[str] = set()
        for rk, src in pairs:
            if rk in seen_ranks:
                errors.append(f"Duplicate rank ID {rk!r} in rank_traces.")
                continue
            seen_ranks.add(rk)
            rank_ids.append(rk)
            tr = extract_rank_trace(
                src,
                rank_id=rk,
                comm_nvtx_regex=comm_nvtx_regex,
                barrier_nvtx=barrier_nvtx,
            )
            if not tr.get("ok"):
                errors.append(str(tr.get("error") or f"Failed to extract trace for {rk}"))
            else:
                extracted_traces.append(tr)

        # If a single SQLite file containing multiple deviceIds was passed with single_host=True, split it!
        if (
            not errors
            and single_host
            and len(extracted_traces) == 1
            and extracted_traces[0].get("source_kind") == "sqlite"
            and len(extracted_traces[0].get("observed_device_ids") or []) >= 2
            and extracted_traces[0].get("source_path")
        ):
            split_traces, split_err = split_single_host_sqlite_trace(
                extracted_traces[0]["source_path"],
                comm_nvtx_regex=comm_nvtx_regex,
                barrier_nvtx=barrier_nvtx,
            )
            if split_err or len(split_traces) < 2:
                errors.append(split_err or "Incomplete multi-device SQLite split")
            else:
                extracted_traces = split_traces
                rank_ids = [str(tr["rank"]) for tr in extracted_traces]

    if microbatches is not None and (type(microbatches) is not int or microbatches <= 0):
        errors.append("microbatches must be a positive integer")
    for tr in extracted_traces:
        if tr.get("microbatches") is not None and tr["microbatches"] <= 0:
            errors.append(f"Rank {tr['rank']}: microbatches must be positive")
        if not any(ev["end_ns"] > ev["start_ns"] for field in ("compute_events", "comm_events")
                   for ev in tr[field]):
            errors.append(f"Rank {tr['rank']}: no positive-duration GPU activity")

    if errors:
        out_fail: dict[str, Any] = {
            "schema": COMM_ANALYSIS_SCHEMA,
            "ok": False,
            "authorized_for_dossier": False,
            "exit_code": 2,
            "ranks": len(rank_ids),
            "clock_sync_mode": "unverified",
            "clock_sync": {
                "verified": False,
                "method": "none",
                "clock_sync_mode": "unverified",
                "max_skew_us": None,
                "pairwise_bound_us": None,
                "tolerance_us": float(max_skew_us),
                "reason": "Aborted due to trace extraction errors.",
                "code": "TRACE_EXTRACTION_FAILED",
            },
            "summary": {
                "step_wall_ms": None,
                "global_makespan_ms": None,
                "aligned_makespan_bounds_ms": None,
                "comm_union_ms": None,
                "compute_union_ms": None,
                "overlap_ms": None,
                "comm_compute_overlap_pct": None,
                "exposed_comm_ms": None,
                "exposed_comm_pct": None,
                "host_sync_exposed_pct": None,
                "straggler_imbalance_pct": None,
                "straggler_rank": None,
                "straggler_cause": None,
                "victim_ranks": [],
            },
            "comm_regime": "UNVERIFIED",
            "fabric_degraded_reasons": [],
            "comm_diagnostics": [],
            "per_rank": [],
            "device_uuids": [],
            "transform_hints": [],
            "unavailable_fields": unavailable_fields,
            "errors": errors,
        }
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(out_fail, indent=2) + "\n", encoding="utf-8")
        return out_fail

    # Load optional topo_info
    topo_obj: dict[str, Any] | None = None
    if topo_info is not None:
        topo_obj, topo_err = _load_json_or_dict(topo_info, "topo_info")
        if topo_err:
            errors.append(topo_err)

    nccl_transport_info: dict[str, Any] | None = None
    if nccl_log_text is not None and str(nccl_log_text).strip():
        nccl_transport_info = parse_nccl_debug_transport(str(nccl_log_text))

    # Only the actual device split shares an SQLite timebase. Reusing a path
    # or hostname for independent rank files is insufficient.
    rank_hosts = {tr["rank"]: tr.get("host_id") for tr in extracted_traces}
    rank_captures = {}
    for tr in extracted_traces:
        if tr.get("same_single_host_sqlite"):
            rank_captures[tr["rank"]] = (tr["source_path"], "sqlite_monotonic")
        elif tr["source_kind"] == "dict":
            rank_captures[tr["rank"]] = (tr.get("capture_id"), tr.get("clock_domain"))

    # 2. Compute exact rank-local overlap/exposed metrics FIRST (always valid regardless of cross-rank clock sync!)
    rank_metrics = [_compute_rank_local_metrics(tr) for tr in extracted_traces]
    for rm in rank_metrics:
        for uf in rm["_unavailable_fields"]:
            if uf not in unavailable_fields:
                unavailable_fields.append(uf)

    # 3. Inspect fabric_info, comm_bench, nic_counters for fabric degradation
    fabric_degraded_reasons, fab_unavail, fab_errors = _check_fabric_degradation(
        fabric_info=fabric_info,
        comm_bench=comm_bench,
        nic_counters=nic_counters,
    )
    for uf in fab_unavail:
        if uf not in unavailable_fields:
            unavailable_fields.append(uf)
    errors.extend(fab_errors)

    # 4. Run fail-closed cross-rank clock-sync gate
    eff_shortest_phase_us = shortest_phase_us
    if eff_shortest_phase_us is None and strict_phase_bound:
        phase_durs_ns = [
            int(ev["end_ns"]) - int(ev["start_ns"])
            for rm in rank_metrics
            for ev in rm["_collectives"]
            if int(ev["end_ns"]) > int(ev["start_ns"])
        ]
        if phase_durs_ns:
            eff_shortest_phase_us = min(phase_durs_ns) / 1000.0

    barrier_by_rank = (
        {tr["rank"]: list(tr.get("barrier_events") or []) for tr in extracted_traces}
        if barrier_nvtx
        else None
    )
    clock_sync_full = verify_clock_sync(
        clock_sync_receipt,
        rank_ids,
        max_skew_us=max_skew_us,
        shortest_phase_us=eff_shortest_phase_us,
        strict_phase_bound=bool(strict_phase_bound or (shortest_phase_us is not None)),
        allow_unverified_skew=allow_unverified_skew,
        barrier_events_by_rank=barrier_by_rank,
        barrier_nvtx=barrier_nvtx,
        single_host=bool(single_host or single_host_sqlite is not None),
        rank_hosts=rank_hosts,
        rank_captures=rank_captures,
    )

    # 5. Aggregate rank-local summary (always computed accurately, zero fabrication on 0 denominators)
    n_ranks = len(rank_metrics)
    max_local_step_wall_ns = max((int(rm["step_wall_ns"]) for rm in rank_metrics), default=0)
    sum_step_wall_ns = sum(int(rm["step_wall_ns"]) for rm in rank_metrics)
    sum_comm_ns = sum(int(rm["comm_union_ns"]) for rm in rank_metrics)
    sum_comp_ns = sum(int(rm["compute_union_ns"]) for rm in rank_metrics)
    sum_ov_ns = sum(int(rm["overlap_ns"]) for rm in rank_metrics)
    sum_exp_c_ns = sum(int(rm["exposed_comm_ns"]) for rm in rank_metrics)

    summary_step_wall_ms = round(max_local_step_wall_ns / 1e6, 4) if max_local_step_wall_ns > 0 else None
    summary_comm_ms = round((sum_comm_ns / n_ranks) / 1e6, 4)
    summary_comp_ms = round((sum_comp_ns / n_ranks) / 1e6, 4)
    summary_ov_ms = round((sum_ov_ns / n_ranks) / 1e6, 4)
    summary_exp_c_ms = round((sum_exp_c_ns / n_ranks) / 1e6, 4)

    summary_overlap_pct = round(100.0 * sum_ov_ns / sum_comm_ns, 4) if sum_comm_ns > 0 else None
    if summary_overlap_pct is None:
        unavailable_fields.append("summary.comm_compute_overlap_pct")
    summary_exposed_comm_pct = round(100.0 * sum_exp_c_ns / sum_step_wall_ns, 4) if sum_step_wall_ns > 0 else None

    per_rank_host_sync_pcts = [
        float(rm["host_sync_exposed_pct"])
        for rm in rank_metrics
        if rm["host_sync_exposed_pct"] is not None
    ]
    summary_host_sync_pct = round(max(per_rank_host_sync_pcts), 4) if per_rank_host_sync_pcts else None

    # 6. Cross-rank global makespan & straggler attribution ONLY when clock sync is verified
    global_makespan_ms: float | None = None
    aligned_bounds_ms: list[float] | None = None
    straggler_imbalance_pct: float | None = None
    straggler_rank: str | None = None
    straggler_cause: str | None = None
    victim_ranks: list[str] = []

    if n_ranks >= 2 and clock_sync_full["verified"]:
        attr = _attribute_cross_rank_collectives(
            rank_metrics,
            per_rank_offset_us=clock_sync_full["per_rank_offset_us"],
            per_rank_eps_us=clock_sync_full["per_rank_uncertainty_us"],
            tolerance_us=float(clock_sync_full["tolerance_us"]),
            step_wall_ns=max_local_step_wall_ns,
        )
        if attr["causal_inversion"]:
            # Fail closed on causal inversion even if receipt appeared valid!
            clock_sync_full["verified"] = False
            clock_sync_full["code"] = "CAUSAL_INVERSION_DETECTED"
            clock_sync_full["reason"] = str(attr["causal_inversion_reason"])
            clock_sync_full["max_skew_us"] = attr["causal_inversion_us"]
            clock_sync_full["authorized_for_dossier"] = False
            clock_sync_full["exit_code"] = 0 if allow_unverified_skew else 2
        else:
            global_makespan_ms = attr["global_makespan_ms"]
            aligned_bounds_ms = attr["aligned_makespan_bounds_ms"]
            straggler_imbalance_pct = attr["straggler_imbalance_pct"]
            straggler_rank = attr["straggler_rank"]
            straggler_cause = attr["straggler_cause"]
            victim_ranks = list(attr["victim_ranks"])

    if n_ranks >= 2 and not clock_sync_full["verified"]:
        # Never fabricate cross-host global metrics when clock sync fails!
        global_makespan_ms = None
        aligned_bounds_ms = None
        straggler_imbalance_pct = None
        straggler_rank = None
        straggler_cause = None
        victim_ranks = []
        for fld in ("summary.global_makespan_ms", "summary.straggler_imbalance_pct", "summary.straggler_rank"):
            if fld not in unavailable_fields:
                unavailable_fields.append(fld)

    # 7. Deterministic Regime Classifier (exact priority order)
    if fabric_degraded_reasons:
        comm_regime = "ROCE_FABRIC_DEGRADED"
    elif n_ranks >= 2 and not clock_sync_full["verified"]:
        comm_regime = "UNVERIFIED"
    elif (
        clock_sync_full["verified"]
        and n_ranks >= 2
        and summary_exposed_comm_pct is not None
        and summary_exposed_comm_pct >= 10.0
        and straggler_imbalance_pct is not None
        and straggler_imbalance_pct >= 5.0
        and straggler_rank is not None
    ):
        comm_regime = "STRAGGLER_BOUND"
    elif (
        summary_exposed_comm_pct is not None
        and (
            summary_exposed_comm_pct >= 15.0
            or (
                summary_overlap_pct is not None
                and summary_overlap_pct < 50.0
                and summary_exposed_comm_pct >= 10.0
            )
        )
    ):
        comm_regime = "COMM_BOUND"
    elif summary_host_sync_pct is not None and summary_host_sync_pct >= 15.0:
        comm_regime = "HOST_SYNC_BOUND"
    else:
        comm_regime = "COMPUTE_OR_MEM_BOUND"

    clock_verified = bool(clock_sync_full["verified"])
    authorized_for_dossier = bool(clock_verified and not errors and comm_regime != "UNVERIFIED")
    if errors:
        ok_flag = False
        exit_code = 1
    elif not clock_verified:
        ok_flag = bool(allow_unverified_skew)
        exit_code = 0 if allow_unverified_skew else 2
    else:
        ok_flag = True
        exit_code = 0

    all_device_uuids = sorted({u for rm in rank_metrics for u in (rm.get("device_uuids") or [])})
    comm_diagnostics = _detect_comm_opt_diagnostics(rank_metrics)
    comm_diagnostics.extend(
        _detect_tp_and_transport_diagnostics(
            rank_metrics,
            straggler_imbalance_pct=straggler_imbalance_pct,
            topo_info=topo_obj,
            nccl_transport_info=nccl_transport_info,
            tp_size=tp_size,
            single_host_verified=bool(clock_sync_full.get("clock_sync_mode") == "single_host_monotonic"),
        )
    )
    global_makespan_ns_int = int(round(global_makespan_ms * 1e6)) if global_makespan_ms is not None else None
    pipeline_analysis, pp_diags = _analyze_pipeline_parallelism(
        rank_metrics,
        global_makespan_ns=global_makespan_ns_int,
        clock_verified=clock_verified,
        pp_size=pp_size,
        microbatches=microbatches,
    )
    comm_diagnostics.extend(pp_diags)
    expert_parallel_analysis, ep_diags = _analyze_expert_parallelism(
        rank_metrics,
        ep_size=ep_size,
    )
    comm_diagnostics.extend(ep_diags)
    clean_per_rank = [
        {k: v for k, v in rm.items() if not k.startswith("_")}
        for rm in rank_metrics
    ]
    eff_clock_mode = str(clock_sync_full.get("clock_sync_mode") or (clock_sync_full["method"] if clock_verified else "unverified"))

    result: dict[str, Any] = {
        "schema": COMM_ANALYSIS_SCHEMA,
        "ok": ok_flag,
        "authorized_for_dossier": authorized_for_dossier,
        "exit_code": exit_code,
        "ranks": n_ranks,
        "clock_sync_mode": eff_clock_mode,
        "clock_sync": {
            "verified": clock_verified,
            "method": clock_sync_full["method"],
            "clock_sync_mode": eff_clock_mode,
            "max_skew_us": clock_sync_full["max_skew_us"],
            "pairwise_bound_us": clock_sync_full["pairwise_bound_us"],
            "tolerance_us": clock_sync_full["tolerance_us"],
            "reason": clock_sync_full["reason"],
            "code": clock_sync_full["code"],
        },
        "summary": {
            "step_wall_ms": summary_step_wall_ms,
            "global_makespan_ms": global_makespan_ms,
            "aligned_makespan_bounds_ms": aligned_bounds_ms,
            "comm_union_ms": summary_comm_ms,
            "compute_union_ms": summary_comp_ms,
            "overlap_ms": summary_ov_ms,
            "comm_compute_overlap_pct": summary_overlap_pct,
            "exposed_comm_ms": summary_exp_c_ms,
            "exposed_comm_pct": summary_exposed_comm_pct,
            "host_sync_exposed_pct": summary_host_sync_pct,
            "straggler_imbalance_pct": straggler_imbalance_pct,
            "straggler_rank": straggler_rank,
            "straggler_cause": straggler_cause,
            "victim_ranks": victim_ranks,
        },
        "comm_regime": comm_regime,
        "fabric_degraded_reasons": fabric_degraded_reasons,
        "comm_diagnostics": comm_diagnostics,
        "per_rank": clean_per_rank,
        "device_uuids": all_device_uuids,
        "transform_hints": _build_comm_transform_hints(
            comm_regime,
            straggler_rank=straggler_rank,
            straggler_cause=straggler_cause,
            fabric_degraded_reasons=fabric_degraded_reasons,
            comm_diagnostics=comm_diagnostics,
        ),
        "unavailable_fields": sorted(set(unavailable_fields)),
        "errors": errors,
    }
    if pipeline_analysis is not None:
        result["pipeline_analysis"] = pipeline_analysis
    if expert_parallel_analysis is not None:
        result["expert_parallel_analysis"] = expert_parallel_analysis
    if nccl_transport_info is not None:
        result["nccl_transports"] = {
            "transport_status": nccl_transport_info.get("transport_status"),
            "tcp_fallback_detected": bool(nccl_transport_info.get("tcp_fallback_detected")),
            "shm_fallback_detected": bool(nccl_transport_info.get("shm_fallback_detected")),
            "nvls_detected": bool(nccl_transport_info.get("nvls_detected")),
            "local_transport_breakdown": nccl_transport_info.get("local_transport_breakdown"),
        }
    if len(all_device_uuids) == 1:
        result["device_uuid"] = all_device_uuids[0]

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
