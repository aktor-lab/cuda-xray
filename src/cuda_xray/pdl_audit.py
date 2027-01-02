"""Metadata-paired PDL (Programmatic Dependent Launch) producer/consumer GPU timeline overlap auditor.

Measures true metadata-paired producer/consumer GPU timeline overlap from Nsight Systems
`.sqlite` exports or structured JSON traces without touching any GPU (100% CPU-only).

Core invariants:
  - Never pair arbitrary adjacent launches across streams, contexts, or devices.
  - Pair only via explicit dependency metadata, CUDA graph execution metadata
    `(deviceId, contextId, streamId, graphId, correlationId, graphNodeId)`, or
    same-stream PDL launch metadata (`cuLaunchKernelEx` / `cudaLaunchKernelEx*` /
    `pdl_enabled` / QMD PDL markers / explicit producer+consumer filters) with no
    intervening synchronization event.
  - Exact overlap math: `max(0, min(endA, endB) - max(startA, startB))`, handling
    partial overlap, nested intervals (`A` inside `B` and `B` inside `A`), and
    disjoint `0 us` intervals accurately.
  - Zero observed overlap (`0 us`) is a valid `SERIALIZED` measurement (PDL permits
    overlap without guaranteeing it).
  - Fail closed to `INCONCLUSIVE` (exit 2) on missing, invalid, conflicting, or
    ambiguous timestamps or pairing metadata.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Any, Mapping, Sequence
from urllib.parse import quote

from .analyzer import demangle_short_name

PDL_AUDIT_SCHEMA = "cuda-xray-pdl-audit/1"

VERDICT_OVERLAPPED = "OVERLAPPED"
VERDICT_SERIALIZED = "SERIALIZED"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"

_PDL_LAUNCH_API_RE = re.compile(r"^(?:cuLaunchKernelEx|cudaLaunchKernelEx)", re.IGNORECASE)
_MAX_DETAIL_PAIRS = 200
_MAX_INCONCLUSIVE_DETAILS = 100


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s and re.fullmatch(r"-?\d+", s):
            return int(s)
    return None


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def _opt_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "y"):
            return True
        if low in ("false", "0", "no", "n"):
            return False
    return None


def _compile_optional_regex(pattern: str | None, label: str) -> re.Pattern[str] | None:
    if pattern is None or not str(pattern).strip():
        return None
    try:
        return re.compile(str(pattern), re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"Invalid {label} regex {pattern!r}: {exc}") from exc


def _extract_timestamps_ns(
    raw: Mapping[str, Any],
    *,
    default_unit: str | None = None,
) -> tuple[float | None, float | None, str | None]:
    """Extract `(start_ns, end_ns, error_code)` fail-closed from a launch record."""
    has_ns = ("start_ns" in raw) or ("end_ns" in raw)
    has_us = ("start_us" in raw) or ("end_us" in raw)
    has_bare = ("start" in raw) or ("end" in raw)

    s_ns: float | None = None
    e_ns: float | None = None

    if has_ns:
        raw_s = raw.get("start_ns")
        raw_e = raw.get("end_ns")
        if not (_is_finite_number(raw_s) and _is_finite_number(raw_e)):
            return None, None, "MISSING_OR_INVALID_TIMESTAMPS"
        s_ns, e_ns = float(raw_s), float(raw_e)

    if has_us:
        raw_su = raw.get("start_us")
        raw_eu = raw.get("end_us")
        if not (_is_finite_number(raw_su) and _is_finite_number(raw_eu)):
            return None, None, "MISSING_OR_INVALID_TIMESTAMPS"
        su_ns, eu_ns = float(raw_su) * 1000.0, float(raw_eu) * 1000.0
        if s_ns is not None and e_ns is not None:
            if abs(su_ns - s_ns) > 1.0 or abs(eu_ns - e_ns) > 1.0:
                return None, None, "CONFLICTING_TIMESTAMPS"
        else:
            s_ns, e_ns = su_ns, eu_ns

    if not has_ns and not has_us and has_bare:
        unit = str(raw.get("timestamp_unit") or default_unit or "").strip().lower()
        if unit not in ("ns", "us"):
            return None, None, "AMBIGUOUS_TIMESTAMP_UNITS"
        raw_sb = raw.get("start")
        raw_eb = raw.get("end")
        if not (_is_finite_number(raw_sb) and _is_finite_number(raw_eb)):
            return None, None, "MISSING_OR_INVALID_TIMESTAMPS"
        scale = 1.0 if unit == "ns" else 1000.0
        s_ns, e_ns = float(raw_sb) * scale, float(raw_eb) * scale

    if s_ns is None or e_ns is None:
        return None, None, "MISSING_OR_INVALID_TIMESTAMPS"
    if e_ns < s_ns:
        return None, None, "INVERTED_TIMESTAMP_INTERVAL"
    if e_ns == s_ns:
        return None, None, "ZERO_DURATION_TIMESTAMP"
    return s_ns, e_ns, None


def _normalize_launch_record(
    raw: Mapping[str, Any],
    idx: int,
    *,
    default_unit: str | None = None,
) -> dict[str, Any]:
    """Normalize a kernel launch record from SQLite or JSON."""
    s_ns, e_ns, ts_err = _extract_timestamps_ns(raw, default_unit=default_unit)

    mangled = _opt_str(raw.get("mangled_name") or raw.get("mangledName"))
    demangled = _opt_str(raw.get("demangled_name") or raw.get("demangledName"))
    short_raw = _opt_str(
        raw.get("short_name")
        or raw.get("shortName")
        or raw.get("kernel")
        or raw.get("name")
    )
    name = demangled or mangled or short_raw or f"<kernel_{idx}>"
    short_name = short_raw or demangle_short_name(name)

    rec_id = _opt_str(
        raw.get("id")
        if raw.get("id") is not None
        else (
            raw.get("launch_id")
            if raw.get("launch_id") is not None
            else raw.get("event_id")
        )
    )
    device_id = _opt_int(raw.get("device_id") if "device_id" in raw else raw.get("deviceId"))
    context_id = _opt_int(raw.get("context_id") if "context_id" in raw else raw.get("contextId"))
    stream_id = _opt_int(raw.get("stream_id") if "stream_id" in raw else raw.get("streamId"))
    correlation_id = _opt_int(
        raw.get("correlation_id") if "correlation_id" in raw else raw.get("correlationId")
    )
    graph_id = _opt_int(raw.get("graph_id") if "graph_id" in raw else raw.get("graphId"))
    if graph_id == 0:
        graph_id = None
    graph_node_id = _opt_int(
        raw.get("graph_node_id") if "graph_node_id" in raw else raw.get("graphNodeId")
    )
    if graph_node_id == 0 and graph_id is None:
        graph_node_id = None

    launch_api = _opt_str(raw.get("launch_api") or raw.get("runtime_api"))
    pdl_enabled = _opt_bool(
        raw.get("pdl_enabled") if "pdl_enabled" in raw else raw.get("pdlEnabled")
    )
    qmd_preexit = _opt_int(
        raw.get("qmd_preexit_done") if "qmd_preexit_done" in raw else raw.get("qmdPreexitDone")
    )
    qmd_bulk = _opt_int(
        raw.get("qmd_bulk_release_done")
        if "qmd_bulk_release_done" in raw
        else raw.get("qmdBulkReleaseDone")
    )
    qmd_last = _opt_int(
        raw.get("qmd_last_cta_done")
        if "qmd_last_cta_done" in raw
        else raw.get("qmdLastCtaDone")
    )
    has_qmd_pdl = bool((qmd_preexit and qmd_preexit > 0) or (qmd_bulk and qmd_bulk > 0))
    has_pdl_launch_api = bool(launch_api and _PDL_LAUNCH_API_RE.search(launch_api))

    rt_start = raw.get("runtime_start_ns")
    rt_start_ns = float(rt_start) if _is_finite_number(rt_start) else None

    depends_on_raw = raw.get("depends_on") if "depends_on" in raw else raw.get("producer_id")
    if depends_on_raw is None and "pdl_producer_id" in raw:
        depends_on_raw = raw.get("pdl_producer_id")
    depends_on: list[str] = []
    if isinstance(depends_on_raw, (list, tuple)):
        depends_on = [str(x).strip() for x in depends_on_raw if x is not None and str(x).strip()]
    elif depends_on_raw is not None and str(depends_on_raw).strip():
        depends_on = [str(depends_on_raw).strip()]

    return {
        "index": idx,
        "id": rec_id,
        "name": name,
        "short_name": short_name,
        "mangled_name": mangled,
        "demangled_name": demangled,
        "start_ns": s_ns,
        "end_ns": e_ns,
        "timestamp_error": ts_err,
        "device_id": device_id,
        "context_id": context_id,
        "stream_id": stream_id,
        "correlation_id": correlation_id,
        "graph_id": graph_id,
        "graph_node_id": graph_node_id,
        "launch_api": launch_api,
        "pdl_enabled": pdl_enabled,
        "has_pdl_launch_api": has_pdl_launch_api,
        "has_qmd_pdl": has_qmd_pdl,
        "qmd_preexit_done": qmd_preexit,
        "qmd_bulk_release_done": qmd_bulk,
        "qmd_last_cta_done": qmd_last,
        "runtime_start_ns": rt_start_ns,
        "depends_on": depends_on,
        "pair_id": _opt_str(raw.get("pair_id") or raw.get("pdl_pair_id")),
        "role": _opt_str(raw.get("role")),
        "ambiguous": bool(_opt_bool(raw.get("ambiguous")) or _opt_bool(raw.get("metadata_ambiguous"))),
    }


def _name_matches(rec: Mapping[str, Any], rx: re.Pattern[str] | None) -> bool:
    if rx is None:
        return True
    for key in ("short_name", "name", "demangled_name", "mangled_name"):
        val = rec.get(key)
        if val and rx.search(str(val)):
            return True
    return False


def _evaluate_pair(
    producer: Mapping[str, Any],
    consumer: Mapping[str, Any],
    *,
    pairing_source: str,
    pair_id: str | None = None,
    require_same_stream: bool = True,
) -> dict[str, Any]:
    """Compute exact overlap metrics and verdict for one metadata-paired `(producer, consumer)`."""
    base: dict[str, Any] = {
        "pair_id": pair_id,
        "pairing_status": "paired",
        "pairing_source": pairing_source,
        "producer": {
            "id": producer.get("id"),
            "index": producer.get("index"),
            "name": producer.get("name"),
            "short_name": producer.get("short_name"),
            "device_id": producer.get("device_id"),
            "context_id": producer.get("context_id"),
            "stream_id": producer.get("stream_id"),
            "graph_id": producer.get("graph_id"),
            "graph_node_id": producer.get("graph_node_id"),
            "correlation_id": producer.get("correlation_id"),
            "launch_api": producer.get("launch_api"),
            "start_ns": producer.get("start_ns"),
            "end_ns": producer.get("end_ns"),
            "duration_us": (
                round((producer["end_ns"] - producer["start_ns"]) / 1000.0, 6)
                if producer.get("start_ns") is not None and producer.get("end_ns") is not None
                else None
            ),
        },
        "consumer": {
            "id": consumer.get("id"),
            "index": consumer.get("index"),
            "name": consumer.get("name"),
            "short_name": consumer.get("short_name"),
            "device_id": consumer.get("device_id"),
            "context_id": consumer.get("context_id"),
            "stream_id": consumer.get("stream_id"),
            "graph_id": consumer.get("graph_id"),
            "graph_node_id": consumer.get("graph_node_id"),
            "correlation_id": consumer.get("correlation_id"),
            "launch_api": consumer.get("launch_api"),
            "start_ns": consumer.get("start_ns"),
            "end_ns": consumer.get("end_ns"),
            "duration_us": (
                round((consumer["end_ns"] - consumer["start_ns"]) / 1000.0, 6)
                if consumer.get("start_ns") is not None and consumer.get("end_ns") is not None
                else None
            ),
        },
        "overlap_ns": None,
        "overlap_us": None,
        "overlap_pct": None,
        "overlap_pct_of_producer": None,
        "overlap_pct_of_consumer": None,
        "gap_us": None,
        "nested": None,
        "verdict": VERDICT_INCONCLUSIVE,
        "reason": None,
    }

    if producer.get("ambiguous") or consumer.get("ambiguous"):
        base["pairing_status"] = "unknown"
        base["reason"] = "AMBIGUOUS_PAIRING_METADATA"
        return base

    # Validate pairing metadata compatibility
    dev_a, dev_b = producer.get("device_id"), consumer.get("device_id")
    str_a, str_b = producer.get("stream_id"), consumer.get("stream_id")
    ctx_a, ctx_b = producer.get("context_id"), consumer.get("context_id")
    if dev_a is None or dev_b is None or str_a is None or str_b is None:
        base["pairing_status"] = "unknown"
        base["reason"] = "MISSING_PAIRING_METADATA"
        return base
    if dev_a != dev_b:
        base["pairing_status"] = "unknown"
        base["reason"] = "CROSS_DEVICE_PAIR_INVALID"
        return base
    if ctx_a is not None and ctx_b is not None and ctx_a != ctx_b:
        base["pairing_status"] = "unknown"
        base["reason"] = "CROSS_CONTEXT_PAIR_INVALID"
        return base
    if require_same_stream and str_a != str_b:
        base["pairing_status"] = "unknown"
        base["reason"] = "CROSS_STREAM_PAIR_INVALID"
        return base

    # Validate timestamps fail-closed
    if producer.get("timestamp_error"):
        base["reason"] = f"PRODUCER_{producer['timestamp_error']}"
        return base
    if consumer.get("timestamp_error"):
        base["reason"] = f"CONSUMER_{consumer['timestamp_error']}"
        return base

    start_a = float(producer["start_ns"])
    end_a = float(producer["end_ns"])
    start_b = float(consumer["start_ns"])
    end_b = float(consumer["end_ns"])

    overlap_ns = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    dur_a_ns = end_a - start_a
    dur_b_ns = end_b - start_b
    min_dur_ns = min(dur_a_ns, dur_b_ns)

    overlap_us = overlap_ns / 1000.0
    overlap_pct_prod = (overlap_ns / dur_a_ns) * 100.0
    overlap_pct_cons = (overlap_ns / dur_b_ns) * 100.0
    overlap_pct_shorter = (overlap_ns / min_dur_ns) * 100.0
    gap_us = (start_b - end_a) / 1000.0
    nested = (start_b >= start_a and end_b <= end_a) or (start_a >= start_b and end_a <= end_b)

    base["overlap_ns"] = round(overlap_ns, 3)
    base["overlap_us"] = round(overlap_us, 6)
    base["overlap_pct"] = round(overlap_pct_shorter, 4)
    base["overlap_pct_of_producer"] = round(overlap_pct_prod, 4)
    base["overlap_pct_of_consumer"] = round(overlap_pct_cons, 4)
    base["gap_us"] = round(gap_us, 6)
    base["nested"] = bool(nested)
    base["verdict"] = VERDICT_OVERLAPPED if overlap_ns > 0.0 else VERDICT_SERIALIZED
    base["reason"] = None
    return base


def _make_unknown_pair(
    *,
    pairing_source: str,
    reason: str,
    message: str,
    pair_id: str | None = None,
    producer_ref: Any = None,
    consumer_ref: Any = None,
) -> dict[str, Any]:
    return {
        "pair_id": pair_id,
        "pairing_status": "unknown",
        "pairing_source": pairing_source,
        "producer": producer_ref if isinstance(producer_ref, Mapping) else {"ref": producer_ref},
        "consumer": consumer_ref if isinstance(consumer_ref, Mapping) else {"ref": consumer_ref},
        "overlap_ns": None,
        "overlap_us": None,
        "overlap_pct": None,
        "overlap_pct_of_producer": None,
        "overlap_pct_of_consumer": None,
        "gap_us": None,
        "nested": None,
        "verdict": VERDICT_INCONCLUSIVE,
        "reason": reason,
        "message": message,
    }


def _has_intervening_sync(
    prod: Mapping[str, Any],
    cons: Mapping[str, Any],
    sync_intervals_by_stream: Mapping[tuple[int, int], list[tuple[float, float]]],
) -> bool:
    """Return True if a stream synchronization sits strictly between producer and consumer."""
    dev = prod.get("device_id")
    stream = prod.get("stream_id")
    if dev is None or stream is None:
        return False
    syncs = sync_intervals_by_stream.get((int(dev), int(stream)))
    if not syncs:
        return False
    p_end = prod.get("end_ns")
    c_start = cons.get("start_ns")
    if p_end is None or c_start is None or c_start <= p_end:
        return False
    # Only a sync event starting after producer starts and finishing before/at consumer start
    # separates them into non-dependent execution segments.
    p_start = prod.get("start_ns")
    for s0, s1 in syncs:
        if p_start is not None and s0 >= p_start and s0 <= c_start and s1 <= c_start:
            if s1 >= p_end or s0 >= p_end:
                return True
    return False


def audit_pdl_records(
    records: Sequence[Mapping[str, Any]],
    *,
    dependencies: Sequence[Mapping[str, Any]] | None = None,
    pdl_pairs: Sequence[Mapping[str, Any]] | None = None,
    synchronizations: Sequence[Mapping[str, Any]] | None = None,
    default_timestamp_unit: str | None = None,
    producer_regex: str | None = None,
    consumer_regex: str | None = None,
    input_kind: str = "records",
    input_path: str | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit metadata-paired PDL producer/consumer timeline overlap on normalized records."""
    prod_rx = _compile_optional_regex(producer_regex, "--pdl-producer")
    cons_rx = _compile_optional_regex(consumer_regex, "--pdl-consumer")

    norm_records = [
        _normalize_launch_record(r, i, default_unit=default_timestamp_unit)
        for i, r in enumerate(records)
        if isinstance(r, Mapping)
    ]

    # Index stream synchronization intervals
    sync_by_stream: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for sraw in synchronizations or ():
        if not isinstance(sraw, Mapping):
            continue
        sdev = _opt_int(sraw.get("device_id") if "device_id" in sraw else sraw.get("deviceId"))
        sstr = _opt_int(sraw.get("stream_id") if "stream_id" in sraw else sraw.get("streamId"))
        s0, s1, serr = _extract_timestamps_ns(sraw, default_unit=default_timestamp_unit)
        if sdev is not None and sstr is not None and serr is None and s0 is not None and s1 is not None:
            sync_by_stream[(sdev, sstr)].append((s0, s1))

    evaluated_pairs: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    unrelated_ignored_count = 0
    pairing_modes_used: set[str] = set()

    # Path 0: Pre-paired JSON `pdl_pairs`
    if pdl_pairs:
        pairing_modes_used.add("explicit_pdl_pairs")
        for pidx, entry in enumerate(pdl_pairs):
            if not isinstance(entry, Mapping):
                evaluated_pairs.append(
                    _make_unknown_pair(
                        pairing_source="explicit_pdl_pairs",
                        reason="MALFORMED_PAIR_ENTRY",
                        message=f"Pair entry {pidx} is not an object.",
                    )
                )
                continue
            pid = _opt_str(entry.get("pair_id") or entry.get("id")) or f"pair_{pidx}"
            if _opt_bool(entry.get("ambiguous")) or _opt_bool(entry.get("metadata_ambiguous")):
                evaluated_pairs.append(
                    _make_unknown_pair(
                        pairing_source="explicit_pdl_pairs",
                        reason="AMBIGUOUS_PAIRING",
                        message=f"Pair {pid} explicitly marked ambiguous.",
                        pair_id=pid,
                    )
                )
                continue
            praw = entry.get("producer")
            craw = entry.get("consumer")
            if not isinstance(praw, Mapping) or not isinstance(craw, Mapping):
                evaluated_pairs.append(
                    _make_unknown_pair(
                        pairing_source="explicit_pdl_pairs",
                        reason="MISSING_PAIR_ENDPOINT",
                        message=f"Pair {pid} is missing producer or consumer object.",
                        pair_id=pid,
                        producer_ref=praw,
                        consumer_ref=craw,
                    )
                )
                continue
            unit = _opt_str(entry.get("timestamp_unit")) or default_timestamp_unit
            p_rec = _normalize_launch_record(praw, pidx * 2, default_unit=unit)
            c_rec = _normalize_launch_record(craw, pidx * 2 + 1, default_unit=unit)
            if not (_name_matches(p_rec, prod_rx) and _name_matches(c_rec, cons_rx)):
                unrelated_ignored_count += 1
                continue
            evaluated_pairs.append(
                _evaluate_pair(p_rec, c_rec, pairing_source="explicit_pdl_pairs", pair_id=pid)
            )

    # Check for explicit dependencies via `dependencies`, `depends_on`, or `pair_id` + `role`
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_graph_node: dict[tuple[int | None, int], list[dict[str, Any]]] = defaultdict(list)
    by_node_only: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_corr: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_pair_id: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in norm_records:
        if rec["id"] is not None:
            by_id[rec["id"]].append(rec)
        if rec["graph_node_id"] is not None:
            by_graph_node[(rec["graph_id"], rec["graph_node_id"])].append(rec)
            by_node_only[rec["graph_node_id"]].append(rec)
        if rec["correlation_id"] is not None:
            by_corr[rec["correlation_id"]].append(rec)
        if rec["pair_id"] is not None:
            by_pair_id[rec["pair_id"]].append(rec)

    has_inline_deps = any(rec["depends_on"] for rec in norm_records)
    has_pair_id_groups = bool(by_pair_id)
    has_explicit_deps = bool(dependencies) or has_inline_deps or has_pair_id_groups

    def _resolve_ref(
        ref_id: Any,
        *,
        graph_id: int | None = None,
        node_id: int | None = None,
        corr_id: int | None = None,
    ) -> list[dict[str, Any]]:
        if ref_id is not None:
            sref = str(ref_id).strip()
            if sref in by_id:
                return list(by_id[sref])
        if node_id is not None:
            if graph_id is not None:
                cands = list(by_graph_node.get((graph_id, node_id), ()))
                if corr_id is not None:
                    cands = [c for c in cands if c.get("correlation_id") == corr_id]
                return cands
            cands = list(by_node_only.get(node_id, ()))
            if corr_id is not None:
                cands = [c for c in cands if c.get("correlation_id") == corr_id]
            return cands
        if corr_id is not None:
            return list(by_corr.get(corr_id, ()))
        return []

    if has_explicit_deps:
        # 1a. Explicit dependency edge list (JSON dependencies/edges or SQLite dependency tables)
        if dependencies:
            pairing_modes_used.add("explicit_dependency")
            for eidx, edge in enumerate(dependencies):
                if not isinstance(edge, Mapping):
                    evaluated_pairs.append(
                        _make_unknown_pair(
                            pairing_source="explicit_dependency",
                            reason="MALFORMED_DEPENDENCY_EDGE",
                            message=f"Dependency edge {eidx} is not an object.",
                        )
                    )
                    continue
                eid = _opt_str(edge.get("pair_id") or edge.get("id")) or f"edge_{eidx}"
                if _opt_bool(edge.get("ambiguous")) or _opt_bool(edge.get("metadata_ambiguous")):
                    evaluated_pairs.append(
                        _make_unknown_pair(
                            pairing_source="explicit_dependency",
                            reason="AMBIGUOUS_PAIRING",
                            message=f"Dependency edge {eid} is marked ambiguous.",
                            pair_id=eid,
                        )
                    )
                    continue
                edge_gid = _opt_int(edge.get("graph_id") if "graph_id" in edge else edge.get("graphId"))
                edge_corr = _opt_int(
                    edge.get("correlation_id") if "correlation_id" in edge else edge.get("correlationId")
                )
                p_ref = (
                    edge.get("producer_id")
                    if "producer_id" in edge
                    else (
                        edge.get("from_id")
                        if "from_id" in edge
                        else edge.get("producer")
                    )
                )
                c_ref = (
                    edge.get("consumer_id")
                    if "consumer_id" in edge
                    else (
                        edge.get("to_id")
                        if "to_id" in edge
                        else edge.get("consumer")
                    )
                )
                p_nid = _opt_int(
                    edge.get("producer_graph_node_id")
                    if "producer_graph_node_id" in edge
                    else (
                        edge.get("from_node_id")
                        if "from_node_id" in edge
                        else (
                            edge.get("fromGraphNodeId")
                            if "fromGraphNodeId" in edge
                            else edge.get("srcNodeId")
                        )
                    )
                )
                c_nid = _opt_int(
                    edge.get("consumer_graph_node_id")
                    if "consumer_graph_node_id" in edge
                    else (
                        edge.get("to_node_id")
                        if "to_node_id" in edge
                        else (
                            edge.get("toGraphNodeId")
                            if "toGraphNodeId" in edge
                            else edge.get("dstNodeId")
                        )
                    )
                )
                p_corr = _opt_int(
                    edge.get("producer_correlation_id")
                    if "producer_correlation_id" in edge
                    else edge.get("producerCorrelationId")
                )
                c_corr = _opt_int(
                    edge.get("consumer_correlation_id")
                    if "consumer_correlation_id" in edge
                    else edge.get("consumerCorrelationId")
                )

                p_cands = _resolve_ref(
                    p_ref,
                    graph_id=edge_gid,
                    node_id=p_nid,
                    corr_id=p_corr if p_corr is not None else edge_corr,
                )
                c_cands = _resolve_ref(
                    c_ref,
                    graph_id=edge_gid,
                    node_id=c_nid,
                    corr_id=c_corr if c_corr is not None else edge_corr,
                )

                # If graph node edge applies across multiple graph executions (each with unique correlationId),
                # pair per (device_id, context_id, stream_id, graph_id, correlation_id) execution!
                if p_nid is not None and c_nid is not None and (len(p_cands) > 1 or len(c_cands) > 1):
                    p_by_exec: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
                    c_by_exec: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
                    for pc in p_cands:
                        p_by_exec[(pc["device_id"], pc["context_id"], pc["stream_id"], pc["graph_id"], pc["correlation_id"])].append(pc)
                    for cc in c_cands:
                        c_by_exec[(cc["device_id"], cc["context_id"], cc["stream_id"], cc["graph_id"], cc["correlation_id"])].append(cc)
                    all_exec_keys = sorted(set(p_by_exec) | set(c_by_exec), key=lambda k: tuple(-1 if x is None else int(x) for x in k))
                    for ekey in all_exec_keys:
                        pl = p_by_exec.get(ekey, [])
                        cl = c_by_exec.get(ekey, [])
                        if len(pl) == 1 and len(cl) == 1:
                            if not (_name_matches(pl[0], prod_rx) and _name_matches(cl[0], cons_rx)):
                                unrelated_ignored_count += 1
                                continue
                            evaluated_pairs.append(
                                _evaluate_pair(pl[0], cl[0], pairing_source="explicit_dependency", pair_id=eid)
                            )
                        else:
                            evaluated_pairs.append(
                                _make_unknown_pair(
                                    pairing_source="explicit_dependency",
                                    reason="AMBIGUOUS_PAIRING" if (len(pl) > 1 or len(cl) > 1) else "MISSING_PAIR_ENDPOINT",
                                    message=(
                                        f"Graph dependency {eid} execution {ekey} resolved "
                                        f"{len(pl)} producer(s) and {len(cl)} consumer(s)."
                                    ),
                                    pair_id=eid,
                                    producer_ref=p_nid,
                                    consumer_ref=c_nid,
                                )
                            )
                    continue

                if len(p_cands) == 0 or len(c_cands) == 0:
                    evaluated_pairs.append(
                        _make_unknown_pair(
                            pairing_source="explicit_dependency",
                            reason="MISSING_PAIR_ENDPOINT",
                            message=(
                                f"Dependency {eid} could not resolve endpoints "
                                f"(producers={len(p_cands)}, consumers={len(c_cands)})."
                            ),
                            pair_id=eid,
                            producer_ref=p_ref if p_ref is not None else p_nid,
                            consumer_ref=c_ref if c_ref is not None else c_nid,
                        )
                    )
                    continue
                if len(p_cands) > 1 or len(c_cands) > 1:
                    evaluated_pairs.append(
                        _make_unknown_pair(
                            pairing_source="explicit_dependency",
                            reason="AMBIGUOUS_PAIRING",
                            message=(
                                f"Dependency {eid} ambiguously matched "
                                f"{len(p_cands)} producer(s) and {len(c_cands)} consumer(s)."
                            ),
                            pair_id=eid,
                            producer_ref=p_ref if p_ref is not None else p_nid,
                            consumer_ref=c_ref if c_ref is not None else c_nid,
                        )
                    )
                    continue
                p_rec, c_rec = p_cands[0], c_cands[0]
                if not (_name_matches(p_rec, prod_rx) and _name_matches(c_rec, cons_rx)):
                    unrelated_ignored_count += 1
                    continue
                evaluated_pairs.append(
                    _evaluate_pair(p_rec, c_rec, pairing_source="explicit_dependency", pair_id=eid)
                )

        # 1b. Inline `depends_on` / `producer_id` links on launch records
        if has_inline_deps:
            pairing_modes_used.add("inline_depends_on")
            for c_rec in norm_records:
                for dep_id in c_rec["depends_on"]:
                    p_cands = by_id.get(dep_id, [])
                    if len(p_cands) == 0:
                        evaluated_pairs.append(
                            _make_unknown_pair(
                                pairing_source="inline_depends_on",
                                reason="MISSING_PAIR_ENDPOINT",
                                message=f"Launch {c_rec['id'] or c_rec['index']} depends_on unknown id {dep_id!r}.",
                                producer_ref=dep_id,
                                consumer_ref=c_rec["id"] or c_rec["index"],
                            )
                        )
                    elif len(p_cands) > 1:
                        evaluated_pairs.append(
                            _make_unknown_pair(
                                pairing_source="inline_depends_on",
                                reason="AMBIGUOUS_PAIRING",
                                message=f"Launch {c_rec['id'] or c_rec['index']} depends_on ambiguous id {dep_id!r} ({len(p_cands)} matches).",
                                producer_ref=dep_id,
                                consumer_ref=c_rec["id"] or c_rec["index"],
                            )
                        )
                    else:
                        p_rec = p_cands[0]
                        if not (_name_matches(p_rec, prod_rx) and _name_matches(c_rec, cons_rx)):
                            unrelated_ignored_count += 1
                            continue
                        evaluated_pairs.append(
                            _evaluate_pair(p_rec, c_rec, pairing_source="inline_depends_on")
                        )

        # 1c. Shared `pair_id` + `role` (`producer`/`consumer`) on launch records
        if has_pair_id_groups:
            pairing_modes_used.add("pair_id_role")
            for pid, members in sorted(by_pair_id.items()):
                prods = [m for m in members if (m.get("role") or "").lower() == "producer"]
                conss = [m for m in members if (m.get("role") or "").lower() == "consumer"]
                if len(prods) != 1 or len(conss) != 1 or len(members) != 2:
                    evaluated_pairs.append(
                        _make_unknown_pair(
                            pairing_source="pair_id_role",
                            reason="AMBIGUOUS_PAIRING" if len(members) > 2 else "MISSING_PAIR_ENDPOINT",
                            message=(
                                f"pair_id={pid!r} requires exactly 1 producer and 1 consumer "
                                f"(got {len(prods)} producer, {len(conss)} consumer, {len(members)} total)."
                            ),
                            pair_id=pid,
                        )
                    )
                    continue
                if not (_name_matches(prods[0], prod_rx) and _name_matches(conss[0], cons_rx)):
                    unrelated_ignored_count += 1
                    continue
                evaluated_pairs.append(
                    _evaluate_pair(prods[0], conss[0], pairing_source="pair_id_role", pair_id=pid)
                )

    elif not pdl_pairs:
        # Path 2 & Path 3: Trace metadata pairing (CUDA graph execution instances & same-stream PDL launches)
        # First fail closed on any launch claiming PDL or graph execution while missing required metadata.
        graph_groups: dict[tuple[int, int | None, int, int, int], list[dict[str, Any]]] = defaultdict(list)
        eager_groups: dict[tuple[int, int | None, int], list[dict[str, Any]]] = defaultdict(list)

        for rec in norm_records:
            is_graph = rec["graph_id"] is not None or (
                rec["launch_api"] is not None and "graph" in rec["launch_api"].lower()
            )
            claims_pdl = bool(
                rec["pdl_enabled"] is True
                or rec["has_pdl_launch_api"]
                or rec["has_qmd_pdl"]
            )
            if rec["ambiguous"]:
                evaluated_pairs.append(
                    _make_unknown_pair(
                        pairing_source="trace_metadata",
                        reason="AMBIGUOUS_PAIRING_METADATA",
                        message=f"Launch {rec['short_name']} (index={rec['index']}) has ambiguous metadata.",
                        producer_ref=rec["short_name"],
                    )
                )
                continue

            if is_graph:
                if (
                    rec["device_id"] is None
                    or rec["stream_id"] is None
                    or rec["graph_id"] is None
                    or rec["graph_node_id"] is None
                    or rec["correlation_id"] is None
                ):
                    evaluated_pairs.append(
                        _make_unknown_pair(
                            pairing_source="graph_metadata",
                            reason="MISSING_GRAPH_PAIRING_METADATA",
                            message=(
                                f"Graph launch {rec['short_name']} (index={rec['index']}) is missing "
                                "required deviceId/streamId/graphId/graphNodeId/correlationId metadata."
                            ),
                            producer_ref=rec["short_name"],
                        )
                    )
                    continue
                gkey = (
                    rec["device_id"],
                    rec["context_id"],
                    rec["stream_id"],
                    rec["graph_id"],
                    rec["correlation_id"],
                )
                graph_groups[gkey].append(rec)
            else:
                if rec["device_id"] is None or rec["stream_id"] is None:
                    if claims_pdl or prod_rx is not None or cons_rx is not None:
                        evaluated_pairs.append(
                            _make_unknown_pair(
                                pairing_source="stream_pdl_metadata",
                                reason="MISSING_STREAM_PAIRING_METADATA",
                                message=(
                                    f"Launch {rec['short_name']} (index={rec['index']}) is missing "
                                    "required deviceId/streamId metadata for PDL pairing."
                                ),
                                producer_ref=rec["short_name"],
                            )
                        )
                    else:
                        # Even without PDL flags, missing device/stream metadata makes trace pairing ambiguous
                        evaluated_pairs.append(
                            _make_unknown_pair(
                                pairing_source="stream_pdl_metadata",
                                reason="MISSING_STREAM_PAIRING_METADATA",
                                message=(
                                    f"Launch {rec['short_name']} (index={rec['index']}) is missing "
                                    "required deviceId/streamId metadata."
                                ),
                                producer_ref=rec["short_name"],
                            )
                        )
                    continue
                ekey = (rec["device_id"], rec["context_id"], rec["stream_id"])
                eager_groups[ekey].append(rec)

        # Path 2: Pair consecutive nodes inside each graph execution on the same stream
        if graph_groups:
            pairing_modes_used.add("graph_execution_metadata")
        for gkey, members in sorted(graph_groups.items()):
            # Fail closed if duplicate graphNodeId within the same graph execution instance
            node_counts: dict[int, int] = defaultdict(int)
            for m in members:
                node_counts[int(m["graph_node_id"])] += 1
            dups = [nid for nid, cnt in node_counts.items() if cnt > 1]
            if dups:
                evaluated_pairs.append(
                    _make_unknown_pair(
                        pairing_source="graph_execution_metadata",
                        reason="AMBIGUOUS_GRAPH_NODE_ID",
                        message=(
                            f"Graph execution {gkey} has duplicate graphNodeId(s) {sorted(dups)}; "
                            "cannot establish unambiguous producer/consumer order."
                        ),
                    )
                )
                continue
            ordered = sorted(members, key=lambda r: int(r["graph_node_id"]))
            for i in range(len(ordered) - 1):
                prod = ordered[i]
                cons = ordered[i + 1]
                if _has_intervening_sync(prod, cons, sync_by_stream):
                    unrelated_ignored_count += 1
                    continue
                if prod_rx is not None or cons_rx is not None:
                    if not (_name_matches(prod, prod_rx) and _name_matches(cons, cons_rx)):
                        unrelated_ignored_count += 1
                        continue
                else:
                    # Without regex filters, pair graph nodes that are adjacent captured nodes
                    # (`graphNodeId` consecutive or explicitly tagged `pdl_enabled`/`has_qmd_pdl`).
                    is_adj_node = (int(cons["graph_node_id"]) - int(prod["graph_node_id"])) == 1
                    has_pdl_hint = bool(
                        prod["pdl_enabled"] is True
                        or cons["pdl_enabled"] is True
                        or prod["has_qmd_pdl"]
                        or cons["has_qmd_pdl"]
                    )
                    if not (is_adj_node or has_pdl_hint):
                        unrelated_ignored_count += 1
                        continue
                evaluated_pairs.append(
                    _evaluate_pair(prod, cons, pairing_source="graph_execution_metadata")
                )

        # Path 3: Pair same-stream eager launches with explicit PDL launch metadata
        # (`cuLaunchKernelEx`/`cudaLaunchKernelEx*`/`pdl_enabled`/QMD or explicit producer+consumer regex).
        for ekey, members in sorted(eager_groups.items()):
            # Check if any launch on this stream is a PDL candidate or matches user filter
            has_candidate = any(
                m["pdl_enabled"] is True
                or m["has_pdl_launch_api"]
                or m["has_qmd_pdl"]
                or (prod_rx is not None and _name_matches(m, prod_rx))
                or (cons_rx is not None and _name_matches(m, cons_rx))
                for m in members
            )
            if not has_candidate:
                unrelated_ignored_count += max(0, len(members) - 1)
                continue

            # Require deterministic submission ordering (`correlation_id` or `runtime_start_ns`)
            missing_order = [
                m for m in members if m["correlation_id"] is None and m["runtime_start_ns"] is None
            ]
            if missing_order:
                evaluated_pairs.append(
                    _make_unknown_pair(
                        pairing_source="stream_pdl_metadata",
                        reason="MISSING_SUBMISSION_ORDER_METADATA",
                        message=(
                            f"Stream {ekey} has {len(missing_order)} eager launch(es) missing "
                            "correlationId/runtime_start_ns; cannot prove producer/consumer order."
                        ),
                    )
                )
                continue

            # Check duplicate correlationId among non-graph launches on the same stream
            corr_counts: dict[int, int] = defaultdict(int)
            for m in members:
                if m["correlation_id"] is not None:
                    corr_counts[int(m["correlation_id"])] += 1
            dup_corrs = [cid for cid, cnt in corr_counts.items() if cnt > 1]
            if dup_corrs:
                evaluated_pairs.append(
                    _make_unknown_pair(
                        pairing_source="stream_pdl_metadata",
                        reason="AMBIGUOUS_CORRELATION_ID",
                        message=(
                            f"Stream {ekey} has duplicate eager correlationId(s) {sorted(dup_corrs)[:5]}; "
                            "cannot disambiguate launch order."
                        ),
                    )
                )
                continue

            pairing_modes_used.add("stream_pdl_metadata")
            ordered = sorted(
                members,
                key=lambda r: (
                    r["runtime_start_ns"] if r["runtime_start_ns"] is not None else float("inf"),
                    r["correlation_id"] if r["correlation_id"] is not None else 10**18,
                    r["index"],
                ),
            )
            for i in range(len(ordered) - 1):
                prod = ordered[i]
                cons = ordered[i + 1]
                if _has_intervening_sync(prod, cons, sync_by_stream):
                    unrelated_ignored_count += 1
                    continue
                both_filters = prod_rx is not None and cons_rx is not None
                if prod_rx is not None or cons_rx is not None:
                    if not (_name_matches(prod, prod_rx) and _name_matches(cons, cons_rx)):
                        unrelated_ignored_count += 1
                        continue
                # Consumer (or explicit producer+consumer filter, or explicit pdl_enabled/QMD) must show PDL metadata
                pdl_linked = bool(
                    cons["pdl_enabled"] is True
                    or cons["has_pdl_launch_api"]
                    or prod["has_qmd_pdl"]
                    or cons["has_qmd_pdl"]
                    or (both_filters and prod["pdl_enabled"] is not False and cons["pdl_enabled"] is not False)
                )
                if not pdl_linked:
                    unrelated_ignored_count += 1
                    continue
                evaluated_pairs.append(
                    _evaluate_pair(prod, cons, pairing_source="stream_pdl_metadata")
                )

    # Aggregate results
    valid_pairs = [p for p in evaluated_pairs if p["verdict"] in (VERDICT_OVERLAPPED, VERDICT_SERIALIZED)]
    inconclusive_pairs = [p for p in evaluated_pairs if p["verdict"] == VERDICT_INCONCLUSIVE]
    overlapped_pairs = [p for p in valid_pairs if p["verdict"] == VERDICT_OVERLAPPED]
    serialized_pairs = [p for p in valid_pairs if p["verdict"] == VERDICT_SERIALIZED]
    nested_pairs = [p for p in valid_pairs if p.get("nested") is True]

    # Per-(producer, consumer) pair groups
    group_buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in valid_pairs:
        p_short = str((p.get("producer") or {}).get("short_name") or "<unknown>")
        c_short = str((p.get("consumer") or {}).get("short_name") or "<unknown>")
        group_buckets[(p_short, c_short)].append(p)

    pair_groups: list[dict[str, Any]] = []
    for (p_short, c_short), plist in group_buckets.items():
        ov_us_list = [float(p["overlap_us"]) for p in plist]
        ov_pct_list = [float(p["overlap_pct"]) for p in plist]
        ov_prod_list = [float(p["overlap_pct_of_producer"]) for p in plist]
        ov_cons_list = [float(p["overlap_pct_of_consumer"]) for p in plist]
        gap_list = [float(p["gap_us"]) for p in plist]
        ov_cnt = sum(1 for p in plist if p["verdict"] == VERDICT_OVERLAPPED)
        ser_cnt = sum(1 for p in plist if p["verdict"] == VERDICT_SERIALIZED)
        nst_cnt = sum(1 for p in plist if p.get("nested") is True)
        g_verdict = VERDICT_OVERLAPPED if ov_cnt > 0 else VERDICT_SERIALIZED
        pair_groups.append({
            "producer": p_short,
            "consumer": c_short,
            "count": len(plist),
            "overlapped_count": ov_cnt,
            "serialized_count": ser_cnt,
            "nested_count": nst_cnt,
            "overlapped_rate_pct": round((ov_cnt / len(plist)) * 100.0, 2),
            "total_overlap_us": round(sum(ov_us_list), 4),
            "mean_overlap_us": round(statistics.fmean(ov_us_list), 4),
            "median_overlap_us": round(statistics.median(ov_us_list), 4),
            "max_overlap_us": round(max(ov_us_list), 4),
            "mean_overlap_pct": round(statistics.fmean(ov_pct_list), 2),
            "mean_overlap_pct_of_producer": round(statistics.fmean(ov_prod_list), 2),
            "mean_overlap_pct_of_consumer": round(statistics.fmean(ov_cons_list), 2),
            "mean_gap_us": round(statistics.fmean(gap_list), 4),
            "verdict": g_verdict,
        })
    pair_groups.sort(
        key=lambda g: (-g["total_overlap_us"], -g["count"], g["producer"], g["consumer"])
    )

    if inconclusive_pairs:
        overall_verdict = VERDICT_INCONCLUSIVE
        for inc in inconclusive_pairs[:20]:
            findings.append({
                "severity": "ERROR",
                "code": inc.get("reason") or "PDL_INCONCLUSIVE",
                "message": inc.get("message") or f"Inconclusive pair ({inc.get('reason')}).",
            })
    elif not valid_pairs:
        overall_verdict = VERDICT_INCONCLUSIVE
        findings.append({
            "severity": "ERROR",
            "code": "NO_VERIFIABLE_PDL_PAIRS",
            "message": (
                "No metadata-paired PDL producer/consumer kernel pairs could be established "
                "(unrelated launches are intentionally ignored)."
            ),
        })
    elif overlapped_pairs:
        overall_verdict = VERDICT_OVERLAPPED
    else:
        overall_verdict = VERDICT_SERIALIZED
        findings.append({
            "severity": "INFO",
            "code": "PDL_ZERO_OBSERVED_OVERLAP",
            "message": (
                "All metadata-paired producer/consumer pairs executed with 0 us overlap (SERIALIZED). "
                "Enabling PDL permits overlap without guaranteeing it; 0 us is a valid trace result."
            ),
        })

    all_ov_us = [float(p["overlap_us"]) for p in valid_pairs]
    all_ov_pct = [float(p["overlap_pct"]) for p in valid_pairs]
    all_ov_prod = [float(p["overlap_pct_of_producer"]) for p in valid_pairs]
    all_ov_cons = [float(p["overlap_pct_of_consumer"]) for p in valid_pairs]

    ok = overall_verdict in (VERDICT_OVERLAPPED, VERDICT_SERIALIZED)
    exit_code = 0 if ok else 2

    result: dict[str, Any] = {
        "schema": PDL_AUDIT_SCHEMA,
        "ok": ok,
        "verdict": overall_verdict,
        "exit_code": exit_code,
        "input_kind": input_kind,
        "input_path": input_path,
        "filters": {
            "producer_regex": producer_regex,
            "consumer_regex": consumer_regex,
        },
        "pairing_modes_used": sorted(pairing_modes_used),
        "summary": {
            "total_kernels_scanned": len(norm_records),
            "paired_count": len(valid_pairs),
            "overlapped_count": len(overlapped_pairs),
            "serialized_count": len(serialized_pairs),
            "inconclusive_count": len(inconclusive_pairs),
            "nested_count": len(nested_pairs),
            "unrelated_ignored_count": unrelated_ignored_count,
            "overlapped_pair_rate_pct": (
                round((len(overlapped_pairs) / len(valid_pairs)) * 100.0, 2)
                if valid_pairs
                else None
            ),
            "total_overlap_us": round(sum(all_ov_us), 4) if valid_pairs else None,
            "mean_overlap_us": round(statistics.fmean(all_ov_us), 4) if valid_pairs else None,
            "median_overlap_us": round(statistics.median(all_ov_us), 4) if valid_pairs else None,
            "max_overlap_us": round(max(all_ov_us), 4) if valid_pairs else None,
            "mean_overlap_pct": round(statistics.fmean(all_ov_pct), 2) if valid_pairs else None,
            "mean_overlap_pct_of_producer": (
                round(statistics.fmean(all_ov_prod), 2) if valid_pairs else None
            ),
            "mean_overlap_pct_of_consumer": (
                round(statistics.fmean(all_ov_cons), 2) if valid_pairs else None
            ),
        },
        "pair_groups": pair_groups,
        "pairs": valid_pairs[:_MAX_DETAIL_PAIRS],
        "pairs_truncated": len(valid_pairs) > _MAX_DETAIL_PAIRS,
        "inconclusive_pairs": inconclusive_pairs[:_MAX_INCONCLUSIVE_DETAILS],
        "findings": findings,
    }
    result["summary_text"] = format_pdl_audit_report(result)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _open_sqlite_readonly(path: Path) -> sqlite3.Connection:
    resolved = path.resolve()
    uri = f"file:{quote(str(resolved))}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _load_nsys_sqlite_for_pdl(
    sqlite_path: Path,
    *,
    min_ts_ms: float | None = None,
    max_ts_ms: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Read kernel launches, runtime API correlations, syncs, and optional dependency edges from nsys SQLite."""
    con = _open_sqlite_readonly(sqlite_path)
    try:
        tables = {
            str(r[0])
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if r and r[0]
        }
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            return [], [], [], "MISSING_KERNEL_TABLE"

        cols = {
            str(r[1])
            for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()
            if len(r) >= 2
        }
        if not {"start", "end"}.issubset(cols):
            return [], [], [], "MISSING_TIMESTAMP_COLUMNS"

        str_map: dict[int, str] = {}
        if "StringIds" in tables:
            for sid, val in con.execute("SELECT id, value FROM StringIds").fetchall():
                if sid is not None:
                    str_map[int(sid)] = str(val or "").strip()

        def _resolve_name(val: Any) -> str | None:
            if val is None:
                return None
            if isinstance(val, int) and val in str_map:
                return str_map[val] or None
            s = str(val).strip()
            return s or None

        # Runtime API mapping by correlationId
        rt_by_corr: dict[int, tuple[str | None, float | None]] = {}
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            rcols = {
                str(r[1])
                for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)").fetchall()
                if len(r) >= 2
            }
            if "correlationId" in rcols and "nameId" in rcols:
                sel_rs = "start" if "start" in rcols else "NULL"
                for corr_id, name_id, rt_st in con.execute(
                    f"SELECT correlationId, nameId, {sel_rs} FROM CUPTI_ACTIVITY_KIND_RUNTIME"
                ).fetchall():
                    if corr_id is not None:
                        rt_by_corr[int(corr_id)] = (
                            _resolve_name(name_id),
                            float(rt_st) if _is_finite_number(rt_st) else None,
                        )

        opt_cols = (
            "deviceId",
            "contextId",
            "streamId",
            "correlationId",
            "graphId",
            "graphNodeId",
            "mangledName",
            "demangledName",
            "shortName",
            "qmdPreexitDone",
            "qmdBulkReleaseDone",
            "qmdLastCtaDone",
            "pdlEnabled",
        )
        select_exprs = ['"start"', '"end"'] + [
            f'"{c}"' if c in cols else "NULL" for c in opt_cols
        ]
        # Optional text-only name fallback for minimal synthetic tables
        has_name_col = "name" in cols
        if has_name_col:
            select_exprs.append('"name"')

        raw_rows = con.execute(
            f"SELECT {', '.join(select_exprs)} FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchall()

        # Optional trace-relative time window filter
        min_start_ns: float | None = None
        if min_ts_ms is not None or max_ts_ms is not None:
            valid_starts = [float(r[0]) for r in raw_rows if _is_finite_number(r[0])]
            if valid_starts:
                min_start_ns = min(valid_starts)

        records: list[dict[str, Any]] = []
        for idx, row in enumerate(raw_rows):
            st_raw, en_raw = row[0], row[1]
            if min_start_ns is not None and _is_finite_number(st_raw):
                rel_ms = (float(st_raw) - min_start_ns) / 1e6
                if min_ts_ms is not None and rel_ms < float(min_ts_ms):
                    continue
                if max_ts_ms is not None and rel_ms > float(max_ts_ms):
                    continue
            dev, ctx, stream, corr, gid, gnid, m_id, d_id, s_id, q_pre, q_bulk, q_last, pdl_en = row[2:15]
            extra_name = _resolve_name(row[15]) if has_name_col else None
            corr_int = _opt_int(corr)
            launch_api, rt_start_ns = (
                rt_by_corr.get(corr_int, (None, None)) if corr_int is not None else (None, None)
            )
            records.append({
                "id": f"sqlite_row_{idx}",
                "start_ns": st_raw,
                "end_ns": en_raw,
                "device_id": dev,
                "context_id": ctx,
                "stream_id": stream,
                "correlation_id": corr,
                "graph_id": gid,
                "graph_node_id": gnid,
                "mangled_name": _resolve_name(m_id),
                "demangled_name": _resolve_name(d_id),
                "short_name": _resolve_name(s_id) or extra_name,
                "qmd_preexit_done": q_pre,
                "qmd_bulk_release_done": q_bulk,
                "qmd_last_cta_done": q_last,
                "pdl_enabled": pdl_en,
                "launch_api": launch_api,
                "runtime_start_ns": rt_start_ns,
            })

        # Load stream synchronizations
        syncs: list[dict[str, Any]] = []
        if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables:
            scols = {
                str(r[1])
                for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION)").fetchall()
                if len(r) >= 2
            }
            if {"start", "end", "deviceId", "streamId"}.issubset(scols):
                for s0, s1, sdev, sstr in con.execute(
                    'SELECT "start", "end", deviceId, streamId FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
                ).fetchall():
                    syncs.append({
                        "start_ns": s0,
                        "end_ns": s1,
                        "device_id": sdev,
                        "stream_id": sstr,
                    })

        # Load optional explicit dependency tables if present
        deps: list[dict[str, Any]] = []
        for dep_table in ("CUDA_GRAPH_NODE_DEPENDENCIES", "PDL_DEPENDENCIES"):
            if dep_table not in tables:
                continue
            dcols = [
                str(r[1])
                for r in con.execute(f"PRAGMA table_info({dep_table})").fetchall()
                if len(r) >= 2
            ]
            if not dcols:
                continue
            quoted_cols = ", ".join(f'"{c}"' for c in dcols)
            for drow in con.execute(f"SELECT {quoted_cols} FROM {dep_table}").fetchall():
                deps.append(dict(zip(dcols, drow)))

        return records, deps, syncs, None
    finally:
        con.close()


def audit_pdl_overlap(
    trace_path: str | Path,
    *,
    producer_regex: str | None = None,
    consumer_regex: str | None = None,
    min_ts_ms: float | None = None,
    max_ts_ms: float | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit metadata-paired PDL producer/consumer GPU timeline overlap from `.sqlite` or `.json`."""
    p = Path(trace_path)
    if not p.is_file():
        raise FileNotFoundError(f"Trace file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Malformed JSON trace {p}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError(f"JSON trace {p} must be a JSON object.")
        records = payload.get("kernels")
        if records is None:
            records = payload.get("events")
        if records is None:
            records = payload.get("launches")
        if records is None:
            records = []
        if not isinstance(records, list):
            raise ValueError(f"JSON trace {p} 'kernels'/'events'/'launches' must be a list.")
        deps = payload.get("dependencies")
        if deps is None:
            deps = payload.get("edges")
        if deps is None:
            deps = payload.get("pairs")
        pdl_pairs = payload.get("pdl_pairs")
        syncs = payload.get("synchronizations") or payload.get("syncs")
        default_unit = _opt_str(payload.get("timestamp_unit"))
        return audit_pdl_records(
            records,
            dependencies=deps if isinstance(deps, list) else None,
            pdl_pairs=pdl_pairs if isinstance(pdl_pairs, list) else None,
            synchronizations=syncs if isinstance(syncs, list) else None,
            default_timestamp_unit=default_unit,
            producer_regex=producer_regex,
            consumer_regex=consumer_regex,
            input_kind="json",
            input_path=str(p),
            out_path=out_path,
        )

    if suffix in (".sqlite", ".sqlite3", ".db"):
        try:
            records, deps, syncs, err_code = _load_nsys_sqlite_for_pdl(
                p, min_ts_ms=min_ts_ms, max_ts_ms=max_ts_ms
            )
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"Invalid SQLite database {p}: {exc}") from exc
        if err_code is not None:
            res: dict[str, Any] = {
                "schema": PDL_AUDIT_SCHEMA,
                "ok": False,
                "verdict": VERDICT_INCONCLUSIVE,
                "exit_code": 2,
                "input_kind": "nsys_sqlite",
                "input_path": str(p),
                "filters": {
                    "producer_regex": producer_regex,
                    "consumer_regex": consumer_regex,
                },
                "pairing_modes_used": [],
                "summary": {
                    "total_kernels_scanned": 0,
                    "paired_count": 0,
                    "overlapped_count": 0,
                    "serialized_count": 0,
                    "inconclusive_count": 1,
                    "nested_count": 0,
                    "unrelated_ignored_count": 0,
                    "overlapped_pair_rate_pct": None,
                    "total_overlap_us": None,
                    "mean_overlap_us": None,
                    "median_overlap_us": None,
                    "max_overlap_us": None,
                    "mean_overlap_pct": None,
                    "mean_overlap_pct_of_producer": None,
                    "mean_overlap_pct_of_consumer": None,
                },
                "pair_groups": [],
                "pairs": [],
                "pairs_truncated": False,
                "inconclusive_pairs": [],
                "findings": [
                    {
                        "severity": "ERROR",
                        "code": err_code,
                        "message": f"SQLite trace {p.name} failed schema precheck: {err_code}.",
                    }
                ],
            }
            res["summary_text"] = format_pdl_audit_report(res)
            if out_path is not None:
                op = Path(out_path)
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            return res
        return audit_pdl_records(
            records,
            dependencies=deps or None,
            synchronizations=syncs or None,
            default_timestamp_unit="ns",
            producer_regex=producer_regex,
            consumer_regex=consumer_regex,
            input_kind="nsys_sqlite",
            input_path=str(p),
            out_path=out_path,
        )

    raise ValueError(
        f"Unsupported trace extension {suffix!r} for PDL overlap audit (expected .sqlite or .json)."
    )


def format_pdl_audit_report(res: Mapping[str, Any]) -> str:
    """Format a compact 7-bit ASCII human-readable report for PDL overlap audit."""
    verdict = str(res.get("verdict") or VERDICT_INCONCLUSIVE)
    s = res.get("summary") or {}
    name = Path(str(res.get("input_path") or "<records>")).name
    modes = ", ".join(res.get("pairing_modes_used") or []) or "none"
    lines = [
        f"=== CUDA X-Ray PDL Overlap Audit: {verdict} ===",
        f"Input: {name} ({res.get('input_kind')}) | Pairing: {modes}",
        (
            f"Pairs: {s.get('paired_count', 0)} paired "
            f"({s.get('overlapped_count', 0)} overlapped, {s.get('serialized_count', 0)} serialized, "
            f"{s.get('nested_count', 0)} nested, {s.get('inconclusive_count', 0)} inconclusive, "
            f"{s.get('unrelated_ignored_count', 0)} unrelated ignored)"
        ),
    ]
    if s.get("paired_count"):
        lines.append(
            f"Overlap: total={s.get('total_overlap_us')} us | "
            f"mean={s.get('mean_overlap_us')} us ({s.get('mean_overlap_pct')}% of shorter, "
            f"{s.get('mean_overlap_pct_of_producer')}% of producer, "
            f"{s.get('mean_overlap_pct_of_consumer')}% of consumer) | "
            f"max={s.get('max_overlap_us')} us"
        )
    groups = res.get("pair_groups") or []
    if groups:
        lines.append("Top Paired Producer -> Consumer Groups:")
        for g in groups[:10]:
            lines.append(
                f"  - {g['producer']} -> {g['consumer']} [{g['verdict']}] | "
                f"n={g['count']} ({g['overlapped_count']} ov / {g['serialized_count']} ser) | "
                f"mean={g['mean_overlap_us']:.3f} us ({g['mean_overlap_pct']:.1f}%) | "
                f"total={g['total_overlap_us']:.3f} us"
            )
    for f in (res.get("findings") or [])[:10]:
        lines.append(f"[{f.get('severity', 'INFO')}] {f.get('code')}: {f.get('message')}")
    return "\n".join(lines)
