"""Nsight Compute (`ncu`), Nsight Systems (`nsys`), and ERR_NVGPUCTRPERM fallback profiling.

Auto-discovers `ncu` (PATH + /opt/nvidia/nsight-compute/*/ncu) and `nsys`
(PATH + /opt/nvidia/nsight-systems/*/{nsys,bin/nsys,target-linux-*/nsys}).

Extracts:
  - E2E timeline: top-N kernels (raw & exclusive share), host gaps / GPU idle %,
    CUDA Graph launch count & graph kernel share
  - Per-kernel deep counters: Memory SOL %, Compute SOL %, top-5 warp stalls,
    achieved occupancy %, L1 & L2 sector hit rates %, DRAM bytes vs roofline floor
  - `ERR_NVGPUCTRPERM` automatic fallback to CUDA events / runner timing with
    every unmeasured hardware counter listed explicitly in `missing_metrics`.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

from .analyzer import demangle_short_name
from .chip_profiles import ChipProfile, resolve_chip_profile
from .toolchain import discover_ncu, discover_nsys

SCHEMA = "cuda-xray-profile/1"
SubprocFn = Callable[[list[str]], "tuple[int, str, str]"]

NCU_CORE_METRICS: tuple[str, ...] = (
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__bytes.sum",
    "gpu__time_duration.sum",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_drain_per_warp_active.pct",
    "smsp__warp_issue_stalled_sleeping_per_warp_active.pct",
)

EXPECTED_NCU_METRICS: tuple[str, ...] = (
    "sol_bw_pct",
    "sol_compute_pct",
    "top_stalls",
    "achieved_occupancy_pct",
    "l1_hit_pct",
    "l2_hit_pct",
    "dram_bytes",
)


def _default_run(cmd: list[str], timeout: int = 300) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"
    except OSError as exc:
        return 127, "", str(exc)


def read_text_maybe_gz(path: Path | str) -> str:
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return p.read_text(encoding="utf-8", errors="replace")


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in ("n/a", "nan", "none", "-"):
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _norm_stall_name(metric: str) -> str:
    m = str(metric or "").lower().strip()
    m = re.sub(r"^(?:stall_|smsp__(?:average_warps_|warp_)?issue_stalled_)", "", m)
    m = re.sub(r"\.(?:pct|ratio|sum|avg).*$", "", m)
    return m.replace("_per_warp_active", "").replace("_per_issue_active", "").strip("_.") or metric


def _unit_to_bytes(val: float, unit: str) -> float:
    u = (unit or "").strip().lower()
    if u in ("kbyte", "kb", "kib", "kbytes"):
        return val * 1024.0
    if u in ("mbyte", "mb", "mib", "mbytes"):
        return val * 1024.0 * 1024.0
    if u in ("gbyte", "gb", "gib", "gbytes"):
        return val * 1024.0 * 1024.0 * 1024.0
    return val


def _unit_to_us(val: float, unit: str) -> float:
    u = (unit or "").strip().lower()
    if "ns" in u or "nsecond" in u:
        return val / 1000.0
    if "ms" in u or "msecond" in u:
        return val * 1000.0
    if u in ("s", "sec", "second", "seconds"):
        return val * 1e6
    return val


def compute_roofline_floor(
    *,
    dram_bytes: float | None,
    ideal_bytes: float | None,
    duration_us: float | None,
    peak_bw_gbs: float | None,
) -> dict[str, Any]:
    """Compare measured DRAM bytes and duration against the ideal bandwidth roofline floor."""
    out: dict[str, Any] = {
        "peak_bw_gbs": peak_bw_gbs,
        "dram_bytes_measured": round(dram_bytes, 1) if dram_bytes is not None else None,
        "ideal_bytes": round(ideal_bytes, 1) if ideal_bytes is not None else None,
        "duration_us": round(duration_us, 3) if duration_us is not None else None,
        "roofline_floor_us": None,
        "achieved_dram_bw_gbs": None,
        "dram_amplification_ratio": None,
        "roofline_gap_ratio": None,
    }
    if dram_bytes is not None and duration_us is not None and duration_us > 0:
        out["achieved_dram_bw_gbs"] = round((dram_bytes / 1e9) / (duration_us / 1e6), 2)
    ref_bytes = ideal_bytes if ideal_bytes is not None else dram_bytes
    if ref_bytes is not None and peak_bw_gbs is not None and peak_bw_gbs > 0:
        floor_us = (ref_bytes / (peak_bw_gbs * 1e9)) * 1e6
        out["roofline_floor_us"] = round(floor_us, 3)
        if duration_us is not None and floor_us > 0:
            out["roofline_gap_ratio"] = round(duration_us / floor_us, 3)
    if dram_bytes is not None and ideal_bytes is not None and ideal_bytes > 0:
        out["dram_amplification_ratio"] = round(dram_bytes / ideal_bytes, 3)
    return out


# --------------------------------------------------------------------------- Nsight Compute CSV parser

def parse_ncu_csv(
    text: str,
    *,
    kernel_filter: str | None = None,
    peak_bw_gbs: float | None = None,
    ideal_bytes: float | None = None,
) -> dict[str, Any]:
    """Parse `ncu --csv` (long or wide format) into SOL %, top-5 stalls, occupancy, caches, and DRAM bytes."""
    warnings: list[str] = []
    permission_error: str | None = None
    for line in (text or "").splitlines():
        if "ERR_NVGPUCTRPERM" in line:
            permission_error = "ERR_NVGPUCTRPERM"
            warnings.append("NCU ERR_NVGPUCTRPERM: GPU performance counters disabled for non-privileged user.")
        elif line.startswith("==ERROR=="):
            warnings.append(line.strip())

    csv_lines = [
        ln for ln in (text or "").splitlines()
        if (ln.startswith('"ID"') or ln.startswith("ID,") or (ln.startswith('"') and '","' in ln))
    ]
    if not csv_lines:
        return {
            "ok": permission_error is None and not warnings,
            "permission_error": permission_error,
            "kernels": [],
            "sol_bw_pct": None,
            "sol_compute_pct": None,
            "achieved_occupancy_pct": None,
            "l1_hit_pct": None,
            "l2_hit_pct": None,
            "dram_bytes": None,
            "duration_us": None,
            "top_stalls": [],
            "roofline": compute_roofline_floor(
                dram_bytes=None, ideal_bytes=ideal_bytes, duration_us=None, peak_bw_gbs=peak_bw_gbs
            ),
            "missing_metrics": list(EXPECTED_NCU_METRICS),
            "warnings": warnings,
        }

    reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
    fieldnames = set(reader.fieldnames or [])
    is_long = "Metric Name" in fieldnames and "Metric Value" in fieldnames
    by_inv: dict[tuple[str, str], dict[str, tuple[float | None, str]]] = {}

    for idx, row in enumerate(reader):
        kname = (row.get("Kernel Name") or row.get("Kernel") or "<unknown>").strip()
        rid = str(row.get("ID") or idx)
        bucket = by_inv.setdefault((rid, kname), {})
        if is_long:
            mname = (row.get("Metric Name") or "").strip()
            munit = (row.get("Metric Unit") or "").strip()
            bucket[mname] = (_to_float(row.get("Metric Value")), munit)
        else:
            for col, raw_val in row.items():
                if not col or col in ("ID", "Kernel Name", "Kernel", "Block Size", "Grid Size", "Stream"):
                    continue
                v = _to_float(raw_val)
                if v is not None:
                    bucket[col.strip()] = (v, "")

    rx = re.compile(kernel_filter, re.IGNORECASE) if kernel_filter else None
    parsed_kernels: list[dict[str, Any]] = []
    for (rid, kname), metrics in by_inv.items():
        short = demangle_short_name(kname)
        if rx and not (rx.search(kname) or rx.search(short)):
            continue

        def _pick(*cands: str) -> tuple[float | None, str]:
            for c in cands:
                if c in metrics and metrics[c][0] is not None:
                    return metrics[c]
            for mkey, pair in metrics.items():
                if any(c in mkey for c in cands) and pair[0] is not None:
                    return pair
            return (None, "")

        sol_bw, _ = _pick("dram__throughput.avg.pct_of_peak_sustained_elapsed", "sol_bw_pct")
        sol_sm, _ = _pick("sm__throughput.avg.pct_of_peak_sustained_elapsed", "sol_compute_pct")
        occ, _ = _pick("sm__warps_active.avg.pct_of_peak_sustained_active", "achieved_occupancy")
        l1, _ = _pick("l1tex__t_sector_hit_rate.pct", "l1_hit_pct")
        l2, _ = _pick("lts__t_sector_hit_rate.pct", "l2_hit_pct")
        dur_v, dur_u = _pick("gpu__time_duration.sum", "duration_us")
        dur_us = round(_unit_to_us(dur_v, dur_u), 3) if dur_v is not None else None

        dram_tot_v, dram_tot_u = _pick("dram__bytes.sum")
        dram_rd_v, dram_rd_u = _pick("dram__bytes_read.sum")
        dram_wr_v, dram_wr_u = _pick("dram__bytes_write.sum")
        dram_bytes: float | None = None
        if dram_tot_v is not None:
            dram_bytes = _unit_to_bytes(dram_tot_v, dram_tot_u)
        elif dram_rd_v is not None or dram_wr_v is not None:
            dram_bytes = (
                (_unit_to_bytes(dram_rd_v, dram_rd_u) if dram_rd_v is not None else 0.0)
                + (_unit_to_bytes(dram_wr_v, dram_wr_u) if dram_wr_v is not None else 0.0)
            )

        stalls: list[dict[str, Any]] = []
        for mname, (mval, munit) in metrics.items():
            if "stall" in mname.lower() and mval is not None:
                stalls.append({
                    "stall": _norm_stall_name(mname),
                    "metric": mname,
                    "value": round(mval, 3),
                    "unit": munit or "%",
                })
        stalls.sort(key=lambda s: s["value"], reverse=True)

        roof = compute_roofline_floor(
            dram_bytes=dram_bytes, ideal_bytes=ideal_bytes, duration_us=dur_us, peak_bw_gbs=peak_bw_gbs
        )
        rec = {
            "id": rid,
            "kernel": kname,
            "short_name": short,
            "sol_bw_pct": round(sol_bw, 2) if sol_bw is not None else None,
            "sol_compute_pct": round(sol_sm, 2) if sol_sm is not None else None,
            "achieved_occupancy_pct": round(occ, 2) if occ is not None else None,
            "l1_hit_pct": round(l1, 2) if l1 is not None else None,
            "l2_hit_pct": round(l2, 2) if l2 is not None else None,
            "dram_bytes": round(dram_bytes, 1) if dram_bytes is not None else None,
            "duration_us": dur_us,
            "top_stalls": stalls[:5],
            "roofline": roof,
        }
        parsed_kernels.append(rec)

    primary = parsed_kernels[0] if parsed_kernels else {}
    missing: list[str] = []
    for k in EXPECTED_NCU_METRICS:
        v = primary.get(k)
        if v is None or (k == "top_stalls" and not v):
            missing.append(k)

    return {
        "ok": bool(parsed_kernels) and permission_error is None,
        "permission_error": permission_error,
        "kernels": parsed_kernels,
        "sol_bw_pct": primary.get("sol_bw_pct"),
        "sol_compute_pct": primary.get("sol_compute_pct"),
        "achieved_occupancy_pct": primary.get("achieved_occupancy_pct"),
        "l1_hit_pct": primary.get("l1_hit_pct"),
        "l2_hit_pct": primary.get("l2_hit_pct"),
        "dram_bytes": primary.get("dram_bytes"),
        "duration_us": primary.get("duration_us"),
        "top_stalls": primary.get("top_stalls", []),
        "roofline": primary.get("roofline") or compute_roofline_floor(
            dram_bytes=None, ideal_bytes=ideal_bytes, duration_us=None, peak_bw_gbs=peak_bw_gbs
        ),
        "missing_metrics": missing,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- Nsight Systems E2E Timeline parser

def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        p_start, p_end = merged[-1]
        if start <= p_end:
            merged[-1] = (p_start, max(p_end, end))
        else:
            merged.append((start, end))
    return merged


def parse_nsys_timeline(
    text: str,
    *,
    top_n: int = 10,
    gap_threshold_us: float = 5.0,
) -> dict[str, Any]:
    """Parse Nsight Systems trace CSV (per-launch Start/End/Name) or `nsys stats` summary CSV.

    Computes:
      - Top-N kernels (total us, call count, avg/min/max us, raw_share_pct, exclusive_share_pct)
      - Host gaps & GPU busy/idle % (`gpu_busy_pct`, `host_gap_pct`, `gap_count`, `largest_gap_us`)
      - CUDA Graph usage (`uses_cuda_graphs`, `graph_launches`, `eager_launches`, `graph_kernel_share_pct`)
    """
    raw = (text or "").strip()
    if not raw:
        return {
            "ok": False,
            "mode": "empty",
            "top_kernels": [],
            "total_kernel_time_us": 0.0,
            "wall_span_us": 0.0,
            "gpu_busy_pct": None,
            "host_gap_pct": None,
            "overlap_ratio": None,
            "gap_count": 0,
            "largest_gap_us": 0.0,
            "cuda_graphs": {
                "uses_cuda_graphs": False,
                "graph_launches": 0,
                "eager_launches": 0,
                "graph_kernel_share_pct": 0.0,
            },
        }

    # Allow JSON timeline input too (list of events or {"events": [...]})
    if raw.startswith("{") or raw.startswith("["):
        try:
            payload = json.loads(raw)
            events = payload.get("events", []) if isinstance(payload, dict) else payload
            return _analyze_launch_events(events, top_n=top_n, gap_threshold_us=gap_threshold_us)
        except ValueError:
            pass

    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    fields = {f.strip(): f for f in (reader.fieldnames or [])}
    low_map = {k.lower(): v for k, v in fields.items()}

    # Case 1: Per-event trace CSV (Start, End/Duration, Name)
    if any(k in low_map for k in ("start", "start (ns)", "start_ns", "start_us")) and any(
        k in low_map for k in ("name", "kernel", "kernel name")
    ):
        events: list[dict[str, Any]] = []
        for row in reader:
            name_col = low_map.get("name") or low_map.get("kernel name") or low_map.get("kernel")
            kname = (row.get(name_col) or "").strip() if name_col else ""
            if not kname:
                continue
            start_col = low_map.get("start (ns)") or low_map.get("start_ns") or low_map.get("start") or low_map.get("start_us")
            end_col = low_map.get("end (ns)") or low_map.get("end_ns") or low_map.get("end") or low_map.get("end_us")
            dur_col = low_map.get("duration (ns)") or low_map.get("duration_ns") or low_map.get("duration") or low_map.get("duration_us")
            is_ns = "ns" in (start_col or "").lower() or "ns" in (dur_col or "").lower()
            scale = 1.0 / 1000.0 if is_ns else 1.0
            s_val = _to_float(row.get(start_col)) if start_col else None
            e_val = _to_float(row.get(end_col)) if end_col else None
            d_val = _to_float(row.get(dur_col)) if dur_col else None
            if s_val is None:
                continue
            start_us = s_val * scale
            if e_val is not None:
                end_us = e_val * scale
                dur_us = max(0.0, end_us - start_us)
            elif d_val is not None:
                dur_us = max(0.0, d_val * scale)
                end_us = start_us + dur_us
            else:
                continue
            graph_col = low_map.get("graph") or low_map.get("cuda graph") or low_map.get("graph_id") or low_map.get("launch_type")
            g_raw = str(row.get(graph_col) or "").strip().lower() if graph_col else ""
            is_graph = g_raw not in ("", "0", "false", "none", "eager", "no")
            events.append({
                "name": kname,
                "start_us": start_us,
                "end_us": end_us,
                "duration_us": dur_us,
                "is_graph": is_graph,
                "graph_id": g_raw if is_graph else None,
            })
        return _analyze_launch_events(events, top_n=top_n, gap_threshold_us=gap_threshold_us)

    # Case 2: Aggregated `nsys stats --report cuda_gpu_kern_sum` CSV
    per_kernel: list[dict[str, Any]] = []
    tot_us = 0.0
    graph_launches = 0
    eager_launches = 0
    for row in reader:
        name_col = low_map.get("name") or low_map.get("kernel name") or low_map.get("kernel")
        kname = (row.get(name_col) or "").strip() if name_col else ""
        if not kname:
            continue
        t_col = low_map.get("total time (ns)") or low_map.get("total time (us)") or low_map.get("total_us")
        t_val = _to_float(row.get(t_col)) if t_col else None
        if t_val is None:
            continue
        k_us = t_val / 1000.0 if t_col and "(ns)" in t_col.lower() else t_val
        inst_col = low_map.get("instances") or low_map.get("calls") or low_map.get("count")
        calls = int(_to_float(row.get(inst_col)) or 1) if inst_col else 1
        pct_col = low_map.get("time (%)") or low_map.get("share_pct")
        pct = _to_float(row.get(pct_col)) if pct_col else None
        if "cudagraph" in kname.lower() or "graph" in kname.lower():
            graph_launches += calls
        else:
            eager_launches += calls
        tot_us += k_us
        per_kernel.append({
            "kernel": kname,
            "short_name": demangle_short_name(kname),
            "total_us": round(k_us, 3),
            "calls": calls,
            "avg_us": round(k_us / max(1, calls), 3),
            "raw_share_pct": round(pct, 2) if pct is not None else None,
            "exclusive_share_pct": round(pct, 2) if pct is not None else None,
        })

    for rec in per_kernel:
        if rec["raw_share_pct"] is None and tot_us > 0:
            share = round(100.0 * rec["total_us"] / tot_us, 2)
            rec["raw_share_pct"] = share
            rec["exclusive_share_pct"] = share
    per_kernel.sort(key=lambda r: r["total_us"], reverse=True)
    return {
        "ok": bool(per_kernel),
        "mode": "summary_csv",
        "top_kernels": per_kernel[:top_n],
        "total_kernel_time_us": round(tot_us, 3),
        "wall_span_us": None,
        "gpu_busy_pct": None,
        "host_gap_pct": None,
        "overlap_ratio": 1.0,
        "gap_count": 0,
        "largest_gap_us": 0.0,
        "cuda_graphs": {
            "uses_cuda_graphs": graph_launches > 0,
            "graph_launches": graph_launches,
            "eager_launches": eager_launches,
            "graph_kernel_share_pct": round(100.0 * graph_launches / max(1, graph_launches + eager_launches), 2),
        },
        "note": "Aggregated nsys summary CSV does not carry per-launch timestamps; host gaps require per-launch trace CSV/JSON.",
    }


def _analyze_launch_events(
    events: Sequence[dict[str, Any]],
    *,
    top_n: int = 10,
    gap_threshold_us: float = 5.0,
) -> dict[str, Any]:
    if not events:
        return {
            "ok": False,
            "mode": "timeline",
            "top_kernels": [],
            "total_kernel_time_us": 0.0,
            "wall_span_us": 0.0,
            "gpu_busy_pct": 0.0,
            "host_gap_pct": 100.0,
            "overlap_ratio": 1.0,
            "gap_count": 0,
            "largest_gap_us": 0.0,
            "cuda_graphs": {
                "uses_cuda_graphs": False,
                "graph_launches": 0,
                "eager_launches": 0,
                "graph_kernel_share_pct": 0.0,
            },
        }

    intervals: list[tuple[float, float]] = []
    agg: dict[str, dict[str, Any]] = {}
    total_kernel_us = 0.0
    graph_time_us = 0.0
    graph_launches = 0
    eager_launches = 0

    for ev in events:
        kname = str(ev.get("name") or "<unknown>")
        start_us = float(ev["start_us"])
        end_us = float(ev["end_us"])
        dur_us = max(0.0, float(ev.get("duration_us", end_us - start_us)))
        is_graph = bool(ev.get("is_graph"))
        intervals.append((start_us, end_us))
        total_kernel_us += dur_us
        if is_graph:
            graph_launches += 1
            graph_time_us += dur_us
        else:
            eager_launches += 1
        rec = agg.setdefault(kname, {
            "kernel": kname,
            "short_name": demangle_short_name(kname),
            "total_us": 0.0,
            "calls": 0,
            "min_us": dur_us,
            "max_us": dur_us,
            "graph_calls": 0,
        })
        rec["total_us"] += dur_us
        rec["calls"] += 1
        rec["min_us"] = min(rec["min_us"], dur_us)
        rec["max_us"] = max(rec["max_us"], dur_us)
        if is_graph:
            rec["graph_calls"] += 1

    merged = _merge_intervals(intervals)
    wall_start = merged[0][0]
    wall_end = merged[-1][1]
    wall_span_us = max(1e-9, wall_end - wall_start)
    gpu_busy_us = sum(e - s for s, e in merged)
    host_gap_us = max(0.0, wall_span_us - gpu_busy_us)
    overlap_ratio = round(total_kernel_us / max(gpu_busy_us, 1e-9), 4)

    gaps: list[float] = []
    for i in range(1, len(merged)):
        gap = merged[i][0] - merged[i - 1][1]
        if gap >= gap_threshold_us:
            gaps.append(gap)

    top_rows: list[dict[str, Any]] = []
    for rec in sorted(agg.values(), key=lambda r: r["total_us"], reverse=True)[:top_n]:
        raw_share = 100.0 * rec["total_us"] / wall_span_us
        excl_share = raw_share / max(overlap_ratio, 1.0)
        top_rows.append({
            "kernel": rec["kernel"],
            "short_name": rec["short_name"],
            "total_us": round(rec["total_us"], 3),
            "calls": rec["calls"],
            "avg_us": round(rec["total_us"] / max(1, rec["calls"]), 3),
            "min_us": round(rec["min_us"], 3),
            "max_us": round(rec["max_us"], 3),
            "raw_share_pct": round(raw_share, 2),
            "exclusive_share_pct": round(excl_share, 2),
            "graph_calls": rec["graph_calls"],
        })

    return {
        "ok": True,
        "mode": "timeline",
        "top_kernels": top_rows,
        "total_kernel_time_us": round(total_kernel_us, 3),
        "gpu_busy_us": round(gpu_busy_us, 3),
        "wall_span_us": round(wall_span_us, 3),
        "gpu_busy_pct": round(100.0 * gpu_busy_us / wall_span_us, 2),
        "host_gap_pct": round(100.0 * host_gap_us / wall_span_us, 2),
        "host_gap_us": round(host_gap_us, 3),
        "overlap_ratio": overlap_ratio,
        "gap_count": len(gaps),
        "largest_gap_us": round(max(gaps, default=0.0), 3),
        "cuda_graphs": {
            "uses_cuda_graphs": graph_launches > 0,
            "graph_launches": graph_launches,
            "eager_launches": eager_launches,
            "graph_kernel_share_pct": round(100.0 * graph_time_us / max(total_kernel_us, 1e-9), 2),
        },
    }


# --------------------------------------------------------------------------- Fallback Events / Runner Parsing

def _parse_fallback_timing_stdout(stdout: str) -> dict[str, Any]:
    """Parse JSON or key=value timing output from a CUDA events runner fallback."""
    s = (stdout or "").strip()
    if s:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                dur = _to_float(obj.get("duration_us") or obj.get("median_us") or obj.get("avg_us") or obj.get("us"))
                return {"ok": dur is not None, "duration_us": dur, "raw": obj}
        except ValueError:
            pass
        for ln in reversed(s.splitlines()):
            ln = ln.strip()
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        dur = _to_float(obj.get("duration_us") or obj.get("median_us") or obj.get("avg_us") or obj.get("us"))
                        return {"ok": dur is not None, "duration_us": dur, "raw": obj}
                except ValueError:
                    continue
        m = re.search(r"(?:duration_us|median_us|avg_us|us)\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", s, re.IGNORECASE)
        if m:
            return {"ok": True, "duration_us": float(m.group(1)), "raw": None}
    return {"ok": False, "duration_us": None, "raw": None}


# --------------------------------------------------------------------------- Top-level Profile Orchestrator

def run_profile(
    *,
    ncu_csv_path: Path | str | None = None,
    nsys_csv_path: Path | str | None = None,
    cmd: Sequence[str] | None = None,
    fallback_cmd: Sequence[str] | None = None,
    kernel_filter: str | None = None,
    chip: str | None = None,
    ideal_bytes: float | None = None,
    top_n: int = 10,
    ncu_path: str | None = None,
    nsys_path: str | None = None,
    opt_root: Path | str = Path("/opt/nvidia"),
    runner: SubprocFn | None = None,
) -> dict[str, Any]:
    """Run or ingest Nsight Systems / Nsight Compute profiles with ERR_NVGPUCTRPERM fallback."""
    run_fn = runner or _default_run
    chip_prof: ChipProfile | None = resolve_chip_profile(chip) if chip else None
    peak_bw_gbs = chip_prof.peak_dram_bw_gbs if chip_prof else None

    discovered_ncu = discover_ncu(explicit=ncu_path, opt_root=opt_root)
    discovered_nsys = discover_nsys(explicit=nsys_path, opt_root=opt_root)

    timeline: dict[str, Any] | None = None
    ncu_data: dict[str, Any] | None = None
    fallback_info: dict[str, Any] = {
        "triggered": False,
        "reason": None,
        "mode": None,
        "duration_us": None,
    }
    missing_metrics: list[str] = []
    warnings: list[str] = []

    # 1. Nsight Systems E2E timeline
    if nsys_csv_path is not None:
        timeline = parse_nsys_timeline(read_text_maybe_gz(nsys_csv_path), top_n=top_n)
    elif cmd and discovered_nsys:
        nsys_cmd = [discovered_nsys, "profile", "--stats=true", "--force-overwrite=true", *list(cmd)]
        rc, out, err = run_fn(nsys_cmd)
        combined = (out or "") + "\n" + (err or "")
        if rc == 0 and combined.strip():
            timeline = parse_nsys_timeline(combined, top_n=top_n)
        else:
            warnings.append(f"nsys invocation failed (rc={rc}): {(err or out).strip()[:200]}")

    # 2. Nsight Compute deep counters
    if ncu_csv_path is not None:
        ncu_data = parse_ncu_csv(
            read_text_maybe_gz(ncu_csv_path),
            kernel_filter=kernel_filter,
            peak_bw_gbs=peak_bw_gbs,
            ideal_bytes=ideal_bytes,
        )
    elif cmd:
        if discovered_ncu:
            ncu_cmd = [
                discovered_ncu,
                "--csv",
                "--metrics",
                ",".join(NCU_CORE_METRICS),
            ]
            if kernel_filter:
                ncu_cmd.extend(["-k", kernel_filter])
            ncu_cmd.extend(list(cmd))
            rc, out, err = run_fn(ncu_cmd)
            combined = (out or "") + "\n" + (err or "")
            ncu_data = parse_ncu_csv(
                combined,
                kernel_filter=kernel_filter,
                peak_bw_gbs=peak_bw_gbs,
                ideal_bytes=ideal_bytes,
            )
            if rc != 0 and ncu_data["permission_error"] is None:
                if "ERR_NVGPUCTRPERM" in combined:
                    ncu_data["permission_error"] = "ERR_NVGPUCTRPERM"
                else:
                    warnings.append(f"ncu exited with rc={rc}: {(err or out).strip()[:200]}")
        else:
            warnings.append("ncu not found in PATH or /opt/nvidia/nsight-compute/*/ncu.")
            ncu_data = {
                "ok": False,
                "permission_error": "NCU_NOT_FOUND",
                "kernels": [],
                "sol_bw_pct": None,
                "sol_compute_pct": None,
                "achieved_occupancy_pct": None,
                "l1_hit_pct": None,
                "l2_hit_pct": None,
                "dram_bytes": None,
                "duration_us": None,
                "top_stalls": [],
                "roofline": compute_roofline_floor(
                    dram_bytes=None, ideal_bytes=ideal_bytes, duration_us=None, peak_bw_gbs=peak_bw_gbs
                ),
                "missing_metrics": list(EXPECTED_NCU_METRICS),
                "warnings": ["ncu binary not found"],
            }

    # 3. ERR_NVGPUCTRPERM (or unavailable ncu) fallback to CUDA events / runner timing
    if ncu_data is not None:
        warnings.extend(ncu_data.get("warnings") or [])
        missing_metrics = list(ncu_data.get("missing_metrics") or [])
        if ncu_data.get("permission_error") == "ERR_NVGPUCTRPERM" or (not ncu_data.get("ok") and fallback_cmd):
            reason = ncu_data.get("permission_error") or "NCU_UNAVAILABLE"
            fallback_info["triggered"] = True
            fallback_info["reason"] = reason
            fallback_info["mode"] = "cuda_events_runner"
            target_fb = list(fallback_cmd) if fallback_cmd else (list(cmd) if cmd else None)
            if target_fb:
                rc_fb, out_fb, err_fb = run_fn(target_fb)
                parsed_fb = _parse_fallback_timing_stdout(out_fb)
                if rc_fb == 0 and parsed_fb["ok"]:
                    fb_dur = parsed_fb["duration_us"]
                    fallback_info["duration_us"] = fb_dur
                    fallback_info["ok"] = True
                    ncu_data["duration_us"] = fb_dur
                    ncu_data["roofline"] = compute_roofline_floor(
                        dram_bytes=None,
                        ideal_bytes=ideal_bytes,
                        duration_us=fb_dur,
                        peak_bw_gbs=peak_bw_gbs,
                    )
                else:
                    fallback_info["ok"] = False
                    fallback_info["error"] = (err_fb or out_fb).strip()[:200] or f"fallback rc={rc_fb}"
            else:
                fallback_info["ok"] = False
                fallback_info["error"] = "no fallback runner command provided"
            # Explicitly enumerate all unmeasured hardware counter metrics
            missing_metrics = list(EXPECTED_NCU_METRICS)

    return {
        "schema": SCHEMA,
        "ok": bool((ncu_data and ncu_data.get("ok")) or (timeline and timeline.get("ok")) or fallback_info.get("ok")),
        "tools": {
            "ncu": discovered_ncu,
            "nsys": discovered_nsys,
        },
        "chip": chip_prof.to_dict() if chip_prof else None,
        "timeline": timeline,
        "kernel_metrics": ncu_data,
        "fallback": fallback_info,
        "missing_metrics": missing_metrics,
        "warnings": list(dict.fromkeys(warnings)),
    }
