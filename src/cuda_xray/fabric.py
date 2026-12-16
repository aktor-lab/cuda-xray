"""RoCEv2 / RDMA / NCCL / raw-ibverbs fabric preflight and communication roofline.

Design invariants (cuda-xray v0.3.0):
  - Pure Python stdlib (Python >= 3.9), zero third-party dependencies.
  - 100% offline-testable via injectable probe hooks (`run_fn`, `read_file_fn`,
    `list_dir_fn`, `env`, `find_library_fn`) with zero GPU or SSH execution.
  - Fail-closed with zero fabrication: missing tools/sysfs values stay ``None``
    and are recorded explicitly in ``unavailable_fields``.
  - Strict separation of bootstrap/discovery vs. observed payload data edges,
    lossless PFC vs. approved lossy ECN policies, and discrete vs. unified
    coherent GPU memory models (e.g., GB10 LPDDR5X).
  - Never clips directional bandwidth or efficiency above 100%; flags
    ``IMPOSSIBLE_DIRECTIONAL_RATE`` (exit 2) instead.
"""
from __future__ import annotations

import ctypes.util
import ipaddress
import json
import math
import os
import platform
import re
try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    resource = None  # type: ignore[assignment]
import subprocess
from typing import Any, Callable, Mapping, Sequence

from .chip_profiles import resolve_chip_profile

FABRIC_SCHEMA = "cuda-xray-fabric/1"
COMM_BENCH_SCHEMA = "cuda-xray-comm-bench/1"
IBVERBS_LEDGER_SCHEMA = "cuda-xray-ibverbs-ledger/1"

VALID_POLICY_MODES: tuple[str, ...] = ("auto", "lossless_pfc", "lossy_ecn")
VALID_COMM_ROLES: tuple[str, ...] = ("server", "client")
MIN_RDMA_MEMLOCK_BYTES = 64 * 1024 * 1024  # 64 MiB (67,108,864 bytes)

_COLLECTIVE_ALIASES: dict[str, str] = {
    "all_reduce": "all_reduce",
    "allreduce": "all_reduce",
    "nccl_allreduce": "all_reduce",
    "all_reduce_perf": "all_reduce",
    "all_gather": "all_gather",
    "allgather": "all_gather",
    "nccl_allgather": "all_gather",
    "all_gather_perf": "all_gather",
    "reduce_scatter": "reduce_scatter",
    "reducescatter": "reduce_scatter",
    "nccl_reducescatter": "reduce_scatter",
    "reduce_scatter_perf": "reduce_scatter",
    "all_to_all": "all_to_all",
    "alltoall": "all_to_all",
    "nccl_alltoall": "all_to_all",
    "alltoall_perf": "all_to_all",
    "broadcast": "broadcast",
    "bcast": "broadcast",
    "nccl_broadcast": "broadcast",
    "broadcast_perf": "broadcast",
    "reduce": "reduce",
    "nccl_reduce": "reduce",
    "reduce_perf": "reduce",
    "send_recv": "send_recv",
    "sendrecv": "send_recv",
    "p2p": "send_recv",
    "point_to_point": "send_recv",
    "ib_write_bw": "send_recv",
    "ib_write_lat": "send_recv",
    "ib_read_bw": "send_recv",
    "ib_read_lat": "send_recv",
    "ib_send_bw": "send_recv",
    "ib_send_lat": "send_recv",
    "doca_perftest": "send_recv",
}

_TOOL_SPECS: dict[str, tuple[str, str, str | None]] = {
    "nccl-allreduce": ("nccl_tests", "all_reduce", "all_reduce_perf"),
    "nccl_allreduce": ("nccl_tests", "all_reduce", "all_reduce_perf"),
    "nccl-allgather": ("nccl_tests", "all_gather", "all_gather_perf"),
    "nccl_allgather": ("nccl_tests", "all_gather", "all_gather_perf"),
    "nccl-reducescatter": ("nccl_tests", "reduce_scatter", "reduce_scatter_perf"),
    "nccl_reducescatter": ("nccl_tests", "reduce_scatter", "reduce_scatter_perf"),
    "nccl-alltoall": ("nccl_tests", "all_to_all", "alltoall_perf"),
    "nccl_alltoall": ("nccl_tests", "all_to_all", "alltoall_perf"),
    "nccl-broadcast": ("nccl_tests", "broadcast", "broadcast_perf"),
    "nccl_broadcast": ("nccl_tests", "broadcast", "broadcast_perf"),
    "nccl-reduce": ("nccl_tests", "reduce", "reduce_perf"),
    "nccl_reduce": ("nccl_tests", "reduce", "reduce_perf"),
    "ib-write-bw": ("rdma_perftest", "send_recv", "ib_write_bw"),
    "ib_write_bw": ("rdma_perftest", "send_recv", "ib_write_bw"),
    "ib-write-lat": ("rdma_perftest", "send_recv", "ib_write_lat"),
    "ib_write_lat": ("rdma_perftest", "send_recv", "ib_write_lat"),
    "ib-read-bw": ("rdma_perftest", "send_recv", "ib_read_bw"),
    "ib_read_bw": ("rdma_perftest", "send_recv", "ib_read_bw"),
    "ib-read-lat": ("rdma_perftest", "send_recv", "ib_read_lat"),
    "ib_read_lat": ("rdma_perftest", "send_recv", "ib_read_lat"),
    "ib-send-bw": ("rdma_perftest", "send_recv", "ib_send_bw"),
    "ib_send_bw": ("rdma_perftest", "send_recv", "ib_send_bw"),
    "ib-send-lat": ("rdma_perftest", "send_recv", "ib_send_lat"),
    "ib_send_lat": ("rdma_perftest", "send_recv", "ib_send_lat"),
    "doca-perftest": ("doca_perftest", "send_recv", "doca_perftest"),
    "doca_perftest": ("doca_perftest", "send_recv", "doca_perftest"),
    "doca-perftest-bw": ("doca_perftest", "send_recv", "doca_perftest"),
    "doca-perftest-lat": ("doca_perftest", "send_recv", "doca_perftest"),
    "ibverbs-ring": ("ibverbs_ring", "all_reduce", None),
    "ibverbs_ring": ("ibverbs_ring", "all_reduce", None),
}

_UNIT_STR_TO_BYTES: dict[str, int] = {
    "4byte": 4,
    "4-byte": 4,
    "4_byte": 4,
    "4bytes": 4,
    "dword": 4,
    "dwords": 4,
    "word32": 4,
    "byte": 1,
    "bytes": 1,
    "octet": 1,
    "octets": 1,
    "1byte": 1,
}

_CAPTURED_ENV_KEYS: tuple[str, ...] = (
    "NCCL_IB_DISABLE",
    "NCCL_NET",
    "NCCL_GID_INDEX",
    "NCCL_IB_GID_INDEX",
    "NCCL_IB_HCA",
    "NCCL_IB_TC",
    "NCCL_PROTO",
    "NCCL_MIN_NCHANNELS",
    "NCCL_MAX_NCHANNELS",
    "NCCL_BUFFSIZE",
    "NCCL_IB_QPS_PER_CONNECTION",
    "NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS",
    "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
    "NCCL_DEBUG",
    "NCCL_DEBUG_SUBSYS",
    "NCCL_NET_GDR_LEVEL",
    "UCX_TLS",
    "UCX_NET_DEVICES",
)

_DATA_COUNTER_NAMES: tuple[str, ...] = (
    "port_xmit_data",
    "port_rcv_data",
    "port_unicast_xmit_packets",
    "port_unicast_rcv_packets",
)

_ERROR_COUNTER_NAMES: tuple[str, ...] = (
    "port_rcv_errors",
    "port_xmit_discards",
    "port_rcv_remote_physical_errors",
    "port_rcv_switch_relay_errors",
    "symbol_error",
    "link_downed",
    "link_error_recovery",
    "local_link_integrity_errors",
    "excessive_buffer_overrun_errors",
    "vl15_dropped",
    "packet_seq_err",
    "out_of_sequence",
    "rnr_nak_retry_err",
    "implied_nak_seq_err",
    "roce_adp_retrans",
    "rx_out_of_buffer",
)

_CONGESTION_COUNTER_NAMES: tuple[str, ...] = (
    "ecn_marked",
    "np_ecn_marked_roce_packets",
    "rp_cnp_handled",
    "np_cnp_sent",
    "pfc_pause_frames",
    "port_xmit_wait",
)

_REDACTED_LEDGER_KEYS: frozenset[str] = frozenset({
    "rkey",
    "lkey",
    "remote_addr",
    "local_addr",
    "mr_key",
    "addr",
})

_KNOWN_NCCL_PLUGINS: frozenset[str] = frozenset({
    "ib",
    "roce",
    "rdma",
    "socket",
    "ofi",
    "ucx",
    "gdr",
    "none",
})


# ---------------------------------------------------------------------------
# Basic Type & Math Helpers
# ---------------------------------------------------------------------------

def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _dedupe_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def normalize_host_isa(raw: str | None) -> str:
    """Normalize host CPU ISA strings cleanly across Linux/macOS/ELF spellings."""
    if raw is None:
        return ""
    norm = str(raw).strip().lower()
    if norm in ("x86_64", "amd64"):
        return "x86_64"
    if norm in ("aarch64", "arm64"):
        return "aarch64"
    return norm


def normalize_collective_name(collective: str) -> str:
    """Normalize collective or microbenchmark names to canonical snake_case."""
    raw = str(collective or "").strip().lower()
    norm = re.sub(r"[\s\-]+", "_", raw)
    if norm in _COLLECTIVE_ALIASES:
        return _COLLECTIVE_ALIASES[norm]
    raise ValueError(f"Unsupported collective: {collective!r}")


def fit_alpha_beta(points: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pure-Python OLS fit of latency-bandwidth roofline ``t(s) = alpha + s / beta``.

    Input points must contain ``bytes`` (or ``payload_bytes``) > 0 and
    ``time_us`` > 0. Returns ``alpha_us``, ``beta_gbs`` (decimal GB/s),
    ``fit_r2``, and ``half_bw_msg_bytes`` (``n_{1/2} = alpha * beta``).
    """
    xs: list[float] = []
    ys: list[float] = []
    for pt in points:
        if not isinstance(pt, Mapping):
            continue
        raw_bytes = pt.get("bytes", pt.get("payload_bytes"))
        raw_time = pt.get("time_us")
        if not _is_real_number(raw_bytes) or not _is_real_number(raw_time):
            continue
        b_val = float(raw_bytes)
        t_val = float(raw_time)
        if b_val <= 0.0 or t_val <= 0.0:
            continue
        xs.append(b_val)
        ys.append(t_val)

    n = len(xs)
    if n < 2:
        return {
            "alpha_us": None,
            "beta_gbs": None,
            "fit_r2": None,
            "half_bw_msg_bytes": None,
            "alpha_physical_valid": None,
            "warnings": [],
        }

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    s_xx = sum((x - mean_x) ** 2 for x in xs)
    if s_xx <= 0.0:
        return {
            "alpha_us": None,
            "beta_gbs": None,
            "fit_r2": None,
            "half_bw_msg_bytes": None,
            "alpha_physical_valid": None,
            "warnings": [],
        }

    s_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    s_yy = sum((y - mean_y) ** 2 for y in ys)
    slope = s_xy / s_xx  # us / byte
    alpha_us = mean_y - slope * mean_x

    ss_res = sum((y - (alpha_us + slope * x)) ** 2 for x, y in zip(xs, ys))
    if s_yy > 0.0:
        r2_raw = 1.0 - (ss_res / s_yy)
        fit_r2 = max(0.0, min(1.0, r2_raw))
    else:
        fit_r2 = 1.0 if ss_res == 0.0 else 0.0

    if slope <= 0.0:
        beta_gbs = None
        half_bw_msg_bytes = None
    else:
        # 1 GB/s (decimal) = 1e9 B/s = 1e3 B/us => beta_gbs = 1 / (slope * 1000)
        beta_gbs = 1.0 / (slope * 1000.0)
        if alpha_us >= 0.0:
            half_bw_msg_bytes = int(round(alpha_us * beta_gbs * 1000.0))
        else:
            half_bw_msg_bytes = None

    alpha_physical_valid = bool(alpha_us >= 0.0)
    warnings: list[str] = []
    if not alpha_physical_valid:
        warnings.append("NON_PHYSICAL_NEGATIVE_INTERCEPT")

    return {
        "alpha_us": round(alpha_us, 6),
        "beta_gbs": round(beta_gbs, 6) if beta_gbs is not None else None,
        "fit_r2": round(fit_r2, 6),
        "half_bw_msg_bytes": half_bw_msg_bytes,
        "alpha_physical_valid": alpha_physical_valid,
        "warnings": warnings,
    }


def compute_collective_rates(
    collective: str,
    ranks: int,
    payload_bytes: int | float,
    time_us: float,
) -> dict[str, Any]:
    """Compute algorithmic and nccl-tests-style normalized bus bandwidth (decimal GB/s).

    Formulas (N = ranks >= 2, S = payload_bytes, T = time_us * 1e-6 s):
      - algbw = S / T (in decimal GB/s = S / (time_us * 1000))
      - all_reduce:                   busbw = 2*(N-1)/N * algbw
      - all_gather / reduce_scatter /
        all_to_all:                   busbw = (N-1)/N * algbw
      - broadcast / reduce / send_recv: busbw = algbw
    """
    canonical = normalize_collective_name(collective)
    if not _is_real_int(ranks) or ranks < 2:
        raise ValueError(f"ranks must be an integer >= 2, got {ranks!r}")
    if not _is_real_number(payload_bytes) or float(payload_bytes) <= 0.0:
        raise ValueError(f"payload_bytes must be finite > 0, got {payload_bytes!r}")
    if not _is_real_number(time_us) or float(time_us) <= 0.0:
        raise ValueError(f"time_us must be finite > 0, got {time_us!r}")

    s_val = float(payload_bytes)
    t_us = float(time_us)
    algbw_gbs = s_val / (t_us * 1000.0)

    if canonical == "all_reduce":
        factor = 2.0 * (ranks - 1) / float(ranks)
    elif canonical in ("all_gather", "reduce_scatter", "all_to_all"):
        factor = (ranks - 1) / float(ranks)
    else:
        factor = 1.0

    busbw_gbs = factor * algbw_gbs
    return {
        "collective": canonical,
        "ranks": int(ranks),
        "payload_bytes": int(payload_bytes) if _is_real_int(payload_bytes) else s_val,
        "time_us": t_us,
        "algbw_gbs": algbw_gbs,
        "busbw_gbs": busbw_gbs,
        "busbw_factor": factor,
        "units": "decimal_GB_s",
    }


def _extract_counter_record(
    obj: Any,
    default_unit_bytes: int,
) -> tuple[int | None, dict[str, Any], str | None]:
    if _is_real_int(obj):
        if obj < 0:
            return None, {}, "COUNTER_VALUE_NEGATIVE"
        return int(obj), {"unit_bytes": default_unit_bytes}, None

    if not isinstance(obj, Mapping):
        return None, {}, "COUNTER_VALUE_INVALID"

    meta: dict[str, Any] = {}
    for key in ("boot_id", "boot", "reset_epoch", "port", "hca", "counter", "direction"):
        if key in obj and obj[key] is not None:
            norm_key = "boot_id" if key == "boot" else key
            meta[norm_key] = obj[key]

    if obj.get("reset") is True:
        meta["reset"] = True
    if obj.get("foreign_traffic") is True or obj.get("multiplexed") is True:
        meta["foreign_traffic"] = True

    width = obj.get("width_bits", obj.get("width"))
    if width is not None:
        if not _is_real_int(width) or width <= 0 or width > 128:
            return None, meta, "COUNTER_WIDTH_INVALID"
        meta["width_bits"] = int(width)

    if "unit_bytes" in obj and obj["unit_bytes"] is not None:
        ub = obj["unit_bytes"]
        if not _is_real_int(ub) or ub <= 0:
            return None, meta, "COUNTER_UNKNOWN_UNITS"
        meta["unit_bytes"] = int(ub)
    elif "units" in obj and obj["units"] is not None:
        u_str = str(obj["units"]).strip().lower()
        if u_str not in _UNIT_STR_TO_BYTES:
            return None, meta, "COUNTER_UNKNOWN_UNITS"
        meta["unit_bytes"] = _UNIT_STR_TO_BYTES[u_str]
    else:
        meta["unit_bytes"] = default_unit_bytes

    raw_val = None
    for vkey in ("value", "count", "raw"):
        if vkey in obj:
            raw_val = obj[vkey]
            break
    if isinstance(raw_val, str) and raw_val.strip().isdigit():
        raw_val = int(raw_val.strip())
    if not _is_real_int(raw_val) or int(raw_val) < 0:
        return None, meta, "COUNTER_VALUE_INVALID"
    return int(raw_val), meta, None


def compute_port_counter_delta(
    before: Any,
    after: Any,
    *,
    unit_bytes: int = 4,
    max_rate_gbs: float | None = None,
    elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Compute validated IB/RoCE port counter delta (default 4-byte dwords).

    Rejects:
      - Counter resets (``reset=True`` or ``reset_epoch`` mismatch)
      - Boot-ID changes (``boot_id`` / ``boot`` mismatch)
      - Counter identity or unit mismatches / unknown units
      - Foreign or multiplexed port traffic flags
      - Negative deltas unless a unique single wrap is provably bounded by
        ``width_bits``, ``elapsed_s``, and ``max_rate_gbs``
      - Physically impossible directional rates exceeding ``max_rate_gbs``
        (never clips ``rate_gbs``; flags ``impossible_rate=True``)
    """
    def _fail(
        reason: str,
        *,
        delta_units: int | None = None,
        delta_bytes: int | None = None,
        resolved_unit: int = unit_bytes,
        rate_gbs: float | None = None,
        wrapped: bool = False,
        impossible_rate: bool = False,
    ) -> dict[str, Any]:
        return {
            "ok": False,
            "valid": False,
            "delta_units": delta_units,
            "unit_bytes": resolved_unit,
            "delta_bytes": delta_bytes,
            "elapsed_s": elapsed_s,
            "rate_gbs": rate_gbs,
            "wrapped": wrapped,
            "impossible_rate": impossible_rate,
            "reason": reason,
        }

    if not _is_real_int(unit_bytes) or unit_bytes <= 0:
        return _fail("COUNTER_UNKNOWN_UNITS", resolved_unit=0)

    if elapsed_s is not None and (not _is_real_number(elapsed_s) or float(elapsed_s) <= 0.0):
        return _fail("COUNTER_INVALID_ELAPSED")
    if max_rate_gbs is not None and (not _is_real_number(max_rate_gbs) or float(max_rate_gbs) <= 0.0):
        return _fail("COUNTER_INVALID_MAX_RATE")

    val_b, meta_b, err_b = _extract_counter_record(before, unit_bytes)
    val_a, meta_a, err_a = _extract_counter_record(after, unit_bytes)
    if err_b is not None:
        return _fail(err_b)
    if err_a is not None:
        return _fail(err_a)
    assert val_b is not None and val_a is not None

    # Boot ID check
    if "boot_id" in meta_b or "boot_id" in meta_a:
        if meta_b.get("boot_id") != meta_a.get("boot_id"):
            return _fail("COUNTER_BOOT_ID_CHANGED")

    # Reset check
    if meta_a.get("reset") or meta_b.get("reset"):
        return _fail("COUNTER_RESET_DETECTED")
    if "reset_epoch" in meta_b or "reset_epoch" in meta_a:
        if meta_b.get("reset_epoch") != meta_a.get("reset_epoch"):
            return _fail("COUNTER_RESET_DETECTED")

    # Foreign / multiplexed traffic check
    if meta_b.get("foreign_traffic") or meta_a.get("foreign_traffic"):
        return _fail("COUNTER_FOREIGN_TRAFFIC")

    # Identity consistency check
    for key in ("hca", "port", "counter", "direction"):
        if key in meta_b and key in meta_a and meta_b[key] != meta_a[key]:
            return _fail("COUNTER_IDENTITY_MISMATCH")

    # Unit consistency check
    ub_b = meta_b.get("unit_bytes", unit_bytes)
    ub_a = meta_a.get("unit_bytes", unit_bytes)
    if ub_b != ub_a:
        return _fail("COUNTER_UNIT_MISMATCH")
    resolved_unit = int(ub_a)

    # Width consistency check
    w_b = meta_b.get("width_bits")
    w_a = meta_a.get("width_bits")
    if w_b is not None and w_a is not None and w_b != w_a:
        return _fail("COUNTER_WIDTH_MISMATCH", resolved_unit=resolved_unit)
    width_bits = w_a if w_a is not None else w_b

    wrapped = False
    if val_a >= val_b:
        delta_units = val_a - val_b
    else:
        # Negative delta: only permit unique single-wrap recovery when width,
        # elapsed_s, and max_rate_gbs uniquely bound exactly one wrap.
        if width_bits is None or elapsed_s is None or max_rate_gbs is None:
            return _fail("COUNTER_NEGATIVE_OR_AMBIGUOUS_WRAP", resolved_unit=resolved_unit)
        modulus = 1 << width_bits
        if val_b >= modulus or val_a >= modulus:
            return _fail("COUNTER_VALUE_EXCEEDS_WIDTH", resolved_unit=resolved_unit)
        candidate_units = (modulus - val_b) + val_a
        candidate_bytes = candidate_units * resolved_unit
        wrap_bytes = modulus * resolved_unit
        max_bytes = float(max_rate_gbs) * 1e9 * float(elapsed_s)
        # Single wrap must fit within max_bytes, AND a second wrap must exceed max_bytes.
        if candidate_bytes > max_bytes * (1.0 + 1e-9):
            return _fail("COUNTER_NEGATIVE_OR_AMBIGUOUS_WRAP", resolved_unit=resolved_unit)
        if (candidate_bytes + wrap_bytes) <= max_bytes * (1.0 + 1e-9):
            return _fail("COUNTER_NEGATIVE_OR_AMBIGUOUS_WRAP", resolved_unit=resolved_unit)
        delta_units = candidate_units
        wrapped = True

    delta_bytes = delta_units * resolved_unit
    rate_gbs: float | None = None
    if elapsed_s is not None:
        rate_gbs = delta_bytes / (float(elapsed_s) * 1e9)
        if max_rate_gbs is not None and rate_gbs > float(max_rate_gbs) * (1.0 + 1e-9):
            return _fail(
                "IMPOSSIBLE_DIRECTIONAL_RATE",
                delta_units=delta_units,
                delta_bytes=delta_bytes,
                resolved_unit=resolved_unit,
                rate_gbs=round(rate_gbs, 6),
                wrapped=wrapped,
                impossible_rate=True,
            )

    return {
        "ok": True,
        "valid": True,
        "delta_units": delta_units,
        "unit_bytes": resolved_unit,
        "delta_bytes": delta_bytes,
        "elapsed_s": float(elapsed_s) if elapsed_s is not None else None,
        "rate_gbs": round(rate_gbs, 6) if rate_gbs is not None else None,
        "wrapped": wrapped,
        "impossible_rate": False,
        "reason": None,
    }


# ---------------------------------------------------------------------------
# Default Read-Only System Probe Wrappers (Zero GPU Touch)
# ---------------------------------------------------------------------------

def _default_run_fn(cmd: Sequence[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError) as exc:
        return -1, "", str(exc)


def _default_read_file_fn(path: str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _default_list_dir_fn(path: str) -> list[str] | None:
    try:
        return sorted(os.listdir(path))
    except OSError:
        return None


def _default_find_library_fn(name: str) -> str | None:
    try:
        return ctypes.util.find_library(name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Sysfs / CLI Output Parsers for `probe_fabric`
# ---------------------------------------------------------------------------

def _parse_port_state(raw: str | None) -> str | None:
    if not raw:
        return None
    text = raw.strip().upper()
    for state in ("ACTIVE", "DOWN", "INIT", "ARMED", "ACTIVE_DEFER", "NOP"):
        if re.search(rf"\b(?:PORT_)?{state}\b", text):
            return state
    m = re.match(r"^\d+\s*:\s*([A-Z_]+)", text)
    if m:
        return m.group(1)
    return text or None


def _parse_mtu_int(raw: str | None) -> int | None:
    if not raw:
        return None
    m = re.search(r"(\d+)", str(raw))
    if not m:
        return None
    val = int(m.group(1))
    return val if val > 0 else None


def _parse_rate_gbps(raw: str | None) -> float | None:
    """Parse sysfs rate strings like '200 Gb/sec (4X NDR)' or '100000Mb/s'."""
    if not raw:
        return None
    text = str(raw).strip()
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(Tb|Gb|Mb)\s*/\s*(?:sec|s)\b", text, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "tb":
            return val * 1000.0
        if unit == "gb":
            return val
        if unit == "mb":
            return val / 1000.0
    m2 = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(Gbps|Mbps)\b", text, re.IGNORECASE)
    if m2:
        val = float(m2.group(1))
        unit = m2.group(2).lower()
        return val if unit == "gbps" else val / 1000.0
    return None


def _decode_gid_address(raw_gid: str) -> tuple[str | None, str | None, bool]:
    """Decode sysfs/ibv_devinfo IPv6 GID into (address, family, is_zero)."""
    text = raw_gid.strip()
    if not text:
        return None, None, True
    try:
        addr = ipaddress.IPv6Address(text)
    except ValueError:
        return None, None, False
    if int(addr) == 0:
        return None, None, True
    if addr.ipv4_mapped is not None:
        return str(addr.ipv4_mapped), "ipv4", False
    return str(addr), "ipv6", False


def _extract_vlan_from_netdev(netdev: str | None) -> int | None:
    if not netdev:
        return None
    m = re.search(r"\.(\d+)$", netdev.strip())
    if m:
        return int(m.group(1))
    return None


def _parse_ibv_devinfo(text: str) -> dict[tuple[str, int], dict[str, Any]]:
    """Parse ``ibv_devinfo -v`` into a mapping keyed by ``(hca_name, port)``."""
    results: dict[tuple[str, int], dict[str, Any]] = {}
    cur_hca: str | None = None
    cur_transport: str | None = None
    cur_board_id: str | None = None
    cur_vendor_part_id: str | None = None
    cur_port: int | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_hca = re.match(r"^hca_id:\s*(\S+)", line)
        if m_hca:
            cur_hca = m_hca.group(1)
            cur_transport = None
            cur_board_id = None
            cur_vendor_part_id = None
            cur_port = None
            continue
        if cur_hca is None:
            continue
        m_trans = re.match(r"^transport:\s*(.+)$", line)
        if m_trans and cur_port is None:
            cur_transport = m_trans.group(1).strip()
            continue
        m_board = re.match(r"^board_id:\s*(.+)$", line)
        if m_board and cur_port is None:
            cur_board_id = m_board.group(1).strip()
            continue
        m_vpid = re.match(r"^vendor_part_id:\s*(.+)$", line)
        if m_vpid and cur_port is None:
            cur_vendor_part_id = m_vpid.group(1).strip()
            continue
        m_port = re.match(r"^port:\s*(\d+)", line)
        if m_port:
            cur_port = int(m_port.group(1))
            entry = results.setdefault(
                (cur_hca, cur_port),
                {
                    "name": cur_hca,
                    "port": cur_port,
                    "ibv_transport": cur_transport,
                    "board_id": cur_board_id,
                    "vendor_part_id": cur_vendor_part_id,
                    "gids": {},
                },
            )
            if cur_transport and not entry.get("ibv_transport"):
                entry["ibv_transport"] = cur_transport
            if cur_board_id and not entry.get("board_id"):
                entry["board_id"] = cur_board_id
            if cur_vendor_part_id and not entry.get("vendor_part_id"):
                entry["vendor_part_id"] = cur_vendor_part_id
            continue
        if cur_port is None:
            continue

        entry = results[(cur_hca, cur_port)]
        m_kv = re.match(r"^([A-Za-z0-9_\[\]]+):\s*(.+)$", line)
        if not m_kv:
            continue
        key = m_kv.group(1).strip()
        val = m_kv.group(2).strip()

        if key == "state":
            entry["state"] = _parse_port_state(val)
        elif key == "max_mtu":
            entry["max_mtu"] = _parse_mtu_int(val)
        elif key == "active_mtu":
            entry["active_mtu"] = _parse_mtu_int(val)
        elif key == "qp_path_mtu":
            entry["qp_path_mtu"] = _parse_mtu_int(val)
        elif key == "link_layer":
            entry["link_layer"] = val
        elif key == "phys_state":
            entry["phys_state"] = val
        elif key == "active_width":
            mw = re.search(r"(\d+)\s*[xX]", val)
            if mw:
                entry["_active_width"] = int(mw.group(1))
        elif key == "active_speed":
            sp = _parse_rate_gbps(val)
            if sp is not None:
                entry["_active_lane_speed_gbps"] = sp
        elif key in ("max_speed", "max_link_speed"):
            msp = _parse_rate_gbps(val)
            if msp is not None:
                entry["max_speed_gbps"] = msp
        else:
            mg = re.match(r"^GID\[\s*(\d+)\s*\]$", key)
            if mg:
                idx = int(mg.group(1))
                # Value might be "0000:...:020a" or "0000:...:020a, RoCE v2"
                parts = [p.strip() for p in val.split(",")]
                gid_str = parts[0]
                gid_type = parts[1] if len(parts) > 1 else None
                addr, family, is_zero = _decode_gid_address(gid_str)
                if not is_zero:
                    entry["gids"][idx] = {
                        "index": idx,
                        "gid": gid_str,
                        "type": gid_type,
                        "netdev": None,
                        "address": addr,
                        "address_family": family,
                        "vlan": None,
                    }

    # Combine active_width * active_lane_speed_gbps when available
    for entry in results.values():
        lane_sp = entry.pop("_active_lane_speed_gbps", None)
        width = entry.pop("_active_width", None)
        if lane_sp is not None:
            entry["active_speed_gbps"] = lane_sp * float(width) if width is not None else lane_sp

    return results


def _parse_rdma_link_json(text: str) -> dict[tuple[str, int], dict[str, Any]]:
    results: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        data = json.loads(text)
    except ValueError:
        return results
    if not isinstance(data, list):
        return results
    for item in data:
        if not isinstance(item, Mapping):
            continue
        name = item.get("ifname")
        port = item.get("port")
        if not name or not _is_real_int(port):
            continue
        key = (str(name), int(port))
        results[key] = {
            "name": str(name),
            "port": int(port),
            "state": _parse_port_state(str(item.get("state") or "")),
            "phys_state": item.get("physical_state"),
            "netdev": item.get("netdev"),
        }
    return results


def _parse_rdma_link_text(text: str) -> dict[tuple[str, int], dict[str, Any]]:
    results: dict[tuple[str, int], dict[str, Any]] = {}
    pat = re.compile(
        r"link\s+(?P<name>\S+?)/(?P<port>\d+)\s+state\s+(?P<state>\S+)"
        r"(?:\s+physical_state\s+(?P<phys>\S+))?"
        r"(?:\s+netdev\s+(?P<netdev>\S+))?"
    )
    for line in text.splitlines():
        m = pat.search(line)
        if not m:
            continue
        name = m.group("name")
        port = int(m.group("port"))
        results[(name, port)] = {
            "name": name,
            "port": port,
            "state": _parse_port_state(m.group("state")),
            "phys_state": m.group("phys"),
            "netdev": m.group("netdev"),
        }
    return results


def _parse_ip_addr_json(text: str) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    try:
        data = json.loads(text)
    except ValueError:
        return results
    if not isinstance(data, list):
        return results
    for item in data:
        if not isinstance(item, Mapping):
            continue
        ifname = item.get("ifname")
        if not ifname:
            continue
        ipv4s: list[str] = []
        ipv6s: list[str] = []
        for ai in item.get("addr_info") or []:
            if not isinstance(ai, Mapping):
                continue
            fam = ai.get("family")
            local = ai.get("local")
            if not local:
                continue
            if fam == "inet":
                ipv4s.append(str(local))
            elif fam == "inet6":
                ipv6s.append(str(local))
        vlan: int | None = None
        linkinfo = item.get("linkinfo")
        if isinstance(linkinfo, Mapping):
            info_data = linkinfo.get("info_data")
            if isinstance(info_data, Mapping) and _is_real_int(info_data.get("id")):
                vlan = int(info_data["id"])
        if vlan is None:
            vlan = _extract_vlan_from_netdev(str(ifname))
        mtu = item.get("mtu")
        results[str(ifname)] = {
            "netdev": str(ifname),
            "net_mtu": int(mtu) if _is_real_int(mtu) and int(mtu) > 0 else None,
            "operstate": str(item.get("operstate")).upper() if item.get("operstate") else None,
            "ipv4": ipv4s[0] if ipv4s else None,
            "ipv6": ipv6s[0] if ipv6s else None,
            "ipv4_all": ipv4s,
            "ipv6_all": ipv6s,
            "vlan": vlan,
        }
    return results


def _parse_ethtool(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_speed = re.search(r"^\s*Speed:\s*([0-9]+(?:\.[0-9]+)?)\s*(Mb/s|Gb/s|Mbps|Gbps)", text, re.MULTILINE | re.IGNORECASE)
    if m_speed:
        val = float(m_speed.group(1))
        unit = m_speed.group(2).lower()
        out["active_speed_gbps"] = val / 1000.0 if unit.startswith("mb") else val

    # Parse Supported link modes for max supported speed
    in_supported = False
    supported_gbps: list[float] = []
    for line in text.splitlines():
        if re.match(r"^\s*Supported link modes:", line):
            in_supported = True
            rest = line.split(":", 1)[1]
        elif in_supported and re.match(r"^\s+\d+base", line):
            rest = line
        elif in_supported:
            in_supported = False
            rest = ""
        else:
            rest = ""
        if rest:
            for m_mode in re.finditer(r"(\d+)base", rest, re.IGNORECASE):
                supported_gbps.append(float(m_mode.group(1)) / 1000.0)
    if supported_gbps:
        out["max_speed_gbps"] = max(supported_gbps)

    m_link = re.search(r"^\s*Link detected:\s*(yes|no)", text, re.MULTILINE | re.IGNORECASE)
    if m_link:
        out["link_detected"] = m_link.group(1).lower() == "yes"
    return out


def _parse_mlnx_qos(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # Look for PFC configuration block:
    # priority    0   1   2   3   4   5   6   7
    # enabled     0   0   0   1   0   0   0   0
    # or: enabled 0,0,0,1,0,0,0,0
    m_pfc = re.search(r"^\s*enabled\s+([01](?:[\s,]+[01]){7})\b", text, re.MULTILINE | re.IGNORECASE)
    if m_pfc:
        bits = [int(x) for x in re.split(r"[\s,]+", m_pfc.group(1).strip()) if x]
        if len(bits) == 8:
            prios = [i for i, b in enumerate(bits) if b == 1]
            out["pfc_enabled"] = len(prios) > 0
            out["pfc_priorities"] = prios

    m_trust = re.search(r"trust\s+state\s*:\s*(\S+)", text, re.IGNORECASE)
    if m_trust:
        out["trust_mode"] = m_trust.group(1).strip().lower()

    m_ecn = re.search(r"\becn\s*(?:enabled|state)?\s*[:=]\s*(on|off|enabled|disabled|true|false|1|0)", text, re.IGNORECASE)
    if m_ecn:
        val = m_ecn.group(1).lower()
        out["ecn_enabled"] = val in ("on", "enabled", "true", "1")
    return out


def _probe_sysfs_ecn(netdev: str, read_file_fn: Callable[[str], str | None]) -> bool | None:
    """Check Mellanox/ConnectX sysfs ECN enable flags across priorities 0..7."""
    found_any = False
    enabled_any = False
    for role in ("roce_np", "roce_rp"):
        for prio in range(8):
            raw = read_file_fn(f"/sys/class/net/{netdev}/ecn/{role}/enable/{prio}")
            if raw is None:
                continue
            s = raw.strip()
            if s in ("0", "1"):
                found_any = True
                if s == "1":
                    enabled_any = True
    if not found_any:
        return None
    return enabled_any


def _probe_sysfs_infiniband(
    read_file_fn: Callable[[str], str | None],
    list_dir_fn: Callable[[str], list[str] | None],
) -> dict[tuple[str, int], dict[str, Any]]:
    results: dict[tuple[str, int], dict[str, Any]] = {}
    base = "/sys/class/infiniband"
    hcas = list_dir_fn(base)
    if not hcas:
        return results

    for hca in hcas:
        ports = list_dir_fn(f"{base}/{hca}/ports")
        if not ports:
            continue
        for p_str in ports:
            if not str(p_str).isdigit():
                continue
            port = int(p_str)
            p_base = f"{base}/{hca}/ports/{port}"
            entry: dict[str, Any] = {"name": hca, "port": port, "gids": {}, "counters": {}}

            state_raw = read_file_fn(f"{p_base}/state")
            if state_raw is not None:
                entry["state"] = _parse_port_state(state_raw)

            ll_raw = read_file_fn(f"{p_base}/link_layer")
            if ll_raw is not None and ll_raw.strip():
                entry["link_layer"] = ll_raw.strip()

            rate_raw = read_file_fn(f"{p_base}/rate")
            if rate_raw is not None:
                sp = _parse_rate_gbps(rate_raw)
                if sp is not None:
                    entry["active_speed_gbps"] = sp

            max_rate_raw = read_file_fn(f"{p_base}/max_rate") or read_file_fn(f"{base}/{hca}/max_link_speed")
            if max_rate_raw is not None:
                msp = _parse_rate_gbps(max_rate_raw)
                if msp is not None:
                    entry["max_speed_gbps"] = msp

            mtu_raw = read_file_fn(f"{p_base}/active_mtu")
            if mtu_raw is not None:
                entry["active_mtu"] = _parse_mtu_int(mtu_raw)

            max_mtu_raw = read_file_fn(f"{p_base}/max_mtu")
            if max_mtu_raw is not None:
                entry["max_mtu"] = _parse_mtu_int(max_mtu_raw)

            qp_mtu_raw = read_file_fn(f"{p_base}/qp_path_mtu")
            if qp_mtu_raw is not None:
                entry["qp_path_mtu"] = _parse_mtu_int(qp_mtu_raw)

            phys_raw = read_file_fn(f"{p_base}/phys_state")
            if phys_raw is not None and phys_raw.strip():
                entry["phys_state"] = phys_raw.strip()

            phys_id_raw = read_file_fn(f"{p_base}/phys_port_id")
            if phys_id_raw is not None and phys_id_raw.strip():
                entry["phys_port_id"] = phys_id_raw.strip()

            phys_sw_raw = read_file_fn(f"{p_base}/phys_switch_id")
            if phys_sw_raw is not None and phys_sw_raw.strip():
                entry["phys_switch_id"] = phys_sw_raw.strip()

            hca_type_raw = read_file_fn(f"{base}/{hca}/hca_type")
            if hca_type_raw is not None and hca_type_raw.strip():
                entry["hca_type"] = hca_type_raw.strip()

            board_id_raw = read_file_fn(f"{base}/{hca}/board_id")
            if board_id_raw is not None and board_id_raw.strip():
                entry["board_id"] = board_id_raw.strip()

            gid_indices = list_dir_fn(f"{p_base}/gids") or []
            for idx_str in sorted(gid_indices, key=lambda x: int(x) if str(x).isdigit() else 999999):
                if not str(idx_str).isdigit():
                    continue
                idx = int(idx_str)
                gid_raw = read_file_fn(f"{p_base}/gids/{idx}")
                if not gid_raw:
                    continue
                addr, fam, is_zero = _decode_gid_address(gid_raw)
                if is_zero:
                    continue
                g_type_raw = read_file_fn(f"{p_base}/gid_attrs/types/{idx}")
                g_ndev_raw = read_file_fn(f"{p_base}/gid_attrs/ndevs/{idx}")
                g_ndev = g_ndev_raw.strip() if g_ndev_raw and g_ndev_raw.strip() else None
                entry["gids"][idx] = {
                    "index": idx,
                    "gid": gid_raw.strip(),
                    "type": g_type_raw.strip() if g_type_raw and g_type_raw.strip() else None,
                    "netdev": g_ndev,
                    "address": addr,
                    "address_family": fam,
                    "vlan": _extract_vlan_from_netdev(g_ndev),
                }

            for cdir in ("counters", "hw_counters"):
                cnames = list_dir_fn(f"{p_base}/{cdir}") or []
                for cname in cnames:
                    cval_raw = read_file_fn(f"{p_base}/{cdir}/{cname}")
                    if cval_raw is None:
                        continue
                    s = cval_raw.strip()
                    if s.isdigit():
                        entry["counters"][cname] = int(s)

            results[(hca, port)] = entry

    return results


def _select_rocev2_gid(
    gids: list[dict[str, Any]],
    *,
    preferred_netdev: str | None = None,
    ip_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Resolve actual host-local RoCE v2 GID entry (preferring IPv4 on matching netdev)."""
    rocev2_entries = [
        g for g in gids
        if g.get("type") and re.search(r"roce\s*v?2", str(g["type"]), re.IGNORECASE)
    ]
    if not rocev2_entries:
        return None

    def _score(g: dict[str, Any]) -> tuple[int, int, int, int]:
        netdev_match = 1 if (preferred_netdev and g.get("netdev") == preferred_netdev) else 0
        has_ip_match = 0
        if ip_map and g.get("netdev") in ip_map and g.get("address"):
            ip_info = ip_map[g["netdev"]]
            if g["address"] in (ip_info.get("ipv4_all") or []) or g["address"] in (ip_info.get("ipv6_all") or []):
                has_ip_match = 1
        is_ipv4 = 1 if g.get("address_family") == "ipv4" else 0
        # Prefer matching netdev + IP match + IPv4, then lowest index deterministically
        return (netdev_match, has_ip_match, is_ipv4, -int(g["index"]))

    return max(rocev2_entries, key=_score)


def _check_library(
    lib_name: str,
    so_prefix: str,
    find_library_fn: Callable[[str], str | None],
    ldconfig_output: str | None,
) -> bool:
    found = find_library_fn(lib_name)
    if found:
        return True
    if ldconfig_output:
        if re.search(rf"\b{re.escape(so_prefix)}\.so(?:\.\d+)*\b", ldconfig_output):
            return True
    return False


_SHARED_ROCE_PORT_RE = re.compile(r"^roce(?:P\d+)?(p\d+s\d+f\d+)$")
_SHARED_NETDEV_PORT_RE = re.compile(r"^en(?:P\d+)?(p\d+s\d+f\d+np\d+)$")
_WIFI_IFACE_RE = re.compile(r"^(?:wl[a-z0-9_.-]*|wlan\d*|wifi\d*)$", re.IGNORECASE)
_KERNEL_MAJOR_RE = re.compile(r"^(\d+)\.(\d+)")


def _physical_port_group_key(
    hca_name: str,
    netdev: str | None = None,
    phys_port_id: str | None = None,
    *,
    phys_switch_id: str | None = None,
    board_id: str | None = None,
) -> tuple[str | None, str]:
    """Return ``(canonical_key, basis)`` when an HCA name/netdev/hardware ID indicates a shared physical port.

    Prefers physical hardware identifiers (``phys_port_id``, ``phys_switch_id``, ``board_id``)
    over PCI naming heuristics alone so independent devices with distinct physical IDs are not
    falsely merged across domains.
    """
    pid_s = str(phys_port_id).strip().lower() if phys_port_id and str(phys_port_id).strip() else None
    sw_s = str(phys_switch_id).strip().lower() if phys_switch_id and str(phys_switch_id).strip() else None
    bid_s = str(board_id).strip().lower() if board_id and str(board_id).strip() else None
    if pid_s:
        if sw_s:
            return f"phys:{sw_s}:{pid_s}", "hardware_id"
        return f"phys:{pid_s}", "hardware_id"
    m_hca = _SHARED_ROCE_PORT_RE.match(str(hca_name or "").strip())
    if m_hca:
        suffix = m_hca.group(1)
        if sw_s:
            return f"sw:{sw_s}:{suffix}", "hardware_id"
        if bid_s:
            return f"board:{bid_s}:{suffix}", "hardware_id"
        return suffix, "naming_heuristic"
    if netdev:
        m_nd = _SHARED_NETDEV_PORT_RE.match(str(netdev).strip())
        if m_nd:
            suffix = m_nd.group(1)
            if sw_s:
                return f"sw:{sw_s}:{suffix}", "hardware_id"
            if bid_s:
                return f"board:{bid_s}:{suffix}", "hardware_id"
            return suffix, "naming_heuristic"
    return None, "none"


def _parse_nccl_hca_filter_list(raw: str | None) -> tuple[bool, list[tuple[str, str]]]:
    """Parse ``NCCL_IB_HCA`` into ``(is_exclude_mode, rules)``.

    Follows NCCL semantics:
      - Leading ``^`` negates the list (exclude mode).
      - Leading ``=`` on an item requires exact HCA name match; otherwise prefix match.
      - Optional ``:port`` suffix is stripped for device matching.
    """
    s = str(raw or "").strip()
    if not s:
        return False, []
    exclude = s.startswith("^")
    if exclude:
        s = s[1:].strip()
    rules: list[tuple[str, str]] = []
    for tok in s.split(","):
        t = tok.strip()
        if not t:
            continue
        exact = t.startswith("=")
        if exact:
            t = t[1:].strip()
        hname = t.split(":", 1)[0].strip()
        if hname:
            rules.append(("exact" if exact else "prefix", hname))
    return exclude, rules


def _nccl_hca_matches(hca_name: str, rules: Sequence[tuple[str, str]]) -> bool:
    for mode, pat in rules:
        if mode == "exact":
            if hca_name == pat:
                return True
        else:
            if hca_name.startswith(pat):
                return True
    return False


_CX7_MODEL_RE = re.compile(r"(?:connectx[\s\-_]?7|\bcx[\-_]?7\b|\bmt4129\b|\b4129\b)", re.IGNORECASE)


def _has_connectx7_model_evidence(hcas: Sequence[Mapping[str, Any]]) -> bool:
    for h in hcas:
        for k in ("hca_type", "board_id", "vendor_part_id", "model"):
            val = h.get(k)
            if val and _CX7_MODEL_RE.search(str(val)):
                return True
    return False


def _parse_env_byte_size(raw: str | None) -> int | None:
    s = str(raw or "").strip()
    if not s:
        return None
    low = s.lower()
    for suf, mult in (("gib", 1024 ** 3), ("gb", 1024 ** 3), ("g", 1024 ** 3), ("mib", 1024 ** 2), ("mb", 1024 ** 2), ("m", 1024 ** 2), ("kib", 1024), ("kb", 1024), ("k", 1024)):
        if low.endswith(suf) and low[:-len(suf)].strip().isdigit():
            return int(low[:-len(suf)].strip()) * mult
    return int(low) if low.isdigit() else None


def _normalize_hca_filter(hca_filter: str | Sequence[str] | None) -> list[str] | None:
    """Normalize a single HCA, comma-separated HCA list, or sequence into a deduped list."""
    if hca_filter is None:
        return None
    raw_items: list[str] = []
    if isinstance(hca_filter, str):
        raw_items.extend(hca_filter.split(","))
    else:
        for item in hca_filter:
            if item is not None:
                raw_items.extend(str(item).split(","))
    cleaned = _dedupe_preserve([tok.strip() for tok in raw_items if tok and tok.strip()])
    return cleaned if cleaned else None


def _parse_proc_self_limits_memlock(text: str) -> tuple[int, int] | None:
    """Parse ``Max locked memory`` soft/hard limits (bytes; -1 = unlimited) from ``/proc/self/limits``."""
    for line in text.splitlines():
        m = re.match(
            r"^\s*Max\s+locked\s+memory\s+(?P<soft>unlimited|\d+)\s+(?P<hard>unlimited|\d+)\b",
            line,
            re.IGNORECASE,
        )
        if m:
            s_raw = m.group("soft").lower()
            h_raw = m.group("hard").lower()
            soft = -1 if s_raw == "unlimited" else int(s_raw)
            hard = -1 if h_raw == "unlimited" else int(h_raw)
            return soft, hard
    return None


def _probe_memlock_limit(
    *,
    memlock_limit_fn: Callable[[], tuple[int, int]] | None = None,
    reader: Callable[[str], str | None] | None = None,
    prefer_proc_limits: bool = False,
) -> dict[str, Any]:
    """Read process ``RLIMIT_MEMLOCK`` via injectable callback, ``resource.getrlimit``, or ``/proc/self/limits``."""
    rlim_inf = getattr(resource, "RLIM_INFINITY", -1) if resource is not None else -1
    pair: tuple[int, int] | None = None

    if memlock_limit_fn is not None:
        try:
            got = memlock_limit_fn()
            if isinstance(got, (tuple, list)) and len(got) == 2:
                pair = (int(got[0]), int(got[1]))
        except (OSError, ValueError, TypeError):
            pair = None
    else:
        if prefer_proc_limits and reader is not None:
            raw_lim = reader("/proc/self/limits")
            if raw_lim is not None:
                pair = _parse_proc_self_limits_memlock(raw_lim)
        if pair is None and resource is not None and hasattr(resource, "RLIMIT_MEMLOCK"):
            try:
                got = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                pair = (int(got[0]), int(got[1]))
            except (OSError, ValueError):
                pair = None
        if pair is None and reader is not None:
            raw_lim = reader("/proc/self/limits")
            if raw_lim is not None:
                pair = _parse_proc_self_limits_memlock(raw_lim)

    if pair is None:
        return {
            "memlock_soft_bytes": None,
            "memlock_hard_bytes": None,
            "memlock_unlimited": None,
            "low_memlock": False,
        }

    soft_raw, hard_raw = pair
    soft_unlim = bool(soft_raw < 0 or (rlim_inf is not None and soft_raw == rlim_inf))
    hard_unlim = bool(hard_raw < 0 or (rlim_inf is not None and hard_raw == rlim_inf))
    soft_bytes = None if soft_unlim else int(soft_raw)
    hard_bytes = None if hard_unlim else int(hard_raw)
    low_memlock = bool((not soft_unlim) and (soft_bytes is not None) and (soft_bytes < MIN_RDMA_MEMLOCK_BYTES))
    return {
        "memlock_soft_bytes": soft_bytes,
        "memlock_hard_bytes": hard_bytes,
        "memlock_unlimited": soft_unlim,
        "low_memlock": low_memlock,
    }


def _detect_shared_physical_port_groups(
    all_port_records: Sequence[Mapping[str, Any]],
    *,
    hca_filter: str | Sequence[str] | None = None,
    nccl_ib_hca: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect sibling PCIe functions sharing a single physical RDMA/QSFP port and single-path half-BW hazards."""
    filter_list = _normalize_hca_filter(hca_filter)
    filter_set = set(filter_list) if filter_list is not None else None
    by_pkey: dict[str, list[Mapping[str, Any]]] = {}
    pkey_basis: dict[str, str] = {}
    for rec in all_port_records:
        pkey, basis = _physical_port_group_key(
            str(rec.get("name") or ""),
            rec.get("netdev"),
            rec.get("phys_port_id"),
            phys_switch_id=rec.get("phys_switch_id"),
            board_id=rec.get("board_id"),
        )
        if pkey is None:
            continue
        by_pkey.setdefault(pkey, []).append(rec)
        pkey_basis[pkey] = basis

    nccl_excl, nccl_rules = _parse_nccl_hca_filter_list(nccl_ib_hca)
    groups: list[dict[str, Any]] = []
    advisories: list[dict[str, Any]] = []

    for pkey in sorted(by_pkey.keys()):
        members = by_pkey[pkey]
        unique_names = sorted({str(m["name"]) for m in members})
        if len(unique_names) < 2:
            continue
        active_names = sorted({str(m["name"]) for m in members if m.get("state") == "ACTIVE"})
        # Determine configured HCAs considering --hca and NCCL_IB_HCA (prefix / exact / exclude)
        configured_names = list(unique_names)
        if filter_set is not None:
            configured_names = sorted({
                str(m["name"]) for m in members
                if (m.get("name") in filter_set) or (m.get("netdev") in filter_set)
            })
        elif nccl_rules:
            if nccl_excl:
                configured_names = sorted(n for n in unique_names if not _nccl_hca_matches(n, nccl_rules))
            else:
                configured_names = sorted(n for n in unique_names if _nccl_hca_matches(n, nccl_rules))

        basis = pkey_basis.get(pkey, "naming_heuristic")
        corroborated = basis == "hardware_id"
        if corroborated:
            counter_warning = (
                "Physical-port wire byte counters (port_rcv_data/port_xmit_data) are duplicated across "
                "sibling PCIe functions sharing a physical port; DO NOT sum them across sibling HCAs "
                "(per-function rx_out_of_buffer remains independent)."
            )
        else:
            counter_warning = (
                "Tentative naming-heuristic sibling group (uncorroborated by phys_port_id/board_id): "
                "verify whether these PCIe functions share a physical port; if so, DO NOT sum "
                "duplicated port_rcv_data/port_xmit_data wire byte counters across sibling HCAs."
            )
        groups.append({
            "physical_port_key": pkey,
            "grouping_basis": basis,
            "hardware_corroborated": corroborated,
            "hcas": unique_names,
            "active_hcas": active_names,
            "configured_hcas": configured_names,
            "counter_dedup_warning": counter_warning,
        })

        if active_names:
            partial_active = len(active_names) < len(unique_names)
            partial_configured = bool(configured_names) and len(configured_names) < len(unique_names)
            if partial_active or partial_configured:
                qual = "" if corroborated else "Tentative (uncorroborated by hardware port IDs): "
                advisories.append({
                    "code": "SINGLE_PATH_HALF_BW_RISK",
                    "severity": "WARN",
                    "physical_port_key": pkey,
                    "grouping_basis": basis,
                    "hardware_corroborated": corroborated,
                    "hcas": unique_names,
                    "active_hcas": active_names,
                    "configured_hcas": configured_names,
                    "message": (
                        f"{qual}Shared physical port `{pkey}` exposes {len(unique_names)} PCIe functions ({', '.join(unique_names)}), "
                        f"but only {len(active_names)} active / {len(configured_names)} configured. "
                        "Using a single PCIe function of a multi-path physical port silently halves peak RDMA bandwidth; "
                        "enable and configure all sibling PCIe functions for full wire rate."
                    ),
                })

    return groups, advisories


def _evaluate_host_and_nccl_preflight(
    *,
    captured_env: Mapping[str, str | None],
    hcas: Sequence[Mapping[str, Any]],
    has_active_hca: bool,
    policy_mode: str,
    memory_model: str | None,
    chip_profile: Any | None,
    reader: Callable[[str], str | None],
    kernel_release: str | None,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Run read-only injectable Linux host & NCCL environment preflight diagnostics (never fails on absent procfs)."""
    advisories: list[dict[str, Any]] = []
    hazards: list[str] = []
    host_preflight: dict[str, Any] = {
        "kernel_release": kernel_release,
        "kho_off_present": None,
    }

    # 1. Linux >= 7.0 /proc/cmdline kho=off check when active RDMA HCAs exist
    if kernel_release:
        m_k = _KERNEL_MAJOR_RE.match(str(kernel_release).strip())
        if m_k and int(m_k.group(1)) >= 7 and has_active_hca:
            cmdline = reader("/proc/cmdline")
            if cmdline is not None:
                has_kho_off = bool(re.search(r"(?:^|\s)kho=off(?:\s|$)", cmdline))
                host_preflight["kho_off_present"] = has_kho_off
                if not has_kho_off:
                    advisories.append({
                        "code": "KHO_MISSING_OFF_RISK",
                        "severity": "WARN",
                        "kernel_release": str(kernel_release).strip(),
                        "message": (
                            f"Linux {str(kernel_release).strip()} (>= 7.0) with active RDMA HCAs does not include "
                            "`kho=off` in /proc/cmdline. Cmdline alone does not confirm kernel KHO/CMA config, "
                            "but kernels with KHO enabled by default and CMA=0 risk `ibv_reg_mr` ENOMEM failures "
                            "under memory pressure; verify kernel KHO settings or add `kho=off` if affected."
                        ),
                    })

    # 2. ConnectX-7 prepost receive work request hazard (ERROR only when ConnectX-7 model evidence is present; WARN otherwise)
    prepost_raw = str(captured_env.get("NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS") or "").strip().lower()
    if prepost_raw in ("1", "true", "yes"):
        cx7_confirmed = _has_connectx7_model_evidence(hcas)
        if cx7_confirmed:
            hazards.append("CX7_PREPOST_WORK_REQUEST_HAZARD")
        advisories.append({
            "code": "CX7_PREPOST_WORK_REQUEST_HAZARD",
            "severity": "ERROR" if cx7_confirmed else "WARN",
            "cx7_model_confirmed": cx7_confirmed,
            "env_key": "NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS",
            "env_value": captured_env.get("NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS"),
            "message": (
                "NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS=1 is set on a confirmed ConnectX-7 HCA: fatal hazard "
                "(causes CQ completion crash / wc.wr_id=-1). Set NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS=0 or unset it."
                if cx7_confirmed
                else "NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS=1 is set (HCA model not confirmed as ConnectX-7; "
                "this setting is fatal on ConnectX-7 HCAs—unset or set to 0 unless explicitly verified safe on your NIC)."
            ),
        })

    # 3. NCCL_PROTO allowing LL128 without ^LL128 on RoCEv2/ring fabrics
    has_active_roce = any(
        h.get("state") == "ACTIVE"
        and (h.get("transport") in ("RoCEv2", "RoCE") or str(h.get("link_layer") or "").lower() == "ethernet")
        for h in hcas
    )
    proto_raw = captured_env.get("NCCL_PROTO")
    if proto_raw is not None and str(proto_raw).strip():
        p_str = str(proto_raw).strip()
        p_low = p_str.lower()
        is_negated = p_low.startswith("^")
        tokens = [t.strip() for t in p_low.lstrip("^").split(",") if t.strip()]
        ll128_explicitly_excluded = is_negated and "ll128" in tokens
        ll128_allowed = (not ll128_explicitly_excluded) and (
            (not is_negated and "ll128" in tokens) or (is_negated and "ll128" not in tokens)
        )
        if ll128_allowed:
            advisories.append({
                "code": "NCCL_PROTO_LL128_ROCE_RISK",
                "severity": "WARN",
                "env_key": "NCCL_PROTO",
                "env_value": p_str,
                "message": (
                    f"NCCL_PROTO={p_str!r} permits LL128 without `^LL128` exclusion. On RoCEv2 / ring fabrics, "
                    "LL128 can cause severe bandwidth cliffs; set `NCCL_PROTO=^LL128` unless benchmarked clean."
                ),
            })
    elif has_active_roce:
        advisories.append({
            "code": "NCCL_PROTO_LL128_ROCE_RISK",
            "severity": "INFO",
            "env_key": "NCCL_PROTO",
            "env_value": None,
            "message": (
                "NCCL_PROTO is unset on an active RoCEv2 fabric (LL128 remains enabled by default). "
                "Consider setting `NCCL_PROTO=^LL128` on RoCEv2/ring fabrics to avoid mid-size collective cliffs."
            ),
        })

    # 4. nChannels * NCCL_BUFFSIZE vs chip L2 size
    n_ch_candidates: list[int] = []
    for ck in ("NCCL_MAX_NCHANNELS", "NCCL_MIN_NCHANNELS"):
        cv = str(captured_env.get(ck) or "").strip()
        if cv.isdigit() and int(cv) > 0:
            n_ch_candidates.append(int(cv))
    buff_bytes = _parse_env_byte_size(captured_env.get("NCCL_BUFFSIZE"))
    l2_mib = getattr(chip_profile, "l2_cache_mib", None) if chip_profile is not None else None
    if l2_mib is None and memory_model == "unified_coherent":
        l2_mib = 24.0
    if n_ch_candidates and buff_bytes is not None and l2_mib is not None and l2_mib > 0:
        n_ch = max(n_ch_candidates)
        total_buf_mib = (n_ch * buff_bytes) / (1024.0 * 1024.0)
        if total_buf_mib > float(l2_mib):
            advisories.append({
                "code": "NCCL_BUFFER_EXCEEDS_L2_WARNING",
                "severity": "WARN",
                "n_channels": n_ch,
                "buffsize_bytes": buff_bytes,
                "total_buffer_mib": round(total_buf_mib, 2),
                "l2_cache_mib": float(l2_mib),
                "message": (
                    f"NCCL channel buffer footprint ({n_ch} channels * {buff_bytes} B = {total_buf_mib:.1f} MiB) "
                    f"exceeds target GPU L2 cache ({float(l2_mib):g} MiB), risking L2 thrashing and elevated CNP/memory pressure."
                ),
            })

    # 5. Pinned NCCL_IB_GID_INDEX / NCCL_GID_INDEX drift risk
    for gk in ("NCCL_IB_GID_INDEX", "NCCL_GID_INDEX"):
        gv = str(captured_env.get(gk) or "").strip()
        if gv.isdigit():
            advisories.append({
                "code": "PINNED_GID_INDEX_DRIFT_RISK",
                "severity": "WARN",
                "env_key": gk,
                "env_value": gv,
                "message": (
                    f"{gk}={gv} pins a static RoCEv2 GID slot. Re-added IPv4 GIDs can shift to a new slot index "
                    "after peer reboots; prefer subnet-based auto-discovery (leaving GID index unset) where supported."
                ),
            })
            break

    # 6. Wireless control-plane interface check
    for sk in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
        sv = str(captured_env.get(sk) or "").strip()
        if not sv:
            continue
        is_excl = sv.startswith("^")
        if is_excl:
            continue
        for tok in sv.split(","):
            iface = tok.strip().lstrip("=")
            if iface and not iface.startswith("^") and _WIFI_IFACE_RE.match(iface):
                advisories.append({
                    "code": "CONTROL_PLANE_WIFI_RISK",
                    "severity": "WARN",
                    "env_key": sk,
                    "interface": iface,
                    "message": (
                        f"{sk} selects wireless interface `{iface}` for control-plane sockets. "
                        "Wi-Fi jitter stalls collective bootstrap and per-step RPCs; bind control-plane sockets to a wired interface."
                    ),
                })
                break

    # 7. DSCP / NCCL_IB_TC alignment under lossless PFC
    tc_raw = str(captured_env.get("NCCL_IB_TC") or "").strip()
    tc_int = int(tc_raw) if tc_raw.isdigit() else None
    any_pfc_active = any(h.get("state") == "ACTIVE" and h.get("pfc_enabled") is True for h in hcas)
    any_trust_pcp = any(h.get("state") == "ACTIVE" and str(h.get("trust_mode") or "").lower() == "pcp" for h in hcas)
    if has_active_roce and (policy_mode == "lossless_pfc" or any_pfc_active):
        if tc_int is None or tc_int == 0:
            advisories.append({
                "code": "ROCE_TC_DSCP_MISALIGNMENT",
                "severity": "WARN",
                "env_key": "NCCL_IB_TC",
                "env_value": tc_raw or None,
                "message": (
                    "Lossless PFC is active/requested on RoCEv2, but NCCL_IB_TC is unset or 0 (best-effort queue). "
                    "Unmarked traffic bypasses PFC priority queues and drops under incast; align NCCL_IB_TC "
                    "(e.g., 106 = (DSCP 26 << 2) | ECT(0)) with switch DSCP->priority PFC/ECN mappings."
                ),
            })
        elif any_trust_pcp and tc_int > 0:
            advisories.append({
                "code": "ROCE_TC_DSCP_MISALIGNMENT",
                "severity": "WARN",
                "env_key": "NCCL_IB_TC",
                "env_value": tc_raw,
                "message": (
                    f"NCCL_IB_TC={tc_raw} sets DSCP traffic class, but an active HCA reports trust_mode='pcp' instead of 'dscp'. "
                    "Align NIC trust state (`mlnx_qos --trust dscp`) with DSCP-based lossless PFC."
                ),
            })

    return advisories, hazards, host_preflight


# ---------------------------------------------------------------------------
# Public API: `probe_fabric`
# ---------------------------------------------------------------------------

def probe_fabric(
    *,
    hca_filter: str | Sequence[str] | None = None,
    chip: str | None = None,
    require_roce: bool = False,
    require_gdr: bool = False,
    policy_mode: str = "auto",
    run_fn: Callable[[Sequence[str]], tuple[int, str, str]] | None = None,
    read_file_fn: Callable[[str], str | None] | None = None,
    list_dir_fn: Callable[[str], list[str] | None] | None = None,
    env: Mapping[str, str] | None = None,
    find_library_fn: Callable[[str], str | None] | None = None,
    host_isa: str | None = None,
    kernel_release: str | None = None,
    memlock_limit_fn: Callable[[], tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Probe local RDMA / RoCEv2 / GPUDirect RDMA / NCCL fabric configuration.

    All OS/CLI/sysfs probes are injectable for 100% offline CPU-only testing.
    Missing probes never fabricate speeds, PFC/ECN flags, or line rates; they
    remain ``None`` and are listed in ``unavailable_fields``.
    """
    if policy_mode not in VALID_POLICY_MODES:
        raise ValueError(f"Invalid policy_mode {policy_mode!r}; expected one of {VALID_POLICY_MODES}")

    hca_filter_list = _normalize_hca_filter(hca_filter)
    hca_filter_set = set(hca_filter_list) if hca_filter_list is not None else None

    runner = run_fn or _default_run_fn
    reader = read_file_fn or _default_read_file_fn
    lister = list_dir_fn or _default_list_dir_fn
    env_map = env if env is not None else os.environ
    lib_finder = find_library_fn or _default_find_library_fn

    unavailable_fields: list[str] = []
    errors: list[str] = []

    resolved_host_isa = normalize_host_isa(host_isa if host_isa is not None else platform.machine())

    # Resolve optional chip profile for memory model (discrete vs unified coherent)
    resolved_chip: str | None = None
    memory_model: str | None = None
    chip_profile = None
    if chip is not None:
        try:
            chip_profile = resolve_chip_profile(chip)
            resolved_chip = chip_profile.chip_id
            memory_model = "unified_coherent" if chip_profile.unified_memory else "discrete"
        except ValueError as exc:
            resolved_chip = str(chip)
            memory_model = None
            errors.append(f"Invalid chip profile: {exc}")
            unavailable_fields.append("memory_model")
    else:
        unavailable_fields.append("memory_model")

    # 1. Probe sysfs, ibv_devinfo, rdma link, ip addr
    sysfs_ports = _probe_sysfs_infiniband(reader, lister)

    rc_ibv, out_ibv, _ = runner(["ibv_devinfo", "-v"])
    ibv_ports = _parse_ibv_devinfo(out_ibv) if rc_ibv == 0 and out_ibv.strip() else {}
    if rc_ibv != 0:
        unavailable_fields.append("probe.ibv_devinfo")

    rc_rdma_j, out_rdma_j, _ = runner(["rdma", "link", "show", "-j"])
    rdma_ports: dict[tuple[str, int], dict[str, Any]] = {}
    if rc_rdma_j == 0 and out_rdma_j.strip():
        rdma_ports = _parse_rdma_link_json(out_rdma_j)
    if not rdma_ports:
        rc_rdma_t, out_rdma_t, _ = runner(["rdma", "link", "show"])
        if rc_rdma_t == 0 and out_rdma_t.strip():
            rdma_ports = _parse_rdma_link_text(out_rdma_t)
        elif rc_rdma_j != 0:
            unavailable_fields.append("probe.rdma_link")

    rc_ip, out_ip, _ = runner(["ip", "-j", "addr"])
    ip_map = _parse_ip_addr_json(out_ip) if rc_ip == 0 and out_ip.strip() else {}
    if rc_ip != 0:
        unavailable_fields.append("probe.ip_addr")

    # Merge all discovered (hca, port) keys
    all_keys = sorted(set(sysfs_ports.keys()) | set(ibv_ports.keys()) | set(rdma_ports.keys()))

    # Env vars
    captured_env: dict[str, str | None] = {k: env_map.get(k) for k in _CAPTURED_ENV_KEYS}
    env_gid_index_raw = captured_env.get("NCCL_IB_GID_INDEX") or captured_env.get("NCCL_GID_INDEX")
    env_gid_index: int | None = None
    if env_gid_index_raw is not None and str(env_gid_index_raw).strip().isdigit():
        env_gid_index = int(str(env_gid_index_raw).strip())

    # Track unfiltered port summaries so shared-physical-port grouping still catches --hca single-path filtering
    all_port_summaries: list[dict[str, Any]] = []
    # Assemble HCA port records
    hcas: list[dict[str, Any]] = []
    for key in all_keys:
        hca_name, port_num = key
        s_rec = sysfs_ports.get(key, {})
        i_rec = ibv_ports.get(key, {})
        r_rec = rdma_ports.get(key, {})

        netdev = r_rec.get("netdev")
        # Merge GIDs (sysfs takes precedence for type/netdev, supplemented by ibv_devinfo)
        merged_gids: dict[int, dict[str, Any]] = {}
        for idx, g in (i_rec.get("gids") or {}).items():
            merged_gids[idx] = dict(g)
        for idx, g in (s_rec.get("gids") or {}).items():
            prev = merged_gids.get(idx, {})
            combined = dict(prev)
            for gk, gv in g.items():
                if gv is not None or gk not in combined:
                    combined[gk] = gv
            merged_gids[idx] = combined

        # Enrich GIDs with VLAN info from ip_map
        gid_list: list[dict[str, Any]] = []
        for idx in sorted(merged_gids.keys()):
            g = merged_gids[idx]
            g_ndev = g.get("netdev") or netdev
            if g_ndev and g_ndev in ip_map:
                if g.get("vlan") is None and ip_map[g_ndev].get("vlan") is not None:
                    g["vlan"] = ip_map[g_ndev]["vlan"]
            gid_list.append(g)

        if netdev is None:
            for g in gid_list:
                if g.get("netdev"):
                    netdev = g["netdev"]
                    break

        pre_state = s_rec.get("state") or i_rec.get("state") or r_rec.get("state")
        eff_board_id = s_rec.get("board_id") or i_rec.get("board_id")
        eff_phys_port_id = s_rec.get("phys_port_id")
        if eff_phys_port_id is None and netdev:
            _npid = read_file_fn(f"/sys/class/net/{netdev}/phys_port_id")
            if _npid is not None and _npid.strip():
                eff_phys_port_id = _npid.strip()
        eff_phys_switch_id = s_rec.get("phys_switch_id")
        if eff_phys_switch_id is None and netdev:
            _nswid = read_file_fn(f"/sys/class/net/{netdev}/phys_switch_id")
            if _nswid is not None and _nswid.strip():
                eff_phys_switch_id = _nswid.strip()
        eff_hca_type = s_rec.get("hca_type")
        eff_vendor_part_id = i_rec.get("vendor_part_id")
        all_port_summaries.append({
            "name": hca_name,
            "port": port_num,
            "netdev": netdev,
            "state": pre_state,
            "phys_port_id": eff_phys_port_id,
            "phys_switch_id": eff_phys_switch_id,
            "board_id": eff_board_id,
        })

        if hca_filter_set is not None and (hca_name not in hca_filter_set and netdev not in hca_filter_set):
            continue

        state = s_rec.get("state") or i_rec.get("state") or r_rec.get("state")
        link_layer = s_rec.get("link_layer") or i_rec.get("link_layer")
        active_mtu = s_rec.get("active_mtu") or i_rec.get("active_mtu")
        max_mtu = s_rec.get("max_mtu") or i_rec.get("max_mtu")
        qp_path_mtu = s_rec.get("qp_path_mtu") or i_rec.get("qp_path_mtu")
        active_speed_gbps = s_rec.get("active_speed_gbps")
        if active_speed_gbps is None:
            active_speed_gbps = i_rec.get("active_speed_gbps")
        max_speed_gbps = s_rec.get("max_speed_gbps")
        if max_speed_gbps is None:
            max_speed_gbps = i_rec.get("max_speed_gbps")

        # Netdev IP / ethtool / mlnx_qos enrichment
        ip_info = ip_map.get(netdev) if netdev else None
        net_mtu = ip_info.get("net_mtu") if ip_info else None
        ipv4 = ip_info.get("ipv4") if ip_info else None
        ipv6 = ip_info.get("ipv6") if ip_info else None
        vlan = ip_info.get("vlan") if ip_info else _extract_vlan_from_netdev(netdev)

        pfc_enabled: bool | None = None
        pfc_priorities: list[int] | None = None
        ecn_enabled: bool | None = None
        trust_mode: str | None = None

        if netdev:
            rc_eth, out_eth, _ = runner(["ethtool", netdev])
            if rc_eth == 0 and out_eth.strip():
                eth_info = _parse_ethtool(out_eth)
                if active_speed_gbps is None and eth_info.get("active_speed_gbps") is not None:
                    active_speed_gbps = eth_info["active_speed_gbps"]
                if max_speed_gbps is None and eth_info.get("max_speed_gbps") is not None:
                    max_speed_gbps = eth_info["max_speed_gbps"]
            else:
                unavailable_fields.append(f"hca.{hca_name}.ethtool")

            rc_qos, out_qos, _ = runner(["mlnx_qos", "-i", netdev])
            if rc_qos == 0 and out_qos.strip():
                qos_info = _parse_mlnx_qos(out_qos)
                pfc_enabled = qos_info.get("pfc_enabled")
                pfc_priorities = qos_info.get("pfc_priorities")
                ecn_enabled = qos_info.get("ecn_enabled")
                trust_mode = qos_info.get("trust_mode")
            else:
                unavailable_fields.append(f"hca.{hca_name}.mlnx_qos")

            if ecn_enabled is None:
                ecn_enabled = _probe_sysfs_ecn(netdev, reader)

        # Resolve host-local RoCE v2 GID
        rocev2_entry = _select_rocev2_gid(gid_list, preferred_netdev=netdev, ip_map=ip_map)
        rocev2_gid_index = rocev2_entry["index"] if rocev2_entry is not None else None
        if rocev2_entry is not None:
            if ipv4 is None and rocev2_entry.get("address_family") == "ipv4":
                ipv4 = rocev2_entry.get("address")
            if ipv6 is None and rocev2_entry.get("address_family") == "ipv6":
                ipv6 = rocev2_entry.get("address")
            if vlan is None and rocev2_entry.get("vlan") is not None:
                vlan = rocev2_entry.get("vlan")

        # Determine transport label
        if link_layer and link_layer.lower() == "ethernet":
            transport = "RoCEv2" if rocev2_gid_index is not None else "RoCE"
        elif link_layer and link_layer.lower() == "infiniband":
            transport = "InfiniBand"
        else:
            transport = i_rec.get("ibv_transport")

        # On non-ACTIVE (e.g., cableless DOWN or missing state) ports, Linux sysfs
        # `/ports/1/rate` can report a kernel placeholder (e.g. 40 Gb/sec 4X QDR);
        # do not treat it as an active link speed unless the port is confirmed ACTIVE.
        if state != "ACTIVE":
            active_speed_gbps = None

        theoretical_line_rate_gbs = (
            round(active_speed_gbps / 8.0, 6) if active_speed_gbps is not None else None
        )

        # Track unavailable fields explicitly (zero fabrication)
        if active_speed_gbps is None:
            unavailable_fields.append(f"hca.{hca_name}.active_speed_gbps")
            unavailable_fields.append(f"hca.{hca_name}.theoretical_line_rate_gbs")
        if max_speed_gbps is None:
            unavailable_fields.append(f"hca.{hca_name}.max_speed_gbps")
        if pfc_enabled is None:
            unavailable_fields.append(f"hca.{hca_name}.pfc_enabled")
        if ecn_enabled is None:
            unavailable_fields.append(f"hca.{hca_name}.ecn_enabled")

        # Evaluate degraded reasons (fail-closed link & policy invariants)
        degraded_reasons: list[str] = []
        if state is None:
            unavailable_fields.append(f"hca.{hca_name}.state")
            degraded_reasons.append("LINK_STATE_UNKNOWN")
        elif state != "ACTIVE":
            degraded_reasons.append(f"LINK_NOT_ACTIVE:{state}")

        if state == "ACTIVE" and active_speed_gbps is not None and max_speed_gbps is not None:
            if active_speed_gbps < max_speed_gbps * (1.0 - 1e-6):
                degraded_reasons.append(
                    f"LINK_DOWN_SPEED:{active_speed_gbps:g}Gbps<{max_speed_gbps:g}Gbps"
                )

        if active_mtu is not None:
            if active_mtu < 4096:
                degraded_reasons.append(f"ACTIVE_MTU_SUBOPTIMAL:{active_mtu}<4096")
            if qp_path_mtu is not None and qp_path_mtu > active_mtu:
                degraded_reasons.append(
                    f"QP_PATH_MTU_EXCEEDS_ACTIVE_MTU:{qp_path_mtu}>{active_mtu}"
                )
            if net_mtu is not None and active_mtu > net_mtu:
                degraded_reasons.append(
                    f"ACTIVE_MTU_EXCEEDS_NET_MTU:{active_mtu}>{net_mtu}"
                )
            if qp_path_mtu is not None and net_mtu is not None and qp_path_mtu > net_mtu:
                degraded_reasons.append(
                    f"QP_PATH_MTU_EXCEEDS_NET_MTU:{qp_path_mtu}>{net_mtu}"
                )

        # Validate explicit NCCL_GID_INDEX against host-local GID table
        if env_gid_index is not None and gid_list:
            matched = next((g for g in gid_list if g["index"] == env_gid_index), None)
            if matched is None:
                degraded_reasons.append(f"NCCL_GID_INDEX_EMPTY:{env_gid_index}")
            else:
                gtype = str(matched.get("type") or "")
                if link_layer and link_layer.lower() == "ethernet" and not re.search(r"roce\s*v?2", gtype, re.IGNORECASE):
                    degraded_reasons.append(f"NCCL_GID_INDEX_NOT_ROCEV2:{env_gid_index}")
                if netdev and matched.get("netdev") and matched["netdev"] != netdev:
                    degraded_reasons.append(
                        f"NCCL_GID_INDEX_NETDEV_MISMATCH:{matched['netdev']}!={netdev}"
                    )

        # Policy mode checks (lossless PFC vs approved lossy ECN)
        if policy_mode == "lossless_pfc":
            if pfc_enabled is False:
                degraded_reasons.append("PFC_DISABLED_UNDER_LOSSLESS_POLICY")
        elif policy_mode == "lossy_ecn":
            # Missing or disabled PFC is explicitly permitted under lossy_ecn
            if ecn_enabled is False:
                degraded_reasons.append("ECN_DISABLED_UNDER_LOSSY_ECN_POLICY")

        hca_entry: dict[str, Any] = {
            "name": hca_name,
            "transport": transport,
            "port": port_num,
            "state": state,
            "link_layer": link_layer,
            "active_speed_gbps": active_speed_gbps,
            "max_speed_gbps": max_speed_gbps,
            "theoretical_line_rate_gbs": theoretical_line_rate_gbs,
            "active_mtu": active_mtu,
            "max_mtu": max_mtu,
            "qp_path_mtu": qp_path_mtu,
            "net_mtu": net_mtu,
            "netdev": netdev,
            "ipv4": ipv4,
            "ipv6": ipv6,
            "vlan": vlan,
            "rocev2_gid_index": rocev2_gid_index,
            "rocev2_gid_entry": rocev2_entry,
            "gids": gid_list,
            "pfc_enabled": pfc_enabled,
            "pfc_priorities": pfc_priorities,
            "ecn_enabled": ecn_enabled,
            "trust_mode": trust_mode,
            "counters": s_rec.get("counters") or {},
            "degraded_reasons": _dedupe_preserve(degraded_reasons),
        }
        if eff_hca_type:
            hca_entry["hca_type"] = eff_hca_type
        if eff_board_id:
            hca_entry["board_id"] = eff_board_id
        if eff_vendor_part_id:
            hca_entry["vendor_part_id"] = eff_vendor_part_id
        hcas.append(hca_entry)

    # Switch-side QoS/PFC/ECN proof cannot be established from host-local probes alone.
    switch_policy_verified: bool | None = None
    unavailable_fields.append("switch_policy_verified")

    # 2. GPUDirect RDMA / Memory Model inspection
    proc_modules = reader("/proc/modules")
    if proc_modules is not None:
        nvidia_peermem_loaded: bool | None = bool(
            re.search(r"^nvidia_peermem\b", proc_modules, re.MULTILINE)
        )
    else:
        nvidia_peermem_loaded = None
        unavailable_fields.append("gpudirect_rdma.nvidia_peermem_loaded")

    dmabuf_supported: bool | None = None
    dmabuf_raw = reader("/sys/kernel/mm/dma_buf/supported")
    if dmabuf_raw is not None:
        s = dmabuf_raw.strip().lower()
        if s in ("1", "y", "yes", "true"):
            dmabuf_supported = True
        elif s in ("0", "n", "no", "false"):
            dmabuf_supported = False
    if dmabuf_supported is None and lister("/sys/kernel/dmabuf") is not None:
        dmabuf_supported = True
    if dmabuf_supported is None and out_ibv and re.search(r"\bdmabuf\b", out_ibv, re.IGNORECASE):
        dmabuf_supported = True
    if dmabuf_supported is None:
        unavailable_fields.append("gpudirect_rdma.dmabuf_supported")

    gdr_notes: list[str] = []
    if memory_model == "unified_coherent":
        gdr_mode = "unified_memory_coherent"
        gdr_available: bool | None = True
        bw_str = (
            f"{chip_profile.peak_dram_bw_gbs:g} GB/s"
            if chip_profile is not None and chip_profile.peak_dram_bw_gbs is not None
            else "unified"
        )
        mem_type = (
            chip_profile.memory_type
            if chip_profile is not None and chip_profile.memory_type
            else "LPDDR5X"
        )
        gdr_notes.append(
            f"Unified {mem_type} host/GPU pool: NIC DMA shares the {bw_str} memory bus with GPU (no discrete BAR1 / nvidia_peermem required)."
        )
    else:
        if nvidia_peermem_loaded is True:
            gdr_mode = "nvidia_peermem"
            gdr_available = True
            gdr_notes.append("Discrete GPU GPUDirect RDMA via nvidia_peermem (BAR1).")
        elif dmabuf_supported is True:
            gdr_mode = "dmabuf"
            gdr_available = True
            gdr_notes.append("Discrete GPU GPUDirect RDMA via kernel dma-buf.")
        elif nvidia_peermem_loaded is False and dmabuf_supported is False:
            gdr_mode = "unavailable"
            gdr_available = False
            gdr_notes.append("Neither nvidia_peermem nor dma-buf detected for discrete GPUDirect RDMA.")
        else:
            gdr_mode = "unknown"
            gdr_available = None
            gdr_notes.append("GPUDirect RDMA capability could not be verified from available probes.")

    gpudirect_rdma = {
        "mode": gdr_mode,
        "gdr_available": gdr_available,
        "nvidia_peermem_loaded": nvidia_peermem_loaded,
        "dmabuf_supported": dmabuf_supported,
        "notes": gdr_notes,
    }

    # 3. NCCL / Verbs / DOCA libraries & env vars
    ldconfig_out: str | None = None
    if find_library_fn is None:
        rc_ld, out_ld, _ = runner(["ldconfig", "-p"])
        if rc_ld == 0 and out_ld:
            ldconfig_out = out_ld

    libnccl_found = _check_library("nccl", "libnccl", lib_finder, ldconfig_out)
    libibverbs_found = _check_library("ibverbs", "libibverbs", lib_finder, ldconfig_out)
    libdoca_rdma_found = _check_library("doca_rdma", "libdoca_rdma", lib_finder, ldconfig_out)

    ib_disabled = str(captured_env.get("NCCL_IB_DISABLE") or "").strip().lower() in ("1", "true", "yes")
    net_socket = str(captured_env.get("NCCL_NET") or "").strip().lower() == "socket"
    ucx_tls = str(captured_env.get("UCX_TLS") or "").strip().lower()
    ucx_tcp_only = bool(ucx_tls) and set(re.split(r"[\s,]+", ucx_tls)) <= {"tcp", "self", "sm", "shm"}
    has_active_hca = any(h.get("state") == "ACTIVE" for h in hcas)

    tcp_fallback_risk = bool(ib_disabled or net_socket or ucx_tcp_only or not has_active_hca)

    # 3b. Shared physical-port multi-function HCA detection & injectable Linux/NCCL preflight
    shared_physical_port_groups, dual_path_advisories = _detect_shared_physical_port_groups(
        all_port_summaries,
        hca_filter=hca_filter_list,
        nccl_ib_hca=captured_env.get("NCCL_IB_HCA"),
    )
    eff_kernel_release = kernel_release
    if eff_kernel_release is None:
        raw_osrel = reader("/proc/sys/kernel/osrelease")
        if raw_osrel is not None and raw_osrel.strip():
            eff_kernel_release = raw_osrel.strip()
        elif read_file_fn is None:
            eff_kernel_release = platform.release() or None
    env_advisories, nccl_hazards, host_preflight = _evaluate_host_and_nccl_preflight(
        captured_env=captured_env,
        hcas=hcas,
        has_active_hca=has_active_hca,
        policy_mode=policy_mode,
        memory_model=memory_model,
        chip_profile=chip_profile,
        reader=reader,
        kernel_release=eff_kernel_release,
    )

    # 3c. Injectable RLIMIT_MEMLOCK preflight check
    memlock_info = _probe_memlock_limit(
        memlock_limit_fn=memlock_limit_fn,
        reader=reader,
        prefer_proc_limits=(read_file_fn is not None),
    )
    host_preflight["memlock_soft_bytes"] = memlock_info["memlock_soft_bytes"]
    host_preflight["memlock_hard_bytes"] = memlock_info["memlock_hard_bytes"]
    host_preflight["memlock_unlimited"] = memlock_info["memlock_unlimited"]
    diag_codes: list[str] = []
    extra_advisories: list[dict[str, Any]] = []
    if has_active_hca and memlock_info["low_memlock"]:
        diag_codes.append("LOW_MEMLOCK_LIMIT")
        extra_advisories.append({
            "code": "LOW_MEMLOCK_LIMIT",
            "severity": "WARN",
            "memlock_soft_bytes": memlock_info["memlock_soft_bytes"],
            "memlock_hard_bytes": memlock_info["memlock_hard_bytes"],
            "recommended_min_bytes": MIN_RDMA_MEMLOCK_BYTES,
            "message": (
                f"Process RLIMIT_MEMLOCK soft limit ({memlock_info['memlock_soft_bytes']} bytes) is below "
                f"64 MiB ({MIN_RDMA_MEMLOCK_BYTES} bytes) while active RDMA HCAs are present. "
                "RDMA memory registration (ibv_reg_mr) may fail with ENOMEM; raise memlock (e.g. `ulimit -l unlimited`)."
            ),
        })

    # 3d. Separate unprivileged policy/ECN/switch-policy/DMA-BUF visibility gaps from hard link failures
    dedup_unavailable = _dedupe_preserve(unavailable_fields)
    policy_unavailable_fields = [
        f
        for f in dedup_unavailable
        if f == "switch_policy_verified"
        or f.endswith((".mlnx_qos", ".pfc_enabled", ".ecn_enabled"))
        or f in ("gpudirect_rdma.dmabuf_supported", "gpudirect_rdma.nvidia_peermem_loaded")
    ]
    if policy_unavailable_fields:
        diag_codes.append("POLICY_VISIBILITY_UNAVAILABLE")

    preflight_advisories = [*dual_path_advisories, *env_advisories, *extra_advisories]

    nccl_info = {
        "libnccl_found": libnccl_found,
        "libibverbs_found": libibverbs_found,
        "libdoca_rdma_found": libdoca_rdma_found,
        "env": captured_env,
        "tcp_fallback_risk": tcp_fallback_risk,
        "hazards": nccl_hazards,
    }

    # 4. Determine fabric_health & requirements
    active_hcas = [h for h in hcas if h.get("state") == "ACTIVE"]
    unused_down_hcas = [
        h["name"]
        for h in hcas
        if hca_filter_set is None and active_hcas and h.get("state") is not None and h.get("state") != "ACTIVE"
    ]
    evaluated_hcas = active_hcas if (hca_filter_set is None and active_hcas) else hcas

    # Report explicit HCA filter mismatches instead of silently dropping missing requested siblings
    missing_requested_hcas: list[str] = []
    if hca_filter_list is not None:
        matched_tokens = {h["name"] for h in hcas} | {h["netdev"] for h in hcas if h.get("netdev")}
        missing_requested_hcas = [req for req in hca_filter_list if req not in matched_tokens]
        if missing_requested_hcas:
            diag_codes.append("HCA_FILTER_MISMATCH")
            errors.append(
                f"HCA_FILTER_MISMATCH: Requested HCA(s) not found on host: {', '.join(missing_requested_hcas)}."
            )

    hard_link_failures: list[str] = []
    cumulative_error_counters: list[str] = []
    for h in evaluated_hcas:
        for reason in h.get("degraded_reasons") or []:
            hard_link_failures.append(f"{h['name']}:{reason}")
        cnts = h.get("counters") or {}
        if isinstance(cnts, Mapping):
            for err_cnt in _ERROR_COUNTER_NAMES:
                cv = cnts.get(err_cnt)
                if _is_real_int(cv) and int(cv) > 0:
                    entry = f"{h['name']}:COUNTER_ERROR:{err_cnt}={int(cv)}"
                    hard_link_failures.append(entry)
                    cumulative_error_counters.append(entry)

    if not hcas:
        fabric_health = "UNAVAILABLE"
    elif (
        any(h["degraded_reasons"] for h in evaluated_hcas)
        or bool(hard_link_failures)
        or bool(missing_requested_hcas)
        or tcp_fallback_risk
        or bool(nccl_hazards)
    ):
        fabric_health = "DEGRADED"
    else:
        fabric_health = "HEALTHY"

    if require_roce:
        has_active_roce = any(
            h.get("state") == "ACTIVE"
            and (
                h.get("transport") == "RoCEv2"
                or (
                    str(h.get("link_layer") or "").lower() == "ethernet"
                    and h.get("rocev2_gid_index") is not None
                )
            )
            for h in hcas
        )
        if not has_active_roce or ib_disabled or net_socket:
            errors.append("REQUIRE_ROCE_UNSATISFIED: No active RoCEv2 HCA available or RDMA disabled.")

    if require_gdr:
        if gdr_available is not True:
            errors.append("REQUIRE_GDR_UNSATISFIED: GPUDirect RDMA / unified coherent memory not verified.")

    ok = fabric_health == "HEALTHY" and len(errors) == 0
    exit_code = 0 if ok else 2
    memlock_source = "injected" if memlock_limit_fn is not None else "local_process"

    return {
        "schema": FABRIC_SCHEMA,
        "ok": ok,
        "host_isa": resolved_host_isa,
        "chip": resolved_chip,
        "memory_model": memory_model,
        "policy_mode": policy_mode,
        "switch_policy_verified": switch_policy_verified,
        "memlock_soft_bytes": memlock_info["memlock_soft_bytes"],
        "memlock_hard_bytes": memlock_info["memlock_hard_bytes"],
        "memlock_unlimited": memlock_info["memlock_unlimited"],
        "memlock_source": memlock_source,
        "hcas": hcas,
        "unused_down_hcas": unused_down_hcas,
        "missing_requested_hcas": missing_requested_hcas,
        "shared_physical_port_groups": shared_physical_port_groups,
        "gpudirect_rdma": gpudirect_rdma,
        "nccl": nccl_info,
        "host_preflight": host_preflight,
        "preflight_advisories": preflight_advisories,
        "diagnostics": {
            "codes": _dedupe_preserve(diag_codes),
            "policy_visibility_unavailable": bool(policy_unavailable_fields),
            "policy_unavailable_fields": policy_unavailable_fields,
            "hard_link_failures": _dedupe_preserve(hard_link_failures),
            "cumulative_error_counters": _dedupe_preserve(cumulative_error_counters),
            "counter_scope": "cumulative_sysfs",
        },
        "fabric_health": fabric_health,
        "unavailable_fields": dedup_unavailable,
        "errors": errors,
        "exit_code": exit_code,
    }


def exit_code_for_fabric(report: Mapping[str, Any]) -> int:
    """Return canonical CLI exit code for a ``cuda-xray-fabric/1`` report."""
    if _is_real_int(report.get("exit_code")):
        return int(report["exit_code"])
    if report.get("ok") is True and report.get("fabric_health") == "HEALTHY":
        return 0
    return 2


# ---------------------------------------------------------------------------
# Transport & Benchmark Output Parsers (All Offline-Testable)
# ---------------------------------------------------------------------------

_NCCL_CHANNEL_DECL_RE = re.compile(
    r"NCCL\s+INFO\s+Channel\s+(?P<ch>\d+)\s*/\s*(?P<total>\d+)\s*:",
    re.IGNORECASE,
)

_NCCL_EDGE_RE = re.compile(
    r"NCCL\s+INFO\s+Channel\s+(?P<ch>\d+)(?:\s*/\s*(?P<subch>\d+))?\s*:\s*"
    r"(?P<src>\d+)(?:\[(?P<src_dev>[^\]]+)\])?\s*->\s*"
    r"(?P<dst>\d+)(?:\[(?P<dst_dev>[^\]]+)\])?"
    r"(?:\s*\[(?P<dir>send|receive|recv)\])?"
    r"\s+via\s+(?P<via>\S+)",
    re.IGNORECASE,
)

_NCCL_BOOTSTRAP_RE = re.compile(
    r"NCCL\s+INFO\s+(?:Bootstrap|NET/Socket|NET/IB|NET/OFI|NET/UCX)\s*:\s*Using\s+(.+)",
    re.IGNORECASE,
)

_NCCL_USING_NET_RE = re.compile(
    r"NCCL\s+INFO\s+Using\s+network\s+(\S+)",
    re.IGNORECASE,
)

_NCCL_RANK_PREFIX_RE = re.compile(
    r"^(?P<host>[A-Za-z0-9._-]+):(?P<pid>\d+):(?P<tid>\d+)\s+\[(?P<gpu>\d+)\]",
)

_NCCL_PURE_DIAG_RE = re.compile(
    r"^(?:[A-Za-z0-9._-]+:\d+:\d+\s+\[\d+\]\s+)?NCCL\s+(?:INFO|WARN)\b.*$"
)
_NCCL_MARKER_RE = re.compile(r"NCCL\s+(?:INFO|WARN)\b")
_NCCL_TAIL_RANK_PREFIX_RE = re.compile(
    r"(?P<host>[A-Za-z0-9._-]+):(?P<pid>\d+):(?P<tid>\d+)\s+\[\d+\]\s+$"
)
_NCCL_GLUED_NUM_HOST_RE = re.compile(
    r"^(?P<num>[+-]?(?:\d+\.\d+|\d+))(?P<real_host>[A-Za-z][A-Za-z0-9._-]*)$"
)
_NCCL_CONT_METRIC_RE = re.compile(
    r"^(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|N/A|NA|-)$",
    re.IGNORECASE,
)
_NCCL_DTYPE_TOKENS: frozenset[str] = frozenset({
    "char", "int8", "uint8", "int32", "uint32", "int64", "uint64",
    "half", "float", "double", "bf16", "fp16", "fp32", "fp64",
    "fp8_e4m3", "fp8_e5m2", "float8_e4m3", "float8_e5m2",
})
_NCCL_REDOP_TOKENS: frozenset[str] = frozenset({
    "sum", "prod", "min", "max", "avg", "none", "n/a", "-",
})
_NCCL_GLUED_WORD_TOKENS: tuple[str, ...] = tuple(
    sorted((_NCCL_DTYPE_TOKENS | _NCCL_REDOP_TOKENS) - {"-"}, key=len, reverse=True)
)


def _split_inline_nccl_diag(raw_line: str) -> tuple[str, str | None]:
    """Split a line into ``(non_diag_prefix, nccl_diag_or_None)``.

    Never lets a glued ``host:pid:tid [gpu] NCCL INFO`` prefix absorb preceding
    numeric (e.g. ``15.10node-a:...`` or ``-1node-a:...``) or dtype/redop
    (e.g. ``floatnode-a:...``) columns from an ``nccl-tests`` data row.
    """
    stripped = raw_line.strip()
    if not stripped or ("NCCL INFO" not in stripped and "NCCL WARN" not in stripped):
        return stripped, None

    m_marker = _NCCL_MARKER_RE.search(stripped)
    if m_marker is None:
        return stripped, None

    before = stripped[: m_marker.start()]
    if not before.strip():
        return "", stripped[m_marker.start():].strip()

    m_tail = _NCCL_TAIL_RANK_PREFIX_RE.search(before)
    if m_tail is not None:
        host_start = m_tail.start("host")
        host_tok = m_tail.group("host")
        pre_host = before[:host_start].strip()
        # Pure diagnostic line starting at column 0 with host:pid:tid [gpu] NCCL ...
        # (unless host_tok itself has an unambiguously glued float/signed number like `15.10node-a` or `-1node-a`)
        if not pre_host:
            m_num0 = _NCCL_GLUED_NUM_HOST_RE.match(host_tok)
            if m_num0 is not None and ("." in m_num0.group("num") or m_num0.group("num").startswith(("+", "-"))):
                diag_start = host_start + m_num0.start("real_host")
                return m_num0.group("num"), stripped[diag_start:].strip()
            return "", stripped

        # Check if host_tok was glued directly onto a preceding numeric or dtype/redop token
        # (either on the start of a data row OR on a continuation fragment of a split data row).
        pre_parts = pre_host.split()
        first_tok = pre_parts[0] if pre_parts else ""
        looks_like_data_frag = bool(
            pre_parts
            and (
                first_tok.isdigit()
                or _NCCL_CONT_METRIC_RE.match(first_tok)
                or first_tok.lower() in _NCCL_DTYPE_TOKENS
                or first_tok.lower() in _NCCL_REDOP_TOKENS
            )
        )
        if looks_like_data_frag:
            m_num = _NCCL_GLUED_NUM_HOST_RE.match(host_tok)
            if m_num is not None:
                prefix = f"{pre_host} {m_num.group('num')}".strip()
                diag_start = host_start + m_num.start("real_host")
                return prefix, stripped[diag_start:].strip()
            h_low = host_tok.lower()
            for wtok in _NCCL_GLUED_WORD_TOKENS:
                if h_low.startswith(wtok) and len(host_tok) > len(wtok) and host_tok[len(wtok)].isalpha():
                    prefix = f"{pre_host} {host_tok[:len(wtok)]}".strip()
                    diag_start = host_start + len(wtok)
                    return prefix, stripped[diag_start:].strip()

        return pre_host, stripped[host_start:].strip()

    # No host:pid:tid [gpu] prefix; split right at NCCL INFO/WARN marker
    return before.strip(), stripped[m_marker.start():].strip()


def _is_nccl_partial_row_prefix(prefix: str, *, expected_cols: int | None = None) -> bool:
    """Return True if ``prefix`` looks like the incomplete start of a split nccl-tests data row."""
    parts = prefix.split()
    if not parts or not parts[0].isdigit():
        return False
    max_partial = (expected_cols - 1) if expected_cols is not None else 12
    if len(parts) > max_partial:
        return False
    if len(parts) >= 2 and not parts[1].isdigit():
        return False
    if len(parts) >= 3 and parts[2].lower() not in _NCCL_DTYPE_TOKENS:
        return False
    if len(parts) >= 4 and parts[3].lower() not in _NCCL_REDOP_TOKENS:
        return False
    return True


def _is_valid_nccl_row_continuation(prefix_parts: list[str], cont_parts: list[str]) -> bool:
    """Return True iff ``cont_parts`` are plausible remaining columns for ``prefix_parts``.

    Never glues two distinct rows together, while allowing malformed metric tokens
    (such as ``bad`` in a ``#wrong`` column) to remain attached to their row so the
    strict row validator rejects them fail-closed rather than dropping them.
    """
    if not cont_parts:
        return False
    combined = prefix_parts + cont_parts
    if len(combined) > 13:
        return False
    # Never glue two distinct rows together
    if (
        len(cont_parts) >= 4
        and cont_parts[0].isdigit()
        and cont_parts[1].isdigit()
        and cont_parts[2].lower() in _NCCL_DTYPE_TOKENS
    ):
        return False
    if len(combined) >= 2 and not combined[1].isdigit():
        return False
    if len(combined) >= 3 and combined[2].lower() not in _NCCL_DTYPE_TOKENS:
        return False
    if len(combined) >= 4 and combined[3].lower() not in _NCCL_REDOP_TOKENS:
        return False
    # Require at least one valid numeric metric token in continuation (or dtype/redop if split early)
    if len(prefix_parts) >= 4:
        has_metric = any(_NCCL_CONT_METRIC_RE.match(tok) for tok in cont_parts)
        if not has_metric:
            return False
    return True


def _detect_nccl_table_layout(header_line: str) -> tuple[bool | None, int | None]:
    """Parse ``# size count type redop [root] time algbw busbw #wrong [time algbw busbw #wrong]``."""
    low = header_line.lstrip("#").strip().lower()
    toks = low.split()
    if len(toks) < 8 or toks[0] != "size" or toks[1] != "count" or toks[2] != "type":
        return None, None
    has_root = "root" in toks[3:6]
    time_cols = sum(1 for t in toks if t == "time")
    if time_cols >= 2:
        return has_root, (13 if has_root else 12)
    if time_cols == 1:
        return has_root, (9 if has_root else 8)
    return has_root, None


def _demux_nccl_tests_lines(text: str) -> tuple[list[str], list[str]]:
    """Demux combined stdout/stderr into ``(table_lines, nccl_diag_lines)``.

    Preserves every ``NCCL INFO`` / ``NCCL WARN`` diagnostic line verbatim for
    transport/channel/env extraction and cleanly rejoins ``nccl-tests`` data rows
    split either by an inline diagnostic OR by a standalone ``NCCL INFO`` / ``NCCL WARN``
    line between newline-terminated row fragments. Never joins lines that were NOT
    separated by an NCCL diagnostic.
    """
    table_lines: list[str] = []
    diag_lines: list[str] = []

    expected_cols: int | None = None
    pending_prefix: str | None = None
    pending_interrupted = False

    def _flush_pending() -> None:
        nonlocal pending_prefix, pending_interrupted
        if pending_prefix is not None:
            table_lines.append(pending_prefix)
            pending_prefix = None
            pending_interrupted = False

    for raw_line in text.splitlines():
        prefix, diag = _split_inline_nccl_diag(raw_line)
        if diag is not None:
            diag_lines.append(diag)
            if not prefix:
                # Standalone NCCL diagnostic line: if a partial data row was buffered on the
                # preceding line, mark it interrupted so its continuation can rejoin cleanly.
                if pending_prefix is not None:
                    pending_interrupted = True
                continue
            # Inline diagnostic split this line after `prefix`
            if pending_prefix is not None and pending_interrupted:
                p_parts = pending_prefix.split()
                c_parts = prefix.split()
                if _is_valid_nccl_row_continuation(p_parts, c_parts):
                    pending_prefix = f"{pending_prefix} {prefix}"
                    pending_interrupted = True
                    continue
                _flush_pending()
            if _is_nccl_partial_row_prefix(prefix, expected_cols=expected_cols):
                pending_prefix = prefix
                pending_interrupted = True
            else:
                table_lines.append(prefix)
            continue

        # Non-diagnostic line
        if not prefix:
            continue
        if prefix.startswith("#"):
            _flush_pending()
            _has_r, det_cols = _detect_nccl_table_layout(prefix)
            if det_cols is not None:
                expected_cols = det_cols
            table_lines.append(prefix)
            continue

        if pending_prefix is not None and pending_interrupted:
            p_parts = pending_prefix.split()
            c_parts = prefix.split()
            if _is_valid_nccl_row_continuation(p_parts, c_parts):
                combined = f"{pending_prefix} {prefix}"
                comb_len = len(combined.split())
                full_target = expected_cols if expected_cols is not None else 12
                if comb_len >= full_target:
                    table_lines.append(combined)
                    pending_prefix = None
                    pending_interrupted = False
                else:
                    pending_prefix = combined
                    pending_interrupted = False
                continue
            _flush_pending()
        elif pending_prefix is not None:
            # Previous partial row was NOT interrupted by an NCCL diagnostic -> flush as-is!
            _flush_pending()

        # Buffer an incomplete partial row ONLY so a subsequent standalone NCCL INFO/WARN line
        # can mark it interrupted; if the next line is non-diagnostic, it flushes unjoined.
        parts = prefix.split()
        is_complete_row = (
            (expected_cols is not None and len(parts) == expected_cols)
            or (expected_cols is None and len(parts) in (8, 9, 12, 13))
        )
        if not is_complete_row and _is_nccl_partial_row_prefix(prefix, expected_cols=expected_cols):
            pending_prefix = prefix
            pending_interrupted = False
        else:
            table_lines.append(prefix)

    _flush_pending()
    return table_lines, diag_lines


def classify_nccl_transport_subtype(via: str) -> str:
    """Classify an NCCL channel ``via`` token into a fine-grained intra/inter-node subtype.

    Recognizes: ``p2p_ipc``, ``p2p_cumem``, ``p2p_direct``, ``p2p_other``,
    ``shm``, ``nvls``, ``net_ib``, ``net_socket``, ``unknown``.
    """
    low = via.strip().lower()
    segs = [s for s in low.split("/") if s]
    if not segs:
        return "unknown"
    head = segs[0]
    rest = segs[1:]
    if segs[:2] in (["net", "socket"], ["net", "tcp"]) or head in ("socket", "tcp"):
        return "net_socket"
    if segs[:2] in (["net", "ib"], ["net", "rdma"], ["net", "roce"]) or head in ("ib", "rdma", "roce"):
        return "net_ib"
    if segs[:2] == ["net", "ofi"] and any(
        s in ("rdma", "efa", "ib") or s.startswith(("rdma_", "efa_", "ib_")) for s in segs[2:]
    ):
        return "net_ib"
    if head == "nvls" or (head == "p2p" and any(s == "nvls" for s in rest)):
        return "nvls"
    if head == "shm":
        return "shm"
    if head == "p2p":
        if any(s == "ipc" or s.startswith("ipc") for s in rest):
            return "p2p_ipc"
        if any(s == "cumem" or s.startswith("cumem") for s in rest):
            return "p2p_cumem"
        if any(s == "direct" or s.startswith("direct") for s in rest):
            return "p2p_direct"
        return "p2p_other"
    if head in ("direct", "nvl", "nvlink"):
        return "p2p_direct"
    return "unknown"


def _classify_nccl_via(via: str) -> tuple[str, bool]:
    """Classify an NCCL channel ``via`` transport token into ``(category, gdr)`` on strict segment boundaries."""
    low = via.strip().lower()
    segs = [s for s in low.split("/") if s]
    if not segs:
        return "unknown_transport", False
    gdr = any(s in ("gdr", "gdrdma") or s.startswith("gdrdma") for s in segs[1:]) or ("gdr" in segs)
    if segs[:2] in (["net", "socket"], ["net", "tcp"]) or segs[:1] in (["socket"], ["tcp"]):
        return "socket", False
    if segs[:2] in (["net", "ib"], ["net", "rdma"], ["net", "roce"]) or segs[:1] in (["ib"], ["rdma"], ["roce"]):
        return "rdma", gdr
    if segs[:2] == ["net", "ofi"] and any(
        s in ("rdma", "efa", "ib") or s.startswith(("rdma_", "efa_", "ib_")) for s in segs[2:]
    ):
        return "rdma", gdr
    if segs[:1] in (["p2p"], ["shm"], ["direct"], ["nvl"], ["nvlink"], ["nvls"]):
        return "local", False
    return "unknown_transport", False


def parse_nccl_debug_transport(
    log_text: str,
    *,
    counter_deltas: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse rank-separated NCCL INFO/INIT/NET/GRAPH logs for payload transport proof.

    Key fail-closed invariants:
      - Socket bootstrap (``Bootstrap : Using ...`` or ``NET/Socket : Using ...``)
        alone does NOT trigger ``socket`` when all payload data channels use IB/RDMA.
      - Even ONE payload ``Socket`` data channel invalidates RDMA-only status
        (``mixed`` or ``socket``, with ``tcp_fallback_detected=True``).
      - Missing, incomplete, or truncated channel evidence returns ``unknown``
        (never guesses RDMA).
      - If ``counter_deltas`` is supplied and contradicts RDMA traffic (invalid or
        zero data bytes for a non-trivial transfer), RDMA cannot be verified.
    """
    edges: list[dict[str, Any]] = []
    bootstrap_transports: list[str] = []
    declared_totals: list[int] = []
    declared_channels: set[int] = set()
    observed_channels: set[int] = set()
    observed_net_ib_dev_indices: set[int] = set()
    observed_ib_dev_map: dict[int, str] = {}
    using_networks: list[str] = []
    reasons: list[str] = []

    truncated = False
    forced_socket_env = False
    unknown_plugin_seen = False

    if not isinstance(log_text, str) or not log_text.strip():
        return {
            "transport_status": "unknown",
            "tcp_fallback_detected": False,
            "gdr_verified": False,
            "bootstrap_transports": [],
            "declared_channels": [],
            "observed_channels": [],
            "missing_channels": [],
            "observed_net_ib_dev_indices": [],
            "observed_ib_hca_names": [],
            "observed_ib_dev_map": {},
            "edge_coverage": {
                "total_edges": 0,
                "rdma_edges": 0,
                "socket_edges": 0,
                "local_edges": 0,
                "unknown_edges": 0,
                "gdr_edges": 0,
                "complete": False,
            },
            "local_transport_breakdown": {
                "p2p_ipc": 0,
                "p2p_cumem": 0,
                "p2p_direct": 0,
                "p2p_other": 0,
                "shm": 0,
                "nvls": 0,
                "net_ib": 0,
                "net_socket": 0,
                "unknown": 0,
            },
            "shm_fallback_detected": False,
            "nvls_detected": False,
            "edges": [],
            "counter_corroborated": None,
            "reasons": ["EMPTY_NCCL_LOG"],
        }

    for raw_line in log_text.splitlines():
        prefix_part, inline_diag = _split_inline_nccl_diag(raw_line)
        line = inline_diag if inline_diag is not None else prefix_part
        if not line:
            continue

        if re.search(r"\btruncated\b|\.\.\.\s*log\s+cut", line, re.IGNORECASE):
            truncated = True
            reasons.append("LOG_TRUNCATED")

        if re.search(r"\bNCCL_IB_DISABLE\s*=\s*(?:1|true|yes)\b", line, re.IGNORECASE) or re.search(
            r"\bNCCL_NET\s*=\s*Socket\b", line, re.IGNORECASE
        ):
            forced_socket_env = True

        # Capture NCCL NET/IB active HCA inventory lines, e.g.:
        # `NCCL INFO NET/IB : Using [0]mlx5_0:1/RoCE [1]mlx5_1:1/RoCE`
        if re.search(r"NET/IB\s*:\s*Using\b", line, re.IGNORECASE):
            for dev_idx_s, dev_name in re.findall(r"\[(\d+)\]([A-Za-z0-9._-]+):\d+", line):
                observed_ib_dev_map[int(dev_idx_s)] = dev_name

        m_boot = _NCCL_BOOTSTRAP_RE.search(line)
        if m_boot:
            bootstrap_transports.append(m_boot.group(0))

        m_net = _NCCL_USING_NET_RE.search(line)
        if m_net:
            net_name = m_net.group(1).strip()
            using_networks.append(net_name)
            if net_name.lower() not in _KNOWN_NCCL_PLUGINS:
                unknown_plugin_seen = True
                reasons.append(f"UNKNOWN_NCCL_NET_PLUGIN:{net_name}")

        m_edge = _NCCL_EDGE_RE.search(line)
        if m_edge:
            ch_id = int(m_edge.group("ch"))
            subch_raw = m_edge.group("subch")
            src = int(m_edge.group("src"))
            dst = int(m_edge.group("dst"))
            direction = (m_edge.group("dir") or "data").lower()
            if direction == "recv":
                direction = "receive"
            via = m_edge.group("via")
            category, gdr = _classify_nccl_via(via)
            subtype = classify_nccl_transport_subtype(via)
            if category == "rdma":
                m_ib_idx = re.match(r"^(?:NET/(?:IB|RDMA|RoCE)|IB|RDMA|RoCE)/(\d+)(?:/|$)", via.strip(), re.IGNORECASE)
                if m_ib_idx:
                    observed_net_ib_dev_indices.add(int(m_ib_idx.group(1)))
            observed_channels.add(ch_id)

            prefix_m = _NCCL_RANK_PREFIX_RE.match(line)
            reporter = (
                {
                    "host": prefix_m.group("host"),
                    "pid": int(prefix_m.group("pid")),
                    "gpu": int(prefix_m.group("gpu")),
                }
                if prefix_m
                else None
            )
            edge_rec: dict[str, Any] = {
                "channel": ch_id,
                "src": src,
                "dst": dst,
                "direction": direction,
                "via": via,
                "category": category,
                "subtype": subtype,
                "gdr": gdr,
                "reporter": reporter,
            }
            if subch_raw is not None:
                edge_rec["subchannel"] = int(subch_raw)
            edges.append(edge_rec)
        elif "->" not in line and not re.search(r"\bvia\b", line, re.IGNORECASE):
            m_decl = _NCCL_CHANNEL_DECL_RE.search(line)
            if m_decl:
                ch_id = int(m_decl.group("ch"))
                total = int(m_decl.group("total"))
                declared_channels.add(ch_id)
                if total > 0:
                    declared_totals.append(total)

    # Determine expected channel set from Channel XX/YY declarations
    expected_channels: set[int] = set(declared_channels)
    if declared_totals:
        max_total = max(declared_totals)
        expected_channels.update(range(max_total))
    missing_channels = sorted(expected_channels - observed_channels)
    complete_coverage = bool(edges) and len(missing_channels) == 0 and not truncated
    if missing_channels:
        reasons.append(f"MISSING_CHANNEL_EDGES:{missing_channels}")

    # Evaluate optional counter corroboration
    counter_corroborated: bool | None = None
    if counter_deltas is not None:
        if counter_deltas.get("valid") is False or counter_deltas.get("ok") is False:
            counter_corroborated = False
            reasons.append("COUNTER_DELTA_INVALID")
        else:
            tx_b = counter_deltas.get("tx_bytes", counter_deltas.get("delta_bytes"))
            rx_b = counter_deltas.get("rx_bytes")
            total_b = 0
            has_byte_metric = False
            for val in (tx_b, rx_b):
                if _is_real_number(val):
                    has_byte_metric = True
                    total_b += int(val)
            if has_byte_metric:
                if total_b > 0:
                    counter_corroborated = True
                else:
                    counter_corroborated = False
                    reasons.append("COUNTER_ZERO_RDMA_BYTES")

    rdma_edges = sum(1 for e in edges if e["category"] == "rdma")
    socket_edges = sum(1 for e in edges if e["category"] == "socket")
    local_edges = sum(1 for e in edges if e["category"] == "local")
    unknown_edges = sum(1 for e in edges if e["category"] == "unknown_transport")
    gdr_edges = sum(1 for e in edges if e["gdr"])

    tcp_fallback_detected = False
    if edges:
        if socket_edges > 0 and (rdma_edges > 0 or local_edges > 0):
            transport_status = "mixed"
            tcp_fallback_detected = True
            reasons.append("MIXED_SOCKET_AND_NON_SOCKET_PAYLOAD_EDGES")
        elif socket_edges > 0:
            transport_status = "socket"
            tcp_fallback_detected = True
            reasons.append("SOCKET_PAYLOAD_EDGES")
        elif unknown_edges > 0 or unknown_plugin_seen:
            transport_status = "unknown"
            reasons.append("UNKNOWN_PAYLOAD_TRANSPORT")
        elif rdma_edges > 0:
            if not complete_coverage or counter_corroborated is False:
                transport_status = "unknown"
                if not complete_coverage:
                    reasons.append("INCOMPLETE_RDMA_CHANNEL_COVERAGE")
            else:
                transport_status = "rdma_verified"
        elif local_edges > 0:
            transport_status = "local_only" if complete_coverage else "unknown"
        else:
            transport_status = "unknown"
    else:
        # No payload edges parsed: never guess RDMA!
        if any(n.lower() == "socket" for n in using_networks) and not truncated:
            transport_status = "socket"
            tcp_fallback_detected = True
            reasons.append("USING_NETWORK_SOCKET_NO_CHANNELS")
        else:
            transport_status = "unknown"
            if forced_socket_env:
                tcp_fallback_detected = True
                reasons.append("FORCED_SOCKET_ENV")
            else:
                reasons.append("NO_PAYLOAD_CHANNEL_EDGES")

    gdr_verified = transport_status == "rdma_verified" and gdr_edges == rdma_edges and rdma_edges > 0

    local_breakdown: dict[str, int] = {
        "p2p_ipc": 0,
        "p2p_cumem": 0,
        "p2p_direct": 0,
        "p2p_other": 0,
        "shm": 0,
        "nvls": 0,
        "net_ib": 0,
        "net_socket": 0,
        "unknown": 0,
    }
    for e in edges:
        st = str(e.get("subtype") or classify_nccl_transport_subtype(str(e.get("via") or "")))
        local_breakdown[st] = local_breakdown.get(st, 0) + 1
    nvls_detected = bool(
        local_breakdown["nvls"] > 0
        or re.search(r"NCCL\s+INFO\b.*\b(?:Using\s+NVLS|NVLS\s+enabled|via\s+NVLS)\b", log_text, re.IGNORECASE)
    )
    shm_fallback_detected = local_breakdown["shm"] > 0

    return {
        "transport_status": transport_status,
        "tcp_fallback_detected": tcp_fallback_detected,
        "gdr_verified": gdr_verified,
        "bootstrap_transports": bootstrap_transports,
        "declared_channels": sorted(expected_channels),
        "observed_channels": sorted(observed_channels),
        "missing_channels": missing_channels,
        "observed_net_ib_dev_indices": sorted(observed_net_ib_dev_indices),
        "observed_ib_hca_names": sorted(set(observed_ib_dev_map.values())),
        "observed_ib_dev_map": dict(observed_ib_dev_map),
        "edge_coverage": {
            "total_edges": len(edges),
            "rdma_edges": rdma_edges,
            "socket_edges": socket_edges,
            "local_edges": local_edges,
            "unknown_edges": unknown_edges,
            "gdr_edges": gdr_edges,
            "complete": complete_coverage,
        },
        "local_transport_breakdown": local_breakdown,
        "shm_fallback_detected": shm_fallback_detected,
        "nvls_detected": nvls_detected,
        "edges": edges,
        "counter_corroborated": counter_corroborated,
        "reasons": _dedupe_preserve(reasons),
    }


def _parse_nccl_tests_detailed(
    text: str,
    *,
    collective: str = "all_reduce",
    ranks: int | None = None,
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Parse ``nccl-tests`` tabular output strictly, returning ``(points, malformed_errors, wrong_in_malformed)``."""
    canonical = normalize_collective_name(collective)
    detected_ranks: set[int] = set()
    points: list[dict[str, Any]] = []
    malformed_errors: list[str] = []
    wrong_in_malformed = False

    declared_has_root: bool | None = None
    declared_cols: int | None = None
    inferred_cols: int | None = None
    inferred_has_root: bool | None = None

    def _f(tok: str) -> float | None:
        try:
            v = float(tok)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    def _wrong_strict(tok: str) -> tuple[bool, int | None]:
        """Parse a #wrong cell strictly: returns (valid, count_or_None). Never coerces invalid strings to 0!"""
        if tok.upper() in ("N/A", "NA", "-"):
            return True, None
        try:
            iv = int(tok)
            if iv < 0:
                return False, None
            return True, iv
        except ValueError:
            return False, None

    table_lines, _diag_lines = _demux_nccl_tests_lines(text)
    for line in table_lines:
        if not line:
            continue
        if line.startswith("#"):
            m_rank = re.search(r"#\s*Rank\s+(\d+)\b", line)
            if m_rank:
                detected_ranks.add(int(m_rank.group(1)))
            has_r, det_cols = _detect_nccl_table_layout(line)
            if det_cols is not None:
                declared_has_root = has_r
                declared_cols = det_cols
            continue

        parts = line.split()
        # Identify whether this non-comment line is an attempted nccl-tests data row (or dangling numeric row)
        looks_like_row = bool(parts and (parts[0].isdigit() or _f(parts[0]) is not None))
        if not looks_like_row:
            continue

        if len(parts) < 8 or not parts[0].isdigit() or not parts[1].isdigit():
            malformed_errors.append(f"Malformed or truncated nccl-tests row ({len(parts)} cols): {line!r}")
            continue

        size_b = int(parts[0])
        count = int(parts[1])
        dtype = parts[2]
        redop = parts[3]
        if size_b <= 0 or count <= 0 or dtype.lower() not in _NCCL_DTYPE_TOKENS or redop.lower() not in _NCCL_REDOP_TOKENS:
            malformed_errors.append(f"Invalid size/count/dtype/redop in nccl-tests row: {line!r}")
            continue

        # Validate exact column count against declared table layout (or canonical widths)
        if declared_cols is not None:
            if len(parts) != declared_cols:
                # Preserve any visible non-zero #wrong error in truncated rows
                idx_probe = 5 if declared_has_root else 4
                if len(parts) > idx_probe + 3:
                    w_ok, w_val = _wrong_strict(parts[idx_probe + 3])
                    if w_ok and (w_val or 0) > 0:
                        wrong_in_malformed = True
                malformed_errors.append(
                    f"Truncated or misaligned nccl-tests row (got {len(parts)} cols, expected {declared_cols}): {line!r}"
                )
                continue
            idx = 5 if declared_has_root else 4
        else:
            if len(parts) not in (8, 9, 12, 13):
                malformed_errors.append(
                    f"Truncated or invalid column count ({len(parts)}) in nccl-tests row: {line!r}"
                )
                continue
            if inferred_cols is not None and len(parts) != inferred_cols:
                idx_probe = 5 if inferred_has_root else 4
                if len(parts) > idx_probe + 3:
                    w_ok, w_val = _wrong_strict(parts[idx_probe + 3])
                    if w_ok and (w_val or 0) > 0:
                        wrong_in_malformed = True
                malformed_errors.append(
                    f"Inconsistent column count ({len(parts)} vs table width {inferred_cols}) in headerless nccl-tests row: {line!r}"
                )
                continue
            if len(parts) in (9, 13):
                idx = 5
            else:
                # 12-col or 8-col row MUST NOT have a negative root token at index 4
                try:
                    if int(parts[4]) < 0:
                        if len(parts) > 8:
                            w_ok, w_val = _wrong_strict(parts[8])
                            if w_ok and (w_val or 0) > 0:
                                wrong_in_malformed = True
                        malformed_errors.append(
                            f"Truncated root-column nccl-tests row ({len(parts)} cols with root={parts[4]!r}): {line!r}"
                        )
                        continue
                except ValueError:
                    pass
                idx = 4
            if inferred_cols is None:
                inferred_cols = len(parts)
                inferred_has_root = (idx == 5)

        if idx == 5:
            try:
                int(parts[4])
            except ValueError:
                malformed_errors.append(f"Invalid integer root column {parts[4]!r} in nccl-tests row: {line!r}")
                continue

        rest = parts[idx:]
        if len(rest) not in (4, 8):
            malformed_errors.append(f"Invalid metric column count ({len(rest)}) in nccl-tests row: {line!r}")
            continue

        t_oop = _f(rest[0])
        alg_oop = _f(rest[1])
        bus_oop = _f(rest[2])
        w_oop_ok, wrong_oop = _wrong_strict(rest[3])
        if t_oop is None or t_oop <= 0.0 or alg_oop is None or alg_oop < 0.0 or bus_oop is None or bus_oop < 0.0 or not w_oop_ok:
            if w_oop_ok and (wrong_oop or 0) > 0:
                wrong_in_malformed = True
            malformed_errors.append(f"Malformed out-of-place metrics in nccl-tests row: {line!r}")
            continue

        has_in_place = len(rest) == 8
        if has_in_place:
            t_ip = _f(rest[4])
            alg_ip = _f(rest[5])
            bus_ip = _f(rest[6])
            w_ip_ok, wrong_ip = _wrong_strict(rest[7])
            if t_ip is None or t_ip <= 0.0 or alg_ip is None or alg_ip < 0.0 or bus_ip is None or bus_ip < 0.0 or not w_ip_ok:
                if (wrong_oop or 0) > 0 or (w_ip_ok and (wrong_ip or 0) > 0):
                    wrong_in_malformed = True
                malformed_errors.append(f"Malformed in-place metrics in nccl-tests row: {line!r}")
                continue
            time_us = t_ip
            algbw = alg_ip
            busbw = bus_ip
            in_place = True
            # Never collapse unavailable (None / N/A / -) verification counts to 0!
            if wrong_oop is None or wrong_ip is None:
                wrong_total: int | None = None
                if (wrong_oop or 0) > 0 or (wrong_ip or 0) > 0:
                    wrong_in_malformed = True
            else:
                wrong_total = wrong_oop + wrong_ip
            out_of_place = {
                "time_us": t_oop,
                "algbw_gbs": alg_oop,
                "busbw_gbs": bus_oop,
                "wrong_count": wrong_oop,
            }
        else:
            time_us = t_oop
            algbw = alg_oop
            busbw = bus_oop
            in_place = False
            wrong_total = wrong_oop
            out_of_place = None

        eff_ranks = ranks if ranks is not None else (len(detected_ranks) if len(detected_ranks) >= 2 else None)
        if (algbw is None or busbw is None) and eff_ranks is not None and eff_ranks >= 2:
            rates = compute_collective_rates(canonical, eff_ranks, size_b, time_us)
            if algbw is None:
                algbw = round(rates["algbw_gbs"], 6)
            if busbw is None:
                busbw = round(rates["busbw_gbs"], 6)

        pt: dict[str, Any] = {
            "bytes": size_b,
            "count": count,
            "dtype": dtype,
            "redop": redop,
            "time_us": time_us,
            "algbw_gbs": algbw,
            "busbw_gbs": busbw,
            "in_place": in_place,
            "wrong_count": wrong_total,
        }
        if out_of_place is not None:
            pt["out_of_place"] = out_of_place
        points.append(pt)

    return points, malformed_errors, wrong_in_malformed


def parse_nccl_tests_output(
    text: str,
    *,
    collective: str = "all_reduce",
    ranks: int | None = None,
) -> list[dict[str, Any]]:
    """Parse ``nccl-tests`` (``all_reduce_perf``, etc.) tabular stdout into points."""
    points, _malformed, _wrong_m = _parse_nccl_tests_detailed(text, collective=collective, ranks=ranks)
    return points


def _normalize_tool_family_tag(raw: Any) -> str | None:
    """Normalize an explicit ``tool_family``/``tool``/``source`` string into a canonical family."""
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    if not s:
        return None
    if "doca" in s:
        return "doca_perftest"
    if "ibverbs" in s:
        return "ibverbs_ring"
    if (
        "rdma_perftest" in s
        or "rdma-perftest" in s
        or s == "perftest"
        or s.startswith(("ib_", "ib-"))
        or s in ("rdma_write_bw", "rdma_read_bw", "rdma_write_lat", "rdma_read_lat", "send_bw", "send_lat")
    ):
        return "rdma_perftest"
    if "nccl" in s or s in (
        "all_reduce_perf",
        "all_gather_perf",
        "reduce_scatter_perf",
        "alltoall_perf",
        "broadcast_perf",
        "reduce_perf",
    ):
        return "nccl_tests"
    # Preserve unknown explicit tags verbatim so they fail closed against expected families
    return s


_JSON_BASE_RATE_SPECS: tuple[tuple[str, float], ...] = (
    ("bw_gbs", 1.0),
    ("bw_gbps", 8.0),
    ("bw_mbs", 1000.0),
    ("busbw_gbs", 1.0),
    ("algbw_gbs", 1.0),
)
_JSON_AVG_RATE_SPECS: tuple[tuple[str, float], ...] = (
    ("bw_avg_gbs", 1.0),
    ("bw_avg_gbps", 8.0),
    ("bw_avg_mbs", 1000.0),
)
_JSON_PEAK_RATE_SPECS: tuple[tuple[str, float], ...] = (
    ("bw_peak_gbs", 1.0),
    ("bw_peak_gbps", 8.0),
    ("bw_peak_mbs", 1000.0),
)
_JSON_ALL_RATE_SPECS: tuple[tuple[str, float], ...] = (
    *_JSON_BASE_RATE_SPECS,
    *_JSON_AVG_RATE_SPECS,
    *_JSON_PEAK_RATE_SPECS,
)
_JSON_TIME_KEYS: tuple[str, ...] = ("time_us", "t_avg_us", "avg_lat_us", "lat_us")


def _extract_json_metadata(text: str) -> tuple[bool, set[str], set[str], int]:
    """Inspect JSON benchmark output for explicit tool families, collectives, and invalid rows.

    Returns ``(is_json, explicit_families, explicit_collectives, invalid_row_count)``.
    Checks BOTH top-level metadata and EVERY row in ``results``/``points``/array payloads.
    """
    stripped = text.strip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return False, set(), set(), 0
    try:
        payload = json.loads(stripped)
    except ValueError:
        return False, set(), set(), 0

    families: set[str] = set()
    collectives: set[str] = set()
    invalid_rows = 0

    def _collect_tags(obj: Mapping[str, Any]) -> None:
        for k in ("tool_family", "source_tool_family", "tool", "source"):
            tag = _normalize_tool_family_tag(obj.get(k))
            if tag is not None:
                families.add(tag)
        coll = obj.get("collective")
        if isinstance(coll, str) and coll.strip():
            collectives.add(normalize_collective_name(coll))

    rows: list[Any] = []
    if isinstance(payload, Mapping):
        schema = str(payload.get("schema") or "")
        if schema == IBVERBS_LEDGER_SCHEMA:
            families.add("ibverbs_ring")
        ops = payload.get("operations")
        if isinstance(ops, list) and any(isinstance(op, Mapping) and "wr_seq" in op for op in ops):
            families.add("ibverbs_ring")
        _collect_tags(payload)
        raw_rows = payload.get("results")
        if raw_rows is None:
            raw_rows = payload.get("points")
        if isinstance(raw_rows, list):
            rows = raw_rows
    elif isinstance(payload, list):
        rows = payload

    for row in rows:
        if not isinstance(row, Mapping):
            invalid_rows += 1
            continue
        _collect_tags(row)
        b_val = row.get("bytes", row.get("msg_size", row.get("size")))
        has_bytes = _is_real_int(b_val) and int(b_val) > 0
        has_bw = False
        has_time = False
        has_bad_metric = False
        for k, _div in _JSON_ALL_RATE_SPECS:
            if k in row and row[k] is not None:
                if _is_real_number(row[k]) and float(row[k]) > 0.0:
                    has_bw = True
                else:
                    has_bad_metric = True
        for k in _JSON_TIME_KEYS:
            if k in row and row[k] is not None:
                if _is_real_number(row[k]) and float(row[k]) > 0.0:
                    has_time = True
                else:
                    has_bad_metric = True
        if has_bad_metric or not (has_bytes and (has_bw or has_time)):
            invalid_rows += 1

    return True, families, collectives, invalid_rows


def _detect_log_tool_family(text: str) -> str | None:
    """Detect explicit tool family markers across the entire benchmark output (rejects mixed families)."""
    is_json, json_fams, _json_colls, _invalid = _extract_json_metadata(text)
    if is_json:
        if len(json_fams) == 1:
            return next(iter(json_fams))
        if len(json_fams) > 1:
            return "CONFLICTING_TOOL_FAMILIES"
        return None

    found: set[str] = set()
    is_doca = bool(re.search(r"\bdoca[_\-\s]perftest\b|\bDOCA\s+RDMA\b", text, re.IGNORECASE))
    if is_doca:
        found.add("doca_perftest")
    has_explicit_ib_bin = bool(re.search(
        r"\b(?:RDMA_(?:Write|Read|Send)_(?:BW|Lat)|"
        r"ib_write_bw|ib_write_lat|ib_read_bw|ib_read_lat|ib_send_bw|ib_send_lat)\b",
        text,
        re.IGNORECASE,
    ))
    has_generic_perftest = bool(
        re.search(r"\b(?:RDMA[\s_]+(?:Write|Read|Send)[\s_]+(?:BW|Lat)|Send[\s_]+(?:BW|Lat))\b", text, re.IGNORECASE)
        or re.search(r"#bytes\s+#iterations\s+(?:BW|MsgRate|t_min|t_avg)", text, re.IGNORECASE)
    )
    if has_explicit_ib_bin or (has_generic_perftest and not is_doca):
        found.add("rdma_perftest")
    _nccl_row_re = re.compile(
        r"(?m)^\s*\d+\s+\d+\s+"
        r"(?:char|int8|uint8|int32|uint32|int64|uint64|half|float|double|bf16|fp16|fp32|fp64|fp8_e4m3|fp8_e5m2|float8_e4m3|float8_e5m2)\s+"
        r"(?:sum|prod|min|max|avg|none|n/a|-)(?:\s|$)",
        re.IGNORECASE,
    )
    if (
        re.search(r"\bNCCL\s+(?:INFO|WARN)\b", text, re.IGNORECASE)
        or re.search(r"#\s+size\s+count\s+type\s+redop\b", text, re.IGNORECASE)
        or _nccl_row_re.search(text)
    ):
        found.add("nccl_tests")

    if len(found) > 1:
        return "CONFLICTING_TOOL_FAMILIES"
    if len(found) == 1:
        return next(iter(found))
    return None


def detect_perftest_tool_family(text: str, tool_hint: str | None = None) -> str:
    """Identify whether a perftest output came from ``doca_perftest`` or ``rdma_perftest``."""
    explicit = _detect_log_tool_family(text)
    if explicit in ("doca_perftest", "rdma_perftest"):
        return explicit
    if tool_hint:
        low = tool_hint.strip().lower()
        if "doca" in low:
            return "doca_perftest"
        if low.startswith("ib"):
            return "rdma_perftest"
    return "rdma_perftest"


def _bw_to_decimal_gbs(val: float, unit_str: str) -> float | None:
    """Convert a bandwidth measurement to decimal GB/s while preserving bit ('b') vs byte ('B') case.

    Returns ``None`` on unrecognized/unsupported unit strings rather than silently defaulting to MB/s.
    """
    raw = unit_str.strip()
    if not raw:
        return None
    # Exact case-sensitive prefix+unit matching to preserve GBps (bytes) vs Gbps (bits)
    exact_map: dict[str, float] = {
        "GiB/s": (1024.0 ** 3) / 1e9,
        "GiB/sec": (1024.0 ** 3) / 1e9,
        "GiBps": (1024.0 ** 3) / 1e9,
        "GB/s": 1.0,
        "GB/sec": 1.0,
        "GBps": 1.0,
        "Gb/s": 1.0 / 8.0,
        "Gb/sec": 1.0 / 8.0,
        "Gbps": 1.0 / 8.0,
        "Gbit/s": 1.0 / 8.0,
        "Gbit/sec": 1.0 / 8.0,
        "Gbits/s": 1.0 / 8.0,
        "Gbits/sec": 1.0 / 8.0,
        "gbps": 1.0 / 8.0,
        "gbit/s": 1.0 / 8.0,
        "gbits/sec": 1.0 / 8.0,
        "MiB/s": (1024.0 ** 2) / 1e9,
        "MiB/sec": (1024.0 ** 2) / 1e9,
        "MiBps": (1024.0 ** 2) / 1e9,
        "MB/s": 1.0 / 1000.0,
        "MB/sec": 1.0 / 1000.0,
        "MBps": 1.0 / 1000.0,
        "Mb/s": 1.0 / 8000.0,
        "Mb/sec": 1.0 / 8000.0,
        "Mbps": 1.0 / 8000.0,
        "Mbit/s": 1.0 / 8000.0,
        "Mbit/sec": 1.0 / 8000.0,
        "Mbits/s": 1.0 / 8000.0,
        "Mbits/sec": 1.0 / 8000.0,
        "mbps": 1.0 / 8000.0,
        "mbit/s": 1.0 / 8000.0,
        "mbits/sec": 1.0 / 8000.0,
        "KiB/s": 1024.0 / 1e9,
        "KiB/sec": 1024.0 / 1e9,
        "KB/s": 1.0 / 1e6,
        "KB/sec": 1.0 / 1e6,
        "KBps": 1.0 / 1e6,
        "Kb/s": 1.0 / 8e6,
        "Kb/sec": 1.0 / 8e6,
        "Kbps": 1.0 / 8e6,
        "B/s": 1.0 / 1e9,
        "B/sec": 1.0 / 1e9,
        "Bps": 1.0 / 1e9,
        "b/s": 1.0 / 8e9,
        "b/sec": 1.0 / 8e9,
        "bps": 1.0 / 8e9,
    }
    scale = exact_map.get(raw)
    if scale is not None:
        return val * scale
    return None


def _collect_mapping_rate_conflicts(
    mapping: Mapping[str, Any],
    *,
    prefix: str = "",
) -> tuple[list[float], list[float], list[float], dict[str, float], list[str]]:
    """Extract normalized base/avg/peak rates and detect any conflicting rate aliases within one dict."""
    obs: dict[str, float] = {}
    base_rates: list[float] = []
    for rkey, div in _JSON_BASE_RATE_SPECS:
        if _is_real_number(mapping.get(rkey)) and float(mapping[rkey]) > 0.0:
            norm_r = float(mapping[rkey]) / div
            base_rates.append(norm_r)
            obs[f"{prefix}{rkey}"] = round(norm_r, 6)

    avg_rates: list[float] = []
    for rkey, div in _JSON_AVG_RATE_SPECS:
        if _is_real_number(mapping.get(rkey)) and float(mapping[rkey]) > 0.0:
            norm_r = float(mapping[rkey]) / div
            avg_rates.append(norm_r)
            obs[f"{prefix}{rkey}"] = round(norm_r, 6)

    peak_rates: list[float] = []
    for rkey, div in _JSON_PEAK_RATE_SPECS:
        if _is_real_number(mapping.get(rkey)) and float(mapping[rkey]) > 0.0:
            norm_r = float(mapping[rkey]) / div
            peak_rates.append(norm_r)
            obs[f"{prefix}{rkey}"] = round(norm_r, 6)

    conflicts: list[str] = []
    for grp_name, grp_vals in (
        ("base", base_rates),
        ("avg", avg_rates),
        ("peak", peak_rates),
        ("base_vs_avg", (base_rates + avg_rates) if (base_rates and avg_rates) else []),
    ):
        if len(grp_vals) >= 2:
            lo_r, hi_r = min(grp_vals), max(grp_vals)
            if lo_r > 0.0 and (hi_r - lo_r) / hi_r > 0.02:
                conflicts.append(f"{prefix}{grp_name}:{lo_r:.4f}!={hi_r:.4f}")
    return base_rates, avg_rates, peak_rates, obs, conflicts


def _parse_rdma_perftest_detailed(
    text: str,
    *,
    mode: str = "bw",
    tool_hint: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse ``ib_write_bw`` / ``ib_write_lat`` and DOCA ``doca_perftest`` outputs with strict error tracking."""
    tool_family = detect_perftest_tool_family(text, tool_hint=tool_hint)
    points: list[dict[str, Any]] = []
    parse_errors: list[str] = []

    # Support JSON output (e.g. doca_perftest --json)
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            payload = json.loads(stripped)
            top_family: str | None = None
            if isinstance(payload, Mapping):
                for tk in ("tool_family", "source_tool_family", "tool", "source"):
                    tf = _normalize_tool_family_tag(payload.get(tk))
                    if tf is not None:
                        top_family = tf
                        break
                rows = payload.get("results")
                if rows is None:
                    rows = payload.get("points")
                if not isinstance(rows, list):
                    rows = []
            elif isinstance(payload, list):
                rows = payload
            else:
                rows = []
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                b_val = row.get("bytes", row.get("msg_size", row.get("size")))
                if not _is_real_int(b_val) or int(b_val) <= 0:
                    continue
                size_b = int(b_val)

                base_rates, avg_rates, peak_rates, observed_rates_gbs, rate_conflicts = (
                    _collect_mapping_rate_conflicts(row, prefix="")
                )

                # Also collect and validate EVERY nested measurement dict (in_place / out_of_place / etc.)
                for sub_name, sub in row.items():
                    if not isinstance(sub, Mapping):
                        continue
                    _sb, _sa, _sp, sub_obs, sub_conflicts = _collect_mapping_rate_conflicts(
                        sub, prefix=f"{sub_name}."
                    )
                    observed_rates_gbs.update(sub_obs)
                    rate_conflicts.extend(sub_conflicts)
                    for tkey in _JSON_TIME_KEYS:
                        if _is_real_number(sub.get(tkey)) and float(sub[tkey]) > 0.0:
                            observed_rates_gbs[f"{sub_name}.recomputed_from_{tkey}"] = round(
                                size_b / (float(sub[tkey]) * 1000.0), 6
                            )

                bw_gbs: float | None = base_rates[0] if base_rates else None
                bw_avg_gbs: float | None = avg_rates[0] if avg_rates else None
                if bw_gbs is None and bw_avg_gbs is not None:
                    bw_gbs = bw_avg_gbs

                time_us: float | None = None
                for tkey in _JSON_TIME_KEYS:
                    if _is_real_number(row.get(tkey)) and float(row[tkey]) > 0.0:
                        t_val = float(row[tkey])
                        if time_us is None:
                            time_us = t_val
                        observed_rates_gbs[f"recomputed_from_{tkey}"] = round(
                            size_b / (t_val * 1000.0), 6
                        )

                if time_us is None and bw_gbs is not None and bw_gbs > 0.0:
                    time_us = size_b / (bw_gbs * 1000.0)
                if bw_gbs is None and time_us is not None and time_us > 0.0:
                    bw_gbs = size_b / (time_us * 1000.0)

                bw_peak_gbs: float | None = max(peak_rates) if peak_rates else None

                # Reject measurement-less rows (must have at least one positive finite bw or time)
                if bw_gbs is None and time_us is None and bw_peak_gbs is None and not observed_rates_gbs:
                    continue

                row_family: str | None = None
                for rk in ("tool_family", "source_tool_family", "tool", "source"):
                    rf = _normalize_tool_family_tag(row.get(rk))
                    if rf is not None:
                        row_family = rf
                        break
                eff_family = row_family or top_family or tool_family

                pt_json: dict[str, Any] = {
                    "bytes": size_b,
                    "iterations": row.get("iterations"),
                    "time_us": round(time_us, 6) if time_us is not None else None,
                    "algbw_gbs": round(bw_gbs, 6) if bw_gbs is not None else None,
                    "busbw_gbs": round(bw_gbs, 6) if bw_gbs is not None else None,
                    "tool_family": eff_family,
                    "mode": mode,
                }
                if bw_avg_gbs is not None:
                    pt_json["bw_avg_gbs"] = round(bw_avg_gbs, 6)
                if bw_peak_gbs is not None:
                    pt_json["bw_peak_gbs"] = round(bw_peak_gbs, 6)
                if len(observed_rates_gbs) > 1 or any(k.startswith("recomputed_from_") for k in observed_rates_gbs):
                    pt_json["observed_rates_gbs"] = observed_rates_gbs
                if rate_conflicts:
                    pt_json["rate_alias_conflicts"] = rate_conflicts
                if isinstance(row.get("source"), str) and row["source"].strip():
                    pt_json["source"] = row["source"].strip()
                if isinstance(row.get("collective"), str) and row["collective"].strip():
                    pt_json["collective"] = normalize_collective_name(row["collective"])
                points.append(pt_json)
            return points, parse_errors
        except ValueError:
            pass

    # Tabular text parsing: map BW peak, BW average, and MsgRate by EXACT parsed header column position
    # and require explicit recognized bracketed units on every marked bandwidth column!
    bw_peak_unit = "MB/sec"
    bw_avg_unit = "MB/sec"
    peak_col_idx = 0
    avg_col_idx = 1
    msgrate_col_idx: int | None = 2
    layout_unsupported = False
    detected_mode = mode.lower()
    _perftest_col_re = re.compile(
        r"(?P<col>BW\s+peak(?:\s*[\[\(](?P<pk_u>[^\]\)]+)[\]\)])?"
        r"|BW\s+(?:average|avg)(?:\s*[\[\(](?P<av_u>[^\]\)]+)[\]\)])?"
        r"|BW(?:\s*[\[\(](?P<gen_u>[^\]\)]+)[\]\)])?"
        r"|MsgRate(?:\s*[\[\(](?P<mr_u>[^\]\)]+)[\]\)])?)",
        re.IGNORECASE,
    )
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Header detection for exact column positions, bracketed units, and bw vs lat mode
        if line.startswith("#bytes") or ("bytes" in line.lower() and ("bw" in line.lower() or "t_avg" in line.lower() or "lat" in line.lower())):
            if "t_avg" in line.lower() or "t_typical" in line.lower() or "lat" in line.lower():
                detected_mode = "lat"
            elif "bw" in line.lower():
                detected_mode = "bw"
                layout_unsupported = False
                # Strip leading #bytes and #iterations columns and pipes
                hdr_rest = re.sub(r"^\s*#?bytes\s+#?iterations\b", "", line.replace("|", " "), flags=re.IGNORECASE).strip()
                cols_parsed: list[tuple[str, str | None]] = []
                cursor = 0
                unknown_tokens = False
                for m_col in _perftest_col_re.finditer(hdr_rest):
                    gap = hdr_rest[cursor : m_col.start()].strip()
                    if gap:
                        unknown_tokens = True
                    cursor = m_col.end()
                    raw_col = m_col.group("col")
                    low_col = raw_col.lower()
                    if re.match(r"^bw\s+peak\b", low_col):
                        cols_parsed.append(("peak", (m_col.group("pk_u") or "").strip() or None))
                    elif re.match(r"^bw\s+(?:average|avg)\b", low_col):
                        cols_parsed.append(("avg", (m_col.group("av_u") or "").strip() or None))
                    elif low_col.startswith("bw"):
                        cols_parsed.append(("gen", (m_col.group("gen_u") or "").strip() or None))
                    elif low_col.startswith("msgrate"):
                        cols_parsed.append(("msgrate", (m_col.group("mr_u") or "").strip() or None))
                if hdr_rest[cursor:].strip():
                    unknown_tokens = True

                pk_indices = [i for i, (k, _) in enumerate(cols_parsed) if k == "peak"]
                av_indices = [i for i, (k, _) in enumerate(cols_parsed) if k == "avg"]
                gen_indices = [i for i, (k, _) in enumerate(cols_parsed) if k == "gen"]
                mr_indices = [i for i, (k, _) in enumerate(cols_parsed) if k == "msgrate"]

                if unknown_tokens or not cols_parsed:
                    layout_unsupported = True
                    parse_errors.append(f"Unsupported or unrecognized perftest header columns: {line!r}")
                elif len(pk_indices) > 1 or len(av_indices) > 1 or len(mr_indices) > 1:
                    layout_unsupported = True
                    parse_errors.append(f"Ambiguous duplicate columns in perftest header: {line!r}")
                elif pk_indices and av_indices:
                    if av_indices[0] < pk_indices[0]:
                        layout_unsupported = True
                        parse_errors.append(
                            f"Unsupported reversed perftest header column order (expected BW peak before BW average): {line!r}"
                        )
                    else:
                        peak_col_idx = pk_indices[0]
                        avg_col_idx = av_indices[0]
                        msgrate_col_idx = mr_indices[0] if mr_indices else None
                        pk_u = cols_parsed[peak_col_idx][1]
                        av_u = cols_parsed[avg_col_idx][1]
                        if pk_u is None or _bw_to_decimal_gbs(1.0, pk_u) is None:
                            layout_unsupported = True
                            parse_errors.append(f"Missing or unsupported perftest BW peak unit {pk_u!r} in header: {line!r}")
                        else:
                            bw_peak_unit = pk_u
                        if av_u is None or _bw_to_decimal_gbs(1.0, av_u) is None:
                            layout_unsupported = True
                            parse_errors.append(f"Missing or unsupported perftest BW average unit {av_u!r} in header: {line!r}")
                        else:
                            bw_avg_unit = av_u
                elif gen_indices and not pk_indices and not av_indices:
                    peak_col_idx = gen_indices[0]
                    avg_col_idx = gen_indices[0]
                    msgrate_col_idx = mr_indices[0] if mr_indices else None
                    gu = cols_parsed[gen_indices[0]][1]
                    if gu is None or _bw_to_decimal_gbs(1.0, gu) is None:
                        layout_unsupported = True
                        parse_errors.append(f"Missing or unsupported perftest BW unit {gu!r} in header: {line!r}")
                    else:
                        bw_peak_unit = gu
                        bw_avg_unit = gu
                else:
                    layout_unsupported = True
                    parse_errors.append(f"Incomplete perftest bandwidth header layout: {line!r}")
            continue

        # Data rows start with integer byte size
        clean = line.replace("|", " ")
        parts = clean.split()
        if len(parts) < 4 or not parts[0].isdigit() or not parts[1].isdigit():
            continue

        size_b = int(parts[0])
        iters = int(parts[1])
        if size_b <= 0:
            continue

        nums: list[float] = []
        ok_row = True
        for tok in parts[2:]:
            try:
                v = float(tok)
                if not math.isfinite(v):
                    ok_row = False
                    break
                nums.append(v)
            except ValueError:
                ok_row = False
                break
        if not ok_row or len(nums) < 2:
            continue

        if detected_mode == "lat":
            # Standard ib_write_lat: t_min t_max t_typical t_avg t_stdev p99 p99.9
            if len(nums) >= 4:
                t_min = nums[0]
                t_max = nums[1]
                t_typ = nums[2]
                t_avg = nums[3]
                t_stdev = nums[4] if len(nums) >= 5 else None
                p99 = nums[5] if len(nums) >= 6 else None
                p999 = nums[6] if len(nums) >= 7 else None
            else:
                # Compact lat table: t_min t_avg [p99]
                t_min = nums[0]
                t_avg = nums[1]
                t_max = None
                t_typ = None
                t_stdev = None
                p99 = nums[2] if len(nums) >= 3 else None
                p999 = None
            if t_avg <= 0.0:
                continue
            bw_gbs = size_b / (t_avg * 1000.0)
            points.append({
                "bytes": size_b,
                "iterations": iters,
                "time_us": t_avg,
                "t_min_us": t_min,
                "t_max_us": t_max,
                "t_typical_us": t_typ,
                "t_avg_us": t_avg,
                "t_stdev_us": t_stdev,
                "p99_us": p99,
                "p999_us": p999,
                "algbw_gbs": round(bw_gbs, 6),
                "busbw_gbs": round(bw_gbs, 6),
                "tool_family": tool_family,
                "mode": "lat",
            })
        else:
            if layout_unsupported:
                continue
            need_cols = max(peak_col_idx, avg_col_idx) + 1
            if len(nums) < need_cols:
                parse_errors.append(
                    f"Perftest row has {len(nums)} numeric columns, expected at least {need_cols}: {line!r}"
                )
                continue
            bw_peak_raw = nums[peak_col_idx]
            bw_avg_raw = nums[avg_col_idx]
            msg_rate_mpps = (
                nums[msgrate_col_idx]
                if (msgrate_col_idx is not None and len(nums) > msgrate_col_idx)
                else None
            )
            bw_peak_gbs = _bw_to_decimal_gbs(bw_peak_raw, bw_peak_unit)
            bw_avg_gbs = _bw_to_decimal_gbs(bw_avg_raw, bw_avg_unit)
            if bw_peak_gbs is None or bw_avg_gbs is None:
                parse_errors.append(
                    f"Unsupported perftest bandwidth unit(s) (peak={bw_peak_unit!r}, avg={bw_avg_unit!r}) on row: {line!r}"
                )
                continue
            if bw_avg_gbs <= 0.0:
                continue
            time_us = size_b / (bw_avg_gbs * 1000.0)
            points.append({
                "bytes": size_b,
                "iterations": iters,
                "time_us": round(time_us, 6),
                "bw_peak_gbs": round(bw_peak_gbs, 6),
                "algbw_gbs": round(bw_avg_gbs, 6),
                "busbw_gbs": round(bw_avg_gbs, 6),
                "msg_rate_mpps": msg_rate_mpps,
                "tool_family": tool_family,
                "mode": "bw",
            })

    return points, parse_errors


def parse_rdma_perftest_output(
    text: str,
    *,
    mode: str = "bw",
    tool_hint: str | None = None,
) -> list[dict[str, Any]]:
    """Parse ``ib_write_bw`` / ``ib_write_lat`` and DOCA ``doca_perftest`` outputs."""
    pts, _errs = _parse_rdma_perftest_detailed(text, mode=mode, tool_hint=tool_hint)
    return pts


def _is_cqe_success(status: Any) -> bool:
    if isinstance(status, bool):
        return False
    if isinstance(status, int):
        return status == 0
    if isinstance(status, str):
        return status.strip().upper() in ("IBV_WC_SUCCESS", "SUCCESS", "OK", "0")
    return False


def parse_ibverbs_ring_ledger(ledger_obj: Mapping[str, Any] | str) -> dict[str, Any]:
    """Parse and validate a structured JSON raw ``ibverbs`` ring operation ledger.

    Operates completely independently of NCCL logs or kernel names. Rejects:
      - Failed CQEs (``completion_status != IBV_WC_SUCCESS`` / ``0``)
      - Missing or failed receiver consumption verification (``receiver_verified != True``)
      - Missing or mismatched receiver WR sequence verification
      - Failed payload checksums (``checksum_ok != True``)
      - Stale QP generations
      - Missing, duplicate, or gapped ``wr_seq`` per ``(rank, peer)``
    """
    errors: list[str] = []
    codes: list[str] = []

    if isinstance(ledger_obj, str):
        try:
            data = json.loads(ledger_obj)
        except ValueError as exc:
            return {
                "ok": False,
                "tool_family": "ibverbs_ring",
                "collective": "all_reduce",
                "ranks": None,
                "transport_status": "unknown",
                "operation_count": 0,
                "verified_operations": 0,
                "total_payload_bytes": 0,
                "points": [],
                "codes": ["IBVERBS_LEDGER_PARSE_ERROR"],
                "errors": [f"Invalid ledger JSON: {exc}"],
            }
    elif isinstance(ledger_obj, Mapping):
        data = ledger_obj
    else:
        return {
            "ok": False,
            "tool_family": "ibverbs_ring",
            "collective": "all_reduce",
            "ranks": None,
            "transport_status": "unknown",
            "operation_count": 0,
            "verified_operations": 0,
            "total_payload_bytes": 0,
            "points": [],
            "codes": ["IBVERBS_LEDGER_INVALID_TYPE"],
            "errors": ["Ledger must be a JSON object or JSON string."],
        }

    schema = data.get("schema")
    if schema is not None and schema != IBVERBS_LEDGER_SCHEMA:
        codes.append("IBVERBS_LEDGER_SCHEMA_MISMATCH")
        errors.append(f"Unexpected ledger schema {schema!r}; expected {IBVERBS_LEDGER_SCHEMA!r}.")

    collective_raw = data.get("collective", "all_reduce")
    try:
        collective = normalize_collective_name(str(collective_raw))
    except ValueError as exc:
        collective = "all_reduce"
        codes.append("IBVERBS_INVALID_COLLECTIVE")
        errors.append(str(exc))

    ops = data.get("operations")
    if ops is None:
        ops = data.get("entries", data.get("ops"))
    if not isinstance(ops, list) or len(ops) == 0:
        return {
            "ok": False,
            "tool_family": "ibverbs_ring",
            "collective": collective,
            "ranks": data.get("ranks"),
            "transport_status": "unknown",
            "operation_count": 0,
            "verified_operations": 0,
            "total_payload_bytes": 0,
            "points": [],
            "codes": _dedupe_preserve(codes + ["IBVERBS_LEDGER_EMPTY"]),
            "errors": errors + ["Ledger contains no operations."],
        }

    expected_gen = data.get("qp_generation", data.get("generation"))
    # If any operation uses explicit receiver_wr_seq / remote_seq, require it on all ops
    any_has_recv_seq = any(
        isinstance(op, Mapping) and any(k in op for k in ("receiver_wr_seq", "remote_seq", "receiver_seq"))
        for op in ops
    )

    seen_ranks: set[int] = set()
    seq_by_pair: dict[tuple[int, int], list[int]] = {}
    max_gen_by_pair: dict[tuple[int, int], int] = {}
    verified_ops = 0
    total_payload_bytes = 0
    step_groups: dict[int, list[dict[str, Any]]] = {}

    for idx, op in enumerate(ops):
        if not isinstance(op, Mapping):
            codes.append("IBVERBS_OP_INVALID")
            errors.append(f"Operation #{idx} is not an object.")
            continue

        # Never leak raw memory keys/addresses; warn if present in input
        leaked = sorted(_REDACTED_LEDGER_KEYS.intersection(op.keys()))
        if leaked:
            codes.append("IBVERBS_UNREDACTED_MR_FIELDS")
            errors.append(f"Operation #{idx} contains raw memory keys/addresses ({', '.join(leaked)}).")

        op_ok = True
        step = op.get("step")
        rank = op.get("rank")
        peer = op.get("peer")
        opcode = op.get("opcode")
        wr_seq = op.get("wr_seq")
        payload_bytes = op.get("payload_bytes")
        completion_status = op.get("completion_status")
        receiver_verified = op.get("receiver_verified")
        checksum_ok = op.get("checksum_ok")

        if not _is_real_int(step) or int(step) < 0:
            op_ok = False
            codes.append("IBVERBS_MISSING_STEP")
            errors.append(f"Operation #{idx} has invalid or missing step.")
        if not _is_real_int(rank) or int(rank) < 0:
            op_ok = False
            codes.append("IBVERBS_INVALID_RANK")
            errors.append(f"Operation #{idx} has invalid or missing rank.")
        if not _is_real_int(peer) or int(peer) < 0:
            op_ok = False
            codes.append("IBVERBS_INVALID_PEER")
            errors.append(f"Operation #{idx} has invalid or missing peer.")
        if not isinstance(opcode, str) or not opcode.strip():
            op_ok = False
            codes.append("IBVERBS_MISSING_OPCODE")
            errors.append(f"Operation #{idx} has missing opcode.")
        if not _is_real_int(payload_bytes) or int(payload_bytes) <= 0:
            op_ok = False
            codes.append("IBVERBS_INVALID_PAYLOAD_BYTES")
            errors.append(f"Operation #{idx} has invalid payload_bytes.")

        if not _is_real_int(wr_seq) or int(wr_seq) < 0:
            op_ok = False
            codes.append("IBVERBS_MISSING_WR_SEQ")
            errors.append(f"Operation #{idx} is missing integer wr_seq.")

        # CQE completion status check
        if not _is_cqe_success(completion_status):
            op_ok = False
            codes.append("IBVERBS_FAILED_CQE")
            errors.append(f"Operation #{idx} failed CQE completion_status={completion_status!r}.")

        # Receiver verification & sequence check
        if receiver_verified is not True:
            op_ok = False
            codes.append("IBVERBS_RECEIVER_UNVERIFIED")
            errors.append(f"Operation #{idx} lacks receiver consumption verification (receiver_verified={receiver_verified!r}).")

        recv_seq_key = next((k for k in ("receiver_wr_seq", "remote_seq", "receiver_seq") if k in op), None)
        if recv_seq_key is not None or any_has_recv_seq:
            recv_seq_val = op.get(recv_seq_key) if recv_seq_key is not None else None
            if not _is_real_int(recv_seq_val) or (_is_real_int(wr_seq) and int(recv_seq_val) != int(wr_seq)):
                op_ok = False
                codes.append("IBVERBS_RECEIVER_SEQ_MISMATCH")
                errors.append(
                    f"Operation #{idx} missing or mismatched receiver sequence ({recv_seq_val!r} != wr_seq {wr_seq!r})."
                )

        # Payload checksum check
        if checksum_ok is not True:
            op_ok = False
            codes.append("IBVERBS_CHECKSUM_FAILED")
            errors.append(f"Operation #{idx} failed checksum verification (checksum_ok={checksum_ok!r}).")

        # QP generation check (stale generation detection)
        op_gen = op.get("qp_generation", op.get("generation"))
        if op_gen is not None:
            if not _is_real_int(op_gen) or int(op_gen) < 0:
                op_ok = False
                codes.append("IBVERBS_INVALID_GENERATION")
                errors.append(f"Operation #{idx} has invalid qp_generation={op_gen!r}.")
            else:
                if _is_real_int(expected_gen) and int(op_gen) != int(expected_gen):
                    op_ok = False
                    codes.append("IBVERBS_STALE_GENERATION")
                    errors.append(
                        f"Operation #{idx} qp_generation {op_gen} != expected {expected_gen}."
                    )
                if _is_real_int(rank) and _is_real_int(peer):
                    pair = (int(rank), int(peer))
                    prev_gen = max_gen_by_pair.get(pair)
                    if prev_gen is not None and int(op_gen) < prev_gen:
                        op_ok = False
                        codes.append("IBVERBS_STALE_GENERATION")
                        errors.append(
                            f"Operation #{idx} regressed qp_generation {op_gen} < {prev_gen} on pair {pair}."
                        )
                    else:
                        max_gen_by_pair[pair] = max(prev_gen or int(op_gen), int(op_gen))

        if _is_real_int(rank) and _is_real_int(peer):
            seen_ranks.add(int(rank))
            seen_ranks.add(int(peer))
            if _is_real_int(wr_seq):
                seq_by_pair.setdefault((int(rank), int(peer)), []).append(int(wr_seq))

        if op_ok:
            verified_ops += 1
            total_payload_bytes += int(payload_bytes)
            step_groups.setdefault(int(step), []).append(dict(op))

    # Sequence continuity check per (rank, peer)
    for pair, seqs in seq_by_pair.items():
        if len(set(seqs)) != len(seqs):
            codes.append("IBVERBS_DUPLICATE_WR_SEQ")
            errors.append(f"Duplicate wr_seq detected for rank-peer pair {pair}: {seqs}.")
        else:
            ordered = sorted(seqs)
            expected_range = list(range(ordered[0], ordered[0] + len(ordered)))
            if ordered != expected_range:
                codes.append("IBVERBS_WR_SEQ_GAP")
                errors.append(f"Gap in wr_seq sequence for rank-peer pair {pair}: {ordered}.")

    resolved_ranks = data.get("ranks")
    if not _is_real_int(resolved_ranks):
        resolved_ranks = len(seen_ranks) if len(seen_ranks) >= 2 else None

    ok = len(errors) == 0 and verified_ops == len(ops)

    # Build measurable points per step (or from top-level iterations/steps) when timing present
    points: list[dict[str, Any]] = []
    if ok:
        if isinstance(data.get("points"), list):
            for pt in data["points"]:
                if isinstance(pt, Mapping) and _is_real_number(pt.get("bytes")) and _is_real_number(pt.get("time_us")):
                    size_b = int(pt["bytes"])
                    t_us = float(pt["time_us"])
                    if size_b > 0 and t_us > 0.0 and resolved_ranks and resolved_ranks >= 2:
                        rates = compute_collective_rates(collective, int(resolved_ranks), size_b, t_us)
                        points.append({
                            "bytes": size_b,
                            "time_us": t_us,
                            "algbw_gbs": round(rates["algbw_gbs"], 6),
                            "busbw_gbs": round(rates["busbw_gbs"], 6),
                            "tool_family": "ibverbs_ring",
                        })
        else:
            for step_id in sorted(step_groups.keys()):
                grp = step_groups[step_id]
                times = [
                    float(o["time_us"])
                    for o in grp
                    if _is_real_number(o.get("time_us")) and float(o["time_us"]) > 0.0
                ]
                if not times:
                    # Also support start_ns / consume_ns or end_ns
                    for o in grp:
                        s_ns = o.get("start_ns")
                        e_ns = o.get("consume_ns", o.get("end_ns"))
                        if _is_real_number(s_ns) and _is_real_number(e_ns) and float(e_ns) > float(s_ns):
                            times.append((float(e_ns) - float(s_ns)) / 1000.0)
                if not times:
                    continue
                step_time_us = max(times)
                # Count useful per-rank payload once per step (mean per participating rank)
                per_rank_bytes: dict[int, int] = {}
                for o in grp:
                    r = int(o["rank"])
                    per_rank_bytes[r] = per_rank_bytes.get(r, 0) + int(o["payload_bytes"])
                logical_bytes = int(grp[0].get("logical_bytes") or max(per_rank_bytes.values()))
                if resolved_ranks and resolved_ranks >= 2:
                    rates = compute_collective_rates(collective, int(resolved_ranks), logical_bytes, step_time_us)
                    algbw = round(rates["algbw_gbs"], 6)
                    busbw = round(rates["busbw_gbs"], 6)
                else:
                    algbw = round(logical_bytes / (step_time_us * 1000.0), 6)
                    busbw = algbw
                points.append({
                    "step": step_id,
                    "bytes": logical_bytes,
                    "time_us": round(step_time_us, 6),
                    "algbw_gbs": algbw,
                    "busbw_gbs": busbw,
                    "tool_family": "ibverbs_ring",
                })

    return {
        "ok": ok,
        "tool_family": "ibverbs_ring",
        "collective": collective,
        "ranks": int(resolved_ranks) if _is_real_int(resolved_ranks) else None,
        "transport_status": "rdma_verified" if ok else "unknown",
        "operation_count": len(ops),
        "verified_operations": verified_ops,
        "total_payload_bytes": total_payload_bytes,
        "points": points,
        "codes": _dedupe_preserve(codes),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Public API: `run_comm_bench` & `compare_comm_benches`
# ---------------------------------------------------------------------------

def _resolve_fabric_line_rate(
    fabric_info: Mapping[str, Any] | None,
    hca: str | Sequence[str] | None = None,
    *,
    allow_multi_rail_sum: bool = False,
) -> tuple[float | None, bool]:
    """Return ``(line_rate_gbs, fabric_degraded)`` from a ``fabric_info`` dict.

    Never falls back to a DOWN HCA when no explicit HCA is specified, and NEVER sums
    multiple rails unless ``allow_multi_rail_sum=True`` with proven hardware-independent
    active rails (any shared-port group — hardware or tentative naming heuristic — is
    conservatively treated as non-summable).
    """
    if not isinstance(fabric_info, Mapping):
        return None, False

    health = str(fabric_info.get("fabric_health") or "").upper()
    fabric_degraded = health in ("DEGRADED", "UNAVAILABLE")
    diag_blk = fabric_info.get("diagnostics")
    if isinstance(diag_blk, Mapping) and diag_blk.get("hard_link_failures"):
        fabric_degraded = True

    hcas = fabric_info.get("hcas")
    hca_targets = _normalize_hca_filter(hca)
    if not isinstance(hcas, list) or not hcas:
        if hca_targets is not None:
            return None, True
        return None, True

    def _item_rate(item: Mapping[str, Any]) -> float | None:
        lr = item.get("theoretical_line_rate_gbs")
        if _is_real_number(lr) and float(lr) > 0.0:
            return float(lr)
        sp = item.get("active_speed_gbps")
        if _is_real_number(sp) and float(sp) > 0.0:
            return round(float(sp) / 8.0, 6)
        return None

    # Conservatively group ANY declared shared_physical_port_groups (hardware OR tentative naming
    # heuristic) when evaluating multi-rail sums so uncorroborated sibling names can NEVER inflate
    # a single physical port's ceiling to 2x!
    shared_groups: dict[str, str] = {}
    for grp in fabric_info.get("shared_physical_port_groups") or []:
        if isinstance(grp, Mapping):
            pkey = str(grp.get("physical_port_key") or "")
            for hname in grp.get("hcas") or []:
                shared_groups[str(hname)] = pkey

    if hca_targets is not None:
        unused_down = fabric_info.get("unused_down_hcas")
        rail_rates: dict[str, float] = {}
        for hca_target in hca_targets:
            if isinstance(unused_down, list) and hca_target in unused_down:
                fabric_degraded = True

            chosen: Mapping[str, Any] | None = None
            for item in hcas:
                if isinstance(item, Mapping) and hca_target in (item.get("name"), item.get("netdev")):
                    chosen = item
                    break

            if chosen is None:
                return None, True

            chosen_state = chosen.get("state")
            chosen_degraded_reasons = chosen.get("degraded_reasons")
            if chosen_state != "ACTIVE" or (
                isinstance(chosen_degraded_reasons, list) and len(chosen_degraded_reasons) > 0
            ):
                fabric_degraded = True

            r_val = _item_rate(chosen)
            if r_val is None:
                return None, True
            cname = str(chosen.get("name") or hca_target)
            rail_key = shared_groups.get(cname, f"hca:{cname}")
            prev = rail_rates.get(rail_key)
            rail_rates[rail_key] = r_val if prev is None else max(prev, r_val)
        if not rail_rates:
            return None, fabric_degraded
        agg = sum(rail_rates.values()) if allow_multi_rail_sum else max(rail_rates.values())
        return round(agg, 6), fabric_degraded

    # Unfiltered: require at least one ACTIVE HCA; NEVER fall back to a DOWN HCA!
    active_items = [
        item for item in hcas
        if isinstance(item, Mapping) and item.get("state") == "ACTIVE"
    ]
    if not active_items:
        return None, True

    chosen = active_items[0]
    if isinstance(chosen.get("degraded_reasons"), list) and chosen["degraded_reasons"]:
        fabric_degraded = True
    rate = _item_rate(chosen)
    if rate is None:
        return None, True
    return rate, fabric_degraded


def _evaluate_counter_snapshots(
    counter_before: Mapping[str, Any] | int | None,
    counter_after: Mapping[str, Any] | int | None,
    *,
    max_rate_gbs: float | None,
    elapsed_s: float | None,
) -> tuple[dict[str, Any], list[str], list[str], bool, bool]:
    """Evaluate single-counter or multi-counter snapshots before/after a benchmark.

    Returns ``(counter_deltas, codes, errors, degraded, impossible_rate)``.
    """
    if counter_before is None and counter_after is None:
        return {}, [], [], False, False
    if counter_before is None or counter_after is None:
        return (
            {"valid": False, "reason": "COUNTER_SNAPSHOT_INCOMPLETE"},
            ["COUNTER_SNAPSHOT_INCOMPLETE"],
            ["Both counter_before and counter_after must be provided."],
            False,
            False,
        )

    codes: list[str] = []
    errors: list[str] = []
    degraded = False
    impossible_rate = False

    # Case 1: Single counter integer or structured record with "value"/"count"/"raw"
    is_single = (
        _is_real_int(counter_before)
        or _is_real_int(counter_after)
        or (
            isinstance(counter_before, Mapping)
            and any(k in counter_before for k in ("value", "count", "raw"))
        )
    )
    if is_single:
        res = compute_port_counter_delta(
            counter_before,
            counter_after,
            unit_bytes=4,
            max_rate_gbs=max_rate_gbs,
            elapsed_s=elapsed_s,
        )
        if not res["ok"]:
            reason = str(res.get("reason") or "COUNTER_DELTA_INVALID")
            codes.append(reason)
            if res.get("impossible_rate"):
                impossible_rate = True
                errors.append(
                    f"Measured port counter rate {res.get('rate_gbs')} GB/s exceeds line rate {max_rate_gbs} GB/s."
                )
            else:
                errors.append(f"Port counter delta invalid: {reason}")
        return res, _dedupe_preserve(codes), errors, degraded, impossible_rate

    # Case 2: Multi-counter snapshot dict
    if not isinstance(counter_before, Mapping) or not isinstance(counter_after, Mapping):
        return (
            {"valid": False, "reason": "COUNTER_SNAPSHOT_INVALID"},
            ["COUNTER_SNAPSHOT_INVALID"],
            ["Counter snapshots must be mappings or integers."],
            False,
            False,
        )

    # Check shared boot_id / reset_epoch
    b_boot = counter_before.get("boot_id", counter_before.get("boot"))
    a_boot = counter_after.get("boot_id", counter_after.get("boot"))
    if (b_boot is not None or a_boot is not None) and b_boot != a_boot:
        return (
            {"valid": False, "reason": "COUNTER_BOOT_ID_CHANGED"},
            ["COUNTER_BOOT_ID_CHANGED"],
            ["Port counter boot_id changed between before and after snapshots."],
            False,
            False,
        )

    b_epoch = counter_before.get("reset_epoch")
    a_epoch = counter_after.get("reset_epoch")
    if (b_epoch is not None or a_epoch is not None) and b_epoch != a_epoch:
        return (
            {"valid": False, "reason": "COUNTER_RESET_DETECTED"},
            ["COUNTER_RESET_DETECTED"],
            ["Port counter reset_epoch changed between before and after snapshots."],
            False,
            False,
        )

    deltas: dict[str, Any] = {"valid": True}
    common_keys = sorted(
        k for k in set(counter_before.keys()) & set(counter_after.keys())
        if k not in ("boot_id", "boot", "reset_epoch", "hca", "port", "width_bits")
    )
    width_bits = counter_after.get("width_bits", counter_before.get("width_bits"))

    for key in common_keys:
        vb = counter_before[key]
        va = counter_after[key]
        is_data = key in ("port_xmit_data", "port_rcv_data")
        u_bytes = 4 if is_data else 1
        rec_b = vb if isinstance(vb, Mapping) else {"value": vb, "width_bits": width_bits}
        rec_a = va if isinstance(va, Mapping) else {"value": va, "width_bits": width_bits}
        res = compute_port_counter_delta(
            rec_b,
            rec_a,
            unit_bytes=u_bytes,
            max_rate_gbs=max_rate_gbs if is_data else None,
            elapsed_s=elapsed_s if is_data else None,
        )
        if not res["ok"]:
            deltas["valid"] = False
            reason = str(res.get("reason") or "COUNTER_DELTA_INVALID")
            codes.append(reason)
            if res.get("impossible_rate"):
                impossible_rate = True
                deltas[f"{key}_rate_gbs"] = res.get("rate_gbs")
                errors.append(
                    f"Counter {key} directional rate {res.get('rate_gbs')} GB/s exceeds line rate {max_rate_gbs} GB/s."
                )
            else:
                errors.append(f"Counter {key} delta invalid: {reason}")
            continue

        if is_data:
            deltas[key] = res["delta_units"]
            if key == "port_xmit_data":
                deltas["tx_bytes"] = res["delta_bytes"]
                if res.get("rate_gbs") is not None:
                    deltas["tx_rate_gbs"] = res["rate_gbs"]
            elif key == "port_rcv_data":
                deltas["rx_bytes"] = res["delta_bytes"]
                if res.get("rate_gbs") is not None:
                    deltas["rx_rate_gbs"] = res["rate_gbs"]
        else:
            deltas[key] = res["delta_units"]
            if key in _ERROR_COUNTER_NAMES and res["delta_units"] > 0:
                degraded = True
                codes.append("ROCE_ERROR_COUNTERS_NONZERO")
                codes.append("ROCE_FABRIC_DEGRADED")

    return deltas, _dedupe_preserve(codes), errors, degraded, impossible_rate


def _ingest_nccl_output(
    text: str,
    *,
    tool: str,
    collective: str,
    ranks: int,
    counter_deltas: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], str, dict[str, Any] | None, bool, list[str], list[str]]:
    """Shared offline/live parser and verifier for ``nccl-tests`` output."""
    codes: list[str] = []
    errors: list[str] = []

    is_json, json_fams, _json_colls, _invalid_rows = _extract_json_metadata(text)
    if is_json and (len(json_fams) > 1 or any(f != "nccl_tests" for f in json_fams)):
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"Requested tool {tool!r} ('nccl_tests') conflicts with JSON tool metadata {sorted(json_fams)!r}."
        )
        return [], "unknown", None, False, codes, errors

    detected_family = _detect_log_tool_family(text)
    if detected_family is not None and detected_family != "nccl_tests":
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"Requested tool {tool!r} ('nccl_tests') does not match log tool family {detected_family!r}."
        )
        return [], "unknown", None, False, codes, errors

    points, malformed_row_errors, wrong_in_malformed = _parse_nccl_tests_detailed(
        text, collective=collective, ranks=ranks
    )
    transport_detail = parse_nccl_debug_transport(
        text,
        counter_deltas=counter_deltas if counter_deltas else None,
    )
    transport_status = transport_detail["transport_status"]
    tcp_fallback_detected = bool(transport_detail["tcp_fallback_detected"])

    has_wrong = bool(wrong_in_malformed)
    has_unavail_wrong = False
    for p in points:
        wc = p.get("wrong_count")
        if wc is None:
            has_unavail_wrong = True
        elif wc > 0:
            has_wrong = True
        oop = p.get("out_of_place")
        if isinstance(oop, Mapping):
            owc = oop.get("wrong_count")
            if owc is None:
                has_unavail_wrong = True
            elif owc > 0:
                has_wrong = True
    if has_wrong:
        codes.append("COLLECTIVE_VERIFICATION_WRONG")
        errors.append("nccl-tests reported non-zero #wrong verification errors.")
    if has_unavail_wrong:
        codes.append("VERIFICATION_UNAVAILABLE")
        errors.append("nccl-tests verification #wrong count is unavailable (N/A/-); cannot certify collective correctness.")
    if malformed_row_errors:
        codes.append("INVALID_BENCHMARK_ROW")
        errors.extend(malformed_row_errors)

    return points, transport_status, transport_detail, tcp_fallback_detected, codes, errors


def _ingest_perftest_output(
    text: str,
    *,
    tool: str,
    tool_key: str,
    expected_family: str,
    counter_deltas: Mapping[str, Any],
    fabric_info: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], str, list[str], list[str]]:
    """Shared offline/live parser and verifier for ``rdma_perftest`` / ``doca_perftest`` output."""
    codes: list[str] = []
    errors: list[str] = []

    is_json, json_fams, json_colls, invalid_json_rows = _extract_json_metadata(text)
    if is_json:
        if len(json_fams) > 1 or any(f != expected_family for f in json_fams):
            codes.append("COMM_TOOL_MISMATCH")
            errors.append(
                f"Requested tool {tool!r} ({expected_family}) conflicts with JSON tool metadata {sorted(json_fams)!r}."
            )
            return [], "unknown", codes, errors
        if any(c != "send_recv" for c in json_colls):
            codes.append("COMM_TOOL_MISMATCH")
            errors.append(
                f"Requested perftest tool {tool!r} ({expected_family}) conflicts with JSON collective metadata {sorted(json_colls)!r}."
            )
            return [], "unknown", codes, errors

    explicit_family = _detect_log_tool_family(text)
    if explicit_family is not None and explicit_family != expected_family:
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"Requested tool {tool!r} ({expected_family}) does not match log tool family {explicit_family!r}."
        )
        return [], "unknown", codes, errors

    detected_family = detect_perftest_tool_family(text, tool_hint=tool_key)
    if detected_family != expected_family:
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"Requested tool {tool!r} ({expected_family}) does not match log tool family {detected_family!r}."
        )
        return [], "unknown", codes, errors

    pt_mode = "lat" if "lat" in tool_key else "bw"
    points, perftest_parse_errors = _parse_rdma_perftest_detailed(text, mode=pt_mode, tool_hint=tool_key)
    if perftest_parse_errors:
        codes.append("INVALID_BENCHMARK_MEASUREMENT")
        errors.extend(perftest_parse_errors)

    # Preserve and verify per-point tool_family/collective evidence (never blindly overwrite)
    for pt in points:
        pf = pt.get("tool_family")
        if pf is not None and pf != expected_family:
            codes.append("COMM_TOOL_MISMATCH")
            errors.append(
                f"Parsed point tool_family {pf!r} conflicts with requested tool {tool!r} ({expected_family})."
            )
            return [], "unknown", codes, errors
        pc = pt.get("collective")
        if pc is not None and normalize_collective_name(pc) != "send_recv":
            codes.append("COMM_TOOL_MISMATCH")
            errors.append(
                f"Parsed point collective {pc!r} conflicts with perftest tool {tool!r} ({expected_family})."
            )
            return [], "unknown", codes, errors

    if is_json and invalid_json_rows > 0:
        codes.append("INVALID_BENCHMARK_MEASUREMENT")
        errors.append(
            f"JSON benchmark input contained {invalid_json_rows} row(s) missing usable positive finite bandwidth or elapsed time measurements."
        )

    for pt in points:
        conflicts = pt.get("rate_alias_conflicts")
        if isinstance(conflicts, list) and conflicts:
            codes.append("CONFLICTING_RATE_UNITS")
            errors.append(
                f"Benchmark row (bytes={pt.get('bytes')}) has conflicting normalized rate aliases: {', '.join(conflicts)}."
            )

    transport_status = "unknown"
    if points:
        if counter_deltas and counter_deltas.get("valid") is False:
            transport_status = "unknown"
        elif fabric_info is not None and str(fabric_info.get("fabric_health") or "").upper() == "UNAVAILABLE":
            transport_status = "unknown"
        else:
            transport_status = "rdma_verified"

    return points, transport_status, codes, errors


def _collect_measured_directional_rates(
    points: Sequence[Mapping[str, Any]],
    *,
    collective: str,
    ranks: int,
) -> tuple[float | None, float | None, str | None]:
    """Return ``(peak_series_busbw_gbs, max_directional_gbs, max_directional_source)``.

    - ``peak_series_busbw_gbs`` takes the maximum bus bandwidth across BOTH top-level
      and ``out_of_place`` series so a faster out-of-place measurement is never masked
      behind a lower in-place series, while keeping perftest average ``busbw_gbs``
      comparable across runs.
    - ``max_directional_gbs`` inspects EVERY measured directional rate field across all
      series: top-level ``busbw_gbs``, ``out_of_place.busbw_gbs``, ``bw_peak_gbs``,
      ``bw_avg_gbs``, recomputed directional busbw from ``(bytes, time_us)`` and
      ``(bytes, out_of_place.time_us)``, plus ``algbw_gbs`` / ``out_of_place.algbw_gbs``
      whenever the collective's busbw factor is >= 1.0.
    """
    canonical = normalize_collective_name(collective)
    if canonical == "all_reduce":
        factor = 2.0 * (ranks - 1) / float(ranks)
    elif canonical in ("all_gather", "reduce_scatter", "all_to_all"):
        factor = (ranks - 1) / float(ranks)
    else:
        factor = 1.0

    series_busbws: list[float] = []
    directional_candidates: list[tuple[float, str]] = []

    def _add(val: Any, label: str) -> None:
        if _is_real_number(val) and float(val) > 0.0:
            directional_candidates.append((float(val), label))

    for pt in points:
        if not isinstance(pt, Mapping):
            continue
        size_b = pt.get("bytes")
        is_lat_only = str(pt.get("mode") or "").lower() == "lat"

        if _is_real_number(pt.get("busbw_gbs")):
            val = float(pt["busbw_gbs"])
            series_busbws.append(val)
            _add(val, "busbw_gbs")
        if not is_lat_only and _is_real_int(size_b) and int(size_b) > 0 and _is_real_number(pt.get("time_us")) and float(pt["time_us"]) > 0.0:
            recomp = compute_collective_rates(canonical, ranks, int(size_b), float(pt["time_us"]))
            if not _is_real_number(pt.get("busbw_gbs")):
                series_busbws.append(recomp["busbw_gbs"])
                _add(recomp["busbw_gbs"], "recomputed_busbw_gbs")
            elif canonical == "send_recv" or abs(factor - 1.0) <= 1e-12:
                _add(recomp["busbw_gbs"], "recomputed_busbw_gbs")
            else:
                raw_alg = recomp["algbw_gbs"]
                rep_alg = float(pt["algbw_gbs"]) if _is_real_number(pt.get("algbw_gbs")) else None
                if factor >= 1.0 - 1e-12:
                    _add(raw_alg, "recomputed_algbw_gbs")
                if rep_alg is None or abs(raw_alg - rep_alg) > 0.05 * max(raw_alg, rep_alg):
                    _add(recomp["busbw_gbs"], "recomputed_busbw_gbs")
        if _is_real_number(pt.get("bw_avg_gbs")):
            _add(pt["bw_avg_gbs"], "bw_avg_gbs")
        if _is_real_number(pt.get("bw_peak_gbs")):
            _add(pt["bw_peak_gbs"], "bw_peak_gbs")
        if factor >= 1.0 - 1e-12 and _is_real_number(pt.get("algbw_gbs")):
            _add(pt["algbw_gbs"], "algbw_gbs")

        obs_rates = pt.get("observed_rates_gbs")
        if isinstance(obs_rates, Mapping):
            for rk, rv in obs_rates.items():
                if _is_real_number(rv) and float(rv) > 0.0:
                    _add(rv, f"observed_rates_gbs.{rk}")

        oop = pt.get("out_of_place")
        if isinstance(oop, Mapping):
            if _is_real_number(oop.get("busbw_gbs")):
                oval = float(oop["busbw_gbs"])
                series_busbws.append(oval)
                _add(oval, "out_of_place.busbw_gbs")
            if _is_real_int(size_b) and int(size_b) > 0 and _is_real_number(oop.get("time_us")) and float(oop["time_us"]) > 0.0:
                recomp_oop = compute_collective_rates(canonical, ranks, int(size_b), float(oop["time_us"]))
                if not _is_real_number(oop.get("busbw_gbs")):
                    series_busbws.append(recomp_oop["busbw_gbs"])
                    _add(recomp_oop["busbw_gbs"], "out_of_place.recomputed_busbw_gbs")
                elif canonical == "send_recv" or abs(factor - 1.0) <= 1e-12:
                    _add(recomp_oop["busbw_gbs"], "out_of_place.recomputed_busbw_gbs")
                else:
                    raw_oop_alg = recomp_oop["algbw_gbs"]
                    rep_oop_alg = float(oop["algbw_gbs"]) if _is_real_number(oop.get("algbw_gbs")) else None
                    if factor >= 1.0 - 1e-12:
                        _add(raw_oop_alg, "out_of_place.recomputed_algbw_gbs")
                    if rep_oop_alg is None or abs(raw_oop_alg - rep_oop_alg) > 0.05 * max(raw_oop_alg, rep_oop_alg):
                        _add(recomp_oop["busbw_gbs"], "out_of_place.recomputed_busbw_gbs")
            if factor >= 1.0 - 1e-12 and _is_real_number(oop.get("algbw_gbs")):
                _add(oop["algbw_gbs"], "out_of_place.algbw_gbs")

    peak_series = round(max(series_busbws), 6) if series_busbws else None
    if directional_candidates:
        max_val, max_src = max(directional_candidates, key=lambda pair: pair[0])
        return peak_series, round(max_val, 6), max_src
    return peak_series, None, None


def run_comm_bench(
    *,
    tool: str,
    fabric_info: Mapping[str, Any] | None = None,
    min_bytes: int = 8,
    max_bytes: int = 268435456,
    iters: int = 20,
    warmup: int = 5,
    hca: str | Sequence[str] | None = None,
    gid_index: int | None = None,
    peer_host: str | None = None,
    peer: str | None = None,
    role: str | None = None,
    port: int | None = None,
    ranks: int = 2,
    nccl_log_text: str | None = None,
    perftest_log_text: str | None = None,
    doca_log_text: str | None = None,
    ledger_obj: Mapping[str, Any] | str | None = None,
    allow_tcp: bool = False,
    launcher_cmd: Sequence[str] | None = None,
    counter_before: Mapping[str, Any] | int | None = None,
    counter_after: Mapping[str, Any] | int | None = None,
    elapsed_s: float | None = None,
    run_fn: Callable[[Sequence[str]], tuple[int, str, str]] | None = None,
    memlock_limit_fn: Callable[[], tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Run or parse a communication benchmark and compute alpha-beta roofline.

    Supports offline parsing via ``nccl_log_text``, ``perftest_log_text``,
    ``doca_log_text``, or ``ledger_obj`` (raw ``ibverbs`` ring ledger), OR live
    invocation via injectable ``run_fn``. Enforces strict bidirectional
    tool-family isolation and never clips directional rates exceeding 100% of
    fabric line rate.
    """
    tool_key = str(tool or "").strip().lower()
    if tool_key not in _TOOL_SPECS:
        raise ValueError(f"Unsupported comm-bench tool: {tool!r}")

    tool_family, collective, default_binary = _TOOL_SPECS[tool_key]
    if not _is_real_int(ranks) or ranks < 2:
        raise ValueError(f"ranks must be an integer >= 2, got {ranks!r}")

    norm_role: str | None = None
    if role is not None:
        norm_role = str(role).strip().lower()
        if norm_role not in VALID_COMM_ROLES:
            raise ValueError(f"Invalid role {role!r}; expected one of {VALID_COMM_ROLES}")

    if peer is not None and peer_host is not None and str(peer).strip() != str(peer_host).strip():
        raise ValueError(f"Conflicting peer ({peer!r}) and peer_host ({peer_host!r}) values")
    eff_peer: str | None = None
    raw_peer = peer if peer is not None else peer_host
    if raw_peer is not None and str(raw_peer).strip():
        eff_peer = str(raw_peer).strip()

    eff_port: int | None = None
    if port is not None:
        if not _is_real_int(port) or int(port) < 1 or int(port) > 65535:
            raise ValueError(f"port must be an integer in 1..65535, got {port!r}")
        eff_port = int(port)

    selected_hcas = _normalize_hca_filter(hca)
    primary_hca = selected_hcas[0] if selected_hcas else None

    unavailable_fields: list[str] = []
    errors: list[str] = []
    codes: list[str] = []

    fabric_attached = isinstance(fabric_info, Mapping) and bool(fabric_info)
    # Default conservatively to single-rail physical ceiling; multi-rail aggregation is enabled
    # ONLY AFTER parsing captures affirmative evidence of >= 2 distinct independent active rails!
    fabric_line_rate_gbs, fabric_degraded = _resolve_fabric_line_rate(
        fabric_info,
        hca=selected_hcas,
        allow_multi_rail_sum=False,
    )
    if not fabric_attached:
        codes.append("FABRIC_REPORT_MISSING")
    if fabric_line_rate_gbs is None:
        unavailable_fields.append("roofline.fabric_line_rate_gbs")
        unavailable_fields.append("roofline.line_rate_efficiency_pct")

    # P0-3: Require affirmative schema, ok=True, fabric_health="HEALTHY", zero hard failures,
    # active selected link(s), and verified host congestion policy INDEPENDENTLY for every selected HCA,
    # regardless of whether optional `diagnostics` block is present or empty!
    fabric_hard_failures: list[str] = []
    fabric_policy_unverified = False
    if fabric_attached:
        diag_fb = fabric_info.get("diagnostics")
        unavail_fb = {str(x) for x in (fabric_info.get("unavailable_fields") or [])}
        puf_list: list[str] = []
        flag_unavail = False
        if isinstance(diag_fb, Mapping):
            hlf = diag_fb.get("hard_link_failures")
            if isinstance(hlf, list) and hlf:
                fabric_hard_failures = [str(x) for x in hlf]
                fabric_degraded = True
            puf_raw = diag_fb.get("policy_unavailable_fields")
            puf_list = [str(f) for f in puf_raw] if isinstance(puf_raw, list) else []
            diag_codes_fb = diag_fb.get("codes") if isinstance(diag_fb.get("codes"), list) else []
            flag_unavail = bool(diag_fb.get("policy_visibility_unavailable") is True) or (
                "POLICY_VISIBILITY_UNAVAILABLE" in diag_codes_fb
            )

        puf_and_unavail = set(puf_list) | unavail_fb
        # Standalone policy_visibility_unavailable flag with no field breakdown MUST withhold auth
        if flag_unavail and not puf_list:
            fabric_policy_unverified = True
        else:
            pol_mode = str(fabric_info.get("policy_mode") or "auto").lower()
            fb_active = [
                h for h in (fabric_info.get("hcas") or [])
                if isinstance(h, Mapping) and h.get("state") == "ACTIVE"
            ]
            if selected_hcas:
                target_hcas = [
                    h for h in fb_active
                    if (h.get("name") in selected_hcas) or (h.get("netdev") in selected_hcas)
                ]
            else:
                target_hcas = fb_active
            for h_item in target_hcas:
                if str(h_item.get("link_layer") or "Ethernet").lower() == "infiniband":
                    continue
                hname = str(h_item.get("name") or "")
                if pol_mode == "lossless_pfc":
                    if h_item.get("pfc_enabled") is None:
                        fabric_policy_unverified = True
                        break
                elif pol_mode == "lossy_ecn":
                    if h_item.get("ecn_enabled") is None:
                        fabric_policy_unverified = True
                        break
                else:
                    # Auto mode: require affirmative PFC or ECN visibility independently on THIS selected HCA
                    if h_item.get("pfc_enabled") is None and h_item.get("ecn_enabled") is None:
                        h_pfc_unavail = f"hca.{hname}.pfc_enabled" in puf_and_unavail
                        h_ecn_unavail = f"hca.{hname}.ecn_enabled" in puf_and_unavail
                        has_explicit_null_policy = (
                            ("pfc_enabled" in h_item and h_item.get("pfc_enabled") is None)
                            or ("ecn_enabled" in h_item and h_item.get("ecn_enabled") is None)
                        )
                        if h_pfc_unavail or h_ecn_unavail or has_explicit_null_policy:
                            fabric_policy_unverified = True
                            break
        if fabric_policy_unverified:
            codes.append("POLICY_VISIBILITY_UNAVAILABLE")

    fabric_verified = bool(
        fabric_attached
        and fabric_info.get("schema") == FABRIC_SCHEMA
        and fabric_info.get("ok") is True
        and str(fabric_info.get("fabric_health") or "").upper() == "HEALTHY"
        and fabric_line_rate_gbs is not None
        and not fabric_degraded
        and not fabric_hard_failures
        and not fabric_policy_unverified
    )

    # Injectable RLIMIT_MEMLOCK preflight check (prefer capture_host values on offline log import)
    is_offline_import = any(
        x is not None for x in (ledger_obj, nccl_log_text, perftest_log_text, doca_log_text)
    )
    if (
        memlock_limit_fn is None
        and is_offline_import
        and isinstance(fabric_info, Mapping)
        and ("memlock_unlimited" in fabric_info or "memlock_soft_bytes" in fabric_info)
    ):
        soft_b = fabric_info.get("memlock_soft_bytes")
        hard_b = fabric_info.get("memlock_hard_bytes")
        unlim = fabric_info.get("memlock_unlimited")
        memlock_info = {
            "memlock_soft_bytes": soft_b,
            "memlock_hard_bytes": hard_b,
            "memlock_unlimited": unlim,
            "low_memlock": bool(unlim is False and _is_real_int(soft_b) and int(soft_b) < MIN_RDMA_MEMLOCK_BYTES),
        }
        memlock_source = "capture_host"
    else:
        memlock_info = _probe_memlock_limit(memlock_limit_fn=memlock_limit_fn)
        memlock_source = "injected" if memlock_limit_fn is not None else "local_process"
    fabric_has_active_hca = bool(
        isinstance(fabric_info, Mapping)
        and any(
            isinstance(h, Mapping) and h.get("state") == "ACTIVE"
            for h in (fabric_info.get("hcas") or [])
        )
    )

    # Evaluate optional port counter snapshots
    counter_deltas, cnt_codes, cnt_errors, cnt_degraded, cnt_impossible = _evaluate_counter_snapshots(
        counter_before,
        counter_after,
        max_rate_gbs=fabric_line_rate_gbs,
        elapsed_s=elapsed_s,
    )
    codes.extend(cnt_codes)
    errors.extend(cnt_errors)

    points: list[dict[str, Any]] = []
    transport_status = "unknown"
    transport_detail: dict[str, Any] | None = None
    tcp_fallback_detected = False
    degraded_link_detected = bool(fabric_degraded or cnt_degraded)
    impossible_rate_detected = bool(cnt_impossible)
    cmd_failed = False

    # Enforce strict bidirectional isolation between requested tool_family and supplied offline input source(s)
    provided_sources = [
        name
        for name, val in (
            ("ledger_obj", ledger_obj),
            ("nccl_log_text", nccl_log_text),
            ("perftest_log_text", perftest_log_text),
            ("doca_log_text", doca_log_text),
        )
        if val is not None
    ]
    input_source_mismatch = False
    if len(provided_sources) > 1:
        input_source_mismatch = True
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"Conflicting offline log sources supplied simultaneously: {', '.join(provided_sources)}."
        )
    elif ledger_obj is not None and tool_family != "ibverbs_ring":
        input_source_mismatch = True
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"ledger_obj input requires tool_family='ibverbs_ring', but requested tool {tool!r} has {tool_family!r}."
        )
    elif nccl_log_text is not None and tool_family != "nccl_tests":
        input_source_mismatch = True
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"nccl_log_text input requires tool_family='nccl_tests', but requested tool {tool!r} has {tool_family!r}."
        )
    elif doca_log_text is not None and tool_family != "doca_perftest":
        input_source_mismatch = True
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"doca_log_text input requires tool_family='doca_perftest', but requested tool {tool!r} has {tool_family!r}."
        )
    elif perftest_log_text is not None and tool_family not in ("rdma_perftest", "doca_perftest"):
        input_source_mismatch = True
        codes.append("COMM_TOOL_MISMATCH")
        errors.append(
            f"perftest_log_text input is incompatible with requested tool {tool!r} ({tool_family!r})."
        )

    executed_hcas: list[str] | None = None
    configured_hca_filter: list[str] | None = list(selected_hcas) if selected_hcas else None

    # Enforce option/rail constraints uniformly across BOTH offline imports and live launches
    options_unsupported = False
    if tool_family in ("rdma_perftest", "doca_perftest") and selected_hcas and len(selected_hcas) > 1:
        options_unsupported = True
        cmd_failed = True
        codes.append("UNSUPPORTED_COMM_BENCH_OPTIONS")
        errors.append(
            f"Single-process {tool!r} ({tool_family}) accepts at most one HCA per invocation, "
            f"got {selected_hcas!r}; launch one process per rail or pass a single --hca."
        )
    elif norm_role == "server" and eff_peer is not None:
        options_unsupported = True
        cmd_failed = True
        codes.append("UNSUPPORTED_COMM_BENCH_OPTIONS")
        errors.append(
            f"Contradictory options for {tool!r}: role='server' does not accept --peer / --peer-host ({eff_peer!r})."
        )
    elif tool_family == "nccl_tests" and (norm_role is not None or eff_peer is not None or eff_port is not None):
        options_unsupported = True
        cmd_failed = True
        codes.append("UNSUPPORTED_COMM_BENCH_OPTIONS")
        errors.append(
            f"nccl-tests tool {tool!r} does not accept point-to-point --role/--peer/--port flags; "
            "configure collectives via launcher_cmd / NCCL env vars."
        )

    if input_source_mismatch or options_unsupported:
        pass
    # Mode 1: Raw ibverbs ring ledger (no NCCL required)
    elif ledger_obj is not None:
        ledger_res = parse_ibverbs_ring_ledger(ledger_obj)
        tool_family = "ibverbs_ring"
        collective = ledger_res["collective"]
        if _is_real_int(ledger_res.get("ranks")):
            ranks = int(ledger_res["ranks"])
        points = ledger_res["points"]
        transport_status = ledger_res["transport_status"]
        transport_detail = ledger_res
        codes.extend(ledger_res["codes"])
        errors.extend(ledger_res["errors"])

    # Mode 2: Offline NCCL log text
    elif nccl_log_text is not None:
        points, transport_status, transport_detail, tcp_fallback_detected, n_codes, n_errors = _ingest_nccl_output(
            nccl_log_text,
            tool=tool,
            collective=collective,
            ranks=ranks,
            counter_deltas=counter_deltas,
        )
        codes.extend(n_codes)
        errors.extend(n_errors)

    # Mode 3: Offline perftest (rdma_perftest or doca_perftest) log text
    elif perftest_log_text is not None or doca_log_text is not None:
        raw_pt = doca_log_text if doca_log_text is not None else perftest_log_text
        assert raw_pt is not None
        points, transport_status, pt_codes, pt_errors = _ingest_perftest_output(
            raw_pt,
            tool=tool,
            tool_key=tool_key,
            expected_family=tool_family,
            counter_deltas=counter_deltas,
            fabric_info=fabric_info,
        )
        codes.extend(pt_codes)
        errors.extend(pt_errors)

    # Mode 4: Injectable live command invocation (uses the EXACT same post-parse verifiers as offline modes)
    else:
        if default_binary is None:
            errors.append(f"Tool {tool!r} requires ledger_obj input.")
            codes.append("MISSING_LEDGER_INPUT")
            cmd_failed = True
        else:
            runner = run_fn or _default_run_fn
            argv: list[str] = list(launcher_cmd) if launcher_cmd else []
            if tool_family == "nccl_tests":
                if selected_hcas:
                    argv.extend(["env", f"NCCL_IB_HCA={','.join(selected_hcas)}"])
                    # NCCL_IB_HCA is a candidate prefix/filter list, NOT proven active rails
                    configured_hca_filter = list(selected_hcas)
                argv.extend([
                    default_binary,
                    "-b", str(int(min_bytes)),
                    "-e", str(int(max_bytes)),
                    "-f", "2",
                    "-n", str(int(iters)),
                    "-w", str(int(warmup)),
                ])
            elif tool_family == "doca_perftest":
                pt_mode = "lat" if "lat" in tool_key else "bw"
                argv.extend([default_binary, "--mode", pt_mode, "--iters", str(int(iters))])
                if primary_hca:
                    argv.extend(["--device", str(primary_hca)])
                    executed_hcas = [primary_hca]
                if gid_index is not None:
                    argv.extend(["--gid-index", str(int(gid_index))])
                if eff_port is not None:
                    argv.extend(["--port", str(eff_port)])
                if norm_role == "server":
                    argv.extend(["--role", "server"])
                elif norm_role == "client":
                    argv.extend(["--role", "client"])
                    if eff_peer:
                        argv.append(eff_peer)
                elif eff_peer:
                    argv.append(eff_peer)
            else:
                argv.extend([default_binary, "-n", str(int(iters))])
                if primary_hca:
                    argv.extend(["-d", str(primary_hca)])
                    executed_hcas = [primary_hca]
                if gid_index is not None:
                    argv.extend(["-x", str(int(gid_index))])
                if eff_port is not None:
                    argv.extend(["-p", str(eff_port)])
                if norm_role == "client":
                    if eff_peer:
                        argv.append(eff_peer)
                elif norm_role is None and eff_peer:
                    argv.append(eff_peer)

            if norm_role == "client" and tool_family in ("rdma_perftest", "doca_perftest") and not eff_peer:
                cmd_failed = True
                codes.append("MISSING_PEER_HOST")
                errors.append(f"role='client' for {tool!r} requires --peer / --peer-host.")
            else:
                rc, stdout_txt, stderr_txt = runner(argv)
                combined = f"{stdout_txt}\n{stderr_txt}".strip()
                if rc != 0:
                    cmd_failed = True
                    codes.append("COMM_BENCH_CMD_FAILED")
                    errors.append(f"Benchmark command exited with code {rc}: {stderr_txt.strip() or stdout_txt.strip()}")
                elif tool_family == "nccl_tests":
                    points, transport_status, transport_detail, tcp_fallback_detected, n_codes, n_errors = _ingest_nccl_output(
                        combined,
                        tool=tool,
                        collective=collective,
                        ranks=ranks,
                        counter_deltas=counter_deltas,
                    )
                    codes.extend(n_codes)
                    errors.extend(n_errors)
                else:
                    points, transport_status, pt_codes, pt_errors = _ingest_perftest_output(
                        combined,
                        tool=tool,
                        tool_key=tool_key,
                        expected_family=tool_family,
                        counter_deltas=counter_deltas,
                        fabric_info=fabric_info,
                    )
                    codes.extend(pt_codes)
                    errors.extend(pt_errors)

    # Post-parse multi-rail ceiling upgrade: ONLY sum multiple independent rails for NCCL
    # when the captured transport log affirmatively proves >= 2 distinct active RDMA devices
    # AND those HCAs are proven independent (not in any shared-port group, including tentative).
    if tool_family == "nccl_tests" and isinstance(transport_detail, Mapping):
        obs_ib_names = list(transport_detail.get("observed_ib_hca_names") or [])
        obs_ib_map = transport_detail.get("observed_ib_dev_map") or {}
        obs_dev_idxs = list(transport_detail.get("observed_net_ib_dev_indices") or [])
        active_mapped_hcas = [
            str(obs_ib_map[didx])
            for didx in obs_dev_idxs
            if isinstance(obs_ib_map, Mapping) and didx in obs_ib_map
        ]
        if active_mapped_hcas:
            executed_hcas = _dedupe_preserve(active_mapped_hcas)
        elif obs_ib_names:
            executed_hcas = obs_ib_names
        if fabric_attached and len(obs_dev_idxs) >= 2:
            proven_rails: list[str] = []
            if isinstance(obs_ib_map, Mapping) and obs_ib_map:
                for didx in obs_dev_idxs:
                    dname = obs_ib_map.get(didx)
                    if dname and (selected_hcas is None or dname in selected_hcas):
                        if dname not in proven_rails:
                            proven_rails.append(str(dname))
            elif selected_hcas and len(selected_hcas) >= 2:
                proven_rails = list(selected_hcas[: len(obs_dev_idxs)])
            if len(proven_rails) >= 2:
                # Require distinct hardware port/board evidence when multiple HCAs are summed;
                # never assume independence for HCAs in any shared_physical_port_groups.
                multi_rate, multi_deg = _resolve_fabric_line_rate(
                    fabric_info,
                    hca=proven_rails,
                    allow_multi_rail_sum=True,
                )
                if multi_rate is not None:
                    fabric_line_rate_gbs = multi_rate
                    if multi_deg:
                        fabric_degraded = True
                        degraded_link_detected = True

    # Roofline & OLS alpha-beta fit
    fit = fit_alpha_beta(points)
    if fit.get("alpha_physical_valid") is False:
        codes.append("NON_PHYSICAL_NEGATIVE_INTERCEPT")

    if memlock_info["low_memlock"] and (
        fabric_has_active_hca
        or selected_hcas is not None
        or transport_status == "rdma_verified"
        or tool_family in ("rdma_perftest", "doca_perftest", "ibverbs_ring")
    ):
        codes.append("LOW_MEMLOCK_LIMIT")
    peak_busbw_gbs, max_directional_gbs, max_directional_src = _collect_measured_directional_rates(
        points,
        collective=collective,
        ranks=int(ranks),
    )

    line_rate_efficiency_pct: float | None = None
    if fabric_line_rate_gbs is not None and fabric_line_rate_gbs > 0.0:
        if peak_busbw_gbs is not None:
            line_rate_efficiency_pct = round((peak_busbw_gbs / fabric_line_rate_gbs) * 100.0, 4)
        # Check EVERY measured directional rate (in_place, out_of_place, bw_peak, recomputed)
        # against the physical directional fabric line rate. NEVER clip above 100%!
        if max_directional_gbs is not None and max_directional_gbs > fabric_line_rate_gbs * (1.0 + 1e-9):
            impossible_rate_detected = True
            max_eff = round((max_directional_gbs / fabric_line_rate_gbs) * 100.0, 4)
            if line_rate_efficiency_pct is None or max_eff > line_rate_efficiency_pct:
                line_rate_efficiency_pct = max_eff
            if peak_busbw_gbs is None or max_directional_gbs > peak_busbw_gbs:
                peak_busbw_gbs = max_directional_gbs
            codes.append("IMPOSSIBLE_DIRECTIONAL_RATE")
            errors.append(
                f"Measured directional rate ({max_directional_src}={max_directional_gbs:g} GB/s, "
                f"{max_eff:.2f}%) exceeds physical fabric line rate ({fabric_line_rate_gbs:g} GB/s)."
            )

    # Check fabric_info TCP fallback risk
    if isinstance(fabric_info, Mapping):
        nccl_blk = fabric_info.get("nccl")
        if isinstance(nccl_blk, Mapping) and nccl_blk.get("tcp_fallback_risk") is True:
            if transport_status != "rdma_verified":
                tcp_fallback_detected = True

    # Check large-message bandwidth heuristics (>= 16 MiB)
    large_pts = [
        p for p in points
        if _is_real_int(p.get("bytes")) and int(p["bytes"]) >= 16 * 1024 * 1024
        and _is_real_number(p.get("busbw_gbs"))
    ]
    if large_pts and fabric_line_rate_gbs is not None and fabric_line_rate_gbs > 0.0 and not impossible_rate_detected:
        max_large_busbw = max(float(p["busbw_gbs"]) for p in large_pts)
        large_eff_pct = (max_large_busbw / fabric_line_rate_gbs) * 100.0
        # Silent TCP fallback heuristic on >= 100 GbE (12.5 GB/s) when transport is unverified
        if (
            fabric_line_rate_gbs >= 12.5
            and transport_status != "rdma_verified"
            and large_eff_pct < 15.0
        ):
            tcp_fallback_detected = True
        if large_eff_pct < 60.0:
            degraded_link_detected = True

    # Reject non-empty point sets that still lack usable positive finite measurements
    if points:
        has_unmeasured_pt = any(
            not (
                (_is_real_number(p.get("busbw_gbs")) and float(p["busbw_gbs"]) > 0.0)
                or (_is_real_number(p.get("time_us")) and float(p["time_us"]) > 0.0)
            )
            for p in points
            if isinstance(p, Mapping)
        )
        if has_unmeasured_pt or (peak_busbw_gbs is None and not impossible_rate_detected):
            codes.append("INVALID_BENCHMARK_MEASUREMENT")
            errors.append(
                "One or more benchmark points lack usable positive finite bandwidth or elapsed time measurements."
            )

    if tcp_fallback_detected:
        codes.append("TCP_FALLBACK_DETECTED")
    if degraded_link_detected:
        codes.append("ROCE_FABRIC_DEGRADED")
    if impossible_rate_detected:
        codes.append("IMPOSSIBLE_DIRECTIONAL_RATE")

    if not points and "COMM_TOOL_MISMATCH" not in codes and not cmd_failed:
        codes.append("NO_BENCHMARK_POINTS")

    codes = _dedupe_preserve(codes)

    # Determine ok, degraded, authorized_for_dossier, and exit_code
    hard_verification_codes = {
        "IMPOSSIBLE_DIRECTIONAL_RATE",
        "COMM_TOOL_MISMATCH",
        "COLLECTIVE_VERIFICATION_WRONG",
        "INVALID_BENCHMARK_MEASUREMENT",
        "INVALID_BENCHMARK_ROW",
        "CONFLICTING_RATE_UNITS",
        "UNSUPPORTED_COMM_BENCH_OPTIONS",
        "IBVERBS_FAILED_CQE",
        "IBVERBS_RECEIVER_UNVERIFIED",
        "IBVERBS_RECEIVER_SEQ_MISMATCH",
        "IBVERBS_CHECKSUM_FAILED",
        "IBVERBS_STALE_GENERATION",
        "IBVERBS_DUPLICATE_WR_SEQ",
        "IBVERBS_WR_SEQ_GAP",
        "IBVERBS_MISSING_WR_SEQ",
        "COUNTER_BOOT_ID_CHANGED",
        "COUNTER_RESET_DETECTED",
        "COUNTER_NEGATIVE_OR_AMBIGUOUS_WRAP",
    }
    has_hard_fail = bool(hard_verification_codes.intersection(codes)) or bool(errors)

    degraded = bool(tcp_fallback_detected or degraded_link_detected)

    if cmd_failed:
        ok = False
        authorized_for_dossier = False
        exit_code = 1
    elif has_hard_fail:
        ok = False
        authorized_for_dossier = False
        exit_code = 2
    elif tcp_fallback_detected:
        authorized_for_dossier = False
        if allow_tcp:
            # --allow-tcp allows diagnostic completion, marks degraded=True, still blocks dossier
            ok = True
            exit_code = 0
        else:
            ok = False
            exit_code = 2
    elif degraded_link_detected:
        ok = False
        authorized_for_dossier = False
        exit_code = 2
    elif not points:
        ok = False
        authorized_for_dossier = False
        codes = _dedupe_preserve(codes + ["NO_BENCHMARK_POINTS"])
        errors.append("No benchmark measurement points were parsed.")
        exit_code = 2
    else:
        ok = True
        authorized_for_dossier = bool(
            fabric_attached
            and fabric_verified
            and transport_status in ("rdma_verified", "local_only")
        )
        exit_code = 0

    roofline = {
        "alpha_us": fit["alpha_us"],
        "alpha_physical_valid": fit["alpha_physical_valid"],
        "beta_gbs": fit["beta_gbs"],
        "fit_r2": fit["fit_r2"],
        "half_bw_msg_bytes": fit["half_bw_msg_bytes"],
        "warnings": list(fit.get("warnings") or []),
        "fabric_line_rate_gbs": fabric_line_rate_gbs,
        "peak_busbw_gbs": peak_busbw_gbs,
        "line_rate_efficiency_pct": line_rate_efficiency_pct,
    }

    result: dict[str, Any] = {
        "schema": COMM_BENCH_SCHEMA,
        "ok": ok,
        "tool": tool,
        "tool_family": tool_family,
        "collective": collective,
        "ranks": int(ranks),
        "fabric_attached": fabric_attached,
        "transport_status": transport_status,
        "degraded": degraded,
        "authorized_for_dossier": authorized_for_dossier,
        "memlock_soft_bytes": memlock_info["memlock_soft_bytes"],
        "memlock_hard_bytes": memlock_info["memlock_hard_bytes"],
        "memlock_unlimited": memlock_info["memlock_unlimited"],
        "memlock_source": memlock_source,
        "points": points,
        "roofline": roofline,
        "diagnostics": {
            "tcp_fallback_detected": tcp_fallback_detected,
            "degraded_link_detected": degraded_link_detected,
            "impossible_rate_detected": impossible_rate_detected,
            "counter_deltas": counter_deltas,
            "codes": codes,
        },
        "transport_detail": transport_detail,
        "unavailable_fields": _dedupe_preserve(unavailable_fields),
        "errors": errors,
        "exit_code": exit_code,
    }
    if norm_role is not None or eff_peer is not None or eff_port is not None or selected_hcas is not None:
        result["execution_config"] = {
            "role": norm_role,
            "peer": eff_peer,
            "port": eff_port,
            "requested_hcas": selected_hcas,
            "configured_hca_filter": configured_hca_filter,
            "executed_hcas": executed_hcas,
            "hcas": selected_hcas,
        }
    return result


def compare_comm_benches(
    parent: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two ``cuda-xray-comm-bench/1`` results fail-closed.

    Rejects cross-tool comparisons (e.g., ``doca_perftest`` vs ``rdma_perftest``
    / ``ib_write_bw``) with ``COMM_TOOL_MISMATCH`` and exit code ``2``, as well
    as cross-collective, cross-rank, or impossible-rate comparisons.
    """
    errors: list[str] = []

    if parent.get("schema") != COMM_BENCH_SCHEMA or candidate.get("schema") != COMM_BENCH_SCHEMA:
        return {
            "ok": False,
            "comparable": False,
            "code": "COMM_SCHEMA_MISMATCH",
            "exit_code": 2,
            "errors": [f"Both parent and candidate must use schema {COMM_BENCH_SCHEMA!r}."],
        }

    p_fam = parent.get("tool_family")
    c_fam = candidate.get("tool_family")
    if not p_fam or not c_fam or p_fam != c_fam:
        return {
            "ok": False,
            "comparable": False,
            "code": "COMM_TOOL_MISMATCH",
            "exit_code": 2,
            "parent_tool_family": p_fam,
            "candidate_tool_family": c_fam,
            "errors": [
                f"Cannot compare communication benchmarks across different tool families: "
                f"parent={p_fam!r} vs candidate={c_fam!r}."
            ],
        }

    # Verify point-level tool_family agreement and reject reports flagged with COMM_TOOL_MISMATCH
    point_families_by_side: dict[str, set[str]] = {}
    for label, obj, top_fam in (("parent", parent, p_fam), ("candidate", candidate, c_fam)):
        diag = obj.get("diagnostics") or {}
        diag_codes = set(diag.get("codes") or []) if isinstance(diag, Mapping) else set()
        if "COMM_TOOL_MISMATCH" in diag_codes:
            return {
                "ok": False,
                "comparable": False,
                "code": "COMM_TOOL_MISMATCH",
                "exit_code": 2,
                "parent_tool_family": p_fam,
                "candidate_tool_family": c_fam,
                "errors": [f"{label} benchmark flagged COMM_TOOL_MISMATCH; comparison rejected."],
            }
        pt_fams: set[str] = set()
        for pt in obj.get("points") or []:
            if isinstance(pt, Mapping):
                pf = pt.get("tool_family") or pt.get("source_tool_family")
                if pf is not None:
                    pt_fams.add(str(pf))
        if pt_fams and (len(pt_fams) > 1 or any(pf != top_fam for pf in pt_fams)):
            return {
                "ok": False,
                "comparable": False,
                "code": "COMM_TOOL_MISMATCH",
                "exit_code": 2,
                "parent_tool_family": p_fam,
                "candidate_tool_family": c_fam,
                "errors": [
                    f"{label} benchmark has point-level tool_family {sorted(pt_fams)!r} "
                    f"disagreeing with top-level tool_family {top_fam!r}."
                ],
            }
        point_families_by_side[label] = pt_fams

    if (
        point_families_by_side["parent"]
        and point_families_by_side["candidate"]
        and point_families_by_side["parent"] != point_families_by_side["candidate"]
    ):
        return {
            "ok": False,
            "comparable": False,
            "code": "COMM_TOOL_MISMATCH",
            "exit_code": 2,
            "parent_tool_family": p_fam,
            "candidate_tool_family": c_fam,
            "errors": [
                f"Point-level tool families disagree between parent "
                f"{sorted(point_families_by_side['parent'])!r} and candidate "
                f"{sorted(point_families_by_side['candidate'])!r}."
            ],
        }

    if parent.get("collective") != candidate.get("collective"):
        return {
            "ok": False,
            "comparable": False,
            "code": "COMM_COLLECTIVE_MISMATCH",
            "exit_code": 2,
            "errors": [
                f"Cannot compare different collectives: parent={parent.get('collective')!r} "
                f"vs candidate={candidate.get('collective')!r}."
            ],
        }

    if parent.get("ranks") != candidate.get("ranks"):
        return {
            "ok": False,
            "comparable": False,
            "code": "COMM_RANKS_MISMATCH",
            "exit_code": 2,
            "errors": [
                f"Cannot compare different rank counts: parent={parent.get('ranks')!r} "
                f"vs candidate={candidate.get('ranks')!r}."
            ],
        }

    for label, obj in (("parent", parent), ("candidate", candidate)):
        diag = obj.get("diagnostics") or {}
        if isinstance(diag, Mapping) and diag.get("impossible_rate_detected") is True:
            return {
                "ok": False,
                "comparable": False,
                "code": "IMPOSSIBLE_DIRECTIONAL_RATE",
                "exit_code": 2,
                "errors": [f"{label} benchmark flagged IMPOSSIBLE_DIRECTIONAL_RATE; comparison rejected."],
            }
        if obj.get("ok") is not True or obj.get("authorized_for_dossier") is not True:
            diag_codes = list(diag.get("codes") or []) if isinstance(diag, Mapping) else []
            return {
                "ok": False,
                "comparable": False,
                "code": "COMM_BENCH_UNVERIFIED",
                "exit_code": 2,
                "errors": [
                    f"{label} benchmark is failed or unauthorized for comparison "
                    f"(ok={obj.get('ok')!r}, authorized_for_dossier={obj.get('authorized_for_dossier')!r}, "
                    f"codes={diag_codes!r})."
                ],
            }
        pts_list = obj.get("points") or []
        if not pts_list:
            return {
                "ok": False,
                "comparable": False,
                "code": "NO_BENCHMARK_POINTS",
                "exit_code": 2,
                "errors": [f"{label} benchmark has no measurement points; comparison rejected."],
            }
        roof_obj = obj.get("roofline") if isinstance(obj.get("roofline"), Mapping) else {}
        roof_peak = roof_obj.get("peak_busbw_gbs")
        has_bad_point = any(
            not isinstance(pt, Mapping)
            or not (
                (_is_real_number(pt.get("busbw_gbs")) and float(pt["busbw_gbs"]) > 0.0)
                or (_is_real_number(pt.get("time_us")) and float(pt["time_us"]) > 0.0)
            )
            for pt in pts_list
        )
        if not (_is_real_number(roof_peak) and float(roof_peak) > 0.0) or has_bad_point:
            return {
                "ok": False,
                "comparable": False,
                "code": "INVALID_BENCHMARK_MEASUREMENT",
                "exit_code": 2,
                "errors": [
                    f"{label} benchmark lacks usable positive numeric bandwidth/latency measurements "
                    f"(peak_busbw_gbs={roof_peak!r}); comparison rejected."
                ],
            }

    p_roof = parent.get("roofline") or {}
    c_roof = candidate.get("roofline") or {}

    p_beta = p_roof.get("beta_gbs")
    c_beta = c_roof.get("beta_gbs")
    beta_speedup_x = (
        round(float(c_beta) / float(p_beta), 6)
        if _is_real_number(p_beta) and _is_real_number(c_beta) and float(p_beta) > 0.0
        else None
    )

    p_peak = p_roof.get("peak_busbw_gbs")
    c_peak = c_roof.get("peak_busbw_gbs")
    peak_busbw_ratio = (
        round(float(c_peak) / float(p_peak), 6)
        if _is_real_number(p_peak) and _is_real_number(c_peak) and float(p_peak) > 0.0
        else None
    )

    p_alpha = p_roof.get("alpha_us")
    c_alpha = c_roof.get("alpha_us")
    alpha_delta_us = (
        round(float(c_alpha) - float(p_alpha), 6)
        if _is_real_number(p_alpha) and _is_real_number(c_alpha)
        else None
    )

    p_eff = p_roof.get("line_rate_efficiency_pct")
    c_eff = c_roof.get("line_rate_efficiency_pct")
    efficiency_delta_pct = (
        round(float(c_eff) - float(p_eff), 4)
        if _is_real_number(p_eff) and _is_real_number(c_eff)
        else None
    )

    # Match points by message byte size
    p_by_size = {
        int(pt["bytes"]): pt
        for pt in (parent.get("points") or [])
        if isinstance(pt, Mapping) and _is_real_int(pt.get("bytes"))
    }
    per_size_deltas: list[dict[str, Any]] = []
    for pt in candidate.get("points") or []:
        if not isinstance(pt, Mapping) or not _is_real_int(pt.get("bytes")):
            continue
        sz = int(pt["bytes"])
        if sz not in p_by_size:
            continue
        ppt = p_by_size[sz]
        p_bw = ppt.get("busbw_gbs")
        c_bw = pt.get("busbw_gbs")
        bw_ratio = (
            round(float(c_bw) / float(p_bw), 6)
            if _is_real_number(p_bw) and _is_real_number(c_bw) and float(p_bw) > 0.0
            else None
        )
        per_size_deltas.append({
            "bytes": sz,
            "parent_busbw_gbs": p_bw,
            "candidate_busbw_gbs": c_bw,
            "busbw_ratio": bw_ratio,
        })

    return {
        "ok": True,
        "comparable": True,
        "code": None,
        "exit_code": 0,
        "tool_family": p_fam,
        "collective": parent.get("collective"),
        "ranks": parent.get("ranks"),
        "beta_speedup_x": beta_speedup_x,
        "peak_busbw_ratio": peak_busbw_ratio,
        "alpha_delta_us": alpha_delta_us,
        "efficiency_delta_pct": efficiency_delta_pct,
        "per_size_deltas": per_size_deltas,
        "errors": errors,
    }


def exit_code_for_comm_bench(report: Mapping[str, Any]) -> int:
    """Return canonical CLI exit code for a ``cuda-xray-comm-bench/1`` report."""
    if _is_real_int(report.get("exit_code")):
        return int(report["exit_code"])
    return 0 if report.get("ok") is True else 2
