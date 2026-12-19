"""Nsight Compute (`ncu`), Nsight Systems (`nsys`), and ERR_NVGPUCTRPERM fallback profiling.

Auto-discovers `ncu` (PATH + /opt/nvidia/nsight-compute/*/ncu) and `nsys`
(PATH + /opt/nvidia/nsight-systems/*/{nsys,bin/nsys,target-linux-*/nsys}).

Supports all real Nsight export formats:
  - Nsight Compute default CSV (`ncu -i REPORT --csv`, human-readable metric labels)
  - Nsight Compute metric-name CSV (`ncu --csv --print-metric-name name --print-units base`)
  - Nsight Compute raw page CSV (`ncu --page raw --csv`, wide format with row-2 units)
  - Nsight Systems `cuda_gpu_trace` CSV (with or without `Processing [...]` preamble) and
    fixed-width text table (`** CUDA GPU Trace`)
  - True per-device interval-sweep exclusive time (nested concurrent kernels receive 0% exclusive share)
  - Strict separation of memory copies/memsets vs compute kernels and explicit unknown graph metadata
  - `ERR_NVGPUCTRPERM` fallback ONLY via an explicit validated CUDA-events runner (`--fallback-cmd`),
    with every unmeasured hardware counter explicitly listed in `missing_metrics`.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .analyzer import demangle_short_name
from .chip_profiles import ChipProfile, resolve_chip_profile
from .toolchain import (
    build_unprivileged_fallback_guidance,
    detect_wsl2,
    discover_ncu,
    discover_nsys,
    format_ncu_permission_warning,
    ncu_permission_remediation,
    nsys_no_kernel_remediation,
)

SCHEMA = "cuda-xray-profile/1"
APP_WALL_RECEIPT_SCHEMA = "cuda-xray-app-wall-receipt/1"
APP_WALL_EPOCH_MONOTONIC_TOLERANCE_MS = 5.0
APP_WALL_ACTIVITY_WINDOW_TOLERANCE_S = 0.001
APP_WALL_LAUNCH_TOLERANCE_S = 0.0001
SubprocFn = Callable[[list[str]], "tuple[int, str, str]"]


def _norm_cuda_uuid_key(raw: str | None) -> str | None:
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


def compute_app_wall_receipt_sha256(obj: dict[str, Any]) -> str:
    body = {k: v for k, v in obj.items() if k != "receipt_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_app_wall_receipt(receipt: dict[str, Any] | Path | str) -> dict[str, Any]:
    """Strictly verify an external profiled-workload wall-time receipt (`cuda-xray-app-wall-receipt/1`)."""
    if isinstance(receipt, (str, Path)):
        p = Path(receipt)
        if not p.is_file():
            raise ValueError(f"app_wall_receipt file not found: {p}")
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Malformed app_wall_receipt JSON {p}: {exc}") from exc
    elif isinstance(receipt, dict):
        obj = dict(receipt)
    else:
        raise ValueError("app_wall_receipt must be a JSON object or file path")
    if not isinstance(obj, dict):
        raise ValueError("app_wall_receipt must be a JSON object")
    if obj.get("schema") != APP_WALL_RECEIPT_SCHEMA:
        raise ValueError(f"Invalid app_wall_receipt schema: expected {APP_WALL_RECEIPT_SCHEMA!r}, got {obj.get('schema')!r}")
    if obj.get("ok") is not True:
        raise ValueError(f"Refusing failed app_wall_receipt (ok={obj.get('ok')!r})")
    rec_sha = str(obj.get("receipt_sha256") or "").strip().lower()
    exp_sha = compute_app_wall_receipt_sha256(obj)
    if not re.fullmatch(r"[0-9a-f]{64}", rec_sha) or rec_sha != exp_sha:
        raise ValueError("app_wall_receipt receipt_sha256 mismatch or missing")
    run_id = obj.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"app_wall_receipt missing required non-empty run_id={run_id!r}")
    rc_val = obj.get("child_returncode")
    if isinstance(rc_val, bool) or not isinstance(rc_val, int) or rc_val != 0:
        raise ValueError(f"app_wall_receipt requires child_returncode==0, got {rc_val!r}")
    c_argv = obj.get("child_argv")
    if not isinstance(c_argv, list) or not c_argv or not all(isinstance(a, str) and a != "" for a in c_argv):
        raise ValueError(f"app_wall_receipt missing valid non-empty child_argv={c_argv!r}")
    c_wl = obj.get("child_workload")
    if not isinstance(c_wl, str) or not c_wl.strip():
        raise ValueError(f"app_wall_receipt missing required non-empty child_workload={c_wl!r}")
    c_iters = obj.get("child_iters")
    if isinstance(c_iters, bool) or not isinstance(c_iters, int) or c_iters <= 0:
        raise ValueError(f"app_wall_receipt missing valid positive integer child_iters={c_iters!r}")
    norm_u = _norm_cuda_uuid_key(obj.get("child_device_uuid"))
    if norm_u is None:
        raise ValueError(f"app_wall_receipt missing valid CUDA child_device_uuid={obj.get('child_device_uuid')!r}")
    ext_ms = obj.get("external_wall_ms")
    if isinstance(ext_ms, bool) or not isinstance(ext_ms, (int, float)) or not math.isfinite(float(ext_ms)) or float(ext_ms) <= 0.0:
        raise ValueError(f"app_wall_receipt invalid external_wall_ms={ext_ms!r}")
    cpid = obj.get("child_pid")
    if isinstance(cpid, bool) or not isinstance(cpid, int) or cpid <= 0:
        raise ValueError(f"app_wall_receipt invalid child_pid={cpid!r}")
    bsha = str(obj.get("child_binary_sha256") or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", bsha):
        raise ValueError(f"app_wall_receipt invalid child_binary_sha256={obj.get('child_binary_sha256')!r}")
    t0 = obj.get("external_launch_epoch_s")
    t1 = obj.get("external_exit_epoch_s")
    if (
        isinstance(t0, bool) or not isinstance(t0, (int, float)) or not math.isfinite(float(t0)) or float(t0) <= 0.0
        or isinstance(t1, bool) or not isinstance(t1, (int, float)) or not math.isfinite(float(t1)) or float(t1) <= float(t0)
    ):
        raise ValueError(f"app_wall_receipt invalid external launch/exit window [{t0!r}, {t1!r}]")
    epoch_dur_ms = (float(t1) - float(t0)) * 1000.0
    tol_ms = max(APP_WALL_EPOCH_MONOTONIC_TOLERANCE_MS, 0.02 * float(ext_ms))
    if abs(epoch_dur_ms - float(ext_ms)) > tol_ms:
        raise ValueError(
            f"Conflicting provenance: app_wall_receipt epoch duration ({epoch_dur_ms:.3f} ms) "
            f"disagrees with monotonic external_wall_ms ({float(ext_ms):.3f} ms) beyond +/-{tol_ms:.1f} ms tolerance"
        )
    int_ms = obj.get("child_internal_wall_ms")
    if int_ms is not None:
        if isinstance(int_ms, bool) or not isinstance(int_ms, (int, float)) or not math.isfinite(float(int_ms)) or float(int_ms) <= 0.0:
            raise ValueError(f"app_wall_receipt invalid child_internal_wall_ms={int_ms!r}")
        if float(int_ms) > float(ext_ms) + 5.0:
            raise ValueError(
                f"Conflicting provenance: child_internal_wall_ms ({float(int_ms):.3f} ms) exceeds "
                f"external_wall_ms ({float(ext_ms):.3f} ms)"
            )
    return obj


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def emit_app_wall_receipt(
    out_path: Path | str | None = None,
    *,
    child_argv: Sequence[str],
    child_pid: int,
    child_device_uuid: str,
    external_wall_ms: float,
    external_launch_epoch_s: float,
    external_exit_epoch_s: float,
    child_returncode: int = 0,
    child_workload: str | None = None,
    child_iters: int = 1,
    child_binary_sha256: str | None = None,
    child_internal_wall_ms: float | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build, strictly verify, and optionally atomically write a `cuda-xray-app-wall-receipt/1` JSON receipt."""
    argv_list = [str(a) for a in child_argv]
    if not argv_list or any(a == "" for a in argv_list):
        raise ValueError(f"emit_app_wall_receipt requires non-empty child_argv, got {argv_list!r}")

    bsha = str(child_binary_sha256 or "").strip().lower()
    if not bsha:
        cand = Path(argv_list[0])
        if not cand.is_file():
            resolved = shutil.which(argv_list[0])
            if resolved:
                cand = Path(resolved)
        if not cand.is_file():
            raise ValueError(
                f"Cannot compute child_binary_sha256: executable {argv_list[0]!r} not found; "
                "pass child_binary_sha256 explicitly."
            )
        bsha = _compute_file_sha256(cand)

    norm_uuid = _norm_cuda_uuid_key(child_device_uuid)
    if norm_uuid is None:
        raise ValueError(f"emit_app_wall_receipt requires valid CUDA child_device_uuid, got {child_device_uuid!r}")

    workload = str(child_workload or "").strip() or Path(argv_list[0]).name or "workload"
    rid = str(run_id or "").strip() or f"xray-{uuid.uuid4().hex[:16]}"
    receipt: dict[str, Any] = {
        "schema": APP_WALL_RECEIPT_SCHEMA,
        "ok": int(child_returncode) == 0,
        "run_id": rid,
        "child_returncode": int(child_returncode),
        "child_argv": argv_list,
        "child_workload": workload,
        "child_iters": int(child_iters),
        "child_device_uuid": norm_uuid,
        "child_pid": int(child_pid),
        "child_binary_sha256": bsha,
        "external_wall_ms": float(external_wall_ms),
        "external_launch_epoch_s": float(external_launch_epoch_s),
        "external_exit_epoch_s": float(external_exit_epoch_s),
    }
    if child_internal_wall_ms is not None:
        receipt["child_internal_wall_ms"] = float(child_internal_wall_ms)
    receipt["receipt_sha256"] = compute_app_wall_receipt_sha256(receipt)

    # Self-verify against the exact same strict verifier used by parse_nsys_sqlite!
    verified = verify_app_wall_receipt(receipt)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(verified, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    return verified


# Discrete GPU core Nsight Compute metrics (sm_86, sm_89, sm_120/gb202 and discrete HBM/GDDR targets)
NCU_CORE_METRICS: tuple[str, ...] = (
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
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

# Unified-memory SoC Nsight Compute metrics (e.g., sm_121/gb10/gb20b where dram__* returns 0 or n/a)
NCU_UNIFIED_SYSMEM_EXTRA_METRICS: tuple[str, ...] = (
    "lts__d_sectors_fill_sysmem.sum",
    "lts__t_sectors_op_write.sum",
    "lts__t_sectors_evict_first.sum",
    "lts__t_sectors_evict_last.sum",
    "lts__t_sectors_evict_normal.sum",
    "lts__t_sectors_srcunit_tma_op_read.sum",
)

NCU_UNIFIED_SYSMEM_METRICS: tuple[str, ...] = (
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    *NCU_UNIFIED_SYSMEM_EXTRA_METRICS,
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

_UNIFIED_TARGET_NAME_RE = re.compile(
    r"\b(?:gb10|gb20b|sm_121a?|grace\s+blackwell\s+gb10)\b",
    re.IGNORECASE,
)


_CC_PAIR_RE = re.compile(r"^\s*(\d+)\.(\d+)\s*$")


def _parse_cc_pair(cc: str | None) -> tuple[int, int] | None:
    if cc is None:
        return None
    m = _CC_PAIR_RE.match(str(cc))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def is_unified_memory_target(
    *,
    chip: str | None = None,
    chip_profile: ChipProfile | Mapping[str, Any] | None = None,
    arch: str | None = None,
    device_name: str | None = None,
    cc: str | None = None,
) -> bool:
    """Return True when target GPU uses coherent unified sysmem (where NCU `dram__*` is 0/n/a).

    Prioritizes explicit ``memory_model`` / ``unified_memory`` metadata from resolved SKU/hardware
    BEFORE numeric compute capability parsing or device-name heuristics.
    """
    if chip_profile is not None:
        if isinstance(chip_profile, Mapping):
            mm = str(chip_profile.get("memory_model") or "").strip().lower()
            if mm in ("unified_coherent", "unified"):
                return True
            if mm and mm.startswith("discrete"):
                return False
            um = chip_profile.get("unified_memory")
            if isinstance(um, bool):
                return um
            p_arch = str(chip_profile.get("arch") or "").strip().lower()
            if p_arch in ("sm_121", "sm_121a"):
                return True
            if p_arch:
                return False
        else:
            mm = str(getattr(chip_profile, "memory_model", "") or "").strip().lower()
            if mm in ("unified_coherent", "unified"):
                return True
            if mm and mm.startswith("discrete"):
                return False
            um = getattr(chip_profile, "unified_memory", None)
            if isinstance(um, bool):
                return um
            p_arch = str(getattr(chip_profile, "arch", "") or "").strip().lower()
            if p_arch in ("sm_121", "sm_121a"):
                return True
            if p_arch:
                return False
    if chip and chip_profile is None:
        try:
            prof = resolve_chip_profile(chip)
            return bool(prof.unified_memory)
        except ValueError:
            pass
    if arch is not None:
        norm_a = str(arch).strip().lower()
        if norm_a in ("sm_121", "sm_121a", "compute_121", "compute_121a"):
            return True
    cc_pair = _parse_cc_pair(cc)
    if cc_pair == (12, 1):
        return True
    for raw in (chip, device_name):
        if raw and _UNIFIED_TARGET_NAME_RE.search(str(raw)):
            return True
    return False


def select_ncu_metrics(
    *,
    chip: str | None = None,
    chip_profile: ChipProfile | Mapping[str, Any] | None = None,
    arch: str | None = None,
    device_name: str | None = None,
) -> tuple[str, ...]:
    """Select NCU metric set: unified sysmem/L2 counters for unified SoCs, exact `dram__*` for discrete GPUs."""
    if is_unified_memory_target(chip=chip, chip_profile=chip_profile, arch=arch, device_name=device_name):
        return NCU_UNIFIED_SYSMEM_METRICS
    return NCU_CORE_METRICS

EXPECTED_NCU_METRICS: tuple[str, ...] = (
    "sol_bw_pct",
    "sol_memory_pct",
    "sol_compute_pct",
    "top_stalls",
    "achieved_occupancy_pct",
    "l1_hit_pct",
    "l2_hit_pct",
    "dram_bytes",
)


def _default_run(
    cmd: list[str],
    timeout: int = 300,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str, str]:
    try:
        run_env = dict(os.environ) if env is not None else None
        if run_env is not None and env is not None:
            run_env.update(env)
        proc = subprocess.run(cmd, env=run_env, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"
    except OSError as exc:
        return 127, "", str(exc)


def build_nsys_profile_cmd(
    nsys_path: str,
    rep_base: Path | str,
    cmd: Sequence[str],
    *,
    is_wsl2: bool = False,
    env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build verified `nsys profile` argv and optional env overrides (WSL2-safe when `is_wsl2=True`).

    Every CLI switch is verified against Nsight Systems (`--trace`, `--sample=none`, `--cpuctxsw=none`,
    `--backtrace=none`, `-o`, `--stats=false`). On WSL2, uses `--trace=cuda,nvtx,osrt` + `--backtrace=none`
    and sets `NSYS_CONFIG_DIRECTIVES` with `CuptiUseRawGpuTimestamps=false` (unless already configured by
    the user) so WDDM virtualized GPUs avoid Linux perf/hardware-timestamp drops without altering native Linux.
    """
    if is_wsl2:
        argv = [
            nsys_path,
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "--cpuctxsw=none",
            "--backtrace=none",
            "-o",
            str(rep_base),
            "--stats=false",
            *list(cmd),
        ]
        e: Mapping[str, str] = os.environ if env is None else env
        existing = str(e.get("NSYS_CONFIG_DIRECTIVES") or "").strip()
        if "CuptiUseRawGpuTimestamps=" in existing:
            directives = existing
        elif existing:
            directives = f"{existing.rstrip(';')};CuptiUseRawGpuTimestamps=false"
        else:
            directives = "CuptiUseRawGpuTimestamps=false"
        return argv, {"NSYS_CONFIG_DIRECTIVES": directives}
    argv = [
        nsys_path,
        "profile",
        "--trace=cuda",
        "--sample=none",
        "--cpuctxsw=none",
        "-o",
        str(rep_base),
        "--stats=false",
        *list(cmd),
    ]
    return argv, {}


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
    if not s or s.lower() in ("n/a", "nan", "none", "-", "inf", "-inf"):
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _norm_stall_name(metric: str) -> str:
    m = str(metric or "").lower().strip()
    m = re.sub(r"^(?:stall_|stall\s+|smsp__(?:average_warps_|warp_)?issue_stalled_|smsp__pcsamp_warps_issue_stalled_)", "", m)
    m = re.sub(r"\.(?:pct|ratio|sum|avg).*$", "", m)
    m = m.replace("_per_warp_active", "").replace("_per_issue_active", "").replace("_not_issued", "")
    m = re.sub(r"\s+", "_", m)
    return m.strip("_.") or metric


def _unit_to_bytes(val: float, unit: str) -> float | None:
    u = (unit or "").strip().lower()
    if "/s" in u or "per_second" in u or "hz" in u:
        return None  # Rate (bandwidth), NOT a byte count!
    if u in ("", "byte", "bytes", "b"):
        return val
    # Nsight Compute uses SI decimal prefixes (Kbyte=1e3, Mbyte=1e6, Gbyte=1e9); IEC uses KiB/MiB/GiB.
    if u in ("kbyte", "kb", "kbytes"):
        return val * 1e3
    if u in ("mbyte", "mb", "mbytes"):
        return val * 1e6
    if u in ("gbyte", "gb", "gbytes"):
        return val * 1e9
    if u == "kib":
        return val * 1024.0
    if u == "mib":
        return val * 1024.0 * 1024.0
    if u == "gib":
        return val * 1024.0 * 1024.0 * 1024.0
    return None


def _unit_to_us(val: float, unit: str) -> float | None:
    u = (unit or "").strip().lower()
    if u in ("ns", "nsecond", "nseconds", "nsec"):
        return val / 1000.0
    if u in ("us", "usecond", "useconds", "usec", "µs"):
        return val
    if u in ("ms", "msecond", "mseconds", "msec"):
        return val * 1000.0
    if u in ("s", "sec", "second", "seconds"):
        return val * 1e6
    if u == "":
        return val
    return None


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


# --------------------------------------------------------------------------- Nsight Compute CSV parser (All 3 Formats)

_EXACT_SOL_DRAM = (
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "DRAM Throughput",
    "sol_bw_pct",
)
_EXACT_SOL_MEM = (
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "Memory Throughput",
    "sol_memory_pct",
)
_EXACT_SOL_COMPUTE = (
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "Compute (SM) Throughput",
    "sol_compute_pct",
)
_EXACT_OCC = (
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "Achieved Occupancy",
    "achieved_occupancy",
    "achieved_occupancy_pct",
)
_EXACT_L1_HIT = (
    "l1tex__t_sector_hit_rate.pct",
    "L1/TEX Hit Rate",
    "l1_hit_pct",
)
_EXACT_L2_HIT = (
    "lts__t_sector_hit_rate.pct",
    "L2 Hit Rate",
    "l2_hit_pct",
)
_EXACT_DURATION = (
    "gpu__time_duration.sum",
    "Duration",
    "duration_us",
)
_EXACT_DRAM_BYTES_TOTAL = ("dram__bytes.sum", "DRAM Bytes", "dram_bytes")
_EXACT_DRAM_BYTES_READ = ("dram__bytes_read.sum",)
_EXACT_DRAM_BYTES_WRITE = ("dram__bytes_write.sum",)
_EXACT_DRAM_BW_BPS = ("dram__bytes.sum.per_second",)
_EXACT_LTS_SYSMEM_READ_SECTORS = ("lts__d_sectors_fill_sysmem.sum",)
_EXACT_LTS_WRITE_SECTORS = ("lts__t_sectors_op_write.sum",)
_EXACT_LTS_EVICT_FIRST = ("lts__t_sectors_evict_first.sum",)
_EXACT_LTS_EVICT_LAST = ("lts__t_sectors_evict_last.sum",)
_EXACT_LTS_EVICT_NORMAL = ("lts__t_sectors_evict_normal.sum",)
_EXACT_TMA_BULK_READ_SECTORS = (
    "lts__t_sectors_srcunit_tma_op_read.sum",
    "lts__d_sectors_fill_sysmem_tma.sum",
    "l1tex__t_sectors_pipe_tma_op_ld.sum",
    "tma_bulk_read_sectors",
)
_SECTOR_BYTES = 32.0


def _is_raw_units_row(row: dict[str, Any]) -> bool:
    """Detect row 2 of `ncu --page raw --csv` which holds units for each metric column."""
    rid = str(row.get("ID") or "").strip()
    kname = str(row.get("Kernel Name") or row.get("Kernel") or "").strip()
    if rid != "" or kname != "":
        return False
    unit_tokens = {"%", "ms", "us", "ns", "s", "byte", "kbyte", "mbyte", "gbyte", "cycle", "warp", "block", "thread", "ghz", "mhz", "inst/cycle", "byte/s", "gbyte/s"}
    vals = [str(v or "").strip().lower() for v in row.values() if str(v or "").strip()]
    return bool(vals) and any(v in unit_tokens for v in vals)


def _is_stall_metric(name: str, unit: str) -> bool:
    low = name.lower()
    if "stall" not in low:
        return False
    # Exclude non-reason aggregate/meta counters
    if any(skip in low for skip in ("max", "min", "total", "not_issued", "warps_eligible")):
        return False
    if low.startswith(("smsp__warp_issue_stalled_", "smsp__average_warps_issue_stalled_", "smsp__pcsamp_warps_issue_stalled_", "stall_", "stall ")):
        return True
    return "issue_stalled_" in low


def _unit_to_sectors(val: float | None, unit: str | None) -> tuple[float | None, str | None]:
    """Convert an NCU sector/byte metric value to base 32-byte sectors.

    Handles ``sector``/``Ksector``/``Msector``/``Gsector`` and ``byte``/``Kbyte``/``Mbyte``/``Gbyte``.
    Rejects unknown units explicitly instead of silently assuming base sectors.
    """
    if val is None:
        return None, None
    u = str(unit or "").strip().lower()
    if u in ("", "sector", "sectors", "inst", "count", "1"):
        return float(val), None
    if u in ("ksector", "ksectors"):
        return float(val) * 1e3, None
    if u in ("msector", "msectors"):
        return float(val) * 1e6, None
    if u in ("gsector", "gsectors"):
        return float(val) * 1e9, None
    if u in ("byte", "bytes", "b"):
        return float(val) / float(_SECTOR_BYTES), None
    if u in ("kbyte", "kbytes", "kb"):
        return (float(val) * 1e3) / float(_SECTOR_BYTES), None
    if u in ("mbyte", "mbytes", "mb"):
        return (float(val) * 1e6) / float(_SECTOR_BYTES), None
    if u in ("gbyte", "gbytes", "gb"):
        return (float(val) * 1e9) / float(_SECTOR_BYTES), None
    if u in ("kibyte", "kib", "kibytes"):
        return (float(val) * 1024.0) / float(_SECTOR_BYTES), None
    if u in ("mibyte", "mib", "mibytes"):
        return (float(val) * 1024.0 * 1024.0) / float(_SECTOR_BYTES), None
    if u in ("gibyte", "gib", "gibytes"):
        return (float(val) * 1024.0 * 1024.0 * 1024.0) / float(_SECTOR_BYTES), None
    return None, f"Unsupported NCU sector/byte unit {unit!r}"


def parse_ncu_csv(
    text: str,
    *,
    kernel_filter: str | None = None,
    peak_bw_gbs: float | None = None,
    ideal_bytes: float | None = None,
    is_wsl2: bool | None = None,
    chip: str | None = None,
    arch: str | None = None,
    unified_memory: bool | None = None,
) -> dict[str, Any]:
    """Parse Nsight Compute CSV (default label, metric-name long, or raw-page wide format)."""
    eff_wsl2 = detect_wsl2()["is_wsl2"] if is_wsl2 is None else bool(is_wsl2)
    req_unified = (
        bool(unified_memory)
        if unified_memory is not None
        else is_unified_memory_target(chip=chip, arch=arch)
    )
    default_counter_source = "lts_sysmem" if req_unified else "dram"
    warnings: list[str] = []
    permission_error: str | None = None
    for line in (text or "").splitlines():
        if "ERR_NVGPUCTRPERM" in line:
            permission_error = "ERR_NVGPUCTRPERM"
            warnings.append(format_ncu_permission_warning(is_wsl2=eff_wsl2))
        elif line.startswith("==ERROR=="):
            warnings.append(line.strip())
    remediation = ncu_permission_remediation(is_wsl2=eff_wsl2) if permission_error == "ERR_NVGPUCTRPERM" else None

    # Extract CSV table lines starting from header `"ID"` or `ID,`
    all_lines = (text or "").splitlines()
    header_idx: int | None = None
    for idx, ln in enumerate(all_lines):
        if ln.startswith('"ID"') or ln.startswith("ID,"):
            header_idx = idx
            break

    if header_idx is None:
        out_empty: dict[str, Any] = {
            "ok": False,
            "permission_error": permission_error,
            "memory_counter_source": default_counter_source,
            "kernels": [],
            "sol_bw_pct": None,
            "sol_memory_pct": None,
            "sol_compute_pct": None,
            "achieved_occupancy_pct": None,
            "l1_hit_pct": None,
            "l2_hit_pct": None,
            "dram_bytes": None,
            "hbm_or_dram_bytes_read": None,
            "duration_us": None,
            "top_stalls": [],
            "roofline": compute_roofline_floor(
                dram_bytes=None, ideal_bytes=ideal_bytes, duration_us=None, peak_bw_gbs=peak_bw_gbs
            ),
            "missing_metrics": list(EXPECTED_NCU_METRICS),
            "warnings": warnings,
        }
        if remediation is not None:
            out_empty["remediation"] = remediation
        return out_empty

    csv_block = "\n".join(ln for ln in all_lines[header_idx:] if ln.strip() and not ln.startswith("=="))
    reader = csv.DictReader(io.StringIO(csv_block))
    fieldnames = set(reader.fieldnames or [])
    is_long = "Metric Name" in fieldnames and "Metric Value" in fieldnames
    # Store list of (value, unit) per metric name so distinct-unit labels (e.g. "Memory Throughput" in "%" vs "Gbyte/s") never collide!
    # Group by (ID, Device, Process ID, CC, Kernel Name) so colliding ID=0 rows across devices/PIDs/CCs NEVER merge!
    by_inv: dict[tuple[str, str, str, str, str], dict[str, list[tuple[float, str]]]] = {}
    raw_units: dict[str, str] = {}

    meta_cols = {
        "ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Kernel",
        "Context", "Stream", "Block Size", "Grid Size", "Device", "CC",
        "Section Name", "Rule Name", "Rule Type", "Rule Description",
        "Estimated Speedup Type", "Estimated Speedup",
    }

    for idx, row in enumerate(reader):
        if not is_long and not raw_units and _is_raw_units_row(row):
            raw_units = {str(k).strip(): str(v or "").strip() for k, v in row.items() if k}
            continue
        kname = (row.get("Kernel Name") or row.get("Kernel") or "").strip()
        rid = str(row.get("ID") or "").strip()
        dev = str(row.get("Device") or "").strip()
        pid = str(row.get("Process ID") or "").strip()
        cc = str(row.get("CC") or "").strip()
        if not kname:
            continue
        bucket = by_inv.setdefault((rid or str(idx), dev, pid, cc, kname), {})
        if is_long:
            mname = (row.get("Metric Name") or "").strip()
            munit = (row.get("Metric Unit") or "").strip()
            mval = _to_float(row.get("Metric Value"))
            if mname and mval is not None:
                bucket.setdefault(mname, []).append((mval, munit))
        else:
            for col, raw_val in row.items():
                if not col or col.strip() in meta_cols:
                    continue
                v = _to_float(raw_val)
                if v is not None:
                    cname = col.strip()
                    bucket.setdefault(cname, []).append((v, raw_units.get(cname, "")))

    rx = re.compile(kernel_filter, re.IGNORECASE) if kernel_filter else None
    parsed_kernels: list[dict[str, Any]] = []
    for (rid, dev, pid, cc, kname), metrics in by_inv.items():
        short = demangle_short_name(kname)
        if rx and not (rx.search(kname) or rx.search(short)):
            continue

        low_lookup = {k.lower(): vals for k, vals in metrics.items()}

        def _pick_exact(keys: Sequence[str], *, unit_filter: Callable[[str], bool] | None = None) -> tuple[float | None, str]:
            for cand in keys:
                entries = metrics.get(cand) or low_lookup.get(cand.lower()) or []
                for val, u in entries:
                    if unit_filter is None or unit_filter(u.strip().lower()):
                        return (val, u)
            return (None, "")

        _is_pct = lambda u: u in ("%", "")  # noqa: E731
        _is_not_rate = lambda u: "/s" not in u and "per_second" not in u  # noqa: E731
        _is_rate = lambda u: "/s" in u or "per_second" in u  # noqa: E731

        sol_dram, _ = _pick_exact(_EXACT_SOL_DRAM, unit_filter=_is_pct)
        sol_mem, _ = _pick_exact(_EXACT_SOL_MEM, unit_filter=_is_pct)
        sol_sm, _ = _pick_exact(_EXACT_SOL_COMPUTE, unit_filter=_is_pct)
        occ, _ = _pick_exact(_EXACT_OCC, unit_filter=_is_pct)
        l1, _ = _pick_exact(_EXACT_L1_HIT, unit_filter=_is_pct)
        l2, _ = _pick_exact(_EXACT_L2_HIT, unit_filter=_is_pct)

        dur_v, dur_u = _pick_exact(_EXACT_DURATION)
        dur_us_raw = _unit_to_us(dur_v, dur_u) if dur_v is not None else None
        dur_us = round(dur_us_raw, 3) if (dur_us_raw is not None and dur_us_raw > 0) else None

        dram_bytes: float | None = None
        dram_read_bytes: float | None = None
        dram_write_bytes: float | None = None
        dt_v, dt_u = _pick_exact(_EXACT_DRAM_BYTES_TOTAL, unit_filter=_is_not_rate)
        dr_v, dr_u = _pick_exact(_EXACT_DRAM_BYTES_READ, unit_filter=_is_not_rate)
        dw_v, dw_u = _pick_exact(_EXACT_DRAM_BYTES_WRITE, unit_filter=_is_not_rate)
        if dr_v is not None:
            dram_read_bytes = _unit_to_bytes(dr_v, dr_u)
        if dw_v is not None:
            dram_write_bytes = _unit_to_bytes(dw_v, dw_u)
        if dt_v is not None:
            dram_bytes = _unit_to_bytes(dt_v, dt_u)
        elif dram_read_bytes is not None and dram_write_bytes is not None:
            # Only synthesize total dram_bytes when BOTH read and write counters are present!
            dram_bytes = dram_read_bytes + dram_write_bytes
        if dram_bytes is None and dur_us is not None:
            bps_v, bps_u = _pick_exact(_EXACT_DRAM_BW_BPS, unit_filter=_is_rate)
            if bps_v is not None:
                u_l = bps_u.lower()
                scale = 1.0
                if u_l.startswith("gbyte/s"):
                    scale = 1e9
                elif u_l.startswith("mbyte/s"):
                    scale = 1e6
                elif u_l.startswith("kbyte/s"):
                    scale = 1e3
                dram_bytes = bps_v * scale * (dur_us / 1e6)

        # Unified-memory LTS/sysmem counters with explicit NCU sector-unit scaling
        def _pick_sectors(exact_names: tuple[str, ...]) -> float | None:
            raw_v, raw_u = _pick_exact(exact_names, unit_filter=_is_not_rate)
            if raw_v is None:
                return None
            conv_v, unit_err = _unit_to_sectors(raw_v, raw_u)
            if unit_err is not None:
                warnings.append(f"Kernel {short}: {unit_err} for {exact_names[0]}; value discarded.")
                return None
            return conv_v

        sysmem_read_sectors = _pick_sectors(_EXACT_LTS_SYSMEM_READ_SECTORS)
        lts_write_sectors = _pick_sectors(_EXACT_LTS_WRITE_SECTORS)
        evict_first_sec = _pick_sectors(_EXACT_LTS_EVICT_FIRST)
        evict_last_sec = _pick_sectors(_EXACT_LTS_EVICT_LAST)
        evict_normal_sec = _pick_sectors(_EXACT_LTS_EVICT_NORMAL)
        tma_read_sec = _pick_sectors(_EXACT_TMA_BULK_READ_SECTORS)

        l2_write_bytes: float | None = (
            (lts_write_sectors * _SECTOR_BYTES) if lts_write_sectors is not None else None
        )

        # Require affirmative unified-memory evidence before classifying as lts_sysmem:
        # An explicit unified_memory=False MUST NEVER be overridden by L2/sysmem fill counters!
        if unified_memory is False:
            row_is_unified = False
        elif unified_memory is True:
            row_is_unified = True
        else:
            row_is_unified = req_unified or is_unified_memory_target(
                chip=chip, arch=arch, device_name=dev, cc=cc
            )
        has_any_discrete_dram = any(v is not None for v in (dram_bytes, dram_read_bytes, dram_write_bytes))
        dram_missing_or_zero = (not has_any_discrete_dram) or (row_is_unified and (dram_bytes is None or dram_bytes == 0.0))
        has_coherent_sysmem_counter = sysmem_read_sectors is not None
        use_lts_sysmem = bool(
            (unified_memory is not False)
            and (
                (row_is_unified and (sysmem_read_sectors is not None or lts_write_sectors is not None) and dram_missing_or_zero)
                or (unified_memory is None and has_coherent_sysmem_counter and not has_any_discrete_dram)
            )
        )

        memory_counter_source = "lts_sysmem" if (use_lts_sysmem or (row_is_unified and dram_missing_or_zero)) else "dram"
        hbm_or_dram_bytes_read: float | None = dram_read_bytes
        l2_evict_sectors: dict[str, float | None] | None = None
        if any(v is not None for v in (evict_first_sec, evict_last_sec, evict_normal_sec)):
            l2_evict_sectors = {
                "evict_first": round(evict_first_sec, 1) if evict_first_sec is not None else None,
                "evict_last": round(evict_last_sec, 1) if evict_last_sec is not None else None,
                "evict_normal": round(evict_normal_sec, 1) if evict_normal_sec is not None else None,
            }

        if use_lts_sysmem:
            sysmem_read_b = (sysmem_read_sectors * _SECTOR_BYTES) if sysmem_read_sectors is not None else None
            lts_write_b = l2_write_bytes
            if sysmem_read_b is not None:
                hbm_or_dram_bytes_read = sysmem_read_b
                dram_read_bytes = sysmem_read_b
            if lts_write_b is not None:
                dram_write_bytes = lts_write_b
            if sysmem_read_b is not None and lts_write_b is not None:
                dram_bytes = sysmem_read_b + lts_write_b
            elif sysmem_read_b is not None:
                dram_bytes = sysmem_read_b
            elif lts_write_b is not None:
                dram_bytes = lts_write_b
            # Compute unified SOL BW% from sysmem traffic if NCU dram__* throughput was absent/0
            if (sol_dram is None or (row_is_unified and sol_dram == 0.0)) and peak_bw_gbs and peak_bw_gbs > 0 and dur_us is not None and dur_us > 0:
                if dram_bytes is not None:
                    est_bw_gbs = (dram_bytes / 1e9) / (dur_us / 1e6)
                    est_sol = 100.0 * est_bw_gbs / float(peak_bw_gbs)
                    if est_sol > 100.0 and sysmem_read_b is not None:
                        # lts__t_sectors_op_write includes L2-absorbed writes; fall back to off-L2 sysmem reads
                        read_bw_gbs = (sysmem_read_b / 1e9) / (dur_us / 1e6)
                        est_sol = 100.0 * read_bw_gbs / float(peak_bw_gbs)
                        warnings.append(
                            "Unified-memory L2 write sectors exceeded peak off-L2 bandwidth; "
                            "computed sol_bw_pct from off-L2 lts__d_sectors_fill_sysmem reads."
                        )
                    sol_dram = round(est_sol, 3)

        stalls: list[dict[str, Any]] = []
        seen_stalls: set[tuple[str, str]] = set()
        for mname, entries in metrics.items():
            for mval, munit in entries:
                if not _is_stall_metric(mname, munit):
                    continue
                unit_clean = munit.strip() or ("%" if mname.lower().endswith(".pct") else "sample")
                sname = _norm_stall_name(mname)
                if (sname, unit_clean) in seen_stalls:
                    continue
                seen_stalls.add((sname, unit_clean))
                stalls.append({
                    "stall": sname,
                    "metric": mname,
                    "value": round(mval, 3),
                    "unit": unit_clean,
                })
        # Prefer percentage/ratio stalls if both percent and raw sample counts exist in raw.csv
        pct_stalls = [s for s in stalls if s["unit"] in ("%", "warp", "cycle")]
        if pct_stalls and any(s["unit"] == "%" for s in pct_stalls):
            stalls = [s for s in stalls if s["unit"] == "%"]
        stalls.sort(key=lambda s: s["value"], reverse=True)

        # Keep DRAM BW SOL (`sol_bw_pct`) and Memory Subsystem SOL (`sol_memory_pct`) distinct and UNROUNDED!
        roof = compute_roofline_floor(
            dram_bytes=dram_bytes, ideal_bytes=ideal_bytes, duration_us=dur_us, peak_bw_gbs=peak_bw_gbs
        )
        rec = {
            "id": rid,
            "device": dev or None,
            "process_id": pid or None,
            "cc": cc or None,
            "kernel": kname,
            "short_name": short,
            "memory_counter_source": memory_counter_source,
            "sol_bw_pct": float(sol_dram) if sol_dram is not None else None,
            "sol_memory_pct": float(sol_mem) if sol_mem is not None else None,
            "sol_compute_pct": float(sol_sm) if sol_sm is not None else None,
            "achieved_occupancy_pct": float(occ) if occ is not None else None,
            "l1_hit_pct": float(l1) if l1 is not None else None,
            "l2_hit_pct": float(l2) if l2 is not None else None,
            "dram_bytes": round(dram_bytes, 1) if dram_bytes is not None else None,
            "hbm_or_dram_bytes_read": round(hbm_or_dram_bytes_read, 1) if hbm_or_dram_bytes_read is not None else None,
            "dram_read_bytes": round(dram_read_bytes, 1) if dram_read_bytes is not None else None,
            "dram_write_bytes": round(dram_write_bytes, 1) if dram_write_bytes is not None else None,
            "duration_us": dur_us,
            "top_stalls": stalls[:5],
            "roofline": roof,
        }
        if l2_write_bytes is not None:
            rec["l2_write_bytes"] = round(l2_write_bytes, 1)
        if l2_evict_sectors is not None:
            rec["l2_evict_sectors"] = l2_evict_sectors
        if tma_read_sec is not None:
            rec["tma_bulk_read_sectors"] = round(tma_read_sec, 1)
            rec["tma_bulk_read_bytes"] = round(tma_read_sec * _SECTOR_BYTES, 1)
        k_missing: list[str] = []
        for mk in EXPECTED_NCU_METRICS:
            mv = rec.get(mk)
            if mv is None or (mk == "top_stalls" and not mv):
                k_missing.append(mk)
        if dram_bytes is None and (dram_read_bytes is not None or dram_write_bytes is not None):
            if dram_write_bytes is None:
                k_missing.append("dram_bytes_write")
            if dram_read_bytes is None:
                k_missing.append("dram_bytes_read")
        rec["missing_metrics"] = k_missing
        parsed_kernels.append(rec)

    primary = parsed_kernels[0] if parsed_kernels else {}
    if parsed_kernels:
        union_missing: list[str] = []
        for rec in parsed_kernels:
            for mk in rec["missing_metrics"]:
                if mk not in union_missing:
                    union_missing.append(mk)
        missing = union_missing
    else:
        missing = list(EXPECTED_NCU_METRICS)

    has_any_core = any(
        any(r.get(k) is not None for k in ("sol_bw_pct", "sol_memory_pct", "sol_compute_pct", "achieved_occupancy_pct", "duration_us", "dram_bytes"))
        for r in parsed_kernels
    )

    out_parsed: dict[str, Any] = {
        "ok": bool(parsed_kernels) and has_any_core and permission_error is None,
        "permission_error": permission_error,
        "memory_counter_source": primary.get("memory_counter_source", default_counter_source),
        "kernels": parsed_kernels,
        "sol_bw_pct": primary.get("sol_bw_pct"),
        "sol_memory_pct": primary.get("sol_memory_pct"),
        "sol_compute_pct": primary.get("sol_compute_pct"),
        "achieved_occupancy_pct": primary.get("achieved_occupancy_pct"),
        "l1_hit_pct": primary.get("l1_hit_pct"),
        "l2_hit_pct": primary.get("l2_hit_pct"),
        "dram_bytes": primary.get("dram_bytes"),
        "hbm_or_dram_bytes_read": primary.get("hbm_or_dram_bytes_read"),
        "duration_us": primary.get("duration_us"),
        "top_stalls": primary.get("top_stalls", []),
        "roofline": primary.get("roofline") or compute_roofline_floor(
            dram_bytes=None, ideal_bytes=ideal_bytes, duration_us=None, peak_bw_gbs=peak_bw_gbs
        ),
        "missing_metrics": missing,
        "warnings": warnings,
    }
    if remediation is not None:
        out_parsed["remediation"] = remediation
    return out_parsed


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


def _sweep_exclusive_durations(events: Sequence[dict[str, Any]]) -> tuple[dict[str, float], float]:
    """Compute true exclusive GPU duration per kernel via interval sweep on a single device.

    An interval [t_i, t_{i+1}] credits kernel K's exclusive time ONLY when K is the sole
    active operation on the device during that interval (no concurrent overlap).
    """
    pts: list[tuple[float, int, str]] = []
    for ev in events:
        s = float(ev["start_us"])
        e = float(ev["end_us"])
        if e <= s:
            continue
        k = str(ev["name"])
        pts.append((s, 1, k))
        pts.append((e, -1, k))
    if not pts:
        return {}, 0.0
    pts.sort(key=lambda x: (x[0], x[1]))

    active_counts: dict[str, int] = {}
    active_total = 0
    exclusive_by_k: dict[str, float] = {}
    overlap_us = 0.0
    prev_t = pts[0][0]
    i = 0
    n = len(pts)
    while i < n:
        cur_t = pts[i][0]
        dt = cur_t - prev_t
        if dt > 0.0:
            if active_total == 1:
                sole_k = next(iter(active_counts))
                exclusive_by_k[sole_k] = exclusive_by_k.get(sole_k, 0.0) + dt
            elif active_total > 1:
                overlap_us += dt
        while i < n and pts[i][0] == cur_t:
            _, delta, k = pts[i]
            prev_c = active_counts.get(k, 0)
            nxt = prev_c + delta
            if nxt <= 0:
                if prev_c > 0:
                    active_total -= prev_c
                active_counts.pop(k, None)
            else:
                active_total += nxt - prev_c
                active_counts[k] = nxt
            i += 1
        prev_t = cur_t
    return exclusive_by_k, overlap_us


def _is_memory_op(name: str, src_mem: str = "", dst_mem: str = "") -> bool:
    if src_mem.strip() or dst_mem.strip():
        return True
    low = name.lower()
    return low.startswith(("[cuda memcpy", "[cuda memset", "cuda memcpy", "cuda memset"))


def _parse_nsys_fixed_width_text(text: str) -> list[dict[str, Any]]:
    """Parse `nsys stats --report cuda_gpu_trace` human-readable fixed-width table (`tr.txt`)."""
    lines = text.splitlines()
    hdr_idx: int | None = None
    for idx, ln in enumerate(lines):
        if "Start (ns)" in ln and "Duration (ns)" in ln and "Name" in ln:
            hdr_idx = idx
            break
    if hdr_idx is None or hdr_idx + 2 >= len(lines):
        return []
    dash_line = lines[hdr_idx + 1]
    if "---" not in dash_line:
        return []
    # Find column spans from dashed underline segments
    spans = [(m.start(), m.end()) for m in re.finditer(r"-+", dash_line)]
    hdr_line = lines[hdr_idx]
    headers = [hdr_line[a:b].strip().lower() for a, b in spans]
    events: list[dict[str, Any]] = []
    for ln in lines[hdr_idx + 2 :]:
        if not ln.strip():
            continue
        cells: dict[str, str] = {}
        for c_idx, (a, b) in enumerate(spans):
            # Last column ("Name") can extend past the dash underline width
            val = ln[a:].strip() if c_idx == len(spans) - 1 else ln[a:b].strip()
            cells[headers[c_idx]] = val
        s_ns = _to_float(cells.get("start (ns)"))
        d_ns = _to_float(cells.get("duration (ns)"))
        name = cells.get("name", "").strip()
        if s_ns is None or d_ns is None or not name:
            continue
        start_us = s_ns / 1000.0
        dur_us = max(0.0, d_ns / 1000.0)
        events.append({
            "name": name,
            "start_us": start_us,
            "end_us": start_us + dur_us,
            "duration_us": dur_us,
            "device": cells.get("device") or "0",
            "stream": cells.get("strm") or cells.get("stream") or "",
            "is_memory_op": _is_memory_op(name, cells.get("srcmemkd", ""), cells.get("dstmemkd", "")),
            "is_graph": None,
            "grid": [
                int(_to_float(cells.get("grdx")) or 1),
                int(_to_float(cells.get("grdy")) or 1),
                int(_to_float(cells.get("grdz")) or 1),
            ],
            "block": [
                int(_to_float(cells.get("blkx")) or 1),
                int(_to_float(cells.get("blky")) or 1),
                int(_to_float(cells.get("blkz")) or 1),
            ],
        })
    return events


_RE_NSYS_NO_DATA = re.compile(
    r"(?i)(?:does not contain cuda|no cuda.*data|skipped:.*cuda|report was successfully generated,?\s*but no data|no kernel|0 rows)"
)


def _make_no_kernel_timeline(
    *,
    mode: str,
    is_wsl2: bool,
    error: str,
    has_kernel_table: bool | None = None,
    runtime_api_row_count: int = 0,
    memcpy_row_count: int = 0,
    sqlite_path: str | None = None,
    external_wall_ms: float | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "mode": mode,
        "diagnostic_code": "nsys_no_kernel_activity",
        "kernel_row_count": 0,
        "runtime_api_row_count": int(runtime_api_row_count),
        "memcpy_row_count": int(memcpy_row_count),
        "has_kernel_table": has_kernel_table,
        "is_wsl2": bool(is_wsl2),
        "error": error,
        "remediation": nsys_no_kernel_remediation(is_wsl2=is_wsl2),
        "multi_device": False,
        "device_count": 0,
        "exclusive_available": False,
        "gpu_trace_span_established": False,
        "whole_application_e2e_established": False,
        "application_e2e_established": False,
        "trace_span_denominator": "none",
        "e2e_scope_note": error,
        "top_kernels": [],
        "memory_ops": [],
        "total_kernel_time_us": 0.0,
        "wall_span_us": 0.0,
        "gpu_busy_pct": None,
        "gpu_idle_pct": None,
        "host_gap_pct": None,
        "overlap_ratio": None,
        "gap_count": 0,
        "largest_gap_us": 0.0,
        "cuda_graphs": {
            "available": False,
            "uses_cuda_graphs": None,
            "graph_launches": None,
            "eager_launches": None,
            "graph_kernel_share_pct": None,
        },
    }
    if sqlite_path is not None:
        out["sqlite_path"] = sqlite_path
    if external_wall_ms is not None:
        out["external_wall_ms"] = external_wall_ms
    return out


def parse_nsys_timeline(
    text: str,
    *,
    top_n: int = 10,
    gap_threshold_us: float = 5.0,
    is_wsl2: bool | None = None,
) -> dict[str, Any]:
    """Parse Nsight Systems `cuda_gpu_trace` CSV/text, `cuda_gpu_kern_sum` CSV, or JSON timeline."""
    eff_wsl2 = detect_wsl2()["is_wsl2"] if is_wsl2 is None else bool(is_wsl2)
    raw = (text or "").strip()
    if not raw:
        return _make_no_kernel_timeline(
            mode="empty",
            is_wsl2=eff_wsl2,
            error=(
                "Nsight Systems produced empty trace output (0 CUDA kernel rows)."
                + (" Under WSL2, check Windows host driver R525+ (Win11)/R545+ (Win10), /usr/lib/wsl/lib shadowing, and CuptiUseRawGpuTimestamps=false." if eff_wsl2 else "")
            ),
        )

    if raw.startswith("{") or raw.startswith("["):
        try:
            payload = json.loads(raw)
            events = payload.get("events", []) if isinstance(payload, dict) else payload
            res_json = _analyze_launch_events(events, top_n=top_n, gap_threshold_us=gap_threshold_us)
            if not res_json.get("top_kernels"):
                res_json["diagnostic_code"] = "nsys_no_kernel_activity"
                res_json["kernel_row_count"] = 0
                res_json["is_wsl2"] = eff_wsl2
                res_json["remediation"] = nsys_no_kernel_remediation(is_wsl2=eff_wsl2)
            return res_json
        except ValueError:
            pass

    # Strip `Processing [...]` preamble lines emitted by `nsys stats` without `--quiet`
    raw_lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    # Check for fixed-width table (`** CUDA GPU Trace` or dashed underline)
    if any("Start (ns)" in ln and "," not in ln for ln in raw_lines[:10]):
        fw_events = _parse_nsys_fixed_width_text(raw)
        if fw_events:
            return _analyze_launch_events(fw_events, top_n=top_n, gap_threshold_us=gap_threshold_us)

    # Locate CSV header row (skips `Processing [...]` preamble cleanly)
    csv_start: int | None = None
    for idx, ln in enumerate(raw_lines):
        low = ln.lower()
        if "," in ln and any(tok in low for tok in ("start (ns)", "start_ns", "start_us", "start,", "total time (ns)", "total time (us)", "time (%)")):
            csv_start = idx
            break
    if csv_start is None:
        if _RE_NSYS_NO_DATA.search(raw):
            return _make_no_kernel_timeline(
                mode="nsys_csv",
                is_wsl2=eff_wsl2,
                error=(
                    "Nsight Systems stats reported no CUDA kernel trace data (0 kernel rows)."
                    + (" Under WSL2, verify Windows host driver R525+ (Win11)/R545+ (Win10), avoid native Linux nvidia-driver shadowing /usr/lib/wsl/lib, or use the unprivileged fallback." if eff_wsl2 else "")
                ),
            )
        return {
            "ok": False,
            "mode": "unrecognized",
            "top_kernels": [],
            "memory_ops": [],
            "total_kernel_time_us": 0.0,
            "wall_span_us": 0.0,
            "gpu_busy_pct": None,
            "gpu_idle_pct": None,
            "host_gap_pct": None,
            "overlap_ratio": None,
            "gap_count": 0,
            "largest_gap_us": 0.0,
            "cuda_graphs": {"available": False, "uses_cuda_graphs": None, "graph_launches": None, "eager_launches": None, "graph_kernel_share_pct": None},
        }

    reader = csv.DictReader(io.StringIO("\n".join(raw_lines[csv_start:])))
    fields = {f.strip(): f for f in (reader.fieldnames or []) if f}
    low_map = {k.lower(): v for k, v in fields.items()}

    # Case 1: Per-event trace CSV (`cuda_gpu_trace` or Start/End/Duration/Name)
    if any(k in low_map for k in ("start", "start (ns)", "start_ns", "start_us")) and any(
        k in low_map for k in ("name", "kernel", "kernel name")
    ):
        events: list[dict[str, Any]] = []
        name_col = low_map.get("name") or low_map.get("kernel name") or low_map.get("kernel")
        start_col = low_map.get("start (ns)") or low_map.get("start_ns") or low_map.get("start") or low_map.get("start_us")
        end_col = low_map.get("end (ns)") or low_map.get("end_ns") or low_map.get("end") or low_map.get("end_us")
        dur_col = low_map.get("duration (ns)") or low_map.get("duration_ns") or low_map.get("duration") or low_map.get("duration_us")
        graph_col = (
            low_map.get("graph")
            or low_map.get("cuda graph")
            or low_map.get("graph_id")
            or low_map.get("graph id")
            or low_map.get("cuda graph id")
            or low_map.get("launch_type")
        )
        dev_col = low_map.get("device") or low_map.get("gpu")
        strm_col = low_map.get("strm") or low_map.get("stream")
        src_mem_col = low_map.get("srcmemkd")
        dst_mem_col = low_map.get("dstmemkd")

        is_ns = "ns" in (start_col or "").lower() or "ns" in (dur_col or "").lower()
        scale = 1.0 / 1000.0 if is_ns else 1.0

        for row in reader:
            kname = (row.get(name_col) or "").strip() if name_col else ""
            if not kname:
                continue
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
            is_graph: bool | None = None
            if graph_col:
                g_raw = str(row.get(graph_col) or "").strip().lower()
                if g_raw != "":
                    is_graph = g_raw not in ("0", "false", "none", "eager", "no")
            events.append({
                "name": kname,
                "start_us": start_us,
                "end_us": end_us,
                "duration_us": dur_us,
                "device": (row.get(dev_col) or "0").strip() if dev_col else "0",
                "stream": (row.get(strm_col) or "").strip() if strm_col else "",
                "is_memory_op": _is_memory_op(
                    kname,
                    (row.get(src_mem_col) or "") if src_mem_col else "",
                    (row.get(dst_mem_col) or "") if dst_mem_col else "",
                ),
                "is_graph": is_graph,
            })
        res_ev = _analyze_launch_events(events, top_n=top_n, gap_threshold_us=gap_threshold_us)
        if not res_ev.get("top_kernels"):
            res_ev["diagnostic_code"] = "nsys_no_kernel_activity"
            res_ev["kernel_row_count"] = 0
            res_ev["is_wsl2"] = eff_wsl2
            res_ev["remediation"] = nsys_no_kernel_remediation(is_wsl2=eff_wsl2)
            if not res_ev.get("error"):
                res_ev["error"] = (
                    "Nsight Systems trace CSV contained 0 CUDA compute kernel rows."
                    + (" Under WSL2, check host driver R525+/R545+, /usr/lib/wsl/lib shadowing, CuptiUseRawGpuTimestamps=false, or use --fallback-cmd / cuda_xray_hook.h." if eff_wsl2 else "")
                )
        return res_ev

    # Case 2: Aggregated `nsys stats --report cuda_gpu_kern_sum` CSV
    per_kernel: list[dict[str, Any]] = []
    tot_us = 0.0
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
        if inst_col:
            raw_inst = _to_float(row.get(inst_col))
            calls = int(raw_inst) if raw_inst is not None else 0
        else:
            calls = 1
        pct_col = low_map.get("time (%)") or low_map.get("share_pct")
        pct = _to_float(row.get(pct_col)) if pct_col else None
        tot_us += k_us
        per_kernel.append({
            "kernel": kname,
            "short_name": demangle_short_name(kname),
            "total_us": round(k_us, 3),
            "calls": calls,
            "avg_us": round(k_us / max(1, calls), 3),
            "raw_share_pct": float(pct) if pct is not None else None,
            "exclusive_share_pct": None,  # Summary CSV cannot determine overlap/exclusivity!
        })

    for rec in per_kernel:
        if rec["raw_share_pct"] is None and tot_us > 0:
            rec["raw_share_pct"] = 100.0 * rec["total_us"] / tot_us
    per_kernel.sort(key=lambda r: r["total_us"], reverse=True)
    return {
        "ok": bool(per_kernel),
        "mode": "summary_csv",
        "multi_device": False,
        "device_count": None,
        "exclusive_available": False,
        "gpu_trace_span_established": False,
        "whole_application_e2e_established": False,
        "application_e2e_established": False,
        "trace_span_denominator": "summary_kernel_sum_unknown_exclusivity",
        "e2e_scope_note": (
            "Summary CSV lacks per-launch timestamps; neither GPU trace span nor whole-application E2E latency is established."
        ),
        "top_kernels": per_kernel[:top_n],
        "memory_ops": [],
        "total_kernel_time_us": round(tot_us, 3),
        "wall_span_us": None,
        "gpu_busy_pct": None,
        "gpu_idle_pct": None,
        "host_gap_pct": None,
        "overlap_ratio": None,
        "gap_count": 0,
        "largest_gap_us": 0.0,
        "cuda_graphs": {
            "available": False,
            "uses_cuda_graphs": None,
            "graph_launches": None,
            "eager_launches": None,
            "graph_kernel_share_pct": None,
        },
        "note": "Summary CSV lacks per-launch timestamps and graph IDs; exclusive share, gaps, and graph usage are unknown.",
    }


def _analyze_launch_events(
    events: Sequence[dict[str, Any]],
    *,
    top_n: int = 10,
    gap_threshold_us: float = 5.0,
    burst_intervals_us: Sequence[tuple[float, float]] | None = None,
    macro_gap_threshold_us: float = 100_000.0,
) -> dict[str, Any]:
    if not events:
        return {
            "ok": False,
            "mode": "timeline",
            "multi_device": False,
            "device_count": 0,
            "exclusive_available": False,
            "gpu_trace_span_established": False,
            "whole_application_e2e_established": False,
            "application_e2e_established": False,
            "trace_span_denominator": "none",
            "e2e_scope_note": "No GPU trace events found; neither GPU trace span nor whole-application E2E latency is established.",
            "top_kernels": [],
            "memory_ops": [],
            "total_kernel_time_us": 0.0,
            "wall_span_us": 0.0,
            "gpu_busy_pct": 0.0,
            "gpu_idle_pct": 100.0,
            "host_gap_pct": 100.0,
            "overlap_ratio": 1.0,
            "gap_count": 0,
            "largest_gap_us": 0.0,
            "cuda_graphs": {"available": False, "uses_cuda_graphs": None, "graph_launches": None, "eager_launches": None, "graph_kernel_share_pct": None},
        }

    # Group events by GPU device for accurate per-device interval sweep & multi-GPU accounting
    by_device: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        dev = str(ev.get("device") or "0")
        by_device.setdefault(dev, []).append(ev)

    multi_device = len(by_device) > 1
    per_device_summary: dict[str, dict[str, Any]] = {}
    excl_total_by_kernel: dict[str, float] = {}
    total_wall_us = 0.0
    total_busy_us = 0.0
    total_gap_count = 0
    max_gap_us = 0.0
    total_overlap_us = 0.0
    total_macro_gap_count = 0
    total_macro_gap_us = 0.0
    total_active_burst_span_us = 0.0
    active_burst_windows_ms: list[list[float]] = []

    norm_bursts: list[tuple[float, float]] = []
    if burst_intervals_us:
        raw_b = sorted((float(a), float(b)) for a, b in burst_intervals_us if float(b) > float(a))
        for a, b in raw_b:
            if not norm_bursts or a > norm_bursts[-1][1]:
                norm_bursts.append((a, b))
            else:
                norm_bursts[-1] = (norm_bursts[-1][0], max(norm_bursts[-1][1], b))

    for dev, dev_events in by_device.items():
        intervals = [(float(e["start_us"]), float(e["end_us"])) for e in dev_events if float(e["end_us"]) > float(e["start_us"])]
        if not intervals:
            continue
        merged = _merge_intervals(intervals)
        busy = sum(e - s for s, e in merged)

        if len(norm_bursts) >= 2:
            # Sum per-burst spans so gaps occupied by excluded prefill bursts or macro inter-request pauses
            # between kept decode bursts are NOT falsely counted as GPU idle time.
            burst_groups: dict[int, list[tuple[float, float]]] = {}
            b_idx = 0
            for s, e in merged:
                while b_idx + 1 < len(norm_bursts) and s > norm_bursts[b_idx][1]:
                    b_idx += 1
                burst_groups.setdefault(b_idx, []).append((s, e))
            span = 0.0
            gaps: list[float] = []
            for grp in burst_groups.values():
                span += max(0.0, grp[-1][1] - grp[0][0])
                for i in range(1, len(grp)):
                    g = grp[i][0] - grp[i - 1][1]
                    if g >= gap_threshold_us:
                        gaps.append(g)
            span = max(1e-9, span)
            macro_gaps = [g for g in gaps if g >= macro_gap_threshold_us]
            macro_gap_sum = sum(macro_gaps)
            active_span = max(1e-9, span - macro_gap_sum)
            for grp in burst_groups.values():
                if len(active_burst_windows_ms) < 16:
                    active_burst_windows_ms.append([round(grp[0][0] / 1000.0, 3), round(grp[-1][1] / 1000.0, 3)])
        else:
            span = max(1e-9, merged[-1][1] - merged[0][0])
            gaps = [merged[i][0] - merged[i - 1][1] for i in range(1, len(merged)) if (merged[i][0] - merged[i - 1][1]) >= gap_threshold_us]
            macro_gaps = [g for g in gaps if g >= macro_gap_threshold_us]
            macro_gap_sum = sum(macro_gaps)
            active_span = max(1e-9, span - macro_gap_sum)
            # Split merged intervals on macro idle gaps (>= 100 ms) to report active burst windows
            cur_bs = merged[0][0]
            cur_be = merged[0][1]
            for i in range(1, len(merged)):
                if merged[i][0] - merged[i - 1][1] >= macro_gap_threshold_us:
                    if len(active_burst_windows_ms) < 16:
                        active_burst_windows_ms.append([round(cur_bs / 1000.0, 3), round(cur_be / 1000.0, 3)])
                    cur_bs = merged[i][0]
                cur_be = merged[i][1]
            if len(active_burst_windows_ms) < 16:
                active_burst_windows_ms.append([round(cur_bs / 1000.0, 3), round(cur_be / 1000.0, 3)])

        idle = max(0.0, span - busy)
        dev_excl, dev_ov = _sweep_exclusive_durations(dev_events)
        for k, v in dev_excl.items():
            excl_total_by_kernel[k] = excl_total_by_kernel.get(k, 0.0) + v
        total_wall_us += span
        total_busy_us += busy
        total_gap_count += len(gaps)
        total_overlap_us += dev_ov
        total_macro_gap_count += len(macro_gaps)
        total_macro_gap_us += macro_gap_sum
        total_active_burst_span_us += active_span
        if gaps:
            max_gap_us = max(max_gap_us, max(gaps))
        per_device_summary[dev] = {
            "wall_span_us": round(span, 3),
            "gpu_busy_us": round(busy, 3),
            "gpu_idle_us": round(idle, 3),
            "gpu_busy_pct": 100.0 * busy / span,
            "gpu_idle_pct": 100.0 * idle / span,
            "active_burst_span_us": round(active_span, 3),
            "active_burst_busy_pct": round(100.0 * busy / active_span, 2),
            "active_burst_idle_pct": round(100.0 * max(0.0, active_span - busy) / active_span, 2),
            "macro_idle_gap_count": len(macro_gaps),
            "macro_idle_gap_us": round(macro_gap_sum, 3),
            "overlap_us": round(dev_ov, 3),
            "gap_count": len(gaps),
            "largest_gap_us": round(max(gaps, default=0.0), 3),
        }

    # Aggregate compute kernels separately from memory copies/memsets
    kern_agg: dict[str, dict[str, Any]] = {}
    mem_agg: dict[str, dict[str, Any]] = {}
    total_kernel_us = 0.0
    graph_known = False
    graph_time_us = 0.0
    graph_launches = 0
    eager_launches = 0

    for ev in events:
        kname = str(ev.get("name") or "<unknown>")
        dur_us = max(0.0, float(ev.get("duration_us", float(ev["end_us"]) - float(ev["start_us"]))))
        is_mem_flag = ev.get("is_memory_op")
        is_mem = bool(is_mem_flag) if is_mem_flag is not None else _is_memory_op(kname)
        is_g = ev.get("is_graph")
        if is_g is not None:
            graph_known = True
        if is_mem:
            mrec = mem_agg.setdefault(kname, {"name": kname, "total_us": 0.0, "calls": 0})
            mrec["total_us"] += dur_us
            mrec["calls"] += 1
            continue
        total_kernel_us += dur_us
        if is_g is True:
            graph_launches += 1
            graph_time_us += dur_us
        elif is_g is False:
            eager_launches += 1
        rec = kern_agg.setdefault(kname, {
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
        if is_g is True:
            rec["graph_calls"] += 1

    denom_us = max(total_wall_us, 1e-9)
    active_denom_us = max(total_active_burst_span_us, 1e-9)
    overlap_ratio = round(total_kernel_us / max(total_busy_us, 1e-9), 4) if total_busy_us > 0 else 1.0
    idle_us = max(0.0, total_wall_us - total_busy_us)
    idle_pct = round(100.0 * idle_us / denom_us, 2)
    active_idle_us = max(0.0, total_active_burst_span_us - total_busy_us)
    active_busy_pct = round(100.0 * total_busy_us / active_denom_us, 2)
    active_idle_pct = round(100.0 * active_idle_us / active_denom_us, 2)

    top_rows: list[dict[str, Any]] = []
    for rec in sorted(kern_agg.values(), key=lambda r: r["total_us"], reverse=True)[:top_n]:
        excl_us = excl_total_by_kernel.get(rec["kernel"], 0.0)
        raw_share = 100.0 * rec["total_us"] / denom_us
        excl_share = 100.0 * excl_us / denom_us
        top_rows.append({
            "kernel": rec["kernel"],
            "short_name": rec["short_name"],
            "total_us": round(rec["total_us"], 3),
            "exclusive_us": round(excl_us, 3),
            "calls": rec["calls"],
            "avg_us": round(rec["total_us"] / max(1, rec["calls"]), 3),
            "min_us": round(rec["min_us"], 3),
            "max_us": round(rec["max_us"], 3),
            "raw_share_pct": raw_share,
            # On multi-device traces, summed per-device spans do NOT establish application wall-clock E2E share!
            "exclusive_share_pct": None if multi_device else excl_share,
            "summed_device_exclusive_share_pct": excl_share if multi_device else None,
            "graph_calls": rec["graph_calls"] if graph_known else None,
        })

    mem_rows = [
        {"name": m["name"], "total_us": round(m["total_us"], 3), "calls": m["calls"], "share_pct": round(100.0 * m["total_us"] / denom_us, 2)}
        for m in sorted(mem_agg.values(), key=lambda r: r["total_us"], reverse=True)
    ]

    if graph_known:
        cuda_graphs = {
            "available": True,
            "uses_cuda_graphs": graph_launches > 0,
            "graph_launches": graph_launches,
            "eager_launches": eager_launches,
            "graph_kernel_share_pct": round(100.0 * graph_time_us / max(total_kernel_us, 1e-9), 2),
        }
    else:
        cuda_graphs = {
            "available": False,
            "uses_cuda_graphs": None,
            "graph_launches": None,
            "eager_launches": None,
            "graph_kernel_share_pct": None,
            "note": "Trace does not contain CUDA Graph launch IDs; graph usage is unknown.",
        }

    out_tl = {
        "ok": bool(top_rows or mem_rows),
        "mode": "timeline",
        "multi_device": multi_device,
        "device_count": len(by_device),
        "exclusive_available": not multi_device,
        "gpu_trace_span_established": bool(top_rows or mem_rows) and (not multi_device),
        "whole_application_e2e_established": False,
        "application_e2e_established": False,
        "trace_span_denominator": "sum_of_per_device_wall_spans_us" if multi_device else "single_device_gpu_trace_span_us",
        "e2e_scope_note": (
            "Single-device GPU trace span measures GPU-only timeline span; whole-application wall-clock E2E "
            "latency is NOT established without host/application end-to-end timing correlation."
            if not multi_device
            else f"Multi-device trace ({len(by_device)} devices): summed per-device spans establish neither single-device GPU span nor application E2E latency."
        ),
        "devices": per_device_summary,
        "top_kernels": top_rows,
        "memory_ops": mem_rows,
        "total_kernel_time_us": round(total_kernel_us, 3),
        "gpu_busy_us": round(total_busy_us, 3),
        "wall_span_us": round(total_wall_us, 3),
        "gpu_busy_pct": round(100.0 * total_busy_us / denom_us, 2),
        "gpu_idle_pct": idle_pct,
        "host_gap_pct": idle_pct,
        "gpu_idle_us": round(idle_us, 3),
        "active_burst_span_us": round(total_active_burst_span_us, 3),
        "active_burst_busy_pct": active_busy_pct,
        "active_burst_idle_pct": active_idle_pct,
        "active_burst_count": len(active_burst_windows_ms),
        "active_burst_windows_ms": active_burst_windows_ms,
        "macro_idle_gap_count": total_macro_gap_count,
        "macro_idle_gap_us": round(total_macro_gap_us, 3),
        "overlap_us": round(total_overlap_us, 3),
        "overlap_ratio": overlap_ratio,
        "gap_count": total_gap_count,
        "largest_gap_us": round(max_gap_us, 3),
        "cuda_graphs": cuda_graphs,
        "gap_attribution_note": "GPU idle gaps reflect inter-op intervals; proving host-launch causation requires CUDA API / NVTX trace correlation.",
    }
    if multi_device:
        out_tl["note"] = (
            f"Multi-device trace ({len(by_device)} devices): wall_span_us sums per-device spans and does not "
            "establish application wall-clock E2E share for dossier pre-gating."
        )
    return out_tl


_RE_DECODE_NVTX_HINT = re.compile(
    r"\b(?:decode|decode_step|decode_round|token_gen|gen_step)\b",
    re.IGNORECASE,
)
_RE_PREFILL_KERNEL_HINT = re.compile(
    r"(?:prefill|prompt|\bKernel2\b|cutlass.*gemm.*(?:128x|256x)|ampere_.*gemm|sm80_xmma|sm90_xmma|sm120_.*gemm|nvjet.*tn|cublas.*gemm)",
    re.IGNORECASE,
)


def _fetch_nvtx_intervals(
    cur: sqlite3.Cursor,
    tables: set[str],
    pattern: re.Pattern[str],
) -> list[tuple[int, int]]:
    """Return sorted `(start_ns, end_ns)` intervals from `NVTX_EVENTS` matching `pattern`."""
    if "NVTX_EVENTS" not in tables:
        return []
    n_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(NVTX_EVENTS)").fetchall()}
    if not {"start", "end"}.issubset(n_cols):
        return []
    has_text = "text" in n_cols
    has_tid = "textId" in n_cols and "StringIds" in tables
    sel_nt = "n.text" if has_text else "NULL"
    sel_ns = "s_n.value" if has_tid else "NULL"
    join_n = "LEFT JOIN StringIds s_n ON n.textId = s_n.id" if has_tid else ""
    intervals: list[tuple[int, int]] = []
    for st_v, en_v, txt_v, sid_v in cur.execute(
        f'SELECT n.start, n."end", {sel_nt}, {sel_ns} FROM NVTX_EVENTS n {join_n} '
        'WHERE n.start IS NOT NULL AND n."end" IS NOT NULL ORDER BY n.start ASC'
    ).fetchall():
        st = int(st_v)
        en = int(en_v)
        if en <= st:
            continue
        label = str(txt_v or "").strip() or str(sid_v or "").strip()
        if label and pattern.search(label):
            intervals.append((st, en))
    return intervals


def _correlated_ids_for_intervals(
    cur: sqlite3.Cursor,
    tables: set[str],
    intervals: Sequence[tuple[int, int]],
) -> set[int]:
    """Return runtime API `correlationId`s overlapping any `[start, end]` NVTX interval."""
    if not intervals or "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        return set()
    rt_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)").fetchall()}
    if not {"start", "end", "correlationId"}.issubset(rt_cols):
        return set()
    matched: set[int] = set()
    for st_v, en_v, cid_v in cur.execute(
        'SELECT start, "end", correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId IS NOT NULL'
    ).fetchall():
        if st_v is None or en_v is None or cid_v is None:
            continue
        st, en = int(st_v), int(en_v)
        if any(st < n_en and en > n_st for n_st, n_en in intervals):
            matched.add(int(cid_v))
    return matched


def _apply_nsys_sqlite_window(
    cur: sqlite3.Cursor,
    tables: set[str],
    raw_rows: list[tuple[Any, ...]],
    *,
    has_graph: bool,
    has_gnode: bool,
    has_corr: bool,
    sqlite_name: str,
    nvtx_range: str | None = None,
    after_kernel: str | None = None,
    min_ts_ms: float | None = None,
    max_ts_ms: float | None = None,
    decode_only: bool = False,
    unfiltered_total_raw: int | None = None,
    unfiltered_min_ns: int | None = None,
    unfiltered_max_ns: int | None = None,
) -> tuple[list[tuple[Any, ...]], dict[str, Any]]:
    """Apply optional decode/NVTX/after-kernel/timestamp window scoping to raw SQLite kernel rows."""
    is_scoped = bool(
        nvtx_range is not None
        or after_kernel is not None
        or min_ts_ms is not None
        or max_ts_ms is not None
        or decode_only
    )
    if min_ts_ms is not None and max_ts_ms is not None and float(min_ts_ms) > float(max_ts_ms):
        raise ValueError(f"--min-ts-ms ({min_ts_ms}) cannot exceed --max-ts-ms ({max_ts_ms}).")

    nvtx_rx: re.Pattern[str] | None = None
    if nvtx_range is not None:
        try:
            nvtx_rx = re.compile(str(nvtx_range), re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"Invalid --nvtx-range regex {nvtx_range!r}: {exc}") from exc

    after_rx: re.Pattern[str] | None = None
    if after_kernel is not None:
        try:
            after_rx = re.compile(str(after_kernel), re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"Invalid --after-kernel regex {after_kernel!r}: {exc}") from exc

    valid_rows = [r for r in raw_rows if int(r[1]) > int(r[0])]
    total_raw = int(unfiltered_total_raw) if unfiltered_total_raw is not None else len(valid_rows)
    orig_min_ns = (
        int(unfiltered_min_ns)
        if unfiltered_min_ns is not None
        else min((int(r[0]) for r in valid_rows), default=None)
    )
    orig_max_ns = (
        int(unfiltered_max_ns)
        if unfiltered_max_ns is not None
        else max((int(r[1]) for r in valid_rows), default=None)
    )

    if not is_scoped:
        return valid_rows, {
            "scoped": False,
            "method": "none",
            "start_ms": round(orig_min_ns / 1e6, 3) if orig_min_ns is not None else None,
            "end_ms": round(orig_max_ns / 1e6, 3) if orig_max_ns is not None else None,
            "start_ns": orig_min_ns,
            "end_ns": orig_max_ns,
            "original_start_ms": round(orig_min_ns / 1e6, 3) if orig_min_ns is not None else None,
            "original_end_ms": round(orig_max_ns / 1e6, 3) if orig_max_ns is not None else None,
            "kept_kernels": total_raw,
            "dropped_kernels": 0,
            "trimmed": False,
            "reasons": [],
        }

    kept = list(valid_rows)
    methods: list[str] = []
    reasons: list[str] = []

    def _row_names(r: tuple[Any, ...]) -> tuple[str, str, str]:
        return (str(r[4] or "").strip(), str(r[5] or "").strip(), str(r[6] or "").strip())

    def _row_short(r: tuple[Any, ...]) -> str:
        m_n, d_n, s_n = _row_names(r)
        return s_n or demangle_short_name(d_n or m_n or "<unknown>")

    def _row_is_graph(r: tuple[Any, ...]) -> bool:
        if not (has_graph or has_gnode):
            return False
        gid, gnode = r[15], r[16]
        return bool((gid is not None and int(gid) > 0) or (gnode is not None and int(gnode) > 0))

    # 1. Explicit --nvtx-range scoping
    if nvtx_rx is not None:
        nvtx_intervals = _fetch_nvtx_intervals(cur, tables, nvtx_rx)
        if not nvtx_intervals:
            raise ValueError(f"No NVTX ranges matched --nvtx-range {nvtx_range!r} in {sqlite_name}.")
        corr_ids = _correlated_ids_for_intervals(cur, tables, nvtx_intervals) if has_corr else set()
        before_n = len(kept)
        next_kept: list[tuple[Any, ...]] = []
        for r in kept:
            st, en = int(r[0]), int(r[1])
            cid = int(r[19]) if (has_corr and len(r) > 19 and r[19] is not None) else None
            in_corr = cid is not None and cid in corr_ids
            in_span = any(st < n_en and en > n_st for n_st, n_en in nvtx_intervals)
            if in_corr or in_span:
                next_kept.append(r)
        kept = next_kept
        methods.append("nvtx_range")
        reasons.append(
            f"Scoped to {len(nvtx_intervals)} NVTX range(s) matching {nvtx_range!r} (kept {len(kept)}/{before_n} kernels)."
        )

    # 2. Explicit --after-kernel scoping (starts after the LAST occurrence of matching kernel)
    if after_rx is not None:
        matched_ends = [
            int(r[1])
            for r in kept
            if any(nm and after_rx.search(nm) for nm in _row_names(r))
        ]
        if not matched_ends:
            raise ValueError(f"No kernel matched --after-kernel {after_kernel!r} in {sqlite_name}.")
        cutoff_ns = max(matched_ends)
        before_n = len(kept)
        kept = [r for r in kept if int(r[0]) >= cutoff_ns]
        methods.append("after_kernel")
        reasons.append(
            f"Dropped kernels before last {after_kernel!r} end at {cutoff_ns / 1e6:.3f} ms (kept {len(kept)}/{before_n})."
        )

    # 3. Explicit --min-ts-ms / --max-ts-ms bounds
    req_min_ns: int | None = None
    req_max_ns: int | None = None
    if min_ts_ms is not None or max_ts_ms is not None:
        before_n = total_raw if (unfiltered_total_raw is not None and not methods) else len(kept)
        req_min_ns = int(round(float(min_ts_ms) * 1e6)) if min_ts_ms is not None else None
        req_max_ns = int(round(float(max_ts_ms) * 1e6)) if max_ts_ms is not None else None
        kept = [
            r
            for r in kept
            if (req_min_ns is None or int(r[0]) >= req_min_ns) and (req_max_ns is None or int(r[1]) <= req_max_ns)
        ]
        methods.append("ts_bounds")
        lo_s = f"{min_ts_ms:.3f}" if min_ts_ms is not None else "-inf"
        hi_s = f"{max_ts_ms:.3f}" if max_ts_ms is not None else "+inf"
        reasons.append(f"Bounded timestamps to [{lo_s}, {hi_s}] ms (kept {len(kept)}/{before_n}).")

    # 4. --decode-only automatic multi-phase prefill-burst trimmer
    excluded_prefill_bursts = 0
    kept_decode_bursts = 1 if kept else 0
    excluded_prefill_kernels = 0
    excluded_prefill_ns = 0
    dropped_warmup_bursts = 0
    kept_intervals: list[list[int]] = []

    def _split_rows_into_bursts(
        rows_in: Sequence[tuple[Any, ...]],
        gap_ns: int = 100_000_000,
    ) -> list[list[tuple[Any, ...]]]:
        """Split sorted kernel rows into contiguous active clusters whenever an idle gap >= `gap_ns` occurs."""
        if not rows_in:
            return []
        clusters: list[list[tuple[Any, ...]]] = [[rows_in[0]]]
        cur_end = int(rows_in[0][1])
        for row_item in rows_in[1:]:
            st_i = int(row_item[0])
            en_i = int(row_item[1])
            if st_i - cur_end >= gap_ns:
                clusters.append([row_item])
                cur_end = en_i
            else:
                clusters[-1].append(row_item)
                if en_i > cur_end:
                    cur_end = en_i
        return clusters

    def _drop_tiny_pre_gap_warmup_clusters(
        rows_in: list[tuple[Any, ...]],
        *,
        min_gap_ns: int = 1_000_000_000,
        size_ratio: int = 5,
    ) -> tuple[list[tuple[Any, ...]], list[list[int]], int]:
        """Drop isolated tiny warmup clusters separated by >= 1s from a much larger post-prefill steady-state cluster."""
        clusters = _split_rows_into_bursts(rows_in, gap_ns=100_000_000)
        if len(clusters) <= 1:
            ivs = [[int(clusters[0][0][0]), max(int(r[1]) for r in clusters[0])]] if clusters else []
            return rows_in, ivs, 0
        c_bounds = [(int(c[0][0]), max(int(r[1]) for r in c), len(c)) for c in clusters]
        drop_count = 0
        max_len_after = [0] * len(clusters)
        run_max = 0
        for idx_c in range(len(clusters) - 1, -1, -1):
            run_max = max(run_max, c_bounds[idx_c][2])
            max_len_after[idx_c] = run_max
        for idx_c in range(len(clusters) - 1):
            gap_to_next = c_bounds[idx_c + 1][0] - c_bounds[idx_c][1]
            if gap_to_next >= min_gap_ns and c_bounds[idx_c][2] * size_ratio <= max_len_after[idx_c + 1]:
                drop_count = idx_c + 1
            else:
                break
        kept_clusters = clusters[drop_count:]
        flat_rows = [r for cl in kept_clusters for r in cl]
        ivs = [[int(cl[0][0]), max(int(r[1]) for r in cl)] for cl in kept_clusters]
        return flat_rows, ivs, drop_count

    if decode_only and kept:
        before_n = len(kept)
        dec_applied = False
        # 4a. Prefer explicit decode NVTX ranges when present and no manual --nvtx-range was supplied
        if nvtx_rx is None:
            dec_nvtx = _fetch_nvtx_intervals(cur, tables, _RE_DECODE_NVTX_HINT)
            if dec_nvtx:
                dec_corr = _correlated_ids_for_intervals(cur, tables, dec_nvtx) if has_corr else set()
                nv_kept = [
                    r
                    for r in kept
                    if (
                        (has_corr and len(r) > 19 and r[19] is not None and int(r[19]) in dec_corr)
                        or any(int(r[0]) < n_en and int(r[1]) > n_st for n_st, n_en in dec_nvtx)
                    )
                ]
                if nv_kept:
                    kept = nv_kept
                    kept_decode_bursts = len(dec_nvtx)
                    kept_intervals = [[int(s), int(e)] for s, e in dec_nvtx]
                    methods.append("decode_only:nvtx_decode")
                    reasons.append(
                        f"Auto-scoped to {len(dec_nvtx)} decode NVTX range(s) (kept {len(kept)}/{before_n})."
                    )
                    dec_applied = True

        # 4b. Multi-phase CUDA Graph decode vs eager prefill burst segmentation
        # Segments the trace into contiguous `graph_decode` vs `eager_prefill_burst` runs so
        # interleaved timed prefill bursts AFTER warmup round 0 are excluded cleanly!
        if not dec_applied and (has_graph or has_gnode):
            graph_flags = [_row_is_graph(r) for r in kept]
            graph_count = sum(1 for g in graph_flags if g)
            if graph_count >= 4:
                # Build contiguous runs: (is_graph, start_idx, end_idx_excl, total_dur_ns)
                segments: list[tuple[bool, int, int, int]] = []
                seg_start = 0
                cur_flag = graph_flags[0]
                cur_dur = int(kept[0][1]) - int(kept[0][0])
                for idx_r in range(1, len(kept)):
                    fl = graph_flags[idx_r]
                    d_ns = int(kept[idx_r][1]) - int(kept[idx_r][0])
                    if fl == cur_flag:
                        cur_dur += d_ns
                    else:
                        segments.append((cur_flag, seg_start, idx_r, cur_dur))
                        seg_start = idx_r
                        cur_flag = fl
                        cur_dur = d_ns
                segments.append((cur_flag, seg_start, len(kept), cur_dur))

                graph_seg_durs = [sd for is_g, _, _, sd in segments if is_g and sd > 0]
                med_graph_seg_ns = float(statistics.median(graph_seg_durs)) if graph_seg_durs else 0.0
                # Sample up to 2000 graph kernels for fast median graph kernel duration
                graph_k_durs: list[int] = []
                step_g = max(1, graph_count // 2000)
                seen_g = 0
                for idx_r, fl in enumerate(graph_flags):
                    if fl:
                        if seen_g % step_g == 0:
                            graph_k_durs.append(int(kept[idx_r][1]) - int(kept[idx_r][0]))
                        seen_g += 1
                med_graph_k_ns = float(statistics.median(graph_k_durs)) if graph_k_durs else 0.0
                outlier_k_thresh = max(10.0 * med_graph_k_ns, 1_000_000.0)

                seg_keep: list[bool] = []
                for s_idx, (is_g, lo, hi, s_dur) in enumerate(segments):
                    if is_g:
                        seg_keep.append(True)
                        continue
                    seg_len = hi - lo
                    if s_idx == 0:
                        # Leading eager pre-graph burst (initial warmup/prefill)
                        seg_keep.append(False)
                        excluded_prefill_bursts += 1
                        excluded_prefill_kernels += seg_len
                        excluded_prefill_ns += s_dur
                        continue
                    # Interleaved/trailing eager segment after at least one graph replay:
                    # distinguish heavy eager prefill bursts from tiny inter-graph decode glue (e.g. argmax/sampling).
                    is_heavy_eager = (seg_len >= 20 and s_dur >= 10_000_000) or (
                        seg_len >= 64 and s_dur >= max(5_000_000.0, 2.0 * med_graph_seg_ns)
                    )
                    has_prefill_outlier = False
                    if not is_heavy_eager and (s_dur >= max(5_000_000.0, 1.5 * med_graph_seg_ns) or seg_len >= 10):
                        for r_i in range(lo, hi):
                            row_i = kept[r_i]
                            d_i = int(row_i[1]) - int(row_i[0])
                            if d_i >= outlier_k_thresh or any(
                                nm and _RE_PREFILL_KERNEL_HINT.search(nm) for nm in _row_names(row_i)
                            ):
                                has_prefill_outlier = True
                                break
                    if is_heavy_eager or has_prefill_outlier:
                        seg_keep.append(False)
                        excluded_prefill_bursts += 1
                        excluded_prefill_kernels += seg_len
                        excluded_prefill_ns += s_dur
                    else:
                        seg_keep.append(True)

                if excluded_prefill_bursts > 0:
                    new_kept: list[tuple[Any, ...]] = []
                    burst_intervals: list[list[int]] = []
                    cur_b_start: int | None = None
                    cur_b_end: int | None = None
                    for keep_flag, (_, lo, hi, _) in zip(seg_keep, segments):
                        if keep_flag:
                            chunk = kept[lo:hi]
                            new_kept.extend(chunk)
                            c_min = int(chunk[0][0])
                            c_max = max(int(r[1]) for r in chunk)
                            if cur_b_start is None:
                                cur_b_start, cur_b_end = c_min, c_max
                            else:
                                cur_b_end = max(int(cur_b_end or c_max), c_max)
                        else:
                            if cur_b_start is not None and cur_b_end is not None:
                                burst_intervals.append([cur_b_start, cur_b_end])
                                cur_b_start, cur_b_end = None, None
                    if cur_b_start is not None and cur_b_end is not None:
                        burst_intervals.append([cur_b_start, cur_b_end])

                    if new_kept:
                        new_kept, refined_ivs, n_warm_drop = _drop_tiny_pre_gap_warmup_clusters(new_kept)
                        dropped_warmup_bursts += n_warm_drop
                        kept = new_kept
                        kept_intervals = refined_ivs or burst_intervals
                        kept_decode_bursts = len(kept_intervals)
                        methods.append("decode_only:cuda_graph_steady_state")
                        warm_note = (
                            f"; dropped {n_warm_drop} tiny pre-gap warmup burst(s)"
                            if n_warm_drop > 0
                            else ""
                        )
                        reasons.append(
                            f"Excluded {excluded_prefill_bursts} eager prefill burst(s) "
                            f"({excluded_prefill_kernels:,} kernels, {excluded_prefill_ns / 1e6:.2f} ms) across "
                            f"{kept_decode_bursts} steady-state decode burst(s) (kept {len(kept):,}/{before_n:,} kernels{warm_note})."
                        )
                        dec_applied = True
                else:
                    # Pure graphed trace with no eager prefill segments: still split on >= 100 ms inter-request / model-load gaps
                    # and drop tiny pre-gap warmup clusters separated by >= 1s from steady-state decode.
                    cand_kept, cand_ivs, n_warm_drop = _drop_tiny_pre_gap_warmup_clusters(kept)
                    if n_warm_drop > 0 or len(cand_ivs) > 1:
                        dropped_warmup_bursts += n_warm_drop
                        kept = cand_kept
                        kept_intervals = cand_ivs
                        kept_decode_bursts = len(kept_intervals)
                        methods.append("decode_only:cuda_graph_steady_state")
                        reasons.append(
                            f"Isolated {kept_decode_bursts} contiguous graphed decode burst(s) across macro idle gaps "
                            f"(dropped {n_warm_drop} tiny warmup burst(s), kept {len(kept):,}/{before_n:,} kernels)."
                        )
                        dec_applied = True

        # 4c. Eager-only multi-phase prefill marker or large-M outlier burst exclusion
        if not dec_applied and len(kept) >= 6:
            n_k = len(kept)
            tail_start = max(1, int(n_k * 0.7))
            tail_rows = kept[tail_start:]
            tail_durs = [int(r[1]) - int(r[0]) for r in tail_rows]
            tail_med_ns = float(statistics.median(tail_durs)) if tail_durs else 0.0
            tail_names = {_row_short(r) for r in tail_rows}
            dur_thresh = max(5.0 * tail_med_ns, 500_000.0)

            is_marker: list[bool] = []
            for r in kept:
                sname = _row_short(r)
                if sname in tail_names:
                    is_marker.append(False)
                    continue
                dur_ns = int(r[1]) - int(r[0])
                is_named_prefill = any(nm and _RE_PREFILL_KERNEL_HINT.search(nm) for nm in _row_names(r))
                is_dur_outlier = dur_ns >= dur_thresh
                is_marker.append(bool(is_named_prefill or is_dur_outlier))

            # Group marker positions into contiguous prefill bursts (bridging tiny <=4-kernel gaps)
            prefill_spans: list[tuple[int, int]] = []
            idx_m = 0
            while idx_m < n_k:
                if not is_marker[idx_m]:
                    idx_m += 1
                    continue
                b_lo = idx_m
                b_hi = idx_m + 1
                gap = 0
                j = idx_m + 1
                while j < n_k:
                    if is_marker[j]:
                        b_hi = j + 1
                        gap = 0
                    else:
                        gap += 1
                        if gap > 4:
                            break
                    j += 1
                # If burst starts near beginning (prefix prefill), include leading kernels up to b_lo
                if not prefill_spans and b_lo <= max(4, int(n_k * 0.05)):
                    b_lo = 0
                prefill_spans.append((b_lo, b_hi))
                idx_m = b_hi

            if prefill_spans:
                # Keep everything outside prefill_spans (requires non-empty steady-state decode remainder)
                drop_mask = [False] * n_k
                for b_lo, b_hi in prefill_spans:
                    for k_i in range(b_lo, b_hi):
                        drop_mask[k_i] = True
                new_kept_c: list[tuple[Any, ...]] = []
                burst_intervals_c: list[list[int]] = []
                cur_s: int | None = None
                cur_e: int | None = None
                for k_i, r in enumerate(kept):
                    if not drop_mask[k_i]:
                        new_kept_c.append(r)
                        rs, re_ = int(r[0]), int(r[1])
                        if cur_s is None:
                            cur_s, cur_e = rs, re_
                        else:
                            cur_e = max(int(cur_e or re_), re_)
                    else:
                        if cur_s is not None and cur_e is not None:
                            burst_intervals_c.append([cur_s, cur_e])
                            cur_s, cur_e = None, None
                if cur_s is not None and cur_e is not None:
                    burst_intervals_c.append([cur_s, cur_e])

                if new_kept_c:
                    excluded_prefill_bursts = len(prefill_spans)
                    excluded_prefill_kernels = sum(b_hi - b_lo for b_lo, b_hi in prefill_spans)
                    excluded_prefill_ns = sum(
                        int(kept[k_i][1]) - int(kept[k_i][0])
                        for b_lo, b_hi in prefill_spans
                        for k_i in range(b_lo, b_hi)
                    )
                    last_marker = _row_short(kept[prefill_spans[-1][1] - 1])
                    kept = new_kept_c
                    kept_decode_bursts = len(burst_intervals_c)
                    kept_intervals = burst_intervals_c
                    methods.append("decode_only:after_prefill_burst")
                    reasons.append(
                        f"Excluded {excluded_prefill_bursts} prefill burst(s) ({excluded_prefill_kernels:,} kernels, "
                        f"ending at `{last_marker}`; decode window starts at {int(kept[0][0]) / 1e6:.3f} ms)."
                    )
                    dec_applied = True

        if not dec_applied:
            # Even without explicit prefill bursts, split on >= 100 ms model-load / inter-request gaps
            cand_kept, cand_ivs, n_warm_drop = _drop_tiny_pre_gap_warmup_clusters(kept)
            if n_warm_drop > 0 or len(cand_ivs) > 1:
                dropped_warmup_bursts += n_warm_drop
                kept = cand_kept
                kept_intervals = cand_ivs
                kept_decode_bursts = len(kept_intervals)
                methods.append("decode_only:active_burst_window")
                reasons.append(
                    f"Split trace across macro idle gaps into {kept_decode_bursts} active burst(s) "
                    f"(dropped {n_warm_drop} tiny warmup burst(s), kept {len(kept):,}/{before_n:,} kernels)."
                )
            else:
                methods.append("decode_only:no_prefill_detected")
                reasons.append("No initial prefill burst detected; kept full trace window.")

    win_start_ns = min((int(r[0]) for r in kept), default=None)
    win_end_ns = max((int(r[1]) for r in kept), default=None)
    only_ts_bounds = bool(methods == ["ts_bounds"])
    if only_ts_bounds:
        bound_start_ns = req_min_ns
        bound_end_ns = req_max_ns
    else:
        bound_start_ns = win_start_ns
        if req_min_ns is not None:
            bound_start_ns = max(req_min_ns, bound_start_ns) if bound_start_ns is not None else req_min_ns
        bound_end_ns = win_end_ns
        if req_max_ns is not None:
            bound_end_ns = min(req_max_ns, bound_end_ns) if bound_end_ns is not None else req_max_ns
    if not kept_intervals and not only_ts_bounds and win_start_ns is not None and win_end_ns is not None:
        kept_intervals = [[win_start_ns, win_end_ns]]
    elif not kept_intervals and only_ts_bounds and bound_start_ns is not None and bound_end_ns is not None:
        kept_intervals = [[bound_start_ns, bound_end_ns]]
    dropped_kernels = max(0, total_raw - len(kept))
    trimmed_flag = bool(dropped_kernels > 0 or req_min_ns is not None or req_max_ns is not None)
    window_meta = {
        "scoped": True,
        "method": "+".join(methods) if methods else "none",
        "start_ms": round(win_start_ns / 1e6, 3) if win_start_ns is not None else None,
        "end_ms": round(win_end_ns / 1e6, 3) if win_end_ns is not None else None,
        "start_ns": win_start_ns,
        "end_ns": win_end_ns,
        "bound_start_ns": bound_start_ns,
        "bound_end_ns": bound_end_ns,
        "original_start_ms": round(orig_min_ns / 1e6, 3) if orig_min_ns is not None else None,
        "original_end_ms": round(orig_max_ns / 1e6, 3) if orig_max_ns is not None else None,
        "kept_kernels": len(kept),
        "dropped_kernels": dropped_kernels,
        "trimmed": trimmed_flag,
        "excluded_prefill_bursts": excluded_prefill_bursts,
        "dropped_warmup_bursts": dropped_warmup_bursts,
        "kept_decode_bursts": kept_decode_bursts,
        "excluded_prefill_kernels": excluded_prefill_kernels,
        "excluded_prefill_ms": round(excluded_prefill_ns / 1e6, 3),
        "kept_intervals": kept_intervals,
        "kept_intervals_ms": [[round(a / 1e6, 3), round(b / 1e6, 3)] for a, b in kept_intervals],
        "reasons": reasons,
    }
    return kept, window_meta


def parse_nsys_sqlite(
    sqlite_path: Path | str,
    *,
    top_n: int = 10,
    gap_threshold_us: float = 5.0,
    app_wall_us: float | None = None,
    app_wall_receipt: dict[str, Any] | Path | str | None = None,
    is_wsl2: bool | None = None,
    nvtx_range: str | None = None,
    after_kernel: str | None = None,
    min_ts_ms: float | None = None,
    max_ts_ms: float | None = None,
    decode_only: bool = False,
) -> dict[str, Any]:
    """Read-only Nsight Systems SQLite parser joining CUPTI_ACTIVITY_KIND_KERNEL with StringIds.

    Extracts lossless `mangledName` (matching offline cubin/ELF symbols including NVCC anonymous-namespace
    TU tags), Nsight `demangledName`, device/context metadata, per-geometry launch breakdown, CUDA Graph IDs,
    diagnostic `runtime_api_span_us`, and (ONLY when same-run `app_wall_us` is explicitly verified)
    `whole_application_e2e_established=True` with `app_e2e_share_pct` distinct from diagnostic `gpu_span_share_pct`.
    Explicitly classifies 0-kernel traces as `diagnostic_code="nsys_no_kernel_activity"` with WSL2-aware remediation.
    """
    eff_wsl2 = detect_wsl2()["is_wsl2"] if is_wsl2 is None else bool(is_wsl2)
    p = Path(sqlite_path).resolve()
    if not p.is_file():
        return {
            "ok": False,
            "mode": "nsys_sqlite",
            "error": f"Nsight Systems SQLite file not found: {p}",
            "multi_device": False,
            "device_count": 0,
            "gpu_trace_span_established": False,
            "whole_application_e2e_established": False,
            "application_e2e_established": False,
            "top_kernels": [],
            "memory_ops": [],
        }

    uri = f"file:{p}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        def _table_count(tbl: str) -> int:
            if tbl not in tables:
                return 0
            row_c = cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
            return int(row_c[0]) if row_c and row_c[0] is not None else 0

        rt_row_count = _table_count("CUPTI_ACTIVITY_KIND_RUNTIME")
        memcpy_row_count = _table_count("CUPTI_ACTIVITY_KIND_MEMCPY") + _table_count("CUPTI_ACTIVITY_KIND_MEMSET")

        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
            missing_tbls = [t for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "StringIds") if t not in tables]
            rt_note = (
                f" (observed {rt_row_count} CUPTI_ACTIVITY_KIND_RUNTIME row(s) but 0 kernel rows)"
                if rt_row_count > 0
                else ""
            )
            wsl_note = (
                " Under WSL2, verify Windows host driver R525+ (Win11) / R545+ (Win10), no native Linux nvidia-driver shadowing /usr/lib/wsl/lib, "
                "and NSYS_CONFIG_DIRECTIVES=CuptiUseRawGpuTimestamps=false, or use --fallback-cmd / cuda_xray_hook.h."
                if eff_wsl2
                else ""
            )
            return _make_no_kernel_timeline(
                mode="nsys_sqlite",
                is_wsl2=eff_wsl2,
                has_kernel_table="CUPTI_ACTIVITY_KIND_KERNEL" in tables,
                runtime_api_row_count=rt_row_count,
                memcpy_row_count=memcpy_row_count,
                sqlite_path=str(p),
                error=(
                    f"SQLite file {p} lacks {' and '.join(missing_tbls)} tables "
                    f"(0 CUDA kernels recorded in CUPTI_ACTIVITY_KIND_KERNEL){rt_note}.{wsl_note}"
                ),
            )

        def _decode_nsys_pid(val: Any) -> int | None:
            if val is None or isinstance(val, bool):
                return None
            iv = int(val)
            if iv <= 0:
                return None
            return iv if iv < (1 << 24) else ((iv >> 24) & 0xFFFFFF)

        # Read TARGET_INFO_GPU and TARGET_INFO_CUDA_DEVICE FIRST so every launch joins to exact (pid, cudaId) -> gpuId -> UUID!
        # Reject ANY contradictory id->uuid or (pid, cudaId)->gpuId mappings regardless of row insertion order!
        gpu_id_to_uuid: dict[int, str] = {}
        gpu_map_conflicts: list[str] = []
        if "TARGET_INFO_GPU" in tables:
            gpu_cols = {r[1] for r in cur.execute("PRAGMA table_info(TARGET_INFO_GPU)").fetchall()}
            if {"id", "uuid"}.issubset(gpu_cols):
                for gid_v, u_raw in cur.execute("SELECT id, uuid FROM TARGET_INFO_GPU").fetchall():
                    if gid_v is None:
                        continue
                    gid_i = int(gid_v)
                    nu = _norm_cuda_uuid_key(u_raw)
                    if nu is None:
                        continue
                    if gid_i in gpu_id_to_uuid and gpu_id_to_uuid[gid_i] != nu:
                        gpu_map_conflicts.append(
                            f"TARGET_INFO_GPU id={gid_i} maps to conflicting UUIDs {gpu_id_to_uuid[gid_i]!r} vs {nu!r}"
                        )
                    else:
                        gpu_id_to_uuid[gid_i] = nu

        pid_cuda_to_gpu_id: dict[tuple[int, int], int] = {}
        cuda_dev_conflicts: list[str] = []
        has_target_info_cuda_device = False
        observed_pids: set[int] = set()
        if "TARGET_INFO_CUDA_DEVICE" in tables:
            tcd_cols = {r[1] for r in cur.execute("PRAGMA table_info(TARGET_INFO_CUDA_DEVICE)").fetchall()}
            if {"gpuId", "cudaId", "pid"}.issubset(tcd_cols):
                tcd_rows = cur.execute("SELECT gpuId, cudaId, pid FROM TARGET_INFO_CUDA_DEVICE").fetchall()
                if tcd_rows:
                    has_target_info_cuda_device = True
                for g_v, c_v, p_v in tcd_rows:
                    if p_v is not None and int(p_v) > 0:
                        p_i = int(p_v)
                        observed_pids.add(p_i)
                        if g_v is not None and c_v is not None:
                            key_pc = (p_i, int(c_v))
                            g_i = int(g_v)
                            if key_pc in pid_cuda_to_gpu_id and pid_cuda_to_gpu_id[key_pc] != g_i:
                                cuda_dev_conflicts.append(
                                    f"TARGET_INFO_CUDA_DEVICE (pid={p_i}, cudaId={key_pc[1]}) maps to conflicting gpuIds "
                                    f"{pid_cuda_to_gpu_id[key_pc]} vs {g_i}"
                                )
                            else:
                                pid_cuda_to_gpu_id[key_pc] = g_i
                        elif c_v is not None and g_v is None:
                            cuda_dev_conflicts.append(
                                f"TARGET_INFO_CUDA_DEVICE (pid={p_i}, cudaId={int(c_v)}) has NULL gpuId"
                            )
            elif "pid" in tcd_cols:
                for (p_v,) in cur.execute("SELECT DISTINCT pid FROM TARGET_INFO_CUDA_DEVICE WHERE pid IS NOT NULL").fetchall():
                    if p_v is not None and int(p_v) > 0:
                        observed_pids.add(int(p_v))

        if gpu_map_conflicts or cuda_dev_conflicts:
            raise ValueError(
                "Conflicting SQLite device mappings detected (order-independent fail-closed): "
                + "; ".join(gpu_map_conflicts + cuda_dev_conflicts)
            )

        def _resolve_event_gpu_and_uuid(ev_pid: int | None, dev_id_str: str) -> tuple[str, str | None]:
            if not dev_id_str.isdigit():
                return dev_id_str, None
            c_idx = int(dev_id_str)
            if has_target_info_cuda_device:
                if ev_pid is not None and (ev_pid, c_idx) in pid_cuda_to_gpu_id:
                    phys_id = pid_cuda_to_gpu_id[(ev_pid, c_idx)]
                    return str(phys_id), gpu_id_to_uuid.get(phys_id)
                # Explicit unmapped (pid, deviceId): NEVER borrow another PID/device's mapping!
                return f"unmapped:{dev_id_str}", None
            if c_idx in gpu_id_to_uuid:
                return str(c_idx), gpu_id_to_uuid[c_idx]
            return dev_id_str, None

        k_cols = {r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()}
        has_mangled = "mangledName" in k_cols
        has_demangled = "demangledName" in k_cols
        has_short = "shortName" in k_cols
        has_ctx = "contextId" in k_cols
        has_graph = "graphId" in k_cols
        has_gnode = "graphNodeId" in k_cols
        has_regs = "registersPerThread" in k_cols
        has_k_gpid = "globalPid" in k_cols
        has_k_pid = "pid" in k_cols
        has_corr = "correlationId" in k_cols

        sel_m = "k.mangledName" if has_mangled else "NULL"
        sel_d = "k.demangledName" if has_demangled else "NULL"
        sel_s = "k.shortName" if has_short else "NULL"
        sel_ctx = "k.contextId" if has_ctx else "NULL"
        sel_gid = "k.graphId" if has_graph else "NULL"
        sel_gnode = "k.graphNodeId" if has_gnode else "NULL"
        sel_regs = "k.registersPerThread" if has_regs else "NULL"
        sel_kpid = "k.globalPid" if has_k_gpid else ("k.pid" if has_k_pid else "NULL")
        sel_corr = "k.correlationId" if has_corr else "NULL"

        str_map: dict[int, str] = {
            int(sid): str(val or "").strip()
            for sid, val in cur.execute("SELECT id, value FROM StringIds").fetchall()
            if sid is not None
        }

        # Single-pass SQL timestamp pushdown when only explicit ts bounds are active (or safe pre-filter)
        sql_where: list[str] = []
        sql_params: list[int] = []
        if nvtx_range is None and after_kernel is None and not decode_only:
            if min_ts_ms is not None and max_ts_ms is not None and float(min_ts_ms) > float(max_ts_ms):
                raise ValueError(f"--min-ts-ms ({min_ts_ms}) cannot exceed --max-ts-ms ({max_ts_ms}).")
            if min_ts_ms is not None:
                sql_where.append("k.start >= ?")
                sql_params.append(int(round(float(min_ts_ms) * 1e6)))
            if max_ts_ms is not None:
                sql_where.append('k."end" <= ?')
                sql_params.append(int(round(float(max_ts_ms) * 1e6)))
        where_clause = ("WHERE " + " AND ".join(sql_where)) if sql_where else ""
        unfiltered_total_raw: int | None = None
        unfiltered_min_ns: int | None = None
        unfiltered_max_ns: int | None = None
        if sql_where:
            agg_row = cur.execute(
                'SELECT COUNT(*), MIN(start), MAX("end") FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE "end" > start'
            ).fetchone()
            if agg_row is not None:
                unfiltered_total_raw = int(agg_row[0] or 0)
                unfiltered_min_ns = int(agg_row[1]) if agg_row[1] is not None else None
                unfiltered_max_ns = int(agg_row[2]) if agg_row[2] is not None else None

        raw_id_rows = cur.execute(
            f"""
            SELECT k.start, k."end", k.deviceId, {sel_ctx},
                   {sel_m}, {sel_d}, {sel_s},
                   k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                   k.staticSharedMemory, k.dynamicSharedMemory,
                   {sel_gid}, {sel_gnode}, {sel_regs}, {sel_kpid}, {sel_corr}
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            {where_clause}
            ORDER BY k.start ASC
            """,
            sql_params,
        ).fetchall()

        str_get = str_map.get
        rows = [
            (
                r[0], r[1], r[2], r[3],
                str_get(r[4], "") if r[4] is not None else "",
                str_get(r[5], "") if r[5] is not None else "",
                str_get(r[6], "") if r[6] is not None else "",
                r[7], r[8], r[9], r[10], r[11], r[12],
                r[13], r[14], r[15], r[16], r[17], r[18], r[19],
            )
            for r in raw_id_rows
        ]

        rows, window_meta = _apply_nsys_sqlite_window(
            cur,
            tables,
            rows,
            has_graph=has_graph,
            has_gnode=has_gnode,
            has_corr=has_corr,
            sqlite_name=p.name,
            nvtx_range=nvtx_range,
            after_kernel=after_kernel,
            min_ts_ms=min_ts_ms,
            max_ts_ms=max_ts_ms,
            decode_only=decode_only,
            unfiltered_total_raw=unfiltered_total_raw,
            unfiltered_min_ns=unfiltered_min_ns,
            unfiltered_max_ns=unfiltered_max_ns,
        )
        win_start_ns = window_meta.get("start_ns")
        win_end_ns = window_meta.get("end_ns")
        win_bound_start_ns = window_meta.get("bound_start_ns")
        win_bound_end_ns = window_meta.get("bound_end_ns")
        win_trimmed = bool(window_meta.get("trimmed"))
        kept_intervals = window_meta.get("kept_intervals") or []

        events: list[dict[str, Any]] = []
        meta_by_key: dict[str, dict[str, Any]] = {}
        geom_by_key: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
        has_kernel_pid_values = False
        gpu_res_cache: dict[tuple[int | None, str], tuple[str, str | None]] = {}

        for r in rows:
            st_ns, en_ns = int(r[0]), int(r[1])
            if en_ns <= st_ns:
                continue
            dev_id = str(r[2]) if r[2] is not None else "0"
            ctx_id = int(r[3]) if r[3] is not None else None
            mangled = r[4]
            demangled = r[5]
            short_n = r[6]
            grid = [int(r[7] or 1), int(r[8] or 1), int(r[9] or 1)]
            block = [int(r[10] or 1), int(r[11] or 1), int(r[12] or 1)]
            stat_smem = int(r[13] or 0)
            dyn_smem = int(r[14] or 0)
            gid = r[15]
            gnode = r[16]
            regs = int(r[17]) if r[17] is not None else None
            ev_pid = _decode_nsys_pid(r[18])
            if ev_pid is not None:
                has_kernel_pid_values = True
                observed_pids.add(ev_pid)
            rc_key = (ev_pid, dev_id)
            cached_gpu = gpu_res_cache.get(rc_key)
            if cached_gpu is None:
                cached_gpu = _resolve_event_gpu_and_uuid(ev_pid, dev_id)
                gpu_res_cache[rc_key] = cached_gpu
            phys_gpu_key, ev_uuid = cached_gpu
            is_graph = bool((gid is not None and int(gid) > 0) or (gnode is not None and int(gnode) > 0)) if (has_graph or has_gnode) else None

            key = mangled or demangled or short_n or "<unknown>"
            st_us = st_ns / 1000.0
            en_us = en_ns / 1000.0
            dur_us = (en_ns - st_ns) / 1000.0
            events.append({
                "name": key,
                "start_ns": st_ns,
                "end_ns": en_ns,
                "start_us": st_us,
                "end_us": en_us,
                "duration_us": dur_us,
                "device": dev_id,
                "phys_gpu_key": phys_gpu_key,
                "device_uuid": ev_uuid,
                "pid": ev_pid,
                "is_memory_op": False,
                "is_graph": is_graph,
            })

            mrec = meta_by_key.setdefault(key, {
                "mangled_name": mangled or None,
                "demangled_names": set(),
                "short_name": short_n or demangle_short_name(key),
                "device_ids": set(),
                "context_ids": set(),
                "registers_per_thread": regs,
            })
            if demangled:
                mrec["demangled_names"].add(demangled)
            mrec["device_ids"].add(dev_id)
            if ctx_id is not None:
                mrec["context_ids"].add(ctx_id)

            gkey = (tuple(grid), tuple(block), stat_smem, dyn_smem, dev_id, ev_pid, ev_uuid)
            events[-1]["geom_key"] = (key, gkey)
            grec = geom_by_key.setdefault(key, {}).setdefault(gkey, {
                "grid": grid,
                "block": block,
                "device_id": dev_id,
                "device_uuid": ev_uuid,
                "pid": ev_pid,
                "static_shared_mem_bytes": stat_smem,
                "dynamic_shared_mem_bytes": dyn_smem,
                "shared_mem_bytes": stat_smem + dyn_smem,
                "calls": 0,
                "total_us": 0.0,
                "exclusive_us": 0.0,
                "overlap_us": 0.0,
                "first_start_ns": st_ns,
                "last_end_ns": en_ns,
                "calls_in_window": None,
                "calls_outside_window": None,
                "calls_disjoint_window": None,
                "all_launches_in_child_window": None,
            })
            grec["calls"] += 1
            grec["total_us"] += dur_us
            if st_ns < int(grec["first_start_ns"]):
                grec["first_start_ns"] = st_ns
            if en_ns > int(grec["last_end_ns"]):
                grec["last_end_ns"] = en_ns

        # Include CUDA memcpy / memset activity tables so GPU span matches cuda_gpu_trace CSV!
        only_ts_bounds = str(window_meta.get("method") or "") == "ts_bounds"
        eff_mem_start_ns = win_bound_start_ns if (only_ts_bounds or win_bound_start_ns is not None) else win_start_ns
        eff_mem_end_ns = win_bound_end_ns if (only_ts_bounds or win_bound_end_ns is not None) else win_end_ns
        use_burst_intervals = bool(
            kept_intervals
            and not only_ts_bounds
            and (
                (window_meta.get("excluded_prefill_bursts") or 0) > 0
                or len(kept_intervals) > 1
                or (min_ts_ms is None and max_ts_ms is None)
            )
        )

        def _in_kept_intervals(st_v: int, en_v: int) -> bool:
            if not win_trimmed:
                return True
            if eff_mem_start_ns is not None and st_v < int(eff_mem_start_ns):
                return False
            if eff_mem_end_ns is not None and en_v > int(eff_mem_end_ns):
                return False
            if use_burst_intervals:
                return any(st_v >= iv0 and en_v <= iv1 for iv0, iv1 in kept_intervals)
            return True

        for mem_tbl, label in (("CUPTI_ACTIVITY_KIND_MEMCPY", "[CUDA memcpy]"), ("CUPTI_ACTIVITY_KIND_MEMSET", "[CUDA memset]")):
            if mem_tbl in tables:
                m_cols = {r[1] for r in cur.execute(f"PRAGMA table_info({mem_tbl})").fetchall()}
                if {"start", "end"}.issubset(m_cols):
                    sel_dev = "deviceId" if "deviceId" in m_cols else "'0'"
                    sel_mpid = "globalPid" if "globalPid" in m_cols else ("pid" if "pid" in m_cols else "NULL")
                    mem_clauses: list[str] = []
                    mem_params: list[int] = []
                    if win_trimmed:
                        if eff_mem_start_ns is not None:
                            mem_clauses.append("start >= ?")
                            mem_params.append(int(eff_mem_start_ns))
                        if eff_mem_end_ns is not None:
                            mem_clauses.append('"end" <= ?')
                            mem_params.append(int(eff_mem_end_ns))
                    mem_where = ("WHERE " + " AND ".join(mem_clauses)) if mem_clauses else ""
                    for st_ns, en_ns, d_id, m_gpid in cur.execute(
                        f'SELECT start, "end", {sel_dev}, {sel_mpid} FROM {mem_tbl} {mem_where}',
                        mem_params,
                    ).fetchall():
                        if en_ns > st_ns:
                            if not _in_kept_intervals(int(st_ns), int(en_ns)):
                                continue
                            mpid = _decode_nsys_pid(m_gpid)
                            if mpid is not None:
                                observed_pids.add(mpid)
                            dev_s = str(d_id) if d_id is not None else "0"
                            rc_key = (mpid, dev_s)
                            cached_gpu = gpu_res_cache.get(rc_key)
                            if cached_gpu is None:
                                cached_gpu = _resolve_event_gpu_and_uuid(mpid, dev_s)
                                gpu_res_cache[rc_key] = cached_gpu
                            pg_key, m_uuid = cached_gpu
                            events.append({
                                "name": label,
                                "start_ns": int(st_ns),
                                "end_ns": int(en_ns),
                                "start_us": int(st_ns) / 1000.0,
                                "end_us": int(en_ns) / 1000.0,
                                "duration_us": (int(en_ns) - int(st_ns)) / 1000.0,
                                "device": dev_s,
                                "phys_gpu_key": pg_key,
                                "device_uuid": m_uuid,
                                "pid": mpid,
                                "is_memory_op": True,
                                "is_graph": None,
                            })

        runtime_api_span_us: float | None = None
        rt_window_by_pid: dict[int, tuple[int, int]] = {}
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            rt_cols = {r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)").fetchall()}
            if {"start", "end"}.issubset(rt_cols):
                rt_row = cur.execute('SELECT MIN(start), MAX("end") FROM CUPTI_ACTIVITY_KIND_RUNTIME').fetchone()
                if rt_row and rt_row[0] is not None and rt_row[1] is not None and int(rt_row[1]) > int(rt_row[0]):
                    runtime_api_span_us = round((int(rt_row[1]) - int(rt_row[0])) / 1000.0, 3)
                if "globalTid" in rt_cols:
                    for s_ns, e_ns, gt in cur.execute(
                        'SELECT start, "end", globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid IS NOT NULL'
                    ).fetchall():
                        dp = _decode_nsys_pid(gt)
                        if dp:
                            observed_pids.add(dp)
                            if s_ns is not None and e_ns is not None and int(e_ns) > int(s_ns):
                                s0, e0 = int(s_ns), int(e_ns)
                                prev = rt_window_by_pid.get(dp)
                                rt_window_by_pid[dp] = (s0, e0) if prev is None else (min(prev[0], s0), max(prev[1], e0))

        # Global combined CUDA activity span across ALL observed CUPTI tables
        act_min_ns: int | None = None
        act_max_ns: int | None = None
        for act_tbl in (
            "CUPTI_ACTIVITY_KIND_KERNEL",
            "CUPTI_ACTIVITY_KIND_MEMCPY",
            "CUPTI_ACTIVITY_KIND_MEMSET",
            "CUPTI_ACTIVITY_KIND_RUNTIME",
            "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION",
        ):
            if act_tbl in tables:
                acols = {r[1] for r in cur.execute(f"PRAGMA table_info({act_tbl})").fetchall()}
                if {"start", "end"}.issubset(acols):
                    arow = cur.execute(f'SELECT MIN(start), MAX("end") FROM {act_tbl}').fetchone()
                    if arow and arow[0] is not None and arow[1] is not None and int(arow[1]) > int(arow[0]):
                        s0, e0 = int(arow[0]), int(arow[1])
                        act_min_ns = s0 if act_min_ns is None else min(act_min_ns, s0)
                        act_max_ns = e0 if act_max_ns is None else max(act_max_ns, e0)
        combined_activity_span_us: float | None = (
            round((act_max_ns - act_min_ns) / 1000.0, 3)
            if (act_min_ns is not None and act_max_ns is not None and act_max_ns > act_min_ns)
            else None
        )

        # Observed GPU UUIDs strictly from actually mapped traced events (or TARGET_INFO_CUDA_DEVICE join)
        observed_device_uuids = sorted({
            str(e["device_uuid"]) for e in events if e.get("device_uuid")
        })
        if not observed_device_uuids and gpu_id_to_uuid and pid_cuda_to_gpu_id:
            observed_device_uuids = sorted({
                gpu_id_to_uuid[g_id] for g_id in pid_cuda_to_gpu_id.values() if g_id in gpu_id_to_uuid
            })

        session_start_epoch_s: float | None = None
        if "TARGET_INFO_SESSION_START_TIME" in tables:
            st_cols = {r[1] for r in cur.execute("PRAGMA table_info(TARGET_INFO_SESSION_START_TIME)").fetchall()}
            if "utcEpochNs" in st_cols:
                srow = cur.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME LIMIT 1").fetchone()
                if srow and srow[0] is not None and int(srow[0]) > 0:
                    session_start_epoch_s = int(srow[0]) / 1e9

        analysis_duration_us: float | None = None
        if "ANALYSIS_DETAILS" in tables:
            ad_cols = {r[1] for r in cur.execute("PRAGMA table_info(ANALYSIS_DETAILS)").fetchall()}
            if "duration" in ad_cols:
                arow = cur.execute("SELECT duration FROM ANALYSIS_DETAILS LIMIT 1").fetchone()
                if arow and arow[0] is not None and int(arow[0]) > 0:
                    analysis_duration_us = round(int(arow[0]) / 1000.0, 3)
    finally:
        con.close()

    # Verify optional external workload wall receipt and strictly join per-launch PID, mapped UUID, and activity window!
    verified_receipt: dict[str, Any] | None = None
    rec_pid: int | None = None
    rec_uuid_norm: str | None = None
    if app_wall_receipt is not None:
        verified_receipt = verify_app_wall_receipt(app_wall_receipt)
        rec_wall_us = float(verified_receipt["external_wall_ms"]) * 1000.0
        if app_wall_us is not None:
            aw_check = float(app_wall_us)
            if not math.isfinite(aw_check) or abs(aw_check - rec_wall_us) > 10.0:
                raise ValueError(
                    f"Conflicting provenance: app_wall_us ({aw_check:.3f} us) disagrees with "
                    f"app_wall_receipt external_wall_ms ({rec_wall_us:.3f} us)"
                )
        else:
            app_wall_us = rec_wall_us

        # Fail closed when SQLite provenance tables/columns are stripped or missing!
        if not has_kernel_pid_values or not observed_pids:
            raise ValueError(
                "Missing SQLite provenance: kernel launches lack globalPid/pid evidence; "
                "refusing to attribute launches to app_wall_receipt."
            )
        if not gpu_id_to_uuid or not has_target_info_cuda_device:
            raise ValueError(
                "Missing SQLite provenance: TARGET_INFO_GPU and TARGET_INFO_CUDA_DEVICE are required "
                "to join per-launch (pid, deviceId) to the exact leased GPU UUID."
            )
        if session_start_epoch_s is None:
            raise ValueError(
                "Missing SQLite provenance: TARGET_INFO_SESSION_START_TIME.utcEpochNs is required "
                "to verify child activity lies within the app_wall_receipt window."
            )

        rec_pid = int(verified_receipt["child_pid"])
        rec_uuid_norm = _norm_cuda_uuid_key(verified_receipt.get("child_device_uuid"))
        if rec_uuid_norm is None:
            raise ValueError(f"Invalid app_wall_receipt child_device_uuid={verified_receipt.get('child_device_uuid')!r}")

        child_kernel_events = [
            e for e in events
            if not e.get("is_memory_op")
            and e.get("pid") == rec_pid
            and _norm_cuda_uuid_key(e.get("device_uuid")) == rec_uuid_norm
        ]
        if not child_kernel_events:
            raise ValueError(
                f"Conflicting provenance: zero SQLite kernel launches matched BOTH child_pid={rec_pid} "
                f"and mapped device_uuid={rec_uuid_norm} (observed_pids={sorted(observed_pids)}, "
                f"observed_device_uuids={observed_device_uuids})."
            )

        # Verify EVERY credited child kernel launch (per geometry!) AND all child CUDA activity
        # is genuinely contained within the child receipt window [rec_t0, rec_t1]:
        #   - ZERO tolerance for disjoint intervals or disjoint launches (an overlapping companion
        #     can NEVER rescue a disjoint or partially out-of-window target geometry!).
        #   - Every credited child kernel launch must lie within [rec_t0 - APP_WALL_LAUNCH_TOLERANCE_S,
        #     rec_t1 + APP_WALL_LAUNCH_TOLERANCE_S] (+/-0.1 ms local-host clock-serialization precision).
        #   - Combined child CUDA activity (runtime API / memcpy / memset / kernels) must lie within
        #     [rec_t0 - APP_WALL_ACTIVITY_WINDOW_TOLERANCE_S, rec_t1 + APP_WALL_ACTIVITY_WINDOW_TOLERANCE_S] (+/-1.0 ms).
        rec_t0 = float(verified_receipt["external_launch_epoch_s"])
        rec_t1 = float(verified_receipt["external_exit_epoch_s"])
        child_kern_min_ns = min(int(e["start_ns"]) for e in child_kernel_events)
        child_kern_max_ns = max(int(e["end_ns"]) for e in child_kernel_events)
        child_act_min_ns = child_kern_min_ns
        child_act_max_ns = child_kern_max_ns
        for e in events:
            if e.get("pid") == rec_pid:
                child_act_min_ns = min(child_act_min_ns, int(e["start_ns"]))
                child_act_max_ns = max(child_act_max_ns, int(e["end_ns"]))
        if rec_pid in rt_window_by_pid:
            rs0, re0 = rt_window_by_pid[rec_pid]
            child_act_min_ns = min(child_act_min_ns, rs0)
            child_act_max_ns = max(child_act_max_ns, re0)
        child_kern_start_s = session_start_epoch_s + (child_kern_min_ns / 1e9)
        child_kern_end_s = session_start_epoch_s + (child_kern_max_ns / 1e9)
        child_abs_start_s = session_start_epoch_s + (child_act_min_ns / 1e9)
        child_abs_end_s = session_start_epoch_s + (child_act_max_ns / 1e9)

        # 1. Unconditionally reject disjoint receipt vs child activity or kernel intervals!
        if (
            child_abs_end_s <= rec_t0
            or child_abs_start_s >= rec_t1
            or child_kern_end_s <= rec_t0
            or child_kern_start_s >= rec_t1
        ):
            raise ValueError(
                f"Conflicting provenance: disjoint intervals — observed child CUDA activity "
                f"[{child_abs_start_s:.6f}, {child_abs_end_s:.6f}] (kernels [{child_kern_start_s:.6f}, {child_kern_end_s:.6f}]) "
                f"does not overlap app_wall_receipt window [{rec_t0:.6f}, {rec_t1:.6f}]."
            )

        # 2. Validate EVERY individual credited child kernel launch per geometry against [rec_t0, rec_t1]!
        geom_window_violations: list[str] = []
        for gmap in geom_by_key.values():
            for grec in gmap.values():
                if grec.get("pid") == rec_pid and _norm_cuda_uuid_key(grec.get("device_uuid")) == rec_uuid_norm:
                    grec["calls_in_window"] = 0
                    grec["calls_outside_window"] = 0
                    grec["calls_disjoint_window"] = 0
                    grec["all_launches_in_child_window"] = False

        for ev in child_kernel_events:
            ev_s0 = session_start_epoch_s + (int(ev["start_ns"]) / 1e9)
            ev_s1 = session_start_epoch_s + (int(ev["end_ns"]) / 1e9)
            is_disjoint_ev = (ev_s1 <= rec_t0) or (ev_s0 >= rec_t1)
            is_outside_ev = (
                is_disjoint_ev
                or (ev_s0 < rec_t0 - APP_WALL_LAUNCH_TOLERANCE_S)
                or (ev_s1 > rec_t1 + APP_WALL_LAUNCH_TOLERANCE_S)
            )
            gk_pair = ev.get("geom_key")
            if gk_pair is not None:
                gk_k, gk_g = gk_pair
                grec = geom_by_key[gk_k][gk_g]
                if is_disjoint_ev:
                    grec["calls_disjoint_window"] = int(grec["calls_disjoint_window"] or 0) + 1
                if is_outside_ev:
                    grec["calls_outside_window"] = int(grec["calls_outside_window"] or 0) + 1
                else:
                    grec["calls_in_window"] = int(grec["calls_in_window"] or 0) + 1

        for kkey_chk, gmap in geom_by_key.items():
            for grec in gmap.values():
                if grec.get("pid") == rec_pid and _norm_cuda_uuid_key(grec.get("device_uuid")) == rec_uuid_norm:
                    g_s0 = session_start_epoch_s + (int(grec["first_start_ns"]) / 1e9)
                    g_s1 = session_start_epoch_s + (int(grec["last_end_ns"]) / 1e9)
                    c_in = int(grec["calls_in_window"] or 0)
                    c_out = int(grec["calls_outside_window"] or 0)
                    c_disj = int(grec["calls_disjoint_window"] or 0)
                    c_tot = int(grec["calls"])
                    grec["all_launches_in_child_window"] = (
                        c_out == 0 and c_disj == 0 and c_in == c_tot and c_tot > 0
                        and g_s1 > rec_t0 and g_s0 < rec_t1
                    )
                    if not grec["all_launches_in_child_window"]:
                        geom_window_violations.append(
                            f"{kkey_chk} grid={grec['grid']} block={grec['block']} "
                            f"calls={c_tot} (in_window={c_in}, outside={c_out}, disjoint={c_disj}) "
                            f"span=[{g_s0:.6f}, {g_s1:.6f}] vs receipt=[{rec_t0:.6f}, {rec_t1:.6f}]"
                        )
        if geom_window_violations:
            raise ValueError(
                "Conflicting provenance: credited child kernel launches fall outside or are disjoint from "
                f"app_wall_receipt window (+/- {APP_WALL_LAUNCH_TOLERANCE_S * 1000.0:.2f} ms launch tolerance): "
                + "; ".join(geom_window_violations[:4])
            )

        # 3. Enforce strict combined child activity containment within small documented clock tolerance (+/- 1.0 ms)!
        if (
            child_abs_start_s < rec_t0 - APP_WALL_ACTIVITY_WINDOW_TOLERANCE_S
            or child_abs_end_s > rec_t1 + APP_WALL_ACTIVITY_WINDOW_TOLERANCE_S
        ):
            raise ValueError(
                f"Conflicting provenance: observed child CUDA activity window "
                f"[{child_abs_start_s:.6f}, {child_abs_end_s:.6f}] is not contained within app_wall_receipt "
                f"window [{rec_t0:.6f}, {rec_t1:.6f}] (+/- {APP_WALL_ACTIVITY_WINDOW_TOLERANCE_S * 1000.0:.1f} ms tolerance)."
            )

        # Verify child-only spans also never exceed app_wall_us
        child_combined_span_us = (child_act_max_ns - child_act_min_ns) / 1000.0
        if rec_wall_us < child_combined_span_us:
            raise ValueError(
                f"app_wall_us ({rec_wall_us:.3f} us) cannot be shorter than child combined CUDA activity span ({child_combined_span_us:.3f} us)"
            )

    kernel_event_count = sum(1 for e in events if not e.get("is_memory_op"))
    if kernel_event_count == 0:
        rt_note = (
            f" (observed {rt_row_count} CUPTI_ACTIVITY_KIND_RUNTIME row(s) and {memcpy_row_count} memcpy/memset row(s), but 0 kernel rows)"
            if (rt_row_count > 0 or memcpy_row_count > 0)
            else ""
        )
        wsl_note = (
            " Under WSL2, verify Windows host driver R525+ (Win11) / R545+ (Win10), no native Linux nvidia-driver shadowing /usr/lib/wsl/lib, "
            "and NSYS_CONFIG_DIRECTIVES=CuptiUseRawGpuTimestamps=false, or use --fallback-cmd / cuda_xray_hook.h."
            if eff_wsl2
            else ""
        )
        tl_no_kern = _make_no_kernel_timeline(
            mode="nsys_sqlite",
            is_wsl2=eff_wsl2,
            has_kernel_table=True,
            runtime_api_row_count=rt_row_count,
            memcpy_row_count=memcpy_row_count,
            sqlite_path=str(p),
            error=(
                f"Nsight Systems SQLite {p} has an empty CUPTI_ACTIVITY_KIND_KERNEL table "
                f"(0 CUDA kernel rows recorded){rt_note}.{wsl_note}"
            ),
        )
        tl_no_kern["runtime_api_span_us"] = runtime_api_span_us
        tl_no_kern["combined_activity_span_us"] = combined_activity_span_us
        tl_no_kern["observed_pids"] = sorted(observed_pids)
        tl_no_kern["observed_device_uuids"] = observed_device_uuids
        tl_no_kern["session_start_epoch_s"] = session_start_epoch_s
        tl_no_kern["analysis_duration_us"] = analysis_duration_us
        tl_no_kern["app_wall_receipt_verified"] = False
        tl_no_kern["provenance_bound"] = False
        tl_no_kern["window"] = window_meta
        return tl_no_kern

    burst_ivs_us: list[tuple[float, float]] | None = None
    if app_wall_us is None and decode_only and len(kept_intervals) >= 2:
        burst_ivs_us = [(float(iv[0]) / 1000.0, float(iv[1]) / 1000.0) for iv in kept_intervals if len(iv) >= 2]
    tl = _analyze_launch_events(
        events,
        top_n=top_n,
        gap_threshold_us=gap_threshold_us,
        burst_intervals_us=burst_ivs_us,
    )
    tl["window"] = window_meta
    tl["mode"] = "nsys_sqlite"
    tl["sqlite_path"] = str(p)
    tl["kernel_row_count"] = kernel_event_count
    tl["runtime_api_row_count"] = rt_row_count
    tl["memcpy_row_count"] = memcpy_row_count
    tl["has_kernel_table"] = True
    tl["is_wsl2"] = eff_wsl2
    tl["runtime_api_span_us"] = runtime_api_span_us
    tl["combined_activity_span_us"] = combined_activity_span_us
    tl["observed_pids"] = sorted(observed_pids)
    tl["observed_device_uuids"] = observed_device_uuids
    tl["session_start_epoch_s"] = session_start_epoch_s
    tl["analysis_duration_us"] = analysis_duration_us
    tl["app_wall_receipt_verified"] = bool(verified_receipt is not None)
    tl["provenance_bound"] = bool(verified_receipt is not None)

    # Verify same-run whole-application E2E denominator against ALL observed GPU, runtime API, and combined spans!
    eff_app_wall_us: float | None = None
    if app_wall_us is not None:
        if isinstance(app_wall_us, bool):
            raise ValueError(f"app_wall_us must be finite and > 0, got {app_wall_us!r}")
        aw = float(app_wall_us)
        if not math.isfinite(aw) or aw <= 0.0:
            raise ValueError(f"app_wall_us must be finite and > 0, got {app_wall_us!r}")
        if tl.get("multi_device") and verified_receipt is None:
            raise ValueError("Cannot establish single-device whole-application E2E share on a multi-device SQLite trace")
        if tl.get("wall_span_us") is None:
            raise ValueError("Cannot establish whole-application E2E share: SQLite trace has no observed GPU kernel/memcpy span")
        if not tl.get("multi_device") and aw < float(tl["wall_span_us"]):
            raise ValueError(
                f"app_wall_us ({aw:.3f} us) cannot be shorter than observed GPU kernel/memcpy span ({tl['wall_span_us']:.3f} us)"
            )
        if runtime_api_span_us is not None and verified_receipt is None and aw < float(runtime_api_span_us):
            raise ValueError(
                f"app_wall_us ({aw:.3f} us) cannot be shorter than observed CUDA runtime API span ({runtime_api_span_us:.3f} us)"
            )
        if combined_activity_span_us is not None and verified_receipt is None and aw < float(combined_activity_span_us):
            raise ValueError(
                f"app_wall_us ({aw:.3f} us) cannot be shorter than observed combined CUDA activity span ({combined_activity_span_us:.3f} us)"
            )
        if verified_receipt is not None and rec_pid is not None:
            # Even with receipt, verify against child runtime span AND total GPU span on child's GPU
            if rec_pid in rt_window_by_pid:
                child_rt_us = (rt_window_by_pid[rec_pid][1] - rt_window_by_pid[rec_pid][0]) / 1000.0
                if aw < child_rt_us:
                    raise ValueError(
                        f"app_wall_us ({aw:.3f} us) cannot be shorter than child CUDA runtime API span ({child_rt_us:.3f} us)"
                    )
        eff_app_wall_us = aw
        tl["whole_application_e2e_established"] = True
        tl["application_e2e_established"] = True
        tl["app_wall_us"] = round(aw, 3)
        tl["app_e2e_denominator"] = (
            "verified_external_process_wall_receipt_us" if verified_receipt is not None else "same_run_process_wall_us"
        )
        if verified_receipt is not None:
            tl["app_wall_receipt_sha256"] = verified_receipt["receipt_sha256"]
            tl["app_wall_child_pid"] = int(verified_receipt["child_pid"])
            tl["app_wall_child_binary_sha256"] = verified_receipt["child_binary_sha256"]
            tl["attributed_child_pid"] = rec_pid
            tl["attributed_device_uuid"] = rec_uuid_norm
            tl["provenance_window_tolerance_s"] = APP_WALL_ACTIVITY_WINDOW_TOLERANCE_S
            tl["provenance_launch_tolerance_s"] = APP_WALL_LAUNCH_TOLERANCE_S
            tl["app_wall_receipt_summary"] = {
                "run_id": verified_receipt.get("run_id"),
                "child_workload": verified_receipt.get("child_workload"),
                "child_iters": verified_receipt.get("child_iters"),
                "child_argv": verified_receipt.get("child_argv"),
                "child_returncode": verified_receipt.get("child_returncode"),
                "child_binary_sha256": verified_receipt.get("child_binary_sha256"),
                "external_wall_ms": verified_receipt.get("external_wall_ms"),
                "external_launch_epoch_s": verified_receipt.get("external_launch_epoch_s"),
                "external_exit_epoch_s": verified_receipt.get("external_exit_epoch_s"),
            }
        tl["e2e_scope_note"] = (
            f"Verified same-run whole-application wall time ({aw / 1000.0:.3f} ms) validated against GPU span "
            f"({float(tl['wall_span_us']) / 1000.0:.3f} ms)"
            + (f" and CUDA runtime API span ({runtime_api_span_us / 1000.0:.3f} ms)" if runtime_api_span_us is not None else "")
            + "; app_e2e_share_pct uses whole-application wall denominator while gpu_span_share_pct remains diagnostic GPU-only span."
        )

    # Compute true per-physical-GPU interval-sweep exclusive time and overlap for every (kernel, geometry, pid, uuid) tuple!
    events_by_dev: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        events_by_dev.setdefault(str(ev.get("phys_gpu_key") or ev.get("device") or "0"), []).append(ev)
    for dev_evs in events_by_dev.values():
        pts: list[tuple[float, int, int]] = []
        for idx_e, ev in enumerate(dev_evs):
            s_u = float(ev["start_us"])
            e_u = float(ev["end_us"])
            if e_u > s_u:
                pts.append((s_u, 1, idx_e))
                pts.append((e_u, -1, idx_e))
        pts.sort(key=lambda x: (x[0], x[1]))
        active: set[int] = set()
        prev_t: float | None = None
        for t, kind, idx_e in pts:
            if prev_t is not None and t > prev_t and active:
                dt = t - prev_t
                active_geoms = [dev_evs[i].get("geom_key") for i in active if dev_evs[i].get("geom_key") is not None]
                if len(active) == 1 and len(active_geoms) == 1:
                    gk_k, gk_g = active_geoms[0]
                    geom_by_key[gk_k][gk_g]["exclusive_us"] += dt
                else:
                    for gk_pair in active_geoms:
                        gk_k, gk_g = gk_pair
                        geom_by_key[gk_k][gk_g]["overlap_us"] += dt
            if kind == 1:
                active.add(idx_e)
            else:
                active.discard(idx_e)
            prev_t = t

    # Enrich each top_kernel entry with lossless SQLite mangled/demangled verified bindings and per-geometry breakdown!
    # When provenance_bound=True (app_wall_receipt verified), attribute ONLY launches matching (child_pid, child_device_uuid)!
    wall_denom = max(float(tl.get("wall_span_us") or 0.0), 1e-9)
    for row in tl.get("top_kernels") or []:
        kkey = str(row.get("kernel") or "")
        meta = meta_by_key.get(kkey) or {}
        mangled = meta.get("mangled_name")
        demangled_list = sorted(meta.get("demangled_names") or ())
        row["mangled_name"] = mangled
        row["demangled_name"] = demangled_list[0] if len(demangled_list) == 1 else (demangled_list[0] if demangled_list else None)
        row["demangled_names"] = demangled_list
        row["device_ids"] = sorted(meta.get("device_ids") or ())
        row["context_ids"] = sorted(meta.get("context_ids") or ())
        row["registers_per_thread"] = meta.get("registers_per_thread")
        bindings: list[dict[str, Any]] = []
        if mangled:
            for dn in demangled_list:
                bindings.append({
                    "mangled_name": mangled,
                    "demangled_name": dn,
                    "source": "nsys_sqlite",
                    "device_ids": row["device_ids"],
                    "context_ids": row["context_ids"],
                })
        row["verified_symbol_bindings"] = bindings
        row["gpu_span_share_pct"] = row.get("exclusive_share_pct")

        all_g_recs = list((geom_by_key.get(kkey) or {}).values())
        if verified_receipt is not None and rec_pid is not None and rec_uuid_norm is not None:
            matched_g_recs = [
                g for g in all_g_recs
                if g.get("pid") == rec_pid and _norm_cuda_uuid_key(g.get("device_uuid")) == rec_uuid_norm
            ]
            # Strictly re-attribute symbol calls/total_us/exclusive_us to verified (child_pid, child_device_uuid)!
            child_excl_us = sum(float(g["exclusive_us"]) for g in matched_g_recs)
            child_tot_us = sum(float(g["total_us"]) for g in matched_g_recs)
            child_calls = sum(int(g["calls"]) for g in matched_g_recs)
            row["exclusive_us"] = round(child_excl_us, 3)
            row["total_us"] = round(child_tot_us, 3)
            row["calls"] = child_calls
            row["attributed_pid"] = rec_pid
            row["attributed_device_uuid"] = rec_uuid_norm
            use_g_recs = matched_g_recs
        else:
            use_g_recs = all_g_recs

        if eff_app_wall_us is not None:
            excl_us = float(row.get("exclusive_us") or 0.0)
            row["app_e2e_share_pct"] = 100.0 * excl_us / eff_app_wall_us
            row["raw_app_e2e_share_pct"] = 100.0 * float(row.get("total_us") or 0.0) / eff_app_wall_us
        else:
            row["app_e2e_share_pct"] = None
            row["raw_app_e2e_share_pct"] = None

        geoms: list[dict[str, Any]] = []
        for g in sorted(use_g_recs, key=lambda x: x["exclusive_us"], reverse=True):
            gtot = float(g["total_us"])
            gexcl = float(g["exclusive_us"])
            gov = float(g["overlap_us"])
            g_first_epoch = (
                (session_start_epoch_s + (int(g["first_start_ns"]) / 1e9))
                if (session_start_epoch_s is not None and g.get("first_start_ns") is not None)
                else None
            )
            g_last_epoch = (
                (session_start_epoch_s + (int(g["last_end_ns"]) / 1e9))
                if (session_start_epoch_s is not None and g.get("last_end_ns") is not None)
                else None
            )
            geoms.append({
                "grid": g["grid"],
                "block": g["block"],
                "device_id": g["device_id"],
                "device_uuid": g.get("device_uuid"),
                "pid": g.get("pid"),
                "static_shared_mem_bytes": g["static_shared_mem_bytes"],
                "dynamic_shared_mem_bytes": g["dynamic_shared_mem_bytes"],
                "shared_mem_bytes": g["shared_mem_bytes"],
                "calls": g["calls"],
                "calls_in_window": g.get("calls_in_window"),
                "calls_outside_window": g.get("calls_outside_window"),
                "calls_disjoint_window": g.get("calls_disjoint_window"),
                "all_launches_in_child_window": g.get("all_launches_in_child_window"),
                "first_start_epoch_s": g_first_epoch,
                "last_end_epoch_s": g_last_epoch,
                "total_us": round(gtot, 3),
                "exclusive_us": round(gexcl, 3),
                "overlap_us": round(gov, 3),
                "overlap_detected": gov > 1e-6,
                "gpu_span_share_pct": (100.0 * gexcl / wall_denom) if not tl.get("multi_device") else None,
                "app_e2e_share_pct": (100.0 * gexcl / eff_app_wall_us) if eff_app_wall_us is not None else None,
            })
        row["geometries"] = geoms

    return tl


# --------------------------------------------------------------------------- Validated Fallback Runner Parser

def _parse_fallback_timing_stdout(stdout: str) -> dict[str, Any]:
    """Strictly parse validated JSON timing output (`ok: true` AND positive finite duration_us)."""
    s = (stdout or "").strip()
    if not s:
        return {"ok": False, "duration_us": None, "error": "empty fallback stdout"}
    obj: dict[str, Any] | None = None
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            obj = parsed
    except ValueError:
        for ln in reversed(s.splitlines()):
            ln = ln.strip()
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    parsed = json.loads(ln)
                    if isinstance(parsed, dict):
                        obj = parsed
                        break
                except ValueError:
                    continue
    if obj is None:
        return {"ok": False, "duration_us": None, "error": "fallback timing adapter must emit JSON object"}
    if obj.get("ok") is not True:
        return {"ok": False, "duration_us": None, "error": f"fallback runner reported ok={obj.get('ok')!r}"}
    dur = _to_float(obj.get("duration_us") if "duration_us" in obj else (obj.get("median_us") if "median_us" in obj else obj.get("avg_us")))
    if dur is None or dur <= 0.0:
        return {"ok": False, "duration_us": None, "error": f"invalid non-positive fallback duration_us={dur!r}"}
    fb_kernel = str(obj.get("kernel") or "").strip() or None
    fb_app_wall_ms = _to_float(obj.get("app_wall_ms"))
    if fb_app_wall_ms is not None and fb_app_wall_ms <= 0.0:
        fb_app_wall_ms = None
    raw_calls = obj.get("calls")
    fb_calls = int(raw_calls) if (not isinstance(raw_calls, bool) and isinstance(raw_calls, int) and raw_calls > 0) else None
    fb_source = str(obj.get("timing_source") or "").strip() or None
    return {
        "ok": True,
        "duration_us": round(dur, 4),
        "kernel": fb_kernel,
        "app_wall_ms": round(fb_app_wall_ms, 4) if fb_app_wall_ms is not None else None,
        "calls": fb_calls,
        "timing_source": fb_source,
        "raw": obj,
        "error": None,
    }


# --------------------------------------------------------------------------- Top-level Profile Orchestrator

def _empty_failed_ncu_data(
    *,
    permission_error: str | None,
    probe_classification: str | None = None,
    probe_reason: str | None = None,
    ideal_bytes: float | None = None,
    peak_bw_gbs: float | None = None,
    warnings: Sequence[str] = (),
    remediation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "permission_error": permission_error,
        "kernels": [],
        "sol_bw_pct": None,
        "sol_memory_pct": None,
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
        "warnings": list(warnings),
    }
    if probe_classification is not None:
        out["probe_classification"] = probe_classification
    if probe_reason is not None:
        out["probe_reason"] = probe_reason
    if remediation is not None:
        out["remediation"] = remediation
    return out


def run_profile(
    *,
    ncu_csv_path: Path | str | None = None,
    nsys_csv_path: Path | str | None = None,
    nsys_sqlite_path: Path | str | None = None,
    app_wall_ms: float | None = None,
    app_wall_receipt_path: Path | str | None = None,
    emit_wall_receipt_path: Path | str | None = None,
    keep_sqlite_path: Path | str | None = None,
    child_device_uuid: str | None = None,
    child_workload: str | None = None,
    child_iters: int = 1,
    child_binary_sha256: str | None = None,
    cmd: Sequence[str] | None = None,
    fallback_cmd: Sequence[str] | None = None,
    kernel_filter: str | None = None,
    launch_skip: int = 0,
    launch_count: int = 10,
    chip: str | None = None,
    arch: str | None = None,
    ideal_bytes: float | None = None,
    top_n: int = 10,
    ncu_path: str | None = None,
    nsys_path: str | None = None,
    opt_root: Path | str = Path("/opt/nvidia"),
    runner: SubprocFn | None = None,
    is_wsl2: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run or ingest Nsight Systems / Nsight Compute profiles with WSL2-safe flags and validated ERR_NVGPUCTRPERM fallback."""
    if nsys_sqlite_path is None and nsys_csv_path is not None and (app_wall_ms is not None or app_wall_receipt_path is not None):
        raise ValueError(
            "--app-wall-ms and --app-wall-receipt require --nsys-sqlite (not --nsys-csv); "
            "Nsight Systems CSV lacks PID/UUID/timestamp provenance for verified whole-application E2E share."
        )
    if isinstance(launch_skip, bool) or not isinstance(launch_skip, int) or launch_skip < 0:
        raise ValueError(f"launch_skip must be a non-negative integer, got {launch_skip!r}")
    if isinstance(launch_count, bool) or not isinstance(launch_count, int) or launch_count < 0:
        raise ValueError(f"launch_count must be a non-negative integer (0 = unbounded), got {launch_count!r}")

    eff_wsl2 = detect_wsl2(env=env)["is_wsl2"] if is_wsl2 is None else bool(is_wsl2)

    def _exec_cmd(argv: list[str], *, env_overrides: Mapping[str, str] | None = None) -> tuple[int, str, str]:
        if runner is not None:
            return runner(argv)
        return _default_run(argv, env=env_overrides if env_overrides else None)

    chip_prof: ChipProfile | None = resolve_chip_profile(chip) if chip else None
    peak_bw_gbs = chip_prof.peak_dram_bw_gbs if chip_prof else None
    target_unified = is_unified_memory_target(chip=chip, chip_profile=chip_prof, arch=arch)
    selected_ncu_metrics = select_ncu_metrics(chip=chip, chip_profile=chip_prof, arch=arch)
    app_wall_us = (float(app_wall_ms) * 1000.0) if app_wall_ms is not None else None

    discovered_ncu = discover_ncu(explicit=ncu_path, opt_root=opt_root)
    discovered_nsys = discover_nsys(explicit=nsys_path, opt_root=opt_root)

    timeline: dict[str, Any] | None = None
    ncu_data: dict[str, Any] | None = None
    nsys_invocation: dict[str, Any] | None = None
    external_wall_ms: float | None = None
    preserved_sqlite_path: str | None = str(Path(nsys_sqlite_path)) if nsys_sqlite_path is not None else None
    emitted_receipt: dict[str, Any] | None = None
    effective_receipt_path: str | None = str(Path(app_wall_receipt_path)) if app_wall_receipt_path is not None else None
    fallback_info: dict[str, Any] = {
        "triggered": False,
        "ok": False,
        "reason": None,
        "mode": None,
        "duration_us": None,
        "measured_wall_ms": None,
        "app_wall_ms": None,
        "kernel": None,
        "calls": None,
        "timing_source": None,
        "fallback_argv": None,
        "argv": None,
        "error": None,
    }
    missing_metrics: list[str] = []
    warnings: list[str] = []

    # 1. Nsight Systems E2E timeline (prefer lossless SQLite when provided or generated, no cwd overwrite)
    if nsys_sqlite_path is not None:
        timeline = parse_nsys_sqlite(
            nsys_sqlite_path,
            top_n=top_n,
            app_wall_us=app_wall_us,
            app_wall_receipt=app_wall_receipt_path,
            is_wsl2=eff_wsl2,
        )
    elif nsys_csv_path is not None:
        timeline = parse_nsys_timeline(read_text_maybe_gz(nsys_csv_path), top_n=top_n, is_wsl2=eff_wsl2)
    elif cmd and discovered_nsys:
        with tempfile.TemporaryDirectory(prefix="cuda_xray_nsys_") as tmpdir:
            rep_base = Path(tmpdir) / "trace"
            nsys_cmd, nsys_env_overrides = build_nsys_profile_cmd(
                discovered_nsys,
                rep_base,
                cmd,
                is_wsl2=eff_wsl2,
                env=env,
            )
            nsys_invocation = {
                "argv": list(nsys_cmd),
                "env_overrides": dict(nsys_env_overrides),
                "wsl2_safe_mode": eff_wsl2,
            }
            t0_epoch = time.time()
            t0_mono = time.monotonic()
            rc, out, err = _exec_cmd(nsys_cmd, env_overrides=nsys_env_overrides)
            t1_mono = time.monotonic()
            t1_epoch = time.time()
            measured_wall_ms = max((t1_mono - t0_mono) * 1000.0, 1e-3)
            if t1_epoch <= t0_epoch:
                t1_epoch = t0_epoch + (measured_wall_ms / 1000.0)
            external_wall_ms = round(measured_wall_ms, 3)

            rep_file = rep_base.with_suffix(".nsys-rep")
            if rc == 0 and rep_file.is_file():
                stats_cmd = [discovered_nsys, "stats", "--quiet", "--force-export=true", "--report", "cuda_gpu_trace", "--format", "csv", str(rep_file)]
                rc_s, out_s, err_s = _exec_cmd(stats_cmd)
                sqlite_file = rep_base.with_suffix(".sqlite")
                if sqlite_file.is_file():
                    eff_sqlite_file = sqlite_file
                    if keep_sqlite_path is not None:
                        dest_sqlite = Path(keep_sqlite_path)
                        dest_sqlite.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(sqlite_file, dest_sqlite)
                        eff_sqlite_file = dest_sqlite
                        preserved_sqlite_path = str(dest_sqlite)

                    pre_tl = parse_nsys_sqlite(eff_sqlite_file, top_n=top_n, is_wsl2=eff_wsl2)
                    if pre_tl.get("diagnostic_code") == "nsys_no_kernel_activity":
                        timeline = pre_tl
                        timeline["external_wall_ms"] = external_wall_ms
                        if emit_wall_receipt_path is not None:
                            warnings.append(
                                "nsys exited 0 with 0 recorded CUDA kernels (nsys_no_kernel_activity); "
                                "skipped app_wall_receipt emission."
                            )
                    else:
                        receipt_arg: dict[str, Any] | Path | str | None = app_wall_receipt_path
                        if emit_wall_receipt_path is not None and app_wall_receipt_path is None:
                            obs_pids = list(pre_tl.get("observed_pids") or [])
                            obs_uuids = list(pre_tl.get("observed_device_uuids") or [])
                            rec_pid = int(obs_pids[0]) if len(obs_pids) == 1 else None
                            rec_uuid = child_device_uuid or (obs_uuids[0] if len(obs_uuids) == 1 else None)
                            if rec_pid is None:
                                raise ValueError(
                                    f"Cannot emit app_wall_receipt: expected exactly 1 observed child PID in SQLite trace, "
                                    f"found {obs_pids!r}."
                                )
                            if rec_uuid is None:
                                raise ValueError(
                                    f"Cannot emit app_wall_receipt: expected 1 observed GPU UUID (or explicit child_device_uuid), "
                                    f"found {obs_uuids!r}."
                                )
                            emitted_receipt = emit_app_wall_receipt(
                                emit_wall_receipt_path,
                                child_argv=list(cmd),
                                child_pid=rec_pid,
                                child_device_uuid=rec_uuid,
                                external_wall_ms=measured_wall_ms,
                                external_launch_epoch_s=t0_epoch,
                                external_exit_epoch_s=t1_epoch,
                                child_returncode=0,
                                child_workload=child_workload,
                                child_iters=child_iters,
                                child_binary_sha256=child_binary_sha256,
                            )
                            receipt_arg = emitted_receipt
                            effective_receipt_path = str(Path(emit_wall_receipt_path))

                        timeline = parse_nsys_sqlite(
                            eff_sqlite_file,
                            top_n=top_n,
                            app_wall_us=app_wall_us,
                            app_wall_receipt=receipt_arg,
                            is_wsl2=eff_wsl2,
                        )
                        timeline["external_wall_ms"] = external_wall_ms
                elif rc_s == 0 and out_s.strip():
                    timeline = parse_nsys_timeline(out_s, top_n=top_n, is_wsl2=eff_wsl2)
                    timeline["external_wall_ms"] = external_wall_ms
                    if emit_wall_receipt_path is not None:
                        warnings.append(
                            "emit_wall_receipt_path requested, but nsys did not produce a .sqlite export; receipt not written."
                        )
                else:
                    stats_detail = (err_s or out_s).strip()[:200]
                    if rc_s == 0 or _RE_NSYS_NO_DATA.search(stats_detail) or not stats_detail:
                        timeline = _make_no_kernel_timeline(
                            mode="nsys_stats",
                            is_wsl2=eff_wsl2,
                            has_kernel_table=False,
                            external_wall_ms=external_wall_ms,
                            error=(
                                "Nsight Systems exited 0 but `nsys stats` found 0 CUDA kernel rows"
                                + (f" ({stats_detail})" if stats_detail else "")
                                + "."
                            ),
                        )
                    else:
                        warnings.append(f"nsys stats export failed (rc={rc_s}): {stats_detail}")
            elif rc == 0 and ((out or "").strip()):
                # Supports mocked nsys scripts emitting CSV directly in offline tests
                timeline = parse_nsys_timeline(out, top_n=top_n, is_wsl2=eff_wsl2)
                timeline["external_wall_ms"] = external_wall_ms
            elif rc == 0:
                timeline = _make_no_kernel_timeline(
                    mode="nsys_profile",
                    is_wsl2=eff_wsl2,
                    has_kernel_table=False,
                    external_wall_ms=external_wall_ms,
                    error=(
                        "Nsight Systems exited 0 but produced neither a .nsys-rep report with CUDA kernels nor trace CSV output."
                    ),
                )
            else:
                warnings.append(f"nsys invocation failed (rc={rc}): {(err or out).strip()[:200]}")

    if isinstance(timeline, dict) and timeline.get("diagnostic_code") == "nsys_no_kernel_activity":
        warnings.append(str(timeline.get("error") or "nsys recorded 0 CUDA kernel rows (nsys_no_kernel_activity)."))

    # 2. Nsight Compute deep counters (explicit mangled names, bounded launches, separate stdout/stderr classification)
    if ncu_csv_path is not None:
        ncu_data = parse_ncu_csv(
            read_text_maybe_gz(ncu_csv_path),
            kernel_filter=kernel_filter,
            peak_bw_gbs=peak_bw_gbs,
            ideal_bytes=ideal_bytes,
            is_wsl2=eff_wsl2,
            chip=chip,
            arch=arch,
            unified_memory=target_unified,
        )
    elif cmd:
        if discovered_ncu:
            ncu_cmd = [
                discovered_ncu,
                "--csv",
                "--print-metric-name", "name",
                "--print-units", "base",
                "--kernel-name-base", "mangled",
                "--print-kernel-base", "mangled",
                "--rename-kernels", "0",
                "--launch-skip", str(launch_skip),
            ]
            if launch_count > 0:
                ncu_cmd.extend(["--launch-count", str(launch_count)])
            ncu_cmd.extend(["--metrics", ",".join(selected_ncu_metrics)])
            if kernel_filter:
                ncu_cmd.extend(["-k", kernel_filter])
            ncu_cmd.extend(list(cmd))
            rc, out, err = _exec_cmd(ncu_cmd)
            probe = classify_ncu_probe_output(
                returncode=rc,
                csv_text=out or "",
                stderr_text=err or "",
            )
            p_cls = probe["classification"]
            if p_cls == "USABLE":
                # Strictly parse stdout ONLY (stderr metrics were already rejected by classify_ncu_probe_output)
                ncu_data = parse_ncu_csv(
                    out or "",
                    kernel_filter=kernel_filter,
                    peak_bw_gbs=peak_bw_gbs,
                    ideal_bytes=ideal_bytes,
                    is_wsl2=eff_wsl2,
                    chip=chip,
                    arch=arch,
                    unified_memory=target_unified,
                )
                ncu_data["probe_classification"] = p_cls
                ncu_data["probe_reason"] = probe["reason"]
            elif p_cls == "PERM_DENIED":
                ncu_data = _empty_failed_ncu_data(
                    permission_error="ERR_NVGPUCTRPERM",
                    probe_classification=p_cls,
                    probe_reason=probe["reason"],
                    ideal_bytes=ideal_bytes,
                    peak_bw_gbs=peak_bw_gbs,
                    warnings=[format_ncu_permission_warning(is_wsl2=eff_wsl2)],
                    remediation=ncu_permission_remediation(is_wsl2=eff_wsl2),
                )
            else:
                # Contradictory output (e.g. stderr-only metrics or ERR_NVGPUCTRPERM + competing error),
                # partial error, empty, or non-permission error: NEVER accept metrics or mask as PERM_DENIED!
                warnings.append(probe["reason"])
                ncu_data = _empty_failed_ncu_data(
                    permission_error=None,
                    probe_classification=p_cls,
                    probe_reason=probe["reason"],
                    ideal_bytes=ideal_bytes,
                    peak_bw_gbs=peak_bw_gbs,
                    warnings=[probe["reason"]],
                )
        else:
            warnings.append("ncu not found in PATH or /opt/nvidia/nsight-compute/*/ncu.")
            ncu_data = _empty_failed_ncu_data(
                permission_error="NCU_NOT_FOUND",
                probe_classification="NCU_NOT_FOUND",
                probe_reason="ncu binary not found",
                ideal_bytes=ideal_bytes,
                peak_bw_gbs=peak_bw_gbs,
                warnings=["ncu binary not found"],
            )

    def _run_fallback_timing(reason_label: str) -> None:
        nonlocal external_wall_ms
        fallback_info["triggered"] = True
        fallback_info["reason"] = reason_label
        fallback_info["mode"] = "cuda_events_runner"
        if fallback_cmd:
            fb_argv = list(fallback_cmd)
            fallback_info["fallback_argv"] = fb_argv
            fallback_info["argv"] = fb_argv
            fb_t0 = time.monotonic()
            rc_fb, out_fb, err_fb = _exec_cmd(fb_argv)
            fb_wall_ms = round(max((time.monotonic() - fb_t0) * 1000.0, 1e-3), 3)
            fallback_info["measured_wall_ms"] = fb_wall_ms
            if external_wall_ms is None:
                external_wall_ms = fb_wall_ms
            parsed_fb = _parse_fallback_timing_stdout(out_fb)
            if rc_fb == 0 and parsed_fb["ok"]:
                fb_dur = parsed_fb["duration_us"]
                fallback_info["duration_us"] = fb_dur
                fallback_info["kernel"] = parsed_fb.get("kernel")
                fallback_info["app_wall_ms"] = parsed_fb.get("app_wall_ms") or external_wall_ms
                fallback_info["calls"] = parsed_fb.get("calls")
                fallback_info["timing_source"] = parsed_fb.get("timing_source") or "cuda_events"
                fallback_info["ok"] = True
                if ncu_data is not None:
                    ncu_data["duration_us"] = fb_dur
                    ncu_data["roofline"] = compute_roofline_floor(
                        dram_bytes=None,
                        ideal_bytes=ideal_bytes,
                        duration_us=fb_dur,
                        peak_bw_gbs=peak_bw_gbs,
                    )
            else:
                fallback_info["ok"] = False
                fallback_info["error"] = parsed_fb.get("error") or (err_fb or out_fb).strip()[:200] or f"fallback rc={rc_fb}"
        else:
            fallback_info["ok"] = False
            fallback_info["error"] = (
                "ERR_NVGPUCTRPERM encountered and no explicit --fallback-cmd timing adapter was supplied "
                "(refusing to re-execute arbitrary target command as CUDA events)."
            )
            fallback_info["remediation"] = ncu_permission_remediation(is_wsl2=eff_wsl2)

    # 3. ERR_NVGPUCTRPERM / NCU_NOT_FOUND fallback ONLY via explicit validated --fallback-cmd
    #    (NEVER re-runs original cmd, NEVER masks FAIL_CONTRADICTORY_OUTPUT / FAIL_PARTIAL_ERROR / FAIL_ERROR!)
    if ncu_data is not None:
        warnings.extend(ncu_data.get("warnings") or [])
        missing_metrics = list(ncu_data.get("missing_metrics") or [])
        perm_err = ncu_data.get("permission_error")
        can_fallback = perm_err == "ERR_NVGPUCTRPERM" or (perm_err == "NCU_NOT_FOUND" and bool(fallback_cmd))
        if can_fallback:
            _run_fallback_timing(perm_err or "NCU_UNAVAILABLE")
            missing_metrics = list(EXPECTED_NCU_METRICS)
    elif fallback_cmd and cmd is None and ncu_csv_path is None and nsys_csv_path is None and nsys_sqlite_path is None:
        # First-class direct unprivileged fallback mode when user invokes `profile --fallback-cmd ...` directly
        _run_fallback_timing("EXPLICIT_FALLBACK_ONLY")
        missing_metrics = list(EXPECTED_NCU_METRICS)

    ncu_clean_perm_or_missing = bool(
        ncu_data is not None and ncu_data.get("permission_error") in ("ERR_NVGPUCTRPERM", "NCU_NOT_FOUND")
    )
    overall_ok = bool(
        (ncu_data and ncu_data.get("ok"))
        or (
            timeline
            and timeline.get("ok")
            and (
                ncu_data is None
                or ncu_data.get("ok")
                or fallback_info.get("ok")
                or (ncu_clean_perm_or_missing and bool(timeline.get("whole_application_e2e_established")))
            )
        )
        or (fallback_info.get("triggered") and fallback_info.get("ok"))
    )

    ncu_ok = bool(ncu_data and ncu_data.get("ok"))
    tl_ok = bool(timeline and timeline.get("ok"))
    fb_ok = bool(fallback_info.get("triggered") and fallback_info.get("ok"))
    if ncu_ok and tl_ok:
        profile_mode = "FULL_PROFILING"
    elif ncu_ok:
        profile_mode = "NCU_ONLY"
    elif tl_ok and overall_ok:
        profile_mode = "TIMELINE_ONLY"
    elif fb_ok:
        profile_mode = "UNPRIVILEGED_TIMING_ONLY"
    else:
        profile_mode = "FAILED"

    nsys_no_kern = bool(isinstance(timeline, dict) and timeline.get("diagnostic_code") == "nsys_no_kernel_activity")
    ncu_perm_denied = bool(isinstance(ncu_data, dict) and ncu_data.get("permission_error") == "ERR_NVGPUCTRPERM")
    need_unpriv_guidance = profile_mode == "UNPRIVILEGED_TIMING_ONLY" or nsys_no_kern or ncu_perm_denied

    out_profile: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": overall_ok,
        "profile_mode": profile_mode,
        "environment": {
            "platform": "wsl2" if eff_wsl2 else "linux",
            "is_wsl2": eff_wsl2,
        },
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
    if nsys_invocation is not None:
        out_profile["nsys_invocation"] = nsys_invocation
    if need_unpriv_guidance:
        out_profile["unprivileged_guidance"] = build_unprivileged_fallback_guidance(
            is_wsl2=eff_wsl2,
            kernel_name=kernel_filter,
            arch=chip_prof.arch if chip_prof else None,
        )
    if external_wall_ms is not None:
        out_profile["external_wall_ms"] = external_wall_ms
    if preserved_sqlite_path is not None:
        out_profile["sqlite_path"] = preserved_sqlite_path
    if effective_receipt_path is not None:
        out_profile["app_wall_receipt_path"] = effective_receipt_path
    if emitted_receipt is not None:
        out_profile["app_wall_receipt"] = emitted_receipt
    return out_profile


def classify_ncu_probe_output(
    *,
    returncode: int,
    csv_text: str,
    stderr_text: str,
    expected_kernel: str | None = None,
) -> dict[str, Any]:
    """Strictly classify an Nsight Compute probe outcome across BOTH stdout and stderr streams.

    Never discards metrics/SOL vetoes (whether emitted on stdout OR stderr) and never treats
    competing errors (e.g., invalid CLI option rc=29 + historical warning) as counter denial.

    Returns `{classification, ok_to_proceed, use_ncu_csv, reason, kernel_count}` where classification is one of:
      - `USABLE`: rc==0, valid parsed stdout metric rows matching `expected_kernel`, zero stderr metrics,
        zero ERR_NVGPUCTRPERM mention, and zero competing errors.
      - `PERM_DENIED`: genuine specific `==ERROR== ... ERR_NVGPUCTRPERM` diagnostic (NEVER warning-only!),
        ZERO metric rows/headers/tokens on BOTH stdout and stderr, and ZERO competing errors on EITHER stream.
      - `FAIL_CONTRADICTORY_OUTPUT`: metrics/headers on either stream alongside ERR_NVGPUCTRPERM, metrics on
        stderr, or ERR_NVGPUCTRPERM combined with competing non-permission errors.
      - `FAIL_PARTIAL_ERROR`: nonzero rc alongside metric rows/headers on either stream.
      - `FAIL_ERROR`: non-permission error or warning-only ERR_NVGPUCTRPERM without specific `==ERROR==` denial.
      - `FAIL_EMPTY`: rc==0 with no kernels profiled / zero metric rows.
      - `FAIL_UNMATCHED`: valid stdout CSV rows emitted, but none matched `expected_kernel`.
    """
    rc = int(returncode)
    csv_s = csv_text or ""
    err_s = stderr_text or ""
    comb = csv_s + "\n" + err_s

    parsed_out = parse_ncu_csv(csv_s) if csv_s.strip() else {"ok": False, "kernels": []}
    parsed_err = parse_ncu_csv(err_s) if err_s.strip() else {"ok": False, "kernels": []}
    stdout_kernels = list(parsed_out.get("kernels") or [])
    stderr_kernels = list(parsed_err.get("kernels") or [])
    has_stdout_metrics = len(stdout_kernels) > 0
    has_stderr_metrics = len(stderr_kernels) > 0
    has_any_metrics = has_stdout_metrics or has_stderr_metrics

    metric_token_re = re.compile(
        r'(?i)(?:"Metric Name"|Metric Name\s*,|"Metric Value"|Metric Value\s*,|'
        r'gpu__compute_memory_throughput|dram__throughput|sm__throughput|gpu__time_duration|'
        r'sm__warps_active|lts__t_sector_hit_rate|l1tex__t_sector_hit_rate|'
        r'lts__d_sectors_fill_sysmem|lts__t_sectors_op_write)'
    )
    has_stdout_metric_tokens = bool(metric_token_re.search(csv_s))
    has_stderr_metric_tokens = bool(metric_token_re.search(err_s))
    has_any_metric_tokens = has_stdout_metric_tokens or has_stderr_metric_tokens

    mentions_perm = bool(re.search(r"\bERR_NVGPUCTRPERM\b", comb))

    competing_token_re = re.compile(
        r"(?i)(?:unknown option|unrecognized option|invalid option|invalid argument|"
        r"usage:\s*ncu|command not found|no such file or directory|failed to launch|"
        r"segmentation fault|aborted|error parsing|unknown metric|invalid metric|"
        r"cuda error|err_nvgpuctr(?!perm)\w*|"
        r"the application returned an error code|"
        r"uuid mismatch|aborting before dispatch|cuda_check|hash mismatch)"
    )
    plain_child_error_re = re.compile(r"^\s*ERROR\s*:")
    benign_perm_trailer_re = re.compile(
        r"(?i)^\s*==ERROR==\s*(?:"
        r"failed to profile|"
        r"the user does not have permission to access nvidia gpu performance counters"
        r")"
    )
    specific_perm_error_re = re.compile(r"^\s*==ERROR==[^\n]*\bERR_NVGPUCTRPERM\b")

    error_lines: list[str] = []
    specific_perm_error_lines: list[str] = []
    competing_errors: list[str] = []
    for raw_ln in comb.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        # Detect failed child JSON payloads on either stream (e.g., ok:false, canary/poison/immutability failures)!
        if ln.startswith("{") and ln.endswith("}"):
            try:
                jobj = json.loads(ln)
            except ValueError:
                jobj = None
            if isinstance(jobj, dict):
                child_json_fails: list[str] = []
                if jobj.get("ok") is False:
                    child_json_fails.append("ok=false")
                if jobj.get("error"):
                    child_json_fails.append(f"error={str(jobj.get('error'))[:80]}")
                for gkey in (
                    "leading_canary_ok",
                    "trailing_canary_ok",
                    "lead_canary_ok",
                    "trail_canary_ok",
                    "inputs_immutable",
                    "weights_immutable",
                    "prequant_x_immutable",
                    "quantized_xq_immutable",
                ):
                    if jobj.get(gkey) is False:
                        child_json_fails.append(f"{gkey}=false")
                for pkey in ("interior_poison_remaining", "poison_remaining"):
                    pv = jobj.get(pkey)
                    if not isinstance(pv, bool) and isinstance(pv, int) and pv > 0:
                        child_json_fails.append(f"{pkey}={pv}")
                if child_json_fails:
                    competing_errors.append(f"Child JSON reported failure ({', '.join(child_json_fails)})")
                    continue
        if "==ERROR==" in ln:
            error_lines.append(ln)
            if specific_perm_error_re.match(ln) and not competing_token_re.search(ln):
                specific_perm_error_lines.append(ln)
            elif benign_perm_trailer_re.match(ln) and not competing_token_re.search(ln):
                pass
            else:
                competing_errors.append(ln)
        elif plain_child_error_re.match(ln) or competing_token_re.search(ln):
            competing_errors.append(ln)

    has_specific_perm_error = len(specific_perm_error_lines) > 0
    if not has_specific_perm_error:
        for ln in error_lines:
            if ln not in competing_errors:
                competing_errors.append(ln)

    if (has_any_metrics or has_any_metric_tokens) and mentions_perm:
        return {
            "classification": "FAIL_CONTRADICTORY_OUTPUT",
            "ok_to_proceed": False,
            "use_ncu_csv": False,
            "kernel_count": len(stdout_kernels) + len(stderr_kernels),
            "reason": (
                "Contradictory NCU output: ERR_NVGPUCTRPERM mentioned alongside CSV/metric evidence "
                f"(stdout_kernels={len(stdout_kernels)}, stderr_kernels={len(stderr_kernels)}); "
                "refusing to discard metrics/SOL veto or treat as counter permission denial."
            ),
        }
    if has_stderr_metrics or has_stderr_metric_tokens:
        return {
            "classification": "FAIL_CONTRADICTORY_OUTPUT",
            "ok_to_proceed": False,
            "use_ncu_csv": False,
            "kernel_count": len(stdout_kernels) + len(stderr_kernels),
            "reason": (
                "Contradictory NCU output: metric rows/headers appeared on stderr "
                f"(stderr_kernels={len(stderr_kernels)}); refusing to ignore stderr metric diagnostics."
            ),
        }
    if rc != 0 and (has_stdout_metrics or has_stdout_metric_tokens):
        return {
            "classification": "FAIL_PARTIAL_ERROR",
            "ok_to_proceed": False,
            "use_ncu_csv": False,
            "kernel_count": len(stdout_kernels),
            "reason": f"NCU exited rc={rc} while emitting partial CSV rows; refusing partial counters.",
        }
    if mentions_perm and competing_errors:
        return {
            "classification": "FAIL_CONTRADICTORY_OUTPUT",
            "ok_to_proceed": False,
            "use_ncu_csv": False,
            "kernel_count": 0,
            "reason": (
                f"Contradictory NCU diagnostics (rc={rc}): ERR_NVGPUCTRPERM mentioned alongside competing "
                f"error(s): {competing_errors[0][:200]}; refusing to treat as pure counter denial."
            ),
        }
    if has_specific_perm_error and not competing_errors and not has_any_metrics and not has_any_metric_tokens:
        return {
            "classification": "PERM_DENIED",
            "ok_to_proceed": True,
            "use_ncu_csv": False,
            "kernel_count": 0,
            "reason": "Genuine specific ==ERROR== ERR_NVGPUCTRPERM counter permission denial with zero metrics and zero competing errors.",
        }
    if rc != 0 or competing_errors or error_lines:
        detail = (competing_errors[0] if competing_errors else (error_lines[0] if error_lines else err_s.strip()))[:240]
        return {
            "classification": "FAIL_ERROR",
            "ok_to_proceed": False,
            "use_ncu_csv": False,
            "kernel_count": 0,
            "reason": f"NCU failed without clean specific permission denial (rc={rc}): {detail}",
        }
    if not has_stdout_metrics or "No kernels were profiled" in comb:
        return {
            "classification": "FAIL_EMPTY",
            "ok_to_proceed": False,
            "use_ncu_csv": False,
            "kernel_count": 0,
            "reason": "NCU exited rc=0 but profiled no kernels / emitted no metric CSV rows.",
        }
    if mentions_perm:
        return {
            "classification": "FAIL_CONTRADICTORY_OUTPUT",
            "ok_to_proceed": False,
            "use_ncu_csv": False,
            "kernel_count": len(stdout_kernels),
            "reason": "Contradictory NCU output: ERR_NVGPUCTRPERM mentioned alongside rc=0 metric rows.",
        }
    if expected_kernel:
        matched_names = [str(k.get("kernel") or "") for k in stdout_kernels]
        if expected_kernel not in matched_names:
            return {
                "classification": "FAIL_UNMATCHED",
                "ok_to_proceed": False,
                "use_ncu_csv": False,
                "kernel_count": len(stdout_kernels),
                "reason": f"NCU CSV did not contain pinned kernel {expected_kernel!r}; observed {matched_names[:4]!r}.",
            }
    return {
        "classification": "USABLE",
        "ok_to_proceed": True,
        "use_ncu_csv": True,
        "kernel_count": len(stdout_kernels),
        "reason": f"NCU collected {len(stdout_kernels)} matched kernel metric row(s).",
    }
