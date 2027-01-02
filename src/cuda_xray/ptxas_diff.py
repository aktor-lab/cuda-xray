"""Dual-`ptxas` (e.g. CUDA 13.0 vs 13.1) toolchain and verbose-log resource & spill-clue diff auditor.

Compares per-kernel `ptxas -v` / `nvcc -Xptxas=-v` resource allocations across two
`ptxas` binaries or two pre-captured verbose logs on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - registers, constant memory (`cmem`), static shared memory (`smem`),
    stack frame (`stack`), local memory (`lmem`), spill stores, spill loads, barriers
  - exact `cuda_occupancy.h`-aligned occupancy and register cliffs (via `chip_profiles.compute_occupancy`)
  - explicit directional spill clues (including the GB10 `sm_121a` CUDA 13.0 vs 13.1
    hidden-spill pattern where 13.1 reports 0 B spills while 13.0 reports 4-32 B)

Core invariant:
  - Compiler `ptxas -v` spill/lmem/stack differences are surfaced strictly as
    UNCONFIRMED diagnostic **spill clues** (`confirmed_runtime_spills: false`,
    `independent_confirmation_required: true`) requiring independent verification via
    SASS disassembly (`cuobjdump --dump-sass` for `LDL`/`STL`) or runtime `ncu`
    local-memory counters.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from .analyzer import demangle_short_name, parse_ptxas_verbose
from .chip_profiles import compute_occupancy, normalize_arch
from .toolchain import discover_cuda_tool, nvcc_arch_flags

PTXAS_DIFF_SCHEMA = "cuda-xray-ptxas-diff/1"

VERDICT_CLEAN = "CLEAN"
VERDICT_IMPROVED = "IMPROVED"
VERDICT_SPILL_CLUE = "SPILL_CLUE"
VERDICT_REGRESSION = "REGRESSION"
VERDICT_REGRESSION_AND_SPILL_CLUE = "REGRESSION_AND_SPILL_CLUE"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"

CONFIRMATION_METHODS: tuple[str, ...] = (
    "cuobjdump --dump-sass (verify LDL/STL local-memory instructions)",
    "ncu local-memory counters (l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum / op_st.sum)",
)

_RE_PTXAS_VER = re.compile(r"release\s+(\d+\.\d+),\s*V(\d+(?:\.\d+)+)", re.IGNORECASE)
_RE_PTXAS_BUILD = re.compile(r"Build\s+(\S+)", re.IGNORECASE)

SubprocFn = Callable[[list[str]], "tuple[int, str, str]"]


def _default_run(cmd: list[str], *, env: Mapping[str, str] | None = None, timeout_s: float = 60.0) -> tuple[int, str, str]:
    run_env = dict(os.environ if env is None else env)
    run_env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=run_env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _is_exec(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def parse_ptxas_version(text: str) -> dict[str, str | None]:
    """Parse `ptxas --version` output into `cuda_release`, `cuda_version`, and `build_id`."""
    m = _RE_PTXAS_VER.search(text or "")
    mb = _RE_PTXAS_BUILD.search(text or "")
    return {
        "cuda_release": m.group(1) if m else None,
        "cuda_version": m.group(2) if m else None,
        "build_id": mb.group(1) if mb else None,
    }


def probe_ptxas_version(
    ptxas_path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
    run_fn: SubprocFn | None = None,
) -> dict[str, Any]:
    """Query `<ptxas> --version` on CPU and return parsed provenance."""
    cmd = [str(ptxas_path), "--version"]
    rc, out, err = run_fn(cmd) if run_fn is not None else _default_run(cmd, env=env, timeout_s=15.0)
    combined = (out or "") + ("\n" + err if err else "")
    parsed = parse_ptxas_version(combined)
    return {
        "path": str(ptxas_path),
        "ok": rc == 0,
        "returncode": rc,
        "cuda_release": parsed["cuda_release"],
        "cuda_version": parsed["cuda_version"],
        "build_id": parsed["build_id"],
    }


def discover_versioned_ptxas(
    version_hint: str,
    *,
    explicit: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    search_roots: Sequence[str | Path] | None = None,
    run_fn: SubprocFn | None = None,
) -> str | None:
    """Locate a `ptxas` binary matching a CUDA release hint (e.g. '13.0' or '13.1')."""
    if explicit is not None:
        p = Path(explicit)
        if run_fn is not None:
            return str(p)
        return str(p) if _is_exec(p) else None

    e = os.environ if env is None else env
    norm_hint = str(version_hint).strip()
    env_key = f"CUDA_XRAY_PTXAS_{norm_hint.replace('.', '_')}"
    if e.get(env_key):
        cand = Path(e[env_key])
        if _is_exec(cand):
            return str(cand)

    roots = [Path(r) for r in search_roots] if search_roots is not None else [Path("/usr/local"), Path("/opt")]
    candidates: list[Path] = []
    for root in roots:
        candidates.append(root / f"cuda-{norm_hint}" / "bin" / "ptxas")
    # Also consider default /usr/local/cuda and PATH if their reported release matches `norm_hint`
    default_ptxas = discover_cuda_tool("ptxas", env=dict(e))
    if default_ptxas:
        candidates.append(Path(default_ptxas))

    seen: set[str] = set()
    for cand in candidates:
        s = str(cand)
        if s in seen:
            continue
        seen.add(s)
        if not _is_exec(cand):
            continue
        # Direct versioned path match (`/cuda-13.0/bin/ptxas`) or verified `--version` match
        if f"cuda-{norm_hint}" in str(cand):
            return str(cand)
        info = probe_ptxas_version(cand, env=e, run_fn=run_fn)
        if info.get("ok") and info.get("cuda_release") == norm_hint:
            return str(cand)
    return None


def _entry_matches_filter(entry: Mapping[str, Any], query: str | None) -> bool:
    if not query or not str(query).strip():
        return True
    q = str(query).strip()
    k = str(entry.get("kernel") or "")
    short = str(entry.get("short_name") or "")
    return (q == k) or (q == short) or (q in k) or (q in short)


def _index_entries_by_kernel(
    entries: Sequence[Mapping[str, Any]],
    *,
    entry_filter: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Index parsed `ptxas -v` entries by kernel symbol (deduping with max metrics if repeated)."""
    out: dict[str, dict[str, Any]] = {}
    for rec in entries:
        if not _entry_matches_filter(rec, entry_filter):
            continue
        k = str(rec.get("kernel") or "<anonymous>")
        if k not in out:
            out[k] = dict(rec)
        else:
            prev = out[k]
            for fld in (
                "registers",
                "smem_bytes",
                "cmem_bytes",
                "local_mem_bytes",
                "barriers_ptxas",
                "stack_bytes",
                "spill_stores",
                "spill_loads",
            ):
                prev[fld] = max(int(prev.get(fld) or 0), int(rec.get(fld) or 0))
            if rec.get("compile_time_ms") is not None:
                prev["compile_time_ms"] = rec["compile_time_ms"]
            if rec.get("arch") and not prev.get("arch"):
                prev["arch"] = rec["arch"]
    return out


def _metrics_snapshot(
    rec: Mapping[str, Any],
    *,
    arch: str,
    block_threads: int,
    dynamic_smem_bytes: int,
) -> dict[str, Any]:
    regs = int(rec.get("registers") or 0)
    smem = int(rec.get("smem_bytes") or 0)
    cmem = int(rec.get("cmem_bytes") or 0)
    stack = int(rec.get("stack_bytes") or 0)
    lmem = int(rec.get("local_mem_bytes") or 0)
    sp_st = int(rec.get("spill_stores") or 0)
    sp_ld = int(rec.get("spill_loads") or 0)
    sp_tot = sp_st + sp_ld
    bars = int(rec.get("barriers_ptxas") or 0)
    ctime = rec.get("compile_time_ms")

    occ = compute_occupancy(
        arch=arch,
        registers=regs,
        smem_bytes=smem + int(dynamic_smem_bytes),
        block_threads=int(block_threads),
        barriers=bars,
    )
    return {
        "registers": regs,
        "cmem_bytes": cmem,
        "smem_bytes": smem,
        "stack_bytes": stack,
        "local_mem_bytes": lmem,
        "spill_stores": sp_st,
        "spill_loads": sp_ld,
        "spill_total_bytes": sp_tot,
        "barriers_ptxas": bars,
        "compile_time_ms": float(ctime) if ctime is not None else None,
        "arch": rec.get("arch") or arch,
        "occupancy": {
            "theoretical_occupancy_pct": occ.get("theoretical_occupancy_pct"),
            "active_blocks_per_sm": occ.get("active_blocks_per_sm"),
            "active_warps_per_sm": occ.get("active_warps_per_sm"),
            "effective_registers_per_thread": occ.get("effective_registers_per_thread"),
            "limiter": occ.get("limiter"),
            "next_register_cliff": occ.get("next_register_cliff"),
            "register_drop_cliff": occ.get("register_drop_cliff"),
        },
    }


def _spill_clue(
    code: str,
    severity: str,
    message: str,
    *,
    kernel: str,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "kernel": kernel,
        "message": message,
        "confirmed": False,
        "evidence_level": "compiler_diagnostic_clue_only",
        "requires_independent_confirmation": True,
        "confirmation_methods": list(CONFIRMATION_METHODS),
        "details": dict(details or {}),
    }


def diff_ptxas_logs(
    log_a: str,
    log_b: str,
    *,
    arch: str = "sm_121a",
    label_a: str = "cuda-13.0",
    label_b: str = "cuda-13.1",
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
    entry: str | None = None,
    toolchain_a: Mapping[str, Any] | None = None,
    toolchain_b: Mapping[str, Any] | None = None,
    input_path: str | None = None,
    input_mode: str = "verbose_logs",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare two `ptxas -v` / `nvcc -Xptxas=-v` verbose logs per kernel."""
    t0 = time.perf_counter()
    norm_arch = normalize_arch(arch)
    if isinstance(block_threads, bool) or not isinstance(block_threads, int) or block_threads <= 0:
        raise ValueError(f"block_threads must be a positive integer, got {block_threads!r}")
    if isinstance(dynamic_smem_bytes, bool) or not isinstance(dynamic_smem_bytes, int) or dynamic_smem_bytes < 0:
        raise ValueError(f"dynamic_smem_bytes must be a non-negative integer, got {dynamic_smem_bytes!r}")

    parsed_a = parse_ptxas_verbose(log_a or "")
    parsed_b = parse_ptxas_verbose(log_b or "")
    idx_a = _index_entries_by_kernel(parsed_a, entry_filter=entry)
    idx_b = _index_entries_by_kernel(parsed_b, entry_filter=entry)

    all_kernels = sorted(set(idx_a) | set(idx_b))
    matched_kernels = sorted(set(idx_a) & set(idx_b))
    only_in_a = sorted(set(idx_a) - set(idx_b))
    only_in_b = sorted(set(idx_b) - set(idx_a))

    findings: list[dict[str, Any]] = []
    all_spill_clues: list[dict[str, Any]] = []
    all_regressions: list[dict[str, Any]] = []
    kernel_diffs: list[dict[str, Any]] = []

    if not all_kernels:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        findings.append({
            "severity": "ERROR",
            "code": "NO_PTXAS_KERNELS_PARSED",
            "message": (
                f"No kernel resource records parsed from {label_a} or {label_b} logs"
                + (f" matching entry {entry!r}" if entry else "")
                + "."
            ),
        })
        res_empty: dict[str, Any] = {
            "schema": PTXAS_DIFF_SCHEMA,
            "ok": False,
            "verdict": VERDICT_INCONCLUSIVE,
            "exit_code": 2,
            "arch": norm_arch,
            "block_threads": block_threads,
            "dynamic_smem_bytes": dynamic_smem_bytes,
            "input_mode": input_mode,
            "input_path": input_path,
            "entry_filter": entry,
            "confirmed_runtime_spills": False,
            "evidence_level": "compiler_diagnostic_clue_only",
            "independent_confirmation_required": True,
            "confirmation_methods": list(CONFIRMATION_METHODS),
            "toolchain_a": {"label": label_a, **dict(toolchain_a or {})},
            "toolchain_b": {"label": label_b, **dict(toolchain_b or {})},
            "summary": {
                "kernels_total": 0,
                "kernels_matched": 0,
                "only_in_a": 0,
                "only_in_b": 0,
                "kernels_with_spill_clues": 0,
                "kernels_with_hidden_spill_clues": 0,
                "kernels_with_register_cliff_regressions": 0,
                "kernels_with_regressions": 0,
                "kernels_improved": 0,
            },
            "only_in_a": [],
            "only_in_b": [],
            "kernels": [],
            "spill_clues": [],
            "regressions": [],
            "findings": findings,
            "elapsed_ms": elapsed_ms,
        }
        res_empty["summary_text"] = format_ptxas_diff_report(res_empty)
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res_empty, indent=2) + "\n", encoding="utf-8")
        return res_empty

    any_improved = False
    hidden_spill_kernel_count = 0
    cliff_regression_count = 0

    for kname in all_kernels:
        rec_a = idx_a.get(kname)
        rec_b = idx_b.get(kname)
        short_name = demangle_short_name(kname)

        if rec_a is None or rec_b is None:
            side_present = label_a if rec_a is not None else label_b
            side_missing = label_b if rec_a is not None else label_a
            snap = _metrics_snapshot(
                rec_a if rec_a is not None else rec_b,  # type: ignore[arg-type]
                arch=norm_arch,
                block_threads=block_threads,
                dynamic_smem_bytes=dynamic_smem_bytes,
            )
            reg_item = {
                "code": "KERNEL_SET_MISMATCH",
                "severity": "ERROR",
                "kernel": kname,
                "message": f"Kernel {short_name} present in {side_present} but missing from {side_missing}.",
            }
            all_regressions.append(reg_item)
            findings.append(reg_item)
            kernel_diffs.append({
                "kernel": kname,
                "short_name": short_name,
                "status": "ONLY_IN_A" if rec_a is not None else "ONLY_IN_B",
                "a": snap if rec_a is not None else None,
                "b": snap if rec_b is not None else None,
                "delta": None,
                "register_cliff_crossed": False,
                "register_cliff_improved": False,
                "spill_clues": [],
                "regressions": [reg_item],
            })
            continue

        snap_a = _metrics_snapshot(
            rec_a,
            arch=norm_arch,
            block_threads=block_threads,
            dynamic_smem_bytes=dynamic_smem_bytes,
        )
        snap_b = _metrics_snapshot(
            rec_b,
            arch=norm_arch,
            block_threads=block_threads,
            dynamic_smem_bytes=dynamic_smem_bytes,
        )

        delta: dict[str, Any] = {}
        for fld in (
            "registers",
            "cmem_bytes",
            "smem_bytes",
            "stack_bytes",
            "local_mem_bytes",
            "spill_stores",
            "spill_loads",
            "spill_total_bytes",
            "barriers_ptxas",
        ):
            delta[fld] = int(snap_b[fld]) - int(snap_a[fld])
        if snap_a["compile_time_ms"] is not None and snap_b["compile_time_ms"] is not None:
            delta["compile_time_ms"] = round(snap_b["compile_time_ms"] - snap_a["compile_time_ms"], 3)
        else:
            delta["compile_time_ms"] = None

        occ_a = snap_a["occupancy"]
        occ_b = snap_b["occupancy"]
        occ_pct_a = occ_a.get("theoretical_occupancy_pct")
        occ_pct_b = occ_b.get("theoretical_occupancy_pct")
        blk_a = occ_a.get("active_blocks_per_sm")
        blk_b = occ_b.get("active_blocks_per_sm")
        wrp_a = occ_a.get("active_warps_per_sm")
        wrp_b = occ_b.get("active_warps_per_sm")

        delta["theoretical_occupancy_pct"] = (
            round(float(occ_pct_b) - float(occ_pct_a), 2)
            if occ_pct_a is not None and occ_pct_b is not None
            else None
        )
        delta["active_blocks_per_sm"] = (
            int(blk_b) - int(blk_a) if blk_a is not None and blk_b is not None else None
        )
        delta["active_warps_per_sm"] = (
            int(wrp_b) - int(wrp_a) if wrp_a is not None and wrp_b is not None else None
        )

        reg_cliff_crossed = bool(
            delta["registers"] > 0
            and (
                (delta["active_blocks_per_sm"] is not None and delta["active_blocks_per_sm"] < 0)
                or (delta["theoretical_occupancy_pct"] is not None and delta["theoretical_occupancy_pct"] < 0.0)
            )
        )
        reg_cliff_improved = bool(
            delta["registers"] < 0
            and (
                (delta["active_blocks_per_sm"] is not None and delta["active_blocks_per_sm"] > 0)
                or (delta["theoretical_occupancy_pct"] is not None and delta["theoretical_occupancy_pct"] > 0.0)
            )
        )

        k_clues: list[dict[str, Any]] = []
        k_regs: list[dict[str, Any]] = []

        # 1. Spill / stack / lmem diagnostic clues (NEVER claimed as confirmed runtime spills!)
        a_local_any = (
            snap_a["spill_total_bytes"] > 0
            or snap_a["stack_bytes"] > 0
            or snap_a["local_mem_bytes"] > 0
        )
        b_local_any = (
            snap_b["spill_total_bytes"] > 0
            or snap_b["stack_bytes"] > 0
            or snap_b["local_mem_bytes"] > 0
        )

        hidden_in_b = (
            (snap_a["spill_stores"] > snap_b["spill_stores"])
            or (snap_a["spill_loads"] > snap_b["spill_loads"])
            or (snap_a["local_mem_bytes"] > snap_b["local_mem_bytes"])
            or (snap_a["stack_bytes"] > snap_b["stack_bytes"])
        )
        increased_in_b = (
            (snap_b["spill_stores"] > snap_a["spill_stores"])
            or (snap_b["spill_loads"] > snap_a["spill_loads"])
            or (snap_b["local_mem_bytes"] > snap_a["local_mem_bytes"])
            or (snap_b["stack_bytes"] > snap_a["stack_bytes"])
        )

        clue_details = {
            "a_spill_stores": snap_a["spill_stores"],
            "b_spill_stores": snap_b["spill_stores"],
            "a_spill_loads": snap_a["spill_loads"],
            "b_spill_loads": snap_b["spill_loads"],
            "a_stack_bytes": snap_a["stack_bytes"],
            "b_stack_bytes": snap_b["stack_bytes"],
            "a_lmem_bytes": snap_a["local_mem_bytes"],
            "b_lmem_bytes": snap_b["local_mem_bytes"],
        }

        if hidden_in_b:
            hidden_spill_kernel_count += 1
            k_clues.append(
                _spill_clue(
                    "SPILL_CLUE_HIDDEN_IN_B",
                    "WARN",
                    (
                        f"Unconfirmed spill clue ({short_name} on {norm_arch}): {label_a} reports "
                        f"spills={snap_a['spill_stores']}/{snap_a['spill_loads']} B, "
                        f"stack={snap_a['stack_bytes']} B, lmem={snap_a['local_mem_bytes']} B, "
                        f"while {label_b} reports spills={snap_b['spill_stores']}/{snap_b['spill_loads']} B, "
                        f"stack={snap_b['stack_bytes']} B, lmem={snap_b['local_mem_bytes']} B. "
                        "Compiler diff is a diagnostic clue only; confirm independently via SASS (LDL/STL) or ncu."
                    ),
                    kernel=kname,
                    details=clue_details,
                )
            )
        if increased_in_b:
            k_clues.append(
                _spill_clue(
                    "SPILL_CLUE_INCREASED_IN_B",
                    "WARN",
                    (
                        f"Unconfirmed spill increase clue ({short_name} on {norm_arch}): {label_b} reports higher "
                        f"local-memory/spill traffic than {label_a} "
                        f"(spills {snap_a['spill_stores']}/{snap_a['spill_loads']} -> "
                        f"{snap_b['spill_stores']}/{snap_b['spill_loads']} B, "
                        f"stack {snap_a['stack_bytes']}->{snap_b['stack_bytes']} B, "
                        f"lmem {snap_a['local_mem_bytes']}->{snap_b['local_mem_bytes']} B). "
                        "Confirm independently via SASS (LDL/STL) or ncu."
                    ),
                    kernel=kname,
                    details=clue_details,
                )
            )
        if a_local_any and b_local_any and not hidden_in_b and not increased_in_b:
            k_clues.append(
                _spill_clue(
                    "SPILL_CLUE_PRESENT_BOTH",
                    "WARN",
                    (
                        f"Unconfirmed spill clue in both toolchains ({short_name} on {norm_arch}): "
                        f"spills={snap_a['spill_stores']}/{snap_a['spill_loads']} B, "
                        f"stack={snap_a['stack_bytes']} B, lmem={snap_a['local_mem_bytes']} B. "
                        "Confirm independently via SASS (LDL/STL) or ncu."
                    ),
                    kernel=kname,
                    details=clue_details,
                )
            )

        # 2. Register cliffs, occupancy drops, SMEM/CMEM/register regressions
        if reg_cliff_crossed:
            cliff_regression_count += 1
            k_regs.append({
                "code": "REGISTER_CLIFF_REGRESSION",
                "severity": "ERROR",
                "kernel": kname,
                "message": (
                    f"Register cliff crossed for {short_name} on {norm_arch} (block_threads={block_threads}): "
                    f"regs {snap_a['registers']}->{snap_b['registers']} (+{delta['registers']}), "
                    f"occupancy {occ_pct_a}%->{occ_pct_b}% "
                    f"(blocks/SM {blk_a}->{blk_b})."
                ),
            })
        elif delta["theoretical_occupancy_pct"] is not None and delta["theoretical_occupancy_pct"] < 0.0:
            k_regs.append({
                "code": "OCCUPANCY_REGRESSION",
                "severity": "ERROR",
                "kernel": kname,
                "message": (
                    f"Occupancy dropped for {short_name} on {norm_arch}: "
                    f"{occ_pct_a}%->{occ_pct_b}% (limiter {occ_a.get('limiter')}->{occ_b.get('limiter')}, "
                    f"smem {snap_a['smem_bytes']}->{snap_b['smem_bytes']} B, "
                    f"barriers {snap_a['barriers_ptxas']}->{snap_b['barriers_ptxas']})."
                ),
            })
        elif delta["registers"] > 0:
            drop_cliff = occ_b.get("register_drop_cliff") or {}
            headroom = drop_cliff.get("regs_headroom_before_drop")
            k_regs.append({
                "code": "REGISTER_PRESSURE_INCREASE",
                "severity": "WARN",
                "kernel": kname,
                "message": (
                    f"Registers increased for {short_name}: {snap_a['registers']}->{snap_b['registers']} "
                    f"(+{delta['registers']}; occupancy unchanged at {occ_pct_b}%, "
                    f"headroom before drop cliff={headroom})."
                ),
            })

        if delta["smem_bytes"] > 0 and not any(r["code"] == "OCCUPANCY_REGRESSION" for r in k_regs):
            k_regs.append({
                "code": "SMEM_INCREASE",
                "severity": "WARN",
                "kernel": kname,
                "message": (
                    f"Static SMEM increased for {short_name}: "
                    f"{snap_a['smem_bytes']}->{snap_b['smem_bytes']} B (+{delta['smem_bytes']} B)."
                ),
            })

        if delta["cmem_bytes"] > 0:
            findings.append({
                "severity": "INFO",
                "code": "CMEM_INCREASE",
                "kernel": kname,
                "message": (
                    f"Constant memory increased for {short_name}: "
                    f"{snap_a['cmem_bytes']}->{snap_b['cmem_bytes']} B (+{delta['cmem_bytes']} B)."
                ),
            })

        k_improved = bool(
            not k_clues
            and not k_regs
            and (
                reg_cliff_improved
                or (delta["theoretical_occupancy_pct"] is not None and delta["theoretical_occupancy_pct"] > 0.0)
                or delta["registers"] < 0
                or delta["smem_bytes"] < 0
            )
        )
        if k_improved:
            any_improved = True

        has_hard_reg = any(r["severity"] == "ERROR" for r in k_regs) or any(
            r["code"] in ("REGISTER_PRESSURE_INCREASE", "SMEM_INCREASE") for r in k_regs
        )
        if has_hard_reg and k_clues:
            k_status = VERDICT_REGRESSION_AND_SPILL_CLUE
        elif k_clues:
            k_status = VERDICT_SPILL_CLUE
        elif has_hard_reg:
            k_status = VERDICT_REGRESSION
        elif k_improved:
            k_status = VERDICT_IMPROVED
        else:
            k_status = "UNCHANGED"

        all_spill_clues.extend(k_clues)
        all_regressions.extend(k_regs)
        findings.extend(k_clues)
        findings.extend(k_regs)

        kernel_diffs.append({
            "kernel": kname,
            "short_name": short_name,
            "status": k_status,
            "a": snap_a,
            "b": snap_b,
            "delta": delta,
            "register_cliff_crossed": reg_cliff_crossed,
            "register_cliff_improved": reg_cliff_improved,
            "spill_clues": k_clues,
            "regressions": k_regs,
        })

    # Determine overall verdict
    has_blocking_reg = any(
        r["code"] in ("REGISTER_CLIFF_REGRESSION", "OCCUPANCY_REGRESSION", "KERNEL_SET_MISMATCH")
        for r in all_regressions
    ) or any(r["code"] in ("REGISTER_PRESSURE_INCREASE", "SMEM_INCREASE") for r in all_regressions)
    has_clues = bool(all_spill_clues)

    if has_blocking_reg and has_clues:
        overall_verdict = VERDICT_REGRESSION_AND_SPILL_CLUE
    elif has_clues:
        overall_verdict = VERDICT_SPILL_CLUE
    elif has_blocking_reg:
        overall_verdict = VERDICT_REGRESSION
    elif any_improved:
        overall_verdict = VERDICT_IMPROVED
    else:
        overall_verdict = VERDICT_CLEAN

    ok = overall_verdict in (VERDICT_CLEAN, VERDICT_IMPROVED)
    exit_code = 0 if ok else 2
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    result: dict[str, Any] = {
        "schema": PTXAS_DIFF_SCHEMA,
        "ok": ok,
        "verdict": overall_verdict,
        "exit_code": exit_code,
        "arch": norm_arch,
        "block_threads": block_threads,
        "dynamic_smem_bytes": dynamic_smem_bytes,
        "input_mode": input_mode,
        "input_path": input_path,
        "entry_filter": entry,
        "confirmed_runtime_spills": False,
        "evidence_level": "compiler_diagnostic_clue_only",
        "independent_confirmation_required": True,
        "confirmation_methods": list(CONFIRMATION_METHODS),
        "toolchain_a": {"label": label_a, **dict(toolchain_a or {})},
        "toolchain_b": {"label": label_b, **dict(toolchain_b or {})},
        "summary": {
            "kernels_total": len(all_kernels),
            "kernels_matched": len(matched_kernels),
            "only_in_a": len(only_in_a),
            "only_in_b": len(only_in_b),
            "kernels_with_spill_clues": sum(1 for k in kernel_diffs if k["spill_clues"]),
            "kernels_with_hidden_spill_clues": hidden_spill_kernel_count,
            "kernels_with_register_cliff_regressions": cliff_regression_count,
            "kernels_with_regressions": sum(1 for k in kernel_diffs if k["regressions"]),
            "kernels_improved": sum(1 for k in kernel_diffs if k["status"] == VERDICT_IMPROVED),
        },
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
        "kernels": kernel_diffs,
        "spill_clues": all_spill_clues,
        "regressions": all_regressions,
        "findings": findings,
        "elapsed_ms": elapsed_ms,
    }
    result["summary_text"] = format_ptxas_diff_report(result)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def diff_ptxas_toolchains(
    input_path: str | Path,
    *,
    arch: str = "sm_121a",
    ptxas_a: str | Path | None = None,
    ptxas_b: str | Path | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
    entry: str | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    ptxas_flags: Sequence[str] = (),
    allow_same_binary: bool = False,
    env: Mapping[str, str] | None = None,
    run_fn: SubprocFn | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Assemble a `.ptx` (or `.cu` via CPU `nvcc -ptx`) with two `ptxas` binaries and diff resources."""
    t0 = time.perf_counter()
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input kernel file not found: {src}")
    suffix = src.suffix.lower()
    if suffix not in (".ptx", ".cu"):
        raise ValueError(f"Dual-ptxas diff expects a .ptx or .cu file, got {src.name!r}")

    norm_arch = normalize_arch(arch)
    e = dict(os.environ if env is None else env)
    e["CUDA_VISIBLE_DEVICES"] = ""

    bin_a = discover_versioned_ptxas("13.0", explicit=ptxas_a, env=e, run_fn=run_fn)
    bin_b = discover_versioned_ptxas("13.1", explicit=ptxas_b, env=e, run_fn=run_fn)

    def _inconclusive(code: str, msg: str, tc_a: Mapping[str, Any] | None = None, tc_b: Mapping[str, Any] | None = None) -> dict[str, Any]:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        res_err: dict[str, Any] = {
            "schema": PTXAS_DIFF_SCHEMA,
            "ok": False,
            "verdict": VERDICT_INCONCLUSIVE,
            "exit_code": 2,
            "arch": norm_arch,
            "block_threads": block_threads,
            "dynamic_smem_bytes": dynamic_smem_bytes,
            "input_mode": "dual_toolchain",
            "input_path": str(src),
            "entry_filter": entry,
            "confirmed_runtime_spills": False,
            "evidence_level": "compiler_diagnostic_clue_only",
            "independent_confirmation_required": True,
            "confirmation_methods": list(CONFIRMATION_METHODS),
            "toolchain_a": {"label": label_a or "cuda-13.0", **dict(tc_a or {})},
            "toolchain_b": {"label": label_b or "cuda-13.1", **dict(tc_b or {})},
            "summary": {
                "kernels_total": 0,
                "kernels_matched": 0,
                "only_in_a": 0,
                "only_in_b": 0,
                "kernels_with_spill_clues": 0,
                "kernels_with_hidden_spill_clues": 0,
                "kernels_with_register_cliff_regressions": 0,
                "kernels_with_regressions": 0,
                "kernels_improved": 0,
            },
            "only_in_a": [],
            "only_in_b": [],
            "kernels": [],
            "spill_clues": [],
            "regressions": [],
            "findings": [{"severity": "ERROR", "code": code, "message": msg}],
            "elapsed_ms": elapsed_ms,
        }
        res_err["summary_text"] = format_ptxas_diff_report(res_err)
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res_err, indent=2) + "\n", encoding="utf-8")
        return res_err

    if not bin_a or not bin_b:
        missing = []
        if not bin_a:
            missing.append("ptxas_a (CUDA 13.0; pass --ptxas-13-0 or install /usr/local/cuda-13.0/bin/ptxas)")
        if not bin_b:
            missing.append("ptxas_b (CUDA 13.1; pass --ptxas-13-1 or install /usr/local/cuda-13.1/bin/ptxas)")
        return _inconclusive(
            "PTXAS_TOOLCHAIN_MISSING",
            f"Missing required ptxas binary: {'; '.join(missing)}. Alternatively pass --log-13-0 and --log-13-1.",
            tc_a={"path": bin_a},
            tc_b={"path": bin_b},
        )

    if not allow_same_binary and run_fn is None:
        try:
            if Path(bin_a).resolve() == Path(bin_b).resolve():
                return _inconclusive(
                    "IDENTICAL_PTXAS_BINARY",
                    f"Both --ptxas-a and --ptxas-b resolve to the exact same binary ({Path(bin_a).resolve()}). "
                    "Provide two distinct ptxas toolchains or verbose logs.",
                    tc_a={"path": bin_a},
                    tc_b={"path": bin_b},
                )
        except OSError:
            pass

    prov_a = probe_ptxas_version(bin_a, env=e, run_fn=run_fn)
    prov_b = probe_ptxas_version(bin_b, env=e, run_fn=run_fn)
    eff_label_a = label_a or (f"cuda-{prov_a['cuda_release']}" if prov_a.get("cuda_release") else "ptxas-a")
    eff_label_b = label_b or (f"cuda-{prov_b['cuda_release']}" if prov_b.get("cuda_release") else "ptxas-b")

    exec_cmd = run_fn if run_fn is not None else (lambda cmd: _default_run(cmd, env=e, timeout_s=60.0))

    with tempfile.TemporaryDirectory(prefix="cuda_xray_ptxas_diff_") as td:
        td_p = Path(td)
        ptx_target = src
        if suffix == ".cu":
            nvcc_bin = discover_cuda_tool("nvcc", env=e)
            if not nvcc_bin and run_fn is None:
                return _inconclusive(
                    "NVCC_NOT_FOUND",
                    "nvcc not found on PATH or standard CUDA bin dirs; cannot compile .cu to .ptx for dual-ptxas diff.",
                    tc_a=prov_a,
                    tc_b=prov_b,
                )
            ptx_out = td_p / f"{src.stem}.ptx"
            nvcc_cmd = [
                nvcc_bin or "nvcc",
                "-O3",
                "-ptx",
                *nvcc_arch_flags(norm_arch, for_compile_and_link=False),
                *[f"-I{d}" for d in include_dirs],
                *[f"-D{d}" for d in defines],
                *[str(f) for f in nvcc_flags],
                "-o",
                str(ptx_out),
                str(src),
            ]
            rc_n, out_n, err_n = exec_cmd(nvcc_cmd)
            if rc_n != 0:
                return _inconclusive(
                    "NVCC_PTX_COMPILE_FAILED",
                    f"nvcc -ptx failed (rc={rc_n}): {(err_n or out_n).strip()[:400]}",
                    tc_a=prov_a,
                    tc_b=prov_b,
                )
            ptx_target = ptx_out

        cubin_a = td_p / "out_a.cubin"
        cubin_b = td_p / "out_b.cubin"
        extra_flags = [str(f) for f in ptxas_flags]
        cmd_a = [str(bin_a), "-v", f"-arch={norm_arch}", *extra_flags, str(ptx_target), "-o", str(cubin_a)]
        cmd_b = [str(bin_b), "-v", f"-arch={norm_arch}", *extra_flags, str(ptx_target), "-o", str(cubin_b)]

        rc_a, out_a, err_a = exec_cmd(cmd_a)
        if rc_a != 0:
            return _inconclusive(
                "PTXAS_A_FAILED",
                f"{eff_label_a} ptxas assembly failed (rc={rc_a}): {(err_a or out_a).strip()[:400]}",
                tc_a=prov_a,
                tc_b=prov_b,
            )
        rc_b, out_b, err_b = exec_cmd(cmd_b)
        if rc_b != 0:
            return _inconclusive(
                "PTXAS_B_FAILED",
                f"{eff_label_b} ptxas assembly failed (rc={rc_b}): {(err_b or out_b).strip()[:400]}",
                tc_a=prov_a,
                tc_b=prov_b,
            )

        log_a = (err_a or "") + "\n" + (out_a or "")
        log_b = (err_b or "") + "\n" + (out_b or "")
        res = diff_ptxas_logs(
            log_a,
            log_b,
            arch=norm_arch,
            label_a=eff_label_a,
            label_b=eff_label_b,
            block_threads=block_threads,
            dynamic_smem_bytes=dynamic_smem_bytes,
            entry=entry,
            toolchain_a=prov_a,
            toolchain_b=prov_b,
            input_path=str(src),
            input_mode="dual_toolchain",
            out_path=out_path,
        )
        res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res


def _fmt_delta(a: int, b: int) -> str:
    d = b - a
    if d == 0:
        return f"{a}"
    sign = "+" if d > 0 else ""
    return f"{a}->{b}({sign}{d})"


def format_ptxas_diff_report(res: Mapping[str, Any]) -> str:
    """Format a compact 7-bit ASCII human-readable report for dual-ptxas diff."""
    verdict = str(res.get("verdict") or VERDICT_INCONCLUSIVE)
    tc_a = res.get("toolchain_a") or {}
    tc_b = res.get("toolchain_b") or {}
    lbl_a = str(tc_a.get("label") or "ptxas-a")
    lbl_b = str(tc_b.get("label") or "ptxas-b")
    ver_a = tc_a.get("cuda_version") or tc_a.get("cuda_release") or "log"
    ver_b = tc_b.get("cuda_version") or tc_b.get("cuda_release") or "log"
    s = res.get("summary") or {}

    lines = [
        f"=== CUDA X-Ray Dual-ptxas Diff: {verdict} ({res.get('elapsed_ms', 0):.1f} ms) ===",
        (
            f"Arch: {res.get('arch')} | Block: {res.get('block_threads')} threads | "
            f"A={lbl_a} ({ver_a}) vs B={lbl_b} ({ver_b})"
        ),
        (
            f"Kernels: {s.get('kernels_matched', 0)} matched, "
            f"{s.get('only_in_a', 0)} only-in-A, {s.get('only_in_b', 0)} only-in-B | "
            f"spill clues={s.get('kernels_with_spill_clues', 0)} "
            f"(hidden-in-B={s.get('kernels_with_hidden_spill_clues', 0)}) | "
            f"cliff regressions={s.get('kernels_with_register_cliff_regressions', 0)}"
        ),
    ]
    if res.get("spill_clues"):
        lines.append(
            "NOTE: Spill/lmem/stack diffs are UNCONFIRMED compiler diagnostic clues only "
            "(confirmed_runtime_spills=false). Verify independently via SASS (LDL/STL) or ncu."
        )

    kernels = res.get("kernels") or []
    if kernels:
        lines.append(
            "Per-Kernel Diff (regs | occ% | smem B | cmem B | stack B | lmem B | spill st/ld B | status):"
        )
        for k in kernels:
            sname = str(k.get("short_name") or k.get("kernel"))
            status = str(k.get("status") or "")
            ka = k.get("a")
            kb = k.get("b")
            if ka is None or kb is None:
                lines.append(f"  - {sname} | {status}")
                continue
            occ_a = (ka.get("occupancy") or {}).get("theoretical_occupancy_pct")
            occ_b = (kb.get("occupancy") or {}).get("theoretical_occupancy_pct")
            cliff_tag = " [CLIFF!]" if k.get("register_cliff_crossed") else (
                " [CLIFF+]" if k.get("register_cliff_improved") else ""
            )
            occ_str = (
                f"{occ_a}%->{occ_b}%{cliff_tag}"
                if occ_a != occ_b
                else f"{occ_b}%{cliff_tag}"
            )
            sp_str = (
                f"{ka['spill_stores']}/{ka['spill_loads']}->{kb['spill_stores']}/{kb['spill_loads']}"
                if (ka["spill_stores"] != kb["spill_stores"] or ka["spill_loads"] != kb["spill_loads"])
                else f"{kb['spill_stores']}/{kb['spill_loads']}"
            )
            lines.append(
                f"  - {sname} | regs {_fmt_delta(ka['registers'], kb['registers'])} | "
                f"occ {occ_str} | smem {_fmt_delta(ka['smem_bytes'], kb['smem_bytes'])} | "
                f"cmem {_fmt_delta(ka['cmem_bytes'], kb['cmem_bytes'])} | "
                f"stack {_fmt_delta(ka['stack_bytes'], kb['stack_bytes'])} | "
                f"lmem {_fmt_delta(ka['local_mem_bytes'], kb['local_mem_bytes'])} | "
                f"spills {sp_str} | {status}"
            )

    for f in (res.get("findings") or [])[:15]:
        lines.append(f"[{f.get('severity', 'INFO')}] {f.get('code')}: {f.get('message')}")
    return "\n".join(lines)
