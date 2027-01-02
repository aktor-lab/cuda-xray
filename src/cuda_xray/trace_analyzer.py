"""Hotspot-to-source bridge (`cuda-xray analyze-trace`) linking Nsight traces to `.cu`/`.ptx`/`.cubin` analysis and dossiers.

Ingests an existing `cuda-xray-profile/1` JSON file, an Nsight Systems `.sqlite` export, or an Nsight Systems
`cuda_gpu_trace` CSV export, ranks the top-N CUDA kernel hotspots by GPU exclusive time/share, searches an
optional `source_root` for matching `.cu`, `.ptx`, and `.cubin` artifacts using lossless symbol-base extraction,
and emits ready-to-run `cuda-xray analyze` and `cuda-xray dossier` commands.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
from typing import Any, Sequence

from .analyzer import demangle_short_name
from .chip_profiles import ChipProfile, base_arch, normalize_arch, resolve_chip_profile
from .dossier import extract_kernel_source, extract_unqualified_kernel_base
from .pdl_audit import (
    PDL_AUDIT_SCHEMA,
    VERDICT_INCONCLUSIVE as PDL_VERDICT_INCONCLUSIVE,
    VERDICT_OVERLAPPED as PDL_VERDICT_OVERLAPPED,
    VERDICT_SERIALIZED as PDL_VERDICT_SERIALIZED,
    audit_pdl_overlap,
    audit_pdl_records,
    format_pdl_audit_report,
)
from .profiler import parse_nsys_sqlite, parse_nsys_timeline, read_text_maybe_gz

SCHEMA = "cuda-xray-trace-analysis/1"

_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    "CMakeFiles",
})

_PTX_ENTRY_RE = re.compile(r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_$.]+)\b")


def _shell_join(argv: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(tok)) for tok in argv)


def _index_source_root(source_root: Path) -> dict[str, list[Path]]:
    """Collect candidate `.cu`, `.cuh`, `.ptx`, and `.cubin` files under `source_root` deterministically."""
    buckets: dict[str, list[Path]] = {"cu": [], "ptx": [], "cubin": []}
    if not source_root.exists():
        return buckets
    if source_root.is_file():
        suf = source_root.suffix.lower()
        if suf in (".cu", ".cuh"):
            buckets["cu"].append(source_root)
        elif suf == ".ptx":
            buckets["ptx"].append(source_root)
        elif suf == ".cubin":
            buckets["cubin"].append(source_root)
        return buckets

    for p in sorted(source_root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in _SKIP_DIRS for part in p.relative_to(source_root).parts[:-1]):
            continue
        suf = p.suffix.lower()
        if suf in (".cu", ".cuh"):
            buckets["cu"].append(p)
        elif suf == ".ptx":
            buckets["ptx"].append(p)
        elif suf == ".cubin":
            buckets["cubin"].append(p)
    return buckets


def _find_source_matches(
    *,
    kernel_name: str,
    mangled_name: str | None,
    base_name: str,
    indexed: dict[str, list[Path]],
    cu_text_cache: dict[Path, str],
    ptx_entries_cache: dict[Path, list[tuple[int, str]]],
    cubin_bytes_cache: dict[Path, bytes],
) -> dict[str, Any]:
    """Locate matching `.cu` definitions, `.ptx` `.entry` symbols, and `.cubin` symbol hits for one kernel."""
    cu_matches: list[dict[str, Any]] = []
    ptx_matches: list[dict[str, Any]] = []
    cubin_matches: list[dict[str, Any]] = []

    base_rx = re.compile(rf"\b{re.escape(base_name)}\b") if base_name else None

    # 1. Search `.cu` / `.cuh` files using the fixed `extract_kernel_source` (prefers `__global__`)
    for cu_path in indexed.get("cu") or []:
        text = cu_text_cache.get(cu_path)
        if text is None:
            try:
                text = cu_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            cu_text_cache[cu_path] = text
        if not base_name or base_name not in text:
            continue
        ext = extract_kernel_source(cu_path, kernel_name)
        if ext.get("found"):
            cu_matches.append({
                "path": str(cu_path),
                "start_line": ext["start_line"],
                "end_line": ext["end_line"],
                "is_global_kernel": bool(ext.get("is_global_kernel", False)),
                "base_name": ext.get("base_name", base_name),
            })
    cu_matches.sort(key=lambda m: (not m["is_global_kernel"], m["path"], m["start_line"]))

    # 2. Search `.ptx` files for matching `.entry` symbols
    for ptx_path in indexed.get("ptx") or []:
        entries = ptx_entries_cache.get(ptx_path)
        if entries is None:
            entries = []
            try:
                for line_no, ln in enumerate(ptx_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                    m = _PTX_ENTRY_RE.match(ln)
                    if m:
                        entries.append((line_no, m.group(1)))
            except OSError:
                entries = []
            ptx_entries_cache[ptx_path] = entries
        for line_no, sym in entries:
            exact = bool(mangled_name and sym == mangled_name) or (sym == kernel_name)
            sym_base = extract_unqualified_kernel_base(sym)
            matched = exact or (bool(base_name) and (sym_base == base_name or (base_rx is not None and bool(base_rx.search(sym)))))
            if matched:
                ptx_matches.append({
                    "path": str(ptx_path),
                    "line": line_no,
                    "entry_symbol": sym,
                    "exact_match": exact,
                })
                break
    ptx_matches.sort(key=lambda m: (not m["exact_match"], m["path"]))

    # 3. Search `.cubin` files offline via embedded ELF symbol table bytes
    mangled_b = mangled_name.encode("utf-8", errors="ignore") if mangled_name else None
    kernel_b = kernel_name.encode("utf-8", errors="ignore") if kernel_name else None
    base_b = base_name.encode("utf-8", errors="ignore") if base_name else None
    for cubin_path in indexed.get("cubin") or []:
        raw = cubin_bytes_cache.get(cubin_path)
        if raw is None:
            try:
                raw = cubin_path.read_bytes()
            except OSError:
                raw = b""
            cubin_bytes_cache[cubin_path] = raw
        if not raw:
            continue
        exact_hit = bool(mangled_b and mangled_b in raw) or bool(kernel_b and kernel_b in raw)
        base_hit = bool(base_b and len(base_b) >= 3 and base_b in raw)
        if exact_hit or base_hit:
            cubin_matches.append({
                "path": str(cubin_path),
                "exact_match": exact_hit,
            })
    cubin_matches.sort(key=lambda m: (not m["exact_match"], m["path"]))

    preferred_analyze_target: str | None = None
    if cu_matches:
        preferred_analyze_target = cu_matches[0]["path"]
    elif cubin_matches:
        preferred_analyze_target = cubin_matches[0]["path"]
    elif ptx_matches:
        preferred_analyze_target = ptx_matches[0]["path"]

    return {
        "matched": bool(cu_matches or ptx_matches or cubin_matches),
        "cu_files": cu_matches,
        "ptx_files": ptx_matches,
        "cubin_files": cubin_matches,
        "preferred_source_cu": cu_matches[0]["path"] if cu_matches else None,
        "preferred_analyze_target": preferred_analyze_target,
    }


def analyze_trace(
    *,
    profile_json_path: Path | str | None = None,
    nsys_sqlite_path: Path | str | None = None,
    nsys_csv_path: Path | str | None = None,
    source_root: Path | str | None = None,
    top_n: int = 10,
    min_share_pct: float = 0.0,
    arch: str | None = None,
    chip: str | None = None,
    world_model_path: Path | str | None = None,
    app_wall_ms: float | None = None,
    app_wall_receipt_path: Path | str | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Rank top-N CUDA kernel hotspots from a profile/trace, map them to local `.cu`/`.ptx`/`.cubin` files, and emit next-step commands."""
    supplied_inputs = [
        lbl
        for lbl, val in (
            ("profile_json_path", profile_json_path),
            ("nsys_sqlite_path", nsys_sqlite_path),
            ("nsys_csv_path", nsys_csv_path),
        )
        if val is not None
    ]
    if len(supplied_inputs) == 0:
        raise ValueError("analyze_trace requires one of profile_json_path, nsys_sqlite_path, or nsys_csv_path.")
    if len(supplied_inputs) > 1:
        raise ValueError(
            f"analyze_trace accepts only one trace input at a time, got {', '.join(supplied_inputs)}."
        )
    if nsys_csv_path is not None and (app_wall_ms is not None or app_wall_receipt_path is not None):
        raise ValueError(
            "--app-wall-ms and --app-wall-receipt require --nsys-sqlite (not --nsys-csv)."
        )
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise ValueError(f"top_n must be a positive integer, got {top_n!r}")

    profile_obj: dict[str, Any] | None = None
    timeline: dict[str, Any] | None = None
    ncu_by_kernel: dict[str, dict[str, Any]] = {}
    input_kind = ""
    input_path_str = ""

    if profile_json_path is not None:
        p = Path(profile_json_path)
        if not p.is_file():
            raise ValueError(f"Profile JSON file not found: {p}")
        profile_obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(profile_obj, dict):
            raise ValueError(f"Profile JSON {p} must be a JSON object")
        input_kind = "profile_json"
        input_path_str = str(p)
        timeline = profile_obj.get("timeline") if isinstance(profile_obj.get("timeline"), dict) else None
        km = profile_obj.get("kernel_metrics")
        if isinstance(km, dict) and isinstance(km.get("kernels"), list):
            for krec in km["kernels"]:
                if isinstance(krec, dict) and krec.get("kernel"):
                    ncu_by_kernel.setdefault(str(krec["kernel"]), krec)
        if chip is None and isinstance(profile_obj.get("chip"), dict) and profile_obj["chip"].get("chip_id"):
            chip = str(profile_obj["chip"]["chip_id"])
    elif nsys_sqlite_path is not None:
        input_kind = "nsys_sqlite"
        input_path_str = str(Path(nsys_sqlite_path))
        app_wall_us = (float(app_wall_ms) * 1000.0) if app_wall_ms is not None else None
        timeline = parse_nsys_sqlite(
            nsys_sqlite_path,
            top_n=max(top_n, 100),
            app_wall_us=app_wall_us,
            app_wall_receipt=app_wall_receipt_path,
        )
    else:
        assert nsys_csv_path is not None
        input_kind = "nsys_csv"
        input_path_str = str(Path(nsys_csv_path))
        timeline = parse_nsys_timeline(read_text_maybe_gz(nsys_csv_path), top_n=max(top_n, 100))

    chip_prof: ChipProfile | None = resolve_chip_profile(chip) if chip else None
    if arch is None:
        norm_arch = normalize_arch(chip_prof.arch) if chip_prof is not None else normalize_arch("sm_120a")
    else:
        norm_arch = normalize_arch(arch)
        if chip_prof is not None and base_arch(norm_arch) != base_arch(chip_prof.arch):
            raise ValueError(
                f"Conflicting chip and arch: chip {chip_prof.chip_id!r} ({chip_prof.display_name}) "
                f"has architecture {chip_prof.arch!r}, which disagrees with explicit arch {norm_arch!r}."
            )

    raw_rows: list[dict[str, Any]] = []
    if isinstance(timeline, dict) and timeline.get("ok") is not False and isinstance(timeline.get("top_kernels"), list):
        raw_rows = [r for r in timeline["top_kernels"] if isinstance(r, dict)]
    elif profile_obj is not None:
        km = profile_obj.get("kernel_metrics")
        if isinstance(km, dict) and km.get("ok") is not False and isinstance(km.get("kernels"), list):
            # Fallback to NCU rows when profile JSON has NCU metrics without timeline
            for krec in km["kernels"]:
                if isinstance(krec, dict) and krec.get("kernel"):
                    raw_rows.append({
                        "kernel": krec["kernel"],
                        "short_name": krec.get("short_name") or demangle_short_name(str(krec["kernel"])),
                        "calls": 1,
                        "total_us": krec.get("duration_us"),
                        "exclusive_us": krec.get("duration_us"),
                        "exclusive_share_pct": None,
                        "gpu_span_share_pct": None,
                        "app_e2e_share_pct": None,
                    })

    if not raw_rows:
        out_empty: dict[str, Any] = {
            "schema": SCHEMA,
            "ok": False,
            "error": (
                (timeline.get("error") if isinstance(timeline, dict) else None)
                or "No CUDA kernel hotspots found in supplied trace/profile."
            ),
            "input_kind": input_kind,
            "input_path": input_path_str,
            "arch": norm_arch,
            "chip": chip_prof.chip_id if chip_prof else None,
            "source_root": str(Path(source_root)) if source_root is not None else None,
            "hotspots": [],
        }
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(out_empty, indent=2) + "\n", encoding="utf-8")
        return out_empty

    # Sort deterministically by exclusive GPU time (falling back to total_us, then calls)
    def _rank_key(r: dict[str, Any]) -> tuple[float, float, int, str]:
        excl = float(r.get("exclusive_us") or 0.0)
        tot = float(r.get("total_us") or 0.0)
        calls = int(r.get("calls") or 0)
        return (excl, tot, calls, str(r.get("kernel") or ""))

    ordered_rows = sorted(raw_rows, key=_rank_key, reverse=True)

    whole_app_e2e = bool(isinstance(timeline, dict) and timeline.get("whole_application_e2e_established"))
    gpu_span_est = bool(isinstance(timeline, dict) and timeline.get("gpu_trace_span_established"))
    if whole_app_e2e:
        share_scope = "application_e2e"
    elif gpu_span_est:
        share_scope = "gpu_trace_span_diagnostic_only"
    else:
        share_scope = "unmeasured"

    indexed_files: dict[str, list[Path]] = {"cu": [], "ptx": [], "cubin": []}
    if source_root is not None:
        indexed_files = _index_source_root(Path(source_root))
    cu_text_cache: dict[Path, str] = {}
    ptx_entries_cache: dict[Path, list[tuple[int, str]]] = {}
    cubin_bytes_cache: dict[Path, bytes] = {}

    eff_wm = str(world_model_path) if world_model_path is not None else "world_model.json"
    hotspots: list[dict[str, Any]] = []
    for row in ordered_rows:
        gpu_share = row.get("gpu_span_share_pct")
        if gpu_share is None:
            gpu_share = row.get("exclusive_share_pct")
        app_share = row.get("app_e2e_share_pct")
        eff_share = app_share if app_share is not None else gpu_share
        if eff_share is not None and float(eff_share) < float(min_share_pct):
            continue

        kname = str(row.get("kernel") or "").strip()
        if not kname:
            continue
        mangled = str(row.get("mangled_name") or "").strip() or (kname if kname.startswith("_Z") else None)
        demangled = str(row.get("demangled_name") or "").strip() or None
        short_name = str(row.get("short_name") or "").strip() or demangle_short_name(kname)
        base_name = extract_unqualified_kernel_base(demangled or kname)

        src_matches = _find_source_matches(
            kernel_name=demangled or kname,
            mangled_name=mangled,
            base_name=base_name,
            indexed=indexed_files,
            cu_text_cache=cu_text_cache,
            ptx_entries_cache=ptx_entries_cache,
            cubin_bytes_cache=cubin_bytes_cache,
        )

        analyze_target = src_matches["preferred_analyze_target"] or "<path/to/kernel.cu>"
        analyze_argv = [
            "cuda-xray",
            "analyze",
            analyze_target,
            "--arch",
            norm_arch,
            "--kernel",
            base_name or short_name or kname,
        ]

        dossier_argv = [
            "cuda-xray",
            "dossier",
            "--kernel",
            kname,
            "--arch",
            norm_arch,
        ]
        if chip_prof is not None:
            dossier_argv.extend(["--chip", chip_prof.chip_id])
        if profile_json_path is not None:
            dossier_argv.extend(["--profile-json", str(profile_json_path)])
        if src_matches["preferred_source_cu"]:
            dossier_argv.extend(["--source", src_matches["preferred_source_cu"]])
        dossier_argv.extend(["--world-model", eff_wm])

        km_rec = ncu_by_kernel.get(kname)
        hotspot_entry: dict[str, Any] = {
            "rank": len(hotspots) + 1,
            "kernel": kname,
            "mangled_name": mangled,
            "demangled_name": demangled,
            "short_name": short_name,
            "base_name": base_name,
            "calls": int(row.get("calls") or 0),
            "exclusive_us": row.get("exclusive_us"),
            "total_us": row.get("total_us"),
            "gpu_span_share_pct": round(float(gpu_share), 4) if gpu_share is not None else None,
            "app_e2e_share_pct": round(float(app_share), 4) if app_share is not None else None,
            "share_scope": share_scope,
            "ncu_summary": (
                {
                    "sol_bw_pct": km_rec.get("sol_bw_pct"),
                    "sol_memory_pct": km_rec.get("sol_memory_pct"),
                    "sol_compute_pct": km_rec.get("sol_compute_pct"),
                    "achieved_occupancy_pct": km_rec.get("achieved_occupancy_pct"),
                }
                if km_rec is not None
                else None
            ),
            "source_matches": src_matches,
            "analyze_argv": analyze_argv,
            "analyze_cmd": _shell_join(analyze_argv),
            "dossier_argv": dossier_argv,
            "dossier_cmd": _shell_join(dossier_argv),
        }
        hotspots.append(hotspot_entry)
        if len(hotspots) >= top_n:
            break

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": True,
        "input_kind": input_kind,
        "input_path": input_path_str,
        "arch": norm_arch,
        "chip": chip_prof.chip_id if chip_prof else None,
        "source_root": str(Path(source_root)) if source_root is not None else None,
        "indexed_files_count": {k: len(v) for k, v in indexed_files.items()},
        "share_scope": share_scope,
        "whole_application_e2e_established": whole_app_e2e,
        "gpu_trace_span_established": gpu_span_est,
        "total_kernel_time_us": timeline.get("total_kernel_time_us") if isinstance(timeline, dict) else None,
        "wall_span_us": timeline.get("wall_span_us") if isinstance(timeline, dict) else None,
        "app_wall_us": timeline.get("app_wall_us") if isinstance(timeline, dict) else None,
        "host_gap_pct": timeline.get("host_gap_pct") if isinstance(timeline, dict) else None,
        "hotspot_count": len(hotspots),
        "matched_hotspot_count": sum(1 for h in hotspots if h["source_matches"]["matched"]),
        "hotspots": hotspots,
    }
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
