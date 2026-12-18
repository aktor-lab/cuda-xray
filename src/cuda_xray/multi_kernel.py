"""Multi-kernel parallel authoring (`split-plan`) and 1-pass `nsys` attribution (`attribute-nsys`).

1. `cuda-xray split-plan`:
   Takes ranked bottleneck kernels from `cuda-xray next` JSON (or directly from an
   `nsys` `.sqlite` trace), resolves source translation units (`.cu`/`.cuh` files or
   NVCC anonymous-namespace TU hints), flags shared-TU collisions so two workers never
   edit the same `.cu` file concurrently, and emits ready-to-dispatch orthogonal
   single-kernel worker slices (`<50K` context budget, `15-20 min` target, standalone
   `bench-kernel` exit criteria, explicit file ownership).

2. `cuda-xray attribute-nsys`:
   Parses baseline and merged `nsys` `.sqlite` traces (with Blackwell PDL-corrected
   critical-path accounting and C++ template grouping), attributes exact per-kernel
   `us/round` and `ms` deltas from ONE merged build/capture, separately tracks deltas on
   untouched neighbor kernels (`unexplained_delta_pct`), flags spillover/interactions
   (e.g., L2 cache thrashing or Blackwell `pdl_wait()` schedule shifts), and recommends
   `cuda-xray ablate` to isolate the interacting pair.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Pure Python stdlib. Python 3.9+ compatible.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .agent_workflow import (
    _group_kernels_by_base_symbol,
    _load_trace_summary,
    run_next,
)
from .analyzer import demangle_short_name
from .chip_profiles import normalize_arch, resolve_chip_profile
from .dossier import extract_unqualified_kernel_base
from .trace_analyzer import _find_source_matches, _index_source_root

SPLIT_PLAN_SCHEMA = "cuda-xray-split-plan/1"
ATTRIBUTE_NSYS_SCHEMA = "cuda-xray-attribute-nsys/1"

_RE_ANON_NS_TU = re.compile(
    r"_GLOBAL__N__[0-9A-Fa-f]+_\d+_([A-Za-z0-9_]+)_(cu|cuh|cpp|cc|cxx)_[0-9A-Fa-f]+"
)


def _infer_tu_from_mangled(mangled: str | None) -> str | None:
    """Extract NVCC/GCC anonymous-namespace source TU hint (e.g. `attn_core.cu`) if present."""
    if not mangled:
        return None
    m = _RE_ANON_NS_TU.search(str(mangled))
    if not m:
        return None
    stem, ext = m.group(1), m.group(2)
    return f"{stem}.{ext}"


def _normalize_kernel_token(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return ""
    base = extract_unqualified_kernel_base(s)
    if base:
        return base.lower()
    return demangle_short_name(s).lower()


def _parse_kernel_list(raw: Sequence[str] | str | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [raw]
    else:
        items = list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        for part in str(item).split(","):
            tok = part.strip()
            if tok and tok not in seen:
                out.append(tok)
                seen.add(tok)
    return out


def _safe_slice_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", str(name or "kernel").strip()).strip("_")
    return slug[:48] or "kernel"


def _load_ranked_kernels_from_next_json(
    next_json_path: Path,
) -> tuple[list[dict[str, Any]], str | None, str, dict[str, Any]]:
    """Load ranked kernel rows from `cuda-xray next --json`, `analyze-trace`, or trace JSON."""
    if not next_json_path.is_file():
        raise FileNotFoundError(f"next JSON file not found: {next_json_path}")
    obj = json.loads(next_json_path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"next JSON must be a JSON object: {next_json_path}")

    chip = obj.get("chip")
    if isinstance(chip, dict):
        chip = chip.get("chip_id")
    arch = str(obj.get("arch") or "sm_120a")
    summary = obj.get("summary") if isinstance(obj.get("summary"), dict) else {}

    raw_rows: list[dict[str, Any]] = []
    if isinstance(obj.get("top_kernels"), list) and obj["top_kernels"]:
        raw_rows = [dict(r) for r in obj["top_kernels"] if isinstance(r, Mapping)]
    elif isinstance(obj.get("hotspots"), list) and obj["hotspots"]:
        raw_rows = [dict(r) for r in obj["hotspots"] if isinstance(r, Mapping)]
    elif isinstance(obj.get("kernels"), list) and obj["kernels"]:
        raw_rows = [dict(r) for r in obj["kernels"] if isinstance(r, Mapping)]
    elif isinstance(obj.get("bottleneck"), Mapping):
        raw_rows = [dict(obj["bottleneck"])]

    if not raw_rows:
        raise ValueError(f"No ranked kernels found in {next_json_path}")

    # Normalize fields across next / analyze-trace / generic kernel lists
    total_crit = sum(
        float(
            r.get("critical_path_us")
            if r.get("critical_path_us") is not None
            else (
                float(r["critical_path_ms"]) * 1000.0
                if r.get("critical_path_ms") is not None
                else float(r.get("exclusive_us") or r.get("total_us") or 0.0)
            )
        )
        for r in raw_rows
    )

    normalized: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows, start=1):
        kname = str(r.get("kernel") or r.get("short_name") or r.get("base_name") or f"kernel_{idx}").strip()
        base = str(r.get("base_name") or extract_unqualified_kernel_base(kname) or demangle_short_name(kname)).strip()
        short = str(r.get("short_name") or base or kname).strip()
        if r.get("critical_path_us") is not None:
            crit_us = float(r["critical_path_us"])
        elif r.get("critical_path_ms") is not None:
            crit_us = float(r["critical_path_ms"]) * 1000.0
        else:
            crit_us = float(r.get("exclusive_us") or r.get("total_us") or 0.0)
        if r.get("kernel_share_pct") is not None:
            share_pct = float(r["kernel_share_pct"])
        elif r.get("exclusive_share_pct") is not None:
            share_pct = float(r["exclusive_share_pct"])
        else:
            share_pct = (crit_us / total_crit * 100.0) if total_crit > 0.0 else 0.0
        calls = int(r.get("calls") or 1)
        avg_us = float(r.get("avg_us") or (crit_us / max(1, calls)))
        src_hint = r.get("mapped_source") or r.get("source_cu") or r.get("source_tu")
        if not src_hint and isinstance(r.get("source_match"), Mapping):
            src_hint = r["source_match"].get("preferred_source_cu")
        normalized.append({
            "rank": int(r.get("rank") or idx),
            "kernel": kname,
            "short_name": short,
            "base_name": base,
            "mangled_name": r.get("mangled_name"),
            "demangled_name": r.get("demangled_name"),
            "instantiation_count": int(r.get("instantiation_count") or 1),
            "calls": calls,
            "critical_path_us": round(crit_us, 3),
            "critical_path_ms": round(crit_us / 1000.0, 3),
            "kernel_share_pct": round(share_pct, 2),
            "avg_us": round(avg_us, 3),
            "mapped_source": str(src_hint) if src_hint else None,
            "registers_per_thread": r.get("registers_per_thread"),
            "local_mem_per_thread": int(r.get("local_mem_per_thread") or 0),
            "shared_mem_bytes": r.get("shared_mem_bytes"),
        })

    normalized.sort(
        key=lambda x: (x["critical_path_us"], x["kernel_share_pct"], -x["rank"]),
        reverse=True,
    )
    for i, row in enumerate(normalized, start=1):
        row["rank"] = i
    return normalized, (str(chip) if chip else None), arch, summary


def format_split_plan_summary(res: Mapping[str, Any]) -> str:
    """Format a compact human/agent-readable summary of orthogonal worker slices."""
    if not res.get("ok"):
        return f"=== CUDA X-Ray SPLIT-PLAN Error ===\n{res.get('error')}\n"
    slices = res.get("slices") or []
    collisions = res.get("shared_tu_collisions") or []
    lines = [
        "=== CUDA X-Ray SPLIT-PLAN (Orthogonal Multi-Kernel Slices) ===",
        (
            f"Input: {Path(str(res['input_path'])).name} | Arch: {res['arch']} | "
            f"Selected: {len(slices)}/{res['max_slices']} orthogonal slices "
            f"(coverage: {res['selected_share_pct']:.1f}% GPU kernel time)"
        ),
        (
            f"Worker Guardrails: <={res['context_budget_tokens']:,} tokens context | "
            f"{res['timeout_min']} min target | standalone bench-kernel >= +{res['min_standalone_gain_pct']:.0f}% win"
        ),
    ]
    for sl in slices:
        own = sl["file_ownership"]
        tu_label = own["primary_tu"] or "<unmapped: verify TU before edit>"
        lines.append(
            f"  [{sl['slice_id']}] #{sl['rank']} {sl['short_name']} "
            f"({sl['kernel_share_pct']:.1f}%, {sl['critical_path_ms']:.2f} ms) -> TU: {tu_label}"
        )
    if collisions:
        lines.append(f"Shared-TU Collisions Flagged ({len(collisions)} — serialized to prevent merge conflicts):")
        for col in collisions:
            lines.append(
                f"  [!] {col['conflicting_kernel']} (#{col['conflicting_rank']}, {col['conflicting_share_pct']:.1f}%) "
                f"collides with {col['owner_kernel']} on `{col['shared_tu']}` -> {col['resolution']}"
            )
    else:
        lines.append("Shared-TU Collisions: 0 (all selected slices own disjoint translation units)")
    return "\n".join(lines)


def build_split_plan(
    *,
    next_json_path: str | Path | None = None,
    sqlite_path: str | Path | None = None,
    src_dir: str | Path | None = None,
    chip: str | None = None,
    arch: str | None = None,
    max_slices: int = 5,
    context_budget_tokens: int = 50000,
    timeout_min: int = 15,
    min_share_pct: float = 0.0,
    min_standalone_gain_pct: float = 10.0,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Plan orthogonal parallel single-kernel worker slices with shared-TU collision detection."""
    if bool(next_json_path) == bool(sqlite_path):
        raise ValueError("Provide exactly one of --next-json <path> or --sqlite <nsys.sqlite>.")
    if max_slices <= 0:
        raise ValueError(f"max_slices must be positive, got {max_slices}")
    if context_budget_tokens <= 0:
        raise ValueError(f"context_budget_tokens must be positive, got {context_budget_tokens}")
    if timeout_min <= 0:
        raise ValueError(f"timeout_min must be positive, got {timeout_min}")

    input_kind: str
    input_path_str: str
    eff_chip: str | None = chip
    eff_arch: str

    if sqlite_path is not None:
        sq = Path(sqlite_path)
        if not sq.is_file():
            raise FileNotFoundError(f"nsys SQLite file not found: {sq}")
        nxt = run_next(sq, chip=chip, src_dir=src_dir, top_n=max(max_slices * 4, 25))
        if not nxt.get("ok"):
            return {
                "schema": SPLIT_PLAN_SCHEMA,
                "ok": False,
                "error": nxt.get("error") or f"Failed to analyze {sq}",
                "input_kind": "nsys_sqlite",
                "input_path": str(sq),
                "exit_code": 1,
            }
        input_kind = "nsys_sqlite"
        input_path_str = str(sq)
        eff_chip = eff_chip or nxt.get("chip")
        eff_arch = normalize_arch(arch or nxt.get("arch") or "sm_120a")
        ranked = [dict(k) for k in (nxt.get("top_kernels") or [])]
        trace_summary = nxt.get("summary") or {}
    else:
        assert next_json_path is not None
        nj = Path(next_json_path)
        ranked, json_chip, json_arch, trace_summary = _load_ranked_kernels_from_next_json(nj)
        input_kind = "next_json"
        input_path_str = str(nj)
        eff_chip = eff_chip or json_chip
        if arch:
            eff_arch = normalize_arch(arch)
        elif eff_chip:
            eff_arch = normalize_arch(resolve_chip_profile(eff_chip).arch)
        else:
            eff_arch = normalize_arch(json_arch or "sm_120a")

    indexed_src = _index_source_root(Path(src_dir)) if src_dir is not None else None
    cu_text_cache: dict[Path, str] = {}
    ptx_entries_cache: dict[Path, list[tuple[int, str]]] = {}
    cubin_bytes_cache: dict[Path, bytes] = {}

    slices: list[dict[str, Any]] = []
    shared_tu_collisions: list[dict[str, Any]] = []
    skipped_kernels: list[dict[str, Any]] = []
    owned_bases: set[str] = set()
    owned_tus: dict[str, dict[str, str]] = {}

    for k in ranked:
        short_name = str(k.get("short_name") or k.get("base_name") or k.get("kernel") or "").strip()
        base_name = str(k.get("base_name") or extract_unqualified_kernel_base(short_name) or short_name).strip()
        base_key = base_name.lower()
        share_pct = float(k.get("kernel_share_pct") or 0.0)
        rank = int(k.get("rank") or (len(slices) + len(shared_tu_collisions) + len(skipped_kernels) + 1))

        if base_key in owned_bases:
            skipped_kernels.append({
                "rank": rank,
                "short_name": short_name,
                "reason": "duplicate_base_symbol",
            })
            continue

        if share_pct < float(min_share_pct) and len(slices) > 0:
            skipped_kernels.append({
                "rank": rank,
                "short_name": short_name,
                "kernel_share_pct": share_pct,
                "reason": f"below_min_share_pct ({share_pct:.2f}% < {min_share_pct:.2f}%)",
            })
            continue

        # Resolve source translation unit (`.cu`/`.cuh`) via source_root, existing mapped_source, or mangled TU hint
        primary_tu: str | None = None
        tu_source: str = "unmapped"
        matched_cu_files: list[dict[str, Any]] = []

        if indexed_src is not None:
            sm = _find_source_matches(
                kernel_name=str(k.get("demangled_name") or k.get("kernel") or short_name),
                mangled_name=k.get("mangled_name"),
                base_name=base_name,
                indexed=indexed_src,
                cu_text_cache=cu_text_cache,
                ptx_entries_cache=ptx_entries_cache,
                cubin_bytes_cache=cubin_bytes_cache,
            )
            matched_cu_files = list(sm.get("cu_files") or [])
            if sm.get("preferred_source_cu"):
                primary_tu = str(sm["preferred_source_cu"])
                tu_source = "source_root_match"
        if primary_tu is None and k.get("mapped_source"):
            primary_tu = str(k["mapped_source"])
            tu_source = "next_json_mapped_source"
        if primary_tu is None:
            inferred = _infer_tu_from_mangled(k.get("mangled_name") or k.get("kernel"))
            if inferred:
                primary_tu = inferred
                tu_source = "mangled_anon_namespace_hint"

        tu_key = str(Path(primary_tu).resolve()) if (primary_tu and Path(primary_tu).exists()) else (
            primary_tu.lower() if primary_tu else None
        )

        # Shared-TU collision check: NEVER assign two parallel workers to edit the same .cu file!
        if tu_key is not None and tu_key in owned_tus:
            owner = owned_tus[tu_key]
            shared_tu_collisions.append({
                "conflicting_kernel": short_name,
                "conflicting_base_name": base_name,
                "conflicting_rank": rank,
                "conflicting_share_pct": round(share_pct, 2),
                "owner_slice_id": owner["slice_id"],
                "owner_kernel": owner["kernel"],
                "shared_tu": primary_tu,
                "tu_resolution_source": tu_source,
                "reason": (
                    f"Kernel `{short_name}` shares translation unit `{primary_tu}` with "
                    f"`{owner['kernel']}` ({owner['slice_id']}); dispatching both in parallel would cause "
                    f"concurrent edits to the same .cu file."
                ),
                "resolution": "serialize_after_owner_or_merge_into_owner_slice",
            })
            continue

        if len(slices) >= max_slices:
            skipped_kernels.append({
                "rank": rank,
                "short_name": short_name,
                "kernel_share_pct": share_pct,
                "primary_tu": primary_tu,
                "reason": "max_slices_reached",
            })
            continue

        slice_idx = len(slices) + 1
        slug = _safe_slice_slug(short_name)
        slice_id = f"slice_{slice_idx}_{slug}"
        owned_bases.add(base_key)
        if tu_key is not None and primary_tu is not None:
            owned_tus[tu_key] = {"slice_id": slice_id, "kernel": short_name, "tu": primary_tu}

        owned_files = [primary_tu] if primary_tu else []
        tu_arg = primary_tu or f"<path/to/{slug}.cu>"
        scaffold_out = f"bench_{slug}_base.cu"
        cand_out = f"bench_{slug}_cand.cu"
        scaffold_cmd = f"cuda-xray bench-kernel --scaffold {base_name} --out {scaffold_out}"
        dev_check_cmd = (
            f'CUDA_VISIBLE_DEVICES="" cuda-xray dev-check {tu_arg} '
            f"--arch {eff_arch} --entry {base_name}"
        )
        bench_cmd = (
            f"cuda-xray bench-kernel --baseline {scaffold_out} --candidate {cand_out} "
            f"--arch {eff_arch} --entry {base_name} --min-gain-pct {min_standalone_gain_pct:.1f}"
        )

        crit_ms = round(
            float(
                k.get("critical_path_ms")
                if k.get("critical_path_ms") is not None
                else float(k.get("critical_path_us") or k.get("exclusive_us") or 0.0) / 1000.0
            ),
            3,
        )
        avg_us = round(float(k.get("avg_us") or 0.0), 3)
        calls = int(k.get("calls") or 0)

        slices.append({
            "slice_id": slice_id,
            "rank": rank,
            "kernel": str(k.get("kernel") or short_name),
            "short_name": short_name,
            "base_name": base_name,
            "instantiation_count": int(k.get("instantiation_count") or 1),
            "calls": calls,
            "critical_path_ms": crit_ms,
            "avg_us": avg_us,
            "kernel_share_pct": round(share_pct, 2),
            "file_ownership": {
                "primary_tu": primary_tu,
                "tu_resolution_source": tu_source,
                "owned_files": owned_files,
                "forbidden_files": [],  # populated below once all slices are chosen
                "ownership_verified": primary_tu is not None,
                "matched_cu_locations": matched_cu_files[:4],
            },
            "budget": {
                "context_budget_tokens": int(context_budget_tokens),
                "timeout_min": int(timeout_min),
                "max_inner_iterations": 10,
            },
            "exit_criteria": {
                "dev_check_verdict": "GO_TO_GPU",
                "min_standalone_gain_pct": float(min_standalone_gain_pct),
                "require_numeric_parity": True,
                "max_abs_tol": 1e-4,
                "no_edits_outside_owned_files": True,
            },
            "commands": {
                "scaffold": scaffold_cmd,
                "dev_check": dev_check_cmd,
                "bench_kernel": bench_cmd,
            },
            "worker_brief": (
                f"[{slice_id}] Optimize ONLY kernel `{short_name}` (#{rank}, {share_pct:.1f}% GPU kernel time, "
                f"{crit_ms:.2f} ms crit-path). File ownership: ONLY edit `{tu_arg}`. "
                f"Budget: <={context_budget_tokens:,} tokens, {timeout_min} min max. "
                f"Iterate in 10s standalone loop (`{bench_cmd}`); gate every edit with `{dev_check_cmd}`. "
                f"Return patch + receipt only if standalone gain >= +{min_standalone_gain_pct:.0f}% with parity PASS."
            ),
        })

    # Populate disjoint forbidden_files for every slice
    all_owned_by_slice = [
        (sl["slice_id"], set(sl["file_ownership"]["owned_files"]))
        for sl in slices
    ]
    for sl in slices:
        my_id = sl["slice_id"]
        forbidden = sorted(
            f
            for other_id, files in all_owned_by_slice
            if other_id != my_id
            for f in files
        )
        sl["file_ownership"]["forbidden_files"] = forbidden

    selected_share_pct = round(sum(sl["kernel_share_pct"] for sl in slices), 2)
    result: dict[str, Any] = {
        "schema": SPLIT_PLAN_SCHEMA,
        "ok": True,
        "input_kind": input_kind,
        "input_path": input_path_str,
        "chip": eff_chip,
        "arch": eff_arch,
        "max_slices": int(max_slices),
        "context_budget_tokens": int(context_budget_tokens),
        "timeout_min": int(timeout_min),
        "min_standalone_gain_pct": float(min_standalone_gain_pct),
        "slice_count": len(slices),
        "selected_share_pct": selected_share_pct,
        "collision_count": len(shared_tu_collisions),
        "disjoint_ownership_verified": all(
            sl["file_ownership"]["ownership_verified"] for sl in slices
        ) and len(slices) > 0,
        "trace_summary": trace_summary,
        "slices": slices,
        "shared_tu_collisions": shared_tu_collisions,
        "skipped_kernels": skipped_kernels,
        "exit_code": 0,
    }
    result["summary_text"] = format_split_plan_summary(result)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


# ---------------------------------------------------------------------------
# 2. `cuda-xray attribute-nsys`: 1-Pass Merged Attribution + Spillover Detector
# ---------------------------------------------------------------------------

def _matches_edited_kernel(
    kernel_row: Mapping[str, Any],
    edited_specs: Sequence[str],
) -> tuple[bool, str | None]:
    """Return `(True, matched_spec)` if kernel matches one of the declared edited kernels."""
    if not edited_specs:
        return False, None
    candidates = [
        str(kernel_row.get("base_name") or ""),
        str(kernel_row.get("short_name") or ""),
        str(kernel_row.get("kernel") or ""),
        str(kernel_row.get("demangled_name") or ""),
        str(kernel_row.get("mangled_name") or ""),
    ]
    cand_lower = [c.lower() for c in candidates if c]
    cand_norm = [_normalize_kernel_token(c) for c in candidates if c]

    for spec in edited_specs:
        s_low = spec.lower()
        s_norm = _normalize_kernel_token(spec)
        if s_low in cand_lower or (s_norm and s_norm in cand_norm):
            return True, spec
    # Unambiguous substring match fallback (only for tokens >= 4 chars)
    for spec in edited_specs:
        s_low = spec.lower()
        if len(s_low) >= 4 and any(s_low in c for c in cand_lower):
            return True, spec
    return False, None


def format_attribute_nsys_summary(res: Mapping[str, Any]) -> str:
    """Format a concise agent-readable summary for `cuda-xray attribute-nsys`."""
    if not res.get("ok"):
        return f"=== CUDA X-Ray ATTRIBUTE-NSYS Error ===\n{res.get('error')}\n"
    tot = res["totals"]
    sp = res["spillover"]
    lines = [
        "=== CUDA X-Ray ATTRIBUTE-NSYS (1-Pass Merged Attribution) ===",
        (
            f"Baseline: {Path(str(res['baseline_path'])).name} -> "
            f"Merged: {Path(str(res['merged_path'])).name}"
        ),
    ]
    win = res.get("window") if isinstance(res.get("window"), Mapping) else None
    if win:
        bw = win.get("baseline") if isinstance(win.get("baseline"), Mapping) else None
        mw = win.get("merged") if isinstance(win.get("merged"), Mapping) else None
        if (bw and bw.get("scoped")) or (mw and mw.get("scoped")):
            b_s = f"[{bw.get('start_ms')}..{bw.get('end_ms')} ms]" if bw else "n/a"
            m_s = f"[{mw.get('start_ms')}..{mw.get('end_ms')} ms]" if mw else "n/a"
            method = (mw or bw or {}).get("method", "scoped")
            lines.append(f"Window ({method}): baseline {b_s} | merged {m_s}")
    lines.extend([
        (
            f"Total GPU Kernel Time: {tot['baseline_ms']:.3f} ms -> {tot['merged_ms']:.3f} ms "
            f"({tot['delta_ms']:+.3f} ms, {tot['delta_pct']:+.2f}% | "
            f"{tot['delta_us_per_round']:+.2f} us/round)"
        ),
        (
            f"Attribution: edited={tot['edited_delta_us']:+.2f} us | "
            f"untouched={tot['untouched_delta_us']:+.2f} us "
            f"(unexplained_delta={sp['unexplained_delta_pct']:.2f}%, "
            f"threshold={sp['threshold_pct']:.2f}%)"
        ),
    ])
    skew_info = res.get("launch_count_skew") if isinstance(res.get("launch_count_skew"), Mapping) else None
    if skew_info and skew_info.get("detected"):
        lines.append(f"[WARN] LAUNCH_COUNT_SKEW: {skew_info['message']}")
    if sp["interaction_detected"]:
        reg_names = ", ".join(
            f"{k['short_name']} ({k['delta_pct']:+.1f}%, {k['delta_us']:+.1f} us)"
            for k in (sp["regressed_neighbors"] or sp["shifted_neighbors"])[:4]
        ) or "aggregate untouched shift"
        lines.append(f"[!] INTERACTION_DETECTED (Spillover): {reg_names}")
        lines.append(f"Diagnosis: {sp['diagnosis']}")
        if sp.get("recommended_command"):
            lines.append(f"Next Command: {sp['recommended_command']}")
    elif sp.get("skew_guarded"):
        lines.append(f"Spillover Check: GUARDED (launch-count skew {sp.get('launch_count_skew_pct', 0.0):.1f}% with default rounds=1)")
        lines.append(f"Diagnosis: {sp['diagnosis']}")
    else:
        lines.append("Spillover Check: CLEAN (untouched neighbor kernels within threshold)")
    return "\n".join(lines)


def attribute_nsys(
    *,
    baseline_sqlite: str | Path,
    merged_sqlite: str | Path,
    edited_kernels: Sequence[str] | str | None = None,
    spillover_threshold_pct: float = 2.0,
    rounds_baseline: int = 1,
    rounds_merged: int = 1,
    nvtx_range: str | None = None,
    after_kernel: str | None = None,
    min_ts_ms: float | None = None,
    max_ts_ms: float | None = None,
    decode_only: bool = False,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Attribute per-kernel deltas across baseline vs merged nsys SQLite traces and detect spillover."""
    base_p = Path(baseline_sqlite)
    merg_p = Path(merged_sqlite)
    if not base_p.is_file():
        raise FileNotFoundError(f"Baseline nsys SQLite not found: {base_p}")
    if not merg_p.is_file():
        raise FileNotFoundError(f"Merged nsys SQLite not found: {merg_p}")
    if rounds_baseline <= 0 or rounds_merged <= 0:
        raise ValueError("rounds_baseline and rounds_merged must be positive integers.")
    if spillover_threshold_pct < 0.0:
        raise ValueError("spillover_threshold_pct must be non-negative.")

    edited_list = _parse_kernel_list(edited_kernels)

    base_trace = _load_trace_summary(
        base_p,
        nvtx_range=nvtx_range,
        after_kernel=after_kernel,
        min_ts_ms=min_ts_ms,
        max_ts_ms=max_ts_ms,
        decode_only=decode_only,
    )
    merg_trace = _load_trace_summary(
        merg_p,
        nvtx_range=nvtx_range,
        after_kernel=after_kernel,
        min_ts_ms=min_ts_ms,
        max_ts_ms=max_ts_ms,
        decode_only=decode_only,
    )

    base_grouped = _group_kernels_by_base_symbol(base_trace.get("kernels") or [])
    merg_grouped = _group_kernels_by_base_symbol(merg_trace.get("kernels") or [])

    base_map: dict[str, dict[str, Any]] = {}
    for k in base_grouped:
        key = str(k.get("base_name") or k.get("short_name") or k.get("kernel") or "").strip()
        base_map[key] = k

    merg_map: dict[str, dict[str, Any]] = {}
    for k in merg_grouped:
        key = str(k.get("base_name") or k.get("short_name") or k.get("kernel") or "").strip()
        merg_map[key] = k

    all_keys = sorted(set(base_map.keys()) | set(merg_map.keys()))
    if not all_keys:
        return {
            "schema": ATTRIBUTE_NSYS_SCHEMA,
            "ok": False,
            "error": "No CUDA kernels found in baseline or merged nsys SQLite traces.",
            "baseline_path": str(base_p),
            "merged_path": str(merg_p),
            "exit_code": 1,
        }

    # First compute total baseline critical-path us (per round) for share denominators
    def _crit_us(rec: Mapping[str, Any] | None) -> float:
        if not rec:
            return 0.0
        val = rec.get("critical_path_us")
        if val is None:
            val = rec.get("exclusive_us")
        if val is None:
            val = rec.get("total_us")
        return float(val or 0.0)

    total_base_us = sum(_crit_us(base_map.get(k)) for k in all_keys)
    total_merg_us = sum(_crit_us(merg_map.get(k)) for k in all_keys)
    total_base_per_round = total_base_us / float(rounds_baseline)
    total_merg_per_round = total_merg_us / float(rounds_merged)
    total_delta_us = total_merg_us - total_base_us
    total_delta_per_round = total_merg_per_round - total_base_per_round

    kernel_rows: list[dict[str, Any]] = []
    edited_rows: list[dict[str, Any]] = []
    untouched_rows: list[dict[str, Any]] = []

    for key in all_keys:
        b = base_map.get(key)
        m = merg_map.get(key)
        ref = m or b or {}

        b_us = _crit_us(b)
        m_us = _crit_us(m)
        b_round = b_us / float(rounds_baseline)
        m_round = m_us / float(rounds_merged)
        d_us = m_us - b_us
        d_round = m_round - b_round

        b_raw = float((b or {}).get("total_us") or 0.0) / float(rounds_baseline)
        m_raw = float((m or {}).get("total_us") or 0.0) / float(rounds_merged)
        d_raw = m_raw - b_raw

        b_pdl = float((b or {}).get("pdl_wait_us") or 0.0) / float(rounds_baseline)
        m_pdl = float((m or {}).get("pdl_wait_us") or 0.0) / float(rounds_merged)
        d_pdl = m_pdl - b_pdl

        b_calls = int((b or {}).get("calls") or 0)
        m_calls = int((m or {}).get("calls") or 0)

        delta_pct = (d_round / b_round * 100.0) if b_round > 1e-9 else (100.0 if m_round > 1e-9 else 0.0)
        raw_delta_pct = (d_raw / b_raw * 100.0) if b_raw > 1e-9 else (100.0 if m_raw > 1e-9 else 0.0)
        pdl_shift_pct = (abs(d_pdl) / max(b_raw, b_round, 1e-9) * 100.0) if (b_raw > 1e-9 or b_round > 1e-9) else 0.0
        share_of_total_delta_pct = (
            (d_round / total_delta_per_round * 100.0) if abs(total_delta_per_round) > 1e-9 else 0.0
        )

        is_edited, matched_spec = _matches_edited_kernel(ref, edited_list)
        status = "new_in_merged" if b is None else ("removed" if m is None else "present_in_both")

        row = {
            "short_name": str(ref.get("short_name") or key),
            "base_name": str(ref.get("base_name") or key),
            "kernel": str(ref.get("kernel") or key),
            "edited": is_edited,
            "matched_edit_spec": matched_spec,
            "status": status,
            "baseline_calls": b_calls,
            "merged_calls": m_calls,
            "delta_calls": m_calls - b_calls,
            "baseline_us": round(b_us, 3),
            "merged_us": round(m_us, 3),
            "delta_us": round(d_us, 3),
            "baseline_ms": round(b_us / 1000.0, 4),
            "merged_ms": round(m_us / 1000.0, 4),
            "delta_ms": round(d_us / 1000.0, 4),
            "baseline_us_per_round": round(b_round, 3),
            "merged_us_per_round": round(m_round, 3),
            "delta_us_per_round": round(d_round, 3),
            "delta_pct": round(delta_pct, 2),
            "baseline_raw_us_per_round": round(b_raw, 3),
            "merged_raw_us_per_round": round(m_raw, 3),
            "delta_raw_us_per_round": round(d_raw, 3),
            "raw_delta_pct": round(raw_delta_pct, 2),
            "baseline_pdl_wait_us_per_round": round(b_pdl, 3),
            "merged_pdl_wait_us_per_round": round(m_pdl, 3),
            "delta_pdl_wait_us_per_round": round(d_pdl, 3),
            "pdl_shift_pct": round(pdl_shift_pct, 2),
            "share_of_total_delta_pct": round(share_of_total_delta_pct, 2),
        }
        kernel_rows.append(row)
        if is_edited:
            edited_rows.append(row)
        else:
            untouched_rows.append(row)

    kernel_rows.sort(key=lambda r: abs(r["delta_us_per_round"]), reverse=True)
    edited_rows.sort(key=lambda r: r["delta_us_per_round"])
    untouched_rows.sort(key=lambda r: abs(r["delta_us_per_round"]), reverse=True)

    edited_delta_us = sum(r["delta_us_per_round"] for r in edited_rows)
    untouched_delta_us = sum(r["delta_us_per_round"] for r in untouched_rows)
    untouched_abs_shift_us = sum(abs(r["delta_us_per_round"]) for r in untouched_rows)

    denom = max(total_base_per_round, 1e-9)
    unexplained_delta_pct = abs(untouched_delta_us) / denom * 100.0
    unexplained_signed_pct = untouched_delta_us / denom * 100.0
    unexplained_abs_shift_pct = untouched_abs_shift_us / denom * 100.0

    # Launch-count skew detection (catches comparing traces with different captured round counts under default rounds=1)
    base_total_launches = int(base_trace.get("total_launches") or sum(int(k.get("calls") or 0) for k in base_grouped))
    merg_total_launches = int(merg_trace.get("total_launches") or sum(int(k.get("calls") or 0) for k in merg_grouped))
    base_launches_per_round = base_total_launches / float(rounds_baseline)
    merg_launches_per_round = merg_total_launches / float(rounds_merged)
    launch_count_skew_pct = (
        abs(merg_launches_per_round - base_launches_per_round) / max(base_launches_per_round, 1.0) * 100.0
    )
    default_rounds_skew_detected = bool(
        rounds_baseline == 1
        and rounds_merged == 1
        and base_total_launches > 0
        and merg_total_launches > 0
        and launch_count_skew_pct > 10.0
    )
    est_round_ratio = round(merg_total_launches / max(base_total_launches, 1), 3)
    warnings_out: list[dict[str, Any]] = []
    launch_count_skew_info: dict[str, Any] = {
        "detected": default_rounds_skew_detected,
        "baseline_launches": base_total_launches,
        "merged_launches": merg_total_launches,
        "rounds_baseline": int(rounds_baseline),
        "rounds_merged": int(rounds_merged),
        "skew_pct": round(launch_count_skew_pct, 2),
        "estimated_round_ratio": est_round_ratio,
        "message": None,
    }
    if default_rounds_skew_detected:
        skew_msg = (
            f"Baseline ({base_total_launches:,} launches) and merged ({merg_total_launches:,} launches) differ by "
            f"{launch_count_skew_pct:.1f}% (>10%) while default rounds=1 is active (ratio={est_round_ratio:.3f}x). "
            "Faster binaries often complete more decode rounds inside a fixed capture window; "
            "pass --rounds-baseline <N> --rounds-merged <M> to normalize per-round attribution."
        )
        launch_count_skew_info["message"] = skew_msg
        warnings_out.append({
            "code": "LAUNCH_COUNT_SKEW",
            "severity": "WARNING",
            "message": skew_msg,
        })

    # Spillover / Interaction Detector on untouched kernels
    regressed_neighbors: list[dict[str, Any]] = []
    shifted_neighbors: list[dict[str, Any]] = []
    pdl_shifted_neighbors: list[dict[str, Any]] = []
    per_call_regressed_neighbors: list[dict[str, Any]] = []

    if edited_list:
        for r in untouched_rows:
            regressed_crit = r["delta_us_per_round"] > 0.0 and r["delta_pct"] > float(spillover_threshold_pct)
            regressed_raw = r["delta_raw_us_per_round"] > 0.0 and r["raw_delta_pct"] > float(spillover_threshold_pct)
            pdl_shifted = r["pdl_shift_pct"] > float(spillover_threshold_pct)
            shifted_crit = abs(r["delta_pct"]) > float(spillover_threshold_pct)

            b_c = int(r["baseline_calls"])
            m_c = int(r["merged_calls"])
            if b_c > 0 and m_c > 0:
                b_avg = float(r["baseline_us"]) / float(b_c)
                m_avg = float(r["merged_us"]) / float(m_c)
                avg_delta_pct = ((m_avg - b_avg) / b_avg * 100.0) if b_avg > 1e-9 else 0.0
                if abs(avg_delta_pct) > float(spillover_threshold_pct):
                    per_call_regressed_neighbors.append(r)

            if pdl_shifted:
                pdl_shifted_neighbors.append(r)
            if regressed_crit or regressed_raw:
                regressed_neighbors.append(r)
            if shifted_crit or pdl_shifted or regressed_raw:
                shifted_neighbors.append(r)

        regressed_neighbors.sort(key=lambda r: r["delta_us_per_round"], reverse=True)
        shifted_neighbors.sort(key=lambda r: abs(r["delta_us_per_round"]), reverse=True)

    raw_interaction_detected = bool(
        edited_list
        and (
            unexplained_delta_pct > float(spillover_threshold_pct)
            or unexplained_abs_shift_pct > float(spillover_threshold_pct)
            or len(regressed_neighbors) > 0
            or len(shifted_neighbors) > 0
        )
    )
    # Guard false spillover alarms caused solely by unnormalized round counts (default rounds=1 with >10% launch skew
    # while untouched per-call latencies stayed flat and no PDL wait shift occurred).
    skew_guarded = bool(
        default_rounds_skew_detected
        and raw_interaction_detected
        and not per_call_regressed_neighbors
        and not pdl_shifted_neighbors
    )
    interaction_detected = raw_interaction_detected and not skew_guarded

    # Diagnose probable spillover mechanism
    if not edited_list:
        diagnosis = (
            "No --edited-kernels were declared; per-kernel deltas are attributed cleanly, "
            "pass --edited-kernels k1,k2,... to separate untouched-neighbor spillover."
        )
        recommended_action = "SPECIFY_ROUNDS" if default_rounds_skew_detected else "SPECIFY_EDITED_KERNELS"
        recommended_command = None
    elif skew_guarded:
        diagnosis = (
            f"Launch counts differ by {launch_count_skew_pct:.1f}% ({base_total_launches:,} vs {merg_total_launches:,}) "
            f"with default rounds=1 while untouched per-call kernel latencies stayed within +/-{spillover_threshold_pct:.2f}%. "
            "Spillover alarm guarded against round-count skew; re-run with --rounds-baseline <N> --rounds-merged <M>."
        )
        recommended_action = "SPECIFY_ROUNDS"
        recommended_command = None
    elif interaction_detected:
        causes: list[str] = []
        if pdl_shifted_neighbors:
            pdl_names = ", ".join(r["short_name"] for r in pdl_shifted_neighbors[:3])
            causes.append(f"Blackwell pdl_wait() schedule shift on {pdl_names}")
        if regressed_neighbors:
            reg_names = ", ".join(
                f"{r['short_name']} ({r['delta_pct']:+.1f}%)" for r in regressed_neighbors[:3]
            )
            causes.append(f"untouched neighbor regression ({reg_names}, likely L2 cache thrashing or resource contention)")
        if not causes:
            causes.append(
                f"aggregate untouched-kernel shift ({unexplained_delta_pct:.2f}% > {spillover_threshold_pct:.2f}%)"
            )
        diagnosis = "; ".join(causes) + ". Run `cuda-xray ablate` to isolate the interacting pair."
        recommended_action = "RUN_ABLATE"
        toggles_csv = ",".join(_safe_slice_slug(k) for k in edited_list)
        recommended_command = f"cuda-xray ablate plan --toggles {toggles_csv} --design auto --json"
    else:
        diagnosis = (
            f"Untouched kernels stayed within +/-{spillover_threshold_pct:.2f}% "
            f"(unexplained_delta={unexplained_delta_pct:.2f}%); edits appear orthogonal."
        )
        recommended_action = "NONE"
        recommended_command = None

    total_delta_pct = (total_delta_per_round / denom * 100.0) if total_base_per_round > 1e-9 else 0.0
    result: dict[str, Any] = {
        "schema": ATTRIBUTE_NSYS_SCHEMA,
        "ok": True,
        "baseline_path": str(base_p),
        "merged_path": str(merg_p),
        "rounds_baseline": int(rounds_baseline),
        "rounds_merged": int(rounds_merged),
        "launch_count_skew": launch_count_skew_info,
        "warnings": warnings_out,
        "window": {
            "baseline": base_trace.get("window"),
            "merged": merg_trace.get("window"),
        },
        "edited_kernels_declared": edited_list,
        "totals": {
            "baseline_us": round(total_base_us, 3),
            "merged_us": round(total_merg_us, 3),
            "delta_us": round(total_delta_us, 3),
            "baseline_ms": round(total_base_us / 1000.0, 4),
            "merged_ms": round(total_merg_us / 1000.0, 4),
            "delta_ms": round(total_delta_us / 1000.0, 4),
            "baseline_us_per_round": round(total_base_per_round, 3),
            "merged_us_per_round": round(total_merg_per_round, 3),
            "delta_us_per_round": round(total_delta_per_round, 3),
            "delta_pct": round(total_delta_pct, 2),
            "edited_delta_us": round(edited_delta_us, 3),
            "untouched_delta_us": round(untouched_delta_us, 3),
            "untouched_abs_shift_us": round(untouched_abs_shift_us, 3),
            "delta_host_sync_calls": int(merg_trace.get("host_sync_calls") or 0) - int(base_trace.get("host_sync_calls") or 0),
            "delta_eager_launches": int(merg_trace.get("eager_launches") or 0) - int(base_trace.get("eager_launches") or 0),
        },
        "spillover": {
            "interaction_detected": interaction_detected,
            "skew_guarded": skew_guarded,
            "launch_count_skew_warning": default_rounds_skew_detected,
            "launch_count_skew_pct": round(launch_count_skew_pct, 2),
            "threshold_pct": float(spillover_threshold_pct),
            "unexplained_delta_pct": round(unexplained_delta_pct, 3),
            "unexplained_signed_pct": round(unexplained_signed_pct, 3),
            "unexplained_abs_shift_pct": round(unexplained_abs_shift_pct, 3),
            "regressed_neighbor_names": [r["short_name"] for r in regressed_neighbors],
            "shifted_neighbor_names": [r["short_name"] for r in shifted_neighbors],
            "pdl_shifted_neighbor_names": [r["short_name"] for r in pdl_shifted_neighbors],
            "regressed_neighbors": regressed_neighbors,
            "shifted_neighbors": shifted_neighbors,
            "diagnosis": diagnosis,
            "recommended_action": recommended_action,
            "recommended_command": recommended_command,
        },
        "edited_attribution": edited_rows,
        "untouched_attribution": untouched_rows,
        "kernels": kernel_rows,
        "exit_code": 0,
    }
    result["summary_text"] = format_attribute_nsys_summary(result)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result
