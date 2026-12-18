"""Static PTX roofline surrogate & uGraph CTA fusion hints (`cuda-xray surrogate`).

Inspired by TVM MetaSchedule cost-model pre-filtering and Mirage uGraph CTA fusion:
1. `score_ptx`: parses PTX on CPU in <1s (reusing `analyzer.parse_ptx` and
   `chip_profiles.compute_occupancy`) to estimate static occupancy, local spills,
   global load/store vectorization ratio, barrier/sync density, Tensor/FP4/FP8
   instruction ratio, and arithmetic intensity proxy, emitting a fast CPU
   pre-screen verdict: `PROMISING`, `NEUTRAL`, or `DOMINATED_REJECT`.
2. `analyze_fusion_hints`: scans an `nsys` SQLite trace (read-only) for consecutive
   short memory-bound kernels separated by small launch gaps and ranks uGraph-style
   CTA fusion opportunities by reclaimable DRAM traffic + launch overhead.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Sequence

from .analyzer import _strip_ptx_comments, demangle_short_name, parse_ptx
from .chip_profiles import base_arch, compute_occupancy, get_arch_spec, normalize_arch

SURROGATE_SCORE_SCHEMA = "cuda-xray-surrogate-score/1"
FUSION_HINTS_SCHEMA = "cuda-xray-fusion-hints/1"

_RE_PTX_ENTRY = re.compile(r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_$]+)")
_RE_PTX_REG_DECL = re.compile(
    r"^\s*\.reg\s+\.([a-z0-9]+)\s+%[A-Za-z0-9_]+<(\d+)>",
    re.IGNORECASE,
)
_RE_PTX_REG_SINGLE = re.compile(
    r"^\s*\.reg\s+\.([a-z0-9]+)\s+([^;]+);",
    re.IGNORECASE,
)
_RE_PTX_SHARED_DECL = re.compile(
    r"^\s*\.shared\b(?:\s+\.align\s+\d+)?\s+\.([a-z0-9]+)\s+[A-Za-z0-9_$]+(?:\[(\d+)\])?",
    re.IGNORECASE,
)
_RE_PTX_MAXNTID = re.compile(
    r"\.(?:maxntid|reqntid)\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?",
    re.IGNORECASE,
)
_RE_PTX_MAXNREG = re.compile(r"\.maxnreg\s+(\d+)", re.IGNORECASE)
_RE_PTX_OP = re.compile(r"^\s*(?:@!?%p\d+\s+)?([A-Za-z][A-Za-z0-9_.:]+)")

_COMPUTE_OP_PREFIXES: tuple[str, ...] = (
    "fma.",
    "mad.",
    "mul.",
    "add.",
    "sub.",
    "div.",
    "rcp.",
    "rsqrt.",
    "sqrt.",
    "ex2.",
    "lg2.",
    "sin.",
    "cos.",
    "tanh.",
    "dp4a.",
    "dp2a.",
    "mma.",
    "wgmma.",
    "tcgen05.",
    "cvt.",
    "max.",
    "min.",
    "abs.",
    "neg.",
)

_TYPE_BYTES: dict[str, int] = {
    "b8": 1,
    "u8": 1,
    "s8": 1,
    "b16": 2,
    "u16": 2,
    "s16": 2,
    "f16": 2,
    "bf16": 2,
    "f16x2": 4,
    "bf16x2": 4,
    "b32": 4,
    "u32": 4,
    "s32": 4,
    "f32": 4,
    "b64": 8,
    "u64": 8,
    "s64": 8,
    "f64": 8,
    "b128": 16,
    "v2": 8,
    "v4": 16,
}

_REG_32B_WEIGHT: dict[str, float] = {
    "pred": 0.0,
    "b8": 0.5,
    "u8": 0.5,
    "s8": 0.5,
    "b16": 0.5,
    "u16": 0.5,
    "s16": 0.5,
    "f16": 0.5,
    "bf16": 0.5,
    "b32": 1.0,
    "u32": 1.0,
    "s32": 1.0,
    "f32": 1.0,
    "f16x2": 1.0,
    "bf16x2": 1.0,
    "b64": 2.0,
    "u64": 2.0,
    "s64": 2.0,
    "f64": 2.0,
    "b128": 4.0,
}

# Representative architectural memory bandwidth (GB/s) for analytical DRAM traffic estimates
_ARCH_TYPICAL_BW_GBS: dict[str, float] = {
    "sm_86": 760.0,
    "sm_89": 1008.0,
    "sm_120": 1792.0,
    "sm_121": 273.0,
}


_RE_PTX_REG_USE = re.compile(r"%(r|rd|f|fd|rs|h|b|u|s)(\d+)\b")


def _parse_ptx_entry_extras(ptx_text: str) -> dict[str, dict[str, Any]]:
    """Extract per-entry static register declarations, SSA liveness, static SMEM bytes, launch hints, and compute ops."""
    extras: dict[str, dict[str, Any]] = {}
    cur_fn: str | None = None
    in_body = False
    brace_depth = 0
    reg_spans: dict[str, dict[str, list[int]]] = {}
    inst_idx: dict[str, int] = {}

    for raw_line in _strip_ptx_comments(ptx_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_ent = _RE_PTX_ENTRY.match(line)
        if m_ent:
            cur_fn = m_ent.group(1)
            extras[cur_fn] = {
                "virtual_reg_slots": 0.0,
                "pred_regs": 0,
                "static_smem_bytes": 0,
                "maxntid": None,
                "maxnreg": None,
                "compute_ops": 0,
                "max_live_reg_slots": 0,
            }
            reg_spans[cur_fn] = {}
            inst_idx[cur_fn] = 0
            in_body = "{" in line
            brace_depth = line.count("{") - line.count("}")
            continue

        if cur_fn is None:
            continue

        rec = extras[cur_fn]
        if not in_body:
            m_ntid = _RE_PTX_MAXNTID.search(line)
            if m_ntid:
                x = int(m_ntid.group(1))
                y = int(m_ntid.group(2)) if m_ntid.group(2) else 1
                z = int(m_ntid.group(3)) if m_ntid.group(3) else 1
                rec["maxntid"] = x * y * z
            m_nreg = _RE_PTX_MAXNREG.search(line)
            if m_nreg:
                rec["maxnreg"] = int(m_nreg.group(1))
            if "{" in line:
                in_body = True
                brace_depth += line.count("{") - line.count("}")
            continue

        brace_depth += line.count("{") - line.count("}")
        if brace_depth <= 0:
            in_body = False
            cur_fn = None
            continue

        if line.startswith(".reg"):
            m_r = _RE_PTX_REG_DECL.match(line)
            if m_r:
                rtype = m_r.group(1).lower()
                cnt = int(m_r.group(2))
                if rtype == "pred":
                    rec["pred_regs"] += cnt
                else:
                    rec["virtual_reg_slots"] += cnt * _REG_32B_WEIGHT.get(rtype, 1.0)
            else:
                m_s = _RE_PTX_REG_SINGLE.match(line)
                if m_s:
                    rtype = m_s.group(1).lower()
                    names = [n.strip() for n in m_s.group(2).split(",") if n.strip()]
                    if rtype == "pred":
                        rec["pred_regs"] += len(names)
                    else:
                        rec["virtual_reg_slots"] += len(names) * _REG_32B_WEIGHT.get(rtype, 1.0)
            continue

        if line.startswith(".shared"):
            m_sh = _RE_PTX_SHARED_DECL.match(line)
            if m_sh:
                stype = m_sh.group(1).lower()
                elem_b = _TYPE_BYTES.get(stype, 4)
                count = int(m_sh.group(2)) if m_sh.group(2) else 1
                rec["static_smem_bytes"] += elem_b * count
            continue

        if line.startswith((".", "{", "}", "$")):
            continue

        inst_idx[cur_fn] += 1
        cur_i = inst_idx[cur_fn]
        spans = reg_spans[cur_fn]
        for rm in _RE_PTX_REG_USE.finditer(line):
            pfx, num = rm.group(1), rm.group(2)
            rname = f"{pfx}{num}"
            w = 2 if pfx in ("rd", "fd") else 1
            sp = spans.get(rname)
            if sp is None:
                spans[rname] = [cur_i, cur_i, w]
            else:
                sp[1] = cur_i

        m_op = _RE_PTX_OP.match(line.rstrip(";").strip())
        if m_op:
            op = m_op.group(1).lower()
            if op.startswith(_COMPUTE_OP_PREFIXES):
                rec["compute_ops"] += 1

    # Sweep live intervals per entry to estimate peak simultaneously-live 32-bit register slots
    for fn_name, spans in reg_spans.items():
        if not spans:
            continue
        evts: list[tuple[int, int]] = []
        for lo, hi, w in spans.values():
            evts.append((lo, w))
            evts.append((hi + 1, -w))
        evts.sort()
        cur_live = 0
        max_live = 0
        for _, d in evts:
            cur_live += d
            if cur_live > max_live:
                max_live = cur_live
        extras[fn_name]["max_live_reg_slots"] = max_live

    return extras


def _select_ptx_entry(
    per_fn: dict[str, dict[str, Any]],
    entry: str | None = None,
) -> str:
    if not per_fn:
        raise ValueError("No .entry kernel definitions found in PTX input")
    if entry:
        if entry in per_fn:
            return entry
        matches = [k for k in per_fn if entry in k or demangle_short_name(k) == entry]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous --entry {entry!r}; matches multiple PTX entries: {', '.join(matches)}"
            )
        raise ValueError(
            f"Entry {entry!r} not found in PTX; available entries: {', '.join(per_fn.keys())}"
        )
    # Default: pick entry with most instructions (deterministic tie-break by name)
    return max(
        per_fn.keys(),
        key=lambda k: (int(per_fn[k].get("total_instructions", 0)), k),
    )


def extract_ptx_features(
    ptx_path: Path | str,
    *,
    arch: str = "sm_120a",
    entry: str | None = None,
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
    ptxas_registers: int | None = None,
) -> dict[str, Any]:
    """Parse a PTX file on CPU and compute static hardware/roofline surrogate features."""
    p = Path(ptx_path)
    if not p.is_file():
        raise FileNotFoundError(f"PTX file not found: {p}")
    norm_arch = normalize_arch(arch)
    spec = get_arch_spec(norm_arch)

    ptx_text = p.read_text(encoding="utf-8", errors="replace")
    detected_arch, per_fn = parse_ptx(ptx_text)
    extras_by_fn = _parse_ptx_entry_extras(ptx_text)
    selected_entry = _select_ptx_entry(per_fn, entry=entry)

    inst = per_fn[selected_entry]
    ex = extras_by_fn.get(selected_entry) or {
        "virtual_reg_slots": 0.0,
        "pred_regs": 0,
        "static_smem_bytes": 0,
        "maxntid": None,
        "maxnreg": None,
        "compute_ops": 0,
        "max_live_reg_slots": 0,
    }

    total_inst = max(0, int(inst.get("total_instructions", 0)))
    virt_slots = float(ex.get("virtual_reg_slots", 0.0))
    max_live = int(ex.get("max_live_reg_slots", 0))
    if ptxas_registers is not None and int(ptxas_registers) > 0:
        est_regs = max(1, min(int(ptxas_registers), spec.max_regs_per_thread))
        reg_method = "ptxas_exact"
    elif ex.get("maxnreg") is not None:
        est_regs = max(1, min(int(ex["maxnreg"]), spec.max_regs_per_thread))
        reg_method = "ptx_maxnreg_directive"
    elif total_inst >= 40 and max_live >= 2:
        # Calibrated SSA liveness pressure (avoids linear 0.75 * virtual_regs clamping to 255 on real PTX)
        est_regs = int(round(max_live * 1.2 + 8.0))
        if virt_slots > 0.0:
            est_regs = min(est_regs, int(round(virt_slots)))
        est_regs = max(16, min(est_regs, spec.max_regs_per_thread))
        reg_method = "ptx_liveness_proxy"
    elif virt_slots > 0.0:
        # Sublinear SSA compression for compact PTX snippets (stays monotonic without saturating at 255)
        if virt_slots <= 64.0:
            est_regs = int(round(virt_slots * 0.65))
        else:
            est_regs = int(round(42.0 + 38.0 * math.log2(virt_slots / 64.0)))
        est_regs = max(16, min(est_regs, spec.max_regs_per_thread))
        reg_method = "ptx_ssa_calibrated_proxy"
    else:
        est_regs = 32 if total_inst > 0 else 0
        reg_method = "default_fallback_no_reg_decls"

    eff_threads = int(ex["maxntid"]) if ex.get("maxntid") else int(block_threads)
    static_smem = int(ex.get("static_smem_bytes", 0))
    barriers_used = int(inst.get("allocated_barriers_est", 0))

    occ = compute_occupancy(
        norm_arch,
        registers=est_regs,
        smem_bytes=static_smem,
        block_threads=eff_threads,
        dynamic_smem_bytes=int(dynamic_smem_bytes),
        barriers=barriers_used,
    )

    gl = inst.get("global_loads") or {}
    gs = inst.get("global_stores") or {}
    g_loads_tot = int(gl.get("total", 0))
    g_stores_tot = int(gs.get("total", 0))
    tma_ops = int(inst.get("tma_count", 0))
    cp_async_ops = int(inst.get("async_copy_count", 0))
    total_global_ops = g_loads_tot + g_stores_tot + tma_ops + cp_async_ops

    wide_128_plus = (
        int(gl.get("256b", 0))
        + int(gs.get("256b", 0))
        + int(gl.get("128b", 0))
        + int(gs.get("128b", 0))
        + tma_ops
        + cp_async_ops
    )
    vec_64 = int(gl.get("64b", 0)) + int(gs.get("64b", 0))
    vectorized_ops = wide_128_plus + vec_64
    scalar_global_ops = (
        int(gl.get("32b", 0))
        + int(gl.get("16b", 0))
        + int(gl.get("8b", 0))
        + int(gs.get("32b", 0))
        + int(gs.get("16b", 0))
        + int(gs.get("8b", 0))
    )
    vec_ratio = round(vectorized_ops / float(total_global_ops), 4) if total_global_ops > 0 else 1.0
    wide_ratio = round(wide_128_plus / float(total_global_ops), 4) if total_global_ops > 0 else 1.0

    local_loads = int(inst.get("local_loads", 0))
    local_stores = int(inst.get("local_stores", 0))
    local_spill_ops = local_loads + local_stores

    bar_sync = int(inst.get("bar_sync_count", 0))
    warpsync = int(inst.get("warpsync_count", 0))
    membar = int(inst.get("membar_count", 0))
    pdl_ops = int(inst.get("pdl_count", 0))
    sync_ops = bar_sync + warpsync + membar + pdl_ops
    sync_density = round(sync_ops / float(max(total_inst, 1)), 4)

    t_ops = inst.get("tensor_ops") or {}
    tensor_total = sum(int(v) for v in t_ops.values())
    fp8_ops = int(inst.get("fp8_ops", 0))
    nvfp4_ops = int(inst.get("nvfp4_ops", 0))
    accel_ops = tensor_total + fp8_ops + nvfp4_ops
    accel_ratio = round(accel_ops / float(max(total_inst, 1)), 4)

    # Global traffic proxy in bytes per thread-iteration for static arithmetic intensity
    est_global_bytes = (
        (int(gl.get("256b", 0)) + int(gs.get("256b", 0))) * 32
        + (int(gl.get("128b", 0)) + int(gs.get("128b", 0)) + cp_async_ops) * 16
        + (int(gl.get("64b", 0)) + int(gs.get("64b", 0))) * 8
        + (int(gl.get("32b", 0)) + int(gs.get("32b", 0))) * 4
        + (int(gl.get("16b", 0)) + int(gs.get("16b", 0))) * 2
        + (int(gl.get("8b", 0)) + int(gs.get("8b", 0))) * 1
        + tma_ops * 64
    )
    compute_ops = int(ex.get("compute_ops", 0)) + tensor_total * 16
    ai_proxy = round(compute_ops / float(max(est_global_bytes, 1)), 4)

    # Composite static roofline score (0..100, higher is better)
    occ_pct = float(occ.get("theoretical_occupancy_pct", 0.0))
    occ_term = min(30.0, 30.0 * (occ_pct / 75.0))
    vec_term = 25.0 * vec_ratio + 10.0 * wide_ratio
    spill_penalty = min(45.0, 15.0 * local_spill_ops)
    sync_penalty = min(15.0, max(0.0, (sync_density - 0.08) * 100.0))
    accel_bonus = min(15.0, 40.0 * accel_ratio + (4.0 if pdl_ops > 0 else 0.0) + (4.0 if tma_ops > 0 else 0.0))
    shfl_bonus = min(5.0, 0.5 * int(inst.get("shfl_count", 0)))
    ai_bonus = min(10.0, ai_proxy * 2.5)
    raw_score = 15.0 + occ_term + vec_term + accel_bonus + shfl_bonus + ai_bonus - spill_penalty - sync_penalty
    static_score = round(max(0.0, min(100.0, raw_score)), 2)

    return {
        "ptx_path": str(p),
        "entry": selected_entry,
        "short_name": demangle_short_name(selected_entry),
        "arch": norm_arch,
        "ptx_target": detected_arch,
        "total_instructions": total_inst,
        "ptx_virtual_reg_slots": round(virt_slots, 1),
        "est_physical_regs_per_thread": est_regs,
        "reg_estimate_method": reg_method,
        "static_smem_bytes": static_smem,
        "dynamic_smem_bytes": int(dynamic_smem_bytes),
        "block_threads": eff_threads,
        "occupancy": {
            "valid_launch": bool(occ.get("valid_launch", False)),
            "theoretical_occupancy_pct": occ_pct,
            "active_blocks_per_sm": int(occ.get("active_blocks_per_sm", 0)),
            "active_warps_per_sm": int(occ.get("active_warps_per_sm", 0)),
            "max_warps_per_sm": int(occ.get("max_warps_per_sm", spec.max_warps_per_sm)),
            "limiting_factors": occ.get("limiting_factors") or [],
        },
        "spills": {
            "local_loads": local_loads,
            "local_stores": local_stores,
            "local_spill_ops": local_spill_ops,
        },
        "memory": {
            "global_loads_total": g_loads_tot,
            "global_stores_total": g_stores_tot,
            "tma_ops": tma_ops,
            "cp_async_ops": cp_async_ops,
            "total_global_ops": total_global_ops,
            "wide_128b_plus_ops": wide_128_plus,
            "vectorized_global_ops": vectorized_ops,
            "scalar_global_ops": scalar_global_ops,
            "vectorized_global_ratio": vec_ratio,
            "wide_128b_ratio": wide_ratio,
            "est_global_bytes_proxy": est_global_bytes,
        },
        "sync": {
            "bar_sync_count": bar_sync,
            "warpsync_count": warpsync,
            "membar_count": membar,
            "pdl_count": pdl_ops,
            "shfl_count": int(inst.get("shfl_count", 0)),
            "sync_ops_total": sync_ops,
            "sync_density": sync_density,
        },
        "compute": {
            "compute_ops": compute_ops,
            "tensor_ops_total": tensor_total,
            "fp8_ops": fp8_ops,
            "nvfp4_ops": nvfp4_ops,
            "tensor_fp4_fp8_ratio": accel_ratio,
            "arithmetic_intensity_proxy": ai_proxy,
        },
        "static_score": static_score,
    }


def score_ptx(
    ptx_path: Path | str,
    *,
    arch: str = "sm_120a",
    baseline_ptx_path: Path | str | None = None,
    entry: str | None = None,
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
) -> dict[str, Any]:
    """Evaluate a candidate PTX file (optionally vs baseline PTX) and emit a CPU pre-screen verdict."""
    cand = extract_ptx_features(
        ptx_path,
        arch=arch,
        entry=entry,
        block_threads=block_threads,
        dynamic_smem_bytes=dynamic_smem_bytes,
    )

    base: dict[str, Any] | None = None
    deltas: dict[str, Any] | None = None
    reasons: list[str] = []

    if baseline_ptx_path is not None:
        base = extract_ptx_features(
            baseline_ptx_path,
            arch=arch,
            entry=entry,
            block_threads=block_threads,
            dynamic_smem_bytes=dynamic_smem_bytes,
        )
        c_spills = cand["spills"]["local_spill_ops"]
        b_spills = base["spills"]["local_spill_ops"]
        c_occ = cand["occupancy"]["theoretical_occupancy_pct"]
        b_occ = base["occupancy"]["theoretical_occupancy_pct"]
        c_vec = cand["memory"]["vectorized_global_ratio"]
        b_vec = base["memory"]["vectorized_global_ratio"]
        c_inst = cand["total_instructions"]
        b_inst = base["total_instructions"]
        c_sync = cand["sync"]["sync_density"]
        b_sync = base["sync"]["sync_density"]
        c_score = cand["static_score"]
        b_score = base["static_score"]
        c_accel = cand["compute"]["tensor_ops_total"] + cand["compute"]["fp8_ops"] + cand["compute"]["nvfp4_ops"]
        b_accel = base["compute"]["tensor_ops_total"] + base["compute"]["fp8_ops"] + base["compute"]["nvfp4_ops"]

        deltas = {
            "delta_static_score": round(c_score - b_score, 2),
            "delta_local_spill_ops": c_spills - b_spills,
            "delta_occupancy_pct": round(c_occ - b_occ, 2),
            "delta_vectorized_global_ratio": round(c_vec - b_vec, 4),
            "delta_total_instructions": c_inst - b_inst,
            "delta_sync_density": round(c_sync - b_sync, 4),
            "delta_est_regs": cand["est_physical_regs_per_thread"] - base["est_physical_regs_per_thread"],
            "delta_accel_ops": c_accel - b_accel,
        }

        if not cand["occupancy"]["valid_launch"]:
            verdict = "DOMINATED_REJECT"
            reasons.append("Candidate exceeds SM launch limits (valid_launch=False).")
        elif c_spills > b_spills:
            verdict = "DOMINATED_REJECT"
            reasons.append(
                f"Strict local-memory spill regression ({b_spills} -> {c_spills} ld.local/st.local ops)."
            )
        elif c_occ <= b_occ and c_vec < b_vec - 0.05 and c_inst >= b_inst:
            verdict = "DOMINATED_REJECT"
            reasons.append(
                f"Pareto-dominated: lower/equal occupancy ({b_occ:.1f}% -> {c_occ:.1f}%), "
                f"worse load vectorization ({b_vec:.2f} -> {c_vec:.2f}), and more instructions ({b_inst} -> {c_inst})."
            )
        elif (c_score - b_score) <= -10.0 and c_vec <= b_vec and c_occ <= b_occ:
            verdict = "DOMINATED_REJECT"
            reasons.append(
                f"Static score dropped significantly ({b_score:.1f} -> {c_score:.1f}) without occupancy or vectorization gains."
            )
        else:
            improvements: list[str] = []
            if c_spills < b_spills:
                improvements.append(f"eliminated local spills ({b_spills} -> {c_spills})")
            if c_vec >= b_vec + 0.10:
                improvements.append(f"improved global vectorization ({b_vec:.2f} -> {c_vec:.2f})")
            if c_occ >= b_occ + 8.0:
                improvements.append(f"increased theoretical occupancy ({b_occ:.1f}% -> {c_occ:.1f}%)")
            if c_accel > b_accel:
                improvements.append(f"added Tensor/FP8/FP4 acceleration ({b_accel} -> {c_accel} ops)")
            if cand["sync"]["pdl_count"] > base["sync"]["pdl_count"] or cand["memory"]["tma_ops"] > base["memory"]["tma_ops"]:
                improvements.append("introduced Blackwell PDL/TMA async overlap")
            if (c_score - b_score) >= 5.0 and not improvements:
                improvements.append(f"raised composite static score ({b_score:.1f} -> {c_score:.1f})")

            if improvements and (c_score >= b_score - 2.0):
                verdict = "PROMISING"
                reasons.append("Candidate improves on baseline: " + "; ".join(improvements) + ".")
            else:
                verdict = "NEUTRAL"
                reasons.append(
                    f"No decisive static advantage or domination vs baseline "
                    f"(score {b_score:.1f} -> {c_score:.1f}, spills {b_spills} -> {c_spills})."
                )
    else:
        c_spills = cand["spills"]["local_spill_ops"]
        c_occ = cand["occupancy"]["theoretical_occupancy_pct"]
        c_vec = cand["memory"]["vectorized_global_ratio"]
        c_accel = cand["compute"]["tensor_ops_total"] + cand["compute"]["fp8_ops"] + cand["compute"]["nvfp4_ops"]
        if not cand["occupancy"]["valid_launch"]:
            verdict = "DOMINATED_REJECT"
            reasons.append("Candidate exceeds SM launch resource limits (valid_launch=False).")
        elif c_spills >= 4 or (c_spills > 0 and (c_vec < 0.25 or c_occ < 25.0)):
            verdict = "DOMINATED_REJECT"
            reasons.append(
                f"High local spill pressure ({c_spills} ld.local/st.local ops) with "
                f"vec_ratio={c_vec:.2f}, occ={c_occ:.1f}%."
            )
        elif c_spills == 0 and c_occ >= 25.0 and (c_vec >= 0.50 or c_accel > 0 or cand["memory"]["tma_ops"] > 0):
            verdict = "PROMISING"
            reasons.append(
                f"Zero local spills, vec_ratio={c_vec:.2f}, occ={c_occ:.1f}%, "
                f"static_score={cand['static_score']:.1f}."
            )
        else:
            verdict = "NEUTRAL"
            reasons.append(
                f"Mixed static profile (spills={c_spills}, vec_ratio={c_vec:.2f}, occ={c_occ:.1f}%)."
            )

    return {
        "schema": SURROGATE_SCORE_SCHEMA,
        "ok": True,
        "arch": cand["arch"],
        "verdict": verdict,
        "reasons": reasons,
        "candidate": cand,
        "baseline": base,
        "deltas": deltas,
    }


# --------------------------------------------------------------------------- uGraph CTA Fusion Hints

_MEM_BOUND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rmsnorm", re.compile(r"(?:rms_?norm|layer_?norm|group_?norm|norm_?fwd|fused_?norm)", re.IGNORECASE)),
    ("rope", re.compile(r"(?:rope|rotary|apply_?rotary|pos_?emb)", re.IGNORECASE)),
    ("quant", re.compile(r"(?:quant|dequant|fp8|fp4|nvfp4|int8|absmax|scale_?cast|cast_?fp)", re.IGNORECASE)),
    ("residual", re.compile(r"(?:residual|add_?bias|bias_?add|fused_?add|elementwise_?add|vec_?add)", re.IGNORECASE)),
    ("activation", re.compile(r"(?:silu|swiglu|geglu|gelu|relu|act_?and_?mul|gated_?mlp)", re.IGNORECASE)),
    ("softmax", re.compile(r"(?:softmax|topk|router|gate_?prob)", re.IGNORECASE)),
    ("copy_permute", re.compile(r"(?:transpose|permute|reshape|kv_?cache_?write|scatter|gather|concat|copy_?kernel)", re.IGNORECASE)),
)

_HEAVY_COMPUTE_RE = re.compile(
    r"(?:gemm|cutlass|cublas|flash_?attn|fmha|sdpa|conv2d|conv3d|wmma|wgmma|tcgen05|nccl)",
    re.IGNORECASE,
)


def _classify_kernel_op(short_name: str, full_name: str) -> tuple[str, bool]:
    """Return (op_tag, is_memory_bound_candidate) for a CUDA kernel name."""
    probe = f"{short_name} {full_name}"
    if _HEAVY_COMPUTE_RE.search(probe):
        return ("heavy_compute", False)
    for tag, rx in _MEM_BOUND_PATTERNS:
        if rx.search(probe):
            return (tag, True)
    return ("short_op", False)


def _describe_ugraph_fusion_pattern(op_tags: Sequence[str], short_names: Sequence[str]) -> tuple[str, str]:
    tag_set = set(op_tags)
    if {"rmsnorm", "rope", "quant"}.issubset(tag_set):
        return (
            "rmsnorm_rope_quant_fusion",
            "Fuse RMSNorm -> RoPE -> FP8/FP4 quantization into one single-pass CTA: "
            "hold normalized hidden slices in FP32 registers, apply cos/sin rotation in-register, "
            "compute per-token/block absmax via __shfl_xor_sync, and emit packed .v4.u32 outputs.",
        )
    if {"residual", "rmsnorm"}.issubset(tag_set):
        return (
            "residual_rmsnorm_fusion",
            "Fuse residual add + RMSNorm (+ optional quant epilogue) into a single CTA pass: "
            "update residual in-place while accumulating sum-of-squares in registers to cut 2 DRAM passes.",
        )
    if {"activation", "quant"}.issubset(tag_set):
        return (
            "activation_quant_fusion",
            "Fuse gated activation (SiLU/SwiGLU/GeGLU) directly into quantized output store: "
            "avoid writing intermediate BF16/FP16 activations to global memory before quantization.",
        )
    if {"rmsnorm", "rope"}.issubset(tag_set):
        return (
            "rmsnorm_rope_fusion",
            "Fuse QK-Norm / RMSNorm with rotary embedding in one CTA so rotated heads stay in registers.",
        )
    if {"rmsnorm", "quant"}.issubset(tag_set):
        return (
            "rmsnorm_quant_fusion",
            "Fuse RMSNorm + activation quantization into one pass using two warp-shuffle reductions "
            "(variance + absmax) without intermediate DRAM writeback.",
        )
    chain_desc = " -> ".join(short_names)
    return (
        "memory_bound_cta_chain",
        f"Fuse consecutive short memory-bound kernels ({chain_desc}) into one uGraph CTA epilogue "
        "keeping intermediate values in registers/SMEM to reclaim DRAM traffic and launch gaps.",
    )


def analyze_fusion_hints(
    sqlite_path: Path | str,
    *,
    min_gap_us: float = 15.0,
    top_k: int = 8,
    arch: str = "sm_120a",
    max_kernel_us: float = 150.0,
    peak_bw_gbs: float | None = None,
) -> dict[str, Any]:
    """Scan an nsys SQLite trace for consecutive short memory-bound kernels and rank CTA fusion candidates.

    Note: `min_gap_us` acts as the consecutive inter-kernel gap threshold window (gaps `<= min_gap_us`,
    default 15 us) so back-to-back kernels separated by small launch gaps are grouped into fusible chains.
    """
    p = Path(sqlite_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Nsight Systems SQLite file not found: {p}")
    norm_arch = normalize_arch(arch)
    gap_window_us = float(min_gap_us)
    if not math.isfinite(gap_window_us) or gap_window_us < 0.0:
        raise ValueError(f"min_gap_us must be >= 0, got {min_gap_us!r}")
    if top_k <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")

    eff_bw_gbs = (
        float(peak_bw_gbs)
        if peak_bw_gbs is not None and float(peak_bw_gbs) > 0.0
        else _ARCH_TYPICAL_BW_GBS.get(base_arch(norm_arch), 1000.0)
    )

    uri = f"file:{p}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        cur = con.cursor()
        tables = {
            r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
            raise ValueError(
                f"SQLite file {p} lacks CUPTI_ACTIVITY_KIND_KERNEL and/or StringIds tables."
            )
        k_cols = {
            r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()
        }
        has_m = "mangledName" in k_cols
        has_d = "demangledName" in k_cols
        has_s = "shortName" in k_cols
        has_dev = "deviceId" in k_cols
        has_stream = "streamId" in k_cols

        sel_m = "s_m.value" if has_m else "NULL"
        sel_d = "s_d.value" if has_d else "NULL"
        sel_s = "s_s.value" if has_s else "NULL"
        sel_dev = "k.deviceId" if has_dev else "0"
        sel_stream = "k.streamId" if has_stream else "0"

        join_m = "LEFT JOIN StringIds s_m ON k.mangledName = s_m.id" if has_m else ""
        join_d = "LEFT JOIN StringIds s_d ON k.demangledName = s_d.id" if has_d else ""
        join_s = "LEFT JOIN StringIds s_s ON k.shortName = s_s.id" if has_s else ""

        rows = cur.execute(
            f"""
            SELECT k.start, k.end, {sel_dev}, {sel_stream}, {sel_m}, {sel_d}, {sel_s}
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            {join_m}
            {join_d}
            {join_s}
            ORDER BY k.start ASC
            """
        ).fetchall()
    finally:
        con.close()

    by_stream: dict[tuple[str, str], list[dict[str, Any]]] = {}
    total_launches = 0
    for r in rows:
        st_ns, en_ns = int(r[0]), int(r[1])
        if en_ns <= st_ns:
            continue
        total_launches += 1
        dev = str(r[2] if r[2] is not None else 0)
        stream = str(r[3] if r[3] is not None else 0)
        full_name = str(r[4] or r[5] or r[6] or "<unknown>").strip()
        short_n = str(r[6] or "").strip() or demangle_short_name(full_name)
        dur_us = (en_ns - st_ns) / 1000.0
        op_tag, known_mem_bound = _classify_kernel_op(short_n, full_name)
        is_fusible = (known_mem_bound and dur_us <= max_kernel_us) or (
            op_tag == "short_op" and dur_us <= min(25.0, max_kernel_us)
        )
        by_stream.setdefault((dev, stream), []).append({
            "start_us": st_ns / 1000.0,
            "end_us": en_ns / 1000.0,
            "dur_us": dur_us,
            "full_name": full_name,
            "short_name": short_n,
            "op_tag": op_tag,
            "known_mem_bound": known_mem_bound,
            "is_fusible": is_fusible,
        })

    agg: dict[tuple[str, ...], dict[str, Any]] = {}

    def _flush_chain(chain: list[dict[str, Any]], gaps: list[float]) -> None:
        if len(chain) < 2:
            return
        # Require at least one recognized memory-bound kernel OR all kernels very short (<20us)
        if not any(item["known_mem_bound"] for item in chain) and any(
            item["dur_us"] > 20.0 for item in chain
        ):
            return
        sig = tuple(item["short_name"] for item in chain)
        op_tags = [item["op_tag"] for item in chain]
        k_len = len(chain)
        chain_dur = sum(item["dur_us"] for item in chain)
        gap_sum = sum(max(0.0, g) for g in gaps)
        # Fusing K consecutive memory-bound ops eliminates (K-1) intermediate write+read passes
        # (~(K-1)/(2*K) of DRAM-bound runtime, conservatively damped by 0.75) plus inter-kernel launch gaps.
        dram_saved_us = chain_dur * (float(k_len - 1) / float(2 * k_len)) * 0.75
        launch_saved_us = gap_sum + max(0.0, (k_len - 1) * 1.5 - gap_sum) * 0.25
        saved_round = dram_saved_us + launch_saved_us

        rec = agg.setdefault(sig, {
            "kernels": list(sig),
            "op_tags": op_tags,
            "chain_length": k_len,
            "occurrences": 0,
            "total_chain_kernel_us": 0.0,
            "total_gap_us": 0.0,
            "total_dram_saved_us": 0.0,
            "total_launch_saved_us": 0.0,
            "total_saved_us": 0.0,
            "gaps_samples": [],
        })
        rec["occurrences"] += 1
        rec["total_chain_kernel_us"] += chain_dur
        rec["total_gap_us"] += gap_sum
        rec["total_dram_saved_us"] += dram_saved_us
        rec["total_launch_saved_us"] += launch_saved_us
        rec["total_saved_us"] += saved_round
        rec["gaps_samples"].extend(gaps)

    for (_dev, _stream), evs in by_stream.items():
        evs.sort(key=lambda e: (e["start_us"], e["end_us"]))
        cur_chain: list[dict[str, Any]] = []
        cur_gaps: list[float] = []
        for ev in evs:
            if not ev["is_fusible"]:
                _flush_chain(cur_chain, cur_gaps)
                cur_chain = []
                cur_gaps = []
                continue
            if not cur_chain:
                cur_chain = [ev]
                cur_gaps = []
                continue
            gap_us = ev["start_us"] - cur_chain[-1]["end_us"]
            # Allow tiny PDL/stream overlap down to -2 us and positive gaps up to gap_window_us
            if -2.0 <= gap_us <= gap_window_us:
                cur_chain.append(ev)
                cur_gaps.append(gap_us)
            else:
                _flush_chain(cur_chain, cur_gaps)
                cur_chain = [ev]
                cur_gaps = []
        _flush_chain(cur_chain, cur_gaps)

    candidates: list[dict[str, Any]] = []
    for rec in agg.values():
        occ = rec["occurrences"]
        pattern, recipe = _describe_ugraph_fusion_pattern(rec["op_tags"], rec["kernels"])
        avg_dur = rec["total_chain_kernel_us"] / float(occ)
        avg_gaps = rec["total_gap_us"] / float(occ)
        avg_dram_saved = rec["total_dram_saved_us"] / float(occ)
        avg_launch_saved = rec["total_launch_saved_us"] / float(occ)
        avg_saved = rec["total_saved_us"] / float(occ)
        # Analytical reclaimable DRAM bytes/round at assumed 65% effective memory BW
        est_dram_bytes_round = int(round((avg_dram_saved * 1e-6) * (eff_bw_gbs * 0.65 * 1e9)))
        candidates.append({
            "chain": " -> ".join(rec["kernels"]),
            "kernels": rec["kernels"],
            "op_tags": rec["op_tags"],
            "chain_length": rec["chain_length"],
            "occurrences": occ,
            "fusion_pattern": pattern,
            "avg_chain_kernel_us": round(avg_dur, 3),
            "avg_inter_kernel_gaps_us": round(avg_gaps, 3),
            "est_dram_traffic_saved_us_per_round": round(avg_dram_saved, 3),
            "est_launch_overhead_saved_us_per_round": round(avg_launch_saved, 3),
            "est_saved_us_per_round": round(avg_saved, 3),
            "est_total_saved_us": round(rec["total_saved_us"], 3),
            "est_reclaimable_dram_bytes_per_round": est_dram_bytes_round,
            "ugraph_cta_recipe": recipe,
        })

    candidates.sort(
        key=lambda c: (
            -float(c["est_total_saved_us"]),
            -int(c["occurrences"]),
            str(c["chain"]),
        )
    )
    ranked = candidates[:top_k]

    return {
        "schema": FUSION_HINTS_SCHEMA,
        "ok": True,
        "sqlite_path": str(p),
        "arch": norm_arch,
        "gap_threshold_us": gap_window_us,
        "max_kernel_us": float(max_kernel_us),
        "assumed_peak_bw_gbs": eff_bw_gbs,
        "total_kernel_launches": total_launches,
        "distinct_fusion_chains_found": len(candidates),
        "candidates": ranked,
    }


def format_surrogate_score_text(report: dict[str, Any]) -> str:
    """Render concise plain-text summary for `cuda-xray surrogate score`."""
    cand = report["candidate"]
    occ = cand["occupancy"]
    mem = cand["memory"]
    sp = cand["spills"]
    lines = [
        f"Static PTX Surrogate ({report['arch']} | entry={cand['short_name']}): VERDICT = {report['verdict']}",
        f"  Score={cand['static_score']:.1f}/100 | EstRegs={cand['est_physical_regs_per_thread']} "
        f"| Occ={occ['theoretical_occupancy_pct']:.1f}% ({occ['active_blocks_per_sm']} blk/SM) "
        f"| Spills={sp['local_spill_ops']} | VecGlobal={mem['vectorized_global_ratio']*100:.1f}% "
        f"| SyncDensity={cand['sync']['sync_density']*100:.1f}% | AIProxy={cand['compute']['arithmetic_intensity_proxy']:.2f}",
    ]
    if report.get("deltas"):
        d = report["deltas"]
        lines.append(
            f"  vs Baseline: score={d['delta_static_score']:+.1f}, "
            f"spills={d['delta_local_spill_ops']:+d}, occ={d['delta_occupancy_pct']:+.1f}%, "
            f"vec={d['delta_vectorized_global_ratio']*100:+.1f}%, insts={d['delta_total_instructions']:+d}"
        )
    for r in report.get("reasons") or []:
        lines.append(f"  Reason: {r}")
    return "\n".join(lines)


def format_fusion_hints_text(report: dict[str, Any]) -> str:
    """Render concise plain-text summary for `cuda-xray surrogate fusion-hints`."""
    cands = report.get("candidates") or []
    lines = [
        f"uGraph CTA Fusion Hints ({report['sqlite_path']} | gap<={report['gap_threshold_us']}us | "
        f"launches={report['total_kernel_launches']}): {len(cands)} candidate(s)"
    ]
    for idx, c in enumerate(cands, start=1):
        lines.append(
            f"  {idx}. {c['chain']} [{c['fusion_pattern']}] x{c['occurrences']} — "
            f"est save {c['est_saved_us_per_round']:.2f} us/round "
            f"(total {c['est_total_saved_us']:.1f} us, ~{c['est_reclaimable_dram_bytes_per_round']/1024.0:.1f} KiB/round)"
        )
        lines.append(f"     CTA Recipe: {c['ugraph_cta_recipe']}")
    return "\n".join(lines)
