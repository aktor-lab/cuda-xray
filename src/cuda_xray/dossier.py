"""Kernel optimization dossier generator, architecture-aware STALL_TO_TRANSFORM_MENU, and hard pre-gate.

Combines:
  - Offline static compiler/SASS/PTX analysis (`analyzer.py`: regs, spills, SMEM, occupancy cliffs,
    BAR.SYNC counts, labeled heuristics, FP8/NVFP4 ISA notes)
  - Nsight Compute / Systems profile metrics (SOL BW/Compute %, top-5 warp stalls, E2E share,
    host/graph gaps, missing metrics on ERR_NVGPUCTRPERM)
  - Architecture-specific transform prescriptions (`STALL_TO_TRANSFORM_MENU` tuned per sm_86, sm_89,
    sm_120/120a, sm_121/121a)
  - Hard pre-gate: passes only with `>= 15%` SOL headroom OR `>= 2%` E2E share, AND enforces a
    persistent hard 2-attempt structural cap via a JSON world-model file.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence

from .chip_profiles import base_arch, get_arch_spec, normalize_arch, resolve_chip_profile

SCHEMA = "cuda-xray-dossier/1"
WORLD_MODEL_SCHEMA = "cuda-xray-world-model/1"
DEFAULT_MAX_DOSSIER_BYTES = 15000
DEFAULT_SOL_HEADROOM_MIN_PCT = 15.0
DEFAULT_SOL_SATURATED_PCT = 88.0
DEFAULT_E2E_SHARE_MIN_PCT = 2.0
HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS = 2

# Base stall -> transform menu (Blackwell consumer/workstation default), specialized per SM below.
STALL_TO_TRANSFORM_MENU: dict[str, str] = {
    "long_scoreboard": (
        "DRAM/L2 latency exposed: double-buffer via cp.async/TMA bulk_g2s, hoist weight loads above pdl_wait(), "
        "128-bit loads (ld.global.nc.v4), or raise CTAs/SM with __launch_bounds__(T, minB)."
    ),
    "short_scoreboard": (
        "SMEM/MUFU latency: pad SMEM stride (+1 word) or XOR-swizzle to kill bank conflicts, use butterfly "
        "__shfl_xor_sync instead of SMEM reductions, and check MUFU/sfu latency."
    ),
    "barrier": (
        "__syncthreads imbalance: warp-specialize producer/consumer (mbarrier / named bar.sync), "
        "double-buffer tiles to cut per-tile syncs, and balance chunks across warps."
    ),
    "mio_throttle": (
        "MIO queue full (SMEM/shuffle/special ops): widen to ld.shared.v4 (LDS.128), reduce once per tile "
        "instead of per element, and move read-only lookup tables to registers/__constant__."
    ),
    "lg_throttle": (
        "LSU queue full of narrow global ops: coalesce to 128-bit ld.global.nc.v4 or TMA bulk copies, "
        "batch per-thread loads, and avoid per-element atomics."
    ),
    "wait": (
        "Fixed-latency dependency chains: keep 2-4 independent accumulators (ILP), interleave MMA issue "
        "with memory loads, and unroll the inner K loop."
    ),
    "not_selected": (
        "Eligible warps ready but not issued (issue-bound, healthy occupancy): cut instruction count "
        "(dp4a/mma.sync vs scalar, cheaper address math); higher occupancy alone will NOT help."
    ),
    "math_pipe_throttle": (
        "FMA/tensor pipe saturated: move to wider mma.sync (int8 k32 / fp8 e4m3 k32 / nvfp4 e2m1 k64) "
        "or eliminate redundant math; near compute roofline switch to a byte-volume or algorithmic lever."
    ),
    "sm_underfill": (
        "Grid < 1 wave of SMs: exact split-K or row-split to >= 1 full wave of SMs, persistent CTAs, "
        "gated dynamically by device sm_count."
    ),
    "graph_launch_overhead": (
        "Host/graph launch gap: fuse micro-kernels into persistent/fused kernels, capture into CUDA Graphs, "
        "chain dependent launches with PDL (sm_120+/sm_121+), and remove in-loop cudaStreamSynchronize."
    ),
}

# Architecture-specific overrides so prescriptions never recommend unavailable ISA features.
ARCH_STALL_MENUS: dict[str, dict[str, str]] = {
    "sm_86": {
        **STALL_TO_TRANSFORM_MENU,
        "long_scoreboard": (
            "DRAM/L2 latency exposed (Ampere sm_86, small 5-6 MiB L2): double-buffer via cp.async (LDGSTS) "
            "into SMEM, widen to 128-bit ld.global.nc.v4, and tune __launch_bounds__ within 16 blocks/SM cap."
        ),
        "lg_throttle": (
            "LSU queue full of narrow global ops (sm_86): coalesce to 128-bit ld.global.nc.v4 or cp.async.cg "
            "(no TMA on sm_86), batch per-thread loads, and avoid per-element atomics."
        ),
        "math_pipe_throttle": (
            "FMA/tensor pipe saturated (sm_86): move to warp mma.sync FP16/BF16/INT8 (no native FP8/NVFP4 "
            "MMA on sm_86) or cut redundant dequant/scalar ops."
        ),
        "graph_launch_overhead": (
            "Host/graph launch gap (sm_86): fuse micro-kernels, capture steady-state loops in CUDA Graphs, "
            "and remove in-loop cudaStreamSynchronize (no PDL on sm_86)."
        ),
    },
    "sm_89": {
        **STALL_TO_TRANSFORM_MENU,
        "long_scoreboard": (
            "DRAM/L2 latency exposed (Ada sm_89, 64-96 MiB L2): exploit L2 persistence/pinning, double-buffer "
            "via cp.async (LDGSTS), widen to 128-bit loads, and tune CTAs/SM (24 blocks/SM max)."
        ),
        "lg_throttle": (
            "LSU queue full of narrow global ops (sm_89): coalesce to 128-bit ld.global.nc.v4 or cp.async "
            "(no TMA on sm_89), batch per-thread loads, and avoid per-element atomics."
        ),
        "math_pipe_throttle": (
            "FMA/tensor pipe saturated (sm_89): use native FP8 mma.sync.m16n8k32 (QMMA) or INT8 k32 "
            "(no native NVFP4 on sm_89); near roofline switch to byte-volume reduction."
        ),
        "graph_launch_overhead": (
            "Host/graph launch gap (sm_89): fuse micro-kernels, capture into CUDA Graphs, and cut host syncs "
            "(no PDL on sm_89)."
        ),
    },
    "sm_120": dict(STALL_TO_TRANSFORM_MENU),
    "sm_121": {
        **STALL_TO_TRANSFORM_MENU,
        "long_scoreboard": (
            "Unified memory latency/BW exposed (GB10 sm_121, ~273 GB/s LPDDR5X, 48 SMs): minimize DRAM bytes "
            "(fuse producers/consumers, keep activations in L2/SMEM), double-buffer via cp.async/TMA (sm_121a), "
            "and use 128-bit coalesced loads."
        ),
        "sm_underfill": (
            "Grid < 48 SMs on GB10 (sm_121): split-K or row-split to >= 48 CTAs without blowing unified-memory "
            "working set out of L2."
        ),
    },
}


def get_arch_stall_menu(arch: str) -> dict[str, str]:
    return dict(ARCH_STALL_MENUS[base_arch(arch)])


def _menu_key(stall: str) -> str:
    k = str(stall or "").lower().strip()
    k = re.sub(r"^(?:stall_|smsp__(?:average_warps_|warp_)?issue_stalled_)", "", k)
    k = re.sub(r"(?:_per_warp_active|_per_issue_active)?(?:\.(?:pct|ratio|sum|avg).*)?$", "", k)
    return k


def stall_transform_hints(
    arch: str,
    stalls: Sequence[dict[str, Any]] | None,
    *,
    grid_ctas: int | None = None,
    sm_count: int | None = None,
    host_gap_pct: float | None = None,
    min_stall_pct: float = 10.0,
    max_lines: int = 8,
) -> list[dict[str, Any]]:
    """Map top stalls, SM underfill, and host/graph gaps to architecture-valid prescriptions."""
    menu = get_arch_stall_menu(arch)
    ordered = sorted(
        list(stalls or []),
        key=lambda s: float(s.get("value") or 0.0),
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, st in enumerate(ordered):
        key = _menu_key(str(st.get("stall") or st.get("metric") or ""))
        val = float(st.get("value") or 0.0)
        if key in seen or key not in menu:
            continue
        if val < min_stall_pct and not (idx < 3 and val > 0):
            continue
        seen.add(key)
        out.append({
            "key": key,
            "value": val,
            "unit": str(st.get("unit") or "%"),
            "prescription": menu[key],
        })
    if grid_ctas is not None and sm_count and 0 < grid_ctas < sm_count:
        out.append({
            "key": "sm_underfill",
            "value": round(100.0 * grid_ctas / sm_count, 1),
            "unit": "% SM fill",
            "prescription": menu["sm_underfill"],
        })
    if host_gap_pct is not None and host_gap_pct >= 10.0:
        out.append({
            "key": "graph_launch_overhead",
            "value": round(float(host_gap_pct), 2),
            "unit": "% wall gap",
            "prescription": menu["graph_launch_overhead"],
        })
    return out[:max_lines]


# --------------------------------------------------------------------------- Persistent World Model (2-Attempt Cap)

def load_world_model(path: Path | str | None, *, target: str = "", arch: str = "") -> dict[str, Any]:
    """Load persistent world-model JSON tracking optimization attempts for a kernel."""
    if path and Path(path).is_file():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("attempts"), list):
            if target and not data.get("target"):
                data["target"] = target
            if arch and not data.get("arch"):
                data["arch"] = arch
            return data
    return {
        "schema": WORLD_MODEL_SCHEMA,
        "target": target,
        "arch": arch,
        "attempts": [],
    }


def save_world_model(path: Path | str, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def record_attempt(
    path: Path | str,
    *,
    target: str,
    attempt_id: str,
    kind: str,
    hypothesis: str,
    status: str,
    arch: str = "",
    delta: str = "",
    why: str = "",
) -> dict[str, Any]:
    """Persistently record one optimization attempt into the world-model JSON."""
    if kind not in ("structural", "param"):
        raise ValueError(f"Invalid attempt kind {kind!r}; expected 'structural' or 'param'")
    norm_status = status.strip().upper()
    if norm_status not in ("KEEP", "REJECT", "FAIL", "FAILED", "REVERT", "CONDITIONAL", "PENDING"):
        raise ValueError(f"Invalid attempt status {status!r}")
    wm = load_world_model(path, target=target, arch=arch)
    wm["attempts"].append({
        "id": attempt_id,
        "target": target,
        "arch": arch,
        "kind": kind,
        "hypothesis": hypothesis.strip()[:200],
        "status": norm_status,
        "delta": delta.strip()[:120],
        "why": why.strip()[:200],
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    save_world_model(path, wm)
    return wm


def count_failed_structural_attempts(wm: dict[str, Any], *, target: str | None = None) -> int:
    """Count failed structural attempts (filtered to `target` if records carry per-target tags)."""
    failed_states = {"REJECT", "FAIL", "FAILED", "REVERT"}
    cnt = 0
    for a in wm.get("attempts") or []:
        if str(a.get("kind") or "structural").lower() != "structural":
            continue
        if str(a.get("status") or "").upper() not in failed_states:
            continue
        rec_target = a.get("target") or wm.get("target")
        if target and rec_target and rec_target != target:
            continue
        cnt += 1
    return cnt


# --------------------------------------------------------------------------- Hard Pre-Gate

def evaluate_pre_gate(
    *,
    sol_bw_pct: float | None = None,
    sol_compute_pct: float | None = None,
    e2e_share_pct: float | None = None,
    overlap_ratio: float | None = None,
    failed_structural_attempts: int = 0,
    sol_headroom_min_pct: float = DEFAULT_SOL_HEADROOM_MIN_PCT,
    sol_saturated_pct: float = DEFAULT_SOL_SATURATED_PCT,
    e2e_share_min_pct: float = DEFAULT_E2E_SHARE_MIN_PCT,
    max_failed_attempts: int = HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS,
    hypothesis_class: str = "structural",
) -> dict[str, Any]:
    """Enforce >=15% SOL headroom OR >=2% E2E share and persistent hard 2-attempt cap."""
    # Hard ceiling on max_failed_attempts: never allow exceeding 2 by accident unless explicitly overridden <= 2.
    eff_max_attempts = min(int(max_failed_attempts), HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS)
    if eff_max_attempts < 1:
        eff_max_attempts = HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS

    raw_share = e2e_share_pct
    eff_share = e2e_share_pct
    if overlap_ratio is not None:
        if overlap_ratio <= 0:
            raise ValueError(f"overlap_ratio must be > 0, got {overlap_ratio!r}")
        if e2e_share_pct is not None:
            eff_share = round(float(e2e_share_pct) / float(overlap_ratio), 3)

    sol_vals = [float(v) for v in (sol_bw_pct, sol_compute_pct) if v is not None]
    max_sol = round(max(sol_vals), 2) if sol_vals else None
    sol_headroom = round(100.0 - max_sol, 2) if max_sol is not None else None
    warnings: list[str] = []

    base_out = {
        "max_sol_pct": max_sol,
        "sol_headroom_pct": sol_headroom,
        "e2e_share_pct": eff_share,
        "raw_e2e_share_pct": raw_share,
        "overlap_ratio": overlap_ratio,
        "failed_structural_attempts": int(failed_structural_attempts),
        "max_failed_attempts": eff_max_attempts,
        "hypothesis_class": hypothesis_class,
        "warnings": warnings,
    }

    # 1. Persistent hard two-attempt cap
    if failed_structural_attempts >= eff_max_attempts:
        return {
            **base_out,
            "passed": False,
            "status": "BLOCK_HARD_STOP_ATTEMPTS",
            "reason": (
                f"Persistent hard stop: {failed_structural_attempts} failed structural attempts >= "
                f"hard cap {eff_max_attempts}. Stop micro-tweaking this kernel; pivot to another bottleneck or architectural lever."
            ),
        }

    # 2. SOL saturation check for structural tweaks (unless byte-volume / algorithmic lever)
    if (
        max_sol is not None
        and max_sol >= sol_saturated_pct
        and hypothesis_class not in ("byte_volume", "algorithmic", "fusion")
    ):
        return {
            **base_out,
            "passed": False,
            "status": "BLOCK_SOL_SATURATED",
            "reason": (
                f"SOL saturated at {max_sol:.1f}% (>= {sol_saturated_pct:.1f}%): micro-kernel tweaks cannot add headroom. "
                "Switch to byte_volume, fusion, or algorithmic lever (or another bottleneck kernel)."
            ),
        }

    # 3. Core headroom OR E2E share gate: require >=15% SOL headroom OR >=2% E2E share
    headroom_ok = sol_headroom is not None and sol_headroom >= sol_headroom_min_pct
    share_ok = eff_share is not None and eff_share >= e2e_share_min_pct

    if sol_headroom is not None or eff_share is not None:
        if not (headroom_ok or share_ok):
            h_txt = f"{sol_headroom:.1f}% < {sol_headroom_min_pct:.1f}%" if sol_headroom is not None else "unmeasured"
            s_txt = f"{eff_share:.2f}% < {e2e_share_min_pct:.1f}%" if eff_share is not None else "unmeasured"
            return {
                **base_out,
                "passed": False,
                "status": "BLOCK_INSUFFICIENT_ROI",
                "reason": (
                    f"Pre-gate blocked: neither SOL headroom ({h_txt}) nor E2E share ({s_txt}) meets threshold "
                    f"(>= {sol_headroom_min_pct:.0f}% SOL headroom OR >= {e2e_share_min_pct:.0f}% E2E share)."
                ),
            }
        return {
            **base_out,
            "passed": True,
            "status": "PASS",
            "reason": (
                "Pre-gate passed: "
                + ("SOL headroom >= 15%" if headroom_ok else "")
                + (" and " if headroom_ok and share_ok else "")
                + ("E2E share >= 2%" if share_ok else "")
                + f" (attempts {failed_structural_attempts}/{eff_max_attempts})."
            ),
        }

    warnings.append("Neither SOL% nor E2E share% supplied; attach Nsight profile data before spending optimization turns.")
    return {
        **base_out,
        "passed": True,
        "status": "PASS_UNMEASURED",
        "reason": "Pre-gate passed unmeasured (no SOL% or E2E share supplied; verify with profiler).",
    }


# --------------------------------------------------------------------------- Brace-matched Kernel Source Extractor

def extract_kernel_source(source_path: Path | str, kernel_name: str, *, max_lines: int = 160) -> dict[str, Any]:
    """Extract only the target kernel definition via brace matching."""
    p = Path(source_path)
    if not p.is_file():
        return {"found": False, "path": str(p), "start_line": 0, "end_line": 0, "code": ""}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    rx = re.compile(rf"\b{re.escape(kernel_name)}\s*\(")
    def_idx: int | None = None
    for idx, ln in enumerate(lines):
        if ln.lstrip().startswith("//"):
            continue
        if not rx.search(ln):
            continue
        if "<<<" in ln:
            continue
        window = "\n".join(lines[idx : min(len(lines), idx + 12)])
        if "{" in window:
            def_idx = idx
            break
    if def_idx is None:
        return {"found": False, "path": str(p), "start_line": 0, "end_line": 0, "code": ""}

    start = def_idx
    for j in range(def_idx - 1, max(-1, def_idx - 8), -1):
        s = lines[j].strip()
        if not s or s.endswith(("}", ";")):
            break
        if any(tok in s for tok in ("template", "__global__", "__device__", "__launch_bounds__", "extern")):
            start = j
        else:
            break

    depth = 0
    seen_open = False
    end = def_idx
    for k in range(def_idx, len(lines)):
        clean = lines[k].split("//", 1)[0]
        for ch in clean:
            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth <= 0:
                    end = k
                    break
        else:
            end = k
            continue
        break

    snippet = lines[start : end + 1]
    truncated = False
    if len(snippet) > max_lines:
        snippet = snippet[: max_lines - 1] + [f"// ... [{len(snippet) - (max_lines - 1)} lines truncated]"]
        truncated = True
    return {
        "found": True,
        "path": str(p),
        "start_line": start + 1,
        "end_line": end + 1,
        "truncated": truncated,
        "code": "\n".join(snippet),
    }


# --------------------------------------------------------------------------- Dossier Assembly

def build_dossier(
    *,
    kernel_name: str,
    arch: str = "sm_120a",
    chip: str | None = None,
    analysis: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    source_path: Path | str | None = None,
    sol_bw_pct: float | None = None,
    sol_compute_pct: float | None = None,
    e2e_share_pct: float | None = None,
    overlap_ratio: float | None = None,
    grid_ctas: int | None = None,
    host_gap_pct: float | None = None,
    world_model_path: Path | str | None = None,
    hypothesis: str = "",
    hypothesis_class: str = "structural",
    max_bytes: int = DEFAULT_MAX_DOSSIER_BYTES,
) -> dict[str, Any]:
    """Combine static SASS/PTX analysis, profiler stalls/SOL, arch transform menu, and pre-gate into a compact dossier."""
    norm_arch = normalize_arch(arch)
    arch_spec = get_arch_spec(norm_arch)
    chip_prof = resolve_chip_profile(chip) if chip else None

    # Match kernel entry from static analysis
    k_analysis: dict[str, Any] | None = None
    if analysis and isinstance(analysis.get("kernels"), list):
        for k in analysis["kernels"]:
            if k.get("kernel") == kernel_name or k.get("short_name") == kernel_name or kernel_name.lower() in str(k.get("kernel", "")).lower():
                k_analysis = k
                break
        if k_analysis is None and analysis["kernels"]:
            k_analysis = analysis["kernels"][0]

    # Extract profiler metrics (NCU + NSYS timeline)
    km = (profile or {}).get("kernel_metrics") if isinstance(profile, dict) else None
    tl = (profile or {}).get("timeline") if isinstance(profile, dict) else None
    missing_metrics = list((profile or {}).get("missing_metrics") or [])

    eff_sol_bw = sol_bw_pct if sol_bw_pct is not None else (km.get("sol_bw_pct") if km else None)
    eff_sol_sm = sol_compute_pct if sol_compute_pct is not None else (km.get("sol_compute_pct") if km else None)
    eff_overlap = overlap_ratio if overlap_ratio is not None else (tl.get("overlap_ratio") if tl else None)
    eff_host_gap = host_gap_pct if host_gap_pct is not None else (tl.get("host_gap_pct") if tl else None)

    eff_share = e2e_share_pct
    if eff_share is None and tl and isinstance(tl.get("top_kernels"), list):
        for tk in tl["top_kernels"]:
            if tk.get("kernel") == kernel_name or tk.get("short_name") == kernel_name or kernel_name.lower() in str(tk.get("kernel", "")).lower():
                eff_share = tk.get("exclusive_share_pct") if tk.get("exclusive_share_pct") is not None else tk.get("raw_share_pct")
                eff_overlap = None  # already exclusive
                break

    stalls = (km.get("top_stalls") if km else None) or []
    wm = load_world_model(world_model_path, target=kernel_name, arch=norm_arch)
    failed_attempts = count_failed_structural_attempts(wm, target=kernel_name)

    gate = evaluate_pre_gate(
        sol_bw_pct=eff_sol_bw,
        sol_compute_pct=eff_sol_sm,
        e2e_share_pct=eff_share,
        overlap_ratio=eff_overlap,
        failed_structural_attempts=failed_attempts,
        hypothesis_class=hypothesis_class,
    )

    sm_count = chip_prof.sm_count if chip_prof else None
    hints = stall_transform_hints(
        norm_arch,
        stalls,
        grid_ctas=grid_ctas,
        sm_count=sm_count,
        host_gap_pct=eff_host_gap,
    )

    src_extract = extract_kernel_source(source_path, kernel_name) if source_path else {"found": False}

    md_lines: list[str] = [
        f"# CUDA X-Ray Kernel Dossier: `{kernel_name}` (`{norm_arch}` · {chip_prof.display_name if chip_prof else arch_spec.family})",
        "",
        "## 1. Pre-Gate & Hard Attempt Cap",
        f"- **Status:** `{gate['status']}` (`passed={gate['passed']}`) — {gate['reason']}",
        f"- **Metrics:** max_SOL=`{gate['max_sol_pct']}`% | headroom=`{gate['sol_headroom_pct']}`% | "
        f"e2e_share=`{gate['e2e_share_pct']}`% | failed_structural=`{gate['failed_structural_attempts']}/{gate['max_failed_attempts']}`",
    ]
    if hypothesis:
        md_lines.append(f"- **Hypothesis ({hypothesis_class}):** {hypothesis}")

    md_lines.extend(["", "## 2. Static Compiler / SASS / PTX Forensics"])
    if k_analysis:
        occ = k_analysis.get("occupancy") or {}
        rc = occ.get("next_register_cliff") or {}
        sc = occ.get("next_smem_cliff") or {}
        inst = k_analysis.get("instructions") or {}
        md_lines.extend([
            f"- **Resources:** regs=`{k_analysis['registers']}` (eff `{occ.get('effective_registers_per_thread')}`/thr), "
            f"SMEM=`{k_analysis['smem_bytes']}` B (+`{k_analysis.get('dynamic_smem_bytes', 0)}` B dyn), "
            f"spills=`{k_analysis['spill_stores']}B st / {k_analysis['spill_loads']}B ld`, "
            f"stack=`{k_analysis['stack_bytes']}` B, BAR.SYNC=`{k_analysis['bar_sync_count']}` (inst source: `{inst.get('source')}`)",
            f"- **Theoretical Occupancy:** `{occ.get('theoretical_occupancy_pct')}`% "
            f"(`{occ.get('active_blocks_per_sm')}` blocks/SM, `{occ.get('active_warps_per_sm')}/{occ.get('max_warps_per_sm')}` warps/SM; "
            f"limiters: `{', '.join(occ.get('limiting_factors') or [])}`)",
            f"- **Next Register Cliff:** {rc.get('note', 'n/a')}",
            f"- **Next SMEM Byte Cliff:** {sc.get('note', 'n/a')}",
        ])
        for h in k_analysis.get("heuristics") or []:
            md_lines.append(f"- **[{h['kind'].upper()}/{h['severity']}]** {h['message']}")
        for note in k_analysis.get("fp8_nvfp4_isa_notes") or []:
            if note["level"] != "info":
                md_lines.append(f"- **ISA {note['level'].upper()}:** {note['note']}")
    else:
        md_lines.append("- No static compiler/SASS analysis supplied.")

    md_lines.extend(["", "## 3. Profiler SOL, Top-5 Warp Stalls & Roofline"])
    if km:
        roof = km.get("roofline") or {}
        md_lines.append(
            f"- **SOL:** BW=`{eff_sol_bw}`% | Compute=`{eff_sol_sm}`% | Achieved Occ=`{km.get('achieved_occupancy_pct')}`% | "
            f"L1=`{km.get('l1_hit_pct')}`% | L2=`{km.get('l2_hit_pct')}`% | Dur=`{km.get('duration_us')}` us"
        )
        if roof.get("roofline_floor_us") is not None:
            md_lines.append(
                f"- **DRAM Roofline:** measured=`{roof.get('dram_bytes_measured')}` B | floor=`{roof.get('roofline_floor_us')}` us | "
                f"gap=`{roof.get('roofline_gap_ratio')}`x | amp=`{roof.get('dram_amplification_ratio')}`x"
            )
        if stalls:
            md_lines.append("- **Top-5 Stalls:** " + ", ".join(f"`{s['stall']}`={s['value']}{s.get('unit', '%')}" for s in stalls[:5]))
    else:
        md_lines.append("- No Nsight Compute metrics supplied.")
    if missing_metrics:
        md_lines.append(f"- **Missing Metrics (explicit):** `{', '.join(missing_metrics)}`")

    md_lines.extend(["", f"## 4. Architecture Transform Menu (`{norm_arch}` — `STALL_TO_TRANSFORM_MENU`)"])
    if hints:
        for h in hints:
            md_lines.append(f"- `{h['key']}` ({h['value']}{h['unit']}): {h['prescription']}")
    else:
        md_lines.append("- No matching stall/underfill/gap triggers above threshold.")

    md_lines.extend(["", "## 5. Persistent World-Model (Tried Hypotheses)"])
    attempts = (wm.get("attempts") or [])[-8:]
    if attempts:
        for a in attempts:
            md_lines.append(
                f"- `{a.get('id')}` [{a.get('kind')}/{a.get('status')}] {a.get('hypothesis')} "
                f"(delta={a.get('delta') or 'n/a'}; {a.get('why') or ''})"
            )
    else:
        md_lines.append(f"- None recorded yet (`failed_structural_attempts=0/{HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS}`).")

    if src_extract.get("found"):
        md_lines.extend([
            "",
            f"## 6. Target Kernel Source (`{src_extract['path']}` L{src_extract['start_line']}-L{src_extract['end_line']})",
            "```cuda",
            src_extract["code"],
            "```",
        ])

    markdown = "\n".join(md_lines).rstrip() + "\n"
    raw_bytes = markdown.encode("utf-8")
    if len(raw_bytes) > max_bytes:
        note = "\n\n[truncated to fit dossier byte budget]\n"
        keep = max(0, max_bytes - len(note.encode("utf-8")))
        markdown = raw_bytes[:keep].decode("utf-8", errors="ignore").rstrip() + note

    return {
        "schema": SCHEMA,
        "ok": gate["passed"],
        "kernel": kernel_name,
        "arch": norm_arch,
        "chip": chip_prof.chip_id if chip_prof else None,
        "gate": gate,
        "transform_hints": hints,
        "missing_metrics": missing_metrics,
        "world_model_attempts": len(wm.get("attempts") or []),
        "failed_structural_attempts": failed_attempts,
        "dossier_bytes": len(markdown.encode("utf-8")),
        "max_bytes": max_bytes,
        "within_budget": len(markdown.encode("utf-8")) <= max_bytes,
        "markdown": markdown,
    }
