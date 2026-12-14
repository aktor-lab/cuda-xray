"""Kernel optimization dossier generator, architecture-aware STALL_TO_TRANSFORM_MENU, and hard pre-gate.

Hard invariants:
  - Missing SOL% and E2E share% evidence BLOCKS (`BLOCK_MISSING_EVIDENCE`, never PASS_UNMEASURED).
  - Exact finite range validation (`0 <= pct <= 100`) and unrounded threshold comparisons.
  - Exact canonical kernel matching in NCU and static analysis (never falls back to `kernels[0]`;
    ambiguous multi-match blocks as `BLOCK_AMBIGUOUS_KERNEL`).
  - Persistent locked (`fcntl.flock`) world-model JSON required to enforce the hard 2-attempt
    structural cap; malformed or missing-schema world-model files are rejected, never silently reset.
  - Strict `< 15 KB` (<= 14,999 UTF-8 bytes) dossier cap that trims source code first while
    retaining all required diagnostic sections.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterator, Sequence

from .analyzer import demangle_short_name
from .chip_profiles import base_arch, get_arch_spec, normalize_arch, resolve_chip_profile

SCHEMA = "cuda-xray-dossier/1"
WORLD_MODEL_SCHEMA = "cuda-xray-world-model/1"
STRICT_MAX_DOSSIER_BYTES = 14999  # Strictly < 15,000 bytes (< 15 KB)
DEFAULT_SOL_HEADROOM_MIN_PCT = 15.0
DEFAULT_SOL_SATURATED_PCT = 88.0
DEFAULT_E2E_SHARE_MIN_PCT = 2.0
HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS = 2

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
            "(fuse producers/consumers, keep activations in L2/SMEM), double-buffer via cp.async/TMA, "
            "and use 128-bit coalesced loads."
        ),
        "sm_underfill": (
            "Grid < 48 SMs on GB10 (sm_121): split-K or row-split to >= 48 CTAs without blowing unified-memory "
            "working set out of L2."
        ),
    },
}


def canonical_kernel_id(name: str) -> str:
    """Canonicalize kernel symbol by demangling and stripping template args & whitespace."""
    s = str(name or "").strip()
    if not s:
        return ""
    short = demangle_short_name(s)
    # Strip balanced <...> template suffix if present
    out: list[str] = []
    depth = 0
    for ch in short:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out).strip().lower()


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


# --------------------------------------------------------------------------- Locked Persistent World Model

@contextmanager
def _locked_world_model(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = path.with_suffix(path.suffix + ".lock")
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _validate_world_model_obj(data: Any, path: Path) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"Malformed world-model {path}: expected JSON object")
    if data.get("schema") != WORLD_MODEL_SCHEMA:
        raise ValueError(f"Invalid world-model schema in {path}: expected {WORLD_MODEL_SCHEMA!r}, got {data.get('schema')!r}")
    attempts = data.get("attempts")
    if not isinstance(attempts, list):
        raise ValueError(f"Malformed world-model {path}: missing 'attempts' list")
    for idx, a in enumerate(attempts):
        if not isinstance(a, dict) or not a.get("id") or not a.get("kind") or not a.get("status"):
            raise ValueError(f"Malformed world-model attempt[{idx}] in {path}")
    return data


def load_world_model(
    path: Path | str,
    *,
    target: str = "",
    arch: str = "",
    allow_create: bool = True,
) -> dict[str, Any]:
    """Load and validate persistent world-model JSON. Never silently resets malformed JSON."""
    p = Path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable or malformed world-model JSON {p}: {exc}") from exc
        return _validate_world_model_obj(data, p)
    if not allow_create:
        raise FileNotFoundError(f"World-model file not found: {p}")
    return {
        "schema": WORLD_MODEL_SCHEMA,
        "target": target,
        "canonical_target": canonical_kernel_id(target),
        "arch": arch,
        "attempts": [],
    }


def _atomic_write_world_model(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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
    """Atomically and lock-safely append one unique optimization attempt into the world-model JSON."""
    if kind not in ("structural", "param"):
        raise ValueError(f"Invalid attempt kind {kind!r}; expected 'structural' or 'param'")
    norm_status = status.strip().upper()
    if norm_status not in ("KEEP", "REJECT", "FAIL", "FAILED", "REVERT", "CONDITIONAL", "PENDING"):
        raise ValueError(f"Invalid attempt status {status!r}")
    aid = str(attempt_id or "").strip()
    if not aid:
        raise ValueError("attempt_id must be a non-empty string")
    ctarget = canonical_kernel_id(target)
    if not ctarget:
        raise ValueError("target kernel name must be non-empty")

    p = Path(path)
    with _locked_world_model(p):
        wm = load_world_model(p, target=target, arch=arch, allow_create=True)
        for existing in wm["attempts"]:
            ex_t = canonical_kernel_id(str(existing.get("target") or wm.get("target") or ""))
            if str(existing.get("id")) == aid and ex_t == ctarget:
                raise ValueError(f"Duplicate attempt_id {aid!r} for target {target!r}")
        wm["attempts"].append({
            "id": aid,
            "target": target,
            "canonical_target": ctarget,
            "arch": arch,
            "kind": kind,
            "hypothesis": hypothesis.strip()[:200],
            "status": norm_status,
            "delta": delta.strip()[:120],
            "why": why.strip()[:200],
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        _atomic_write_world_model(p, wm)
        return wm


def count_failed_structural_attempts(wm: dict[str, Any], *, target: str | None = None) -> int:
    """Count failed structural attempts for canonicalized target."""
    failed_states = {"REJECT", "FAIL", "FAILED", "REVERT"}
    ctarget = canonical_kernel_id(target) if target else ""
    cnt = 0
    for a in wm.get("attempts") or []:
        if str(a.get("kind") or "structural").lower() != "structural":
            continue
        if str(a.get("status") or "").upper() not in failed_states:
            continue
        rec_t = canonical_kernel_id(str(a.get("canonical_target") or a.get("target") or wm.get("target") or ""))
        if ctarget and rec_t and rec_t != ctarget:
            continue
        cnt += 1
    return cnt


# --------------------------------------------------------------------------- Hard Pre-Gate (Unrounded, No Unmeasured Bypass)

def _check_pct(val: float | None, name: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number in [0, 100], got bool")
    f = float(val)
    if not math.isfinite(f) or f < 0.0 or f > 100.0:
        raise ValueError(f"{name} must be finite and in [0, 100], got {val!r}")
    return f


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
    """Enforce >=15% SOL headroom OR >=2% E2E share, 88% structural saturation veto, and persistent hard 2-attempt cap.

    Blocks whenever BOTH SOL% and E2E share% are missing (`BLOCK_MISSING_EVIDENCE`).
    Uses exact unrounded floating-point comparisons at threshold boundaries.
    """
    eff_max_attempts = min(max(1, int(max_failed_attempts)), HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS)

    bw = _check_pct(sol_bw_pct, "sol_bw_pct")
    sm = _check_pct(sol_compute_pct, "sol_compute_pct")
    raw_share = _check_pct(e2e_share_pct, "e2e_share_pct")

    eff_share = raw_share
    if overlap_ratio is not None:
        ov = float(overlap_ratio)
        if not math.isfinite(ov) or ov <= 0.0:
            raise ValueError(f"overlap_ratio must be finite and > 0, got {overlap_ratio!r}")
        if raw_share is not None:
            eff_share = raw_share / ov

    sol_vals = [v for v in (bw, sm) if v is not None]
    max_sol = max(sol_vals) if sol_vals else None
    sol_headroom = (100.0 - max_sol) if max_sol is not None else None
    warnings: list[str] = []

    base_out = {
        "max_sol_pct": round(max_sol, 4) if max_sol is not None else None,
        "sol_headroom_pct": round(sol_headroom, 4) if sol_headroom is not None else None,
        "e2e_share_pct": round(eff_share, 4) if eff_share is not None else None,
        "raw_e2e_share_pct": raw_share,
        "overlap_ratio": overlap_ratio,
        "failed_structural_attempts": int(failed_structural_attempts),
        "max_failed_attempts": eff_max_attempts,
        "hypothesis_class": hypothesis_class,
        "warnings": warnings,
    }

    # 1. Persistent hard 2-attempt structural cap (unconditional)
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

    # 2. Block missing evidence (never PASS_UNMEASURED!)
    if sol_headroom is None and eff_share is None:
        return {
            **base_out,
            "passed": False,
            "status": "BLOCK_MISSING_EVIDENCE",
            "reason": (
                "Pre-gate blocked: neither SOL% nor E2E share% evidence was supplied for this kernel. "
                "Attach matching Nsight Compute / Systems measurements before authorizing optimization."
            ),
        }

    # 3. SOL saturation veto for structural micro-tweaks (unrounded exact comparison)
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
                f"SOL saturated at {max_sol:.2f}% (>= {sol_saturated_pct:.1f}%): structural micro-kernel tweaks vetoed. "
                "Switch to byte_volume, fusion, or algorithmic lever (or another bottleneck kernel)."
            ),
        }

    # 4. Core headroom OR E2E share gate (exact unrounded comparison)
    headroom_ok = sol_headroom is not None and sol_headroom >= sol_headroom_min_pct
    share_ok = eff_share is not None and eff_share >= e2e_share_min_pct

    if not (headroom_ok or share_ok):
        h_txt = f"{sol_headroom:.3f}% < {sol_headroom_min_pct:.1f}%" if sol_headroom is not None else "unmeasured"
        s_txt = f"{eff_share:.3f}% < {e2e_share_min_pct:.1f}%" if eff_share is not None else "unmeasured"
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


# --------------------------------------------------------------------------- Exact Kernel Matching Helpers

def _match_kernel_entry(entries: Sequence[dict[str, Any]], kernel_name: str) -> tuple[dict[str, Any] | None, str]:
    """Match target kernel strictly (never falls back to entries[0]).

    Returns `(matched_entry, status)` where status is `"matched"`, `"missing"`, or `"ambiguous"`.
    """
    if not entries:
        return None, "missing"
    raw_target = str(kernel_name or "").strip()
    ctarget = canonical_kernel_id(raw_target)

    exact = [e for e in entries if str(e.get("kernel") or "").strip() == raw_target]
    if len(exact) == 1:
        return exact[0], "matched"
    if len(exact) > 1:
        return None, "ambiguous"

    canon = [
        e for e in entries
        if canonical_kernel_id(str(e.get("kernel") or e.get("short_name") or "")) == ctarget
    ]
    if len(canon) == 1:
        return canon[0], "matched"
    if len(canon) > 1:
        return None, "ambiguous"
    return None, "missing"


def extract_kernel_source(source_path: Path | str, kernel_name: str, *, max_lines: int = 160) -> dict[str, Any]:
    """Extract only the target kernel definition via brace matching."""
    p = Path(source_path)
    if not p.is_file():
        return {"found": False, "path": str(p), "start_line": 0, "end_line": 0, "code": ""}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    rx = re.compile(rf"\b{re.escape(kernel_name)}\s*\(")
    def_idx: int | None = None
    for idx, ln in enumerate(lines):
        if ln.lstrip().startswith("//") or not rx.search(ln) or "<<<" in ln:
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


def _trim_utf8_bytes(text: str, max_bytes: int) -> str:
    """Safely trim UTF-8 text to strictly <= max_bytes without splitting multi-byte characters."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix = "\n[truncated to fit <15 KB dossier budget]\n"
    suf_b = suffix.encode("utf-8")
    keep = max(0, max_bytes - len(suf_b))
    # Back off if slicing landed in the middle of a UTF-8 continuation byte (10xxxxxx)
    while keep > 0 and (raw[keep] & 0xC0) == 0x80:
        keep -= 1
    return raw[:keep].decode("utf-8").rstrip() + suffix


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
    max_bytes: int = STRICT_MAX_DOSSIER_BYTES,
) -> dict[str, Any]:
    """Combine matched SASS/PTX analysis, matched profiler stalls/SOL, arch menu, and hard pre-gate into a <15 KB dossier."""
    norm_arch = normalize_arch(arch)
    arch_spec = get_arch_spec(norm_arch)
    chip_prof = resolve_chip_profile(chip) if chip else None
    eff_max_bytes = min(max(1024, int(max_bytes)), STRICT_MAX_DOSSIER_BYTES)

    # 1. Persistent world-model requirement & strict validation
    if world_model_path is None:
        gate = {
            "passed": False,
            "status": "BLOCK_MISSING_WORLD_MODEL",
            "reason": "Persistent --world-model path is required to enforce the hard 2-attempt structural cap.",
            "max_sol_pct": None,
            "sol_headroom_pct": None,
            "e2e_share_pct": None,
            "failed_structural_attempts": None,
            "max_failed_attempts": HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS,
            "warnings": [],
        }
        return {
            "schema": SCHEMA,
            "ok": False,
            "authorized": False,
            "kernel": kernel_name,
            "arch": norm_arch,
            "chip": chip_prof.chip_id if chip_prof else None,
            "gate": gate,
            "transform_hints": [],
            "missing_metrics": [],
            "world_model_attempts": 0,
            "failed_structural_attempts": None,
            "dossier_bytes": 0,
            "max_bytes": eff_max_bytes,
            "within_budget": True,
            "markdown": f"# CUDA X-Ray Kernel Dossier: `{kernel_name}`\n\n- **Status:** `BLOCK_MISSING_WORLD_MODEL` — {gate['reason']}\n",
        }

    wm_path = Path(world_model_path)
    try:
        with _locked_world_model(wm_path):
            wm = load_world_model(wm_path, target=kernel_name, arch=norm_arch, allow_create=True)
    except ValueError as exc:
        gate = {
            "passed": False,
            "status": "BLOCK_INVALID_WORLD_MODEL",
            "reason": str(exc),
            "max_sol_pct": None,
            "sol_headroom_pct": None,
            "e2e_share_pct": None,
            "failed_structural_attempts": None,
            "max_failed_attempts": HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS,
            "warnings": [],
        }
        return {
            "schema": SCHEMA,
            "ok": False,
            "authorized": False,
            "kernel": kernel_name,
            "arch": norm_arch,
            "chip": chip_prof.chip_id if chip_prof else None,
            "gate": gate,
            "transform_hints": [],
            "missing_metrics": [],
            "world_model_attempts": 0,
            "failed_structural_attempts": None,
            "dossier_bytes": 0,
            "max_bytes": eff_max_bytes,
            "within_budget": True,
            "markdown": f"# CUDA X-Ray Kernel Dossier: `{kernel_name}`\n\n- **Status:** `BLOCK_INVALID_WORLD_MODEL` — {gate['reason']}\n",
        }

    failed_attempts = count_failed_structural_attempts(wm, target=kernel_name)

    # 2. Strict kernel matching in static analysis & profiler (NEVER fall back to kernels[0]!)
    k_analysis: dict[str, Any] | None = None
    analysis_match_status = "none"
    if analysis and isinstance(analysis.get("kernels"), list):
        k_analysis, analysis_match_status = _match_kernel_entry(analysis["kernels"], kernel_name)

    km_root = (profile or {}).get("kernel_metrics") if isinstance(profile, dict) else None
    tl = (profile or {}).get("timeline") if isinstance(profile, dict) else None
    missing_metrics = list((profile or {}).get("missing_metrics") or [])

    matched_km: dict[str, Any] | None = None
    ncu_match_status = "none"
    if isinstance(km_root, dict):
        if isinstance(km_root.get("kernels"), list) and km_root["kernels"]:
            matched_km, ncu_match_status = _match_kernel_entry(km_root["kernels"], kernel_name)
        elif any(km_root.get(k) is not None for k in ("sol_bw_pct", "sol_compute_pct")):
            # Single summary dict without kernels list: accept only if its kernel matches or is unspecified
            km_k = km_root.get("kernel")
            if not km_k or canonical_kernel_id(str(km_k)) == canonical_kernel_id(kernel_name):
                matched_km = km_root
                ncu_match_status = "matched"
            else:
                ncu_match_status = "missing"

    matched_tl: dict[str, Any] | None = None
    tl_match_status = "none"
    if isinstance(tl, dict) and isinstance(tl.get("top_kernels"), list) and tl["top_kernels"]:
        matched_tl, tl_match_status = _match_kernel_entry(tl["top_kernels"], kernel_name)

    eff_sol_bw = sol_bw_pct if sol_bw_pct is not None else (matched_km.get("sol_bw_pct") if matched_km else None)
    eff_sol_sm = sol_compute_pct if sol_compute_pct is not None else (matched_km.get("sol_compute_pct") if matched_km else None)
    eff_overlap = overlap_ratio
    eff_share = e2e_share_pct
    if eff_share is None and matched_tl is not None:
        if matched_tl.get("exclusive_share_pct") is not None:
            eff_share = matched_tl["exclusive_share_pct"]
            eff_overlap = None
        else:
            eff_share = matched_tl.get("raw_share_pct")
    eff_host_gap = host_gap_pct if host_gap_pct is not None else (tl.get("host_gap_pct") if tl else None)

    if ncu_match_status == "ambiguous" or tl_match_status == "ambiguous" or analysis_match_status == "ambiguous":
        gate = {
            "passed": False,
            "status": "BLOCK_AMBIGUOUS_KERNEL",
            "reason": (
                f"Ambiguous kernel match for {kernel_name!r} "
                f"(analysis={analysis_match_status}, ncu={ncu_match_status}, timeline={tl_match_status}). "
                "Specify the exact mangled or disambiguated kernel name."
            ),
            "max_sol_pct": None,
            "sol_headroom_pct": None,
            "e2e_share_pct": None,
            "failed_structural_attempts": failed_attempts,
            "max_failed_attempts": HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS,
            "warnings": [],
        }
    else:
        gate = evaluate_pre_gate(
            sol_bw_pct=eff_sol_bw,
            sol_compute_pct=eff_sol_sm,
            e2e_share_pct=eff_share,
            overlap_ratio=eff_overlap,
            failed_structural_attempts=failed_attempts,
            hypothesis_class=hypothesis_class,
        )

    stalls = (matched_km.get("top_stalls") if matched_km else None) or []
    sm_count = chip_prof.sm_count if chip_prof else None
    hints = stall_transform_hints(
        norm_arch,
        stalls,
        grid_ctas=grid_ctas,
        sm_count=sm_count,
        host_gap_pct=eff_host_gap,
    )
    src_extract = extract_kernel_source(source_path, kernel_name) if source_path else {"found": False}

    def _render(code_line_limit: int) -> str:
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
                f"SMEM=`{k_analysis['smem_bytes']}` B (+`{k_analysis.get('dynamic_smem_bytes', 0)}` B dyn, +{occ.get('reserved_smem_per_block_bytes', 1024)} B rsvd), "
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
            md_lines.append(f"- No matching static compiler/SASS entry (status=`{analysis_match_status}`).")

        md_lines.extend(["", "## 3. Profiler SOL, Top-5 Warp Stalls & Roofline"])
        if matched_km:
            roof = matched_km.get("roofline") or {}
            md_lines.append(
                f"- **SOL:** DRAM_BW=`{eff_sol_bw}`% | Mem=`{matched_km.get('sol_memory_pct')}`% | Compute=`{eff_sol_sm}`% | "
                f"Achieved Occ=`{matched_km.get('achieved_occupancy_pct')}`% | L1=`{matched_km.get('l1_hit_pct')}`% | "
                f"L2=`{matched_km.get('l2_hit_pct')}`% | Dur=`{matched_km.get('duration_us')}` us"
            )
            if roof.get("roofline_floor_us") is not None:
                md_lines.append(
                    f"- **DRAM Roofline:** measured=`{roof.get('dram_bytes_measured')}` B | floor=`{roof.get('roofline_floor_us')}` us | "
                    f"gap=`{roof.get('roofline_gap_ratio')}`x | amp=`{roof.get('dram_amplification_ratio')}`x"
                )
            if stalls:
                md_lines.append("- **Top-5 Stalls:** " + ", ".join(f"`{s['stall']}`={s['value']}{s.get('unit', '%')}" for s in stalls[:5]))
        else:
            md_lines.append(f"- No matching Nsight Compute metrics for `{kernel_name}` (status=`{ncu_match_status}`).")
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

        if src_extract.get("found") and code_line_limit > 0:
            code_lines = src_extract["code"].splitlines()
            if len(code_lines) > code_line_limit:
                kept = code_lines[: max(1, code_line_limit - 1)]
                kept.append(f"// ... [{len(code_lines) - len(kept)} lines omitted for <15 KB budget]")
                code_text = "\n".join(kept)
            else:
                code_text = src_extract["code"]
            md_lines.extend([
                "",
                f"## 6. Target Kernel Source (`{src_extract['path']}` L{src_extract['start_line']}-L{src_extract['end_line']})",
                "```cuda",
                code_text,
                "```",
            ])
        return "\n".join(md_lines).rstrip() + "\n"

    # Trim kernel source code progressively FIRST so required sections 1..5 are always preserved!
    markdown = ""
    for limit in (160, 80, 30, 10, 0):
        markdown = _render(limit)
        if len(markdown.encode("utf-8")) <= eff_max_bytes:
            break
    if len(markdown.encode("utf-8")) > eff_max_bytes:
        markdown = _trim_utf8_bytes(markdown, eff_max_bytes)

    dossier_bytes = len(markdown.encode("utf-8"))
    dossier_digest = hashlib.sha256(
        json.dumps(
            {"kernel": kernel_name, "arch": norm_arch, "gate": gate, "world_model": str(wm_path)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return {
        "schema": SCHEMA,
        "ok": bool(gate["passed"]),
        "authorized": bool(gate["passed"]),
        "dossier_digest": dossier_digest,
        "kernel": kernel_name,
        "canonical_kernel": canonical_kernel_id(kernel_name),
        "arch": norm_arch,
        "chip": chip_prof.chip_id if chip_prof else None,
        "gate": gate,
        "transform_hints": hints,
        "missing_metrics": missing_metrics,
        "world_model_path": str(wm_path),
        "world_model_attempts": len(wm.get("attempts") or []),
        "failed_structural_attempts": failed_attempts,
        "dossier_bytes": dossier_bytes,
        "max_bytes": eff_max_bytes,
        "within_budget": dossier_bytes <= eff_max_bytes,
        "markdown": markdown,
    }
