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
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import Any, Iterator, Sequence

from .analyzer import demangle_short_name
from .chip_profiles import base_arch, get_arch_spec, normalize_arch, resolve_chip_profile
from .toolchain import (
    build_unprivileged_fallback_guidance,
    detect_wsl2,
    format_ncu_permission_warning,
    ncu_permission_remediation,
    nsys_no_kernel_remediation,
)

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
    "sm_120": {
        **STALL_TO_TRANSFORM_MENU,
        "long_scoreboard": (
            "DRAM/L2 latency exposed (Blackwell sm_120): double-buffer via cp.async/TMA bulk_g2s, hoist independent "
            "loads above pdl_wait(), widen to 128-bit ld.global.nc.v4 or 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.u32 "
            "for cold streaming read-only buffers, or raise CTAs/SM with __launch_bounds__(T, minB)."
        ),
        "lg_throttle": (
            "LSU queue full of narrow global ops (sm_120): coalesce to 128-bit ld.global.nc.v4, Blackwell 256-bit "
            "v8.u32 (LDG.256), or TMA bulk copies; batch per-thread loads and avoid per-element atomics."
        ),
    },
    "sm_121": {
        **STALL_TO_TRANSFORM_MENU,
        "long_scoreboard": (
            "Unified coherent memory latency/BW exposed (Blackwell unified SoC sm_121): "
            "minimize off-L2 bytes (fuse producers/consumers), benchmark 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.u32 "
            "vs cp.async on cold streaming read-only buffers >~67% of L2 (never evict_first on frequently reused inputs or warm intermediates), "
            "and reset persisting L2 (cuCtxResetPersistingL2Cache) before large compute-bound kernels."
        ),
        "lg_throttle": (
            "LSU queue full of narrow global ops (sm_121): coalesce to 128-bit uint4/float4 (LDG.128) or Blackwell "
            "256-bit v8.u32 (LDG.256) loads; avoid scalar 32b/64b vector loops and per-element atomics."
        ),
        "sm_underfill": (
            "Grid underfills target SM count on unified Blackwell SoC (sm_121): split-K or row-split to cover all "
            "device SMs without blowing the unified-memory working set out of L2."
        ),
    },
}


def build_sku_roofline_advisories(
    arch: str,
    chip_prof: Any | None = None,
    k_analysis: dict[str, Any] | None = None,
    matched_km: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build universal SKU/L2-driven advisories from curated chip metadata (never hardcoded to one SKU)."""
    advisories: list[dict[str, Any]] = []
    b_arch = base_arch(arch)
    l2_mib = getattr(chip_prof, "l2_cache_mib", None) if chip_prof is not None else None
    sm_count = getattr(chip_prof, "sm_count", None) if chip_prof is not None else None
    peak_bw = getattr(chip_prof, "peak_dram_bw_gbs", None) if chip_prof is not None else None
    is_unified = bool(getattr(chip_prof, "unified_memory", False)) if chip_prof is not None else (b_arch == "sm_121")

    inst = (k_analysis or {}).get("instructions") or {}
    gl = inst.get("global_loads") or {}
    cph = inst.get("cache_policy_hints") or {}

    if is_unified or (l2_mib is not None and l2_mib <= 32.0):
        eff_l2 = float(l2_mib) if l2_mib is not None else None
        cold_thresh = round(eff_l2 * 0.67, 1) if eff_l2 is not None else None
        l2_desc = f"{eff_l2:g} MiB L2" if eff_l2 is not None else "small/unified L2"
        thresh_desc = f" (>= {cold_thresh:g} MiB)" if cold_thresh is not None else ""
        trait_bits = [l2_desc]
        if sm_count is not None:
            trait_bits.append(f"{int(sm_count)} SMs")
        if peak_bw is not None:
            trait_bits.append(f"~{float(peak_bw):g} GB/s")
        advisories.append({
            "code": "SMALL_L2_EVICT_FIRST_ADVISORY",
            "severity": "info",
            "l2_cache_mib": eff_l2,
            "cold_tile_threshold_mib": cold_thresh,
            "sm_count": int(sm_count) if sm_count is not None else None,
            "peak_dram_bw_gbs": float(peak_bw) if peak_bw is not None else None,
            "memory_model": "unified_coherent" if is_unified else "discrete",
            "message": (
                f"Small-L2 / unified target ({', '.join(trait_bits)}): use `L2::evict_first` only for cold streaming "
                f"read-only buffers >~67% of L2{thresh_desc}; avoid `evict_first` on frequently reused inputs or warm "
                "intermediates, and call `cuCtxResetPersistingL2Cache()` before large compute-bound kernels if "
                "`CU_LIMIT_PERSISTING_L2_CACHE_SIZE` is used."
            ),
        })
        if b_arch in ("sm_120", "sm_121") and int(gl.get("256b", 0)) == 0:
            advisories.append({
                "code": "BLACKWELL_256B_STREAMING_ADVISORY",
                "severity": "info",
                "async_copy_count": int(inst.get("async_copy_count", 0)),
                "cache_policy_hints": cph,
                "message": (
                    "Blackwell streaming bandwidth note: compare 256-bit `ld.global.L1::no_allocate.L2::evict_first.v8.u32` "
                    "(LDG.256) against `cp.async`, which can plateau at a lower cold-L2 streaming bandwidth ceiling."
                ),
            })

    if matched_km is not None and matched_km.get("memory_counter_source") == "lts_sysmem":
        advisories.append({
            "code": "UNIFIED_LTS_SYSMEM_COUNTERS",
            "severity": "info",
            "hbm_or_dram_bytes_read": matched_km.get("hbm_or_dram_bytes_read"),
            "message": (
                "Unified-memory NCU calibration: off-L2 memory traffic was measured via `lts__d_sectors_fill_sysmem.sum * 32` "
                "(rather than discrete `dram__*` counters)."
            ),
        })
    return advisories


@functools.lru_cache(maxsize=512)
def _demangle_full(name: str) -> str:
    """Losslessly demangle an Itanium C++ symbol via `c++filt` (if available), preserving namespaces, templates, and case."""
    s = str(name or "").strip()
    if not s.startswith("_Z"):
        return s
    cppfilt = shutil.which("c++filt")
    if not cppfilt:
        return s
    try:
        proc = subprocess.run([cppfilt, s], capture_output=True, text=True, timeout=2, check=False)
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return s


def _normalize_cpp_params(params: str) -> str:
    """Normalize a C++ parameter list while preserving every type, pointer/ref, constness, and overload distinction."""
    s = params.strip()
    if not s or s == "void":
        return ""
    # Split top-level comma-separated parameters at angle-bracket & paren depth 0
    parts: list[str] = []
    cur: list[str] = []
    angle = 0
    paren = 0
    for ch in s:
        if ch == "<":
            angle += 1
            cur.append(ch)
        elif ch == ">":
            angle = max(0, angle - 1)
            cur.append(ch)
        elif ch == "(":
            paren += 1
            cur.append(ch)
        elif ch == ")":
            paren = max(0, paren - 1)
            cur.append(ch)
        elif ch == "," and angle == 0 and paren == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())

    norm_parts: list[str] = []
    for p in parts:
        t = re.sub(r"\s+", " ", p).strip()
        t = re.sub(r"\s*::\s*", "::", t)
        t = re.sub(r"\s*<\s*", "<", t)
        t = re.sub(r"\s*>\s*", ">", t)
        t = re.sub(r"\s*,\s*", ",", t)
        t = re.sub(r"\s*([*&]+)\s*", r"\1", t)
        # Canonicalize `const T*` / `const T&` to `T const*` / `T const&` (matching Itanium c++filt output)
        m_const = re.match(r"^const\s+([A-Za-z_][A-Za-z0-9_:<>\s]*?)([*&]+)$", t)
        if m_const:
            t = f"{m_const.group(1).strip()} const{m_const.group(2)}"
        norm_parts.append(t)
    return ",".join(norm_parts)


def _split_trailing_param_list(sig: str) -> tuple[str, str | None]:
    """Split a C++ function signature into `(head, inner_params)` by scanning balanced `(...)` from the RIGHT.

    Preserves leading parenthesized components such as `(anonymous namespace)::foo(int*)` and spaced namespaces
    like `ns :: sub :: foo(int*)` without truncating at `(anonymous namespace)`.
    """
    s = sig.strip()
    if not s:
        return "", None
    # Strip optional trailing cv/noexcept qualifiers after the closing `)`
    s_trim = re.sub(r"(?:\s+(?:const|volatile|noexcept|__restrict__|\b__restrict\b))+\s*$", "", s)
    if not s_trim.endswith(")"):
        return s, None
    # Walk backwards to find the matching `(` for the trailing `)`
    depth = 0
    open_idx: int | None = None
    for idx in range(len(s_trim) - 1, -1, -1):
        ch = s_trim[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                open_idx = idx
                break
    if open_idx is None:
        return s, None
    head = s_trim[:open_idx].strip()
    inner = s_trim[open_idx + 1 : -1]
    # Guard against bare `(anonymous namespace)` with no function identifier
    if not head:
        return s, None
    return head, inner


def _strip_param_list(canon_id: str) -> str:
    """Return the identifier head before the trailing parameter list `(...)` (preserving anonymous/named namespaces, templates, and case)."""
    head, _ = _split_trailing_param_list(canon_id)
    return head.strip()


def _is_bare_unqualified_name(name: str) -> bool:
    s = str(name or "").strip()
    if not s or s.startswith("_Z"):
        return False
    return (not any(tok in s for tok in ("::", "<", ">", "(", ")"))) and (not any(ch.isspace() for ch in s))


_NVCC_ANON_TU_RE = re.compile(r"_GLOBAL__N__([0-9a-fA-F]+_\d+_[A-Za-z0-9_]+)")


def canonical_kernel_id(name: str) -> str:
    """Losslessly normalize a C++/CUDA kernel identity while PRESERVING namespaces (including anonymous and spaced
    namespaces, and NVCC translation-unit anonymous tags `_GLOBAL__N__<tu_tag>`), template arguments, complete
    overload parameter signatures, and exact case.

    Strips only return-type prefixes and superficial spacing (`const float*` == `float const*`, `int *` == `int*`).
    Distinguishes `(anonymous namespace)::foo(int*)` from `(anonymous namespace)::bar(float*)`,
    distinct NVCC anonymous translation units (`tu1.cu` vs `tu2.cu`),
    `ns::sub::foo(int*)` from `ns::sub::bar(int*)`, `_Z3fooPi` from `_Z3fooPf`, `foo<int>` from `foo<double>`, and `B` from `b`.
    """
    raw_in = str(name or "").strip()
    if not raw_in:
        return ""
    nvcc_tu_tag: str | None = None
    if raw_in.startswith("_Z"):
        m_tu = _NVCC_ANON_TU_RE.search(raw_in)
        if m_tu:
            nvcc_tu_tag = m_tu.group(1)

    s = _demangle_full(raw_in)
    if not s:
        return ""
    head, inner_params = _split_trailing_param_list(s)

    # Protect `(anonymous namespace)` (and any existing `[tu:...]` tag) and collapse spaced `::`, `<`, `>`, `,`
    # BEFORE stripping leading return type!
    ANON_SENTINEL = "__CUDA_XRAY_ANON_NS__"
    tu_sentinels: list[tuple[str, str]] = []

    def _stash_tu(match: re.Match[str]) -> str:
        tok = f"__CUDA_XRAY_ANON_TU_{len(tu_sentinels)}__"
        tu_sentinels.append((tok, f"(anonymous namespace [tu:{match.group(1)}])"))
        return tok

    norm_head = re.sub(r"\(\s*anonymous\s+namespace\s+\[tu:([A-Za-z0-9_]+)\]\s*\)", _stash_tu, head)
    norm_head = re.sub(r"\(\s*anonymous\s+namespace\s*\)", ANON_SENTINEL, norm_head)
    norm_head = re.sub(r"\s*::\s*", "::", norm_head)
    norm_head = re.sub(r"\s*,\s*", ",", norm_head)
    norm_head = re.sub(r"\s*<\s*", "<", norm_head)
    norm_head = re.sub(r"\s*>\s*", ">", norm_head)

    # Strip leading return type / storage specifiers at angle-bracket & paren depth 0
    parts: list[str] = []
    cur: list[str] = []
    angle_depth = 0
    paren_depth = 0
    for ch in norm_head:
        if ch == "<":
            angle_depth += 1
            cur.append(ch)
        elif ch == ">":
            angle_depth = max(0, angle_depth - 1)
            cur.append(ch)
        elif ch == "(":
            paren_depth += 1
            cur.append(ch)
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
            cur.append(ch)
        elif ch.isspace() and angle_depth == 0 and paren_depth == 0:
            if cur:
                parts.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    anon_rep = f"(anonymous namespace [tu:{nvcc_tu_tag}])" if nvcc_tu_tag else "(anonymous namespace)"
    ident = (parts[-1] if parts else norm_head).replace(ANON_SENTINEL, anon_rep)
    for tok, orig in tu_sentinels:
        ident = ident.replace(tok, orig)
    ident = ident.strip()

    if inner_params is not None:
        norm_params = _normalize_cpp_params(inner_params)
        return f"{ident}({norm_params})"
    return ident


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
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        else:  # pragma: no cover - Windows fallback
            try:
                import msvcrt
            except ImportError:
                yield
            else:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


ALLOWED_HYPOTHESIS_CLASSES: frozenset[str] = frozenset({
    "structural",
    "byte_volume",
    "algorithmic",
    "fusion",
    "comm_opt",
    "topology",
})
VALID_ATTEMPT_KINDS: frozenset[str] = frozenset({
    "structural",
    "param",
    "byte_volume",
    "algorithmic",
    "fusion",
    "comm_opt",
    "topology",
})
VALID_ATTEMPT_STATUSES: frozenset[str] = frozenset({"KEEP", "REJECT", "FAIL", "FAILED", "REVERT", "CONDITIONAL", "PENDING"})


def _validate_world_model_obj(data: Any, path: Path) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"Malformed world-model {path}: expected JSON object")
    if data.get("schema") != WORLD_MODEL_SCHEMA:
        raise ValueError(f"Invalid world-model schema in {path}: expected {WORLD_MODEL_SCHEMA!r}, got {data.get('schema')!r}")
    root_target = data.get("target")
    root_ctarget = data.get("canonical_target")
    if root_target and root_ctarget is not None and root_ctarget != canonical_kernel_id(str(root_target)):
        raise ValueError(
            f"Malformed world-model {path}: root canonical_target {root_ctarget!r} disagrees with target {root_target!r}"
        )
    attempts = data.get("attempts")
    if not isinstance(attempts, list):
        raise ValueError(f"Malformed world-model {path}: missing 'attempts' list")
    seen_ids: set[tuple[str, str]] = set()
    for idx, a in enumerate(attempts):
        if not isinstance(a, dict):
            raise ValueError(f"Malformed world-model attempt[{idx}] in {path}: expected object")
        aid = a.get("id")
        if not isinstance(aid, str) or not aid or aid != aid.strip():
            raise ValueError(f"Malformed world-model attempt[{idx}] in {path}: invalid id {aid!r}")
        kind = a.get("kind")
        if not isinstance(kind, str) or kind not in VALID_ATTEMPT_KINDS:
            raise ValueError(
                f"Malformed world-model attempt[{idx}] in {path}: invalid kind {kind!r} (expected one of {sorted(VALID_ATTEMPT_KINDS)})"
            )
        status = a.get("status")
        if not isinstance(status, str) or status not in VALID_ATTEMPT_STATUSES:
            raise ValueError(
                f"Malformed world-model attempt[{idx}] in {path}: invalid status {status!r} (expected one of {sorted(VALID_ATTEMPT_STATUSES)})"
            )
        t_raw = a.get("target") or root_target
        if not isinstance(t_raw, str) or not t_raw.strip():
            raise ValueError(f"Malformed world-model attempt[{idx}] in {path}: missing non-empty target")
        exp_ct = canonical_kernel_id(t_raw)
        got_ct = a.get("canonical_target")
        if got_ct is not None and got_ct != exp_ct:
            raise ValueError(
                f"Malformed world-model attempt[{idx}] in {path}: stale canonical_target {got_ct!r} != canonical({t_raw!r})={exp_ct!r}"
            )
        key = (exp_ct, aid)
        if key in seen_ids:
            raise ValueError(f"Malformed world-model {path}: duplicate attempt id {aid!r} for target {exp_ct!r}")
        seen_ids.add(key)
    pmap = data.get("proven_alias_map")
    if pmap is not None:
        if not isinstance(pmap, dict):
            raise ValueError(f"Malformed world-model {path}: 'proven_alias_map' must be an object")
        for ak, av in pmap.items():
            if not isinstance(ak, str) or not ak.strip() or not isinstance(av, list) or not all(isinstance(x, str) and x.strip() for x in av):
                raise ValueError(f"Malformed world-model {path}: invalid proven_alias_map entry {ak!r}: {av!r}")
    vmap = data.get("verified_symbol_map")
    if vmap is not None:
        if not isinstance(vmap, dict):
            raise ValueError(f"Malformed world-model {path}: 'verified_symbol_map' must be an object")
        for vk, vv in vmap.items():
            if not isinstance(vk, str) or not vk.strip() or not isinstance(vv, list) or not all(isinstance(x, str) and x.strip() for x in vv):
                raise ValueError(f"Malformed world-model {path}: invalid verified_symbol_map entry {vk!r}: {vv!r}")
    return data


def _merge_verified_symbol_map(wm: dict[str, Any], spelling: str, target_id: str) -> bool:
    """Persist SQLite/ELF-verified `demangled_spelling -> [canonical_mangled_target, ...]` binding."""
    cs = canonical_kernel_id(str(spelling or "").strip())
    ct = canonical_kernel_id(str(target_id or "").strip())
    if not cs or not ct or cs == ct:
        return False
    vmap = wm.setdefault("verified_symbol_map", {})
    cur = list(vmap.get(cs) or [])
    if ct not in cur:
        cur.append(ct)
        vmap[cs] = sorted(set(cur))
        return True
    return False


def _merge_proven_alias_map(wm: dict[str, Any], target_id: str, aliases: Sequence[str] | set[str]) -> bool:
    """Persist validated explicit `alias -> [target_id, ...]` mappings inside `wm['proven_alias_map']`.

    Never persists a target's own parameterless head (`_strip_param_list(target_id)`), keeping local
    shorthand queries separate from explicit proven aliases. Returns True if modified.
    """
    if not target_id or not aliases:
        return False
    target_head = _strip_param_list(target_id)
    pmap = wm.setdefault("proven_alias_map", {})
    changed = False
    for al in aliases:
        s_al = str(al or "").strip()
        if not s_al or not _is_valid_proven_alias(target_id, s_al):
            continue
        cal = canonical_kernel_id(s_al)
        if not cal or cal == target_id or cal == target_head:
            continue
        cur = list(pmap.get(cal) or [])
        if target_id not in cur:
            cur.append(target_id)
            pmap[cal] = sorted(set(cur))
            changed = True
    return changed


_ANON_TU_STRIP_RE = re.compile(r"\(\s*anonymous\s+namespace\s+\[tu:[A-Za-z0-9_]+\]\s*\)")


def _strip_anon_tu_tag(canon_id: str) -> str:
    return _ANON_TU_STRIP_RE.sub("(anonymous namespace)", str(canon_id or ""))


def _attempt_effective_target(attempt: dict[str, Any], wm_fallback: str = "") -> tuple[str, str | None]:
    """Resolve an attempt's canonical target, safely migrating pre-TU legacy records via their original mangled `requested_target`.

    Returns `(effective_target, legacy_stored_spelling_or_None)`.
    """
    stored_raw = str(attempt.get("canonical_target") or attempt.get("target") or wm_fallback or "").strip()
    stored_t = canonical_kernel_id(stored_raw) if stored_raw else ""
    req_raw = str(attempt.get("requested_target") or "").strip()
    if req_raw.startswith("_Z"):
        req_t = canonical_kernel_id(req_raw)
        if req_t and req_t != stored_t and "[tu:" in req_t and _strip_anon_tu_tag(req_t) == stored_t:
            return req_t, stored_t
    return stored_t, None


def _world_model_known_targets(wm: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Return `(attempt_targets, all_known_targets)` for a validated world-model dict."""
    wm_fb = str(wm.get("target") or "")
    attempt_targets: set[str] = set()
    all_targets: set[str] = set()
    for a in (wm.get("attempts") or []):
        eff_t, legacy_t = _attempt_effective_target(a, wm_fallback=wm_fb)
        if eff_t:
            attempt_targets.add(eff_t)
            all_targets.add(eff_t)
        if legacy_t:
            all_targets.add(legacy_t)
    if wm.get("canonical_target"):
        all_targets.add(canonical_kernel_id(str(wm["canonical_target"])))
    elif wm.get("target"):
        all_targets.add(canonical_kernel_id(str(wm["target"])))
    for map_key in ("proven_alias_map", "verified_symbol_map"):
        for mapped_list in (wm.get(map_key) or {}).values():
            for mt in mapped_list or []:
                cmt = canonical_kernel_id(str(mt))
                if cmt:
                    all_targets.add(cmt)
    attempt_targets.discard("")
    all_targets.discard("")
    return attempt_targets, all_targets


def _build_effective_alias_graph(
    wm: dict[str, Any],
    *,
    all_targets: set[str],
    source_entries: Sequence[dict[str, Any]] = (),
    extra_target: str = "",
    extra_aliases: Sequence[str] | set[str] = (),
) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str], dict[str, set[str]], Any]:
    """Build transitive explicit alias + verified SQLite/ELF symbol + head graph from world-model and current source entries.

    Returns `(raw_targets_by_alias, resolved_targets_by_alias, cyclic_aliases, verified_by_spelling, resolve_node)`:
      - Parameterless heads (`ak == _strip_param_list(target)`) and self-aliases are never treated as explicit aliases.
      - `verified_by_spelling` maps SQLite/ELF-verified demangled trace spellings (such as Nsight's
        `<unnamed>::...<(int)40,(int)8,(bool)0>`) to their exact TU-qualified mangled canonical target(s);
        if multiple distinct translation units share one demangled spelling, `resolve_node` returns all of them
        so ambiguous anonymous scopes fail closed (`BLOCK_AMBIGUOUS_KERNEL`).
      - `resolve_node(node)` is the SINGLE shared node resolver for queries, profile rows, and history records.
    """
    raw_by_alias: dict[str, set[str]] = {}
    verified_by_spelling: dict[str, set[str]] = {}

    def _add_link(alias_raw: str, target_raw: str) -> None:
        ct = canonical_kernel_id(str(target_raw or "").strip())
        sa = str(alias_raw or "").strip()
        if not ct or not sa or not _is_valid_proven_alias(ct, sa):
            return
        ca = canonical_kernel_id(sa)
        if not ca or ca == ct or ca == _strip_param_list(ct):
            return
        raw_by_alias.setdefault(ca, set()).add(ct)

    def _add_verified_binding(spelling_raw: str, target_raw: str) -> None:
        cs = canonical_kernel_id(str(spelling_raw or "").strip())
        ct = canonical_kernel_id(str(target_raw or "").strip())
        if not cs or not ct or cs == ct:
            return
        verified_by_spelling.setdefault(cs, set()).add(ct)

    pmap = wm.get("proven_alias_map")
    if isinstance(pmap, dict):
        for ak, av in pmap.items():
            for mt in (av or []):
                _add_link(str(ak), str(mt))

    vmap = wm.get("verified_symbol_map")
    if isinstance(vmap, dict):
        for vk, vv in vmap.items():
            for mt in (vv or []):
                _add_verified_binding(str(vk), str(mt))

    wm_fb = str(wm.get("target") or "")
    for a in (wm.get("attempts") or []):
        eff_rt, legacy_rt = _attempt_effective_target(a, wm_fallback=wm_fb)
        if legacy_rt and eff_rt:
            _add_verified_binding(legacy_rt, eff_rt)
        for al in (a.get("proven_aliases") or []):
            _add_link(str(al), eff_rt)

    for e in source_entries:
        ecid = _entry_canonical_id(e)
        for al in (e.get("proven_aliases") or []):
            _add_link(str(al), ecid)
        for vb in (e.get("verified_symbol_bindings") or []):
            if isinstance(vb, dict):
                vm = str(vb.get("mangled_name") or "").strip()
                vd = str(vb.get("demangled_name") or "").strip()
                if vm and vd:
                    _add_verified_binding(vd, vm)

    if extra_target:
        for al in extra_aliases:
            _add_link(str(al), extra_target)

    # Index overloads by complete head across ALL known targets (including raw alias & verified endpoints)
    universe: set[str] = set(all_targets)
    for ak, raw_ts in raw_by_alias.items():
        universe.add(ak)
        universe.update(raw_ts)
    for vk, v_ts in verified_by_spelling.items():
        universe.update(v_ts)

    overloads_by_head: dict[str, set[str]] = {}
    for wt in universe:
        if not wt:
            continue
        wh = _strip_param_list(wt)
        if wh and wt != wh:
            overloads_by_head.setdefault(wh, set()).add(wt)

    def _resolve_node(node: str, visiting: frozenset[str] = frozenset()) -> tuple[set[str], bool]:
        cn = canonical_kernel_id(node)
        if not cn:
            return set(), False
        if cn in visiting:
            return set(), True

        # Check SQLite/ELF-verified demangled -> mangled bindings FIRST (before concrete-overload terminal return)
        v_targets = verified_by_spelling.get(cn, set())
        if v_targets:
            next_visiting = visiting | {cn}
            v_terms: set[str] = set()
            v_cyc = False
            for nxt in v_targets:
                sub_terms, sub_cyc = _resolve_node(nxt, next_visiting)
                v_terms.update(sub_terms)
                if sub_cyc:
                    v_cyc = True
            return v_terms, v_cyc

        # Concrete full overload signature is always a terminal identity
        nh = _strip_param_list(cn)
        if cn != nh:
            return {cn}, False

        next_visiting = visiting | {cn}
        ovs = overloads_by_head.get(nh, set())
        aliased = raw_by_alias.get(cn, set())
        if not ovs and not aliased:
            return {cn}, False

        terminals: set[str] = set(ovs)
        has_cycle = False
        for nxt in aliased:
            sub_terms, sub_cyc = _resolve_node(nxt, next_visiting)
            terminals.update(sub_terms)
            if sub_cyc:
                has_cycle = True
        return terminals, has_cycle

    resolved_by_alias: dict[str, set[str]] = {}
    cyclic_aliases: set[str] = set()
    for ak in raw_by_alias:
        terms, cyc = _resolve_node(ak, frozenset())
        resolved_by_alias[ak] = terms
        if cyc:
            cyclic_aliases.add(ak)

    return raw_by_alias, resolved_by_alias, cyclic_aliases, verified_by_spelling, _resolve_node


def _collect_source_groups(
    *,
    analysis: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    dossier: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Extract all current source rows WITHOUT selecting any row by raw name first.

    Rejects unresolved/invalid dossiers immediately (`BLOCK_AMBIGUOUS_KERNEL`, `BLOCK_INVALID_WORLD_MODEL`).
    Returns `(source_groups, meta)` where `source_groups` is a list of `(src_lbl, rows)` pairs.
    """
    source_groups: list[tuple[str, list[dict[str, Any]]]] = []
    meta: dict[str, Any] = {
        "profile_failed": False,
        "ncu_default_status": "none",
        "tl_default_status": "none",
        "tl_gpu_span_established": False,
        "tl_whole_app_e2e_established": False,
        "tl_scope_note": None,
        "dossier_canonical": None,
        "missing_metrics": list((profile or {}).get("missing_metrics") or []) if isinstance(profile, dict) else [],
    }

    if isinstance(dossier, dict):
        d_gate = dossier.get("gate") if isinstance(dossier.get("gate"), dict) else {}
        d_status = str(d_gate.get("status") or "")
        if d_status in ("BLOCK_AMBIGUOUS_KERNEL", "BLOCK_INVALID_WORLD_MODEL"):
            raise ValueError(
                f"Refusing to bind attempt to unresolved/invalid dossier (gate.status={d_status!r}): "
                f"{d_gate.get('reason') or 'ambiguous kernel'}"
            )
        dk = str(dossier.get("canonical_kernel") or dossier.get("kernel") or "").strip()
        if dk:
            dcid = canonical_kernel_id(dk)
            d_head = _strip_param_list(dcid)
            d_req_k = str(dossier.get("kernel") or "").strip()
            d_aliases = sorted(
                {
                    canonical_kernel_id(str(al))
                    for al in (dossier.get("proven_aliases") or [])
                    if _is_valid_proven_alias(dcid, str(al))
                    and canonical_kernel_id(str(al)) not in ("", dcid, d_head)
                }
            )
            dos_entry: dict[str, Any] = {
                "kernel": dcid,
                "_dossier_requested_kernel": d_req_k,
            }
            if d_aliases:
                dos_entry["proven_aliases"] = d_aliases
            if isinstance(dossier.get("verified_symbol_bindings"), list) and dossier["verified_symbol_bindings"]:
                dos_entry["verified_symbol_bindings"] = list(dossier["verified_symbol_bindings"])
            source_groups.append(("dossier", [dos_entry]))
            meta["dossier_canonical"] = dcid

    if isinstance(analysis, dict) and analysis.get("ok") is not False and isinstance(analysis.get("kernels"), list):
        source_groups.append(("analysis", list(analysis["kernels"])))

    profile_failed = isinstance(profile, dict) and profile.get("ok") is False
    meta["profile_failed"] = profile_failed
    if profile_failed:
        meta["ncu_default_status"] = "failed_profile"
        meta["tl_default_status"] = "failed_profile"
    elif isinstance(profile, dict):
        km_root = profile.get("kernel_metrics")
        if isinstance(km_root, dict):
            if km_root.get("ok") is False:
                meta["ncu_default_status"] = "failed_profile"
            elif isinstance(km_root.get("kernels"), list) and km_root["kernels"]:
                source_groups.append(("ncu", list(km_root["kernels"])))
            elif any(km_root.get(k) is not None for k in ("sol_bw_pct", "sol_compute_pct")):
                km_k = km_root.get("kernel")
                if isinstance(km_k, str) and km_k.strip():
                    source_groups.append(("ncu", [km_root]))
                    meta["ncu_default_status"] = "unnamed_or_missing"
                else:
                    meta["ncu_default_status"] = "unnamed_or_missing"
            elif isinstance(km_root.get("kernel"), str) and km_root["kernel"].strip():
                source_groups.append(("ncu", [km_root]))

        tl = profile.get("timeline")
        if isinstance(tl, dict):
            if tl.get("ok") is False:
                meta["tl_default_status"] = "failed_profile"
            else:
                if tl.get("e2e_scope_note"):
                    meta["tl_scope_note"] = str(tl["e2e_scope_note"])
                if isinstance(tl.get("top_kernels"), list) and tl["top_kernels"]:
                    source_groups.append(("timeline", list(tl["top_kernels"])))
                    meta["tl_whole_app_e2e_established"] = bool(
                        tl.get("whole_application_e2e_established", False) and not tl.get("multi_device", False)
                    )
                    meta["tl_gpu_span_established"] = bool(
                        tl.get("gpu_trace_span_established", False) and not tl.get("multi_device", False)
                    )

    return source_groups, meta


def _aggregate_ncu_launches(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Conservatively aggregate repeated NCU launches of the exact same (Device, Process ID, CC, Kernel Name).

    Uses max SOL across launches so a saturation veto on any launch is NEVER hidden, records both
    worst-case and median SOL headroom, takes median occupancy/cache/duration/DRAM metrics, merges
    top stalls conservatively by max share, and records `ncu_launch_count` + `ncu_launch_ids`.
    """
    first = dict(rows[0])

    def _vals(key: str) -> list[float]:
        out_v: list[float] = []
        for r in rows:
            v = r.get(key)
            if v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                out_v.append(float(v))
        return out_v

    sol_bw_vals = _vals("sol_bw_pct")
    sol_mem_vals = _vals("sol_memory_pct")
    sol_sm_vals = _vals("sol_compute_pct")
    occ_vals = _vals("achieved_occupancy_pct")
    l1_vals = _vals("l1_hit_pct")
    l2_vals = _vals("l2_hit_pct")
    dur_vals = _vals("duration_us")
    dram_vals = _vals("dram_bytes")
    dram_r_vals = _vals("dram_read_bytes")
    dram_w_vals = _vals("dram_write_bytes")

    launch_headrooms: list[float] = []
    for r in rows:
        l_sols = [
            float(r[k])
            for k in ("sol_bw_pct", "sol_memory_pct", "sol_compute_pct")
            if r.get(k) is not None and not isinstance(r.get(k), bool) and isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))
        ]
        if l_sols:
            launch_headrooms.append(100.0 - max(l_sols))

    # Merge stalls conservatively by max value per (stall, unit)
    stall_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        for st in (r.get("top_stalls") or []):
            if not isinstance(st, dict):
                continue
            s_key = (str(st.get("stall") or ""), str(st.get("unit") or "%"))
            s_val = st.get("value")
            if s_val is None or isinstance(s_val, bool) or not isinstance(s_val, (int, float)):
                continue
            prev = stall_map.get(s_key)
            if prev is None or float(s_val) > float(prev["value"]):
                stall_map[s_key] = dict(st)
    merged_stalls = sorted(stall_map.values(), key=lambda x: float(x.get("value") or 0.0), reverse=True)[:5]

    union_missing: list[str] = []
    for r in rows:
        for mk in (r.get("missing_metrics") or []):
            if mk not in union_missing:
                union_missing.append(mk)

    launch_ids = [str(r.get("id")) for r in rows if str(r.get("id") or "").strip()]
    agg = dict(first)
    agg["id"] = launch_ids[0] if launch_ids else first.get("id")
    agg["ncu_launch_count"] = len(rows)
    agg["ncu_launch_ids"] = launch_ids
    agg["ncu_aggregation"] = "conservative_max_sol"
    agg["sol_bw_pct"] = max(sol_bw_vals) if sol_bw_vals else None
    agg["sol_memory_pct"] = max(sol_mem_vals) if sol_mem_vals else None
    agg["sol_compute_pct"] = max(sol_sm_vals) if sol_sm_vals else None
    agg["worst_case_sol_headroom_pct"] = round(min(launch_headrooms), 4) if launch_headrooms else None
    agg["median_sol_headroom_pct"] = round(float(statistics.median(launch_headrooms)), 4) if launch_headrooms else None
    agg["achieved_occupancy_pct"] = float(statistics.median(occ_vals)) if occ_vals else None
    agg["l1_hit_pct"] = float(statistics.median(l1_vals)) if l1_vals else None
    agg["l2_hit_pct"] = float(statistics.median(l2_vals)) if l2_vals else None
    agg["duration_us"] = round(float(statistics.median(dur_vals)), 3) if dur_vals else None
    agg["dram_bytes"] = round(float(statistics.median(dram_vals)), 1) if dram_vals else None
    agg["dram_read_bytes"] = round(float(statistics.median(dram_r_vals)), 1) if dram_r_vals else None
    agg["dram_write_bytes"] = round(float(statistics.median(dram_w_vals)), 1) if dram_w_vals else None
    agg["top_stalls"] = merged_stalls
    agg["missing_metrics"] = union_missing
    return agg


def _can_aggregate_repeated_ncu_launches(equiv_rows: Sequence[tuple[dict[str, Any], str]]) -> bool:
    """Return True ONLY when all rows are repeated launches of the exact same (Device, Process ID, CC, Kernel Name) with distinct launch IDs."""
    if len(equiv_rows) <= 1:
        return False
    identities: set[tuple[str, str, str, str]] = set()
    launch_ids: list[str] = []
    for row, _ in equiv_rows:
        raw_k = str(row.get("kernel") or "").strip()
        rid = str(row.get("id") or "").strip()
        if not raw_k or not rid:
            return False
        dev = str(row.get("device") or "").strip()
        pid = str(row.get("process_id") or "").strip()
        cc = str(row.get("cc") or "").strip()
        identities.add((dev, pid, cc, raw_k))
        launch_ids.append(rid)
    return len(identities) == 1 and len(set(launch_ids)) == len(launch_ids)


def _resolve_query_against_sources(
    wm: dict[str, Any],
    requested_query: str,
    *,
    source_groups: Sequence[tuple[str, Sequence[dict[str, Any]]]] = (),
    extra_aliases: Sequence[str] | set[str] = (),
    check_history_attribution: bool = True,
    ncu_launch_id: str | int | None = None,
) -> dict[str, Any]:
    """Single source-row-first kernel identity resolver shared by dossier authorization AND locked history writes.

    Resolution order (representation-invariant across direct, chained, bare, demangled, and mangled spellings):
      1. Build the unified alias + overload graph from `wm` AND every row across all supplied `source_groups`.
      2. Resolve EVERY source row in EVERY source group to its complete set of canonical destinations FIRST
         (never selecting rows by raw string matching before resolving aliases/heads).
      3. Resolve `requested_query` through the exact same `resolve_node` and intersect query destinations with
         the resolved source destinations; block cycles, conflicting explicit aliases, and >1 viable destinations
         while preserving exact signatures and bare local shorthand when exactly one overload is viable.
      4. Match rows in each source group strictly by resolved destination equality (`not r_cyc and r_terms == {eff_target}`),
         rejecting conflicting/duplicate equivalent rows in any source before metrics or writes proceed.
      5. Reconcile head/alias history attribution symmetrically (when `check_history_attribution=True`).
    """
    raw_q = str(requested_query or "").strip()
    req_id = canonical_kernel_id(raw_q)

    def _result(
        *,
        resolved_target: str = req_id,
        group_aliases: set[str] | None = None,
        source_proven_aliases: set[str] | None = None,
        source_proven_alias_links: Sequence[tuple[str, str]] = (),
        verified_spellings: set[str] | None = None,
        source_verified_symbol_links: Sequence[tuple[str, str]] = (),
        include_head_match: bool = False,
        is_ambiguous: bool = False,
        conflict_note: str = "",
        matched_by_source: dict[str, dict[str, Any]] | None = None,
        status_by_source: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return {
            "resolved_target": resolved_target,
            "group_aliases": set(group_aliases or ()),
            "source_proven_aliases": set(source_proven_aliases or ()),
            "source_proven_alias_links": list(source_proven_alias_links),
            "verified_spellings": set(verified_spellings or ()),
            "source_verified_symbol_links": list(source_verified_symbol_links),
            "include_head_match": include_head_match,
            "is_ambiguous": is_ambiguous,
            "conflict_note": conflict_note,
            "matched_by_source": dict(matched_by_source or {}),
            "status_by_source": dict(status_by_source or {}),
        }

    if not req_id:
        return _result(resolved_target="")

    all_source_entries: list[dict[str, Any]] = [row for _, rows in source_groups for row in rows]
    attempt_targets, wm_all_targets = _world_model_known_targets(wm)
    raw_source_ids = {_entry_canonical_id(e) for e in all_source_entries if _entry_canonical_id(e)}
    all_targets = wm_all_targets | raw_source_ids | {req_id}
    all_targets.discard("")

    req_has_params = _split_trailing_param_list(req_id)[1] is not None
    init_extra_target = req_id if req_has_params else ""
    init_extra_aliases: Sequence[str] | set[str] = extra_aliases if req_has_params else ()

    raw_by_alias, resolved_by_alias, cyclic_aliases, verified_by_spelling, resolve_node = _build_effective_alias_graph(
        wm,
        all_targets=all_targets,
        source_entries=all_source_entries,
        extra_target=init_extra_target,
        extra_aliases=init_extra_aliases,
    )

    def _resolve_all_rows(rnode: Any) -> tuple[dict[str, list[tuple[dict[str, Any], str, set[str], bool]]], set[str]]:
        r_groups: dict[str, list[tuple[dict[str, Any], str, set[str], bool]]] = {}
        all_dests: set[str] = set()
        for src_lbl, rows in source_groups:
            info_list: list[tuple[dict[str, Any], str, set[str], bool]] = []
            for row in rows:
                rcid = _entry_canonical_id(row)
                r_terms, r_cyc = rnode(rcid)
                info_list.append((row, rcid, r_terms, r_cyc))
                all_dests.update(r_terms)
            r_groups[src_lbl] = info_list
        return r_groups, all_dests

    # Step 2: Resolve EVERY source row to its complete set of canonical destinations FIRST!
    resolved_groups, all_resolved_source_dests = _resolve_all_rows(resolve_node)

    # Step 3: Resolve requested_query via the SAME resolve_node and intersect with resolved source destinations!
    q_terms, q_cyc = resolve_node(req_id)
    if q_cyc:
        return _result(
            resolved_target=req_id,
            is_ambiguous=True,
            conflict_note=(
                f"Cyclic or unresolved shorthand/alias chain for requested query {requested_query!r} "
                f"(destinations={sorted(q_terms)})"
            ),
        )
    if (req_id in raw_by_alias or req_id in verified_by_spelling) and len(q_terms) != 1:
        return _result(
            resolved_target=req_id,
            is_ambiguous=True,
            conflict_note=(
                f"Ambiguous explicit alias or verified symbol query {requested_query!r} maps to multiple destinations {sorted(q_terms)}"
            ),
        )
    if len(q_terms) == 0:
        return _result(
            resolved_target=req_id,
            is_ambiguous=True,
            conflict_note=f"Unresolved kernel query {requested_query!r}",
        )

    if len(q_terms) == 1:
        eff_target = next(iter(q_terms))
    else:
        if not all_source_entries:
            return _result(
                resolved_target=req_id,
                is_ambiguous=True,
                conflict_note=f"Ambiguous shorthand/alias {requested_query!r} maps to multiple destinations {sorted(q_terms)}",
            )
        viable = q_terms & all_resolved_source_dests
        if len(viable) > 1:
            return _result(
                resolved_target=req_id,
                is_ambiguous=True,
                conflict_note=(
                    f"Ambiguous shorthand/alias query {requested_query!r}: multiple viable destinations in current "
                    f"resolved evidence {sorted(viable)}"
                ),
            )
        if len(viable) == 0:
            return _result(
                resolved_target=req_id,
                is_ambiguous=True,
                conflict_note=(
                    f"Ambiguous shorthand/alias query {requested_query!r}: maps to multiple known destinations "
                    f"{sorted(q_terms)} and none appear in current evidence"
                ),
            )
        candidate = next(iter(viable))
        # Preserve bare unqualified shorthand when exactly one current overload is viable;
        # also allow a verified single-target dossier to bind its own parameterless head/query.
        dossier_allows = False
        if "dossier" in resolved_groups and len(resolved_groups["dossier"]) == 1:
            d_row, _, d_terms, d_cyc = resolved_groups["dossier"][0]
            if not d_cyc and d_terms == {candidate}:
                d_req = str(d_row.get("_dossier_requested_kernel") or "").strip()
                if raw_q == d_req or (not req_has_params and _strip_param_list(candidate) == req_id):
                    dossier_allows = True
        if not _is_bare_unqualified_name(raw_q) and not dossier_allows:
            return _result(
                resolved_target=req_id,
                is_ambiguous=True,
                conflict_note=(
                    f"Ambiguous parameterless qualified/templated query {requested_query!r}: maps to multiple known "
                    f"destinations {sorted(q_terms)}"
                ),
            )
        eff_target = candidate

    # If extra_aliases were supplied for a parameterless target (e.g., record_attempt with --proven-alias),
    # re-verify the graph with `extra_target=eff_target` so extra_aliases cannot introduce a cycle or conflict!
    if extra_aliases and not init_extra_target:
        raw_by_alias, resolved_by_alias, cyclic_aliases, verified_by_spelling, resolve_node = _build_effective_alias_graph(
            wm,
            all_targets=all_targets | {eff_target},
            source_entries=all_source_entries,
            extra_target=eff_target,
            extra_aliases=extra_aliases,
        )
        resolved_groups, all_resolved_source_dests = _resolve_all_rows(resolve_node)
        q2_terms, q2_cyc = resolve_node(req_id)
        if q2_cyc:
            return _result(
                resolved_target=req_id,
                is_ambiguous=True,
                conflict_note=f"Cyclic alias chain introduced for {requested_query!r} (destinations={sorted(q2_terms)})",
            )
        if (req_id in raw_by_alias or req_id in verified_by_spelling) and len(q2_terms) != 1:
            return _result(
                resolved_target=req_id,
                is_ambiguous=True,
                conflict_note=f"Ambiguous explicit alias or verified symbol {requested_query!r} maps to multiple destinations {sorted(q2_terms)}",
            )
        if len(q2_terms & all_resolved_source_dests) > 1:
            return _result(
                resolved_target=req_id,
                is_ambiguous=True,
                conflict_note=(
                    f"Ambiguous shorthand/alias {requested_query!r}: multiple viable destinations "
                    f"{sorted(q2_terms & all_resolved_source_dests)}"
                ),
            )

    # Step 4: Match rows in EACH source strictly by resolved destination equality (`not r_cyc and r_terms == {eff_target}`).
    # An incomplete qualified/templated parameterless query (e.g. `one::reduce<float>`) must NOT match a full-signature
    # row `one::reduce<float>(float*,int)` unless the row itself is spelled `one::reduce<float>` (or carries it as a
    # proven alias, or is a dossier specifically generated for it).
    is_paramless_qualified = (
        not req_has_params
        and not _is_bare_unqualified_name(raw_q)
        and req_id not in raw_by_alias
    )
    matched_by_source: dict[str, dict[str, Any]] = {}
    status_by_source: dict[str, str] = {}
    for src_lbl, entries_info in resolved_groups.items():
        equiv_rows: list[tuple[dict[str, Any], str]] = []
        for row, rcid, r_terms, r_cyc in entries_info:
            if not r_cyc and r_terms == {eff_target}:
                equiv_rows.append((row, rcid))
        if src_lbl == "ncu" and ncu_launch_id is not None and equiv_rows:
            want_lid = str(ncu_launch_id).strip()
            equiv_rows = [(r, rc) for r, rc in equiv_rows if str(r.get("id") or "").strip() == want_lid]
        if src_lbl == "ncu" and len(equiv_rows) > 1 and ncu_launch_id is None and _can_aggregate_repeated_ncu_launches(equiv_rows):
            agg_row = _aggregate_ncu_launches([r for r, _ in equiv_rows])
            equiv_rows = [(agg_row, equiv_rows[0][1])]
        if len(equiv_rows) > 1:
            row_names = [str(r.get("kernel") or r.get("short_name") or "") for r, _ in equiv_rows]
            status_by_source[src_lbl] = "ambiguous"
            return _result(
                resolved_target=eff_target,
                is_ambiguous=True,
                conflict_note=(
                    f"Conflicting/duplicate equivalent rows in {src_lbl} for resolved kernel {eff_target!r}: {row_names}"
                ),
                status_by_source=status_by_source,
            )
        if len(equiv_rows) == 1:
            row, rcid = equiv_rows[0]
            if is_paramless_qualified and eff_target != req_id and rcid != req_id:
                row_als = {
                    canonical_kernel_id(str(al))
                    for al in (row.get("proven_aliases") or [])
                    if _is_valid_proven_alias(rcid, str(al))
                }
                dos_req = str(row.get("_dossier_requested_kernel") or "").strip() if src_lbl == "dossier" else ""
                if req_id not in row_als and not (
                    src_lbl == "dossier" and (raw_q == dos_req or _strip_param_list(eff_target) == req_id)
                ):
                    status_by_source[src_lbl] = "missing"
                    continue
            matched_by_source[src_lbl] = row
            status_by_source[src_lbl] = "matched"
        else:
            status_by_source[src_lbl] = "missing"

    # Step 5: Determine attributable head equivalence for `eff_target` using the SAME `resolve_node`!
    resolved_head = _strip_param_list(eff_target)
    include_head_match = False
    if resolved_head and eff_target != resolved_head:
        head_terms, head_cyc = resolve_node(resolved_head)
        if not head_cyc and head_terms == {eff_target}:
            include_head_match = True
        elif check_history_attribution:
            aliases_reaching_head: set[str] = set()
            frontier = {resolved_head}
            while frontier:
                cur = frontier.pop()
                for ak, raw_ts in raw_by_alias.items():
                    if cur in raw_ts and ak not in aliases_reaching_head:
                        aliases_reaching_head.add(ak)
                        frontier.add(ak)
            if resolved_head in attempt_targets or (aliases_reaching_head & attempt_targets):
                return _result(
                    resolved_target=eff_target,
                    is_ambiguous=True,
                    conflict_note=(
                        f"Ambiguous or cyclic attempt history for {resolved_head!r} (or alias linked to it) "
                        f"cannot be attributed uniquely across {sorted(head_terms)}"
                    ),
                    matched_by_source=matched_by_source,
                    status_by_source=status_by_source,
                )

    # Step 6: Collect uniquely attributable explicit aliases for `eff_target` (transitively);
    #         exclude ambiguous/cyclic aliases unless historical attempts were recorded under them.
    group_aliases: set[str] = set()
    for ak, res_ts in resolved_by_alias.items():
        if ak == eff_target or ak == resolved_head:
            continue
        if eff_target not in res_ts:
            continue
        if ak in cyclic_aliases or len(res_ts) != 1:
            if check_history_attribution and ak in attempt_targets:
                return _result(
                    resolved_target=eff_target,
                    is_ambiguous=True,
                    conflict_note=(
                        f"Ambiguous or cyclic historical attempts under proven alias {ak!r} "
                        f"cannot be attributed uniquely across {sorted(res_ts)}"
                    ),
                    matched_by_source=matched_by_source,
                    status_by_source=status_by_source,
                )
            continue
        group_aliases.add(ak)

    # Step 6b: Collect uniquely attributable SQLite/ELF-verified spellings for `eff_target`;
    #          block if historical attempts were recorded under an ambiguous multi-TU demangled spelling!
    group_verified_spellings: set[str] = set()
    for vk in verified_by_spelling:
        if vk == eff_target:
            continue
        v_terms, v_cyc = resolve_node(vk)
        if eff_target not in v_terms:
            continue
        if v_cyc or len(v_terms) != 1:
            if check_history_attribution and vk in attempt_targets:
                return _result(
                    resolved_target=eff_target,
                    is_ambiguous=True,
                    conflict_note=(
                        f"Ambiguous or cyclic historical attempts under verified spelling {vk!r} "
                        f"cannot be attributed uniquely across {sorted(v_terms)}"
                    ),
                    matched_by_source=matched_by_source,
                    status_by_source=status_by_source,
                )
            continue
        group_verified_spellings.add(vk)

    # Guard against uncertain legacy un-migrated `(anonymous namespace)` attempts (without mangled requested_target)
    # when resolving a TU-qualified `[tu:...]` target: never silently drop unattributed anonymous-namespace failures!
    if check_history_attribution and "[tu:" in eff_target:
        stripped_eff = _strip_anon_tu_tag(eff_target)
        if stripped_eff != eff_target and stripped_eff in attempt_targets and stripped_eff not in group_verified_spellings:
            return _result(
                resolved_target=eff_target,
                is_ambiguous=True,
                conflict_note=(
                    f"Uncertain legacy anonymous-namespace attempt history under {stripped_eff!r} "
                    f"(missing original mangled requested_target) cannot be safely attributed or ignored for {eff_target!r}"
                ),
                matched_by_source=matched_by_source,
                status_by_source=status_by_source,
            )

    source_proven_aliases: set[str] = set()
    source_proven_alias_links: list[tuple[str, str]] = []
    seen_links: set[tuple[str, str]] = set()
    source_verified_symbol_links: list[tuple[str, str]] = []
    seen_verified_links: set[tuple[str, str]] = set()
    for row in matched_by_source.values():
        row_cid = _entry_canonical_id(row)
        row_head = _strip_param_list(row_cid)
        for al in row.get("proven_aliases") or []:
            if row_cid and _is_valid_proven_alias(row_cid, str(al)):
                cal = canonical_kernel_id(str(al))
                if cal and cal != row_cid and cal != row_head:
                    if (row_cid, cal) not in seen_links:
                        seen_links.add((row_cid, cal))
                        source_proven_alias_links.append((row_cid, cal))
                    if cal != eff_target and cal != resolved_head:
                        source_proven_aliases.add(cal)
        for vb in row.get("verified_symbol_bindings") or []:
            if isinstance(vb, dict):
                vm = canonical_kernel_id(str(vb.get("mangled_name") or "").strip())
                vd = canonical_kernel_id(str(vb.get("demangled_name") or "").strip())
                if vm and vd and vm != vd and (vd, vm) not in seen_verified_links:
                    seen_verified_links.add((vd, vm))
                    source_verified_symbol_links.append((vd, vm))

    return _result(
        resolved_target=eff_target,
        group_aliases=group_aliases,
        source_proven_aliases=source_proven_aliases,
        source_proven_alias_links=source_proven_alias_links,
        verified_spellings=group_verified_spellings,
        source_verified_symbol_links=source_verified_symbol_links,
        include_head_match=include_head_match,
        is_ambiguous=False,
        conflict_note="",
        matched_by_source=matched_by_source,
        status_by_source=status_by_source,
    )


def reconcile_world_model_target(
    wm: dict[str, Any],
    target_id: str,
    *,
    requested_query: str | None = None,
    source_aliases: Sequence[str] | set[str] = (),
    source_entries: Sequence[dict[str, Any]] = (),
    source_groups: Sequence[tuple[str, Sequence[dict[str, Any]]]] = (),
    check_history_attribution: bool = True,
) -> tuple[str, set[str], bool, bool, str]:
    """Single consistent kernel identity reconciliation model across dossier, record, profile rows, and history.

    Delegates directly to `_resolve_query_against_sources` so every caller resolves all source rows
    to their complete canonical destinations before intersecting with query candidates.
    Returns `(resolved_target, group_aliases, include_head_match, is_ambiguous, conflict_note)`.
    """
    query = str(requested_query or "").strip() or str(target_id or "").strip()
    if not query:
        return "", set(), False, False, ""
    eff_groups: list[tuple[str, Sequence[dict[str, Any]]]] = list(source_groups)
    if not eff_groups and source_entries:
        eff_groups = [("source", list(source_entries))]
    res = _resolve_query_against_sources(
        wm,
        query,
        source_groups=eff_groups,
        extra_aliases=source_aliases,
        check_history_attribution=check_history_attribution,
    )
    return (
        res["resolved_target"],
        res["group_aliases"],
        res["include_head_match"],
        res["is_ambiguous"],
        res["conflict_note"],
    )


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
        "proven_alias_map": {},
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
    analysis: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    dossier: dict[str, Any] | None = None,
    proven_aliases: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Atomically and lock-safely append one unique optimization attempt bound to the resolved canonical kernel identity.

    Uses the EXACT SAME source-row-first resolver (`_resolve_query_against_sources`) under the world-model lock
    BEFORE any state mutation (including `proven_alias_map`, file contents, and mtime) across plain, profile,
    analysis, and dossier sources.
    """
    if kind not in VALID_ATTEMPT_KINDS:
        raise ValueError(f"Invalid attempt kind {kind!r}; expected one of {sorted(VALID_ATTEMPT_KINDS)}")
    norm_status = status.strip().upper()
    if norm_status not in ("KEEP", "REJECT", "FAIL", "FAILED", "REVERT", "CONDITIONAL", "PENDING"):
        raise ValueError(f"Invalid attempt status {status!r}")
    aid = str(attempt_id or "").strip()
    if not aid:
        raise ValueError("attempt_id must be a non-empty string")
    raw_target = str(target or "").strip()
    req_canon = canonical_kernel_id(raw_target)
    if not req_canon:
        raise ValueError("target kernel name must be non-empty")

    # Collect all source rows read-only WITHOUT selecting any row by raw name first;
    # immediately rejects unresolved/invalid dossiers (`BLOCK_AMBIGUOUS_KERNEL` / `BLOCK_INVALID_WORLD_MODEL`).
    src_groups, src_meta = _collect_source_groups(analysis=analysis, profile=profile, dossier=dossier)
    has_explicit_source = any(x is not None for x in (analysis, profile, dossier))
    extra_aliases = list(proven_aliases or [])

    p = Path(path)
    with _locked_world_model(p):
        existed = p.exists()
        wm = load_world_model(p, target=req_canon, arch=arch, allow_create=True)

        # 1. Plain parameterless target uncertainty guard (before any alias resolution or mutation)
        if not has_explicit_source and existed and _split_trailing_param_list(req_canon)[1] is None:
            _, all_targets = _world_model_known_targets(wm)
            overloads = sorted({
                wt for wt in all_targets
                if wt != req_canon and _strip_param_list(wt) == req_canon
            })
            if overloads:
                raise ValueError(
                    f"Uncertain parameterless target {target!r}: world-model already tracks overload-qualified kernel(s) {overloads}. "
                    "Pass the exact full overload signature (e.g. --target 'foo(float*)') or supply "
                    "--profile-json / --dossier-json / --analysis-json to bind this attempt to the current resolved kernel."
                )

        # 2. Run the EXACT SAME source-row-first resolver against locked history AND all current source rows
        #    BEFORE mutating wm or disk!
        res = _resolve_query_against_sources(
            wm,
            raw_target,
            source_groups=src_groups,
            extra_aliases=extra_aliases,
            check_history_attribution=False,
        )
        if res["is_ambiguous"]:
            raise ValueError(
                f"Refusing to record unresolved/ambiguous attempt for {target!r}: {res['conflict_note']}. "
                "Pass the exact full overload signature or an unambiguous profile/dossier."
            )
        if src_meta["dossier_canonical"] is not None and "dossier" not in res["matched_by_source"]:
            raise ValueError(
                f"Requested target {raw_target!r} does not match dossier canonical_kernel {src_meta['dossier_canonical']!r}"
            )
        if has_explicit_source and not res["matched_by_source"]:
            raise ValueError(
                f"Requested target {raw_target!r} did not match any kernel in the supplied analysis/profile/dossier source(s)."
            )

        eff_id = res["resolved_target"]
        if not existed:
            wm["target"] = eff_id
            wm["canonical_target"] = eff_id

        # 3. Validate duplicate attempt ID BEFORE mutating alias map or disk!
        verified_set = set(res["verified_spellings"])
        wm_fb = str(wm.get("target") or "")
        for existing in wm["attempts"]:
            ex_t, ex_leg = _attempt_effective_target(existing, wm_fallback=wm_fb)
            if str(existing.get("id")) == aid and (ex_t == eff_id or ex_t in verified_set or (ex_leg and ex_leg in verified_set)):
                raise ValueError(f"Duplicate attempt_id {aid!r} for target {eff_id!r}")

        eff_head = _strip_param_list(eff_id)
        for link_target, link_al in res["source_proven_alias_links"]:
            _merge_proven_alias_map(wm, link_target, [link_al])
        for v_spelling, v_target in res["source_verified_symbol_links"]:
            _merge_verified_symbol_map(wm, v_spelling, v_target)
        if extra_aliases:
            _merge_proven_alias_map(wm, eff_id, extra_aliases)
        eff_aliases = sorted(
            {
                canonical_kernel_id(str(al))
                for al in (extra_aliases + list(res["group_aliases"]))
                if _is_valid_proven_alias(eff_id, str(al))
                and canonical_kernel_id(str(al)) not in ("", eff_id, eff_head)
            }
        )

        rec_entry: dict[str, Any] = {
            "id": aid,
            "target": eff_id,
            "canonical_target": eff_id,
            "arch": arch,
            "kind": kind,
            "hypothesis": hypothesis.strip()[:200],
            "status": norm_status,
            "delta": delta.strip()[:120],
            "why": why.strip()[:200],
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if raw_target != eff_id:
            rec_entry["requested_target"] = raw_target
        if eff_aliases:
            rec_entry["proven_aliases"] = eff_aliases
        wm["attempts"].append(rec_entry)
        _atomic_write_world_model(p, wm)
        return wm


def count_failed_structural_attempts(
    wm: dict[str, Any],
    *,
    target: str | None = None,
    proven_aliases: Sequence[str] | None = None,
    verified_spellings: Sequence[str] | None = None,
    include_bare_head: bool = False,
) -> int:
    """Count unique failed structural attempts matching `target`, its validated `proven_aliases`,
    its SQLite/ELF-verified alternate spellings (`verified_spellings`), and (when unambiguous via
    `include_bare_head=True`) historical bare-head records.
    """
    failed_states = {"REJECT", "FAIL", "FAILED", "REVERT"}
    ctarget = canonical_kernel_id(target) if target else ""
    valid_aliases = {
        canonical_kernel_id(str(al))
        for al in (proven_aliases or [])
        if str(al).strip() and (not ctarget or _is_valid_proven_alias(ctarget, str(al)))
    }
    verified_set = {
        canonical_kernel_id(str(sp))
        for sp in (verified_spellings or [])
        if str(sp).strip()
    }
    verified_set.discard("")
    head = _strip_param_list(ctarget) if ctarget else ""
    target_has_params = bool(ctarget and _split_trailing_param_list(ctarget)[1] is not None)
    allow_head = bool(include_bare_head and ctarget and head and head != ctarget)

    cnt = 0
    wm_fb = str(wm.get("target") or "")
    for a in wm.get("attempts") or []:
        if str(a.get("kind") or "structural").lower() != "structural":
            continue
        if str(a.get("status") or "").upper() not in failed_states:
            continue
        rec_t, rec_legacy = _attempt_effective_target(a, wm_fallback=wm_fb)
        if not ctarget:
            cnt += 1
            continue
        # Verified SQLite/ELF demangled <-> mangled spelling equivalence (and migrated legacy TU symbols)
        if rec_t in verified_set or (rec_legacy is not None and (rec_legacy == ctarget or rec_legacy in verified_set)):
            cnt += 1
            continue
        rec_has_params = _split_trailing_param_list(rec_t)[1] is not None
        # NEVER transfer attempts between two distinct concrete full-signature overloads!
        if target_has_params and rec_has_params and rec_t != ctarget:
            continue
        rec_head = _strip_param_list(rec_t)
        rec_aliases = {
            canonical_kernel_id(str(al))
            for al in (a.get("proven_aliases") or [])
            if str(al).strip()
            and _is_valid_proven_alias(rec_t, str(al))
            and canonical_kernel_id(str(al)) not in ("", rec_t, rec_head)
        }
        matched = (
            rec_t == ctarget
            or rec_t in valid_aliases
            or ctarget in rec_aliases
            or bool(valid_aliases & rec_aliases)
            or (allow_head and rec_t == head)
        )
        if matched:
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
    sol_memory_pct: float | None = None,
    sol_compute_pct: float | None = None,
    e2e_share_pct: float | None = None,
    gpu_span_share_pct: float | None = None,
    overlap_ratio: float | None = None,
    failed_structural_attempts: int = 0,
    sol_headroom_min_pct: float = DEFAULT_SOL_HEADROOM_MIN_PCT,
    sol_headroom_strict: bool = False,
    sol_saturated_pct: float = DEFAULT_SOL_SATURATED_PCT,
    e2e_share_min_pct: float = DEFAULT_E2E_SHARE_MIN_PCT,
    max_failed_attempts: int = HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS,
    hypothesis_class: str = "structural",
    comm_regime_active: bool = False,
) -> dict[str, Any]:
    """Enforce SOL headroom (>=15% general threshold, or strict >15% when `sol_headroom_strict=True`) OR
    >=2% verified whole-application E2E share, 88% structural saturation veto (across DRAM BW, memory
    subsystem, and SM compute SOL), and persistent hard 2-attempt cap.

    GPU-only trace span share (`gpu_span_share_pct`) is DIAGNOSTIC ONLY and NEVER authorizes optimization.
    Blocks whenever BOTH measured SOL% and verified whole-application E2E share% are missing (`BLOCK_MISSING_EVIDENCE`).
    Uses exact unrounded floating-point comparisons at threshold boundaries.
    """
    eff_max_attempts = min(max(1, int(max_failed_attempts)), HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS)

    bw = _check_pct(sol_bw_pct, "sol_bw_pct")
    mem = _check_pct(sol_memory_pct, "sol_memory_pct")
    sm = _check_pct(sol_compute_pct, "sol_compute_pct")
    raw_app_e2e = _check_pct(e2e_share_pct, "e2e_share_pct")
    raw_gpu_span = _check_pct(gpu_span_share_pct, "gpu_span_share_pct")

    eff_app_e2e = raw_app_e2e
    eff_gpu_span = raw_gpu_span
    if overlap_ratio is not None:
        ov = float(overlap_ratio)
        if not math.isfinite(ov) or ov <= 0.0:
            raise ValueError(f"overlap_ratio must be finite and > 0, got {overlap_ratio!r}")
        if raw_app_e2e is not None:
            eff_app_e2e = raw_app_e2e / ov
        if raw_gpu_span is not None:
            eff_gpu_span = raw_gpu_span / ov

    if raw_app_e2e is not None:
        share_scope = "application_e2e"
    elif raw_gpu_span is not None:
        share_scope = "gpu_trace_span_diagnostic_only"
    else:
        share_scope = "unmeasured"

    sol_vals = [v for v in (bw, mem, sm) if v is not None]
    max_sol = max(sol_vals) if sol_vals else None
    sol_headroom = (100.0 - max_sol) if max_sol is not None else None
    sol_cmp = ">" if sol_headroom_strict else ">="
    warnings: list[str] = []
    if raw_gpu_span is not None and raw_app_e2e is None:
        warnings.append(
            "GPU-only trace span share is diagnostic only and does NOT authorize optimization; "
            "supply verified same-run whole-application E2E share (via `profile --app-wall-ms` / "
            "`--app-wall-receipt`) or measured Nsight Compute SOL headroom "
            "(or `dossier --e2e-share-pct --diagnostic-manual-override` for non-authorizing diagnostics)."
        )

    base_out = {
        "sol_bw_pct": round(bw, 4) if bw is not None else None,
        "sol_memory_pct": round(mem, 4) if mem is not None else None,
        "sol_compute_pct": round(sm, 4) if sm is not None else None,
        "max_sol_pct": round(max_sol, 4) if max_sol is not None else None,
        "sol_headroom_pct": round(sol_headroom, 4) if sol_headroom is not None else None,
        "sol_headroom_min_pct": float(sol_headroom_min_pct),
        "sol_headroom_strict": bool(sol_headroom_strict),
        "sol_headroom_comparator": sol_cmp,
        "eligibility_policy": (
            f"measured_sol_headroom {sol_cmp} {sol_headroom_min_pct:g}% OR verified_app_e2e_share >= {e2e_share_min_pct:g}% "
            "(gpu_trace_span diagnostic only)"
        ),
        "share_scope": share_scope,
        "gpu_trace_span_established": raw_gpu_span is not None,
        "whole_application_e2e_established": raw_app_e2e is not None,
        "gpu_span_share_pct": round(eff_gpu_span, 4) if eff_gpu_span is not None else None,
        "e2e_share_pct": round(eff_app_e2e, 4) if eff_app_e2e is not None else None,
        "raw_gpu_span_share_pct": raw_gpu_span,
        "raw_e2e_share_pct": raw_app_e2e,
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

    # 2. Block missing authorizing evidence (never PASS_UNMEASURED, and GPU-only trace span NEVER authorizes!)
    if sol_headroom is None and eff_app_e2e is None:
        diag_note = (
            f" Observed GPU-only trace span share ({eff_gpu_span:.3f}%) is diagnostic only and does not establish whole-application E2E share."
            if eff_gpu_span is not None
            else ""
        )
        return {
            **base_out,
            "passed": False,
            "status": "BLOCK_MISSING_EVIDENCE",
            "reason": (
                "Pre-gate blocked: neither measured SOL% nor verified whole-application E2E share% evidence was supplied for this kernel."
                + diag_note
                + " Attach matching Nsight Compute SOL counters or verified same-run whole-application wall timing "
                "(`profile --app-wall-ms` / `--app-wall-receipt`) before authorizing optimization "
                "(use `dossier --e2e-share-pct --diagnostic-manual-override` for non-authorizing diagnostic output only)."
            ),
        }

    # 3. SOL saturation veto for structural micro-tweaks (unrounded exact comparison)
    non_structural_classes: tuple[str, ...] = (
        ("byte_volume", "algorithmic", "fusion", "comm_opt", "topology")
        if comm_regime_active
        else ("byte_volume", "algorithmic", "fusion")
    )
    if (
        max_sol is not None
        and max_sol >= sol_saturated_pct
        and hypothesis_class not in non_structural_classes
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

    # 4. Core headroom OR verified whole-application E2E share gate (exact unrounded comparison)
    headroom_ok = sol_headroom is not None and (
        sol_headroom > sol_headroom_min_pct if sol_headroom_strict else sol_headroom >= sol_headroom_min_pct
    )
    share_ok = eff_app_e2e is not None and eff_app_e2e >= e2e_share_min_pct

    if not (headroom_ok or share_ok):
        h_txt = (
            f"{sol_headroom:.3f}% {'<=' if sol_headroom_strict else '<'} {sol_headroom_min_pct:.1f}%"
            if sol_headroom is not None
            else "unmeasured"
        )
        s_txt = f"{eff_app_e2e:.3f}% < {e2e_share_min_pct:.1f}%" if eff_app_e2e is not None else "unmeasured"
        return {
            **base_out,
            "passed": False,
            "status": "BLOCK_INSUFFICIENT_ROI",
            "reason": (
                f"Pre-gate blocked: neither measured SOL headroom ({h_txt}) nor verified application E2E share ({s_txt}) "
                f"meets threshold ({sol_cmp} {sol_headroom_min_pct:.0f}% SOL headroom OR >= {e2e_share_min_pct:.0f}% verified app E2E share)."
            ),
        }

    return {
        **base_out,
        "passed": True,
        "status": "PASS",
        "reason": (
            "Pre-gate passed: "
            + (f"measured SOL headroom {sol_cmp} {sol_headroom_min_pct:.0f}%" if headroom_ok else "")
            + (" and " if headroom_ok and share_ok else "")
            + (f"verified application E2E share >= {e2e_share_min_pct:.0f}%" if share_ok else "")
            + f" (attempts {failed_structural_attempts}/{eff_max_attempts})."
        ),
    }


# --------------------------------------------------------------------------- Exact Kernel Matching Helpers

def _entry_canonical_id(e: dict[str, Any]) -> str:
    raw_k = str(e.get("kernel") or "").strip()
    if raw_k:
        return canonical_kernel_id(raw_k)
    return canonical_kernel_id(str(e.get("short_name") or "").strip())


def _is_valid_proven_alias(entry_canon: str, alias: str) -> bool:
    """Reject contradictory/uncertain aliases (e.g., an alias whose own C++ signature conflicts with entry_canon)."""
    a = str(alias or "").strip()
    if not a:
        return False
    a_canon = canonical_kernel_id(a)
    if a_canon == entry_canon:
        return True
    # If the alias itself carries C++ signature/mangling/qualification syntax and does NOT equal entry_canon,
    # it is a conflicting signature (NOT a valid alias for entry_canon)!
    if a.startswith("_Z") or any(tok in a for tok in ("::", "<", ">", "(")):
        return False
    return True


def _match_kernel_entry(entries: Sequence[dict[str, Any]], kernel_name: str) -> tuple[dict[str, Any] | None, str]:
    """Match target kernel strictly using lossless qualified/overloaded/mangled identity and proven aliases only.

    - Preserves anonymous/spaced/named namespaces, template arguments, complete overload parameter signatures, and exact case.
    - Qualified, templated, overloaded, or mangled targets ONLY match exact raw symbols, validated proven aliases,
      or lossless full canonical signature equivalence (via `c++filt`).
    - Bare unqualified targets (no `::`, `<`, `(`, not `_Z...`) may match a single unambiguous bare global kernel.
    Returns `(matched_entry, status)` where status is `"matched"`, `"missing"`, or `"ambiguous"`.
    """
    if not entries:
        return None, "missing"
    raw_target = str(kernel_name or "").strip()
    if not raw_target:
        return None, "missing"
    ctarget = canonical_kernel_id(raw_target)

    # Pass 1+2 unified: collect ALL rows matching exact raw symbol, lossless canonical C++ overload signature
    # (`foo(int*)` == `_Z3fooPi`), OR validated proven alias — NEVER let a literal spelling short-circuit past
    # a duplicate mangled/demangled row with the same canonical signature!
    def _matches_direct_canon_or_alias(e: dict[str, Any]) -> bool:
        raw_k = str(e.get("kernel") or "").strip()
        e_cid = _entry_canonical_id(e)
        if raw_k == raw_target or (ctarget and e_cid == ctarget):
            return True
        aliases = e.get("proven_aliases")
        if isinstance(aliases, (list, tuple, set)):
            for al in aliases:
                s_al = str(al).strip()
                if not s_al or not _is_valid_proven_alias(e_cid, s_al):
                    continue
                if s_al == raw_target or (ctarget and canonical_kernel_id(s_al) == ctarget):
                    return True
        return False

    direct = [e for e in entries if _matches_direct_canon_or_alias(e)]
    if len(direct) > 1:
        return None, "ambiguous"
    if len(direct) == 1:
        # If target is parameterless (e.g. `foo`, `one::foo`, `foo<float>`) and ANY other row in the
        # same source is an overload sharing that exact head, fail closed as ambiguous so a bare row
        # can NEVER shadow or authorize a saturated overload!
        if _split_trailing_param_list(ctarget)[1] is None:
            other_head_overloads = [
                other for other in entries
                if other is not direct[0]
                and _entry_canonical_id(other) != ctarget
                and _strip_param_list(_entry_canonical_id(other)) == ctarget
            ]
            if other_head_overloads:
                return None, "ambiguous"
        return direct[0], "matched"

    # Pass 3: ONLY when target is a bare unqualified identifier (no `::`, `<`, `(`, not `_Z...`),
    # allow matching a SINGLE unambiguous global unqualified kernel with that exact case-sensitive name.
    if _is_bare_unqualified_name(raw_target):
        bare_matches: list[dict[str, Any]] = []
        for e in entries:
            e_head = _strip_param_list(_entry_canonical_id(e))
            if _is_bare_unqualified_name(e_head) and e_head == raw_target:
                bare_matches.append(e)
        if len(bare_matches) == 1:
            return bare_matches[0], "matched"
        if len(bare_matches) > 1:
            return None, "ambiguous"

    return None, "missing"


def _fallback_itanium_base_name(sym: str) -> str | None:
    """Lightweight pure-Python fallback to extract the unqualified base identifier from an Itanium `_Z...` symbol."""
    s = str(sym or "").strip()
    if not s.startswith("_Z"):
        return None
    pos = 2
    if pos < len(s) and s[pos] == "N":
        pos += 1
        # Skip optional CV/ref qualifiers
        while pos < len(s) and s[pos] in "rVK":
            pos += 1
        parts: list[str] = []
        while pos < len(s) and s[pos] not in ("E", "I"):
            if s[pos].isdigit():
                end_d = pos
                while end_d < len(s) and s[end_d].isdigit():
                    end_d += 1
                length = int(s[pos:end_d])
                name = s[end_d : end_d + length]
                if len(name) != length:
                    break
                parts.append(name)
                pos = end_d + length
            else:
                break
        if parts:
            cand = parts[-1]
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cand):
                return cand
        return None
    if pos < len(s) and s[pos].isdigit():
        end_d = pos
        while end_d < len(s) and s[end_d].isdigit():
            end_d += 1
        length = int(s[pos:end_d])
        cand = s[end_d : end_d + length]
        if len(cand) == length and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cand):
            return cand
    return None


def _strip_trailing_angle_group(text: str) -> str:
    """Strip a balanced trailing `<...>` template argument group from a symbol head."""
    s = text.rstrip()
    if not s.endswith(">"):
        return s
    depth = 0
    for idx in range(len(s) - 1, -1, -1):
        ch = s[idx]
        if ch == ">":
            depth += 1
        elif ch == "<":
            depth -= 1
            if depth == 0:
                return s[:idx].rstrip()
    return s


def extract_unqualified_kernel_base(kernel_name: str) -> str:
    """Derive the unqualified C/CUDA base identifier from raw, mangled, namespaced, templated, or overloaded symbols."""
    raw = str(kernel_name or "").strip()
    if not raw:
        return ""
    s = raw
    if s.startswith("_Z"):
        dem = _demangle_full(s)
        if dem and dem != s:
            s = dem
        else:
            fb = _fallback_itanium_base_name(s)
            if fb:
                return fb
    # Strip trailing qualifiers (const/noexcept) and parameter list `(...)`
    s = re.sub(r"\s+(?:const|volatile|noexcept(?:\([^)]*\))?)\s*$", "", s).strip()
    head, _ = _split_trailing_param_list(s)
    s = head.strip()
    # Strip trailing template arguments `<...>` (handles nested templates)
    while s.endswith(">"):
        stripped = _strip_trailing_angle_group(s)
        if stripped == s:
            break
        s = stripped
    # Remove namespace qualification (`ns::`, `(anonymous namespace)::`, `<unnamed>::`)
    if "::" in s:
        s = s.rsplit("::", 1)[-1].strip()
    # Strip any remaining return-type / qualifier prefixes (e.g. `void `, `__global__ void `)
    if " " in s or "\t" in s:
        s = s.split()[-1].strip()
    # Final strip of any residual `<...>` or leading `*`/`&`
    s = _strip_trailing_angle_group(s).lstrip("*&").strip()
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s):
        return s
    short = demangle_short_name(raw)
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", short):
        return short
    return raw


def _is_function_definition_at(lines: Sequence[str], def_idx: int, match_end_col: int) -> bool:
    """Return True iff the `(` at `(def_idx, match_end_col - 1)` closes with `)` followed by `{` before any `;`."""
    depth = 0
    in_params = True
    seen_open = False
    max_scan = min(len(lines), def_idx + 18)
    for k in range(def_idx, max_scan):
        seg = lines[k][match_end_col - 1 :] if k == def_idx else lines[k]
        # Strip single-line `//` comment
        clean = seg.split("//", 1)[0]
        for ch in clean:
            if in_params:
                if ch == "(":
                    depth += 1
                    seen_open = True
                elif ch == ")":
                    depth -= 1
                    if seen_open and depth <= 0:
                        in_params = False
            else:
                if ch == ";":
                    return False
                if ch == "{":
                    return True
    return False


def extract_kernel_source(source_path: Path | str, kernel_name: str, *, max_lines: int = 160) -> dict[str, Any]:
    """Extract only the target kernel definition via brace matching, demangling/stripping symbols and preferring `__global__`."""
    p = Path(source_path)
    if not p.is_file():
        return {"found": False, "path": str(p), "start_line": 0, "end_line": 0, "code": ""}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    base_name = extract_unqualified_kernel_base(kernel_name)
    if not base_name:
        return {"found": False, "path": str(p), "start_line": 0, "end_line": 0, "code": ""}
    rx = re.compile(rf"\b{re.escape(base_name)}\s*(?:<[^>]*>\s*)?\(")

    # Collect valid function definitions (rejecting call sites and forward declarations where `;` precedes `{`),
    # strongly preferring `__global__` kernel definitions over non-`__global__` host/device functions.
    candidates: list[tuple[int, int]] = []  # (priority, line_idx)
    in_block_comment = False
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped:
                in_block_comment = True
            continue
        if stripped.startswith("//") or "<<<" in ln:
            continue
        code_part = ln.split("//", 1)[0]
        for m in rx.finditer(code_part):
            if not _is_function_definition_at(lines, idx, m.end()):
                continue
            # Inspect signature header lines (stopping at prior `;` or `}`) for `__global__` / `__device__`
            sig_lines: list[str] = [code_part[: m.start()]]
            for j in range(idx - 1, max(-1, idx - 8), -1):
                prev_s = lines[j].split("//", 1)[0].strip()
                if not prev_s:
                    continue
                if prev_s.endswith(("}", ";")):
                    break
                sig_lines.append(prev_s)
            sig_ctx = " ".join(reversed(sig_lines))
            if "__global__" in sig_ctx:
                prio = 3
            elif "__device__" in sig_ctx:
                prio = 2
            else:
                prio = 1
            candidates.append((prio, idx))
            break

    if not candidates:
        return {"found": False, "path": str(p), "start_line": 0, "end_line": 0, "code": ""}

    # Pick highest priority, breaking ties by earliest occurrence in file
    candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    best_prio, def_idx = candidates[0]

    start = def_idx
    for j in range(def_idx - 1, max(-1, def_idx - 8), -1):
        s = lines[j].strip()
        if not s or s.endswith(("}", ";")):
            break
        if any(tok in s for tok in ("template", "__global__", "__device__", "__launch_bounds__", "extern", "void", "static", "inline")):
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
        "base_name": base_name,
        "is_global_kernel": best_prio == 3,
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


# --------------------------------------------------------------------------- Comm / Fabric & Identity Binding Helpers

_COMM_ACTIVE_REGIMES: frozenset[str] = frozenset({
    "ROCE_FABRIC_DEGRADED",
    "STRAGGLER_BOUND",
    "COMM_BOUND",
    "HOST_SYNC_BOUND",
})


def _normalize_host_isa_dossier(raw: str | None) -> str:
    s = str(raw or "").strip().lower()
    if s in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if s in ("aarch64", "arm64"):
        return "aarch64"
    return s


def _norm_cuda_uuid_dossier(raw: str | None) -> str | None:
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


def _extract_profile_device_uuids(profile: dict[str, Any] | None) -> set[str]:
    if not isinstance(profile, dict):
        return set()
    out: set[str] = set()
    candidates: list[Any] = [
        profile.get("device_uuid"),
        profile.get("profile_uuid"),
    ]
    dev = profile.get("device")
    if isinstance(dev, dict):
        candidates.extend([dev.get("uuid"), dev.get("device_uuid")])
    tl = profile.get("timeline")
    if isinstance(tl, dict):
        candidates.extend([
            tl.get("attributed_device_uuid"),
            tl.get("device_uuid"),
        ])
        for u in tl.get("observed_device_uuids") or []:
            candidates.append(u)
    km = profile.get("kernel_metrics")
    if isinstance(km, dict):
        candidates.append(km.get("device_uuid"))
    for cand in candidates:
        if cand is not None:
            nu = _norm_cuda_uuid_dossier(str(cand))
            if nu is not None:
                out.add(nu)
    return out


def _validate_comm_fabric_and_identity(
    *,
    profile: dict[str, Any] | None,
    comm_analysis: dict[str, Any] | None,
    fabric_info: dict[str, Any] | None,
    expected_host_isa: str | None,
    observed_host_isa: str | None,
) -> dict[str, Any]:
    """Fail-closed validation for optional `comm_analysis`, `fabric_info`, UUID binding, and host ISA identity.

    NEVER injects normalized busbw into SOL% or comm-bench duration into profile wall.
    """
    identity_errors: list[str] = []
    comm_errors: list[str] = []
    comm_regime: str | None = None
    comm_valid = False
    comm_summary: dict[str, Any] | None = None
    fabric_summary: dict[str, Any] | None = None

    # 1. Host ISA identity binding
    isa_sources: list[tuple[str, str]] = []
    if observed_host_isa is not None and str(observed_host_isa).strip():
        isa_sources.append(("observed_host_isa", _normalize_host_isa_dossier(observed_host_isa)))
    if isinstance(comm_analysis, dict) and comm_analysis.get("host_isa"):
        isa_sources.append(("comm_analysis.host_isa", _normalize_host_isa_dossier(str(comm_analysis["host_isa"]))))
    if isinstance(fabric_info, dict) and fabric_info.get("host_isa"):
        isa_sources.append(("fabric_info.host_isa", _normalize_host_isa_dossier(str(fabric_info["host_isa"]))))
    if isinstance(profile, dict) and profile.get("host_isa"):
        isa_sources.append(("profile.host_isa", _normalize_host_isa_dossier(str(profile["host_isa"]))))

    if expected_host_isa is not None and str(expected_host_isa).strip():
        exp_isa = _normalize_host_isa_dossier(expected_host_isa)
        if not isa_sources:
            identity_errors.append(
                f"Expected host_isa={exp_isa!r} but no observed_host_isa was supplied in arguments/profile/comm/fabric."
            )
        else:
            for src_lbl, src_isa in isa_sources:
                if src_isa != exp_isa:
                    identity_errors.append(
                        f"Host ISA mismatch: expected {exp_isa!r} != {src_lbl}={src_isa!r}."
                    )
    elif len({v for _, v in isa_sources}) > 1:
        desc = ", ".join(f"{k}={v!r}" for k, v in isa_sources)
        identity_errors.append(f"Conflicting observed host_isa values across inputs: {desc}.")

    # 2. Device / profile UUID identity binding (comm_analysis vs profile)
    prof_uuids = _extract_profile_device_uuids(profile)
    if isinstance(comm_analysis, dict):
        for fld in ("profile_uuid", "device_uuid"):
            raw_u = comm_analysis.get(fld)
            if raw_u is not None and str(raw_u).strip():
                nu = _norm_cuda_uuid_dossier(str(raw_u))
                if nu is None:
                    identity_errors.append(f"Malformed CUDA UUID in comm_analysis.{fld}={raw_u!r}.")
                elif prof_uuids and nu not in prof_uuids:
                    identity_errors.append(
                        f"Device UUID mismatch: comm_analysis.{fld}={nu!r} disagrees with profile UUID(s) {sorted(prof_uuids)}."
                    )
        raw_u_list = comm_analysis.get("device_uuids")
        if isinstance(raw_u_list, list) and raw_u_list:
            comm_uuids: set[str] = set()
            for item in raw_u_list:
                nu = _norm_cuda_uuid_dossier(str(item))
                if nu is None:
                    identity_errors.append(f"Malformed CUDA UUID in comm_analysis.device_uuids: {item!r}.")
                else:
                    comm_uuids.add(nu)
            if prof_uuids and comm_uuids and not (prof_uuids & comm_uuids):
                identity_errors.append(
                    f"Device UUID mismatch: profile UUID(s) {sorted(prof_uuids)} not present in comm_analysis.device_uuids {sorted(comm_uuids)}."
                )

    # 3. Validate comm_analysis evidence contract (fail closed on authorized_for_dossier=False or ok=False)
    if comm_analysis is not None:
        if not isinstance(comm_analysis, dict):
            comm_errors.append("comm_analysis must be a JSON object (cuda-xray-comm-analysis/1).")
        else:
            c_schema = comm_analysis.get("schema")
            if c_schema != "cuda-xray-comm-analysis/1":
                comm_errors.append(
                    f"Invalid comm_analysis schema {c_schema!r}; expected 'cuda-xray-comm-analysis/1'."
                )
            comm_regime = str(comm_analysis.get("comm_regime") or "UNVERIFIED")
            if comm_analysis.get("authorized_for_dossier") is not True:
                cs = comm_analysis.get("clock_sync") if isinstance(comm_analysis.get("clock_sync"), dict) else {}
                c_reason = str(cs.get("reason") or "comm_analysis.authorized_for_dossier is not True")
                comm_errors.append(f"comm_analysis is not authorized for dossier: {c_reason}")
            if comm_analysis.get("ok") is not True:
                c_errs = comm_analysis.get("errors") if isinstance(comm_analysis.get("errors"), list) else []
                err_txt = "; ".join(str(e) for e in c_errs[:3]) if c_errs else "comm_analysis.ok is False"
                comm_errors.append(f"comm_analysis failed verification: {err_txt}")
            if comm_regime == "UNVERIFIED":
                comm_errors.append("comm_analysis.comm_regime is UNVERIFIED.")

            cs = comm_analysis.get("clock_sync") if isinstance(comm_analysis.get("clock_sync"), dict) else {}
            sm = comm_analysis.get("summary") if isinstance(comm_analysis.get("summary"), dict) else {}
            comm_summary = {
                "comm_regime": comm_regime,
                "ranks": comm_analysis.get("ranks"),
                "authorized_for_dossier": bool(comm_analysis.get("authorized_for_dossier") is True),
                "clock_sync_verified": bool(cs.get("verified") is True),
                "clock_sync_method": cs.get("method"),
                "max_skew_us": cs.get("max_skew_us"),
                "comm_compute_overlap_pct": sm.get("comm_compute_overlap_pct"),
                "exposed_comm_pct": sm.get("exposed_comm_pct"),
                "exposed_comm_ms": sm.get("exposed_comm_ms"),
                "host_sync_exposed_pct": sm.get("host_sync_exposed_pct"),
                "straggler_imbalance_pct": sm.get("straggler_imbalance_pct"),
                "straggler_rank": sm.get("straggler_rank"),
                "straggler_cause": sm.get("straggler_cause"),
                "transform_hints": list(comm_analysis.get("transform_hints") or [])[:2],
            }
            comm_valid = not comm_errors

    # 4. Compact fabric_info summary (purely diagnostic unless degraded)
    if isinstance(fabric_info, dict):
        f_health = str(fabric_info.get("fabric_health") or "UNKNOWN")
        fabric_summary = {
            "fabric_health": f_health,
            "host_isa": fabric_info.get("host_isa"),
            "chip": fabric_info.get("chip"),
            "memory_model": fabric_info.get("memory_model"),
            "hca_count": len(fabric_info.get("hcas") or []) if isinstance(fabric_info.get("hcas"), list) else 0,
        }
        if comm_regime is None and f_health.upper() not in ("HEALTHY", "UNKNOWN", ""):
            comm_regime = "ROCE_FABRIC_DEGRADED"

    return {
        "identity_errors": identity_errors,
        "comm_errors": comm_errors,
        "comm_valid": comm_valid,
        "comm_regime": comm_regime,
        "comm_regime_active": bool(comm_valid and comm_regime in _COMM_ACTIVE_REGIMES),
        "comm_summary": comm_summary,
        "fabric_summary": fabric_summary,
    }


# --------------------------------------------------------------------------- Dossier Assembly

def _profile_from_next_report(next_report: dict[str, Any]) -> dict[str, Any]:
    """Convert a `cuda-xray-next/1` JSON report into a timeline-only profile dict fallback.

    Used when Nsight Compute (`ncu`) is unavailable (e.g. `RmProfilingAdminOnly=1`),
    preserving kernel wall/GPU share evidence for dossier pre-gate evaluation.
    """
    summary = next_report.get("summary") if isinstance(next_report.get("summary"), dict) else {}
    wall_ms = float(summary.get("wall_span_ms") or summary.get("gpu_busy_ms") or summary.get("total_kernel_ms") or 0.0)
    wall_us = wall_ms * 1000.0
    gpu_busy_us = float(summary.get("gpu_busy_ms") or wall_ms) * 1000.0
    top_rows_in = list(next_report.get("top_kernels") or [])
    bn = next_report.get("bottleneck")
    if isinstance(bn, dict) and bn.get("kernel"):
        seen = {str(r.get("kernel") or "") for r in top_rows_in if isinstance(r, dict)}
        if str(bn.get("kernel")) not in seen:
            top_rows_in.insert(0, bn)

    tl_rows: list[dict[str, Any]] = []
    for row in top_rows_in:
        if not isinstance(row, dict):
            continue
        raw_k = str(row.get("kernel") or "").strip()
        short_k = str(row.get("short_name") or row.get("base_name") or "").strip()
        kname = short_k or raw_k
        if not kname:
            continue
        excl_us = row.get("critical_path_us")
        if excl_us is None:
            excl_us = row.get("exclusive_us")
        if excl_us is None and row.get("exclusive_ms") is not None:
            excl_us = float(row["exclusive_ms"]) * 1000.0
        excl_us_f = float(excl_us or 0.0)
        tot_us_f = float(row.get("total_us") or excl_us_f)
        app_share = (100.0 * excl_us_f / wall_us) if wall_us > 0.0 else None
        gpu_share = float(row.get("gpu_busy_share_pct") or row.get("kernel_share_pct") or (100.0 * excl_us_f / max(gpu_busy_us, 1e-9)))
        mangled = row.get("mangled_name") or (raw_k if raw_k.startswith("_Z") else None)
        demangled = row.get("demangled_name")
        bindings: list[dict[str, Any]] = []
        if mangled:
            bindings.append({
                "mangled_name": mangled,
                "demangled_name": demangled or kname,
                "source": "next_json_fallback",
            })
        tl_rows.append({
            "kernel": kname,
            "short_name": short_k or demangle_short_name(kname),
            "mangled_name": mangled,
            "demangled_name": demangled,
            "verified_symbol_bindings": bindings,
            "calls": int(row.get("calls") or 1),
            "total_us": round(tot_us_f, 3),
            "exclusive_us": round(excl_us_f, 3),
            "exclusive_share_pct": round(gpu_share, 4),
            "gpu_span_share_pct": round(gpu_share, 4),
            "app_e2e_share_pct": round(app_share, 4) if app_share is not None else None,
        })

    return {
        "schema": "cuda-xray-profile/1",
        "ok": True,
        "source": "next_json_fallback",
        "missing_metrics": ["ncu_unavailable_next_fallback"],
        "timeline": {
            "ok": True,
            "mode": "next_json_fallback",
            "wall_span_us": wall_us,
            "app_wall_us": wall_us if wall_us > 0.0 else None,
            "gpu_busy_us": gpu_busy_us,
            "gpu_trace_span_established": wall_us > 0.0,
            "whole_application_e2e_established": wall_us > 0.0,
            "app_wall_receipt_verified": False,
            "provenance_bound": False,
            "multi_device": False,
            "e2e_scope_note": "Derived from cuda-xray next JSON fallback (NCU counters unavailable, e.g. RmProfilingAdminOnly=1).",
            "top_kernels": tl_rows,
        },
    }


def build_dossier(
    *,
    kernel_name: str,
    arch: str | None = None,
    chip: str | None = None,
    analysis: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    next_report: dict[str, Any] | None = None,
    source_path: Path | str | None = None,
    sol_bw_pct: float | None = None,
    sol_memory_pct: float | None = None,
    sol_compute_pct: float | None = None,
    e2e_share_pct: float | None = None,
    overlap_ratio: float | None = None,
    grid_ctas: int | None = None,
    host_gap_pct: float | None = None,
    world_model_path: Path | str | None = None,
    hypothesis: str = "",
    hypothesis_class: str = "structural",
    sol_headroom_strict: bool = False,
    require_same_run_e2e: bool = False,
    ncu_launch_id: str | int | None = None,
    diagnostic_manual_override: bool = False,
    target_grid: Sequence[int] | None = None,
    target_block: Sequence[int] | None = None,
    target_smem: int | None = None,
    target_calls: int | None = None,
    required_geometries: Sequence[dict[str, Any]] | None = None,
    max_bytes: int = STRICT_MAX_DOSSIER_BYTES,
    is_wsl2: bool | None = None,
    comm_analysis: dict[str, Any] | None = None,
    fabric_info: dict[str, Any] | None = None,
    topo_info: dict[str, Any] | None = None,
    parallel_plan: dict[str, Any] | None = None,
    expected_host_isa: str | None = None,
    observed_host_isa: str | None = None,
) -> dict[str, Any]:
    """Combine matched SASS/PTX analysis, matched profiler stalls/SOL, arch menu, and hard pre-gate into a <15 KB dossier."""
    chip_prof = resolve_chip_profile(chip) if chip else None
    if arch is None:
        norm_arch = normalize_arch(chip_prof.arch) if chip_prof is not None else normalize_arch("sm_120a")
    else:
        norm_arch = normalize_arch(arch)
        if chip_prof is not None and base_arch(norm_arch) != base_arch(chip_prof.arch):
            raise ValueError(
                f"Conflicting chip and arch: chip {chip_prof.chip_id!r} ({chip_prof.display_name}) "
                f"has architecture {chip_prof.arch!r}, which disagrees with explicit arch {norm_arch!r}."
            )
    arch_spec = get_arch_spec(norm_arch)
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

    # 2. Collect all current source rows read-only WITHOUT selecting any row by raw name first,
    #    BEFORE acquiring the single world-model lock so concurrent appends can NEVER be lost!
    if profile is None and isinstance(next_report, dict) and next_report.get("ok") is True:
        profile = _profile_from_next_report(next_report)
    source_groups, src_meta = _collect_source_groups(analysis=analysis, profile=profile)
    profile_failed = src_meta["profile_failed"]
    tl = (profile or {}).get("timeline") if (isinstance(profile, dict) and not profile_failed) else None
    missing_metrics = list(src_meta["missing_metrics"])
    tl_gpu_span_established = bool(src_meta["tl_gpu_span_established"])
    tl_whole_app_e2e_established = bool(src_meta["tl_whole_app_e2e_established"])
    tl_scope_note = src_meta["tl_scope_note"]

    # 3. Single transactional world-model lock: load latest state, resolve EVERY source row to its complete
    #    canonical destinations before intersecting with query candidates, persist initial file / new proven
    #    aliases ONLY when unambiguous, and count attempts from the EXACT same locked snapshot!
    wm_path = Path(world_model_path)
    wm_ambiguous = False
    wm_conflict_note = ""
    include_bare_head = False
    all_valid_aliases: set[str] = set()
    all_verified_spellings: set[str] = set()
    source_verified_links: list[tuple[str, str]] = []
    resolved_canonical_kernel = canonical_kernel_id(kernel_name)
    k_analysis: dict[str, Any] | None = None
    matched_km: dict[str, Any] | None = None
    matched_tl: dict[str, Any] | None = None
    analysis_match_status = "none"
    ncu_match_status = str(src_meta["ncu_default_status"])
    tl_match_status = str(src_meta["tl_default_status"])
    try:
        with _locked_world_model(wm_path):
            existed = wm_path.exists()
            wm = load_world_model(wm_path, target=resolved_canonical_kernel, arch=norm_arch, allow_create=True)
            dirty = not existed

            res = _resolve_query_against_sources(
                wm,
                kernel_name,
                source_groups=source_groups,
                check_history_attribution=True,
                ncu_launch_id=ncu_launch_id,
            )
            resolved_canonical_kernel = res["resolved_target"]
            all_valid_aliases = set(res["group_aliases"])
            all_verified_spellings = set(res["verified_spellings"])
            source_verified_links = list(res["source_verified_symbol_links"])
            include_bare_head = bool(res["include_head_match"])
            wm_ambiguous = bool(res["is_ambiguous"])
            wm_conflict_note = str(res["conflict_note"])
            k_analysis = res["matched_by_source"].get("analysis")
            matched_km = res["matched_by_source"].get("ncu")
            matched_tl = res["matched_by_source"].get("timeline")
            if "analysis" in res["status_by_source"]:
                analysis_match_status = res["status_by_source"]["analysis"]
            if "ncu" in res["status_by_source"]:
                st_ncu = res["status_by_source"]["ncu"]
                if st_ncu == "missing" and src_meta["ncu_default_status"] == "unnamed_or_missing":
                    ncu_match_status = "unnamed_or_missing"
                else:
                    ncu_match_status = st_ncu
            if "timeline" in res["status_by_source"]:
                tl_match_status = res["status_by_source"]["timeline"]
            if matched_km is not None and isinstance(matched_km.get("missing_metrics"), list):
                missing_metrics = sorted(set(missing_metrics) | set(matched_km["missing_metrics"]))

            if not existed and not wm_ambiguous and resolved_canonical_kernel:
                wm["target"] = resolved_canonical_kernel
                wm["canonical_target"] = resolved_canonical_kernel

            # Persist newly proven explicit aliases and SQLite/ELF-verified symbol bindings ONLY when resolution succeeded cleanly!
            if not wm_ambiguous and res["source_proven_alias_links"]:
                for link_target, link_al in res["source_proven_alias_links"]:
                    if _merge_proven_alias_map(wm, link_target, [link_al]):
                        dirty = True
            if not wm_ambiguous and source_verified_links:
                for v_sp, v_tgt in source_verified_links:
                    if _merge_verified_symbol_map(wm, v_sp, v_tgt):
                        dirty = True

            if dirty:
                _atomic_write_world_model(wm_path, wm)

            failed_attempts = count_failed_structural_attempts(
                wm,
                target=resolved_canonical_kernel,
                proven_aliases=sorted(all_valid_aliases),
                verified_spellings=sorted(all_verified_spellings),
                include_bare_head=include_bare_head,
            )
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

    meas_sol_bw = matched_km.get("sol_bw_pct") if matched_km else None
    meas_sol_mem = matched_km.get("sol_memory_pct") if matched_km else None
    meas_sol_sm = matched_km.get("sol_compute_pct") if matched_km else None
    manual_override_warnings: list[str] = []
    for _lbl, _manual_v, _meas_v in (
        ("sol_bw_pct", sol_bw_pct, meas_sol_bw),
        ("sol_memory_pct", sol_memory_pct, meas_sol_mem),
        ("sol_compute_pct", sol_compute_pct, meas_sol_sm),
    ):
        if _manual_v is not None and _meas_v is not None:
            manual_override_warnings.append(
                f"Manual --{_lbl.replace('_', '-')} override ({_manual_v}%) ignored: "
                f"measured Nsight Compute {_lbl} ({_meas_v}%) cannot be overwritten."
            )

    eff_overlap = overlap_ratio
    meas_app_e2e_share: float | None = None
    eff_gpu_span_share: float | None = None
    e2e_evidence_errors: list[str] = []
    target_geometry_gate: dict[str, Any] | None = None

    if require_same_run_e2e and e2e_share_pct is not None:
        e2e_evidence_errors.append(
            "Manual --e2e-share-pct override is prohibited under --require-same-run-e2e; supply verified same-run SQLite profile evidence."
        )
    if require_same_run_e2e and any(v is not None for v in (sol_bw_pct, sol_memory_pct, sol_compute_pct)):
        e2e_evidence_errors.append(
            "Manual --sol-* overrides are prohibited under --require-same-run-e2e; supply measured Nsight Compute CSV evidence."
        )

    if require_same_run_e2e:
        if not isinstance(tl, dict) or not tl_whole_app_e2e_established:
            e2e_evidence_errors.append(
                "Strict --require-same-run-e2e requires a verified same-run SQLite timeline with whole_application_e2e_established=True."
            )
        elif tl.get("app_wall_receipt_verified") is not True or tl.get("provenance_bound") is not True:
            e2e_evidence_errors.append(
                "Strict --require-same-run-e2e requires verified external app_wall_receipt provenance bound to SQLite PID, "
                "mapped GPU UUID, and activity window (bare --app-wall-ms denominator without receipt is refused)."
            )
        # Never allow supplied NCU counter CSV rows (e.g., short-only names) to go silently unmatched under strict gating!
        km_obj = (profile or {}).get("kernel_metrics") if isinstance(profile, dict) else None
        if isinstance(km_obj, dict) and km_obj.get("ok") is True and km_obj.get("kernels") and matched_km is None:
            e2e_evidence_errors.append(
                f"Nsight Compute metrics were supplied ({len(km_obj['kernels'])} row(s)) but none matched target kernel "
                f"{kernel_name!r} (pin --kernel-name-base mangled --print-kernel-base mangled --rename-kernels 0)."
            )

    if matched_tl is not None:
        if matched_tl.get("gpu_span_share_pct") is not None:
            eff_gpu_span_share = matched_tl["gpu_span_share_pct"]
        elif tl_gpu_span_established and matched_tl.get("exclusive_share_pct") is not None:
            eff_gpu_span_share = matched_tl["exclusive_share_pct"]

        if tl_whole_app_e2e_established and isinstance(tl, dict):
            # Recompute verified app_e2e_share_pct directly from matched exclusive_us / app_wall_us;
            # NEVER fall back to GPU-only exclusive_share_pct, and reject invalid/shorter app_wall_us!
            raw_app_wall_us = tl.get("app_wall_us")
            raw_excl_us = matched_tl.get("exclusive_us")
            raw_reported_app_share = matched_tl.get("app_e2e_share_pct")
            if (
                raw_app_wall_us is None or isinstance(raw_app_wall_us, bool)
                or not isinstance(raw_app_wall_us, (int, float))
                or not math.isfinite(float(raw_app_wall_us)) or float(raw_app_wall_us) <= 0.0
            ):
                e2e_evidence_errors.append("Timeline claims whole_application_e2e_established but lacks valid positive app_wall_us.")
            else:
                aw_f = float(raw_app_wall_us)
                if not tl.get("provenance_bound"):
                    for span_k in ("wall_span_us", "runtime_api_span_us", "combined_activity_span_us"):
                        sv = tl.get(span_k)
                        if sv is not None and not isinstance(sv, bool) and aw_f < float(sv):
                            e2e_evidence_errors.append(
                                f"Timeline app_wall_us ({aw_f:.3f} us) is shorter than observed {span_k} ({float(sv):.3f} us)."
                            )
                if raw_excl_us is None or isinstance(raw_excl_us, bool) or not isinstance(raw_excl_us, (int, float)) or float(raw_excl_us) < 0.0:
                    e2e_evidence_errors.append("Matched timeline row lacks valid non-negative exclusive_us; refusing GPU-span substitution.")
                elif raw_reported_app_share is None or isinstance(raw_reported_app_share, bool):
                    e2e_evidence_errors.append("Matched timeline row omitted app_e2e_share_pct; refusing fallback to GPU-only exclusive_share_pct.")
                else:
                    recomputed_sym_share = 100.0 * float(raw_excl_us) / aw_f
                    if abs(float(raw_reported_app_share) - recomputed_sym_share) > 0.05:
                        e2e_evidence_errors.append(
                            f"Matched timeline app_e2e_share_pct ({float(raw_reported_app_share):.4f}%) conflicts with "
                            f"recomputed exclusive_us/app_wall_us ({recomputed_sym_share:.4f}%)."
                        )
                    elif not e2e_evidence_errors:
                        meas_app_e2e_share = recomputed_sym_share
                        eff_overlap = None

    if meas_app_e2e_share is not None and e2e_share_pct is not None and not require_same_run_e2e:
        manual_override_warnings.append(
            f"Manual --e2e-share-pct override ({e2e_share_pct}%) ignored: "
            f"verified SQLite app E2E share ({meas_app_e2e_share:.3f}%) cannot be overwritten."
        )

    eff_app_e2e_share: float | None = meas_app_e2e_share

    eff_req_geoms: list[dict[str, Any]] = []
    if required_geometries:
        for rg in required_geometries:
            if not isinstance(rg, dict):
                e2e_evidence_errors.append(f"Invalid required_geometries entry: {rg!r}")
                continue
            eff_req_geoms.append({
                "grid": [int(x) for x in rg["grid"]] if rg.get("grid") is not None else None,
                "block": [int(x) for x in rg["block"]] if rg.get("block") is not None else None,
                "smem": int(rg["smem"]) if rg.get("smem") is not None else None,
                "calls": int(rg["calls"]) if rg.get("calls") is not None else None,
                "role": str(rg.get("role") or "target").strip().lower(),
            })
    has_target_geom_req = any(x is not None for x in (target_grid, target_block, target_smem, target_calls))
    if has_target_geom_req:
        eff_req_geoms.insert(0, {
            "grid": [int(x) for x in target_grid] if target_grid is not None else None,
            "block": [int(x) for x in target_block] if target_block is not None else None,
            "smem": int(target_smem) if target_smem is not None else None,
            "calls": int(target_calls) if target_calls is not None else None,
            "role": "target",
        })

    if eff_req_geoms:
        if matched_tl is None or not isinstance(matched_tl.get("geometries"), list) or not matched_tl["geometries"]:
            e2e_evidence_errors.append("Target-geometry gate requested, but matched SQLite timeline row has no per-geometry records.")
        elif eff_app_e2e_share is None or not isinstance(tl, dict) or tl.get("app_wall_us") is None:
            e2e_evidence_errors.append("Target-geometry gate requires verified same-run whole-application E2E timeline.")
        else:
            aw_f = float(tl["app_wall_us"])
            prov_bound = bool(tl.get("provenance_bound"))
            exp_child_pid = tl.get("attributed_child_pid")
            exp_child_uuid = str(tl.get("attributed_device_uuid") or "").strip().upper().removeprefix("GPU-")
            sym_share_orig = float(eff_app_e2e_share)
            verified_geoms: list[dict[str, Any]] = []
            target_geom_shares: list[float] = []
            primary_target_rec: dict[str, Any] | None = None

            for req_g in eff_req_geoms:
                want_grid = req_g["grid"]
                want_block = req_g["block"]
                want_smem = req_g["smem"]
                want_calls = req_g["calls"]
                role = req_g["role"]
                matches = []
                for g in matched_tl["geometries"]:
                    if want_grid is not None and list(g.get("grid") or []) != want_grid:
                        continue
                    if want_block is not None and list(g.get("block") or []) != want_block:
                        continue
                    if want_smem is not None and int(g.get("dynamic_shared_mem_bytes", g.get("shared_mem_bytes", -1))) != want_smem:
                        continue
                    if want_calls is not None and int(g.get("calls", -1)) != want_calls:
                        continue
                    if prov_bound:
                        if g.get("pid") != exp_child_pid:
                            continue
                        g_u = str(g.get("device_uuid") or "").strip().upper().removeprefix("GPU-")
                        if not g_u or g_u != exp_child_uuid:
                            continue
                    matches.append(g)
                if len(matches) != 1:
                    e2e_evidence_errors.append(
                        f"Required geometry ({role}) requires exactly 1 unique matching geometry "
                        f"(grid={want_grid}, block={want_block}, smem={want_smem}, calls={want_calls}), found {len(matches)}."
                    )
                    continue
                mg = matches[0]
                g_excl = mg.get("exclusive_us")
                if g_excl is None or isinstance(g_excl, bool) or not isinstance(g_excl, (int, float)) or float(g_excl) < 0.0:
                    e2e_evidence_errors.append(f"Required geometry ({role}) lacks exclusive_us attribution; refusing summed total_us.")
                    continue
                if prov_bound:
                    rec_sum = tl.get("app_wall_receipt_summary") if isinstance(tl.get("app_wall_receipt_summary"), dict) else {}
                    r_t0 = rec_sum.get("external_launch_epoch_s")
                    r_t1 = rec_sum.get("external_exit_epoch_s")
                    launch_tol_s = float(tl.get("provenance_launch_tolerance_s") or 0.0001)
                    if (
                        isinstance(r_t0, bool) or not isinstance(r_t0, (int, float))
                        or isinstance(r_t1, bool) or not isinstance(r_t1, (int, float))
                        or float(r_t1) <= float(r_t0)
                    ):
                        e2e_evidence_errors.append(
                            f"Required geometry ({role}) cannot verify per-launch containment: missing valid app_wall_receipt_summary window."
                        )
                        continue
                    g_s0 = mg.get("first_start_epoch_s")
                    g_s1 = mg.get("last_end_epoch_s")
                    c_tot = int(mg.get("calls") or 0)
                    c_in = mg.get("calls_in_window")
                    c_out = mg.get("calls_outside_window")
                    c_disj = mg.get("calls_disjoint_window")
                    all_in = mg.get("all_launches_in_child_window")
                    if (
                        all_in is not True
                        or isinstance(c_in, bool) or c_in != c_tot or c_tot <= 0
                        or isinstance(c_out, bool) or c_out != 0
                        or isinstance(c_disj, bool) or c_disj != 0
                        or isinstance(g_s0, bool) or not isinstance(g_s0, (int, float))
                        or isinstance(g_s1, bool) or not isinstance(g_s1, (int, float))
                        or float(g_s1) <= float(g_s0)
                    ):
                        e2e_evidence_errors.append(
                            f"Required geometry ({role}, grid={mg.get('grid')}) failed per-launch child-window verification "
                            f"(all_in={all_in!r}, calls={c_tot}, in_window={c_in!r}, outside={c_out!r}, disjoint={c_disj!r})."
                        )
                        continue
                    r_t0_f, r_t1_f = float(r_t0), float(r_t1)
                    g_s0_f, g_s1_f = float(g_s0), float(g_s1)
                    if g_s1_f <= r_t0_f or g_s0_f >= r_t1_f:
                        e2e_evidence_errors.append(
                            f"Required geometry ({role}, grid={mg.get('grid')}) is disjoint from child receipt window "
                            f"[{r_t0_f:.6f}, {r_t1_f:.6f}] (geometry span [{g_s0_f:.6f}, {g_s1_f:.6f}])."
                        )
                        continue
                    if g_s0_f < r_t0_f - launch_tol_s or g_s1_f > r_t1_f + launch_tol_s:
                        e2e_evidence_errors.append(
                            f"Required geometry ({role}, grid={mg.get('grid')}) span [{g_s0_f:.6f}, {g_s1_f:.6f}] "
                            f"extends outside child receipt window [{r_t0_f:.6f}, {r_t1_f:.6f}] (+/- {launch_tol_s * 1000.0:.2f} ms)."
                        )
                        continue
                    if float(g_excl) > (r_t1_f - r_t0_f) * 1e6 + 100.0 or float(g_excl) > (g_s1_f - g_s0_f) * 1e6 + 100.0:
                        e2e_evidence_errors.append(
                            f"Required geometry ({role}, grid={mg.get('grid')}) exclusive_us={float(g_excl):.3f} "
                            f"exceeds verified launch/receipt window span."
                        )
                        continue
                geom_share = 100.0 * float(g_excl) / aw_f
                g_entry = {
                    "role": role,
                    "grid": mg.get("grid"),
                    "block": mg.get("block"),
                    "device_id": mg.get("device_id"),
                    "device_uuid": mg.get("device_uuid"),
                    "pid": mg.get("pid"),
                    "dynamic_shared_mem_bytes": mg.get("dynamic_shared_mem_bytes"),
                    "calls": mg.get("calls"),
                    "calls_in_window": mg.get("calls_in_window"),
                    "calls_outside_window": mg.get("calls_outside_window"),
                    "calls_disjoint_window": mg.get("calls_disjoint_window"),
                    "all_launches_in_child_window": mg.get("all_launches_in_child_window"),
                    "first_start_epoch_s": mg.get("first_start_epoch_s"),
                    "last_end_epoch_s": mg.get("last_end_epoch_s"),
                    "exclusive_us": float(g_excl),
                    "total_us": float(mg.get("total_us") or 0.0),
                    "overlap_detected": bool(mg.get("overlap_detected", False)),
                    "geometry_app_e2e_share_pct": round(geom_share, 4),
                }
                verified_geoms.append(g_entry)
                if role == "target":
                    target_geom_shares.append(geom_share)
                    if primary_target_rec is None:
                        primary_target_rec = g_entry

            if primary_target_rec is not None and not e2e_evidence_errors:
                min_target_share = min(target_geom_shares)
                target_geometry_gate = {
                    "grid": primary_target_rec["grid"],
                    "block": primary_target_rec["block"],
                    "device_id": primary_target_rec["device_id"],
                    "device_uuid": primary_target_rec["device_uuid"],
                    "pid": primary_target_rec["pid"],
                    "dynamic_shared_mem_bytes": primary_target_rec["dynamic_shared_mem_bytes"],
                    "calls": primary_target_rec["calls"],
                    "exclusive_us": primary_target_rec["exclusive_us"],
                    "total_us": primary_target_rec["total_us"],
                    "overlap_detected": primary_target_rec["overlap_detected"],
                    "symbol_app_e2e_share_pct": round(sym_share_orig, 4),
                    "geometry_app_e2e_share_pct": round(min_target_share, 4),
                    "passed_2pct_gate": bool(min_target_share >= DEFAULT_E2E_SHARE_MIN_PCT and sym_share_orig >= DEFAULT_E2E_SHARE_MIN_PCT),
                    "required_geometries": verified_geoms,
                }
                # Attribute target share STRICTLY from role="target" geometry (NEVER pooled with companion!)
                # and require BOTH target geometry AND full symbol to clear >= 2% E2E share!
                eff_app_e2e_share = min(sym_share_orig, min_target_share)

    eff_host_gap = host_gap_pct if host_gap_pct is not None else (tl.get("host_gap_pct") if (isinstance(tl, dict) and tl.get("ok") is not False) else None)

    # Determine effective SOL / E2E values for pre-gate:
    # - Measured NCU SOL and verified SQLite app E2E ALWAYS take precedence (manual flags NEVER overwrite measured values or erase a saturation veto!).
    # - Unmeasured manual SOL / E2E flags require explicit `diagnostic_manual_override=True` and ALWAYS mark the dossier non-authorizing (`authorized=False`).
    manual_sol_unmeasured = (
        (meas_sol_bw is None and sol_bw_pct is not None)
        or (meas_sol_mem is None and sol_memory_pct is not None)
        or (meas_sol_sm is None and sol_compute_pct is not None)
    )
    manual_e2e_unmeasured = (
        eff_app_e2e_share is None
        and e2e_share_pct is not None
        and not require_same_run_e2e
    )
    manual_unmeasured_requested = manual_sol_unmeasured or manual_e2e_unmeasured
    manual_override_used = False

    if diagnostic_manual_override:
        eff_sol_bw = meas_sol_bw if meas_sol_bw is not None else sol_bw_pct
        eff_sol_mem = meas_sol_mem if meas_sol_mem is not None else sol_memory_pct
        eff_sol_sm = meas_sol_sm if meas_sol_sm is not None else sol_compute_pct
        if eff_app_e2e_share is None and not require_same_run_e2e:
            eff_app_e2e_share = e2e_share_pct
        manual_override_used = manual_unmeasured_requested
        if manual_override_used:
            manual_override_warnings.append(
                "Diagnostic manual override active: unmeasured manual SOL/E2E estimates are non-authorizing (authorized=False)."
            )
    else:
        eff_sol_bw = meas_sol_bw
        eff_sol_mem = meas_sol_mem
        eff_sol_sm = meas_sol_sm
        if manual_unmeasured_requested:
            manual_override_warnings.append(
                "Manual --sol-* / --e2e-share-pct estimates ignored for authorization without measured profile evidence; "
                "pass diagnostic_manual_override=True (--diagnostic-manual-override) for a non-authorizing diagnostic dossier."
            )

    comm_ctx = _validate_comm_fabric_and_identity(
        profile=profile,
        comm_analysis=comm_analysis,
        fabric_info=fabric_info,
        expected_host_isa=expected_host_isa,
        observed_host_isa=observed_host_isa,
    )

    if (
        ncu_match_status == "ambiguous"
        or tl_match_status == "ambiguous"
        or analysis_match_status == "ambiguous"
        or wm_ambiguous
    ):
        reason_detail = (
            wm_conflict_note
            if wm_ambiguous and wm_conflict_note
            else (
                f"Ambiguous kernel match for {kernel_name!r} "
                f"(analysis={analysis_match_status}, ncu={ncu_match_status}, timeline={tl_match_status})."
            )
        )
        gate = {
            "passed": False,
            "status": "BLOCK_AMBIGUOUS_KERNEL",
            "reason": reason_detail + " Specify the exact mangled or complete overloaded kernel signature.",
            "max_sol_pct": None,
            "sol_headroom_pct": None,
            "share_scope": "unmeasured",
            "gpu_trace_span_established": False,
            "whole_application_e2e_established": False,
            "gpu_span_share_pct": None,
            "e2e_share_pct": None,
            "failed_structural_attempts": failed_attempts,
            "max_failed_attempts": HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS,
            "warnings": list(manual_override_warnings),
        }
    elif e2e_evidence_errors:
        gate = {
            "passed": False,
            "status": "BLOCK_MISSING_EVIDENCE",
            "reason": "Pre-gate blocked on invalid/missing same-run E2E evidence: " + "; ".join(e2e_evidence_errors),
            "max_sol_pct": None,
            "sol_headroom_pct": None,
            "share_scope": "gpu_trace_span_diagnostic_only" if eff_gpu_span_share is not None else "unmeasured",
            "gpu_trace_span_established": eff_gpu_span_share is not None,
            "whole_application_e2e_established": False,
            "gpu_span_share_pct": round(eff_gpu_span_share, 4) if eff_gpu_span_share is not None else None,
            "e2e_share_pct": None,
            "failed_structural_attempts": failed_attempts,
            "max_failed_attempts": HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS,
            "warnings": list(e2e_evidence_errors) + list(manual_override_warnings),
        }
    else:
        gate = evaluate_pre_gate(
            sol_bw_pct=eff_sol_bw,
            sol_memory_pct=eff_sol_mem,
            sol_compute_pct=eff_sol_sm,
            e2e_share_pct=eff_app_e2e_share,
            gpu_span_share_pct=eff_gpu_span_share,
            overlap_ratio=eff_overlap,
            failed_structural_attempts=failed_attempts,
            sol_headroom_strict=sol_headroom_strict,
            hypothesis_class=hypothesis_class,
            comm_regime_active=bool(comm_ctx["comm_regime_active"]),
        )
        if manual_override_warnings:
            gate["warnings"] = list(gate.get("warnings") or []) + list(manual_override_warnings)
        if manual_unmeasured_requested and not diagnostic_manual_override and gate["status"] == "BLOCK_MISSING_EVIDENCE":
            gate["reason"] = (
                str(gate["reason"]).rstrip()
                + " Manual --sol-* / --e2e-share-pct estimates require measured profile evidence for authorization "
                "(pass --diagnostic-manual-override for non-authorizing diagnostic output)."
            )
        if manual_override_used:
            gate["manual_override_used"] = True
            gate["diagnostic_only"] = True
            if gate["passed"]:
                gate["diagnostic_passed"] = True
                gate["passed"] = False
                gate["status"] = "DIAGNOSTIC_ONLY"
                gate["reason"] = (
                    "Diagnostic-only dossier (authorized=False): evaluated using manual --sol-* / --e2e-share-pct "
                    "estimates without measured profile evidence. "
                    + str(gate["reason"])
                )
            else:
                gate["diagnostic_passed"] = False

    # Fail-closed identity & comm evidence enforcement: can ONLY block (never upgrade a blocked legacy dossier!)
    if comm_ctx["identity_errors"]:
        gate["passed"] = False
        gate["status"] = "BLOCK_IDENTITY_MISMATCH"
        gate["reason"] = "Pre-gate blocked on identity mismatch: " + "; ".join(comm_ctx["identity_errors"])
        gate["warnings"] = list(gate.get("warnings") or []) + list(comm_ctx["identity_errors"])
    elif comm_ctx["comm_errors"]:
        gate["passed"] = False
        gate["status"] = "BLOCK_COMM_EVIDENCE_INVALID"
        gate["reason"] = "Pre-gate blocked on invalid/unverified comm_analysis evidence: " + "; ".join(comm_ctx["comm_errors"])
        gate["warnings"] = list(gate.get("warnings") or []) + list(comm_ctx["comm_errors"])
    if target_geometry_gate is not None:
        gate["target_geometry_gate"] = target_geometry_gate
    gate.setdefault("manual_override_used", bool(manual_override_used))
    gate.setdefault("diagnostic_only", bool(manual_override_used))

    # Extract WSL2/unprivileged profiler diagnostics & validated fallback timing evidence (without weakening fail-closed authorization)
    prof_dict = profile if isinstance(profile, dict) else {}
    prof_env = prof_dict.get("environment") if isinstance(prof_dict.get("environment"), dict) else {}
    if is_wsl2 is not None:
        eff_wsl2 = bool(is_wsl2)
    elif "is_wsl2" in prof_env:
        eff_wsl2 = bool(prof_env["is_wsl2"])
    else:
        eff_wsl2 = detect_wsl2()["is_wsl2"]

    prof_km = prof_dict.get("kernel_metrics") if isinstance(prof_dict.get("kernel_metrics"), dict) else {}
    prof_tl = prof_dict.get("timeline") if isinstance(prof_dict.get("timeline"), dict) else {}
    prof_fb = prof_dict.get("fallback") if isinstance(prof_dict.get("fallback"), dict) else {}
    ncu_perm_denied = prof_km.get("permission_error") == "ERR_NVGPUCTRPERM"
    nsys_no_kern = prof_tl.get("diagnostic_code") == "nsys_no_kernel_activity"
    fb_timing_ok = bool(prof_fb.get("triggered") and prof_fb.get("ok") and prof_fb.get("duration_us") is not None)
    prof_ext_wall_ms = prof_dict.get("external_wall_ms")

    fallback_timing_summary: dict[str, Any] | None = None
    if fb_timing_ok:
        fallback_timing_summary = {
            "duration_us": prof_fb.get("duration_us"),
            "app_wall_ms": prof_fb.get("app_wall_ms") if prof_fb.get("app_wall_ms") is not None else prof_ext_wall_ms,
            "external_wall_ms": prof_ext_wall_ms,
            "measured_wall_ms": prof_fb.get("measured_wall_ms"),
            "kernel": prof_fb.get("kernel"),
            "calls": prof_fb.get("calls"),
            "timing_source": prof_fb.get("timing_source") or "cuda_events",
            "argv": prof_fb.get("fallback_argv") or prof_fb.get("argv"),
        }

    unprivileged_guidance: dict[str, Any] | None = None
    if ncu_perm_denied or nsys_no_kern or fb_timing_ok:
        unprivileged_guidance = build_unprivileged_fallback_guidance(
            is_wsl2=eff_wsl2,
            kernel_name=kernel_name,
            arch=norm_arch,
        )

    gate_remediation: dict[str, Any] | None = None
    if ncu_perm_denied or nsys_no_kern:
        gate_remediation = {}
        if ncu_perm_denied:
            gate_remediation["ncu"] = ncu_permission_remediation(is_wsl2=eff_wsl2)
        if nsys_no_kern:
            gate_remediation["nsys"] = nsys_no_kernel_remediation(is_wsl2=eff_wsl2)

    if gate["status"] == "BLOCK_MISSING_EVIDENCE" and not require_same_run_e2e and not e2e_evidence_errors and not manual_override_used:
        if fb_timing_ok:
            gate["status"] = "UNPRIVILEGED_TIMING_ONLY"
            gate["passed"] = False
            gate["degraded"] = True
            gate["fallback_duration_us"] = fallback_timing_summary["duration_us"] if fallback_timing_summary else None
            gate["external_wall_ms"] = prof_ext_wall_ms
            gate["fallback_app_wall_ms"] = fallback_timing_summary["app_wall_ms"] if fallback_timing_summary else None
            wall_part = (
                f", app_wall_ms={fallback_timing_summary['app_wall_ms']} ms"
                if (fallback_timing_summary and fallback_timing_summary.get("app_wall_ms") is not None)
                else ""
            )
            perm_part = (" " + format_ncu_permission_warning(is_wsl2=eff_wsl2)) if ncu_perm_denied else ""
            nsys_part = " Nsight Systems recorded 0 CUDA kernels (nsys_no_kernel_activity)." if nsys_no_kern else ""
            gate["reason"] = (
                f"Degraded unprivileged timing mode (UNPRIVILEGED_TIMING_ONLY; authorized=False): recorded validated "
                f"fallback timing (duration_us={prof_fb.get('duration_us')} us{wall_part}) without NCU SOL% or verified "
                f"whole-application E2E share%.{nsys_part}{perm_part} Continue inside cuda-xray using `cuda-xray analyze` "
                "(static PTX/SASS cliffs), `cuda_xray_hook.h` / `--fallback-cmd` timing, `cuda-xray diff-test`, and `cuda-xray pick` (ABBA)."
            )
        elif ncu_perm_denied or nsys_no_kern:
            extra_notes: list[str] = []
            if ncu_perm_denied:
                extra_notes.append(format_ncu_permission_warning(is_wsl2=eff_wsl2))
            if nsys_no_kern:
                extra_notes.append(
                    "Nsight Systems recorded 0 CUDA kernel rows (nsys_no_kernel_activity)."
                )
            gate["warnings"] = list(gate.get("warnings") or []) + extra_notes
            gate["reason"] = (
                str(gate["reason"]).rstrip()
                + " "
                + " ".join(extra_notes)
                + " For immediate unprivileged work inside cuda-xray, run `cuda-xray analyze`, "
                "`cuda-xray profile --fallback-cmd <timing_cmd>` (or `cuda_xray_hook.h`), `diff-test`, and `pick`."
            )
    if gate_remediation is not None:
        gate["remediation"] = gate_remediation
    gate.setdefault("degraded", False)

    ncu_launch_count = (
        int(matched_km.get("ncu_launch_count") or 1) if matched_km is not None else 0
    )
    if matched_km is not None:
        if isinstance(matched_km.get("ncu_launch_ids"), list) and matched_km["ncu_launch_ids"]:
            ncu_launch_ids = [str(x) for x in matched_km["ncu_launch_ids"]]
        elif str(matched_km.get("id") or "").strip():
            ncu_launch_ids = [str(matched_km["id"]).strip()]
        else:
            ncu_launch_ids = []
    else:
        ncu_launch_ids = []

    stalls = (matched_km.get("top_stalls") if matched_km else None) or []
    sm_count = chip_prof.sm_count if chip_prof else None
    hints = stall_transform_hints(
        norm_arch,
        stalls,
        grid_ctas=grid_ctas,
        sm_count=sm_count,
        host_gap_pct=eff_host_gap,
    )
    sku_advisories = build_sku_roofline_advisories(
        norm_arch,
        chip_prof=chip_prof,
        k_analysis=k_analysis,
        matched_km=matched_km,
    )
    src_extract = extract_kernel_source(source_path, kernel_name) if source_path else {"found": False}

    def _cap_field(text: str, max_field_bytes: int) -> str:
        raw = str(text or "")
        if len(raw.encode("utf-8")) <= max_field_bytes:
            return raw
        return _trim_utf8_bytes(raw, max_field_bytes).rstrip()

    def _render(
        code_line_limit: int,
        *,
        hyp_bytes: int = 320,
        max_attempts_shown: int = 8,
        max_hints_shown: int = 6,
        max_heuristics_shown: int = 6,
        compact: bool = False,
    ) -> str:
        if gate.get("share_scope") == "application_e2e":
            diag_gpu = (
                f" | gpu_span_share=`{gate.get('gpu_span_share_pct')}`% (diagnostic only)"
                if gate.get("gpu_span_share_pct") is not None
                else ""
            )
            share_str = f"app_e2e_share=`{gate.get('e2e_share_pct')}`%{diag_gpu}"
        elif gate.get("share_scope") == "gpu_trace_span_diagnostic_only":
            share_str = f"gpu_span_share=`{gate.get('gpu_span_share_pct')}`% (diagnostic only; does not authorize)"
        else:
            share_str = "gpu_span_share=`None` | app_e2e_share=`None`"
        md_lines: list[str] = [
            f"# CUDA X-Ray Kernel Dossier: `{_cap_field(kernel_name, 120)}` (`{norm_arch}` · {chip_prof.display_name if chip_prof else arch_spec.family})",
            "",
            "## 1. Pre-Gate & Hard Attempt Cap",
            f"- **Status:** `{gate['status']}` (`passed={gate['passed']}`) — {_cap_field(gate['reason'], 180 if compact else 320)}",
            f"- **Metrics:** max_SOL=`{gate['max_sol_pct']}`% | headroom=`{gate['sol_headroom_pct']}`% | "
            f"{share_str} | failed_structural=`{gate['failed_structural_attempts']}/{gate['max_failed_attempts']}`",
        ]
        if tl_scope_note and not compact:
            md_lines.append(f"- **Trace Scope:** {_cap_field(tl_scope_note, 240)}")
        if hypothesis and hyp_bytes > 0:
            md_lines.append(f"- **Hypothesis ({hypothesis_class}):** {_cap_field(hypothesis, hyp_bytes)}")

        md_lines.extend(["", "## 2. Static Compiler / SASS / PTX Forensics"])
        if k_analysis:
            occ = k_analysis.get("occupancy") or {}
            rc = occ.get("next_register_cliff") or {}
            sc = occ.get("next_smem_cliff") or {}
            inst = k_analysis.get("instructions") or {}
            md_lines.append(
                f"- **Resources:** regs=`{k_analysis['registers']}` (eff `{occ.get('effective_registers_per_thread')}`/thr), "
                f"SMEM=`{k_analysis['smem_bytes']}` B, BAR.SYNC=`{k_analysis['bar_sync_count']}`, "
                f"Occ=`{occ.get('theoretical_occupancy_pct')}`% (`{occ.get('active_blocks_per_sm')}` blk/SM)"
            )
            if not compact:
                md_lines.extend([
                    f"- **Spills/Stack:** `{k_analysis['spill_stores']}B st / {k_analysis['spill_loads']}B ld`, stack=`{k_analysis['stack_bytes']}` B (inst: `{inst.get('source')}`)",
                    f"- **Next Register Cliff:** {_cap_field(rc.get('note', 'n/a'), 220)}",
                    f"- **Next SMEM Byte Cliff:** {_cap_field(sc.get('note', 'n/a'), 220)}",
                ])
                for h in (k_analysis.get("heuristics") or [])[:max_heuristics_shown]:
                    md_lines.append(f"- **[{h['kind'].upper()}/{h['severity']}]** {_cap_field(h['message'], 240)}")
                for note in k_analysis.get("fp8_nvfp4_isa_notes") or []:
                    if note["level"] != "info":
                        md_lines.append(f"- **ISA {note['level'].upper()}:** {_cap_field(note['note'], 220)}")
        else:
            md_lines.append(f"- No matching static entry (`{analysis_match_status}`).")

        md_lines.extend(["", "## 3. Profiler SOL, Top-5 Warp Stalls & Roofline"])
        if matched_km:
            roof = matched_km.get("roofline") or {}
            md_lines.append(
                f"- **SOL:** DRAM_BW=`{eff_sol_bw}`% | Mem=`{eff_sol_mem}`% | Compute=`{eff_sol_sm}`% | "
                f"Occ=`{matched_km.get('achieved_occupancy_pct')}`% | L1=`{matched_km.get('l1_hit_pct')}`% | "
                f"L2=`{matched_km.get('l2_hit_pct')}`% | Dur=`{matched_km.get('duration_us')}` us"
            )
            if not compact and ncu_launch_count > 1:
                md_lines.append(
                    f"- **NCU Launches:** count=`{ncu_launch_count}` (conservative max SOL across IDs `{','.join(ncu_launch_ids[:8])}`"
                    + (f" | worst_headroom=`{matched_km.get('worst_case_sol_headroom_pct')}`% | median_headroom=`{matched_km.get('median_sol_headroom_pct')}`%" if matched_km.get("median_sol_headroom_pct") is not None else "")
                    + ")"
                )
            if not compact and roof.get("roofline_floor_us") is not None:
                mem_src = matched_km.get("memory_counter_source")
                src_tag = f" | src=`{mem_src}`" if mem_src else ""
                md_lines.append(
                    f"- **DRAM Roofline:** measured=`{roof.get('dram_bytes_measured')}` B | floor=`{roof.get('roofline_floor_us')}` us | "
                    f"gap=`{roof.get('roofline_gap_ratio')}`x | amp=`{roof.get('dram_amplification_ratio')}`x{src_tag}"
                )
            if not compact and sku_advisories:
                for adv in sku_advisories[:2]:
                    md_lines.append(f"- **SKU Advisory (`{adv['code']}`):** {_cap_field(adv['message'], 240)}")
            if stalls:
                st_lim = 3 if compact else 5
                md_lines.append("- **Top-5 Stalls:** " + ", ".join(f"`{s['stall']}`={s['value']}{s.get('unit', '%')}" for s in stalls[:st_lim]))
        else:
            md_lines.append(f"- No matching Nsight Compute metrics (`{ncu_match_status}`).")
        if fallback_timing_summary:
            md_lines.append(
                f"- **Unprivileged Timing Fallback (`UNPRIVILEGED_TIMING_ONLY`):** "
                f"duration=`{fallback_timing_summary.get('duration_us')}` us | "
                f"app_wall=`{fallback_timing_summary.get('app_wall_ms')}` ms | "
                f"source=`{fallback_timing_summary.get('timing_source')}` (SOL counters unmeasured)"
            )
        if ncu_perm_denied and not compact:
            md_lines.append(
                f"- **NCU Remediation (`{'wsl2' if eff_wsl2 else 'linux'}`):** "
                f"{_cap_field(format_ncu_permission_warning(is_wsl2=eff_wsl2), 420)}"
            )
        if nsys_no_kern and not compact:
            md_lines.append(
                "- **Nsys Diagnostic:** `nsys_no_kernel_activity` (0 CUDA kernels recorded in `CUPTI_ACTIVITY_KIND_KERNEL`)."
            )
        if unprivileged_guidance and not compact and not matched_km:
            md_lines.append(
                "- **Unprivileged Next Steps:** Stay in cuda-xray with `cuda-xray analyze` (static PTX/SASS), "
                "`profile --fallback-cmd` / `cuda_xray_hook.h` (`CUDA_XRAY_TIME_LAUNCH`), `diff-test`, and `pick` (ABBA)."
            )
        if missing_metrics and not compact:
            md_lines.append(f"- **Missing Metrics:** `{_cap_field(', '.join(missing_metrics), 200)}`")

        if comm_ctx["comm_summary"] is not None or comm_ctx["fabric_summary"] is not None:
            md_lines.extend(["", "## 3b. Distributed / Comm Regime"])
            csum = comm_ctx["comm_summary"]
            fsum = comm_ctx["fabric_summary"]
            if csum is not None:
                if compact:
                    md_lines.append(
                        f"- **Comm:** `{csum['comm_regime']}` (ranks=`{csum['ranks']}`, "
                        f"ov=`{csum['comm_compute_overlap_pct']}`%, exp=`{csum['exposed_comm_pct']}`%, "
                        f"strag=`{csum['straggler_rank']}`)"
                    )
                else:
                    md_lines.append(
                        f"- **Comm Regime:** `{csum['comm_regime']}` (ranks=`{csum['ranks']}`, "
                        f"clock_sync=`{'verified' if csum['clock_sync_verified'] else 'unverified'}`, "
                        f"max_skew=`{csum['max_skew_us']}` us)"
                    )
                    md_lines.append(
                        f"- **Overlap / Exposure:** overlap=`{csum['comm_compute_overlap_pct']}`% | "
                        f"exposed_comm=`{csum['exposed_comm_pct']}`% (`{csum['exposed_comm_ms']}` ms) | "
                        f"host_sync=`{csum['host_sync_exposed_pct']}`% | "
                        f"straggler=`{csum['straggler_rank']}` ({csum['straggler_cause'] or 'n/a'}, `{csum['straggler_imbalance_pct']}`%)"
                    )
                    for chint in csum.get("transform_hints") or []:
                        md_lines.append(f"- **Comm Action:** {_cap_field(chint, 200)}")
            if fsum is not None:
                md_lines.append(
                    f"- **Fabric:** health=`{fsum['fabric_health']}` | memory_model=`{fsum['memory_model']}` | "
                    f"host_isa=`{fsum['host_isa']}` | hcas=`{fsum['hca_count']}`"
                )

        md_lines.extend(["", f"## 4. Architecture Transform Menu (`{norm_arch}`)"])
        if hints and max_hints_shown > 0:
            for h in hints[:max_hints_shown]:
                md_lines.append(f"- `{h['key']}` ({h['value']}{h['unit']}): {_cap_field(h['prescription'], 140 if compact else 260)}")
        else:
            md_lines.append("- No matching triggers.")

        md_lines.extend(["", "## 5. Persistent World-Model (Tried Hypotheses)"])
        attempts = (wm.get("attempts") or [])[-max_attempts_shown:] if max_attempts_shown > 0 else []
        if attempts:
            for a in attempts:
                md_lines.append(
                    f"- `{a.get('id')}` [{a.get('kind')}/{a.get('status')}] {_cap_field(a.get('hypothesis') or '', 80 if compact else 160)}"
                )
        else:
            md_lines.append(f"- Recorded=`{len(wm.get('attempts') or [])}`, failed_structural=`{failed_attempts}/{HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS}`.")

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

    # Budget variable fields and source code progressively so ALL 5 required section headers survive!
    budget_tiers = [
        (160, 400, 8, 6, 6, False),
        (80, 320, 8, 6, 6, False),
        (30, 240, 6, 4, 4, False),
        (10, 180, 4, 3, 2, False),
        (0, 160, 4, 3, 2, False),
        (0, 80, 2, 2, 0, True),
        (0, 32, 0, 0, 0, True),
    ]
    markdown = ""
    for code_lim, hyp_b, att_n, hint_n, heur_n, comp_flag in budget_tiers:
        markdown = _render(
            code_lim,
            hyp_bytes=hyp_b,
            max_attempts_shown=att_n,
            max_hints_shown=hint_n,
            max_heuristics_shown=heur_n,
            compact=comp_flag,
        )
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

    authorized = bool(gate["passed"]) and not manual_override_used
    out_dossier: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": authorized,
        "authorized": authorized,
        "degraded": bool(gate.get("degraded", False)),
        "manual_override_used": bool(manual_override_used),
        "diagnostic_only": bool(manual_override_used),
        "ncu_launch_count": ncu_launch_count,
        "ncu_launch_ids": ncu_launch_ids,
        "dossier_digest": dossier_digest,
        "kernel": kernel_name,
        "canonical_kernel": resolved_canonical_kernel,
        "proven_aliases": sorted(all_valid_aliases),
        "verified_spellings": sorted(all_verified_spellings),
        "verified_symbol_bindings": [
            {"demangled_name": v_sp, "mangled_name": v_tgt} for v_sp, v_tgt in source_verified_links
        ],
        "arch": norm_arch,
        "chip": chip_prof.chip_id if chip_prof else None,
        "gate": gate,
        "share_scope": gate.get("share_scope"),
        "gpu_trace_span_established": bool(gate.get("gpu_trace_span_established", False)),
        "whole_application_e2e_established": bool(gate.get("whole_application_e2e_established", False)),
        "e2e_scope_note": tl_scope_note,
        "transform_hints": hints,
        "sku_advisories": sku_advisories,
        "missing_metrics": missing_metrics,
        "world_model_path": str(wm_path),
        "world_model_attempts": len(wm.get("attempts") or []),
        "failed_structural_attempts": failed_attempts,
        "dossier_bytes": dossier_bytes,
        "max_bytes": eff_max_bytes,
        "within_budget": dossier_bytes <= eff_max_bytes,
        "markdown": markdown,
    }
    if fallback_timing_summary is not None:
        out_dossier["fallback_timing"] = fallback_timing_summary
    if unprivileged_guidance is not None:
        out_dossier["unprivileged_guidance"] = unprivileged_guidance
    if comm_analysis is not None or fabric_info is not None:
        out_dossier["comm_regime"] = comm_ctx["comm_regime"]
        if comm_ctx["comm_summary"] is not None:
            out_dossier["comm_summary"] = comm_ctx["comm_summary"]
        if comm_ctx["fabric_summary"] is not None:
            out_dossier["fabric_summary"] = comm_ctx["fabric_summary"]
    if isinstance(topo_info, dict) and topo_info.get("schema") == "cuda-xray-topo/1":
        out_dossier["topo_summary"] = {
            "gpu_count": topo_info.get("gpu_count"),
            "p2p_status": topo_info.get("p2p_status"),
            "diagnostic_codes": list(topo_info.get("diagnostic_codes") or []),
            "recommended_cuda_visible_devices": (topo_info.get("recommended_ordering") or {}).get("cuda_visible_devices"),
        }
    if isinstance(parallel_plan, dict) and parallel_plan.get("schema") == "cuda-xray-parallel-plan/1":
        rec = parallel_plan.get("recommended") if isinstance(parallel_plan.get("recommended"), dict) else None
        out_dossier["parallel_plan_summary"] = {
            "runtime_verified": False,
            "gpu_count": parallel_plan.get("gpu_count"),
            "recommended_layout": rec.get("layout") if rec else None,
            "tp": rec.get("tp") if rec else None,
            "pp": rec.get("pp") if rec else None,
            "ep": rec.get("ep") if rec else None,
            "cuda_visible_devices": rec.get("cuda_visible_devices") if rec else parallel_plan.get("recommended_cuda_visible_devices"),
            "warning_codes": list(parallel_plan.get("warning_codes") or []),
        }
    return out_dossier
