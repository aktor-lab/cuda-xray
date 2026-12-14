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
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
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


def canonical_kernel_id(name: str) -> str:
    """Losslessly normalize a C++/CUDA kernel identity while PRESERVING namespaces (including anonymous and spaced
    namespaces), template arguments, complete overload parameter signatures, and exact case.

    Strips only return-type prefixes and superficial spacing (`const float*` == `float const*`, `int *` == `int*`).
    Distinguishes `(anonymous namespace)::foo(int*)` from `(anonymous namespace)::bar(float*)`,
    `ns::sub::foo(int*)` from `ns::sub::bar(int*)`, `_Z3fooPi` from `_Z3fooPf`, `foo<int>` from `foo<double>`, and `B` from `b`.
    """
    s = _demangle_full(str(name or "").strip())
    if not s:
        return ""
    head, inner_params = _split_trailing_param_list(s)

    # Protect `(anonymous namespace)` and collapse spaced `::`, `<`, `>`, `,` BEFORE stripping leading return type!
    ANON_SENTINEL = "__CUDA_XRAY_ANON_NS__"
    norm_head = re.sub(r"\(\s*anonymous\s+namespace\s*\)", ANON_SENTINEL, head)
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
    ident = (parts[-1] if parts else norm_head).replace(ANON_SENTINEL, "(anonymous namespace)").strip()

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
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


VALID_ATTEMPT_KINDS: frozenset[str] = frozenset({"structural", "param"})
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
    return data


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


def _world_model_known_targets(wm: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Return `(attempt_targets, all_known_targets)` for a validated world-model dict."""
    attempt_targets: set[str] = {
        canonical_kernel_id(str(a.get("canonical_target") or a.get("target") or wm.get("target") or ""))
        for a in (wm.get("attempts") or [])
        if str(a.get("canonical_target") or a.get("target") or wm.get("target") or "").strip()
    }
    all_targets: set[str] = set(attempt_targets)
    if wm.get("canonical_target"):
        all_targets.add(canonical_kernel_id(str(wm["canonical_target"])))
    elif wm.get("target"):
        all_targets.add(canonical_kernel_id(str(wm["target"])))
    for mapped_list in (wm.get("proven_alias_map") or {}).values():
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
) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str], Any]:
    """Build transitive explicit alias + head graph from `wm['proven_alias_map']`, attempt aliases, and current source entries.

    Returns `(raw_targets_by_alias, resolved_targets_by_alias, cyclic_aliases, resolve_node)`:
      - Parameterless heads (`ak == _strip_param_list(target)`) and self-aliases are never treated as explicit aliases.
      - `resolve_node(node)` is the SINGLE shared node resolver for queries, profile rows, and history records:
        it combines direct head overloads (`overloads_by_head`) AND transitive explicit alias edges (`raw_by_alias`)
        simultaneously and detects cycles conservatively.
    """
    raw_by_alias: dict[str, set[str]] = {}

    def _add_link(alias_raw: str, target_raw: str) -> None:
        ct = canonical_kernel_id(str(target_raw or "").strip())
        sa = str(alias_raw or "").strip()
        if not ct or not sa or not _is_valid_proven_alias(ct, sa):
            return
        ca = canonical_kernel_id(sa)
        if not ca or ca == ct or ca == _strip_param_list(ct):
            return
        raw_by_alias.setdefault(ca, set()).add(ct)

    pmap = wm.get("proven_alias_map")
    if isinstance(pmap, dict):
        for ak, av in pmap.items():
            for mt in (av or []):
                _add_link(str(ak), str(mt))

    for a in (wm.get("attempts") or []):
        rt = str(a.get("canonical_target") or a.get("target") or wm.get("target") or "").strip()
        for al in (a.get("proven_aliases") or []):
            _add_link(str(al), rt)

    for e in source_entries:
        ecid = _entry_canonical_id(e)
        for al in (e.get("proven_aliases") or []):
            _add_link(str(al), ecid)

    if extra_target:
        for al in extra_aliases:
            _add_link(str(al), extra_target)

    # Index overloads by complete head across ALL known targets (including raw alias endpoints)
    universe: set[str] = set(all_targets)
    for ak, raw_ts in raw_by_alias.items():
        universe.add(ak)
        universe.update(raw_ts)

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
        # Concrete full overload signature is always a terminal identity
        nh = _strip_param_list(cn)
        if cn != nh:
            return {cn}, False
        if cn in visiting:
            return set(), True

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

    return raw_by_alias, resolved_by_alias, cyclic_aliases, _resolve_node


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

    Uses ONE shared node resolver (`resolve_node`) for every requested query, matched row, profile row, and history record:
      1. Keeps the original `requested_query` independent from any row-matched `target_id`: if `requested_query`
         is shorthand/alias that differs from `target_id`, resolves `requested_query` across ALL current source
         rows AND persisted history, blocking cycles, multiple viable destinations in current evidence, or
         conflicting explicit alias destinations while preserving unique local shorthand and exact signatures.
      2. Combines direct head overloads AND transitive explicit alias destinations simultaneously; requires a
         SINGLE non-cyclic destination for any unresolved shorthand or alias target.
      3. Keeps concrete full overload signatures distinct and independent; when `check_history_attribution=True`,
         excludes ambiguous/cyclic aliases or heads when no historical attempt was recorded under them and fails
         closed conservatively whenever historical attempts exist under an ambiguous/cyclic head or alias.
      4. When `source_groups` is supplied, resolves EVERY row in each source through the exact same
         `resolve_node` and blocks conflicting/duplicate equivalent rows before metrics or writes proceed.
    Returns `(resolved_target, group_aliases, include_head_match, is_ambiguous, conflict_note)`.
    """
    eff_target = canonical_kernel_id(target_id)
    req_id = canonical_kernel_id(requested_query) if requested_query else eff_target
    if not eff_target:
        return "", set(), False, False, ""

    attempt_targets, wm_all_targets = _world_model_known_targets(wm)
    source_targets = {_entry_canonical_id(e) for e in source_entries if _entry_canonical_id(e)}
    all_targets = wm_all_targets | source_targets | {eff_target}
    if req_id:
        all_targets.add(req_id)
    all_targets.discard("")

    raw_by_alias, resolved_by_alias, cyclic_aliases, resolve_node = _build_effective_alias_graph(
        wm,
        all_targets=all_targets,
        source_entries=source_entries,
        extra_target=eff_target,
        extra_aliases=source_aliases,
    )

    # Step 1a: If the caller supplied a shorthand/alias `requested_query` that differs from the row-matched
    #          concrete `eff_target`, validate `requested_query` FIRST through `resolve_node` so matching a
    #          single literal/bare row NEVER discards persisted alias collisions or cycles!
    if req_id and req_id != eff_target:
        rq_terms, rq_cyc = resolve_node(req_id)
        if rq_cyc:
            return (
                req_id,
                set(),
                False,
                True,
                f"Cyclic or unresolved shorthand/alias chain for requested query {requested_query!r} "
                f"(destinations={sorted(rq_terms)})",
            )
        viable = rq_terms & source_targets if source_targets else set()
        if len(viable) > 1:
            return (
                req_id,
                set(),
                False,
                True,
                f"Ambiguous shorthand/alias query {requested_query!r}: multiple viable destinations in current "
                f"evidence {sorted(viable)}",
            )
        if req_id in raw_by_alias and len(rq_terms) != 1:
            return (
                req_id,
                set(),
                False,
                True,
                f"Ambiguous explicit alias query {requested_query!r} maps to multiple destinations {sorted(rq_terms)}",
            )

    # Step 1b: Resolve `eff_target` combining BOTH direct head overloads AND alias graph!
    q_terms, q_cyc = resolve_node(eff_target)
    if q_cyc:
        return (
            eff_target,
            set(),
            False,
            True,
            f"Cyclic or unresolved shorthand/alias chain for {target_id!r} (destinations={sorted(q_terms)})",
        )
    if len(q_terms) != 1:
        return (
            eff_target,
            set(),
            False,
            True,
            f"Ambiguous shorthand/alias {target_id!r} maps to multiple destinations {sorted(q_terms)}",
        )
    eff_target = next(iter(q_terms))

    # Step 2: Determine attributable head equivalence for `eff_target` using the SAME `resolve_node`!
    resolved_head = _strip_param_list(eff_target)
    include_head_match = False
    if resolved_head and eff_target != resolved_head:
        head_terms, head_cyc = resolve_node(resolved_head)
        if not head_cyc and head_terms == {eff_target}:
            include_head_match = True
        elif check_history_attribution:
            # Check if any historical attempt was recorded under `resolved_head` or any alias reaching it
            aliases_reaching_head: set[str] = set()
            frontier = {resolved_head}
            while frontier:
                cur = frontier.pop()
                for ak, raw_ts in raw_by_alias.items():
                    if cur in raw_ts and ak not in aliases_reaching_head:
                        aliases_reaching_head.add(ak)
                        frontier.add(ak)
            if resolved_head in attempt_targets or (aliases_reaching_head & attempt_targets):
                return (
                    eff_target,
                    set(),
                    False,
                    True,
                    f"Ambiguous or cyclic attempt history for {resolved_head!r} (or alias linked to it) "
                    f"cannot be attributed uniquely across {sorted(head_terms)}",
                )

    # Step 3: Collect uniquely attributable explicit aliases for `eff_target` (transitively);
    #         exclude ambiguous/cyclic aliases unless historical attempts were recorded under them.
    group_aliases: set[str] = set()
    for ak, res_ts in resolved_by_alias.items():
        if ak == eff_target or ak == resolved_head:
            continue
        if eff_target not in res_ts:
            continue
        if ak in cyclic_aliases or len(res_ts) != 1:
            if check_history_attribution and ak in attempt_targets:
                return (
                    eff_target,
                    set(),
                    False,
                    True,
                    f"Ambiguous or cyclic historical attempts under proven alias {ak!r} cannot be attributed uniquely across {sorted(res_ts)}",
                )
            continue
        group_aliases.add(ak)

    # Step 4: Reconcile ALL rows in EVERY current source through the EXACT SAME `resolve_node` BEFORE metrics or writes!
    for src_lbl, rows in source_groups:
        equiv_rows: list[dict[str, Any]] = []
        for row in rows:
            rcid = _entry_canonical_id(row)
            r_terms, r_cyc = resolve_node(rcid)
            if not r_cyc and r_terms == {eff_target}:
                equiv_rows.append(row)
        if len(equiv_rows) > 1:
            row_names = [str(r.get("kernel") or r.get("short_name") or "") for r in equiv_rows]
            return (
                eff_target,
                group_aliases,
                include_head_match,
                True,
                f"Conflicting/duplicate equivalent rows in {src_lbl} for resolved kernel {eff_target!r}: {row_names}",
            )

    return eff_target, group_aliases, include_head_match, False, ""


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


def _resolve_target_from_sources(
    target: str,
    *,
    analysis: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    dossier: dict[str, Any] | None = None,
) -> tuple[str, set[str], list[dict[str, Any]], list[tuple[str, Sequence[dict[str, Any]]]]]:
    """Resolve `target` to one lossless full canonical identity using optional dossier/profile/analysis sources.

    Returns `(resolved_id, explicit_aliases, all_source_entries, source_groups)`.
    Raises `ValueError` on ambiguous/invalid dossiers, intra-source ambiguity, or cross-source identity conflicts.
    """
    raw_t = str(target or "").strip()
    if not raw_t:
        raise ValueError("target kernel name must be non-empty")
    found_ids: dict[str, str] = {}
    aliases: set[str] = set()
    all_source_entries: list[dict[str, Any]] = []
    source_groups: list[tuple[str, Sequence[dict[str, Any]]]] = []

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
            rcid = canonical_kernel_id(raw_t)
            d_head = _strip_param_list(dcid)
            d_req_k = str(dossier.get("kernel") or "").strip()
            # Persist ONLY explicitly proven aliases from the dossier; NEVER promote local requested shorthand `d_req_k`!
            d_aliases = {
                canonical_kernel_id(str(al))
                for al in (dossier.get("proven_aliases") or [])
                if _is_valid_proven_alias(dcid, str(al))
                and canonical_kernel_id(str(al)) not in ("", dcid, d_head)
            }
            if (
                rcid == dcid
                or rcid in d_aliases
                or (d_req_k and raw_t == d_req_k)
                or (_split_trailing_param_list(rcid)[1] is None and d_head == rcid)
            ):
                found_ids["dossier"] = dcid
                aliases.update(d_aliases)
                dos_entry: dict[str, Any] = {"kernel": dcid}
                if d_aliases:
                    dos_entry["proven_aliases"] = sorted(d_aliases)
                all_source_entries.append(dos_entry)
            else:
                raise ValueError(f"Requested target {raw_t!r} does not match dossier canonical_kernel {dcid!r}")

    if isinstance(analysis, dict) and analysis.get("ok") is not False and isinstance(analysis.get("kernels"), list):
        all_source_entries.extend(analysis["kernels"])
        source_groups.append(("analysis", analysis["kernels"]))
        ka, st = _match_kernel_entry(analysis["kernels"], raw_t)
        if st == "ambiguous":
            raise ValueError(f"Ambiguous kernel target {raw_t!r} in analysis")
        if ka is not None:
            cid = _entry_canonical_id(ka)
            found_ids["analysis"] = cid
            for al in ka.get("proven_aliases") or []:
                if _is_valid_proven_alias(cid, str(al)):
                    aliases.add(canonical_kernel_id(str(al)))

    if isinstance(profile, dict) and profile.get("ok") is not False:
        km = profile.get("kernel_metrics")
        if isinstance(km, dict) and km.get("ok") is not False:
            klist = km.get("kernels") if isinstance(km.get("kernels"), list) else ([km] if km.get("kernel") else [])
            if klist:
                all_source_entries.extend(klist)
                source_groups.append(("ncu", klist))
                mk, st = _match_kernel_entry(klist, raw_t)
                if st == "ambiguous":
                    raise ValueError(f"Ambiguous kernel target {raw_t!r} in Nsight Compute profile")
                if mk is not None:
                    cid = _entry_canonical_id(mk)
                    found_ids["ncu"] = cid
                    for al in mk.get("proven_aliases") or []:
                        if _is_valid_proven_alias(cid, str(al)):
                            aliases.add(canonical_kernel_id(str(al)))
        tl = profile.get("timeline")
        if isinstance(tl, dict) and tl.get("ok") is not False and isinstance(tl.get("top_kernels"), list):
            all_source_entries.extend(tl["top_kernels"])
            source_groups.append(("timeline", tl["top_kernels"]))
            mt, st = _match_kernel_entry(tl["top_kernels"], raw_t)
            if st == "ambiguous":
                raise ValueError(f"Ambiguous kernel target {raw_t!r} in Nsight Systems timeline")
            if mt is not None:
                cid = _entry_canonical_id(mt)
                found_ids["timeline"] = cid
                for al in mt.get("proven_aliases") or []:
                    if _is_valid_proven_alias(cid, str(al)):
                        aliases.add(canonical_kernel_id(str(al)))

    distinct = sorted(set(v for v in found_ids.values() if v))
    if len(distinct) > 1:
        raise ValueError(f"Cross-source kernel identity conflict for {raw_t!r}: {found_ids}")
    if any(x is not None for x in (analysis, profile, dossier)) and not distinct:
        raise ValueError(
            f"Requested target {raw_t!r} did not match any kernel in the supplied analysis/profile/dossier source(s)."
        )
    resolved = distinct[0] if len(distinct) == 1 else canonical_kernel_id(raw_t)
    return resolved, aliases, all_source_entries, source_groups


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

    Validates target resolution against locked history AND all current source rows BEFORE any state mutation
    (including `proven_alias_map`, file contents, and mtime) for both plain and explicit-source adds.
    """
    if kind not in ("structural", "param"):
        raise ValueError(f"Invalid attempt kind {kind!r}; expected 'structural' or 'param'")
    norm_status = status.strip().upper()
    if norm_status not in ("KEEP", "REJECT", "FAIL", "FAILED", "REVERT", "CONDITIONAL", "PENDING"):
        raise ValueError(f"Invalid attempt status {status!r}")
    aid = str(attempt_id or "").strip()
    if not aid:
        raise ValueError("attempt_id must be a non-empty string")
    resolved_id, src_aliases, all_src_entries, src_groups = _resolve_target_from_sources(
        target, analysis=analysis, profile=profile, dossier=dossier
    )
    if not resolved_id:
        raise ValueError("target kernel name must be non-empty")

    has_explicit_source = any(x is not None for x in (analysis, profile, dossier))
    req_canon = canonical_kernel_id(target)
    combined_input_aliases = list(src_aliases) + list(proven_aliases or [])
    p = Path(path)
    with _locked_world_model(p):
        existed = p.exists()
        wm = load_world_model(p, target=resolved_id, arch=arch, allow_create=True)

        # 1. Plain parameterless target uncertainty guard (before any alias resolution or mutation)
        if not has_explicit_source and existed and _split_trailing_param_list(resolved_id)[1] is None:
            _, all_targets = _world_model_known_targets(wm)
            overloads = sorted({
                wt for wt in all_targets
                if wt != resolved_id and _strip_param_list(wt) == resolved_id
            })
            if overloads:
                raise ValueError(
                    f"Uncertain parameterless target {target!r}: world-model already tracks overload-qualified kernel(s) {overloads}. "
                    "Pass the exact full overload signature (e.g. --target 'foo(float*)') or supply "
                    "--profile-json / --dossier-json / --analysis-json to bind this attempt to the current resolved kernel."
                )

        # 2. Run the EXACT SAME unified resolution & source-row conflict validation against locked history
        #    for EVERY source (plain, profile, analysis, and dossier) BEFORE mutating wm or disk!
        eff_id, rec_al, _, rec_amb, rec_note = reconcile_world_model_target(
            wm,
            resolved_id,
            requested_query=req_canon,
            source_aliases=combined_input_aliases,
            source_entries=all_src_entries,
            source_groups=src_groups,
            check_history_attribution=False,
        )
        if rec_amb:
            raise ValueError(
                f"Refusing to record unresolved/ambiguous attempt for {target!r}: {rec_note}. "
                "Pass the exact full overload signature or an unambiguous profile/dossier."
            )

        # 3. Validate duplicate attempt ID BEFORE mutating alias map or disk!
        for existing in wm["attempts"]:
            ex_t = canonical_kernel_id(str(existing.get("canonical_target") or existing.get("target") or wm.get("target") or ""))
            if str(existing.get("id")) == aid and ex_t == eff_id:
                raise ValueError(f"Duplicate attempt_id {aid!r} for target {eff_id!r}")

        eff_head = _strip_param_list(eff_id)
        eff_aliases = sorted(
            {
                canonical_kernel_id(str(al))
                for al in (combined_input_aliases + list(rec_al))
                if _is_valid_proven_alias(eff_id, str(al))
                and canonical_kernel_id(str(al)) not in ("", eff_id, eff_head)
            }
        )
        _merge_proven_alias_map(wm, eff_id, eff_aliases)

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
        if str(target).strip() != eff_id:
            rec_entry["requested_target"] = str(target).strip()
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
    include_bare_head: bool = False,
) -> int:
    """Count unique failed structural attempts matching `target`, its validated `proven_aliases`,
    and (when unambiguous via `include_bare_head=True`) historical bare-head records.
    """
    failed_states = {"REJECT", "FAIL", "FAILED", "REVERT"}
    ctarget = canonical_kernel_id(target) if target else ""
    valid_aliases = {
        canonical_kernel_id(str(al))
        for al in (proven_aliases or [])
        if str(al).strip() and (not ctarget or _is_valid_proven_alias(ctarget, str(al)))
    }
    head = _strip_param_list(ctarget) if ctarget else ""
    target_has_params = bool(ctarget and _split_trailing_param_list(ctarget)[1] is not None)
    allow_head = bool(include_bare_head and ctarget and head and head != ctarget)

    cnt = 0
    for a in wm.get("attempts") or []:
        if str(a.get("kind") or "structural").lower() != "structural":
            continue
        if str(a.get("status") or "").upper() not in failed_states:
            continue
        rec_t = canonical_kernel_id(str(a.get("canonical_target") or a.get("target") or wm.get("target") or ""))
        if not ctarget:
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
    sol_compute_pct: float | None = None,
    e2e_share_pct: float | None = None,
    gpu_span_share_pct: float | None = None,
    overlap_ratio: float | None = None,
    failed_structural_attempts: int = 0,
    sol_headroom_min_pct: float = DEFAULT_SOL_HEADROOM_MIN_PCT,
    sol_saturated_pct: float = DEFAULT_SOL_SATURATED_PCT,
    e2e_share_min_pct: float = DEFAULT_E2E_SHARE_MIN_PCT,
    max_failed_attempts: int = HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS,
    hypothesis_class: str = "structural",
) -> dict[str, Any]:
    """Enforce >=15% SOL headroom OR >=2% verified share, 88% structural saturation veto, and persistent hard 2-attempt cap.

    Blocks whenever BOTH SOL% and share% are missing (`BLOCK_MISSING_EVIDENCE`).
    Explicitly separates verified whole-application E2E share (`e2e_share_pct`) from
    GPU-only trace span share (`gpu_span_share_pct`).
    Uses exact unrounded floating-point comparisons at threshold boundaries.
    """
    eff_max_attempts = min(max(1, int(max_failed_attempts)), HARD_MAX_FAILED_STRUCTURAL_ATTEMPTS)

    bw = _check_pct(sol_bw_pct, "sol_bw_pct")
    sm = _check_pct(sol_compute_pct, "sol_compute_pct")
    raw_app_e2e = _check_pct(e2e_share_pct, "e2e_share_pct")
    raw_gpu_span = _check_pct(gpu_span_share_pct, "gpu_span_share_pct")

    if raw_app_e2e is not None:
        share_scope = "application_e2e"
        raw_share = raw_app_e2e
    elif raw_gpu_span is not None:
        share_scope = "gpu_trace_span"
        raw_share = raw_gpu_span
    else:
        share_scope = "unmeasured"
        raw_share = None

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

    share_label = (
        "application E2E share"
        if share_scope == "application_e2e"
        else (
            "GPU trace span share (GPU-only; whole-application E2E unverified)"
            if share_scope == "gpu_trace_span"
            else "GPU trace span / application E2E share"
        )
    )

    base_out = {
        "max_sol_pct": round(max_sol, 4) if max_sol is not None else None,
        "sol_headroom_pct": round(sol_headroom, 4) if sol_headroom is not None else None,
        "share_scope": share_scope,
        "gpu_trace_span_established": share_scope == "gpu_trace_span",
        "whole_application_e2e_established": share_scope == "application_e2e",
        "gpu_span_share_pct": round(eff_share, 4) if (eff_share is not None and share_scope == "gpu_trace_span") else None,
        "e2e_share_pct": round(eff_share, 4) if (eff_share is not None and share_scope == "application_e2e") else None,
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

    # 2. Block missing evidence (never PASS_UNMEASURED!)
    if sol_headroom is None and eff_share is None:
        return {
            **base_out,
            "passed": False,
            "status": "BLOCK_MISSING_EVIDENCE",
            "reason": (
                "Pre-gate blocked: neither SOL% nor GPU trace span / application E2E share% evidence was supplied for this kernel. "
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

    # 4. Core headroom OR verified share gate (exact unrounded comparison)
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
                f"Pre-gate blocked: neither SOL headroom ({h_txt}) nor {share_label} ({s_txt}) meets threshold "
                f"(>= {sol_headroom_min_pct:.0f}% SOL headroom OR >= {e2e_share_min_pct:.0f}% share)."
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
            + (f"{share_label} >= 2%" if share_ok else "")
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

    # 2. Match target kernel across static analysis, Nsight Compute, and Nsight Systems FIRST (pure read-only),
    #    BEFORE acquiring the single world-model lock so concurrent appends can NEVER be lost!
    k_analysis: dict[str, Any] | None = None
    analysis_match_status = "none"
    if analysis and analysis.get("ok") is not False and isinstance(analysis.get("kernels"), list):
        k_analysis, analysis_match_status = _match_kernel_entry(analysis["kernels"], kernel_name)

    profile_failed = isinstance(profile, dict) and profile.get("ok") is False
    km_root = (profile or {}).get("kernel_metrics") if (isinstance(profile, dict) and not profile_failed) else None
    tl = (profile or {}).get("timeline") if (isinstance(profile, dict) and not profile_failed) else None
    missing_metrics = list((profile or {}).get("missing_metrics") or [])

    matched_km: dict[str, Any] | None = None
    ncu_match_status = "failed_profile" if profile_failed else "none"
    if isinstance(km_root, dict):
        if km_root.get("ok") is False:
            ncu_match_status = "failed_profile"
        elif isinstance(km_root.get("kernels"), list) and km_root["kernels"]:
            matched_km, ncu_match_status = _match_kernel_entry(km_root["kernels"], kernel_name)
            if matched_km is not None and isinstance(matched_km.get("missing_metrics"), list):
                missing_metrics = sorted(set(missing_metrics) | set(matched_km["missing_metrics"]))
        elif any(km_root.get(k) is not None for k in ("sol_bw_pct", "sol_compute_pct")):
            # Single summary dict without kernels list: REQUIRE explicit matching kernel identity (same strict rules!)
            km_k = km_root.get("kernel")
            if isinstance(km_k, str) and km_k.strip():
                matched_km, ncu_match_status = _match_kernel_entry([km_root], kernel_name)
                if matched_km is None and ncu_match_status == "missing":
                    ncu_match_status = "unnamed_or_missing"
            else:
                ncu_match_status = "unnamed_or_missing"

    matched_tl: dict[str, Any] | None = None
    tl_match_status = "failed_profile" if profile_failed else "none"
    tl_gpu_span_established = False
    tl_whole_app_e2e_established = False
    tl_scope_note: str | None = None
    if isinstance(tl, dict):
        if tl.get("ok") is False:
            tl_match_status = "failed_profile"
        else:
            if tl.get("e2e_scope_note"):
                tl_scope_note = str(tl["e2e_scope_note"])
            if isinstance(tl.get("top_kernels"), list) and tl["top_kernels"]:
                matched_tl, tl_match_status = _match_kernel_entry(tl["top_kernels"], kernel_name)
                # Distinguish single-device GPU trace span from whole-application E2E latency!
                tl_whole_app_e2e_established = bool(
                    tl.get("whole_application_e2e_established", False) and not tl.get("multi_device", False)
                )
                tl_gpu_span_established = bool(
                    tl.get("gpu_trace_span_established", False) and not tl.get("multi_device", False)
                )

    # Resolve ONE unified full canonical kernel identity + validated proven aliases across ALL matched sources!
    source_identities: dict[str, str] = {}
    matched_entries: list[dict[str, Any]] = []
    if k_analysis is not None:
        source_identities["analysis"] = _entry_canonical_id(k_analysis)
        matched_entries.append(k_analysis)
    if matched_km is not None:
        source_identities["ncu"] = _entry_canonical_id(matched_km)
        matched_entries.append(matched_km)
    if matched_tl is not None:
        source_identities["timeline"] = _entry_canonical_id(matched_tl)
        matched_entries.append(matched_tl)

    distinct_source_ids = sorted(set(v for v in source_identities.values() if v))
    cross_source_conflict = len(distinct_source_ids) > 1
    resolved_canonical_kernel = distinct_source_ids[0] if len(distinct_source_ids) == 1 else canonical_kernel_id(kernel_name)

    # Collect validated proven aliases from all matched source entries
    valid_source_aliases: set[str] = set()
    for ent in matched_entries:
        for al in ent.get("proven_aliases") or []:
            if _is_valid_proven_alias(resolved_canonical_kernel, str(al)):
                valid_source_aliases.add(canonical_kernel_id(str(al)))

    # 3. Single transactional world-model lock: load latest state, persist initial file / new proven aliases,
    #    reconcile history symmetrically, and count attempts from the EXACT same locked snapshot!
    wm_path = Path(world_model_path)
    wm_ambiguous = False
    wm_conflict_note = ""
    include_bare_head = False
    all_valid_aliases: set[str] = set()
    any_source_ambiguous = (
        ncu_match_status == "ambiguous"
        or tl_match_status == "ambiguous"
        or analysis_match_status == "ambiguous"
    )
    try:
        with _locked_world_model(wm_path):
            existed = wm_path.exists()
            wm = load_world_model(wm_path, target=resolved_canonical_kernel, arch=norm_arch, allow_create=True)
            dirty = not existed

            if not cross_source_conflict and not any_source_ambiguous:
                all_source_entries: list[dict[str, Any]] = []
                source_groups: list[tuple[str, Sequence[dict[str, Any]]]] = []
                if analysis and analysis.get("ok") is not False and isinstance(analysis.get("kernels"), list):
                    all_source_entries.extend(analysis["kernels"])
                    source_groups.append(("analysis", analysis["kernels"]))
                if isinstance(km_root, dict) and km_root.get("ok") is not False:
                    if isinstance(km_root.get("kernels"), list):
                        all_source_entries.extend(km_root["kernels"])
                        source_groups.append(("ncu", km_root["kernels"]))
                    elif km_root.get("kernel"):
                        all_source_entries.append(km_root)
                        source_groups.append(("ncu", [km_root]))
                if isinstance(tl, dict) and tl.get("ok") is not False and isinstance(tl.get("top_kernels"), list):
                    all_source_entries.extend(tl["top_kernels"])
                    source_groups.append(("timeline", tl["top_kernels"]))

                matched_id_before = resolved_canonical_kernel
                (
                    resolved_canonical_kernel,
                    reconciled_aliases,
                    include_bare_head,
                    wm_ambiguous,
                    wm_conflict_note,
                ) = reconcile_world_model_target(
                    wm,
                    matched_id_before,
                    requested_query=canonical_kernel_id(kernel_name),
                    source_aliases=valid_source_aliases,
                    source_entries=all_source_entries,
                    source_groups=source_groups,
                )
                all_valid_aliases = set(reconciled_aliases)

                # Persist newly proven explicit aliases ONLY when resolution succeeded cleanly (never mutate on ambiguity!)
                if not wm_ambiguous and valid_source_aliases:
                    if _merge_proven_alias_map(wm, matched_id_before, valid_source_aliases):
                        dirty = True

            if dirty:
                _atomic_write_world_model(wm_path, wm)

            failed_attempts = count_failed_structural_attempts(
                wm,
                target=resolved_canonical_kernel,
                proven_aliases=sorted(all_valid_aliases),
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

    eff_sol_bw = sol_bw_pct if sol_bw_pct is not None else (matched_km.get("sol_bw_pct") if matched_km else None)
    eff_sol_sm = sol_compute_pct if sol_compute_pct is not None else (matched_km.get("sol_compute_pct") if matched_km else None)
    eff_overlap = overlap_ratio
    eff_app_e2e_share = e2e_share_pct
    eff_gpu_span_share: float | None = None
    if eff_app_e2e_share is None and matched_tl is not None:
        if tl_whole_app_e2e_established and matched_tl.get("exclusive_share_pct") is not None:
            eff_app_e2e_share = matched_tl["exclusive_share_pct"]
            eff_overlap = None
        elif tl_gpu_span_established and matched_tl.get("exclusive_share_pct") is not None:
            eff_gpu_span_share = matched_tl["exclusive_share_pct"]
            eff_overlap = None
    eff_host_gap = host_gap_pct if host_gap_pct is not None else (tl.get("host_gap_pct") if (isinstance(tl, dict) and tl.get("ok") is not False) else None)

    if (
        ncu_match_status == "ambiguous"
        or tl_match_status == "ambiguous"
        or analysis_match_status == "ambiguous"
        or cross_source_conflict
        or wm_ambiguous
    ):
        reason_detail = (
            f"Cross-source kernel identity conflict for {kernel_name!r}: {source_identities}"
            if cross_source_conflict
            else (
                wm_conflict_note
                if wm_ambiguous
                else (
                    f"Ambiguous kernel match for {kernel_name!r} "
                    f"(analysis={analysis_match_status}, ncu={ncu_match_status}, timeline={tl_match_status})."
                )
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
            "warnings": [],
        }
    else:
        gate = evaluate_pre_gate(
            sol_bw_pct=eff_sol_bw,
            sol_compute_pct=eff_sol_sm,
            e2e_share_pct=eff_app_e2e_share,
            gpu_span_share_pct=eff_gpu_span_share,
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
        if gate.get("share_scope") == "gpu_trace_span":
            share_str = f"gpu_span_share=`{gate.get('gpu_span_share_pct')}`% (GPU-only trace span; app E2E unverified)"
        elif gate.get("share_scope") == "application_e2e":
            share_str = f"app_e2e_share=`{gate.get('e2e_share_pct')}`%"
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
                f"- **SOL:** DRAM_BW=`{eff_sol_bw}`% | Mem=`{matched_km.get('sol_memory_pct')}`% | Compute=`{eff_sol_sm}`% | "
                f"Occ=`{matched_km.get('achieved_occupancy_pct')}`% | L1=`{matched_km.get('l1_hit_pct')}`% | "
                f"L2=`{matched_km.get('l2_hit_pct')}`% | Dur=`{matched_km.get('duration_us')}` us"
            )
            if not compact and roof.get("roofline_floor_us") is not None:
                md_lines.append(
                    f"- **DRAM Roofline:** measured=`{roof.get('dram_bytes_measured')}` B | floor=`{roof.get('roofline_floor_us')}` us | "
                    f"gap=`{roof.get('roofline_gap_ratio')}`x | amp=`{roof.get('dram_amplification_ratio')}`x"
                )
            if stalls:
                st_lim = 3 if compact else 5
                md_lines.append("- **Top-5 Stalls:** " + ", ".join(f"`{s['stall']}`={s['value']}{s.get('unit', '%')}" for s in stalls[:st_lim]))
        else:
            md_lines.append(f"- No matching Nsight Compute metrics (`{ncu_match_status}`).")
        if missing_metrics and not compact:
            md_lines.append(f"- **Missing Metrics:** `{_cap_field(', '.join(missing_metrics), 200)}`")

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

    return {
        "schema": SCHEMA,
        "ok": bool(gate["passed"]),
        "authorized": bool(gate["passed"]),
        "dossier_digest": dossier_digest,
        "kernel": kernel_name,
        "canonical_kernel": resolved_canonical_kernel,
        "proven_aliases": sorted(all_valid_aliases),
        "arch": norm_arch,
        "chip": chip_prof.chip_id if chip_prof else None,
        "gate": gate,
        "share_scope": gate.get("share_scope"),
        "gpu_trace_span_established": bool(gate.get("gpu_trace_span_established", False)),
        "whole_application_e2e_established": bool(gate.get("whole_application_e2e_established", False)),
        "e2e_scope_note": tl_scope_note,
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
