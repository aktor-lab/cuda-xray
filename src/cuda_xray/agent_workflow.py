"""Flagship Native Agent Optimization Workflow: `next`, `dev-check`, and `graduate`.

Designed so both frontier reasoning models and smaller local models can execute
an expert-level GPU kernel optimization loop with zero wasted flag-sweeps and
zero inner-loop paperwork:

  1. `cuda-xray next <trace>`        -> Hierarchical Amdahl priority engine + 4-tier ladder
  2. `cuda-xray dev-check <cu|ptx>`  -> <5s CPU-only inner-loop check (`GO_TO_GPU` / `FIX_BEFORE_GPU`)
  3. `cuda-xray graduate ...`        -> Strict ship gate ONLY for winning candidates (>= +3% gain)

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Pure Python stdlib.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from . import ptx_lex
from .analyzer import analyze_file, demangle_short_name
from .chip_profiles import (
    ChipProfile,
    SM_UNDERFILL_RATIO,
    estimate_peak_tc_bf16_tflops,
    normalize_arch,
    resolve_chip_from_sqlite_gpu,
    resolve_chip_profile,
    sm_underfill_threshold,
)
from .dossier import extract_unqualified_kernel_base
from .lachesis import (
    DEFAULT_CHECK_S,
    DEFAULT_TIMEOUT_S,
    discover_evtchk,
    extract_litmus_params_from_ptx,
    verify_sync_from_ptx,
)
from .lean_proof import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_WALL_SECONDS,
    assess_lean_proof_pre_gpu_gate,
    check_lean_proof,
    discover_lachesis_toolchain,
    evaluate_lean_proof_gate,
)
from .methodology import (
    DEFAULT_MAX_KL,
    DEFAULT_PARITY_MODE,
    DEFAULT_SALVAGE_E2E_PCT,
    DEFAULT_SALVAGE_STANDALONE_PCT,
    evaluate_control_variance,
    evaluate_salvage_candidate,
    normalize_parity_mode,
)
from .profiler import (
    parse_ncu_csv,
    parse_nsys_sqlite,
    parse_nsys_timeline,
    read_text_maybe_gz,
)
from .klib_hook import (
    format_external_library_hits_line,
    format_promote_winner_tip,
    format_record_trap_tip,
    query_external_library,
)
from .trace_analyzer import _find_source_matches, _index_source_root

NEXT_SCHEMA = "cuda-xray-next/1"
DEV_CHECK_SCHEMA = "cuda-xray-dev-check/1"
GRADUATE_SCHEMA = "cuda-xray-graduate/1"

AMDAHL_SKIP_MICRO_THRESHOLD_PCT = 3.0
AMDAHL_SKIP_MICRO_TAG = "PRIORITY: AMDAHL_SKIP_MICRO"
MEGA_FUSION_CODE = "MEGA_FUSION_CANDIDATE"
PREFILL_DEQUANT_ONCE_CODE = "PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE"
SM_UNDERFILL_CODE = "SM_UNDERFILL"
DRAFTER_AUDIT_CODE = "DRAFTER_AUDIT"
HIGH_LAUNCH_DENSITY_THRESHOLD_PER_MS = 50.0
FRAGMENTED_DECODE_MIN_LAUNCHES = 500
FRAGMENTED_OTHER_GLUE_MIN_SHARE_PCT = 10.0
REPEATED_LAYER_MIN_CALLS = 8
REPEATED_LAYER_MIN_KERNELS = 2
PREFILL_LOW_TC_SOL_THRESHOLD_PCT = 30.0
SM_UNDERFILL_MIN_SHARE_PCT = 5.0
SM_UNDERFILL_MIN_TOTAL_MS = 10.0
DRAFTER_UNFUSED_LAUNCH_THRESHOLD = 50
DRAFTER_OVERSIZED_BPW_THRESHOLD = 4.0
DRAFTER_OVERSIZED_SHARE_PCT = 8.0

ELEVATED_STRUCTURAL_LEVERS: tuple[dict[str, Any], ...] = (
    {
        "id": "megakernel_fusion",
        "name": "Megakernel fusion",
        "recommendation": (
            "Fuse consecutive short memory-bound kernels (sandwich / iHC / RMSNorm+RoPE+epilogue) "
            "into register-resident or single-CTA megakernels to cut launch overhead and DRAM traffic."
        ),
        "ops": ["megakernel", "fusion", "sandwich", "ihc", "rmsnorm"],
    },
    {
        "id": "pdl_overlap",
        "name": "PDL overlap",
        "recommendation": (
            "Use Blackwell Programmatic Dependent Launch (deferred final-tile griddepcontrol.launch_dependents "
            "+ prologue-hiding griddepcontrol.wait) across repeated layer chains."
        ),
        "ops": ["pdl", "moe", "gemv"],
    },
    {
        "id": "speculative_tau_hybrid_suffix_drafter",
        "name": "Speculative tau / hybrid suffix drafter",
        "recommendation": (
            "Raise accepted tokens per round (tau) via hybrid suffix drafter with online E(t)/cost_ms(t) "
            "DraftPolicy, DFlash-2 grouped projections, or two-stage LM shortlist."
        ),
        "ops": ["speculative", "suffix_drafter", "dflash", "shortlist"],
    },
    {
        "id": "pcie_offload_staging",
        "name": "PCIe offload staging / consumer-VRAM MoE offload",
        "recommendation": (
            "Optimize PCIe/UMA expert offload staging (coalesced vec4 UVA, prefault DMA pack, "
            "double-buffered cp.async, FP8 Engram tables, and NVMe APST / VmSwap hygiene)."
        ),
        "ops": ["pcie_offload", "uva", "uma", "engram", "storage_hygiene"],
    },
)

TIER_0 = "TIER 0 (LAUNCH / FUSION / PDL)"
TIER_1 = "TIER 1 (MEMORY / L2 ROOFLINE)"
TIER_2 = "TIER 2 (COMPUTE / SPILLS / OCCUPANCY)"
TIER_3 = "TIER 3 (KNOBS / FLAGS)"

_RE_SYNC_API = re.compile(
    r"(?:cudaStreamSynchronize|cudaDeviceSynchronize|cudaEventSynchronize|cuCtxSynchronize|cuStreamSynchronize)",
    re.IGNORECASE,
)
_RE_LAUNCH_API = re.compile(
    r"(?:cudaLaunchKernel|cuLaunchKernel|cudaGraphLaunch|cuGraphLaunch)",
    re.IGNORECASE,
)
_RE_MEM_KERNEL_NAME = re.compile(
    r"(?:gemv|gemm|wgemm|screen|lm_head|vocab|embed|q4|q8|q80|fp4|nvfp4|fitq|dequant|quant|"
    r"attn|gqa|mla|flash|splitk|norm|rmsnorm|layernorm|softmax|rope|kv|cache|copy|gather|scatter)",
    re.IGNORECASE,
)
_RE_FULL_VOCAB_NAME = re.compile(r"(?:lm_head|vocab|logits|screen)", re.IGNORECASE)
_RE_SW_F16_SOURCE = re.compile(
    r"(?:0x7fff|0x7c00|0x03ff|0x3c00).*(?:>>|<<)|(?:>>\s*10\s*&\s*0x1f)|(?:f16_to_f32_sw|bf16_to_f32_sw)",
    re.IGNORECASE,
)
_RE_PTX_FP16_BITLOOP = re.compile(r"\band\.b32\s+%r\d+\s*,\s*%r\d+\s*,\s*(?:31744|1023|32767|0x7c00|0x3ff|0x7fff)\b")
_RE_PTX_CVT_F16 = re.compile(r"\bcvt(?:\.[a-z0-9_]+)*\.(?:f16|bf16|f16x2|bf16x2)\b")
_RE_PTX_LD_GLOBAL = re.compile(r"\bld(?:\.[a-z0-9_:]+)*\.global\b")
_RE_PTX_LD_GLOBAL_LINE = re.compile(r"^\s*(?:@!?%p\d+\s+)?(ld(?:\.[a-z0-9_:]+)*\.global(?:\.[a-z0-9_:]+)*)\b")
_RE_PTX_LD_V4_32 = re.compile(r"\.v4\.(?:u32|s32|b32|f32)\b")
_RE_PTX_EVICT_FIRST = re.compile(r"\b(?:L2::evict_first|evict_first)\b")
_RE_PTX_EVICT_LAST = re.compile(r"\b(?:L2::evict_last|evict_last)\b")
_RE_PTX_COMPUTE_HEAVY = re.compile(r"\b(?:mma\.sync|wgmma|tcgen05\.mma|dp4a\.|fma\.rn\.)\b")
_RE_KV_CACHE_KERNEL = re.compile(
    r"(?:gqa|attn|attention|kv_?cache|kv8|kv4|flash_?attn|mla|paged_?attn|splitk|dfly2_qsa|df2q_gqa)",
    re.IGNORECASE,
)
_RE_L2_RESIDENT_KERNEL = re.compile(
    r"(?:_l2(?:$|[^a-z0-9]|_(?:pin|cached|resident|persist|keep))|l2_resident|l2_persist|l2_cached|pin_l2)",
    re.IGNORECASE,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_provenance(start_dir: Path) -> dict[str, Any]:
    """Capture git commit SHA and working-tree cleanliness best-effort (CPU-only)."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cwd = str(start_dir if start_dir.is_dir() else start_dir.parent)
    try:
        sha_p = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env=env,
        )
        if sha_p.returncode != 0:
            return {"in_git_repo": False, "commit_sha": None, "dirty": None}
        commit_sha = sha_p.stdout.strip()
        st_p = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env=env,
        )
        dirty = bool(st_p.stdout.strip()) if st_p.returncode == 0 else None
        return {"in_git_repo": True, "commit_sha": commit_sha, "dirty": dirty}
    except (OSError, subprocess.TimeoutExpired):
        return {"in_git_repo": False, "commit_sha": None, "dirty": None}


# ---------------------------------------------------------------------------
# 1. `cuda-xray next`: Hierarchical Amdahl Priority Engine
# ---------------------------------------------------------------------------

_RE_CUTLASS_B12X_OP = re.compile(
    r"(?:kernel_cutlass_(?:kernel_)?(?:nwarp_)?(?:b12x[a-z0-9_]*?)?)"
    r"([A-Z][A-Za-z0-9]*(?:Gemm|Gemv|Attention|Merge|Norm|Reduce|Softmax|Rope|Kernel)[A-Za-z0-9]*)"
    r"(?:_object_at_|$)"
)
_RE_CUTLASS_CPP_OP = re.compile(
    r"cutlass::[^<\s]*?([A-Za-z_][A-Za-z0-9_]*(?:Gemm|Gemv|Kernel)[A-Za-z0-9_]*)\b"
)


def _extract_cutlass_b12x_short_op(name: str) -> str | None:
    """Extract a readable kernel op name from mangled CUTLASS/b12x symbols."""
    if not name:
        return None
    s = str(name)
    m = _RE_CUTLASS_B12X_OP.search(s)
    if m:
        return m.group(1)
    if "b12x" in s.lower() or "kernel_cutlass_" in s.lower():
        m2 = re.search(r"([A-Z][A-Za-z0-9]+Kernel)(?:_object_at_|\b)", s)
        if m2:
            return m2.group(1)
    m3 = _RE_CUTLASS_CPP_OP.search(s)
    if m3 and ("_object_at_" in s or len(s) > 120):
        return m3.group(1)
    return None


def _is_mangled_cutlass_b12x(k: Mapping[str, Any]) -> bool:
    for field in ("kernel", "mangled_name", "demangled_name", "short_name", "base_name"):
        val = str(k.get(field) or "")
        if "kernel_cutlass_" in val.lower() or ("b12x" in val.lower() and "_object_at_" in val.lower()):
            return True
    return False


def _format_smem_short(smem_bytes: int | None) -> str:
    if smem_bytes is None or int(smem_bytes) <= 0:
        return "sm0"
    sb = int(smem_bytes)
    if sb >= 1024:
        return f"sm{sb // 1024}K"
    return f"sm{sb}B"


def _format_cutlass_distinct_label(
    op_name: str,
    *,
    grid_ctas: int | None,
    shared_mem_bytes: int | None,
    avg_us: float | None,
    nvtx_op: str | None = None,
) -> str:
    parts: list[str] = []
    if nvtx_op:
        parts.append(str(nvtx_op).strip())
    if grid_ctas is not None and int(grid_ctas) > 0:
        parts.append(f"g{int(grid_ctas)}")
    if shared_mem_bytes is not None and int(shared_mem_bytes) > 0:
        parts.append(_format_smem_short(int(shared_mem_bytes)))
    if avg_us is not None and float(avg_us) > 0.0:
        parts.append(f"{float(avg_us):.1f}us")
    if parts:
        return f"{op_name}[{','.join(parts)}]"
    return op_name


def _clean_kernel_display_name(
    *,
    mangled: str | None,
    demangled: str | None,
    short_name: str | None,
    kernel: str,
) -> tuple[str, str]:
    """Return clean `(short_name, base_name)` without mangled template/arg suffix leaks."""
    for candidate in (demangled, mangled, kernel, short_name):
        if candidate:
            op = _extract_cutlass_b12x_short_op(str(candidate))
            if op:
                return op, op
    base = ""
    for candidate in (demangled, mangled, kernel, short_name):
        if not candidate:
            continue
        b = extract_unqualified_kernel_base(str(candidate))
        if b and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", b) and b not in ("E", "v", "void"):
            base = b
            break
    if not base:
        base = demangle_short_name(str(demangled or mangled or kernel or short_name or ""))

    clean_short = ""
    if short_name:
        s_raw = str(short_name).strip()
        # Reject mangled suffix/arg leaks from old parsers or truncated nsys shortName (e.g. 'E', 'ELi8', arg structs)
        if (
            re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s_raw)
            and s_raw not in ("E", "v")
            and not re.match(r"^E(?:L[a-z]\d+)+E?$", s_raw)
            and (not base or s_raw == base or s_raw.startswith(base))
        ):
            clean_short = s_raw
    if not clean_short:
        for candidate in (demangled, mangled, kernel):
            if not candidate:
                continue
            ds = demangle_short_name(str(candidate))
            if ds and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ds) and ds not in ("E", "v"):
                clean_short = ds
                break
    if not clean_short or (base and clean_short != base and not clean_short.startswith(base)):
        clean_short = base
    return clean_short or str(kernel), base or clean_short or str(kernel)


def _compute_sqlite_pdl_and_critical_path(
    con: sqlite3.Connection,
    cols: set[str],
    tables: set[str],
    *,
    window_start_ns: int | None = None,
    window_end_ns: int | None = None,
    kept_intervals: Sequence[Sequence[int]] | None = None,
    str_map: Mapping[int, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-kernel Blackwell PDL same-stream overlap and non-overlapping critical-path time.

    On Blackwell (sm_120/sm_121), Programmatic Dependent Launch (PDL / `pdl_wait()`) launches a
    dependent kernel on the SAME stream before its predecessor finishes. Nsight Systems records
    the entire `pdl_wait()` stall inside the successor's `(end - start)` duration, inflating raw
    duration and misranking the successor. Stripping same-stream predecessor overlap before
    running a per-device critical-path sweep recovers true non-overlapping critical-path time.
    """
    if not {"start", "end"}.issubset(cols):
        return {}
    has_m = "mangledName" in cols and "StringIds" in tables
    has_d = "demangledName" in cols and "StringIds" in tables
    has_s = "shortName" in cols and "StringIds" in tables
    sel_m = "k.mangledName" if has_m else "NULL"
    sel_d = "k.demangledName" if has_d else "NULL"
    sel_s = "k.shortName" if has_s else "NULL"
    sel_dev = "k.deviceId" if "deviceId" in cols else "0"
    sel_str = "k.streamId" if "streamId" in cols else "0"

    local_str_map: Mapping[int, str] = str_map if str_map is not None else (
        {
            int(sid): str(val or "").strip()
            for sid, val in con.execute("SELECT id, value FROM StringIds").fetchall()
            if sid is not None
        }
        if "StringIds" in tables
        else {}
    )
    str_get = local_str_map.get

    iv_list = [(int(iv[0]), int(iv[1])) for iv in (kept_intervals or []) if len(iv) >= 2]
    where_clauses: list[str] = []
    params: list[int] = []
    if iv_list and len(iv_list) <= 32:
        or_parts: list[str] = []
        for iv0, iv1 in iv_list:
            or_parts.append('(k.start >= ? AND k."end" <= ?)')
            params.extend([iv0, iv1])
        where_clauses.append("(" + " OR ".join(or_parts) + ")")
    else:
        if window_start_ns is not None:
            where_clauses.append("k.start >= ?")
            params.append(int(window_start_ns))
        if window_end_ns is not None:
            where_clauses.append('k."end" <= ?')
            params.append(int(window_end_ns))
    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    rows = con.execute(
        f"""
        SELECT k.start, k."end", {sel_dev}, {sel_str}, {sel_m}, {sel_d}, {sel_s}
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        {where_sql}
        ORDER BY k.start ASC, k."end" ASC
        """,
        params,
    ).fetchall()

    filter_iv_py = bool(iv_list and len(iv_list) > 32)

    # Pass 1: Track same-stream frontier per (deviceId, streamId) to isolate PDL predecessor wait
    stream_frontier: dict[tuple[str, str], int] = {}
    stats: dict[str, dict[str, Any]] = {}
    trimmed_by_dev: dict[str, list[tuple[int, int, str]]] = {}

    for st_ns, en_ns, dev_id, stream_id, m_id, d_id, s_id in rows:
        st = int(st_ns or 0)
        en = int(en_ns or 0)
        if en <= st:
            continue
        if filter_iv_py and not any(st >= iv0 and en <= iv1 for iv0, iv1 in iv_list):
            continue
        mangled = str_get(m_id, "") if m_id is not None else ""
        demangled = str_get(d_id, "") if d_id is not None else ""
        short_n = str_get(s_id, "") if s_id is not None else ""
        kkey = (mangled or demangled or short_n or "<unknown>")
        dev_s = str(dev_id if dev_id is not None else 0)
        str_s = str(stream_id if stream_id is not None else 0)
        rec = stats.setdefault(
            kkey,
            {
                "raw_us": 0.0,
                "pdl_wait_us": 0.0,
                "pdl_overlap_calls": 0,
                "calls": 0,
                "critical_path_us": 0.0,
            },
        )
        dur_ns = en - st
        rec["raw_us"] += dur_ns / 1000.0
        rec["calls"] += 1

        sf_key = (dev_s, str_s)
        prev_end = stream_frontier.get(sf_key)
        if prev_end is not None and st < prev_end:
            wait_ns = min(en, prev_end) - st
            rec["pdl_wait_us"] += wait_ns / 1000.0
            rec["pdl_overlap_calls"] += 1
            eff_st = max(st, prev_end)
        else:
            eff_st = st
        if prev_end is None or en > prev_end:
            stream_frontier[sf_key] = en
        if en > eff_st:
            trimmed_by_dev.setdefault(dev_s, []).append((eff_st, en, kkey))

    # Pass 2: Per-device interval sweep over PDL-trimmed intervals -> exact critical_path_us
    for dev_intervals in trimmed_by_dev.values():
        pts: list[tuple[int, int, str]] = []
        for s_ns, e_ns, kkey in dev_intervals:
            pts.append((s_ns, 1, kkey))
            pts.append((e_ns, -1, kkey))
        pts.sort(key=lambda x: (x[0], x[1]))
        active: dict[str, int] = {}
        total_act = 0
        prev_t: int | None = None
        i = 0
        n = len(pts)
        while i < n:
            cur_t = pts[i][0]
            if prev_t is not None and cur_t > prev_t and total_act > 0:
                dt_us = (cur_t - prev_t) / 1000.0
                if total_act == 1:
                    sole_k = next(iter(active))
                    stats[sole_k]["critical_path_us"] += dt_us
                else:
                    inv_tot = dt_us / total_act
                    for kkey, cnt in active.items():
                        stats[kkey]["critical_path_us"] += inv_tot * cnt
            while i < n and pts[i][0] == cur_t:
                _, delta, kkey = pts[i]
                prev_c = active.get(kkey, 0)
                nxt = prev_c + delta
                if nxt <= 0:
                    if prev_c > 0:
                        total_act -= prev_c
                    active.pop(kkey, None)
                else:
                    total_act += nxt - prev_c
                    active[kkey] = nxt
                i += 1
            prev_t = cur_t

    for rec in stats.values():
        raw_u = float(rec["raw_us"])
        wait_u = float(rec["pdl_wait_us"])
        pct = (wait_u / raw_u * 100.0) if raw_u > 0.0 else 0.0
        rec["raw_us"] = round(raw_u, 3)
        rec["pdl_wait_us"] = round(wait_u, 3)
        rec["pdl_overlap_pct"] = round(pct, 1)
        rec["pdl_overlap_detected"] = bool(rec["pdl_overlap_calls"] > 0 and pct >= 5.0)
        rec["critical_path_us"] = round(float(rec["critical_path_us"]), 3)
    return stats


_RE_MAIN_MODEL_LAYER_ANCHOR = re.compile(
    r"(?:hy41_ihc|hy41_exl3_moe|moe_stage[12]|router_topk|expert_gemm|target_layer)",
    re.IGNORECASE,
)
_RE_LM_HEAD_ANCHOR = re.compile(
    r"(?:lm_head|vocab|logits|_k8_f32|exl3_trellis_gemv_mr\d+_k8)",
    re.IGNORECASE,
)
_RE_TARGET_PREAMBLE_ANCHOR = re.compile(
    r"(?:engram_hash|_publish)",
    re.IGNORECASE,
)


def _compile_drafter_pattern(drafter_regex: str | None) -> re.Pattern[str]:
    """Return combined regex matching built-in drafter markers plus optional --drafter-regex."""
    if not drafter_regex:
        return _RE_PHASE_DRAFT
    try:
        re.compile(drafter_regex)
    except re.error as exc:
        raise ValueError(f"Invalid --drafter-regex {drafter_regex!r}: {exc}") from exc
    return re.compile(f"(?:{_RE_PHASE_DRAFT.pattern})|(?:{drafter_regex})", re.IGNORECASE)


def _parse_cuda_graph_drafter_phase(
    con: sqlite3.Connection,
    cols: set[str],
    tables: set[str],
    *,
    where_sql: str,
    where_params: Sequence[int],
    str_map: Mapping[int, str],
    drafter_regex: str | None = None,
) -> dict[str, Any]:
    """Attribute drafter kernels packed inside speculative-decoding CUDA graphs.

    When speculative drafter layers are captured into the same CUDA graph as the target
    model (e.g. Hy4.1 D3 graphs where only `_dfly21_fuse012_kernel` carries a drafter name
    while the remaining ~200-320 drafter kernels reuse generic `exl3_trellis_gemv_*` and
    elementwise ops), regex-only matching reports ~0.0 ms for Draft. This parser detects
    per-launch `(graphId, correlationId)` segments containing drafter markers and attributes
    the full packed drafter span without double-counting non-draft phases.
    """
    empty: dict[str, Any] = {
        "detected": False,
        "packed_graph_ids": [],
        "packed_graph_launches": 0,
        "total_draft_launches": 0,
        "draft_launches_per_step": 0,
        "total_draft_us": 0.0,
        "reallocated_us_by_phase": {},
        "reallocated_calls_by_phase": {},
        "marker_kernels": [],
    }
    if not {"start", "end", "graphId"}.issubset(cols) or "StringIds" not in tables:
        return empty

    draft_pat = _compile_drafter_pattern(drafter_regex)
    sel_s = "k.shortName" if "shortName" in cols else "NULL"
    sel_d = "k.demangledName" if "demangledName" in cols else "NULL"
    sel_m = "k.mangledName" if "mangledName" in cols else "NULL"
    sel_corr = "k.correlationId" if "correlationId" in cols else "0"

    extra_cond = "k.graphId IS NOT NULL AND k.graphId != 0"
    if where_sql:
        q_where = f"{where_sql} AND {extra_cond}"
    else:
        q_where = f"WHERE {extra_cond}"

    rows = con.execute(
        f"""
        SELECT k.graphId, {sel_corr}, k.start, k."end", {sel_s}, {sel_d}, {sel_m}
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        {q_where}
        ORDER BY k.graphId ASC, {sel_corr} ASC, k.start ASC
        """,
        list(where_params),
    ).fetchall()
    if not rows:
        return empty

    str_get = str_map.get
    # Group chronological kernel executions per (graphId, correlationId) launch
    launches: dict[tuple[int, int], list[tuple[int, int, str, str]]] = {}
    for gid, corr_id, st_ns, en_ns, s_id, d_id, m_id in rows:
        st = int(st_ns or 0)
        en = int(en_ns or 0)
        if en <= st:
            continue
        sn = str_get(s_id, "") if s_id is not None else ""
        dn = str_get(d_id, "") if d_id is not None else ""
        mn = str_get(m_id, "") if m_id is not None else ""
        display = sn or dn or mn or ""
        full_text = f"{sn} {dn} {mn}"
        launches.setdefault((int(gid), int(corr_id or 0)), []).append((st, en, display, full_text))

    if not launches:
        return empty

    # Estimate target-model preamble length from non-draft large graphs in the same trace
    # (e.g. Hy4.1 non-speculative mr1 graphId=95 starts main-model iHC/MoE at idx ~81).
    non_draft_preambles: list[int] = []
    for (_gid, _cid), seq in launches.items():
        if len(seq) < 200:
            continue
        has_marker = any(draft_pat.search(item[3]) for item in seq)
        if has_marker:
            continue
        first_main = next(
            (idx for idx, item in enumerate(seq) if _RE_MAIN_MODEL_LAYER_ANCHOR.search(item[2])),
            None,
        )
        if first_main is not None and 0 < first_main < 200:
            non_draft_preambles.append(first_main)
    est_preamble_len = min(non_draft_preambles) if non_draft_preambles else 0

    packed_gids: set[int] = set()
    packed_launch_count = 0
    per_launch_counts: list[int] = []
    total_draft_launches = 0
    total_draft_us = 0.0
    realloc_us: dict[str, float] = {}
    realloc_calls: dict[str, int] = {}
    markers_seen: set[str] = set()

    for (gid, _cid), seq in launches.items():
        n = len(seq)
        marker_idxs: list[int] = []
        for idx, item in enumerate(seq):
            if draft_pat.search(item[3]):
                marker_idxs.append(idx)
                if item[2]:
                    markers_seen.add(item[2])
        if not marker_idxs:
            continue

        # Identify main-model repeated layer anchor positions in this graph launch
        main_idxs = [
            idx for idx, item in enumerate(seq) if _RE_MAIN_MODEL_LAYER_ANCHOR.search(item[2])
        ]
        # Count distinct main-layer occurrences to confirm this is a packed draft+target graph
        has_repeated_main = len(main_idxs) >= REPEATED_LAYER_MIN_CALLS

        first_m = marker_idxs[0]
        last_m = marker_idxs[-1]
        if not has_repeated_main:
            # Dedicated drafter CUDA graph: attribute entire graph launch
            d_start, d_end = 0, n
        elif first_m < main_idxs[0]:
            # Drafter precedes main target model in packed graph (standard D3 / DFlash layout)
            first_main = main_idxs[0]
            d_start = 0
            # Locate target preamble marker (e.g. engram_hash / _publish) if present before first_main
            preamble_hits = [
                idx for idx in range(first_m + 1, first_main)
                if _RE_TARGET_PREAMBLE_ANCHOR.search(seq[idx][2])
            ]
            # Locate drafter LM head (e.g. lm_head / _k8_f32) before first_main
            lm_hits = [
                idx for idx in range(first_m + 1, first_main)
                if _RE_LM_HEAD_ANCHOR.search(seq[idx][2])
            ]
            if preamble_hits:
                # Stop before target-model input-prep preamble (keep a small margin before engram)
                cand_end = preamble_hits[0]
                if est_preamble_len > 0:
                    cand_end = min(cand_end, max(lm_hits[-1] + 1 if lm_hits else first_m + 1, first_main - est_preamble_len))
                d_end = max(last_m + 1, min(first_main, cand_end))
            elif est_preamble_len > 0 and first_main > est_preamble_len:
                cand_end = first_main - est_preamble_len
                if lm_hits:
                    cand_end = max(cand_end, lm_hits[-1] + 1)
                d_end = max(last_m + 1, min(first_main, cand_end))
            else:
                d_end = first_main
        elif first_m > main_idxs[-1]:
            # Drafter trails main target model at end of packed graph
            d_start = first_m
            d_end = n
        else:
            # Interleaved markers: attribute span covering markers
            d_start = first_m
            d_end = min(n, last_m + 1)

        if d_end <= d_start:
            continue
        packed_gids.add(gid)
        packed_launch_count += 1
        span_len = d_end - d_start
        per_launch_counts.append(span_len)
        total_draft_launches += span_len

        for idx in range(d_start, d_end):
            st, en, display, full_text = seq[idx]
            dur_us = (en - st) / 1000.0
            total_draft_us += dur_us
            # Track non-Draft phase bucket so phase_breakdown can reallocate without double-counting
            orig_phase = _classify_kernel_phase(
                {"short_name": display, "base_name": display, "kernel": full_text},
                drafter_pattern=draft_pat,
            )
            if orig_phase != "Draft":
                realloc_us[orig_phase] = realloc_us.get(orig_phase, 0.0) + dur_us
                realloc_calls[orig_phase] = realloc_calls.get(orig_phase, 0) + 1

    if packed_launch_count == 0:
        return empty

    per_launch_counts.sort()
    median_per_step = per_launch_counts[len(per_launch_counts) // 2]
    return {
        "detected": True,
        "packed_graph_ids": sorted(packed_gids),
        "packed_graph_launches": packed_launch_count,
        "total_draft_launches": total_draft_launches,
        "draft_launches_per_step": int(median_per_step),
        "total_draft_us": round(total_draft_us, 3),
        "reallocated_us_by_phase": {k: round(v, 3) for k, v in realloc_us.items()},
        "reallocated_calls_by_phase": realloc_calls,
        "marker_kernels": sorted(markers_seen)[:10],
    }


def _inspect_nsys_sqlite_extras(
    sqlite_path: Path,
    *,
    window_start_ns: int | None = None,
    window_end_ns: int | None = None,
    kept_intervals: Sequence[Sequence[int]] | None = None,
    drafter_regex: str | None = None,
) -> dict[str, Any]:
    """Read-only SQLite side-queries for spills, host syncs, stream counts, PDL overlaps, GPU info, and packed-graph drafters."""
    out: dict[str, Any] = {
        "lmem_by_short_name": {},
        "pdl_by_kernel": {},
        "gpu_info": {},
        "graph_drafter_phase": {
            "detected": False,
            "packed_graph_ids": [],
            "packed_graph_launches": 0,
            "total_draft_launches": 0,
            "draft_launches_per_step": 0,
            "total_draft_us": 0.0,
            "reallocated_us_by_phase": {},
            "reallocated_calls_by_phase": {},
            "marker_kernels": [],
        },
        "sync_events_count": 0,
        "sync_events_us": 0.0,
        "host_sync_calls": 0,
        "host_sync_us": 0.0,
        "eager_launch_api_calls": 0,
        "graph_launch_api_calls": 0,
        "distinct_streams": 0,
        "top_runtime_apis": [],
    }
    con: sqlite3.Connection | None = None
    iv_list = [(int(iv[0]), int(iv[1])) for iv in (kept_intervals or []) if len(iv) >= 2]

    def _win_where(alias: str = "") -> tuple[str, list[int]]:
        pfx = f"{alias}." if alias else ""
        clauses: list[str] = []
        p_args: list[int] = []
        if iv_list and len(iv_list) <= 32:
            or_parts: list[str] = []
            for iv0, iv1 in iv_list:
                or_parts.append(f'({pfx}start >= ? AND {pfx}"end" <= ?)')
                p_args.extend([iv0, iv1])
            clauses.append("(" + " OR ".join(or_parts) + ")")
        else:
            if window_start_ns is not None:
                clauses.append(f"{pfx}start >= ?")
                p_args.append(int(window_start_ns))
            if window_end_ns is not None:
                clauses.append(f'{pfx}"end" <= ?')
                p_args.append(int(window_end_ns))
        return (("WHERE " + " AND ".join(clauses)) if clauses else ""), p_args

    try:
        con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        tables = {
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "TARGET_INFO_GPU" in tables:
            gcols = {
                r[1]
                for r in con.execute("PRAGMA table_info(TARGET_INFO_GPU)").fetchall()
            }
            sel_cols = [c for c in ("name", "smCount", "l2CacheSize", "clockRate", "chipName") if c in gcols]
            if sel_cols:
                grow = con.execute(f"SELECT {', '.join(sel_cols)} FROM TARGET_INFO_GPU LIMIT 1").fetchone()
                if grow:
                    gdict = dict(zip(sel_cols, grow))
                    g_info: dict[str, Any] = {}
                    if gdict.get("name"):
                        g_info["name"] = str(gdict["name"]).strip()
                    if gdict.get("smCount") is not None and int(gdict["smCount"]) > 0:
                        g_info["sm_count"] = int(gdict["smCount"])
                    if gdict.get("l2CacheSize") is not None and int(gdict["l2CacheSize"]) > 0:
                        g_info["l2_cache_mib"] = round(float(gdict["l2CacheSize"]) / (1024.0 * 1024.0), 1)
                    if gdict.get("clockRate") is not None and int(gdict["clockRate"]) > 0:
                        clk = float(gdict["clockRate"])
                        # nsys TARGET_INFO_GPU.clockRate is in Hz (e.g. 2617000000) or kHz
                        g_info["clock_ghz"] = round(clk / 1e9 if clk > 1e7 else clk / 1e6, 3)
                    if gdict.get("chipName"):
                        g_info["chip_name"] = str(gdict["chipName"]).strip()
                    out["gpu_info"] = g_info

        str_map: dict[int, str] = (
            {
                int(sid): str(val or "").strip()
                for sid, val in con.execute("SELECT id, value FROM StringIds").fetchall()
                if sid is not None
            }
            if "StringIds" in tables
            else {}
        )
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            cols = {
                r[1]
                for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()
            }
            kw_sql, kw_params = _win_where("k")
            kw_plain_sql, kw_plain_params = _win_where("")
            if "streamId" in cols:
                row = con.execute(
                    f"SELECT COUNT(DISTINCT streamId) FROM CUPTI_ACTIVITY_KIND_KERNEL {kw_plain_sql}",
                    kw_plain_params,
                ).fetchone()
                if row and row[0] is not None:
                    out["distinct_streams"] = int(row[0])
            out["pdl_by_kernel"] = _compute_sqlite_pdl_and_critical_path(
                con,
                cols,
                tables,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                kept_intervals=iv_list or None,
                str_map=str_map,
            )
            out["graph_drafter_phase"] = _parse_cuda_graph_drafter_phase(
                con,
                cols,
                tables,
                where_sql=kw_sql,
                where_params=kw_params,
                str_map=str_map,
                drafter_regex=drafter_regex,
            )
            if "localMemoryPerThread" in cols and "shortName" in cols and "StringIds" in tables:
                rows = con.execute(
                    f"""
                    SELECT s.value, MAX(k.localMemoryPerThread), MAX(k.localMemoryTotal),
                           AVG(k.gridX * k.gridY * k.gridZ)
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k
                    JOIN StringIds s ON k.shortName = s.id
                    {kw_sql}
                    GROUP BY s.value
                    """,
                    kw_params,
                ).fetchall()
                lmem_map: dict[str, dict[str, Any]] = {}
                for sname, lpt, ltot, avg_grid in rows:
                    if not sname:
                        continue
                    lmem_map[str(sname)] = {
                        "local_mem_per_thread": int(lpt or 0),
                        "local_mem_total": int(ltot or 0),
                        "avg_grid_ctas": round(float(avg_grid or 0.0), 1),
                    }
                out["lmem_by_short_name"] = lmem_map

        if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables:
            sw_sql, sw_params = _win_where("")
            row = con.execute(
                f'SELECT COUNT(*), COALESCE(SUM("end" - start), 0) FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION {sw_sql}',
                sw_params,
            ).fetchone()
            if row:
                out["sync_events_count"] = int(row[0] or 0)
                out["sync_events_us"] = round(float(row[1] or 0.0) / 1000.0, 2)

        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables and "StringIds" in tables:
            rw_sql, rw_params = _win_where("r")
            rows = con.execute(
                f"""
                SELECT s.value, COUNT(*), COALESCE(SUM(r."end" - r.start), 0)
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON r.nameId = s.id
                {rw_sql}
                GROUP BY s.value
                ORDER BY SUM(r."end" - r.start) DESC
                LIMIT 15
                """,
                rw_params,
            ).fetchall()
            top_rt: list[dict[str, Any]] = []
            for api_name, cnt, dur_ns in rows:
                api_s = str(api_name or "")
                dur_us = round(float(dur_ns or 0.0) / 1000.0, 2)
                c_int = int(cnt or 0)
                top_rt.append({"api": api_s, "calls": c_int, "total_us": dur_us})
                if _RE_SYNC_API.search(api_s):
                    out["host_sync_calls"] += c_int
                    out["host_sync_us"] = round(out["host_sync_us"] + dur_us, 2)
                if "GraphLaunch" in api_s:
                    out["graph_launch_api_calls"] += c_int
                elif _RE_LAUNCH_API.search(api_s):
                    out["eager_launch_api_calls"] += c_int
            out["top_runtime_apis"] = top_rt[:8]
    except sqlite3.Error:
        pass
    finally:
        if con is not None:
            try:
                con.close()
            except sqlite3.Error:
                pass
    return out


def _load_trace_summary(
    target_path: Path,
    *,
    nvtx_range: str | None = None,
    after_kernel: str | None = None,
    min_ts_ms: float | None = None,
    max_ts_ms: float | None = None,
    decode_only: bool = False,
    drafter_regex: str | None = None,
) -> dict[str, Any]:
    """Ingest nsys `.sqlite`, NCU/nsys `.csv[.gz]`, or `cuda-xray` profile `.json` into a unified trace view."""
    if not target_path.is_file():
        raise FileNotFoundError(f"Trace/profile file not found: {target_path}")

    name_low = target_path.name.lower()
    suf = target_path.suffix.lower()

    if suf in (".sqlite", ".db", ".sqlite3"):
        tl = parse_nsys_sqlite(
            target_path,
            top_n=200,
            nvtx_range=nvtx_range,
            after_kernel=after_kernel,
            min_ts_ms=min_ts_ms,
            max_ts_ms=max_ts_ms,
            decode_only=decode_only,
        )
        if not tl.get("ok"):
            raise ValueError(str(tl.get("error") or f"Failed to parse nsys sqlite: {target_path}"))
        win_meta = tl.get("window") if isinstance(tl.get("window"), dict) else None
        win_trimmed = bool(win_meta and (win_meta.get("trimmed") or min_ts_ms is not None or max_ts_ms is not None))
        only_ts_bounds = bool(win_meta and str(win_meta.get("method") or "") == "ts_bounds")
        extras_start_ns = None
        extras_end_ns = None
        extras_intervals = None
        if win_trimmed and win_meta is not None:
            extras_start_ns = (
                win_meta.get("bound_start_ns")
                if (only_ts_bounds or win_meta.get("bound_start_ns") is not None)
                else win_meta.get("start_ns")
            )
            extras_end_ns = (
                win_meta.get("bound_end_ns")
                if (only_ts_bounds or win_meta.get("bound_end_ns") is not None)
                else win_meta.get("end_ns")
            )
            raw_ivs = win_meta.get("kept_intervals")
            if raw_ivs and not only_ts_bounds and (
                (win_meta.get("excluded_prefill_bursts") or 0) > 0
                or len(raw_ivs) > 1
                or (min_ts_ms is None and max_ts_ms is None)
            ):
                extras_intervals = raw_ivs
        extras = _inspect_nsys_sqlite_extras(
            target_path,
            window_start_ns=extras_start_ns,
            window_end_ns=extras_end_ns,
            kept_intervals=extras_intervals,
            drafter_regex=drafter_regex,
        )
        lmem_map = extras.get("lmem_by_short_name") or {}
        pdl_map = extras.get("pdl_by_kernel") or {}
        gpu_info = extras.get("gpu_info") or {}
        inferred_chip_prof = resolve_chip_from_sqlite_gpu(gpu_info.get("name"))

        kernels: list[dict[str, Any]] = []
        for row in tl.get("top_kernels") or []:
            k_raw = str(row.get("kernel") or "")
            raw_sname = str(row.get("short_name") or "")
            sname, bname = _clean_kernel_display_name(
                mangled=row.get("mangled_name"),
                demangled=row.get("demangled_name"),
                short_name=raw_sname or None,
                kernel=k_raw,
            )
            lm = lmem_map.get(raw_sname) or lmem_map.get(sname) or {}
            pdl = pdl_map.get(k_raw) or pdl_map.get(str(row.get("mangled_name") or "")) or {}
            geoms = row.get("geometries") or []
            primary_g = geoms[0] if geoms and isinstance(geoms[0], dict) else {}
            grid_dims = primary_g.get("grid")
            block_dims = primary_g.get("block")
            grid_ctas = None
            if isinstance(grid_dims, list) and len(grid_dims) >= 1:
                g_prod = 1
                for d in grid_dims:
                    g_prod *= max(1, int(d))
                grid_ctas = g_prod
            elif lm.get("avg_grid_ctas"):
                grid_ctas = int(round(float(lm["avg_grid_ctas"])))
            calls = int(row.get("calls") or 0)
            graph_calls = int(row.get("graph_calls") or 0)
            tot_us = float(row.get("total_us") or 0.0)
            excl_us = float(row["exclusive_us"] if row.get("exclusive_us") is not None else tot_us)
            crit_us = float(pdl["critical_path_us"]) if "critical_path_us" in pdl else excl_us
            pdl_wait_us = float(pdl.get("pdl_wait_us") or 0.0)
            pdl_detected = bool(pdl.get("pdl_overlap_detected", False))
            pdl_pct = float(pdl.get("pdl_overlap_pct") or 0.0)
            kernels.append({
                "kernel": k_raw or sname,
                "short_name": sname,
                "mangled_name": row.get("mangled_name"),
                "demangled_name": row.get("demangled_name"),
                "base_name": bname,
                "calls": calls,
                "graph_calls": graph_calls,
                "eager_calls": max(0, calls - graph_calls),
                "total_us": tot_us,
                "exclusive_us": excl_us,
                "critical_path_us": crit_us,
                "pdl_wait_us": pdl_wait_us,
                "pdl_overlap_pct": pdl_pct,
                "pdl_overlap_detected": pdl_detected,
                "avg_us": float(row.get("avg_us") or 0.0),
                "critical_avg_us": (crit_us / max(1, calls)),
                "registers_per_thread": row.get("registers_per_thread"),
                "shared_mem_bytes": primary_g.get("shared_mem_bytes"),
                "local_mem_per_thread": lm.get("local_mem_per_thread", 0),
                "local_mem_total": lm.get("local_mem_total", 0),
                "grid": grid_dims,
                "block": block_dims,
                "grid_ctas": grid_ctas,
                "ncu": None,
            })

        cg = tl.get("cuda_graphs") or {}
        return {
            "input_kind": "nsys_sqlite",
            "input_path": str(target_path),
            "chip": inferred_chip_prof.chip_id if inferred_chip_prof is not None else None,
            "gpu_info": gpu_info,
            "graph_drafter_phase": extras.get("graph_drafter_phase"),
            "wall_span_us": float(tl.get("wall_span_us") or 0.0),
            "gpu_busy_us": float(tl.get("gpu_busy_us") or 0.0),
            "gpu_idle_us": float(tl.get("gpu_idle_us") or 0.0),
            "gpu_busy_pct": tl.get("gpu_busy_pct"),
            "gpu_idle_pct": tl.get("gpu_idle_pct"),
            "active_burst_span_us": tl.get("active_burst_span_us"),
            "active_burst_busy_pct": tl.get("active_burst_busy_pct"),
            "active_burst_idle_pct": tl.get("active_burst_idle_pct"),
            "active_burst_count": int(tl.get("active_burst_count") or 0),
            "active_burst_windows_ms": tl.get("active_burst_windows_ms") or [],
            "macro_idle_gap_count": int(tl.get("macro_idle_gap_count") or 0),
            "macro_idle_gap_us": float(tl.get("macro_idle_gap_us") or 0.0),
            "total_kernel_time_us": float(tl.get("total_kernel_time_us") or 0.0),
            "total_launches": int(tl.get("kernel_row_count") or sum(k["calls"] for k in kernels)),
            "graph_launches": int(cg.get("graph_launches") or 0),
            "eager_launches": int(cg.get("eager_launches") or 0),
            "graph_kernel_share_pct": cg.get("graph_kernel_share_pct"),
            "gap_count": int(tl.get("gap_count") or 0),
            "largest_gap_us": float(tl.get("largest_gap_us") or 0.0),
            "memory_ops": tl.get("memory_ops") or [],
            "host_sync_calls": extras["host_sync_calls"],
            "host_sync_us": extras["host_sync_us"],
            "sync_events_count": extras["sync_events_count"],
            "sync_events_us": extras["sync_events_us"],
            "distinct_streams": extras["distinct_streams"],
            "top_runtime_apis": extras["top_runtime_apis"],
            "window": win_meta,
            "kernels": kernels,
        }

    if suf == ".json":
        obj = json.loads(target_path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            obj = {"kernels": obj}
        if not isinstance(obj, dict):
            raise ValueError(f"JSON trace/profile must be a JSON object or kernel list: {target_path}")
        chip_id = None
        if isinstance(obj.get("chip"), dict):
            chip_id = obj["chip"].get("chip_id")
        elif isinstance(obj.get("chip"), str):
            chip_id = obj["chip"]

        tl = obj.get("timeline") if isinstance(obj.get("timeline"), dict) else None
        km = obj.get("kernel_metrics") if isinstance(obj.get("kernel_metrics"), dict) else None
        ncu_by_name: dict[str, dict[str, Any]] = {}
        if km and isinstance(km.get("kernels"), list):
            for krec in km["kernels"]:
                if isinstance(krec, dict) and krec.get("kernel"):
                    ncu_by_name[str(krec["kernel"])] = krec
                    ncu_by_name[demangle_short_name(str(krec["kernel"]))] = krec

        # Only apply process timing to kernels from that same profiler timeline.
        wall_source = None
        raw_rows: list[dict[str, Any]] = []
        if tl and isinstance(tl.get("top_kernels"), list) and tl["top_kernels"]:
            wall_source = tl
            raw_rows = [r for r in tl["top_kernels"] if isinstance(r, dict)]
        elif km and isinstance(km.get("kernels"), list) and km["kernels"]:
            raw_rows = [r for r in km["kernels"] if isinstance(r, dict)]
        elif isinstance(obj.get("kernels"), list):
            raw_rows = [r for r in obj["kernels"] if isinstance(r, dict)]
        elif isinstance(obj.get("top_kernels"), list):
            wall_source = obj
            raw_rows = [r for r in obj["top_kernels"] if isinstance(r, dict)]

        kernels = []
        for r in raw_rows:
            kname = str(r.get("kernel") or r.get("name") or r.get("short_name") or "").strip()
            if not kname:
                continue
            sname, bname = _clean_kernel_display_name(
                mangled=r.get("mangled_name"),
                demangled=r.get("demangled_name"),
                short_name=r.get("short_name"),
                kernel=kname,
            )
            calls = int(r.get("calls") or 1)
            tot_us = float(r.get("total_us") or r.get("duration_us") or (float(r.get("avg_us") or 0.0) * calls))
            excl_us = float(r["exclusive_us"] if r.get("exclusive_us") is not None else tot_us)
            crit_us = float(r.get("critical_path_us") if r.get("critical_path_us") is not None else excl_us)
            avg_us = float(r.get("avg_us") or (tot_us / max(1, calls)))
            ncu_rec = ncu_by_name.get(kname) or ncu_by_name.get(sname) or (r if ("sol_bw_pct" in r or "sol_compute_pct" in r) else None)
            graph_calls = int(r.get("graph_calls") or 0)
            kernels.append({
                "kernel": kname,
                "short_name": sname,
                "mangled_name": r.get("mangled_name"),
                "demangled_name": r.get("demangled_name"),
                "base_name": bname,
                "calls": calls,
                "graph_calls": graph_calls,
                "eager_calls": max(0, calls - graph_calls),
                "total_us": tot_us,
                "exclusive_us": excl_us,
                "critical_path_us": crit_us,
                "pdl_wait_us": float(r.get("pdl_wait_us") or 0.0),
                "pdl_overlap_pct": float(r.get("pdl_overlap_pct") or 0.0),
                "pdl_overlap_detected": bool(r.get("pdl_overlap_detected", False)),
                "avg_us": avg_us,
                "critical_avg_us": (crit_us / max(1, calls)),
                "registers_per_thread": r.get("registers_per_thread") or r.get("registers"),
                "shared_mem_bytes": r.get("shared_mem_bytes") or r.get("smem_bytes"),
                "local_mem_per_thread": int(r.get("local_mem_per_thread") or r.get("local_mem_bytes") or 0),
                "local_mem_total": int(r.get("local_mem_total") or 0),
                "grid": r.get("grid"),
                "block": r.get("block"),
                "grid_ctas": r.get("grid_ctas"),
                "ncu": ncu_rec,
            })

        cg = (tl.get("cuda_graphs") if isinstance(tl, dict) else None) or {}
        tot_k = sum(k["exclusive_us"] for k in kernels)
        wall_us = float((tl.get("wall_span_us") if isinstance(tl, dict) else None) or obj.get("wall_span_us") or tot_k)
        busy_us = float((tl.get("gpu_busy_us") if isinstance(tl, dict) else None) or obj.get("gpu_busy_us") or tot_k)
        idle_pct = (tl.get("gpu_idle_pct") if isinstance(tl, dict) else None)
        if idle_pct is None and wall_us > 0:
            idle_pct = round(max(0.0, (wall_us - busy_us) / wall_us * 100.0), 2)
        metadata = wall_source or {}
        app_wall = metadata.get("app_wall_us")
        source = metadata.get("app_e2e_denominator")
        if not (
            metadata.get("whole_application_e2e_established") is True
            and (source == "same_run_process_wall_us" or (
                source == "verified_external_process_wall_receipt_us"
                and metadata.get("app_wall_receipt_verified") is True
                and metadata.get("provenance_bound") is True
            ))
            and type(app_wall) in (float, int)
            and 0 < app_wall < float("inf")
            and app_wall >= max(wall_us, busy_us)
        ):
            app_wall = None
        return {
            "app_wall_us": app_wall,
            "app_e2e_denominator": source if app_wall is not None else None,
            "input_kind": "profile_json",
            "input_path": str(target_path),
            "chip": chip_id,
            "wall_span_us": wall_us,
            "gpu_busy_us": busy_us,
            "gpu_idle_us": max(0.0, wall_us - busy_us),
            "gpu_busy_pct": round(busy_us / wall_us * 100.0, 2) if wall_us > 0 else None,
            "gpu_idle_pct": idle_pct,
            "total_kernel_time_us": float((tl.get("total_kernel_time_us") if isinstance(tl, dict) else None) or tot_k),
            "total_launches": int(
                (tl.get("kernel_row_count") if isinstance(tl, dict) else None)
                or sum(k["calls"] for k in kernels)
            ),
            "graph_launches": int(cg.get("graph_launches") or sum(k["graph_calls"] for k in kernels)),
            "eager_launches": int(cg.get("eager_launches") or sum(k["eager_calls"] for k in kernels)),
            "graph_kernel_share_pct": cg.get("graph_kernel_share_pct"),
            "gap_count": int((tl.get("gap_count") if isinstance(tl, dict) else None) or 0),
            "largest_gap_us": float((tl.get("largest_gap_us") if isinstance(tl, dict) else None) or 0.0),
            "memory_ops": (tl.get("memory_ops") if isinstance(tl, dict) else None) or [],
            "host_sync_calls": int(obj.get("host_sync_calls") or 0),
            "host_sync_us": float(obj.get("host_sync_us") or 0.0),
            "sync_events_count": int(obj.get("sync_events_count") or 0),
            "sync_events_us": float(obj.get("sync_events_us") or 0.0),
            "distinct_streams": int(obj.get("distinct_streams") or 1),
            "top_runtime_apis": obj.get("top_runtime_apis") or [],
            "kernels": kernels,
        }

    # CSV / CSV.GZ: detect NCU vs nsys timeline
    text = read_text_maybe_gz(target_path)
    first_lines = "\n".join(text.splitlines()[:10]).lower()
    is_ncu = (
        "metric name" in first_lines
        or "gpu__time_duration" in first_lines
        or "dram__throughput" in first_lines
        or "sm__throughput" in first_lines
        or "kernel name" in first_lines
    )
    if is_ncu:
        ncu = parse_ncu_csv(text)
        kernels = []
        for krec in ncu.get("kernels") or []:
            kname = str(krec.get("kernel") or "")
            if not kname:
                continue
            dur_us = float(krec.get("duration_us") or 0.0)
            kernels.append({
                "kernel": kname,
                "short_name": krec.get("short_name") or demangle_short_name(kname),
                "mangled_name": kname if kname.startswith("_Z") else None,
                "demangled_name": kname,
                "base_name": extract_unqualified_kernel_base(kname),
                "calls": 1,
                "graph_calls": 0,
                "eager_calls": 1,
                "total_us": dur_us,
                "exclusive_us": dur_us,
                "avg_us": dur_us,
                "registers_per_thread": krec.get("registers"),
                "shared_mem_bytes": krec.get("smem_bytes"),
                "local_mem_per_thread": int(krec.get("local_mem_bytes") or 0),
                "local_mem_total": 0,
                "grid": None,
                "block": None,
                "grid_ctas": None,
                "ncu": krec,
            })
        tot_k = sum(k["exclusive_us"] for k in kernels)
        return {
            "input_kind": "ncu_csv",
            "input_path": str(target_path),
            "chip": None,
            "wall_span_us": tot_k,
            "gpu_busy_us": tot_k,
            "gpu_idle_us": 0.0,
            "gpu_busy_pct": 100.0 if tot_k > 0 else None,
            "gpu_idle_pct": 0.0 if tot_k > 0 else None,
            "total_kernel_time_us": tot_k,
            "total_launches": len(kernels),
            "graph_launches": 0,
            "eager_launches": len(kernels),
            "graph_kernel_share_pct": 0.0,
            "gap_count": 0,
            "largest_gap_us": 0.0,
            "memory_ops": [],
            "host_sync_calls": 0,
            "host_sync_us": 0.0,
            "sync_events_count": 0,
            "sync_events_us": 0.0,
            "distinct_streams": 1,
            "top_runtime_apis": [],
            "kernels": kernels,
        }

    tl = parse_nsys_timeline(text, top_n=200)
    if not tl.get("ok"):
        raise ValueError(str(tl.get("error") or f"Failed to parse CSV trace ({name_low})"))
    kernels = []
    for row in tl.get("top_kernels") or []:
        kname = str(row.get("kernel") or "")
        sname = str(row.get("short_name") or demangle_short_name(kname))
        raw_calls = row.get("calls")
        if raw_calls is None or raw_calls == "":
            calls = 0
        else:
            calls = int(raw_calls)
        tot_us = float(row.get("total_us") or 0.0)
        excl_us = float(row["exclusive_us"] if row.get("exclusive_us") is not None else tot_us)
        kernels.append({
            "kernel": kname,
            "short_name": sname,
            "mangled_name": kname if kname.startswith("_Z") else None,
            "demangled_name": kname,
            "base_name": extract_unqualified_kernel_base(kname),
            "calls": calls,
            "graph_calls": 0,
            "eager_calls": calls,
            "total_us": tot_us,
            "exclusive_us": excl_us,
            "avg_us": float(row.get("avg_us") or (tot_us / max(1, calls))),
            "registers_per_thread": None,
            "shared_mem_bytes": None,
            "local_mem_per_thread": 0,
            "local_mem_total": 0,
            "grid": None,
            "block": None,
            "grid_ctas": None,
            "ncu": None,
        })
    tot_k = sum(k["exclusive_us"] for k in kernels)
    wall_us = float(tl.get("wall_span_us") or tot_k)
    busy_us = float(tl.get("gpu_busy_us") or tot_k)
    return {
        "input_kind": "nsys_csv",
        "input_path": str(target_path),
        "chip": None,
        "wall_span_us": wall_us,
        "gpu_busy_us": busy_us,
        "gpu_idle_us": float(tl.get("gpu_idle_us") or max(0.0, wall_us - busy_us)),
        "gpu_busy_pct": tl.get("gpu_busy_pct"),
        "gpu_idle_pct": tl.get("gpu_idle_pct"),
        "total_kernel_time_us": float(tl.get("total_kernel_time_us") or tot_k),
        "total_launches": int(sum(k["calls"] for k in kernels)),
        "graph_launches": 0,
        "eager_launches": int(sum(k["calls"] for k in kernels)),
        "graph_kernel_share_pct": 0.0,
        "gap_count": int(tl.get("gap_count") or 0),
        "largest_gap_us": float(tl.get("largest_gap_us") or 0.0),
        "memory_ops": tl.get("memory_ops") or [],
        "host_sync_calls": 0,
        "host_sync_us": 0.0,
        "sync_events_count": 0,
        "sync_events_us": 0.0,
        "distinct_streams": 1,
        "top_runtime_apis": [],
        "kernels": kernels,
    }


def _classify_bottleneck_tier(
    trace: Mapping[str, Any],
    top_kernel: Mapping[str, Any],
    top3_kernel_share_pct: float,
    chip_prof: ChipProfile | None,
    *,
    norm_arch: str | None = None,
    launches_per_ms: float | None = None,
    pdl_overlap_kernels_detected: int | None = None,
    repeated_layer_blocks_detected: bool = False,
    phase_breakdown: Mapping[str, Any] | None = None,
    top_kernels: Sequence[Mapping[str, Any]] | None = None,
    sm_count_override: int | None = None,
) -> dict[str, Any]:
    """Classify the #1 bottleneck onto the strict 4-tier optimization ladder."""
    gpu_info = trace.get("gpu_info") if isinstance(trace.get("gpu_info"), Mapping) else {}
    l2_mib = round(
        float(
            chip_prof.l2_cache_mib
            if (chip_prof is not None and chip_prof.l2_cache_mib is not None)
            else (gpu_info.get("l2_cache_mib") or 128.0)
        ),
        1,
    )
    sm_count = int(
        sm_count_override
        if (sm_count_override is not None and int(sm_count_override) > 0)
        else (
            chip_prof.sm_count
            if (chip_prof is not None and chip_prof.sm_count is not None)
            else (gpu_info.get("sm_count") or 188)
        )
    )
    eff_arch = (
        str(norm_arch)
        if norm_arch
        else (str(chip_prof.arch) if chip_prof is not None else "")
    )
    is_blackwell = eff_arch.startswith(("sm_120", "sm_121"))

    gpu_idle_pct = float(trace.get("gpu_idle_pct") or 0.0)
    macro_idle_gap_count = int(trace.get("macro_idle_gap_count") or 0)
    active_burst_idle_pct = trace.get("active_burst_idle_pct")
    # Avoid false TIER 0 classification when whole-trace idle% is inflated solely by
    # macro (>= 100 ms) model-load or inter-request gaps while active GPU bursts are dense.
    use_active_burst_idle = bool(
        macro_idle_gap_count > 0
        and active_burst_idle_pct is not None
        and float(active_burst_idle_pct) < 25.0
    )
    eff_idle_pct = float(active_burst_idle_pct) if use_active_burst_idle else gpu_idle_pct
    host_sync_calls = int(trace.get("host_sync_calls") or 0)
    host_sync_us = float(trace.get("host_sync_us") or 0.0)
    eager_launches = int(trace.get("eager_launches") or 0)
    total_launches = max(1, int(trace.get("total_launches") or 1))
    gpu_busy_us = float(trace.get("gpu_busy_us") or 0.0)
    graph_share = trace.get("graph_kernel_share_pct")

    eff_launches_per_ms: float | None = (
        float(launches_per_ms)
        if launches_per_ms is not None
        else (
            float(trace["launches_per_ms"])
            if trace.get("launches_per_ms") is not None
            else (
                (float(total_launches) / (gpu_busy_us / 1000.0))
                if gpu_busy_us > 0.0
                else None
            )
        )
    )
    eff_pdl_count: int | None = (
        int(pdl_overlap_kernels_detected)
        if pdl_overlap_kernels_detected is not None
        else (
            int(trace["pdl_overlap_kernels_detected"])
            if trace.get("pdl_overlap_kernels_detected") is not None
            else None
        )
    )
    other_glue_share_pct = float(trace.get("other_glue_share_pct") or 0.0)
    other_glue_calls = int(trace.get("other_glue_calls") or 0)
    if isinstance(phase_breakdown, Mapping):
        by_ph = phase_breakdown.get("by_phase") if isinstance(phase_breakdown.get("by_phase"), Mapping) else {}
        other_b = by_ph.get("Other") if isinstance(by_ph.get("Other"), Mapping) else {}
        if other_b:
            other_glue_share_pct = float(other_b.get("share_pct") or 0.0)
            other_glue_calls = int(other_b.get("calls") or 0)

    k_name = str(top_kernel.get("short_name") or top_kernel.get("kernel") or "")
    k_calls = int(top_kernel.get("calls") or 0)
    k_avg_us = float(top_kernel.get("avg_us") or 0.0)
    k_graph_calls = int(top_kernel.get("graph_calls") or 0)
    k_regs = top_kernel.get("registers_per_thread")
    k_lmem = int(top_kernel.get("local_mem_per_thread") or 0)
    k_smem = int(top_kernel.get("shared_mem_bytes") or 0)
    k_grid = top_kernel.get("grid_ctas")
    k_share_pct = float(top_kernel.get("kernel_share_pct") or 0.0)
    k_total_ms = float(top_kernel.get("total_us") or (k_avg_us * k_calls)) / 1000.0
    ncu = top_kernel.get("ncu") if isinstance(top_kernel.get("ncu"), Mapping) else {}

    sol_bw = ncu.get("sol_bw_pct")
    sol_mem = ncu.get("sol_memory_pct")
    sol_cmp = ncu.get("sol_compute_pct")
    ach_occ = ncu.get("achieved_occupancy_pct")
    l2_hit = ncu.get("l2_hit_pct")
    est_bw = top_kernel.get("est_bw_pct")

    def _kernel_bw_pct(krec: Mapping[str, Any]) -> float | None:
        k_ncu = krec.get("ncu") if isinstance(krec.get("ncu"), Mapping) else {}
        for cand in (k_ncu.get("sol_bw_pct"), k_ncu.get("sol_memory_pct"), krec.get("est_bw_pct")):
            if cand is not None:
                return float(cand)
        return None

    eff_bw_pct = _kernel_bw_pct(top_kernel)
    roofline_stop_kernels: list[str] = []
    roofline_top_bw: float | None = None
    if eff_bw_pct is not None and eff_bw_pct >= 85.0:
        roofline_stop_kernels.append(k_name)
        roofline_top_bw = eff_bw_pct
    if top_kernels:
        for tk in list(top_kernels)[:2]:
            tk_name = str(tk.get("short_name") or tk.get("kernel") or "")
            if not tk_name or tk_name in roofline_stop_kernels:
                continue
            tk_bw = _kernel_bw_pct(tk)
            if tk_bw is not None and tk_bw >= 85.0 and (
                _RE_MEM_KERNEL_NAME.search(tk_name) or _RE_PHASE_MOE_LIN.search(tk_name)
            ):
                roofline_stop_kernels.append(tk_name)
                if roofline_top_bw is None:
                    roofline_top_bw = tk_bw
    roofline_stop = bool(roofline_stop_kernels)

    # Detect signals across tiers
    tier0_reasons: list[str] = []
    tier0_fusion_pdl_reasons: list[str] = []
    if eff_idle_pct >= 35.0 and (host_sync_calls >= 50 or (gpu_busy_us > 0 and host_sync_us >= 0.15 * gpu_busy_us)):
        tier0_reasons.append(
            f"{eff_idle_pct:.1f}% GPU idle bubble with {host_sync_calls:,} host sync calls ({host_sync_us / 1000.0:.1f} ms)"
        )
    if k_graph_calls == 0 and k_calls >= 200 and k_avg_us < 30.0:
        tier0_reasons.append(
            f"ungraphed micro-kernel loop ({k_calls:,} eager launches @ {k_avg_us:.1f} us/call)"
        )
    if k_graph_calls == 0 and k_calls >= 100 and k_grid is not None and int(k_grid) <= 4 and k_avg_us < 100.0:
        tier0_reasons.append(
            f"sequential tiny-grid M=1 loop ({k_calls:,} calls, grid={k_grid} CTAs)"
        )
    if (
        eager_launches >= 2000
        and (graph_share is None or float(graph_share) < 70.0)
        and eff_idle_pct >= 30.0
    ):
        tier0_reasons.append(
            f"{eager_launches:,}/{total_launches:,} launches eager (ungraphed)"
        )

    # Fix 1: Fragmented in-graph decode / launch-wall / zero-PDL / unfused-glue -> TIER_0 (LAUNCH / FUSION / PDL)
    if eff_launches_per_ms is not None and eff_launches_per_ms > HIGH_LAUNCH_DENSITY_THRESHOLD_PER_MS:
        msg = (
            f"fragmented launch density ({eff_launches_per_ms:.1f} launches/ms > "
            f"{HIGH_LAUNCH_DENSITY_THRESHOLD_PER_MS:.0f} launches/ms)"
        )
        tier0_reasons.append(msg)
        tier0_fusion_pdl_reasons.append(msg)
    if (
        is_blackwell
        and eff_pdl_count is not None
        and eff_pdl_count == 0
        and total_launches >= FRAGMENTED_DECODE_MIN_LAUNCHES
        and (repeated_layer_blocks_detected or k_calls >= REPEATED_LAYER_MIN_CALLS)
    ):
        msg = (
            f"zero Blackwell PDL overlap (pdl_overlap_kernels_detected=0 across "
            f"{total_launches:,} repeated-layer launches on {eff_arch})"
        )
        tier0_reasons.append(msg)
        tier0_fusion_pdl_reasons.append(msg)
    if (
        other_glue_share_pct >= FRAGMENTED_OTHER_GLUE_MIN_SHARE_PCT
        and other_glue_calls >= FRAGMENTED_DECODE_MIN_LAUNCHES
    ):
        msg = (
            f"unfused Other glue share {other_glue_share_pct:.1f}% (>= 10.0%) "
            f"across {other_glue_calls:,} micro-calls"
        )
        tier0_reasons.append(msg)
        tier0_fusion_pdl_reasons.append(msg)
    tier0_fusion_pdl = bool(tier0_fusion_pdl_reasons)

    # Fix 1: ROOFLINE_STOP non-veto guard on top-1/top-2 GEMV/MoE kernels
    roofline_override_reasons: list[str] = []
    if eff_launches_per_ms is not None and eff_launches_per_ms > HIGH_LAUNCH_DENSITY_THRESHOLD_PER_MS:
        roofline_override_reasons.append(f"launches_per_ms={eff_launches_per_ms:.1f} > 50.0")
    if other_glue_share_pct >= FRAGMENTED_OTHER_GLUE_MIN_SHARE_PCT:
        roofline_override_reasons.append(f"Other glue={other_glue_share_pct:.1f}% >= 10.0%")
    if is_blackwell and eff_pdl_count is not None and eff_pdl_count == 0:
        roofline_override_reasons.append(f"pdl_overlap_kernels_detected=0 on Blackwell ({eff_arch})")

    roofline_stop_overridden = bool(roofline_stop and roofline_override_reasons)
    roofline_stop_override_note: str | None = None
    if roofline_stop_overridden:
        roofline_stop_override_note = (
            f"ROOFLINE_STOP non-veto: {', '.join(roofline_stop_kernels)} hit >=85% BW, "
            f"but trace shows {', '.join(roofline_override_reasons)} -- do NOT veto "
            "megakernel fusion, Blackwell PDL overlap, drafter optimization, or prefill "
            "dequant-once+cuBLAS structural levers."
        )

    tier2_reasons: list[str] = []
    if k_lmem > 0:
        tier2_reasons.append(f"local-memory spills ({k_lmem} B/thread lmem)")
    if k_regs is not None and int(k_regs) >= 128:
        tier2_reasons.append(f"high register pressure ({int(k_regs)} regs/thread -> occupancy cliff)")
    if k_smem >= 65536:
        tier2_reasons.append(f"large SMEM footprint ({k_smem // 1024} KiB/CTA -> low active CTAs/SM)")
    underfill_thresh = sm_underfill_threshold(sm_count)
    if (
        k_grid is not None
        and 0 < int(k_grid) < underfill_thresh
        and (
            k_share_pct >= SM_UNDERFILL_MIN_SHARE_PCT
            or k_total_ms >= SM_UNDERFILL_MIN_TOTAL_MS
            or k_avg_us >= 40.0
        )
    ):
        tier2_reasons.append(
            f"{SM_UNDERFILL_CODE}: grid underfills GPU ({int(k_grid)} CTAs < 0.85 * {sm_count} SMs "
            f"= {underfill_thresh:.1f} -> add split-K / split-KV / wave-tiling)"
        )
    if sol_cmp is not None and float(sol_cmp) >= 65.0:
        tier2_reasons.append(f"compute-bound ({float(sol_cmp):.1f}% SM SOL)")
    if ach_occ is not None and float(ach_occ) < 35.0:
        tier2_reasons.append(f"low achieved occupancy ({float(ach_occ):.1f}%)")

    tier1_reasons: list[str] = []
    if (sol_bw is not None and float(sol_bw) >= 55.0) or (sol_mem is not None and float(sol_mem) >= 55.0):
        bw_val = float(sol_bw if sol_bw is not None else sol_mem)
        tier1_reasons.append(f"memory-bandwidth bound ({bw_val:.1f}% mem/BW SOL)")
    if l2_hit is not None and float(l2_hit) < 40.0:
        tier1_reasons.append(f"low L2 hit rate ({float(l2_hit):.1f}% on {l2_mib:.0f} MiB L2)")
    if _RE_FULL_VOCAB_NAME.search(k_name):
        tier1_reasons.append(
            f"vocab/screening streaming kernel `{k_name}` (use shortlist / L2-resident <= {l2_mib:.0f} MiB working set)"
        )
    elif _RE_MEM_KERNEL_NAME.search(k_name):
        tier1_reasons.append(
            f"memory/bandwidth-sensitive kernel `{k_name}` ({k_avg_us:.1f} us/call; L2={l2_mib:.0f} MiB)"
        )

    # Hierarchical priority decision: Tier 0 (including fusion/PDL launch-wall) > Tier 1/2 > Tier 3
    secondary_tier: str | None = None
    if tier0_reasons:
        primary_tier = TIER_0
        diagnosis = "; ".join(tier0_reasons[:3])
        if tier1_reasons or roofline_stop:
            secondary_tier = TIER_1
        elif tier2_reasons:
            secondary_tier = TIER_2
        if tier0_fusion_pdl:
            hint = (
                "Fragmented in-graph decode / launch-wall (TIER 0 LAUNCH / FUSION / PDL): "
                "apply megakernel fusion to repeated micro-kernels (sandwich / iHC / RMSNorm / epilogue) "
                "and enable Blackwell PDL overlap (`griddepcontrol.launch_dependents` / `pdl_wait`)."
            )
            if roofline_stop_override_note:
                hint += f" {roofline_stop_override_note}"
        else:
            hint = (
                f"Capture decode/step loop into a CUDA Graph and eliminate host sync barriers "
                f"(cudaStreamSynchronize), or batch repeated `{k_name}` launches; "
                f"then optimize `{k_name}` kernel body directly."
            )
    elif roofline_stop and k_lmem == 0:
        primary_tier = TIER_1
        bw_val = float(roofline_top_bw) if roofline_top_bw is not None else 85.0
        diagnosis = f"ROOFLINE_STOP: effective memory bandwidth {bw_val:.1f}% of peak (>=85%)"
        if tier2_reasons:
            secondary_tier = TIER_2
        hint = (
            f"ROOFLINE_STOP: `{roofline_stop_kernels[0]}` is at {bw_val:.1f}% of peak bandwidth (>=85%). "
            "Register-pressure / split-K rewrites will not beat the memory roofline; "
            "pivot to algorithmic, fusion, L2-retention, or lower-bit weight-repack levers."
        )
        if roofline_stop_override_note:
            hint += f" {roofline_stop_override_note}"
    elif k_lmem > 0 or (tier2_reasons and not (sol_bw is not None and float(sol_bw) >= 65.0)):
        primary_tier = TIER_2
        diagnosis = "; ".join(tier2_reasons[:2])
        if tier1_reasons:
            secondary_tier = TIER_1
        hint = (
            f"Rewrite `{k_name}` to eliminate local-memory spills / cut register pressure "
            f"(__launch_bounds__, smaller register tile) or increase split-K parallelism to saturate {sm_count} SMs."
        )
    elif tier1_reasons or top3_kernel_share_pct >= 50.0:
        primary_tier = TIER_1
        diagnosis = "; ".join(tier1_reasons[:2]) if tier1_reasons else (
            f"top kernel `{k_name}` dominates GPU time ({k_avg_us:.1f} us/call) -- inspect memory roofline & L2 reuse"
        )
        if tier2_reasons:
            secondary_tier = TIER_2
        if _RE_FULL_VOCAB_NAME.search(k_name):
            hint = (
                f"Rewrite `{k_name}` with quantized/shortlist pre-screening and L2-pinned weights "
                f"(<= {l2_mib:.0f} MiB); vectorize global loads to 128b/256b and tag cold streams L2::evict_first."
            )
        else:
            hint = (
                f"Rewrite `{k_name}` for memory/L2 roofline: vectorize loads (128b/256b), "
                f"tag streaming weights with L2::evict_first (keep hot tables <= {l2_mib:.0f} MiB in L2), "
                f"and replace any software fp16/bf16 bit-loops with native cvt/MMA."
            )
    else:
        primary_tier = TIER_3
        diagnosis = (
            f"No single kernel or sync/spill bottleneck dominates (top-3 share {top3_kernel_share_pct:.1f}%); "
            f"bounded parameter/config tuning is admissible."
        )
        hint = f"Profile `{k_name}` with NCU counters before tuning launch/tile knobs."

    stop_sweeping_knobs = bool(top3_kernel_share_pct > 50.0 or primary_tier in (TIER_0, TIER_1, TIER_2))
    stop_reason = (
        f"{top3_kernel_share_pct:.1f}% of GPU kernel time sits in <=3 kernels ({primary_tier}); "
        "STOP sweeping CLI flags/knobs and fix the #1 bottleneck directly."
        if top3_kernel_share_pct > 50.0
        else (
            f"#1 bottleneck is {primary_tier}; fix kernel/launch architecture before tuning flags."
            if primary_tier in (TIER_0, TIER_1, TIER_2)
            else None
        )
    )

    return {
        "tier": primary_tier,
        "secondary_tier": secondary_tier,
        "tier0_fusion_pdl": tier0_fusion_pdl,
        "tier0_fusion_pdl_reasons": tier0_fusion_pdl_reasons,
        "diagnosis": diagnosis,
        "rewrite_hint": hint,
        "roofline_stop": roofline_stop,
        "roofline_stop_kernels": roofline_stop_kernels,
        "roofline_stop_overridden": roofline_stop_overridden,
        "roofline_stop_override_reasons": roofline_override_reasons,
        "roofline_stop_override_note": roofline_stop_override_note,
        "stop_sweeping_knobs": stop_sweeping_knobs,
        "stop_sweeping_reason": stop_reason,
    }


def _build_compare_summary(
    cand: Mapping[str, Any],
    base: Mapping[str, Any],
) -> dict[str, Any]:
    """Diff candidate trace vs baseline trace by kernel short_name + launch/sync totals."""
    def _agg_by_short(tr: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        agg: dict[str, dict[str, Any]] = {}
        for k in tr.get("kernels") or []:
            sn = str(k.get("short_name") or k.get("kernel") or "")
            rec = agg.setdefault(sn, {"short_name": sn, "exclusive_us": 0.0, "calls": 0})
            rec["exclusive_us"] += float(k.get("exclusive_us") or 0.0)
            rec["calls"] += int(k.get("calls") or 0)
        return agg

    c_map = _agg_by_short(cand)
    b_map = _agg_by_short(base)
    all_names = set(c_map.keys()) | set(b_map.keys())
    deltas: list[dict[str, Any]] = []
    for sn in all_names:
        c_us = c_map.get(sn, {}).get("exclusive_us", 0.0)
        b_us = b_map.get(sn, {}).get("exclusive_us", 0.0)
        c_calls = c_map.get(sn, {}).get("calls", 0)
        b_calls = b_map.get(sn, {}).get("calls", 0)
        d_us = c_us - b_us
        deltas.append({
            "short_name": sn,
            "candidate_us": round(c_us, 2),
            "baseline_us": round(b_us, 2),
            "delta_us": round(d_us, 2),
            "delta_calls": c_calls - b_calls,
            "status": "new_in_candidate" if b_us == 0.0 else ("removed" if c_us == 0.0 else "changed"),
        })
    deltas.sort(key=lambda x: x["delta_us"], reverse=True)
    regressions = [d for d in deltas if d["delta_us"] > 0][:5]
    wins = sorted([d for d in deltas if d["delta_us"] < 0], key=lambda x: x["delta_us"])[:3]
    return {
        "baseline_path": base.get("input_path"),
        "delta_gpu_busy_us": round(float(cand.get("gpu_busy_us") or 0.0) - float(base.get("gpu_busy_us") or 0.0), 2),
        "delta_total_kernel_us": round(
            float(cand.get("total_kernel_time_us") or 0.0) - float(base.get("total_kernel_time_us") or 0.0), 2
        ),
        "delta_wall_span_us": round(float(cand.get("wall_span_us") or 0.0) - float(base.get("wall_span_us") or 0.0), 2),
        "delta_host_sync_calls": int(cand.get("host_sync_calls") or 0) - int(base.get("host_sync_calls") or 0),
        "delta_host_sync_ms": round(
            (float(cand.get("host_sync_us") or 0.0) - float(base.get("host_sync_us") or 0.0)) / 1000.0, 2
        ),
        "delta_eager_launches": int(cand.get("eager_launches") or 0) - int(base.get("eager_launches") or 0),
        "top_regressions": regressions,
        "top_wins": wins,
    }


def _group_kernels_by_base_symbol(kernels: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Merge C++ template instantiations sharing a base kernel symbol for accurate Amdahl ranking.

    For mangled CUTLASS/b12x kernels whose truncated prefixes collide, disambiguate by
    `(op_name, grid_ctas, shared_mem_bytes, avg_us, nvtx_op)` so distinct layers stay readable.
    """
    groups: dict[str, dict[str, Any]] = {}
    for k in kernels:
        raw_kernel = str(k.get("kernel") or "")
        raw_bname = str(k.get("base_name") or k.get("short_name") or raw_kernel).strip()
        is_cutlass_b12x = _is_mangled_cutlass_b12x(k)
        nvtx_op = str(k.get("nvtx_op") or k.get("nvtx_range") or "").strip() or None
        grid_ctas = k.get("grid_ctas")
        if grid_ctas is None and isinstance(k.get("grid"), (list, tuple)) and len(k["grid"]) >= 1:
            try:
                prod = 1
                for d in k["grid"]:
                    prod *= max(1, int(d))
                grid_ctas = prod
            except (TypeError, ValueError):
                grid_ctas = None
        smem_bytes = k.get("shared_mem_bytes")
        calls = int(k.get("calls") or 0)
        tot_u = float(k.get("total_us") or 0.0)
        avg_us = float(k.get("avg_us")) if k.get("avg_us") is not None else (tot_u / max(1, calls))

        if is_cutlass_b12x:
            op_name = (
                _extract_cutlass_b12x_short_op(raw_bname)
                or _extract_cutlass_b12x_short_op(raw_kernel)
                or _extract_cutlass_b12x_short_op(str(k.get("mangled_name") or ""))
                or raw_bname
            )
            label = _format_cutlass_distinct_label(
                op_name,
                grid_ctas=int(grid_ctas) if grid_ctas is not None else None,
                shared_mem_bytes=int(smem_bytes) if smem_bytes is not None else None,
                avg_us=avg_us,
                nvtx_op=nvtx_op,
            )
            gkey = f"{op_name}|g={grid_ctas}|sm={smem_bytes}|us={avg_us:.1f}|nvtx={nvtx_op or ''}"
            bname = op_name
            display_short = label
        else:
            bname = raw_bname
            gkey = bname or raw_kernel
            display_short = bname or str(k.get("short_name") or raw_kernel)

        crit_u = float(k.get("critical_path_us") if k.get("critical_path_us") is not None else (k.get("exclusive_us") or 0.0))
        excl_u = float(k.get("exclusive_us") or 0.0)
        wait_u = float(k.get("pdl_wait_us") or 0.0)
        g_calls = int(k.get("graph_calls") or 0)
        e_calls = int(k.get("eager_calls") or max(0, calls - g_calls))

        if gkey not in groups:
            entry = dict(k)
            entry["short_name"] = display_short
            entry["display_label"] = display_short
            entry["base_name"] = bname or display_short
            if nvtx_op is not None:
                entry["nvtx_op"] = nvtx_op
            if grid_ctas is not None:
                entry["grid_ctas"] = int(grid_ctas)
            entry["critical_path_us"] = crit_u
            entry["exclusive_us"] = excl_u
            entry["total_us"] = tot_u
            entry["pdl_wait_us"] = wait_u
            entry["calls"] = calls
            entry["graph_calls"] = g_calls
            entry["eager_calls"] = e_calls
            entry["instantiation_count"] = 1
            entry["instantiations"] = [raw_kernel or bname]
            entry["_dom_crit_us"] = crit_u
            groups[gkey] = entry
        else:
            g = groups[gkey]
            g["critical_path_us"] = float(g["critical_path_us"]) + crit_u
            g["exclusive_us"] = float(g["exclusive_us"]) + excl_u
            g["total_us"] = float(g["total_us"]) + tot_u
            g["pdl_wait_us"] = float(g["pdl_wait_us"]) + wait_u
            g["calls"] = int(g["calls"]) + calls
            g["graph_calls"] = int(g["graph_calls"]) + g_calls
            g["eager_calls"] = int(g["eager_calls"]) + e_calls
            g["instantiation_count"] = int(g["instantiation_count"]) + 1
            ksym = raw_kernel or bname
            if ksym not in g["instantiations"]:
                g["instantiations"].append(ksym)
            # Keep worst resource metrics across template instantiations
            if k.get("registers_per_thread") is not None:
                prev_r = g.get("registers_per_thread")
                g["registers_per_thread"] = max(int(prev_r), int(k["registers_per_thread"])) if prev_r is not None else int(k["registers_per_thread"])
            if k.get("shared_mem_bytes") is not None:
                prev_s = g.get("shared_mem_bytes")
                g["shared_mem_bytes"] = max(int(prev_s), int(k["shared_mem_bytes"])) if prev_s is not None else int(k["shared_mem_bytes"])
            g["local_mem_per_thread"] = max(int(g.get("local_mem_per_thread") or 0), int(k.get("local_mem_per_thread") or 0))
            g["local_mem_total"] = max(int(g.get("local_mem_total") or 0), int(k.get("local_mem_total") or 0))
            if crit_u > float(g["_dom_crit_us"]):
                g["_dom_crit_us"] = crit_u
                g["kernel"] = k.get("kernel") or g["kernel"]
                g["mangled_name"] = k.get("mangled_name") or g.get("mangled_name")
                g["demangled_name"] = k.get("demangled_name") or g.get("demangled_name")
                if k.get("grid") is not None:
                    g["grid"] = k["grid"]
                    g["block"] = k.get("block")
                    g["grid_ctas"] = k.get("grid_ctas")
                if k.get("ncu") is not None:
                    g["ncu"] = k["ncu"]

    merged: list[dict[str, Any]] = []
    for g in groups.values():
        g.pop("_dom_crit_us", None)
        calls = max(1, int(g.get("calls") or 0))
        tot_u = float(g["total_us"])
        crit_u = float(g["critical_path_us"])
        wait_u = float(g["pdl_wait_us"])
        pdl_pct = (wait_u / tot_u * 100.0) if tot_u > 0.0 else 0.0
        g["avg_us"] = round(tot_u / calls, 3)
        g["critical_avg_us"] = round(crit_u / calls, 3)
        g["pdl_overlap_pct"] = round(pdl_pct, 1)
        g["pdl_overlap_detected"] = bool(wait_u > 0.0 and pdl_pct >= 5.0)
        g["instantiations"] = g["instantiations"][:8]
        merged.append(g)
    return merged


_RE_PHASE_DRAFT = re.compile(
    r"(?:draft|spec_draft|eagle|mtp|proposal|speculate|dfly|dflash|prepared_logprobs|confidence_head)",
    re.IGNORECASE,
)
_RE_PHASE_VERIFY = re.compile(r"(?:verify|spec_ver|tree_ver|accept_tok|rejection_sample)", re.IGNORECASE)
_RE_PHASE_ROLLBACK = re.compile(r"(?:rollback|rewind|reject|commit_pos|kv_rewind|kv_rollback|revert)", re.IGNORECASE)
_RE_PHASE_ATTN = re.compile(r"(?:attn|attention|flash|gqa|mha|mqa|sdpa|kv_cache|rope|rotary|paged_attn|softmax)", re.IGNORECASE)
_RE_PHASE_MOE_LIN = re.compile(
    r"(?:moe|expert|router|topk|gemm|gemv|mmq|mmvq|linear|mlp|ffn|matmul|cublas|cutlass|"
    r"w1|w2|gate_proj|up_proj|down_proj|lm_head|vocab|quant|dequant|trellis|exl3)",
    re.IGNORECASE,
)


_RE_SW_DEQUANT_PREFILL_KERNEL = re.compile(
    r"(?:exl3_trellis_prefill"
    r"|(?:trellis|exl3|gptq|awq|gguf|q[2-8]_[0km]|q4|q6|dequant|unpack)[a-z0-9_]*prefill"
    r"|prefill[a-z0-9_]*(?:trellis|exl3|gptq|awq|gguf|q[2-8]_[0km]|q4|q6|dequant|unpack)"
    r"|hy41_moe_tc"
    r"|(?:moe|expert)[a-z0-9_]*_tc(?:_|[0-9]|$)[a-z0-9_]*(?:stage[12]|m(?:16|32|64|128|256)|fused|k[2-8])"
    r"|(?:trellis|exl3|q4|q6|dequant)[a-z0-9_]*(?:moe_tc|gemm_tc|tc_m(?:16|32|64|128|256)))",
    re.IGNORECASE,
)
_RE_PREFILL_COMPUTE_KERNEL = re.compile(
    r"(?:prefill|moe|gemm|wgemm|matmul|cutlass|cublas|trellis)",
    re.IGNORECASE,
)

SESSION_STATE_SCHEMA = "cuda-xray-session-state/1"


def _classify_kernel_phase(
    k: Mapping[str, Any],
    *,
    drafter_pattern: re.Pattern[str] | None = None,
) -> str:
    """Classify a kernel into a generic, engine-agnostic execution phase bucket."""
    nvtx_tag = str(k.get("nvtx_phase") or k.get("nvtx_range") or "")
    text = f"{nvtx_tag} {k.get('short_name') or ''} {k.get('base_name') or ''} {k.get('kernel') or ''}"
    draft_re = drafter_pattern if drafter_pattern is not None else _RE_PHASE_DRAFT
    if _RE_PHASE_ROLLBACK.search(text):
        return "Rollback"
    if draft_re.search(text):
        return "Draft"
    if _RE_PHASE_VERIFY.search(text):
        return "Verify"
    if _RE_PHASE_ATTN.search(text):
        return "Attention"
    if _RE_PHASE_MOE_LIN.search(text):
        return "MoE-Linear"
    return "Other"


def _build_phase_breakdown(
    kernels: Sequence[Mapping[str, Any]],
    trace: Mapping[str, Any],
    *,
    drafter_pattern: re.Pattern[str] | None = None,
    graph_drafter_phase: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute generic engine / speculative-decoding phase breakdown across critical-path + host gap."""
    bucket_order = ("Draft", "Verify", "Rollback", "Attention", "MoE-Linear", "Other", "Host-Gap")
    buckets: dict[str, dict[str, Any]] = {
        b: {"phase": b, "time_ms": 0.0, "share_pct": 0.0, "kernels": 0, "calls": 0}
        for b in bucket_order
    }
    total_k_us = 0.0
    for k in kernels:
        crit_us = float(k.get("critical_path_us") if k.get("critical_path_us") is not None else (k.get("exclusive_us") or 0.0))
        if crit_us <= 0.0:
            continue
        ph = _classify_kernel_phase(k, drafter_pattern=drafter_pattern)
        b = buckets[ph]
        b["time_ms"] += crit_us / 1000.0
        b["kernels"] += 1
        b["calls"] += int(k.get("calls") or 0)
        total_k_us += crit_us

    # Reallocate packed CUDA-graph drafter kernels from non-Draft buckets into Draft (no double-counting)
    if isinstance(graph_drafter_phase, Mapping) and graph_drafter_phase.get("detected"):
        realloc_us = graph_drafter_phase.get("reallocated_us_by_phase") or {}
        realloc_calls = graph_drafter_phase.get("reallocated_calls_by_phase") or {}
        moved_ms = 0.0
        moved_calls = 0
        for src_phase, us_val in realloc_us.items():
            if src_phase in buckets and src_phase not in ("Draft", "Host-Gap"):
                avail_ms = max(0.0, float(buckets[src_phase]["time_ms"]))
                take_ms = min(avail_ms, float(us_val or 0.0) / 1000.0)
                buckets[src_phase]["time_ms"] = max(0.0, avail_ms - take_ms)
                moved_ms += take_ms
                c_take = min(int(buckets[src_phase]["calls"]), int(realloc_calls.get(src_phase) or 0))
                buckets[src_phase]["calls"] = max(0, int(buckets[src_phase]["calls"]) - c_take)
                moved_calls += c_take
        if moved_ms > 0.0:
            buckets["Draft"]["time_ms"] += moved_ms
            buckets["Draft"]["calls"] += moved_calls
            if buckets["Draft"]["kernels"] == 0:
                buckets["Draft"]["kernels"] = max(1, len(graph_drafter_phase.get("marker_kernels") or []))

    host_gap_us = max(0.0, float(trace.get("gpu_idle_us") or 0.0))
    if host_gap_us > 0.0:
        buckets["Host-Gap"]["time_ms"] = host_gap_us / 1000.0
        buckets["Host-Gap"]["calls"] = int(trace.get("host_sync_calls") or 0)

    denom_ms = (total_k_us + host_gap_us) / 1000.0
    phases_out: list[dict[str, Any]] = []
    for name in bucket_order:
        b = buckets[name]
        b["time_ms"] = round(b["time_ms"], 2)
        b["share_pct"] = round((b["time_ms"] / denom_ms * 100.0) if denom_ms > 0.0 else 0.0, 1)
        if b["time_ms"] > 0.0:
            phases_out.append(b)
    phases_out.sort(key=lambda x: x["time_ms"], reverse=True)
    return {
        "total_ms": round(denom_ms, 2),
        "phases": phases_out,
        "by_phase": {name: buckets[name] for name in bucket_order if buckets[name]["time_ms"] > 0.0},
    }


def _load_session_state(state_file: str | Path | None) -> dict[str, Any]:
    """Load optional stateful coach session JSON (`.cuda-xray/session_state.json`)."""
    default_state: dict[str, Any] = {
        "schema": SESSION_STATE_SCHEMA,
        "attempted_kernels": {},
        "attempted_toggles": [],
        "graduated_kernels": [],
        "checked_kernels": {},
        "salvage_candidates": [],
        "control_variance_events": [],
    }
    if state_file is None:
        return default_state
    sp = Path(state_file)
    if not sp.is_file():
        return default_state
    try:
        raw = json.loads(sp.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            out = dict(default_state)
            out.update(raw)
            if not isinstance(out.get("attempted_kernels"), dict):
                out["attempted_kernels"] = {}
            if not isinstance(out.get("attempted_toggles"), list):
                out["attempted_toggles"] = []
            if not isinstance(out.get("graduated_kernels"), list):
                out["graduated_kernels"] = []
            if not isinstance(out.get("checked_kernels"), dict):
                out["checked_kernels"] = {}
            if not isinstance(out.get("salvage_candidates"), list):
                out["salvage_candidates"] = []
            if not isinstance(out.get("control_variance_events"), list):
                out["control_variance_events"] = []
            return out
    except (OSError, ValueError):
        pass
    return default_state


def _save_session_state(state_file: str | Path | None, state: Mapping[str, Any]) -> None:
    if state_file is None:
        return
    try:
        sp = Path(state_file)
        sp.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(state)
        payload["schema"] = SESSION_STATE_SCHEMA
        sp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def compute_max_e2e_gain_2x_pct(kernel_share_pct: float) -> float:
    """Compute exact Amdahl E2E speedup ceiling (%) for a 2x kernel speedup.

    Formula: `100.0 * (1.0 / (1.0 - 0.5 * share) - 1.0)` with `share` clamped to `[0.0, 1.0]`.
    """
    share = max(0.0, min(1.0, float(kernel_share_pct) / 100.0))
    return 100.0 * (1.0 / (1.0 - 0.5 * share) - 1.0)


def _dedupe_op_tags(ops: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in ops:
        tok = str(raw or "").strip().lower()
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _infer_structural_ops_from_kernels(
    kernels: Sequence[Mapping[str, Any]],
    *,
    include_pdl: bool = False,
    include_cuda_graph: bool = False,
) -> list[str]:
    ops: list[str] = ["megakernel", "fusion"]
    if include_pdl:
        ops.append("pdl")
    if include_cuda_graph:
        ops.append("cuda_graph")
    blob = " ".join(
        f"{k.get('short_name', '')} {k.get('base_name', '')} {k.get('kernel', '')}"
        for k in kernels[:12]
    ).lower()
    checks: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("rmsnorm", ("rmsnorm", "rms_norm", "layernorm", "norm")),
        ("moe", ("moe", "expert", "router")),
        ("gemv", ("gemv", "mmvq", "lm_head")),
        ("gemm", ("gemm", "wgemm", "matmul", "cutlass")),
        ("flashmla", ("mla", "flashmla")),
        ("gqa", ("gqa", "attn", "attention", "flash")),
        ("ihc", ("ihc", "hc_fused")),
        ("sandwich", ("sandwich", "oproj")),
        ("swiglu", ("swiglu", "silu", "fwht")),
        ("exl3", ("exl3", "trellis")),
        ("nvfp4", ("nvfp4", "fp4")),
        ("mxfp8", ("mxfp8", "fp8")),
        ("speculative", ("draft", "verify", "spec", "dflash", "dfly2")),
        ("pcie_offload", ("pcie", "offload", "uva", "engram")),
    )
    for tag, needles in checks:
        if any(n in blob for n in needles):
            ops.append(tag)
    return _dedupe_op_tags(ops)


def _detect_mega_fusion_opportunities(
    kernels: Sequence[Mapping[str, Any]],
    trace: Mapping[str, Any],
    *,
    norm_arch: str,
    pdl_overlap_kernels_detected: int,
    denom_kernel_us: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Detect high launch density (>50 launches/ms) or zero PDL overlap across repeated layer blocks."""
    gpu_busy_us = float(trace.get("gpu_busy_us") or 0.0)
    wall_span_us = float(trace.get("wall_span_us") or 0.0)
    active_us = gpu_busy_us if gpu_busy_us > 0.0 else (denom_kernel_us if denom_kernel_us > 0.0 else wall_span_us)
    active_ms = active_us / 1000.0
    total_launches = int(trace.get("total_launches") or sum(int(k.get("calls") or 0) for k in kernels))
    launches_per_ms = round((total_launches / active_ms) if active_ms > 0.0 else 0.0, 2)

    repeated_kernels = [
        k for k in kernels if int(k.get("calls") or 0) >= REPEATED_LAYER_MIN_CALLS
    ]
    repeated_layer_blocks_detected = bool(len(repeated_kernels) >= REPEATED_LAYER_MIN_KERNELS)

    high_launch_density = bool(launches_per_ms > HIGH_LAUNCH_DENSITY_THRESHOLD_PER_MS)
    zero_pdl_repeated_layers = bool(
        int(pdl_overlap_kernels_detected) == 0 and repeated_layer_blocks_detected
    )

    triggers: list[str] = []
    if high_launch_density:
        triggers.append("high_launch_density")
    if zero_pdl_repeated_layers:
        triggers.append("zero_pdl_repeated_layers")

    candidates: list[dict[str, Any]] = []
    if triggers:
        ref_kernels = repeated_kernels or list(kernels)
        inferred_ops = _infer_structural_ops_from_kernels(
            ref_kernels,
            include_pdl=zero_pdl_repeated_layers,
            include_cuda_graph=high_launch_density,
        )

        reason_bits: list[str] = []
        if high_launch_density:
            reason_bits.append(
                f"high launch density ({launches_per_ms:.1f} launches/ms > {HIGH_LAUNCH_DENSITY_THRESHOLD_PER_MS:.0f} launches/ms)"
            )
        if zero_pdl_repeated_layers:
            reason_bits.append(
                f"pdl_overlap_kernels_detected == 0 across {len(repeated_kernels)} repeated layer-block kernels"
            )
        rec_text = (
            f"{MEGA_FUSION_CODE}: " + " and ".join(reason_bits) + ". "
            "Fuse consecutive short layer ops into megakernels (sandwich / iHC / norm+epilogue) "
            "or enable Blackwell PDL overlap (`griddepcontrol.launch_dependents` / `pdl_wait`) "
            "before micro-tuning individual kernels."
        )
        candidates.append({
            "code": MEGA_FUSION_CODE,
            "triggers": triggers,
            "launches_per_ms": launches_per_ms,
            "pdl_overlap_kernels_detected": int(pdl_overlap_kernels_detected),
            "repeated_layer_blocks_detected": repeated_layer_blocks_detected,
            "repeated_layer_kernels": [str(k.get("short_name") or k.get("kernel") or "") for k in repeated_kernels[:8]],
            "inferred_ops": inferred_ops,
            "recommendation": rec_text,
        })

    detector = {
        "triggered": bool(candidates),
        "code": MEGA_FUSION_CODE if candidates else None,
        "launches_per_ms": launches_per_ms,
        "launch_density_threshold_per_ms": HIGH_LAUNCH_DENSITY_THRESHOLD_PER_MS,
        "pdl_overlap_kernels_detected": int(pdl_overlap_kernels_detected),
        "repeated_layer_blocks_detected": repeated_layer_blocks_detected,
        "repeated_layer_kernel_count": len(repeated_kernels),
        "triggers": triggers,
        "candidate_count": len(candidates),
    }
    return detector, candidates


def _detect_prefill_dequant_cublas(
    kernels: Sequence[Mapping[str, Any]],
    *,
    denom_kernel_us: float,
    chip_prof: ChipProfile | None,
    norm_arch: str,
    sm_count: int | None = None,
    clock_ghz: float | None = None,
    prefill_mode: bool = False,
    prefill_tokens: int | None = None,
    active_params_b: float | None = None,
) -> dict[str, Any]:
    """Detect software-dequant-in-MMA-loop dense/MoE prefill kernels and low prefill TC SOL (<30%)."""
    flagged: list[dict[str, Any]] = []
    combined_us = 0.0
    low_ncu_tc_kernels: list[str] = []

    for k in kernels:
        sname = str(k.get("short_name") or k.get("kernel") or "")
        bname = str(k.get("base_name") or "")
        kraw = str(k.get("kernel") or "")
        ident = f"{sname} {bname} {kraw}"
        crit_us = float(
            k.get("critical_path_us")
            if k.get("critical_path_us") is not None
            else (k.get("exclusive_us") or k.get("total_us") or 0.0)
        )
        share_pct = (crit_us / denom_kernel_us * 100.0) if denom_kernel_us > 0.0 else 0.0
        low_ident = ident.lower()
        is_gemv_only = "gemv" in low_ident and "prefill" not in low_ident
        sw_dequant_hit = bool(_RE_SW_DEQUANT_PREFILL_KERNEL.search(ident) and not is_gemv_only)
        ncu = k.get("ncu") if isinstance(k.get("ncu"), Mapping) else {}
        ncu_cmp = ncu.get("sol_compute_pct")
        ncu_low_tc = bool(
            prefill_mode
            and ncu_cmp is not None
            and float(ncu_cmp) < PREFILL_LOW_TC_SOL_THRESHOLD_PCT
            and _RE_PREFILL_COMPUTE_KERNEL.search(ident)
            and not is_gemv_only
        )
        if ncu_low_tc:
            low_ncu_tc_kernels.append(sname)
        if sw_dequant_hit or ncu_low_tc:
            combined_us += crit_us
            flagged.append({
                "short_name": sname,
                "calls": int(k.get("calls") or 0),
                "time_ms": round(crit_us / 1000.0, 2),
                "share_pct": round(share_pct, 2),
                "contains_tc_tag": "_tc" in low_ident,
                "reason": (
                    "software_dequant_in_mma_loop_prefill"
                    if sw_dequant_hit
                    else f"low_ncu_compute_sol ({float(ncu_cmp):.1f}% < 30.0%)"
                ),
            })

    flagged.sort(key=lambda x: x["time_ms"], reverse=True)
    combined_ms = round(combined_us / 1000.0, 2)
    combined_share_pct = round((combined_us / denom_kernel_us * 100.0) if denom_kernel_us > 0.0 else 0.0, 2)

    peak_tc_tflops = estimate_peak_tc_bf16_tflops(
        chip=chip_prof,
        arch=norm_arch,
        sm_count=sm_count,
        clock_ghz=clock_ghz,
    )
    achieved_tflops: float | None = None
    effective_tc_sol_pct: float | None = None
    prefill_tok_per_s: float | None = None
    prefill_s = denom_kernel_us / 1e6 if denom_kernel_us > 0.0 else 0.0
    if prefill_tokens is not None and int(prefill_tokens) > 0 and prefill_s > 0.0:
        prefill_tok_per_s = round(float(prefill_tokens) / prefill_s, 1)
        if active_params_b is not None and float(active_params_b) > 0.0:
            total_flops = 2.0 * float(prefill_tokens) * float(active_params_b) * 1e9
            achieved_tflops = round((total_flops / prefill_s) / 1e12, 2)
            if peak_tc_tflops is not None and peak_tc_tflops > 0.0:
                effective_tc_sol_pct = round((achieved_tflops / peak_tc_tflops) * 100.0, 2)

    low_tc_sol_triggered = bool(
        effective_tc_sol_pct is not None and effective_tc_sol_pct < PREFILL_LOW_TC_SOL_THRESHOLD_PCT
    )
    triggers: list[str] = []
    if any(f["reason"] == "software_dequant_in_mma_loop_prefill" for f in flagged):
        triggers.append("sw_dequant_in_mma_loop_prefill")
    if low_tc_sol_triggered:
        triggers.append("low_prefill_tc_sol")
    if low_ncu_tc_kernels:
        triggers.append("low_ncu_prefill_tc_sol")

    triggered = bool(triggers)
    recommendation: str | None = None
    if triggered:
        sol_note = (
            f" (effective prefill TC SOL {effective_tc_sol_pct:.1f}% < 30.0%, "
            f"{achieved_tflops:.1f}/{peak_tc_tflops:.1f} TFLOPS)"
            if (effective_tc_sol_pct is not None and achieved_tflops is not None and peak_tc_tflops is not None)
            else ""
        )
        recommendation = (
            f"{PREFILL_DEQUANT_ONCE_CODE}: {len(flagged)} prefill kernel(s) ({combined_ms:.2f} ms, "
            f"{combined_share_pct:.1f}% GPU time){sol_note}. "
            "Replace software-dequant-in-MMA-loop kernels (even those tagged `_tc_`) with "
            "bulk dequant-once to BF16/FP8 + native cuBLASLt/CUTLASS TC GEMM."
        )

    return {
        "triggered": triggered,
        "code": PREFILL_DEQUANT_ONCE_CODE if triggered else None,
        "triggers": triggers,
        "prefill_mode": bool(prefill_mode),
        "prefill_tokens": int(prefill_tokens) if prefill_tokens is not None else None,
        "active_params_b": float(active_params_b) if active_params_b is not None else None,
        "prefill_tok_per_s": prefill_tok_per_s,
        "achieved_tflops": achieved_tflops,
        "peak_tc_tflops": peak_tc_tflops,
        "effective_tc_sol_pct": effective_tc_sol_pct,
        "tc_sol_threshold_pct": PREFILL_LOW_TC_SOL_THRESHOLD_PCT,
        "combined_ms": combined_ms,
        "combined_share_pct": combined_share_pct,
        "flagged_count": len(flagged),
        "flagged_kernels": flagged[:10],
        "recommendation": recommendation,
    }


def _detect_sm_underfill(
    kernels: Sequence[dict[str, Any]],
    *,
    sm_count: int,
    denom_kernel_us: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Detect kernels with 0 < grid_ctas < 0.85 * sm_count taking >=5% GPU share OR >=10 ms total."""
    thresh_ctas = sm_underfill_threshold(sm_count)
    findings: list[dict[str, Any]] = []
    for k in kernels:
        g_ctas = k.get("grid_ctas")
        if g_ctas is None:
            k["sm_underfill"] = False
            continue
        g_int = int(g_ctas)
        crit_us = float(
            k.get("critical_path_us")
            if k.get("critical_path_us") is not None
            else (k.get("exclusive_us") or k.get("total_us") or 0.0)
        )
        total_ms = float(k.get("total_us") or crit_us) / 1000.0
        crit_ms = crit_us / 1000.0
        share_pct = (crit_us / denom_kernel_us * 100.0) if denom_kernel_us > 0.0 else 0.0
        is_heavy = bool(
            share_pct >= SM_UNDERFILL_MIN_SHARE_PCT
            or total_ms >= SM_UNDERFILL_MIN_TOTAL_MS
            or crit_ms >= SM_UNDERFILL_MIN_TOTAL_MS
        )
        if 0 < g_int < thresh_ctas and is_heavy:
            fill_pct = round((g_int / max(1, sm_count)) * 100.0, 1)
            k["sm_underfill"] = True
            sname = str(k.get("short_name") or k.get("kernel") or "")
            findings.append({
                "code": SM_UNDERFILL_CODE,
                "short_name": sname,
                "grid_ctas": g_int,
                "sm_count": int(sm_count),
                "threshold_ctas": round(thresh_ctas, 1),
                "sm_fill_pct": fill_pct,
                "kernel_share_pct": round(share_pct, 2),
                "total_ms": round(max(total_ms, crit_ms), 2),
                "calls": int(k.get("calls") or 0),
                "recommendation": (
                    f"{SM_UNDERFILL_CODE}: `{sname}` launches {g_int} CTAs on {sm_count} SMs "
                    f"({fill_pct:.1f}% fill < 85.0% threshold = {thresh_ctas:.1f} CTAs) for "
                    f"{share_pct:.1f}% share / {max(total_ms, crit_ms):.2f} ms -- "
                    "add split-KV / split-K / wave-tiling to saturate all SMs."
                ),
            })
        else:
            k["sm_underfill"] = False

    findings.sort(key=lambda x: (x["total_ms"], x["kernel_share_pct"]), reverse=True)
    detector = {
        "triggered": bool(findings),
        "code": SM_UNDERFILL_CODE if findings else None,
        "sm_count": int(sm_count),
        "threshold_ratio": SM_UNDERFILL_RATIO,
        "threshold_ctas": round(thresh_ctas, 1),
        "min_share_pct": SM_UNDERFILL_MIN_SHARE_PCT,
        "min_total_ms": SM_UNDERFILL_MIN_TOTAL_MS,
        "finding_count": len(findings),
        "findings": findings[:10],
    }
    return detector, findings[:10]


def _build_drafter_audit(
    kernels: Sequence[Mapping[str, Any]],
    *,
    phase_breakdown: Mapping[str, Any],
    graph_drafter_phase: Mapping[str, Any] | None,
    norm_arch: str,
    denom_kernel_us: float,
    drafter_regex: str | None = None,
    drafter_bpw: float | None = None,
    drafter_launches: int | None = None,
) -> dict[str, Any]:
    """Emit structured DRAFTER_AUDIT block flagging unfused (>50 launches) or oversized (>4 bpw / >=8% share) drafters."""
    draft_pat = _compile_drafter_pattern(drafter_regex)
    regex_matched_kernels: list[str] = []
    regex_draft_calls = 0
    regex_draft_us = 0.0
    for k in kernels:
        text = f"{k.get('short_name') or ''} {k.get('base_name') or ''} {k.get('kernel') or ''}"
        if draft_pat.search(text):
            regex_matched_kernels.append(str(k.get("short_name") or k.get("kernel") or ""))
            regex_draft_calls += int(k.get("calls") or 0)
            regex_draft_us += float(
                k.get("critical_path_us")
                if k.get("critical_path_us") is not None
                else (k.get("exclusive_us") or k.get("total_us") or 0.0)
            )

    by_phase = phase_breakdown.get("by_phase") if isinstance(phase_breakdown.get("by_phase"), Mapping) else {}
    draft_bucket = by_phase.get("Draft") if isinstance(by_phase.get("Draft"), Mapping) else {}
    packed_detected = bool(isinstance(graph_drafter_phase, Mapping) and graph_drafter_phase.get("detected"))

    if packed_detected and isinstance(graph_drafter_phase, Mapping):
        attribution_method = "cuda_graph_phase_parse"
        draft_time_ms = round(float(draft_bucket.get("time_ms") or (float(graph_drafter_phase.get("total_draft_us") or 0.0) / 1000.0)), 2)
        measured_per_step = int(graph_drafter_phase.get("draft_launches_per_step") or 0)
        draft_total_launches = int(graph_drafter_phase.get("total_draft_launches") or regex_draft_calls)
        packed_graph_launches = int(graph_drafter_phase.get("packed_graph_launches") or 0)
        marker_kernels = list(graph_drafter_phase.get("marker_kernels") or regex_matched_kernels[:8])
    elif regex_matched_kernels:
        attribution_method = "kernel_regex"
        draft_time_ms = round(float(draft_bucket.get("time_ms") or (regex_draft_us / 1000.0)), 2)
        measured_per_step = regex_draft_calls
        draft_total_launches = regex_draft_calls
        packed_graph_launches = 0
        marker_kernels = regex_matched_kernels[:8]
    elif drafter_bpw is not None or drafter_launches is not None or drafter_regex is not None:
        attribution_method = "cli_override"
        draft_time_ms = round(float(draft_bucket.get("time_ms") or 0.0), 2)
        measured_per_step = 0
        draft_total_launches = 0
        packed_graph_launches = 0
        marker_kernels = []
    else:
        attribution_method = "none"
        draft_time_ms = 0.0
        measured_per_step = 0
        draft_total_launches = 0
        packed_graph_launches = 0
        marker_kernels = []

    eff_draft_launches = int(drafter_launches) if drafter_launches is not None else int(measured_per_step)
    denom_ms = denom_kernel_us / 1000.0 if denom_kernel_us > 0.0 else 0.0
    draft_share_pct = round(
        float(draft_bucket.get("share_pct"))
        if draft_bucket.get("share_pct") is not None and float(draft_bucket.get("time_ms") or 0.0) > 0.0
        else ((draft_time_ms / denom_ms * 100.0) if denom_ms > 0.0 else 0.0),
        2,
    )

    unfused_drafter = bool(eff_draft_launches > DRAFTER_UNFUSED_LAUNCH_THRESHOLD)
    oversized_bpw = bool(drafter_bpw is not None and float(drafter_bpw) > DRAFTER_OVERSIZED_BPW_THRESHOLD)
    oversized_share = bool(draft_share_pct >= DRAFTER_OVERSIZED_SHARE_PCT)
    oversized_drafter = bool(oversized_bpw or oversized_share)
    detected = bool(
        attribution_method != "none"
        or unfused_drafter
        or oversized_drafter
    )

    flags: list[str] = []
    recommendations: list[str] = []

    if unfused_drafter:
        flags.append("UNFUSED_DRAFTER")
        recommendations.append(
            f"Unfused drafter ({eff_draft_launches} launches > {DRAFTER_UNFUSED_LAUNCH_THRESHOLD}): "
            "fuse drafter layer ops into megakernels and bundle repeated short kernels into fewer CUDA launches."
        )
    if oversized_drafter:
        flags.append("OVERSIZED_DRAFTER")
        size_reasons: list[str] = []
        if oversized_bpw and drafter_bpw is not None:
            size_reasons.append(f"drafter_bpw={float(drafter_bpw):.2f} > {DRAFTER_OVERSIZED_BPW_THRESHOLD:.1f}")
        if oversized_share:
            size_reasons.append(f"draft_share_pct={draft_share_pct:.1f}% >= {DRAFTER_OVERSIZED_SHARE_PCT:.1f}%")
        recommendations.append(
            f"Oversized drafter ({', '.join(size_reasons)}): test 3.0-4.0 bpw / FP4 drafter weights "
            "and draft-only LM head shortlist M1 to cut drafter latency."
        )

    return {
        "detected": detected,
        "code": DRAFTER_AUDIT_CODE if detected else None,
        "attribution_method": attribution_method,
        "draft_time_ms": draft_time_ms,
        "draft_share_pct": draft_share_pct,
        "draft_launches": eff_draft_launches,
        "draft_total_launches": draft_total_launches,
        "packed_graph_launches": packed_graph_launches,
        "drafter_bpw": float(drafter_bpw) if drafter_bpw is not None else None,
        "drafter_regex": drafter_regex,
        "marker_kernels": marker_kernels,
        "unfused_drafter": unfused_drafter,
        "oversized_drafter": oversized_drafter,
        "flags": flags,
        "recommendations": recommendations,
    }


def _apply_soft_roi_rotation(
    ranked: Sequence[dict[str, Any]],
    *,
    chip_prof: ChipProfile | None,
    session_state: Mapping[str, Any],
    active_bytes_gb: float | None = None,
    denom_kernel_us: float = 0.0,
) -> list[dict[str, Any]]:
    """Apply soft diminishing-returns ROI priority rotation (NO hard 85% BW stop veto!).

    Ranks kernels by `expected_roi = share_pct * headroom_weight`:
      - `<2.5%` share -> `PRIORITY: LOW_SHARE_ROTATE` (using the available Amdahl denominator)
      - `>=85%` estimated chip memory BW -> `PRIORITY: ROOF_PRESSURE_ROTATE` (demoted below
        higher-headroom kernels, NEVER hard-blocked; advises algorithmic/fusion/L2/repack angles)
      - Already attempted >=2 times or graduated in session state -> `PRIORITY: ATTEMPTED_ROTATE`
      - Otherwise -> `PRIORITY: HIGH`
    """
    attempted_map = session_state.get("attempted_kernels") or {}
    graduated_set = {str(x) for x in (session_state.get("graduated_kernels") or [])}
    raw_bw = getattr(chip_prof, "peak_dram_bw_gbs", None) if chip_prof is not None else None
    chip_bw_gbs = float(raw_bw) if (raw_bw is not None and float(raw_bw) > 0.0) else None

    # Optional analytical whole-step BW estimate when `--active-bytes-gb` is supplied
    step_bw_pct: float | None = None
    if active_bytes_gb is not None and float(active_bytes_gb) > 0.0 and chip_bw_gbs and denom_kernel_us > 0.0:
        eff_gbs = float(active_bytes_gb) / (denom_kernel_us / 1e6)
        step_bw_pct = min(100.0, eff_gbs / chip_bw_gbs * 100.0)

    roi_items: list[dict[str, Any]] = []
    for k in ranked:
        app_share = k.get("app_e2e_share_pct")
        share_pct = app_share if app_share is not None else float(k.get("kernel_share_pct") or 0.0)
        scope = "E2E" if app_share is not None else "GPU kernel time"
        ncu = k.get("ncu") if isinstance(k.get("ncu"), Mapping) else {}
        est_bw_pct: float | None = None
        if ncu.get("sol_bw_pct") is not None:
            est_bw_pct = float(ncu["sol_bw_pct"])
        elif ncu.get("sol_memory_pct") is not None:
            est_bw_pct = float(ncu["sol_memory_pct"])
        elif k.get("est_bw_pct") is not None:
            est_bw_pct = float(k["est_bw_pct"])
        elif step_bw_pct is not None and _RE_MEM_KERNEL_NAME.search(str(k.get("short_name") or "")):
            est_bw_pct = round(step_bw_pct, 1)

        k_id_candidates = (str(k.get("base_name") or ""), str(k.get("short_name") or ""), str(k.get("kernel") or ""))
        att_info = None
        for cid in k_id_candidates:
            if cid and cid in attempted_map:
                att_info = attempted_map[cid]
                break
        att_count = int(att_info.get("attempts", 0)) if isinstance(att_info, Mapping) else (int(att_info) if isinstance(att_info, int) else 0)
        att_status = str(att_info.get("status") or "") if isinstance(att_info, Mapping) else ""
        is_graduated = any(cid in graduated_set for cid in k_id_candidates if cid)

        # Use full precision for the decision. Round only the public display values.
        gain = compute_max_e2e_gain_2x_pct(share_pct)
        k["max_kernel_gain_2x_pct"] = round(compute_max_e2e_gain_2x_pct(k["kernel_share_pct"]), 4)
        k["kernel_share_pct"] = round(k["kernel_share_pct"], 2)
        amdahl_skip_micro = gain < AMDAHL_SKIP_MICRO_THRESHOLD_PCT
        amdahl_tag = AMDAHL_SKIP_MICRO_TAG if amdahl_skip_micro else None
        amdahl_advice = (
            (
                f"{AMDAHL_SKIP_MICRO_TAG}: {share_pct:.2f}% share -> 2x kernel speedup yields "
                f"<= +{gain:.2f}% {scope} (< {AMDAHL_SKIP_MICRO_THRESHOLD_PCT:.1f}% gate). "
                "Do not waste a GPU optimization run on this micro-kernel; pivot to structural levers "
                "(megakernel fusion, PDL overlap, speculative tau / hybrid suffix drafter, or PCIe offload staging)."
            )
            if amdahl_skip_micro
            else None
        )

        if share_pct < 2.5:
            priority_tag = "PRIORITY: LOW_SHARE_ROTATE"
            headroom_w = 0.25
            roi_note = f"{share_pct:.1f}% share -> 2x speedup yields <= +{gain:.1f}% {scope}"
            angle_hint = "Rotate to higher-share kernels first unless fusing into an adjacent heavy op."
        elif est_bw_pct is not None and est_bw_pct >= 85.0:
            priority_tag = "PRIORITY: ROOF_PRESSURE_ROTATE"
            headroom_w = 0.35
            roi_note = (
                f"Estimated {est_bw_pct:.1f}% of chip memory BW (>=85% roof pressure; soft-rotated, NOT hard-blocked)."
            )
            angle_hint = (
                "If targeting directly, pursue algorithmic/fusion/L2-retention/weight-repack angles "
                "(reduce bytes moved) rather than micro-tuning load width."
            )
        elif is_graduated or att_count >= 2 or att_status in ("saturated", "graduated"):
            priority_tag = "PRIORITY: ATTEMPTED_ROTATE"
            headroom_w = 0.30
            roi_note = f"Already attempted ({att_count}x, status={att_status or ('graduated' if is_graduated else 'tried')}); softly rotated below fresh targets."
            angle_hint = "Revisit only with a fundamentally new structural or fusion angle."
        elif amdahl_skip_micro:
            priority_tag = AMDAHL_SKIP_MICRO_TAG
            headroom_w = 0.28
            roi_note = (
                f"{share_pct:.2f}% share -> 2x speedup yields <= +{gain:.2f}% {scope} "
                f"(< {AMDAHL_SKIP_MICRO_THRESHOLD_PCT:.1f}% Amdahl {scope} gate)"
            )
            angle_hint = (
                "Skip standalone GPU micro-kernel optimization; pivot to megakernel fusion, "
                "PDL overlap, speculative tau / hybrid suffix drafter, or PCIe offload staging."
            )
        else:
            priority_tag = "PRIORITY: HIGH"
            if est_bw_pct is not None and est_bw_pct > 50.0:
                # Smooth diminishing-returns weight between 50% and 85% BW
                headroom_w = round(max(0.65, 1.0 - 0.35 * ((est_bw_pct - 50.0) / 35.0)), 3)
            else:
                headroom_w = 1.0
            roi_note = f"{share_pct:.1f}% share (2x speedup yields <= +{gain:.1f}% {scope})"
            angle_hint = None

        roi_score = round(share_pct * headroom_w, 3)
        k["priority"] = priority_tag
        k["headroom_weight"] = headroom_w
        k["roi_score"] = roi_score
        k["amdahl_2x_e2e_pct"] = round(app_share * 0.5, 2) if app_share is not None else None
        k["max_e2e_gain_2x_pct"] = round(gain, 4) if app_share is not None else None
        k["amdahl_skip_micro"] = amdahl_skip_micro
        k["amdahl_tag"] = amdahl_tag
        if amdahl_advice:
            k["amdahl_advice"] = amdahl_advice
        k["est_bw_pct"] = round(est_bw_pct, 1) if est_bw_pct is not None else None
        k["roi_note"] = roi_note
        if angle_hint:
            k["rotation_advice"] = angle_hint
        k["phase"] = _classify_kernel_phase(k)
        roi_items.append(k)

    roi_sorted = sorted(
        roi_items,
        key=lambda x: (float(x.get("roi_score") or 0.0), float(x.get("kernel_share_pct") or 0.0)),
        reverse=True,
    )
    for r_idx, item in enumerate(roi_sorted, start=1):
        item["roi_rank"] = r_idx
    return roi_sorted


_RE_LEAN_ELIGIBLE_KERNEL_NAME = re.compile(
    r"(?:split[_-]?kv|tma|mbarrier|top[_-]?k|router|argmax|ballot|cp[_-]?async|"
    r"sync|reduce|moe|mla|gather|scatter|index|pack|unpack|radix|sort)",
    re.IGNORECASE,
)


def _sanitize_toggle_name(name: str, fallback: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", str(name or "").strip()).strip("_").lower()
    if not clean:
        clean = fallback
    if clean[0].isdigit():
        clean = f"opt_{clean}"
    return clean[:32]


def _choose_batch_screening_design(num_factors: int) -> str:
    """Auto-choose batched warm-server design: factorial (2-3), pb (4-5), pb-foldover (>=6)."""
    if num_factors <= 3:
        return "factorial"
    if num_factors <= 5:
        return "pb"
    return "pb-foldover"


def _build_coach_recommendation(
    *,
    target_kernel: Mapping[str, Any],
    top1_raw: Mapping[str, Any],
    tier: str,
    norm_arch: str,
    dev_target: str,
    session_state: Mapping[str, Any],
    compare_info: Mapping[str, Any] | None = None,
    tier0_fusion_pdl: bool = False,
    mega_fusion_candidates: Sequence[Mapping[str, Any]] | None = None,
    roi_ranked: Sequence[Mapping[str, Any]] | None = None,
    trace_path: str | None = None,
    report_path: str | Path | None = None,
    window_args: Sequence[str] = (),
    rank_args: Sequence[str] = (),
    src_dir: str | Path | None = None,
    prefill_dequant_once: Mapping[str, Any] | None = None,
    sm_underfill_findings: Sequence[Mapping[str, Any]] | None = None,
    drafter_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a crisp stateful next-step command restoring batched multi-change screening across ALL tiers."""
    entry_arg = str(target_kernel.get("base_name") or target_kernel.get("short_name") or "my_kernel")
    checked_map = session_state.get("checked_kernels") or {}
    already_checked = bool(
        checked_map.get(entry_arg) == "GO_TO_GPU"
        or checked_map.get(str(target_kernel.get("short_name") or "")) == "GO_TO_GPU"
    )
    rotated = str(target_kernel.get("short_name")) != str(top1_raw.get("short_name"))

    # Identify high-ROI bottlenecks and orthogonal candidate optimizations across ANY tier
    ranked_list = list(roi_ranked or [])
    high_roi_bottlenecks: list[Mapping[str, Any]] = [
        k for k in ranked_list
        if str(k.get("priority") or "") == "PRIORITY: HIGH"
    ]
    orthogonal_names: list[str] = []
    seen_orth: set[str] = set()
    for k in ranked_list:
        prio = str(k.get("priority") or "")
        if prio in ("PRIORITY: LOW_SHARE_ROTATE", "PRIORITY: ATTEMPTED_ROTATE", "PRIORITY: ROOF_PRESSURE_ROTATE"):
            continue
        if k.get("amdahl_skip_micro"):
            continue
        kname = str(k.get("base_name") or k.get("short_name") or "")
        if kname and kname not in seen_orth:
            seen_orth.add(kname)
            orthogonal_names.append(kname)

    structural_toggles: list[str] = []
    if isinstance(prefill_dequant_once, Mapping) and prefill_dequant_once.get("detected"):
        structural_toggles.append("prefill_dequant_cublas")
    if sm_underfill_findings:
        structural_toggles.append("split_kv_sm_fill")
    if isinstance(drafter_audit, Mapping) and (
        drafter_audit.get("unfused_drafter") or drafter_audit.get("oversized_drafter")
    ):
        structural_toggles.append("drafter_fusion_or_shortlist")
    if mega_fusion_candidates and tier0_fusion_pdl:
        structural_toggles.append("megakernel_pdl_fusion")

    total_orthogonal_count = len(orthogonal_names) + len(structural_toggles)
    batched_screening = bool(
        len(high_roi_bottlenecks) >= 2
        or total_orthogonal_count >= 3
        or tier == TIER_3
    )

    # Build toggle list and Lean-eligible pre-GPU targets for batched multi-change workflow
    batch_toggles: list[str] = []
    seen_t: set[str] = set()
    for idx, kname in enumerate(orthogonal_names[:6], start=1):
        t = _sanitize_toggle_name(kname, f"opt_{idx}")
        if t not in seen_t:
            seen_t.add(t)
            batch_toggles.append(t)
    for st in structural_toggles:
        if len(batch_toggles) >= 8:
            break
        t = _sanitize_toggle_name(st, "opt_struct")
        if t not in seen_t:
            seen_t.add(t)
            batch_toggles.append(t)
    if len(batch_toggles) < 2:
        batch_toggles = ["opt_a", "opt_b", "opt_c"]

    screening_design = _choose_batch_screening_design(len(batch_toggles))
    toggles_csv = ",".join(batch_toggles)
    edited_csv = ",".join(orthogonal_names[:4]) if orthogonal_names else entry_arg
    trace = Path(trace_path or "baseline.sqlite")
    trace_arg = shlex.quote(str(trace))
    is_sqlite = trace.suffix.lower() in (".sqlite", ".db", ".sqlite3")
    prepare: list[str] = []
    if is_sqlite and not (report_path or window_args or rank_args):
        split_input = f"--sqlite {trace_arg}"
    else:
        # split-plan needs ranked kernels, not the raw CSV or profile JSON.
        report = shlex.quote(str(report_path or trace.with_name(trace.name + ".next.json")))
        if not report_path:
            # A fresh split from raw SQLite cannot replay the inspection window.
            args = ["inspect", str(trace), *window_args, *rank_args, "--out", str(trace) + ".next.json"]
            prepare.append(f'CUDA_VISIBLE_DEVICES="" cuda-xray {shlex.join(args)}')
        split_input = f"--next-json {report}"
    if src_dir is not None:
        split_input += " --src-dir " + shlex.quote(str(src_dir))

    lean_eligible_targets = [
        kname for kname in (orthogonal_names[:6] or [entry_arg])
        if _RE_LEAN_ELIGIBLE_KERNEL_NAME.search(kname)
    ]
    lean_primary = lean_eligible_targets[0] if lean_eligible_targets else None
    lean_cmd = (
        f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof gate --cu {dev_target} '
        f"--arch {norm_arch} --entry {shlex.quote(lean_primary)} --graduation --json"
        if lean_primary
        else None
    )

    split_plan_cmd = (
        f'CUDA_VISIBLE_DEVICES="" cuda-xray split-plan {split_input} '
        f"--max-slices {min(len(batch_toggles), 4)} --json"
    )
    emit_toggle_cmd = (
        f'CUDA_VISIBLE_DEVICES="" cuda-xray ablate emit-toggle-header '
        f"--lang cpp --toggles {toggles_csv} --out xray_exp_toggles.h"
    )
    cpu_check_cmd = f'CUDA_VISIBLE_DEVICES="" cuda-xray check {dev_target} --arch {norm_arch} --entry {shlex.quote(entry_arg)}'
    ablate_plan_cmd = (
        f'CUDA_VISIBLE_DEVICES="" cuda-xray ablate plan '
        f"--toggles {toggles_csv} --design {screening_design} --out ablate_plan.json --json"
    )
    attribute_nsys_cmd = (
        f'CUDA_VISIBLE_DEVICES="" cuda-xray inspect --baseline {trace_arg} '
        f"--merged merged.sqlite --edited-kernels {shlex.quote(edited_csv)} --json"
        + (" " + shlex.join(window_args) if window_args else "")
    )

    batch_workflow: dict[str, Any] | None = None
    if batched_screening:
        batch_workflow = {
            "enabled": True,
            "reason": (
                f"{len(high_roi_bottlenecks)} high-ROI bottlenecks and {total_orthogonal_count} orthogonal "
                f"candidates detected on {tier}; bundle behind runtime toggles and screen together instead of serial 1-by-1 GPU loops."
            ),
            "high_roi_bottleneck_count": len(high_roi_bottlenecks),
            "orthogonal_candidate_count": total_orthogonal_count,
            "toggles": batch_toggles,
            "screening_design": screening_design,
            "verification_design": "loo",
            "lean_proof_targets": lean_eligible_targets,
            "steps": [
                {
                    "step": 1,
                    "name": "bundle_behind_runtime_toggles",
                    "commands": [*prepare, split_plan_cmd, emit_toggle_cmd],
                },
                {
                    "step": 2,
                    "name": "cpu_pregate_check_and_lean_proof",
                    "commands": [c for c in (cpu_check_cmd, lean_cmd) if c],
                },
                {
                    "step": 3,
                    "name": "warm_server_ablate_and_1pass_attribute_nsys" if is_sqlite else "warm_server_ablate",
                    "commands": [ablate_plan_cmd, attribute_nsys_cmd] if is_sqlite else [ablate_plan_cmd],
                },
            ],
        }

    # Surface active salvage or control-variance alerts from stateful session state
    salvage_items = [s for s in (session_state.get("salvage_candidates") or []) if isinstance(s, Mapping)]
    variance_items = [v for v in (session_state.get("control_variance_events") or []) if isinstance(v, Mapping)]
    salvage_note = (
        f"Active SALVAGE_CANDIDATE `{salvage_items[-1].get('entry') or salvage_items[-1].get('candidate')}` "
        f"(+{salvage_items[-1].get('speedup_pct')}% speedup with fixable parity defect): preserve branch and isolate first-diff bug before any revert."
        if salvage_items
        else None
    )
    control_variance_note = (
        f"Prior CONTROL_VARIANCE_DETECTED ({variance_items[-1].get('metric_name') or 'control'}): "
        "pin speculative depth / fixed seed and run replicated interleaved ABBA before discarding candidates."
        if variance_items
        else None
    )

    if tier == TIER_0 and tier0_fusion_pdl:
        if batched_screening:
            verb = "ablate"
            cmd = ablate_plan_cmd
            rationale = (
                "Fragmented in-graph decode (TIER 0 LAUNCH / FUSION / PDL): pivot to megakernel fusion + "
                "Blackwell PDL overlap (griddepcontrol) and bundle orthogonal fusion/PDL edits behind "
                f"toggles for batched warm-server screening (`ablate --design {screening_design}`)."
            )
        else:
            verb = "check"
            cmd = cpu_check_cmd
            rationale = (
                "Fragmented in-graph decode (TIER 0 LAUNCH / FUSION / PDL): fuse repeated micro-kernels "
                "or enable Blackwell PDL overlap (griddepcontrol), then validate spills/sync on CPU with `cuda-xray check`."
            )
    elif batched_screening:
        verb = "ablate"
        cmd = ablate_plan_cmd
        lean_tail = (
            f" Run `cuda-xray lean-proof` pre-GPU on eligible sync/index target `{lean_primary}`."
            if lean_primary
            else ""
        )
        attribution = " + 1-pass `attribute-nsys` (`inspect --baseline ... --merged ...`)" if is_sqlite else ""
        rationale = (
            f"Multi-bottleneck trace ({len(high_roi_bottlenecks)} high-ROI bottlenecks, {total_orthogonal_count} orthogonal "
            f"candidates on {tier}): bundle orthogonal edits behind runtime toggles (`split-plan` + `emit-toggle-header`), "
            f"run CPU pre-gate (`check`), then screen together via warm-server `ablate plan --design {screening_design}`"
            f"{attribution}.{lean_tail}"
        )
    elif target_kernel.get("amdahl_skip_micro"):
        # Passing a CPU check does not increase the target's Amdahl ceiling.
        verb = "inspect"
        cmd = None
        rationale = (
            f"{AMDAHL_SKIP_MICRO_TAG}: {target_kernel['roi_note']} "
            "Look for a larger bottleneck or a structural change before racing."
        )
    elif already_checked:
        verb = "race"
        cmd = (
            f"cuda-xray race --baseline {shlex.quote(f'base_{entry_arg}.cu')} "
            f"--candidate {shlex.quote(f'cand_{entry_arg}.cu')} --arch {norm_arch} --entry {shlex.quote(entry_arg)}"
        )
        rationale = (
            f"Single-bottleneck trace and session state shows `{entry_arg}` passed `check`; "
            "race variants directly in standalone `cuda-xray race`."
        )
    else:
        verb = "check"
        cmd = cpu_check_cmd
        if rotated:
            rationale = (
                f"Soft-rotated from `#1 {top1_raw['short_name']}` ({top1_raw.get('priority')}) "
                f"to single high-headroom target `{entry_arg}` ({target_kernel.get('kernel_share_pct', 0.0):.1f}% share)."
            )
        elif target_kernel.get("priority") == "PRIORITY: ROOF_PRESSURE_ROTATE":
            rationale = (
                f"`{entry_arg}` is at high BW roof pressure; pursue algorithmic/fusion/L2-retention/weight-repack angles "
                "and verify spills/sync with `cuda-xray check`."
            )
        else:
            rationale = (
                f"Single-bottleneck trace: validate `{entry_arg}` spills/regs/sync on CPU in <0.5s with `cuda-xray check`, "
                "then race structural variants with `cuda-xray race`."
            )

    regression_note: str | None = None
    if isinstance(compare_info, Mapping):
        regs = compare_info.get("top_regressions") or []
        if regs:
            r0 = regs[0]
            regression_note = f"Compare detected regression in `{r0['short_name']}` (+{r0['delta_us'] / 1000.0:.2f} ms)."

    return {
        "recommended_verb": verb,
        "recommended_next_command": cmd,
        "workflow_mode": "batched_multi_change" if batched_screening else "single_kernel",
        "batched_screening": batched_screening,
        "screening_design": screening_design if batched_screening else None,
        "batch_workflow": batch_workflow,
        "lean_proof_targets": lean_eligible_targets,
        "lean_proof_recommended_command": lean_cmd,
        "target_kernel": entry_arg,
        "target_priority": target_kernel.get("priority"),
        "rotated_from_raw_top1": rotated,
        "rationale": rationale,
        "salvage_note": salvage_note,
        "control_variance_note": control_variance_note,
        "regression_note": regression_note,
    }


def run_next(
    target_path: str | Path,
    *,
    compare_path: str | Path | None = None,
    chip: str | None = None,
    src_dir: str | Path | None = None,
    top_n: int = 5,
    nvtx_range: str | None = None,
    after_kernel: str | None = None,
    min_ts_ms: float | None = None,
    max_ts_ms: float | None = None,
    decode_only: bool = False,
    prefill: bool = False,
    all_phases: bool = False,
    prefill_tokens: int | None = None,
    active_params_b: float | None = None,
    drafter_regex: str | None = None,
    drafter_bpw: float | None = None,
    drafter_launches: int | None = None,
    state_file: str | Path | None = None,
    active_bytes_gb: float | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the hierarchical Amdahl priority engine (`cuda-xray next` / `cuda-xray inspect`)."""
    if decode_only and (prefill or all_phases):
        raise ValueError("Cannot combine --decode-only with --prefill or --all-phases.")
    if prefill and all_phases:
        raise ValueError("Cannot combine --prefill with --all-phases.")
    if prefill_tokens is not None and int(prefill_tokens) <= 0:
        raise ValueError(f"--prefill-tokens must be a positive integer, got {prefill_tokens!r}.")
    if active_params_b is not None and float(active_params_b) <= 0.0:
        raise ValueError(f"--active-params-b must be > 0, got {active_params_b!r}.")
    if drafter_bpw is not None and float(drafter_bpw) <= 0.0:
        raise ValueError(f"--drafter-bpw must be > 0, got {drafter_bpw!r}.")
    if drafter_launches is not None and int(drafter_launches) < 0:
        raise ValueError(f"--drafter-launches must be >= 0, got {drafter_launches!r}.")
    drafter_pattern = _compile_drafter_pattern(drafter_regex)

    eff_decode_only = bool(decode_only and not prefill and not all_phases)
    inspect_mode = "prefill" if prefill else ("all_phases" if all_phases else ("decode_only" if eff_decode_only else "default"))

    tpath = Path(target_path)
    trace = _load_trace_summary(
        tpath,
        nvtx_range=nvtx_range,
        after_kernel=after_kernel,
        min_ts_ms=min_ts_ms,
        max_ts_ms=max_ts_ms,
        decode_only=eff_decode_only,
        drafter_regex=drafter_regex,
    )

    eff_chip = chip or trace.get("chip")
    chip_prof = resolve_chip_profile(eff_chip) if eff_chip else None
    norm_arch = normalize_arch(chip_prof.arch) if chip_prof is not None else "sm_120a"
    gpu_info = trace.get("gpu_info") if isinstance(trace.get("gpu_info"), Mapping) else {}
    eff_sm_count = int(
        chip_prof.sm_count
        if (chip_prof is not None and chip_prof.sm_count is not None)
        else (gpu_info.get("sm_count") or 188)
    )
    trace_clock_ghz = float(gpu_info["clock_ghz"]) if gpu_info.get("clock_ghz") else None

    grouped_kernels = _group_kernels_by_base_symbol(trace.get("kernels") or [])
    kernels = sorted(
        grouped_kernels,
        key=lambda k: (
            float(k.get("critical_path_us") if k.get("critical_path_us") is not None else (k.get("exclusive_us") or 0.0)),
            float(k.get("exclusive_us") or 0.0),
            float(k.get("total_us") or 0.0),
            int(k.get("calls") or 0),
        ),
        reverse=True,
    )
    if not kernels:
        return {
            "schema": NEXT_SCHEMA,
            "ok": False,
            "error": f"No CUDA kernels found in {tpath}.",
            "input_path": str(tpath),
            "input_kind": trace["input_kind"],
            "exit_code": 1,
        }

    # Aggregate denominator for GPU kernel hierarchy (non-overlapping critical-path time)
    total_crit_us = sum(
        float(k.get("critical_path_us") if k.get("critical_path_us") is not None else (k.get("exclusive_us") or 0.0))
        for k in kernels
    )
    total_excl_us = sum(float(k.get("exclusive_us") or 0.0) for k in kernels)
    denom_kernel_us = total_crit_us if total_crit_us > 0 else total_excl_us
    gpu_busy_us = float(trace.get("gpu_busy_us") or denom_kernel_us)
    # A profiler top-N table can omit launches. Normalize its exclusive
    # times by the union of all kernel intervals, including omitted rows.
    if trace.get("total_launches", 0) > sum(k["calls"] for k in kernels):
        denom_kernel_us = max(denom_kernel_us, gpu_busy_us)
    wall_span_us = float(trace.get("wall_span_us") or gpu_busy_us)
    pdl_flagged_kernels = [
        {
            "short_name": k["short_name"],
            "raw_ms": round(float(k.get("total_us") or 0.0) / 1000.0, 2),
            "critical_path_ms": round(float(k.get("critical_path_us") or 0.0) / 1000.0, 2),
            "pdl_wait_ms": round(float(k.get("pdl_wait_us") or 0.0) / 1000.0, 2),
            "pdl_overlap_pct": float(k.get("pdl_overlap_pct") or 0.0),
        }
        for k in kernels
        if k.get("pdl_overlap_detected")
    ]

    app_wall = trace.get("app_wall_us")
    ranked: list[dict[str, Any]] = []
    for idx, k in enumerate(kernels[: max(top_n, 10)], start=1):
        crit = float(k.get("critical_path_us") if k.get("critical_path_us") is not None else (k.get("exclusive_us") or 0.0))
        k_share = (crit / denom_kernel_us * 100.0) if denom_kernel_us > 0 else 0.0
        b_share = (crit / gpu_busy_us * 100.0) if gpu_busy_us > 0 else 0.0
        w_share = (crit / wall_span_us * 100.0) if wall_span_us > 0 else 0.0
        amdahl_max = (1.0 / (1.0 - min(0.99, k_share / 100.0))) if k_share > 0 else 1.0
        entry = dict(k)
        entry.update({
            "rank": idx,
            "raw_ms": round(float(k.get("total_us") or 0.0) / 1000.0, 2),
            "critical_path_ms": round(crit / 1000.0, 2),
            "pdl_wait_ms": round(float(k.get("pdl_wait_us") or 0.0) / 1000.0, 2),
            "kernel_share_pct": k_share,
            "app_e2e_share_pct": 100.0 * crit / app_wall if app_wall else None,
            "gpu_busy_share_pct": round(b_share, 2),
            "wall_share_pct": round(w_share, 2),
            "max_theoretical_speedup": round(amdahl_max, 2),
        })
        ranked.append(entry)

    top3_share_pct = round(sum(r["kernel_share_pct"] for r in ranked[:3]), 2)
    top3_amdahl = round(1.0 / (1.0 - min(0.99, top3_share_pct / 100.0)), 2) if top3_share_pct > 0 else 1.0
    top1 = ranked[0]

    session_state = _load_session_state(state_file)
    roi_ranked = _apply_soft_roi_rotation(
        ranked,
        chip_prof=chip_prof,
        session_state=session_state,
        active_bytes_gb=active_bytes_gb,
        denom_kernel_us=denom_kernel_us,
    )
    roi_top1 = roi_ranked[0] if roi_ranked else top1
    graph_drafter_phase = trace.get("graph_drafter_phase") if isinstance(trace.get("graph_drafter_phase"), Mapping) else None
    phase_breakdown = _build_phase_breakdown(
        kernels,
        trace,
        drafter_pattern=drafter_pattern,
        graph_drafter_phase=graph_drafter_phase,
    )
    # Sync kernel phase labels with custom --drafter-regex if supplied
    if drafter_regex:
        for k_item in ranked:
            k_item["phase"] = _classify_kernel_phase(k_item, drafter_pattern=drafter_pattern)

    # Label the gate with the denominator that was actually available.
    skipped_micro_kernels = [
        {
            "short_name": k["short_name"],
            "kernel_share_pct": k["kernel_share_pct"],
            "max_kernel_gain_2x_pct": k["max_kernel_gain_2x_pct"],
            "app_e2e_share_pct": k["app_e2e_share_pct"],
            "max_e2e_gain_2x_pct": k["max_e2e_gain_2x_pct"],
            "priority_tag": AMDAHL_SKIP_MICRO_TAG,
            "advice": k.get("amdahl_advice"),
        }
        for k in ranked
        if k.get("amdahl_skip_micro")
    ]
    structural_levers = [dict(lv) for lv in ELEVATED_STRUCTURAL_LEVERS]
    amdahl_gate = {
        "basis": trace.get("app_e2e_denominator") or "kernel_time",
        "scope": "E2E" if app_wall else "GPU kernel time",
        "threshold_gain_2x_pct": AMDAHL_SKIP_MICRO_THRESHOLD_PCT,
        "threshold_max_e2e_gain_2x_pct": AMDAHL_SKIP_MICRO_THRESHOLD_PCT if app_wall else None,
        "threshold_share_pct": round((2.0 * (1.0 - 1.0 / (1.0 + AMDAHL_SKIP_MICRO_THRESHOLD_PCT / 100.0))) * 100.0, 4),
        "tag": AMDAHL_SKIP_MICRO_TAG,
        "skipped_micro_count": len(skipped_micro_kernels),
        "skipped_micro_kernels": skipped_micro_kernels,
        "elevated_structural_levers": structural_levers,
    }

    # Megakernel & Launch-Fusion Opportunity Detector
    mega_fusion_detector, mega_fusion_candidates = _detect_mega_fusion_opportunities(
        kernels,
        trace,
        norm_arch=norm_arch,
        pdl_overlap_kernels_detected=len(pdl_flagged_kernels),
        denom_kernel_us=denom_kernel_us,
    )

    # Fix 2: Prefill software-dequant-in-MMA-loop detector + tightened SM_UNDERFILL (<0.85 * sm_count)
    prefill_dequant_once = _detect_prefill_dequant_cublas(
        kernels,
        denom_kernel_us=denom_kernel_us,
        chip_prof=chip_prof,
        norm_arch=norm_arch,
        sm_count=eff_sm_count,
        clock_ghz=trace_clock_ghz,
        prefill_mode=bool(prefill),
        prefill_tokens=prefill_tokens,
        active_params_b=active_params_b,
    )
    sm_underfill_detector, sm_underfill_findings = _detect_sm_underfill(
        kernels,
        sm_count=eff_sm_count,
        denom_kernel_us=denom_kernel_us,
    )
    underfill_names = {f["short_name"] for f in sm_underfill_findings}
    for rk in ranked:
        rk["sm_underfill"] = bool(rk["short_name"] in underfill_names)

    # Fix 3: Packed-graph & regex drafter audit
    drafter_audit = _build_drafter_audit(
        kernels,
        phase_breakdown=phase_breakdown,
        graph_drafter_phase=graph_drafter_phase,
        norm_arch=norm_arch,
        denom_kernel_us=denom_kernel_us,
        drafter_regex=drafter_regex,
        drafter_bpw=drafter_bpw,
        drafter_launches=drafter_launches,
    )

    # Determine whether PDL overlap was genuinely measured (SQLite / explicit PDL metadata)
    measured_pdl_count: int | None = (
        len(pdl_flagged_kernels)
        if trace.get("input_kind") == "nsys_sqlite" or len(pdl_flagged_kernels) > 0
        else None
    )
    tier_info = _classify_bottleneck_tier(
        trace,
        top1,
        top3_share_pct,
        chip_prof,
        norm_arch=norm_arch,
        launches_per_ms=mega_fusion_detector["launches_per_ms"],
        pdl_overlap_kernels_detected=measured_pdl_count,
        repeated_layer_blocks_detected=bool(mega_fusion_detector["repeated_layer_blocks_detected"]),
        phase_breakdown=phase_breakdown,
        top_kernels=ranked[:3],
        sm_count_override=eff_sm_count,
    )

    # Optional source mapping for exact `cuda-xray check` / `dev-check` command
    mapped_source: str | None = None
    coach_target = roi_top1
    if src_dir is not None:
        indexed = _index_source_root(Path(src_dir))
        sm = _find_source_matches(
            kernel_name=str(coach_target.get("demangled_name") or coach_target["kernel"]),
            mangled_name=coach_target.get("mangled_name"),
            base_name=str(coach_target.get("base_name") or coach_target["short_name"]),
            indexed=indexed,
            cu_text_cache={},
            ptx_entries_cache={},
            cubin_bytes_cache={},
        )
        mapped_source = sm.get("preferred_source_cu") or sm.get("preferred_analyze_target")

    dev_target = shlex.quote(str(mapped_source or "<path/to/kernel.cu>"))
    entry_arg = top1["base_name"] or top1["short_name"]
    next_cmd = (
        f'CUDA_VISIBLE_DEVICES="" cuda-xray dev-check {dev_target} '
        f"--arch {norm_arch} --entry {shlex.quote(entry_arg)}"
    )

    compare_info: dict[str, Any] | None = None
    if compare_path is not None:
        base_trace = _load_trace_summary(
            Path(compare_path),
            nvtx_range=nvtx_range,
            after_kernel=after_kernel,
            min_ts_ms=min_ts_ms,
            max_ts_ms=max_ts_ms,
            decode_only=eff_decode_only,
            drafter_regex=drafter_regex,
        )
        compare_info = _build_compare_summary(trace, base_trace)
        if base_trace.get("window") is not None:
            compare_info["baseline_window"] = base_trace["window"]

    # Only the shared window options are supported by merged-trace attribution.
    window_args: list[str] = []
    for arg, value in (("--nvtx-range", nvtx_range), ("--after-kernel", after_kernel),
                       ("--min-ts-ms", min_ts_ms), ("--max-ts-ms", max_ts_ms)):
        if value is not None:
            window_args.extend((arg, str(value)))
    if decode_only:
        window_args.append("--decode-only")
    rank_args: list[str] = []
    if chip:
        rank_args.extend(("--chip", chip))
    if top_n != 5:
        rank_args.extend(("--top-n", str(top_n)))
    if prefill or all_phases:
        rank_args.append("--prefill" if prefill else "--all-phases")
    coach = _build_coach_recommendation(
        target_kernel=coach_target,
        top1_raw=top1,
        tier=tier_info["tier"],
        norm_arch=norm_arch,
        dev_target=dev_target,
        session_state=session_state,
        compare_info=compare_info,
        tier0_fusion_pdl=bool(tier_info.get("tier0_fusion_pdl", False)),
        mega_fusion_candidates=mega_fusion_candidates,
        roi_ranked=roi_ranked,
        trace_path=str(tpath),
        report_path=out_path,
        window_args=window_args,
        rank_args=rank_args,
        src_dir=src_dir,
        prefill_dequant_once=prefill_dequant_once,
        sm_underfill_findings=sm_underfill_findings,
        drafter_audit=drafter_audit,
    )
    if state_file is not None:
        session_state["last_inspect"] = {
            "trace": str(tpath),
            "top1_kernel": top1["short_name"],
            "roi_target_kernel": coach["target_kernel"],
            "tier": tier_info["tier"],
            "recommended_next_command": coach["recommended_next_command"],
        }
        _save_session_state(state_file, session_state)

    result: dict[str, Any] = {
        "schema": NEXT_SCHEMA,
        "ok": True,
        "input_path": str(tpath),
        "input_kind": trace["input_kind"],
        "chip": chip_prof.chip_id if chip_prof else None,
        "arch": norm_arch,
        "sm_count": eff_sm_count,
        "inspect_mode": inspect_mode,
        "window": trace.get("window"),
        "summary": {
            "wall_span_ms": round(wall_span_us / 1000.0, 2),
            "gpu_busy_ms": round(gpu_busy_us / 1000.0, 2),
            "total_kernel_ms": round(denom_kernel_us / 1000.0, 2),
            "total_critical_path_ms": round(total_crit_us / 1000.0, 2),
            "gpu_busy_pct": trace.get("gpu_busy_pct"),
            "gpu_idle_pct": trace.get("gpu_idle_pct"),
            "active_burst_busy_pct": trace.get("active_burst_busy_pct"),
            "active_burst_idle_pct": trace.get("active_burst_idle_pct"),
            "active_burst_count": int(trace.get("active_burst_count") or 0),
            "active_burst_windows_ms": trace.get("active_burst_windows_ms") or [],
            "macro_idle_gap_count": int(trace.get("macro_idle_gap_count") or 0),
            "macro_idle_gap_ms": round(float(trace.get("macro_idle_gap_us") or 0.0) / 1000.0, 2),
            "total_launches": trace["total_launches"],
            "graph_launches": trace["graph_launches"],
            "eager_launches": trace["eager_launches"],
            "graph_kernel_share_pct": trace.get("graph_kernel_share_pct"),
            "host_sync_calls": trace["host_sync_calls"],
            "host_sync_ms": round(float(trace["host_sync_us"]) / 1000.0, 2),
            "distinct_streams": trace["distinct_streams"],
            "pdl_overlap_kernels_detected": len(pdl_flagged_kernels),
            "launches_per_ms": mega_fusion_detector["launches_per_ms"],
            "top3_kernel_share_pct": top3_share_pct,
            "top3_max_theoretical_speedup": top3_amdahl,
        },
        "pdl_overlaps": pdl_flagged_kernels[:5],
        "bottleneck": {
            "kernel": top1["kernel"],
            "short_name": top1["short_name"],
            "base_name": top1["base_name"],
            "instantiation_count": int(top1.get("instantiation_count") or 1),
            "exclusive_ms": round(top1["exclusive_us"] / 1000.0, 2),
            "critical_path_ms": top1["critical_path_ms"],
            "raw_ms": top1["raw_ms"],
            "pdl_overlap_detected": bool(top1.get("pdl_overlap_detected", False)),
            "pdl_wait_ms": top1["pdl_wait_ms"],
            "calls": top1["calls"],
            "avg_us": round(top1["avg_us"], 2),
            "critical_avg_us": round(float(top1.get("critical_avg_us") or top1["avg_us"]), 2),
            "kernel_share_pct": top1["kernel_share_pct"],
            "wall_share_pct": top1["wall_share_pct"],
            "max_theoretical_speedup": top1["max_theoretical_speedup"],
            "max_kernel_gain_2x_pct": top1.get("max_kernel_gain_2x_pct"),
            "app_e2e_share_pct": top1.get("app_e2e_share_pct"),
            "max_e2e_gain_2x_pct": top1.get("max_e2e_gain_2x_pct"),
            "amdahl_skip_micro": bool(top1.get("amdahl_skip_micro", False)),
            "amdahl_tag": top1.get("amdahl_tag"),
            "graph_calls": top1["graph_calls"],
            "eager_calls": top1["eager_calls"],
            "registers_per_thread": top1.get("registers_per_thread"),
            "shared_mem_bytes": top1.get("shared_mem_bytes"),
            "local_mem_per_thread": top1.get("local_mem_per_thread", 0),
            "grid_ctas": top1.get("grid_ctas"),
            "mapped_source": mapped_source,
        },
        "tier": tier_info["tier"],
        "secondary_tier": tier_info["secondary_tier"],
        "tier0_fusion_pdl": bool(tier_info.get("tier0_fusion_pdl", False)),
        "diagnosis": tier_info["diagnosis"],
        "rewrite_hint": tier_info["rewrite_hint"],
        "roofline_stop": bool(tier_info.get("roofline_stop", False)),
        "roofline_stop_overridden": bool(tier_info.get("roofline_stop_overridden", False)),
        "roofline_stop_override_reasons": list(tier_info.get("roofline_stop_override_reasons") or []),
        "roofline_stop_override_note": tier_info.get("roofline_stop_override_note"),
        "stop_sweeping_knobs": tier_info["stop_sweeping_knobs"],
        "stop_sweeping_reason": tier_info["stop_sweeping_reason"],
        "next_command": next_cmd,
        "recommended_next_command": coach["recommended_next_command"],
        "coach": coach,
        "phase_breakdown": phase_breakdown,
        "amdahl_gate": amdahl_gate,
        "structural_levers": structural_levers,
        "mega_fusion_detector": mega_fusion_detector,
        "mega_fusion_candidates": mega_fusion_candidates,
        "prefill_dequant_once_cublas": prefill_dequant_once,
        "sm_underfill_detector": sm_underfill_detector,
        "sm_underfill_findings": sm_underfill_findings,
        "drafter_audit": drafter_audit,
        "roi_ranked_kernels": roi_ranked[:top_n],
        "top_kernels": ranked[:top_n],
        "compare": compare_info,
        "exit_code": 0,
    }
    ext_hits = query_external_library(
        arch=norm_arch,
        bottleneck=coach_target,
        tier=tier_info["tier"],
        roofline_stop=bool(tier_info.get("roofline_stop", False)),
        tier0_fusion_pdl=bool(tier_info.get("tier0_fusion_pdl", False)),
        mega_fusion_candidates=mega_fusion_candidates,
        top_kernels=ranked[:3],
        prefill_dequant_once=prefill_dequant_once,
        drafter_audit=drafter_audit,
    )
    if ext_hits:
        result["external_library_hits"] = ext_hits
    result["action_card"] = format_next_action_card(result)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def format_next_action_card(res: Mapping[str, Any]) -> str:
    """Format a compact 10-15 line Agent Action Card readable by frontier and local models alike."""
    if not res.get("ok"):
        return f"=== CUDA X-Ray NEXT Error ===\n{res.get('error')}\n"
    s = res["summary"]
    b = res["bottleneck"]
    name = Path(str(res["input_path"])).name
    busy_s = f"{s['gpu_busy_pct']:.1f}%" if s.get("gpu_busy_pct") is not None else "n/a"
    idle_s = f"{s['gpu_idle_pct']:.1f}%" if s.get("gpu_idle_pct") is not None else "n/a"
    launch_mode = "graphed" if b["graph_calls"] > 0 and b["eager_calls"] == 0 else (
        "mixed" if b["graph_calls"] > 0 else "eager"
    )
    tier_line = str(res["tier"])
    if res.get("secondary_tier"):
        tier_line += f" | Secondary: {res['secondary_tier']}"

    bn_ms = float(b.get("critical_path_ms") if b.get("critical_path_ms") is not None else b["exclusive_ms"])
    inst_cnt = int(b.get("instantiation_count") or 1)
    inst_note = f", {inst_cnt} templates" if inst_cnt > 1 else ""
    lines = [
        "=== CUDA X-Ray NEXT Action Card ===",
        f"Trace: {name} (GPU busy {busy_s}, idle/gap {idle_s}, {s['total_launches']:,} launches, {s['host_sync_calls']:,} host syncs)",
    ]
    win = res.get("window")
    if isinstance(win, Mapping) and win.get("scoped"):
        w_s = f"{float(win['start_ms']):.2f}" if win.get("start_ms") is not None else "n/a"
        w_e = f"{float(win['end_ms']):.2f}" if win.get("end_ms") is not None else "n/a"
        lines.append(
            f"Window: [{w_s} ms, {w_e} ms] ({win.get('method', 'scoped')}: "
            f"kept {int(win.get('kept_kernels') or 0):,}, dropped {int(win.get('dropped_kernels') or 0):,} kernels)"
        )
    macro_gaps = int(s.get("macro_idle_gap_count") or 0)
    ab_busy = s.get("active_burst_busy_pct")
    ab_idle = s.get("active_burst_idle_pct")
    if (
        macro_gaps > 0
        and ab_busy is not None
        and ab_idle is not None
        and s.get("gpu_idle_pct") is not None
        and (float(s["gpu_idle_pct"]) - float(ab_idle)) >= 10.0
    ):
        ab_cnt = int(s.get("active_burst_count") or 0)
        mg_ms = float(s.get("macro_idle_gap_ms") or 0.0)
        wins_ms = s.get("active_burst_windows_ms") or []
        win_hint = ""
        if wins_ms:
            best_w = max(wins_ms, key=lambda iv: float(iv[1]) - float(iv[0]))
            win_hint = f"; isolate main burst via --min-ts-ms {best_w[0]:.1f} --max-ts-ms {best_w[1]:.1f}"
        lines.append(
            f"Active Bursts: {ab_cnt} burst(s), {float(ab_busy):.1f}% GPU busy within bursts "
            f"({macro_gaps} macro gap(s) >=100 ms totaling {mg_ms:.1f} ms excluded from Tier-0 idle check{win_hint})"
        )
    lines.extend([
        f"#1 Bottleneck: {b['short_name']} ({bn_ms:.2f} ms crit-path | {b['kernel_share_pct']:.1f}% GPU kernel time | {b['calls']:,} calls @ {b['avg_us']:.1f} us | {launch_mode}{inst_note})",
        f"Amdahl Ceiling: Top-3 = {s['top3_kernel_share_pct']:.1f}% GPU kernel time (max {s['top3_max_theoretical_speedup']:.2f}x) | #1 max = {b['max_theoretical_speedup']:.2f}x",
        f"Tier: {tier_line}",
        f"Diagnosis: {res['diagnosis']}",
    ])
    pdl_list = res.get("pdl_overlaps") or []
    if pdl_list:
        pdl_desc = ", ".join(
            f"{p['short_name']} (raw {p['raw_ms']:.1f}ms -> crit {p['critical_path_ms']:.1f}ms, {p['pdl_overlap_pct']:.0f}% PDL wait)"
            for p in pdl_list[:2]
        )
        lines.append(f"[PDL Overlap Corrected] {pdl_desc}")
    if res.get("stop_sweeping_knobs"):
        lines.append(f"[!] STOP_SWEEPING_KNOBS: {res['stop_sweeping_reason']}")
    cmp_info = res.get("compare")
    if isinstance(cmp_info, Mapping):
        regs = cmp_info.get("top_regressions") or []
        reg_str = ", ".join(
            f"{r['short_name']} (+{r['delta_us'] / 1000.0:.1f} ms)" for r in regs[:3]
        ) or "none"
        bname = Path(str(cmp_info.get("baseline_path") or "baseline")).name
        lines.append(
            f"Compare vs {bname}: {reg_str} | sync {cmp_info['delta_host_sync_ms']:+.1f} ms, eager {cmp_info['delta_eager_launches']:+d}"
        )
    top_preview = ", ".join(
        f"#{k['rank']} {k['short_name']} ({k['kernel_share_pct']:.1f}%, {k.get('priority', 'PRIORITY: HIGH')})"
        for k in (res.get("top_kernels") or [])[:3]
    )
    if top_preview:
        lines.append(f"Top-3 Kernels: {top_preview}")
    pb = res.get("phase_breakdown")
    if isinstance(pb, Mapping) and pb.get("phases"):
        ph_str = " | ".join(f"{p['phase']} {p['share_pct']:.1f}%" for p in pb["phases"][:5])
        lines.append(f"Phases: {ph_str}")
    coach = res.get("coach")
    if isinstance(coach, Mapping) and coach.get("rotated_from_raw_top1"):
        lines.append(f"ROI Rotation: {coach.get('rationale')}")
    ag = res.get("amdahl_gate")
    if isinstance(ag, Mapping) and int(ag.get("skipped_micro_count") or 0) > 0:
        sk_list = ag.get("skipped_micro_kernels") or []
        basis = ag.get("basis")
        kernel_only = basis == "kernel_time" or basis is None
        scope = ag.get("scope") or ("GPU kernel time" if basis is None else "E2E")
        share_key = "kernel_share_pct" if kernel_only else "app_e2e_share_pct"
        gain_key = "max_kernel_gain_2x_pct" if kernel_only else "max_e2e_gain_2x_pct"
        sk_parts = []
        for sk in sk_list[:3]:
            share_val = sk.get(share_key)
            if share_val is None and basis is None:
                share_val = sk.get("kernel_share_pct")
            gain_val = sk.get(gain_key)
            if gain_val is None and basis is None:
                gain_val = sk.get("max_e2e_gain_2x_pct")
            share_s = (
                f"{share_val:.2f}%"
                if isinstance(share_val, (int, float)) and not isinstance(share_val, bool)
                else "n/a"
            )
            gain_s = (
                f"<=+{gain_val:.2f}%"
                if isinstance(gain_val, (int, float)) and not isinstance(gain_val, bool)
                else "n/a"
            )
            sk_parts.append(f"{sk['short_name']} ({share_s} -> {gain_s} {scope})")
        sk_preview = ", ".join(sk_parts)
        lines.append(
            f"Amdahl {scope} Gate ({AMDAHL_SKIP_MICRO_TAG}, <3.0% 2x ceiling): {sk_preview} -- "
            "skip GPU micro-runs; pivot to megakernel fusion, PDL overlap, speculative tau / hybrid suffix drafter, or PCIe offload staging."
        )
    mf_list = res.get("mega_fusion_candidates") or []
    if mf_list:
        mf0 = mf_list[0]
        trig_s = ",".join(mf0.get("triggers") or [])
        lines.append(
            f"[{MEGA_FUSION_CODE}] launches/ms={mf0.get('launches_per_ms', 0.0):.1f}, "
            f"pdl_overlap_kernels_detected={mf0.get('pdl_overlap_kernels_detected', 0)}, "
            f"triggers={trig_s}"
        )
    if res.get("roofline_stop_overridden") and res.get("roofline_stop_override_note"):
        lines.append(f"[ROOFLINE_STOP Non-Veto] {res['roofline_stop_override_note']}")
    pdo = res.get("prefill_dequant_once_cublas")
    if isinstance(pdo, Mapping) and pdo.get("triggered"):
        fk_list = pdo.get("flagged_kernels") or []
        fk_preview = ", ".join(
            f"{fk['short_name']} ({fk['time_ms']:.1f}ms/{fk['share_pct']:.1f}%)"
            for fk in fk_list[:3]
        )
        sol_part = (
            f" | TC SOL={pdo['effective_tc_sol_pct']:.1f}% ({pdo['achieved_tflops']:.1f}/{pdo['peak_tc_tflops']:.1f} TFLOPS)"
            if pdo.get("effective_tc_sol_pct") is not None
            else ""
        )
        lines.append(
            f"[{PREFILL_DEQUANT_ONCE_CODE}] {pdo.get('combined_ms', 0.0):.1f} ms "
            f"({pdo.get('combined_share_pct', 0.0):.1f}% GPU time){sol_part}: {fk_preview}"
        )
        lines.append(
            "  Prefill Action: Bulk dequant-once weights to BF16/FP8 + native cuBLASLt/CUTLASS TC GEMM."
        )
    smu = res.get("sm_underfill_findings") or []
    if smu:
        smu_preview = ", ".join(
            f"{u['short_name']} ({u['grid_ctas']} < {u['sm_count']} SMs, {u['sm_fill_pct']:.1f}% fill, "
            f"{u['kernel_share_pct']:.1f}% / {u['total_ms']:.1f}ms)"
            for u in smu[:4]
        )
        lines.append(f"[{SM_UNDERFILL_CODE}] {smu_preview} -> add split-KV / split-K / wave-tiling.")
    da = res.get("drafter_audit")
    if isinstance(da, Mapping) and da.get("detected"):
        bpw_s = f"{float(da['drafter_bpw']):.2f}" if da.get("drafter_bpw") is not None else "n/a"
        fl_s = ",".join(da.get("flags") or []) or "OK"
        lines.append(
            f"[{DRAFTER_AUDIT_CODE}] draft={float(da.get('draft_time_ms') or 0.0):.2f} ms "
            f"({float(da.get('draft_share_pct') or 0.0):.1f}% GPU time), "
            f"launches={int(da.get('draft_launches') or 0)}, bpw={bpw_s}, "
            f"method={da.get('attribution_method')}, flags={fl_s}"
        )
        for rec in (da.get("recommendations") or [])[:2]:
            lines.append(f"  Drafter Action: {rec}")
    ext_line = format_external_library_hits_line(res.get("external_library_hits"))
    if ext_line:
        lines.append(ext_line)
    lines.append(f"Kernel Rewrite Hint: {res['rewrite_hint']}")
    if res.get("recommended_next_command"):
        lines.append(f"RECOMMENDED_NEXT_COMMAND: {res['recommended_next_command']}")
    elif res.get("next_command"):
        lines.append(f"Next Command: {res['next_command']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. `cuda-xray dev-check`: Fast Zero-Ceremony CPU Inner-Loop Check
# ---------------------------------------------------------------------------

_RE_PTX_PREDICATED_BAR_SYNC = re.compile(
    r"@!?\s*%?[A-Za-z_$][A-Za-z0-9_$]*\s+(?:bar|barrier)(?:\.cta)?\.sync\b"
)
_RE_SRC_DIVERGENT_COND = re.compile(
    r"\b(?:active|valid|in_bounds|is_active|is_valid|has_work|row_valid|col_valid|n_valid|"
    r"threadIdx|lane|lane_id|laneId|tid|warp_id|warpId|tail|mask)\b"
    r"|(?:%|&)\s*[248]\b"
    r"|\b(?:row|col|idx|out_idx|n_idx|m_idx|col_idx|row_idx)\s*(?:<|<=|>|>=|!=|==)"
)


def _strip_c_comments_preserve_lines(src: str) -> str:
    """Strip C/C++ line and block comments while keeping line count intact."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c2 = src[i]
                out.append(c2)
                if c2 == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c2 == q:
                    break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _lint_predicated_bar_sync_ptx(ptx_text: str) -> list[dict[str, Any]]:
    """Detect predicated `@p bar.sync` / `@!p bar.sync` instructions in PTX."""
    blockers: list[dict[str, Any]] = []
    code = ptx_lex.mask_ptx(ptx_text)
    lineno = 1
    prev = 0
    for match in _RE_PTX_PREDICATED_BAR_SYNC.finditer(code):
        lineno += code.count("\n", prev, match.start())
        prev = match.start()
        blockers.append({
            "code": "PREDICATED_BAR_SYNC",
            "severity": "ERROR",
            "line": lineno,
            "location": f"line {lineno}",
            "message": (
                f"Predicated PTX barrier `{match[0]}` at line {lineno} can deadlock "
                "on odd-block/tail CTAs where not all threads/warps enter the predicate. "
                "Move `bar.sync` outside divergent predicates so all CTA threads arrive uniformly."
            ),
        })
    return blockers


def _lint_divergent_syncthreads_source(source_text: str) -> list[dict[str, Any]]:
    """Detect `__syncthreads()` inside divergent guards or after divergent early `return;`."""
    clean = _strip_c_comments_preserve_lines(source_text)
    lines = clean.splitlines()
    blockers: list[dict[str, Any]] = []

    # Track brace nesting stack of tuples: (kind, is_divergent, start_line)
    # kind in {"container", "func", "div_if", "if", "loop", "other"}
    stack: list[tuple[str, bool, int]] = []
    early_return_lines: list[tuple[int, str]] = []
    pending_header: tuple[str, bool, int] | None = None
    header_buf = ""

    _re_container_hdr = re.compile(
        r"^\s*(?:inline\s+)?namespace\b"
        r"|^\s*extern\s+(?:\"[^\"]*\"|'[^']*')\s*$"
        r"|^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct|union|enum(?:\s+class|\s+struct)?)\b"
    )

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue

        # Detect single-line guarded `__syncthreads()` without braces:
        # e.g. `if (active) __syncthreads();`
        m_inline_sync = re.match(r"^(?:else\s+)?if\s*\((.+?)\)\s*__syncthreads(?:_count|_and|_or)?\s*\(", stripped)
        if m_inline_sync:
            cond = m_inline_sync.group(1)
            if _RE_SRC_DIVERGENT_COND.search(cond):
                blockers.append({
                    "code": "DIVERGENT_SYNCTHREADS",
                    "severity": "ERROR",
                    "line": lineno,
                    "location": f"line {lineno}",
                    "message": (
                        f"`__syncthreads()` guarded by divergent condition `if ({cond.strip()})` at line {lineno} "
                        "risks a CTA deadlock on odd-tile / tail shapes. Use a CTA-uniform loop bound and keep "
                        "`__syncthreads()` outside the active/tail guard."
                    ),
                })

        # Detect single-line guarded early return without braces:
        # e.g. `if (!active) return;` or `if (row >= N) return;`
        m_inline_ret = re.match(r"^(?:else\s+)?if\s*\((.+?)\)\s*return\b", stripped)
        if m_inline_ret:
            cond = m_inline_ret.group(1)
            if _RE_SRC_DIVERGENT_COND.search(cond):
                early_return_lines.append((lineno, cond.strip()))

        # Detect `if (...) {` or `else if (...) {` or `else {` or `for (...) {`
        m_if = re.match(r"^(?:else\s+)?if\s*\((.+)\)\s*\{?\s*$", stripped)
        m_else = re.match(r"^\}?\s*else\s*\{?\s*$", stripped)
        m_loop = re.match(r"^(?:for|while)\s*\((.+)\)\s*\{?\s*$", stripped)

        if "__syncthreads" in stripped and not m_inline_sync:
            # Check if currently inside a divergent `if` / `else` branch
            div_ancestor = next((entry for entry in reversed(stack) if entry[0] == "div_if"), None)
            if div_ancestor is not None:
                blockers.append({
                    "code": "DIVERGENT_SYNCTHREADS",
                    "severity": "ERROR",
                    "line": lineno,
                    "location": f"line {lineno}",
                    "message": (
                        f"`__syncthreads()` at line {lineno} is nested inside divergent guard opened at "
                        f"line {div_ancestor[2]}. Move barrier outside the divergent branch so all CTA threads arrive uniformly."
                    ),
                })
            elif early_return_lines:
                ret_line, ret_cond = early_return_lines[-1]
                blockers.append({
                    "code": "DIVERGENT_SYNCTHREADS",
                    "severity": "ERROR",
                    "line": lineno,
                    "location": f"line {lineno}",
                    "message": (
                        f"`__syncthreads()` at line {lineno} follows divergent early return `if ({ret_cond}) return;` "
                        f"at line {ret_line}. Threads exiting early will deadlock the remaining CTA threads at the barrier."
                    ),
                })

        # Track standalone `return;` directly inside a divergent `if` block
        if re.match(r"^return\b", stripped):
            div_ancestor = next((entry for entry in reversed(stack) if entry[0] == "div_if"), None)
            if div_ancestor is not None:
                early_return_lines.append((lineno, f"guard at line {div_ancestor[2]}"))

        # Classify headers for brace matching
        if m_if and "{" not in stripped:
            cond = m_if.group(1)
            is_div = bool(_RE_SRC_DIVERGENT_COND.search(cond))
            pending_header = ("div_if" if is_div else "if", is_div, lineno)
        elif m_else and "{" not in stripped:
            pending_header = ("if", False, lineno)
        elif m_loop and "{" not in stripped:
            pending_header = ("loop", False, lineno)
        elif stripped.endswith(";") and pending_header is not None:
            pending_header = None

        # Process braces on this line while tracking statement header text
        in_func = any(entry[0] == "func" for entry in stack)
        for ch in line:
            if ch == "{":
                hdr = header_buf.strip()
                header_buf = ""
                if pending_header is not None:
                    stack.append(pending_header)
                    pending_header = None
                elif m_if:
                    cond = m_if.group(1)
                    is_div = bool(_RE_SRC_DIVERGENT_COND.search(cond))
                    stack.append(("div_if" if is_div else "if", is_div, lineno))
                    m_if = None
                elif m_else:
                    stack.append(("if", False, lineno))
                    m_else = None
                elif m_loop:
                    stack.append(("loop", False, lineno))
                    m_loop = None
                elif not in_func:
                    # Distinguish container scopes (`namespace`, `extern "C"`, `struct`/`class`)
                    # from function body scopes so early_return_lines never leaks across siblings.
                    if _re_container_hdr.search(hdr) and "(" not in hdr:
                        stack.append(("container", False, lineno))
                    else:
                        early_return_lines = []
                        stack.append(("func", False, lineno))
                        in_func = True
                else:
                    stack.append(("other", False, lineno))
            elif ch == "}":
                header_buf = ""
                if stack:
                    popped = stack.pop()
                    if popped[0] == "func" or not stack:
                        early_return_lines = []
                    in_func = any(entry[0] == "func" for entry in stack)
            elif ch == ";":
                header_buf = ""
            else:
                header_buf += ch

    return blockers


def _lint_blackwell_antipatterns(
    *,
    source_text: str | None,
    ptx_text: str | None,
    arch: str,
    kernel_rec: Mapping[str, Any],
    allow_spills: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Static Blackwell anti-pattern linter returning `(blockers, warnings)`."""
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    lmem = int(kernel_rec.get("local_mem_bytes") or 0)
    sp_st = int(kernel_rec.get("spill_stores") or 0)
    sp_ld = int(kernel_rec.get("spill_loads") or 0)
    stack = int(kernel_rec.get("stack_bytes") or 0)
    regs = kernel_rec.get("registers")

    if sp_st > 0 or sp_ld > 0 or lmem > 0:
        item = {
            "code": "LOCAL_MEM_SPILLS",
            "severity": "WARNING" if allow_spills else "ERROR",
            "message": (
                f"Register/local-memory spills detected (lmem={lmem} B, stack={stack} B, "
                f"spill_stores={sp_st} B, spill_loads={sp_ld} B, regs={regs}). "
                "Shrink live accumulator state or adjust __launch_bounds__ before benchmarking on GPU."
            ),
        }
        if allow_spills:
            warnings.append(item)
        else:
            blockers.append(item)

    if source_text and _RE_SW_F16_SOURCE.search(source_text):
        warnings.append({
            "code": "SW_FP16_BIT_LOOP",
            "severity": "WARNING",
            "message": (
                "Possible software FP16/BF16 bit-unpacking loop detected in source (0x7c00/0x03ff/0x7fff shift masks); "
                "replace with native hardware __half2float / cvt.f32.f16 / cvt.rn.f16x2.* instructions."
            ),
        })
    elif ptx_text:
        bit_hits = len(_RE_PTX_FP16_BITLOOP.findall(ptx_text))
        cvt_hits = len(_RE_PTX_CVT_F16.findall(ptx_text))
        if bit_hits >= 2 and cvt_hits == 0:
            warnings.append({
                "code": "SW_FP16_BIT_LOOP",
                "severity": "WARNING",
                "message": (
                    f"Detected {bit_hits} FP16-style bitmask ops (0x7c00/0x3ff/0x7fff) with 0 native half cvt ops; "
                    "verify you are not emulating FP16/BF16 conversion in integer ALU."
                ),
            })

    if ptx_text:
        # Missing L2::evict_first on large Blackwell weight-streaming kernels.
        # Skip L2-beneficial KV-cache/attention kernels, intentionally L2-resident `_l2` / evict_last kernels,
        # and exclude 128-bit .v4.{u32,b32,f32,s32} loads because sm_120a/sm_121a ptxas forbids .L2::evict_first
        # on 128-bit .v4.u32 vector loads.
        raw_short = str(kernel_rec.get("short_name") or "")
        raw_kern = str(kernel_rec.get("kernel") or "")
        dem_short = demangle_short_name(raw_kern) if raw_kern else ""
        k_ident = f"{raw_short} {dem_short} {raw_kern}"
        is_kv_cache_kernel = bool(_RE_KV_CACHE_KERNEL.search(k_ident))
        is_l2_resident_kernel = bool(
            _RE_L2_RESIDENT_KERNEL.search(k_ident)
            or _RE_PTX_EVICT_LAST.search(ptx_text)
        )
        if arch.startswith(("sm_120", "sm_121")) and not is_kv_cache_kernel and not is_l2_resident_kernel:
            eligible_ld_gl = 0
            for ln in ptx_text.splitlines():
                m_ld = _RE_PTX_LD_GLOBAL_LINE.match(ln)
                if not m_ld:
                    continue
                opcode = m_ld.group(1)
                if _RE_PTX_LD_V4_32.search(opcode):
                    continue
                eligible_ld_gl += 1
            evict_first = len(_RE_PTX_EVICT_FIRST.findall(ptx_text))
            has_heavy_math = bool(_RE_PTX_COMPUTE_HEAVY.search(ptx_text))
            if eligible_ld_gl >= 12 and has_heavy_math and evict_first == 0:
                warnings.append({
                    "code": "MISSING_L2_EVICT_FIRST",
                    "severity": "WARNING",
                    "message": (
                        f"Streaming compute kernel has {eligible_ld_gl} non-v4.32 global loads on {arch} with 0 L2::evict_first hints; "
                        "tag cold weight streams with L2::evict_first to avoid thrashing hot activations/KV in L2."
                    ),
                })

        # Unguarded shared-memory store+load hazard
        ext = extract_litmus_params_from_ptx(ptx_text)
        if "shared_mem_rw_no_barrier" in (ext.get("detected_primitives") or []):
            blockers.append({
                "code": "UNGUARDED_SMEM_HAZARD",
                "severity": "ERROR",
                "message": (
                    "Kernel has both st.shared and ld.shared with ZERO bar.sync/bar.red/bar.warp.sync/mbarrier "
                    "instructions (cross-warp shared-memory data race hazard)."
                ),
            })

        # Predicated `@p bar.sync` PTX deadlock check
        blockers.extend(_lint_predicated_bar_sync_ptx(ptx_text))

    # Divergent `__syncthreads()` / early-return-before-barrier CUDA source check
    if source_text:
        blockers.extend(_lint_divergent_syncthreads_source(source_text))

    return blockers, warnings


def _baseline_resources(data: Any, kernel: str) -> Mapping[str, Any]:
    """Resolve the same instantiation even when resource pressure changes the row order."""
    if not isinstance(data, Mapping):
        raise ValueError("Expected a JSON object.")
    rows = data.get("matched_entries") or data.get("kernels")
    if rows is not None:
        if not isinstance(rows, list) or not rows or not all(isinstance(row, Mapping) for row in rows):
            raise ValueError("Expected a nonempty array of kernel records.")
        matches = [row for row in rows if row.get("kernel") == kernel]
        if len(matches) == 1:
            metrics = matches[0]
        elif len(rows) == 1:
            metrics = rows[0]
        else:
            raise ValueError(f"No unique baseline row for {kernel!r}.")
    else:
        metrics = data.get("resources", data.get("kernel_metrics", data))
    keys = ("registers", "local_mem_bytes", "spill_stores", "spill_loads")
    if not isinstance(metrics, Mapping) or not any(k in metrics for k in keys):
        raise ValueError("No baseline resource metrics.")
    for key in keys:
        value = metrics.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"Invalid baseline {key}.")
    return metrics


def run_dev_check(
    target_path: str | Path,
    *,
    arch: str | None = None,
    chip: str | None = None,
    entry: str | None = None,
    baseline_path: str | Path | None = None,
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    allow_blackwell_shims: bool = False,
    strict_bra_uni: bool = False,
    allow_spills: bool = False,
    include_sass: bool = False,
    evtchk_bin: str | Path | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    check_s: int = DEFAULT_CHECK_S,
    out_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., Any] | None = None,
    ptxas_13_0: str | Path | None = None,
    ptxas_13_1: str | Path | None = None,
    ptxas_log_13_0: str | Path | None = None,
    ptxas_log_13_1: str | Path | None = None,
) -> dict[str, Any]:
    """Fast CPU-only inner-loop check (`cuda-xray dev-check`) -> `GO_TO_GPU` or `FIX_BEFORE_GPU`."""
    t0 = time.perf_counter()
    path = Path(target_path)
    if not path.is_file():
        return {
            "schema": DEV_CHECK_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"Input file not found: {path}",
            "exit_code": 1,
        }

    ext = path.suffix.lower()
    if ext not in (".cu", ".ptx"):
        return {
            "schema": DEV_CHECK_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"dev-check expects a .cu or .ptx file, got {ext!r}.",
            "exit_code": 1,
        }

    norm_arch = normalize_arch(arch or (resolve_chip_profile(chip).arch if chip else "sm_120a"))
    ptx_slices: dict[str, str] = {}
    an = analyze_file(
        path,
        arch=norm_arch,
        chip=chip,
        block_threads=block_threads,
        dynamic_smem_bytes=dynamic_smem_bytes,
        kernel_filter=re.escape(entry) if entry else None,
        include_dirs=include_dirs,
        defines=defines,
        extra_nvcc_flags=nvcc_flags,
        cache_dir=cache_dir,
        use_cache=use_cache,
        include_sass=include_sass,
        dev_mode=True,
        ptx_slices=ptx_slices,
    )
    if not an.get("ok"):
        return {
            "schema": DEV_CHECK_SCHEMA,
            "ok": False,
            "verdict": "FIX_BEFORE_GPU",
            "input": str(path),
            "arch": norm_arch,
            "error": an.get("error") or "Offline compilation/analysis failed.",
            "blockers": [{"code": "COMPILE_OR_ANALYZE_FAILED", "severity": "ERROR", "message": str(an.get("error"))}],
            "warnings": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "exit_code": 2,
        }

    kernels = an.get("kernels") or []

    def _kernel_pressure_key(k: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
        sp = int(k.get("spill_stores") or 0) + int(k.get("spill_loads") or 0)
        lm = int(k.get("local_mem_bytes") or 0)
        st = int(k.get("stack_bytes") or 0)
        rg = int(k.get("registers") or 0)
        sm = int(k.get("smem_bytes") or 0)
        return (sp, lm, st, rg, sm)

    sorted_kernels = sorted(sorted(kernels, key=lambda k: k["kernel"]), key=_kernel_pressure_key, reverse=True)
    matched_entries: list[dict[str, Any]] = []
    for k in sorted_kernels:
        k_occ = k.get("occupancy") or {}
        k_lim = k_occ.get("limiter") or k_occ.get("limiting_factors")
        matched_entries.append({
            "kernel": k["kernel"],
            "short_name": k["short_name"],
            "registers": k.get("registers"),
            "smem_bytes": k.get("smem_bytes"),
            "local_mem_bytes": int(k.get("local_mem_bytes") or 0),
            "stack_bytes": int(k.get("stack_bytes") or 0),
            "spill_stores": int(k.get("spill_stores") or 0),
            "spill_loads": int(k.get("spill_loads") or 0),
            "theoretical_occupancy_pct": k_occ.get("theoretical_occupancy_pct"),
            "occupancy_limiter": ",".join(str(x) for x in k_lim) if isinstance(k_lim, list) else k_lim,
        })

    selected_k = sorted_kernels[0]
    if entry and len(sorted_kernels) > 1:
        for k in sorted_kernels:
            if k["kernel"] == entry:
                selected_k = k
                break

    source_text = path.read_text(encoding="utf-8", errors="replace") if ext == ".cu" else None

    # Lint and verify the same snapshot used for analysis, even with a
    # disabled or unwritable cache. Do not recompile with different flags.
    sliced_ptx = ptx_slices.get(selected_k["kernel"])
    blockers, warnings = _lint_blackwell_antipatterns(
        source_text=source_text,
        ptx_text=sliced_ptx,
        arch=norm_arch,
        kernel_rec=selected_k,
        allow_spills=allow_spills,
    )
    # When --entry matches multiple template instantiations, surface spills on other instantiations too.
    if len(sorted_kernels) > 1:
        for other_k in sorted_kernels:
            if other_k["kernel"] == selected_k["kernel"]:
                continue
            other_ptx = ptx_slices.get(other_k["kernel"])
            if other_ptx:
                other_blockers, _ = _lint_blackwell_antipatterns(
                    source_text=None, ptx_text=other_ptx, arch=norm_arch, kernel_rec={}, allow_spills=True,
                )
                blockers.extend(dict(item, kernel=other_k["kernel"]) for item in other_blockers)
            o_lmem = int(other_k.get("local_mem_bytes") or 0)
            o_st = int(other_k.get("spill_stores") or 0)
            o_ld = int(other_k.get("spill_loads") or 0)
            if o_st > 0 or o_ld > 0 or o_lmem > 0:
                item = {
                    "code": "LOCAL_MEM_SPILLS",
                    "severity": "WARNING" if allow_spills else "ERROR",
                    "message": (
                        f"Matched instantiation `{other_k['kernel']}` has spills "
                        f"(lmem={o_lmem} B, spill_stores={o_st} B, spill_loads={o_ld} B, regs={other_k.get('registers')})."
                    ),
                }
                if allow_spills:
                    warnings.append(item)
                else:
                    blockers.append(item)

    # Optional baseline comparison (registers & spill regression detection)
    baseline_diff: dict[str, Any] | None = None
    if baseline_path is not None:
        bp = Path(baseline_path)
        if not bp.is_file():
            return {
                "schema": DEV_CHECK_SCHEMA,
                "ok": False,
                "verdict": "INVALID_INPUT",
                "error": f"Baseline file not found: {bp}",
                "exit_code": 1,
            }
        try:
            if bp.suffix.lower() == ".json":
                baseline = json.loads(bp.read_text(encoding="utf-8"))
            else:
                baseline = analyze_file(
                    bp, arch=norm_arch, chip=chip, block_threads=block_threads,
                    dynamic_smem_bytes=dynamic_smem_bytes,
                    kernel_filter=re.escape(entry) if entry else None,
                    include_dirs=include_dirs, defines=defines, extra_nvcc_flags=nvcc_flags,
                    cache_dir=cache_dir, use_cache=use_cache, include_sass=False, dev_mode=True,
                )
                if not baseline.get("ok"):
                    raise ValueError(baseline.get("error") or "Analysis failed.")
            b_k = _baseline_resources(baseline, selected_k["kernel"])
        except (OSError, ValueError, RecursionError) as exc:
            return {
                "schema": DEV_CHECK_SCHEMA, "ok": False, "verdict": "INVALID_INPUT",
                "error": f"Invalid baseline {bp}: {exc}", "exit_code": 1,
            }

        b_regs = b_k.get("registers")
        if bp.suffix.lower() == ".ptx" and b_regs is None:
            warnings.append({
                "code": "BASELINE_PTX_NO_REGCOUNTS",
                "severity": "WARNING",
                "message": (
                    f"Baseline `{bp.name}` is raw .ptx without physical ptxas register counts "
                    "(baseline_registers=null). Pass a previous `dev-check` .json or .cu file for exact register diffs."
                ),
            })
        b_lmem = int(b_k.get("local_mem_bytes") or 0)
        b_sp_st = int(b_k.get("spill_stores") or 0)
        b_sp_ld = int(b_k.get("spill_loads") or 0)
        c_regs = selected_k.get("registers")
        c_lmem = int(selected_k.get("local_mem_bytes") or 0)
        c_sp_st = int(selected_k.get("spill_stores") or 0)
        c_sp_ld = int(selected_k.get("spill_loads") or 0)

        spill_regressed = (c_lmem > b_lmem) or (c_sp_st > b_sp_st) or (c_sp_ld > b_sp_ld)
        reg_delta = (int(c_regs) - int(b_regs)) if (c_regs is not None and b_regs is not None) else None
        baseline_diff = {
            "baseline_path": str(bp),
            "baseline_registers": b_regs,
            "candidate_registers": c_regs,
            "register_delta": reg_delta,
            "baseline_lmem_bytes": b_lmem,
            "candidate_lmem_bytes": c_lmem,
            "baseline_spill_bytes": b_sp_st + b_sp_ld,
            "candidate_spill_bytes": c_sp_st + c_sp_ld,
            "spill_regression": spill_regressed,
        }
        if spill_regressed:
            blockers.append({
                "code": "SPILL_REGRESSION",
                "severity": "ERROR",
                "message": (
                    f"Spill regression vs baseline {bp.name}: lmem {b_lmem}->{c_lmem} B, "
                    f"spills {b_sp_st + b_sp_ld}->{c_sp_st + c_sp_ld} B."
                ),
            })
        elif reg_delta is not None and reg_delta >= 16:
            warnings.append({
                "code": "REGISTER_INCREASE",
                "severity": "WARNING",
                "message": f"Register count increased by +{reg_delta} vs baseline ({b_regs} -> {c_regs} regs/thread).",
            })

    # Verify each applicable match. A high-pressure ALU-only variant must
    # not suppress the sync check on another matched instantiation.
    sync_results = {}
    for kernel in sorted_kernels:
        vsg = kernel.get("verify_sync_gate") or {}
        name = kernel["kernel"]
        if not vsg.get("applicable"):
            sync_results[name] = {
                "ran": False, "status": "SKIPPED_PURE_ALU",
                "reason": vsg.get("reason") or "Pure ALU/register kernel; verify-sync skipped.",
            }
            continue
        resolved_evtchk, _ = discover_evtchk(explicit=evtchk_bin, env=env)
        if not resolved_evtchk:
            remediation = (
                "Install Lean 4 + Lachesis evtchk into ~/.local/opt/{elan,lachesis} via "
                '`CUDA_VISIBLE_DEVICES="" ./scripts/install_lachesis_arm64.sh ~/.local/opt/lachesis` '
                "or run `cuda-xray verify-sync --install-hint`."
            )
            sync_results[name] = {
                "ran": False, "status": "EVTCHK_NOT_FOUND",
                "reason": "Sync primitives detected, but Lachesis evtchk binary not found on host.",
                "install_remediation": remediation,
            }
            required = bool(evtchk_bin or strict_bra_uni or (env if env is not None else os.environ).get("CUDA_XRAY_EVTCHK"))
            msg = (
                f"EVTCHK_NOT_FOUND: Sync primitives detected in {name}, but Lachesis evtchk was not found "
                f"on PATH or portable ~/.local/opt/lachesis fallbacks. {remediation}"
            )
            (blockers if required else warnings).append({
                "code": "EVTCHK_NOT_FOUND", "severity": "ERROR" if required else "WARNING",
                "message": msg,
                "install_remediation": remediation,
            })
            print(f"[cuda-xray WARNING] {msg}", file=sys.stderr)
            continue
        if name not in ptx_slices:
            sync_results[name] = {"ran": False, "status": "PTX_UNAVAILABLE"}
            blockers.append({"code": "PTX_UNAVAILABLE", "severity": "ERROR",
                             "message": f"Cannot verify sync without the analyzed PTX for {name}."})
            continue
        with tempfile.TemporaryDirectory(prefix="cuda_xray_check_") as tmp:
            snapshot = Path(tmp) / "kernel.ptx"
            snapshot.write_text(ptx_slices[name], encoding="utf-8")
            vs = verify_sync_from_ptx(
                ptx_path=snapshot, entry=name, allow_blackwell_shims=allow_blackwell_shims,
                cache_dir=cache_dir if use_cache else "off",
                strict_bra_uni=strict_bra_uni, timeout_s=timeout_s, check_s=check_s,
                evtchk_bin=resolved_evtchk, env=env, run_fn=run_fn,
            )
        vstat = vs.get("verification_status") or "BLOCKED_UNSUPPORTED_OP"
        mode_a = vs.get("mode_a") or {}
        sync_results[name] = {
            "ran": True, "ok": bool(vs.get("ok")), "status": vstat, "code": vs.get("code"),
            "decode_mode": mode_a.get("decode_mode"), "normalized_ops": mode_a.get("normalized_ops") or [],
            "matched_templates": vs.get("matched_templates") or [],
            "failed_templates": (vs.get("mode_b") or {}).get("failed_templates") or [],
            "refusal_reason": mode_a.get("refusal_reason") or mode_a.get("error") or vs.get("error"),
            "elapsed_ms": vs.get("elapsed_ms"),
        }
        if not vs.get("ok"):
            detail = sync_results[name]["refusal_reason"] or sync_results[name]["failed_templates"]
            blockers.append({
                "code": f"VERIFY_SYNC_{vstat}", "severity": "ERROR",
                "message": f"verify-sync failed for {name} ({vstat}, code={vs.get('code')}): {detail}",
            })
    sync_block = sync_results[selected_k["kernel"]]

    # Pre-GPU Lean 4 formal proof eligibility (surfaces provable sync/OOB/indexing/exactness
    # kernels before batched GPU runs; auto-skips unprovable FP approx kernels cleanly).
    lean_pre_gate = assess_lean_proof_pre_gpu_gate(
        sliced_ptx,
        kernel_name=selected_k["kernel"],
        arch=norm_arch,
        input_path=str(path),
        input_kind="ptx" if ext == ".ptx" else "cu",
        source_text=source_text,
        env=env,
    )
    if lean_pre_gate.get("warning_code") == "LEAN_TOOLCHAIN_MISSING":
        lean_msg = (
            f"LEAN_TOOLCHAIN_MISSING: Kernel `{selected_k['kernel']}` is eligible for pre-GPU Lean 4 "
            f"verification ({lean_pre_gate.get('kernel_class')}), but Lean 4 (`lean`/`lake`) or Lachesis "
            f".olean cache was not found. {lean_pre_gate.get('install_remediation') or ''}"
        ).strip()
        warnings.append({
            "code": "LEAN_TOOLCHAIN_MISSING",
            "severity": "WARNING",
            "message": lean_msg,
            "install_remediation": lean_pre_gate.get("install_remediation"),
        })
        print(f"[cuda-xray WARNING] {lean_msg}", file=sys.stderr)

    verdict = "GO_TO_GPU" if not blockers else "FIX_BEFORE_GPU"
    occ = selected_k.get("occupancy") or {}
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    lim_raw = occ.get("limiter") or occ.get("limiting_factors")
    occ_limiter = ",".join(str(x) for x in lim_raw) if isinstance(lim_raw, list) else lim_raw
    result: dict[str, Any] = {
        "schema": DEV_CHECK_SCHEMA,
        "ok": verdict == "GO_TO_GPU",
        "mode": "dev",
        "verdict": verdict,
        "input": str(path),
        "arch": norm_arch,
        "kernel": selected_k["kernel"],
        "short_name": selected_k["short_name"],
        "matched_entry_count": len(matched_entries),
        "matched_entries": matched_entries,
        "resources": {
            "registers": selected_k.get("registers"),
            "smem_bytes": selected_k.get("smem_bytes"),
            "local_mem_bytes": selected_k.get("local_mem_bytes"),
            "stack_bytes": selected_k.get("stack_bytes"),
            "spill_stores": selected_k.get("spill_stores"),
            "spill_loads": selected_k.get("spill_loads"),
            "theoretical_occupancy_pct": occ.get("theoretical_occupancy_pct"),
            "occupancy_limiter": occ_limiter,
        },
        "cache_hits": an.get("cache_hits") or {},
        "baseline_diff": baseline_diff,
        "verify_sync": sync_block,
        "verify_sync_by_kernel": sync_results,
        "lean_proof": lean_pre_gate,
        "blockers": blockers,
        "warnings": warnings,
        "elapsed_ms": elapsed_ms,
        "runtime_verified": False,
        "exit_code": 0 if verdict == "GO_TO_GPU" else 2,
    }
    result["summary_text"] = format_dev_check_summary(result)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def format_dev_check_summary(res: Mapping[str, Any]) -> str:
    """Compact human/agent summary for `cuda-xray dev-check`."""
    verdict = res.get("verdict", "FIX_BEFORE_GPU")
    if verdict == "INVALID_INPUT":
        return f"dev-check INVALID_INPUT: {res.get('error')}"
    r = res.get("resources") or {}
    vs = res.get("verify_sync") or {}
    lines = [
        f"=== CUDA X-Ray DEV-CHECK: {verdict} ({res.get('elapsed_ms', 0):.0f} ms) ===",
        f"Kernel: {res.get('short_name')} ({res.get('arch')}) | Input: {Path(str(res.get('input', ''))).name}",
        (
            f"Resources: regs={r.get('registers')}, smem={r.get('smem_bytes')} B, "
            f"lmem={r.get('local_mem_bytes')} B, spills={r.get('spill_stores')}/{r.get('spill_loads')} B, "
            f"occ={r.get('theoretical_occupancy_pct')}% ({r.get('occupancy_limiter')})"
        ),
        f"Sync Pre-Gate: {vs.get('status')} (templates={vs.get('matched_templates', [])})",
    ]
    matched_entries = res.get("matched_entries") or []
    if len(matched_entries) > 1:
        lines.append(f"Matched Entries ({len(matched_entries)}, sorted worst spills/regs first):")
        for me in matched_entries[:8]:
            lines.append(
                f"  - {me.get('kernel')} | regs={me.get('registers')}, smem={me.get('smem_bytes')} B, "
                f"lmem={me.get('local_mem_bytes')} B, spills={me.get('spill_stores')}/{me.get('spill_loads')} B, "
                f"occ={me.get('theoretical_occupancy_pct')}%"
            )
    bd = res.get("baseline_diff")
    if isinstance(bd, Mapping):
        lines.append(
            f"Baseline Diff: regs {bd.get('baseline_registers')}->{bd.get('candidate_registers')} "
            f"(delta {bd.get('register_delta')}), spills {bd.get('baseline_spill_bytes')}->{bd.get('candidate_spill_bytes')} B"
        )
    for b in res.get("blockers") or []:
        loc = f" ({b['location']})" if b.get("location") else ""
        lines.append(f"[BLOCKER] {b['code']}{loc}: {b['message']}")
    for w in res.get("warnings") or []:
        lines.append(f"[WARN]    {w['code']}: {w['message']}")
    if verdict == "GO_TO_GPU":
        lines.append("Next: Run quick GPU correctness + timing check; run `cuda-xray graduate` ONLY if gain >= +3%.")
    else:
        lines.append("Next: Fix blocker(s) above on CPU and re-run `cuda-xray dev-check` before touching a GPU.")
    return "\n".join(lines)


def run_check(
    target_path: str | Path,
    *,
    arch: str | None = None,
    chip: str | None = None,
    target_arch: str | None = None,
    target_chip: str | None = None,
    entry: str | None = None,
    baseline_path: str | Path | None = None,
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    allow_blackwell_shims: bool = False,
    strict_bra_uni: bool = False,
    allow_spills: bool = False,
    include_sass: bool = False,
    evtchk_bin: str | Path | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    state_file: str | Path | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    check_s: int = DEFAULT_CHECK_S,
    out_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., Any] | None = None,
    ptxas_13_0: str | Path | None = None,
    ptxas_13_1: str | Path | None = None,
    ptxas_log_13_0: str | Path | None = None,
    ptxas_log_13_1: str | Path | None = None,
) -> dict[str, Any]:
    """Unified CPU pre-gate (`cuda-xray check`): fast `<0.5s` `dev-check` + `verify-sync` + optional `arch-check`."""
    res = run_dev_check(
        target_path,
        arch=arch,
        chip=chip,
        entry=entry,
        baseline_path=baseline_path,
        block_threads=block_threads,
        dynamic_smem_bytes=dynamic_smem_bytes,
        include_dirs=include_dirs,
        defines=defines,
        nvcc_flags=nvcc_flags,
        allow_blackwell_shims=allow_blackwell_shims,
        strict_bra_uni=strict_bra_uni,
        allow_spills=allow_spills,
        include_sass=include_sass,
        evtchk_bin=evtchk_bin,
        cache_dir=cache_dir,
        use_cache=use_cache,
        timeout_s=timeout_s,
        check_s=check_s,
        out_path=None,
        env=env,
        run_fn=run_fn,
    )

    arch_check_res: dict[str, Any] | None = None
    if res.get("verdict") != "INVALID_INPUT" and (target_arch is not None or target_chip is not None):
        from .arch_check import check_arch_portability

        src_arch_arg = res.get("arch") or arch or "sm_120a"
        ac = check_arch_portability(
            input_path=Path(target_path),
            source_arch=src_arch_arg if not chip else None,
            source_chip=chip,
            target_arch=target_arch,
            target_chip=target_chip,
        )
        arch_check_res = ac
        res["arch_check"] = ac
        if not ac.get("ok"):
            res.setdefault("blockers", []).append({
                "code": "ARCH_CHECK_FAILED",
                "severity": "ERROR",
                "message": (
                    f"Cross-arch portability check failed for target {target_chip or target_arch}: "
                    f"{'; '.join(str(e) for e in (ac.get('errors') or ['incompatible architecture']))}"
                ),
            })
            res["verdict"] = "FIX_BEFORE_GPU"
            res["ok"] = False
            res["exit_code"] = 2

    ptxas_diff_res: dict[str, Any] | None = None
    if res.get("verdict") != "INVALID_INPUT" and any(
        x is not None for x in (ptxas_13_0, ptxas_13_1, ptxas_log_13_0, ptxas_log_13_1)
    ):
        from .ptxas_diff import diff_ptxas_logs, diff_ptxas_toolchains

        diff_arch = target_arch or res.get("arch") or arch or "sm_121a"
        if ptxas_log_13_0 is not None or ptxas_log_13_1 is not None:
            if ptxas_log_13_0 is None or ptxas_log_13_1 is None:
                res.setdefault("blockers", []).append({
                    "code": "PTXAS_DIFF_INCOMPLETE_LOGS",
                    "severity": "ERROR",
                    "message": "Both --ptxas-log-13-0 and --ptxas-log-13-1 are required for dual-ptxas log diff.",
                })
                res["verdict"] = "FIX_BEFORE_GPU"
                res["ok"] = False
                res["exit_code"] = 2
            else:
                txt_a = Path(ptxas_log_13_0).read_text(encoding="utf-8", errors="replace") if Path(str(ptxas_log_13_0)).is_file() else str(ptxas_log_13_0)
                txt_b = Path(ptxas_log_13_1).read_text(encoding="utf-8", errors="replace") if Path(str(ptxas_log_13_1)).is_file() else str(ptxas_log_13_1)
                ptxas_diff_res = diff_ptxas_logs(
                    txt_a,
                    txt_b,
                    arch=diff_arch,
                    block_threads=block_threads,
                    dynamic_smem_bytes=dynamic_smem_bytes,
                    entry=entry,
                )
        else:
            ptxas_diff_res = diff_ptxas_toolchains(
                Path(target_path),
                arch=diff_arch,
                ptxas_a=ptxas_13_0,
                ptxas_b=ptxas_13_1,
                block_threads=block_threads,
                dynamic_smem_bytes=dynamic_smem_bytes,
                entry=entry,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                env=env,
                run_fn=run_fn,
            )
        if ptxas_diff_res is not None:
            res["ptxas_diff"] = ptxas_diff_res
            for clue in ptxas_diff_res.get("spill_clues") or []:
                res.setdefault("warnings", []).append({
                    "code": str(clue.get("code") or "PTXAS_SPILL_CLUE"),
                    "severity": "WARN",
                    "message": str(clue.get("message") or "Unconfirmed dual-ptxas spill clue; verify via SASS or ncu."),
                })
            for reg in ptxas_diff_res.get("regressions") or []:
                if reg.get("code") in ("REGISTER_CLIFF_REGRESSION", "OCCUPANCY_REGRESSION"):
                    res.setdefault("warnings", []).append({
                        "code": str(reg["code"]),
                        "severity": "WARN",
                        "message": str(reg.get("message") or "Dual-ptxas occupancy/cliff regression."),
                    })
            if ptxas_diff_res.get("verdict") == "INCONCLUSIVE":
                res.setdefault("warnings", []).append({
                    "code": "PTXAS_DIFF_INCONCLUSIVE",
                    "severity": "WARN",
                    "message": "; ".join(
                        str(f.get("message") or f.get("code"))
                        for f in (ptxas_diff_res.get("findings") or [])
                    ) or "Dual-ptxas diff was inconclusive.",
                })

    if state_file is not None and res.get("verdict") in ("GO_TO_GPU", "FIX_BEFORE_GPU"):
        st = _load_session_state(state_file)
        k_key = str(entry or res.get("short_name") or res.get("kernel") or "")
        if k_key:
            st["checked_kernels"][k_key] = res["verdict"]
            _save_session_state(state_file, st)

    if res.get("verdict") == "GO_TO_GPU":
        k_entry = entry or res.get("short_name") or "my_kernel"
        res["recommended_next_command"] = (
            f"cuda-xray race --baseline base_{k_entry}.cu --candidate {target_path} "
            f"--arch {res.get('arch', arch or 'sm_120a')} --entry {k_entry}"
        )
    elif res.get("verdict") == "FIX_BEFORE_GPU":
        res["recommended_next_command"] = (
            f'CUDA_VISIBLE_DEVICES="" cuda-xray check {target_path} --arch {res.get("arch", arch or "sm_120a")}'
            + (f" --entry {entry}" if entry else "")
        )

    res["summary_text"] = format_dev_check_summary(res)
    if arch_check_res is not None:
        ac_verdict = arch_check_res.get("verdict") or (
            "PORTABLE" if arch_check_res.get("portable", arch_check_res.get("ok")) else "NOT_PORTABLE"
        )
        res["summary_text"] += (
            f"\nArch-Check ({target_chip or target_arch}): "
            f"{'PASS' if arch_check_res.get('ok') else 'FAIL'} (verdict={ac_verdict})"
        )
    if ptxas_diff_res is not None:
        ps = ptxas_diff_res.get("summary") or {}
        res["summary_text"] += (
            f"\nDual-ptxas Diff ({ptxas_diff_res.get('arch')}): verdict={ptxas_diff_res.get('verdict')} "
            f"(clues={ps.get('kernels_with_spill_clues', 0)}, "
            f"hidden_in_b={ps.get('kernels_with_hidden_spill_clues', 0)}, "
            f"cliffs={ps.get('kernels_with_register_cliff_regressions', 0)}; unconfirmed compiler clues)"
        )
    if res.get("recommended_next_command"):
        res["summary_text"] += f"\nRECOMMENDED_NEXT_COMMAND: {res['recommended_next_command']}"
    if res.get("verdict") == "FIX_BEFORE_GPU":
        first_blocker = (res.get("blockers") or [{}])[0]
        trap_sym = (
            str(first_blocker.get("code") or "FIX_BEFORE_GPU")
            if isinstance(first_blocker, Mapping)
            else "FIX_BEFORE_GPU"
        )
        trap_why = (
            str(first_blocker.get("message") or "CPU pre-gate blocker")
            if isinstance(first_blocker, Mapping)
            else "CPU pre-gate blocker"
        )
        trap_tip = format_record_trap_tip(
            trap_id=f"{res.get('short_name') or 'kernel'}_{trap_sym.lower()}",
            arch=str(res.get("arch") or arch or "sm_120a"),
            op="<op>",
            symptom=trap_sym,
            why=trap_why,
            env=env,
        )
        if trap_tip:
            res["summary_text"] += f"\n  {trap_tip}"

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# 3. `cuda-xray graduate`: Strict Ship Gate for Winning Candidates (>= +3%)
# ---------------------------------------------------------------------------

def _extract_speedup_pct(pick_obj: Mapping[str, Any]) -> float | None:
    """Extract numeric speedup percentage from a `pick` JSON receipt (including pick/3 `winner_stats`)."""
    from .pick import PICK_SCHEMA

    if pick_obj.get("schema") == PICK_SCHEMA:
        # Match pick's decision statistic. The median and rounded display values
        # can be on the other side of a graduation threshold.
        stats = pick_obj.get("winner_stats")
        gain = stats.get("geom_speedup_pct_exact") if isinstance(stats, dict) else None
        return float(gain) if type(gain) in (int, float) and -math.inf < gain < math.inf else None

    pct_keys = (
        "speedup_pct",
        "geom_speedup_pct",
        "geom_speedup_pct_exact",
        "median_speedup_pct",
        "gain_pct",
        "delta_pct",
        "improvement_pct",
    )
    for key in pct_keys:
        val = pick_obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    # Check nested winner_stats (pick/3 schema), winner, summary, comparison, and comparisons[winner_label]
    candidates: list[Mapping[str, Any]] = []
    for sub_key in ("winner_stats", "winner", "summary", "comparison"):
        sub = pick_obj.get(sub_key)
        if isinstance(sub, Mapping):
            candidates.append(sub)
    w_lbl = pick_obj.get("winner_label")
    comps = pick_obj.get("comparisons")
    if isinstance(w_lbl, str) and isinstance(comps, Mapping) and isinstance(comps.get(w_lbl), Mapping):
        candidates.append(comps[w_lbl])
    for sub in candidates:
        for key in pct_keys:
            val = sub.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
        sp = sub.get("speedup")
        if isinstance(sp, (int, float)) and not isinstance(sp, bool):
            return (float(sp) - 1.0) * 100.0
    sp_top = pick_obj.get("speedup")
    if isinstance(sp_top, (int, float)) and not isinstance(sp_top, bool):
        return (float(sp_top) - 1.0) * 100.0
    return None


def _extract_kl_divergence(diff_obj: Mapping[str, Any]) -> float | None:
    for key in (
        "kl_delta",
        "kl_divergence",
        "mean_kl_delta_f64",
        "mean_kl_delta",
        "kl",
        "max_kl",
        "kl_vs_bf16",
    ):
        val = diff_obj.get(key)
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            s = val.strip().lower()
            if s in ("inf", "+inf", "infinity", "+infinity"):
                return float("inf")
            if s in ("-inf", "-infinity"):
                return float("-inf")
            if s == "nan":
                return float("nan")
            try:
                return float(s)
            except ValueError:
                continue
    return None


def _extract_e2e_speedup_pct(pick_obj: Mapping[str, Any]) -> float | None:
    for key in ("e2e_speedup_pct", "e2e_gain_pct", "prefill_speedup_pct", "throughput_gain_pct"):
        val = pick_obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _extract_control_samples_from_pick(
    pick_obj: Mapping[str, Any] | None,
    explicit_samples: Sequence[float] | None = None,
) -> tuple[list[float], float | None, str]:
    if explicit_samples:
        return [float(x) for x in explicit_samples], None, "control_samples"
    if not isinstance(pick_obj, Mapping):
        return [], None, "control_samples"
    for key in ("control_samples", "control_rounds", "baseline_control_samples"):
        raw = pick_obj.get(key)
        if isinstance(raw, list) and len(raw) >= 2:
            cand_v = pick_obj.get("candidate_rounds", pick_obj.get("candidate_metric"))
            return (
                [float(x) for x in raw if isinstance(x, (int, float)) and not isinstance(x, bool)],
                float(cand_v) if isinstance(cand_v, (int, float)) and not isinstance(cand_v, bool) else None,
                key,
            )
    pr = pick_obj.get("per_round_variant_us")
    base_lbl = pick_obj.get("baseline_label")
    if isinstance(pr, Mapping) and isinstance(base_lbl, str) and isinstance(pr.get(base_lbl), list):
        vals = [float(x) for x in pr[base_lbl] if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if len(vals) >= 2:
            return vals, None, "baseline_round_us"
    return [], None, "control_samples"


def _slot_evidence_errors(pick: dict[str, Any]) -> list[str]:
    """Reconcile the recorded measurement windows before replaying the winner."""
    from .pick import CLOCK_PRECISION_TOLERANCE_S, validate_slot_telemetry

    nonce = pick["run_nonce"]
    flush_mib = pick["l2_flush_mib"]
    cache = pick["actual_l2_bytes_observed"]
    if not isinstance(nonce, str) or not nonce:
        return ["missing pick run nonce"]
    if type(flush_mib) is not int or flush_mib <= 0 or type(cache) is not int or cache <= 0:
        return ["invalid L2 accounting"]
    required = max(128 * 1024**2 + 1, flush_mib * 1024**2, cache + 1)
    previous_end = 0.0
    for row in pick["raw_samples"]:
        slot = row["slot"]
        prefix = f"{nonce}:{slot}:"
        slot_nonce = row["run_nonce"]
        if not isinstance(slot_nonce, str) or not slot_nonce.startswith(prefix) or len(slot_nonce) == len(prefix):
            return [f"{slot}: measurement nonce does not belong to this slot"]
        lo, hi = row["controller_start_s"], row["controller_end_s"]
        start, end = row["measurement_start_s"], row["measurement_end_s"]
        tol = CLOCK_PRECISION_TOLERANCE_S
        if (any(type(t) not in (int, float) or not 0 < t < math.inf for t in (lo, hi, start, end))
                or lo > hi or start < previous_end or not lo - tol <= start < end <= hi + tol):
            return [f"{slot}: invalid or overlapping measurement window"]
        previous_end = end
        want = row["warmup_requested"]
        if (type(want) is not int or want < 1
                or any(type(row[k]) is not int or row[k] < want for k in ("warmup", "warmup_executed"))):
            return [f"{slot}: incomplete warmup"]
        if (type(row["l2_cache_bytes"]) is not int or row["l2_cache_bytes"] != cache
                or type(row["l2_flushed_bytes"]) is not int or row["l2_flushed_bytes"] < required):
            return [f"{slot}: insufficient or inconsistent L2 flush"]
        # pick/3 stores an empty list when the adapter supplied intervals only.
        sample = dict(row)
        if sample.get("telemetry_samples") == []:
            del sample["telemetry_samples"]
        errors, verified, _ = validate_slot_telemetry(
            sample, slot=slot, expected_device_uuid=pick["observed_device_uuid"],
            measurement_start_s=start, measurement_end_s=end,
            invocation_start_s=lo, invocation_end_s=hi,
        )
        if (errors or not verified or row["telemetry_provenance_ok"] is not True
                or row["telemetry_sample_count"] != len(row["telemetry_sample_intervals_s"])):
            return errors or [f"{slot}: inconsistent telemetry evidence"]
    return []


def _replay_values_close(expected: Any, actual: Any, *, rel_tol: float = 1e-9, abs_tol: float = 1e-12) -> bool:
    """Compare replayed pick values with float tolerance while keeping non-float types strict."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is bool and type(actual) is bool and expected == actual
    if isinstance(expected, int) and isinstance(actual, int):
        return expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        try:
            finite = math.isfinite(expected) and math.isfinite(actual)
        except OverflowError:
            return False
        return finite and math.isclose(expected, actual, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _replay_values_close(expected[k], actual[k], rel_tol=rel_tol, abs_tol=abs_tol)
            for k in expected
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _replay_values_close(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
            for a, b in zip(expected, actual)
        )
    return type(expected) is type(actual) and expected == actual


def _replay_pick_errors(pick: dict[str, Any], labels: list[str], hashes: dict[str, str]) -> list[str]:
    """Replay pick/3 using raw iteration samples, never the rounded round summaries."""
    import statistics
    from .pick import _select_winner, build_palindromic_schedule, evaluate_telemetry_drift

    samples, rounds = pick["raw_samples"], pick["rounds"]
    width = 2 * len(labels)
    if type(rounds) is not int or rounds < 2 or rounds * width != len(samples):
        return ["missing or incomplete ABBA rounds"]
    errors = _slot_evidence_errors(pick)
    if errors:
        return errors
    schedule = build_palindromic_schedule(labels, rounds, rotate=pick["rotate_schedule"])
    if pick["execution_order"] != [label for order in schedule for label in order]:
        return ["execution order differs from the paired schedule"]
    device = (pick["observed_device_name"], pick["observed_device_index"], pick["observed_device_uuid"])
    per_round = {label: [] for label in labels}
    base_slots = []
    within = 0.0
    for i, order in enumerate(schedule):
        values = {label: [] for label in labels}
        for j, label in enumerate(order):
            row = samples[i * width + j]
            if (row["round"] != i or row["slot"] != f"r{i}_s{j}_{label}" or row["variant"] != label
                    or row.get("binary_sha256", hashes[label]) != hashes[label]
                    or (row["device"], row["device_index"], row["device_uuid"]) != device
                    or row["telemetry_device_uuid"] != device[2]):
                return ["ABBA slot identity disagrees with the schedule, artifact or device"]
            raw = row["runner_raw_samples_us"]
            if (not isinstance(raw, list) or not raw or type(row["iters"]) is not int
                    or len(raw) != row["iters"]
                    or any(type(x) not in (float, int) or not 0 < x < math.inf for x in raw)):
                return ["invalid ABBA iteration samples"]
            us = statistics.median(raw)
            reported = row.get("reported_median_us")
            if (not _replay_values_close(us, row["median_us"])
                    or not _replay_values_close(us, row["recomputed_median_us"])
                    or (reported is not None and not _replay_values_close(reported, us, rel_tol=1e-4, abs_tol=1e-6))):
                return ["ABBA median differs from the raw iterations"]
            values[label].append(us)
        for label, pair in values.items():
            per_round[label].append(sum(pair) / len(pair))
        first, last = values[labels[0]]
        base_slots.extend((first, last))
        within = max(within, abs(last - first) / first * 100.0)

    if not _replay_values_close(pick["per_round_variant_us"], {k: [round(x, 4) for x in v] for k, v in per_round.items()}):
        return ["reported round averages differ from the ABBA trials"]
    across = (max(base_slots) - min(base_slots)) / statistics.median(base_slots) * 100.0
    limits = pick["drift"]["thresholds"]
    keys = ("max_clock_drift_pct", "max_power_drift_pct", "max_temp_drift_c", "max_temp_c", "max_timing_drift_pct")
    if any(type(limits[k]) not in (int, float) or not 0 <= limits[k] < math.inf for k in keys):
        return ["invalid drift thresholds"]
    drift = evaluate_telemetry_drift(
        samples, within_round_timing_drift_pct=within, across_round_timing_drift_pct=across,
        require_hardware_telemetry=True, explicit_clock_drift_limit=pick.get("explicit_clock_drift_limit", False),
        **{k: limits[k] for k in keys},
    )
    if not drift["ok"] or not _replay_values_close(drift["timing_drift_pct"], pick["drift"]["timing_drift_pct"]):
        return ["slot measurements do not reproduce a clean drift check"]

    # Older pick/3 reports only stored the per-candidate Bonferroni alpha.
    alpha = pick.get("family_alpha", pick["winner_stats"]["alpha"] * (len(labels) - 1))
    if type(alpha) not in (float, int) or not 0 < alpha < 1:
        return ["invalid significance level"]
    winner, stats, comparisons, _ = _select_winner(
        labels, per_round, alpha=alpha, drift_pct=drift["timing_drift_pct"], min_speedup_pct=0.0,
    )
    if winner != pick["winner_label"] or not stats or not _replay_values_close(comparisons, pick["comparisons"]):
        return ["winner or statistics disagree with the ABBA trials"]
    return []


def _graduation_binding_errors(
    pick: dict[str, Any], diff: dict[str, Any], *, binary_sha: str | None,
    arch: str, entry: str | None, parity_mode: str,
) -> list[str]:
    """Link pick/3 to its tested cases and the caller-supplied winner artifact."""
    from .diff_tester import _verify_diff_evidence
    from .pick import PICK_SCHEMA

    if binary_sha is None:
        return ["Provide --binary to verify the winning artifact."]
    if pick.get("schema") != PICK_SCHEMA or not isinstance(diff.get("canonical_manifest"), dict):
        return ["Expected a pick/3 report and a diff receipt with its canonical manifest."]
    try:
        manifest = diff["canonical_manifest"]
        # The original runners may be ephemeral. Never read arbitrary files from the manifest.
        valid, issues = _verify_diff_evidence(diff, current_manifest=manifest)
        if not valid:
            return issues
        if pick["diff_receipt_sha256"] != diff["receipt_sha256"] or pick["diff_receipt_digest"] != diff["receipt_digest"]:
            issues.append("pick references a different diff receipt")
        for field in ("manifest_sha256", "spec_id", "workload_digest", "shapes_digest", "device",
                      "observed_device_uuid", "observed_device_name", "observed_device_index", "parity_mode"):
            if pick[field] != diff[field]:
                issues.append(f"pick/diff mismatch: {field}")
        for field in ("base_shape", "tolerance"):
            if pick[field] != manifest[field]:
                issues.append(f"timed {field} differs from the tested manifest")
        cases = [case for variant in diff["variants"] for case in variant["cases"]]
        if not cases or any(case.get("comparison_executed") is not True or case.get("ok") is not True
                            for case in cases):
            issues.append("every tested case must have a completed, passing comparison")
        for field in ("cases_total", "cases_executed", "cases_passed"):
            if type(diff[field]) is not int or diff[field] != len(cases):
                issues.append(f"{field} differs from the number of tested cases")
        if arch != pick["sm_arch"] or arch != manifest["device"]["sm_arch"]:
            issues.append("target architecture differs from the measured device")
        if parity_mode != diff["parity_mode"] or parity_mode != manifest["parity_mode"]:
            issues.append("parity mode differs from the tested mode")

        labels = [v["label"] for v in manifest["variants"]]
        winner = pick["winner_label"]
        if winner not in labels[1:] or winner == labels[0]:
            return ["winner must be a tested candidate"]
        candidate = diff["binaries"][winner]
        if entry and candidate.get("function_name") and candidate["function_name"] != entry:
            issues.append("tested function differs from the requested entry")
        if not (binary_sha == pick["winner_binary_sha256"] == pick["variant_hashes"][winner]
                == candidate["binary_sha256"]):
            issues.append("--binary SHA-256 differs from the picked or tested winner")

        stats = pick["winner_stats"]
        if (pick["status"] != "PICKED" or pick["winner_selected"] is not True
                or pick["cold_l2_verified"] is not True or pick["drift"]["ok"] is not True
                or stats["multiplicity_adjusted_significant"] is not True
                or stats != pick["comparisons"][winner]):
            issues.append("winner statistics, drift or timing evidence do not confirm a win")
        hashes = {v["label"]: v["binary_sha256"] for v in manifest["variants"]}
        if hashes != pick["variant_hashes"]:
            issues.append("pick artifact hashes differ from the tested manifest")
        issues.extend(_replay_pick_errors(pick, labels, hashes))
        return issues
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError) as exc:
        return [f"Incomplete or malformed receipt evidence: {exc}"]


def run_graduate(
    *,
    ptx_path: str | Path | None = None,
    cu_path: str | Path | None = None,
    arch: str | None = None,
    entry: str | None = None,
    pick_json: str | Path | None = None,
    diff_receipt: str | Path | None = None,
    binary_path: str | Path | None = None,
    lean_receipt: str | Path | None = None,
    min_gain_pct: float = 3.0,
    max_kl: float = DEFAULT_MAX_KL,
    parity_mode: str = DEFAULT_PARITY_MODE,
    salvage_standalone_pct: float = DEFAULT_SALVAGE_STANDALONE_PCT,
    salvage_e2e_pct: float = DEFAULT_SALVAGE_E2E_PCT,
    control_samples: Sequence[float] | None = None,
    state_file: str | Path | None = None,
    require_clean_git: bool = False,
    baseline_kind: str = "autotuned",
    breaks_fusion: bool = False,
    require_clean_eviction: bool = False,
    agent_tier: str = "auto",
    lachesis_root: str | Path | None = None,
    evtchk_bin: str | Path | None = None,
    allow_blackwell_shims: bool = False,
    strict_bra_uni: bool = False,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    donor_id: str | None = None,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Strict ship gate (`cuda-xray graduate`) with `kl_tol` default, `SALVAGE_CANDIDATE`, and `CONTROL_VARIANCE_DETECTED`."""
    try:
        eff_parity_mode = normalize_parity_mode(parity_mode, allow_legacy_tolerance=False)
    except ValueError as exc:
        return {
            "schema": GRADUATE_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": str(exc),
            "exit_code": 1,
        }
    eff_max_kl = 0.0 if eff_parity_mode == "bit_exact" else float(max_kl)
    if bool(ptx_path) == bool(cu_path):
        return {
            "schema": GRADUATE_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": "Provide exactly one of --ptx <file.ptx> or --cu <file.cu>.",
            "exit_code": 1,
        }

    src_file = Path(ptx_path if ptx_path is not None else cu_path)  # type: ignore[arg-type]
    if not src_file.is_file():
        return {
            "schema": GRADUATE_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"Input file not found: {src_file}",
            "exit_code": 1,
        }

    norm_arch = normalize_arch(arch or "sm_120a")
    failed_gates: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Provenance pinning (commit SHA, source SHA-256, optional binary SHA-256)
    git_info = _git_provenance(src_file.resolve().parent)
    src_sha = _sha256_file(src_file)
    binary_sha: str | None = None
    if binary_path is not None:
        bp = Path(binary_path)
        if not bp.is_file():
            return {
                "schema": GRADUATE_SCHEMA,
                "ok": False,
                "verdict": "INVALID_INPUT",
                "error": f"--binary file not found: {bp}",
                "exit_code": 1,
            }
        binary_sha = _sha256_file(bp)
    if require_clean_git and git_info.get("dirty"):
        failed_gates.append({
            "gate": "git_clean",
            "reason": "Working tree has uncommitted changes (--require-clean-git set).",
        })

    # 2. ABBA Timing Receipt (`--pick-json`)
    pick_check: dict[str, Any] = {"ok": False}
    pick_obj: dict[str, Any] | None = None
    gain_pct: float | None = None
    e2e_gain_pct: float | None = None
    if pick_json is None:
        failed_gates.append({
            "gate": "abba_timing",
            "reason": "Missing --pick-json ABBA timing receipt (graduation requires measured win >= +3%).",
        })
        pick_check["reason"] = "missing --pick-json"
    else:
        pp = Path(pick_json)
        if not pp.is_file():
            return {
                "schema": GRADUATE_SCHEMA,
                "ok": False,
                "verdict": "INVALID_INPUT",
                "error": f"--pick-json not found: {pp}",
                "exit_code": 1,
            }
        pick_obj = json.loads(pp.read_text(encoding="utf-8"))
        if not isinstance(pick_obj, dict):
            raise ValueError("pick receipt must be a JSON object")
        pick_ok = pick_obj.get("ok") is True
        winner_ok = bool(
            pick_obj.get("winner_selected") is True
            or str(pick_obj.get("status") or "").upper() == "PICKED"
            or (pick_ok and bool(pick_obj.get("winner_label")))
        )
        gain_pct = _extract_speedup_pct(pick_obj)
        e2e_gain_pct = _extract_e2e_speedup_pct(pick_obj)
        drift_obj = pick_obj.get("drift") if isinstance(pick_obj.get("drift"), Mapping) else {}
        drift_ok = drift_obj.get("ok") is not False
        rounds = pick_obj.get("rounds")
        rounds_ok = (rounds is None) or (type(rounds) is int and rounds >= 2)
        gain_ok = gain_pct is not None and math.isfinite(gain_pct) and gain_pct >= float(min_gain_pct)

        from .eviction import audit_pick
        eviction = audit_pick(pick_obj)
        issues: list[str] = []
        if not eviction["ok"]:
            target = issues if require_clean_eviction else warnings
            target.append("Unverified clean eviction: " + "; ".join(eviction["errors"][:3]))
        if not (pick_ok and winner_ok):
            issues.append("pick receipt does not show a verified winning pick")
        if not drift_ok:
            issues.append("telemetry drift check failed (drift.ok=false)")
        if not rounds_ok:
            issues.append(f"insufficient ABBA rounds ({rounds} < 2)")
        if gain_pct is not None and not gain_ok:
            issues.append(f"measured gain +{gain_pct:.2f}% is below graduation threshold +{min_gain_pct:.2f}%")
        if gain_pct is None:
            issues.append("pick receipt lacks a finite measured speedup")

        pick_check = {
            "ok": not issues,
            "path": str(pp),
            "eviction_audit": eviction,
            "require_clean_eviction": require_clean_eviction,
            "winner_label": pick_obj.get("winner_label"),
            "speedup_pct": gain_pct,
            "e2e_speedup_pct": e2e_gain_pct,
            "min_gain_pct": float(min_gain_pct),
            "rounds": rounds,
            "drift_ok": drift_ok,
            "issues": issues,
        }
        if issues:
            failed_gates.append({"gate": "abba_timing", "reason": "; ".join(issues)})

    ctrl_samps, ctrl_cand_v, ctrl_metric_name = _extract_control_samples_from_pick(pick_obj, control_samples)
    control_variance = evaluate_control_variance(
        ctrl_samps,
        candidate_value=ctrl_cand_v,
        metric_name=ctrl_metric_name,
    )
    if control_variance.get("detected"):
        cstats = control_variance["control_stats"]
        warnings.append(
            f"CONTROL_VARIANCE_DETECTED ({ctrl_metric_name}: min={cstats['min']}, max={cstats['max']}, "
            f"mean={cstats['mean']}, std={cstats['std']}, cv={cstats['cv_pct']}%): "
            "pin speculative depth / fixed seed and run replicated interleaved ABBA before discarding candidate."
        )

    # 3. Parity / KL Receipt (`--diff-receipt`) under `kl_tol` (default) or `bit_exact`
    diff_check: dict[str, Any] = {"ok": False, "parity_mode": eff_parity_mode, "max_kl": eff_max_kl}
    diff_obj: dict[str, Any] | None = None
    if diff_receipt is None:
        failed_gates.append({
            "gate": "parity_kl",
            "reason": f"Missing --diff-receipt parity receipt (parity_mode={eff_parity_mode}, max_kl={eff_max_kl}).",
        })
        diff_check["reason"] = "missing --diff-receipt"
    else:
        dp = Path(diff_receipt)
        if not dp.is_file():
            return {
                "schema": GRADUATE_SCHEMA,
                "ok": False,
                "verdict": "INVALID_INPUT",
                "error": f"--diff-receipt not found: {dp}",
                "exit_code": 1,
            }
        diff_obj = json.loads(dp.read_text(encoding="utf-8"))
        if not isinstance(diff_obj, dict):
            raise ValueError("diff receipt must be a JSON object")
        d_ok = diff_obj.get("ok") is True
        p_ok = diff_obj.get("parity_passed") is True
        bug_cat = diff_obj.get("bug_category")
        bug_ok = bug_cat in (None, "NONE")
        kl_val = _extract_kl_divergence(diff_obj)
        kl_ok = kl_val is not None and math.isfinite(kl_val) and 0.0 <= kl_val <= eff_max_kl
        raw_bit_exact = diff_obj.get("all_bitwise_equal", diff_obj.get("bitwise_match", diff_obj.get("bit_exact")))

        issues = []
        if eff_parity_mode == "bit_exact":
            if not d_ok:
                issues.append(f"diff-receipt ok={diff_obj.get('ok')!r}")
            if not p_ok:
                issues.append("parity_passed=false")
            if not bug_ok:
                issues.append(f"bug_category={bug_cat!r}")
            if raw_bit_exact is not True:
                issues.append("bit_exact=false rejected under --parity-mode bit_exact")
            if not kl_ok:
                issues.append(f"KL divergence {kl_val} exceeds max_kl={eff_max_kl} (bit_exact)")
        else:
            # kl_tol mode: bitwise_match is informative telemetry, NEVER an automatic hard reject
            if not d_ok and not (bug_cat == "BITWISE_MISMATCH" and kl_ok and p_ok):
                issues.append(f"diff-receipt ok={diff_obj.get('ok')!r}")
            if not p_ok:
                issues.append("parity_passed=false")
            if not bug_ok and not (bug_cat == "BITWISE_MISMATCH" and kl_ok):
                issues.append(f"bug_category={bug_cat!r}")
            if not kl_ok:
                issues.append(f"KL divergence {kl_val} exceeds max_kl={eff_max_kl}")

        diff_check = {
            "ok": not issues,
            "path": str(dp),
            "parity_mode": eff_parity_mode,
            "parity_passed": p_ok,
            "bitwise_match": raw_bit_exact,
            "bug_category": bug_cat,
            "kl_divergence": kl_val,
            "kl_delta": kl_val,
            "max_kl": eff_max_kl,
            "issues": issues,
        }
        if issues:
            failed_gates.append({"gate": "parity_kl", "reason": "; ".join(issues)})

    # 4. Strict CPU-only verify-sync pre-gate
    an = analyze_file(
        src_file,
        arch=norm_arch,
        kernel_filter=re.escape(entry) if entry else None,
        include_dirs=include_dirs,
        defines=defines,
        extra_nvcc_flags=nvcc_flags,
        cache_dir=cache_dir,
    )
    resolved_entry = entry
    sync_applicable = True
    if an.get("ok") and an.get("kernels"):
        k0 = an["kernels"][0]
        resolved_entry = k0["kernel"]
        sync_applicable = bool((k0.get("verify_sync_gate") or {}).get("applicable"))

    sync_check: dict[str, Any]
    if not sync_applicable:
        sync_check = {
            "ok": True,
            "ran": False,
            "verification_status": "SKIPPED_PURE_ALU",
            "reason": "Pure ALU/register kernel; sync pre-gate not applicable.",
        }
    else:
        vs = verify_sync_from_ptx(
            ptx_path=ptx_path,
            cu_path=cu_path,
            arch=norm_arch if cu_path else None,
            entry=resolved_entry,
            allow_blackwell_shims=allow_blackwell_shims,
            strict_bra_uni=strict_bra_uni,
            evtchk_bin=evtchk_bin,
            include_dirs=include_dirs,
            defines=defines,
            nvcc_flags=nvcc_flags,
            env=env,
            run_fn=run_fn,
        )
        vstat = vs.get("verification_status") or ("VERIFIED_LITMUS_CLEAN" if vs.get("ok") else "BLOCKED_UNSUPPORTED_OP")
        sync_ok = bool(vs.get("ok"))
        sync_check = {
            "ok": sync_ok,
            "ran": True,
            "verification_status": vstat,
            "code": vs.get("code"),
            "matched_templates": vs.get("matched_templates") or [],
            "failed_templates": (vs.get("mode_b") or {}).get("failed_templates") or [],
            "refusal_reason": (vs.get("mode_a") or {}).get("refusal_reason"),
        }
        if not sync_ok:
            failed_gates.append({
                "gate": "verify_sync",
                "reason": f"verify-sync failed ({vstat}, code={vs.get('code')})",
            })

    # 5. Auto-gated `lean-proof gate` (only invokes Lean obligations if eligible)
    lp_gate = evaluate_lean_proof_gate(
        ptx_path=ptx_path,
        cu_path=cu_path,
        arch=norm_arch if cu_path else None,
        entry=resolved_entry,
        graduation=True,
        agent_tier=agent_tier,
        lachesis_root=lachesis_root,
        max_attempts=DEFAULT_MAX_ATTEMPTS,
        max_wall_seconds=DEFAULT_MAX_WALL_SECONDS,
        include_dirs=include_dirs,
        defines=defines,
        nvcc_flags=nvcc_flags,
        env=env,
    )
    ptx_sha256 = lp_gate.get("ptx_sha256")
    lean_check: dict[str, Any] = {
        "eligible": bool(lp_gate.get("eligible")),
        "reason_code": lp_gate.get("reason_code"),
        "proof_linkage": lp_gate.get("proof_linkage"),
        "recommended_commands": lp_gate.get("recommended_commands") or [],
    }
    if lean_receipt is not None:
        lrp = Path(lean_receipt)
        if not lrp.is_file():
            return {
                "schema": GRADUATE_SCHEMA,
                "ok": False,
                "verdict": "INVALID_INPUT",
                "error": f"--lean-receipt not found: {lrp}",
                "exit_code": 1,
            }
        lrobj = json.loads(lrp.read_text(encoding="utf-8"))
        lr_ok = (
            lrobj.get("ok") is True
            and str(lrobj.get("verdict") or "") == "PROVED"
            and int(lrobj.get("sorry_count") or 0) == 0
            and not (lrobj.get("escape_hatches") or [])
        )
        lean_check["receipt_verified"] = lr_ok
        lean_check["receipt_verdict"] = lrobj.get("verdict")
        lean_check["proof_linkage"] = lrobj.get("proof_linkage") or lean_check.get("proof_linkage")
        if not lr_ok:
            failed_gates.append({
                "gate": "lean_proof_receipt",
                "reason": f"Supplied --lean-receipt is not a clean PROVED receipt (verdict={lrobj.get('verdict')!r}).",
            })
    elif lp_gate.get("eligible"):
        warnings.append(
            "Kernel is eligible for a Lean 4 graduation proof (optional on frontier tier); "
            "run recommended lean-proof scaffold/check commands or supply --lean-receipt to attach proof."
        )

    norm_baseline_kind = str(baseline_kind or "autotuned").strip().lower()
    if norm_baseline_kind not in ("autotuned", "untuned", "eager"):
        return {
            "schema": GRADUATE_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"Invalid --baseline-kind {baseline_kind!r}. Expected autotuned, untuned, or eager.",
            "exit_code": 1,
        }
    guard_reasons: list[str] = []
    if norm_baseline_kind != "autotuned":
        guard_reasons.append(f"baseline_kind='{norm_baseline_kind}' is not 'autotuned'")
    if breaks_fusion:
        guard_reasons.append("breaks_fusion=true (candidate breaks an existing fused kernel/epilogue boundary)")
    provisional_only = bool(guard_reasons)
    graduation_guard = {
        "baseline_kind": norm_baseline_kind,
        "breaks_fusion": bool(breaks_fusion),
        "allowed_graduate": not provisional_only,
        "reasons": guard_reasons,
        "recommended_action": (
            f"Run paired in-graph `cuda-xray ablate run --assert-active {resolved_entry or entry or '<kernel>'}` "
            "proving E2E ms/round gain against the autotuned production stack before graduating."
            if provisional_only
            else None
        ),
    }
    if provisional_only:
        failed_gates.append({
            "gate": "production_baseline_fusion_guard",
            "reason": (
                "PROVISIONAL_MICRO_ONLY: " + "; ".join(guard_reasons) + ". "
                + str(graduation_guard["recommended_action"])
            ),
        })

    salvage = evaluate_salvage_candidate(
        speedup_pct=gain_pct,
        e2e_speedup_pct=e2e_gain_pct,
        parity_ok=bool(diff_check.get("ok")),
        kl_ok=True,
        bug_category=diff_check.get("bug_category"),
        failure_summary="; ".join(diff_check.get("issues") or []) or None,
        standalone_threshold_pct=salvage_standalone_pct,
        e2e_threshold_pct=salvage_e2e_pct,
        branch_ref=git_info.get("commit_sha"),
        candidate_label=str(pick_check.get("winner_label") or resolved_entry or entry or src_file.name),
    )

    # Preserve diagnostic outcomes (control variance, salvage, provisional).
    # A successful graduation additionally requires bound evidence.
    binding = {"ok": False, "checked": False}
    if not failed_gates and pick_obj is not None and diff_obj is not None:
        errors = _graduation_binding_errors(
            pick_obj, diff_obj, binary_sha=binary_sha, arch=norm_arch,
            entry=resolved_entry, parity_mode=eff_parity_mode,
        )
        binding = {"ok": not errors, "checked": True, "issues": errors}
        if errors:
            failed_gates.append({"gate": "receipt_binding", "reason": "; ".join(errors)})

    failed_gate_names = {fg.get("gate") for fg in failed_gates}
    if not failed_gates:
        verdict = "GRADUATED"
    elif salvage["is_salvage_candidate"] and "parity_kl" in failed_gate_names:
        verdict = "SALVAGE_CANDIDATE"
    elif control_variance.get("detected") and failed_gate_names == {"abba_timing"} and bool(diff_check.get("ok")):
        verdict = "CONTROL_VARIANCE_DETECTED"
    elif provisional_only and all(fg.get("gate") == "production_baseline_fusion_guard" for fg in failed_gates):
        verdict = "PROVISIONAL_MICRO_ONLY"
    else:
        verdict = "BLOCKED_FROM_GRADUATION"

    result: dict[str, Any] = {
        "schema": GRADUATE_SCHEMA,
        "ok": verdict == "GRADUATED",
        "mode": "graduate",
        "verdict": verdict,
        "parity_mode": eff_parity_mode,
        "max_kl": eff_max_kl,
        "input": str(src_file),
        "entry": resolved_entry or lp_gate.get("entry"),
        "arch": norm_arch,
        "baseline_kind": norm_baseline_kind,
        "breaks_fusion": bool(breaks_fusion),
        "graduation_guard": graduation_guard,
        "control_variance": control_variance,
        "provenance": {
            "git_commit_sha": git_info.get("commit_sha"),
            "git_dirty": git_info.get("dirty"),
            "source_sha256": src_sha,
            "ptx_sha256": ptx_sha256,
            "binary_path": str(binary_path) if binary_path else None,
            "binary_sha256": binary_sha,
        },
        "gates": {
            "receipt_binding": binding,
            "abba_timing": pick_check,
            "parity_kl": diff_check,
            "verify_sync": sync_check,
            "lean_proof": lean_check,
            "production_baseline_fusion_guard": graduation_guard,
        },
        "failed_gates": failed_gates,
        "warnings": warnings,
        "runtime_verified": False,
        "exit_code": 0 if verdict == "GRADUATED" else 2,
    }
    if salvage["is_salvage_candidate"]:
        result["preserve_branch"] = True
        result["branch_metadata"] = salvage["branch_metadata"]
        result["salvage_guidance"] = salvage["salvage_guidance"]
    result["summary_text"] = format_graduate_summary(result)
    if verdict == "GRADUATED" and not donor_id:
        promote_tip = format_promote_winner_tip(
            kernel_id=str(result.get("entry") or src_file.stem),
            source=str(src_file),
            arch=norm_arch,
            op_family="<op>",
            env=env,
        )
        if promote_tip:
            result["summary_text"] += f"\n  {promote_tip}"

    if state_file is not None:
        st = _load_session_state(state_file)
        ent_name = str(result.get("entry") or src_file.stem)
        if verdict == "GRADUATED":
            if ent_name not in st["graduated_kernels"]:
                st["graduated_kernels"].append(ent_name)
        elif verdict == "SALVAGE_CANDIDATE":
            st["salvage_candidates"].append({
                "entry": ent_name,
                "speedup_pct": gain_pct if gain_pct is not None else e2e_gain_pct,
                "bug_category": diff_check.get("bug_category"),
                "preserve_branch": True,
                "commit_sha": git_info.get("commit_sha"),
            })
        elif verdict == "CONTROL_VARIANCE_DETECTED":
            st["control_variance_events"].append({
                "entry": ent_name,
                "metric_name": control_variance.get("metric_name"),
                "control_stats": control_variance.get("control_stats"),
            })
        _save_session_state(state_file, st)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def format_graduate_summary(res: Mapping[str, Any]) -> str:
    verdict = res.get("verdict", "BLOCKED_FROM_GRADUATION")
    if verdict == "INVALID_INPUT":
        return f"graduate INVALID_INPUT: {res.get('error')}"
    prov = res.get("provenance") or {}
    gates = res.get("gates") or {}
    commit_s = (prov.get("git_commit_sha") or "none")[:12]
    ptx_s = (prov.get("ptx_sha256") or "none")[:12]
    lines = [
        f"=== CUDA X-Ray GRADUATE: {verdict} ===",
        f"Kernel: {res.get('entry')} ({res.get('arch')}) | Commit: {commit_s} | PTX SHA: {ptx_s}",
        f"ABBA Timing: ok={gates.get('abba_timing', {}).get('ok')} (gain={gates.get('abba_timing', {}).get('speedup_pct')}%)",
        f"Parity / KL: ok={gates.get('parity_kl', {}).get('ok')} (kl={gates.get('parity_kl', {}).get('kl_divergence')})",
        f"Verify-Sync: ok={gates.get('verify_sync', {}).get('ok')} ({gates.get('verify_sync', {}).get('verification_status')})",
        f"Lean Proof:  eligible={gates.get('lean_proof', {}).get('eligible')} ({gates.get('lean_proof', {}).get('reason_code')}, linkage={gates.get('lean_proof', {}).get('proof_linkage')})",
        f"Baseline/Fusion: kind={res.get('baseline_kind', 'autotuned')}, breaks_fusion={bool(res.get('breaks_fusion', False))}",
    ]
    for fg in res.get("failed_gates") or []:
        lines.append(f"[FAILED GATE] {fg['gate']}: {fg['reason']}")
    for w in res.get("warnings") or []:
        lines.append(f"[NOTE]        {w}")
    return "\n".join(lines)
