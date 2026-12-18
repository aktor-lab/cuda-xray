"""Offline CUDA static compiler and SASS/PTX forensics (.cu, .ptx, .cubin).

Uses discovered CUDA toolkit binaries (`nvcc`, `ptxas`, `cuobjdump`) with NO GPU calls
and NO assumption that `nvdisasm` is installed. When `cuobjdump --dump-sass` succeeds,
full SASS instructions are analyzed; when `nvdisasm` is absent, the analyzer records an
explicit limitation and falls back to PTX instruction forensics + `ptxas -v` +
`cuobjdump --dump-resource-usage` + `cuobjdump --dump-elf`.

Unavailable metrics (e.g., spill counts or barriers on a bare cubin without ptxas/SASS/PTX)
are reported explicitly as `None` and listed in `unavailable_fields`, never fabricated as `0`.
"""
from __future__ import annotations

import functools
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

from .chip_profiles import (
    CHIP_PROFILES,
    ChipProfile,
    base_arch,
    compute_occupancy,
    get_arch_spec,
    normalize_arch,
    resolve_chip_profile,
    validate_chip_arch,
)
from .lachesis import (
    assess_verify_sync_gate,
    parse_ptx_module,
    slice_ptx_entry_from_parsed,
)
from .lean_proof import assess_lean_proof_analyze_hint
from .ptx_cache import (
    compute_cu_cache_key,
    lookup_cached_cubin,
    lookup_cached_cubin_meta,
    lookup_cached_ptx,
    store_cached_cubin,
    store_cached_cubin_meta,
    store_cached_ptx,
)
from .toolchain import discover_cuda_tool

SCHEMA = "cuda-xray-analyze/1"
SubprocFn = Callable[[list[str]], "tuple[int, str, str]"]
DEFAULT_COMPILE_TIMEOUT_S = 300


def _default_run(cmd: list[str], timeout: int = DEFAULT_COMPILE_TIMEOUT_S) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"
    except OSError as exc:
        return 127, "", str(exc)


# --------------------------------------------------------------------------- Symbol demangling

def _strip_balanced_angle_suffix(text: str) -> str:
    """Strip a balanced trailing `<...>` template argument list (supports nested templates)."""
    s = text.rstrip()
    while s.endswith(">"):
        depth = 0
        cut: int | None = None
        for idx in range(len(s) - 1, -1, -1):
            ch = s[idx]
            if ch == ">":
                depth += 1
            elif ch == "<":
                depth -= 1
                if depth == 0:
                    cut = idx
                    break
        if cut is None:
            break
        s = s[:cut].rstrip()
    return s


@functools.lru_cache(maxsize=4096)
def demangle_short_name(symbol: str) -> str:
    """Extract readable kernel identifier from an Itanium-mangled or C++ signature."""
    s = str(symbol or "").strip()
    if s.startswith("_ZN"):
        idx = 3
        n = len(s)
        # Skip optional CV/ref qualifiers on nested name
        while idx < n and s[idx] in "rVKO":
            idx += 1
        nest = 0
        top_idents: list[str] = []
        while idx < n:
            ch = s[idx]
            if ch == "I":
                nest += 1
                idx += 1
                continue
            if ch == "L" and nest > 0:
                # Itanium literal template argument (e.g. Lb0E, Li8E) opens a balanced E-terminated group.
                nest += 1
                idx += 1
                continue
            if ch == "N" and nest > 0:
                # Nested type name inside template arguments opens a balanced E-terminated group.
                nest += 1
                idx += 1
                continue
            if ch == "E":
                if nest > 0:
                    nest -= 1
                    idx += 1
                    continue
                break
            if ch == "S" and nest == 0:
                # Skip Itanium substitution (S_, S0_, St, Sa, ...) without parsing digits as length prefixes.
                idx += 1
                if idx < n and s[idx] in "tabdsio":
                    idx += 1
                else:
                    while idx < n and s[idx] != "_":
                        idx += 1
                    if idx < n and s[idx] == "_":
                        idx += 1
                continue
            if ch.isdigit():
                if nest > 0:
                    idx += 1
                    continue
                end = idx
                while end < n and s[end].isdigit():
                    end += 1
                length = int(s[idx:end])
                ident = s[end : end + length]
                if ident and not ident.startswith("_GLOBAL_"):
                    top_idents.append(ident)
                idx = end + length
                continue
            if nest == 0 and top_idents:
                # Non-nested-name token (e.g. return type `v` / param type) ends the function name.
                break
            idx += 1
        if top_idents:
            return top_idents[-1]
    if s.startswith("_Z"):
        m = re.match(r"^_Z(\d+)([A-Za-z_][A-Za-z0-9_]*)", s)
        if m:
            length = int(m.group(1))
            return s[2 + len(m.group(1)) : 2 + len(m.group(1)) + length]
    head = s.split("(", 1)[0].strip()
    head = _strip_balanced_angle_suffix(head).strip()
    if "::" in head:
        head = head.rsplit("::", 1)[-1].strip()
        head = _strip_balanced_angle_suffix(head).strip()
    return head.split()[-1] if head else s


# --------------------------------------------------------------------------- ptxas, ELF, & resource-usage parsing

_RE_COMPILING = re.compile(r"Compiling entry function\s+'([^']+)'(?:\s+for\s+'([^']+)')?", re.IGNORECASE)
_RE_PROPS_FOR = re.compile(r"Function properties for\s+(\S+)", re.IGNORECASE)
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_RE_BARRIERS = re.compile(r"used\s+(\d+)\s+barriers", re.IGNORECASE)
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem", re.IGNORECASE)
_RE_CMEM = re.compile(r"(\d+)\s+bytes\s+cmem(?:\[\d+\])?", re.IGNORECASE)
_RE_LMEM = re.compile(r"(\d+)\s+bytes\s+lmem", re.IGNORECASE)
_RE_STACK = re.compile(r"(\d+)\s+bytes\s+stack\s+frame", re.IGNORECASE)
_RE_SPILL_ST = re.compile(r"(\d+)\s+bytes\s+spill\s+stores", re.IGNORECASE)
_RE_SPILL_LD = re.compile(r"(\d+)\s+bytes\s+spill\s+loads", re.IGNORECASE)
_RE_CTIME = re.compile(r"Compile time\s*=\s*([0-9.]+)\s*ms", re.IGNORECASE)


def parse_ptxas_verbose(text: str) -> list[dict[str, Any]]:
    """Parse `nvcc -Xptxas=-v` or `ptxas -v` stderr/stdout into per-kernel resource dicts."""
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def _new(name: str, arch: str = "") -> dict[str, Any]:
        return {
            "kernel": name,
            "short_name": demangle_short_name(name),
            "arch": arch,
            "registers": 0,
            "smem_bytes": 0,
            "cmem_bytes": 0,
            "local_mem_bytes": 0,
            "barriers_ptxas": 0,
            "stack_bytes": 0,
            "spill_stores": 0,
            "spill_loads": 0,
            "compile_time_ms": None,
            "_has_metrics": False,
        }

    for line in (text or "").splitlines():
        m_comp = _RE_COMPILING.search(line)
        if m_comp:
            if current and current["_has_metrics"]:
                entries.append(current)
            current = _new(m_comp.group(1), m_comp.group(2) or "")
            continue
        m_prop = _RE_PROPS_FOR.search(line)
        if m_prop:
            pname = m_prop.group(1)
            if current is None or (current["_has_metrics"] and current["kernel"] != pname):
                if current and current["_has_metrics"]:
                    entries.append(current)
                current = _new(pname)
            continue

        m_regs = _RE_REGS.search(line)
        m_bar = _RE_BARRIERS.search(line)
        m_smem = _RE_SMEM.search(line)
        m_cmem = _RE_CMEM.findall(line)
        m_lmem = _RE_LMEM.search(line)
        m_stack = _RE_STACK.search(line)
        m_st = _RE_SPILL_ST.search(line)
        m_ld = _RE_SPILL_LD.search(line)
        m_ct = _RE_CTIME.search(line)

        if not any((m_regs, m_bar, m_smem, m_cmem, m_lmem, m_stack, m_st, m_ld, m_ct)):
            continue
        if current is None:
            current = _new("<anonymous>")
        if m_ct:
            current["compile_time_ms"] = float(m_ct.group(1))
            continue
        current["_has_metrics"] = True
        if m_regs:
            current["registers"] = max(current["registers"], int(m_regs.group(1)))
        if m_bar:
            current["barriers_ptxas"] = max(current["barriers_ptxas"], int(m_bar.group(1)))
        if m_smem:
            current["smem_bytes"] = max(current["smem_bytes"], int(m_smem.group(1)))
        if m_cmem:
            current["cmem_bytes"] = max(current["cmem_bytes"], sum(int(x) for x in m_cmem))
        if m_lmem:
            current["local_mem_bytes"] = max(current["local_mem_bytes"], int(m_lmem.group(1)))
        if m_stack:
            current["stack_bytes"] = max(current["stack_bytes"], int(m_stack.group(1)))
        if m_st:
            current["spill_stores"] = max(current["spill_stores"], int(m_st.group(1)))
        if m_ld:
            current["spill_loads"] = max(current["spill_loads"], int(m_ld.group(1)))

    if current and current["_has_metrics"]:
        entries.append(current)
    for e in entries:
        e.pop("_has_metrics", None)
    return entries


_RE_RU_FN = re.compile(r"^\s*Function\s+(\S+)\s*:\s*$")
_RE_RU_KV = re.compile(r"([A-Z]+(?:\[\d+\])?):(\d+)")
_RE_ELF_SM = re.compile(r"\bsm=(\d{2,3}a?)\b", re.IGNORECASE)
_RE_ELF_VSM = re.compile(r"CUDA Virtual SM:\s*(sm_\d{2,3}a?)", re.IGNORECASE)
_RE_ELF_RESERVED_ALIAS = re.compile(r"__nv_reservedSMEM_offset_0_alias")
_RE_ELF_NV_INFO_FN = re.compile(r"^\s*\.nv\.info\.(\S+)\s*$")
_RE_ELF_REGCOUNT = re.compile(r"function:\s*(\S+?)\(0x[0-9a-fA-F]+\)\s+register count:\s*(\d+)")
_RE_ELF_ATTR = re.compile(r"^\s*Attribute:\s*(\S+)")
_RE_ELF_VAL = re.compile(r"^\s*Value:\s*(0x[0-9a-fA-F]+|\d+)")
_RE_ELF_TEXT_FN = re.compile(r"^\s*\.text\.(\S+)\s*$")


def parse_cuobjdump_elf_info(text: str) -> dict[str, Any]:
    """Extract target SM arch, reserved-SMEM presence, ELF symbols, regcounts, and EIATTR_NUM_BARRIERS from `cuobjdump --dump-elf`."""
    elf_arch: str | None = None
    virtual_sm: str | None = None
    m_sm = _RE_ELF_SM.search(text or "")
    if m_sm:
        elf_arch = f"sm_{m_sm.group(1).lower()}"
    m_v = _RE_ELF_VSM.search(text or "")
    if m_v:
        virtual_sm = m_v.group(1).lower()
    has_reserved_alias = bool(_RE_ELF_RESERVED_ALIAS.search(text or ""))

    barriers_by_fn: dict[str, int] = {}
    regcount_by_fn: dict[str, int] = {}
    text_fns: set[str] = set()
    cur_info_fn: str | None = None
    pending_attr: str | None = None

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_txt = _RE_ELF_TEXT_FN.match(line)
        if m_txt:
            text_fns.add(m_txt.group(1))
            cur_info_fn = None
            pending_attr = None
            continue
        m_fn = _RE_ELF_NV_INFO_FN.match(line)
        if m_fn:
            cur_info_fn = m_fn.group(1)
            pending_attr = None
            continue
        if line.startswith(".") and not line.startswith(".nv.info."):
            cur_info_fn = None
            pending_attr = None
            continue
        m_reg = _RE_ELF_REGCOUNT.search(line)
        if m_reg:
            regcount_by_fn[m_reg.group(1)] = int(m_reg.group(2))
            continue
        if cur_info_fn is not None:
            m_attr = _RE_ELF_ATTR.match(line)
            if m_attr:
                pending_attr = m_attr.group(1)
                continue
            if pending_attr == "EIATTR_NUM_BARRIERS":
                m_val = _RE_ELF_VAL.match(line)
                if m_val:
                    barriers_by_fn[cur_info_fn] = int(m_val.group(1), 0)
                    pending_attr = None

    return {
        "elf_arch": elf_arch,
        "virtual_sm": virtual_sm,
        "has_reserved_smem_alias": has_reserved_alias,
        "barriers_by_fn": barriers_by_fn,
        "regcount_by_fn": regcount_by_fn,
        "text_fns": sorted(text_fns),
    }


def parse_cuobjdump_resource_usage(text: str) -> dict[str, dict[str, Any]]:
    """Parse `cuobjdump --dump-resource-usage` output keyed by mangled kernel name."""
    out: dict[str, dict[str, Any]] = {}
    cur_fn: str | None = None
    for line in (text or "").splitlines():
        m_fn = _RE_RU_FN.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            out[cur_fn] = {
                "kernel": cur_fn,
                "short_name": demangle_short_name(cur_fn),
                "registers": 0,
                "stack_bytes": 0,
                "cubin_shared_bytes": 0,
                "local_mem_bytes": 0,
                "cmem_bytes": 0,
            }
            continue
        if cur_fn is None:
            continue
        pairs = _RE_RU_KV.findall(line)
        if not pairs:
            continue
        rec = out[cur_fn]
        cmem_sum = 0
        for key, val_s in pairs:
            val = int(val_s)
            if key == "REG":
                rec["registers"] = val
            elif key == "STACK":
                rec["stack_bytes"] = val
            elif key == "SHARED":
                rec["cubin_shared_bytes"] = val
            elif key == "LOCAL":
                rec["local_mem_bytes"] = val
            elif key.startswith("CONSTANT"):
                cmem_sum += val
        if cmem_sum:
            rec["cmem_bytes"] = max(rec["cmem_bytes"], cmem_sum)
    return out


# --------------------------------------------------------------------------- SASS & PTX instruction parsers

def _empty_inst_stats(source: str = "none") -> dict[str, Any]:
    return {
        "source": source,
        "total_instructions": 0,
        "bar_sync_count": 0,
        "distinct_barriers_used": 0,
        "allocated_barriers_est": 0,
        "bsync_count": 0,
        "depbar_count": 0,
        "warpsync_count": 0,
        "membar_count": 0,
        "local_loads": 0,
        "local_stores": 0,
        "global_loads": {"256b": 0, "128b": 0, "64b": 0, "32b": 0, "16b": 0, "8b": 0, "other": 0, "total": 0},
        "global_stores": {"256b": 0, "128b": 0, "64b": 0, "32b": 0, "16b": 0, "8b": 0, "other": 0, "total": 0},
        "shared_loads": {"256b": 0, "128b": 0, "64b": 0, "32b": 0, "16b": 0, "8b": 0, "other": 0, "total": 0},
        "shared_stores": {"256b": 0, "128b": 0, "64b": 0, "32b": 0, "16b": 0, "8b": 0, "other": 0, "total": 0},
        "cache_policy_hints": {
            "l2_evict_first": 0,
            "l2_evict_last": 0,
            "l1_no_allocate": 0,
            "createpolicy_evict_first": 0,
            "createpolicy_evict_last": 0,
        },
        "async_copy_count": 0,
        "tma_count": 0,
        "tma_control_count": 0,
        "pdl_count": 0,
        "shfl_count": 0,
        "atomic_count": 0,
        "tensor_ops": {
            "hmma": 0,
            "imma": 0,
            "qmma": 0,
            "omma": 0,
            "dmma": 0,
            "mma_sync": 0,
            "wgmma": 0,
            "tcgen05": 0,
        },
        "fp8_ops": 0,
        "nvfp4_ops": 0,
    }


def _sass_width_bucket(opcode: str) -> str:
    op = opcode.upper()
    if ".256" in op or ".V8" in op:
        return "256b"
    if ".128" in op or ".V4" in op:
        return "128b"
    if ".64" in op or ".V2" in op:
        return "64b"
    if ".U16" in op or ".S16" in op or ".16" in op:
        return "16b"
    if ".U8" in op or ".S8" in op or ".8" in op:
        return "8b"
    return "32b"


_RE_SASS_FN = re.compile(r"^\s*Function\s*:\s*(\S+)")
_RE_SASS_ARCH = re.compile(r"code\s+for\s+(sm_\d+[a-z]?)", re.IGNORECASE)
_RE_SASS_TARGET = re.compile(r"^\s*\.target\s+(sm_\d+[a-z]?)", re.IGNORECASE)
_RE_SASS_LINE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)(.*)")


def parse_sass(text: str) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Parse `cuobjdump --dump-sass` output into (detected_arch, {kernel_name: inst_stats})."""
    detected_arch: str | None = None
    per_fn: dict[str, dict[str, Any]] = {}
    barrier_ids: dict[str, set[str]] = {}
    cur_fn: str | None = None

    for line in (text or "").splitlines():
        m_arch = _RE_SASS_ARCH.search(line) or _RE_SASS_TARGET.search(line)
        if m_arch and detected_arch is None:
            detected_arch = m_arch.group(1).lower()
            continue
        m_fn = _RE_SASS_FN.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            per_fn[cur_fn] = _empty_inst_stats("sass")
            barrier_ids[cur_fn] = set()
            continue
        m_inst = _RE_SASS_LINE.match(line)
        if not m_inst:
            continue
        if cur_fn is None:
            cur_fn = "<anonymous>"
            per_fn[cur_fn] = _empty_inst_stats("sass")
            barrier_ids[cur_fn] = set()
        op = m_inst.group(1).upper()
        operands = (m_inst.group(2) or "").split(";", 1)[0].strip()
        st = per_fn[cur_fn]
        st["total_instructions"] += 1

        if op.startswith("BAR.SYNC") or op == "BAR":
            st["bar_sync_count"] += 1
            m_bid = re.search(r"(0x[0-9a-fA-F]+|\d+)", operands)
            barrier_ids[cur_fn].add(m_bid.group(1).lower() if m_bid else "0x0")
        elif op.startswith("BSYNC"):
            st["bsync_count"] += 1
        elif op.startswith("DEPBAR"):
            st["depbar_count"] += 1
        elif op.startswith("WARPSYNC"):
            st["warpsync_count"] += 1
        elif op.startswith("MEMBAR") or op.startswith("FENCE"):
            st["membar_count"] += 1

        if op.startswith("LDL"):
            st["local_loads"] += 1
        elif op.startswith("STL"):
            st["local_stores"] += 1

        if op.startswith("LDGSTS"):
            st["async_copy_count"] += 1
        elif op.startswith("UTMA") or "TMA" in op:
            # Separate TMA control/flush/prefetch ops (e.g. UTMACMDFLUSH, UTMAFENCE, UTMACCTL, UTMAPF) from data transfers!
            if any(ctrl in op for ctrl in ("FLUSH", "FENCE", "CCTL", "PF", "PREFETCH", "COMMIT", "WAIT")):
                st["tma_control_count"] += 1
            else:
                st["tma_count"] += 1
        elif op.startswith("LDG"):
            b = _sass_width_bucket(op)
            st["global_loads"][b] += 1
            st["global_loads"]["total"] += 1
        elif op.startswith("STG"):
            b = _sass_width_bucket(op)
            st["global_stores"][b] += 1
            st["global_stores"]["total"] += 1

        if op.startswith(("LDG", "STG", "LDGSTS", "UTMA")) or "TMA" in op:
            cph = st["cache_policy_hints"]
            op_parts = op.split(".")
            if "EF" in op_parts or "EVICT_FIRST" in op:
                cph["l2_evict_first"] += 1
            if "EL" in op_parts or "EVICT_LAST" in op:
                cph["l2_evict_last"] += 1
            if "NA" in op_parts or "NO_ALLOCATE" in op or "CS" in op_parts:
                cph["l1_no_allocate"] += 1

        if op.startswith("LDS"):
            b = _sass_width_bucket(op)
            st["shared_loads"][b] += 1
            st["shared_loads"]["total"] += 1
        elif op.startswith("STS"):
            b = _sass_width_bucket(op)
            st["shared_stores"][b] += 1
            st["shared_stores"]["total"] += 1

        if op.startswith("SHFL"):
            st["shfl_count"] += 1
        if op.startswith(("ATOM", "RED")):
            st["atomic_count"] += 1
        if "GRIDDEPCONTROL" in op:
            st["pdl_count"] += 1

        if op.startswith("HMMA"):
            st["tensor_ops"]["hmma"] += 1
        elif op.startswith("IMMA"):
            st["tensor_ops"]["imma"] += 1
        elif op.startswith("QMMA"):
            st["tensor_ops"]["qmma"] += 1
            st["fp8_ops"] += 1
        elif op.startswith("OMMA"):
            st["tensor_ops"]["omma"] += 1
            # NVFP4 OMMA (e.g. OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X) uses UE4M3 as block-scale, NOT FP8 arithmetic!
            if "E2M1" in op or "FP4" in op or "F4" in op:
                st["nvfp4_ops"] += 1
            elif "E4M3" in op or "E5M2" in op or "FP8" in op:
                st["fp8_ops"] += 1
        elif op.startswith("DMMA"):
            st["tensor_ops"]["dmma"] += 1
        elif op.startswith("GMMA") or op.startswith("WGMMA"):
            st["tensor_ops"]["wgmma"] += 1
        elif op.startswith("TCGEN05") or op.startswith("UTCMMA"):
            st["tensor_ops"]["tcgen05"] += 1

        if any(tok in op for tok in ("E2M1", "NVF4", "MXF4", "FP4")):
            if not op.startswith("OMMA"):
                st["nvfp4_ops"] += 1
        elif any(tok in op for tok in ("E4M3", "E5M2", "FP8", "F2FP.F8")):
            if not op.startswith(("QMMA", "OMMA")):
                st["fp8_ops"] += 1

    for fn, st in per_fn.items():
        ids = barrier_ids.get(fn, set())
        st["distinct_barriers_used"] = len(ids)
        max_id = -1
        for bid in ids:
            try:
                max_id = max(max_id, int(bid, 0))
            except ValueError:
                pass
        st["allocated_barriers_est"] = (max_id + 1) if max_id >= 0 else len(ids)
    return detected_arch, per_fn


def _ptx_width_bucket(op: str) -> str:
    low = op.lower()
    vec = 1
    if ".v8." in low:
        vec = 8
    elif ".v4." in low:
        vec = 4
    elif ".v2." in low:
        vec = 2
    elem_bits = 32
    if ".b256" in low:
        elem_bits = 256
    elif ".b128" in low:
        elem_bits = 128
    elif any(t in low for t in (".b64", ".u64", ".s64", ".f64")):
        elem_bits = 64
    elif any(t in low for t in (".b16", ".u16", ".s16", ".f16", ".bf16")):
        elem_bits = 16
    elif any(t in low for t in (".b8", ".u8", ".s8")):
        elem_bits = 8
    bits = vec * elem_bits
    if bits >= 256:
        return "256b"
    if bits >= 128:
        return "128b"
    if bits == 64:
        return "64b"
    if bits == 32:
        return "32b"
    if bits == 16:
        return "16b"
    if bits == 8:
        return "8b"
    return "other"


_RE_PTX_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_RE_PTX_TARGET = re.compile(r"^\s*\.target\s+(sm_\d+[a-z]?)", re.IGNORECASE)
_RE_PTX_ENTRY = re.compile(r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_$]+)")
# Include `:` and uppercase letters in PTX opcodes so modifiers like
# `kind::mxf4nvf4`, `scale_vec::4X`, `shared::cta` parse completely.
_RE_PTX_OP = re.compile(r"^\s*(?:@!?%p\d+\s+)?([A-Za-z][A-Za-z0-9_.:]+)(?:\s+(.*))?$")


def _strip_ptx_comments(text: str) -> str:
    return _RE_PTX_COMMENTS.sub(
        lambda m: ("\n" * m.group(0).count("\n") + " ") if m.group(0).startswith("/*") else "",
        text or "",
    )


def parse_ptx(text: str) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Parse PTX text into (target_arch, {kernel_name: inst_stats})."""
    detected_arch: str | None = None
    per_fn: dict[str, dict[str, Any]] = {}
    barrier_ids: dict[str, set[str]] = {}
    cur_fn: str | None = None
    in_body = False
    brace_depth = 0

    for raw_line in _strip_ptx_comments(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_tgt = _RE_PTX_TARGET.match(line)
        if m_tgt and detected_arch is None:
            detected_arch = m_tgt.group(1).lower()
            continue
        m_ent = _RE_PTX_ENTRY.match(line)
        if m_ent:
            cur_fn = m_ent.group(1)
            per_fn[cur_fn] = _empty_inst_stats("ptx")
            barrier_ids[cur_fn] = set()
            in_body = "{" in line
            brace_depth = line.count("{") - line.count("}")
            continue
        if cur_fn is None:
            continue
        if not in_body:
            if "{" in line:
                in_body = True
                brace_depth += line.count("{") - line.count("}")
            continue
        brace_depth += line.count("{") - line.count("}")
        if brace_depth <= 0:
            in_body = False
            cur_fn = None
            continue
        if line.startswith((".", "{", "}", "$")):
            continue
        m_op = _RE_PTX_OP.match(line.rstrip(";").strip())
        if not m_op:
            continue
        op = m_op.group(1).lower()
        operands = (m_op.group(2) or "").strip()
        st = per_fn[cur_fn]
        st["total_instructions"] += 1

        if op.startswith(("bar.sync", "barrier.sync")):
            st["bar_sync_count"] += 1
            m_bid = re.match(r"(\d+|0x[0-9a-f]+)", operands, re.IGNORECASE)
            barrier_ids[cur_fn].add(m_bid.group(1).lower() if m_bid else "0")
        elif op.startswith("bar.warp.sync"):
            st["warpsync_count"] += 1
        elif op.startswith(("membar", "fence")):
            st["membar_count"] += 1

        if op.startswith("createpolicy"):
            cph = st["cache_policy_hints"]
            if "l2::evict_first" in op:
                cph["createpolicy_evict_first"] += 1
                cph["l2_evict_first"] += 1
            if "l2::evict_last" in op:
                cph["createpolicy_evict_last"] += 1
                cph["l2_evict_last"] += 1
        else:
            cph = st["cache_policy_hints"]
            if "l2::evict_first" in op:
                cph["l2_evict_first"] += 1
            if "l2::evict_last" in op:
                cph["l2_evict_last"] += 1
            if "l1::no_allocate" in op:
                cph["l1_no_allocate"] += 1

        if op.startswith("ld.local"):
            st["local_loads"] += 1
        elif op.startswith("st.local"):
            st["local_stores"] += 1
        elif op.startswith("cp.async.bulk"):
            # Separate TMA control/sync ops from actual TMA data copy operations!
            if any(ctrl in op for ctrl in (".commit_group", ".wait_group", ".prefetch")):
                st["tma_control_count"] += 1
            else:
                st["tma_count"] += 1
        elif op.startswith("cp.async"):
            if not any(ctrl in op for ctrl in (".commit_group", ".wait_group", ".wait_all")):
                st["async_copy_count"] += 1
        elif op.startswith("ld.global"):
            b = _ptx_width_bucket(op)
            st["global_loads"][b] += 1
            st["global_loads"]["total"] += 1
        elif op.startswith("st.global"):
            b = _ptx_width_bucket(op)
            st["global_stores"][b] += 1
            st["global_stores"]["total"] += 1
        elif op.startswith("ld.shared"):
            b = _ptx_width_bucket(op)
            st["shared_loads"][b] += 1
            st["shared_loads"]["total"] += 1
        elif op.startswith("st.shared"):
            b = _ptx_width_bucket(op)
            st["shared_stores"][b] += 1
            st["shared_stores"]["total"] += 1
        elif op.startswith("shfl"):
            st["shfl_count"] += 1
        elif op.startswith(("atom.", "red.")):
            st["atomic_count"] += 1
        elif op.startswith("griddepcontrol"):
            st["pdl_count"] += 1
        elif op.startswith("mma.sync"):
            st["tensor_ops"]["mma_sync"] += 1
            if "e2m1" in op or "mxf4" in op or "nvf4" in op:
                st["nvfp4_ops"] += 1
            elif "e4m3" in op or "e5m2" in op:
                st["fp8_ops"] += 1
        elif op.startswith("wgmma"):
            st["tensor_ops"]["wgmma"] += 1
        elif op.startswith("tcgen05"):
            st["tensor_ops"]["tcgen05"] += 1

        if ("e2m1" in op or "mxf4" in op or "nvf4" in op) and not op.startswith("mma.sync"):
            st["nvfp4_ops"] += 1
        elif ("e4m3" in op or "e5m2" in op) and not op.startswith("mma.sync"):
            st["fp8_ops"] += 1

    for fn, st in per_fn.items():
        ids = barrier_ids.get(fn, set())
        st["distinct_barriers_used"] = len(ids)
        max_id = -1
        for bid in ids:
            try:
                max_id = max(max_id, int(bid, 0))
            except ValueError:
                pass
        st["allocated_barriers_est"] = (max_id + 1) if max_id >= 0 else len(ids)
    return detected_arch, per_fn


# --------------------------------------------------------------------------- Labeled Heuristics & FP8/NVFP4 Notes

def _resolve_heuristic_sku_context(
    arch: str,
    chip: str | None = None,
) -> tuple[float | None, str | None, str | None]:
    """Resolve (l2_mib, memory_model, chip_id) from sku_catalog without hardcoding a single SKU."""
    prof: ChipProfile | None = None
    if chip:
        prof = resolve_chip_profile(chip)
    if prof is None:
        if base_arch(arch) == "sm_121":
            return None, "unified_coherent", None
        return None, None, None
    mem_model = "unified_coherent" if prof.unified_memory else "discrete"
    return prof.l2_cache_mib, mem_model, prof.chip_id


_VEC_LOOP_INTENT_RE = re.compile(
    r"(?:float4|uint4|int4|double2|short8|char16|T\.vectorized|reinterpret_cast\s*<\s*(?:const\s+)?(?:float4|uint4|int4)|#pragma\s+unroll)",
    re.IGNORECASE,
)


def build_labeled_heuristics(
    kernel_rec: dict[str, Any],
    inst: dict[str, Any],
    arch: str,
    *,
    source_text: str | None = None,
    chip: str | None = None,
) -> list[dict[str, Any]]:
    """Generate explicitly labeled static heuristics (local/spill, hidden stack LMEM, coalescing, bank conflicts, SKU/L2 advisories)."""
    heuristics: list[dict[str, Any]] = []
    spec = get_arch_spec(arch)
    b_arch = base_arch(arch)
    l2_mib, memory_model, chip_id = _resolve_heuristic_sku_context(arch, chip=chip)

    spill_st = kernel_rec.get("spill_stores")
    spill_ld = kernel_rec.get("spill_loads")
    stack_raw = kernel_rec.get("stack_bytes")
    lmem_raw = kernel_rec.get("local_mem_bytes")
    stack_b = int(stack_raw) if stack_raw is not None else 0
    lmem_b = int(lmem_raw) if lmem_raw is not None else 0
    has_insts = inst.get("source") not in (None, "none")
    ldl_stl = (int(inst.get("local_loads", 0)) + int(inst.get("local_stores", 0))) if has_insts else None

    spills_known = spill_st is not None or spill_ld is not None
    spills_total = (int(spill_st or 0) + int(spill_ld or 0)) if spills_known else None

    if (spills_total and spills_total > 0) or stack_b > 0 or lmem_b > 0 or (ldl_stl and ldl_stl > 0):
        heuristics.append({
            "name": "local_memory_spill_heuristic",
            "kind": "heuristic",
            "severity": "high" if ((spills_total and spills_total > 0) or (ldl_stl and ldl_stl > 0) or stack_b > 0) else "medium",
            "confidence": "high" if (spills_total or ldl_stl) else "medium",
            "evidence": {
                "spill_stores_bytes": spill_st,
                "spill_loads_bytes": spill_ld,
                "stack_bytes": stack_raw,
                "local_mem_bytes": lmem_raw,
                "local_load_insts": inst.get("local_loads") if has_insts else None,
                "local_store_insts": inst.get("local_stores") if has_insts else None,
            },
            "message": (
                "Heuristic (local/spill): Kernel exhibits local-memory traffic, stack frame, or register spills. "
                "Local memory hits L1/L2/DRAM and hurts latency; tighten live ranges, reduce accumulator footprint, "
                "or check __launch_bounds__ / maxrregcount pressure."
            ),
        })
    elif not spills_known and (not has_insts or (stack_raw is None and lmem_raw is None)):
        heuristics.append({
            "name": "local_memory_spill_heuristic",
            "kind": "heuristic",
            "severity": "unknown",
            "confidence": "low",
            "evidence": {
                "spill_stores_bytes": None,
                "spill_loads_bytes": None,
                "stack_bytes": stack_raw,
                "local_mem_bytes": lmem_raw,
            },
            "message": (
                "Heuristic (local/spill): Register spill and stack/local-memory counts unavailable without ptxas -v "
                "or SASS/resource-usage output; supply ptxas, cuobjdump, --ptxas-log, or nvdisasm-enabled SASS."
            ),
        })
    else:
        heuristics.append({
            "name": "local_memory_spill_heuristic",
            "kind": "heuristic",
            "severity": "ok",
            "confidence": "high",
            "evidence": {
                "spill_stores_bytes": spill_st,
                "spill_loads_bytes": spill_ld,
                "stack_bytes": stack_raw,
                "local_load_insts": inst.get("local_loads") if has_insts else None,
                "local_store_insts": inst.get("local_stores") if has_insts else None,
            },
            "message": "Heuristic (local/spill): No register spills, stack frame, or LDL/STL local-memory ops detected.",
        })

    # Explicit hidden stack-frame LMEM warning when stack_bytes > 0 despite 0 spill loads and 0 spill stores
    if stack_b > 0 and (spill_ld == 0 and spill_st == 0):
        heuristics.append({
            "name": "hidden_stack_frame_lmem_risk",
            "code": "HIDDEN_STACK_FRAME_LMEM_RISK",
            "kind": "heuristic",
            "severity": "high",
            "confidence": "high",
            "evidence": {
                "stack_bytes": stack_b,
                "spill_stores_bytes": spill_st,
                "spill_loads_bytes": spill_ld,
                "local_mem_bytes": lmem_raw,
                "local_load_insts": inst.get("local_loads") if has_insts else None,
                "local_store_insts": inst.get("local_stores") if has_insts else None,
            },
            "message": (
                f"Heuristic (HIDDEN_STACK_FRAME_LMEM_RISK): Kernel allocates a {stack_b} B stack frame despite "
                "0 register spill loads and 0 spill stores. Non-constant indexing of local arrays lowers to "
                "stack-frame local-memory (LMEM) traffic invisible to register-spill counts; replace dynamic "
                "array indexing with compile-time unrolled selection or register variables."
            ),
        })

    gl = inst.get("global_loads") or {}
    gs = inst.get("global_stores") or {}
    tot_g = int(gl.get("total", 0)) + int(gs.get("total", 0))
    wide_g = (
        int(gl.get("256b", 0))
        + int(gs.get("256b", 0))
        + int(gl.get("128b", 0))
        + int(gs.get("128b", 0))
        + int(inst.get("async_copy_count", 0))
        + int(inst.get("tma_count", 0))
    )
    narrow_g = int(gl.get("32b", 0)) + int(gl.get("16b", 0)) + int(gl.get("8b", 0)) + int(gs.get("32b", 0)) + int(gs.get("16b", 0)) + int(gs.get("8b", 0))
    if has_insts and tot_g > 0:
        narrow_ratio = round(narrow_g / float(tot_g), 3)
        if narrow_ratio >= 0.6 and wide_g == 0:
            heuristics.append({
                "name": "global_coalescing_heuristic",
                "kind": "heuristic",
                "severity": "medium",
                "confidence": "medium",
                "evidence": {
                    "global_loads": gl,
                    "global_stores": gs,
                    "narrow_ratio": narrow_ratio,
                    "async_copy_count": int(inst.get("async_copy_count", 0)),
                    "tma_count": int(inst.get("tma_count", 0)),
                },
                "message": (
                    f"Heuristic (coalescing): {int(narrow_ratio * 100)}% of global memory ops are <=32-bit with zero 128-bit/256-bit/async/TMA transfers. "
                    + ("Consider vectorized 128-bit/256-bit loads (float4/uint4/ld.global.v4/v8.u32) or TMA cp.async.bulk for contiguous tiles."
                       if spec.has_tma else
                       "Consider vectorized 128-bit loads (float4/int4/ld.global.v4) or cp.async (LDGSTS) for contiguous tiles.")
                ),
            })
        else:
            heuristics.append({
                "name": "global_coalescing_heuristic",
                "kind": "heuristic",
                "severity": "ok",
                "confidence": "low",
                "evidence": {"global_loads": gl, "global_stores": gs, "narrow_ratio": narrow_ratio},
                "message": (
                    "Heuristic (coalescing): Static instruction widths include wide/vectorized or async transfers; "
                    "runtime sector efficiency must still be verified with Nsight Compute."
                ),
            })

        # Explicit NARROW_VECTOR_LOAD_WARNING / LDG128_EMISSION_WARNING when loads lower only to 32b/64b
        tot_g_loads = int(gl.get("total", 0))
        wide_g_loads = (
            int(gl.get("256b", 0))
            + int(gl.get("128b", 0))
            + int(inst.get("async_copy_count", 0))
            + int(inst.get("tma_count", 0))
        )
        scalar_32_64_loads = int(gl.get("32b", 0)) + int(gl.get("64b", 0))
        vec_loop_intent = bool(source_text and _VEC_LOOP_INTENT_RE.search(source_text))
        if tot_g_loads > 0 and wide_g_loads == 0 and scalar_32_64_loads > 0 and (
            vec_loop_intent or (scalar_32_64_loads / float(tot_g_loads) >= 0.6 and scalar_32_64_loads >= 2)
        ):
            heuristics.append({
                "name": "narrow_vector_load_warning",
                "code": "NARROW_VECTOR_LOAD_WARNING",
                "alias_codes": ["LDG128_EMISSION_WARNING"],
                "kind": "heuristic",
                "severity": "medium",
                "confidence": "high" if vec_loop_intent else "medium",
                "evidence": {
                    "global_loads": gl,
                    "scalar_32b_64b_loads": scalar_32_64_loads,
                    "wide_loads": wide_g_loads,
                    "vectorized_loop_intent_in_source": vec_loop_intent,
                },
                "message": (
                    "Heuristic (NARROW_VECTOR_LOAD_WARNING / LDG128_EMISSION_WARNING): "
                    f"Global loads lowered to {scalar_32_64_loads} scalar 32b/64b loads with zero 128b/256b/async/TMA emission. "
                    "Force aligned 128-bit loads (uint4/float4 -> LDG.128) or 256-bit loads (ld.global...v8.u32 -> LDG.256 on Blackwell) "
                    "for contiguous streaming loops."
                ),
            })

    # General SKU/L2-driven cache-policy & streaming bandwidth advisories
    cph = inst.get("cache_policy_hints") or {}
    is_small_l2_or_unified = (memory_model == "unified_coherent") or (l2_mib is not None and l2_mib <= 32.0)
    if is_small_l2_or_unified:
        eff_l2 = float(l2_mib) if l2_mib is not None else None
        cold_tile_mib = round(eff_l2 * 0.67, 1) if eff_l2 is not None else None
        is_blackwell = b_arch in ("sm_120", "sm_121")
        bw_note = (
            " On Blackwell streaming loads, benchmark 256-bit `ld.global.L1::no_allocate.L2::evict_first.v8.u32` "
            "against `cp.async`, which can hit a lower streaming bandwidth ceiling on cold tiles."
            if is_blackwell
            else ""
        )
        l2_desc = f", L2={eff_l2:g} MiB" if eff_l2 is not None else ""
        thresh_desc = f" (>= {cold_tile_mib:g} MiB)" if cold_tile_mib is not None else ""
        heuristics.append({
            "name": "small_l2_cache_policy_advisory",
            "code": "SMALL_L2_CACHE_POLICY_ADVISORY",
            "kind": "heuristic",
            "severity": "info",
            "confidence": "medium",
            "evidence": {
                "chip": chip_id,
                "l2_cache_mib": eff_l2,
                "memory_model": memory_model,
                "cold_tile_threshold_mib": cold_tile_mib,
                "cache_policy_hints": cph,
                "global_loads_256b": int(gl.get("256b", 0)),
                "async_copy_count": int(inst.get("async_copy_count", 0)),
            },
            "message": (
                f"Heuristic (small-L2 / unified cache policy{l2_desc}): "
                f"Apply `L2::evict_first` (`createpolicy.fractional.L2::evict_first`) only to cold "
                f"streaming read-only buffers exceeding ~67% of L2{thresh_desc}; do NOT apply `evict_first` to "
                "frequently reused inputs or warm intermediates. If persisting L2 (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`) is used, "
                "call `cuCtxResetPersistingL2Cache()` before large compute-bound kernels to prevent stale `evict_last` lines "
                f"from starving L2 working sets.{bw_note}"
            ),
        })

    sl = inst.get("shared_loads") or {}
    ss = inst.get("shared_stores") or {}
    tot_s = int(sl.get("total", 0)) + int(ss.get("total", 0))
    smem_raw = kernel_rec.get("smem_bytes")
    smem_b = int(smem_raw) if smem_raw is not None else 0
    smem_desc = f"{smem_b}B" if smem_raw is not None else "unavailable"
    pow2_stride_hint = False
    if source_text:
        if re.search(r"__shared__[^\n;]*\[\s*\d+\s*\]\[\s*(?:32|64|128|256)\s*\]", source_text):
            pow2_stride_hint = True
    if tot_s > 0 or smem_b > 0:
        total_insts = max(1, int(inst.get("total_instructions", 0)))
        smem_density = round(tot_s / float(total_insts), 3) if has_insts else None
        narrow_s = int(sl.get("32b", 0)) + int(sl.get("16b", 0)) + int(ss.get("32b", 0)) + int(ss.get("16b", 0))
        risk = "medium" if (pow2_stride_hint or (smem_density is not None and smem_density >= 0.20 and narrow_s >= 4)) else "low"
        msg = (
            "Heuristic (smem bank conflict): "
            + ("Detected power-of-2 inner dimension on __shared__ 2D array (high 32-way bank-conflict risk on column access; pad inner dim by +1 word or XOR-swizzle). "
               if pow2_stride_hint else "")
            + (f"Shared ops={tot_s} ({int(smem_density * 100)}% of {total_insts} insts, static SMEM={smem_desc}). "
               if smem_density is not None else f"Static SMEM={smem_desc} (SASS/PTX unavailable). ")
            + "Static analysis cannot prove conflict-free indexing; confirm wavefronts/bank-conflicts in Nsight Compute."
        )
        heuristics.append({
            "name": "smem_bank_conflict_heuristic",
            "kind": "heuristic",
            "severity": risk,
            "confidence": "medium" if pow2_stride_hint else "low",
            "evidence": {
                "shared_loads": sl,
                "shared_stores": ss,
                "smem_op_density": smem_density,
                "static_smem_bytes": smem_raw,
                "power_of_two_2d_shared_decl": pow2_stride_hint,
            },
            "message": msg,
        })

    return heuristics


def build_fp8_nvfp4_isa_notes(arch: str, inst: dict[str, Any]) -> list[dict[str, str]]:
    """Return architecture-specific FP8 / NVFP4 / Tensor Core ISA notes and mismatch warnings."""
    norm = normalize_arch(arch)
    spec = get_arch_spec(norm)
    notes: list[dict[str, str]] = []
    for line in spec.isa_notes:
        notes.append({"level": "info", "topic": "arch_isa", "note": line})

    fp8 = int(inst.get("fp8_ops", 0))
    fp4 = int(inst.get("nvfp4_ops", 0))
    tops = inst.get("tensor_ops") or {}

    if fp8 > 0 and not spec.has_native_fp8_mma:
        notes.append({
            "level": "warning",
            "topic": "fp8_unsupported",
            "note": f"FP8 instructions detected ({fp8}) but {norm} ({spec.family}) has NO native FP8 Tensor Core MMA; target sm_89 or sm_120/sm_121.",
        })
    if fp4 > 0 and not spec.has_native_nvfp4_mma:
        notes.append({
            "level": "warning",
            "topic": "nvfp4_unsupported",
            "note": f"NVFP4/FP4 instructions detected ({fp4}) but {norm} ({spec.family}) has NO native NVFP4 block-scaled MMA; target sm_120a or sm_121a.",
        })
    if spec.supports_arch_accel_suffix and not norm.endswith("a"):
        notes.append({
            "level": "warning" if fp4 > 0 else "info",
            "topic": "arch_accel_suffix",
            "note": (
                f"Compiled for base `{norm}` (forward-compatible within family). "
                f"Block-scaled NVFP4 mma.sync (m16n8k64 kind::mxf4nvf4) requires `{norm}a`; "
                f"FP8 k32 mma.sync and basic 1D TMA cp.async.bulk.tensor assemble on base `{norm}`."
            ),
        })
    if int(tops.get("wgmma", 0)) > 0 and not spec.has_wgmma:
        notes.append({
            "level": "error",
            "topic": "wgmma_unsupported",
            "note": f"wgmma detected, but {norm} does NOT support Hopper wgmma; use warp-synchronous mma.sync.",
        })
    if int(tops.get("tcgen05", 0)) > 0 and not spec.has_tcgen05_tmem:
        notes.append({
            "level": "error",
            "topic": "tcgen05_unsupported",
            "note": f"tcgen05/TMEM detected, but {norm} (consumer/workstation Blackwell / GB10) does NOT support datacenter sm_100 tcgen05/TMEM.",
        })
    return notes


# --------------------------------------------------------------------------- Main Offline Analyzer

def _has_elf_magic(path: Path) -> bool:
    """Return True iff the file begins with the 4-byte ELF magic header (\\x7fELF)."""
    try:
        with path.open("rb") as fh:
            return fh.read(4) == b"\x7fELF"
    except OSError:
        return False


def _unavailable_occupancy(
    arch: str,
    *,
    block_threads: int,
    dynamic_smem_bytes: int,
    registers: int | None,
    smem_bytes: int | None,
    barriers: int | None,
    reason: str,
) -> dict[str, Any]:
    """Return schema-complete occupancy dict with None for unmeasured metrics (never fabricated 0/100%)."""
    norm = normalize_arch(arch)
    spec = get_arch_spec(norm)
    threads = int(block_threads)
    warps_per_block = (threads + spec.warp_size - 1) // spec.warp_size if threads > 0 else None
    return {
        "arch": norm,
        "base_arch": spec.arch,
        "valid_launch": None,
        "invalid_reasons": [],
        "block_threads": threads,
        "warps_per_block": warps_per_block,
        "registers_per_thread": registers,
        "effective_registers_per_thread": None,
        "regs_per_warp_allocated": None,
        "reg_alloc_unit_per_warp": spec.reg_alloc_unit_per_warp,
        "sm_subpartitions": spec.sm_subpartitions,
        "static_smem_bytes": smem_bytes,
        "dynamic_smem_bytes": int(dynamic_smem_bytes),
        "total_smem_bytes": None,
        "reserved_smem_per_block_bytes": spec.reserved_smem_per_block_bytes,
        "allocated_smem_per_block_bytes": None,
        "aligned_smem_bytes": None,
        "smem_alloc_unit_bytes": spec.smem_alloc_unit_bytes,
        "smem_requires_opt_in": None,
        "static_smem_exceeds_default": None,
        "smem_exceeds_limit": None,
        "barriers": barriers,
        "barriers_limit_occupancy": spec.barriers_limit_occupancy,
        "blocks_by_warps": None,
        "blocks_by_regs": None,
        "blocks_by_smem": None,
        "blocks_by_barriers": None,
        "max_blocks_per_sm": spec.max_blocks_per_sm,
        "active_blocks_per_sm": None,
        "active_warps_per_sm": None,
        "max_warps_per_sm": spec.max_warps_per_sm,
        "theoretical_occupancy_pct": None,
        "limiting_factors": [],
        "next_register_cliff": None,
        "register_drop_cliff": None,
        "next_smem_cliff": None,
        "smem_drop_cliff": None,
        "unavailable_reason": reason,
    }


_RE_PTX_TARGET_QUICK = re.compile(r"(?:^|\s)\.target\s+([A-Za-z0-9_]+)", re.MULTILINE)
_RE_PTX_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_PTX_LINE_COMMENT = re.compile(r"//[^\n]*")


def _quick_ptx_target(ptx_text: str) -> str | None:
    """Extract `.target sm_*` from the PTX header in O(1), stripping /* ... */ and // comments."""
    if not ptx_text:
        return None
    head = ptx_text[:8192]
    head_clean = _RE_PTX_LINE_COMMENT.sub("", _RE_PTX_BLOCK_COMMENT.sub(" ", head))
    m = _RE_PTX_TARGET_QUICK.search(head_clean)
    if m:
        return m.group(1).strip()
    full_clean = _RE_PTX_LINE_COMMENT.sub("", _RE_PTX_BLOCK_COMMENT.sub(" ", ptx_text))
    m = _RE_PTX_TARGET_QUICK.search(full_clean)
    return m.group(1).strip() if m else None


def analyze_file(
    input_path: Path | str,
    *,
    arch: str | None = None,
    chip: str | None = None,
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
    kernel_filter: str | None = None,
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    extra_nvcc_flags: Sequence[str] = (),
    nvcc_path: str | None = None,
    ptxas_path: str | None = None,
    cuobjdump_path: str | None = None,
    sass_file: Path | str | None = None,
    ptx_file: Path | str | None = None,
    ptxas_log: Path | str | None = None,
    runner: SubprocFn | None = None,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
    compile_timeout_s: int = DEFAULT_COMPILE_TIMEOUT_S,
    include_sass: bool = True,
    dev_mode: bool = False,
) -> dict[str, Any]:
    """Analyze a `.cu`, `.ptx`, or `.cubin` artifact offline (100% CPU-only)."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    resolved_chip: ChipProfile | None = None
    if chip is not None:
        resolved_chip = resolve_chip_profile(chip)
        if arch is None:
            norm_arch = normalize_arch(resolved_chip.arch)
        else:
            validate_chip_arch(chip, arch)
            norm_arch = normalize_arch(arch)
    else:
        norm_arch = normalize_arch(arch or "sm_120")

    ext = path.suffix.lower()
    if ext not in (".cu", ".ptx", ".cubin"):
        raise ValueError(f"Unsupported input extension {ext!r}; expected .cu, .ptx, or .cubin")

    run_fn = runner or (lambda cmd: _default_run(cmd, timeout=int(compile_timeout_s)))
    cache_enabled = bool(use_cache and runner is None)
    cache_hits: dict[str, bool] = {"cubin": False, "cubin_meta": False, "ptx": False, "ptx_index": False}
    want_sass = bool(include_sass)
    nvcc = discover_cuda_tool("nvcc", explicit=nvcc_path)
    ptxas = discover_cuda_tool("ptxas", explicit=ptxas_path)
    cuobjdump = discover_cuda_tool("cuobjdump", explicit=cuobjdump_path)
    if runner is not None and cuobjdump is None and cuobjdump_path is None:
        cuobjdump = "cuobjdump"

    limitations: list[str] = []
    missing_tools: list[str] = []
    commands_run: list[list[str]] = []
    ptxas_text = ""
    sass_text = ""
    ptx_text = ""
    resource_usage_text = ""
    elf_info: dict[str, Any] = {"elf_arch": None, "virtual_sm": None, "has_reserved_smem_alias": False}
    source_text: str | None = None
    sass_available = False
    ptx_available = False

    if ptxas_log is not None:
        ptxas_text = Path(ptxas_log).read_text(encoding="utf-8", errors="replace")
    if sass_file is not None:
        sass_text = Path(sass_file).read_text(encoding="utf-8", errors="replace")
        sass_available = bool(sass_text.strip())
    if ptx_file is not None:
        ptx_text = Path(ptx_file).read_text(encoding="utf-8", errors="replace")
        ptx_available = bool(ptx_text.strip())

    def _note_missing_tool(tool_name: str) -> None:
        if tool_name not in missing_tools:
            missing_tools.append(tool_name)

    def _fail(msg: str) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "ok": False,
            "input": str(path),
            "input_kind": ext.lstrip("."),
            "arch": norm_arch,
            "error": msg,
            "commands": commands_run,
            "missing_tools": missing_tools,
            "limitations": limitations,
            "kernel_count": 0,
            "kernels": [],
        }

    with tempfile.TemporaryDirectory(prefix="cuda_xray_analyze_") as tmpdir:
        tmp = Path(tmpdir)
        cubin_path: Path | None = None
        cubin_key: str | None = None

        if ext == ".cu":
            source_text = path.read_text(encoding="utf-8", errors="replace")
            if not nvcc:
                _note_missing_tool("nvcc")
                if ptxas_text.strip() or sass_available or ptx_available:
                    limitations.append(
                        "nvcc not found in PATH or /usr/local/cuda/bin; analyzing .cu using supplied sidecar ptxas/SASS/PTX artifacts."
                    )
                else:
                    return _fail("nvcc not found in PATH or /usr/local/cuda/bin; cannot compile .cu offline.")
            else:
                cubin_path = tmp / f"{path.stem}_{norm_arch}.cubin"
                common_flags: list[str] = [f"-arch={norm_arch}"]
                for inc in include_dirs:
                    common_flags.extend(["-I", str(inc)])
                for d in defines:
                    common_flags.append(f"-D{d}")
                common_flags.extend(str(f) for f in extra_nvcc_flags)

                cubin_key = (
                    compute_cu_cache_key(
                        path,
                        arch=norm_arch,
                        kind="cubin",
                        include_dirs=include_dirs,
                        defines=defines,
                        nvcc_flags=extra_nvcc_flags,
                        nvcc_bin=nvcc,
                    )
                    if cache_enabled
                    else None
                )
                cached_cubin = lookup_cached_cubin(cubin_key, cache_dir=cache_dir) if cubin_key else None
                if cached_cubin is not None:
                    c_bytes, c_log = cached_cubin
                    cubin_path.write_bytes(c_bytes)
                    if not ptxas_text:
                        ptxas_text = c_log
                    cache_hits["cubin"] = True
                else:
                    cmd_cubin = [nvcc, "-cubin", *common_flags, "-Xptxas=-v", str(path), "-o", str(cubin_path)]
                    commands_run.append(cmd_cubin)
                    rc, out, err = run_fn(cmd_cubin)
                    if rc != 0:
                        return _fail(f"nvcc compilation failed (rc={rc}): {(err or out).strip()}")
                    compiled_log = (err or "") + "\n" + (out or "")
                    if not ptxas_text:
                        ptxas_text = compiled_log
                    if cubin_key and cubin_path.is_file():
                        try:
                            store_cached_cubin(cubin_key, cubin_path.read_bytes(), ptxas_log=compiled_log, cache_dir=cache_dir)
                        except OSError:
                            pass

                if not ptx_available:
                    ptx_key = (
                        compute_cu_cache_key(
                            path,
                            arch=norm_arch,
                            kind="ptx",
                            include_dirs=include_dirs,
                            defines=defines,
                            nvcc_flags=extra_nvcc_flags,
                            nvcc_bin=nvcc,
                        )
                        if cache_enabled
                        else None
                    )
                    cached_ptx = lookup_cached_ptx(ptx_key, cache_dir=cache_dir) if ptx_key else None
                    if cached_ptx is not None:
                        ptx_text = cached_ptx[0]
                        ptx_available = bool(ptx_text.strip())
                        cache_hits["ptx"] = True
                    else:
                        ptx_out = tmp / f"{path.stem}_{norm_arch}.ptx"
                        cmd_ptx = [nvcc, "-ptx", *common_flags, str(path), "-o", str(ptx_out)]
                        commands_run.append(cmd_ptx)
                        rc_p, _, err_p = run_fn(cmd_ptx)
                        if rc_p == 0 and ptx_out.is_file():
                            ptx_text = ptx_out.read_text(encoding="utf-8", errors="replace")
                            ptx_available = bool(ptx_text.strip())
                            if ptx_key and ptx_available:
                                store_cached_ptx(ptx_key, ptx_text, cache_dir=cache_dir)
                        else:
                            limitations.append(f"nvcc -ptx failed (rc={rc_p}): {err_p.strip()}")

        elif ext == ".ptx":
            primary_ptx_text = path.read_text(encoding="utf-8", errors="replace")
            # Always validate primary .ptx .target in O(1) even when a sidecar ptx_file is also supplied!
            primary_arch_pre = _quick_ptx_target(primary_ptx_text) if primary_ptx_text.strip() else None
            if primary_arch_pre is not None:
                try:
                    norm_primary_ptx = normalize_arch(primary_arch_pre)
                except ValueError as exc:
                    raise ValueError(
                        f"Unsupported PTX .target architecture {primary_arch_pre!r} in {path}: {exc}"
                    ) from exc
                if norm_primary_ptx != norm_arch:
                    return _fail(
                        f"Primary PTX target mismatch: {path.name} targets `{norm_primary_ptx}` vs requested `{norm_arch}`."
                    )
            ptx_text = ptx_text or primary_ptx_text
            ptx_available = bool(ptx_text.strip())
            # Fail closed on unsupported .target sm_* in sidecar PTX too BEFORE invoking ptxas!
            ptx_arch_pre = _quick_ptx_target(ptx_text) if ptx_available else None
            if ptx_arch_pre is not None:
                try:
                    normalize_arch(ptx_arch_pre)
                except ValueError as exc:
                    raise ValueError(
                        f"Unsupported PTX .target architecture {ptx_arch_pre!r} in {path}: {exc}"
                    ) from exc
            if ptxas:
                cubin_path = tmp / f"{path.stem}_{norm_arch}.cubin"
                cmd_ptxas = [ptxas, "-v", f"-arch={norm_arch}", str(path), "-o", str(cubin_path)]
                commands_run.append(cmd_ptxas)
                rc, out, err = run_fn(cmd_ptxas)
                if rc != 0:
                    return _fail(f"ptxas assembly failed (rc={rc}): {(err or out).strip()}")
                if not ptxas_text:
                    ptxas_text = (err or "") + "\n" + (out or "")
            else:
                _note_missing_tool("ptxas")
                limitations.append(
                    "ptxas not found; register, SMEM, spill, and theoretical occupancy metrics are unavailable for .ptx input."
                )
                if not cuobjdump:
                    _note_missing_tool("cuobjdump")
                    limitations.append("cuobjdump not found; cubin ELF/SASS/resource-usage extraction unavailable.")

        elif ext == ".cubin":
            if not _has_elf_magic(path):
                return _fail(f"Invalid or corrupt cubin ELF (missing \\x7fELF magic header): {path}")
            cubin_path = path

        if cubin_path is not None and cubin_path.is_file():
            cached_meta = (
                lookup_cached_cubin_meta(cubin_key, cache_dir=cache_dir)
                if (cubin_key and cache_enabled and ext == ".cu")
                else None
            )
            if cached_meta is not None:
                c_elf = cached_meta.get("elf_info")
                if isinstance(c_elf, dict):
                    elf_info = c_elf
                resource_usage_text = str(cached_meta.get("resource_usage_text") or "")
                cache_hits["cubin_meta"] = True
            elif cuobjdump:
                cmd_elf = [cuobjdump, "--dump-elf", str(cubin_path)]
                commands_run.append(cmd_elf)
                rc_elf, out_elf, err_elf = run_fn(cmd_elf)
                if rc_elf == 0 and out_elf.strip():
                    elf_info = parse_cuobjdump_elf_info(out_elf)
                    if ext == ".cubin" and not elf_info.get("elf_arch"):
                        return _fail(f"Invalid cubin ELF (missing SM architecture in --dump-elf): {cubin_path}")
                elif ext == ".cubin":
                    return _fail(f"Invalid cubin or cuobjdump --dump-elf failed (rc={rc_elf}): {(err_elf or out_elf).strip()}")

                cmd_ru = [cuobjdump, "--dump-resource-usage", str(cubin_path)]
                commands_run.append(cmd_ru)
                rc_ru, out_ru, err_ru = run_fn(cmd_ru)
                if rc_ru == 0 and out_ru.strip():
                    resource_usage_text = out_ru
                else:
                    limitations.append(f"cuobjdump --dump-resource-usage unavailable (rc={rc_ru}): {err_ru.strip()}")

                if cubin_key and cache_enabled and ext == ".cu":
                    store_cached_cubin_meta(
                        cubin_key,
                        {"elf_info": elf_info, "resource_usage_text": resource_usage_text},
                        cache_dir=cache_dir,
                    )

            if cuobjdump:
                if want_sass and not sass_available:
                    sass_fun_sym: str | None = None
                    if kernel_filter:
                        try:
                            _rx_pre = re.compile(kernel_filter, re.IGNORECASE)
                        except re.error:
                            _rx_pre = None
                        if _rx_pre is not None:
                            _pre_syms: list[str] = []
                            for _pe in parse_ptxas_verbose(ptxas_text):
                                _kn = _pe["kernel"]
                                if _kn not in _pre_syms and (_rx_pre.search(_kn) or _rx_pre.search(demangle_short_name(_kn))):
                                    _pre_syms.append(_kn)
                            if not _pre_syms and resource_usage_text:
                                for _kn in parse_cuobjdump_resource_usage(resource_usage_text):
                                    if _kn not in _pre_syms and (_rx_pre.search(_kn) or _rx_pre.search(demangle_short_name(_kn))):
                                        _pre_syms.append(_kn)
                            if len(_pre_syms) == 1:
                                sass_fun_sym = _pre_syms[0]

                    cmd_sass = (
                        [cuobjdump, "--dump-sass", "-fun", sass_fun_sym, str(cubin_path)]
                        if sass_fun_sym
                        else [cuobjdump, "--dump-sass", str(cubin_path)]
                    )
                    commands_run.append(cmd_sass)
                    rc_s, out_s, err_s = run_fn(cmd_sass)
                    if sass_fun_sym and not (rc_s == 0 and "Function :" in out_s):
                        # Fallback to full --dump-sass if -fun failed or returned no disassembly
                        cmd_sass_full = [cuobjdump, "--dump-sass", str(cubin_path)]
                        commands_run.append(cmd_sass_full)
                        rc_s, out_s, err_s = run_fn(cmd_sass_full)
                    if rc_s == 0 and "Function :" in out_s:
                        sass_text = out_s
                        sass_available = True
                    else:
                        reason = (err_s or out_s).strip()
                        if "nvdisasm" in reason.lower():
                            limitations.append(
                                "SASS unavailable: cuobjdump --dump-sass requires nvdisasm, which is not installed "
                                "(falling back to PTX/ptxas/resource-usage analysis)."
                            )
                        else:
                            limitations.append(f"cuobjdump --dump-sass unavailable (rc={rc_s}): {reason or 'no disassembly'}")

                if not ptx_available:
                    cmd_dptx = [cuobjdump, "--dump-ptx", str(cubin_path)]
                    commands_run.append(cmd_dptx)
                    rc_dp, out_dp, _ = run_fn(cmd_dptx)
                    if rc_dp == 0 and ".entry" in out_dp:
                        ptx_text = out_dp
                        ptx_available = True
            elif cached_meta is None:
                _note_missing_tool("cuobjdump")
                limitations.append("cuobjdump not found; cubin SASS/ELF/resource-usage extraction skipped.")

    ptxas_entries = parse_ptxas_verbose(ptxas_text)
    ru_map = parse_cuobjdump_resource_usage(resource_usage_text)
    sass_arch, sass_map = parse_sass(sass_text) if sass_available else (None, {})

    rx = re.compile(kernel_filter, re.IGNORECASE) if kernel_filter else None
    parsed_ptx_mod = (
        parse_ptx_module(ptx_text, cache_dir=cache_dir if use_cache else "off")
        if ptx_available and ptx_text.strip()
        else None
    )
    if parsed_ptx_mod is not None:
        cache_hits["ptx_index"] = bool(parsed_ptx_mod.get("index_cache_hit", False))

    # Single-pass entry-scoped PTX parsing: slice matching entries via the cached PTX index BEFORE parse_ptx()
    ptx_arch: str | None = None
    ptx_map: dict[str, dict[str, Any]] = {}
    if ptx_available and ptx_text.strip():
        ptx_arch = _quick_ptx_target(ptx_text)
        mod_entries_raw = (parsed_ptx_mod.get("entries") or []) if parsed_ptx_mod is not None else []
        if isinstance(mod_entries_raw, dict):
            mod_entry_names = [str(k) for k in mod_entries_raw.keys()]
        else:
            mod_entry_names = [
                str(item.get("name") or "")
                for item in mod_entries_raw
                if isinstance(item, dict) and item.get("name")
            ]
        if rx is not None and ext != ".cubin" and mod_entry_names:
            matched_ptx_entries = [
                ename for ename in mod_entry_names
                if rx.search(ename) or rx.search(demangle_short_name(ename))
            ]
            if matched_ptx_entries:
                for ename in matched_ptx_entries:
                    sl = slice_ptx_entry_from_parsed(parsed_ptx_mod, ename)
                    if sl.get("ok") and sl.get("ptx"):
                        s_arch, s_map = parse_ptx(sl["ptx"])
                        if ptx_arch is None and s_arch is not None:
                            ptx_arch = s_arch
                        ptx_map.update(s_map)
            else:
                ptx_arch, ptx_map = parse_ptx(ptx_text)
        else:
            ptx_arch, ptx_map = parse_ptx(ptx_text)

    # NEVER assign elf_arch from text SASS sidecar heuristics! Only verified cuobjdump --dump-elf counts.
    verified_elf_arch: str | None = elf_info.get("elf_arch")
    if ext == ".cubin":
        if not verified_elf_arch:
            return _fail(
                f"Unable to verify cubin ELF target architecture for {path} "
                f"(cuobjdump --dump-elf did not inspect and validate the ELF binary)."
            )
        try:
            norm_det = normalize_arch(verified_elf_arch)
        except ValueError:
            norm_det = verified_elf_arch
        if norm_det != norm_arch:
            return _fail(
                f"Cubin ELF target mismatch: cubin targets `{norm_det}` but `--arch {norm_arch}` was requested."
            )
    elif ptx_arch is not None:
        try:
            normalize_arch(ptx_arch)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported PTX .target architecture {ptx_arch!r} in {path}: {exc}"
            ) from exc

    # Validate sidecar/input SASS and PTX targets consistently across .cu, .ptx, and .cubin (including nvcc-absent mode).
    if sass_arch:
        try:
            norm_sass = normalize_arch(sass_arch)
        except ValueError:
            norm_sass = sass_arch
        if norm_sass != norm_arch:
            return _fail(f"Sidecar SASS target mismatch: SASS targets `{norm_sass}` vs `{norm_arch}`.")
    if ptx_arch:
        try:
            norm_ptx = normalize_arch(ptx_arch)
        except ValueError:
            norm_ptx = ptx_arch
        if norm_ptx != norm_arch:
            return _fail(f"Sidecar PTX target mismatch: PTX targets `{norm_ptx}` vs `{norm_arch}`.")

    if ext == ".cu":
        if nvcc:
            artifact_provenance = "compiled_cu"
        else:
            artifact_provenance = "unverified_sidecar"
    elif ext == ".cubin":
        artifact_provenance = "inspected_cubin"
    else:
        artifact_provenance = "assembled_ptx" if ptxas else "unverified_ptx_text"

    # Verify sidecar ptxas_log, SASS, and PTX target, symbols, registers, normalized SMEM, and ELF barriers agree with cubin!
    cubin_known_symbols = (
        set(ru_map.keys())
        | set((elf_info.get("regcount_by_fn") or {}).keys())
        | set((elf_info.get("barriers_by_fn") or {}).keys())
        | set(elf_info.get("text_fns") or [])
    )
    arch_spec_req = get_arch_spec(norm_arch)
    for pe in ptxas_entries:
        pe_arch = pe.get("arch")
        if pe_arch:
            try:
                norm_pe = normalize_arch(pe_arch)
            except ValueError:
                norm_pe = pe_arch
            if norm_pe != norm_arch:
                return _fail(
                    f"Sidecar ptxas target mismatch for kernel `{pe['kernel']}`: log targets `{norm_pe}` vs `{norm_arch}`."
                )
        if ext == ".cubin" and cubin_known_symbols:
            if pe["kernel"] not in cubin_known_symbols:
                return _fail(
                    f"Sidecar ptxas symbol mismatch: kernel `{pe['kernel']}` does not exist in cubin symbols {sorted(cubin_known_symbols)}."
                )
            cubin_regs = None
            if pe["kernel"] in ru_map:
                cubin_regs = ru_map[pe["kernel"]].get("registers")
            elif pe["kernel"] in (elf_info.get("regcount_by_fn") or {}):
                cubin_regs = elf_info["regcount_by_fn"][pe["kernel"]]
            if cubin_regs is not None and int(pe["registers"]) != int(cubin_regs):
                return _fail(
                    f"Sidecar ptxas resource mismatch for `{pe['kernel']}`: log reports {pe['registers']} regs vs cubin {cubin_regs} regs."
                )
            if pe["kernel"] in ru_map and ru_map[pe["kernel"]].get("cubin_shared_bytes") is not None:
                raw_sh = int(ru_map[pe["kernel"]]["cubin_shared_bytes"])
                inc_res = arch_spec_req.cubin_shared_includes_reserved or bool(elf_info.get("has_reserved_smem_alias"))
                cubin_user_smem = (
                    raw_sh - arch_spec_req.reserved_smem_per_block_bytes
                    if (inc_res and raw_sh >= arch_spec_req.reserved_smem_per_block_bytes)
                    else raw_sh
                )
                if int(pe.get("smem_bytes", 0)) != cubin_user_smem:
                    return _fail(
                        f"Sidecar ptxas SMEM mismatch for `{pe['kernel']}`: log reports {pe.get('smem_bytes')} B vs normalized cubin {cubin_user_smem} B."
                    )
            elf_bars = (elf_info.get("barriers_by_fn") or {}).get(pe["kernel"])
            if elf_bars is not None and pe.get("barriers_ptxas") is not None and int(pe["barriers_ptxas"]) != int(elf_bars):
                return _fail(
                    f"Sidecar ptxas barrier mismatch for `{pe['kernel']}`: log reports {pe['barriers_ptxas']} barriers vs ELF EIATTR_NUM_BARRIERS {elf_bars}."
                )
    if ext == ".cubin" and cubin_known_symbols:
        for s_fn in sass_map:
            if s_fn != "<anonymous>" and s_fn not in cubin_known_symbols:
                return _fail(f"Sidecar SASS symbol `{s_fn}` does not exist in cubin symbols {sorted(cubin_known_symbols)}.")
        for p_fn in ptx_map:
            if p_fn not in cubin_known_symbols:
                return _fail(f"Sidecar PTX symbol `{p_fn}` does not exist in cubin symbols {sorted(cubin_known_symbols)}.")

    ordered_names: list[str] = []
    seen_names: set[str] = set()
    for src_names in (
        [e["kernel"] for e in ptxas_entries],
        list(ru_map.keys()),
        list(sass_map.keys()),
        list(ptx_map.keys()),
    ):
        for n in src_names:
            if n not in seen_names:
                seen_names.add(n)
                ordered_names.append(n)

    if not ordered_names:
        return _fail("No CUDA kernels found in input (empty or invalid cubin/ptx/cu artifact).")

    ptxas_by_name = {e["kernel"]: e for e in ptxas_entries}
    missing_tools_desc = ", ".join(missing_tools) if missing_tools else "ptxas/cuobjdump"

    kernels_out: list[dict[str, Any]] = []
    for kname in ordered_names:
        short = demangle_short_name(kname)
        if rx and not (rx.search(kname) or rx.search(short)):
            continue
        pe = ptxas_by_name.get(kname, {})
        re_ru = ru_map.get(kname, {})
        has_ptxas = bool(pe)
        has_ru = bool(re_ru)
        elf_regcount = (elf_info.get("regcount_by_fn") or {}).get(kname)

        k_arch_raw = pe.get("arch") or verified_elf_arch or ptx_arch or norm_arch
        k_arch = normalize_arch(k_arch_raw)
        arch_spec = get_arch_spec(k_arch)

        if has_ptxas:
            regs: int | None = int(pe["registers"])
        elif has_ru:
            regs = int(re_ru["registers"])
        elif elf_regcount is not None:
            regs = int(elf_regcount)
        else:
            regs = None

        cubin_shared = re_ru.get("cubin_shared_bytes")

        # Normalize SMEM: count the 1024 B runtime reservation EXACTLY ONCE!
        # On sm_120*/sm_121*, cuobjdump SHARED includes the 1024 B runtime reservation, whereas ptxas smem is user SMEM.
        if has_ptxas:
            smem_bytes: int | None = int(pe["smem_bytes"])
        elif cubin_shared is not None:
            includes_res = arch_spec.cubin_shared_includes_reserved or bool(elf_info.get("has_reserved_smem_alias"))
            if includes_res and int(cubin_shared) >= arch_spec.reserved_smem_per_block_bytes:
                smem_bytes = int(cubin_shared) - arch_spec.reserved_smem_per_block_bytes
            else:
                smem_bytes = int(cubin_shared)
        else:
            smem_bytes = None

        if has_ptxas or has_ru:
            stack_bytes: int | None = max(int(pe.get("stack_bytes", 0)), int(re_ru.get("stack_bytes", 0)))
            local_mem_bytes: int | None = max(int(pe.get("local_mem_bytes", 0)), int(re_ru.get("local_mem_bytes", 0)))
            cmem_bytes: int | None = max(int(pe.get("cmem_bytes", 0)), int(re_ru.get("cmem_bytes", 0)))
        else:
            stack_bytes = None
            local_mem_bytes = None
            cmem_bytes = None

        # Explicit unknown (None) when ptxas -v is absent!
        spill_stores: int | None = int(pe["spill_stores"]) if has_ptxas else None
        spill_loads: int | None = int(pe["spill_loads"]) if has_ptxas else None
        barriers_ptxas: int | None = int(pe["barriers_ptxas"]) if has_ptxas else None

        sass_inst = sass_map.get(kname)
        ptx_inst = ptx_map.get(kname)
        if sass_inst is not None:
            inst = dict(sass_inst)
            if ptx_inst is not None:
                inst["source"] = "sass+ptx"
                inst["tensor_ops"] = dict(sass_inst["tensor_ops"])
                inst["tensor_ops"]["mma_sync"] = max(inst["tensor_ops"]["mma_sync"], ptx_inst["tensor_ops"]["mma_sync"])
                inst["pdl_count"] = max(inst["pdl_count"], ptx_inst["pdl_count"])
                inst["fp8_ops"] = max(inst["fp8_ops"], ptx_inst["fp8_ops"])
                inst["nvfp4_ops"] = max(inst["nvfp4_ops"], ptx_inst["nvfp4_ops"])
                inst["tma_count"] = max(inst["tma_count"], ptx_inst["tma_count"])
                inst["tma_control_count"] = max(inst["tma_control_count"], ptx_inst["tma_control_count"])
                inst["distinct_barriers_used"] = max(inst["distinct_barriers_used"], ptx_inst["distinct_barriers_used"])
                inst["allocated_barriers_est"] = max(inst.get("allocated_barriers_est", 0), ptx_inst.get("allocated_barriers_est", 0))
                s_cph = dict(sass_inst.get("cache_policy_hints") or {})
                p_cph = ptx_inst.get("cache_policy_hints") or {}
                for hk, hv in p_cph.items():
                    s_cph[hk] = max(int(s_cph.get(hk, 0)), int(hv))
                inst["cache_policy_hints"] = s_cph
        elif ptx_inst is not None:
            inst = dict(ptx_inst)
        else:
            inst = _empty_inst_stats("none")

        has_insts = inst["source"] != "none"
        bar_sync_count: int | None = int(inst["bar_sync_count"]) if has_insts else None

        # Effective barriers for CC >= 9 occupancy model:
        # 1. Prefer ptxas -v barrier count;
        # 2. Else prefer cubin ELF EIATTR_NUM_BARRIERS (accurate even without nvdisasm and for sparse IDs like BAR.SYNC 0x3 -> 4!);
        # 3. Else fall back to max_barrier_id + 1 from SASS/PTX.
        barriers_elf: int | None = (elf_info.get("barriers_by_fn") or {}).get(kname)
        if barriers_ptxas is not None:
            eff_barriers: int | None = barriers_ptxas
        elif barriers_elf is not None:
            eff_barriers = int(barriers_elf)
        elif has_insts:
            eff_barriers = int(inst.get("allocated_barriers_est", inst["distinct_barriers_used"]))
        elif verified_elf_arch is not None:
            eff_barriers = 0
        else:
            eff_barriers = None

        unavailable_fields: list[str] = []
        unavailable_reasons: dict[str, str] = {}

        def _mark_unavail(field: str, reason: str) -> None:
            unavailable_fields.append(field)
            unavailable_reasons[field] = reason

        if regs is None:
            _mark_unavail("registers", f"unmeasured: missing {missing_tools_desc} (no ptxas -v or cuobjdump resource/ELF output)")
        if smem_bytes is None:
            _mark_unavail("smem_bytes", f"unmeasured: missing {missing_tools_desc} (no ptxas -v or cuobjdump resource-usage output)")
        if cmem_bytes is None:
            _mark_unavail("cmem_bytes", f"unmeasured: missing {missing_tools_desc} (no ptxas -v or cuobjdump resource-usage output)")
        if stack_bytes is None:
            _mark_unavail("stack_bytes", f"unmeasured: missing {missing_tools_desc} (no ptxas -v or cuobjdump resource-usage output)")
        if local_mem_bytes is None:
            _mark_unavail("local_mem_bytes", f"unmeasured: missing {missing_tools_desc} (no ptxas -v or cuobjdump resource-usage output)")
        if spill_stores is None:
            _mark_unavail("spill_stores", "unmeasured: ptxas -v output unavailable")
        if spill_loads is None:
            _mark_unavail("spill_loads", "unmeasured: ptxas -v output unavailable")
        if barriers_ptxas is None:
            _mark_unavail("barriers_ptxas", "unmeasured: ptxas -v output unavailable")
        if bar_sync_count is None:
            _mark_unavail("bar_sync_count", "unmeasured: SASS and PTX instruction streams unavailable (nvdisasm/cuobjdump missing)")

        if regs is not None and smem_bytes is not None:
            occ = compute_occupancy(
                k_arch,
                registers=regs,
                smem_bytes=smem_bytes,
                block_threads=block_threads,
                dynamic_smem_bytes=dynamic_smem_bytes,
                barriers=int(eff_barriers or 0),
            )
        else:
            occ_missing_inputs = [
                name for name, val in (("registers", regs), ("smem_bytes", smem_bytes)) if val is None
            ]
            occ_reason = (
                f"Theoretical occupancy unavailable because {', '.join(occ_missing_inputs)} could not be measured "
                f"(missing tools: {missing_tools_desc})."
            )
            occ = _unavailable_occupancy(
                k_arch,
                block_threads=block_threads,
                dynamic_smem_bytes=dynamic_smem_bytes,
                registers=regs,
                smem_bytes=smem_bytes,
                barriers=eff_barriers,
                reason=occ_reason,
            )
            _mark_unavail("theoretical_occupancy_pct", occ_reason)

        k_rec: dict[str, Any] = {
            "kernel": kname,
            "short_name": short,
            "arch": k_arch,
            "registers": regs,
            "smem_bytes": smem_bytes,
            "dynamic_smem_bytes": int(dynamic_smem_bytes),
            "cubin_shared_bytes": cubin_shared,
            "cmem_bytes": cmem_bytes,
            "barriers_ptxas": barriers_ptxas,
            "barriers_elf": barriers_elf,
            "bar_sync_count": bar_sync_count,
            "effective_barriers_for_occupancy": eff_barriers,
            "stack_bytes": stack_bytes,
            "spill_stores": spill_stores,
            "spill_loads": spill_loads,
            "local_mem_bytes": local_mem_bytes,
            "compile_time_ms": pe.get("compile_time_ms"),
            "unavailable_fields": unavailable_fields,
            "unavailable_reasons": unavailable_reasons,
            "occupancy": occ,
            "instructions": inst,
        }
        k_rec["heuristics"] = build_labeled_heuristics(k_rec, inst, k_arch, source_text=source_text, chip=chip)
        k_rec["fp8_nvfp4_isa_notes"] = build_fp8_nvfp4_isa_notes(k_arch, inst)

        sliced_k_ptx: str | None = None
        if parsed_ptx_mod is not None:
            sl_k = slice_ptx_entry_from_parsed(parsed_ptx_mod, entry=kname)
            if sl_k.get("ok"):
                sliced_k_ptx = sl_k.get("ptx")
        k_gate = assess_verify_sync_gate(
            sliced_k_ptx,
            kernel_name=kname,
            arch=k_arch,
            input_path=str(path),
            input_kind=ext.lstrip("."),
            ptx_file=str(ptx_file) if ptx_file is not None else None,
            source_text=source_text,
            sass_inst=sass_inst,
        )
        k_rec["verify_sync_applicable"] = bool(k_gate["applicable"])
        k_rec["verify_sync_gate"] = k_gate
        k_lp_hint = assess_lean_proof_analyze_hint(
            sliced_k_ptx,
            kernel_name=kname,
            arch=k_arch,
            input_path=str(path),
            input_kind=ext.lstrip("."),
            ptx_file=str(ptx_file) if ptx_file is not None else None,
            source_text=source_text,
            sass_inst=sass_inst,
        )
        k_rec["lean_proof_eligible"] = k_lp_hint
        kernels_out.append(k_rec)

    if kernel_filter and not kernels_out:
        return _fail(f"No kernels matched filter {kernel_filter!r}.")

    agg_applicable_kernels: list[str] = []
    agg_skipped_kernels: list[str] = []
    agg_primitives: list[str] = []
    agg_templates: list[str] = []
    agg_commands: list[str] = []
    for k_item in kernels_out:
        kg = k_item.get("verify_sync_gate") or {}
        if kg.get("applicable"):
            agg_applicable_kernels.append(k_item["kernel"])
            for p_name in kg.get("detected_primitives") or []:
                if p_name not in agg_primitives:
                    agg_primitives.append(p_name)
            for t_name in kg.get("recommended_templates") or []:
                if t_name not in agg_templates:
                    agg_templates.append(t_name)
            for cmd_s in kg.get("recommended_commands") or []:
                if cmd_s not in agg_commands:
                    agg_commands.append(cmd_s)
        else:
            agg_skipped_kernels.append(k_item["kernel"])

    any_sync_applicable = bool(agg_applicable_kernels)
    if any_sync_applicable:
        agg_reason = (
            f"{len(agg_applicable_kernels)} of {len(kernels_out)} kernel(s) use synchronization "
            f"primitives ({', '.join(agg_primitives[:6])}); run CPU-only verify-sync pre-gate."
        )
    elif len(kernels_out) == 1:
        agg_reason = str((kernels_out[0].get("verify_sync_gate") or {}).get("reason") or "")
    else:
        agg_reason = "pure ALU/register kernels with no CTA barriers, async copies, or cross-CTA fences"

    verify_sync_gate_summary: dict[str, Any] = {
        "applicable": any_sync_applicable,
        "reason": agg_reason,
        "applicable_kernels": agg_applicable_kernels,
        "skipped_kernels": agg_skipped_kernels,
        "detected_primitives": agg_primitives,
        "recommended_templates": agg_templates,
        "recommended_commands": agg_commands,
    }

    agg_lp_kernels: list[str] = []
    agg_lp_classes: list[str] = []
    agg_lp_cmds: list[str] = []
    for k_item in kernels_out:
        lph = k_item.get("lean_proof_eligible") or {}
        if lph.get("high_payoff_kernel"):
            agg_lp_kernels.append(k_item["kernel"])
            for cls_name in lph.get("matched_classes") or []:
                if cls_name not in agg_lp_classes:
                    agg_lp_classes.append(cls_name)
            gcmd = lph.get("gate_command")
            if gcmd and gcmd not in agg_lp_cmds:
                agg_lp_cmds.append(gcmd)
    any_lp_high_payoff = bool(agg_lp_kernels)
    lean_proof_hint_summary: dict[str, Any] = {
        "high_payoff_kernel": any_lp_high_payoff,
        "graduation_only": True,
        "primary_class": agg_lp_classes[0] if agg_lp_classes else None,
        "matched_classes": agg_lp_classes,
        "eligible_kernels": agg_lp_kernels,
        "gate_commands": agg_lp_cmds,
        "reason": (
            f"{len(agg_lp_kernels)} of {len(kernels_out)} kernel(s) match high-payoff Lean 4 graduation "
            f"class(es) ({', '.join(agg_lp_classes)}); run `cuda-xray lean-proof gate` only at graduation."
            if any_lp_high_payoff
            else "No high-payoff Lean 4 graduation kernel class detected; skip Lean 4 proofs."
        ),
    }

    return {
        "schema": SCHEMA,
        "ok": True,
        "input": str(path),
        "input_kind": ext.lstrip("."),
        "arch": norm_arch,
        "base_arch": base_arch(norm_arch),
        "chip": resolved_chip.chip_id if resolved_chip is not None else None,
        "elf_arch": verified_elf_arch,
        "artifact_provenance": artifact_provenance,
        "block_threads": int(block_threads),
        "dynamic_smem_bytes": int(dynamic_smem_bytes),
        "sass_available": sass_available,
        "ptx_available": ptx_available,
        "tools_used": {"nvcc": nvcc, "ptxas": ptxas, "cuobjdump": cuobjdump},
        "missing_tools": missing_tools,
        "commands": commands_run,
        "cache_hits": cache_hits,
        "limitations": limitations,
        "kernel_count": len(kernels_out),
        "verify_sync_applicable": any_sync_applicable,
        "verify_sync_gate": verify_sync_gate_summary,
        "lean_proof_eligible": lean_proof_hint_summary,
        "kernels": kernels_out,
    }
