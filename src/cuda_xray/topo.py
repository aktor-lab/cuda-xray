"""Intra-node multi-GPU topology, P2P/ACS/Resizable-BAR inspection, and unusual CUDA config diagnostics.

100% read-only and offline-testable via injectable command/file/directory/env readers
(`run_fn`, `read_file_fn`, `list_dir_fn`, `env`). Never executes GPU/CUDA kernels.
Degrades cleanly with explicit `unavailable_fields` in restricted environments
(containers, WSL2, vGPU, missing `lspci` or sysfs).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
from typing import Any, Callable, Mapping, Sequence

from .chip_profiles import CHIP_PROFILES, resolve_chip_profile
from .fabric import (
    classify_nccl_transport_subtype,
    normalize_host_isa,
    parse_nccl_debug_transport,
)

TOPO_SCHEMA = "cuda-xray-topo/1"

# Effective unidirectional PCIe per-lane bandwidth (GB/s, accounting for line encoding).
PCIE_PER_LANE_GBS: dict[int, float] = {
    1: 0.25,    # 2.5 GT/s, 8b/10b
    2: 0.50,    # 5.0 GT/s, 8b/10b
    3: 0.985,   # 8.0 GT/s, 128b/130b
    4: 1.969,   # 16.0 GT/s, 128b/130b
    5: 3.938,   # 32.0 GT/s, 128b/130b
    6: 7.563,   # 64.0 GT/s, PAM4 FLIT
}

# Link speed GT/s -> PCIe generation
_GTS_TO_GEN: dict[float, int] = {
    2.5: 1,
    5.0: 2,
    8.0: 3,
    16.0: 4,
    32.0: 5,
    64.0: 6,
}

# Link affinity ranking (higher = faster/closer for TP AllReduce peers).
_LINK_TIER_SCORE: dict[str, int] = {
    "X": 1000,
    "NVB": 95,
    "PIX": 80,
    "PXB": 70,
    "PHB": 60,
    "NODE": 40,
    "SYS": 20,
}

_P2P_CAPABLE_PREFIXES = ("NV", "PIX", "PXB", "PHB")
_ACS_BLOCKING_FLAGS = ("SrcValid", "ReqRedir", "CmpltRedir", "UpstreamFwd")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_NA_TOKENS = frozenset({"", "n/a", "[n/a]", "[not supported]", "not supported", "none", "null", "[unknown error]"})
_LOW_BW_THRESHOLD_GBS = 8.0
_NVIDIA_SMI_QUERY_FIELDS = (
    "index,uuid,name,pci.bus_id,memory.total,"
    "pcie.link.gen.current,pcie.link.gen.max,"
    "pcie.link.width.current,pcie.link.width.max,"
    "compute_cap,mig.mode.current,compute_mode"
)


# --------------------------------------------------------------------------- Default Injectable Readers

def _default_run_fn(cmd: Sequence[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)


def _default_read_file_fn(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _default_list_dir_fn(path: str) -> list[str] | None:
    try:
        return sorted(os.listdir(path))
    except OSError:
        return None


# --------------------------------------------------------------------------- Normalization Helpers

def _clean_na(val: str | None) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if s.lower() in _NA_TOKENS:
        return None
    return s


def _parse_int(val: Any) -> int | None:
    s = _clean_na(str(val)) if val is not None else None
    if s is None:
        return None
    m = re.match(r"^[+-]?\d+", s)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None


def _parse_float(val: Any) -> float | None:
    s = _clean_na(str(val)) if val is not None else None
    if s is None:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def normalize_pci_bdf(raw: str | None) -> str | None:
    """Normalize a PCI BDF (e.g. ``00000000:01:00.0`` or ``01:00.0``) to lowercase ``0000:01:00.0``."""
    s = _clean_na(raw)
    if not s:
        return None
    s = s.lower()
    m_full = re.fullmatch(r"([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", s)
    if m_full:
        dom = m_full.group(1)[-4:].zfill(4)
        return f"{dom}:{m_full.group(2)}:{m_full.group(3)}.{m_full.group(4)}"
    m_short = re.fullmatch(r"([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", s)
    if m_short:
        return f"0000:{m_short.group(1)}:{m_short.group(2)}.{m_short.group(3)}"
    return s


def _bdf_bus_num(bdf: str | None) -> int | None:
    nb = normalize_pci_bdf(bdf)
    if not nb:
        return None
    parts = nb.split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[1], 16)
    except ValueError:
        return None


def _parse_sysfs_link_speed_to_gen(raw: str | None) -> int | None:
    s = _clean_na(raw)
    if not s:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*GT/s", s, re.IGNORECASE)
    if not m:
        return None
    gts = float(m.group(1))
    best_gen = None
    best_diff = 1e9
    for ref_gts, gen in _GTS_TO_GEN.items():
        diff = abs(gts - ref_gts)
        if diff < best_diff and diff <= 0.6:
            best_diff = diff
            best_gen = gen
    return best_gen


def pcie_effective_bw_gbs(gen: int | None, width: int | None) -> float | None:
    """Compute unidirectional effective PCIe bandwidth in GB/s from generation and lane width."""
    if gen is None or width is None or gen <= 0 or width <= 0:
        return None
    per_lane = PCIE_PER_LANE_GBS.get(int(gen))
    if per_lane is None:
        return None
    return round(per_lane * int(width), 3)


def link_tier_score(code: str | None) -> int:
    """Return numeric affinity score for an ``nvidia-smi topo -m`` cell code."""
    if not code:
        return 10
    up = str(code).strip().upper()
    if up in _LINK_TIER_SCORE:
        return _LINK_TIER_SCORE[up]
    m_nv = re.fullmatch(r"NV(\d+)", up)
    if m_nv:
        return 100 + int(m_nv.group(1))
    if up.startswith("NV"):
        return 100
    return 10


def is_p2p_capable_link(code: str | None) -> bool:
    """Return True if an ``nvidia-smi topo -m`` link code indicates P2P-capable hardware interconnect."""
    if not code:
        return False
    up = str(code).strip().upper()
    if up == "X":
        return True
    return any(up.startswith(pref) for pref in _P2P_CAPABLE_PREFIXES)


def _detect_uma_gpu(name: str | None, compute_cap: str | None) -> bool:
    low = (name or "").lower()
    if any(tok in low for tok in ("gb10", "gb20b", "dgx spark", "grace blackwell gb10")):
        return True
    if compute_cap and compute_cap.strip() == "12.1":
        return True
    return False


def _detect_vgpu_name(name: str | None) -> bool:
    low = (name or "").lower()
    if "grid" in low or "vgpu" in low:
        return True
    if re.search(r"-\d+[qcbap]\b", low):
        return True
    return False


def _match_curated_chip_id(name: str | None, compute_cap: str | None) -> str | None:
    if not name:
        return None
    low = name.strip().lower()
    if _detect_uma_gpu(name, compute_cap):
        return "gb10"
    # Try direct live_match_names matching across CHIP_PROFILES
    for cid, prof in CHIP_PROFILES.items():
        for mname in prof.live_match_names:
            if mname.lower() == low:
                return cid
    # Fuzzy resolve fallback
    try:
        prof = resolve_chip_profile(name)
        return prof.chip_id
    except Exception:
        return None


def _parse_size_to_bytes(raw: str | None) -> int | None:
    s = _clean_na(raw)
    if not s:
        return None
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(B|KB|KiB|MB|MiB|GB|GiB|TB|TiB)?\s*$", s, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "B").lower()
    mult = {
        "b": 1,
        "kb": 1024,
        "kib": 1024,
        "mb": 1024 ** 2,
        "mib": 1024 ** 2,
        "gb": 1024 ** 3,
        "gib": 1024 ** 3,
        "tb": 1024 ** 4,
        "tib": 1024 ** 4,
    }.get(unit, 1)
    return int(round(val * mult))


# --------------------------------------------------------------------------- Pure Parsers

def parse_nvidia_smi_query(text: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` output cleanly."""
    gpus: list[dict[str, Any]] = []
    if not text or not text.strip():
        return gpus

    reader = csv.reader(io.StringIO(text.strip()))
    for row_idx, row in enumerate(reader):
        if not row or all(not c.strip() for c in row):
            continue
        # Skip accidental error lines
        joined = ",".join(row).strip()
        if joined.lower().startswith(("nvidia-smi has failed", "failed to initialize", "no devices were found")):
            continue
        cells = [c.strip() for c in row]
        while len(cells) < 12:
            cells.append("")

        idx = _parse_int(cells[0])
        if idx is None:
            idx = row_idx
        uuid = _clean_na(cells[1])
        name = _clean_na(cells[2]) or f"GPU{idx}"
        pci_bdf = normalize_pci_bdf(cells[3])
        mem_mib = _parse_float(cells[4])
        mem_gib = round(mem_mib / 1024.0, 3) if mem_mib is not None else None
        gen_cur = _parse_int(cells[5])
        gen_max = _parse_int(cells[6])
        wid_cur = _parse_int(cells[7])
        wid_max = _parse_int(cells[8])
        cc = _clean_na(cells[9])
        mig_raw = _clean_na(cells[10])
        compute_mode = _clean_na(cells[11])

        mig_enabled: bool | None = None
        if mig_raw is not None:
            mig_enabled = mig_raw.lower() in ("enabled", "1", "true", "yes")

        bw_cur = pcie_effective_bw_gbs(gen_cur, wid_cur)
        bw_max = pcie_effective_bw_gbs(gen_max, wid_max)
        is_uma = _detect_uma_gpu(name, cc)
        is_vgpu = _detect_vgpu_name(name)
        chip_id = _match_curated_chip_id(name, cc)

        gpus.append({
            "index": idx,
            "label": f"GPU{idx}",
            "uuid": uuid,
            "name": name,
            "chip": chip_id,
            "pci_bdf": pci_bdf,
            "memory_total_mib": mem_mib,
            "memory_total_gib": mem_gib,
            "pcie_gen_current": gen_cur,
            "pcie_gen_max": gen_max,
            "pcie_width_current": wid_cur,
            "pcie_width_max": wid_max,
            "pcie_bw_current_gbs": bw_cur,
            "pcie_bw_max_gbs": bw_max,
            "compute_cap": cc,
            "mig_mode": mig_raw,
            "mig_enabled": mig_enabled,
            "compute_mode": compute_mode,
            "is_uma": is_uma,
            "is_vgpu": is_vgpu,
            "numa_node": None,
            "cpu_affinity": None,
            "iommu_group": None,
            "nvlink": None,
            "resizable_bar": None,
        })
    return gpus


def parse_nvidia_smi_topo(text: str) -> dict[str, Any]:
    """Parse ``nvidia-smi topo -m`` output into GPU-to-GPU matrix, NIC affinity, CPU/NUMA affinity, and NIC legend."""
    empty: dict[str, Any] = {
        "available": False,
        "gpu_labels": [],
        "nic_labels": [],
        "nic_legend": {},
        "gpu_matrix": {},
        "gpu_nic_affinity": {},
        "gpu_cpu_affinity": {},
        "gpu_numa_affinity": {},
    }
    if not text or not text.strip():
        return empty

    cleaned = _ANSI_RE.sub("", text)
    lines = [ln.rstrip() for ln in cleaned.splitlines()]

    # Parse optional NIC Legend section
    nic_legend: dict[str, str] = {}
    in_nic_legend = False
    for ln in lines:
        stripped = ln.strip()
        if re.match(r"^NIC\s+Legend\s*:", stripped, re.IGNORECASE):
            in_nic_legend = True
            continue
        if in_nic_legend:
            if not stripped or re.match(r"^Legend\s*:", stripped, re.IGNORECASE):
                in_nic_legend = False
                continue
            m_leg = re.match(r"^(NIC\d+)\s*:\s*(\S+)", stripped)
            if m_leg:
                nic_legend[m_leg.group(1)] = m_leg.group(2)

    header_idx = next((i for i, line in enumerate(lines) if re.match(r"^\s*GPU\d+\b", line)), None)
    if header_idx is None:
        return empty

    header = lines[header_idx]
    for label in ("CPU Affinity", "NUMA Affinity", "GPU NUMA ID"):
        header = re.sub(r"\b" + r"\s+".join(label.split()) + r"\b",
                        label.upper().replace(" ", "_"), header, flags=re.IGNORECASE)
    norm_cols = header.split()
    gpu_cols = [c for c in norm_cols if re.fullmatch(r"GPU\d+", c)]
    nic_cols = [c for c in norm_cols if re.fullmatch(r"(?:NIC\d+|mlx\d+_\d+|ib\d+|roce\w*|en\w+)", c, re.IGNORECASE)]
    matrix_cols = [c for c in norm_cols if c not in ("CPU_AFFINITY", "NUMA_AFFINITY", "GPU_NUMA_ID")]

    gpu_matrix: dict[str, dict[str, str]] = {}
    gpu_nic_affinity: dict[str, dict[str, str]] = {}
    gpu_cpu_affinity: dict[str, str] = {}
    gpu_numa_affinity: dict[str, int | None] = {}
    row_gpu_labels: list[str] = []
    row_nic_labels: list[str] = []

    for ln in lines[header_idx + 1:]:
        stripped = ln.strip()
        if not stripped:
            break
        if re.match(r"^(?:Legend|NIC\s+Legend)\s*:", stripped, re.IGNORECASE):
            break
        parts = stripped.split()
        if len(parts) < 2:
            continue
        row_label = parts[0]
        vals = parts[1:]
        if not (re.fullmatch(r"GPU\d+", row_label) or row_label in nic_cols or re.fullmatch(r"NIC\d+", row_label)):
            continue

        is_gpu_row = bool(re.fullmatch(r"GPU\d+", row_label))
        if is_gpu_row:
            row_gpu_labels.append(row_label)
            gpu_matrix.setdefault(row_label, {})
        else:
            row_nic_labels.append(row_label)

        for col_idx, col_name in enumerate(norm_cols):
            if col_idx >= len(vals):
                break
            val = vals[col_idx]
            if is_gpu_row:
                if col_name in gpu_cols:
                    gpu_matrix[row_label][col_name] = val.upper()
                elif col_name in nic_cols:
                    nic_key = nic_legend.get(col_name, col_name)
                    gpu_nic_affinity.setdefault(row_label, {})[nic_key] = val.upper()
                elif col_name == "CPU_AFFINITY":
                    c_clean = _clean_na(val)
                    if c_clean is not None:
                        gpu_cpu_affinity[row_label] = c_clean
                elif col_name in ("NUMA_AFFINITY", "GPU_NUMA_ID"):
                    n_val = _parse_int(val)
                    if n_val is not None and row_label not in gpu_numa_affinity:
                        gpu_numa_affinity[row_label] = n_val
            else:
                # NIC row referencing GPU columns
                if col_name in gpu_cols:
                    nic_key = nic_legend.get(row_label, row_label)
                    gpu_nic_affinity.setdefault(col_name, {})[nic_key] = val.upper()

    gpu_labels = row_gpu_labels or gpu_cols
    nic_labels = [nic_legend.get(n, n) for n in (row_nic_labels or nic_cols)]
    # Preserve order while deduplicating
    nic_labels = list(dict.fromkeys(nic_labels))

    return {
        "available": bool(gpu_labels),
        "gpu_labels": gpu_labels,
        "nic_labels": nic_labels,
        "nic_legend": nic_legend,
        "gpu_matrix": gpu_matrix,
        "gpu_nic_affinity": gpu_nic_affinity,
        "gpu_cpu_affinity": gpu_cpu_affinity,
        "gpu_numa_affinity": gpu_numa_affinity,
        "matrix_columns": matrix_cols,
    }


def parse_nvidia_smi_nvlink(text: str) -> dict[int, dict[str, Any]]:
    """Parse ``nvidia-smi nvlink -s`` output per GPU index."""
    result: dict[int, dict[str, Any]] = {}
    if not text or not text.strip():
        return result

    cur_gpu: int | None = None
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m_gpu = re.match(r"^GPU\s+(\d+)\s*:", ln, re.IGNORECASE)
        if m_gpu:
            cur_gpu = int(m_gpu.group(1))
            result.setdefault(cur_gpu, {
                "supported": True,
                "active_links": 0,
                "inactive_links": 0,
                "total_links": 0,
                "link_speeds_gbs": [],
                "total_bw_gbs": 0.0,
            })
            continue
        if cur_gpu is None:
            continue
        if re.search(r"not\s+supported", ln, re.IGNORECASE):
            result[cur_gpu]["supported"] = False
            continue
        m_link = re.match(r"^Link\s+(\d+)\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m_link:
            rhs = m_link.group(2).strip()
            rec = result[cur_gpu]
            rec["total_links"] += 1
            if "inactive" in rhs.lower() or "disabled" in rhs.lower():
                rec["inactive_links"] += 1
            else:
                m_bw = re.search(r"(\d+(?:\.\d+)?)\s*GB/s", rhs, re.IGNORECASE)
                rec["active_links"] += 1
                if m_bw:
                    spd = float(m_bw.group(1))
                    rec["link_speeds_gbs"].append(spd)
                    rec["total_bw_gbs"] = round(rec["total_bw_gbs"] + spd, 3)

    for rec in result.values():
        spds = rec["link_speeds_gbs"]
        rec["per_link_gbs"] = round(sum(spds) / len(spds), 3) if spds else None
    return result


def parse_lspci_vvv(text: str) -> dict[str, Any]:
    """Parse ``lspci -vvv`` output for PCIe bridge ACS status, Resizable BAR, and link cap/status."""
    devices: dict[str, dict[str, Any]] = {}
    bridges_with_acs: list[dict[str, Any]] = []
    if not text or not text.strip():
        return {"available": False, "devices": devices, "bridges_with_acs": bridges_with_acs}

    # Split into per-device stanzas starting at column 0 with a BDF
    blocks: list[tuple[str, str, list[str]]] = []
    cur_bdf: str | None = None
    cur_hdr = ""
    cur_lines: list[str] = []

    bdf_start_re = re.compile(r"^((?:[0-9a-fA-F]{4,8}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])\s+(.*)$")
    for ln in text.splitlines():
        m = bdf_start_re.match(ln)
        if m:
            if cur_bdf is not None:
                blocks.append((cur_bdf, cur_hdr, cur_lines))
            cur_bdf = normalize_pci_bdf(m.group(1))
            cur_hdr = m.group(2).strip()
            cur_lines = []
        elif cur_bdf is not None:
            cur_lines.append(ln)
    if cur_bdf is not None:
        blocks.append((cur_bdf, cur_hdr, cur_lines))

    for bdf, hdr, blines in blocks:
        body = "\n".join(blines)
        is_bridge = bool(re.search(r"PCI\s+bridge|Root\s+Port|Upstream\s+Port|Downstream\s+Port", hdr + "\n" + body, re.IGNORECASE))
        sec_bus: int | None = None
        sub_bus: int | None = None
        m_bus = re.search(r"Bus:\s+primary=[0-9a-fA-F]+,\s*secondary=([0-9a-fA-F]+),\s*subordinate=([0-9a-fA-F]+)", body)
        if m_bus:
            sec_bus = int(m_bus.group(1), 16)
            sub_bus = int(m_bus.group(2), 16)
            is_bridge = True

        # Parse ACSCap / ACSCtl
        acs_capable = bool(re.search(r"\bACSCap\s*:", body))
        acs_flags: dict[str, bool] = {}
        acs_blocking: list[str] = []
        m_acs = re.search(r"ACSCtl\s*:\s*([^\n]+)", body)
        if m_acs:
            acs_capable = True
            for fname, sign in re.findall(r"([A-Za-z]+)([+-])", m_acs.group(1)):
                enabled = sign == "+"
                acs_flags[fname] = enabled
                if enabled and fname in _ACS_BLOCKING_FLAGS:
                    acs_blocking.append(fname)
        acs_enabled = bool(acs_blocking)

        # Parse Resizable BAR
        rebar_supported = bool(re.search(r"(?:Physical\s+)?Resizable\s+BAR", body, re.IGNORECASE))
        rebar_size_str: str | None = None
        rebar_size_bytes: int | None = None
        rebar_enabled: bool | None = None
        if rebar_supported:
            # Prefer BAR 1 (GPU framebuffer BAR) if multiple BARs listed, else largest current size
            bar_matches = re.findall(r"BAR\s+(\d+)\s*:\s*current\s+size\s*:\s*(\d+\s*[A-Za-z]+)", body, re.IGNORECASE)
            best_b: tuple[int, str, int] | None = None
            for bnum_s, sz_s in bar_matches:
                sz_b = _parse_size_to_bytes(sz_s)
                if sz_b is None:
                    continue
                if best_b is None or int(bnum_s) == 1 or (best_b[0] != 1 and sz_b > best_b[2]):
                    best_b = (int(bnum_s), sz_s.strip(), sz_b)
            if best_b is not None:
                rebar_size_str = best_b[1]
                rebar_size_bytes = best_b[2]
                # Resizable BAR is effectively active on GPUs when BAR1 > 256 MiB
                rebar_enabled = rebar_size_bytes > 256 * 1024 * 1024

        # Parse LnkCap / LnkSta
        lnk_cap_gen = None
        lnk_cap_width = None
        lnk_sta_gen = None
        lnk_sta_width = None
        m_cap = re.search(r"LnkCap\s*:[^\n]*Speed\s+(\d+(?:\.\d+)?)GT/s[^\n]*Width\s+x(\d+)", body)
        if m_cap:
            lnk_cap_gen = _parse_sysfs_link_speed_to_gen(f"{m_cap.group(1)} GT/s")
            lnk_cap_width = int(m_cap.group(2))
        m_sta = re.search(r"LnkSta\s*:[^\n]*Speed\s+(\d+(?:\.\d+)?)GT/s[^\n]*Width\s+x(\d+)", body)
        if m_sta:
            lnk_sta_gen = _parse_sysfs_link_speed_to_gen(f"{m_sta.group(1)} GT/s")
            lnk_sta_width = int(m_sta.group(2))

        rec = {
            "bdf": bdf,
            "header": hdr,
            "is_bridge": is_bridge,
            "secondary_bus": sec_bus,
            "subordinate_bus": sub_bus,
            "acs_capable": acs_capable,
            "acs_enabled": acs_enabled,
            "acs_flags": acs_flags,
            "acs_blocking_flags": acs_blocking,
            "resizable_bar_supported": rebar_supported,
            "resizable_bar_enabled": rebar_enabled,
            "resizable_bar_size": rebar_size_str,
            "resizable_bar_size_bytes": rebar_size_bytes,
            "lnk_cap_gen": lnk_cap_gen,
            "lnk_cap_width": lnk_cap_width,
            "lnk_sta_gen": lnk_sta_gen,
            "lnk_sta_width": lnk_sta_width,
        }
        devices[bdf] = rec
        if is_bridge and acs_enabled:
            bridges_with_acs.append({
                "bdf": bdf,
                "header": hdr,
                "secondary_bus": sec_bus,
                "subordinate_bus": sub_bus,
                "acs_blocking_flags": acs_blocking,
            })

    return {
        "available": bool(devices),
        "devices": devices,
        "bridges_with_acs": bridges_with_acs,
    }


def parse_p2p_matrix(raw: Any) -> dict[str, Any]:
    """Parse peer-access (``cudaDeviceCanAccessPeer``) matrix from dict, 2D list, JSON string, or CSV text."""
    empty: dict[str, Any] = {
        "available": False,
        "matrix": {},
        "enabled_pairs": [],
        "blocked_pairs": [],
    }
    if raw is None:
        return empty

    obj = raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return empty
        if s.startswith(("{", "[")):
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                obj = s
        else:
            # Parse CSV / whitespace numeric table
            rows: list[list[bool]] = []
            for ln in s.splitlines():
                ln_s = ln.strip()
                if not ln_s or ln_s.startswith("#"):
                    continue
                toks = [t.strip() for t in re.split(r"[,\s]+", ln_s) if t.strip()]
                # Skip optional header row (e.g. GPU0 GPU1)
                if toks and all(re.fullmatch(r"GPU\d+", t, re.IGNORECASE) for t in toks):
                    continue
                if toks and re.fullmatch(r"GPU\d+", toks[0], re.IGNORECASE):
                    toks = toks[1:]
                row_bools: list[bool] = []
                for t in toks:
                    tl = t.lower()
                    if tl in ("1", "true", "yes", "y", "x", "ok"):
                        row_bools.append(True)
                    elif tl in ("0", "false", "no", "n", "-"):
                        row_bools.append(False)
                if row_bools:
                    rows.append(row_bools)
            obj = rows

    matrix: dict[str, dict[str, bool]] = {}

    def _norm_gpu_key(k: Any) -> str:
        ks = str(k).strip()
        if ks.isdigit():
            return f"GPU{ks}"
        if re.fullmatch(r"gpu\d+", ks, re.IGNORECASE):
            return ks.upper()
        return ks

    if isinstance(obj, Mapping):
        inner = obj.get("matrix") if isinstance(obj.get("matrix"), (Mapping, list)) else obj.get("p2p", obj)
        if isinstance(inner, list):
            obj = inner
        elif isinstance(inner, Mapping):
            for rk, rv in inner.items():
                if not isinstance(rv, Mapping):
                    continue
                rlabel = _norm_gpu_key(rk)
                matrix[rlabel] = {}
                for ck, cv in rv.items():
                    clabel = _norm_gpu_key(ck)
                    matrix[rlabel][clabel] = bool(cv) if isinstance(cv, bool) else str(cv).strip().lower() in ("1", "true", "yes", "ok")

    if isinstance(obj, list) and obj and all(isinstance(r, (list, tuple)) for r in obj):
        for i, row in enumerate(obj):
            rl = f"GPU{i}"
            matrix[rl] = {}
            for j, val in enumerate(row):
                cl = f"GPU{j}"
                matrix[rl][cl] = bool(val) if isinstance(val, bool) else str(val).strip().lower() in ("1", "true", "yes", "ok")

    if not matrix:
        return empty

    enabled_pairs: list[list[str]] = []
    blocked_pairs: list[list[str]] = []
    labels = sorted(matrix.keys(), key=lambda x: (_parse_int(re.sub(r"^GPU", "", x)) or 0, x))
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            ab = matrix.get(a, {}).get(b)
            ba = matrix.get(b, {}).get(a)
            if ab is None and ba is None:
                continue
            can_p2p = bool(ab) and (True if ba is None else bool(ba))
            if can_p2p:
                enabled_pairs.append([a, b])
            else:
                blocked_pairs.append([a, b])

    return {
        "available": True,
        "matrix": matrix,
        "enabled_pairs": enabled_pairs,
        "blocked_pairs": blocked_pairs,
    }


def parse_nccl_intra_node_transports(log_text: str) -> dict[str, Any]:
    """Parse NCCL_DEBUG=INFO log for intra-node P2P/SHM/NVLS and inter-node NET/IB/Socket transports."""
    parsed = parse_nccl_debug_transport(log_text)
    breakdown = dict(parsed.get("local_transport_breakdown") or {})
    edges = list(parsed.get("edges") or [])

    shm_pairs: list[dict[str, Any]] = []
    p2p_pairs: list[dict[str, Any]] = []
    nvls_pairs: list[dict[str, Any]] = []
    net_ib_pairs: list[dict[str, Any]] = []
    net_socket_pairs: list[dict[str, Any]] = []

    for e in edges:
        st = str(e.get("subtype") or classify_nccl_transport_subtype(str(e.get("via") or "")))
        item = {
            "src": e.get("src"),
            "dst": e.get("dst"),
            "channel": e.get("channel"),
            "via": e.get("via"),
            "subtype": st,
        }
        if st == "shm":
            shm_pairs.append(item)
        elif st == "nvls":
            nvls_pairs.append(item)
        elif st.startswith("p2p"):
            p2p_pairs.append(item)
        elif st == "net_ib":
            net_ib_pairs.append(item)
        elif st == "net_socket":
            net_socket_pairs.append(item)

    return {
        "available": bool(edges or parsed.get("nvls_detected") or parsed.get("transport_status") != "unknown"),
        "transport_status": parsed.get("transport_status"),
        "tcp_fallback_detected": bool(parsed.get("tcp_fallback_detected")),
        "shm_fallback_detected": bool(parsed.get("shm_fallback_detected") or shm_pairs),
        "nvls_detected": bool(parsed.get("nvls_detected")),
        "breakdown": breakdown,
        "shm_pairs": shm_pairs,
        "p2p_pairs": p2p_pairs,
        "nvls_pairs": nvls_pairs,
        "net_ib_pairs": net_ib_pairs,
        "net_socket_pairs": net_socket_pairs,
        "edge_count": len(edges),
    }


# --------------------------------------------------------------------------- Ordering Helper

def visible_gpus(gpus, mask):
    """Match physical indices or unambiguous GPU UUID prefixes in a captured mask."""
    if mask is None:
        return list(gpus)
    selected = []
    for token in str(mask).split(","):
        token = token.strip()
        matches = [g for g in gpus if str(g["index"]) == token or
                   (token.startswith("GPU-") and str(g.get("uuid") or "").startswith(token))]
        if len(matches) != 1 or matches[0] in selected:
            break
        selected.append(matches[0])
    return selected


def compute_optimal_gpu_ordering(
    gpus: Sequence[Mapping[str, Any]],
    gpu_matrix: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute an optimal ``CUDA_VISIBLE_DEVICES`` ordering that keeps fastest-linked GPUs adjacent.

    Also identifies low-bandwidth GPUs (`<= 4` lanes or `< 8 GB/s`) that should be excluded from TP groups.
    """
    if not gpus:
        return {
            "ordered_indices": [],
            "cuda_visible_devices": "",
            "tp_eligible_indices": [],
            "tp_excluded_low_bw_indices": [],
        }

    idx_list = [int(g["index"]) for g in gpus]
    by_idx = {int(g["index"]): g for g in gpus}
    mat = gpu_matrix or {}

    def _pair_score(i: int, j: int) -> int:
        if i == j:
            return 1000
        li, lj = f"GPU{i}", f"GPU{j}"
        code = mat.get(li, {}).get(lj) or mat.get(lj, {}).get(li)
        sc = link_tier_score(code)
        # Tie-break with same NUMA node
        ni = by_idx[i].get("numa_node")
        nj = by_idx[j].get("numa_node")
        if ni is not None and nj is not None and ni >= 0 and ni == nj:
            sc += 5
        return sc

    def _gpu_strength(i: int) -> tuple[float, float, int]:
        g = by_idx[i]
        bw = float(g.get("pcie_bw_current_gbs") or 0.0)
        nv = g.get("nvlink")
        if isinstance(nv, Mapping) and float(nv.get("total_bw_gbs") or 0.0) > 0:
            bw += float(nv["total_bw_gbs"])
        mem = float(g.get("memory_total_gib") or 0.0)
        peer_sum = sum(_pair_score(i, j) for j in idx_list if j != i)
        return (peer_sum, bw, int(round(mem)))

    # Greedy nearest-neighbor ordering starting from highest-connected/strongest GPU
    remaining = sorted(idx_list, key=lambda i: (_gpu_strength(i), -i), reverse=True)
    ordered = [remaining.pop(0)]
    while remaining:
        cur = ordered[-1]
        best_next = max(remaining, key=lambda cand: (_pair_score(cur, cand), _gpu_strength(cand), -cand))
        ordered.append(best_next)
        remaining.remove(best_next)

    tp_excluded: list[int] = []
    tp_eligible: list[int] = []
    for i in ordered:
        g = by_idx[i]
        w = g.get("pcie_width_current")
        bw = g.get("pcie_bw_current_gbs")
        nv = g.get("nvlink")
        has_nvlink = isinstance(nv, Mapping) and int(nv.get("active_links") or 0) > 0
        is_low_bw = (
            not has_nvlink
            and (
                (w is not None and int(w) <= 4)
                or (bw is not None and float(bw) < _LOW_BW_THRESHOLD_GBS)
            )
        )
        if is_low_bw:
            tp_excluded.append(i)
        else:
            tp_eligible.append(i)

    return {
        "ordered_indices": ordered,
        "cuda_visible_devices": ",".join(str(i) for i in ordered),
        "tp_eligible_indices": tp_eligible,
        "tp_excluded_low_bw_indices": tp_excluded,
    }


# --------------------------------------------------------------------------- Main Probe Entrypoint

def _read_proc_memtotal_gib(read_file_fn: Callable[[str], str | None]) -> float | None:
    txt = read_file_fn("/proc/meminfo")
    if not txt:
        return None
    m = re.search(r"^MemTotal\s*:\s*(\d+)\s*kB", txt, re.MULTILINE)
    if not m:
        return None
    return round(int(m.group(1)) / (1024.0 * 1024.0), 3)


def probe_topology(
    *,
    device_uuid: str | None = None,
    run_fn: Callable[[Sequence[str]], tuple[int, str, str]] | None = None,
    read_file_fn: Callable[[str], str | None] | None = None,
    list_dir_fn: Callable[[str], list[str] | None] | None = None,
    env: Mapping[str, str] | None = None,
    nccl_log_text: str | None = None,
    p2p_matrix: Any = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Probe intra-node multi-GPU topology, PCIe/NVLink/ACS/ReBAR/NUMA, and diagnose unusual CUDA configs.

    All host queries are injectable for deterministic offline testing.
    """
    r_fn = run_fn or _default_run_fn
    rf_fn = read_file_fn or _default_read_file_fn
    ld_fn = list_dir_fn or _default_list_dir_fn
    env_map: Mapping[str, str] = os.environ if env is None else env

    unavailable_fields: list[str] = []
    errors: list[str] = []
    diagnostics: list[dict[str, Any]] = []

    def _add_unavail(field_name: str) -> None:
        if field_name not in unavailable_fields:
            unavailable_fields.append(field_name)

    def _add_diag(
        code: str,
        severity: str,
        category: str,
        message: str,
        *,
        evidence: dict[str, Any] | None = None,
        recommendation: str | None = None,
    ) -> None:
        rec: dict[str, Any] = {
            "code": code,
            "severity": severity,
            "category": category,
            "message": message,
            "evidence": evidence or {},
        }
        if recommendation:
            rec["recommendation"] = recommendation
        diagnostics.append(rec)

    # 1. Detect host environment (WSL2, container, MPS, CUDA_VISIBLE_DEVICES)
    proc_ver = rf_fn("/proc/version") or ""
    is_wsl2 = bool(
        env_map.get("WSL_DISTRO_NAME")
        or env_map.get("WSL_INTEROP")
        or re.search(r"microsoft|wsl", proc_ver, re.IGNORECASE)
    )
    proc_cgroup = rf_fn("/proc/1/cgroup") or ""
    is_container = bool(
        env_map.get("container")
        or rf_fn("/.dockerenv") is not None
        or rf_fn("/run/.containerenv") is not None
        or re.search(r"docker|kubepods|containerd|podman|lxc", proc_cgroup, re.IGNORECASE)
    )
    mps_pipe_dir = env_map.get("CUDA_MPS_PIPE_DIRECTORY")
    mps_dir_entries = ld_fn("/tmp/nvidia-mps")
    mps_active = bool(
        mps_pipe_dir
        or env_map.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
        or (mps_dir_entries is not None and any("control" in e for e in mps_dir_entries))
    )
    cvd_raw = env_map.get("CUDA_VISIBLE_DEVICES")
    cvd_tokens: list[str] | None = None
    if cvd_raw is not None:
        cvd_s = cvd_raw.strip()
        if cvd_s == "":
            cvd_tokens = []
        else:
            cvd_tokens = [t.strip() for t in cvd_s.split(",") if t.strip()]

    # 2. Query nvidia-smi GPU inventory
    if device_uuid is not None and not re.fullmatch(r"GPU-[A-Za-z0-9-]+", device_uuid):
        raise ValueError("invalid device UUID")
    rc_q, out_q, err_q = r_fn([
        "nvidia-smi",
        *(["-i", device_uuid] if device_uuid else []),
        f"--query-gpu={_NVIDIA_SMI_QUERY_FIELDS}" + (",power.default_limit,power.max_limit" if device_uuid else ""),
        "--format=csv,noheader,nounits",
    ])
    gpus: list[dict[str, Any]] = []
    if rc_q == 0 and out_q.strip():
        gpus = parse_nvidia_smi_query(out_q)
        if device_uuid and (len(gpus) != 1 or gpus[0]["uuid"] != device_uuid):
            errors.append("selected GPU identity mismatch")
            gpus = []
        elif device_uuid:
            row = next(csv.reader(io.StringIO(out_q.strip())))
            if len(row) == 14:
                gpus[0]["power_default_w"] = _parse_float(row[12])
                gpus[0]["power_max_w"] = _parse_float(row[13])
    else:
        _add_unavail("nvidia_smi_query_gpu")
        if err_q.strip():
            errors.append(f"nvidia-smi query-gpu failed (rc={rc_q}): {err_q.strip()[:240]}")

    # 3. Query nvidia-smi topo -m
    # A scoped inventory must not probe peers or infer links from the full host.
    rc_t, out_t, _err_t = (1, "", "") if device_uuid else r_fn(["nvidia-smi", "topo", "-m"])
    topo_parsed = parse_nvidia_smi_topo(out_t) if rc_t == 0 and out_t.strip() else parse_nvidia_smi_topo("")
    if not topo_parsed["available"]:
        _add_unavail("nvidia_smi_topo_matrix")

    # 4. Query nvidia-smi nvlink -s
    rc_nv, out_nv, _err_nv = (1, "", "") if device_uuid else r_fn(["nvidia-smi", "nvlink", "-s"])
    nvlink_by_gpu = parse_nvidia_smi_nvlink(out_nv) if rc_nv == 0 and out_nv.strip() else {}
    if not nvlink_by_gpu:
        _add_unavail("nvidia_smi_nvlink")

    # 5. Query lspci -vvv (ACS & Resizable BAR)
    rc_lspci, out_lspci, _err_lspci = (1, "", "") if device_uuid else r_fn(["lspci", "-vvv"])
    lspci_parsed = parse_lspci_vvv(out_lspci) if rc_lspci == 0 and out_lspci.strip() else parse_lspci_vvv("")
    if not lspci_parsed["available"]:
        _add_unavail("lspci_vvv")

    # 6. Inspect sysfs PCIe / IOMMU / InfiniBand HCA NUMA
    iommu_groups = ld_fn("/sys/kernel/iommu_groups")
    iommu_active: bool | None = None
    if iommu_groups is None:
        _add_unavail("sysfs_iommu_groups")
    else:
        iommu_active = len(iommu_groups) > 0

    hca_numa_map: dict[str, int] = {}
    ib_hcas = ld_fn("/sys/class/infiniband")
    if ib_hcas:
        for hca in ib_hcas:
            n_txt = rf_fn(f"/sys/class/infiniband/{hca}/device/numa_node")
            n_int = _parse_int(n_txt)
            if n_int is not None and n_int >= 0:
                hca_numa_map[hca] = n_int

    sysfs_pcie_seen = False
    memtotal_gib = _read_proc_memtotal_gib(rf_fn)

    for g in gpus:
        idx = int(g["index"])
        label = g["label"]

        # Correlate NVLink
        if idx in nvlink_by_gpu:
            g["nvlink"] = nvlink_by_gpu[idx]

        # Correlate nvidia-smi topo CPU/NUMA affinity
        if label in topo_parsed["gpu_cpu_affinity"]:
            g["cpu_affinity"] = topo_parsed["gpu_cpu_affinity"][label]
        if label in topo_parsed["gpu_numa_affinity"] and topo_parsed["gpu_numa_affinity"][label] is not None:
            g["numa_node"] = topo_parsed["gpu_numa_affinity"][label]

        # Correlate sysfs PCIe files
        bdf = g.get("pci_bdf")
        if bdf:
            base = f"/sys/bus/pci/devices/{bdf}"
            sys_numa = _parse_int(rf_fn(f"{base}/numa_node"))
            sys_cur_spd = _parse_sysfs_link_speed_to_gen(rf_fn(f"{base}/current_link_speed"))
            sys_max_spd = _parse_sysfs_link_speed_to_gen(rf_fn(f"{base}/max_link_speed"))
            sys_cur_wid = _parse_int(rf_fn(f"{base}/current_link_width"))
            sys_max_wid = _parse_int(rf_fn(f"{base}/max_link_width"))

            if any(v is not None for v in (sys_numa, sys_cur_spd, sys_max_spd, sys_cur_wid, sys_max_wid)):
                sysfs_pcie_seen = True
            if sys_numa is not None and sys_numa >= 0:
                g["numa_node"] = sys_numa
            elif g["numa_node"] is None and sys_numa == -1:
                g["numa_node"] = -1

            if g["pcie_gen_current"] is None and sys_cur_spd is not None:
                g["pcie_gen_current"] = sys_cur_spd
            if g["pcie_gen_max"] is None and sys_max_spd is not None:
                g["pcie_gen_max"] = sys_max_spd
            if g["pcie_width_current"] is None and sys_cur_wid is not None:
                g["pcie_width_current"] = sys_cur_wid
            if g["pcie_width_max"] is None and sys_max_wid is not None:
                g["pcie_width_max"] = sys_max_wid

            # Correlate lspci for GPU device itself (Resizable BAR & LnkCap/LnkSta fallback)
            lspci_dev = lspci_parsed["devices"].get(bdf)
            if lspci_dev:
                if g["pcie_gen_current"] is None and lspci_dev.get("lnk_sta_gen") is not None:
                    g["pcie_gen_current"] = lspci_dev["lnk_sta_gen"]
                if g["pcie_width_current"] is None and lspci_dev.get("lnk_sta_width") is not None:
                    g["pcie_width_current"] = lspci_dev["lnk_sta_width"]
                if g["pcie_gen_max"] is None and lspci_dev.get("lnk_cap_gen") is not None:
                    g["pcie_gen_max"] = lspci_dev["lnk_cap_gen"]
                if g["pcie_width_max"] is None and lspci_dev.get("lnk_cap_width") is not None:
                    g["pcie_width_max"] = lspci_dev["lnk_cap_width"]
                g["resizable_bar"] = {
                    "supported": bool(lspci_dev["resizable_bar_supported"]),
                    "enabled": lspci_dev["resizable_bar_enabled"],
                    "size": lspci_dev["resizable_bar_size"],
                    "size_bytes": lspci_dev["resizable_bar_size_bytes"],
                }

        # Recompute effective PCIe BW after sysfs/lspci fill
        g["pcie_bw_current_gbs"] = pcie_effective_bw_gbs(g["pcie_gen_current"], g["pcie_width_current"])
        g["pcie_bw_max_gbs"] = pcie_effective_bw_gbs(g["pcie_gen_max"], g["pcie_width_max"])

        # UMA memory fallback from /proc/meminfo when nvidia-smi reports [N/A]
        if g["is_uma"] and g["memory_total_gib"] is None and memtotal_gib is not None:
            g["memory_total_gib"] = memtotal_gib
            g["memory_total_mib"] = round(memtotal_gib * 1024.0, 1)
            g["memory_source"] = "proc_meminfo_uma"
        elif g["memory_total_gib"] is not None:
            g["memory_source"] = "nvidia_smi"
        else:
            g["memory_source"] = None

    if gpus and not sysfs_pcie_seen:
        _add_unavail("sysfs_pci_devices")

    # 7. Parse optional NCCL log & P2P matrix
    nccl_parsed = parse_nccl_intra_node_transports(nccl_log_text or "") if nccl_log_text else None
    p2p_parsed = parse_p2p_matrix(p2p_matrix) if p2p_matrix is not None else None

    # 8. Correlate ACS bridges covering GPU buses
    acs_bridges_affecting_gpus: list[dict[str, Any]] = []
    for br in lspci_parsed["bridges_with_acs"]:
        sec = br.get("secondary_bus")
        sub = br.get("subordinate_bus")
        covered_gpus: list[str] = []
        if sec is not None and sub is not None:
            for gpu in gpus:
                bdf = gpu.get("pci_bdf")
                bus = _bdf_bus_num(bdf)
                if bus is not None and bdf.split(":")[0] == br["bdf"].split(":")[0] and sec <= bus <= sub:
                    covered_gpus.append(gpu["label"])
        acs_entry = dict(br, covered_gpus=sorted(covered_gpus))
        if covered_gpus:
            acs_bridges_affecting_gpus.append(acs_entry)

    # 9. Evaluate structured diagnostics for unusual & real-world CUDA configurations
    n_gpus = len(gpus)
    gpu_matrix = topo_parsed["gpu_matrix"]

    # 9a. Non-power-of-two GPU counts (TP=3, 5, 6, 7)
    if n_gpus >= 3 and (n_gpus & (n_gpus - 1)) != 0:
        _add_diag(
            "NON_POWER_OF_TWO_GPU_COUNT",
            "WARN",
            "topology",
            (
                f"Detected non-power-of-two GPU count ({n_gpus} GPUs). Standard tensor parallelism "
                "assumes power-of-two head/vocab counts and symmetric ring/tree collectives; "
                f"TP={n_gpus} may require KV-head replication/padding or suffer asymmetric collectives."
            ),
            evidence={"gpu_count": n_gpus},
            recommendation=(
                f"Check model KV-head/vocab divisibility by {n_gpus}; prefer PP={n_gpus} or "
                f"power-of-two TP subset (e.g. TP={1 << (n_gpus.bit_length() - 1)}) if TP={n_gpus} stalls."
            ),
        )

    # 9b. Asymmetric PCIe topology (e.g. 2 GPUs on PIX/PHB + 1 GPU across SYS/NODE)
    pair_links: dict[str, str] = {}
    distinct_non_self_links: set[str] = set()
    p2p_capable_pairs: list[list[str]] = []
    cross_numa_matrix_pairs: list[list[str]] = []
    if n_gpus >= 2 and gpu_matrix:
        labels = [g["label"] for g in gpus if g["label"] in gpu_matrix]
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                code = gpu_matrix.get(a, {}).get(b) or gpu_matrix.get(b, {}).get(a)
                if not code or code == "X":
                    continue
                pair_links[f"{a}-{b}"] = code
                distinct_non_self_links.add(code)
                if is_p2p_capable_link(code):
                    p2p_capable_pairs.append([a, b])
                if code in ("SYS", "NODE"):
                    cross_numa_matrix_pairs.append([a, b])

        if len(distinct_non_self_links) >= 2:
            scores = [link_tier_score(c) for c in distinct_non_self_links]
            if max(scores) - min(scores) >= 20:
                _add_diag(
                    "ASYMMETRIC_PCIE_TOPOLOGY",
                    "WARN",
                    "topology",
                    (
                        f"Asymmetric GPU-to-GPU interconnect matrix detected ({sorted(distinct_non_self_links)}): "
                        "some GPU pairs share fast local links while others traverse slower host bridges or cross-NUMA hops."
                    ),
                    evidence={"pair_links": pair_links, "distinct_tiers": sorted(distinct_non_self_links)},
                    recommendation=(
                        "Order CUDA_VISIBLE_DEVICES so TP peers occupy the fastest local link group, "
                        "or use PP across the slow interconnect boundary."
                    ),
                )

    # 9c. Mixed compute capability / heterogeneous GPUs
    ccs = sorted({str(g["compute_cap"]) for g in gpus if g.get("compute_cap")})
    if len(ccs) >= 2:
        _add_diag(
            "MIXED_COMPUTE_CAPABILITY",
            "WARN",
            "heterogeneous",
            (
                f"Mixed CUDA compute capabilities detected across GPUs: {', '.join(ccs)}. "
                "Cross-generation GPUs require fatbin multi-arch compilation and may suffer "
                "cross-generation P2P/NCCL caveats and straggler skew under synchronous TP."
            ),
            evidence={
                "compute_capabilities": ccs,
                "per_gpu": [{"label": g["label"], "name": g["name"], "compute_cap": g["compute_cap"]} for g in gpus],
            },
            recommendation=(
                "Prefer Pipeline Parallelism (PP) with heterogeneous layer splits over synchronous TP "
                "when mixing GPU generations, and verify P2P peer access explicitly."
            ),
        )

    # 9d. Heterogeneous VRAM (report smallest-GPU TP ceiling vs proportional PP layer-split weights)
    vrams = [(g["label"], float(g["memory_total_gib"])) for g in gpus if g.get("memory_total_gib") is not None]
    if len(vrams) >= 2:
        min_v = min(v for _, v in vrams)
        max_v = max(v for _, v in vrams)
        if max_v > 0 and (max_v - min_v) / max_v > 0.05:
            total_v = sum(v for _, v in vrams)
            pp_weights = {lbl: round(v / total_v, 4) for lbl, v in vrams}
            tp_usable_vram = round(min_v * len(vrams), 3)
            _add_diag(
                "HETEROGENEOUS_VRAM",
                "WARN",
                "heterogeneous",
                (
                    f"Heterogeneous GPU VRAM capacities detected (min={min_v:.1f} GiB, max={max_v:.1f} GiB). "
                    f"Symmetric TP is capped at {min_v:.1f} GiB/GPU ({tp_usable_vram:.1f} GiB usable out of {total_v:.1f} GiB total), "
                    "wasting VRAM on larger cards; proportional PP layer splits utilize full aggregate VRAM."
                ),
                evidence={
                    "per_gpu_vram_gib": {lbl: round(v, 3) for lbl, v in vrams},
                    "min_vram_gib": round(min_v, 3),
                    "max_vram_gib": round(max_v, 3),
                    "total_vram_gib": round(total_v, 3),
                    "tp_usable_vram_gib": tp_usable_vram,
                    "proportional_pp_weights": pp_weights,
                },
                recommendation=(
                    f"Use PP with proportional layer weights {pp_weights} to utilize all {total_v:.1f} GiB, "
                    "or restrict TP to homogeneous GPU subsets."
                ),
            )

    # 9e. Heterogeneous PCIe links
    pcie_profiles = {
        (g.get("pcie_gen_current"), g.get("pcie_width_current"))
        for g in gpus
        if g.get("pcie_gen_current") is not None and g.get("pcie_width_current") is not None
    }
    if len(pcie_profiles) >= 2:
        _add_diag(
            "HETEROGENEOUS_PCIE_LINKS",
            "WARN",
            "pcie",
            (
                "Heterogeneous PCIe link speeds/widths detected across GPUs; "
                "synchronous TP AllReduce bandwidth will be throttled to the slowest PCIe link."
            ),
            evidence={
                "per_gpu_pcie": [
                    {
                        "label": g["label"],
                        "gen": g["pcie_gen_current"],
                        "width": g["pcie_width_current"],
                        "bw_gbs": g["pcie_bw_current_gbs"],
                    }
                    for g in gpus
                ]
            },
            recommendation="Group matching high-bandwidth PCIe slots for TP or use PP across mismatched slots.",
        )

    # 9f. Low-bandwidth / external links (eGPU / Thunderbolt / USB4 / OCuLink / x1/x4 risers) & downgraded links
    low_bw_gpus: list[dict[str, Any]] = []
    downgraded_gpus: list[dict[str, Any]] = []
    for g in gpus:
        gc, gm = g.get("pcie_gen_current"), g.get("pcie_gen_max")
        wc, wm = g.get("pcie_width_current"), g.get("pcie_width_max")
        bw = g.get("pcie_bw_current_gbs")
        has_nvlink = isinstance(g.get("nvlink"), Mapping) and int(g["nvlink"].get("active_links") or 0) > 0

        if not has_nvlink and (
            (wc is not None and wc <= 4)
            or (bw is not None and bw < _LOW_BW_THRESHOLD_GBS)
        ):
            low_bw_gpus.append({
                "label": g["label"],
                "gen_current": gc,
                "width_current": wc,
                "bw_current_gbs": bw,
            })

        if (gc is not None and gm is not None and gc < gm) or (wc is not None and wm is not None and wc < wm):
            downgraded_gpus.append({
                "label": g["label"],
                "gen_current": gc,
                "gen_max": gm,
                "width_current": wc,
                "width_max": wm,
                "bw_current_gbs": bw,
                "bw_max_gbs": g.get("pcie_bw_max_gbs"),
            })

    if low_bw_gpus:
        _add_diag(
            "LOW_BANDWIDTH_PCIE_LINK",
            "ERROR" if n_gpus >= 2 else "WARN",
            "pcie",
            (
                f"Low-bandwidth PCIe link detected on {', '.join(x['label'] for x in low_bw_gpus)} "
                "(width <= x4 or effective bandwidth < 8.0 GB/s; typical of x1/x4 risers, OCuLink, "
                "Thunderbolt/USB4 eGPUs, or downgraded slots). Tensor Parallel AllReduce will choke."
            ),
            evidence={"gpus": low_bw_gpus, "threshold_gbs": _LOW_BW_THRESHOLD_GBS},
            recommendation=(
                "Use Pipeline Parallelism (PP) across narrow-link GPUs or exclude them from TP groups via CUDA_VISIBLE_DEVICES."
            ),
        )

    if downgraded_gpus:
        _add_diag(
            "PCIE_LINK_DOWNGRADED",
            "WARN",
            "pcie",
            (
                f"PCIe link running below maximum capability on {', '.join(x['label'] for x in downgraded_gpus)} "
                "(note: idle GPUs may power-save PCIe gen, whereas downgraded lane width is a slot/riser/bifurcation limit)."
            ),
            evidence={"gpus": downgraded_gpus},
            recommendation="Verify motherboard slot bifurcation/riser seating and re-check link speed under active GPU load.",
        )

    # 9g. ACS / IOMMU P2P blockers
    p2p_blocked_on_pcie = bool(
        p2p_parsed
        and p2p_parsed["available"]
        and p2p_parsed["blocked_pairs"]
        and (not gpu_matrix or any(
            is_p2p_capable_link(gpu_matrix.get(a, {}).get(b))
            for a, b in p2p_parsed["blocked_pairs"]
        ))
    )
    if (acs_bridges_affecting_gpus and n_gpus >= 2) or p2p_blocked_on_pcie:
        _add_diag(
            "PCIE_ACS_P2P_BLOCKED",
            "ERROR",
            "p2p",
            (
                "PCIe Access Control Services (ACS) redirection is enabled on PCIe bridge(s) "
                "or peer-to-peer access is blocked between PCIe-connected GPUs, forcing inter-GPU "
                "transfers through host CPU/IOMMU instead of direct PCIe P2P."
            ),
            evidence={
                "acs_bridges": acs_bridges_affecting_gpus,
                "iommu_active": iommu_active,
                "p2p_blocked_pairs": p2p_parsed["blocked_pairs"] if p2p_parsed else [],
            },
            recommendation=(
                "Disable ACS in BIOS/UEFI (or via setpci on trusted bare-metal hosts) and verify "
                "cudaDeviceCanAccessPeer == 1 before running multi-GPU TP."
            ),
        )

    # 9h. NCCL P2P fallback to SHM on P2P-capable hardware
    if nccl_parsed and nccl_parsed["shm_fallback_detected"]:
        hw_supports_p2p = bool(
            p2p_capable_pairs
            or (p2p_parsed and p2p_parsed["available"] and p2p_parsed["enabled_pairs"])
            or (n_gpus >= 2 and not gpu_matrix)
        )
        if hw_supports_p2p:
            _add_diag(
                "NCCL_P2P_FALLBACK_TO_SHM",
                "ERROR",
                "p2p",
                (
                    f"NCCL fell back to host shared memory (SHM) on {len(nccl_parsed['shm_pairs'])} channel edge(s) "
                    "despite P2P-capable GPU hardware topology. This severely degrades intra-node TP AllReduce latency and bandwidth."
                ),
                evidence={
                    "shm_edge_count": len(nccl_parsed["shm_pairs"]),
                    "shm_pairs": nccl_parsed["shm_pairs"][:12],
                    "p2p_capable_hw_pairs": p2p_capable_pairs,
                    "transport_breakdown": nccl_parsed["breakdown"],
                },
                recommendation=(
                    "Check NCCL_P2P_DISABLE / NCCL_P2P_LEVEL, disable PCIe ACS on bridges, "
                    "verify Resizable BAR / IOMMU passthrough, and re-test for P2P/IPC or P2P/CUMEM."
                ),
            )

    # 9i. Cross-NUMA / dual-socket GPU topology
    valid_gpu_numas = sorted({int(g["numa_node"]) for g in gpus if g.get("numa_node") is not None and int(g["numa_node"]) >= 0})
    if len(valid_gpu_numas) >= 2 or cross_numa_matrix_pairs:
        _add_diag(
            "CROSS_NUMA_GPU_TOPOLOGY",
            "WARN",
            "numa",
            (
                f"Multi-NUMA GPU topology detected (NUMA nodes={valid_gpu_numas or ['SYS/NODE']}, "
                f"cross-NUMA pairs={len(cross_numa_matrix_pairs)}). Cross-socket GPU transfers incur UPI/xGMI latency and bandwidth penalties."
            ),
            evidence={
                "gpu_numa_nodes": valid_gpu_numas,
                "per_gpu_numa": {g["label"]: g["numa_node"] for g in gpus},
                "cross_numa_pairs": cross_numa_matrix_pairs,
            },
            recommendation=(
                "Pin each worker process to its GPU's local CPU/NUMA node (`numactl --cpunodebind=<N> --membind=<N>`) "
                "and keep TP groups inside a single NUMA domain when possible."
            ),
        )

    # 9j. GPU <-> NIC/HCA NUMA mismatch
    nic_mismatches: list[dict[str, Any]] = []
    # Check via nvidia-smi topo NIC affinity
    for gpu_lbl, nic_map in topo_parsed["gpu_nic_affinity"].items():
        for nic_name, link_code in nic_map.items():
            if link_code in ("SYS", "NODE"):
                nic_mismatches.append({
                    "gpu": gpu_lbl,
                    "nic": nic_name,
                    "topo_link": link_code,
                    "source": "nvidia_smi_topo",
                })
    # Check via sysfs HCA NUMA vs GPU NUMA
    if hca_numa_map and valid_gpu_numas:
        for g in gpus:
            g_numa = g.get("numa_node")
            if g_numa is None or int(g_numa) < 0:
                continue
            for hca_name, h_numa in sorted(hca_numa_map.items()):
                if int(h_numa) != int(g_numa):
                    entry = {
                        "gpu": g["label"],
                        "gpu_numa": int(g_numa),
                        "nic": hca_name,
                        "nic_numa": int(h_numa),
                        "source": "sysfs_numa",
                    }
                    if not any(m["gpu"] == g["label"] and m["nic"] == hca_name for m in nic_mismatches):
                        nic_mismatches.append(entry)

    if nic_mismatches:
        _add_diag(
            "GPU_NIC_NUMA_MISMATCH",
            "WARN",
            "numa",
            (
                f"Detected {len(nic_mismatches)} GPU-to-RDMA-NIC NUMA/topology mismatch(es); "
                "RDMA/GPUDirect transfers across NUMA domains traverse QPI/UPI/xGMI."
            ),
            evidence={"mismatches": nic_mismatches, "hca_numa_map": hca_numa_map},
            recommendation=(
                "Bind each rank to its NUMA-local RDMA HCA via NCCL_IB_HCA and pin worker CPUs to the matching NUMA node."
            ),
        )

    # 9k. MIG / MPS / WSL2 / vGPU / CUDA_VISIBLE_DEVICES subset / UMA diagnostics
    mig_gpus = [g["label"] for g in gpus if g.get("mig_enabled") is True]
    if mig_gpus:
        _add_diag(
            "MIG_ACTIVE",
            "INFO",
            "environment",
            f"NVIDIA MIG mode is active on {', '.join(mig_gpus)}; compute/VRAM and P2P are partitioned per MIG instance.",
            evidence={"mig_gpus": mig_gpus},
            recommendation="Verify MIG instance UUIDs and disable MIG if full-GPU P2P TP is required.",
        )

    if mps_active:
        _add_diag(
            "MPS_ACTIVE",
            "INFO",
            "environment",
            "NVIDIA MPS (Multi-Process Service) environment detected; GPU SMs may be shared across concurrent clients.",
            evidence={
                "CUDA_MPS_PIPE_DIRECTORY": mps_pipe_dir,
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": env_map.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
            },
            recommendation="Isolate exclusive benchmark/TP runs from shared MPS daemons to avoid SM contention.",
        )

    if is_wsl2:
        _add_diag(
            "WSL2_ENVIRONMENT",
            "INFO",
            "environment",
            "WSL2 virtualized CUDA environment detected; PCIe sysfs, lspci ACS/ReBAR, and hardware P2P links are virtualized or unavailable.",
            evidence={"wsl_distro": env_map.get("WSL_DISTRO_NAME")},
            recommendation="Expect unavailable sysfs/lspci fields and limited P2P under WSL2; validate multi-GPU scaling on bare-metal Linux.",
        )

    vgpu_gpus = [g["label"] for g in gpus if g.get("is_vgpu")]
    if vgpu_gpus:
        _add_diag(
            "VGPU_ENVIRONMENT",
            "INFO",
            "environment",
            f"Virtualized vGPU/GRID profile detected on {', '.join(vgpu_gpus)}; PCIe topology and P2P depend on hypervisor passthrough settings.",
            evidence={"vgpu_gpus": vgpu_gpus},
        )

    if cvd_tokens is not None:
        is_subset = False
        if len(cvd_tokens) == 0:
            is_subset = True
        elif n_gpus > 0:
            default_order = [str(g["index"]) for g in gpus]
            if cvd_tokens != default_order:
                is_subset = True
        if is_subset:
            _add_diag(
                "CUDA_VISIBLE_DEVICES_SUBSET",
                "INFO",
                "environment",
                (
                    f"CUDA_VISIBLE_DEVICES={cvd_raw!r} restricts or reorders visible GPUs relative to physical nvidia-smi indices. "
                    "Physical GPU indices are preserved in this report to prevent mis-indexing."
                ),
                evidence={
                    "cuda_visible_devices": cvd_raw,
                    "visible_tokens": cvd_tokens,
                    "physical_gpu_count": n_gpus,
                },
            )

    uma_gpus = [g["label"] for g in gpus if g.get("is_uma")]
    discrete_gpus = [g["label"] for g in gpus if not g.get("is_uma")]
    if uma_gpus and discrete_gpus:
        _add_diag(
            "MIXED_UMA_DISCRETE",
            "WARN",
            "memory_model",
            (
                f"Mixed UMA ({', '.join(uma_gpus)}) and discrete VRAM ({', '.join(discrete_gpus)}) GPUs detected; "
                "memory bandwidth, coherence, and P2P semantics differ fundamentally."
            ),
            evidence={"uma_gpus": uma_gpus, "discrete_gpus": discrete_gpus},
            recommendation="Do not mix UMA and discrete GPUs in synchronous TP; isolate workloads or use asymmetric PP.",
        )
    elif uma_gpus:
        _add_diag(
            "UMA_MEMORY_ARCHITECTURE",
            "INFO",
            "memory_model",
            (
                f"Unified Memory Architecture (UMA) GPU detected ({', '.join(uma_gpus)}): "
                "GPU and CPU share coherent system memory (no dedicated discrete VRAM pool)."
            ),
            evidence={"uma_gpus": uma_gpus, "system_mem_total_gib": memtotal_gib},
            recommendation="Account for OS/KV-cache host memory headroom; multi-node scaling uses RoCEv2/RDMA rather than intra-node PCIe P2P.",
        )

    # 10. Compute optimal GPU ordering and overall P2P status
    ordering = compute_optimal_gpu_ordering(visible_gpus(gpus, cvd_raw), gpu_matrix)
    diag_codes = [d["code"] for d in diagnostics]
    has_nvlink_any = any(
        isinstance(g.get("nvlink"), Mapping) and int(g["nvlink"].get("active_links") or 0) > 0
        for g in gpus
    ) or any(str(c).startswith("NV") for c in distinct_non_self_links)

    if not n_gpus:
        p2p_status = "unknown"
        if not errors:
            errors.append("No GPUs found in inventory")
    elif n_gpus == 1:
        p2p_status = "single_gpu"
    elif "NCCL_P2P_FALLBACK_TO_SHM" in diag_codes:
        p2p_status = "shm_fallback"
    elif "PCIE_ACS_P2P_BLOCKED" in diag_codes:
        p2p_status = "acs_blocked"
    elif has_nvlink_any:
        p2p_status = "mixed" if any(not c.startswith("NV") for c in distinct_non_self_links) else "nvlink"
    elif p2p_capable_pairs or (p2p_parsed and p2p_parsed["enabled_pairs"]):
        p2p_status = "pcie_p2p"
    else:
        p2p_status = "unknown"

    host_isa = normalize_host_isa(platform.machine())
    ok = bool(gpus)
    exit_code = 0 if ok else 2

    result: dict[str, Any] = {
        "schema": TOPO_SCHEMA,
        "ok": ok,
        "exit_code": exit_code,
        "host_isa": host_isa,
        "gpu_count": n_gpus,
        "gpus": gpus,
        "topology_matrix": gpu_matrix,
        "nic_legend": topo_parsed["nic_legend"],
        "gpu_nic_affinity": topo_parsed["gpu_nic_affinity"],
        "hca_numa_map": hca_numa_map,
        "iommu": {
            "active": iommu_active,
            "group_count": len(iommu_groups) if iommu_groups is not None else None,
            "acs_blocking_bridges": acs_bridges_affecting_gpus,
        },
        "p2p_matrix": p2p_parsed,
        "nccl_transports": nccl_parsed,
        "p2p_status": p2p_status,
        "environment": {
            "is_wsl2": is_wsl2,
            "is_container": is_container,
            "mps_active": mps_active,
            "cuda_visible_devices": cvd_raw,
        },
        "recommended_ordering": ordering,
        "diagnostics": diagnostics,
        "diagnostic_codes": diag_codes,
        "unavailable_fields": unavailable_fields,
        "errors": errors,
    }

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
