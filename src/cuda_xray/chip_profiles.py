"""Curated NVIDIA GPU architectural profiles, exact `cuda_occupancy.h`-aligned cliff math, and separate live queries.

Curated reference specs are strictly separated from live `nvidia-smi` and CUDA runtime/driver
queries so offline analysis and tests never invoke a GPU or mix unverified live telemetry into
curated hardware ceilings.

Supported analysis target SMs (v0.1.0):
  - sm_86  (Ampere consumer/workstation/PCIe GA10x)
  - sm_89  (Ada Lovelace consumer/workstation/PCIe/laptop AD10x)
  - sm_120 / sm_120a (Blackwell consumer/workstation/server/laptop GB20x)
  - sm_121 / sm_121a (Blackwell GB10 unified memory)

Unsupported architectures (e.g. sm_80, sm_90, sm_100, sm_103) and datacenter-only
cards (A100, A30, H100, H200, B200, GB200, B300, GB300) are not included in v0.1.0
and fail closed so unsupported SM defaults are never projected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import re
import shutil
import subprocess
from typing import Any, Callable, Mapping, Sequence

from .sku_catalog import (
    CATALOG_GAPS_AND_EXCLUSIONS,
    CHIP_PROFILES,
    ChipProfile,
    catalog_summary,
)

TARGET_ARCHS: tuple[str, ...] = ("sm_86", "sm_89", "sm_120", "sm_120a", "sm_121", "sm_121a")
BASE_ARCHS: tuple[str, ...] = ("sm_86", "sm_89", "sm_120", "sm_121")
UNSUPPORTED_DATACENTER_ARCHS: tuple[str, ...] = ("sm_80", "sm_90", "sm_100", "sm_103")

RunnerFn = Callable[[list[str]], "tuple[int, str, str]"]


@dataclass(frozen=True)
class ArchSpec:
    arch: str                       # Canonical base arch: sm_86, sm_89, sm_120, sm_121
    family: str                     # Ampere, Ada Lovelace, Blackwell, Blackwell (GB10)
    compute_capability: str         # "8.6", "8.9", "12.0", "12.1"
    compute_major: int
    compute_minor: int
    supports_arch_accel_suffix: bool
    warp_size: int
    sm_subpartitions: int           # Warp schedulers / register file sub-partitions per SM
    regs_per_sm: int
    max_regs_per_block: int
    max_regs_per_thread: int
    reg_alloc_unit_per_warp: int    # Register allocation granularity per warp (32-bit regs)
    warp_alloc_granularity: int     # Warps allocated per SM step (matches sub-partitions)
    max_warps_per_sm: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    max_threads_per_block: int
    smem_per_sm_bytes: int          # Max configurable SMEM per SM (100 KiB = 102400 B)
    reserved_smem_per_block_bytes: int  # Runtime reserved SMEM per CTA (1024 B on sm_86/89/120/121)
    max_smem_per_block_bytes: int   # Opt-in max user SMEM per block (99 KiB = 101376 B)
    default_static_smem_bytes: int  # Default static SMEM limit without opt-in (48 KiB = 49152 B)
    smem_alloc_unit_bytes: int      # Shared memory allocation granularity per CTA (128 B)
    cubin_shared_includes_reserved: bool  # True on sm_120*/sm_121* (cuobjdump SHARED includes 1024 B)
    l1_smem_unified_bytes: int      # Total L1 + SMEM SRAM per SM (128 KiB)
    max_barriers_per_block: int
    barriers_limit_occupancy: bool  # True for computeMajor >= 9 per cuda_occupancy.h:1840
    barriers_per_sm: int            # Available barriers/SM per cuda_occupancy.h:1652 (ctaLimitBlocks on CC 12.x)
    has_cp_async: bool
    has_tma: bool
    has_pdl: bool
    has_native_fp8_mma: bool
    has_native_nvfp4_mma: bool
    has_wgmma: bool
    has_tcgen05_tmem: bool
    arch_source: str                # Verified CUDA header/occupancy reference provenance
    isa_notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["isa_notes"] = list(self.isa_notes)
        return d


ARCH_SPECS: dict[str, ArchSpec] = {
    "sm_86": ArchSpec(
        arch="sm_86",
        family="Ampere",
        compute_capability="8.6",
        compute_major=8,
        compute_minor=6,
        supports_arch_accel_suffix=False,
        warp_size=32,
        sm_subpartitions=4,
        regs_per_sm=65536,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        reg_alloc_unit_per_warp=256,
        warp_alloc_granularity=4,
        max_warps_per_sm=48,
        max_threads_per_sm=1536,
        max_blocks_per_sm=16,
        max_threads_per_block=1024,
        smem_per_sm_bytes=102400,
        reserved_smem_per_block_bytes=1024,
        max_smem_per_block_bytes=101376,
        default_static_smem_bytes=49152,
        smem_alloc_unit_bytes=128,
        cubin_shared_includes_reserved=False,
        l1_smem_unified_bytes=131072,
        max_barriers_per_block=16,
        barriers_limit_occupancy=False,
        barriers_per_sm=16,
        has_cp_async=True,
        has_tma=False,
        has_pdl=False,
        has_native_fp8_mma=False,
        has_native_nvfp4_mma=False,
        has_wgmma=False,
        has_tcgen05_tmem=False,
        arch_source="CUDA 13.1 cuda_occupancy.h & Nsight Compute occupancy table (CC 8.6)",
        isa_notes=(
            "Ampere GA10x (sm_86): 48 warps/SM, 16 blocks/SM, 64K regs/SM (256-reg/warp gran, 4 SMSPs), 100 KiB SMEM/SM (1024 B runtime reservation/CTA; 99 KiB opt-in user SMEM/block).",
            "Tensor Core: warp-level mma.sync (FP16/BF16/TF32/INT8/INT4). No native FP8 or NVFP4 Tensor Core MMA; dequantize to FP16/BF16 in registers.",
            "Async copy: cp.async (LDGSTS) supported; no TMA (cp.async.bulk), no PDL (griddepcontrol), no wgmma, no tcgen05/TMEM.",
        ),
    ),
    "sm_89": ArchSpec(
        arch="sm_89",
        family="Ada Lovelace",
        compute_capability="8.9",
        compute_major=8,
        compute_minor=9,
        supports_arch_accel_suffix=False,
        warp_size=32,
        sm_subpartitions=4,
        regs_per_sm=65536,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        reg_alloc_unit_per_warp=256,
        warp_alloc_granularity=4,
        max_warps_per_sm=48,
        max_threads_per_sm=1536,
        max_blocks_per_sm=24,
        max_threads_per_block=1024,
        smem_per_sm_bytes=102400,
        reserved_smem_per_block_bytes=1024,
        max_smem_per_block_bytes=101376,
        default_static_smem_bytes=49152,
        smem_alloc_unit_bytes=128,
        cubin_shared_includes_reserved=False,
        l1_smem_unified_bytes=131072,
        max_barriers_per_block=16,
        barriers_limit_occupancy=False,
        barriers_per_sm=24,
        has_cp_async=True,
        has_tma=False,
        has_pdl=False,
        has_native_fp8_mma=True,
        has_native_nvfp4_mma=False,
        has_wgmma=False,
        has_tcgen05_tmem=False,
        arch_source="CUDA 13.1 cuda_occupancy.h & Nsight Compute occupancy table (CC 8.9)",
        isa_notes=(
            "Ada Lovelace (sm_89): 48 warps/SM, 24 blocks/SM, 64K regs/SM, 100 KiB SMEM/SM (1024 B runtime reservation/CTA; 99 KiB opt-in user SMEM/block), large L2 caches (up to 96 MiB).",
            "Native FP8 (e4m3/e5m2) Tensor Core MMA via mma.sync.aligned.m16n8k32 (QMMA). No native NVFP4 block-scaled MMA.",
            "Async copy: cp.async (LDGSTS) supported; no TMA (cp.async.bulk), no PDL (griddepcontrol), no wgmma, no tcgen05/TMEM.",
        ),
    ),
    "sm_120": ArchSpec(
        arch="sm_120",
        family="Blackwell",
        compute_capability="12.0",
        compute_major=12,
        compute_minor=0,
        supports_arch_accel_suffix=True,
        warp_size=32,
        sm_subpartitions=4,
        regs_per_sm=65536,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        reg_alloc_unit_per_warp=256,
        warp_alloc_granularity=4,
        max_warps_per_sm=48,
        max_threads_per_sm=1536,
        max_blocks_per_sm=24,
        max_threads_per_block=1024,
        smem_per_sm_bytes=102400,
        reserved_smem_per_block_bytes=1024,
        max_smem_per_block_bytes=101376,
        default_static_smem_bytes=49152,
        smem_alloc_unit_bytes=128,
        cubin_shared_includes_reserved=True,
        l1_smem_unified_bytes=131072,
        max_barriers_per_block=16,
        barriers_limit_occupancy=True,
        barriers_per_sm=24,
        has_cp_async=True,
        has_tma=True,
        has_pdl=True,
        has_native_fp8_mma=True,
        has_native_nvfp4_mma=True,
        has_wgmma=False,
        has_tcgen05_tmem=False,
        arch_source="CUDA 13.1 cuda_occupancy.h & Nsight Compute occupancy table (CC 12.0)",
        isa_notes=(
            "Blackwell workstation/consumer (sm_120/sm_120a): 48 warps/SM, 24 blocks/SM, 24 barriers/SM (barrier count limits active CTAs on CC >= 9), 64K regs/SM, 100 KiB SMEM/SM (1024 B runtime reservation/CTA; 99 KiB opt-in user SMEM/block).",
            "Native FP8 (e4m3/e5m2) mma.sync k32 assembles on base sm_120 and sm_120a; block-scaled NVFP4 (mma.sync.aligned.m16n8k64 kind::mxf4nvf4) requires sm_120a.",
            "Basic 1D TMA (cp.async.bulk.tensor) assembles on base sm_120 and sm_120a; PDL (griddepcontrol) supported. Does NOT have Hopper wgmma or datacenter Blackwell (sm_100) tcgen05/TMEM.",
        ),
    ),
    "sm_121": ArchSpec(
        arch="sm_121",
        family="Blackwell (GB10)",
        compute_capability="12.1",
        compute_major=12,
        compute_minor=1,
        supports_arch_accel_suffix=True,
        warp_size=32,
        sm_subpartitions=4,
        regs_per_sm=65536,
        max_regs_per_block=65536,
        max_regs_per_thread=255,
        reg_alloc_unit_per_warp=256,
        warp_alloc_granularity=4,
        max_warps_per_sm=48,
        max_threads_per_sm=1536,
        max_blocks_per_sm=24,
        max_threads_per_block=1024,
        smem_per_sm_bytes=102400,
        reserved_smem_per_block_bytes=1024,
        max_smem_per_block_bytes=101376,
        default_static_smem_bytes=49152,
        smem_alloc_unit_bytes=128,
        cubin_shared_includes_reserved=True,
        l1_smem_unified_bytes=131072,
        max_barriers_per_block=16,
        barriers_limit_occupancy=True,
        barriers_per_sm=24,
        has_cp_async=True,
        has_tma=True,
        has_pdl=True,
        has_native_fp8_mma=True,
        has_native_nvfp4_mma=True,
        has_wgmma=False,
        has_tcgen05_tmem=False,
        arch_source="CUDA 13.1 cuda_occupancy.h & Nsight Compute occupancy table (CC 12.1)",
        isa_notes=(
            "Blackwell GB10 (sm_121/sm_121a): 48 warps/SM, 24 blocks/SM, 24 barriers/SM, 64K regs/SM, 99 KiB opt-in user SMEM/block (+1024 B reserved); unified LPDDR5X (~273 GB/s) makes decode bandwidth-bound.",
            "Native FP8 (e4m3/e5m2) mma.sync k32 assembles on base sm_121 and sm_121a; block-scaled NVFP4 (mma.sync.aligned.m16n8k64 kind::mxf4nvf4) requires sm_121a.",
            "Basic 1D TMA (cp.async.bulk.tensor) assembles on base sm_121 and sm_121a; PDL (griddepcontrol) supported. Does NOT have Hopper wgmma or datacenter Blackwell (sm_100) tcgen05/TMEM.",
        ),
    ),
}


# ---------------------------------------------------------------------------
# Strict SKU Normalization, Explicit Resolution, and Live Device Matching
# ---------------------------------------------------------------------------

def _norm_profile_name(raw: str) -> str:
    """Normalize a GPU product name for exact comparison without stripping model suffixes."""
    s = str(raw or "").strip().lower()
    s = s.replace("\u2122", "").replace("\u00ae", "")
    s = re.sub(r"[\(\)\[\],]", " ", s)
    s = re.sub(r"[/_\-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_vendor_prefix(norm_name: str) -> list[str]:
    """Return conservative vendor-prefix variants without altering model/suffix tokens."""
    out = [norm_name]
    for prefix in ("nvidia geforce ", "nvidia ", "geforce "):
        if norm_name.startswith(prefix):
            rest = norm_name[len(prefix):].strip()
            if rest and rest not in out:
                out.append(rest)
    return out


def _build_name_indexes() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Build exact normalized name -> candidate chip_ids indexes for CLI & live matching."""
    cli_index: dict[str, list[str]] = {}
    live_index: dict[str, list[str]] = {}

    def _add(idx: dict[str, list[str]], key: str, cid: str) -> None:
        if not key:
            return
        bucket = idx.setdefault(key, [])
        if cid not in bucket:
            bucket.append(cid)

    for cid, prof in CHIP_PROFILES.items():
        # CLI lookup accepts canonical display_name and live_match_names (with optional vendor prefix)
        cli_names = list(prof.live_match_names) + [prof.display_name]
        for raw_name in cli_names:
            norm = _norm_profile_name(raw_name)
            for variant in _strip_vendor_prefix(norm):
                _add(cli_index, variant, cid)

        # Live lookup strictly matches declared live_match_names (exact normalized, optional NVIDIA prefix)
        for raw_name in prof.live_match_names:
            norm = _norm_profile_name(raw_name)
            _add(live_index, norm, cid)
            if norm.startswith("nvidia "):
                _add(live_index, norm[len("nvidia "):].strip(), cid)

    # Extra unambiguous convenience aliases (single-variant SKUs only!)
    unambiguous_aliases: dict[str, str] = {
        "dgx spark": "gb10",
        "nvidia dgx spark": "gb10",
        "3090": "rtx_3090",
        "rtx3090": "rtx_3090",
        "3090 ti": "rtx_3090_ti",
        "4090": "rtx_4090",
        "rtx4090": "rtx_4090",
        "4080": "rtx_4080",
        "rtx4080": "rtx_4080",
        "4080 super": "rtx_4080_super",
        "6000 ada": "rtx_6000_ada",
        "rtx 6000 ada": "rtx_6000_ada",
        "5090": "rtx_5090",
        "rtx5090": "rtx_5090",
        "5080": "rtx_5080",
        "rtx5080": "rtx_5080",
    }
    for alias, cid in unambiguous_aliases.items():
        if cid in CHIP_PROFILES:
            _add(cli_index, _norm_profile_name(alias), cid)

    return cli_index, live_index


_CLI_NAME_INDEX, _LIVE_NAME_INDEX = _build_name_indexes()

# Explicitly ambiguous bare product families that must never coerce to a single SKU
_AMBIGUOUS_FAMILY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "rtx pro 6000": (
        "rtx_pro_6000_blackwell_workstation",
        "rtx_pro_6000_blackwell_max_q",
        "rtx_pro_6000_blackwell_server",
    ),
    "rtx pro 6000 blackwell": (
        "rtx_pro_6000_blackwell_workstation",
        "rtx_pro_6000_blackwell_max_q",
        "rtx_pro_6000_blackwell_server",
    ),
    "nvidia rtx pro 6000 blackwell": (
        "rtx_pro_6000_blackwell_workstation",
        "rtx_pro_6000_blackwell_max_q",
        "rtx_pro_6000_blackwell_server",
    ),
    "rtx pro 5000": (
        "rtx_pro_5000_blackwell_72gb",
        "rtx_pro_5000_blackwell_48gb",
        "rtx_pro_5000_blackwell_laptop",
    ),
    "rtx pro 5000 blackwell": (
        "rtx_pro_5000_blackwell_72gb",
        "rtx_pro_5000_blackwell_48gb",
    ),
    "nvidia rtx pro 5000 blackwell": (
        "rtx_pro_5000_blackwell_72gb",
        "rtx_pro_5000_blackwell_48gb",
    ),
    "rtx pro 4500": (
        "rtx_pro_4500_blackwell_workstation",
        "rtx_pro_4500_blackwell_server",
    ),
    "rtx pro 4500 blackwell": (
        "rtx_pro_4500_blackwell_workstation",
        "rtx_pro_4500_blackwell_server",
    ),
    "nvidia rtx pro 4500 blackwell": (
        "rtx_pro_4500_blackwell_workstation",
        "rtx_pro_4500_blackwell_server",
    ),
    "rtx 5060 ti": ("rtx_5060_ti_16gb", "rtx_5060_ti_8gb"),
    "5060 ti": ("rtx_5060_ti_16gb", "rtx_5060_ti_8gb"),
    "rtx 4070": ("rtx_4070_gddr6x", "rtx_4070_gddr6"),
    "rtx 4060 ti": ("rtx_4060_ti_16gb", "rtx_4060_ti_8gb"),
    "rtx 3080": ("rtx_3080_12gb", "rtx_3080_10gb"),
    "3080": ("rtx_3080_12gb", "rtx_3080_10gb"),
    "rtx 3060 ti": ("rtx_3060_ti_gddr6", "rtx_3060_ti_gddr6x"),
    "rtx 3060": ("rtx_3060_12gb", "rtx_3060_8gb"),
    "rtx 3050": ("rtx_3050_8gb", "rtx_3050_6gb"),
    "rtx a2000": ("rtx_a2000_12gb", "rtx_a2000_6gb"),
    "rtx 3080 laptop gpu": ("rtx_3080_laptop_16gb", "rtx_3080_laptop_8gb"),
    "rtx 3050 laptop gpu": ("rtx_3050_laptop_4gb", "rtx_3050_laptop_6gb"),
    "rtx 5070 laptop gpu": ("rtx_5070_laptop_12gb", "rtx_5070_laptop_8gb"),
}

# Patterns used ONLY to emit clear fail-closed error messages for unsupported datacenter GPUs
# (zero catalog entries, zero projected specs).
_UNSUPPORTED_DATACENTER_SKU_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:a100|a30|a800)\b"), "sm_80"),
    (re.compile(r"\b(?:h100|h200|h800|h20|gh200)\b"), "sm_90"),
    (re.compile(r"\b(?:b100|b200|gb200)\b"), "sm_100"),
    (re.compile(r"\b(?:b300|gb300)\b"), "sm_103"),
)


def _detect_unsupported_datacenter_arch(norm_name: str) -> str | None:
    for pat, arch_name in _UNSUPPORTED_DATACENTER_SKU_PATTERNS:
        if pat.search(norm_name):
            return arch_name
    return None


def _normalize_any_sm_arch(raw: str) -> str:
    """Normalize any syntactically valid SM target string (including unsupported CCs)."""
    s = str(raw or "").strip().lower().replace("-", "_")
    s = re.sub(r"^(?:compute|lto)_", "sm_", s)
    if re.fullmatch(r"\d{2,3}a?", s):
        s = f"sm_{s}"
    elif re.fullmatch(r"sm\d{2,3}a?", s):
        s = "sm_" + s[2:]
    if not re.fullmatch(r"sm_\d{2,3}a?", s):
        raise ValueError(f"Invalid SM architecture string {raw!r}")
    return s


def normalize_arch(raw: str) -> str:
    """Normalize a supported SM target string (e.g. '120a', 'SM_120A', 'compute_89') to canonical sm_XX[a]."""
    try:
        s = _normalize_any_sm_arch(raw)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported SM target {raw!r}; cuda-xray v0.1.0 supports "
            f"sm_86, sm_89, sm_120/120a, and sm_121/121a only ({', '.join(TARGET_ARCHS)})."
        ) from exc
    if s not in TARGET_ARCHS:
        base = s[:-1] if s.endswith("a") else s
        if base in UNSUPPORTED_DATACENTER_ARCHS:
            raise ValueError(
                f"Unsupported SM target {raw!r}: {base} is not supported in cuda-xray v0.1.0; "
                f"v0.1.0 supports sm_86, sm_89, sm_120/120a, and sm_121/121a only "
                f"({', '.join(TARGET_ARCHS)})."
            )
        raise ValueError(
            f"Unsupported SM target {raw!r}; cuda-xray v0.1.0 supports "
            f"sm_86, sm_89, sm_120/120a, and sm_121/121a only ({', '.join(TARGET_ARCHS)})."
        )
    return s


def base_arch(arch: str) -> str:
    """Strip trailing 'a' architecture-accelerated suffix to get base SM key (sm_120a -> sm_120)."""
    norm = normalize_arch(arch)
    return norm[:-1] if norm.endswith("a") else norm


def get_arch_spec(arch: str) -> ArchSpec:
    """Return curated ArchSpec for any supported SM target."""
    return ARCH_SPECS[base_arch(arch)]


def resolve_chip_profile(name: str) -> ChipProfile:
    """Resolve an exact curated GPU SKU key or unambiguous display name.

    Rejects bare ``sm_XX`` targets, ambiguous multi-variant names (e.g. ``RTX PRO 5000 Blackwell``
    or ``RTX 5060 Ti`` without capacity), unlisted/OEM names, and unsupported datacenter GPUs
    (``sm_80``, ``sm_90``, ``sm_100``, ``sm_103``) fail-closed.
    """
    raw = str(name or "").strip().lower()
    if not raw:
        raise ValueError("Empty chip profile name")
    # Reject bare architecture strings explicitly so callers use --arch instead of guessing a SKU
    if re.fullmatch(r"(?:sm_?|compute_?|lto_?)\d{2,3}a?", raw):
        norm_sm = _normalize_any_sm_arch(raw)
        if norm_sm not in TARGET_ARCHS:
            raise ValueError(
                f"Unsupported SM target {name!r}: cuda-xray v0.1.0 supports "
                f"sm_86, sm_89, sm_120/120a, and sm_121/121a only ({', '.join(TARGET_ARCHS)})."
            )
        raise ValueError(
            f"{name!r} is an SM architecture, not a specific GPU SKU; pass --arch {raw} instead of --chip."
        )

    # 1. Exact canonical SKU key match
    if raw in CHIP_PROFILES:
        return CHIP_PROFILES[raw]
    norm_key = re.sub(r"[\s\-]+", "_", raw)
    if norm_key in CHIP_PROFILES:
        return CHIP_PROFILES[norm_key]

    # 2. Explicit ambiguity check on bare multi-variant product names
    norm_name = _norm_profile_name(raw)
    if norm_name in _AMBIGUOUS_FAMILY_CANDIDATES:
        cands = ", ".join(_AMBIGUOUS_FAMILY_CANDIDATES[norm_name])
        raise ValueError(
            f"Ambiguous chip profile {name!r}: multiple variants exist. "
            f"Specify an explicit SKU key: {cands}"
        )

    # 3. Exact normalized name lookup (only when unambiguous!)
    matches = _CLI_NAME_INDEX.get(norm_name)
    if matches:
        if len(matches) == 1:
            return CHIP_PROFILES[matches[0]]
        cands = ", ".join(matches)
        raise ValueError(
            f"Ambiguous chip profile {name!r}: matches multiple curated SKUs ({cands}). "
            f"Specify an explicit SKU key."
        )

    # 4. Fail closed clearly on unsupported datacenter GPUs (zero projected specs)
    unsupp_arch = _detect_unsupported_datacenter_arch(norm_name)
    if unsupp_arch is not None:
        raise ValueError(
            f"Unsupported GPU {name!r} ({unsupp_arch}): cuda-xray v0.1.0 supports "
            f"sm_86, sm_89, sm_120/120a, and sm_121/121a only ({', '.join(TARGET_ARCHS)}). "
            f"Datacenter architectures (sm_80, sm_90, sm_100, sm_103) are not included in v0.1.0."
        )

    raise ValueError(
        f"Unknown or unsupported chip profile {name!r}; cuda-xray v0.1.0 supports "
        f"sm_86, sm_89, sm_120/120a, and sm_121/121a only. Run `cuda-xray chip-info --list` "
        f"to see all {len(CHIP_PROFILES)} supported SKU keys."
    )


def required_l2_flush_mib(
    *,
    chip: ChipProfile | None = None,
    device_l2_mib: float | None = None,
    requested_mib: int | None = None,
) -> int:
    """Compute minimum cold-L2 flush size strictly > 128 MiB AND strictly > device L2 cache."""
    if device_l2_mib is not None:
        l2_mib = float(device_l2_mib)
    elif chip is not None and chip.l2_cache_mib is not None:
        l2_mib = float(chip.l2_cache_mib)
    else:
        l2_mib = 128.0
    floor_mib = max(129, int(math.ceil(l2_mib)) + 1, int(math.ceil(l2_mib * 1.25)))
    if requested_mib is not None:
        return int(requested_mib)
    if chip is not None and chip.default_l2_flush_mib >= floor_mib:
        return chip.default_l2_flush_mib
    return max(160, floor_mib)


# ---------------------------------------------------------------------------
# Conservative Live NVML / CUDA Device -> Curated SKU Resolution
# ---------------------------------------------------------------------------

_UNLISTED_LIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\boem\b"),
    re.compile(r"\bengineering\s+sample\b"),
    re.compile(r"\bes\d*\b"),
    re.compile(r"\bn1x\b"),
    re.compile(r"\brtx\s+spark\b"),
    re.compile(r"\bgrid\b"),
    re.compile(r"\bvgpu\b"),
    re.compile(r"\bvirtual\b"),
    re.compile(r"\bllvmpipe\b"),
    re.compile(r"\bmicrosoft\s+basic\b"),
    re.compile(r"\bgeneric\b"),
    re.compile(r"\bunknown\b"),
    re.compile(r"\bcustom\b"),
)


_SMI_UNAVAILABLE_MARKERS: frozenset[str] = frozenset({
    "n/a",
    "[n/a]",
    "[not supported]",
    "not supported",
    "[unknown error]",
})

_STRICT_NUM_RE: re.Pattern[str] = re.compile(
    r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$"
)

_NATIVE_POS_INT_FIELDS: tuple[str, ...] = (
    "regs_per_multiprocessor",
    "max_threads_per_sm",
    "shared_mem_per_block_bytes",
    "shared_mem_per_block_optin_bytes",
    "shared_mem_per_sm_bytes",
    "runtime_version",
)


def _norm_mem_type(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip().upper()
    s = re.sub(r"\b(?:UNIFIED|WITH|ECC|MEMORY|VRAM)\b", " ", s)
    s = re.sub(r"[\s\-_/()]+", "", s)
    return s or None


def _safe_finite_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _is_strict_pos_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0 and _safe_finite_float(v) is not None


def _is_strict_nonneg_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0 and _safe_finite_float(v) is not None


def _validate_native_device_fields(device: Mapping[str, Any]) -> list[str]:
    """Validate all supplied native CUDA / NVML device field types and domains."""
    errors: list[str] = []

    if "index" in device and device.get("index") is not None:
        raw_idx = device.get("index")
        if not _is_strict_nonneg_int(raw_idx):
            errors.append(f"invalid live GPU ordinal index={raw_idx!r}")

    for key in _NATIVE_POS_INT_FIELDS:
        v = device.get(key)
        if v is not None and not _is_strict_pos_int(v):
            errors.append(f"invalid live native field {key}={v!r}")

    raw_unified = device.get("integrated_unified")
    if raw_unified is not None and not isinstance(raw_unified, bool):
        errors.append(f"invalid live native field integrated_unified={raw_unified!r}")

    raw_drv = device.get("driver_version")
    if raw_drv is not None:
        if isinstance(raw_drv, str):
            if not raw_drv.strip() or raw_drv.strip().lower() in _SMI_UNAVAILABLE_MARKERS:
                errors.append(f"invalid live driver_version={raw_drv!r}")
        elif not _is_strict_pos_int(raw_drv):
            errors.append(f"invalid live driver_version={raw_drv!r}")

    raw_uuid = device.get("uuid")
    if raw_uuid is not None:
        if not isinstance(raw_uuid, str) or not raw_uuid.strip() or raw_uuid.strip().lower() in _SMI_UNAVAILABLE_MARKERS:
            errors.append(f"invalid live uuid={raw_uuid!r}")

    raw_mt = device.get("memory_type")
    if raw_mt is not None and not isinstance(raw_mt, str):
        errors.append(f"invalid live memory_type={raw_mt!r}")

    for opt_num_key, non_neg in (
        ("clock_sm_mhz", True),
        ("clock_mem_mhz", True),
        ("power_draw_w", True),
        ("temperature_c", False),
    ):
        opt_val = device.get(opt_num_key)
        if opt_val is not None:
            fval = _safe_finite_float(opt_val)
            if fval is None or (non_neg and fval < 0):
                errors.append(f"invalid live telemetry field {opt_num_key}={opt_val!r}")

    return errors


def _extract_live_vram_mib(device: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """Reconcile all supplied live VRAM aliases before matching."""
    key_specs: tuple[tuple[str, float, bool], ...] = (
        ("memory_total_mib", 1.0, False),
        ("vram_mib", 1.0, False),
        ("total_mem_mib", 1.0, False),
        ("total_global_mem_bytes", 1.0 / (1024.0 * 1024.0), True),
        ("memory_gb", 1024.0, False),
    )
    vals: list[tuple[str, float]] = []
    for key, scale, strict_int in key_specs:
        v = device.get(key)
        if v is None:
            continue
        if strict_int:
            if not _is_strict_pos_int(v):
                return None, f"invalid live VRAM field {key}={v!r}"
            fval = _safe_finite_float(v)
        else:
            fval = _safe_finite_float(v)
        if fval is None or fval <= 0:
            return None, f"invalid live VRAM field {key}={v!r}"
        scaled = fval * scale
        if not math.isfinite(scaled) or scaled <= 0:
            return None, f"invalid live VRAM field {key}={v!r}"
        vals.append((key, scaled))
    if not vals:
        return None, None
    lo = min(x for _, x in vals)
    hi = max(x for _, x in vals)
    tol = max(4.0, 0.005 * hi)
    if (hi - lo) > tol:
        detail = ", ".join(f"{k}={x:.1f} MiB" for k, x in vals)
        return None, f"contradictory live VRAM fields: {detail}"
    return vals[0][1], None


def _extract_live_l2_mib(device: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """Reconcile all supplied live L2 cache aliases before matching."""
    key_specs: tuple[tuple[str, float, bool], ...] = (
        ("l2_cache_mib", 1.0, False),
        ("l2_cache_bytes", 1.0 / (1024.0 * 1024.0), True),
    )
    vals: list[tuple[str, float]] = []
    for key, scale, strict_int in key_specs:
        v = device.get(key)
        if v is None:
            continue
        if strict_int:
            if not _is_strict_pos_int(v):
                return None, f"invalid live L2 cache field {key}={v!r}"
            fval = _safe_finite_float(v)
        else:
            fval = _safe_finite_float(v)
        if fval is None or fval <= 0:
            return None, f"invalid live L2 cache field {key}={v!r}"
        scaled = fval * scale
        if not math.isfinite(scaled) or scaled <= 0:
            return None, f"invalid live L2 cache field {key}={v!r}"
        vals.append((key, scaled))
    if not vals:
        return None, None
    lo = min(x for _, x in vals)
    hi = max(x for _, x in vals)
    tol = max(0.25, 0.01 * hi)
    if (hi - lo) > tol:
        detail = ", ".join(f"{k}={x:.2f} MiB" for k, x in vals)
        return None, f"contradictory live L2 cache fields: {detail}"
    return vals[0][1], None


def _extract_live_pos_int_aliases(
    device: Mapping[str, Any],
    keys: Sequence[str],
    label: str,
) -> tuple[int | None, str | None]:
    """Reconcile all supplied positive integer aliases before matching."""
    vals: list[tuple[str, int]] = []
    for key in keys:
        v = device.get(key)
        if v is None:
            continue
        if not _is_strict_pos_int(v):
            return None, f"invalid live {label} field {key}={v!r}"
        vals.append((key, int(v)))
    if not vals:
        return None, None
    if len({x for _, x in vals}) > 1:
        detail = ", ".join(f"{k}={x}" for k, x in vals)
        return None, f"contradictory live {label} fields: {detail}"
    return vals[0][1], None


def _parse_cc_to_sm(raw_cc: Any) -> tuple[str | None, str | None]:
    """Parse string or numeric compute_capability (e.g. '8.9', 8.9, 12.0) to base sm_XX."""
    if raw_cc is None:
        return None, None
    if isinstance(raw_cc, bool):
        return None, f"unparseable live compute_capability {raw_cc!r}"
    if isinstance(raw_cc, float):
        if not math.isfinite(raw_cc) or raw_cc <= 0:
            return None, f"unparseable live compute_capability {raw_cc!r}"
        s = repr(raw_cc)
        m = re.fullmatch(r"(\d+)\.(\d)", s)
        if m:
            return f"sm_{m.group(1)}{m.group(2)}", None
        return None, f"unparseable live compute_capability {raw_cc!r}"
    if isinstance(raw_cc, str):
        s = raw_cc.strip()
        if not s:
            return None, None
        m = re.fullmatch(r"(\d+)\.(\d)", s)
        if m:
            return f"sm_{m.group(1)}{m.group(2)}", None
        return None, f"unparseable live compute_capability {raw_cc!r}"
    return None, f"unparseable live compute_capability {raw_cc!r}"


def _extract_live_base_arch(device: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Return (base_sm_arch, conflict_reason) from live sm_arch and/or compute_capability."""
    sm_from_arch: str | None = None
    raw_sm = device.get("sm_arch")
    if raw_sm is not None and not (isinstance(raw_sm, str) and not raw_sm.strip()):
        if not isinstance(raw_sm, str):
            return None, f"unparseable live sm_arch {raw_sm!r}"
        try:
            norm = _normalize_any_sm_arch(raw_sm)
            sm_from_arch = norm[:-1] if norm.endswith("a") else norm
        except ValueError:
            return None, f"unparseable live sm_arch {raw_sm!r}"

    sm_from_cc, cc_err = _parse_cc_to_sm(device.get("compute_capability"))
    if cc_err:
        return None, cc_err

    if sm_from_arch and sm_from_cc and sm_from_arch != sm_from_cc:
        return None, (
            f"live sm_arch={sm_from_arch} conflicts with "
            f"compute_capability={device.get('compute_capability')!r} ({sm_from_cc})"
        )
    return sm_from_arch or sm_from_cc, None


def _is_live_laptop_name(norm_name: str) -> bool:
    if "laptop" in norm_name or "mobile" in norm_name:
        return True
    # Note: "RTX PRO 6000 Blackwell Max-Q Workstation Edition" is a desktop workstation card!
    if "max q" in norm_name and "workstation" not in norm_name:
        return True
    return False


def _vram_bounds_mib(prof: ChipProfile) -> tuple[float, float]:
    nominal_mib = float(prof.memory_gb) * 1024.0
    if prof.unified_memory:
        return nominal_mib * 0.85, nominal_mib * 1.02
    if prof.memory_ecc is True:
        # ECC + firmware/driver reservations typically leave ~91-99.6% usable
        return nominal_mib * 0.90, nominal_mib * 1.02
    # Non-ECC discrete GPUs leave ~93-100% usable (also covers decimal-GB reporting)
    return nominal_mib * 0.93, nominal_mib * 1.02


def resolve_live_device_profile(device: Mapping[str, Any]) -> dict[str, Any]:
    """Conservatively resolve a live NVML/CUDA device record to a curated SKU profile.

    Uses exact normalized name plus live VRAM (allowing realistic ECC/OS reservations),
    compute capability / SM arch, memory bus width, memory type, SM count, and L2 cache
    where available. NEVER forces ambiguous, conflicting, laptop, OEM, suffix, or unlisted
    devices onto a nearest profile, and NEVER mutates or invents device properties.
    """
    raw_parse_errors = device.get("parse_errors")
    parse_errors = (
        [str(e) for e in raw_parse_errors if str(e).strip()]
        if isinstance(raw_parse_errors, (list, tuple))
        else []
    )

    # Validate & reconcile ALL supplied native/hardware fields BEFORE name/unlisted lookup
    evidence_used: list[str] = []
    internal_conflicts: list[str] = list(parse_errors)
    internal_conflicts.extend(_validate_native_device_fields(device))

    raw_name = device.get("name")
    name_is_valid = isinstance(raw_name, str) and bool(raw_name.strip())
    if name_is_valid and raw_name.strip().lower() in _SMI_UNAVAILABLE_MARKERS:
        internal_conflicts.append(f"unavailable or malformed live GPU name={raw_name!r}")
        name_is_valid = False

    if name_is_valid:
        evidence_used.append("name")

    live_base_arch, arch_err = _extract_live_base_arch(device)
    if arch_err:
        evidence_used.append("compute_capability")
        internal_conflicts.append(arch_err)
    elif live_base_arch:
        evidence_used.append("compute_capability")

    live_vram_mib, vram_err = _extract_live_vram_mib(device)
    if vram_err:
        evidence_used.append("vram_mib")
        internal_conflicts.append(vram_err)
    elif live_vram_mib is not None:
        evidence_used.append("vram_mib")

    live_bus_bits, bus_err = _extract_live_pos_int_aliases(
        device, ("memory_bus_bits", "memory_bus_width_bits"), "memory bus width"
    )
    if bus_err:
        evidence_used.append("memory_bus_bits")
        internal_conflicts.append(bus_err)
    elif live_bus_bits is not None:
        evidence_used.append("memory_bus_bits")

    live_mem_type = _norm_mem_type(device.get("memory_type")) if isinstance(device.get("memory_type"), str) else None
    if live_mem_type is not None:
        evidence_used.append("memory_type")

    live_sm_count, sm_err = _extract_live_pos_int_aliases(
        device, ("sm_count", "multi_processor_count"), "SM count"
    )
    if sm_err:
        evidence_used.append("sm_count")
        internal_conflicts.append(sm_err)
    elif live_sm_count is not None:
        evidence_used.append("sm_count")

    live_l2_mib, l2_err = _extract_live_l2_mib(device)
    if l2_err:
        evidence_used.append("l2_cache_mib")
        internal_conflicts.append(l2_err)
    elif live_l2_mib is not None:
        evidence_used.append("l2_cache_mib")

    if internal_conflicts:
        return {
            "status": "conflict",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": [],
            "evidence_used": evidence_used,
            "conflicts": internal_conflicts,
            "reason": (
                f"Live device {raw_name!r} has contradictory or invalid live metadata: "
                f"{'; '.join(internal_conflicts)}; preserving raw live properties only."
            ),
        }

    if not name_is_valid:
        return {
            "status": "unlisted",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": [],
            "evidence_used": evidence_used,
            "conflicts": ["missing live device name"],
            "reason": "Live device record has no GPU name; preserving raw live properties only.",
        }

    assert isinstance(raw_name, str)
    norm_name = _norm_profile_name(raw_name)
    for pat in _UNLISTED_LIVE_PATTERNS:
        if pat.search(norm_name):
            return {
                "status": "unlisted",
                "matched": False,
                "analysis_supported": False,
                "chip_id": None,
                "display_name": None,
                "support_tier": None,
                "candidate_chip_ids": [],
                "evidence_used": evidence_used,
                "conflicts": [],
                "reason": f"Live device {raw_name!r} matches OEM/ES/virtualized/unlisted marker; not mapped to any curated SKU.",
            }

    live_is_laptop = _is_live_laptop_name(norm_name)

    # Exact normalized name lookup (strict: never strip model suffixes or fuzzy-match!)
    name_candidates = list(_LIVE_NAME_INDEX.get(norm_name, ()))
    if not name_candidates and norm_name in _AMBIGUOUS_FAMILY_CANDIDATES:
        # Bare ambiguous family name reported (e.g. "NVIDIA RTX PRO 6000 Blackwell" without edition)
        amb_cands = list(_AMBIGUOUS_FAMILY_CANDIDATES[norm_name])
        return {
            "status": "ambiguous",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": amb_cands,
            "evidence_used": evidence_used,
            "conflicts": [],
            "reason": (
                f"Live device name {raw_name!r} is an ambiguous multi-edition family name "
                f"({', '.join(amb_cands)}); preserving raw live properties without guessing."
            ),
        }

    # Filter strictly by laptop vs desktop/server segment
    if name_candidates:
        seg_filtered: list[str] = []
        for cid in name_candidates:
            p = CHIP_PROFILES[cid]
            cand_is_laptop = p.segment in ("laptop_geforce", "laptop_workstation")
            if live_is_laptop == cand_is_laptop:
                seg_filtered.append(cid)
        name_candidates = seg_filtered

    if not name_candidates:
        if live_base_arch is not None and live_base_arch not in BASE_ARCHS:
            unlisted_reason = (
                f"Live device {raw_name!r} ({live_base_arch}) is outside cuda-xray v0.1.0 supported "
                f"architectures (sm_86, sm_89, sm_120/120a, sm_121/121a only); "
                f"preserving generic live properties without projecting specs."
            )
        else:
            unlisted_reason = (
                f"Live device {raw_name!r} does not match any curated SKU name; "
                f"preserving generic live properties without forcing a nearest profile."
            )
        return {
            "status": "unlisted",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": [],
            "evidence_used": evidence_used,
            "conflicts": [],
            "reason": unlisted_reason,
        }

    # Filter candidates strictly against every present live property
    surviving: list[ChipProfile] = []
    conflicts: list[str] = []

    for cid in name_candidates:
        prof = CHIP_PROFILES[cid]
        cand_conflicts: list[str] = []

        if live_base_arch is not None and live_base_arch != prof.arch:
            cand_conflicts.append(f"{cid}: live arch {live_base_arch} != curated {prof.arch}")

        if live_vram_mib is not None and prof.memory_gb is not None:
            lo_mib, hi_mib = _vram_bounds_mib(prof)
            if not (lo_mib <= live_vram_mib <= hi_mib):
                cand_conflicts.append(
                    f"{cid}: live VRAM {live_vram_mib:.1f} MiB outside expected "
                    f"[{lo_mib:.1f}, {hi_mib:.1f}] MiB for {prof.memory_gb:g} GB"
                )

        if live_bus_bits is not None and prof.memory_bus_bits is not None and live_bus_bits != prof.memory_bus_bits:
            cand_conflicts.append(f"{cid}: live bus {live_bus_bits}-bit != curated {prof.memory_bus_bits}-bit")

        if live_mem_type is not None:
            prof_mt = _norm_mem_type(prof.memory_type)
            if prof_mt is not None and live_mem_type != prof_mt:
                cand_conflicts.append(f"{cid}: live memory_type {live_mem_type} != curated {prof_mt}")

        if live_sm_count is not None and prof.sm_count is not None and live_sm_count != prof.sm_count:
            cand_conflicts.append(f"{cid}: live sm_count {live_sm_count} != curated {prof.sm_count}")

        if live_l2_mib is not None and prof.l2_cache_mib is not None:
            tol = max(0.25, 0.02 * float(prof.l2_cache_mib))
            if abs(live_l2_mib - float(prof.l2_cache_mib)) > tol:
                cand_conflicts.append(
                    f"{cid}: live L2 {live_l2_mib:.2f} MiB != curated {prof.l2_cache_mib:g} MiB"
                )

        if cand_conflicts:
            conflicts.extend(cand_conflicts)
        else:
            surviving.append(prof)

    if not surviving:
        return {
            "status": "conflict",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": name_candidates,
            "evidence_used": evidence_used,
            "conflicts": conflicts,
            "reason": (
                f"Live device {raw_name!r} matched candidate SKU(s) {', '.join(name_candidates)} by name "
                f"but conflicted with live hardware properties; preserving raw live properties only."
            ),
        }

    if len(surviving) > 1:
        surv_ids = [p.chip_id for p in surviving]
        return {
            "status": "ambiguous",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": surv_ids,
            "evidence_used": evidence_used,
            "conflicts": conflicts,
            "reason": (
                f"Live device {raw_name!r} remains ambiguous across {', '.join(surv_ids)} "
                f"given available live properties ({', '.join(evidence_used)}); preserving raw live properties only."
            ),
        }

    # Single surviving candidate -- enforce conservative disambiguation policies!
    chosen = surviving[0]
    if len(name_candidates) > 1 and chosen.live_match_policy == "requires_edition":
        return {
            "status": "ambiguous",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": name_candidates,
            "evidence_used": evidence_used,
            "conflicts": conflicts,
            "reason": (
                f"Live device name {raw_name!r} is shared across multiple curated editions "
                f"({', '.join(name_candidates)}) and requires explicit edition evidence "
                f"(VRAM alone cannot disambiguate); preserving raw live properties only."
            ),
        }
    has_explicit_cap_token = bool(re.search(r"\b\d+\s*gb\b", norm_name))
    if chosen.live_match_policy == "requires_vram" and live_vram_mib is None and not has_explicit_cap_token:
        return {
            "status": "ambiguous",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": [chosen.chip_id],
            "evidence_used": evidence_used,
            "conflicts": [],
            "reason": (
                f"SKU {chosen.chip_id} requires live VRAM verification to disambiguate capacity variants, "
                f"but no live VRAM was reported."
            ),
        }
    if chosen.live_match_policy == "requires_memory_type" and live_mem_type is None:
        return {
            "status": "ambiguous",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": [chosen.chip_id],
            "evidence_used": evidence_used,
            "conflicts": [],
            "reason": (
                f"SKU {chosen.chip_id} requires live memory_type verification to disambiguate memory-type variants, "
                f"but no live memory_type was reported."
            ),
        }
    if chosen.live_match_policy == "requires_sm_and_vram" and (live_vram_mib is None and live_sm_count is None):
        return {
            "status": "ambiguous",
            "matched": False,
            "analysis_supported": False,
            "chip_id": None,
            "display_name": None,
            "support_tier": None,
            "candidate_chip_ids": [chosen.chip_id],
            "evidence_used": evidence_used,
            "conflicts": [],
            "reason": (
                f"SKU {chosen.chip_id} requires live VRAM or SM-count confirmation to distinguish DGX Spark "
                f"from OEM/partner variants; preserving raw live properties only."
            ),
        }

    return {
        "status": "matched",
        "matched": True,
        "analysis_supported": chosen.analysis_supported,
        "chip_id": chosen.chip_id,
        "display_name": chosen.display_name,
        "support_tier": chosen.support_tier,
        "candidate_chip_ids": [chosen.chip_id],
        "evidence_used": evidence_used,
        "conflicts": [],
        "reason": (
            f"Conservatively matched live device {raw_name!r} to curated SKU {chosen.chip_id} "
            f"({chosen.support_tier}) using {', '.join(evidence_used)}."
        ),
    }


# --------------------------------------------------------------------------- Exact `cuda_occupancy.h` Math

def _blocks_by_registers(spec: ArchSpec, registers: int, warps_per_block: int) -> int:
    if registers <= 0:
        return spec.max_blocks_per_sm
    if registers > spec.max_regs_per_thread:
        return 0
    unit = spec.reg_alloc_unit_per_warp
    regs_per_warp = ((int(registers) * spec.warp_size + unit - 1) // unit) * unit
    if regs_per_warp * warps_per_block > spec.max_regs_per_block:
        return 0
    regs_per_subp = spec.regs_per_sm // spec.sm_subpartitions
    warps_per_subp = regs_per_subp // regs_per_warp
    max_warps_from_regs = warps_per_subp * spec.sm_subpartitions
    return max_warps_from_regs // warps_per_block


def _allocated_smem_per_block(spec: ArchSpec, static_smem_bytes: int, dynamic_smem_bytes: int) -> int:
    """Match cuda_occupancy.h:1414-1416: roundUp(static + reserved + dynamic, 128)."""
    total_with_reserved = int(static_smem_bytes) + spec.reserved_smem_per_block_bytes + int(dynamic_smem_bytes)
    unit = spec.smem_alloc_unit_bytes
    return ((total_with_reserved + unit - 1) // unit) * unit


def _blocks_by_smem(
    spec: ArchSpec,
    static_smem_bytes: int,
    dynamic_smem_bytes: int,
    *,
    allow_opt_in: bool = True,
) -> tuple[int, int, bool, bool]:
    """Return `(blocks_by_smem, allocated_smem_per_block, static_exceeded, total_exceeded)`."""
    static_exceeded = int(static_smem_bytes) > spec.default_static_smem_bytes
    max_user_smem = spec.max_smem_per_block_bytes if allow_opt_in else spec.default_static_smem_bytes
    user_total = int(static_smem_bytes) + int(dynamic_smem_bytes)
    alloc = _allocated_smem_per_block(spec, static_smem_bytes, dynamic_smem_bytes)
    total_exceeded = (user_total > max_user_smem) or (alloc > spec.smem_per_sm_bytes)
    if static_exceeded or total_exceeded:
        return 0, alloc, static_exceeded, total_exceeded
    return spec.smem_per_sm_bytes // alloc, alloc, False, False


def _blocks_by_barriers(spec: ArchSpec, barriers: int) -> int:
    """Match cuda_occupancy.h:1652-1663 & 1840: barrier-limited CTAs/SM for CC >= 9."""
    b = max(0, int(barriers))
    if b > spec.max_barriers_per_block:
        return 0
    if spec.barriers_limit_occupancy and b > 0:
        return spec.barriers_per_sm // b
    return spec.max_blocks_per_sm


def compute_occupancy(
    arch: str,
    *,
    registers: int,
    smem_bytes: int = 0,
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
    barriers: int = 0,
    allow_opt_in_smem: bool = True,
) -> dict[str, Any]:
    """Compute exact `cuda_occupancy.h`-aligned theoretical occupancy and exact register/SMEM cliffs.

    Accounts for:
      - Warp register allocation granularity (256 regs/warp across 4 SMSPs) & max_regs_per_block
      - Runtime SMEM reservation (1024 B/CTA) + 128 B allocation granularity + 48 KiB static vs 99 KiB opt-in limits
      - Block barrier occupancy cap on CC >= 9 (`sm_120`/`sm_121`: 24 barriers/SM)
      - Max warps/SM (48) & max blocks/SM (16 on sm_86, 24 on sm_89/120/121)
      - Strict `valid_launch` (requires active_blocks_per_sm >= 1 and all resource bounds satisfied)
    """
    spec = get_arch_spec(arch)
    regs = max(0, int(registers))
    static_smem = max(0, int(smem_bytes))
    dyn_smem = max(0, int(dynamic_smem_bytes))
    user_smem = static_smem + dyn_smem
    threads = int(block_threads)
    n_barriers = max(0, int(barriers))

    if threads <= 0 or threads > spec.max_threads_per_block:
        return {
            "arch": normalize_arch(arch),
            "base_arch": spec.arch,
            "valid_launch": False,
            "error": f"block_threads={threads} out of valid launch range [1, {spec.max_threads_per_block}]",
            "theoretical_occupancy_pct": 0.0,
            "active_blocks_per_sm": 0,
            "active_warps_per_sm": 0,
            "max_warps_per_sm": spec.max_warps_per_sm,
        }

    warps_per_block = (threads + spec.warp_size - 1) // spec.warp_size
    blocks_by_warps = spec.max_warps_per_sm // warps_per_block
    blocks_by_regs = _blocks_by_registers(spec, regs, warps_per_block)
    blocks_by_smem, allocated_smem, static_smem_exceeded, smem_exceeded = _blocks_by_smem(
        spec, static_smem, dyn_smem, allow_opt_in=allow_opt_in_smem
    )
    blocks_by_barriers = _blocks_by_barriers(spec, n_barriers)
    blocks_by_max = spec.max_blocks_per_sm

    active_blocks = max(0, min(blocks_by_max, blocks_by_warps, blocks_by_regs, blocks_by_smem, blocks_by_barriers))
    active_warps = active_blocks * warps_per_block
    occ_pct = round(100.0 * active_warps / float(spec.max_warps_per_sm), 2)

    limits = {
        "registers": blocks_by_regs,
        "smem": blocks_by_smem,
        "warps": blocks_by_warps,
        "barriers": blocks_by_barriers,
        "max_blocks": blocks_by_max,
    }
    limiting_factors = [k for k, v in limits.items() if v == active_blocks]

    unit_r = spec.reg_alloc_unit_per_warp
    regs_per_warp_alloc = ((regs * spec.warp_size + unit_r - 1) // unit_r) * unit_r if regs > 0 else 0
    effective_regs_per_thread = regs_per_warp_alloc // spec.warp_size if regs > 0 else 0

    invalid_reasons: list[str] = []
    if regs > spec.max_regs_per_thread:
        invalid_reasons.append(f"registers={regs} > max_regs_per_thread={spec.max_regs_per_thread}")
    if regs_per_warp_alloc * warps_per_block > spec.max_regs_per_block:
        invalid_reasons.append(
            f"regs_per_block={regs_per_warp_alloc * warps_per_block} > max_regs_per_block={spec.max_regs_per_block}"
        )
    if static_smem_exceeded:
        invalid_reasons.append(
            f"static_smem_bytes={static_smem} > default_static_smem_bytes={spec.default_static_smem_bytes}"
        )
    if smem_exceeded:
        invalid_reasons.append(
            f"user_smem_bytes={user_smem} (allocated={allocated_smem}B incl. {spec.reserved_smem_per_block_bytes}B reserved) "
            f"exceeds per-block limit"
        )
    if n_barriers > spec.max_barriers_per_block:
        invalid_reasons.append(f"barriers={n_barriers} > max_barriers_per_block={spec.max_barriers_per_block}")
    if active_blocks == 0 and not invalid_reasons:
        invalid_reasons.append("active_blocks_per_sm == 0")

    valid_launch = len(invalid_reasons) == 0 and active_blocks > 0

    # Exact next register cliff (fewest regs to save to increase blocks_by_regs)
    other_caps_no_regs = {
        "smem": blocks_by_smem,
        "warps": blocks_by_warps,
        "barriers": blocks_by_barriers,
        "max_blocks": blocks_by_max,
    }
    max_possible_without_regs = min(other_caps_no_regs.values())
    if regs > 0:
        found_r: int | None = None
        for r in range(min(regs - 1, spec.max_regs_per_thread), 0, -1):
            if _blocks_by_registers(spec, r, warps_per_block) > blocks_by_regs:
                found_r = r
                break
        if found_r is not None:
            new_b_regs = _blocks_by_registers(spec, found_r, warps_per_block)
            new_active = min(max_possible_without_regs, new_b_regs)
            other_blockers = [k for k, v in other_caps_no_regs.items() if v < new_b_regs and v <= active_blocks]
            next_reg_cliff = {
                "target_registers": found_r,
                "registers_to_save": regs - found_r,
                "blocks_by_regs_after": new_b_regs,
                "net_active_blocks_after": new_active,
                "net_occupancy_after_pct": round(100.0 * (new_active * warps_per_block) / float(spec.max_warps_per_sm), 2),
                "occupancy_gain_pct": round(100.0 * ((new_active - active_blocks) * warps_per_block) / float(spec.max_warps_per_sm), 2),
                "other_constraints_blocking": other_blockers,
                "note": (
                    f"Cutting regs {regs}->{found_r} (-{regs - found_r}) raises reg-limited blocks {blocks_by_regs}->{new_b_regs}"
                    + (f", BUT net occupancy is capped at {new_active} blocks/SM by {', '.join(other_blockers)}."
                       if other_blockers else f", raising occupancy {occ_pct}%->{round(100.0 * new_active * warps_per_block / spec.max_warps_per_sm, 2)}%.")
                ),
            }
        else:
            next_reg_cliff = {
                "target_registers": None,
                "registers_to_save": 0,
                "blocks_by_regs_after": blocks_by_regs,
                "net_active_blocks_after": active_blocks,
                "net_occupancy_after_pct": occ_pct,
                "occupancy_gain_pct": 0.0,
                "other_constraints_blocking": [k for k in limiting_factors if k != "registers"],
                "note": "Registers are already at or below the highest-occupancy register tier.",
            }
        drop_r: int | None = None
        for r in range(regs + 1, spec.max_regs_per_thread + 1):
            if _blocks_by_registers(spec, r, warps_per_block) < blocks_by_regs:
                drop_r = r
                break
        reg_headroom = (drop_r - 1 - regs) if drop_r is not None else (spec.max_regs_per_thread - regs)
    else:
        next_reg_cliff = {
            "target_registers": None,
            "registers_to_save": 0,
            "blocks_by_regs_after": blocks_by_regs,
            "net_active_blocks_after": active_blocks,
            "net_occupancy_after_pct": occ_pct,
            "occupancy_gain_pct": 0.0,
            "other_constraints_blocking": limiting_factors,
            "note": "Zero registers reported.",
        }
        drop_r = None
        reg_headroom = None

    # Exact next user SMEM byte cliff (accounting for 1024 B runtime reservation + 128 B alignment!)
    other_caps_no_smem = {
        "registers": blocks_by_regs,
        "warps": blocks_by_warps,
        "barriers": blocks_by_barriers,
        "max_blocks": blocks_by_max,
    }
    max_possible_without_smem = min(other_caps_no_smem.values())
    target_b = blocks_by_smem + 1
    if user_smem > 0 and target_b <= spec.max_blocks_per_sm:
        max_alloc_for_target = (spec.smem_per_sm_bytes // target_b // spec.smem_alloc_unit_bytes) * spec.smem_alloc_unit_bytes
        max_user_for_target = min(
            max_alloc_for_target - spec.reserved_smem_per_block_bytes,
            spec.max_smem_per_block_bytes if allow_opt_in_smem else spec.default_static_smem_bytes,
        )
        if max_user_for_target >= 0 and max_user_for_target < user_smem:
            new_b_smem, _, _, _ = _blocks_by_smem(spec, 0, max_user_for_target, allow_opt_in=allow_opt_in_smem)
            new_active = min(max_possible_without_smem, new_b_smem)
            other_blockers = [k for k, v in other_caps_no_smem.items() if v < new_b_smem and v <= active_blocks]
            next_smem_cliff = {
                "target_smem_bytes": max_user_for_target,
                "bytes_to_save": user_smem - max_user_for_target,
                "blocks_by_smem_after": new_b_smem,
                "net_active_blocks_after": new_active,
                "net_occupancy_after_pct": round(100.0 * (new_active * warps_per_block) / float(spec.max_warps_per_sm), 2),
                "occupancy_gain_pct": round(100.0 * ((new_active - active_blocks) * warps_per_block) / float(spec.max_warps_per_sm), 2),
                "other_constraints_blocking": other_blockers,
                "note": (
                    f"Cutting user SMEM {user_smem}B->{max_user_for_target}B (-{user_smem - max_user_for_target}B, "
                    f"incl. {spec.reserved_smem_per_block_bytes}B reserved & 128B gran) raises smem-limited blocks {blocks_by_smem}->{new_b_smem}"
                    + (f", BUT net occupancy is capped at {new_active} blocks/SM by {', '.join(other_blockers)}."
                       if other_blockers else f", raising occupancy {occ_pct}%->{round(100.0 * new_active * warps_per_block / spec.max_warps_per_sm, 2)}%.")
                ),
            }
        else:
            next_smem_cliff = {
                "target_smem_bytes": None,
                "bytes_to_save": 0,
                "blocks_by_smem_after": blocks_by_smem,
                "net_active_blocks_after": active_blocks,
                "net_occupancy_after_pct": occ_pct,
                "occupancy_gain_pct": 0.0,
                "other_constraints_blocking": [k for k in limiting_factors if k != "smem"],
                "note": "SMEM already supports max_blocks_per_sm.",
            }
    else:
        next_smem_cliff = {
            "target_smem_bytes": None,
            "bytes_to_save": 0,
            "blocks_by_smem_after": blocks_by_smem,
            "net_active_blocks_after": active_blocks,
            "net_occupancy_after_pct": occ_pct,
            "occupancy_gain_pct": 0.0,
            "other_constraints_blocking": [k for k in limiting_factors if k != "smem"],
            "note": "0 B user SMEM or already at max_blocks_per_sm.",
        }

    # Downward SMEM cliff (exact max user SMEM bytes before dropping below current blocks_by_smem)
    if blocks_by_smem > 0:
        eff_blocks = min(blocks_by_smem, spec.max_blocks_per_sm)
        max_alloc_stay = (spec.smem_per_sm_bytes // eff_blocks // spec.smem_alloc_unit_bytes) * spec.smem_alloc_unit_bytes
        max_user_stay = min(
            max_alloc_stay - spec.reserved_smem_per_block_bytes,
            spec.max_smem_per_block_bytes if allow_opt_in_smem else spec.default_static_smem_bytes,
        )
        smem_headroom = max(0, max_user_stay - user_smem)
        smem_drop_at = max_user_stay + 1
    else:
        smem_headroom = 0
        smem_drop_at = user_smem

    return {
        "arch": normalize_arch(arch),
        "base_arch": spec.arch,
        "valid_launch": valid_launch,
        "invalid_reasons": invalid_reasons,
        "block_threads": threads,
        "warps_per_block": warps_per_block,
        "registers_per_thread": regs,
        "effective_registers_per_thread": effective_regs_per_thread,
        "regs_per_warp_allocated": regs_per_warp_alloc,
        "reg_alloc_unit_per_warp": spec.reg_alloc_unit_per_warp,
        "sm_subpartitions": spec.sm_subpartitions,
        "static_smem_bytes": static_smem,
        "dynamic_smem_bytes": dyn_smem,
        "total_smem_bytes": user_smem,
        "reserved_smem_per_block_bytes": spec.reserved_smem_per_block_bytes,
        "allocated_smem_per_block_bytes": allocated_smem,
        "aligned_smem_bytes": allocated_smem,
        "smem_alloc_unit_bytes": spec.smem_alloc_unit_bytes,
        "smem_requires_opt_in": user_smem > spec.default_static_smem_bytes,
        "static_smem_exceeds_default": static_smem_exceeded,
        "smem_exceeds_limit": smem_exceeded or static_smem_exceeded,
        "barriers": n_barriers,
        "barriers_limit_occupancy": spec.barriers_limit_occupancy,
        "blocks_by_warps": blocks_by_warps,
        "blocks_by_regs": blocks_by_regs,
        "blocks_by_smem": blocks_by_smem,
        "blocks_by_barriers": blocks_by_barriers,
        "max_blocks_per_sm": spec.max_blocks_per_sm,
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "max_warps_per_sm": spec.max_warps_per_sm,
        "theoretical_occupancy_pct": occ_pct,
        "limiting_factors": limiting_factors,
        "next_register_cliff": next_reg_cliff,
        "register_drop_cliff": {
            "drop_at_registers": drop_r,
            "headroom_registers": reg_headroom,
        },
        "next_smem_cliff": next_smem_cliff,
        "smem_drop_cliff": {
            "drop_at_bytes": smem_drop_at,
            "headroom_bytes": smem_headroom,
        },
    }


# --------------------------------------------------------------------------- Separate Live Device Query

def _default_subproc(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def parse_nvidia_smi_csv(
    text: str,
    *,
    max_columns: int = 9,
    expected_columns: int | None = None,
) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output.

    Enforces schema width (5..``max_columns`` or exact ``expected_columns``), rejects shifted/excess
    columns and non-decimal numeric literals (such as ``32_768``), distinguishes documented NVML
    unavailable markers (``N/A``, ``[N/A]``, ``[Not Supported]``, ``[Unknown Error]``) from
    malformed/empty fields, never invents GPU ordinals, and retains ``raw_row`` and
    ``parse_errors`` for diagnostics.
    """
    devices: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        cols = [c.strip() for c in s.split(",")]
        parse_errors: list[str] = []
        width_bad = (
            (expected_columns is not None and len(cols) != expected_columns)
            or len(cols) < 5
            or len(cols) > max_columns
        )
        if width_bad:
            exp_desc = str(expected_columns) if expected_columns is not None else f"5..{max_columns}"
            devices.append({
                "index": None,
                "name": cols[1] if len(cols) > 1 and cols[1] else None,
                "compute_capability": cols[2] if len(cols) > 2 and cols[2] else None,
                "sm_arch": None,
                "driver_version": cols[3] if len(cols) > 3 and cols[3] else None,
                "memory_total_mib": None,
                "clock_sm_mhz": None,
                "clock_mem_mhz": None,
                "power_draw_w": None,
                "temperature_c": None,
                "raw_row": s,
                "parse_errors": [f"expected {exp_desc} CSV columns, got {len(cols)}"],
            })
            continue

        # 0: GPU ordinal index (strict non-negative integer; never invent len(devices)!)
        raw_idx = cols[0]
        parsed_idx: int | None = None
        if re.fullmatch(r"\d+", raw_idx):
            parsed_idx = int(raw_idx)
        else:
            parse_errors.append(f"invalid GPU ordinal index={raw_idx!r}")

        # 1: GPU product name
        raw_name = cols[1]
        parsed_name: str | None = None
        if raw_name and raw_name.lower() not in _SMI_UNAVAILABLE_MARKERS:
            parsed_name = raw_name
        else:
            parse_errors.append(f"missing or unavailable GPU name={raw_name!r}")

        # 2: compute capability (strict single minor digit X.Y, or documented unavailable)
        raw_cc = cols[2]
        parsed_cc: str | None = None
        sm_arch: str | None = None
        if raw_cc.lower() in _SMI_UNAVAILABLE_MARKERS:
            parsed_cc = None
        elif not raw_cc:
            parse_errors.append("malformed empty compute_capability")
        else:
            m_cc = re.fullmatch(r"(\d+)\.(\d)", raw_cc)
            if m_cc:
                parsed_cc = raw_cc
                sm_arch = f"sm_{m_cc.group(1)}{m_cc.group(2)}"
            else:
                parsed_cc = raw_cc
                parse_errors.append(f"malformed compute_capability={raw_cc!r}")

        # 3: driver version
        raw_drv = cols[3]
        if raw_drv.lower() in _SMI_UNAVAILABLE_MARKERS:
            parsed_drv = None
        elif not raw_drv:
            parsed_drv = None
            parse_errors.append("malformed empty driver_version")
        else:
            parsed_drv = raw_drv

        def _parse_num(idx: int, field_name: str, *, require_positive: bool = False, require_non_negative: bool = False) -> float | None:
            if idx >= len(cols):
                return None
            v = cols[idx]
            if v.lower() in _SMI_UNAVAILABLE_MARKERS:
                return None
            if not v:
                parse_errors.append(f"malformed empty {field_name}")
                return None
            if not _STRICT_NUM_RE.fullmatch(v):
                parse_errors.append(f"malformed {field_name}={v!r}")
                return None
            try:
                val = float(v)
            except (ValueError, OverflowError):
                parse_errors.append(f"malformed {field_name}={v!r}")
                return None
            if not math.isfinite(val):
                parse_errors.append(f"non-finite {field_name}={v!r}")
                return None
            if require_positive and val <= 0:
                parse_errors.append(f"non-positive {field_name}={v!r}")
                return None
            if require_non_negative and val < 0:
                parse_errors.append(f"negative {field_name}={v!r}")
                return None
            return val

        devices.append({
            "index": parsed_idx,
            "name": parsed_name,
            "compute_capability": parsed_cc,
            "sm_arch": sm_arch,
            "driver_version": parsed_drv,
            "memory_total_mib": _parse_num(4, "memory_total_mib", require_positive=True),
            "clock_sm_mhz": _parse_num(5, "clock_sm_mhz", require_non_negative=True),
            "clock_mem_mhz": _parse_num(6, "clock_mem_mhz", require_non_negative=True),
            "power_draw_w": _parse_num(7, "power_draw_w", require_non_negative=True),
            "temperature_c": _parse_num(8, "temperature_c"),
            "raw_row": s,
            "parse_errors": parse_errors,
        })
    return devices


def query_live_devices(
    *,
    enable_live: bool = False,
    nvidia_smi_path: str | None = None,
    cuda_query_cmd: Sequence[str] | None = None,
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Query live `nvidia-smi` and optional CUDA runtime device query, strictly separated from curated specs."""
    if not enable_live:
        return {
            "queried": False,
            "source": "live_query",
            "reason": "offline mode (pass --live to query nvidia-smi / CUDA device properties)",
            "nvidia_smi": {"available": False, "devices": []},
            "cuda_query": {"available": False, "devices": []},
        }

    run_fn = runner or _default_subproc
    smi_bin = nvidia_smi_path or shutil.which("nvidia-smi")
    smi_block: dict[str, Any] = {
        "available": False,
        "command": None,
        "devices": [],
        "invalid_devices": [],
        "error": None,
    }
    if smi_bin:
        cmd = [
            smi_bin,
            "--query-gpu=index,name,compute_cap,driver_version,memory.total,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        smi_block["command"] = cmd
        rc, stdout, stderr = run_fn(cmd)
        if rc == 0:
            devs = parse_nvidia_smi_csv(stdout, max_columns=9)
            if devs:
                valid_smi: list[dict[str, Any]] = []
                invalid_smi: list[dict[str, Any]] = []
                smi_bad_reasons: list[str] = []
                for row_idx, dev in enumerate(devs):
                    row = dict(dev)
                    row["profile_resolution"] = resolve_live_device_profile(row)
                    if row.get("parse_errors"):
                        row["analysis_supported"] = False
                        invalid_smi.append(row)
                        smi_bad_reasons.append(
                            f"row[{row_idx}]: {'; '.join(row['parse_errors'])}"
                        )
                    else:
                        live_base, arch_err = _extract_live_base_arch(row)
                        row["analysis_supported"] = (
                            arch_err is None
                            and live_base in BASE_ARCHS
                            and row["profile_resolution"]["status"] != "conflict"
                        )
                        valid_smi.append(row)
                if valid_smi and not invalid_smi:
                    smi_block["available"] = True
                    smi_block["devices"] = valid_smi
                else:
                    smi_block["invalid_devices"] = invalid_smi
                    smi_block["error"] = (
                        "nvidia-smi returned malformed device record(s): "
                        + "; ".join(smi_bad_reasons)
                    )
            else:
                smi_block["error"] = "nvidia-smi returned no parseable GPU rows"
        else:
            smi_block["error"] = (stderr or stdout).strip() or f"nvidia-smi exited with code {rc}"
    else:
        smi_block["error"] = "nvidia-smi not found on PATH"

    cuda_block: dict[str, Any] = {
        "available": False,
        "command": None,
        "devices": [],
        "invalid_devices": [],
        "error": None,
    }
    resolved_cuda_query_cmd = list(cuda_query_cmd) if cuda_query_cmd else None
    if resolved_cuda_query_cmd is None:
        # Unified-memory GPUs (e.g. GB10) can report memory.total as [N/A] in nvidia-smi,
        # where CUDA Runtime total_global_mem_bytes still provides capacity evidence.
        # Use a prebuilt helper on PATH without invoking nvcc implicitly.
        auto_runner = shutil.which("cuda_xray_runner")
        if auto_runner:
            resolved_cuda_query_cmd = [auto_runner, "--device-info"]
    if resolved_cuda_query_cmd:
        cmd = list(resolved_cuda_query_cmd)
        cuda_block["command"] = cmd
        rc, stdout, stderr = run_fn(cmd)
        if rc == 0:
            try:
                parsed = json.loads(stdout)
                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    cuda_block["error"] = str(parsed.get("error") or parsed.get("cuda_error") or "CUDA query helper reported ok=false")
                else:
                    devs = parsed.get("devices") if isinstance(parsed, dict) else parsed
                    valid_devs: list[dict[str, Any]] = []
                    invalid_devs: list[dict[str, Any]] = []
                    bad_reasons: list[str] = []
                    if isinstance(devs, list) and devs:
                        for d_idx, d in enumerate(devs):
                            if not isinstance(d, dict):
                                err = f"devices[{d_idx}] is not an object"
                                bad_reasons.append(err)
                                invalid_devs.append({"raw_device": d, "analysis_supported": False, "errors": [err]})
                                continue
                            d_errors: list[str] = []
                            d_name = d.get("name")
                            d_sm = d.get("sm_arch")
                            d_idx_val = d.get("index")
                            d_l2 = d.get("l2_cache_bytes")
                            if (
                                not isinstance(d_name, str)
                                or not d_name.strip()
                                or d_name.strip().lower() in _SMI_UNAVAILABLE_MARKERS
                            ):
                                d_errors.append(f"devices[{d_idx}] missing or unavailable 'name' ({d_name!r})")
                            norm_d_sm: str | None = None
                            if not isinstance(d_sm, str) or not d_sm.strip():
                                d_errors.append(f"devices[{d_idx}] missing 'sm_arch'")
                            else:
                                try:
                                    norm_d_sm = _normalize_any_sm_arch(d_sm)
                                except ValueError as exc:
                                    d_errors.append(f"devices[{d_idx}] invalid sm_arch: {exc}")
                            if not _is_strict_nonneg_int(d_idx_val):
                                d_errors.append(f"devices[{d_idx}] missing valid non-negative integer 'index'")
                            if not _is_strict_pos_int(d_l2):
                                d_errors.append(f"devices[{d_idx}] missing positive integer 'l2_cache_bytes' ({d_l2!r})")

                            # Validate ALL supplied native/hardware fields and redundant aliases before matching
                            for nf_err in _validate_native_device_fields(d):
                                d_errors.append(f"devices[{d_idx}] {nf_err}")
                            live_base, arch_err = _extract_live_base_arch(d)
                            if arch_err:
                                d_errors.append(f"devices[{d_idx}] {arch_err}")
                            _, vram_err = _extract_live_vram_mib(d)
                            if vram_err:
                                d_errors.append(f"devices[{d_idx}] {vram_err}")
                            _, bus_err = _extract_live_pos_int_aliases(
                                d, ("memory_bus_bits", "memory_bus_width_bits"), "memory bus width"
                            )
                            if bus_err:
                                d_errors.append(f"devices[{d_idx}] {bus_err}")
                            _, sm_err = _extract_live_pos_int_aliases(
                                d, ("sm_count", "multi_processor_count"), "SM count"
                            )
                            if sm_err:
                                d_errors.append(f"devices[{d_idx}] {sm_err}")
                            _, l2_err = _extract_live_l2_mib(d)
                            if l2_err:
                                d_errors.append(f"devices[{d_idx}] {l2_err}")

                            if d_errors:
                                bad_reasons.extend(d_errors)
                                raw_diag = dict(d)
                                raw_diag["parse_errors"] = list(d_errors)
                                raw_diag["analysis_supported"] = False
                                raw_diag["profile_resolution"] = resolve_live_device_profile(raw_diag)
                                invalid_devs.append(raw_diag)
                                continue
                            assert norm_d_sm is not None
                            norm_dev = dict(d)
                            norm_dev["sm_arch"] = norm_d_sm
                            norm_dev["profile_resolution"] = resolve_live_device_profile(norm_dev)
                            norm_dev["analysis_supported"] = (
                                live_base in BASE_ARCHS
                                and norm_dev["profile_resolution"]["status"] != "conflict"
                            )
                            valid_devs.append(norm_dev)
                    if valid_devs and not bad_reasons:
                        cuda_block["available"] = True
                        cuda_block["devices"] = valid_devs
                    else:
                        cuda_block["invalid_devices"] = invalid_devs
                        cuda_block["error"] = (
                            "CUDA query helper returned invalid device records: " + "; ".join(bad_reasons)
                            if bad_reasons
                            else "CUDA query helper returned empty or invalid devices list"
                        )
            except ValueError as exc:
                cuda_block["error"] = f"invalid JSON from CUDA query helper: {exc}"
        else:
            cuda_block["error"] = (stderr or stdout).strip() or f"CUDA query helper exited with code {rc}"
    else:
        cuda_block["error"] = (
            "no CUDA runtime query binary configured (pass --cuda-query-bin <cuda_xray_runner>, "
            "or build src/cuda_xray/native/cuda_xray_runner.cu with "
            "'nvcc -O3 -arch=<sm_arch> src/cuda_xray/native/cuda_xray_runner.cu -o cuda_xray_runner' "
            "and put it on PATH; on unified-memory GPUs nvidia-smi may report VRAM [N/A] and "
            "the CUDA helper supplies total_global_mem_bytes)"
        )

    return {
        "queried": True,
        "source": "live_query",
        "nvidia_smi": smi_block,
        "cuda_query": cuda_block,
    }


BRIEF_MAX_BYTES = 5120

_BRIEF_FEATURED_SKUS: dict[str, tuple[str, ...]] = {
    "sm_86": ("rtx_3090_ti", "rtx_3090", "rtx_a6000", "a40"),
    "sm_89": ("rtx_4090", "rtx_6000_ada", "l40s", "rtx_4080_super"),
    "sm_120": ("rtx_5090", "rtx_pro_6000_blackwell_workstation", "rtx_pro_5000_blackwell_72gb", "rtx_5080"),
    "sm_121": ("gb10",),
}


def validate_chip_arch(
    chip: str | None,
    arch: str | None,
) -> tuple[ChipProfile | None, str | None]:
    """Validate and reconcile explicit ``chip`` and ``arch`` inputs fail-closed.

    - Resolves ``chip`` via ``resolve_chip_profile`` when provided.
    - Normalizes ``arch`` via ``normalize_arch`` when provided.
    - When BOTH are supplied, raises ``ValueError`` if ``chip_prof.arch != base_arch(arch)``
      (e.g., ``--chip rtx_4090 --arch sm_86`` raises ``ValueError`` instead of ignoring ``--arch``).
    - Returns ``(chip_profile, effective_norm_arch)`` where ``effective_norm_arch`` is the
      normalized explicit ``arch`` if supplied, else ``chip_prof.recommended_compile_arch``
      (or ``chip_prof.arch``) when ``chip`` is supplied, else ``None``.
    """
    prof = resolve_chip_profile(chip) if chip is not None else None
    norm_arch = normalize_arch(arch) if arch is not None else None
    if prof is not None and norm_arch is not None:
        req_base = base_arch(norm_arch)
        if prof.arch != req_base:
            raise ValueError(
                f"Conflicting --chip {chip!r} (resolved SKU {prof.chip_id!r}, arch={prof.arch}) "
                f"and --arch {arch!r} (normalized {norm_arch!r}, base={req_base!r}): "
                f"chip architecture {prof.arch} does not match requested {norm_arch}."
            )
    eff_arch = (
        norm_arch
        if norm_arch is not None
        else ((prof.recommended_compile_arch or prof.arch) if prof is not None else None)
    )
    return prof, eff_arch


def _format_sku_brief_line(prof: ChipProfile) -> str:
    """Render a compact single-line summary for a ChipProfile."""
    vram = f"{prof.memory_gb:g}GB" if prof.memory_gb is not None else "?GB"
    bw = f"{prof.peak_dram_bw_gbs:g}GB/s" if prof.peak_dram_bw_gbs is not None else "?GB/s"
    sm = f"{prof.sm_count}SM" if prof.sm_count is not None else "?SM"
    return f"{prof.chip_id} ({prof.display_name}): {vram}, {bw}, {sm}"


def _arch_brief_header(spec: ArchSpec) -> dict[str, Any]:
    return {
        "arch": spec.arch,
        "family": spec.family,
        "compute_capability": spec.compute_capability,
        "max_warps_per_sm": spec.max_warps_per_sm,
        "max_blocks_per_sm": spec.max_blocks_per_sm,
        "regs_per_sm": spec.regs_per_sm,
        "smem_per_sm_bytes": spec.smem_per_sm_bytes,
        "has_tma": spec.has_tma,
        "has_pdl": spec.has_pdl,
        "has_native_fp8_mma": spec.has_native_fp8_mma,
        "has_native_nvfp4_mma": spec.has_native_nvfp4_mma,
    }


def format_chip_brief(
    chip: str | ChipProfile,
    *,
    arch: str | None = None,
) -> dict[str, Any]:
    """Return a compact (<1 KB) agent-safe summary dict for a single curated GPU SKU."""
    prof = chip if isinstance(chip, ChipProfile) else resolve_chip_profile(chip)
    eff_arch: str | None = None
    if arch is not None:
        norm_a = normalize_arch(arch)
        if prof.arch != base_arch(norm_a):
            raise ValueError(
                f"Conflicting chip {prof.chip_id!r} (arch={prof.arch}) and arch {arch!r} (base={base_arch(norm_a)})."
            )
        eff_arch = norm_a
    spec = ARCH_SPECS[prof.arch]
    out: dict[str, Any] = {
        "source": "curated_reference",
        "brief": True,
        "chip": {
            "chip_id": prof.chip_id,
            "display_name": prof.display_name,
            "arch": prof.arch,
            "recommended_compile_arch": prof.recommended_compile_arch,
            "segment": prof.segment,
            "sm_count": prof.sm_count,
            "cuda_cores": prof.cuda_cores,
            "memory_gb": prof.memory_gb,
            "memory_type": prof.memory_type,
            "peak_dram_bw_gbs": prof.peak_dram_bw_gbs,
            "l2_cache_mib": prof.l2_cache_mib,
            "tdp_watts": prof.tdp_watts,
            "unified_memory": prof.unified_memory,
        },
        "architecture": _arch_brief_header(spec),
        "full_detail_hint": "Pass --full for provenance URLs, hardware limits, and full ISA notes.",
    }
    if eff_arch is not None:
        out["requested_arch"] = eff_arch
    return out


def format_arch_brief(arch: str) -> dict[str, Any]:
    """Return a compact (<5 KB) agent-safe summary dict for all curated SKUs on one SM architecture."""
    norm = normalize_arch(arch)
    spec = get_arch_spec(norm)
    matching = [p for p in CHIP_PROFILES.values() if p.arch == spec.arch]
    return {
        "source": "curated_reference",
        "brief": True,
        "requested_arch": norm,
        "architecture": _arch_brief_header(spec),
        "sku_count": len(matching),
        "chips": [_format_sku_brief_line(p) for p in matching],
        "full_detail_hint": "Pass --chip <sku_id> for full SKU specs or --full for complete catalog JSON.",
    }


def format_chip_list_brief() -> dict[str, Any]:
    """Return a compact (<5 KB) agent-safe summary dict across all supported architectures and SKUs."""
    archs_out: dict[str, Any] = {}
    for base_a, spec in ARCH_SPECS.items():
        matching = [p for p in CHIP_PROFILES.values() if p.arch == base_a]
        featured = [
            _format_sku_brief_line(CHIP_PROFILES[cid])
            for cid in _BRIEF_FEATURED_SKUS.get(base_a, ())
            if cid in CHIP_PROFILES
        ]
        archs_out[base_a] = {
            "family": spec.family,
            "cc": spec.compute_capability,
            "sku_count": len(matching),
            "features": {
                "fp8_mma": spec.has_native_fp8_mma,
                "nvfp4_mma": spec.has_native_nvfp4_mma,
                "tma": spec.has_tma,
                "pdl": spec.has_pdl,
            },
            "featured_skus": featured,
            "all_sku_ids": ", ".join(p.chip_id for p in matching),
        }
    return {
        "source": "curated_reference",
        "brief": True,
        "supported_compile_targets": list(TARGET_ARCHS),
        "total_skus": len(CHIP_PROFILES),
        "architectures": archs_out,
        "full_detail_hint": (
            "Pass --chip <sku_id> for one GPU, --arch <sm> --brief for per-arch summary, "
            "or --full for complete catalog JSON."
        ),
    }


def build_chip_info(
    *,
    chip: str | None = None,
    arch: str | None = None,
    list_all: bool = False,
    brief: bool = False,
    live: bool = False,
    nvidia_smi_path: str | None = None,
    cuda_query_cmd: Sequence[str] | None = None,
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Assemble structured `chip-info` report separating curated verified references from live queries."""
    resolved_prof, eff_arch = validate_chip_arch(chip, arch)

    live_info = query_live_devices(
        enable_live=live,
        nvidia_smi_path=nvidia_smi_path,
        cuda_query_cmd=cuda_query_cmd,
        runner=runner,
    )
    if list_all or (chip is None and arch is None):
        if brief:
            curated = format_chip_list_brief()
        else:
            curated = {
                "source": "curated_reference",
                "supported_compile_targets": list(TARGET_ARCHS),
                "catalog_summary": catalog_summary(),
                "architectures": {k: v.to_dict() for k, v in ARCH_SPECS.items()},
                "chips": {k: v.to_dict() for k, v in CHIP_PROFILES.items()},
                "documented_gaps": list(CATALOG_GAPS_AND_EXCLUSIONS),
            }
    elif chip is not None:
        assert resolved_prof is not None
        if brief:
            curated = format_chip_brief(resolved_prof, arch=arch)
        else:
            spec = ARCH_SPECS[resolved_prof.arch]
            curated = {
                "source": "curated_reference",
                "chip": resolved_prof.to_dict(),
                "architecture": spec.to_dict(),
            }
            if arch is not None and eff_arch is not None:
                curated["requested_arch"] = eff_arch
    else:
        assert eff_arch is not None
        if brief:
            curated = format_arch_brief(eff_arch)
        else:
            spec = get_arch_spec(eff_arch)
            matching_chips = [p.to_dict() for p in CHIP_PROFILES.values() if p.arch == spec.arch]
            curated = {
                "source": "curated_reference",
                "requested_arch": eff_arch,
                "architecture": spec.to_dict(),
                "matching_chips": matching_chips,
            }

    expected_base: str | None = None
    if resolved_prof is not None:
        expected_base = resolved_prof.arch
    elif eff_arch is not None:
        expected_base = base_arch(eff_arch)
    if live and expected_base is not None:
        mismatched: list[dict[str, Any]] = []
        observed_count = 0
        for src_key in ("cuda_query", "nvidia_smi"):
            blk = live_info.get(src_key) or {}
            if blk.get("available"):
                for d in blk.get("devices") or []:
                    live_base, arch_err = _extract_live_base_arch(d)
                    res = d.get("profile_resolution") or {}
                    if arch_err is not None:
                        observed_count += 1
                        mismatched.append({
                            "source": src_key,
                            "device": d.get("name"),
                            "sm_arch": d.get("sm_arch"),
                            "compute_capability": d.get("compute_capability"),
                            "reason": arch_err,
                        })
                    elif res.get("status") == "conflict":
                        observed_count += 1
                        c_list = res.get("conflicts") or [res.get("reason") or "live profile conflict"]
                        mismatched.append({
                            "source": src_key,
                            "device": d.get("name"),
                            "sm_arch": d.get("sm_arch"),
                            "compute_capability": d.get("compute_capability"),
                            "reason": "; ".join(str(x) for x in c_list),
                        })
                    elif live_base is not None:
                        observed_count += 1
                        if live_base != expected_base:
                            mismatched.append({
                                "source": src_key,
                                "device": d.get("name"),
                                "sm_arch": d.get("sm_arch"),
                                "compute_capability": d.get("compute_capability"),
                                "resolved_base_arch": live_base,
                            })
            for inv in blk.get("invalid_devices") or []:
                observed_count += 1
                inv_errs = inv.get("parse_errors") or inv.get("errors") or ["malformed live device record"]
                mismatched.append({
                    "source": src_key,
                    "device": inv.get("name") if isinstance(inv, dict) else None,
                    "sm_arch": inv.get("sm_arch") if isinstance(inv, dict) else None,
                    "compute_capability": inv.get("compute_capability") if isinstance(inv, dict) else None,
                    "reason": "; ".join(str(e) for e in inv_errs),
                })
        live_info["target_consistency"] = {
            "checked": observed_count > 0,
            "expected_base_arch": expected_base,
            "consistent": (observed_count > 0 and len(mismatched) == 0),
            "mismatched_devices": mismatched,
        }

    return {
        "schema": "cuda-xray-chip-info/1",
        "curated_reference": curated,
        "live_query": live_info,
    }


# ---------------------------------------------------------------------------
# SM Underfill & Dense BF16 Tensor Core Peak TFLOPS Helpers
# ---------------------------------------------------------------------------

SM_UNDERFILL_RATIO: float = 0.85

# Conservative dense (non-sparse) BF16/FP16 Tensor Core peak TFLOPS for common SKUs.
_CURATED_DENSE_BF16_TC_TFLOPS: dict[str, float] = {
    "rtx_pro_6000_blackwell_workstation": 503.8,
    "rtx_pro_6000_blackwell_max_q": 440.0,
    "rtx_pro_6000_blackwell_server": 503.8,
    "rtx_5090": 419.0,
    "rtx_5080": 225.0,
    "gb10": 125.0,
    "rtx_6000_ada": 364.2,
    "rtx_4090": 330.3,
    "rtx_4080_super": 208.0,
    "rtx_4080": 195.0,
    "rtx_3090_ti": 160.0,
    "rtx_3090": 142.0,
}

_DEFAULT_ARCH_SM_COUNTS: dict[str, int] = {
    "sm_120": 188,
    "sm_121": 48,
    "sm_89": 128,
    "sm_86": 82,
}

_DEFAULT_ARCH_BOOST_GHZ: dict[str, float] = {
    "sm_120": 2.50,
    "sm_121": 2.40,
    "sm_89": 2.50,
    "sm_86": 1.70,
}


def sm_underfill_threshold(sm_count: int) -> float:
    """Return the 0.85 * sm_count CTA threshold below which a heavy kernel underfills the GPU."""
    return float(max(1, int(sm_count))) * SM_UNDERFILL_RATIO


def resolve_chip_from_sqlite_gpu(gpu_name: str | None) -> ChipProfile | None:
    """Best-effort offline ChipProfile lookup from a Nsight Systems TARGET_INFO_GPU name."""
    if not gpu_name or not str(gpu_name).strip():
        return None
    try:
        return resolve_chip_profile(str(gpu_name).strip())
    except ValueError:
        return None


def estimate_peak_tc_bf16_tflops(
    *,
    chip: ChipProfile | None = None,
    arch: str | None = None,
    sm_count: int | None = None,
    clock_ghz: float | None = None,
) -> float | None:
    """Estimate dense BF16/FP16 Tensor Core peak TFLOPS for prefill TC SOL roofline checks.

    Uses curated SKU figures when available and otherwise derives a conservative estimate
    from SM count and boost clock (1024 dense BF16 TC FLOPs/cycle/SM).
    """
    if chip is not None and chip.chip_id in _CURATED_DENSE_BF16_TC_TFLOPS:
        return _CURATED_DENSE_BF16_TC_TFLOPS[chip.chip_id]
    eff_base: str | None = None
    if chip is not None:
        eff_base = chip.arch
    elif arch is not None:
        try:
            eff_base = base_arch(arch)
        except ValueError:
            eff_base = None
    eff_sm = sm_count
    if eff_sm is None and chip is not None:
        eff_sm = chip.sm_count
    if eff_sm is None and eff_base is not None:
        eff_sm = _DEFAULT_ARCH_SM_COUNTS.get(eff_base)
    if eff_sm is None or int(eff_sm) <= 0:
        return None
    eff_ghz = float(clock_ghz) if (clock_ghz is not None and float(clock_ghz) > 0.0) else (
        _DEFAULT_ARCH_BOOST_GHZ.get(eff_base or "", 2.40)
    )
    return round((int(eff_sm) * 1024.0 * eff_ghz) / 1000.0, 2)
