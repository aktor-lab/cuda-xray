"""Curated NVIDIA GPU architectural profiles, exact occupancy/cliff math, and separate live queries.

Curated reference specs are strictly separated from live `nvidia-smi` and CUDA runtime/driver
queries so offline analysis and tests never invoke a GPU or mix unverified live telemetry into
curated hardware ceilings.

Supported target SMs:
  - sm_86  (Ampere consumer/workstation: RTX 3090, RTX 3080)
  - sm_89  (Ada Lovelace: RTX 4090, RTX 4080, RTX 6000 Ada)
  - sm_120 / sm_120a (Blackwell consumer/workstation: RTX 5090, RTX PRO 6000 Blackwell,
                      RTX PRO 4500 Blackwell, RTX 5060 Ti)
  - sm_121 / sm_121a (Blackwell GB10 unified memory ~273 GB/s)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import re
import shutil
import subprocess
from typing import Any, Callable, Sequence

TARGET_ARCHS: tuple[str, ...] = ("sm_86", "sm_89", "sm_120", "sm_120a", "sm_121", "sm_121a")
BASE_ARCHS: tuple[str, ...] = ("sm_86", "sm_89", "sm_120", "sm_121")

RunnerFn = Callable[[list[str]], "tuple[int, str, str]"]


@dataclass(frozen=True)
class ArchSpec:
    arch: str                      # Canonical base arch: sm_86, sm_89, sm_120, sm_121
    family: str                    # Ampere, Ada Lovelace, Blackwell, Blackwell (GB10)
    compute_capability: str        # "8.6", "8.9", "12.0", "12.1"
    supports_arch_accel_suffix: bool
    warp_size: int
    sm_subpartitions: int          # Warp schedulers / register file sub-partitions per SM
    regs_per_sm: int
    max_regs_per_block: int
    max_regs_per_thread: int
    reg_alloc_unit_per_warp: int   # Register allocation granularity per warp (32-bit regs)
    warp_alloc_granularity: int    # Warps allocated per SM step (matches sub-partitions)
    max_warps_per_sm: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    max_threads_per_block: int
    smem_per_sm_bytes: int         # Max configurable SMEM per SM
    max_smem_per_block_bytes: int  # Opt-in max SMEM per block (cudaFuncAttributeMaxDynamicSharedMemorySize)
    default_static_smem_bytes: int # Default static SMEM limit without opt-in (48 KiB)
    smem_alloc_unit_bytes: int     # Shared memory allocation granularity per CTA (128 B)
    l1_smem_unified_bytes: int     # Total L1 + SMEM SRAM per SM
    max_barriers_per_block: int
    has_cp_async: bool
    has_tma: bool
    has_pdl: bool
    has_native_fp8_mma: bool
    has_native_nvfp4_mma: bool
    has_wgmma: bool
    has_tcgen05_tmem: bool
    isa_notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["isa_notes"] = list(self.isa_notes)
        return d


@dataclass(frozen=True)
class ChipProfile:
    chip_id: str
    display_name: str
    arch: str                      # sm_86, sm_89, sm_120, sm_121
    recommended_compile_arch: str  # sm_86, sm_89, sm_120a, sm_121a
    sm_count: int
    memory_gb: float
    memory_type: str
    unified_memory: bool
    peak_dram_bw_gbs: float
    l2_cache_mib: float
    default_l2_flush_mib: int      # Strictly > 128 MiB AND strictly > l2_cache_mib
    fp16_tensor_tflops_dense: float | None
    fp8_tensor_tflops_dense: float | None
    nvfp4_tensor_tflops_dense: float | None
    tdp_watts: int | None
    source: str = "curated_reference"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ARCH_SPECS: dict[str, ArchSpec] = {
    "sm_86": ArchSpec(
        arch="sm_86",
        family="Ampere",
        compute_capability="8.6",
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
        smem_per_sm_bytes=102400,      # 100 KiB
        max_smem_per_block_bytes=101376,  # 99 KiB opt-in
        default_static_smem_bytes=49152,  # 48 KiB
        smem_alloc_unit_bytes=128,
        l1_smem_unified_bytes=131072,  # 128 KiB
        max_barriers_per_block=16,
        has_cp_async=True,
        has_tma=False,
        has_pdl=False,
        has_native_fp8_mma=False,
        has_native_nvfp4_mma=False,
        has_wgmma=False,
        has_tcgen05_tmem=False,
        isa_notes=(
            "Ampere GA10x (sm_86): 48 warps/SM, 16 blocks/SM, 64K regs/SM (256-reg/warp gran, 4 SMSPs), 100 KiB SMEM/SM (99 KiB/block opt-in).",
            "Tensor Core: warp-level mma.sync (FP16/BF16/TF32/INT8/INT4). No native FP8 or NVFP4 Tensor Core MMA; dequantize to FP16/BF16 in registers.",
            "Async copy: cp.async (LDGSTS) supported; no TMA (cp.async.bulk), no PDL (griddepcontrol), no wgmma, no tcgen05/TMEM.",
        ),
    ),
    "sm_89": ArchSpec(
        arch="sm_89",
        family="Ada Lovelace",
        compute_capability="8.9",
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
        smem_per_sm_bytes=102400,      # 100 KiB
        max_smem_per_block_bytes=101376,  # 99 KiB opt-in
        default_static_smem_bytes=49152,  # 48 KiB
        smem_alloc_unit_bytes=128,
        l1_smem_unified_bytes=131072,  # 128 KiB
        max_barriers_per_block=16,
        has_cp_async=True,
        has_tma=False,
        has_pdl=False,
        has_native_fp8_mma=True,
        has_native_nvfp4_mma=False,
        has_wgmma=False,
        has_tcgen05_tmem=False,
        isa_notes=(
            "Ada Lovelace (sm_89): 48 warps/SM, 24 blocks/SM, 64K regs/SM, 100 KiB SMEM/SM (99 KiB/block opt-in), large L2 caches (up to 96 MiB).",
            "Native FP8 (e4m3/e5m2) Tensor Core MMA via mma.sync.aligned.m16n8k32 (QMMA). No native NVFP4 block-scaled MMA.",
            "Async copy: cp.async (LDGSTS) supported; no TMA (cp.async.bulk), no PDL (griddepcontrol), no wgmma, no tcgen05/TMEM.",
        ),
    ),
    "sm_120": ArchSpec(
        arch="sm_120",
        family="Blackwell",
        compute_capability="12.0",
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
        smem_per_sm_bytes=102400,      # 100 KiB
        max_smem_per_block_bytes=101376,  # 99 KiB opt-in (1 KiB system reserved)
        default_static_smem_bytes=49152,  # 48 KiB
        smem_alloc_unit_bytes=128,
        l1_smem_unified_bytes=131072,  # 128 KiB
        max_barriers_per_block=16,
        has_cp_async=True,
        has_tma=True,
        has_pdl=True,
        has_native_fp8_mma=True,
        has_native_nvfp4_mma=True,
        has_wgmma=False,
        has_tcgen05_tmem=False,
        isa_notes=(
            "Blackwell workstation/consumer (sm_120/sm_120a): 48 warps/SM, 24 blocks/SM, 64K regs/SM, 100 KiB SMEM/SM (99 KiB/block opt-in).",
            "Native FP8 (e4m3/e5m2) mma.sync k32 AND native NVFP4 (e2m1 block-scaled) mma.sync k64; architecture-accelerated block-scaled FP4/TMA PTX requires sm_120a.",
            "Supports TMA (cp.async.bulk) and PDL (griddepcontrol). Does NOT have Hopper wgmma or datacenter Blackwell (sm_100) tcgen05/TMEM.",
        ),
    ),
    "sm_121": ArchSpec(
        arch="sm_121",
        family="Blackwell (GB10)",
        compute_capability="12.1",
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
        smem_per_sm_bytes=102400,      # 100 KiB
        max_smem_per_block_bytes=101376,  # 99 KiB opt-in
        default_static_smem_bytes=49152,  # 48 KiB
        smem_alloc_unit_bytes=128,
        l1_smem_unified_bytes=131072,  # 128 KiB
        max_barriers_per_block=16,
        has_cp_async=True,
        has_tma=True,
        has_pdl=True,
        has_native_fp8_mma=True,
        has_native_nvfp4_mma=True,
        has_wgmma=False,
        has_tcgen05_tmem=False,
        isa_notes=(
            "Blackwell GB10 (sm_121/sm_121a): 48 warps/SM, 24 blocks/SM, 64K regs/SM, 99 KiB/block SMEM; unified LPDDR5X (~273 GB/s) makes decode aggressively bandwidth-bound.",
            "Native FP8 (e4m3/e5m2) mma.sync k32 AND native NVFP4 (e2m1 block-scaled) mma.sync k64; architecture-accelerated block-scaled FP4/TMA PTX requires sm_121a.",
            "Supports TMA (cp.async.bulk) and PDL (griddepcontrol). Does NOT have Hopper wgmma or datacenter Blackwell (sm_100) tcgen05/TMEM.",
        ),
    ),
}


CHIP_PROFILES: dict[str, ChipProfile] = {
    # sm_86 — Ampere consumer/workstation
    "rtx_3090": ChipProfile(
        chip_id="rtx_3090",
        display_name="NVIDIA GeForce RTX 3090",
        arch="sm_86",
        recommended_compile_arch="sm_86",
        sm_count=82,
        memory_gb=24.0,
        memory_type="GDDR6X",
        unified_memory=False,
        peak_dram_bw_gbs=936.2,
        l2_cache_mib=6.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=142.0,
        fp8_tensor_tflops_dense=None,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=350,
        notes="GA102 consumer flagship; 6 MiB L2, no native FP8/NVFP4.",
    ),
    "rtx_3080": ChipProfile(
        chip_id="rtx_3080",
        display_name="NVIDIA GeForce RTX 3080 (10 GB)",
        arch="sm_86",
        recommended_compile_arch="sm_86",
        sm_count=68,
        memory_gb=10.0,
        memory_type="GDDR6X",
        unified_memory=False,
        peak_dram_bw_gbs=760.3,
        l2_cache_mib=5.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=119.0,
        fp8_tensor_tflops_dense=None,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=320,
        notes="GA102 10 GB; 5 MiB L2, no native FP8/NVFP4.",
    ),
    # sm_89 — Ada Lovelace
    "rtx_4090": ChipProfile(
        chip_id="rtx_4090",
        display_name="NVIDIA GeForce RTX 4090",
        arch="sm_89",
        recommended_compile_arch="sm_89",
        sm_count=128,
        memory_gb=24.0,
        memory_type="GDDR6X",
        unified_memory=False,
        peak_dram_bw_gbs=1008.0,
        l2_cache_mib=72.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=330.3,
        fp8_tensor_tflops_dense=660.6,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=450,
        notes="AD102 consumer flagship; 72 MiB L2, native FP8 mma.sync k32.",
    ),
    "rtx_4080": ChipProfile(
        chip_id="rtx_4080",
        display_name="NVIDIA GeForce RTX 4080",
        arch="sm_89",
        recommended_compile_arch="sm_89",
        sm_count=76,
        memory_gb=16.0,
        memory_type="GDDR6X",
        unified_memory=False,
        peak_dram_bw_gbs=716.8,
        l2_cache_mib=64.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=194.9,
        fp8_tensor_tflops_dense=389.9,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=320,
        notes="AD103; 64 MiB L2, native FP8 mma.sync k32.",
    ),
    "rtx_6000_ada": ChipProfile(
        chip_id="rtx_6000_ada",
        display_name="NVIDIA RTX 6000 Ada Generation",
        arch="sm_89",
        recommended_compile_arch="sm_89",
        sm_count=142,
        memory_gb=48.0,
        memory_type="GDDR6 ECC",
        unified_memory=False,
        peak_dram_bw_gbs=960.0,
        l2_cache_mib=96.0,
        default_l2_flush_mib=192,
        fp16_tensor_tflops_dense=364.2,
        fp8_tensor_tflops_dense=728.5,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=300,
        notes="AD102 workstation; 96 MiB L2, 48 GB ECC, native FP8 mma.sync k32.",
    ),
    # sm_120 / sm_120a — Blackwell consumer/workstation
    "rtx_5090": ChipProfile(
        chip_id="rtx_5090",
        display_name="NVIDIA GeForce RTX 5090",
        arch="sm_120",
        recommended_compile_arch="sm_120a",
        sm_count=170,
        memory_gb=32.0,
        memory_type="GDDR7",
        unified_memory=False,
        peak_dram_bw_gbs=1792.0,
        l2_cache_mib=96.0,
        default_l2_flush_mib=192,
        fp16_tensor_tflops_dense=419.0,
        fp8_tensor_tflops_dense=838.0,
        nvfp4_tensor_tflops_dense=1676.0,
        tdp_watts=575,
        notes="GB202 consumer flagship; 170 SMs, 96 MiB L2, native FP8 k32 + NVFP4 k64 (sm_120a).",
    ),
    "rtx_pro_6000_blackwell": ChipProfile(
        chip_id="rtx_pro_6000_blackwell",
        display_name="NVIDIA RTX PRO 6000 Blackwell",
        arch="sm_120",
        recommended_compile_arch="sm_120a",
        sm_count=188,
        memory_gb=96.0,
        memory_type="GDDR7 ECC",
        unified_memory=False,
        peak_dram_bw_gbs=1792.0,
        l2_cache_mib=128.0,
        default_l2_flush_mib=256,
        fp16_tensor_tflops_dense=504.0,
        fp8_tensor_tflops_dense=1008.0,
        nvfp4_tensor_tflops_dense=2016.0,
        tdp_watts=600,
        notes="GB202 workstation; 188 SMs, 128 MiB L2 (flush MUST exceed 128 MiB -> 256 MiB default), 96 GB ECC.",
    ),
    "rtx_pro_4500_blackwell": ChipProfile(
        chip_id="rtx_pro_4500_blackwell",
        display_name="NVIDIA RTX PRO 4500 Blackwell",
        arch="sm_120",
        recommended_compile_arch="sm_120a",
        sm_count=82,
        memory_gb=32.0,
        memory_type="GDDR7 ECC",
        unified_memory=False,
        peak_dram_bw_gbs=896.0,
        l2_cache_mib=64.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=210.0,
        fp8_tensor_tflops_dense=420.0,
        nvfp4_tensor_tflops_dense=840.0,
        tdp_watts=200,
        notes="GB203 workstation; 82 SMs, 64 MiB L2, 32 GB ECC, native FP8 + NVFP4 (sm_120a).",
    ),
    "rtx_5060_ti": ChipProfile(
        chip_id="rtx_5060_ti",
        display_name="NVIDIA GeForce RTX 5060 Ti (16 GB)",
        arch="sm_120",
        recommended_compile_arch="sm_120a",
        sm_count=36,
        memory_gb=16.0,
        memory_type="GDDR7",
        unified_memory=False,
        peak_dram_bw_gbs=448.0,
        l2_cache_mib=32.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=95.0,
        fp8_tensor_tflops_dense=190.0,
        nvfp4_tensor_tflops_dense=380.0,
        tdp_watts=180,
        notes="GB206 16 GB; 36 SMs, 32 MiB L2, native FP8 + NVFP4 (sm_120a).",
    ),
    # sm_121 / sm_121a — GB10 unified memory
    "gb10": ChipProfile(
        chip_id="gb10",
        display_name="NVIDIA GB10 (Blackwell Unified Memory)",
        arch="sm_121",
        recommended_compile_arch="sm_121a",
        sm_count=48,
        memory_gb=128.0,
        memory_type="Unified LPDDR5X",
        unified_memory=True,
        peak_dram_bw_gbs=273.0,
        l2_cache_mib=24.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=125.0,
        fp8_tensor_tflops_dense=250.0,
        nvfp4_tensor_tflops_dense=500.0,
        tdp_watts=None,
        notes="GB10 SoC (sm_121/sm_121a); 48 SMs, 128 GB unified LPDDR5X (~273 GB/s shared with CPU). Byte-volume & cache reuse dominate.",
    ),
}

_CHIP_ALIASES: dict[str, str] = {
    "3090": "rtx_3090",
    "rtx3090": "rtx_3090",
    "geforce rtx 3090": "rtx_3090",
    "3080": "rtx_3080",
    "rtx3080": "rtx_3080",
    "geforce rtx 3080": "rtx_3080",
    "4090": "rtx_4090",
    "rtx4090": "rtx_4090",
    "geforce rtx 4090": "rtx_4090",
    "4080": "rtx_4080",
    "rtx4080": "rtx_4080",
    "geforce rtx 4080": "rtx_4080",
    "6000 ada": "rtx_6000_ada",
    "rtx 6000 ada": "rtx_6000_ada",
    "rtx 6000 ada generation": "rtx_6000_ada",
    "5090": "rtx_5090",
    "rtx5090": "rtx_5090",
    "geforce rtx 5090": "rtx_5090",
    "pro 6000": "rtx_pro_6000_blackwell",
    "rtx pro 6000": "rtx_pro_6000_blackwell",
    "rtx pro 6000 blackwell": "rtx_pro_6000_blackwell",
    "pro 4500": "rtx_pro_4500_blackwell",
    "rtx pro 4500": "rtx_pro_4500_blackwell",
    "rtx pro 4500 blackwell": "rtx_pro_4500_blackwell",
    "5060 ti": "rtx_5060_ti",
    "5060ti": "rtx_5060_ti",
    "rtx5060ti": "rtx_5060_ti",
    "geforce rtx 5060 ti": "rtx_5060_ti",
    "dgx spark": "gb10",
    "nvidia gb10": "gb10",
    "sm_86": "rtx_3090",
    "sm_89": "rtx_4090",
    "sm_120": "rtx_5090",
    "sm_120a": "rtx_5090",
    "sm_121": "gb10",
    "sm_121a": "gb10",
}


def normalize_arch(raw: str) -> str:
    """Normalize an SM target string (e.g. '120a', 'SM_120A', 'compute_89') to canonical sm_XX[a]."""
    s = str(raw or "").strip().lower().replace("-", "_")
    s = re.sub(r"^(?:compute|lto)_", "sm_", s)
    if re.fullmatch(r"\d{2,3}a?", s):
        s = f"sm_{s}"
    elif re.fullmatch(r"sm\d{2,3}a?", s):
        s = "sm_" + s[2:]
    if s not in TARGET_ARCHS:
        raise ValueError(f"Unsupported SM target {raw!r}; expected one of {', '.join(TARGET_ARCHS)}")
    return s


def base_arch(arch: str) -> str:
    """Strip trailing 'a' architecture-accelerated suffix to get base SM key (sm_120a -> sm_120)."""
    norm = normalize_arch(arch)
    return norm[:-1] if norm.endswith("a") else norm


def get_arch_spec(arch: str) -> ArchSpec:
    """Return curated ArchSpec for any supported SM target."""
    return ARCH_SPECS[base_arch(arch)]


def resolve_chip_profile(name: str) -> ChipProfile:
    """Resolve a curated GPU SKU or alias (or SM arch) to its curated ChipProfile."""
    raw = str(name or "").strip().lower()
    if raw in CHIP_PROFILES:
        return CHIP_PROFILES[raw]
    norm_key = re.sub(r"[\s\-]+", "_", raw)
    if norm_key in CHIP_PROFILES:
        return CHIP_PROFILES[norm_key]
    clean_space = re.sub(r"[\s_\-]+", " ", raw)
    for key in (raw, clean_space, norm_key):
        if key in _CHIP_ALIASES:
            return CHIP_PROFILES[_CHIP_ALIASES[key]]
    # Substring fallback on display names for nvidia-smi GPU product strings
    for cid, prof in CHIP_PROFILES.items():
        if prof.display_name.lower() in raw or raw in prof.display_name.lower():
            return prof
    raise ValueError(
        f"Unknown chip profile {name!r}; known curated profiles: {', '.join(sorted(CHIP_PROFILES))}"
    )


def required_l2_flush_mib(
    *,
    chip: ChipProfile | None = None,
    device_l2_mib: float | None = None,
    requested_mib: int | None = None,
) -> int:
    """Compute minimum cold-L2 flush size strictly > 128 MiB AND strictly > device L2 cache."""
    l2_mib = device_l2_mib if device_l2_mib is not None else (chip.l2_cache_mib if chip else 128.0)
    # Strictly greater than 128 MiB and strictly greater than L2 (at least 1.25x L2 or L2 + 32 MiB)
    floor_mib = max(129, int(math.ceil(l2_mib)) + 1, int(math.ceil(l2_mib * 1.25)))
    if requested_mib is not None:
        return int(requested_mib)
    if chip is not None and chip.default_l2_flush_mib >= floor_mib:
        return chip.default_l2_flush_mib
    return max(160, floor_mib)


# --------------------------------------------------------------------------- Exact Occupancy & Cliff Math

def _blocks_by_registers(spec: ArchSpec, registers: int, warps_per_block: int) -> int:
    if registers <= 0:
        return spec.max_blocks_per_sm
    if registers > spec.max_regs_per_thread:
        return 0
    # Register allocation granularity per warp: ceil(regs * warp_size / 256) * 256
    unit = spec.reg_alloc_unit_per_warp
    regs_per_warp = ((int(registers) * spec.warp_size + unit - 1) // unit) * unit
    if regs_per_warp * warps_per_block > spec.max_regs_per_block:
        return 0
    # Hardware register file is partitioned across sm_subpartitions (4 SMSPs).
    # Warps cannot span sub-partitions, so max warps/SM = 4 * floor((regs_per_sm/4) / regs_per_warp).
    regs_per_subp = spec.regs_per_sm // spec.sm_subpartitions
    warps_per_subp = regs_per_subp // regs_per_warp
    max_warps_from_regs = warps_per_subp * spec.sm_subpartitions
    return max_warps_from_regs // warps_per_block


def _align_smem(spec: ArchSpec, total_smem_bytes: int) -> int:
    if total_smem_bytes <= 0:
        return 0
    unit = spec.smem_alloc_unit_bytes
    return ((int(total_smem_bytes) + unit - 1) // unit) * unit


def _blocks_by_smem(spec: ArchSpec, total_smem_bytes: int) -> int:
    if total_smem_bytes <= 0:
        return spec.max_blocks_per_sm
    if total_smem_bytes > spec.max_smem_per_block_bytes:
        return 0
    aligned = _align_smem(spec, total_smem_bytes)
    return spec.smem_per_sm_bytes // aligned


def compute_occupancy(
    arch: str,
    *,
    registers: int,
    smem_bytes: int = 0,
    block_threads: int = 256,
    dynamic_smem_bytes: int = 0,
) -> dict[str, Any]:
    """Compute exact theoretical occupancy and exact next register & SMEM byte cliffs.

    Accounts for warp register allocation granularity (256 regs/warp across 4 SMSPs),
    SMEM allocation granularity (128 B), max blocks/SM, max warps/SM, and other
    simultaneously binding constraints.
    """
    spec = get_arch_spec(arch)
    regs = max(0, int(registers))
    static_smem = max(0, int(smem_bytes))
    dyn_smem = max(0, int(dynamic_smem_bytes))
    total_smem = static_smem + dyn_smem
    threads = max(1, int(block_threads))

    if threads > spec.max_threads_per_block:
        return {
            "arch": normalize_arch(arch),
            "base_arch": spec.arch,
            "valid_launch": False,
            "error": f"block_threads={threads} exceeds max_threads_per_block={spec.max_threads_per_block}",
            "theoretical_occupancy_pct": 0.0,
            "active_blocks_per_sm": 0,
            "active_warps_per_sm": 0,
            "max_warps_per_sm": spec.max_warps_per_sm,
        }

    warps_per_block = (threads + spec.warp_size - 1) // spec.warp_size
    blocks_by_warps = spec.max_warps_per_sm // warps_per_block
    blocks_by_regs = _blocks_by_registers(spec, regs, warps_per_block)
    blocks_by_smem = _blocks_by_smem(spec, total_smem)
    blocks_by_max = spec.max_blocks_per_sm

    active_blocks = max(0, min(blocks_by_max, blocks_by_warps, blocks_by_regs, blocks_by_smem))
    active_warps = active_blocks * warps_per_block
    occ_pct = round(100.0 * active_warps / float(spec.max_warps_per_sm), 2)

    limits = {
        "registers": blocks_by_regs,
        "smem": blocks_by_smem,
        "warps": blocks_by_warps,
        "max_blocks": blocks_by_max,
    }
    limiting_factors = [k for k, v in limits.items() if v == active_blocks]

    # Effective allocated register & SMEM footprints after hardware granularity rounding
    unit_r = spec.reg_alloc_unit_per_warp
    regs_per_warp_alloc = ((regs * spec.warp_size + unit_r - 1) // unit_r) * unit_r if regs > 0 else 0
    effective_regs_per_thread = regs_per_warp_alloc // spec.warp_size if regs > 0 else 0
    aligned_smem = _align_smem(spec, total_smem)

    # Exact next register cliff (upward occupancy cliff: fewest regs to save to increase blocks_by_regs)
    next_reg_cliff: dict[str, Any]
    max_possible_blocks_without_regs = min(blocks_by_max, blocks_by_warps, blocks_by_smem)
    if regs > 0:
        found_r: int | None = None
        for r in range(min(regs - 1, spec.max_regs_per_thread), 0, -1):
            if _blocks_by_registers(spec, r, warps_per_block) > blocks_by_regs:
                found_r = r
                break
        if found_r is not None:
            new_b_regs = _blocks_by_registers(spec, found_r, warps_per_block)
            new_active = min(max_possible_blocks_without_regs, new_b_regs)
            other_blockers = [
                k for k, v in (("smem", blocks_by_smem), ("warps", blocks_by_warps), ("max_blocks", blocks_by_max))
                if v < new_b_regs and v <= active_blocks
            ]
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
        # Downward register cliff (max regs before losing a register-limited block)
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

    # Exact next SMEM byte cliff (upward occupancy cliff: largest SMEM <= total_smem that gains +1 block)
    max_possible_blocks_without_smem = min(blocks_by_max, blocks_by_warps, blocks_by_regs)
    next_smem_cliff: dict[str, Any]
    if total_smem > 0:
        target_b = blocks_by_smem + 1
        if target_b <= spec.max_blocks_per_sm:
            # Largest 128-byte-aligned size that fits target_b blocks in smem_per_sm_bytes and <= max_smem_per_block_bytes
            raw_max = min(spec.smem_per_sm_bytes // target_b, spec.max_smem_per_block_bytes)
            target_smem = (raw_max // spec.smem_alloc_unit_bytes) * spec.smem_alloc_unit_bytes
            if target_smem < total_smem and target_smem >= 0:
                new_b_smem = _blocks_by_smem(spec, target_smem)
                new_active = min(max_possible_blocks_without_smem, new_b_smem)
                other_blockers = [
                    k for k, v in (("registers", blocks_by_regs), ("warps", blocks_by_warps), ("max_blocks", blocks_by_max))
                    if v < new_b_smem and v <= active_blocks
                ]
                next_smem_cliff = {
                    "target_smem_bytes": target_smem,
                    "bytes_to_save": total_smem - target_smem,
                    "blocks_by_smem_after": new_b_smem,
                    "net_active_blocks_after": new_active,
                    "net_occupancy_after_pct": round(100.0 * (new_active * warps_per_block) / float(spec.max_warps_per_sm), 2),
                    "occupancy_gain_pct": round(100.0 * ((new_active - active_blocks) * warps_per_block) / float(spec.max_warps_per_sm), 2),
                    "other_constraints_blocking": other_blockers,
                    "note": (
                        f"Cutting SMEM {total_smem}B->{target_smem}B (-{total_smem - target_smem}B, 128B gran) raises smem-limited blocks {blocks_by_smem}->{new_b_smem}"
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
                "note": "SMEM already supports max_blocks_per_sm.",
            }
        # Downward SMEM cliff (max SMEM bytes before dropping below current blocks_by_smem)
        if blocks_by_smem > 0:
            max_stay = min(
                (spec.smem_per_sm_bytes // blocks_by_smem // spec.smem_alloc_unit_bytes) * spec.smem_alloc_unit_bytes,
                spec.max_smem_per_block_bytes,
            )
            smem_headroom_before_drop = max(0, max_stay - total_smem)
            smem_drop_at_bytes = max_stay + 1
        else:
            smem_headroom_before_drop = 0
            smem_drop_at_bytes = total_smem
    else:
        max_for_max_blocks = (spec.smem_per_sm_bytes // spec.max_blocks_per_sm // spec.smem_alloc_unit_bytes) * spec.smem_alloc_unit_bytes
        next_smem_cliff = {
            "target_smem_bytes": None,
            "bytes_to_save": 0,
            "blocks_by_smem_after": blocks_by_smem,
            "net_active_blocks_after": active_blocks,
            "net_occupancy_after_pct": occ_pct,
            "occupancy_gain_pct": 0.0,
            "other_constraints_blocking": [k for k in limiting_factors if k != "smem"],
            "note": "0 B SMEM used; not SMEM-limited.",
        }
        smem_headroom_before_drop = max_for_max_blocks
        smem_drop_at_bytes = max_for_max_blocks + 1

    return {
        "arch": normalize_arch(arch),
        "base_arch": spec.arch,
        "valid_launch": total_smem <= spec.max_smem_per_block_bytes and regs <= spec.max_regs_per_thread,
        "block_threads": threads,
        "warps_per_block": warps_per_block,
        "registers_per_thread": regs,
        "effective_registers_per_thread": effective_regs_per_thread,
        "regs_per_warp_allocated": regs_per_warp_alloc,
        "reg_alloc_unit_per_warp": spec.reg_alloc_unit_per_warp,
        "sm_subpartitions": spec.sm_subpartitions,
        "static_smem_bytes": static_smem,
        "dynamic_smem_bytes": dyn_smem,
        "total_smem_bytes": total_smem,
        "aligned_smem_bytes": aligned_smem,
        "smem_alloc_unit_bytes": spec.smem_alloc_unit_bytes,
        "smem_requires_opt_in": total_smem > spec.default_static_smem_bytes,
        "smem_exceeds_limit": total_smem > spec.max_smem_per_block_bytes,
        "blocks_by_warps": blocks_by_warps,
        "blocks_by_regs": blocks_by_regs,
        "blocks_by_smem": blocks_by_smem,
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
            "drop_at_bytes": smem_drop_at_bytes,
            "headroom_bytes": smem_headroom_before_drop,
        },
    }


# --------------------------------------------------------------------------- Separate Live Device Query

def _default_subproc(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def parse_nvidia_smi_csv(text: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    devices: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        cols = [c.strip() for c in s.split(",")]
        if len(cols) < 5:
            continue

        def _f(idx: int) -> float | None:
            if idx >= len(cols):
                return None
            v = cols[idx]
            if not v or v.lower() in ("n/a", "[n/a]", "[not supported]", "unknown"):
                return None
            try:
                return float(v)
            except ValueError:
                return None

        cc = cols[2] if len(cols) > 2 else ""
        sm_arch = None
        m_cc = re.fullmatch(r"(\d+)\.(\d+)", cc)
        if m_cc:
            sm_arch = f"sm_{m_cc.group(1)}{m_cc.group(2)}"
        devices.append({
            "index": int(_f(0)) if _f(0) is not None else len(devices),
            "name": cols[1],
            "compute_capability": cc or None,
            "sm_arch": sm_arch,
            "driver_version": cols[3] if len(cols) > 3 else None,
            "memory_total_mib": _f(4),
            "clock_sm_mhz": _f(5),
            "clock_mem_mhz": _f(6),
            "power_draw_w": _f(7),
            "temperature_c": _f(8),
        })
    return devices


def query_live_devices(
    *,
    enable_live: bool = False,
    nvidia_smi_path: str | None = None,
    cuda_query_cmd: Sequence[str] | None = None,
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Query live `nvidia-smi` and optional CUDA runtime device query, kept strictly separate from curated specs.

    When `enable_live=False` (default), performs ZERO GPU or driver calls.
    """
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
    smi_block: dict[str, Any] = {"available": False, "command": None, "devices": [], "error": None}
    if smi_bin:
        cmd = [
            smi_bin,
            "--query-gpu=index,name,compute_cap,driver_version,memory.total,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        smi_block["command"] = cmd
        rc, stdout, stderr = run_fn(cmd)
        if rc == 0:
            smi_block["available"] = True
            smi_block["devices"] = parse_nvidia_smi_csv(stdout)
        else:
            smi_block["error"] = (stderr or stdout).strip() or f"nvidia-smi exited with code {rc}"
    else:
        smi_block["error"] = "nvidia-smi not found on PATH"

    cuda_block: dict[str, Any] = {"available": False, "command": None, "devices": [], "error": None}
    if cuda_query_cmd:
        cmd = list(cuda_query_cmd)
        cuda_block["command"] = cmd
        rc, stdout, stderr = run_fn(cmd)
        if rc == 0:
            try:
                parsed = json.loads(stdout)
                cuda_block["available"] = True
                cuda_block["devices"] = parsed.get("devices", [parsed]) if isinstance(parsed, dict) else parsed
            except ValueError as exc:
                cuda_block["error"] = f"invalid JSON from CUDA query helper: {exc}"
        else:
            cuda_block["error"] = (stderr or stdout).strip() or f"CUDA query helper exited with code {rc}"
    else:
        cuda_block["error"] = "no CUDA runtime query binary configured (pass --cuda-query-bin <cuda_xray_runner>)"

    return {
        "queried": True,
        "source": "live_query",
        "nvidia_smi": smi_block,
        "cuda_query": cuda_block,
    }


def build_chip_info(
    *,
    chip: str | None = None,
    arch: str | None = None,
    list_all: bool = False,
    live: bool = False,
    nvidia_smi_path: str | None = None,
    cuda_query_cmd: Sequence[str] | None = None,
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Assemble structured `chip-info` report separating curated verified references from live queries."""
    live_info = query_live_devices(
        enable_live=live,
        nvidia_smi_path=nvidia_smi_path,
        cuda_query_cmd=cuda_query_cmd,
        runner=runner,
    )
    if list_all or (chip is None and arch is None):
        curated: dict[str, Any] = {
            "source": "curated_reference",
            "supported_compile_targets": list(TARGET_ARCHS),
            "architectures": {k: v.to_dict() for k, v in ARCH_SPECS.items()},
            "chips": {k: v.to_dict() for k, v in CHIP_PROFILES.items()},
        }
    elif chip is not None:
        prof = resolve_chip_profile(chip)
        spec = ARCH_SPECS[prof.arch]
        curated = {
            "source": "curated_reference",
            "chip": prof.to_dict(),
            "architecture": spec.to_dict(),
        }
    else:
        assert arch is not None
        norm = normalize_arch(arch)
        spec = get_arch_spec(norm)
        matching_chips = [p.to_dict() for p in CHIP_PROFILES.values() if p.arch == spec.arch]
        curated = {
            "source": "curated_reference",
            "requested_arch": norm,
            "architecture": spec.to_dict(),
            "matching_chips": matching_chips,
        }

    return {
        "schema": "cuda-xray-chip-info/1",
        "curated_reference": curated,
        "live_query": live_info,
    }
