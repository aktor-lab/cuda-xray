"""Curated NVIDIA GPU architectural profiles, exact `cuda_occupancy.h`-aligned cliff math, and separate live queries.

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


@dataclass(frozen=True)
class ChipProfile:
    chip_id: str
    display_name: str
    arch: str                       # sm_86, sm_89, sm_120, sm_121
    recommended_compile_arch: str   # sm_86, sm_89, sm_120a, sm_121a
    sku_edition: str                # Exact board edition/memory tier for disambiguation
    sm_count: int
    memory_gb: float
    memory_type: str
    unified_memory: bool
    peak_dram_bw_gbs: float
    l2_cache_mib: float
    default_l2_flush_mib: int       # Strictly > 128 MiB AND strictly > l2_cache_mib
    fp16_tensor_tflops_dense: float | None
    fp8_tensor_tflops_dense: float | None
    nvfp4_tensor_tflops_dense: float | None
    tdp_watts: int | None
    source: str = "curated_reference"
    spec_provenance: str = ""
    provenance_date: str = "2026-04"
    datasheet_estimate_fields: tuple[str, ...] = (
        "sm_count",
        "memory_gb",
        "peak_dram_bw_gbs",
        "l2_cache_mib",
        "fp16_tensor_tflops_dense",
        "fp8_tensor_tflops_dense",
        "nvfp4_tensor_tflops_dense",
        "tdp_watts",
    )
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["datasheet_estimate_fields"] = list(self.datasheet_estimate_fields)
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


CHIP_PROFILES: dict[str, ChipProfile] = {
    "rtx_3090": ChipProfile(
        chip_id="rtx_3090",
        display_name="NVIDIA GeForce RTX 3090",
        arch="sm_86",
        recommended_compile_arch="sm_86",
        sku_edition="Founders / Reference 24 GB GDDR6X (GA102-300)",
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
        spec_provenance="NVIDIA Ampere GA102 Architecture Whitepaper v2.1 (boost clock dense FP16-accum-FP16 TFLOP/s; confirm live SM/L2 via --live)",
        notes="GA102 24 GB; 6 MiB L2, no native FP8/NVFP4.",
    ),
    "rtx_3080": ChipProfile(
        chip_id="rtx_3080",
        display_name="NVIDIA GeForce RTX 3080 (10 GB)",
        arch="sm_86",
        recommended_compile_arch="sm_86",
        sku_edition="Reference 10 GB GDDR6X (GA102-200)",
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
        spec_provenance="NVIDIA Ampere GA102 Architecture Whitepaper v2.1 (10 GB edition; confirm live SM/L2 via --live)",
        notes="GA102 10 GB; 5 MiB L2, no native FP8/NVFP4.",
    ),
    "rtx_4090": ChipProfile(
        chip_id="rtx_4090",
        display_name="NVIDIA GeForce RTX 4090",
        arch="sm_89",
        recommended_compile_arch="sm_89",
        sku_edition="Reference 24 GB GDDR6X (AD102-300)",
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
        spec_provenance="NVIDIA Ada GPU Architecture Whitepaper v2.02 (boost clock dense FP16/FP8 TFLOP/s; confirm live SM/L2 via --live)",
        notes="AD102 24 GB; 72 MiB L2, native FP8 mma.sync k32.",
    ),
    "rtx_4080": ChipProfile(
        chip_id="rtx_4080",
        display_name="NVIDIA GeForce RTX 4080",
        arch="sm_89",
        recommended_compile_arch="sm_89",
        sku_edition="Reference 16 GB GDDR6X (AD103-300)",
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
        spec_provenance="NVIDIA Ada GPU Architecture Whitepaper v2.02 (16 GB non-SUPER; confirm live SM/L2 via --live)",
        notes="AD103 16 GB; 64 MiB L2, native FP8 mma.sync k32.",
    ),
    "rtx_6000_ada": ChipProfile(
        chip_id="rtx_6000_ada",
        display_name="NVIDIA RTX 6000 Ada Generation",
        arch="sm_89",
        recommended_compile_arch="sm_89",
        sku_edition="Workstation 48 GB GDDR6 ECC (AD102)",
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
        spec_provenance="NVIDIA RTX 6000 Ada Generation Datasheet (dense FP16/FP8 at boost clock; confirm live SM/L2 via --live)",
        notes="AD102 workstation; 96 MiB L2, 48 GB ECC, native FP8 mma.sync k32.",
    ),
    "rtx_5090": ChipProfile(
        chip_id="rtx_5090",
        display_name="NVIDIA GeForce RTX 5090",
        arch="sm_120",
        recommended_compile_arch="sm_120a",
        sku_edition="Reference 32 GB GDDR7 (GB202-300)",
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
        spec_provenance="NVIDIA RTX Blackwell GPU Architecture Whitepaper v1.01 (dense boost-clock estimates; confirm live SM/L2 via --live)",
        notes="GB202 consumer flagship; 170 SMs, 96 MiB L2, native FP8 k32 + NVFP4 k64 (sm_120a).",
    ),
    "rtx_pro_6000_blackwell": ChipProfile(
        chip_id="rtx_pro_6000_blackwell",
        display_name="NVIDIA RTX PRO 6000 Blackwell",
        arch="sm_120",
        recommended_compile_arch="sm_120a",
        sku_edition="Workstation Edition 96 GB GDDR7 ECC (GB202)",
        sm_count=188,
        memory_gb=96.0,
        memory_type="GDDR7 ECC",
        unified_memory=False,
        peak_dram_bw_gbs=1792.0,
        l2_cache_mib=128.0,
        default_l2_flush_mib=256,
        fp16_tensor_tflops_dense=None,
        fp8_tensor_tflops_dense=None,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=600,
        spec_provenance="NVIDIA RTX PRO 6000 Blackwell Workstation Datasheet (board TFLOP/s left null pending live clock/spec verification; confirm SM/L2 via --live)",
        notes="GB202 workstation; 188 SMs, 128 MiB L2 (flush MUST exceed 128 MiB -> 256 MiB default), 96 GB ECC.",
    ),
    "rtx_pro_4500_blackwell": ChipProfile(
        chip_id="rtx_pro_4500_blackwell",
        display_name="NVIDIA RTX PRO 4500 Blackwell",
        arch="sm_120",
        recommended_compile_arch="sm_120a",
        sku_edition="Workstation Edition 32 GB GDDR7 ECC (GB203)",
        sm_count=82,
        memory_gb=32.0,
        memory_type="GDDR7 ECC",
        unified_memory=False,
        peak_dram_bw_gbs=896.0,
        l2_cache_mib=64.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=None,
        fp8_tensor_tflops_dense=None,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=200,
        spec_provenance="NVIDIA RTX PRO 4500 Blackwell Workstation Datasheet (board TFLOP/s left null pending live clock verification; confirm SM/L2 via --live)",
        notes="GB203 workstation; 82 SMs, 64 MiB L2, 32 GB ECC, native FP8 + NVFP4 (sm_120a).",
    ),
    "rtx_5060_ti": ChipProfile(
        chip_id="rtx_5060_ti",
        display_name="NVIDIA GeForce RTX 5060 Ti (16 GB)",
        arch="sm_120",
        recommended_compile_arch="sm_120a",
        sku_edition="Reference 16 GB GDDR7 (GB206)",
        sm_count=36,
        memory_gb=16.0,
        memory_type="GDDR7",
        unified_memory=False,
        peak_dram_bw_gbs=448.0,
        l2_cache_mib=32.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=None,
        fp8_tensor_tflops_dense=None,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=180,
        spec_provenance="NVIDIA GeForce RTX 5060 Ti 16 GB Datasheet (board TFLOP/s left null pending live clock verification; confirm SM/L2 via --live)",
        notes="GB206 16 GB; 36 SMs, 32 MiB L2, native FP8 + NVFP4 (sm_120a).",
    ),
    "gb10": ChipProfile(
        chip_id="gb10",
        display_name="NVIDIA GB10 (Blackwell Unified Memory)",
        arch="sm_121",
        recommended_compile_arch="sm_121a",
        sku_edition="GB10 SoC 128 GB Unified LPDDR5X",
        sm_count=48,
        memory_gb=128.0,
        memory_type="Unified LPDDR5X",
        unified_memory=True,
        peak_dram_bw_gbs=273.0,
        l2_cache_mib=24.0,
        default_l2_flush_mib=160,
        fp16_tensor_tflops_dense=None,
        fp8_tensor_tflops_dense=None,
        nvfp4_tensor_tflops_dense=None,
        tdp_watts=None,
        spec_provenance="NVIDIA DGX Spark / GB10 Product Brief (~273 GB/s unified LPDDR5X; dense TFLOP/s & exact L2 require --live confirmation)",
        notes="GB10 SoC (sm_121/sm_121a); 48 SMs, 128 GB unified LPDDR5X (~273 GB/s shared with CPU). Byte-volume & cache reuse dominate.",
    ),
}

# Exact, unambiguous aliases only (NO substring fallback, NO silent sm_XX -> specific SKU mapping!)
_CHIP_ALIASES: dict[str, str] = {
    "3090": "rtx_3090",
    "rtx3090": "rtx_3090",
    "rtx 3090": "rtx_3090",
    "geforce rtx 3090": "rtx_3090",
    "nvidia geforce rtx 3090": "rtx_3090",
    "3080": "rtx_3080",
    "rtx3080": "rtx_3080",
    "rtx 3080": "rtx_3080",
    "geforce rtx 3080": "rtx_3080",
    "nvidia geforce rtx 3080": "rtx_3080",
    "nvidia geforce rtx 3080 (10 gb)": "rtx_3080",
    "4090": "rtx_4090",
    "rtx4090": "rtx_4090",
    "rtx 4090": "rtx_4090",
    "geforce rtx 4090": "rtx_4090",
    "nvidia geforce rtx 4090": "rtx_4090",
    "4080": "rtx_4080",
    "rtx4080": "rtx_4080",
    "rtx 4080": "rtx_4080",
    "geforce rtx 4080": "rtx_4080",
    "nvidia geforce rtx 4080": "rtx_4080",
    "6000 ada": "rtx_6000_ada",
    "rtx 6000 ada": "rtx_6000_ada",
    "rtx 6000 ada generation": "rtx_6000_ada",
    "nvidia rtx 6000 ada generation": "rtx_6000_ada",
    "5090": "rtx_5090",
    "rtx5090": "rtx_5090",
    "rtx 5090": "rtx_5090",
    "geforce rtx 5090": "rtx_5090",
    "nvidia geforce rtx 5090": "rtx_5090",
    "pro 6000": "rtx_pro_6000_blackwell",
    "rtx pro 6000": "rtx_pro_6000_blackwell",
    "rtx pro 6000 blackwell": "rtx_pro_6000_blackwell",
    "nvidia rtx pro 6000 blackwell": "rtx_pro_6000_blackwell",
    "pro 4500": "rtx_pro_4500_blackwell",
    "rtx pro 4500": "rtx_pro_4500_blackwell",
    "rtx pro 4500 blackwell": "rtx_pro_4500_blackwell",
    "nvidia rtx pro 4500 blackwell": "rtx_pro_4500_blackwell",
    "5060 ti": "rtx_5060_ti",
    "5060ti": "rtx_5060_ti",
    "rtx5060ti": "rtx_5060_ti",
    "rtx 5060 ti": "rtx_5060_ti",
    "geforce rtx 5060 ti": "rtx_5060_ti",
    "nvidia geforce rtx 5060 ti": "rtx_5060_ti",
    "nvidia geforce rtx 5060 ti (16 gb)": "rtx_5060_ti",
    "dgx spark": "gb10",
    "nvidia gb10": "gb10",
    "nvidia gb10 (blackwell unified memory)": "gb10",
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
    """Resolve an exact curated GPU SKU or exact alias (rejects ambiguous strings and bare sm_XX targets)."""
    raw = str(name or "").strip().lower()
    if not raw:
        raise ValueError("Empty chip profile name")
    # Reject bare architecture strings explicitly so callers use --arch instead of guessing a SKU
    if re.fullmatch(r"(?:sm_?|compute_?)\d{2,3}a?", raw):
        raise ValueError(
            f"{name!r} is an SM architecture, not a specific GPU SKU; pass --arch {raw} instead of --chip."
        )
    if raw in CHIP_PROFILES:
        return CHIP_PROFILES[raw]
    norm_key = re.sub(r"[\s\-]+", "_", raw)
    if norm_key in CHIP_PROFILES:
        return CHIP_PROFILES[norm_key]
    clean_space = re.sub(r"[\s_\-]+", " ", raw)
    for key in (raw, clean_space, norm_key):
        if key in _CHIP_ALIASES:
            return CHIP_PROFILES[_CHIP_ALIASES[key]]
    raise ValueError(
        f"Unknown or ambiguous chip profile {name!r}; exact curated SKUs: {', '.join(sorted(CHIP_PROFILES))}"
    )


def required_l2_flush_mib(
    *,
    chip: ChipProfile | None = None,
    device_l2_mib: float | None = None,
    requested_mib: int | None = None,
) -> int:
    """Compute minimum cold-L2 flush size strictly > 128 MiB AND strictly > device L2 cache."""
    l2_mib = device_l2_mib if device_l2_mib is not None else (chip.l2_cache_mib if chip else 128.0)
    floor_mib = max(129, int(math.ceil(l2_mib)) + 1, int(math.ceil(l2_mib * 1.25)))
    if requested_mib is not None:
        return int(requested_mib)
    if chip is not None and chip.default_l2_flush_mib >= floor_mib:
        return chip.default_l2_flush_mib
    return max(160, floor_mib)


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
                val = float(v)
                return val if math.isfinite(val) else None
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
            devs = parse_nvidia_smi_csv(stdout)
            if devs:
                smi_block["available"] = True
                smi_block["devices"] = devs
            else:
                smi_block["error"] = "nvidia-smi returned no parseable GPU rows"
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
                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    cuda_block["error"] = str(parsed.get("error") or parsed.get("cuda_error") or "CUDA query helper reported ok=false")
                else:
                    devs = parsed.get("devices") if isinstance(parsed, dict) else parsed
                    valid_devs: list[dict[str, Any]] = []
                    bad_reasons: list[str] = []
                    if isinstance(devs, list) and devs:
                        for d_idx, d in enumerate(devs):
                            if not isinstance(d, dict):
                                bad_reasons.append(f"devices[{d_idx}] is not an object")
                                continue
                            d_name = d.get("name")
                            d_sm = d.get("sm_arch")
                            d_idx_val = d.get("index")
                            d_l2 = d.get("l2_cache_bytes")
                            if not isinstance(d_name, str) or not d_name.strip():
                                bad_reasons.append(f"devices[{d_idx}] missing non-empty 'name'")
                                continue
                            if not isinstance(d_sm, str) or not d_sm.strip():
                                bad_reasons.append(f"devices[{d_idx}] missing 'sm_arch'")
                                continue
                            try:
                                norm_d_sm = normalize_arch(d_sm)
                            except ValueError as exc:
                                bad_reasons.append(f"devices[{d_idx}] invalid sm_arch: {exc}")
                                continue
                            if not isinstance(d_idx_val, int) or isinstance(d_idx_val, bool) or d_idx_val < 0:
                                bad_reasons.append(f"devices[{d_idx}] missing valid non-negative integer 'index'")
                                continue
                            if not isinstance(d_l2, (int, float)) or isinstance(d_l2, bool) or not math.isfinite(float(d_l2)) or float(d_l2) <= 0:
                                bad_reasons.append(f"devices[{d_idx}] missing positive finite 'l2_cache_bytes'")
                                continue
                            norm_dev = dict(d)
                            norm_dev["sm_arch"] = norm_d_sm
                            valid_devs.append(norm_dev)
                    if valid_devs and not bad_reasons:
                        cuda_block["available"] = True
                        cuda_block["devices"] = valid_devs
                    else:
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

    expected_base: str | None = None
    if chip is not None:
        expected_base = resolve_chip_profile(chip).arch
    elif arch is not None:
        expected_base = base_arch(arch)
    if live and expected_base is not None:
        mismatched: list[dict[str, Any]] = []
        observed_count = 0
        for src_key in ("cuda_query", "nvidia_smi"):
            blk = live_info.get(src_key) or {}
            if blk.get("available"):
                for d in blk.get("devices") or []:
                    d_sm = d.get("sm_arch")
                    if d_sm:
                        observed_count += 1
                        try:
                            if base_arch(str(d_sm)) != expected_base:
                                mismatched.append({"source": src_key, "device": d.get("name"), "sm_arch": d_sm})
                        except ValueError:
                            mismatched.append({"source": src_key, "device": d.get("name"), "sm_arch": d_sm})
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
