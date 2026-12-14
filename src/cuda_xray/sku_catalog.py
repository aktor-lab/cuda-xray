"""Primary-source-verified NVIDIA GPU SKU catalog for cuda-xray.

Design principles:
  - Curated reference profiles are strictly separated from live NVML/CUDA queries.
  - Every populated field carries field-level provenance pointing strictly to a
    primary NVIDIA source (official datasheet PDF, architecture whitepaper,
    product brief, official driver supportedchips table, or official
    nvidia.com / nvidia.cn / developer.nvidia.com / docs.nvidia.com page).
    Non-NVIDIA cloud/partner notes (such as AWS EC2 G5 for A10G) are kept
    strictly separate in ``external_notes`` and never stored as curated facts.
  - Do not equate vGPU profile framebuffers (for example, L20-48C or L2-24C)
    with curated physical GPU memory when no standalone NVIDIA hardware spec
    publishes physical memory.
  - Never guess or extrapolate unpublished numbers: any field not published in a
    verified primary source is left ``None`` and recorded in ``unknown_fields``.
  - Exact mathematical derivations from primary sources (for example,
    ``sm_count = cuda_cores // 128`` using the published FP32 CUDA cores/SM from
    the corresponding NVIDIA architecture whitepaper) are documented explicitly.
  - Per-GPU specifications are separated from multi-GPU board/platform totals
    (for example, NVIDIA A16 quad-GPU board and 8-GPU HGX B200 / HGX B300).
  - Supported analysis architectures (``sm_86``, ``sm_89``, ``sm_120``,
    ``sm_120a``, ``sm_121``, ``sm_121a``) are strictly partitioned from
    reference-only datacenter architectures (``sm_80``, ``sm_90``, ``sm_100``,
    ``sm_103``) so unsupported SM defaults are never projected into occupancy,
    SASS/PTX analysis, dossier gating, or A/B picking.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Primary Source Constants (Verified NVIDIA & Cloud Primary References)
# ---------------------------------------------------------------------------

SRC_CUDA_GPUS = "https://developer.nvidia.com/cuda/gpus.md"
SRC_DC_LINE_CARD = "https://docs.nvidia.com/data-center-gpu/line-card.pdf"
SRC_DC_RELNOTES_620 = "https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-620-70-10/index.html"
SRC_DGX_SPARK_HW = "https://docs.nvidia.com/dgx/dgx-spark/hardware.html"
SRC_DRIVER_SOLARIS_575 = "https://download.nvidia.com/solaris/575.64/README/supportedchips.html"
SRC_DRIVER_LINUX_575 = "https://download.nvidia.com/XFree86/Linux-x86_64/575.64/README/supportedchips.html"
SRC_DRIVER_LINUX_610 = "https://download.nvidia.com/XFree86/Linux-x86_64/610.43.02/README/supportedchips.html"

# Architecture Whitepapers
SRC_RTX_BLACKWELL_WP = (
    "https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/"
    "nvidia-rtx-blackwell-gpu-architecture.pdf"
)
SRC_GB10_WP = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/"
    "nvidia-gb10-superchip-whitepaper.pdf"
)
SRC_ADA_WP = (
    "https://images.nvidia.com/aem-dam/Solutions/geforce/ada/"
    "nvidia-ada-gpu-architecture.pdf"
)
SRC_AMPERE_GA102_WP = (
    "https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf"
)
SRC_A100_WP = (
    "https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/"
    "nvidia-ampere-architecture-whitepaper.pdf"
)
SRC_H100_WP = (
    "https://dam-cdn.nvd.orangelogic.com/AssetLink/"
    "705n6ur546g0uk43w0117r17n8042d73.pdf"
)

# Blackwell Workstation / Server RTX PRO Datasheets & Product Pages
SRC_PRO_DESKTOP = "https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/"
SRC_PRO_LAPTOP_CMP = "https://www.nvidia.com/en-us/products/workstations/professional-laptops/compare/"
SRC_RTX_PRO_6000_WE = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/"
    "rtx-pro-6000-blackwell-workstation-edition/"
    "workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf"
)
SRC_RTX_PRO_6000_MAXQ = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "professional-desktop-gpus/rtx-pro-6000-max-q/"
    "workstation-datasheet-blackwell-rtx-pro-6000-max-q-nvidia-us-5349650-web.pdf"
)
SRC_RTX_PRO_6000_SERVER = "https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/"
SRC_RTX_PRO_5500_WE = (
    "https://www.nvidia.com/content/dam/en-zz/nvidiaweb/products/workstations/"
    "professional-desktop-gpus/rtx-pro-5500/"
    "workstation-datasheet-rtx-pro-5500-we-nvidia-us-6044073-web.pdf"
)
SRC_RTX_PRO_5000_BW = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "professional-desktop-gpus/rtx-pro-5000-blackwell/"
    "workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf"
)
SRC_RTX_PRO_4500_WE = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/"
    "rtx-pro-4500-blackwell/"
    "workstation-datasheet-blackwell-rtx-pro-4500-we-nvidia-us-4978450-web-new.pdf"
)
SRC_RTX_PRO_4500_SERVER = "https://www.nvidia.com/en-us/data-center/rtx-pro-4500-blackwell-server-edition/"
SRC_RTX_PRO_4000_WE = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "professional-desktop-gpus/rtx-pro-4000/"
    "workstation-datasheet-rtx-pro-4000-nvidia-us-web.pdf"
)
SRC_RTX_PRO_4000_SFF = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "professional-desktop-gpus/rtx-pro-4000-sff/"
    "workstation-datasheet-blackwell-rtx-pro-4000-sff-nvidia-us-4016700.pdf"
)
SRC_RTX_PRO_2000_WE = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "professional-desktop-gpus/rtx-pro-2000/"
    "workstation-datasheet-blackwell-rtx-pro-2000-nvidia-us-4016661.pdf"
)

# Blackwell GeForce & Laptop Pages
SRC_RTX_5090 = "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/"
SRC_RTX_5090_D_V2 = "https://www.nvidia.cn/geforce/graphics-cards/50-series/rtx-5090-d-v2/"
SRC_RTX_5090_D_REDIRECT = "https://www.nvidia.cn/geforce/graphics-cards/50-series/rtx-5090-d/"
SRC_RTX_5080 = "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/"
SRC_RTX_5070_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/"
SRC_RTX_5060_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/"
SRC_RTX_5050 = "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5050/"
SRC_GEFORCE_LAPTOP_CMP = "https://www.nvidia.com/en-us/geforce/laptops/compare/"
SRC_RTX_SPARK = "https://www.nvidia.com/en-us/products/rtx-spark/"

# Ada Lovelace GeForce, Workstation, Datacenter Pages & Datasheets
SRC_RTX_4090 = "https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/"
SRC_RTX_4090_D = "https://www.nvidia.cn/geforce/graphics-cards/40-series/rtx-4090-d/"
SRC_RTX_4080_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4080-family/"
SRC_RTX_4070_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/"
SRC_RTX_4060_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/"
SRC_RTX_40_SUPER_NEWS = "https://nvidianews.nvidia.com/news/geforce-rtx-40-super-series"
SRC_RTX_4060_NEWS_PDF = "https://nvidianews.nvidia.com/_gallery/download_pdf/64662208ed6ae54354afc7c9/"
SRC_RTX_6000_ADA_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/"
    "rtx-6000/proviz-print-rtx6000-datasheet-web-2504660.pdf"
)
SRC_RTX_6000_ADA_PAGE = "https://www.nvidia.com/en-us/products/workstations/rtx-6000/"
SRC_RTX_5000_ADA_DS = (
    "https://cdn.pathfactory.com/assets/10412/contents/1095460/"
    "b57d512c-c1b8-4fea-b9e5-cb95bcb33c44.pdf"
)
SRC_RTX_5000_ADA_PAGE = "https://www.nvidia.com/en-us/products/workstations/rtx-5000/"
SRC_RTX_4500_ADA_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "nvidia-rtx-4500-datasheet.pdf"
)
SRC_RTX_4000_ADA_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "nvidia-rtx-4000-datasheet.pdf"
)
SRC_RTX_4000_SFF_ADA_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "nvidia-rtx-4000-sff-datasheet.pdf"
)
SRC_RTX_2000_ADA_PAGE = "https://www.nvidia.com/en-us/products/workstations/rtx-2000/"
SRC_RTX_5880_ADA_PAGE = "https://www.nvidia.com/en-us/products/workstations/rtx-5880/"
SRC_L40S_PAGE = "https://www.nvidia.com/en-us/data-center/l40s/"
SRC_L40_PAGE = "https://www.nvidia.com/en-us/data-center/l40/"
SRC_L40_DS = "https://images.nvidia.com/content/Solutions/data-center/vgpu-L40-datasheet.pdf"
SRC_L40_PB = "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/datasheets/L-40/product-brief-L40.pdf"
SRC_L4_PB = "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/l4/PB-11316-001_v01.pdf"
SRC_VGPU_ADA_REF = (
    "https://docs.nvidia.com/ai-enterprise/release-8/latest/infra-software/"
    "vgpu/reference/ada-lovelace.html"
)

# Ampere GeForce, Workstation, Datacenter Pages & Datasheets
SRC_RTX_3090_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/"
SRC_RTX_3080_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/"
SRC_RTX_3070_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3070-3070ti/"
SRC_RTX_3060_FAM = "https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/"
SRC_RTX_3050 = "https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3050/"
SRC_RTX_30_LAPTOP_GB = "https://www.nvidia.com/en-gb/geforce/laptops/30-series/"
SRC_RTX_A6000_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/"
    "quadro-product-literature/proviz-print-nvidia-rtx-a6000-datasheet-us-nvidia-1454980-r9-web%20(1).pdf"
)
SRC_RTX_A6000_PAGE = "https://www.nvidia.com/en-us/products/workstations/rtx-a6000/"
SRC_RTX_A5500_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "nvidia-rtx-a5500-datasheet.pdf"
)
SRC_RTX_A5000_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "nvidia-rtx-a5000-datasheet.pdf"
)
SRC_RTX_A4500_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "nvidia-rtx-a4500-datasheet.pdf"
)
SRC_RTX_A4000_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "nvidia-rtx-a4000-datasheet.pdf"
)
SRC_RTX_A2000_DS = (
    "https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/"
    "nvidia-rtx-a2000-12gb-datasheet.pdf"
)
SRC_RTX_A1000_DS = (
    "https://dam-cdn.nvd.orangelogic.com/AssetLink/"
    "3go5lvr2vupn73or2e662t7h6g1b36l1.pdf"
)
SRC_RTX_A400_DS = (
    "https://dam-cdn.nvd.orangelogic.com/AssetLink/"
    "k28c3b6382sbi8n8jxl686l4ka3816p8.pdf"
)
SRC_A40_DS = "https://images.nvidia.com/content/Solutions/data-center/a40/nvidia-a40-datasheet.pdf"
SRC_A40_PAGE = "https://www.nvidia.com/en-us/data-center/a40/"
SRC_A16_DS = "https://images.nvidia.com/content/Solutions/data-center/vgpu-a16-datasheet.pdf"
SRC_A16_PB = "https://images.nvidia.com/content/Solutions/data-center/vgpu-a16-product-brief.pdf"
SRC_A16_PAGE = "https://www.nvidia.com/en-us/data-center/products/a16-gpu/"
SRC_A10_DS = "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/a10-datasheet.pdf"
SRC_A10_PB = "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/A10-Product-Brief.pdf"
SRC_AWS_G5 = "https://aws.amazon.com/ec2/instance-types/g5/"
SRC_A2_DS = "https://www.nvidia.com/content/dam/en-zz/solutions/data-center/a2/pdf/a2-datasheet.pdf"
SRC_A2_PB = "https://www.nvidia.com/content/dam/en-zz/solutions/data-center/a2/pdf/a2-product-brief.pdf"

# Reference-Only Datacenter (sm_80, sm_90, sm_100, sm_103)
SRC_A100_DS = "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-nvidia-us-2188504-web.pdf"
SRC_A100_PCIE_PB = "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/A100-PCIE-Prduct-Brief.pdf"
SRC_A30_DS = "https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/products/a30-gpu/pdf/a30-datasheet.pdf"
SRC_A30_PB = "https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/products/a30-gpu/pdf/a30-product-brief.pdf"
SRC_H100_PAGE = "https://www.nvidia.com/en-us/data-center/h100/"
SRC_H100_PCIE_PB = "https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf"
SRC_H100_NVL_PB = "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/h100/PB-11773-001_v01.pdf"
SRC_H200_PAGE = "https://www.nvidia.com/en-us/data-center/h200/"
SRC_BLACKWELL_DC_DS = (
    "https://dam-cdn.nvd.orangelogic.com/AssetLink/"
    "y441155802qub41q118b2852i557jem5.pdf"
)
SRC_BLACKWELL_ULTRA_DS = (
    "https://dam-cdn.nvd.orangelogic.com/AssetLink/"
    "1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf"
)
SRC_DGX_STATION_GB300_DS = (
    "https://dam-cdn.nvd.orangelogic.com/AssetLink/"
    "a16ol0tori73w6xki8l7eqd08i807m2v.pdf"
)
SRC_DGX_STATION_PAGE = "https://www.nvidia.com/en-us/products/workstations/dgx-station/"


# ---------------------------------------------------------------------------
# Reference-Only Architectures (Strictly Excluded from Analysis Targets)
# ---------------------------------------------------------------------------

REFERENCE_ONLY_ARCHS: tuple[str, ...] = ("sm_80", "sm_90", "sm_100", "sm_103")

REFERENCE_ONLY_ARCH_METADATA: dict[str, dict[str, Any]] = {
    "sm_80": {
        "arch": "sm_80",
        "compute_capability": "8.0",
        "family": "Ampere Datacenter (GA100)",
        "support_tier": "reference_only",
        "analysis_supported": False,
        "reason": (
            "Ampere GA100 (CC 8.0) has a distinct SM organization from sm_86 "
            "(64 FP32 cores/SM, 2048 max threads/SM, 164 KB shared memory/SM, HBM2/HBM2e). "
            "cuda-xray never projects sm_86 defaults onto sm_80."
        ),
        "sources": [
            f"{SRC_CUDA_GPUS} (table row 8.0)",
            f"{SRC_A100_WP} (Table 4-5, pp. 36-37, 43)",
        ],
    },
    "sm_90": {
        "arch": "sm_90",
        "compute_capability": "9.0",
        "family": "Hopper Datacenter (GH100)",
        "support_tier": "reference_only",
        "analysis_supported": False,
        "reason": (
            "Hopper GH100 (CC 9.0) introduces wgmma, thread block clusters, DSM, and 228 KB "
            "shared memory/SM, distinct from sm_89 and sm_120. cuda-xray never projects "
            "unsupported SM defaults onto sm_90."
        ),
        "sources": [
            f"{SRC_CUDA_GPUS} (table row 9.0)",
            f"{SRC_H100_WP} (p. 18)",
        ],
    },
    "sm_100": {
        "arch": "sm_100",
        "compute_capability": "10.0",
        "family": "Blackwell Datacenter (B200 / GB200)",
        "support_tier": "reference_only",
        "analysis_supported": False,
        "reason": (
            "Datacenter Blackwell (CC 10.0: B200 / GB200) uses a dual-die tcgen05/TMEM "
            "architecture distinct from consumer/workstation Blackwell sm_120 (GB20x) and "
            "sm_121 (GB10). cuda-xray never projects sm_120 defaults onto sm_100."
        ),
        "sources": [
            f"{SRC_CUDA_GPUS} (table row 10.0)",
            f"{SRC_BLACKWELL_DC_DS} (Technical Specifications, p. 8)",
        ],
    },
    "sm_103": {
        "arch": "sm_103",
        "compute_capability": "10.3",
        "family": "Blackwell Ultra Datacenter (B300 / GB300)",
        "support_tier": "reference_only",
        "analysis_supported": False,
        "reason": (
            "Blackwell Ultra (CC 10.3: B300 / GB300) is a datacenter/desktop-supercomputer "
            "architecture distinct from sm_120 (GB20x) and sm_121 (GB10). cuda-xray never "
            "projects sm_120 defaults onto sm_103."
        ),
        "sources": [
            f"{SRC_CUDA_GPUS} (table row 10.3)",
            f"{SRC_BLACKWELL_ULTRA_DS} (Technical Specifications, p. 5)",
        ],
    },
}


# ---------------------------------------------------------------------------
# Curated ChipProfile Dataclass
# ---------------------------------------------------------------------------

_CHECKED_SPEC_FIELDS: tuple[str, ...] = (
    "cuda_cores",
    "sm_count",
    "memory_gb",
    "memory_bus_bits",
    "memory_type",
    "memory_ecc",
    "peak_dram_bw_gbs",
    "l2_cache_mib",
    "tdp_watts",
)


@dataclass(frozen=True)
class ChipProfile:
    chip_id: str
    display_name: str
    arch: str
    compute_capability: str
    family: str
    segment: str  # desktop_geforce | workstation_rtx_pro | workstation_rtx | datacenter | soc_unified | laptop_geforce | laptop_workstation
    support_tier: str  # "supported" | "reference_only"
    sm_count: int | None
    cuda_cores: int | None
    l2_cache_mib: float | None
    peak_dram_bw_gbs: float | None
    memory_gb: float | None
    memory_bus_bits: int | None
    memory_type: str | None
    memory_ecc: bool | None
    tdp_watts: int | None
    tdp_range_watts: tuple[int, int] | None = None
    unified_memory: bool = False
    gpus_per_board: int = 1
    board_memory_gb: float | None = None
    board_peak_dram_bw_gbs: float | None = None
    board_tdp_watts: int | None = None
    notes: str = ""
    external_notes: str = ""
    source: str = "curated_reference"
    spec_provenance: str = ""
    field_provenance: dict[str, str] = field(default_factory=dict)
    live_match_names: tuple[str, ...] = ()
    live_match_policy: str = "exact"  # exact | requires_vram | requires_memory_type | manual_only

    @property
    def analysis_supported(self) -> bool:
        return self.support_tier == "supported"

    @property
    def recommended_compile_arch(self) -> str | None:
        if not self.analysis_supported:
            return None
        if self.arch in ("sm_120", "sm_121"):
            return f"{self.arch}a"
        return self.arch

    @property
    def default_l2_flush_mib(self) -> int:
        if self.l2_cache_mib is None:
            return 256
        return max(160, int(self.l2_cache_mib * 2) if self.l2_cache_mib >= 64 else 160)

    @property
    def unknown_fields(self) -> tuple[str, ...]:
        unknown: list[str] = []
        for fname in _CHECKED_SPEC_FIELDS:
            if fname == "tdp_watts" and self.tdp_watts is None and self.tdp_range_watts is not None:
                # Range-rated power (e.g. laptop TGP 95-175 W) is known as a range, not missing.
                continue
            if getattr(self, fname) is None:
                unknown.append(fname)
        return tuple(unknown)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["analysis_supported"] = self.analysis_supported
        d["recommended_compile_arch"] = self.recommended_compile_arch
        d["default_l2_flush_mib"] = self.default_l2_flush_mib
        d["unknown_fields"] = list(self.unknown_fields)
        if self.tdp_range_watts is not None:
            d["tdp_range_watts"] = list(self.tdp_range_watts)
        return d


# ---------------------------------------------------------------------------
# Provenance Helper Builders (Zero Guesses, Explicit Derivations)
# ---------------------------------------------------------------------------

def _sm_derived(cores: int, per_sm: int, core_src: str, wp_url: str, wp_page: str) -> str:
    return (
        f"Derived: {cores} CUDA cores / {per_sm} FP32 CUDA cores per SM = {cores // per_sm} SMs "
        f"(cores: {core_src}; {per_sm} cores/SM: {wp_url} {wp_page})"
    )


def _rt_derived(rt_cores: int, rt_src: str, wp_url: str, wp_page: str) -> tuple[str, str]:
    sm_prov = (
        f"Derived: {rt_cores} RT Cores / 1 RT Core per GA10x SM = {rt_cores} SMs "
        f"(RT cores: {rt_src}; 1 RT Core/SM: {wp_url} {wp_page})"
    )
    cuda_prov = (
        f"Derived: {rt_cores} SMs * 128 FP32 CUDA cores per GA10x SM = {rt_cores * 128} CUDA cores "
        f"(RT cores: {rt_src}; 128 cores/SM: {wp_url} {wp_page})"
    )
    return sm_prov, cuda_prov


def _make_prov(
    *,
    cc_src: str,
    cores_src: str | None = None,
    sm_src: str | None = None,
    mem_gb_src: str | None = None,
    mem_bus_src: str | None = None,
    mem_type_src: str | None = None,
    ecc_src: str | None = None,
    bw_src: str | None = None,
    l2_src: str | None = None,
    tdp_src: str | None = None,
    board_src: str | None = None,
) -> dict[str, str]:
    prov: dict[str, str] = {"compute_capability": cc_src}
    if cores_src:
        prov["cuda_cores"] = cores_src
    if sm_src:
        prov["sm_count"] = sm_src
    if mem_gb_src:
        prov["memory_gb"] = mem_gb_src
    if mem_bus_src:
        prov["memory_bus_bits"] = mem_bus_src
    if mem_type_src:
        prov["memory_type"] = mem_type_src
    if ecc_src:
        prov["memory_ecc"] = ecc_src
    if bw_src:
        prov["peak_dram_bw_gbs"] = bw_src
    if l2_src:
        prov["l2_cache_mib"] = l2_src
    if tdp_src:
        prov["tdp_watts"] = tdp_src
    if board_src:
        prov["board_specs"] = board_src
    return prov


def _blackwell_pro_profile(
    *,
    chip_id: str,
    display_name: str,
    segment: str,
    cuda_cores: int,
    memory_gb: float,
    memory_bus_bits: int,
    peak_dram_bw_gbs: float,
    tdp_watts: int,
    tdp_range_watts: tuple[int, int] | None = None,
    memory_ecc: bool | None = True,
    ecc_src: str | None = None,
    src_url: str,
    src_loc: str,
    notes: str,
    live_match_names: tuple[str, ...],
    live_match_policy: str = "exact",
) -> ChipProfile:
    src_ref = f"{src_url} ({src_loc})"
    resolved_ecc_src = (ecc_src or f"{src_ref} & {SRC_PRO_DESKTOP} (GDDR7 with ECC)") if memory_ecc is not None else None
    return ChipProfile(
        chip_id=chip_id,
        display_name=display_name,
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment=segment,
        support_tier="supported",
        sm_count=cuda_cores // 128,
        cuda_cores=cuda_cores,
        l2_cache_mib=None,
        peak_dram_bw_gbs=peak_dram_bw_gbs,
        memory_gb=memory_gb,
        memory_bus_bits=memory_bus_bits,
        memory_type="GDDR7",
        memory_ecc=memory_ecc,
        tdp_watts=tdp_watts,
        tdp_range_watts=tdp_range_watts,
        notes=notes,
        spec_provenance=f"{src_ref}; CC 12.0: {SRC_CUDA_GPUS} (table row 12.0)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 12.0)",
            cores_src=src_ref,
            sm_src=_sm_derived(cuda_cores, 128, src_ref, SRC_RTX_BLACKWELL_WP, "pp. 10, 46"),
            mem_gb_src=src_ref,
            mem_bus_src=src_ref,
            mem_type_src=src_ref,
            ecc_src=resolved_ecc_src,
            bw_src=src_ref,
            tdp_src=src_ref,
        ),
        live_match_names=live_match_names,
        live_match_policy=live_match_policy,
    )


def _geforce_50_laptop(
    *,
    chip_id: str,
    display_name: str,
    cuda_cores: int,
    memory_gb: float,
    memory_bus_bits: int,
    tdp_range: tuple[int, int],
    live_match_names: tuple[str, ...],
    live_match_policy: str = "exact",
    notes: str = "",
) -> ChipProfile:
    tbl = f"{SRC_GEFORCE_LAPTOP_CMP} (RTX 50 Series Laptop GPU spec table)"
    return ChipProfile(
        chip_id=chip_id,
        display_name=display_name,
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=cuda_cores // 128,
        cuda_cores=cuda_cores,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=memory_gb,
        memory_bus_bits=memory_bus_bits,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=None,
        tdp_range_watts=tdp_range,
        notes=notes or (
            "Official laptop GPU with OEM-configurable TGP range; memory bandwidth, ECC, and L2 "
            "are not published in NVIDIA's laptop comparison table. Live resolution requires "
            "explicit Laptop GPU device naming and never collapses desktop/laptop SKUs."
        ),
        spec_provenance=(
            f"{tbl}; CC 12.0 derived from {SRC_GEFORCE_LAPTOP_CMP} (Series Overview table: Blackwell / CUDA Capability) "
            f"& {SRC_CUDA_GPUS} (Blackwell family 12.0; note Table 1 prints typo '12.8')"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_GEFORCE_LAPTOP_CMP} (Series Overview table: RTX 50 Series Blackwell Laptop GPU) "
                f"-> CC 12.0 per {SRC_CUDA_GPUS} (Blackwell consumer family)"
            ),
            cores_src=tbl,
            sm_src=_sm_derived(cuda_cores, 128, tbl, SRC_RTX_BLACKWELL_WP, "pp. 10, 46"),
            mem_gb_src=tbl,
            mem_bus_src=tbl,
            mem_type_src=tbl,
            tdp_src=tbl,
        ),
        live_match_names=live_match_names,
        live_match_policy=live_match_policy,
    )


def _pro_laptop(
    *,
    chip_id: str,
    display_name: str,
    arch: str,
    cc: str,
    family: str,
    cuda_cores: int,
    memory_gb: float,
    memory_bus_bits: int,
    memory_type: str,
    memory_ecc: bool | None,
    peak_dram_bw_gbs: float,
    tdp_range: tuple[int, int],
    wp_url: str,
    wp_page: str,
    live_match_names: tuple[str, ...],
) -> ChipProfile:
    tbl = f"{SRC_PRO_LAPTOP_CMP} (Laptop GPUs comparison table)"
    return ChipProfile(
        chip_id=chip_id,
        display_name=display_name,
        arch=arch,
        compute_capability=cc,
        family=family,
        segment="laptop_workstation",
        support_tier="supported",
        sm_count=cuda_cores // 128,
        cuda_cores=cuda_cores,
        l2_cache_mib=None,
        peak_dram_bw_gbs=peak_dram_bw_gbs,
        memory_gb=memory_gb,
        memory_bus_bits=memory_bus_bits,
        memory_type=memory_type,
        memory_ecc=memory_ecc,
        tdp_watts=None,
        tdp_range_watts=tdp_range,
        notes=(
            "Official mobile workstation GPU with OEM-configurable TGP range; L2 cache is "
            "unpublished in NVIDIA's comparison table. Live resolution requires explicit "
            "Laptop GPU naming and never collides with desktop workstation cards."
        ),
        spec_provenance=(
            f"{tbl}; CC {cc} derived from {family} generation mapping in {SRC_CUDA_GPUS}"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {tbl} ({family} generation mobile workstation GPU) "
                f"-> CC {cc} ({arch}) per {SRC_CUDA_GPUS} ({family} workstation family)"
            ),
            cores_src=tbl,
            sm_src=_sm_derived(cuda_cores, 128, tbl, wp_url, wp_page),
            mem_gb_src=tbl,
            mem_bus_src=tbl,
            mem_type_src=tbl,
            ecc_src=f"{tbl} (explicit ECC in GPU Memory column)" if memory_ecc is not None else None,
            bw_src=tbl,
            tdp_src=tbl,
        ),
        live_match_names=live_match_names,
        live_match_policy="exact",
    )


def _geforce_40_laptop(
    *,
    chip_id: str,
    display_name: str,
    cuda_cores: int,
    memory_gb: float,
    memory_bus_bits: int,
    tdp_range: tuple[int, int],
    live_match_names: tuple[str, ...],
) -> ChipProfile:
    tbl = f"{SRC_GEFORCE_LAPTOP_CMP} (RTX 40 Series Laptop GPU spec table)"
    return ChipProfile(
        chip_id=chip_id,
        display_name=display_name,
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=cuda_cores // 128,
        cuda_cores=cuda_cores,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=memory_gb,
        memory_bus_bits=memory_bus_bits,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        tdp_range_watts=tdp_range,
        notes=(
            "Official laptop GPU with OEM-configurable TGP range; memory bandwidth, ECC, and L2 "
            "are not published in NVIDIA's laptop comparison table. Live resolution requires "
            "explicit Laptop GPU naming."
        ),
        spec_provenance=f"{tbl}; CC 8.9 derived from Ada Lovelace family in {SRC_CUDA_GPUS}",
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {tbl} (Ada Lovelace RTX 40 Series Laptop GPU) "
                f"-> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)"
            ),
            cores_src=tbl,
            sm_src=_sm_derived(cuda_cores, 128, tbl, SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=tbl,
            mem_bus_src=tbl,
            mem_type_src=tbl,
            tdp_src=tbl,
        ),
        live_match_names=live_match_names,
        live_match_policy="exact",
    )


def _workstation_datasheet_profile(
    *,
    chip_id: str,
    display_name: str,
    arch: str,
    cc: str,
    family: str,
    cuda_cores: int,
    memory_gb: float,
    memory_bus_bits: int,
    memory_type: str,
    memory_ecc: bool | None,
    peak_dram_bw_gbs: float,
    tdp_watts: int,
    ds_url: str,
    ds_loc: str,
    wp_url: str,
    wp_page: str,
    cc_src: str | None = None,
    ecc_src: str | None = None,
    l2_cache_mib: float | None = None,
    l2_src: str | None = None,
    notes: str = "",
    live_match_names: tuple[str, ...],
    live_match_policy: str = "exact",
) -> ChipProfile:
    ds_ref = f"{ds_url} ({ds_loc})"
    resolved_ecc_src = (ecc_src or ds_ref) if memory_ecc is not None else None
    resolved_cc_src = cc_src or f"{SRC_CUDA_GPUS} (table row {cc})"
    return ChipProfile(
        chip_id=chip_id,
        display_name=display_name,
        arch=arch,
        compute_capability=cc,
        family=family,
        segment="workstation_rtx",
        support_tier="supported",
        sm_count=cuda_cores // 128,
        cuda_cores=cuda_cores,
        l2_cache_mib=l2_cache_mib,
        peak_dram_bw_gbs=peak_dram_bw_gbs,
        memory_gb=memory_gb,
        memory_bus_bits=memory_bus_bits,
        memory_type=memory_type,
        memory_ecc=memory_ecc,
        tdp_watts=tdp_watts,
        notes=notes,
        spec_provenance=f"{ds_ref}; CC {cc}: {resolved_cc_src}",
        field_provenance=_make_prov(
            cc_src=resolved_cc_src,
            cores_src=ds_ref,
            sm_src=_sm_derived(cuda_cores, 128, ds_ref, wp_url, wp_page),
            mem_gb_src=ds_ref,
            mem_bus_src=ds_ref,
            mem_type_src=ds_ref,
            ecc_src=resolved_ecc_src,
            bw_src=ds_ref,
            l2_src=l2_src,
            tdp_src=ds_ref,
        ),
        live_match_names=live_match_names,
        live_match_policy=live_match_policy,
    )


# ---------------------------------------------------------------------------
# Curated Supported-Architecture GPU Profiles (sm_86, sm_89, sm_120, sm_121)
# ---------------------------------------------------------------------------

CHIP_PROFILES: dict[str, ChipProfile] = {
    # =======================================================================
    # BLACKWELL — WORKSTATION & SERVER RTX PRO (sm_120, CC 12.0)
    # =======================================================================
    "rtx_pro_6000_blackwell_workstation": _blackwell_pro_profile(
        chip_id="rtx_pro_6000_blackwell_workstation",
        display_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        segment="workstation_rtx_pro",
        cuda_cores=24064,
        memory_gb=96.0,
        memory_bus_bits=512,
        peak_dram_bw_gbs=1792.0,
        tdp_watts=600,
        src_url=SRC_RTX_PRO_6000_WE,
        src_loc="Specifications table, p. 3",
        notes=(
            "600 W double-flow-through workstation edition (1,792 GB/s). Distinct from Max-Q "
            "(300 W, 1,792 GB/s) and Server Edition (1,597 GB/s). L2 cache unpublished in datasheet; "
            "confirm live L2 via --live."
        ),
        live_match_names=("NVIDIA RTX PRO 6000 Blackwell Workstation Edition",),
    ),
    "rtx_pro_6000_blackwell_max_q": _blackwell_pro_profile(
        chip_id="rtx_pro_6000_blackwell_max_q",
        display_name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        segment="workstation_rtx_pro",
        cuda_cores=24064,
        memory_gb=96.0,
        memory_bus_bits=512,
        peak_dram_bw_gbs=1792.0,
        tdp_watts=300,
        src_url=SRC_RTX_PRO_6000_MAXQ,
        src_loc="Specifications table, p. 3",
        notes=(
            "300 W blower Max-Q desktop workstation edition (1,792 GB/s) for multi-GPU towers. "
            "L2 cache unpublished in datasheet; confirm live L2 via --live."
        ),
        live_match_names=("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",),
    ),
    "rtx_pro_6000_blackwell_server": _blackwell_pro_profile(
        chip_id="rtx_pro_6000_blackwell_server",
        display_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        segment="datacenter",
        cuda_cores=24064,
        memory_gb=96.0,
        memory_bus_bits=512,
        peak_dram_bw_gbs=1597.0,
        tdp_watts=600,
        ecc_src=f"{SRC_RTX_PRO_6000_SERVER} (Quick Specs: 96GB GDDR7 with ECC)",
        src_url=SRC_RTX_PRO_6000_SERVER,
        src_loc="Technical Specifications table (Memory Bandwidth 1597 GB/s, Up to 600W configurable)",
        notes=(
            "Passively/liquid-cooled datacenter server edition with 1,597 GB/s peak bandwidth "
            "(lower than Workstation/Max-Q's 1,792 GB/s) and configurable TDP up to 600 W. "
            "L2 cache unpublished on NVIDIA product page."
        ),
        live_match_names=("NVIDIA RTX PRO 6000 Blackwell Server Edition",),
    ),
    "rtx_pro_5500_blackwell_workstation": _blackwell_pro_profile(
        chip_id="rtx_pro_5500_blackwell_workstation",
        display_name="NVIDIA RTX PRO 5500 Blackwell Workstation Edition",
        segment="workstation_rtx_pro",
        cuda_cores=21760,
        memory_gb=84.0,
        memory_bus_bits=448,
        peak_dram_bw_gbs=1398.0,
        tdp_watts=600,
        src_url=SRC_RTX_PRO_5500_WE,
        src_loc="Specifications table, p. 3 (Up to 600 W TBP)",
        notes=(
            "84 GB GDDR7 ECC on 448-bit bus (1,398 GB/s), up to 600 W TBP. "
            "L2 cache unpublished in datasheet."
        ),
        live_match_names=("NVIDIA RTX PRO 5500 Blackwell Workstation Edition",),
    ),
    "rtx_pro_5000_blackwell_72gb": _blackwell_pro_profile(
        chip_id="rtx_pro_5000_blackwell_72gb",
        display_name="NVIDIA RTX PRO 5000 Blackwell (72 GB)",
        segment="workstation_rtx_pro",
        cuda_cores=14080,
        memory_gb=72.0,
        memory_bus_bits=384,
        peak_dram_bw_gbs=1344.0,
        tdp_watts=300,
        src_url=SRC_RTX_PRO_5000_BW,
        src_loc="Specifications table, p. 3 (both 48 GB and 72 GB variants share 384-bit, 14,080 cores, 1,344 GB/s)",
        notes=(
            "72 GB capacity variant of RTX PRO 5000 Blackwell. Official datasheet p. 3 confirms "
            "both 72 GB and 48 GB share 14,080 CUDA cores (110 SMs), 384-bit bus, 1,344 GB/s, "
            "and 300 W TBP; NVIDIA Linux driver 610.43.02 supportedchips (PCI ID 2BB3 10DE 227A) "
            "explicitly names this card 'NVIDIA RTX PRO 5000 72GB Blackwell'. Distinguish shared "
            "bare names strictly by VRAM capacity."
        ),
        live_match_names=(
            "NVIDIA RTX PRO 5000 Blackwell",
            "NVIDIA RTX PRO 5000 72GB Blackwell",
            "NVIDIA RTX PRO 5000 Blackwell 72GB",
            "NVIDIA RTX PRO 5000 Blackwell Workstation Edition",
        ),
        live_match_policy="requires_vram",
    ),
    "rtx_pro_5000_blackwell_48gb": _blackwell_pro_profile(
        chip_id="rtx_pro_5000_blackwell_48gb",
        display_name="NVIDIA RTX PRO 5000 Blackwell (48 GB)",
        segment="workstation_rtx_pro",
        cuda_cores=14080,
        memory_gb=48.0,
        memory_bus_bits=384,
        peak_dram_bw_gbs=1344.0,
        tdp_watts=300,
        src_url=SRC_RTX_PRO_5000_BW,
        src_loc="Specifications table, p. 3 (both 48 GB and 72 GB variants share 384-bit, 14,080 cores, 1,344 GB/s)",
        notes=(
            "48 GB capacity variant of RTX PRO 5000 Blackwell. Official datasheet p. 3 confirms "
            "both 48 GB and 72 GB share 14,080 CUDA cores (110 SMs), 384-bit bus, 1,344 GB/s, "
            "and 300 W TBP; distinguish live devices strictly by VRAM capacity."
        ),
        live_match_names=(
            "NVIDIA RTX PRO 5000 Blackwell",
            "NVIDIA RTX PRO 5000 Blackwell 48GB",
            "NVIDIA RTX PRO 5000 Blackwell Workstation Edition",
        ),
        live_match_policy="requires_vram",
    ),
    "rtx_pro_4500_blackwell_workstation": _blackwell_pro_profile(
        chip_id="rtx_pro_4500_blackwell_workstation",
        display_name="NVIDIA RTX PRO 4500 Blackwell Workstation Edition",
        segment="workstation_rtx_pro",
        cuda_cores=10496,
        memory_gb=32.0,
        memory_bus_bits=256,
        peak_dram_bw_gbs=896.0,
        tdp_watts=200,
        src_url=SRC_RTX_PRO_4500_WE,
        src_loc="Specifications table, p. 3",
        notes=(
            "200 W actively cooled workstation edition (896 GB/s). Distinct from Server Edition "
            "(165 W, 800 GB/s). L2 cache unpublished in datasheet."
        ),
        live_match_names=("NVIDIA RTX PRO 4500 Blackwell Workstation Edition",),
    ),
    "rtx_pro_4500_blackwell_server": _blackwell_pro_profile(
        chip_id="rtx_pro_4500_blackwell_server",
        display_name="NVIDIA RTX PRO 4500 Blackwell Server Edition",
        segment="datacenter",
        cuda_cores=10496,
        memory_gb=32.0,
        memory_bus_bits=256,
        peak_dram_bw_gbs=800.0,
        tdp_watts=165,
        memory_ecc=None,
        src_url=SRC_RTX_PRO_4500_SERVER,
        src_loc="Technical Specifications table (800 GB/s, 165 W)",
        notes=(
            "165 W passively cooled server edition (800 GB/s, lower than Workstation Edition's "
            "896 GB/s). L2 cache and ECC are unpublished on NVIDIA's server edition product page."
        ),
        live_match_names=("NVIDIA RTX PRO 4500 Blackwell Server Edition",),
    ),
    "rtx_pro_4000_blackwell": _blackwell_pro_profile(
        chip_id="rtx_pro_4000_blackwell",
        display_name="NVIDIA RTX PRO 4000 Blackwell",
        segment="workstation_rtx_pro",
        cuda_cores=8960,
        memory_gb=24.0,
        memory_bus_bits=192,
        peak_dram_bw_gbs=672.0,
        tdp_watts=145,
        src_url=SRC_RTX_PRO_4000_WE,
        src_loc="Specifications table, p. 3",
        notes=(
            "Single-slot 145 W workstation card (672 GB/s). Distinct from RTX PRO 4000 Blackwell "
            "SFF Edition (70 W, 432 GB/s). L2 cache unpublished in datasheet."
        ),
        live_match_names=(
            "NVIDIA RTX PRO 4000 Blackwell",
            "NVIDIA RTX PRO 4000 Blackwell Workstation Edition",
        ),
    ),
    "rtx_pro_4000_sff_blackwell": _blackwell_pro_profile(
        chip_id="rtx_pro_4000_sff_blackwell",
        display_name="NVIDIA RTX PRO 4000 Blackwell SFF Edition",
        segment="workstation_rtx_pro",
        cuda_cores=8960,
        memory_gb=24.0,
        memory_bus_bits=192,
        peak_dram_bw_gbs=432.0,
        tdp_watts=70,
        src_url=SRC_RTX_PRO_4000_SFF,
        src_loc="Specifications table, p. 3",
        notes=(
            "70 W low-profile SFF edition (432 GB/s vs full-size 672 GB/s). "
            "L2 cache unpublished in datasheet."
        ),
        live_match_names=(
            "NVIDIA RTX PRO 4000 Blackwell SFF Edition",
            "NVIDIA RTX PRO 4000 SFF Blackwell",
        ),
    ),
    "rtx_pro_2000_blackwell": _blackwell_pro_profile(
        chip_id="rtx_pro_2000_blackwell",
        display_name="NVIDIA RTX PRO 2000 Blackwell",
        segment="workstation_rtx_pro",
        cuda_cores=4352,
        memory_gb=16.0,
        memory_bus_bits=128,
        peak_dram_bw_gbs=288.0,
        tdp_watts=70,
        src_url=SRC_RTX_PRO_2000_WE,
        src_loc="Specifications table, p. 3",
        notes="70 W low-profile workstation card (16 GB GDDR7 ECC, 288 GB/s). L2 cache unpublished in datasheet.",
        live_match_names=(
            "NVIDIA RTX PRO 2000 Blackwell",
            "NVIDIA RTX PRO 2000 Blackwell Workstation Edition",
        ),
    ),

    # =======================================================================
    # BLACKWELL — DESKTOP GEFORCE RTX 50-SERIES (sm_120, CC 12.0)
    # =======================================================================
    "rtx_5090": ChipProfile(
        chip_id="rtx_5090",
        display_name="NVIDIA GeForce RTX 5090",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=170,
        cuda_cores=21760,
        l2_cache_mib=96.0,
        peak_dram_bw_gbs=1792.0,
        memory_gb=32.0,
        memory_bus_bits=512,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=575,
        notes="GB202 desktop flagship (170 SMs, 98,304 KB = 96 MiB L2, 1,792 GB/s GDDR7).",
        spec_provenance=(
            f"{SRC_RTX_BLACKWELL_WP} (Appendix A Table 3, pp. 46-48); "
            f"{SRC_RTX_5090} (Full Specs table); {SRC_CUDA_GPUS} (row 12.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5090} (Full Specs) & {SRC_CUDA_GPUS} (row 12.0)",
            cores_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 46) & {SRC_RTX_5090}",
            sm_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 46: 170 SMs)",
            mem_gb_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 47) & {SRC_RTX_5090}",
            mem_bus_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 47) & {SRC_RTX_5090}",
            mem_type_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 47) & {SRC_RTX_5090}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 47: 1792 GB/sec)",
            l2_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 48: 98304 KB = 96 MiB)",
            tdp_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 48: 575 W) & {SRC_RTX_5090}",
        ),
        live_match_names=("NVIDIA GeForce RTX 5090",),
    ),
    "rtx_5090_d": ChipProfile(
        chip_id="rtx_5090_d",
        display_name="NVIDIA GeForce RTX 5090 D",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=None,
        memory_bus_bits=None,
        memory_type=None,
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Original China-region GeForce RTX 5090 D distinct identity confirmed in NVIDIA's "
            "official Linux 575.64 driver supportedchips table (PCI ID 2B87, distinct from "
            "RTX 5090 2B85). NVIDIA's nvidia.cn URL for rtx-5090-d now redirects to rtx-5090-d-v2, "
            "so all unpublished hardware specs remain null in unknown_fields rather than copied "
            "from RTX 5090 or RTX 5090 D v2."
        ),
        spec_provenance=(
            f"{SRC_DRIVER_LINUX_575} (PCI ID 2B87: NVIDIA GeForce RTX 5090 D); "
            f"{SRC_RTX_5090_D_REDIRECT} (redirects to {SRC_RTX_5090_D_V2}); {SRC_CUDA_GPUS} (row 12.0)"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_DRIVER_LINUX_575} (PCI ID 2B87: NVIDIA GeForce RTX 5090 D) & "
                f"{SRC_RTX_5090_D_REDIRECT} (RTX 5090 D family) -> CC 12.0 per {SRC_CUDA_GPUS} (Blackwell GeForce 50-series)"
            ),
        ),
        live_match_names=("NVIDIA GeForce RTX 5090 D",),
    ),
    "rtx_5090_d_v2": ChipProfile(
        chip_id="rtx_5090_d_v2",
        display_name="NVIDIA GeForce RTX 5090 D v2",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=170,
        cuda_cores=21760,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=24.0,
        memory_bus_bits=384,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=575,
        notes=(
            "China-region 24 GB / 384-bit variant (21,760 CUDA cores, 575 W TGP). "
            "Memory bandwidth and L2 cache are not published on nvidia.cn's spec table."
        ),
        spec_provenance=f"{SRC_RTX_5090_D_V2} (Full Specs table); {SRC_RTX_BLACKWELL_WP} (128 cores/SM)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5090_D_V2} (CUDA 12.0)",
            cores_src=f"{SRC_RTX_5090_D_V2} (21,760 CUDA cores)",
            sm_src=_sm_derived(21760, 128, f"{SRC_RTX_5090_D_V2} (Full Specs)", SRC_RTX_BLACKWELL_WP, "pp. 10, 46"),
            mem_gb_src=f"{SRC_RTX_5090_D_V2} (24 GB GDDR7)",
            mem_bus_src=f"{SRC_RTX_5090_D_V2} (384-bit)",
            mem_type_src=f"{SRC_RTX_5090_D_V2} (GDDR7)",
            tdp_src=f"{SRC_RTX_5090_D_V2} (575 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 5090 D v2",),
    ),
    "rtx_5080": ChipProfile(
        chip_id="rtx_5080",
        display_name="NVIDIA GeForce RTX 5080",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=84,
        cuda_cores=10752,
        l2_cache_mib=64.0,
        peak_dram_bw_gbs=960.0,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=360,
        notes="Full GB203 desktop card (84 SMs, 65,536 KB = 64 MiB L2, 30 Gbps GDDR7 = 960 GB/s).",
        spec_provenance=(
            f"{SRC_RTX_BLACKWELL_WP} (Appendix B Table 4, pp. 49-51); "
            f"{SRC_RTX_5080} (Full Specs); {SRC_CUDA_GPUS} (row 12.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5080} (Full Specs) & {SRC_CUDA_GPUS} (row 12.0)",
            cores_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 49) & {SRC_RTX_5080}",
            sm_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 49: 84 SMs)",
            mem_gb_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 50) & {SRC_RTX_5080}",
            mem_bus_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 50) & {SRC_RTX_5080}",
            mem_type_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 50) & {SRC_RTX_5080}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 50: 960 GB/sec)",
            l2_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 51: 65536 KB = 64 MiB)",
            tdp_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 51: 360 W) & {SRC_RTX_5080}",
        ),
        live_match_names=("NVIDIA GeForce RTX 5080",),
    ),
    "rtx_5070_ti": ChipProfile(
        chip_id="rtx_5070_ti",
        display_name="NVIDIA GeForce RTX 5070 Ti",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=70,
        cuda_cores=8960,
        l2_cache_mib=48.0,
        peak_dram_bw_gbs=896.0,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=300,
        notes="GB203 desktop card (70 SMs, 49,152 KB = 48 MiB L2, 28 Gbps GDDR7 = 896 GB/s).",
        spec_provenance=(
            f"{SRC_RTX_BLACKWELL_WP} (Appendix B Table 5, pp. 51-53); "
            f"{SRC_RTX_5070_FAM} (Full Specs); {SRC_CUDA_GPUS} (row 12.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5070_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 12.0)",
            cores_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52) & {SRC_RTX_5070_FAM}",
            sm_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 51: 70 SMs)",
            mem_gb_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52) & {SRC_RTX_5070_FAM}",
            mem_bus_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52) & {SRC_RTX_5070_FAM}",
            mem_type_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52) & {SRC_RTX_5070_FAM}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52: 896 GB/sec)",
            l2_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 53: 49152 KB = 48 MiB)",
            tdp_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 53: 300 W) & {SRC_RTX_5070_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 5070 Ti",),
    ),
    "rtx_5070": ChipProfile(
        chip_id="rtx_5070",
        display_name="NVIDIA GeForce RTX 5070",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=48,
        cuda_cores=6144,
        l2_cache_mib=48.0,
        peak_dram_bw_gbs=672.0,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=250,
        notes="GB205 desktop card (48 SMs, 49,152 KB = 48 MiB L2, 28 Gbps GDDR7 = 672 GB/s).",
        spec_provenance=(
            f"{SRC_RTX_BLACKWELL_WP} (Appendix C Table 6, pp. 54-56); "
            f"{SRC_RTX_5070_FAM} (Full Specs); {SRC_CUDA_GPUS} (row 12.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5070_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 12.0)",
            cores_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 54) & {SRC_RTX_5070_FAM}",
            sm_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 54: 48 SMs)",
            mem_gb_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 55) & {SRC_RTX_5070_FAM}",
            mem_bus_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 55) & {SRC_RTX_5070_FAM}",
            mem_type_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 55) & {SRC_RTX_5070_FAM}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 55: 672 GB/sec)",
            l2_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 56: 49152 KB = 48 MiB)",
            tdp_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 56: 250 W) & {SRC_RTX_5070_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 5070",),
    ),
    "rtx_5060_ti_16gb": ChipProfile(
        chip_id="rtx_5060_ti_16gb",
        display_name="NVIDIA GeForce RTX 5060 Ti (16 GB)",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=36,
        cuda_cores=4608,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=16.0,
        memory_bus_bits=128,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=180,
        notes=(
            "16 GB variant of GeForce RTX 5060 Ti; distinguish live devices from the 8 GB variant "
            "strictly by VRAM capacity. Peak bandwidth and L2 cache are not published in NVIDIA's "
            "rtx-5060-family spec table."
        ),
        spec_provenance=f"{SRC_RTX_5060_FAM} (Full Specs table); {SRC_CUDA_GPUS} (row 12.0)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 12.0)",
            cores_src=f"{SRC_RTX_5060_FAM} (Full Specs: 4608)",
            sm_src=_sm_derived(4608, 128, f"{SRC_RTX_5060_FAM} (Full Specs)", SRC_RTX_BLACKWELL_WP, "pp. 10, 46"),
            mem_gb_src=f"{SRC_RTX_5060_FAM} (Full Specs: 16 GB / 8 GB GDDR7)",
            mem_bus_src=f"{SRC_RTX_5060_FAM} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_5060_FAM} (Full Specs: GDDR7)",
            tdp_src=f"{SRC_RTX_5060_FAM} (Full Specs: 180 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 5060 Ti",),
        live_match_policy="requires_vram",
    ),
    "rtx_5060_ti_8gb": ChipProfile(
        chip_id="rtx_5060_ti_8gb",
        display_name="NVIDIA GeForce RTX 5060 Ti (8 GB)",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=36,
        cuda_cores=4608,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=180,
        notes=(
            "8 GB variant of GeForce RTX 5060 Ti; distinguish live devices from the 16 GB variant "
            "strictly by VRAM capacity. Peak bandwidth and L2 cache are not published in NVIDIA's "
            "rtx-5060-family spec table."
        ),
        spec_provenance=f"{SRC_RTX_5060_FAM} (Full Specs table); {SRC_CUDA_GPUS} (row 12.0)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 12.0)",
            cores_src=f"{SRC_RTX_5060_FAM} (Full Specs: 4608)",
            sm_src=_sm_derived(4608, 128, f"{SRC_RTX_5060_FAM} (Full Specs)", SRC_RTX_BLACKWELL_WP, "pp. 10, 46"),
            mem_gb_src=f"{SRC_RTX_5060_FAM} (Full Specs: 16 GB / 8 GB GDDR7)",
            mem_bus_src=f"{SRC_RTX_5060_FAM} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_5060_FAM} (Full Specs: GDDR7)",
            tdp_src=f"{SRC_RTX_5060_FAM} (Full Specs: 180 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 5060 Ti",),
        live_match_policy="requires_vram",
    ),
    "rtx_5060": ChipProfile(
        chip_id="rtx_5060",
        display_name="NVIDIA GeForce RTX 5060",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=30,
        cuda_cores=3840,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR7",
        memory_ecc=None,
        tdp_watts=145,
        notes="Peak bandwidth and L2 cache are not published in NVIDIA's rtx-5060-family spec table.",
        spec_provenance=f"{SRC_RTX_5060_FAM} (Full Specs table); {SRC_CUDA_GPUS} (row 12.0)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 12.0)",
            cores_src=f"{SRC_RTX_5060_FAM} (Full Specs: 3840)",
            sm_src=_sm_derived(3840, 128, f"{SRC_RTX_5060_FAM} (Full Specs)", SRC_RTX_BLACKWELL_WP, "pp. 10, 46"),
            mem_gb_src=f"{SRC_RTX_5060_FAM} (Full Specs: 8 GB GDDR7)",
            mem_bus_src=f"{SRC_RTX_5060_FAM} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_5060_FAM} (Full Specs: GDDR7)",
            tdp_src=f"{SRC_RTX_5060_FAM} (Full Specs: 145 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 5060",),
    ),
    "rtx_5050": ChipProfile(
        chip_id="rtx_5050",
        display_name="NVIDIA GeForce RTX 5050",
        arch="sm_120",
        compute_capability="12.0",
        family="Blackwell",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=20,
        cuda_cores=2560,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=130,
        notes=(
            "Desktop RTX 5050 uses 8 GB GDDR6 (unlike RTX 5050 Laptop's GDDR7). "
            "Peak bandwidth and L2 cache are not published in NVIDIA's rtx-5050 spec table."
        ),
        spec_provenance=f"{SRC_RTX_5050} (Full Specs table); {SRC_CUDA_GPUS} (row 12.0)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_5050} (Full Specs) & {SRC_CUDA_GPUS} (row 12.0)",
            cores_src=f"{SRC_RTX_5050} (Full Specs: 2560)",
            sm_src=_sm_derived(2560, 128, f"{SRC_RTX_5050} (Full Specs)", SRC_RTX_BLACKWELL_WP, "pp. 10, 46"),
            mem_gb_src=f"{SRC_RTX_5050} (Full Specs: 8 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_5050} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_5050} (Full Specs: GDDR6)",
            tdp_src=f"{SRC_RTX_5050} (Full Specs: 130 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 5050",),
    ),

    # =======================================================================
    # BLACKWELL — GRACE BLACKWELL GB10 SOC (sm_121, CC 12.1)
    # =======================================================================
    "gb10": ChipProfile(
        chip_id="gb10",
        display_name="NVIDIA GB10 Grace Blackwell Superchip (DGX Spark)",
        arch="sm_121",
        compute_capability="12.1",
        family="Blackwell (GB10 SoC)",
        segment="soc_unified",
        support_tier="supported",
        sm_count=48,
        cuda_cores=6144,
        l2_cache_mib=24.0,
        peak_dram_bw_gbs=273.0,
        memory_gb=128.0,
        memory_bus_bits=256,
        memory_type="LPDDR5x (unified)",
        memory_ecc=None,
        tdp_watts=140,
        unified_memory=True,
        notes=(
            "Unified CPU+GPU 128 GB LPDDR5x SoC (256-bit, 8,533 Mbps -> 273 GB/s, 48 SMs, "
            "24 MiB L2, 140 W SoC typical). Also powers partner OEM GB10 desktops; OEM 64 GB "
            "systems and Windows-on-Arm RTX Spark N1X (CC 12.1, 48-SM/40-SM, 45-80 W) are "
            "NOT coerced into this 128 GB DGX Spark profile."
        ),
        spec_provenance=(
            f"{SRC_GB10_WP} (WP-12718-001_v02, Table 1 p. 4 & Table 4 p. 8); "
            f"{SRC_DGX_SPARK_HW} (256-bit interface, 273 GB/s bandwidth); "
            f"{SRC_CUDA_GPUS} (table row 12.1)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 12.1: NVIDIA GB10 (DGX Spark))",
            cores_src=f"{SRC_GB10_WP} (Table 4, p. 8: 6,144 CUDA cores)",
            sm_src=f"{SRC_GB10_WP} (Table 4, p. 8: 48 SMs)",
            mem_gb_src=f"{SRC_GB10_WP} (Table 1, p. 4: 128 GB LPDDR5x external unified) & {SRC_DGX_SPARK_HW}",
            mem_bus_src=f"{SRC_DGX_SPARK_HW} (Memory: 256-bit interface / 16 channels)",
            mem_type_src=f"{SRC_GB10_WP} (Table 1, p. 4: LPDDR5x) & {SRC_DGX_SPARK_HW}",
            bw_src=f"{SRC_DGX_SPARK_HW} (Memory Bandwidth: 273 GB/s; consistent with {SRC_GB10_WP} Table 1 8,533 Mbps * 256-bit / 8)",
            l2_src=f"{SRC_GB10_WP} (Table 4, p. 8: 24 MiB L2 cache)",
            tdp_src=f"{SRC_GB10_WP} (Table 1, p. 4: 140 W SoC typical)",
        ),
        live_match_names=("NVIDIA GB10", "NVIDIA GB10 Grace Blackwell Superchip"),
        live_match_policy="requires_vram",
    ),

    # =======================================================================
    # BLACKWELL — OFFICIAL LAPTOP GEFORCE RTX 50-SERIES (sm_120, CC 12.0)
    # =======================================================================
    "rtx_5090_laptop": _geforce_50_laptop(
        chip_id="rtx_5090_laptop",
        display_name="NVIDIA GeForce RTX 5090 Laptop GPU",
        cuda_cores=10496,
        memory_gb=24.0,
        memory_bus_bits=256,
        tdp_range=(95, 150),
        live_match_names=("NVIDIA GeForce RTX 5090 Laptop GPU",),
    ),
    "rtx_5080_laptop": _geforce_50_laptop(
        chip_id="rtx_5080_laptop",
        display_name="NVIDIA GeForce RTX 5080 Laptop GPU",
        cuda_cores=7680,
        memory_gb=16.0,
        memory_bus_bits=256,
        tdp_range=(80, 150),
        live_match_names=("NVIDIA GeForce RTX 5080 Laptop GPU",),
    ),
    "rtx_5070_ti_laptop": _geforce_50_laptop(
        chip_id="rtx_5070_ti_laptop",
        display_name="NVIDIA GeForce RTX 5070 Ti Laptop GPU",
        cuda_cores=5888,
        memory_gb=12.0,
        memory_bus_bits=192,
        tdp_range=(60, 115),
        live_match_names=("NVIDIA GeForce RTX 5070 Ti Laptop GPU",),
    ),
    "rtx_5070_laptop_12gb": _geforce_50_laptop(
        chip_id="rtx_5070_laptop_12gb",
        display_name="NVIDIA GeForce RTX 5070 Laptop GPU (12 GB)",
        cuda_cores=4608,
        memory_gb=12.0,
        memory_bus_bits=128,
        tdp_range=(50, 100),
        live_match_names=("NVIDIA GeForce RTX 5070 Laptop GPU",),
        live_match_policy="requires_vram",
        notes=(
            "12 GB GDDR7 laptop variant listed in NVIDIA's laptop comparison table alongside "
            "8 GB GDDR7; distinguish live devices strictly by VRAM capacity."
        ),
    ),
    "rtx_5070_laptop_8gb": _geforce_50_laptop(
        chip_id="rtx_5070_laptop_8gb",
        display_name="NVIDIA GeForce RTX 5070 Laptop GPU (8 GB)",
        cuda_cores=4608,
        memory_gb=8.0,
        memory_bus_bits=128,
        tdp_range=(50, 100),
        live_match_names=("NVIDIA GeForce RTX 5070 Laptop GPU",),
        live_match_policy="requires_vram",
        notes=(
            "8 GB GDDR7 laptop variant listed in NVIDIA's laptop comparison table alongside "
            "12 GB GDDR7; distinguish live devices strictly by VRAM capacity."
        ),
    ),
    "rtx_5060_laptop": _geforce_50_laptop(
        chip_id="rtx_5060_laptop",
        display_name="NVIDIA GeForce RTX 5060 Laptop GPU",
        cuda_cores=3328,
        memory_gb=8.0,
        memory_bus_bits=128,
        tdp_range=(45, 100),
        live_match_names=("NVIDIA GeForce RTX 5060 Laptop GPU",),
    ),
    "rtx_5050_laptop": _geforce_50_laptop(
        chip_id="rtx_5050_laptop",
        display_name="NVIDIA GeForce RTX 5050 Laptop GPU",
        cuda_cores=2560,
        memory_gb=8.0,
        memory_bus_bits=128,
        tdp_range=(35, 100),
        live_match_names=("NVIDIA GeForce RTX 5050 Laptop GPU",),
        notes=(
            "Official laptop RTX 5050 uses 8 GB GDDR7 (unlike desktop RTX 5050's GDDR6). "
            "Memory bandwidth and L2 unpublished in NVIDIA's laptop table."
        ),
    ),

    # =======================================================================
    # BLACKWELL — OFFICIAL WORKSTATION LAPTOP RTX PRO (sm_120, CC 12.0)
    # =======================================================================
    "rtx_pro_5000_blackwell_laptop": _pro_laptop(
        chip_id="rtx_pro_5000_blackwell_laptop",
        display_name="NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU",
        arch="sm_120",
        cc="12.0",
        family="Blackwell",
        cuda_cores=10496,
        memory_gb=24.0,
        memory_bus_bits=256,
        memory_type="GDDR7",
        memory_ecc=True,
        peak_dram_bw_gbs=896.0,
        tdp_range=(95, 175),
        wp_url=SRC_RTX_BLACKWELL_WP,
        wp_page="pp. 10, 46",
        live_match_names=(
            "NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU",
            "NVIDIA RTX PRO 5000 Blackwell Laptop GPU",
        ),
    ),
    "rtx_pro_4000_blackwell_laptop": _pro_laptop(
        chip_id="rtx_pro_4000_blackwell_laptop",
        display_name="NVIDIA RTX PRO 4000 Blackwell Generation Laptop GPU",
        arch="sm_120",
        cc="12.0",
        family="Blackwell",
        cuda_cores=7680,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR7",
        memory_ecc=True,
        peak_dram_bw_gbs=896.0,
        tdp_range=(80, 175),
        wp_url=SRC_RTX_BLACKWELL_WP,
        wp_page="pp. 10, 46",
        live_match_names=(
            "NVIDIA RTX PRO 4000 Blackwell Generation Laptop GPU",
            "NVIDIA RTX PRO 4000 Blackwell Laptop GPU",
        ),
    ),
    "rtx_pro_3000_blackwell_laptop": _pro_laptop(
        chip_id="rtx_pro_3000_blackwell_laptop",
        display_name="NVIDIA RTX PRO 3000 Blackwell Generation Laptop GPU",
        arch="sm_120",
        cc="12.0",
        family="Blackwell",
        cuda_cores=5888,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR7",
        memory_ecc=True,
        peak_dram_bw_gbs=672.0,
        tdp_range=(60, 140),
        wp_url=SRC_RTX_BLACKWELL_WP,
        wp_page="pp. 10, 46",
        live_match_names=(
            "NVIDIA RTX PRO 3000 Blackwell Generation Laptop GPU",
            "NVIDIA RTX PRO 3000 Blackwell Laptop GPU",
        ),
    ),
    "rtx_pro_2000_blackwell_laptop": _pro_laptop(
        chip_id="rtx_pro_2000_blackwell_laptop",
        display_name="NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU",
        arch="sm_120",
        cc="12.0",
        family="Blackwell",
        cuda_cores=3328,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR7",
        memory_ecc=None,
        peak_dram_bw_gbs=384.0,
        tdp_range=(45, 115),
        wp_url=SRC_RTX_BLACKWELL_WP,
        wp_page="pp. 10, 46",
        live_match_names=(
            "NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU",
            "NVIDIA RTX PRO 2000 Blackwell Laptop GPU",
        ),
    ),
    "rtx_pro_1000_blackwell_laptop": _pro_laptop(
        chip_id="rtx_pro_1000_blackwell_laptop",
        display_name="NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU",
        arch="sm_120",
        cc="12.0",
        family="Blackwell",
        cuda_cores=2560,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR7",
        memory_ecc=None,
        peak_dram_bw_gbs=384.0,
        tdp_range=(35, 115),
        wp_url=SRC_RTX_BLACKWELL_WP,
        wp_page="pp. 10, 46",
        live_match_names=(
            "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU",
            "NVIDIA RTX PRO 1000 Blackwell Laptop GPU",
        ),
    ),
    "rtx_pro_500_blackwell_laptop": _pro_laptop(
        chip_id="rtx_pro_500_blackwell_laptop",
        display_name="NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU",
        arch="sm_120",
        cc="12.0",
        family="Blackwell",
        cuda_cores=1792,
        memory_gb=6.0,
        memory_bus_bits=96,
        memory_type="GDDR7",
        memory_ecc=None,
        peak_dram_bw_gbs=288.0,
        tdp_range=(35, 75),
        wp_url=SRC_RTX_BLACKWELL_WP,
        wp_page="pp. 10, 46",
        live_match_names=(
            "NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU",
            "NVIDIA RTX PRO 500 Blackwell Laptop GPU",
        ),
    ),

    # =======================================================================
    # ADA LOVELACE — DESKTOP GEFORCE RTX 40-SERIES (sm_89, CC 8.9)
    # =======================================================================
    "rtx_4090": ChipProfile(
        chip_id="rtx_4090",
        display_name="NVIDIA GeForce RTX 4090",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=128,
        cuda_cores=16384,
        l2_cache_mib=72.0,
        peak_dram_bw_gbs=1008.0,
        memory_gb=24.0,
        memory_bus_bits=384,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=450,
        notes="AD102 desktop flagship (128 SMs, 73,728 KB = 72 MiB L2, 1,008 GB/s GDDR6X).",
        spec_provenance=(
            f"{SRC_ADA_WP} (Appendix A Table 2, pp. 29-31); "
            f"{SRC_RTX_BLACKWELL_WP} (Table 3, pp. 46-48); {SRC_RTX_4090} (Full Specs)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_4090} (Full Specs) & {SRC_CUDA_GPUS} (row 8.9)",
            cores_src=f"{SRC_ADA_WP} (Table 2, p. 29) & {SRC_RTX_4090}",
            sm_src=f"{SRC_ADA_WP} (Table 2, p. 29: 128 SMs)",
            mem_gb_src=f"{SRC_ADA_WP} (Table 2, p. 30) & {SRC_RTX_4090}",
            mem_bus_src=f"{SRC_ADA_WP} (Table 2, p. 30) & {SRC_RTX_4090}",
            mem_type_src=f"{SRC_ADA_WP} (Table 2, p. 30) & {SRC_RTX_4090}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 3, p. 47: 1008 GB/sec)",
            l2_src=f"{SRC_ADA_WP} (Table 2, p. 31: 73728 KB = 72 MiB)",
            tdp_src=f"{SRC_ADA_WP} (Table 2, p. 31: 450 W) & {SRC_RTX_4090}",
        ),
        live_match_names=("NVIDIA GeForce RTX 4090",),
    ),
    "rtx_4090_d": ChipProfile(
        chip_id="rtx_4090_d",
        display_name="NVIDIA GeForce RTX 4090 D",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=114,
        cuda_cores=14592,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=24.0,
        memory_bus_bits=384,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=425,
        notes=(
            "China-region AD102 variant (14,592 CUDA cores = 114 SMs, 425 W TGP). "
            "Bandwidth and L2 cache are not published on nvidia.cn's spec table."
        ),
        spec_provenance=f"{SRC_RTX_4090_D} (Full Specs table); {SRC_ADA_WP} (128 cores/SM)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_4090_D} (CUDA 8.9)",
            cores_src=f"{SRC_RTX_4090_D} (14,592 CUDA cores)",
            sm_src=_sm_derived(14592, 128, f"{SRC_RTX_4090_D} (Full Specs)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_RTX_4090_D} (24 GB GDDR6X)",
            mem_bus_src=f"{SRC_RTX_4090_D} (384-bit)",
            mem_type_src=f"{SRC_RTX_4090_D} (GDDR6X)",
            tdp_src=f"{SRC_RTX_4090_D} (425 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 4090 D",),
    ),
    "rtx_4080_super": ChipProfile(
        chip_id="rtx_4080_super",
        display_name="NVIDIA GeForce RTX 4080 SUPER",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=80,
        cuda_cores=10240,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=320,
        notes=(
            "Full AD103 refresh (10,240 CUDA cores = 80 SMs, 320 W TGP). Peak bandwidth and L2 "
            "cache are not published in NVIDIA's rtx-4080-family spec table."
        ),
        spec_provenance=f"{SRC_RTX_4080_FAM} (Full Specs table); {SRC_CUDA_GPUS} (row 8.9)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_4080_FAM} (Full Specs: Ada Lovelace) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)",
            cores_src=f"{SRC_RTX_4080_FAM} (Full Specs: 10240)",
            sm_src=_sm_derived(10240, 128, f"{SRC_RTX_4080_FAM} (Full Specs)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_RTX_4080_FAM} (Full Specs: 16 GB GDDR6X)",
            mem_bus_src=f"{SRC_RTX_4080_FAM} (Full Specs: 256-bit)",
            mem_type_src=f"{SRC_RTX_4080_FAM} (Full Specs: GDDR6X)",
            tdp_src=f"{SRC_RTX_4080_FAM} (Full Specs: 320 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 4080 SUPER",),
    ),
    "rtx_4080": ChipProfile(
        chip_id="rtx_4080",
        display_name="NVIDIA GeForce RTX 4080",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=76,
        cuda_cores=9728,
        l2_cache_mib=64.0,
        peak_dram_bw_gbs=716.8,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=320,
        notes="AD103 desktop card (76 SMs, 65,536 KB = 64 MiB L2, 716.8 GB/s GDDR6X).",
        spec_provenance=(
            f"{SRC_ADA_WP} (Appendix B, pp. 32-34); "
            f"{SRC_RTX_BLACKWELL_WP} (Table 4, pp. 49-51); {SRC_RTX_4080_FAM}"
        ),
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_4080_FAM} (Full Specs: Ada Lovelace) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)",
            cores_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 49) & {SRC_RTX_4080_FAM}",
            sm_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 49: 76 SMs)",
            mem_gb_src=f"{SRC_ADA_WP} (Appendix B, p. 34) & {SRC_RTX_4080_FAM}",
            mem_bus_src=f"{SRC_ADA_WP} (Appendix B, p. 34) & {SRC_RTX_4080_FAM}",
            mem_type_src=f"{SRC_ADA_WP} (Appendix B, p. 34) & {SRC_RTX_4080_FAM}",
            bw_src=f"{SRC_ADA_WP} (Appendix B, p. 34: 716.8 GB/sec)",
            l2_src=f"{SRC_ADA_WP} (Appendix B, p. 34: 65536 KB = 64 MiB)",
            tdp_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 51: 320 W) & {SRC_RTX_4080_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 4080",),
    ),
    "rtx_4070_ti_super": ChipProfile(
        chip_id="rtx_4070_ti_super",
        display_name="NVIDIA GeForce RTX 4070 Ti SUPER",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=66,
        cuda_cores=8448,
        l2_cache_mib=None,
        peak_dram_bw_gbs=672.0,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=285,
        notes=(
            "AD103-based 16 GB / 256-bit refresh (8,448 CUDA cores = 66 SMs, 672 GB/s). "
            "L2 cache unpublished in NVIDIA's product page and SUPER launch release."
        ),
        spec_provenance=f"{SRC_RTX_4070_FAM} (Full Specs); {SRC_RTX_40_SUPER_NEWS} (672 GB/sec)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_4070_FAM} (Full Specs: Ada Lovelace) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)",
            cores_src=f"{SRC_RTX_4070_FAM} (Full Specs: 8448)",
            sm_src=_sm_derived(8448, 128, f"{SRC_RTX_4070_FAM} (Full Specs)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_RTX_4070_FAM} (Full Specs: 16 GB GDDR6X)",
            mem_bus_src=f"{SRC_RTX_4070_FAM} (Full Specs: 256-bit)",
            mem_type_src=f"{SRC_RTX_4070_FAM} (Full Specs: GDDR6X)",
            bw_src=f"{SRC_RTX_40_SUPER_NEWS} (672 GB/sec)",
            tdp_src=f"{SRC_RTX_4070_FAM} (Full Specs: 285 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 4070 Ti SUPER",),
    ),
    "rtx_4070_ti": ChipProfile(
        chip_id="rtx_4070_ti",
        display_name="NVIDIA GeForce RTX 4070 Ti",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=60,
        cuda_cores=7680,
        l2_cache_mib=48.0,
        peak_dram_bw_gbs=504.0,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=285,
        notes="Full AD104 desktop card (60 SMs, 49,152 KB = 48 MiB L2, 504 GB/s GDDR6X).",
        spec_provenance=(
            f"{SRC_RTX_BLACKWELL_WP} (Appendix B Table 5, pp. 51-53); "
            f"{SRC_RTX_4070_FAM} (Full Specs)"
        ),
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_4070_FAM} (Full Specs: Ada Lovelace) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)",
            cores_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52) & {SRC_RTX_4070_FAM}",
            sm_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 51: 60 SMs)",
            mem_gb_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52) & {SRC_RTX_4070_FAM}",
            mem_bus_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52) & {SRC_RTX_4070_FAM}",
            mem_type_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52) & {SRC_RTX_4070_FAM}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52: 504 GB/sec)",
            l2_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 53: 49152 KB = 48 MiB)",
            tdp_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 53: 285 W) & {SRC_RTX_4070_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 4070 Ti",),
    ),
    "rtx_4070_super": ChipProfile(
        chip_id="rtx_4070_super",
        display_name="NVIDIA GeForce RTX 4070 SUPER",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=56,
        cuda_cores=7168,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=220,
        notes=(
            "AD104 refresh (7,168 CUDA cores = 56 SMs, 220 W TGP). Peak bandwidth and L2 cache "
            "are not published in NVIDIA's rtx-4070-family spec table."
        ),
        spec_provenance=f"{SRC_RTX_4070_FAM} (Full Specs table); {SRC_CUDA_GPUS} (row 8.9)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_4070_FAM} (Full Specs: Ada Lovelace) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)",
            cores_src=f"{SRC_RTX_4070_FAM} (Full Specs: 7168)",
            sm_src=_sm_derived(7168, 128, f"{SRC_RTX_4070_FAM} (Full Specs)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_RTX_4070_FAM} (Full Specs: 12 GB GDDR6X)",
            mem_bus_src=f"{SRC_RTX_4070_FAM} (Full Specs: 192-bit)",
            mem_type_src=f"{SRC_RTX_4070_FAM} (Full Specs: GDDR6X)",
            tdp_src=f"{SRC_RTX_4070_FAM} (Full Specs: 220 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 4070 SUPER",),
    ),
    "rtx_4070_gddr6x": ChipProfile(
        chip_id="rtx_4070_gddr6x",
        display_name="NVIDIA GeForce RTX 4070 (GDDR6X)",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=46,
        cuda_cores=5888,
        l2_cache_mib=36.0,
        peak_dram_bw_gbs=504.0,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=200,
        notes=(
            "Original 12 GB GDDR6X GeForce RTX 4070 (504 GB/s, 36,864 KB = 36 MiB L2). Because "
            "NVIDIA later shipped a 12 GB GDDR6 RTX 4070 with identical device name and VRAM, "
            "live resolution requires memory_type to disambiguate."
        ),
        spec_provenance=(
            f"{SRC_RTX_BLACKWELL_WP} (Appendix C Table 6, pp. 54-56); "
            f"{SRC_RTX_4070_FAM} (Full Specs: 12 GB GDDR6 / 12 GB GDDR6X)"
        ),
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_4070_FAM} (Full Specs: Ada Lovelace) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)",
            cores_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 54) & {SRC_RTX_4070_FAM}",
            sm_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 54: 46 SMs)",
            mem_gb_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 55) & {SRC_RTX_4070_FAM}",
            mem_bus_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 55) & {SRC_RTX_4070_FAM}",
            mem_type_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 55: GDDR6X) & {SRC_RTX_4070_FAM}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 55: 504 GB/sec)",
            l2_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 56: 36864 KB = 36 MiB)",
            tdp_src=f"{SRC_RTX_BLACKWELL_WP} (Table 6, p. 56: 200 W) & {SRC_RTX_4070_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 4070",),
        live_match_policy="requires_memory_type",
    ),
    "rtx_4070_gddr6": ChipProfile(
        chip_id="rtx_4070_gddr6",
        display_name="NVIDIA GeForce RTX 4070 (GDDR6)",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=46,
        cuda_cores=5888,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=200,
        notes=(
            "12 GB GDDR6 variant listed in NVIDIA's official RTX 4070 spec table ('12 GB GDDR6 / "
            "12 GB GDDR6X'). NVIDIA's product page does not separately publish GDDR6 bandwidth or L2; "
            "live resolution requires memory_type to disambiguate from GDDR6X."
        ),
        spec_provenance=f"{SRC_RTX_4070_FAM} (Full Specs table); {SRC_CUDA_GPUS} (row 8.9)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_4070_FAM} (Full Specs: Ada Lovelace) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)",
            cores_src=f"{SRC_RTX_4070_FAM} (Full Specs: 5888)",
            sm_src=_sm_derived(5888, 128, f"{SRC_RTX_4070_FAM} (Full Specs)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_RTX_4070_FAM} (Full Specs: 12 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_4070_FAM} (Full Specs: 192-bit)",
            mem_type_src=f"{SRC_RTX_4070_FAM} (Full Specs: GDDR6)",
            tdp_src=f"{SRC_RTX_4070_FAM} (Full Specs: 200 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 4070",),
        live_match_policy="requires_memory_type",
    ),
    "rtx_4060_ti_16gb": ChipProfile(
        chip_id="rtx_4060_ti_16gb",
        display_name="NVIDIA GeForce RTX 4060 Ti (16 GB)",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=34,
        cuda_cores=4352,
        l2_cache_mib=32.0,
        peak_dram_bw_gbs=None,
        memory_gb=16.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=165,
        notes=(
            "16 GB variant (165 W TGP, 32 MB L2 per NVIDIA launch release PDF). Distinguish live "
            "devices from 8 GB strictly by VRAM capacity. Bandwidth omitted from NVIDIA spec table."
        ),
        spec_provenance=(
            f"{SRC_RTX_4060_FAM} (Full Specs table: TGP 165 or 160 W); "
            f"{SRC_RTX_4060_NEWS_PDF} (p. 1: 32MB L2 cache)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_4060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.9)",
            cores_src=f"{SRC_RTX_4060_FAM} (Full Specs: 4352)",
            sm_src=_sm_derived(4352, 128, f"{SRC_RTX_4060_FAM} (Full Specs)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_RTX_4060_FAM} (Full Specs: 16 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_4060_FAM} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_4060_FAM} (Full Specs: GDDR6)",
            l2_src=f"{SRC_RTX_4060_NEWS_PDF} (p. 1: 32MB of L2 cache)",
            tdp_src=f"{SRC_RTX_4060_FAM} (Full Specs: 165 W for 16 GB)",
        ),
        live_match_names=("NVIDIA GeForce RTX 4060 Ti",),
        live_match_policy="requires_vram",
    ),
    "rtx_4060_ti_8gb": ChipProfile(
        chip_id="rtx_4060_ti_8gb",
        display_name="NVIDIA GeForce RTX 4060 Ti (8 GB)",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=34,
        cuda_cores=4352,
        l2_cache_mib=32.0,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=160,
        notes=(
            "8 GB variant (160 W TGP, 32 MB L2 per NVIDIA launch release PDF). Distinguish live "
            "devices from 16 GB strictly by VRAM capacity. Bandwidth omitted from NVIDIA spec table."
        ),
        spec_provenance=(
            f"{SRC_RTX_4060_FAM} (Full Specs table: TGP 165 or 160 W); "
            f"{SRC_RTX_4060_NEWS_PDF} (p. 1: 32MB L2 cache)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_4060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.9)",
            cores_src=f"{SRC_RTX_4060_FAM} (Full Specs: 4352)",
            sm_src=_sm_derived(4352, 128, f"{SRC_RTX_4060_FAM} (Full Specs)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_RTX_4060_FAM} (Full Specs: 8 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_4060_FAM} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_4060_FAM} (Full Specs: GDDR6)",
            l2_src=f"{SRC_RTX_4060_NEWS_PDF} (p. 1: 32MB of L2 cache)",
            tdp_src=f"{SRC_RTX_4060_FAM} (Full Specs: 160 W for 8 GB)",
        ),
        live_match_names=("NVIDIA GeForce RTX 4060 Ti",),
        live_match_policy="requires_vram",
    ),
    "rtx_4060": ChipProfile(
        chip_id="rtx_4060",
        display_name="NVIDIA GeForce RTX 4060",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=24,
        cuda_cores=3072,
        l2_cache_mib=24.0,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=115,
        notes="115 W desktop card (24 MB L2 per NVIDIA launch release PDF; bandwidth omitted from NVIDIA spec table).",
        spec_provenance=(
            f"{SRC_RTX_4060_FAM} (Full Specs table); "
            f"{SRC_RTX_4060_NEWS_PDF} (p. 1: 24MB L2 cache)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_4060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.9)",
            cores_src=f"{SRC_RTX_4060_FAM} (Full Specs: 3072)",
            sm_src=_sm_derived(3072, 128, f"{SRC_RTX_4060_FAM} (Full Specs)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_RTX_4060_FAM} (Full Specs: 8 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_4060_FAM} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_4060_FAM} (Full Specs: GDDR6)",
            l2_src=f"{SRC_RTX_4060_NEWS_PDF} (p. 1: 24MB of L2 cache)",
            tdp_src=f"{SRC_RTX_4060_FAM} (Full Specs: 115 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 4060",),
    ),

    # =======================================================================
    # ADA LOVELACE — WORKSTATION RTX ADA (sm_89, CC 8.9)
    # =======================================================================
    "rtx_6000_ada": _workstation_datasheet_profile(
        chip_id="rtx_6000_ada",
        display_name="NVIDIA RTX 6000 Ada Generation",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=18176,
        memory_gb=48.0,
        memory_bus_bits=384,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=960.0,
        tdp_watts=300,
        ds_url=SRC_RTX_6000_ADA_DS,
        ds_loc="Technical Specifications table, p. 2 (2647623. Feb23)",
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        notes=(
            "48 GB GDDR6 ECC workstation flagship (960 GB/s, 300 W TBP). L2 cache is not "
            "explicitly published in the RTX 6000 Ada datasheet (confirm via --live)."
        ),
        live_match_names=("NVIDIA RTX 6000 Ada Generation",),
    ),
    "rtx_5000_ada": _workstation_datasheet_profile(
        chip_id="rtx_5000_ada",
        display_name="NVIDIA RTX 5000 Ada Generation",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=12800,
        memory_gb=32.0,
        memory_bus_bits=256,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=576.0,
        tdp_watts=250,
        ds_url=SRC_RTX_5000_ADA_DS,
        ds_loc="Specifications table, p. 2 (2898211. Aug23)",
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        notes="32 GB GDDR6 ECC workstation card (576 GB/s, 250 W TBP). L2 cache unpublished in datasheet.",
        live_match_names=("NVIDIA RTX 5000 Ada Generation",),
    ),
    "rtx_4500_ada": _workstation_datasheet_profile(
        chip_id="rtx_4500_ada",
        display_name="NVIDIA RTX 4500 Ada Generation",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=7680,
        memory_gb=24.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=432.0,
        tdp_watts=210,
        ds_url=SRC_RTX_4500_ADA_DS,
        ds_loc="Specifications table, p. 2 (2895216. OCT23)",
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        notes="24 GB GDDR6 ECC workstation card (432 GB/s, 210 W TBP). L2 cache unpublished in datasheet.",
        live_match_names=("NVIDIA RTX 4500 Ada Generation",),
    ),
    "rtx_4000_ada": _workstation_datasheet_profile(
        chip_id="rtx_4000_ada",
        display_name="NVIDIA RTX 4000 Ada Generation",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=6144,
        memory_gb=20.0,
        memory_bus_bits=160,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=360.0,
        tdp_watts=130,
        ds_url=SRC_RTX_4000_ADA_DS,
        ds_loc="Specifications table, p. 2 (2895141. SEP23)",
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        notes="Single-slot 130 W workstation card (360 GB/s). Distinct from RTX 4000 SFF Ada (70 W, 280 GB/s).",
        live_match_names=("NVIDIA RTX 4000 Ada Generation",),
    ),
    "rtx_4000_sff_ada": _workstation_datasheet_profile(
        chip_id="rtx_4000_sff_ada",
        display_name="NVIDIA RTX 4000 SFF Ada Generation",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=6144,
        memory_gb=20.0,
        memory_bus_bits=160,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=280.0,
        tdp_watts=70,
        ds_url=SRC_RTX_4000_SFF_ADA_DS,
        ds_loc="Specifications table, p. 2 (2742450. APR23)",
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        notes="70 W low-profile SFF workstation card (280 GB/s vs full-size 360 GB/s). L2 cache unpublished in datasheet.",
        live_match_names=("NVIDIA RTX 4000 SFF Ada Generation",),
    ),
    "rtx_2000_ada": ChipProfile(
        chip_id="rtx_2000_ada",
        display_name="NVIDIA RTX 2000 Ada Generation",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="workstation_rtx",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=16.0,
        memory_bus_bits=None,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=70,
        notes=(
            "16 GB GDDR6 ECC, 70 W low-profile card verified on NVIDIA product page and desktop "
            "comparison table. Direct nvidia.com datasheet PDF is not served without third-party "
            "partner mirrors, so CUDA cores, SM count, bus width, bandwidth, and L2 are left unknown."
        ),
        spec_provenance=(
            f"{SRC_RTX_2000_ADA_PAGE} (Specifications table); "
            f"{SRC_PRO_DESKTOP} (Ada comparison table); {SRC_CUDA_GPUS} (row 8.9)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.9)",
            mem_gb_src=f"{SRC_RTX_2000_ADA_PAGE} (Specifications table: 16GB GDDR6 with ECC)",
            mem_type_src=f"{SRC_RTX_2000_ADA_PAGE} (Specifications table: GDDR6)",
            ecc_src=f"{SRC_RTX_2000_ADA_PAGE} (Specifications table: 16GB GDDR6 with error-correcting code (ECC))",
            tdp_src=f"{SRC_RTX_2000_ADA_PAGE} (Specifications table: 70 W)",
        ),
        live_match_names=("NVIDIA RTX 2000 Ada Generation",),
    ),
    "rtx_2000e_ada": ChipProfile(
        chip_id="rtx_2000e_ada",
        display_name="NVIDIA RTX 2000E Ada Generation",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="workstation_rtx",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=None,
        memory_bus_bits=None,
        memory_type=None,
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Distinct single-slot/embedded Ada workstation identity confirmed in NVIDIA 575.64 "
            "driver supportedchips tables (PCI ID 28B0 subsys 10DE 1871 / 103C 1871 / 17AA 1871, "
            "distinct from RTX 2000 Ada Generation subsys 1870). No standalone public nvidia.com "
            "datasheet table is directly served, so all unpublished hardware fields remain null."
        ),
        spec_provenance=(
            f"{SRC_DRIVER_SOLARIS_575} & {SRC_DRIVER_LINUX_575} "
            f"(PCI ID 28B0 subsys 1871: NVIDIA RTX 2000E Ada Generation); {SRC_CUDA_GPUS} (row 8.9)"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_DC_RELNOTES_620} (NVIDIA RTX 2000E Ada Generation: NVIDIA Ada Lovelace) & "
                f"{SRC_DRIVER_SOLARIS_575} (PCI ID 28B0) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)"
            ),
        ),
        live_match_names=("NVIDIA RTX 2000E Ada Generation",),
    ),
    "rtx_5880_ada": ChipProfile(
        chip_id="rtx_5880_ada",
        display_name="NVIDIA RTX 5880 Ada Generation",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="workstation_rtx",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=48.0,
        memory_bus_bits=None,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=285,
        notes=(
            "Export-compliant dual-slot active Ada workstation GPU (48 GB GDDR6 ECC, 285 W) "
            "verified on NVIDIA's official RTX 5880 Ada product page, vGPU Ada reference, and "
            "575.64 driver supportedchips tables (PCI ID 26B3). CUDA cores, SM count, bus width, "
            "peak bandwidth, and L2 cache are not published in the static nvidia.com spec table "
            "and remain null in unknown_fields."
        ),
        spec_provenance=(
            f"{SRC_RTX_5880_ADA_PAGE} (Specifications section: 48GB GDDR6 with ECC, 285 W); "
            f"{SRC_DRIVER_SOLARIS_575} (PCI ID 26B3); {SRC_VGPU_ADA_REF} (Ada Lovelace list)"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_RTX_5880_ADA_PAGE} (Ada Lovelace Architecture) & "
                f"{SRC_DC_RELNOTES_620} (NVIDIA RTX 5880 Ada Generation: NVIDIA Ada Lovelace) & "
                f"{SRC_VGPU_ADA_REF} -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)"
            ),
            mem_gb_src=f"{SRC_RTX_5880_ADA_PAGE} (Specifications: 48GB GDDR6 with ECC)",
            mem_type_src=f"{SRC_RTX_5880_ADA_PAGE} (Specifications: GDDR6 with ECC)",
            ecc_src=f"{SRC_RTX_5880_ADA_PAGE} (Specifications: 48GB GDDR6 with error-correcting code (ECC))",
            tdp_src=f"{SRC_RTX_5880_ADA_PAGE} (Specifications: 285 W Max Power Consumption)",
        ),
        live_match_names=("NVIDIA RTX 5880 Ada Generation", "NVIDIA RTX 5880 Ada"),
    ),

    # =======================================================================
    # ADA LOVELACE — DATACENTER (sm_89, CC 8.9)
    # =======================================================================
    "l40s": ChipProfile(
        chip_id="l40s",
        display_name="NVIDIA L40S",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="datacenter",
        support_tier="supported",
        sm_count=142,
        cuda_cores=18176,
        l2_cache_mib=None,
        peak_dram_bw_gbs=864.0,
        memory_gb=48.0,
        memory_bus_bits=None,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=350,
        notes=(
            "350 W passive datacenter card (18,176 CUDA cores, 48 GB GDDR6 ECC, 864 GB/s). "
            "Memory bus width and L2 cache are not explicitly printed on NVIDIA's L40S product page."
        ),
        spec_provenance=f"{SRC_L40S_PAGE} (Specifications table); {SRC_CUDA_GPUS} (row 8.9)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.9)",
            cores_src=f"{SRC_L40S_PAGE} (Specifications table: 18,176)",
            sm_src=_sm_derived(18176, 128, f"{SRC_L40S_PAGE} (Specifications table)", SRC_ADA_WP, "pp. 11, 29"),
            mem_gb_src=f"{SRC_L40S_PAGE} (Specifications table: 48GB GDDR6 with ECC)",
            mem_type_src=f"{SRC_L40S_PAGE} (Specifications table: GDDR6)",
            ecc_src=f"{SRC_L40S_PAGE} (Specifications table: 48GB GDDR6 with ECC)",
            bw_src=f"{SRC_L40S_PAGE} (Specifications table: 864GB/s)",
            tdp_src=f"{SRC_L40S_PAGE} (Specifications table: 350W)",
        ),
        live_match_names=("NVIDIA L40S",),
    ),
    "l40": ChipProfile(
        chip_id="l40",
        display_name="NVIDIA L40",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="datacenter",
        support_tier="supported",
        sm_count=142,
        cuda_cores=18176,
        l2_cache_mib=96.0,
        peak_dram_bw_gbs=864.0,
        memory_gb=48.0,
        memory_bus_bits=384,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=300,
        tdp_range_watts=(100, 300),
        notes="300 W passive datacenter card (142 SMs, 98,304 KB = 96 MiB L2, 864 GB/s GDDR6 ECC).",
        spec_provenance=(
            f"{SRC_L40_DS} (Technical Specifications, p. 2); "
            f"{SRC_L40_PB} (PB-11131-001_v03, Table 1-2, pp. 2-3); "
            f"{SRC_L40_PAGE} (Specifications: 48 GB GDDR6 with ECC); "
            f"{SRC_ADA_WP} (Appendix C, p. 37)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.9)",
            cores_src=f"{SRC_L40_DS} (p. 2) & {SRC_ADA_WP} (Appendix C, p. 37: 18176)",
            sm_src=f"{SRC_ADA_WP} (Appendix C, p. 37: 142 SMs)",
            mem_gb_src=f"{SRC_L40_DS} (p. 2: 48GB GDDR6 with ECC)",
            mem_bus_src=f"{SRC_L40_PB} (PB-11131-001_v03 Table 2: 384-bit)",
            mem_type_src=f"{SRC_L40_DS} (p. 2: GDDR6)",
            ecc_src=f"{SRC_L40_PB} (ECC support: Enabled (default)) & {SRC_L40_PAGE} (48 GB GDDR6 with ECC)",
            bw_src=f"{SRC_L40_DS} (p. 2: 864GB/s) & {SRC_ADA_WP} (p. 37)",
            l2_src=f"{SRC_ADA_WP} (Appendix C, p. 37: 98304 KB = 96 MiB)",
            tdp_src=f"{SRC_L40_DS} (p. 2: 300W) & {SRC_L40_PB} (Table 1 p. 2: 100-300 W)",
        ),
        live_match_names=("NVIDIA L40",),
    ),
    "l4": ChipProfile(
        chip_id="l4",
        display_name="NVIDIA L4",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="datacenter",
        support_tier="supported",
        sm_count=58,
        cuda_cores=7424,
        l2_cache_mib=48.0,
        peak_dram_bw_gbs=300.0,
        memory_gb=24.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=72,
        tdp_range_watts=(40, 72),
        notes=(
            "72 W low-profile single-slot passive card (58 SMs, 24 GB GDDR6 ECC, 192-bit, "
            "49,152 KB = 48 MiB L2, 300 GB/s, 40-72 W configurable TDP)."
        ),
        spec_provenance=(
            f"{SRC_L4_PB} (PB-11316-001_v01, Tables 1-3, pp. 5-7); "
            f"{SRC_ADA_WP} (Appendix D Table 5, pp. 39-40)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.9)",
            cores_src=f"{SRC_ADA_WP} (Appendix D Table 5, p. 39: 7424)",
            sm_src=f"{SRC_ADA_WP} (Appendix D Table 5, p. 39: 58 SMs)",
            mem_gb_src=f"{SRC_L4_PB} (PB-11316-001_v01 Table 2: 24 GB) & {SRC_ADA_WP} (p. 40)",
            mem_bus_src=f"{SRC_L4_PB} (PB-11316-001_v01 Table 2: 192 bits)",
            mem_type_src=f"{SRC_L4_PB} (PB-11316-001_v01 Table 2: GDDR6)",
            ecc_src=(
                f"{SRC_L4_PB} (PB-11316-001_v01 Table 3, p. 7: ECC support Enabled by default) "
                f"& {SRC_ADA_WP} (Appendix D Table 5, p. 40: ECC)"
            ),
            bw_src=f"{SRC_L4_PB} (PB-11316-001_v01 Table 2: 300 GB/sec) & {SRC_ADA_WP} (p. 40)",
            l2_src=f"{SRC_ADA_WP} (Appendix D Table 5, p. 40: 49152 KB = 48 MiB)",
            tdp_src=f"{SRC_L4_PB} (PB-11316-001_v01 Table 1: 72 W default/max, 40 W min)",
        ),
        live_match_names=("NVIDIA L4",),
    ),
    "l20": ChipProfile(
        chip_id="l20",
        display_name="NVIDIA L20",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="datacenter",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=None,
        memory_bus_bits=None,
        memory_type=None,
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Distinct Ada Lovelace datacenter identity confirmed in NVIDIA AI Enterprise vGPU "
            "reference (Ada Lovelace boards list) and NVIDIA 575.64 driver supportedchips tables "
            "(PCI ID 26BA). NVIDIA does not publish a standalone public hardware datasheet for L20, "
            "and vGPU profile framebuffers (up to L20-48C) are NOT equated with physical GPU memory; "
            "all unpublished physical specs remain null in unknown_fields."
        ),
        spec_provenance=(
            f"{SRC_VGPU_ADA_REF} (Ada Lovelace boards list); "
            f"{SRC_DRIVER_SOLARIS_575} & {SRC_DRIVER_LINUX_575} (PCI ID 26BA: NVIDIA L20)"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_VGPU_ADA_REF} & {SRC_DC_RELNOTES_620} "
                f"(NVIDIA Ada Lovelace architecture) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)"
            ),
        ),
        live_match_names=("NVIDIA L20",),
    ),
    "l20_liquid_cooled": ChipProfile(
        chip_id="l20_liquid_cooled",
        display_name="NVIDIA L20 Liquid-Cooled",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="datacenter",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=None,
        memory_bus_bits=None,
        memory_type=None,
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Distinct liquid-cooled Ada Lovelace datacenter identity explicitly listed alongside "
            "NVIDIA L20 in NVIDIA AI Enterprise vGPU reference (Table 140). vGPU profile "
            "framebuffers are NOT equated with physical GPU memory; all unpublished physical "
            "hardware fields remain null in unknown_fields."
        ),
        spec_provenance=f"{SRC_VGPU_ADA_REF} (Ada Lovelace boards list & Table 140: NVIDIA L20 Liquid-Cooled)",
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_VGPU_ADA_REF} & {SRC_DC_RELNOTES_620} "
                f"(NVIDIA Ada Lovelace architecture) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)"
            ),
        ),
        live_match_names=("NVIDIA L20 Liquid-Cooled",),
    ),
    "l2": ChipProfile(
        chip_id="l2",
        display_name="NVIDIA L2",
        arch="sm_89",
        compute_capability="8.9",
        family="Ada Lovelace",
        segment="datacenter",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=None,
        memory_bus_bits=None,
        memory_type=None,
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Distinct Ada Lovelace datacenter identity confirmed in NVIDIA AI Enterprise vGPU "
            "reference (Ada Lovelace boards list & Table 142) and NVIDIA 575.64 driver "
            "supportedchips tables (PCI ID 27B6). NVIDIA does not publish a standalone public "
            "hardware datasheet for L2, and vGPU profile framebuffers (up to L2-24C) are NOT "
            "equated with physical GPU memory; all unpublished physical specs remain null."
        ),
        spec_provenance=(
            f"{SRC_VGPU_ADA_REF} (Ada Lovelace boards list & Table 142); "
            f"{SRC_DRIVER_SOLARIS_575} & {SRC_DRIVER_LINUX_575} (PCI ID 27B6: NVIDIA L2)"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_VGPU_ADA_REF} & {SRC_DC_RELNOTES_620} "
                f"(NVIDIA Ada Lovelace architecture) -> CC 8.9 per {SRC_CUDA_GPUS} (Ada Lovelace family)"
            ),
        ),
        live_match_names=("NVIDIA L2",),
    ),

    # =======================================================================
    # ADA LOVELACE — OFFICIAL LAPTOP GEFORCE RTX 40-SERIES (sm_89, CC 8.9)
    # =======================================================================
    "rtx_4090_laptop": _geforce_40_laptop(
        chip_id="rtx_4090_laptop",
        display_name="NVIDIA GeForce RTX 4090 Laptop GPU",
        cuda_cores=9728,
        memory_gb=16.0,
        memory_bus_bits=256,
        tdp_range=(80, 150),
        live_match_names=("NVIDIA GeForce RTX 4090 Laptop GPU",),
    ),
    "rtx_4080_laptop": _geforce_40_laptop(
        chip_id="rtx_4080_laptop",
        display_name="NVIDIA GeForce RTX 4080 Laptop GPU",
        cuda_cores=7424,
        memory_gb=12.0,
        memory_bus_bits=192,
        tdp_range=(60, 150),
        live_match_names=("NVIDIA GeForce RTX 4080 Laptop GPU",),
    ),
    "rtx_4070_laptop": _geforce_40_laptop(
        chip_id="rtx_4070_laptop",
        display_name="NVIDIA GeForce RTX 4070 Laptop GPU",
        cuda_cores=4608,
        memory_gb=8.0,
        memory_bus_bits=128,
        tdp_range=(35, 115),
        live_match_names=("NVIDIA GeForce RTX 4070 Laptop GPU",),
    ),
    "rtx_4060_laptop": _geforce_40_laptop(
        chip_id="rtx_4060_laptop",
        display_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        cuda_cores=3072,
        memory_gb=8.0,
        memory_bus_bits=128,
        tdp_range=(35, 115),
        live_match_names=("NVIDIA GeForce RTX 4060 Laptop GPU",),
    ),
    "rtx_4050_laptop": _geforce_40_laptop(
        chip_id="rtx_4050_laptop",
        display_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        cuda_cores=2560,
        memory_gb=6.0,
        memory_bus_bits=96,
        tdp_range=(35, 115),
        live_match_names=("NVIDIA GeForce RTX 4050 Laptop GPU",),
    ),

    # =======================================================================
    # ADA LOVELACE — OFFICIAL WORKSTATION LAPTOP RTX ADA (sm_89, CC 8.9)
    # =======================================================================
    "rtx_5000_ada_laptop": _pro_laptop(
        chip_id="rtx_5000_ada_laptop",
        display_name="NVIDIA RTX 5000 Ada Generation Laptop GPU",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=9728,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=576.0,
        tdp_range=(80, 175),
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        live_match_names=("NVIDIA RTX 5000 Ada Generation Laptop GPU",),
    ),
    "rtx_4000_ada_laptop": _pro_laptop(
        chip_id="rtx_4000_ada_laptop",
        display_name="NVIDIA RTX 4000 Ada Generation Laptop GPU",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=7424,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=432.0,
        tdp_range=(60, 175),
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        live_match_names=("NVIDIA RTX 4000 Ada Generation Laptop GPU",),
    ),
    "rtx_3500_ada_laptop": _pro_laptop(
        chip_id="rtx_3500_ada_laptop",
        display_name="NVIDIA RTX 3500 Ada Generation Laptop GPU",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=5120,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=432.0,
        tdp_range=(60, 140),
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        live_match_names=("NVIDIA RTX 3500 Ada Generation Laptop GPU",),
    ),
    "rtx_3000_ada_laptop": _pro_laptop(
        chip_id="rtx_3000_ada_laptop",
        display_name="NVIDIA RTX 3000 Ada Generation Laptop GPU",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=4608,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=256.0,
        tdp_range=(35, 140),
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        live_match_names=("NVIDIA RTX 3000 Ada Generation Laptop GPU",),
    ),
    "rtx_2000_ada_laptop": _pro_laptop(
        chip_id="rtx_2000_ada_laptop",
        display_name="NVIDIA RTX 2000 Ada Generation Laptop GPU",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=3072,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        peak_dram_bw_gbs=256.0,
        tdp_range=(35, 140),
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        live_match_names=("NVIDIA RTX 2000 Ada Generation Laptop GPU",),
    ),
    "rtx_1000_ada_laptop": _pro_laptop(
        chip_id="rtx_1000_ada_laptop",
        display_name="NVIDIA RTX 1000 Ada Generation Laptop GPU",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=2560,
        memory_gb=6.0,
        memory_bus_bits=96,
        memory_type="GDDR6",
        memory_ecc=None,
        peak_dram_bw_gbs=192.0,
        tdp_range=(35, 140),
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        live_match_names=("NVIDIA RTX 1000 Ada Generation Laptop GPU",),
    ),
    "rtx_500_ada_laptop": _pro_laptop(
        chip_id="rtx_500_ada_laptop",
        display_name="NVIDIA RTX 500 Ada Generation Laptop GPU",
        arch="sm_89",
        cc="8.9",
        family="Ada Lovelace",
        cuda_cores=2048,
        memory_gb=4.0,
        memory_bus_bits=64,
        memory_type="GDDR6",
        memory_ecc=None,
        peak_dram_bw_gbs=128.0,
        tdp_range=(35, 60),
        wp_url=SRC_ADA_WP,
        wp_page="pp. 11, 29",
        live_match_names=("NVIDIA RTX 500 Ada Generation Laptop GPU",),
    ),

    # =======================================================================
    # AMPERE — DESKTOP GEFORCE RTX 30-SERIES (sm_86, CC 8.6)
    # =======================================================================
    "rtx_3090_ti": ChipProfile(
        chip_id="rtx_3090_ti",
        display_name="NVIDIA GeForce RTX 3090 Ti",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=84,
        cuda_cores=10752,
        l2_cache_mib=6.0,
        peak_dram_bw_gbs=1008.0,
        memory_gb=24.0,
        memory_bus_bits=384,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=450,
        notes="Full GA102 desktop flagship (84 SMs, 6,144 KB = 6 MiB L2, 1,008 GB/s GDDR6X, 450 W).",
        spec_provenance=(
            f"{SRC_ADA_WP} (Appendix A Table 2, pp. 29-31); "
            f"{SRC_RTX_3090_FAM} (Full Specs); {SRC_CUDA_GPUS} (row 8.6)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3090_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_ADA_WP} (Table 2, p. 29: 10752) & {SRC_RTX_3090_FAM}",
            sm_src=f"{SRC_ADA_WP} (Table 2, p. 29: 84 SMs)",
            mem_gb_src=f"{SRC_ADA_WP} (Table 2, p. 30: 24 GB GDDR6X) & {SRC_RTX_3090_FAM}",
            mem_bus_src=f"{SRC_ADA_WP} (Table 2, p. 30: 384-bit) & {SRC_RTX_3090_FAM}",
            mem_type_src=f"{SRC_ADA_WP} (Table 2, p. 30: GDDR6X) & {SRC_RTX_3090_FAM}",
            bw_src=f"{SRC_ADA_WP} (Table 2, p. 30: 21 Gbps * 384-bit = 1008 GB/sec)",
            l2_src=f"{SRC_ADA_WP} (Table 2, p. 31: 6144 KB = 6 MiB)",
            tdp_src=f"{SRC_ADA_WP} (Table 2, p. 31: 450 W) & {SRC_RTX_3090_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 3090 Ti",),
    ),
    "rtx_3090": ChipProfile(
        chip_id="rtx_3090",
        display_name="NVIDIA GeForce RTX 3090",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=82,
        cuda_cores=10496,
        l2_cache_mib=6.0,
        peak_dram_bw_gbs=936.0,
        memory_gb=24.0,
        memory_bus_bits=384,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=350,
        notes="GA102 desktop card (82 SMs, 6,144 KB = 6 MiB L2, 936 GB/s GDDR6X, 350 W).",
        spec_provenance=(
            f"{SRC_AMPERE_GA102_WP} (Appendix A Table 9, pp. 44-45); "
            f"{SRC_RTX_BLACKWELL_WP} (Table 3, pp. 46-48); {SRC_RTX_3090_FAM}"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3090_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_AMPERE_GA102_WP} (Table 9, p. 44: 10496) & {SRC_RTX_3090_FAM}",
            sm_src=f"{SRC_AMPERE_GA102_WP} (Table 9, p. 44: 82 SMs)",
            mem_gb_src=f"{SRC_AMPERE_GA102_WP} (Table 9, p. 45) & {SRC_RTX_3090_FAM}",
            mem_bus_src=f"{SRC_AMPERE_GA102_WP} (Table 9, p. 45) & {SRC_RTX_3090_FAM}",
            mem_type_src=f"{SRC_AMPERE_GA102_WP} (Table 9, p. 45) & {SRC_RTX_3090_FAM}",
            bw_src=f"{SRC_AMPERE_GA102_WP} (Table 9, p. 45: 936 GB/sec)",
            l2_src=f"{SRC_AMPERE_GA102_WP} (Table 9, p. 45: 6144 KB = 6 MiB)",
            tdp_src=f"{SRC_AMPERE_GA102_WP} (Table 9, p. 45: 350 W) & {SRC_RTX_3090_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 3090",),
    ),
    "rtx_3080_ti": ChipProfile(
        chip_id="rtx_3080_ti",
        display_name="NVIDIA GeForce RTX 3080 Ti",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=80,
        cuda_cores=10240,
        l2_cache_mib=6.0,
        peak_dram_bw_gbs=912.0,
        memory_gb=12.0,
        memory_bus_bits=384,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=350,
        notes="GA102 desktop card (80 SMs, 6,144 KB = 6 MiB L2, 912 GB/s GDDR6X, 350 W).",
        spec_provenance=(
            f"{SRC_ADA_WP} (Appendix B, pp. 32-34); "
            f"{SRC_RTX_3080_FAM} (Full Specs); {SRC_CUDA_GPUS} (row 8.6)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3080_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_3080_FAM} (Full Specs: 10240)",
            sm_src=_sm_derived(10240, 128, f"{SRC_RTX_3080_FAM} (Full Specs)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_ADA_WP} (Appendix B, p. 34: 12 GB GDDR6X) & {SRC_RTX_3080_FAM}",
            mem_bus_src=f"{SRC_ADA_WP} (Appendix B, p. 34: 384-bit) & {SRC_RTX_3080_FAM}",
            mem_type_src=f"{SRC_ADA_WP} (Appendix B, p. 34: GDDR6X) & {SRC_RTX_3080_FAM}",
            bw_src=f"{SRC_ADA_WP} (Appendix B, p. 34: 912 GB/sec)",
            l2_src=f"{SRC_ADA_WP} (Appendix B, p. 34: 6144 KB = 6 MiB)",
            tdp_src=f"{SRC_RTX_3080_FAM} (Full Specs: 350 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3080 Ti",),
    ),
    "rtx_3080_12gb": ChipProfile(
        chip_id="rtx_3080_12gb",
        display_name="NVIDIA GeForce RTX 3080 (12 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=70,
        cuda_cores=8960,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=12.0,
        memory_bus_bits=384,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=350,
        notes=(
            "12 GB / 384-bit / 8,960-core variant (70 SMs, 350 W); distinguish live devices from "
            "the 10 GB / 320-bit / 68-SM variant strictly by VRAM/bus/SM count. Bandwidth and L2 "
            "omitted from NVIDIA's rtx-3080 spec table."
        ),
        spec_provenance=f"{SRC_RTX_3080_FAM} (Full Specs table: 8960/8704, 12GB/10GB, 384-bit/320-bit, 350W/320W)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3080_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_3080_FAM} (Full Specs: 8960)",
            sm_src=_sm_derived(8960, 128, f"{SRC_RTX_3080_FAM} (Full Specs)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_3080_FAM} (Full Specs: 12 GB GDDR6X)",
            mem_bus_src=f"{SRC_RTX_3080_FAM} (Full Specs: 384-bit)",
            mem_type_src=f"{SRC_RTX_3080_FAM} (Full Specs: GDDR6X)",
            tdp_src=f"{SRC_RTX_3080_FAM} (Full Specs: 350 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 3080 12GB"),
        live_match_policy="requires_vram",
    ),
    "rtx_3080_10gb": ChipProfile(
        chip_id="rtx_3080_10gb",
        display_name="NVIDIA GeForce RTX 3080 (10 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=68,
        cuda_cores=8704,
        l2_cache_mib=5.0,
        peak_dram_bw_gbs=760.0,
        memory_gb=10.0,
        memory_bus_bits=320,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=320,
        notes=(
            "10 GB / 320-bit / 8,704-core launch variant (68 SMs, 5,120 KB = 5 MiB L2, 760 GB/s, "
            "320 W); distinguish live devices from the 12 GB variant strictly by VRAM/bus/SM count."
        ),
        spec_provenance=(
            f"{SRC_AMPERE_GA102_WP} (Table 2, pp. 14-15); "
            f"{SRC_RTX_BLACKWELL_WP} (Table 4, pp. 49-51); {SRC_RTX_3080_FAM}"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3080_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_AMPERE_GA102_WP} (Table 2, p. 14: 8704) & {SRC_RTX_3080_FAM}",
            sm_src=f"{SRC_AMPERE_GA102_WP} (Table 2, p. 14: 68 SMs)",
            mem_gb_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 50: 10 GB GDDR6X) & {SRC_RTX_3080_FAM}",
            mem_bus_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 50: 320-bit) & {SRC_RTX_3080_FAM}",
            mem_type_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 50: GDDR6X) & {SRC_RTX_3080_FAM}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 4, p. 50: 760 GB/sec)",
            l2_src=f"{SRC_AMPERE_GA102_WP} (Table 2, p. 15: 5120 KB = 5 MiB)",
            tdp_src=f"{SRC_AMPERE_GA102_WP} (Table 2, p. 15: 320 W) & {SRC_RTX_3080_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 3080 10GB"),
        live_match_policy="requires_vram",
    ),
    "rtx_3070_ti": ChipProfile(
        chip_id="rtx_3070_ti",
        display_name="NVIDIA GeForce RTX 3070 Ti",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=48,
        cuda_cores=6144,
        l2_cache_mib=4.0,
        peak_dram_bw_gbs=608.0,
        memory_gb=8.0,
        memory_bus_bits=256,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=290,
        notes="Full GA104 desktop card (48 SMs, 4,096 KB = 4 MiB L2, 608 GB/s GDDR6X, 290 W).",
        spec_provenance=(
            f"{SRC_RTX_BLACKWELL_WP} (Appendix B Table 5, pp. 51-53); "
            f"{SRC_RTX_3070_FAM} (Full Specs)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3070_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52: 6144) & {SRC_RTX_3070_FAM}",
            sm_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 51: 48 SMs)",
            mem_gb_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52: 8 GB GDDR6X) & {SRC_RTX_3070_FAM}",
            mem_bus_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52: 256-bit) & {SRC_RTX_3070_FAM}",
            mem_type_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52: GDDR6X) & {SRC_RTX_3070_FAM}",
            bw_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 52: 608 GB/sec)",
            l2_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 53: 4096 KB = 4 MiB)",
            tdp_src=f"{SRC_RTX_BLACKWELL_WP} (Table 5, p. 53: 290 W) & {SRC_RTX_3070_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 3070 Ti",),
    ),
    "rtx_3070": ChipProfile(
        chip_id="rtx_3070",
        display_name="NVIDIA GeForce RTX 3070",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=46,
        cuda_cores=5888,
        l2_cache_mib=4.0,
        peak_dram_bw_gbs=448.0,
        memory_gb=8.0,
        memory_bus_bits=256,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=220,
        notes="GA104 desktop card (46 SMs, 4,096 KB = 4 MiB L2, 448 GB/s GDDR6, 220 W).",
        spec_provenance=(
            f"{SRC_AMPERE_GA102_WP} (Appendix A Table 10, pp. 47-48); "
            f"{SRC_RTX_BLACKWELL_WP} (Table 6, pp. 54-56); {SRC_RTX_3070_FAM}"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3070_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_AMPERE_GA102_WP} (Table 10, p. 47: 5888) & {SRC_RTX_3070_FAM}",
            sm_src=f"{SRC_AMPERE_GA102_WP} (Table 10, p. 47: 46 SMs)",
            mem_gb_src=f"{SRC_AMPERE_GA102_WP} (Table 10, p. 47: 8192 MB GDDR6) & {SRC_RTX_3070_FAM}",
            mem_bus_src=f"{SRC_AMPERE_GA102_WP} (Table 10, p. 47: 256-bit) & {SRC_RTX_3070_FAM}",
            mem_type_src=f"{SRC_AMPERE_GA102_WP} (Table 10, p. 47: GDDR6) & {SRC_RTX_3070_FAM}",
            bw_src=f"{SRC_AMPERE_GA102_WP} (Table 10, p. 47: 448 GB/sec)",
            l2_src=f"{SRC_AMPERE_GA102_WP} (Table 10, p. 48: 4096 KB = 4 MiB)",
            tdp_src=f"{SRC_AMPERE_GA102_WP} (Table 10, p. 48: 220 W) & {SRC_RTX_3070_FAM}",
        ),
        live_match_names=("NVIDIA GeForce RTX 3070",),
    ),
    "rtx_3060_ti_gddr6": ChipProfile(
        chip_id="rtx_3060_ti_gddr6",
        display_name="NVIDIA GeForce RTX 3060 Ti (GDDR6)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=38,
        cuda_cores=4864,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=256,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=200,
        notes=(
            "8 GB GDDR6 variant of RTX 3060 Ti (4,864 CUDA cores = 38 SMs, 256-bit, 200 W). "
            "Live resolution requires memory_type to distinguish from GDDR6X variant. Bandwidth "
            "and L2 omitted from NVIDIA's rtx-3060-3060ti spec table."
        ),
        spec_provenance=f"{SRC_RTX_3060_FAM} (Full Specs table: 8 GB GDDR6 / 8 GB GDDR6X)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_3060_FAM} (Full Specs: 4864)",
            sm_src=_sm_derived(4864, 128, f"{SRC_RTX_3060_FAM} (Full Specs)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_3060_FAM} (Full Specs: 8 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_3060_FAM} (Full Specs: 256-bit)",
            mem_type_src=f"{SRC_RTX_3060_FAM} (Full Specs: GDDR6)",
            tdp_src=f"{SRC_RTX_3060_FAM} (Full Specs: 200 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3060 Ti",),
        live_match_policy="requires_memory_type",
    ),
    "rtx_3060_ti_gddr6x": ChipProfile(
        chip_id="rtx_3060_ti_gddr6x",
        display_name="NVIDIA GeForce RTX 3060 Ti (GDDR6X)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=38,
        cuda_cores=4864,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=256,
        memory_type="GDDR6X",
        memory_ecc=None,
        tdp_watts=200,
        notes=(
            "8 GB GDDR6X variant of RTX 3060 Ti (4,864 CUDA cores = 38 SMs, 256-bit, 200 W). "
            "Live resolution requires memory_type to distinguish from GDDR6 variant. Bandwidth "
            "and L2 omitted from NVIDIA's rtx-3060-3060ti spec table."
        ),
        spec_provenance=f"{SRC_RTX_3060_FAM} (Full Specs table: 8 GB GDDR6 / 8 GB GDDR6X)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_3060_FAM} (Full Specs: 4864)",
            sm_src=_sm_derived(4864, 128, f"{SRC_RTX_3060_FAM} (Full Specs)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_3060_FAM} (Full Specs: 8 GB GDDR6X)",
            mem_bus_src=f"{SRC_RTX_3060_FAM} (Full Specs: 256-bit)",
            mem_type_src=f"{SRC_RTX_3060_FAM} (Full Specs: GDDR6X)",
            tdp_src=f"{SRC_RTX_3060_FAM} (Full Specs: 200 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3060 Ti",),
        live_match_policy="requires_memory_type",
    ),
    "rtx_3060_12gb": ChipProfile(
        chip_id="rtx_3060_12gb",
        display_name="NVIDIA GeForce RTX 3060 (12 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=28,
        cuda_cores=3584,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=170,
        notes=(
            "12 GB / 192-bit variant of RTX 3060 (3,584 CUDA cores = 28 SMs, 170 W); distinguish "
            "from 8 GB / 128-bit variant strictly by VRAM/bus width."
        ),
        spec_provenance=f"{SRC_RTX_3060_FAM} (Full Specs table: 12 GB / 8 GB, 192-bit / 128-bit)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_3060_FAM} (Full Specs: 3584)",
            sm_src=_sm_derived(3584, 128, f"{SRC_RTX_3060_FAM} (Full Specs)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_3060_FAM} (Full Specs: 12 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_3060_FAM} (Full Specs: 192-bit)",
            mem_type_src=f"{SRC_RTX_3060_FAM} (Full Specs: GDDR6)",
            tdp_src=f"{SRC_RTX_3060_FAM} (Full Specs: 170 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 3060 12GB"),
        live_match_policy="requires_vram",
    ),
    "rtx_3060_8gb": ChipProfile(
        chip_id="rtx_3060_8gb",
        display_name="NVIDIA GeForce RTX 3060 (8 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=28,
        cuda_cores=3584,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=170,
        notes=(
            "8 GB / 128-bit variant of RTX 3060 (3,584 CUDA cores = 28 SMs, 170 W); distinguish "
            "from 12 GB / 192-bit variant strictly by VRAM/bus width."
        ),
        spec_provenance=f"{SRC_RTX_3060_FAM} (Full Specs table: 12 GB / 8 GB, 192-bit / 128-bit)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3060_FAM} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_3060_FAM} (Full Specs: 3584)",
            sm_src=_sm_derived(3584, 128, f"{SRC_RTX_3060_FAM} (Full Specs)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_3060_FAM} (Full Specs: 8 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_3060_FAM} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_3060_FAM} (Full Specs: GDDR6)",
            tdp_src=f"{SRC_RTX_3060_FAM} (Full Specs: 170 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 3060 8GB"),
        live_match_policy="requires_vram",
    ),
    "rtx_3050_8gb": ChipProfile(
        chip_id="rtx_3050_8gb",
        display_name="NVIDIA GeForce RTX 3050 (8 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=20,
        cuda_cores=2560,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=130,
        notes=(
            "8 GB / 128-bit / 2,560-core variant (20 SMs, 130 W); distinguish live devices from "
            "6 GB / 96-bit / 18-SM variant strictly by VRAM/bus/SM count."
        ),
        spec_provenance=f"{SRC_RTX_3050} (Full Specs table: GeForce RTX 3050 8 GB)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3050} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_3050} (Full Specs: 2560)",
            sm_src=_sm_derived(2560, 128, f"{SRC_RTX_3050} (Full Specs)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_3050} (Full Specs: 8 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_3050} (Full Specs: 128-bit)",
            mem_type_src=f"{SRC_RTX_3050} (Full Specs: GDDR6)",
            tdp_src=f"{SRC_RTX_3050} (Full Specs: 130 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3050", "NVIDIA GeForce RTX 3050 8GB"),
        live_match_policy="requires_vram",
    ),
    "rtx_3050_6gb": ChipProfile(
        chip_id="rtx_3050_6gb",
        display_name="NVIDIA GeForce RTX 3050 (6 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="desktop_geforce",
        support_tier="supported",
        sm_count=18,
        cuda_cores=2304,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=6.0,
        memory_bus_bits=96,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=70,
        notes=(
            "6 GB / 96-bit / 2,304-core slot-powered variant (18 SMs, 70 W); distinguish live "
            "devices from 8 GB / 128-bit / 20-SM variant strictly by VRAM/bus/SM count."
        ),
        spec_provenance=f"{SRC_RTX_3050} (Full Specs table: GeForce RTX 3050 6 GB)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_RTX_3050} (Full Specs) & {SRC_CUDA_GPUS} (row 8.6)",
            cores_src=f"{SRC_RTX_3050} (Full Specs: 2304)",
            sm_src=_sm_derived(2304, 128, f"{SRC_RTX_3050} (Full Specs)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_3050} (Full Specs: 6 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_3050} (Full Specs: 96-bit)",
            mem_type_src=f"{SRC_RTX_3050} (Full Specs: GDDR6)",
            tdp_src=f"{SRC_RTX_3050} (Full Specs: 70 W)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3050", "NVIDIA GeForce RTX 3050 6GB"),
        live_match_policy="requires_vram",
    ),

    # =======================================================================
    # AMPERE — WORKSTATION RTX A-SERIES (sm_86, CC 8.6)
    # =======================================================================
    "rtx_a6000": _workstation_datasheet_profile(
        chip_id="rtx_a6000",
        display_name="NVIDIA RTX A6000",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=10752,
        memory_gb=48.0,
        memory_bus_bits=384,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=768.0,
        tdp_watts=300,
        ds_url=SRC_RTX_A6000_DS,
        ds_loc="Specifications table, p. 1 (MAY22)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="Table 3, pp. 15-16",
        l2_cache_mib=6.0,
        l2_src=f"{SRC_AMPERE_GA102_WP} (Table 3, p. 16: 6144 KB = 6 MiB)",
        notes="Full GA102 workstation flagship (84 SMs, 48 GB GDDR6 ECC, 768 GB/s, 6 MiB L2, 300 W).",
        live_match_names=("NVIDIA RTX A6000",),
    ),
    "rtx_a5500": _workstation_datasheet_profile(
        chip_id="rtx_a5500",
        display_name="NVIDIA RTX A5500",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=10240,
        memory_gb=24.0,
        memory_bus_bits=384,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=768.0,
        tdp_watts=230,
        ds_url=SRC_RTX_A5500_DS,
        ds_loc="Specifications table, p. 1 (MAR22)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="p. 14",
        cc_src=(
            f"Derived: {SRC_RTX_A5500_DS} & {SRC_DC_RELNOTES_620} "
            f"(NVIDIA RTX A5500: NVIDIA Ampere architecture workstation GPU) "
            f"-> CC 8.6 per {SRC_CUDA_GPUS} (Ampere workstation family)"
        ),
        notes="24 GB GDDR6 ECC workstation card (80 SMs, 768 GB/s, 230 W). L2 cache unpublished in datasheet.",
        live_match_names=("NVIDIA RTX A5500",),
    ),
    "rtx_a5000": _workstation_datasheet_profile(
        chip_id="rtx_a5000",
        display_name="NVIDIA RTX A5000",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=8192,
        memory_gb=24.0,
        memory_bus_bits=384,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=768.0,
        tdp_watts=230,
        ds_url=SRC_RTX_A5000_DS,
        ds_loc="Specifications table, p. 1 (MAY22)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="p. 14",
        notes="24 GB GDDR6 ECC workstation card (64 SMs, 768 GB/s, 230 W). L2 cache unpublished in datasheet.",
        live_match_names=("NVIDIA RTX A5000",),
    ),
    "rtx_a4500": _workstation_datasheet_profile(
        chip_id="rtx_a4500",
        display_name="NVIDIA RTX A4500",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=7168,
        memory_gb=20.0,
        memory_bus_bits=320,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=640.0,
        tdp_watts=200,
        ds_url=SRC_RTX_A4500_DS,
        ds_loc="Specifications table, p. 2 (2564322. FEB23)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="p. 14",
        cc_src=(
            f"Derived: {SRC_RTX_A4500_DS} & {SRC_DC_RELNOTES_620} "
            f"(NVIDIA RTX A4500: NVIDIA Ampere architecture workstation GPU) "
            f"-> CC 8.6 per {SRC_CUDA_GPUS} (Ampere workstation family)"
        ),
        notes="20 GB GDDR6 ECC workstation card (56 SMs, 640 GB/s, 200 W). L2 cache unpublished in datasheet.",
        live_match_names=("NVIDIA RTX A4500",),
    ),
    "rtx_a4000": _workstation_datasheet_profile(
        chip_id="rtx_a4000",
        display_name="NVIDIA RTX A4000",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=6144,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=448.0,
        tdp_watts=140,
        ds_url=SRC_RTX_A4000_DS,
        ds_loc="Specifications table, p. 1 (MAY22)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="p. 14",
        notes="Single-slot 140 W workstation card (48 SMs, 16 GB GDDR6 ECC, 448 GB/s). L2 cache unpublished in datasheet.",
        live_match_names=("NVIDIA RTX A4000",),
    ),
    "rtx_a4000h": ChipProfile(
        chip_id="rtx_a4000h",
        display_name="NVIDIA RTX A4000H",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="workstation_rtx",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=None,
        memory_bus_bits=None,
        memory_type=None,
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Distinct Ampere workstation identity confirmed in NVIDIA Datacenter Driver release notes "
            "(NVIDIA RTX A4000H: NVIDIA Ampere architecture) and 575.64 driver supportedchips tables "
            "(PCI ID 24B1 10DE 1658). No standalone public NVIDIA hardware datasheet is published, "
            "so all unpublished hardware fields remain null."
        ),
        spec_provenance=(
            f"{SRC_DC_RELNOTES_620} (NVIDIA RTX A4000H: NVIDIA Ampere architecture); "
            f"{SRC_DRIVER_SOLARIS_575} & {SRC_DRIVER_LINUX_575} "
            f"(PCI ID 24B1 10DE 1658: NVIDIA RTX A4000H); {SRC_CUDA_GPUS} (Ampere workstation family)"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_DC_RELNOTES_620} (NVIDIA RTX A4000H: NVIDIA Ampere architecture) & "
                f"{SRC_DRIVER_SOLARIS_575} (PCI ID 24B1) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere workstation family)"
            ),
        ),
        live_match_names=("NVIDIA RTX A4000H",),
    ),
    "rtx_a2000_12gb": _workstation_datasheet_profile(
        chip_id="rtx_a2000_12gb",
        display_name="NVIDIA RTX A2000 12GB",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=3328,
        memory_gb=12.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=288.0,
        tdp_watts=70,
        ds_url=SRC_RTX_A2000_DS,
        ds_loc="Specifications table, p. 1 (MAY22)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="p. 14",
        notes="12 GB low-profile variant (26 SMs, 192-bit, 288 GB/s, 70 W); distinguish live devices from 6 GB by VRAM.",
        live_match_names=("NVIDIA RTX A2000", "NVIDIA RTX A2000 12GB"),
        live_match_policy="requires_vram",
    ),
    "rtx_a2000_6gb": _workstation_datasheet_profile(
        chip_id="rtx_a2000_6gb",
        display_name="NVIDIA RTX A2000 (6 GB)",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=3328,
        memory_gb=6.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=True,
        peak_dram_bw_gbs=288.0,
        tdp_watts=70,
        ds_url=SRC_RTX_A2000_DS,
        ds_loc="Specifications table, p. 1 (MAY22)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="p. 14",
        notes="6 GB low-profile variant (26 SMs, 192-bit, 288 GB/s, 70 W); distinguish live devices from 12 GB by VRAM.",
        live_match_names=("NVIDIA RTX A2000", "NVIDIA RTX A2000 6GB"),
        live_match_policy="requires_vram",
    ),
    "rtx_a1000": _workstation_datasheet_profile(
        chip_id="rtx_a1000",
        display_name="NVIDIA RTX A1000",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=2304,
        memory_gb=8.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        peak_dram_bw_gbs=192.0,
        tdp_watts=50,
        ds_url=SRC_RTX_A1000_DS,
        ds_loc="Specifications table, p. 2 (APR24)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="p. 14",
        cc_src=(
            f"Derived: {SRC_RTX_A1000_DS} & {SRC_DC_RELNOTES_620} "
            f"(NVIDIA RTX A1000: NVIDIA Ampere architecture workstation GPU) "
            f"-> CC 8.6 per {SRC_CUDA_GPUS} (Ampere workstation family)"
        ),
        notes="Single-slot 50 W low-profile workstation card (18 SMs, 8 GB GDDR6, 192 GB/s). L2 cache unpublished.",
        live_match_names=("NVIDIA RTX A1000",),
    ),
    "rtx_a400": _workstation_datasheet_profile(
        chip_id="rtx_a400",
        display_name="NVIDIA RTX A400",
        arch="sm_86",
        cc="8.6",
        family="Ampere",
        cuda_cores=768,
        memory_gb=4.0,
        memory_bus_bits=64,
        memory_type="GDDR6",
        memory_ecc=None,
        peak_dram_bw_gbs=96.0,
        tdp_watts=50,
        ds_url=SRC_RTX_A400_DS,
        ds_loc="Specifications table, p. 2 (3279761. May24)",
        wp_url=SRC_AMPERE_GA102_WP,
        wp_page="p. 14",
        cc_src=(
            f"Derived: {SRC_RTX_A400_DS} & {SRC_DC_RELNOTES_620} "
            f"(NVIDIA RTX A400: NVIDIA Ampere architecture workstation GPU) "
            f"-> CC 8.6 per {SRC_CUDA_GPUS} (Ampere workstation family)"
        ),
        notes="Single-slot 50 W entry workstation card (6 SMs, 4 GB GDDR6, 96 GB/s). L2 cache unpublished.",
        live_match_names=("NVIDIA RTX A400",),
    ),

    # =======================================================================
    # AMPERE — DATACENTER GA10x (sm_86, CC 8.6)
    # =======================================================================
    "a40": ChipProfile(
        chip_id="a40",
        display_name="NVIDIA A40",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="datacenter",
        support_tier="supported",
        sm_count=84,
        cuda_cores=10752,
        l2_cache_mib=6.0,
        peak_dram_bw_gbs=696.0,
        memory_gb=48.0,
        memory_bus_bits=384,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=300,
        notes="Passive GA102 datacenter GPU (84 SMs, 48 GB GDDR6 ECC, 696 GB/s, 6 MiB L2, 300 W).",
        spec_provenance=(
            f"{SRC_A40_DS} (Specifications table, p. 1); "
            f"{SRC_AMPERE_GA102_WP} (Table 3, pp. 15-16); {SRC_CUDA_GPUS} (row 8.6)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.6)",
            cores_src=f"{SRC_A40_DS} (p. 1: 10,752) & {SRC_AMPERE_GA102_WP} (Table 3, p. 15)",
            sm_src=f"{SRC_AMPERE_GA102_WP} (Table 3, p. 15: 84 SMs)",
            mem_gb_src=f"{SRC_A40_DS} (p. 1: 48 GB GDDR6 with ECC)",
            mem_bus_src=f"{SRC_AMPERE_GA102_WP} (GA102 384-bit / Table 3 p. 15)",
            mem_type_src=f"{SRC_A40_DS} (p. 1: GDDR6)",
            ecc_src=f"{SRC_A40_PAGE} (Specifications: 48 GB GDDR6 with error-correcting code (ECC))",
            bw_src=f"{SRC_A40_DS} (p. 1: 696 GB/s)",
            l2_src=f"{SRC_AMPERE_GA102_WP} (Table 3, p. 16: 6144 KB = 6 MiB)",
            tdp_src=f"{SRC_A40_DS} (p. 1: 300 W) & {SRC_AMPERE_GA102_WP} (Table 3, p. 16)",
        ),
        live_match_names=("NVIDIA A40",),
    ),
    "a16": ChipProfile(
        chip_id="a16",
        display_name="NVIDIA A16 (per-GPU; 4x GPUs per board)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="datacenter",
        support_tier="supported",
        sm_count=10,
        cuda_cores=1280,
        l2_cache_mib=None,
        peak_dram_bw_gbs=200.0,
        memory_gb=16.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=None,
        gpus_per_board=4,
        board_memory_gb=64.0,
        board_peak_dram_bw_gbs=800.0,
        board_tdp_watts=250,
        notes=(
            "Quad-GPU PCIe board (4x GA107 GPUs). Per-GPU specs: 10 SMs (1,280 CUDA cores), "
            "16 GB GDDR6 ECC, 128-bit, 200 GB/s; NVIDIA does not separately publish per-GPU TDP. "
            "Board totals: 4 GPUs, 64 GB GDDR6 ECC, 800 GB/s aggregate (4x 200 GB/s), 250 W board TDP."
        ),
        spec_provenance=(
            f"{SRC_A16_DS} (Specifications table, p. 1: 4x 16 GB, 4x 200 GB/s, 4x 1280 cores, 250W board); "
            f"{SRC_A16_PB} (PB-10518-001_v02, Table 1-2, pp. 3-4: 128-bit per GPU, ECC enabled)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.6)",
            cores_src=f"{SRC_A16_DS} (p. 1: 4x 1280 CUDA Cores -> 1,280 per GPU)",
            sm_src=_sm_derived(1280, 128, f"{SRC_A16_DS} (p. 1: 4x 1280)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_A16_DS} (p. 1: 4x 16 GB GDDR6 -> 16 GB per GPU)",
            mem_bus_src=f"{SRC_A16_PB} (PB-10518-001_v02 Table 2, p. 4: 128-bit per GPU)",
            mem_type_src=f"{SRC_A16_DS} (p. 1: GDDR6 with ECC)",
            ecc_src=f"{SRC_A16_PB} (ECC support: Enabled by default) & {SRC_A16_PAGE} (16GB GDDR6 with ECC)",
            bw_src=f"{SRC_A16_DS} (p. 1: 4x 200 GB/s -> 200 GB/s per GPU)",
            board_src=(
                f"{SRC_A16_DS} (p. 1: 4 GPUs/board, 64 GB board total, 4x 200 GB/s = 800 GB/s "
                f"aggregate, 250 W max board power; per-GPU power not separately specified)"
            ),
        ),
        live_match_names=("NVIDIA A16",),
    ),
    "a10": ChipProfile(
        chip_id="a10",
        display_name="NVIDIA A10",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="datacenter",
        support_tier="supported",
        sm_count=72,
        cuda_cores=9216,
        l2_cache_mib=None,
        peak_dram_bw_gbs=600.0,
        memory_gb=24.0,
        memory_bus_bits=384,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=150,
        notes=(
            "Single-slot 150 W passive datacenter card (24 GB GDDR6 ECC, 384-bit, 600 GB/s). "
            "SM count and CUDA cores derived from 72 RT Cores (1 RT Core / 128 CUDA cores per GA10x SM). "
            "L2 cache unpublished in datasheet/product brief."
        ),
        spec_provenance=(
            f"{SRC_A10_DS} (Specifications table, p. 1: 72 RT Cores, 24 GB GDDR6, 600 GB/s, 150W); "
            f"{SRC_A10_PB} (PB-10415-001_v04 Table 1-3, pp. 3-5: 384 bits, ECC enabled)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.6)",
            cores_src=_rt_derived(72, f"{SRC_A10_DS} (p. 1: 72 RT Cores)", SRC_AMPERE_GA102_WP, "pp. 7, 14")[1],
            sm_src=_rt_derived(72, f"{SRC_A10_DS} (p. 1: 72 RT Cores)", SRC_AMPERE_GA102_WP, "pp. 7, 14")[0],
            mem_gb_src=f"{SRC_A10_PB} (Table 2, p. 4: 24 GB) & {SRC_A10_DS} (p. 1)",
            mem_bus_src=f"{SRC_A10_PB} (Table 2, p. 4: 384 bits)",
            mem_type_src=f"{SRC_A10_PB} (Table 2, p. 4: GDDR6; Table 3, p. 5: ECC enabled)",
            ecc_src=f"{SRC_A10_PB} (Table 3, p. 5: ECC support Enabled by default)",
            bw_src=f"{SRC_A10_PB} (Table 2, p. 4: Up to 600 GB/sec) & {SRC_A10_DS} (p. 1)",
            tdp_src=f"{SRC_A10_PB} (Table 1, p. 3: 150 W) & {SRC_A10_DS} (p. 1)",
        ),
        live_match_names=("NVIDIA A10",),
    ),
    "a10g": ChipProfile(
        chip_id="a10g",
        display_name="NVIDIA A10G",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="datacenter",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=None,
        memory_bus_bits=None,
        memory_type=None,
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Distinct Ampere datacenter identity confirmed in NVIDIA Datacenter Driver release notes "
            "(NVIDIA A10, A10M, A10G: NVIDIA Ampere architecture) and 575.64 driver supportedchips "
            "tables (PCI ID 2237 10DE 152F). NVIDIA does not publish a standalone public A10G "
            "hardware datasheet, so all curated spec fields remain null in unknown_fields (no "
            "cloud/third-party numbers are promoted into curated NVIDIA facts)."
        ),
        external_notes=(
            f"Non-NVIDIA external cloud documentation ({SRC_AWS_G5}, Features -> AWS NVIDIA A10G "
            f"Tensor Core GPU) states 24 GB GPU memory, 80 ray tracing cores, and 320 3rd-gen "
            f"Tensor Cores per A10G GPU on EC2 G5 instances. Kept strictly separate from NVIDIA-primary curated facts."
        ),
        spec_provenance=(
            f"{SRC_DC_RELNOTES_620} (NVIDIA A10, A10M, A10G: NVIDIA Ampere architecture); "
            f"{SRC_DRIVER_SOLARIS_575} & {SRC_DRIVER_LINUX_575} "
            f"(PCI ID 2237 10DE 152F: NVIDIA A10G); {SRC_CUDA_GPUS} (Ampere A10 family)"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_DC_RELNOTES_620} (NVIDIA A10, A10M, A10G: NVIDIA Ampere architecture) & "
                f"{SRC_DRIVER_SOLARIS_575} (PCI ID 2237) -> CC 8.6 per {SRC_CUDA_GPUS} (NVIDIA A10 family)"
            ),
        ),
        live_match_names=("NVIDIA A10G",),
    ),
    "a10m": ChipProfile(
        chip_id="a10m",
        display_name="NVIDIA A10M",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="datacenter",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=None,
        memory_bus_bits=None,
        memory_type=None,
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Distinct Ampere datacenter identity confirmed in NVIDIA Datacenter Driver release notes "
            "(NVIDIA A10, A10M, A10G: NVIDIA Ampere architecture) and 575.64 driver supportedchips "
            "tables (PCI ID 2238 10DE 1677). NVIDIA does not publish a standalone public hardware "
            "datasheet for A10M, so all unpublished specs remain null."
        ),
        spec_provenance=(
            f"{SRC_DC_RELNOTES_620} (NVIDIA A10, A10M, A10G: NVIDIA Ampere architecture); "
            f"{SRC_DRIVER_SOLARIS_575} & {SRC_DRIVER_LINUX_575} "
            f"(PCI ID 2238 10DE 1677: NVIDIA A10M); {SRC_CUDA_GPUS} (Ampere A10 family)"
        ),
        field_provenance=_make_prov(
            cc_src=(
                f"Derived: {SRC_DC_RELNOTES_620} (NVIDIA A10, A10M, A10G: NVIDIA Ampere architecture) & "
                f"{SRC_DRIVER_SOLARIS_575} (PCI ID 2238) -> CC 8.6 per {SRC_CUDA_GPUS} (NVIDIA A10 family)"
            ),
        ),
        live_match_names=("NVIDIA A10M",),
    ),
    "a2": ChipProfile(
        chip_id="a2",
        display_name="NVIDIA A2",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="datacenter",
        support_tier="supported",
        sm_count=10,
        cuda_cores=1280,
        l2_cache_mib=None,
        peak_dram_bw_gbs=200.0,
        memory_gb=16.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=True,
        tdp_watts=60,
        tdp_range_watts=(40, 60),
        notes=(
            "Low-profile 40-60 W passive edge inference GPU (16 GB GDDR6 ECC, 128-bit, 200 GB/s). "
            "SM count and CUDA cores derived from 10 RT Cores. L2 cache unpublished."
        ),
        spec_provenance=(
            f"{SRC_A2_DS} (System Specifications, p. 1: 10 RT Cores, 16GB GDDR6, 200GB/s, 40-60W); "
            f"{SRC_A2_PB} (PB-10727-001_v02 Table 1-3, pp. 2-3: 128 bits, ECC enabled)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.6)",
            cores_src=_rt_derived(10, f"{SRC_A2_DS} (p. 1: 10 RT Cores)", SRC_AMPERE_GA102_WP, "pp. 7, 14")[1],
            sm_src=_rt_derived(10, f"{SRC_A2_DS} (p. 1: 10 RT Cores)", SRC_AMPERE_GA102_WP, "pp. 7, 14")[0],
            mem_gb_src=f"{SRC_A2_PB} (Table 2, p. 3: 16 GB) & {SRC_A2_DS} (p. 1)",
            mem_bus_src=f"{SRC_A2_PB} (Table 2, p. 3: 128 bits)",
            mem_type_src=f"{SRC_A2_PB} (Table 2-3, p. 3: GDDR6, ECC enabled)",
            ecc_src=f"{SRC_A2_PB} (Table 3, p. 3: ECC support Enabled by default)",
            bw_src=f"{SRC_A2_PB} (Table 2, p. 3: 200 GB/sec) & {SRC_A2_DS} (p. 1)",
            tdp_src=f"{SRC_A2_PB} (Table 1, p. 2: 60 W default/max, 40 W min) & {SRC_A2_DS} (p. 1)",
        ),
        live_match_names=("NVIDIA A2",),
    ),

    # =======================================================================
    # AMPERE — LAPTOP GEFORCE RTX 30 SERIES (sm_86, CC 8.6)
    # Safely separated from desktop RTX 30-series via official NVIDIA UK table
    # =======================================================================
    "rtx_3080_ti_laptop": ChipProfile(
        chip_id="rtx_3080_ti_laptop",
        display_name="NVIDIA GeForce RTX 3080 Ti Laptop GPU",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=58,
        cuda_cores=7424,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=16.0,
        memory_bus_bits=None,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Ampere laptop flagship (58 SMs / 7,424 CUDA cores, 16 GB GDDR6). Strictly separated "
            "from desktop RTX 3080 Ti (80 SMs, 12 GB GDDR6X). Bus width, peak bandwidth, L2 cache, "
            "and TGP range unpublished in the RTX 30 Series Laptops overview table."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (RTX 30 Series Laptops overview table); {SRC_AMPERE_GA102_WP} (p. 14)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Ampere Laptop GPU) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            cores_src=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: 7424 CUDA Cores)",
            sm_src=_sm_derived(7424, 128, f"{SRC_RTX_30_LAPTOP_GB} (Overview table)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: 16 GB)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: GDDR6)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3080 Ti Laptop GPU",),
    ),
    "rtx_3080_laptop_16gb": ChipProfile(
        chip_id="rtx_3080_laptop_16gb",
        display_name="NVIDIA GeForce RTX 3080 Laptop GPU (16 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=48,
        cuda_cores=6144,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=16.0,
        memory_bus_bits=256,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        tdp_range_watts=(80, 150),
        notes=(
            "16 GB Ampere laptop GPU (48 SMs / 6,144 cores, 256-bit GDDR6, 80-150+ W GPU subsystem "
            "power). Strictly separated from desktop RTX 3080 (10/12 GB GDDR6X); distinguish from "
            "8 GB laptop variant by live VRAM."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (Overview & Full Specs tables); {SRC_AMPERE_GA102_WP} (p. 14)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Full Specs: Ampere) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            cores_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 6144 CUDA Cores)",
            sm_src=_sm_derived(6144, 128, f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 16 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 256-bit)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: GDDR6)",
            tdp_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 80 - 150+ W GPU Subsystem Power)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3080 Laptop GPU",),
        live_match_policy="requires_vram",
    ),
    "rtx_3080_laptop_8gb": ChipProfile(
        chip_id="rtx_3080_laptop_8gb",
        display_name="NVIDIA GeForce RTX 3080 Laptop GPU (8 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=48,
        cuda_cores=6144,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=256,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        tdp_range_watts=(80, 150),
        notes=(
            "8 GB Ampere laptop GPU (48 SMs / 6,144 cores, 256-bit GDDR6, 80-150+ W GPU subsystem "
            "power). Strictly separated from desktop RTX 3080 (10/12 GB GDDR6X); distinguish from "
            "16 GB laptop variant by live VRAM."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (Overview & Full Specs tables); {SRC_AMPERE_GA102_WP} (p. 14)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Full Specs: Ampere) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            cores_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 6144 CUDA Cores)",
            sm_src=_sm_derived(6144, 128, f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 8 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 256-bit)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: GDDR6)",
            tdp_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 80 - 150+ W GPU Subsystem Power)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3080 Laptop GPU",),
        live_match_policy="requires_vram",
    ),
    "rtx_3070_ti_laptop": ChipProfile(
        chip_id="rtx_3070_ti_laptop",
        display_name="NVIDIA GeForce RTX 3070 Ti Laptop GPU",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=46,
        cuda_cores=5888,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=None,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "Ampere laptop GPU (46 SMs / 5,888 CUDA cores, 8 GB GDDR6). Strictly separated from "
            "desktop RTX 3070 Ti (48 SMs, 8 GB GDDR6X). Bus width, peak bandwidth, L2 cache, and "
            "TGP range unpublished in the RTX 30 Series Laptops overview table."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (Overview table); {SRC_AMPERE_GA102_WP} (p. 14)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Ampere Laptop GPU) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            cores_src=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: 5888 CUDA Cores)",
            sm_src=_sm_derived(5888, 128, f"{SRC_RTX_30_LAPTOP_GB} (Overview table)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: 8 GB)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: GDDR6)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3070 Ti Laptop GPU",),
    ),
    "rtx_3070_laptop": ChipProfile(
        chip_id="rtx_3070_laptop",
        display_name="NVIDIA GeForce RTX 3070 Laptop GPU",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=40,
        cuda_cores=5120,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=8.0,
        memory_bus_bits=256,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        tdp_range_watts=(80, 125),
        notes=(
            "Ampere laptop GPU (40 SMs / 5,120 cores, 8 GB GDDR6, 256-bit, 80-125 W). Strictly "
            "separated from desktop RTX 3070 (46 SMs). Peak bandwidth and L2 cache unpublished."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table); {SRC_AMPERE_GA102_WP} (p. 14)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Full Specs: Ampere) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            cores_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 5120 CUDA Cores)",
            sm_src=_sm_derived(5120, 128, f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 8 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 256-bit)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: GDDR6)",
            tdp_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 80 - 125 W GPU Subsystem Power)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3070 Laptop GPU",),
    ),
    "rtx_3060_laptop": ChipProfile(
        chip_id="rtx_3060_laptop",
        display_name="NVIDIA GeForce RTX 3060 Laptop GPU",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=30,
        cuda_cores=3840,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=6.0,
        memory_bus_bits=192,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        tdp_range_watts=(60, 115),
        notes=(
            "Ampere laptop GPU (30 SMs / 3,840 cores, 6 GB GDDR6, 192-bit, 60-115 W). Strictly "
            "separated from desktop RTX 3060 (28 SMs, 8/12 GB). Peak bandwidth and L2 unpublished."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table); {SRC_AMPERE_GA102_WP} (p. 14)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Full Specs: Ampere) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            cores_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 3840 CUDA Cores)",
            sm_src=_sm_derived(3840, 128, f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 6 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 192-bit)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: GDDR6)",
            tdp_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 60 - 115 W GPU Subsystem Power)",
        ),
        live_match_names=("NVIDIA GeForce RTX 3060 Laptop GPU",),
    ),
    "rtx_3050_ti_laptop": ChipProfile(
        chip_id="rtx_3050_ti_laptop",
        display_name="NVIDIA GeForce RTX 3050 Ti Laptop GPU",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=20,
        cuda_cores=2560,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=4.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        tdp_range_watts=(35, 80),
        notes=(
            "Ampere laptop GPU (20 SMs / 2,560 cores, 4 GB GDDR6, 128-bit, 35-80 W). "
            "Peak bandwidth and L2 cache unpublished on NVIDIA page."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table); {SRC_AMPERE_GA102_WP} (p. 14)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Full Specs: Ampere) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            cores_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 2560 CUDA Cores)",
            sm_src=_sm_derived(2560, 128, f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 4 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 128-bit)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: GDDR6)",
            tdp_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 35 - 80 W GPU Subsystem Power)",
        ),
        live_match_names=(
            "NVIDIA GeForce RTX 3050 Ti Laptop GPU",
            "NVIDIA GeForce RTX 3050Ti Laptop GPU",
        ),
    ),
    "rtx_3050_laptop_4gb": ChipProfile(
        chip_id="rtx_3050_laptop_4gb",
        display_name="NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=16,
        cuda_cores=2048,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=4.0,
        memory_bus_bits=128,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        tdp_range_watts=(35, 80),
        notes=(
            "4 GB Ampere laptop GPU (16 SMs / 2,048 cores, 128-bit GDDR6, 35-80 W). Strictly "
            "separated from desktop RTX 3050 (6/8 GB); distinguish bare name from 6 GB laptop variant "
            "by VRAM (Linux driver 610.43.02 PCI ID 25AB also emits 'NVIDIA GeForce RTX 3050 4GB Laptop GPU')."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table); {SRC_AMPERE_GA102_WP} (p. 14); {SRC_DRIVER_LINUX_610} (PCI ID 25AB)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Full Specs: Ampere) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            cores_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 2048 CUDA Cores)",
            sm_src=_sm_derived(2048, 128, f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table)", SRC_AMPERE_GA102_WP, "p. 14"),
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 4 GB GDDR6)",
            mem_bus_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 128-bit)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: GDDR6)",
            tdp_src=f"{SRC_RTX_30_LAPTOP_GB} (Full Specs table: 35 - 80 W GPU Subsystem Power)",
        ),
        live_match_names=(
            "NVIDIA GeForce RTX 3050 Laptop GPU",
            "NVIDIA GeForce RTX 3050 4GB Laptop GPU",
        ),
        live_match_policy="requires_vram",
    ),
    "rtx_3050_laptop_6gb": ChipProfile(
        chip_id="rtx_3050_laptop_6gb",
        display_name="NVIDIA GeForce RTX 3050 Laptop GPU (6 GB)",
        arch="sm_86",
        compute_capability="8.6",
        family="Ampere",
        segment="laptop_geforce",
        support_tier="supported",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=None,
        memory_gb=6.0,
        memory_bus_bits=None,
        memory_type="GDDR6",
        memory_ecc=None,
        tdp_watts=None,
        notes=(
            "6 GB Ampere laptop refresh (6 GB GDDR6). NVIDIA's overview table lists 2,048-2,560 "
            "CUDA cores across 4 GB / 6 GB without a standalone 6 GB Full Specs column, so CUDA "
            "cores, SM count, bus width, bandwidth, L2 cache, and TGP are left unknown rather than "
            "extrapolated. Distinguish bare name from 4 GB laptop variant by live VRAM "
            "(Linux driver 610.43.02 PCI IDs 25AC/25EC also emit 'NVIDIA GeForce RTX 3050 6GB Laptop GPU')."
        ),
        spec_provenance=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: 4 GB or 6 GB GDDR6); {SRC_CUDA_GPUS} (row 8.6); {SRC_DRIVER_LINUX_610} (PCI IDs 25AC/25EC)",
        field_provenance=_make_prov(
            cc_src=f"Derived: {SRC_RTX_30_LAPTOP_GB} (Ampere Laptop GPU) -> CC 8.6 per {SRC_CUDA_GPUS} (Ampere GeForce family)",
            mem_gb_src=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: 4 GB or 6 GB)",
            mem_type_src=f"{SRC_RTX_30_LAPTOP_GB} (Overview table: GDDR6)",
        ),
        live_match_names=(
            "NVIDIA GeForce RTX 3050 Laptop GPU",
            "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
        ),
        live_match_policy="requires_vram",
    ),
}


# ---------------------------------------------------------------------------
# Reference-Only Datacenter Profiles (sm_80, sm_90, sm_100, sm_103)
# STRICTLY SEPARATED from CHIP_PROFILES; NEVER projected into SM analysis!
# ---------------------------------------------------------------------------

REFERENCE_ONLY_CHIP_PROFILES: dict[str, ChipProfile] = {
    # =======================================================================
    # AMPERE DATACENTER GA100 (sm_80, CC 8.0) — REFERENCE ONLY
    # =======================================================================
    "a100_40gb_pcie": ChipProfile(
        chip_id="a100_40gb_pcie",
        display_name="NVIDIA A100 40GB PCIe",
        arch="sm_80",
        compute_capability="8.0",
        family="Ampere Datacenter (GA100)",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=108,
        cuda_cores=6912,
        l2_cache_mib=40.0,
        peak_dram_bw_gbs=1555.0,
        memory_gb=40.0,
        memory_bus_bits=5120,
        memory_type="HBM2",
        memory_ecc=True,
        tdp_watts=250,
        notes=(
            "Reference-only sm_80 SKU (GA100: 64 FP32 cores/SM, 2048 threads/SM, 164 KB SMEM/SM). "
            "Not a supported cuda-xray analysis target; never project sm_86 defaults onto sm_80."
        ),
        spec_provenance=(
            f"{SRC_A100_PCIE_PB} (PB-10137-001_v03 Table 1-2, pp. 3-4); "
            f"{SRC_A100_WP} (Table 4, pp. 36-37); {SRC_CUDA_GPUS} (row 8.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.0) & {SRC_A100_WP} (Table 5, p. 43)",
            cores_src=f"{SRC_A100_WP} (p. 19 & Table 4, p. 36: 6912 FP32 cores)",
            sm_src=f"{SRC_A100_WP} (p. 19 & Table 4, p. 36: 108 SMs)",
            mem_gb_src=f"{SRC_A100_PCIE_PB} (Table 2, p. 4: 40 GB HBM2)",
            mem_bus_src=f"{SRC_A100_PCIE_PB} (Table 2, p. 4: 5120 bits)",
            mem_type_src=f"{SRC_A100_PCIE_PB} (Table 2-3, p. 4: HBM2, ECC enabled)",
            ecc_src=f"{SRC_A100_PCIE_PB} (Table 3, p. 4: ECC enabled by default) & {SRC_A100_WP} (ECC Memory Resiliency)",
            bw_src=f"{SRC_A100_PCIE_PB} (Table 2, p. 4: Up to 1555 GB/s)",
            l2_src=f"{SRC_A100_WP} (Table 4, p. 37: 40960 KB = 40 MiB)",
            tdp_src=f"{SRC_A100_PCIE_PB} (Table 1, p. 3: 250 W)",
        ),
        live_match_names=("NVIDIA A100-PCIE-40GB", "NVIDIA A100 40GB PCIe"),
    ),
    "a100_40gb_sxm4": ChipProfile(
        chip_id="a100_40gb_sxm4",
        display_name="NVIDIA A100 40GB SXM4",
        arch="sm_80",
        compute_capability="8.0",
        family="Ampere Datacenter (GA100)",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=108,
        cuda_cores=6912,
        l2_cache_mib=40.0,
        peak_dram_bw_gbs=1555.0,
        memory_gb=40.0,
        memory_bus_bits=5120,
        memory_type="HBM2",
        memory_ecc=True,
        tdp_watts=400,
        notes=(
            "Reference-only sm_80 SXM4 SKU (400 W TDP, 40 GB HBM2). "
            "Not a supported cuda-xray analysis target; never project sm_86 defaults onto sm_80."
        ),
        spec_provenance=f"{SRC_A100_WP} (Table 4, pp. 36-37); {SRC_CUDA_GPUS} (row 8.0)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.0) & {SRC_A100_WP} (Table 5, p. 43)",
            cores_src=f"{SRC_A100_WP} (Table 4, p. 36: 6912 FP32 cores)",
            sm_src=f"{SRC_A100_WP} (Table 4, p. 36: 108 SMs)",
            mem_gb_src=f"{SRC_A100_WP} (Table 4, p. 36: 40 GB)",
            mem_bus_src=f"{SRC_A100_WP} (Table 4, p. 36: 5120-bit HBM2)",
            mem_type_src=f"{SRC_A100_WP} (Table 4, p. 36: HBM2)",
            ecc_src=f"{SRC_A100_WP} (A100 HBM2 DRAM Subsystem: ECC Memory Resiliency)",
            bw_src=f"{SRC_A100_WP} (Table 4, p. 37: 1555 GB/sec)",
            l2_src=f"{SRC_A100_WP} (Table 4, p. 37: 40960 KB = 40 MiB)",
            tdp_src=f"{SRC_A100_WP} (Table 4, p. 37: 400 Watts)",
        ),
        live_match_names=("NVIDIA A100-SXM4-40GB", "NVIDIA A100 40GB SXM4"),
    ),
    "a100_80gb_pcie": ChipProfile(
        chip_id="a100_80gb_pcie",
        display_name="NVIDIA A100 80GB PCIe",
        arch="sm_80",
        compute_capability="8.0",
        family="Ampere Datacenter (GA100)",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=108,
        cuda_cores=6912,
        l2_cache_mib=40.0,
        peak_dram_bw_gbs=1935.0,
        memory_gb=80.0,
        memory_bus_bits=5120,
        memory_type="HBM2e",
        memory_ecc=True,
        tdp_watts=300,
        notes=(
            "Reference-only sm_80 SKU (80 GB HBM2e, 1,935 GB/s, 300 W PCIe). "
            "Not a supported cuda-xray analysis target; never project sm_86 defaults onto sm_80."
        ),
        spec_provenance=(
            f"{SRC_A100_DS} (Specifications table, p. 1: A100 80GB PCIe); "
            f"{SRC_A100_WP} (Table 4, pp. 36-37: GA100 108 SMs, 40 MiB L2, 5120-bit)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.0)",
            cores_src=f"{SRC_A100_WP} (Table 4, p. 36: 6912 FP32 cores on GA100 A100)",
            sm_src=f"{SRC_A100_WP} (Table 4, p. 36: 108 SMs)",
            mem_gb_src=f"{SRC_A100_DS} (p. 1: 80GB HBM2e)",
            mem_bus_src=f"{SRC_A100_WP} (Table 4, p. 36: 5120-bit)",
            mem_type_src=f"{SRC_A100_DS} (p. 1: HBM2e)",
            ecc_src=f"{SRC_A100_WP} (A100 HBM2 DRAM Subsystem: ECC Memory Resiliency)",
            bw_src=f"{SRC_A100_DS} (p. 1: 1,935GB/s)",
            l2_src=f"{SRC_A100_WP} (Table 4, p. 37: 40960 KB = 40 MiB)",
            tdp_src=f"{SRC_A100_DS} (p. 1: 300W)",
        ),
        live_match_names=("NVIDIA A100 80GB PCIe", "NVIDIA A100-PCIE-80GB"),
    ),
    "a100_80gb_sxm4": ChipProfile(
        chip_id="a100_80gb_sxm4",
        display_name="NVIDIA A100 80GB SXM4",
        arch="sm_80",
        compute_capability="8.0",
        family="Ampere Datacenter (GA100)",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=108,
        cuda_cores=6912,
        l2_cache_mib=40.0,
        peak_dram_bw_gbs=2039.0,
        memory_gb=80.0,
        memory_bus_bits=5120,
        memory_type="HBM2e",
        memory_ecc=True,
        tdp_watts=400,
        notes=(
            "Reference-only sm_80 SKU (80 GB HBM2e, 2,039 GB/s, 400 W standard; up to 500 W CTS). "
            "Not a supported cuda-xray analysis target; never project sm_86 defaults onto sm_80."
        ),
        spec_provenance=(
            f"{SRC_A100_DS} (Specifications table, p. 1: A100 80GB SXM); "
            f"{SRC_A100_WP} (Table 4, pp. 36-37: GA100 108 SMs, 40 MiB L2, 5120-bit)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.0)",
            cores_src=f"{SRC_A100_WP} (Table 4, p. 36: 6912 FP32 cores on GA100 A100)",
            sm_src=f"{SRC_A100_WP} (Table 4, p. 36: 108 SMs)",
            mem_gb_src=f"{SRC_A100_DS} (p. 1: 80GB HBM2e)",
            mem_bus_src=f"{SRC_A100_WP} (Table 4, p. 36: 5120-bit)",
            mem_type_src=f"{SRC_A100_DS} (p. 1: HBM2e)",
            ecc_src=f"{SRC_A100_WP} (A100 HBM2 DRAM Subsystem: ECC Memory Resiliency)",
            bw_src=f"{SRC_A100_DS} (p. 1: 2,039GB/s)",
            l2_src=f"{SRC_A100_WP} (Table 4, p. 37: 40960 KB = 40 MiB)",
            tdp_src=f"{SRC_A100_DS} (p. 1: 400W standard; up to 500W CTS)",
        ),
        live_match_names=("NVIDIA A100-SXM4-80GB", "NVIDIA A100 80GB SXM4"),
    ),
    "a30": ChipProfile(
        chip_id="a30",
        display_name="NVIDIA A30",
        arch="sm_80",
        compute_capability="8.0",
        family="Ampere Datacenter (GA100)",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=933.0,
        memory_gb=24.0,
        memory_bus_bits=3072,
        memory_type="HBM2",
        memory_ecc=True,
        tdp_watts=165,
        notes=(
            "Reference-only sm_80 PCIe SKU (24 GB HBM2 ECC, 3,072-bit, 933 GB/s, 165 W). "
            "SM count, CUDA core count, and L2 cache are not published in NVIDIA's A30 datasheet "
            "or product brief. Not a supported cuda-xray analysis target."
        ),
        spec_provenance=(
            f"{SRC_A30_DS} (System Specifications, p. 1); "
            f"{SRC_A30_PB} (PB-10418-001_v03 Table 1-3, pp. 3-5); {SRC_CUDA_GPUS} (row 8.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 8.0)",
            mem_gb_src=f"{SRC_A30_PB} (Table 2, p. 4: 24 GB) & {SRC_A30_DS} (p. 1)",
            mem_bus_src=f"{SRC_A30_PB} (Table 2, p. 4: 3072 bits)",
            mem_type_src=f"{SRC_A30_PB} (Table 2-3, pp. 4-5: HBM2, ECC enabled)",
            ecc_src=f"{SRC_A30_PB} (Table 3, p. 5: ECC support Enabled by default)",
            bw_src=f"{SRC_A30_PB} (Table 2, p. 4: Up to 933 GB/s) & {SRC_A30_DS} (p. 1)",
            tdp_src=f"{SRC_A30_PB} (Table 1, p. 3: 165 W) & {SRC_A30_DS} (p. 1)",
        ),
        live_match_names=("NVIDIA A30",),
    ),

    # =======================================================================
    # HOPPER DATACENTER GH100 (sm_90, CC 9.0) — REFERENCE ONLY
    # =======================================================================
    "h100_sxm5_80gb": ChipProfile(
        chip_id="h100_sxm5_80gb",
        display_name="NVIDIA H100 80GB SXM5",
        arch="sm_90",
        compute_capability="9.0",
        family="Hopper",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=132,
        cuda_cores=16896,
        l2_cache_mib=50.0,
        peak_dram_bw_gbs=3350.0,
        memory_gb=80.0,
        memory_bus_bits=5120,
        memory_type="HBM3",
        memory_ecc=True,
        tdp_watts=700,
        notes=(
            "Reference-only sm_90 SXM5 SKU (132 SMs, 80 GB HBM3 ECC, 3.35 TB/s, 50 MB L2, up to 700 W). "
            "Not a supported cuda-xray analysis target."
        ),
        spec_provenance=(
            f"{SRC_H100_WP} (p. 18: 132 SMs, 16896 FP32 cores, 10x 512-bit = 5120-bit, 50 MB L2; "
            f"p. 38: sideband ECC on HBM3); {SRC_H100_PAGE} (Specifications table: 80GB, 3.35TB/s, Up to 700W)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 9.0)",
            cores_src=f"{SRC_H100_WP} (p. 18: 16896 FP32 CUDA Cores)",
            sm_src=f"{SRC_H100_WP} (p. 18: 132 SMs)",
            mem_gb_src=f"{SRC_H100_WP} (p. 18: 80 GB HBM3) & {SRC_H100_PAGE}",
            mem_bus_src=f"Derived from {SRC_H100_WP} p. 18 (10 x 512-bit Memory Controllers = 5120-bit)",
            mem_type_src=f"{SRC_H100_WP} (p. 18: HBM3)",
            ecc_src=f"{SRC_H100_WP} (p. 38: sideband ECC on HBM3)",
            bw_src=f"{SRC_H100_PAGE} (Specifications table: 3.35TB/s = 3,350 GB/s)",
            l2_src=f"{SRC_H100_WP} (p. 18: 50 MB L2 Cache)",
            tdp_src=f"{SRC_H100_PAGE} (Specifications table: Up to 700W configurable)",
        ),
        live_match_names=("NVIDIA H100 80GB HBM3", "NVIDIA H100 SXM5 80GB"),
    ),
    "h100_pcie_80gb": ChipProfile(
        chip_id="h100_pcie_80gb",
        display_name="NVIDIA H100 80GB PCIe",
        arch="sm_90",
        compute_capability="9.0",
        family="Hopper",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=114,
        cuda_cores=14592,
        l2_cache_mib=50.0,
        peak_dram_bw_gbs=2000.0,
        memory_gb=80.0,
        memory_bus_bits=5120,
        memory_type="HBM2e",
        memory_ecc=True,
        tdp_watts=350,
        notes=(
            "Reference-only sm_90 PCIe SKU (114 SMs, 80 GB HBM2e ECC, 5,120-bit, 2,000 GB/s, "
            "50 MB L2, 350 W TDP). Final memory, bus, ECC, bandwidth, and TDP confirmed in "
            "NVIDIA H100 PCIe Product Brief PB-11133-001_v02 (Nov 2022). Not a supported cuda-xray analysis target."
        ),
        spec_provenance=(
            f"{SRC_H100_PCIE_PB} (PB-11133-001_v02, Nov 2022, Tables 1-3: 80 GB HBM2e, 5,120-bit, 2,000 GB/s, "
            f"350 W, ECC Enabled); {SRC_H100_WP} (p. 18: 114 SMs, 14592 FP32 cores, 50 MB L2; "
            f"p. 38: sideband ECC on HBM2e); {SRC_CUDA_GPUS} (row 9.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 9.0)",
            cores_src=f"Derived from {SRC_H100_WP} p. 18 (114 SMs * 128 FP32 CUDA Cores/SM = 14,592)",
            sm_src=f"{SRC_H100_WP} (p. 18: 114 SMs)",
            mem_gb_src=f"{SRC_H100_PCIE_PB} (PB-11133-001_v02 Table 2: 80 GB HBM2e)",
            mem_bus_src=f"{SRC_H100_PCIE_PB} (PB-11133-001_v02 Table 2: 5,120 bits)",
            mem_type_src=f"{SRC_H100_PCIE_PB} (PB-11133-001_v02 Table 2: HBM2e)",
            ecc_src=(
                f"{SRC_H100_PCIE_PB} (PB-11133-001_v02 Table 3: ECC support Enabled) "
                f"& {SRC_H100_WP} (p. 38: sideband ECC on HBM2e)"
            ),
            bw_src=f"{SRC_H100_PCIE_PB} (PB-11133-001_v02 Table 2: Peak memory bandwidth 2,000 GB/s)",
            l2_src=f"{SRC_H100_WP} (p. 18: 50 MB L2 Cache)",
            tdp_src=f"{SRC_H100_PCIE_PB} (PB-11133-001_v02 Table 1: 350 W TDP)",
        ),
        live_match_names=("NVIDIA H100 PCIe", "NVIDIA H100 80GB PCIe"),
    ),
    "h100_nvl_94gb": ChipProfile(
        chip_id="h100_nvl_94gb",
        display_name="NVIDIA H100 NVL (94 GB)",
        arch="sm_90",
        compute_capability="9.0",
        family="Hopper",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=3938.0,
        memory_gb=94.0,
        memory_bus_bits=6016,
        memory_type="HBM3",
        memory_ecc=True,
        tdp_watts=400,
        tdp_range_watts=(200, 400),
        notes=(
            "Reference-only sm_90 PCIe NVL SKU (94 GB HBM3 ECC, 6,016-bit, 3,938 GB/s, 200-400 W). "
            "SM count, CUDA core count, and L2 cache are not published in PB-11773-001_v01."
        ),
        spec_provenance=(
            f"{SRC_H100_NVL_PB} (PB-11773-001_v01 Table 1-3, pp. 3-5); "
            f"{SRC_H100_PAGE} (Specifications table)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 9.0)",
            mem_gb_src=f"{SRC_H100_NVL_PB} (Table 2, p. 4: 94 GB) & {SRC_H100_PAGE}",
            mem_bus_src=f"{SRC_H100_NVL_PB} (Table 2, p. 4: 6,016 bits)",
            mem_type_src=f"{SRC_H100_NVL_PB} (Table 2-3, pp. 4-5: HBM3, ECC enabled)",
            ecc_src=f"{SRC_H100_NVL_PB} (Table 3, p. 5: ECC support Enabled)",
            bw_src=f"{SRC_H100_NVL_PB} (Table 2, p. 4: 3,938 GB/s)",
            tdp_src=f"{SRC_H100_NVL_PB} (Table 1, p. 3: 400 W max default, 200 W min)",
        ),
        live_match_names=("NVIDIA H100 NVL",),
    ),
    "h200_sxm_141gb": ChipProfile(
        chip_id="h200_sxm_141gb",
        display_name="NVIDIA H200 SXM (141 GB)",
        arch="sm_90",
        compute_capability="9.0",
        family="Hopper",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=4800.0,
        memory_gb=141.0,
        memory_bus_bits=None,
        memory_type="HBM3e",
        memory_ecc=None,
        tdp_watts=700,
        notes=(
            "Reference-only sm_90 SXM SKU (141 GB HBM3e, 4.8 TB/s, up to 700 W configurable). "
            "SM count, bus width, ECC, and L2 cache are not published on NVIDIA's public H200 page."
        ),
        spec_provenance=f"{SRC_H200_PAGE} (Specifications table: H200 SXM); {SRC_CUDA_GPUS} (row 9.0)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 9.0)",
            mem_gb_src=f"{SRC_H200_PAGE} (Specifications table: 141GB HBM3e)",
            mem_type_src=f"{SRC_H200_PAGE} (HBM3e)",
            bw_src=f"{SRC_H200_PAGE} (Specifications table: 4.8TB/s = 4,800 GB/s)",
            tdp_src=f"{SRC_H200_PAGE} (Specifications table: Up to 700W configurable)",
        ),
        live_match_names=("NVIDIA H200", "NVIDIA H200 SXM"),
    ),
    "h200_nvl_141gb": ChipProfile(
        chip_id="h200_nvl_141gb",
        display_name="NVIDIA H200 NVL (141 GB)",
        arch="sm_90",
        compute_capability="9.0",
        family="Hopper",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=4800.0,
        memory_gb=141.0,
        memory_bus_bits=None,
        memory_type="HBM3e",
        memory_ecc=None,
        tdp_watts=600,
        notes=(
            "Reference-only sm_90 PCIe NVL SKU (141 GB HBM3e, 4.8 TB/s, up to 600 W configurable). "
            "SM count, bus width, ECC, and L2 cache are not published on NVIDIA's public H200 page."
        ),
        spec_provenance=f"{SRC_H200_PAGE} (Specifications table: H200 NVL); {SRC_CUDA_GPUS} (row 9.0)",
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 9.0)",
            mem_gb_src=f"{SRC_H200_PAGE} (Specifications table: 141GB HBM3e)",
            mem_type_src=f"{SRC_H200_PAGE} (HBM3e)",
            bw_src=f"{SRC_H200_PAGE} (Specifications table: 4.8TB/s = 4,800 GB/s)",
            tdp_src=f"{SRC_H200_PAGE} (Specifications table: Up to 600W configurable)",
        ),
        live_match_names=("NVIDIA H200 NVL",),
    ),

    # =======================================================================
    # BLACKWELL DATACENTER (sm_100, CC 10.0) — REFERENCE ONLY (NOT sm_120!)
    # =======================================================================
    "b200_hgx": ChipProfile(
        chip_id="b200_hgx",
        display_name="NVIDIA B200 (HGX B200 per-GPU)",
        arch="sm_100",
        compute_capability="10.0",
        family="Blackwell Datacenter",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=7700.0,
        memory_gb=180.0,
        memory_bus_bits=None,
        memory_type="HBM3e",
        memory_ecc=None,
        tdp_watts=1000,
        gpus_per_board=8,
        board_memory_gb=1400.0,
        board_peak_dram_bw_gbs=62000.0,
        board_tdp_watts=None,
        notes=(
            "Reference-only sm_100 datacenter GPU — strictly separate from sm_120! Individual GPU "
            "specs on 8-GPU HGX B200 baseboard: 180 GB HBM3e, 7.7 TB/s, configurable up to 1,000 W "
            "(8-GPU board totals: 1.4 TB HBM3e, 62 TB/s). SM count, bus width, ECC, and L2 cache are "
            "unpublished in NVIDIA's Blackwell Datasheet."
        ),
        spec_provenance=(
            f"{SRC_BLACKWELL_DC_DS} (Technical Specifications, p. 8: Individual Blackwell GPU "
            f"Specifications & HGX B200); {SRC_CUDA_GPUS} (table row 10.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 10.0: NVIDIA B200)",
            mem_gb_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: 180 GB HBM3E per GPU)",
            mem_type_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: HBM3E)",
            bw_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: 7.7 TB/s = 7,700 GB/s per GPU)",
            tdp_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: Configurable up to 1,000 W per GPU)",
            board_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: 8-GPU HGX B200 baseboard = 1.4 TB HBM3E, 62 TB/s)",
        ),
        live_match_names=("NVIDIA B200",),
    ),
    "gb200": ChipProfile(
        chip_id="gb200",
        display_name="NVIDIA GB200 (NVL72 / NVL4 per-GPU)",
        arch="sm_100",
        compute_capability="10.0",
        family="Blackwell Datacenter",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=8000.0,
        memory_gb=186.0,
        memory_bus_bits=None,
        memory_type="HBM3e",
        memory_ecc=None,
        tdp_watts=1200,
        notes=(
            "Reference-only sm_100 datacenter GPU — strictly separate from sm_120! Individual "
            "Blackwell GPU specs in GB200 NVL72 (72 GPUs / 36 Grace CPUs, 13.5 TB HBM3e, 576 TB/s) "
            "and GB200 NVL4 (4 GPUs / 2 Grace CPUs, 32 TB/s): 186 GB HBM3e, 8 TB/s, configurable "
            "up to 1,200 W. SM count, bus width, ECC, and L2 cache unpublished in datasheet."
        ),
        spec_provenance=(
            f"{SRC_BLACKWELL_DC_DS} (Technical Specifications, p. 8: GB200 NVL72 / NVL4 Individual "
            f"Blackwell GPU Specifications); {SRC_CUDA_GPUS} (table row 10.0)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 10.0: NVIDIA GB200)",
            mem_gb_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: 186 GB HBM3E per GPU)",
            mem_type_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: HBM3E)",
            bw_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: 8 TB/s = 8,000 GB/s per GPU)",
            tdp_src=f"{SRC_BLACKWELL_DC_DS} (p. 8: Configurable up to 1,200 W per GPU)",
        ),
        live_match_names=("NVIDIA GB200",),
    ),

    # =======================================================================
    # BLACKWELL ULTRA DATACENTER (sm_103, CC 10.3) — REFERENCE ONLY (NOT sm_120!)
    # =======================================================================
    "b300_hgx": ChipProfile(
        chip_id="b300_hgx",
        display_name="NVIDIA B300 (HGX B300 per-GPU)",
        arch="sm_103",
        compute_capability="10.3",
        family="Blackwell Ultra Datacenter",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=7700.0,
        memory_gb=270.0,
        memory_bus_bits=None,
        memory_type="HBM3e",
        memory_ecc=None,
        tdp_watts=1100,
        gpus_per_board=8,
        board_memory_gb=2100.0,
        board_peak_dram_bw_gbs=62000.0,
        board_tdp_watts=None,
        notes=(
            "Reference-only sm_103 Blackwell Ultra GPU — strictly separate from sm_120! Individual "
            "GPU specs on 8-GPU HGX B300 baseboard: 270 GB HBM3e, 7.7 TB/s, configurable up to "
            "1,100 W (8-GPU board totals: 2.1 TB fast memory, 62 TB/s). Linux driver 610.43.02 "
            "supportedchips (PCI ID 3182 10DE 20E6) also lists 'NVIDIA B300 SXM6 AC'. SM count, "
            "bus width, ECC, and L2 cache unpublished in NVIDIA Blackwell Ultra Datasheet."
        ),
        spec_provenance=(
            f"{SRC_BLACKWELL_ULTRA_DS} (Technical Specifications, p. 5: Individual Blackwell Ultra "
            f"GPU Specifications & HGX B300); {SRC_CUDA_GPUS} (table row 10.3); "
            f"{SRC_DRIVER_LINUX_610} (PCI ID 3182 10DE 20E6: NVIDIA B300 SXM6 AC)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 10.3: NVIDIA B300)",
            mem_gb_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: 270 GB HBM3E per GPU)",
            mem_type_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: HBM3E)",
            bw_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: 7.7 TB/s = 7,700 GB/s per GPU)",
            tdp_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: Configurable up to 1,100 W per GPU)",
            board_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: 8-GPU HGX B300 baseboard = 2.1 TB, 62 TB/s)",
        ),
        live_match_names=("NVIDIA B300", "NVIDIA B300 SXM6 AC"),
    ),
    "gb300": ChipProfile(
        chip_id="gb300",
        display_name="NVIDIA GB300 (GB300 NVL72 per-GPU)",
        arch="sm_103",
        compute_capability="10.3",
        family="Blackwell Ultra Datacenter",
        segment="datacenter",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=8000.0,
        memory_gb=279.0,
        memory_bus_bits=None,
        memory_type="HBM3e",
        memory_ecc=None,
        tdp_watts=1400,
        notes=(
            "Reference-only sm_103 Blackwell Ultra GPU — strictly separate from sm_120! Individual "
            "GPU specs in GB300 NVL72 (72 GPUs / 36 Grace CPUs, 20 TB HBM3e, 37 TB fast memory, "
            "576 TB/s): 279 GB HBM3e, 8 TB/s, configurable up to 1,400 W. Bare driver name "
            "'NVIDIA GB300' maps to two PCI IDs (31C2, 31C3) and overlaps with DGX Station GB300 "
            "(252 GB), so live resolution requires explicit edition evidence. SM count, bus width, "
            "ECC, and L2 cache unpublished in datasheet."
        ),
        spec_provenance=(
            f"{SRC_BLACKWELL_ULTRA_DS} (Technical Specifications, p. 5: GB300 NVL72 Individual "
            f"Blackwell Ultra GPU Specifications); {SRC_CUDA_GPUS} (table row 10.3); "
            f"{SRC_DRIVER_LINUX_610} (PCI IDs 31C2 / 31C3: NVIDIA GB300)"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 10.3: NVIDIA GB300)",
            mem_gb_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: 279 GB HBM3E per GPU)",
            mem_type_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: HBM3E)",
            bw_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: 8 TB/s = 8,000 GB/s per GPU)",
            tdp_src=f"{SRC_BLACKWELL_ULTRA_DS} (p. 5: Configurable up to 1,400 W per GPU)",
        ),
        live_match_names=("NVIDIA GB300 NVL72", "NVIDIA GB300"),
        live_match_policy="requires_edition",
    ),
    "gb300_dgx_station": ChipProfile(
        chip_id="gb300_dgx_station",
        display_name="NVIDIA GB300 (DGX Station)",
        arch="sm_103",
        compute_capability="10.3",
        family="Blackwell Ultra Datacenter",
        segment="workstation_rtx_pro",
        support_tier="reference_only",
        sm_count=None,
        cuda_cores=None,
        l2_cache_mib=None,
        peak_dram_bw_gbs=7100.0,
        memory_gb=252.0,
        memory_bus_bits=None,
        memory_type="HBM3e",
        memory_ecc=True,
        tdp_watts=None,
        notes=(
            "Reference-only sm_103 desktop supercomputer SKU (NVIDIA DGX Station GB300): "
            "252 GB HBM3e ECC GPU memory + 496 GB LPDDR5x ECC CPU memory (748 GB total coherent "
            "memory), 7.1 TB/s GPU memory bandwidth. Bare driver name 'NVIDIA GB300' is shared "
            "across GB300 editions/PCI IDs, so live resolution requires explicit edition evidence. "
            "SM count, bus width, L2 cache, and standalone GPU TDP unpublished."
        ),
        spec_provenance=(
            f"{SRC_DGX_STATION_GB300_DS} (Technical Specifications, p. 3: 252 GB HBM3e ECC + "
            f"496 GB LPDDR5x = 748 GB coherent, 7.1 TB/s); {SRC_DGX_STATION_PAGE}; "
            f"{SRC_CUDA_GPUS} (table row 10.3: NVIDIA GB300 (DGX Station))"
        ),
        field_provenance=_make_prov(
            cc_src=f"{SRC_CUDA_GPUS} (table row 10.3: NVIDIA GB300 (DGX Station))",
            mem_gb_src=f"{SRC_DGX_STATION_GB300_DS} (p. 3: 252 GB HBM3e ECC GPU memory) & {SRC_DGX_STATION_PAGE}",
            mem_type_src=f"{SRC_DGX_STATION_GB300_DS} (p. 3: HBM3e ECC) & {SRC_DGX_STATION_PAGE}",
            ecc_src=f"{SRC_DGX_STATION_GB300_DS} (p. 3: 252 GB HBM3e ECC) & {SRC_DGX_STATION_PAGE}",
            bw_src=f"{SRC_DGX_STATION_GB300_DS} (p. 3: 7.1 TB/s = 7,100 GB/s) & {SRC_DGX_STATION_PAGE}",
        ),
        live_match_names=("NVIDIA GB300 (DGX Station)", "NVIDIA DGX Station GB300", "NVIDIA GB300"),
        live_match_policy="requires_edition",
    ),
}

ALL_CHIP_PROFILES: dict[str, ChipProfile] = {
    **CHIP_PROFILES,
    **REFERENCE_ONLY_CHIP_PROFILES,
}


# ---------------------------------------------------------------------------
# Explicitly Documented Catalog Gaps & Exclusions (Inventory Audit)
# ---------------------------------------------------------------------------

CATALOG_GAPS_AND_EXCLUSIONS: tuple[dict[str, str], ...] = (
    {
        "item": "NVIDIA GB10 OEM desktops (64 GB / partner variants) & NVIDIA RTX Spark N1X (CC 12.1)",
        "arch": "sm_121",
        "reason": (
            "GB10 whitepaper (p. 13) notes partner OEM systems, and NVIDIA RTX Spark N1X "
            "(nvidia.com/en-us/products/rtx-spark/) ships OEM-configured Windows-on-Arm 6,144-core "
            "and 5,120-core SKUs (45-80 W, up to 128 GB / 64 GB). Excluded from auto-matching to "
            "prevent silently projecting DGX Spark 128 GB / 140 W specs onto OEM/N1X systems."
        ),
        "primary_source": f"{SRC_GB10_WP} (p. 13); {SRC_RTX_SPARK}",
    },
    {
        "item": "NVIDIA B100 (Blackwell Datacenter)",
        "arch": "sm_100",
        "reason": (
            "Announced at GTC 2024 (700 W air-cooled) and superseded in NVIDIA's current Blackwell "
            "Datasheet (Oct 2025) and CUDA GPU CC table by HGX B200 and GB200. Not curated as a "
            "standalone SKU because NVIDIA no longer publishes a standalone B100 specification table."
        ),
        "primary_source": f"{SRC_CUDA_GPUS} (row 10.0); {SRC_BLACKWELL_DC_DS} (p. 8)",
    },
    {
        "item": "Ampere Workstation RTX A-series Laptop GPUs (RTX A5500/A5000/A4500/A4000/A3000/A2000/A1000/A500 Laptop)",
        "arch": "sm_86",
        "reason": (
            "While GeForce RTX 30-series Laptop GPUs are curated from NVIDIA's official UK table "
            "(nvidia.com/en-gb/geforce/laptops/30-series/), NVIDIA's live workstation laptop "
            "comparison pages no longer publish per-SKU RTX A-series Laptop specification tables. "
            "Excluded rather than populated from third-party databases; live resolution preserves "
            "generic device properties without collapsing to desktop RTX A-series SKUs."
        ),
        "primary_source": f"{SRC_PRO_LAPTOP_CMP}; {SRC_RTX_30_LAPTOP_GB}",
    },
    {
        "item": "Regional / Export & Specialized Datacenter/Laptop Variants (RTX 3050 A Laptop, A100-SXM-64GB, A800, H800, H20/H20-3e, GH200, Vera Rubin, Embedded Modules)",
        "arch": "sm_80 / sm_86 / sm_89 / sm_90 / sm_107",
        "reason": (
            "GeForce RTX 3050 A Laptop GPU (Ada-architecture OEM laptop refresh distinct from Ampere "
            "RTX 3050 Laptop GPUs), NVIDIA A100-SXM-64GB (specialized SXM variant omitted from "
            "standard A100 40/80 GB datasheets), A800 (40/80GB PCIe/SXM4/Active), H800, H20/H20-3e "
            "(regional Hopper), GH200 (Grace Hopper), VR NVL72 (CC 10.7), and embedded MXM modules "
            "(RTX A4500/A2000/A1000/A500/2000 Ada Embedded GPU) are either out-of-scope or specialized "
            "variants without standalone public NVIDIA spec sheets. Live resolution treats them as "
            "unlisted and preserves raw live properties."
        ),
        "primary_source": f"{SRC_DRIVER_LINUX_610}; {SRC_DRIVER_SOLARIS_575}; {SRC_DRIVER_LINUX_575}; {SRC_CUDA_GPUS}",
    },
    {
        "item": "Unpublished Physical Hardware Specs on Curated Identities (Strictly NVIDIA-Primary Only)",
        "arch": "sm_86 / sm_89 / sm_120 / sm_80 / sm_90 / sm_100 / sm_103",
        "reason": (
            "Curated facts use NVIDIA-primary sources only and never equate vGPU framebuffers or "
            "non-NVIDIA cloud/partner specs with curated hardware facts: L20, L20 Liquid-Cooled, "
            "L2 (vGPU framebuffer is not equated to physical VRAM), RTX 2000E Ada, RTX 5090 D "
            "(original nvidia.cn URL redirects to rtx-5090-d-v2), A10G (AWS EC2 G5 details kept "
            "strictly in external_notes), A10M, and RTX A4000H are curated as distinct NVIDIA "
            "driver/vGPU identities with unpublished physical fields explicitly null in unknown_fields. "
            "Workstation datasheets (RTX PRO Blackwell, RTX Ada, RTX 5880 Ada, RTX 2000 Ada, "
            "RTX A5500..A400) and several GeForce/datacenter sheets omit L2 cache, bandwidth, bus "
            "width, and/or SM counts; all omitted fields remain None in unknown_fields."
        ),
        "primary_source": "See per-SKU field_provenance, external_notes, and unknown_fields.",
    },
)


def catalog_summary() -> dict[str, Any]:
    """Return structured SKU counts by support tier, architecture, family, and segment."""
    by_arch: dict[str, int] = {}
    by_family: dict[str, int] = {}
    by_segment: dict[str, int] = {}
    supported_by_family: dict[str, int] = {}
    ref_only_by_family: dict[str, int] = {}

    for prof in ALL_CHIP_PROFILES.values():
        by_arch[prof.arch] = by_arch.get(prof.arch, 0) + 1
        by_family[prof.family] = by_family.get(prof.family, 0) + 1
        by_segment[prof.segment] = by_segment.get(prof.segment, 0) + 1
        if prof.analysis_supported:
            supported_by_family[prof.family] = supported_by_family.get(prof.family, 0) + 1
        else:
            ref_only_by_family[prof.family] = ref_only_by_family.get(prof.family, 0) + 1

    return {
        "total_skus": len(ALL_CHIP_PROFILES),
        "supported_skus": len(CHIP_PROFILES),
        "reference_only_skus": len(REFERENCE_ONLY_CHIP_PROFILES),
        "by_arch": by_arch,
        "by_family": by_family,
        "supported_by_family": supported_by_family,
        "reference_only_by_family": ref_only_by_family,
        "by_segment": by_segment,
        "documented_gaps_count": len(CATALOG_GAPS_AND_EXCLUSIONS),
    }
