# CUDA X-Ray Curated SKU Catalog, Provenance & Live Resolution

`cuda-xray` catalogs **111 primary-source NVIDIA SKUs** across **4 supported analysis architecture families** (`sm_86`, `sm_89`, `sm_120`/`sm_120a`, `sm_121`/`sm_121a`) with **zero reference-only datacenter stubs**. Unsupported architectures (`sm_80`, `sm_90`, `sm_100`, `sm_103`, `sm_75`) and unsupported datacenter cards (`A100`, `A30`, `H100`, `H200`, `B200`, `GB200`, `B300`, `GB300`) fail closed across `chip-info`, `toolchain`, `analyze`, `profile`, `dossier`, and `pick` so unsupported SM defaults are never projected.

> **CLI Tip:** Use `cuda-xray chip-info --list --brief` or `cuda-xray chip-info --arch sm_120a --brief` for compact listings, or `cuda-xray chip-info --chip <sku_key>` for a single GPU. Pass `--full` only when you want the complete raw provenance JSON.

---

## Supported Architecture Families

| SM Target | Architecture Family | Curated SKUs | Max Warps / Blocks / Barriers per SM | SMEM / Block (Opt-In + 1 KiB Rsvd) | Verification Status | Analysis / ISA Capabilities |
|---|---|---:|---:|---:|---|---|
| `sm_86` | Ampere (GeForce, RTX Workstation, PCIe A40/A16/A10/A10G/A10M/A2, 30-Series Laptops) | **38** | 48 / 16 / 16 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Offline compiler/SASS/PTX/occupancy verified | Full offline analysis (`cp.async`, `mma.sync` FP16/BF16/INT8; no FP8/NVFP4/TMA) |
| `sm_89` | Ada Lovelace (GeForce, RTX Ada/5880/2000E, PCIe L40S/L40/L4/L20/L20 LC/L2, Laptops) | **38** | 48 / 24 / 24 (no occ cap) | 99 KiB + 1 KiB (100 KiB/SM) | Offline compiler/SASS/PTX/occupancy verified | Full offline analysis (native FP8 `mma.sync` k32 `QMMA`; no NVFP4/TMA) |
| `sm_120` / `sm_120a` | Blackwell (RTX PRO, GeForce 50, Laptops) | **34** | 48 / 24 / 24 (caps occ) | 99 KiB + 1 KiB (100 KiB/SM) | **Offline + live end-to-end verified on `sm_120` (RTX PRO 6000 Blackwell)** | Full analysis (FP8 k32 & 1D TMA on `sm_120`; NVFP4 `kind::mxf4nvf4` requires `sm_120a`; no `wgmma`/`tcgen05`) |
| `sm_121` / `sm_121a` | Blackwell GB10 SoC (DGX Spark 128 GB unified) | **1** | 48 / 24 / 24 (caps occ) | 99 KiB + 1 KiB (100 KiB/SM) | Offline compiler/SASS/PTX/occupancy verified | Full offline analysis (same SM ISA as `sm_120*`; ~273 GB/s unified LPDDR5x) |

**Totals:** **111 supported curated SKUs** (35 Blackwell [`sm_120`: 34, `sm_121`: 1], 38 Ada Lovelace [`sm_89`], 38 Ampere [`sm_86`]).

---

## Primary-Source Provenance & Exact Derivations

Every populated field in [`src/cuda_xray/sku_catalog.py`](../src/cuda_xray/sku_catalog.py) -- including GPU-level `memory_ecc` -- carries field-level provenance (`field_provenance`) referencing **strictly primary NVIDIA sources** (official datasheet PDFs, architecture whitepapers, product briefs, official driver `supportedchips.html` tables, and official `nvidia.com` / `nvidia.cn` / `developer.nvidia.com` / `docs.nvidia.com` pages).

- Non-NVIDIA cloud/partner information (such as AWS EC2 G5 details for `a10g`) is kept strictly separate in `external_notes` and never promoted into curated NVIDIA facts.
- vGPU profile framebuffers (such as `L20-48C` or `L2-24C`) are never equated with physical GPU memory.
- `memory_ecc` tracks GPU-level ECC (GeForce RTX 50-series GDDR7 always-on on-die single-bit correction documented in RTX Blackwell Whitepaper v1.1 p. 14 does not by itself establish GPU-level ECC or a VRAM reservation).
- Any field omitted by primary NVIDIA sources -- including GPU-level ECC when a document is silent rather than explicitly stating ECC -- is recorded as `null` (`unknown`) and listed in `unknown_fields` (never inferred `false` from silence).

**Exact derivations documented in `field_provenance`:**
- `sm_count = cuda_cores // 128` for `sm_86` (Ampere GA102 Whitepaper v2.0 p. 14), `sm_89` (Ada Whitepaper p. 8), `sm_120` (RTX Blackwell Whitepaper v1.1 pp. 10, 46), and `sm_121` (GB10 Whitepaper Table 4 p. 8).
- `A10` SM count (`72`) and CUDA cores (`9,216`) are derived from `72 RT Cores` (1 RT Core and 128 FP32 CUDA cores per GA10x SM; A10 Datasheet p. 1 & GA102 Whitepaper pp. 7, 14).
- **RTX PRO 5000 Blackwell (72 GB vs. 48 GB):** NVIDIA's official datasheet ([`workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf`](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-5000-blackwell/workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf), p. 3) shows both variants share 14,080 CUDA cores (110 SMs), 384-bit GDDR7 ECC, 1,344 GB/s bandwidth, and 300 W TDP; they are explicitly distinguished by capacity (`rtx_pro_5000_blackwell_72gb` vs. `rtx_pro_5000_blackwell_48gb`).

---

## Conservative SKU Keys & Live NVML/CUDA Resolution

- **Explicit SKU keys only (`--chip`):** Multi-variant products never silently coerce to a default edition. Ambiguous names such as `rtx_pro_5000_blackwell`, `rtx_pro_6000_blackwell`, `rtx_pro_4500_blackwell`, `rtx_5060_ti`, `rtx_4070`, `rtx_4060_ti`, `rtx_3080`, `rtx_3060_ti`, `rtx_3060`, `rtx_3050`, `rtx_a2000`, or bare `sm_120` are explicitly rejected with candidate keys. Passing conflicting `--chip` and `--arch` flags fails closed with an error.
- **Conservative live resolution (`resolve_live_device_profile`):** When `--live` queries `nvidia-smi` or a compiled CUDA helper, every live device keeps its raw observed fields verbatim (zero invented properties) and receives a `profile_resolution` verdict (`matched`, `ambiguous`, `conflict`, or `unlisted`):
  - Requires exact normalized product name (never strips suffixes like `Ti`, `SUPER`, `D`, `D v2`, `SFF`, `Server`, `Max-Q`, `NVL`, `SXM`, `G`, `S`).
  - Strictly partitions laptop/mobile vs. desktop/server GPUs (laptops never collapse to desktop SKUs; desktop `RTX PRO 6000 Blackwell Max-Q Workstation Edition` is explicitly distinguished).
  - Disambiguates multi-capacity variants via live VRAM allowing realistic reservations (`[93%, 102%]` non-ECC discrete, `[90%, 102%]` ECC discrete, `[85%, 102%]` unified `gb10`) -- keeping capacity tiers strictly disjoint and rejecting near-capacity conflicts (e.g., 60 GB PRO 5000, 11 GiB RTX 3080, 64 GB OEM GB10).
  - Disambiguates memory-type variants (`rtx_4070_gddr6x` vs `rtx_4070_gddr6`, `rtx_3060_ti_gddr6` vs `rtx_3060_ti_gddr6x`) strictly via `memory_type` (remaining `ambiguous` when unavailable, even if another field leaves only one surviving candidate).
  - Validates GPU ordinal, name, single-minor-digit compute capability (`X.Y`), requested CSV schema width (`5..9` columns, rejecting shifted/excess columns and non-decimal numeric literals such as `32_768`), and all supplied native CUDA/NVML property types and domains across both `nvidia-smi` CSV and the CUDA helper before matching -- distinguishing documented NVML unavailable markers (`N/A`, `[N/A]`, `[Not Supported]`, `[Unknown Error]`) from corrupted values, never inventing GPU ordinals, and retaining malformed rows in `invalid_devices` for diagnostics.
  - Cross-checks live compute capability / SM arch, memory bus width, memory type, SM count, and L2 cache whenever present; any contradiction or malformed field returns `conflict`, sets `analysis_supported: false`, and marks `target_consistency.consistent: false`.
  - Immediately marks OEM, Engineering Sample, `N1X` / `RTX Spark`, `GRID` / `vGPU`, unlisted suffixes, or unknown cards as `unlisted`, preserving raw live telemetry without inventing datasheet numbers.

---

## Complete Curated SKU Tables (`--chip <sku_key>`)

### Blackwell Supported SKUs (35 SKUs: `sm_120`: 34, `sm_121`: 1)

| SKU Key (`--chip`) | Display Name | Arch | SM / Cores | Memory | Bus | Peak BW | L2 | Power |
|---|---|---|---:|---|---:|---:|---:|---:|
| `rtx_pro_6000_blackwell_workstation` | NVIDIA RTX PRO 6000 Blackwell Workstation Edition | `sm_120` | 188 / 24064 | 96 GB GDDR7 ECC | 512-bit | 1792 GB/s | unknown | 600 W |
| `rtx_pro_6000_blackwell_max_q` | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | `sm_120` | 188 / 24064 | 96 GB GDDR7 ECC | 512-bit | 1792 GB/s | unknown | 300 W |
| `rtx_pro_6000_blackwell_server` | NVIDIA RTX PRO 6000 Blackwell Server Edition | `sm_120` | 188 / 24064 | 96 GB GDDR7 ECC | 512-bit | 1597 GB/s | unknown | 600 W |
| `rtx_pro_5500_blackwell_workstation` | NVIDIA RTX PRO 5500 Blackwell Workstation Edition | `sm_120` | 170 / 21760 | 84 GB GDDR7 ECC | 448-bit | 1398 GB/s | unknown | 600 W |
| `rtx_pro_5000_blackwell_72gb` | NVIDIA RTX PRO 5000 Blackwell (72 GB) | `sm_120` | 110 / 14080 | 72 GB GDDR7 ECC | 384-bit | 1344 GB/s | unknown | 300 W |
| `rtx_pro_5000_blackwell_48gb` | NVIDIA RTX PRO 5000 Blackwell (48 GB) | `sm_120` | 110 / 14080 | 48 GB GDDR7 ECC | 384-bit | 1344 GB/s | unknown | 300 W |
| `rtx_pro_4500_blackwell_workstation` | NVIDIA RTX PRO 4500 Blackwell Workstation Edition | `sm_120` | 82 / 10496 | 32 GB GDDR7 ECC | 256-bit | 896 GB/s | unknown | 200 W |
| `rtx_pro_4500_blackwell_server` | NVIDIA RTX PRO 4500 Blackwell Server Edition | `sm_120` | 82 / 10496 | 32 GB GDDR7 | 256-bit | 800 GB/s | unknown | 165 W |
| `rtx_pro_4000_blackwell` | NVIDIA RTX PRO 4000 Blackwell | `sm_120` | 70 / 8960 | 24 GB GDDR7 ECC | 192-bit | 672 GB/s | unknown | 145 W |
| `rtx_pro_4000_sff_blackwell` | NVIDIA RTX PRO 4000 Blackwell SFF Edition | `sm_120` | 70 / 8960 | 24 GB GDDR7 ECC | 192-bit | 432 GB/s | unknown | 70 W |
| `rtx_pro_2000_blackwell` | NVIDIA RTX PRO 2000 Blackwell | `sm_120` | 34 / 4352 | 16 GB GDDR7 ECC | 128-bit | 288 GB/s | unknown | 70 W |
| `rtx_5090` | NVIDIA GeForce RTX 5090 | `sm_120` | 170 / 21760 | 32 GB GDDR7 | 512-bit | 1792 GB/s | 96 MiB | 575 W |
| `rtx_5090_d` | NVIDIA GeForce RTX 5090 D | `sm_120` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `rtx_5090_d_v2` | NVIDIA GeForce RTX 5090 D v2 | `sm_120` | 170 / 21760 | 24 GB GDDR7 | 384-bit | unknown | unknown | 575 W |
| `rtx_5080` | NVIDIA GeForce RTX 5080 | `sm_120` | 84 / 10752 | 16 GB GDDR7 | 256-bit | 960 GB/s | 64 MiB | 360 W |
| `rtx_5070_ti` | NVIDIA GeForce RTX 5070 Ti | `sm_120` | 70 / 8960 | 16 GB GDDR7 | 256-bit | 896 GB/s | 48 MiB | 300 W |
| `rtx_5070` | NVIDIA GeForce RTX 5070 | `sm_120` | 48 / 6144 | 12 GB GDDR7 | 192-bit | 672 GB/s | 48 MiB | 250 W |
| `rtx_5060_ti_16gb` | NVIDIA GeForce RTX 5060 Ti (16 GB) | `sm_120` | 36 / 4608 | 16 GB GDDR7 | 128-bit | unknown | unknown | 180 W |
| `rtx_5060_ti_8gb` | NVIDIA GeForce RTX 5060 Ti (8 GB) | `sm_120` | 36 / 4608 | 8 GB GDDR7 | 128-bit | unknown | unknown | 180 W |
| `rtx_5060` | NVIDIA GeForce RTX 5060 | `sm_120` | 30 / 3840 | 8 GB GDDR7 | 128-bit | unknown | unknown | 145 W |
| `rtx_5050` | NVIDIA GeForce RTX 5050 | `sm_120` | 20 / 2560 | 8 GB GDDR6 | 128-bit | unknown | unknown | 130 W |
| `gb10` | NVIDIA GB10 Grace Blackwell Superchip (DGX Spark) | `sm_121` | 48 / 6144 | 128 GB LPDDR5x (unified) | 256-bit | 273 GB/s | 24 MiB | 140 W |
| `rtx_5090_laptop` | NVIDIA GeForce RTX 5090 Laptop GPU | `sm_120` | 82 / 10496 | 24 GB GDDR7 | 256-bit | unknown | unknown | 95-150 W |
| `rtx_5080_laptop` | NVIDIA GeForce RTX 5080 Laptop GPU | `sm_120` | 60 / 7680 | 16 GB GDDR7 | 256-bit | unknown | unknown | 80-150 W |
| `rtx_5070_ti_laptop` | NVIDIA GeForce RTX 5070 Ti Laptop GPU | `sm_120` | 46 / 5888 | 12 GB GDDR7 | 192-bit | unknown | unknown | 60-115 W |
| `rtx_5070_laptop_12gb` | NVIDIA GeForce RTX 5070 Laptop GPU (12 GB) | `sm_120` | 36 / 4608 | 12 GB GDDR7 | 128-bit | unknown | unknown | 50-100 W |
| `rtx_5070_laptop_8gb` | NVIDIA GeForce RTX 5070 Laptop GPU (8 GB) | `sm_120` | 36 / 4608 | 8 GB GDDR7 | 128-bit | unknown | unknown | 50-100 W |
| `rtx_5060_laptop` | NVIDIA GeForce RTX 5060 Laptop GPU | `sm_120` | 26 / 3328 | 8 GB GDDR7 | 128-bit | unknown | unknown | 45-100 W |
| `rtx_5050_laptop` | NVIDIA GeForce RTX 5050 Laptop GPU | `sm_120` | 20 / 2560 | 8 GB GDDR7 | 128-bit | unknown | unknown | 35-100 W |
| `rtx_pro_5000_blackwell_laptop` | NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU | `sm_120` | 82 / 10496 | 24 GB GDDR7 ECC | 256-bit | 896 GB/s | unknown | 95-175 W |
| `rtx_pro_4000_blackwell_laptop` | NVIDIA RTX PRO 4000 Blackwell Generation Laptop GPU | `sm_120` | 60 / 7680 | 16 GB GDDR7 ECC | 256-bit | 896 GB/s | unknown | 80-175 W |
| `rtx_pro_3000_blackwell_laptop` | NVIDIA RTX PRO 3000 Blackwell Generation Laptop GPU | `sm_120` | 46 / 5888 | 12 GB GDDR7 ECC | 192-bit | 672 GB/s | unknown | 60-140 W |
| `rtx_pro_2000_blackwell_laptop` | NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU | `sm_120` | 26 / 3328 | 8 GB GDDR7 | 128-bit | 384 GB/s | unknown | 45-115 W |
| `rtx_pro_1000_blackwell_laptop` | NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU | `sm_120` | 20 / 2560 | 8 GB GDDR7 | 128-bit | 384 GB/s | unknown | 35-115 W |
| `rtx_pro_500_blackwell_laptop` | NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU | `sm_120` | 14 / 1792 | 6 GB GDDR7 | 96-bit | 288 GB/s | unknown | 35-75 W |

### Ada Lovelace Supported SKUs (38 SKUs: `sm_89`)

| SKU Key (`--chip`) | Display Name | Arch | SM / Cores | Memory | Bus | Peak BW | L2 | Power |
|---|---|---|---:|---|---:|---:|---:|---:|
| `rtx_4090` | NVIDIA GeForce RTX 4090 | `sm_89` | 128 / 16384 | 24 GB GDDR6X | 384-bit | 1008 GB/s | 72 MiB | 450 W |
| `rtx_4090_d` | NVIDIA GeForce RTX 4090 D | `sm_89` | 114 / 14592 | 24 GB GDDR6X | 384-bit | unknown | unknown | 425 W |
| `rtx_4080_super` | NVIDIA GeForce RTX 4080 SUPER | `sm_89` | 80 / 10240 | 16 GB GDDR6X | 256-bit | unknown | unknown | 320 W |
| `rtx_4080` | NVIDIA GeForce RTX 4080 | `sm_89` | 76 / 9728 | 16 GB GDDR6X | 256-bit | 716.8 GB/s | 64 MiB | 320 W |
| `rtx_4070_ti_super` | NVIDIA GeForce RTX 4070 Ti SUPER | `sm_89` | 66 / 8448 | 16 GB GDDR6X | 256-bit | 672 GB/s | unknown | 285 W |
| `rtx_4070_ti` | NVIDIA GeForce RTX 4070 Ti | `sm_89` | 60 / 7680 | 12 GB GDDR6X | 192-bit | 504 GB/s | 48 MiB | 285 W |
| `rtx_4070_super` | NVIDIA GeForce RTX 4070 SUPER | `sm_89` | 56 / 7168 | 12 GB GDDR6X | 192-bit | unknown | unknown | 220 W |
| `rtx_4070_gddr6x` | NVIDIA GeForce RTX 4070 (GDDR6X) | `sm_89` | 46 / 5888 | 12 GB GDDR6X | 192-bit | 504 GB/s | 36 MiB | 200 W |
| `rtx_4070_gddr6` | NVIDIA GeForce RTX 4070 (GDDR6) | `sm_89` | 46 / 5888 | 12 GB GDDR6 | 192-bit | unknown | unknown | 200 W |
| `rtx_4060_ti_16gb` | NVIDIA GeForce RTX 4060 Ti (16 GB) | `sm_89` | 34 / 4352 | 16 GB GDDR6 | 128-bit | unknown | 32 MiB | 165 W |
| `rtx_4060_ti_8gb` | NVIDIA GeForce RTX 4060 Ti (8 GB) | `sm_89` | 34 / 4352 | 8 GB GDDR6 | 128-bit | unknown | 32 MiB | 160 W |
| `rtx_4060` | NVIDIA GeForce RTX 4060 | `sm_89` | 24 / 3072 | 8 GB GDDR6 | 128-bit | unknown | 24 MiB | 115 W |
| `rtx_6000_ada` | NVIDIA RTX 6000 Ada Generation | `sm_89` | 142 / 18176 | 48 GB GDDR6 ECC | 384-bit | 960 GB/s | unknown | 300 W |
| `rtx_5000_ada` | NVIDIA RTX 5000 Ada Generation | `sm_89` | 100 / 12800 | 32 GB GDDR6 ECC | 256-bit | 576 GB/s | unknown | 250 W |
| `rtx_4500_ada` | NVIDIA RTX 4500 Ada Generation | `sm_89` | 60 / 7680 | 24 GB GDDR6 ECC | 192-bit | 432 GB/s | unknown | 210 W |
| `rtx_4000_ada` | NVIDIA RTX 4000 Ada Generation | `sm_89` | 48 / 6144 | 20 GB GDDR6 ECC | 160-bit | 360 GB/s | unknown | 130 W |
| `rtx_4000_sff_ada` | NVIDIA RTX 4000 SFF Ada Generation | `sm_89` | 48 / 6144 | 20 GB GDDR6 ECC | 160-bit | 280 GB/s | unknown | 70 W |
| `rtx_2000_ada` | NVIDIA RTX 2000 Ada Generation | `sm_89` | unknown / unknown | 16 GB GDDR6 ECC | unknown | unknown | unknown | 70 W |
| `rtx_2000e_ada` | NVIDIA RTX 2000E Ada Generation | `sm_89` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `rtx_5880_ada` | NVIDIA RTX 5880 Ada Generation | `sm_89` | unknown / unknown | 48 GB GDDR6 ECC | unknown | unknown | unknown | 285 W |
| `l40s` | NVIDIA L40S | `sm_89` | 142 / 18176 | 48 GB GDDR6 ECC | unknown | 864 GB/s | unknown | 350 W |
| `l40` | NVIDIA L40 | `sm_89` | 142 / 18176 | 48 GB GDDR6 ECC | 384-bit | 864 GB/s | 96 MiB | 300 W |
| `l4` | NVIDIA L4 | `sm_89` | 58 / 7424 | 24 GB GDDR6 ECC | 192-bit | 300 GB/s | 48 MiB | 72 W |
| `l20` | NVIDIA L20 | `sm_89` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `l20_liquid_cooled` | NVIDIA L20 Liquid-Cooled | `sm_89` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `l2` | NVIDIA L2 | `sm_89` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `rtx_4090_laptop` | NVIDIA GeForce RTX 4090 Laptop GPU | `sm_89` | 76 / 9728 | 16 GB GDDR6 | 256-bit | unknown | unknown | 80-150 W |
| `rtx_4080_laptop` | NVIDIA GeForce RTX 4080 Laptop GPU | `sm_89` | 58 / 7424 | 12 GB GDDR6 | 192-bit | unknown | unknown | 60-150 W |
| `rtx_4070_laptop` | NVIDIA GeForce RTX 4070 Laptop GPU | `sm_89` | 36 / 4608 | 8 GB GDDR6 | 128-bit | unknown | unknown | 35-115 W |
| `rtx_4060_laptop` | NVIDIA GeForce RTX 4060 Laptop GPU | `sm_89` | 24 / 3072 | 8 GB GDDR6 | 128-bit | unknown | unknown | 35-115 W |
| `rtx_4050_laptop` | NVIDIA GeForce RTX 4050 Laptop GPU | `sm_89` | 20 / 2560 | 6 GB GDDR6 | 96-bit | unknown | unknown | 35-115 W |
| `rtx_5000_ada_laptop` | NVIDIA RTX 5000 Ada Generation Laptop GPU | `sm_89` | 76 / 9728 | 16 GB GDDR6 ECC | 256-bit | 576 GB/s | unknown | 80-175 W |
| `rtx_4000_ada_laptop` | NVIDIA RTX 4000 Ada Generation Laptop GPU | `sm_89` | 58 / 7424 | 12 GB GDDR6 ECC | 192-bit | 432 GB/s | unknown | 60-175 W |
| `rtx_3500_ada_laptop` | NVIDIA RTX 3500 Ada Generation Laptop GPU | `sm_89` | 40 / 5120 | 12 GB GDDR6 ECC | 192-bit | 432 GB/s | unknown | 60-140 W |
| `rtx_3000_ada_laptop` | NVIDIA RTX 3000 Ada Generation Laptop GPU | `sm_89` | 36 / 4608 | 8 GB GDDR6 ECC | 128-bit | 256 GB/s | unknown | 35-140 W |
| `rtx_2000_ada_laptop` | NVIDIA RTX 2000 Ada Generation Laptop GPU | `sm_89` | 24 / 3072 | 8 GB GDDR6 | 128-bit | 256 GB/s | unknown | 35-140 W |
| `rtx_1000_ada_laptop` | NVIDIA RTX 1000 Ada Generation Laptop GPU | `sm_89` | 20 / 2560 | 6 GB GDDR6 | 96-bit | 192 GB/s | unknown | 35-140 W |
| `rtx_500_ada_laptop` | NVIDIA RTX 500 Ada Generation Laptop GPU | `sm_89` | 16 / 2048 | 4 GB GDDR6 | 64-bit | 128 GB/s | unknown | 35-60 W |

### Ampere Supported SKUs (38 SKUs: `sm_86`)

| SKU Key (`--chip`) | Display Name | Arch | SM / Cores | Memory | Bus | Peak BW | L2 | Power |
|---|---|---|---:|---|---:|---:|---:|---:|
| `rtx_3090_ti` | NVIDIA GeForce RTX 3090 Ti | `sm_86` | 84 / 10752 | 24 GB GDDR6X | 384-bit | 1008 GB/s | 6 MiB | 450 W |
| `rtx_3090` | NVIDIA GeForce RTX 3090 | `sm_86` | 82 / 10496 | 24 GB GDDR6X | 384-bit | 936 GB/s | 6 MiB | 350 W |
| `rtx_3080_ti` | NVIDIA GeForce RTX 3080 Ti | `sm_86` | 80 / 10240 | 12 GB GDDR6X | 384-bit | 912 GB/s | 6 MiB | 350 W |
| `rtx_3080_12gb` | NVIDIA GeForce RTX 3080 (12 GB) | `sm_86` | 70 / 8960 | 12 GB GDDR6X | 384-bit | unknown | unknown | 350 W |
| `rtx_3080_10gb` | NVIDIA GeForce RTX 3080 (10 GB) | `sm_86` | 68 / 8704 | 10 GB GDDR6X | 320-bit | 760 GB/s | 5 MiB | 320 W |
| `rtx_3070_ti` | NVIDIA GeForce RTX 3070 Ti | `sm_86` | 48 / 6144 | 8 GB GDDR6X | 256-bit | 608 GB/s | 4 MiB | 290 W |
| `rtx_3070` | NVIDIA GeForce RTX 3070 | `sm_86` | 46 / 5888 | 8 GB GDDR6 | 256-bit | 448 GB/s | 4 MiB | 220 W |
| `rtx_3060_ti_gddr6` | NVIDIA GeForce RTX 3060 Ti (GDDR6) | `sm_86` | 38 / 4864 | 8 GB GDDR6 | 256-bit | unknown | unknown | 200 W |
| `rtx_3060_ti_gddr6x` | NVIDIA GeForce RTX 3060 Ti (GDDR6X) | `sm_86` | 38 / 4864 | 8 GB GDDR6X | 256-bit | unknown | unknown | 200 W |
| `rtx_3060_12gb` | NVIDIA GeForce RTX 3060 (12 GB) | `sm_86` | 28 / 3584 | 12 GB GDDR6 | 192-bit | unknown | unknown | 170 W |
| `rtx_3060_8gb` | NVIDIA GeForce RTX 3060 (8 GB) | `sm_86` | 28 / 3584 | 8 GB GDDR6 | 128-bit | unknown | unknown | 170 W |
| `rtx_3050_8gb` | NVIDIA GeForce RTX 3050 (8 GB) | `sm_86` | 20 / 2560 | 8 GB GDDR6 | 128-bit | unknown | unknown | 130 W |
| `rtx_3050_6gb` | NVIDIA GeForce RTX 3050 (6 GB) | `sm_86` | 18 / 2304 | 6 GB GDDR6 | 96-bit | unknown | unknown | 70 W |
| `rtx_a6000` | NVIDIA RTX A6000 | `sm_86` | 84 / 10752 | 48 GB GDDR6 ECC | 384-bit | 768 GB/s | 6 MiB | 300 W |
| `rtx_a5500` | NVIDIA RTX A5500 | `sm_86` | 80 / 10240 | 24 GB GDDR6 ECC | 384-bit | 768 GB/s | unknown | 230 W |
| `rtx_a5000` | NVIDIA RTX A5000 | `sm_86` | 64 / 8192 | 24 GB GDDR6 ECC | 384-bit | 768 GB/s | unknown | 230 W |
| `rtx_a4500` | NVIDIA RTX A4500 | `sm_86` | 56 / 7168 | 20 GB GDDR6 ECC | 320-bit | 640 GB/s | unknown | 200 W |
| `rtx_a4000` | NVIDIA RTX A4000 | `sm_86` | 48 / 6144 | 16 GB GDDR6 ECC | 256-bit | 448 GB/s | unknown | 140 W |
| `rtx_a4000h` | NVIDIA RTX A4000H | `sm_86` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `rtx_a2000_12gb` | NVIDIA RTX A2000 12GB | `sm_86` | 26 / 3328 | 12 GB GDDR6 ECC | 192-bit | 288 GB/s | unknown | 70 W |
| `rtx_a2000_6gb` | NVIDIA RTX A2000 (6 GB) | `sm_86` | 26 / 3328 | 6 GB GDDR6 ECC | 192-bit | 288 GB/s | unknown | 70 W |
| `rtx_a1000` | NVIDIA RTX A1000 | `sm_86` | 18 / 2304 | 8 GB GDDR6 | 128-bit | 192 GB/s | unknown | 50 W |
| `rtx_a400` | NVIDIA RTX A400 | `sm_86` | 6 / 768 | 4 GB GDDR6 | 64-bit | 96 GB/s | unknown | 50 W |
| `a40` | NVIDIA A40 | `sm_86` | 84 / 10752 | 48 GB GDDR6 ECC | 384-bit | 696 GB/s | 6 MiB | 300 W |
| `a16` | NVIDIA A16 (per-GPU; 4x GPUs per board) | `sm_86` | 10 / 1280 | 16 GB GDDR6 ECC | 128-bit | 200 GB/s | unknown | unknown (250 W board) |
| `a10` | NVIDIA A10 | `sm_86` | 72 / 9216 | 24 GB GDDR6 ECC | 384-bit | 600 GB/s | unknown | 150 W |
| `a10g` | NVIDIA A10G | `sm_86` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `a10m` | NVIDIA A10M | `sm_86` | unknown / unknown | unknown | unknown | unknown | unknown | unknown |
| `a2` | NVIDIA A2 | `sm_86` | 10 / 1280 | 16 GB GDDR6 ECC | 128-bit | 200 GB/s | unknown | 60 W |
| `rtx_3080_ti_laptop` | NVIDIA GeForce RTX 3080 Ti Laptop GPU | `sm_86` | 58 / 7424 | 16 GB GDDR6 | unknown | unknown | unknown | unknown |
| `rtx_3080_laptop_16gb` | NVIDIA GeForce RTX 3080 Laptop GPU (16 GB) | `sm_86` | 48 / 6144 | 16 GB GDDR6 | 256-bit | unknown | unknown | 80-150+ W |
| `rtx_3080_laptop_8gb` | NVIDIA GeForce RTX 3080 Laptop GPU (8 GB) | `sm_86` | 48 / 6144 | 8 GB GDDR6 | 256-bit | unknown | unknown | 80-150+ W |
| `rtx_3070_ti_laptop` | NVIDIA GeForce RTX 3070 Ti Laptop GPU | `sm_86` | 46 / 5888 | 8 GB GDDR6 | unknown | unknown | unknown | unknown |
| `rtx_3070_laptop` | NVIDIA GeForce RTX 3070 Laptop GPU | `sm_86` | 40 / 5120 | 8 GB GDDR6 | 256-bit | unknown | unknown | 80-125 W |
| `rtx_3060_laptop` | NVIDIA GeForce RTX 3060 Laptop GPU | `sm_86` | 30 / 3840 | 6 GB GDDR6 | 192-bit | unknown | unknown | 60-115 W |
| `rtx_3050_ti_laptop` | NVIDIA GeForce RTX 3050 Ti Laptop GPU | `sm_86` | 20 / 2560 | 4 GB GDDR6 | 128-bit | unknown | unknown | 35-80 W |
| `rtx_3050_laptop_4gb` | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB) | `sm_86` | 16 / 2048 | 4 GB GDDR6 | 128-bit | unknown | unknown | 35-80 W |
| `rtx_3050_laptop_6gb` | NVIDIA GeForce RTX 3050 Laptop GPU (6 GB) | `sm_86` | unknown / unknown | 6 GB GDDR6 | unknown | unknown | unknown | unknown |

### Per-GPU vs. Multi-GPU Board Separation

| SKU Key | GPUs / Board | Per-GPU Memory | Board Memory | Per-GPU Peak BW | Board Aggregate BW | Per-GPU Power | Board Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| `a16` | 4 | 16 GB GDDR6 ECC | 64 GB | 200 GB/s | 800 GB/s | unknown | 250 W |

---

## Documented Catalog Gaps & Field Limitations

1. **Unsupported Datacenter & Legacy Architectures (`sm_75`, `sm_80`, `sm_90`, `sm_100`, `sm_103`, `sm_107`):** Out of scope for `v0.1`/`v0.2` (`T4`, `RTX 20xx`, `A100`, `A30`, `A800`, `H100`, `H200`, `H800`, `H20`, `GH200`, `B100`, `B200`, `GB200`, `B300`, `GB300`, `VR NVL72`). `cuda-xray` ships zero reference-only stubs and fails closed on explicit `--arch`/`--chip` queries rather than projecting unsupported SM defaults; live queries mark these devices `unlisted` (`analysis_supported: false`) and preserve raw live telemetry only.
2. **GB10 OEM desktops (64 GB / partner variants) & RTX Spark N1X (`sm_121`):** Excluded from auto-matching so DGX Spark 128 GB / 48-SM specs are never silently projected onto OEM/N1X configurations.
3. **Ampere Workstation Laptop GPUs (`sm_86`, RTX A5500-A500 Laptop):** While GeForce RTX 30-series Laptop GPUs are curated from NVIDIA's official table, NVIDIA's live workstation laptop comparison pages no longer serve per-SKU RTX A-series Laptop spec tables. Excluded rather than populated from third-party databases; live resolution preserves generic live properties without collapsing to desktop RTX A-series SKUs.
4. **Regional / Export & Specialized Laptop/Embedded Variants (`RTX 3050 A Laptop GPU`, Embedded MXM Modules):** Excluded; live resolution treats them as `unlisted` and preserves live properties.
5. **Unpublished per-SKU fields (NVIDIA-primary only):** Curated facts use NVIDIA-primary sources only and never equate vGPU framebuffers or non-NVIDIA cloud/partner specs with curated hardware facts: `l20`, `l20_liquid_cooled`, `l2`, `rtx_2000e_ada`, `rtx_5090_d`, `a10g` (AWS EC2 G5 details kept strictly in `external_notes`), `a10m`, and `rtx_a4000h` are curated as distinct official NVIDIA identities with unpublished physical fields explicitly `null` in `unknown_fields`. Workstation datasheets and several GeForce/PCIe sheets omit L2 cache, bandwidth, bus width, and/or SM counts. All omitted fields stay `null` in `unknown_fields`; built-in `--live` queries (`nvidia-smi` / CUDA runtime helper) report observed VRAM, SM count, L2 cache, and compute capability when running on hardware, while unemitted fields stay unmeasured unless supplied externally.
