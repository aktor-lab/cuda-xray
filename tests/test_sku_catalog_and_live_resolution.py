"""Comprehensive offline tests for the primary-source NVIDIA GPU SKU catalog,
strict supported vs reference-only architecture boundaries, conservative NVML/CUDA
live device resolution, and end-to-end CLI fixtures.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cuda_xray.chip_profiles import (
    ALL_CHIP_PROFILES,
    ARCH_SPECS,
    CATALOG_GAPS_AND_EXCLUSIONS,
    CHIP_PROFILES,
    REFERENCE_ONLY_ARCHS,
    REFERENCE_ONLY_ARCH_METADATA,
    REFERENCE_ONLY_CHIP_PROFILES,
    TARGET_ARCHS,
    base_arch,
    build_chip_info,
    catalog_summary,
    compute_occupancy,
    get_arch_spec,
    normalize_arch,
    query_live_devices,
    required_l2_flush_mib,
    resolve_chip_profile,
    resolve_live_device_profile,
)
from cuda_xray.cli import main as cli_main
from cuda_xray.dossier import build_dossier
from cuda_xray.profiler import run_profile

_TRACKED_SPEC_FIELDS = (
    "sm_count",
    "cuda_cores",
    "memory_gb",
    "memory_bus_bits",
    "memory_type",
    "memory_ecc",
    "peak_dram_bw_gbs",
    "l2_cache_mib",
    "tdp_watts",
)

_CORES_PER_SM_BY_ARCH = {
    "sm_80": 64,
    "sm_86": 128,
    "sm_89": 128,
    "sm_90": 128,
    "sm_120": 128,
    "sm_121": 128,
}


class TestSkuCatalogIntegrityAndProvenance(unittest.TestCase):
    def test_catalog_counts_and_family_coverage(self) -> None:
        summary = catalog_summary()
        self.assertEqual(summary["total_skus"], 126)
        self.assertEqual(summary["supported_skus"], 111)
        self.assertEqual(summary["reference_only_skus"], 15)
        self.assertEqual(summary["supported_skus"] + summary["reference_only_skus"], summary["total_skus"])
        self.assertEqual(summary["by_arch"], {
            "sm_120": 34,
            "sm_121": 1,
            "sm_89": 38,
            "sm_86": 38,
            "sm_80": 5,
            "sm_90": 5,
            "sm_100": 2,
            "sm_103": 3,
        })
        self.assertGreaterEqual(len(CATALOG_GAPS_AND_EXCLUSIONS), 5)

        # Spot-check every explicitly requested SKU across Blackwell, Ada, Ampere, and reference-only
        required_supported = (
            # Blackwell workstation/server RTX PRO
            "rtx_pro_6000_blackwell_workstation",
            "rtx_pro_6000_blackwell_max_q",
            "rtx_pro_6000_blackwell_server",
            "rtx_pro_5500_blackwell_workstation",
            "rtx_pro_5000_blackwell_72gb",
            "rtx_pro_5000_blackwell_48gb",
            "rtx_pro_4500_blackwell_workstation",
            "rtx_pro_4500_blackwell_server",
            "rtx_pro_4000_blackwell",
            "rtx_pro_4000_sff_blackwell",
            "rtx_pro_2000_blackwell",
            # Blackwell desktop GeForce & GB10
            "rtx_5090", "rtx_5090_d", "rtx_5090_d_v2",
            "rtx_5080", "rtx_5070_ti", "rtx_5070",
            "rtx_5060_ti_16gb", "rtx_5060_ti_8gb", "rtx_5060", "rtx_5050",
            "gb10",
            # Blackwell laptops
            "rtx_5090_laptop", "rtx_5080_laptop", "rtx_5070_ti_laptop",
            "rtx_5070_laptop_12gb", "rtx_5070_laptop_8gb", "rtx_5060_laptop", "rtx_5050_laptop",
            "rtx_pro_5000_blackwell_laptop", "rtx_pro_4000_blackwell_laptop",
            "rtx_pro_3000_blackwell_laptop", "rtx_pro_2000_blackwell_laptop",
            "rtx_pro_1000_blackwell_laptop", "rtx_pro_500_blackwell_laptop",
            # Ada desktop GeForce
            "rtx_4090", "rtx_4090_d", "rtx_4080_super", "rtx_4080",
            "rtx_4070_ti_super", "rtx_4070_ti", "rtx_4070_super",
            "rtx_4070_gddr6x", "rtx_4070_gddr6",
            "rtx_4060_ti_16gb", "rtx_4060_ti_8gb", "rtx_4060",
            # Ada workstation & datacenter
            "rtx_6000_ada", "rtx_5880_ada", "rtx_5000_ada", "rtx_4500_ada",
            "rtx_4000_ada", "rtx_4000_sff_ada", "rtx_2000_ada", "rtx_2000e_ada",
            "l40s", "l40", "l4", "l20", "l20_liquid_cooled", "l2",
            # Ada laptops
            "rtx_4090_laptop", "rtx_4080_laptop", "rtx_4070_laptop", "rtx_4060_laptop", "rtx_4050_laptop",
            "rtx_5000_ada_laptop", "rtx_4000_ada_laptop", "rtx_3500_ada_laptop",
            "rtx_3000_ada_laptop", "rtx_2000_ada_laptop", "rtx_1000_ada_laptop", "rtx_500_ada_laptop",
            # Ampere desktop GeForce
            "rtx_3090_ti", "rtx_3090", "rtx_3080_ti", "rtx_3080_12gb", "rtx_3080_10gb",
            "rtx_3070_ti", "rtx_3070", "rtx_3060_ti_gddr6", "rtx_3060_ti_gddr6x",
            "rtx_3060_12gb", "rtx_3060_8gb", "rtx_3050_8gb", "rtx_3050_6gb",
            # Ampere workstation, datacenter & safely separated GeForce 30-series laptops
            "rtx_a6000", "rtx_a5500", "rtx_a5000", "rtx_a4500", "rtx_a4000", "rtx_a4000h",
            "rtx_a2000_12gb", "rtx_a2000_6gb", "rtx_a1000", "rtx_a400",
            "a40", "a16", "a10", "a10g", "a10m", "a2",
            "rtx_3080_ti_laptop", "rtx_3080_laptop_16gb", "rtx_3080_laptop_8gb",
            "rtx_3070_ti_laptop", "rtx_3070_laptop", "rtx_3060_laptop",
            "rtx_3050_ti_laptop", "rtx_3050_laptop_4gb", "rtx_3050_laptop_6gb",
        )
        for sku in required_supported:
            self.assertIn(sku, CHIP_PROFILES, f"Missing supported SKU: {sku}")

        required_ref_only = (
            "a100_40gb_pcie", "a100_40gb_sxm4", "a100_80gb_pcie", "a100_80gb_sxm4", "a30",
            "h100_sxm5_80gb", "h100_pcie_80gb", "h100_nvl_94gb", "h200_sxm_141gb", "h200_nvl_141gb",
            "b200_hgx", "gb200",
            "b300_hgx", "gb300", "gb300_dgx_station",
        )
        for sku in required_ref_only:
            self.assertIn(sku, REFERENCE_ONLY_CHIP_PROFILES, f"Missing reference-only SKU: {sku}")
            self.assertNotIn(sku, CHIP_PROFILES)

    def test_every_sku_has_primary_provenance_unknowns_and_sm_math(self) -> None:
        for cid, prof in ALL_CHIP_PROFILES.items():
            self.assertEqual(prof.chip_id, cid)
            self.assertEqual(prof.source, "curated_reference")
            self.assertIn("https://", prof.spec_provenance, f"{cid} missing URL in spec_provenance")
            # Never cite NDA-stamped H200 brief or non-NVIDIA cloud URLs in curated NVIDIA provenance
            self.assertNotIn("h200_b.pdf", prof.spec_provenance)
            self.assertNotIn("aws.amazon.com", prof.spec_provenance)
            for v in prof.field_provenance.values():
                self.assertNotIn("h200_b.pdf", v)
                self.assertNotIn("aws.amazon.com", v)

            # Check compute_capability provenance
            self.assertIn("compute_capability", prof.field_provenance, f"{cid} missing CC provenance")
            self.assertIn("https://", prof.field_provenance["compute_capability"])

            # Check tracked fields: non-None must have URL provenance; None must be in unknown_fields
            unknowns = set(prof.unknown_fields)
            for fname in _TRACKED_SPEC_FIELDS:
                val = getattr(prof, fname)
                if fname == "tdp_watts" and val is None and prof.tdp_range_watts is not None:
                    self.assertNotIn("tdp_watts", unknowns)
                    self.assertIn("tdp_watts", prof.field_provenance, f"{cid}: missing tdp_watts range provenance")
                    self.assertIn("https://", prof.field_provenance["tdp_watts"])
                    continue
                if val is None:
                    self.assertIn(fname, unknowns, f"{cid}: None field {fname} missing from unknown_fields")
                else:
                    self.assertNotIn(fname, unknowns, f"{cid}: populated field {fname} listed in unknown_fields")
                    self.assertIn(fname, prof.field_provenance, f"{cid}: missing field_provenance for {fname}")
                    self.assertIn("https://", prof.field_provenance[fname], f"{cid}: missing URL for {fname}")

            # Verify exact CUDA cores / SM relationship whenever both are published
            if prof.sm_count is not None and prof.cuda_cores is not None:
                expected_cps = _CORES_PER_SM_BY_ARCH[prof.arch]
                self.assertEqual(
                    prof.cuda_cores,
                    prof.sm_count * expected_cps,
                    f"{cid}: cuda_cores={prof.cuda_cores} != sm_count={prof.sm_count} * {expected_cps}",
                )

            # Serialization check
            d = prof.to_dict()
            self.assertEqual(d["chip_id"], cid)
            self.assertEqual(d["analysis_supported"], prof.analysis_supported)
            self.assertIsInstance(d["unknown_fields"], list)

    def test_rtx_pro_5000_blackwell_variants_and_key_primary_specs(self) -> None:
        p72 = resolve_chip_profile("rtx_pro_5000_blackwell_72gb")
        p48 = resolve_chip_profile("rtx_pro_5000_blackwell_48gb")
        # Both variants share 384-bit, 14,080 cores (110 SMs), 1,344 GB/s, 300 W (official PDF p. 3)
        for p, expected_gb in ((p72, 72.0), (p48, 48.0)):
            self.assertEqual(p.arch, "sm_120")
            self.assertEqual(p.compute_capability, "12.0")
            self.assertEqual(p.cuda_cores, 14080)
            self.assertEqual(p.sm_count, 110)
            self.assertEqual(p.memory_bus_bits, 384)
            self.assertEqual(p.memory_type, "GDDR7")
            self.assertTrue(p.memory_ecc)
            self.assertEqual(p.peak_dram_bw_gbs, 1344.0)
            self.assertEqual(p.tdp_watts, 300)
            self.assertEqual(p.memory_gb, expected_gb)
            self.assertIsNone(p.l2_cache_mib)
            self.assertIn("5488550", p.spec_provenance)

        # RTX PRO 6000 Server vs Workstation vs Max-Q
        p6000_we = resolve_chip_profile("rtx_pro_6000_blackwell_workstation")
        p6000_mq = resolve_chip_profile("rtx_pro_6000_blackwell_max_q")
        p6000_srv = resolve_chip_profile("rtx_pro_6000_blackwell_server")
        self.assertEqual((p6000_we.peak_dram_bw_gbs, p6000_we.tdp_watts), (1792.0, 600))
        self.assertEqual((p6000_mq.peak_dram_bw_gbs, p6000_mq.tdp_watts), (1792.0, 300))
        self.assertEqual((p6000_srv.peak_dram_bw_gbs, p6000_srv.tdp_watts), (1597.0, 600))

        # RTX PRO 4500 Workstation vs Server
        p4500_we = resolve_chip_profile("rtx_pro_4500_blackwell_workstation")
        p4500_srv = resolve_chip_profile("rtx_pro_4500_blackwell_server")
        self.assertEqual((p4500_we.peak_dram_bw_gbs, p4500_we.tdp_watts), (896.0, 200))
        self.assertEqual((p4500_srv.peak_dram_bw_gbs, p4500_srv.tdp_watts), (800.0, 165))

        # RTX PRO 4000 vs 4000 SFF & A10G doubly-derived SMs
        p4000 = resolve_chip_profile("rtx_pro_4000_blackwell")
        p4000_sff = resolve_chip_profile("rtx_pro_4000_sff_blackwell")
        self.assertEqual((p4000.peak_dram_bw_gbs, p4000.tdp_watts), (672.0, 145))
        self.assertEqual((p4000_sff.peak_dram_bw_gbs, p4000_sff.tdp_watts), (432.0, 70))

        # Strict NVIDIA-primary-only identities: no AWS-derived facts, no vGPU framebuffer equated to VRAM!
        a10g = resolve_chip_profile("a10g")
        for f in _TRACKED_SPEC_FIELDS:
            self.assertIsNone(getattr(a10g, f), f"a10g.{f} must be None (no AWS-derived curated facts)")
        self.assertIn("Non-NVIDIA external", a10g.external_notes)

        for null_mem_cid in ("l20", "l20_liquid_cooled", "l2", "rtx_2000e_ada", "rtx_5090_d", "a10m", "rtx_a4000h"):
            p = resolve_chip_profile(null_mem_cid)
            self.assertIsNone(p.memory_gb, f"{null_mem_cid} must not equate vGPU/assumed memory to physical VRAM")
            self.assertIn("memory_gb", p.unknown_fields)

        r5880 = resolve_chip_profile("rtx_5880_ada")
        self.assertEqual((r5880.memory_gb, r5880.memory_type, r5880.memory_ecc, r5880.tdp_watts), (48.0, "GDDR6", True, 285))
        self.assertIsNone(r5880.sm_count)
        self.assertIsNone(r5880.peak_dram_bw_gbs)

    def test_per_gpu_vs_board_separation(self) -> None:
        a16 = resolve_chip_profile("a16")
        self.assertEqual(a16.gpus_per_board, 4)
        self.assertEqual(a16.memory_gb, 16.0)
        self.assertEqual(a16.board_memory_gb, 64.0)
        self.assertEqual(a16.peak_dram_bw_gbs, 200.0)
        self.assertEqual(a16.board_peak_dram_bw_gbs, 800.0)
        self.assertIsNone(a16.tdp_watts)
        self.assertEqual(a16.board_tdp_watts, 250)

        b200 = resolve_chip_profile("b200_hgx", allow_reference_only=True)
        self.assertEqual(b200.gpus_per_board, 8)
        self.assertEqual(b200.memory_gb, 180.0)
        self.assertEqual(b200.board_memory_gb, 1400.0)
        self.assertEqual(b200.peak_dram_bw_gbs, 7700.0)
        self.assertEqual(b200.board_peak_dram_bw_gbs, 62000.0)
        self.assertEqual(b200.tdp_watts, 1000)

        b300 = resolve_chip_profile("b300_hgx", allow_reference_only=True)
        self.assertEqual(b300.gpus_per_board, 8)
        self.assertEqual(b300.memory_gb, 270.0)
        self.assertEqual(b300.board_memory_gb, 2100.0)
        self.assertEqual(b300.peak_dram_bw_gbs, 7700.0)
        self.assertEqual(b300.board_peak_dram_bw_gbs, 62000.0)
        self.assertEqual(b300.tdp_watts, 1100)


class TestReferenceOnlyArchitectureBoundary(unittest.TestCase):
    def test_unsupported_archs_never_project_defaults(self) -> None:
        self.assertEqual(TARGET_ARCHS, ("sm_86", "sm_89", "sm_120", "sm_120a", "sm_121", "sm_121a"))
        self.assertEqual(REFERENCE_ONLY_ARCHS, ("sm_80", "sm_90", "sm_100", "sm_103"))
        for ref_arch in ("sm_80", "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_103", "sm_103a"):
            self.assertNotIn(ref_arch, ARCH_SPECS)
            with self.assertRaises(ValueError) as ctx:
                normalize_arch(ref_arch)
            self.assertIn("reference-only", str(ctx.exception))
            with self.assertRaises(ValueError):
                base_arch(ref_arch)
            with self.assertRaises(ValueError):
                get_arch_spec(ref_arch)
            with self.assertRaises(ValueError):
                compute_occupancy(ref_arch, registers=32, block_threads=256)

    def test_reference_only_skus_rejected_for_analysis_and_isolated_in_chip_info(self) -> None:
        for ref_sku in ("a100_80gb_sxm4", "a30", "h100_sxm5_80gb", "h200_sxm_141gb", "b200_hgx", "gb200", "b300_hgx", "gb300"):
            with self.assertRaises(ValueError):
                resolve_chip_profile(ref_sku)
            with self.assertRaises(ValueError):
                run_profile(chip=ref_sku)
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError):
                    build_dossier(
                        kernel_name="k",
                        arch="sm_120a",
                        chip=ref_sku,
                        sol_bw_pct=50.0,
                        e2e_share_pct=10.0,
                        world_model_path=Path(td) / "wm.json",
                    )

            # Read-only chip-info succeeds with architecture=None (never projects unsupported SM defaults)
            info = build_chip_info(chip=ref_sku, live=False)
            cur = info["curated_reference"]
            self.assertEqual(cur["chip"]["chip_id"], ref_sku)
            self.assertFalse(cur["chip"]["analysis_supported"])
            self.assertEqual(cur["chip"]["support_tier"], "reference_only")
            self.assertIsNone(cur["architecture"])
            self.assertIn("reference_only_architecture", cur)
            self.assertEqual(cur["reference_only_architecture"]["arch"], cur["chip"]["arch"])
            self.assertIn("warning", cur)

    def test_chip_info_list_partitions_supported_and_reference_only(self) -> None:
        info = build_chip_info(list_all=True, live=False)
        cur = info["curated_reference"]
        self.assertEqual(cur["supported_compile_targets"], list(TARGET_ARCHS))
        self.assertEqual(cur["reference_only_archs"], list(REFERENCE_ONLY_ARCHS))
        self.assertEqual(len(cur["chips"]), 111)
        self.assertEqual(len(cur["reference_only_chips"]), 15)
        self.assertEqual(set(cur["architectures"].keys()), {"sm_86", "sm_89", "sm_120", "sm_121"})
        self.assertEqual(set(cur["reference_only_architectures"].keys()), set(REFERENCE_ONLY_ARCH_METADATA.keys()))
        self.assertGreaterEqual(len(cur["documented_gaps"]), 5)


class TestConservativeLiveResolution(unittest.TestCase):
    def test_multi_variant_positive_disambiguation_with_realistic_reservations(self) -> None:
        cases = [
            # RTX PRO 5000 Blackwell 72 GB vs 48 GB (ECC ~93.75% usable)
            (
                {
                    "name": "NVIDIA RTX PRO 5000 Blackwell",
                    "compute_capability": "12.0",
                    "memory_total_mib": 69120.0,  # ~93.75% of 73728 MiB (ECC reservation)
                    "memory_bus_bits": 384,
                    "memory_type": "GDDR7 ECC",
                    "sm_count": 110,
                },
                "matched",
                "rtx_pro_5000_blackwell_72gb",
            ),
            (
                {
                    "name": "NVIDIA RTX PRO 5000 Blackwell",
                    "compute_capability": "12.0",
                    "memory_total_mib": 46068.0,  # ~93.7% of 49152 MiB (ECC reservation)
                    "memory_bus_bits": 384,
                    "memory_type": "GDDR7",
                    "sm_count": 110,
                },
                "matched",
                "rtx_pro_5000_blackwell_48gb",
            ),
            # RTX PRO 6000 Workstation / Max-Q / Server
            (
                {"name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "compute_capability": "12.0", "memory_total_mib": 97887.0},
                "matched",
                "rtx_pro_6000_blackwell_workstation",
            ),
            (
                {"name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "compute_capability": "12.0", "memory_total_mib": 97887.0},
                "matched",
                "rtx_pro_6000_blackwell_max_q",
            ),
            (
                {"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "compute_capability": "12.0", "memory_total_mib": 97887.0},
                "matched",
                "rtx_pro_6000_blackwell_server",
            ),
            # RTX 5090 / D / D v2
            ({"name": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0", "memory_total_mib": 32607.0}, "matched", "rtx_5090"),
            ({"name": "NVIDIA GeForce RTX 5090 D", "compute_capability": "12.0", "memory_total_mib": 32607.0}, "matched", "rtx_5090_d"),
            ({"name": "NVIDIA GeForce RTX 5090 D v2", "compute_capability": "12.0", "memory_total_mib": 24564.0}, "matched", "rtx_5090_d_v2"),
            # Distinct null-memory / identity-verified Ada & Ampere cards
            ({"name": "NVIDIA L20", "compute_capability": "8.9", "memory_total_mib": 46068.0}, "matched", "l20"),
            ({"name": "NVIDIA L20 Liquid-Cooled", "compute_capability": "8.9", "memory_total_mib": 46068.0}, "matched", "l20_liquid_cooled"),
            ({"name": "NVIDIA L2", "compute_capability": "8.9", "memory_total_mib": 23034.0}, "matched", "l2"),
            ({"name": "NVIDIA RTX 5880 Ada Generation", "compute_capability": "8.9", "memory_total_mib": 46068.0}, "matched", "rtx_5880_ada"),
            ({"name": "NVIDIA RTX 2000E Ada Generation", "compute_capability": "8.9", "memory_total_mib": 16380.0}, "matched", "rtx_2000e_ada"),
            ({"name": "NVIDIA A10G", "compute_capability": "8.6", "memory_total_mib": 23028.0}, "matched", "a10g"),
            ({"name": "NVIDIA A10M", "compute_capability": "8.6", "memory_total_mib": 23028.0}, "matched", "a10m"),
            ({"name": "NVIDIA RTX A4000H", "compute_capability": "8.6", "memory_total_mib": 16384.0}, "matched", "rtx_a4000h"),
            # RTX 5060 Ti 16 GB vs 8 GB
            ({"name": "NVIDIA GeForce RTX 5060 Ti", "compute_capability": "12.0", "memory_total_mib": 16311.0}, "matched", "rtx_5060_ti_16gb"),
            ({"name": "NVIDIA GeForce RTX 5060 Ti", "compute_capability": "12.0", "memory_total_mib": 8151.0}, "matched", "rtx_5060_ti_8gb"),
            # RTX 4070 GDDR6X vs GDDR6 (requires memory_type!)
            ({"name": "NVIDIA GeForce RTX 4070", "compute_capability": "8.9", "memory_total_mib": 12282.0, "memory_type": "GDDR6X"}, "matched", "rtx_4070_gddr6x"),
            ({"name": "NVIDIA GeForce RTX 4070", "compute_capability": "8.9", "memory_total_mib": 12282.0, "memory_type": "GDDR6"}, "matched", "rtx_4070_gddr6"),
            # RTX 4060 Ti 16 GB vs 8 GB
            ({"name": "NVIDIA GeForce RTX 4060 Ti", "compute_capability": "8.9", "memory_total_mib": 16380.0}, "matched", "rtx_4060_ti_16gb"),
            ({"name": "NVIDIA GeForce RTX 4060 Ti", "compute_capability": "8.9", "memory_total_mib": 8188.0}, "matched", "rtx_4060_ti_8gb"),
            # RTX 3080 12 GB vs 10 GB
            ({"name": "NVIDIA GeForce RTX 3080", "compute_capability": "8.6", "memory_total_mib": 12288.0}, "matched", "rtx_3080_12gb"),
            ({"name": "NVIDIA GeForce RTX 3080", "compute_capability": "8.6", "memory_total_mib": 10240.0}, "matched", "rtx_3080_10gb"),
            # RTX 3060 Ti GDDR6 vs GDDR6X
            ({"name": "NVIDIA GeForce RTX 3060 Ti", "compute_capability": "8.6", "memory_total_mib": 8192.0, "memory_type": "GDDR6"}, "matched", "rtx_3060_ti_gddr6"),
            ({"name": "NVIDIA GeForce RTX 3060 Ti", "compute_capability": "8.6", "memory_total_mib": 8192.0, "memory_type": "GDDR6X"}, "matched", "rtx_3060_ti_gddr6x"),
            # RTX 3060 12 GB vs 8 GB, RTX 3050 8 GB vs 6 GB, RTX A2000 12 GB vs 6 GB
            ({"name": "NVIDIA GeForce RTX 3060", "compute_capability": "8.6", "memory_total_mib": 12288.0}, "matched", "rtx_3060_12gb"),
            ({"name": "NVIDIA GeForce RTX 3060", "compute_capability": "8.6", "memory_total_mib": 8192.0}, "matched", "rtx_3060_8gb"),
            ({"name": "NVIDIA GeForce RTX 3050", "compute_capability": "8.6", "memory_total_mib": 8192.0}, "matched", "rtx_3050_8gb"),
            ({"name": "NVIDIA GeForce RTX 3050", "compute_capability": "8.6", "memory_total_mib": 6144.0}, "matched", "rtx_3050_6gb"),
            ({"name": "NVIDIA RTX A2000", "compute_capability": "8.6", "memory_total_mib": 12282.0}, "matched", "rtx_a2000_12gb"),
            ({"name": "NVIDIA RTX A2000", "compute_capability": "8.6", "memory_total_mib": 6138.0}, "matched", "rtx_a2000_6gb"),
            # Laptop 3080 16/8 GB, 3050 4/6 GB, 5070 12/8 GB & RTX PRO 5000 Laptop
            ({"name": "NVIDIA GeForce RTX 3080 Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 16384.0}, "matched", "rtx_3080_laptop_16gb"),
            ({"name": "NVIDIA GeForce RTX 3080 Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 8192.0}, "matched", "rtx_3080_laptop_8gb"),
            ({"name": "NVIDIA GeForce RTX 3050 Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 4096.0}, "matched", "rtx_3050_laptop_4gb"),
            ({"name": "NVIDIA GeForce RTX 3050 Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 6144.0}, "matched", "rtx_3050_laptop_6gb"),
            ({"name": "NVIDIA GeForce RTX 5070 Laptop GPU", "compute_capability": "12.0", "memory_total_mib": 12288.0}, "matched", "rtx_5070_laptop_12gb"),
            ({"name": "NVIDIA GeForce RTX 5070 Laptop GPU", "compute_capability": "12.0", "memory_total_mib": 8192.0}, "matched", "rtx_5070_laptop_8gb"),
            ({"name": "NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU", "compute_capability": "12.0", "memory_total_mib": 24576.0}, "matched", "rtx_pro_5000_blackwell_laptop"),
            # GB10 unified memory (DGX Spark ~120 GiB usable out of 128 GB)
            ({"name": "NVIDIA GB10", "compute_capability": "12.1", "memory_total_mib": 122880.0, "sm_count": 48}, "matched", "gb10"),
            # Reference-only datacenter matches
            ({"name": "NVIDIA A100-SXM4-80GB", "compute_capability": "8.0", "memory_total_mib": 81920.0}, "reference_only_matched", "a100_80gb_sxm4"),
            ({"name": "NVIDIA H100 80GB HBM3", "compute_capability": "9.0", "memory_total_mib": 81559.0}, "reference_only_matched", "h100_sxm5_80gb"),
            ({"name": "NVIDIA H200", "compute_capability": "9.0", "memory_total_mib": 143771.0}, "reference_only_matched", "h200_sxm_141gb"),
            ({"name": "NVIDIA B200", "compute_capability": "10.0", "memory_total_mib": 183359.0}, "reference_only_matched", "b200_hgx"),
        ]
        for dev, exp_status, exp_cid in cases:
            res = resolve_live_device_profile(dev)
            self.assertEqual(res["status"], exp_status, f"Failed for {dev}: {res}")
            self.assertEqual(res["chip_id"], exp_cid, f"Failed for {dev}: {res}")
            self.assertTrue(res["matched"])
            self.assertEqual(res["analysis_supported"], exp_status == "matched")

    def test_ambiguous_devices_never_guess(self) -> None:
        ambiguous_cases = [
            # Multi-capacity SKUs without VRAM
            {"name": "NVIDIA RTX PRO 5000 Blackwell", "compute_capability": "12.0"},
            {"name": "NVIDIA GeForce RTX 5060 Ti", "compute_capability": "12.0"},
            {"name": "NVIDIA GeForce RTX 4060 Ti", "compute_capability": "8.9"},
            {"name": "NVIDIA GeForce RTX 3080", "compute_capability": "8.6"},
            {"name": "NVIDIA GeForce RTX 3060", "compute_capability": "8.6"},
            {"name": "NVIDIA GeForce RTX 3050", "compute_capability": "8.6"},
            {"name": "NVIDIA RTX A2000", "compute_capability": "8.6"},
            {"name": "NVIDIA GeForce RTX 3080 Laptop GPU", "compute_capability": "8.6"},
            {"name": "NVIDIA GeForce RTX 3050 Laptop GPU", "compute_capability": "8.6"},
            {"name": "NVIDIA GeForce RTX 5070 Laptop GPU", "compute_capability": "12.0"},
            # Multi-memory-type SKUs without memory_type
            {"name": "NVIDIA GeForce RTX 4070", "compute_capability": "8.9", "memory_total_mib": 12288.0},
            {"name": "NVIDIA GeForce RTX 3060 Ti", "compute_capability": "8.6", "memory_total_mib": 8192.0},
            # Bare multi-edition family name
            {"name": "NVIDIA RTX PRO 6000 Blackwell", "compute_capability": "12.0", "memory_total_mib": 97887.0},
            {"name": "NVIDIA RTX PRO 4500 Blackwell", "compute_capability": "12.0", "memory_total_mib": 32607.0},
            # GB10 without VRAM or SM count (cannot separate DGX Spark from OEM)
            {"name": "NVIDIA GB10", "compute_capability": "12.1"},
        ]
        for dev in ambiguous_cases:
            res = resolve_live_device_profile(dev)
            self.assertEqual(res["status"], "ambiguous", f"Expected ambiguous for {dev}, got {res}")
            self.assertFalse(res["matched"])
            self.assertIsNone(res["chip_id"])
            self.assertGreaterEqual(len(res["candidate_chip_ids"]), 1)

    def test_near_capacity_and_hardware_conflicts_rejected(self) -> None:
        conflict_cases = [
            # Near-capacity between 48 GB and 72 GB PRO 5000 (60 GB)
            {"name": "NVIDIA RTX PRO 5000 Blackwell", "compute_capability": "12.0", "memory_total_mib": 61440.0},
            # Near-capacity between 10 GB and 12 GB RTX 3080 (11 GiB = 11264 MiB)
            {"name": "NVIDIA GeForce RTX 3080", "compute_capability": "8.6", "memory_total_mib": 11264.0},
            # 64 GB OEM GB10 must NOT match 128 GB DGX Spark
            {"name": "NVIDIA GB10", "compute_capability": "12.1", "memory_total_mib": 65536.0},
            # Wrong compute capability (including on null-memory identity cards!)
            {"name": "NVIDIA GeForce RTX 5090", "compute_capability": "8.9", "memory_total_mib": 32768.0},
            {"name": "NVIDIA A10G", "compute_capability": "12.0", "memory_total_mib": 24576.0},
            {"name": "NVIDIA L20 Liquid-Cooled", "compute_capability": "8.6", "memory_total_mib": 49152.0},
            # Wrong memory bus width
            {"name": "NVIDIA RTX PRO 5000 Blackwell", "compute_capability": "12.0", "memory_total_mib": 73728.0, "memory_bus_bits": 256},
            # Wrong memory type
            {"name": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0", "memory_total_mib": 32768.0, "memory_type": "GDDR6X"},
            # Wrong SM count
            {"name": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0", "memory_total_mib": 32768.0, "sm_count": 160},
            # Wrong L2 cache
            {"name": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0", "memory_total_mib": 32768.0, "l2_cache_mib": 48.0},
            # Laptop GPU with desktop VRAM (never collapses to desktop SKU!)
            {"name": "NVIDIA GeForce RTX 5090 Laptop GPU", "compute_capability": "12.0", "memory_total_mib": 32768.0},
            {"name": "NVIDIA GeForce RTX 3080 Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 10240.0},
            {"name": "NVIDIA GeForce RTX 3080 Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 12288.0},
            # Contradictory sm_arch vs compute_capability
            {"name": "NVIDIA GeForce RTX 5090", "sm_arch": "sm_120", "compute_capability": "8.9", "memory_total_mib": 32768.0},
        ]
        for dev in conflict_cases:
            res = resolve_live_device_profile(dev)
            self.assertEqual(res["status"], "conflict", f"Expected conflict for {dev}, got {res}")
            self.assertFalse(res["matched"])
            self.assertIsNone(res["chip_id"])
            self.assertGreaterEqual(len(res["conflicts"]), 1)

    def test_laptop_oem_suffix_and_unlisted_fallbacks_preserve_generic_live_properties(self) -> None:
        unlisted_names = [
            "NVIDIA RTX A5000 Laptop GPU",             # Ampere workstation laptop excluded; never collapses to desktop A5000!
            "NVIDIA RTX A3000 Laptop GPU",             # Ampere workstation laptop excluded
            "NVIDIA GeForce RTX 5090 OEM",             # OEM marker
            "NVIDIA GeForce RTX 5090 Engineering Sample",
            "NVIDIA RTX Spark N1X",                    # Excluded OEM N1X
            "NVIDIA H800",                             # Regional export variant excluded
            "NVIDIA A800 40GB Active",                 # Regional export variant excluded
            "NVIDIA GeForce RTX 5090 Ti",              # Unlisted suffix; must NOT strip Ti -> 5090!
            "NVIDIA GRID A100-8C",                     # vGPU / GRID
            "Custom Accelerator 9000",                 # Completely unknown
            "",                                        # Empty name
        ]
        for name in unlisted_names:
            res = resolve_live_device_profile({"name": name, "compute_capability": "12.0", "memory_total_mib": 32768.0})
            self.assertEqual(res["status"], "unlisted", f"Expected unlisted for {name!r}, got {res}")
            self.assertFalse(res["matched"])
            self.assertIsNone(res["chip_id"])

        # End-to-end mock of query_live_devices preserving generic live fields verbatim without inventing values
        smi_csv = (
            "0, NVIDIA RTX A5000 Laptop GPU, 8.6, 570.12, 16384, 1545, 7000, 115.2, 68\n"
            "1, NVIDIA H100 80GB HBM3, 9.0, 570.12, 81559, 1980, 2619, 310.0, 54\n"
            "2, NVIDIA RTX PRO 5000 Blackwell, 12.0, 570.12, 69120, 2500, 14000, 220.0, 60\n"
        )
        cuda_json = json.dumps({
            "ok": True,
            "devices": [
                {
                    "index": 0,
                    "name": "NVIDIA GeForce RTX 5090 OEM",
                    "sm_arch": "sm_120",
                    "compute_capability": "12.0",
                    "sm_count": 164,
                    "l2_cache_bytes": 67108864,
                    "l2_cache_mib": 64.0,
                    "total_global_mem_bytes": 32 * 1024**3,
                },
                {
                    "index": 1,
                    "name": "NVIDIA H100 80GB HBM3",
                    "sm_arch": "sm_90",
                    "compute_capability": "9.0",
                    "sm_count": 132,
                    "l2_cache_bytes": 52428800,
                    "l2_cache_mib": 50.0,
                    "total_global_mem_bytes": 80 * 1024**3,
                },
            ],
        })

        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if "nvidia-smi" in cmd[0]:
                return 0, smi_csv, ""
            return 0, cuda_json, ""

        live = query_live_devices(
            enable_live=True,
            nvidia_smi_path="/fake/nvidia-smi",
            cuda_query_cmd=["/fake/cuda_xray_runner", "--device-info"],
            runner=fake_runner,
        )
        self.assertTrue(live["nvidia_smi"]["available"])
        smi_devs = live["nvidia_smi"]["devices"]
        self.assertEqual(len(smi_devs), 3)
        # Device 0: unlisted workstation laptop preserves exact live properties, invents nothing
        self.assertEqual(smi_devs[0]["name"], "NVIDIA RTX A5000 Laptop GPU")
        self.assertEqual(smi_devs[0]["memory_total_mib"], 16384.0)
        self.assertEqual(smi_devs[0]["profile_resolution"]["status"], "unlisted")
        self.assertNotIn("peak_dram_bw_gbs", smi_devs[0])
        self.assertNotIn("sm_count", smi_devs[0])
        # Device 1: reference-only H100 matched read-only, analysis_supported=False
        self.assertEqual(smi_devs[1]["profile_resolution"]["status"], "reference_only_matched")
        self.assertEqual(smi_devs[1]["profile_resolution"]["chip_id"], "h100_sxm5_80gb")
        self.assertFalse(smi_devs[1]["profile_resolution"]["analysis_supported"])
        # Device 2: RTX PRO 5000 72 GB ECC disambiguated by VRAM
        self.assertEqual(smi_devs[2]["profile_resolution"]["status"], "matched")
        self.assertEqual(smi_devs[2]["profile_resolution"]["chip_id"], "rtx_pro_5000_blackwell_72gb")

        # CUDA query preserves OEM 164 SMs & H100 sm_90 cleanly
        self.assertTrue(live["cuda_query"]["available"])
        c_devs = live["cuda_query"]["devices"]
        self.assertEqual(c_devs[0]["sm_count"], 164)
        self.assertEqual(c_devs[0]["profile_resolution"]["status"], "unlisted")
        self.assertTrue(c_devs[0]["analysis_supported"])
        self.assertEqual(c_devs[1]["sm_arch"], "sm_90")
        self.assertFalse(c_devs[1]["analysis_supported"])
        self.assertEqual(c_devs[1]["profile_resolution"]["status"], "reference_only_matched")

        # Target consistency check detects live sm_90 mismatch against expected sm_120
        ci = build_chip_info(
            arch="sm_120",
            live=True,
            nvidia_smi_path="/fake/nvidia-smi",
            cuda_query_cmd=["/fake/cuda_xray_runner", "--device-info"],
            runner=fake_runner,
        )
        tc = ci["live_query"]["target_consistency"]
        self.assertTrue(tc["checked"])
        self.assertFalse(tc["consistent"])
        self.assertGreaterEqual(len(tc["mismatched_devices"]), 2)

    def test_contradictory_redundant_live_fields_and_target_consistency_regressions(self) -> None:
        contradictory_cases = [
            # Redundant VRAM conflict: 10 GiB MiB vs 12 GiB bytes
            {
                "name": "NVIDIA GeForce RTX 3080",
                "compute_capability": "8.6",
                "memory_total_mib": 10240,
                "total_global_mem_bytes": 12884901888,
            },
            # Redundant L2 conflict: 96 MiB vs 48 MiB in bytes
            {
                "name": "NVIDIA GeForce RTX 5090",
                "compute_capability": "12.0",
                "memory_total_mib": 32768.0,
                "l2_cache_mib": 96.0,
                "l2_cache_bytes": 48 * 1024 * 1024,
            },
            # Redundant bus width conflict: 512 vs 256
            {
                "name": "NVIDIA GeForce RTX 5090",
                "compute_capability": "12.0",
                "memory_total_mib": 32768.0,
                "memory_bus_bits": 512,
                "memory_bus_width_bits": 256,
            },
            # Redundant SM count conflict: 170 vs 50
            {
                "name": "NVIDIA GeForce RTX 5090",
                "compute_capability": "12.0",
                "memory_total_mib": 32768.0,
                "sm_count": 170,
                "multi_processor_count": 50,
            },
            # Numeric CC conflict (8.9 on RTX 5090)
            {
                "name": "NVIDIA GeForce RTX 5090",
                "compute_capability": 8.9,
                "memory_total_mib": 32768.0,
            },
            # Numeric CC vs sm_arch contradiction
            {
                "name": "NVIDIA GeForce RTX 5090",
                "sm_arch": "sm_120",
                "compute_capability": 8.9,
                "memory_total_mib": 32768.0,
            },
        ]
        for dev in contradictory_cases:
            res = resolve_live_device_profile(dev)
            self.assertEqual(res["status"], "conflict", f"Expected conflict for {dev}, got {res}")
            self.assertFalse(res["matched"])
            self.assertIsNone(res["chip_id"])
            self.assertGreaterEqual(len(res["conflicts"]), 1)

        # Consistent redundant fields & numeric CC 12.0 succeed cleanly
        ok_res = resolve_live_device_profile({
            "name": "NVIDIA GeForce RTX 5090",
            "sm_arch": "sm_120",
            "compute_capability": 12.0,
            "memory_total_mib": 32768.0,
            "total_global_mem_bytes": 32 * 1024**3,
            "l2_cache_mib": 96.0,
            "l2_cache_bytes": 96 * 1024 * 1024,
            "memory_bus_bits": 512,
            "memory_bus_width_bits": 512,
            "sm_count": 170,
            "multi_processor_count": 170,
        })
        self.assertEqual(ok_res["status"], "matched")
        self.assertEqual(ok_res["chip_id"], "rtx_5090")

        # Propagate architecture conflicts through mocked cuda_query helper into target_consistency
        for bad_cc in ("8.9", 8.9):
            cuda_json = json.dumps({
                "ok": True,
                "devices": [{
                    "index": 0,
                    "name": "NVIDIA GeForce RTX 5090",
                    "sm_arch": "sm_120",
                    "compute_capability": bad_cc,
                    "sm_count": 170,
                    "l2_cache_bytes": 96 * 1024 * 1024,
                    "l2_cache_mib": 96.0,
                    "total_global_mem_bytes": 32 * 1024**3,
                }],
            })

            def _mock_runner(cmd: list[str], payload: str = cuda_json) -> tuple[int, str, str]:
                if "nvidia-smi" in cmd[0]:
                    return 1, "", "no smi"
                return 0, payload, ""

            ci = build_chip_info(
                chip="rtx_5090",
                live=True,
                nvidia_smi_path="/fake/nvidia-smi",
                cuda_query_cmd=["/fake/cuda_xray_runner", "--device-info"],
                runner=_mock_runner,
            )
            c_blk = ci["live_query"]["cuda_query"]
            self.assertFalse(c_blk["available"])
            self.assertEqual(c_blk["devices"], [])
            self.assertEqual(len(c_blk["invalid_devices"]), 1)
            c_dev = c_blk["invalid_devices"][0]
            self.assertEqual(c_dev["profile_resolution"]["status"], "conflict")
            self.assertFalse(c_dev["analysis_supported"])
            tc = ci["live_query"]["target_consistency"]
            self.assertTrue(tc["checked"])
            self.assertFalse(tc["consistent"], f"target_consistency must be False for bad_cc={bad_cc!r}")
            self.assertEqual(len(tc["mismatched_devices"]), 1)

    def test_official_driver_aliases_gb10_memory_type_and_gb300_ambiguity(self) -> None:
        # Official Linux 610.43.02 driver aliases work in both CLI and live lookup
        self.assertEqual(
            resolve_chip_profile("NVIDIA RTX PRO 5000 72GB Blackwell").chip_id,
            "rtx_pro_5000_blackwell_72gb",
        )
        self.assertEqual(
            resolve_chip_profile("NVIDIA GeForce RTX 3050Ti Laptop GPU").chip_id,
            "rtx_3050_ti_laptop",
        )
        self.assertEqual(
            resolve_chip_profile("NVIDIA GeForce RTX 3050 4GB Laptop GPU").chip_id,
            "rtx_3050_laptop_4gb",
        )
        self.assertEqual(
            resolve_chip_profile("NVIDIA GeForce RTX 3050 6GB Laptop GPU").chip_id,
            "rtx_3050_laptop_6gb",
        )
        self.assertEqual(
            resolve_chip_profile("NVIDIA B300 SXM6 AC", allow_reference_only=True).chip_id,
            "b300_hgx",
        )

        driver_live_cases = [
            ({"name": "NVIDIA RTX PRO 5000 72GB Blackwell", "compute_capability": "12.0", "memory_total_mib": 73728.0}, "matched", "rtx_pro_5000_blackwell_72gb"),
            ({"name": "NVIDIA RTX PRO 5000 72GB Blackwell", "compute_capability": "12.0"}, "matched", "rtx_pro_5000_blackwell_72gb"),
            ({"name": "NVIDIA GeForce RTX 3050Ti Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 4096.0}, "matched", "rtx_3050_ti_laptop"),
            ({"name": "NVIDIA GeForce RTX 3050 4GB Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 4096.0}, "matched", "rtx_3050_laptop_4gb"),
            ({"name": "NVIDIA GeForce RTX 3050 6GB Laptop GPU", "compute_capability": "8.6", "memory_total_mib": 6144.0}, "matched", "rtx_3050_laptop_6gb"),
            ({"name": "NVIDIA B300 SXM6 AC", "compute_capability": "10.3", "memory_total_mib": 276480.0}, "reference_only_matched", "b300_hgx"),
            # GB10 with LPDDR5x memory_type normalizes cleanly (no stray '()' from 'LPDDR5x (unified)')
            ({"name": "NVIDIA GB10", "compute_capability": "12.1", "memory_total_mib": 122880.0, "memory_type": "LPDDR5x", "sm_count": 48}, "matched", "gb10"),
        ]
        for dev, exp_status, exp_cid in driver_live_cases:
            res = resolve_live_device_profile(dev)
            self.assertEqual(res["status"], exp_status, f"Failed for {dev}: {res}")
            self.assertEqual(res["chip_id"], exp_cid, f"Failed for {dev}: {res}")

        # GB300 ambiguity & DGX Station 748 GB coherent memory
        for bare_gb300 in (
            {"name": "NVIDIA GB300", "compute_capability": "10.3"},
            {"name": "NVIDIA GB300", "compute_capability": "10.3", "memory_total_mib": 252.0 * 1024.0},
            {"name": "NVIDIA GB300", "compute_capability": "10.3", "memory_total_mib": 279.0 * 1024.0},
        ):
            res = resolve_live_device_profile(bare_gb300)
            self.assertEqual(res["status"], "ambiguous", f"Bare GB300 must stay ambiguous: {bare_gb300} -> {res}")
            self.assertFalse(res["matched"])
            self.assertEqual(set(res["candidate_chip_ids"]), {"gb300", "gb300_dgx_station"})

        with self.assertRaises(ValueError):
            resolve_chip_profile("NVIDIA GB300", allow_reference_only=True)

        # Explicit GB300 editions resolve read-only as reference_only_matched
        res_nvl72 = resolve_live_device_profile({"name": "NVIDIA GB300 NVL72", "compute_capability": "10.3", "memory_total_mib": 279.0 * 1024.0})
        self.assertEqual((res_nvl72["status"], res_nvl72["chip_id"], res_nvl72["analysis_supported"]), ("reference_only_matched", "gb300", False))

        res_dgx = resolve_live_device_profile({"name": "NVIDIA GB300 (DGX Station)", "compute_capability": "10.3", "memory_total_mib": 252.0 * 1024.0})
        self.assertEqual((res_dgx["status"], res_dgx["chip_id"], res_dgx["analysis_supported"]), ("reference_only_matched", "gb300_dgx_station", False))

        dgx_prof = resolve_chip_profile("gb300_dgx_station", allow_reference_only=True)
        self.assertIn("748 GB", dgx_prof.notes)
        self.assertNotIn("784 GB", dgx_prof.notes)
        self.assertTrue(dgx_prof.memory_ecc)
        self.assertIn("memory_ecc", dgx_prof.field_provenance)

    def test_python39_ast_compatibility_docs_and_explicit_ecc_policy(self) -> None:
        # 1. Never infer memory_ecc=False from silence
        for cid, prof in ALL_CHIP_PROFILES.items():
            self.assertIsNot(prof.memory_ecc, False, f"{cid}: never infer memory_ecc=False from silence")

        # 2. Verify Python 3.9 compatibility across src/cuda_xray/*.py (no runtime PEP 604 `|` unions)
        repo_root = Path(__file__).resolve().parents[1]
        for py_path in sorted((repo_root / "src" / "cuda_xray").glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                self.assertNotEqual(type(node).__name__, "Match", f"Python 3.10 match statement in {py_path}")
                # Check module/class-level assignments (like TypeAlias) for `X | None` outside annotations
                if isinstance(node, ast.Assign):
                    for sub in ast.walk(node.value):
                        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                            if isinstance(sub.right, ast.Constant) and sub.right.value is None:
                                self.fail(f"Python 3.10 runtime `| None` union in {py_path}:{sub.lineno}")

        # 3. Verify README distinguishes CUDA 12.8+ (sm_120*) vs 12.9+ (sm_121*) and SKILL.md emits dossier.json
        readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("CUDA 12.8+", readme_text)
        self.assertIn("CUDA 12.9+", readme_text)
        skill_text = (repo_root / "skills" / "cuda-xray" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("--json-out dossier.json", skill_text)

    def test_requires_memory_type_single_survivor_and_policy_enum_regressions(self) -> None:
        allowed_policies = {"exact", "requires_vram", "requires_memory_type", "requires_sm_and_vram", "requires_edition"}
        for cid, prof in ALL_CHIP_PROFILES.items():
            self.assertIn(prof.live_match_policy, allowed_policies, f"{cid}: unknown policy {prof.live_match_policy!r}")

        # Single-survivor RTX 4070 (24 MiB L2 eliminates GDDR6X's 36 MiB L2) MUST stay ambiguous without memory_type
        dev_4070 = {
            "index": 0,
            "name": "NVIDIA GeForce RTX 4070",
            "sm_arch": "sm_89",
            "memory_gb": 12,
            "l2_cache_bytes": 25165824,
        }
        res_4070 = resolve_live_device_profile(dev_4070)
        self.assertEqual(res_4070["status"], "ambiguous")
        self.assertFalse(res_4070["matched"])
        self.assertIsNone(res_4070["chip_id"])

        # Single-survivor RTX 3060 Ti (2 MiB L2 eliminates GDDR6's 4 MiB L2) MUST stay ambiguous without memory_type
        dev_3060ti = {
            "index": 0,
            "name": "NVIDIA GeForce RTX 3060 Ti",
            "sm_arch": "sm_86",
            "memory_gb": 8,
            "l2_cache_bytes": 2097152,
        }
        res_3060ti = resolve_live_device_profile(dev_3060ti)
        self.assertEqual(res_3060ti["status"], "ambiguous")
        self.assertFalse(res_3060ti["matched"])
        self.assertIsNone(res_3060ti["chip_id"])

        # Same checks through mocked CUDA query helper
        for dev in (dev_4070, dev_3060ti):
            payload = json.dumps({"ok": True, "devices": [dev]})

            def _runner(cmd: list[str], body: str = payload) -> tuple[int, str, str]:
                if "nvidia-smi" in cmd[0]:
                    return 1, "", "no smi"
                return 0, body, ""

            live = query_live_devices(
                enable_live=True,
                nvidia_smi_path="/fake/nvidia-smi",
                cuda_query_cmd=["/fake/cuda_xray_runner", "--device-info"],
                runner=_runner,
            )
            self.assertTrue(live["cuda_query"]["available"])
            c_res = live["cuda_query"]["devices"][0]["profile_resolution"]
            self.assertEqual(c_res["status"], "ambiguous", f"Helper must stay ambiguous for {dev}: {c_res}")
            self.assertFalse(c_res["matched"])

    def test_malformed_cc_smi_and_helper_records_rejected_while_unavailable_markers_allowed(self) -> None:
        # Multi-digit minor CC ("1.20", "12.00") rejected in direct resolver and mock CUDA helper
        for bad_cc in ("1.20", "12.00"):
            dev = {
                "index": 0,
                "name": "NVIDIA GeForce RTX 5090",
                "sm_arch": "sm_120",
                "compute_capability": bad_cc,
                "l2_cache_bytes": 96 * 1024 * 1024,
            }
            res = resolve_live_device_profile(dev)
            self.assertEqual(res["status"], "conflict", f"Expected conflict for CC {bad_cc!r}: {res}")
            self.assertFalse(res["matched"])

            payload = json.dumps({"ok": True, "devices": [dev]})

            def _helper_runner(cmd: list[str], body: str = payload) -> tuple[int, str, str]:
                if "nvidia-smi" in cmd[0]:
                    return 1, "", "no smi"
                return 0, body, ""

            ci = build_chip_info(
                chip="rtx_5090",
                live=True,
                nvidia_smi_path="/fake/nvidia-smi",
                cuda_query_cmd=["/fake/cuda_xray_runner", "--device-info"],
                runner=_helper_runner,
            )
            c_blk = ci["live_query"]["cuda_query"]
            self.assertFalse(c_blk["available"])
            self.assertEqual(c_blk["devices"], [])
            self.assertEqual(len(c_blk["invalid_devices"]), 1)
            c_dev = c_blk["invalid_devices"][0]
            self.assertEqual(c_dev["profile_resolution"]["status"], "conflict")
            self.assertFalse(c_dev["analysis_supported"])
            self.assertFalse(ci["live_query"]["target_consistency"]["consistent"])

        # Corrupted nvidia-smi CSV row: NEVER available, NEVER invents index=0, retains raw row diagnostics
        bad_smi = "bad, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, broken\n"

        def _bad_smi_runner(cmd: list[str]) -> tuple[int, str, str]:
            return 0, bad_smi, ""

        ci_bad_smi = build_chip_info(
            chip="rtx_5090",
            live=True,
            nvidia_smi_path="/fake/nvidia-smi",
            runner=_bad_smi_runner,
        )
        smi_blk = ci_bad_smi["live_query"]["nvidia_smi"]
        self.assertFalse(smi_blk["available"])
        self.assertEqual(smi_blk["devices"], [])
        self.assertEqual(len(smi_blk["invalid_devices"]), 1)
        inv = smi_blk["invalid_devices"][0]
        self.assertIsNone(inv["index"])
        self.assertEqual(inv["raw_row"], bad_smi.strip())
        self.assertEqual(inv["profile_resolution"]["status"], "conflict")
        self.assertFalse(inv["profile_resolution"]["matched"])
        self.assertGreaterEqual(len(inv["parse_errors"]), 2)
        self.assertFalse(ci_bad_smi["live_query"]["target_consistency"]["consistent"])

        # Malformed CC "1.20" in nvidia-smi CSV is rejected and retains diagnostics
        bad_cc_smi = "0, NVIDIA GeForce RTX 5090, 1.20, 610.43.02, 32607\n"
        ci_bad_cc_smi = build_chip_info(
            chip="rtx_5090",
            live=True,
            nvidia_smi_path="/fake/nvidia-smi",
            runner=lambda cmd: (0, bad_cc_smi, ""),
        )
        self.assertFalse(ci_bad_cc_smi["live_query"]["nvidia_smi"]["available"])
        self.assertEqual(len(ci_bad_cc_smi["live_query"]["nvidia_smi"]["invalid_devices"]), 1)
        self.assertFalse(ci_bad_cc_smi["live_query"]["target_consistency"]["consistent"])

        # Documented NVML unavailable markers ([N/A], [Not Supported]) are accepted cleanly
        ok_unavail_smi = "0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, 32607, [N/A], [Not Supported], N/A, 48\n"
        ci_ok_smi = build_chip_info(
            chip="rtx_5090",
            live=True,
            nvidia_smi_path="/fake/nvidia-smi",
            runner=lambda cmd: (0, ok_unavail_smi, ""),
        )
        ok_blk = ci_ok_smi["live_query"]["nvidia_smi"]
        self.assertTrue(ok_blk["available"])
        self.assertEqual(ok_blk["invalid_devices"], [])
        dev0 = ok_blk["devices"][0]
        self.assertEqual(dev0["index"], 0)
        self.assertIsNone(dev0["clock_sm_mhz"])
        self.assertIsNone(dev0["clock_mem_mhz"])
        self.assertIsNone(dev0["power_draw_w"])
        self.assertEqual(dev0["temperature_c"], 48.0)
        self.assertEqual(dev0["profile_resolution"]["status"], "matched")
        self.assertEqual(dev0["profile_resolution"]["chip_id"], "rtx_5090")
        self.assertTrue(ci_ok_smi["live_query"]["target_consistency"]["consistent"])

        # Malformed CUDA helper ordinal/name/numeric fields reject cleanly and retain raw diagnostics
        bad_helper_payload = json.dumps({
            "ok": True,
            "devices": [{"index": "bad", "name": "NVIDIA GeForce RTX 5090", "sm_arch": "sm_120", "l2_cache_bytes": "broken"}],
        })
        ci_bad_helper = build_chip_info(
            chip="rtx_5090",
            live=True,
            nvidia_smi_path="/fake/nvidia-smi",
            cuda_query_cmd=["/fake/cuda_xray_runner", "--device-info"],
            runner=lambda cmd: (1, "", "no smi") if "nvidia-smi" in cmd[0] else (0, bad_helper_payload, ""),
        )
        c_blk = ci_bad_helper["live_query"]["cuda_query"]
        self.assertFalse(c_blk["available"])
        self.assertEqual(len(c_blk["invalid_devices"]), 1)
        self.assertFalse(ci_bad_helper["live_query"]["target_consistency"]["consistent"])

    def test_independent_native_field_mutations_csv_width_and_mixed_device_controls(self) -> None:
        base_dev = {
            "index": 0,
            "name": "NVIDIA GeForce RTX 5090",
            "uuid": "GPU-11111111-2222-3333-4444-555555555555",
            "sm_arch": "sm_120",
            "compute_capability": "12.0",
            "sm_count": 170,
            "l2_cache_bytes": 96 * 1024 * 1024,
            "l2_cache_mib": 96.0,
            "total_global_mem_bytes": 32 * 1024**3,
            "regs_per_multiprocessor": 65536,
            "max_threads_per_sm": 1536,
            "shared_mem_per_block_bytes": 49152,
            "shared_mem_per_block_optin_bytes": 101376,
            "shared_mem_per_sm_bytes": 102400,
            "integrated_unified": False,
            "driver_version": 13010,
            "runtime_version": 13010,
        }

        def _probe_helper(devs: list[dict], chip: str = "rtx_5090") -> dict:
            payload = json.dumps({"ok": True, "devices": devs})
            return build_chip_info(
                chip=chip,
                live=True,
                nvidia_smi_path="/fake/nvidia-smi",
                cuda_query_cmd=["/fake/cuda_xray_runner", "--device-info"],
                runner=lambda cmd: (1, "", "no smi") if "nvidia-smi" in cmd[0] else (0, payload, ""),
            )["live_query"]

        # Positive baseline with all native fields valid
        q_ok = _probe_helper([dict(base_dev)])
        self.assertTrue(q_ok["cuda_query"]["available"])
        self.assertEqual(q_ok["cuda_query"]["invalid_devices"], [])
        self.assertEqual(q_ok["cuda_query"]["devices"][0]["profile_resolution"]["status"], "matched")
        self.assertEqual(q_ok["cuda_query"]["devices"][0]["profile_resolution"]["chip_id"], "rtx_5090")
        self.assertTrue(q_ok["cuda_query"]["devices"][0]["analysis_supported"])
        self.assertTrue(q_ok["target_consistency"]["consistent"])

        # Independent single-field mutations covering EVERY native property, fractions, booleans,
        # negatives, unavailable names, OEM/future names with corrupted fields, and 401-digit overflow
        bad_patches = [
            {"index": -1},
            {"index": True},
            {"index": 0.5},
            {"name": "N/A"},
            {"name": "[Not Supported]"},
            {"uuid": "N/A"},
            {"uuid": 123},
            {"l2_cache_bytes": 100663296.5},
            {"l2_cache_bytes": True},
            {"l2_cache_bytes": 10**400},
            {"total_global_mem_bytes": 34359738368.25},
            {"total_global_mem_bytes": False},
            {"total_global_mem_bytes": 10**400},
            {"max_threads_per_sm": "broken"},
            {"max_threads_per_sm": 0},
            {"max_threads_per_sm": True},
            {"shared_mem_per_sm_bytes": -1},
            {"shared_mem_per_block_bytes": 0},
            {"shared_mem_per_block_optin_bytes": 101376.5},
            {"regs_per_multiprocessor": False},
            {"regs_per_multiprocessor": -65536},
            {"integrated_unified": "false"},
            {"driver_version": -1},
            {"driver_version": "N/A"},
            {"runtime_version": "13.1"},
            {"sm_count": "broken"},
            {"sm_count": 0},
            {"sm_count": True},
            {"memory_total_mib": 10240},  # contradicts total_global_mem_bytes=32 GiB
            {"compute_capability": "1.20"},
            {"power_draw_w": "broken"},
            {"clock_sm_mhz": -100},
            {"temperature_c": float("nan")},
            {"name": "NVIDIA Future GPU", "sm_count": "broken"},
            {"name": "NVIDIA GeForce RTX 5090 OEM", "sm_count": 0},
        ]
        for patch in bad_patches:
            mutated = dict(base_dev, **patch)
            # Direct resolver rejects without raising OverflowError
            res_direct = resolve_live_device_profile(mutated)
            self.assertEqual(res_direct["status"], "conflict", f"Direct resolver failed for {patch}: {res_direct}")
            self.assertFalse(res_direct["matched"])

            # Mock helper rejects into invalid_devices, analysis_supported=False, consistent=False
            # Note: NaN is non-standard JSON for json.dumps(allow_nan=False), skip json serialization for nan
            if isinstance(patch.get("temperature_c"), float) and patch["temperature_c"] != patch["temperature_c"]:
                continue
            q = _probe_helper([mutated])
            blk = q["cuda_query"]
            self.assertFalse(blk["available"], f"Helper must reject {patch}")
            self.assertEqual(blk["devices"], [], f"Helper must not emit valid devices for {patch}")
            self.assertEqual(len(blk["invalid_devices"]), 1, f"Helper must retain raw diagnostic for {patch}")
            inv = blk["invalid_devices"][0]
            self.assertEqual(inv["profile_resolution"]["status"], "conflict")
            self.assertFalse(inv["analysis_supported"])
            self.assertFalse(q["target_consistency"]["consistent"], f"Consistency must be False for {patch}")

        # Valid unlisted / OEM device stays available, unlisted, analysis_supported=True, consistent=True
        valid_unlisted = dict(base_dev, name="NVIDIA Future GPU", sm_count=164)
        q_unl = _probe_helper([valid_unlisted])
        self.assertTrue(q_unl["cuda_query"]["available"])
        self.assertEqual(q_unl["cuda_query"]["invalid_devices"], [])
        self.assertEqual(q_unl["cuda_query"]["devices"][0]["profile_resolution"]["status"], "unlisted")
        self.assertTrue(q_unl["cuda_query"]["devices"][0]["analysis_supported"])
        self.assertTrue(q_unl["target_consistency"]["consistent"])

        # Mixed-device helper: 1 valid 5090 + 1 corrupted device -> whole scrape unavailable, consistent=False
        q_mix_bad = _probe_helper([dict(base_dev), dict(base_dev, index=1, max_threads_per_sm="broken")])
        self.assertFalse(q_mix_bad["cuda_query"]["available"])
        self.assertEqual(len(q_mix_bad["cuda_query"]["invalid_devices"]), 1)
        self.assertFalse(q_mix_bad["target_consistency"]["consistent"])

        # Mixed-device helper: 1 valid 5090 + 1 valid unlisted sm_120 GPU -> available=True, consistent=True
        q_mix_ok = _probe_helper([dict(base_dev), dict(base_dev, index=1, name="NVIDIA Future GPU", sm_count=164)])
        self.assertTrue(q_mix_ok["cuda_query"]["available"])
        self.assertEqual(len(q_mix_ok["cuda_query"]["devices"]), 2)
        self.assertEqual(q_mix_ok["cuda_query"]["devices"][0]["profile_resolution"]["status"], "matched")
        self.assertEqual(q_mix_ok["cuda_query"]["devices"][1]["profile_resolution"]["status"], "unlisted")
        self.assertTrue(q_mix_ok["target_consistency"]["consistent"])

        # SMI schema width, strict numeric token, conflict propagation, and shorter 5-col format controls
        def _probe_smi(csv_text: str, chip: str = "rtx_5090") -> dict:
            return build_chip_info(
                chip=chip,
                live=True,
                nvidia_smi_path="/fake/nvidia-smi",
                runner=lambda cmd: (0, csv_text, ""),
            )["live_query"]

        # Valid 9-col row with 8 GiB VRAM conflicts with 32 GiB 5090 AND propagates to analysis_supported=False & consistent=False
        q_smi_conf = _probe_smi("0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, 8192, 2100, 14000, 50.2, 45\n")
        self.assertTrue(q_smi_conf["nvidia_smi"]["available"])
        self.assertEqual(q_smi_conf["nvidia_smi"]["devices"][0]["profile_resolution"]["status"], "conflict")
        self.assertFalse(q_smi_conf["nvidia_smi"]["devices"][0]["analysis_supported"])
        self.assertFalse(q_smi_conf["target_consistency"]["consistent"])

        # Excess/shifted columns (10 cols), blank column (, ,), underscore literal (32_768), trailing broken col
        malformed_smi_rows = [
            "0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, , 8192, 2100, 14000, 50.2, 45\n",
            "0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, , 2100, 14000, 50.2, 45\n",
            "0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, 32_768, 2100, 14000, 50.2, 45\n",
            "0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, 32768, 2100, 14000, 50.2, 45, broken\n",
            "0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02\n",  # truncated 4 cols
        ]
        for row_csv in malformed_smi_rows:
            q_bad = _probe_smi(row_csv)
            self.assertFalse(q_bad["nvidia_smi"]["available"], f"SMI must reject {row_csv!r}")
            self.assertEqual(q_bad["nvidia_smi"]["devices"], [])
            self.assertEqual(len(q_bad["nvidia_smi"]["invalid_devices"]), 1)
            inv = q_bad["nvidia_smi"]["invalid_devices"][0]
            self.assertEqual(inv["raw_row"], row_csv.strip())
            self.assertEqual(inv["profile_resolution"]["status"], "conflict")
            self.assertFalse(inv["analysis_supported"])
            self.assertFalse(q_bad["target_consistency"]["consistent"])

        # Deliberately supported shorter 5-column SMI format still works cleanly
        q_short = _probe_smi("0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, 32607\n")
        self.assertTrue(q_short["nvidia_smi"]["available"])
        self.assertEqual(q_short["nvidia_smi"]["devices"][0]["profile_resolution"]["status"], "matched")
        self.assertEqual(q_short["nvidia_smi"]["devices"][0]["profile_resolution"]["chip_id"], "rtx_5090")
        self.assertTrue(q_short["nvidia_smi"]["devices"][0]["analysis_supported"])
        self.assertTrue(q_short["target_consistency"]["consistent"])

        # Mixed SMI: 1 valid 5090 + 1 valid 8192 MiB conflicting 5090 -> available=True, consistent=False
        q_smi_mix_conf = _probe_smi(
            "0, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, 32768, 2100, 14000, 50.2, 45\n"
            "1, NVIDIA GeForce RTX 5090, 12.0, 610.43.02, 8192, 2100, 14000, 50.2, 45\n"
        )
        self.assertTrue(q_smi_mix_conf["nvidia_smi"]["available"])
        self.assertEqual(q_smi_mix_conf["nvidia_smi"]["devices"][0]["profile_resolution"]["status"], "matched")
        self.assertEqual(q_smi_mix_conf["nvidia_smi"]["devices"][1]["profile_resolution"]["status"], "conflict")
        self.assertFalse(q_smi_mix_conf["nvidia_smi"]["devices"][1]["analysis_supported"])
        self.assertFalse(q_smi_mix_conf["target_consistency"]["consistent"])

    def test_l4_and_h100_ecc_and_verified_primary_source_content_regressions(self) -> None:
        # Finding 3: L4 and H100 SXM5 / PCIe ECC true with NVIDIA citations + 90% ECC VRAM matching fixtures
        l4 = resolve_chip_profile("l4")
        self.assertTrue(l4.memory_ecc)
        self.assertIn("PB-11316-001_v01.pdf", l4.field_provenance["memory_ecc"])
        self.assertIn("PB-11316-001_v01.pdf", l4.field_provenance["memory_bus_bits"])
        self.assertIn("PB-11316-001_v01.pdf", l4.field_provenance["tdp_watts"])
        # Synthetic L4 at 22,528 MiB (91.67% of 24 GiB) matches under 90% ECC floor
        l4_res = resolve_live_device_profile({"name": "NVIDIA L4", "compute_capability": "8.9", "memory_total_mib": 22528.0})
        self.assertEqual((l4_res["status"], l4_res["chip_id"], l4_res["matched"]), ("matched", "l4", True))

        h100_sxm = resolve_chip_profile("h100_sxm5_80gb", allow_reference_only=True)
        h100_pcie = resolve_chip_profile("h100_pcie_80gb", allow_reference_only=True)
        self.assertTrue(h100_sxm.memory_ecc)
        self.assertTrue(h100_pcie.memory_ecc)
        self.assertIn("p. 38", h100_sxm.field_provenance["memory_ecc"])
        self.assertIn("PB-11133-001_v01.pdf", h100_pcie.field_provenance["memory_ecc"])
        self.assertIn("PB-11133-001_v01.pdf", h100_pcie.field_provenance["peak_dram_bw_gbs"])
        # Synthetic H100 SXM5 & PCIe at ~91.5% ECC VRAM (74,957 MiB) match read-only
        for nm, exp_cid in (("NVIDIA H100 80GB HBM3", "h100_sxm5_80gb"), ("NVIDIA H100 PCIe", "h100_pcie_80gb")):
            r = resolve_live_device_profile({"name": nm, "compute_capability": "9.0", "memory_total_mib": 74957.0})
            self.assertEqual((r["status"], r["chip_id"], r["analysis_supported"]), ("reference_only_matched", exp_cid, False))

        # Finding 4: GB10 cites DGX Spark Hardware Guide for 256-bit & 273 GB/s
        gb10 = resolve_chip_profile("gb10")
        self.assertIn("docs.nvidia.com/dgx/dgx-spark/hardware.html", gb10.field_provenance["memory_bus_bits"])
        self.assertIn("docs.nvidia.com/dgx/dgx-spark/hardware.html", gb10.field_provenance["peak_dram_bw_gbs"])
        self.assertIn("Table 4", gb10.field_provenance["sm_count"])

        # Finding 4: Omitted gpus.md SKUs cite explicit NVIDIA product-to-architecture derivations (no unverified GA104/GA102)
        for cid in (
            "rtx_pro_500_blackwell_laptop",
            "rtx_pro_3000_blackwell_laptop",
            "rtx_3500_ada_laptop",
            "rtx_a5500",
            "rtx_a4500",
            "rtx_a1000",
            "rtx_a400",
            "rtx_a4000h",
            "a10g",
            "a10m",
        ):
            p = resolve_chip_profile(cid)
            cc_src = p.field_provenance["compute_capability"]
            self.assertIn("Derived:", cc_src, f"{cid}: expected explicit derivation in {cc_src!r}")
            self.assertNotIn("GA104", cc_src)
            self.assertNotIn("GA102", cc_src)
            self.assertNotIn("GA104", p.notes)
            self.assertNotIn("GA102", p.notes)


class TestCliOfflineExamplesAndFlags(unittest.TestCase):
    """Exercise every README and SKILL.md CLI command and flag using CPU-only fixtures."""

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            rc = cli_main(argv)
        return rc, buf_out.getvalue(), buf_err.getvalue()

    def test_chip_info_and_toolchain_cli_flags(self) -> None:
        rc, out, _ = self._run_cli(["chip-info", "--list"])
        self.assertEqual(rc, 0)
        obj = json.loads(out)
        self.assertEqual(obj["curated_reference"]["catalog_summary"]["total_skus"], 126)
        self.assertFalse(obj["live_query"]["queried"])

        rc, out, _ = self._run_cli(["chip-info", "--chip", "rtx_pro_5000_blackwell_72gb"])
        self.assertEqual(rc, 0)
        obj = json.loads(out)
        self.assertEqual(obj["curated_reference"]["chip"]["memory_gb"], 72.0)
        self.assertEqual(obj["curated_reference"]["chip"]["peak_dram_bw_gbs"], 1344.0)

        rc, out, _ = self._run_cli(["chip-info", "--chip", "a100_80gb_sxm4"])
        self.assertEqual(rc, 0)
        obj = json.loads(out)
        self.assertIsNone(obj["curated_reference"]["architecture"])
        self.assertFalse(obj["curated_reference"]["chip"]["analysis_supported"])

        rc, out, _ = self._run_cli(["chip-info", "--arch", "sm_120a"])
        self.assertEqual(rc, 0)
        obj = json.loads(out)
        self.assertEqual(obj["curated_reference"]["requested_arch"], "sm_120a")
        self.assertGreaterEqual(len(obj["curated_reference"]["matching_chips"]), 30)

        # Ambiguous chip key exits 2 with JSON error on stderr
        rc, _, err = self._run_cli(["chip-info", "--chip", "rtx_pro_5000_blackwell"])
        self.assertEqual(rc, 2)
        self.assertIn("Ambiguous", err)

        rc, out, _ = self._run_cli(["toolchain", "--arch", "sm_120a"])
        self.assertEqual(rc, 0)
        self.assertIn("tools", json.loads(out))

    def test_analyze_profile_capture_dossier_world_model_offline_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cu_p = tmp / "demo.cu"
            cu_p.write_text('extern "C" __global__ void demo_k(float* x) { x[threadIdx.x] += 1.0f; }\n', encoding="utf-8")
            ptx_p = tmp / "demo.ptx"
            ptx_p.write_text(
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry demo_k(.param .u64 p0) {\n"
                "  .reg .b32 %r<4>;\n"
                "  mov.u32 %r1, %tid.x;\n"
                "  bar.sync 0;\n"
                "  ret;\n"
                "}\n",
                encoding="utf-8",
            )
            sass_p = tmp / "demo.sass"
            sass_p.write_text(
                "Function : demo_k\n"
                "/*0000*/ LDG.E.128 R4, [R2.64] ;\n"
                "/*0010*/ HFMA2 R4, R4, R6, R8 ;\n"
                "/*0020*/ BAR.SYNC 0x0 ;\n"
                "/*0030*/ STG.E.128 [R10.64], R4 ;\n"
                "/*0040*/ EXIT ;\n",
                encoding="utf-8",
            )
            ptxas_p = tmp / "ptxas.log"
            ptxas_p.write_text(
                "ptxas info    : Compiling entry function 'demo_k' for 'sm_120a'\n"
                "ptxas info    : Used 40 registers, 16384 bytes smem, 0 bytes cmem[0]\n"
                "ptxas info    : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n",
                encoding="utf-8",
            )
            analyze_out = tmp / "analyze.json"
            rc, out, _ = self._run_cli([
                "analyze", str(cu_p),
                "--arch", "sm_120a",
                "--block-threads", "256",
                "--dynamic-smem", "0",
                "--kernel", "demo_k",
                "--ptx-file", str(ptx_p),
                "--sass-file", str(sass_p),
                "--ptxas-log", str(ptxas_p),
                "--out", str(analyze_out),
            ])
            self.assertEqual(rc, 0, out)
            an_obj = json.loads(out)
            self.assertTrue(an_obj["ok"])
            self.assertEqual(an_obj["kernels"][0]["registers"], 40)

            # Profile offline from synthetic NCU CSV
            ncu_csv = tmp / "ncu.csv"
            ncu_csv.write_text(
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","demo_k","gpu__time_duration.sum","us","250.0"\n'
                '"0","demo_k","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","42.0"\n'
                '"0","demo_k","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","45.0"\n'
                '"0","demo_k","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","28.0"\n'
                '"0","demo_k","dram__bytes.sum","byte","104857600"\n',
                encoding="utf-8",
            )
            prof_out = tmp / "profile.json"
            rc, out, _ = self._run_cli([
                "profile",
                "--ncu-csv", str(ncu_csv),
                "--chip", "rtx_5090",
                "--kernel", "demo_k",
                "--ideal-bytes", "67108864",
                "--top-n", "5",
                "--out", str(prof_out),
            ])
            self.assertEqual(rc, 0, out)
            self.assertTrue(json.loads(out)["ok"])

            # Capture offline from JSONL
            cap_jsonl = tmp / "launches.jsonl"
            cap_jsonl.write_text(
                json.dumps({"kernel": "demo_k", "grid": [64, 1, 1], "block": [256, 1, 1], "smem": 0}) + "\n",
                encoding="utf-8",
            )
            cap_out = tmp / "capture.json"
            rc, out, _ = self._run_cli([
                "capture", "--from-jsonl", str(cap_jsonl), "--engine", "fixture", "--out", str(cap_out),
            ])
            self.assertEqual(rc, 0, out)
            self.assertTrue(json.loads(out)["ok"])

            # World-model + Dossier pre-gate
            wm_p = tmp / "wm.json"
            dos_md = tmp / "dossier.md"
            dos_json = tmp / "dossier.json"
            rc, out, _ = self._run_cli([
                "dossier",
                "--kernel", "demo_k",
                "--arch", "sm_120a",
                "--chip", "rtx_5090",
                "--analysis-json", str(analyze_out),
                "--profile-json", str(prof_out),
                "--e2e-share-pct", "18.0",
                "--world-model", str(wm_p),
                "--hypothesis", "Vectorize 128-bit loads and fuse epilogue",
                "--hypothesis-class", "structural",
                "--out", str(dos_md),
                "--json-out", str(dos_json),
            ])
            self.assertEqual(rc, 0, out)
            self.assertIn("demo_k", out)
            self.assertTrue(dos_md.is_file())
            self.assertLess(dos_md.stat().st_size, 15000)

            rc, out, _ = self._run_cli([
                "world-model", "add",
                "--file", str(wm_p),
                "--target", "demo_k",
                "--id", "attempt_1",
                "--kind", "structural",
                "--hypothesis", "Vectorize 128-bit loads",
                "--status", "KEEP",
                "--arch", "sm_120a",
                "--delta", "+12%",
                "--why", "reduced uncoalesced sectors",
                "--dossier-json", str(dos_json),
            ])
            self.assertEqual(rc, 0, out)
            self.assertEqual(json.loads(out)["attempts"], 1)

            rc, out, _ = self._run_cli(["world-model", "show", "--file", str(wm_p)])
            self.assertEqual(rc, 0, out)
            self.assertEqual(len(json.loads(out)["attempts"]), 1)

    def test_subprocess_cli_entrypoint_offline(self) -> None:
        env = {"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        proc = subprocess.run(
            [sys.executable, "-m", "cuda_xray.cli", "chip-info", "--chip", "gb10"],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["curated_reference"]["chip"]["chip_id"], "gb10")
        self.assertFalse(data["live_query"]["queried"])


if __name__ == "__main__":
    unittest.main()
