"""Offline tests for curated chip profiles, exact occupancy cliffs, live query separation, and toolchain discovery."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from cuda_xray.chip_profiles import (
    ARCH_SPECS,
    CHIP_PROFILES,
    TARGET_ARCHS,
    build_chip_info,
    compute_occupancy,
    required_l2_flush_mib,
    resolve_chip_profile,
)
from cuda_xray.toolchain import check_ab_toolchains, discover_ncu, discover_nsys


class TestChipProfilesAndOccupancy(unittest.TestCase):
    def test_all_required_targets_and_skus_present(self) -> None:
        self.assertEqual(TARGET_ARCHS, ("sm_86", "sm_89", "sm_120", "sm_120a", "sm_121", "sm_121a"))
        expected_skus = (
            "rtx_3090",
            "rtx_3080_10gb",
            "rtx_3080_12gb",
            "rtx_4090",
            "rtx_4080",
            "rtx_6000_ada",
            "rtx_5090",
            "rtx_pro_6000_blackwell_workstation",
            "rtx_pro_5000_blackwell_72gb",
            "rtx_pro_5000_blackwell_48gb",
            "rtx_pro_4500_blackwell_workstation",
            "rtx_5060_ti_16gb",
            "rtx_5060_ti_8gb",
            "gb10",
        )
        for sku in expected_skus:
            self.assertIn(sku, CHIP_PROFILES)
            self.assertEqual(CHIP_PROFILES[sku].source, "curated_reference")

        gb10 = resolve_chip_profile("gb10")
        self.assertEqual(gb10.arch, "sm_121")
        self.assertTrue(gb10.unified_memory)
        self.assertAlmostEqual(gb10.peak_dram_bw_gbs, 273.0, delta=5.0)

        pro6000 = resolve_chip_profile("NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
        self.assertEqual(pro6000.chip_id, "rtx_pro_6000_blackwell_workstation")
        self.assertEqual(pro6000.arch, "sm_120")
        # Workstation datasheet does not publish L2 cache -> left None, conservative 256 MiB flush
        self.assertIsNone(pro6000.l2_cache_mib)
        self.assertGreater(required_l2_flush_mib(chip=pro6000), 128)
        rtx5090 = resolve_chip_profile("rtx_5090")
        self.assertEqual(rtx5090.l2_cache_mib, 96.0)
        self.assertGreater(required_l2_flush_mib(chip=rtx5090), rtx5090.l2_cache_mib)

    def test_exact_register_granularity_and_next_cliff(self) -> None:
        # On sm_120 (64K regs, 4 SMSPs, 256-reg/warp gran, 48 warps/SM):
        # 40 regs -> 1280 regs/warp -> 12 warps/SMSP -> 48 warps/SM -> 6 blocks of 256 threads (100% occ)
        occ40 = compute_occupancy("sm_120a", registers=40, smem_bytes=0, block_threads=256)
        self.assertEqual(occ40["theoretical_occupancy_pct"], 100.0)
        self.assertEqual(occ40["active_blocks_per_sm"], 6)
        self.assertEqual(occ40["register_drop_cliff"]["drop_at_registers"], 41)
        self.assertEqual(occ40["register_drop_cliff"]["headroom_registers"], 0)

        # 41 regs -> rounds up to 48 effective regs/thread (1536 regs/warp) -> 10 warps/SMSP -> 40 warps/SM
        # 40 // 8 = 5 blocks of 256 threads = 83.33% occupancy; next cliff is exact 40 regs (-1 reg)
        occ41 = compute_occupancy("sm_120a", registers=41, smem_bytes=0, block_threads=256)
        self.assertEqual(occ41["effective_registers_per_thread"], 48)
        self.assertEqual(occ41["active_blocks_per_sm"], 5)
        self.assertAlmostEqual(occ41["theoretical_occupancy_pct"], 83.33, places=2)
        cliff = occ41["next_register_cliff"]
        self.assertEqual(cliff["target_registers"], 40)
        self.assertEqual(cliff["registers_to_save"], 1)
        self.assertEqual(cliff["net_active_blocks_after"], 6)
        self.assertEqual(cliff["other_constraints_blocking"], [])

    def test_exact_smem_byte_cliff_and_competing_constraints(self) -> None:
        # cuda_occupancy.h exact boundaries: 100 KiB SMEM/SM, 1024 B runtime reservation/CTA, 128 B gran.
        # Opt-in dynamic SMEM: 50177 B -> alloc 51328 B -> 1 block/SM; cutting to 50176 B -> alloc 51200 B -> 2 blocks/SM.
        occ = compute_occupancy("sm_120", registers=32, dynamic_smem_bytes=50177, block_threads=256)
        self.assertTrue(occ["valid_launch"])
        self.assertEqual(occ["allocated_smem_per_block_bytes"], 51328)
        self.assertEqual(occ["blocks_by_smem"], 1)
        self.assertEqual(occ["active_blocks_per_sm"], 1)
        scliff = occ["next_smem_cliff"]
        self.assertEqual(scliff["target_smem_bytes"], 50176)
        self.assertEqual(scliff["bytes_to_save"], 1)
        self.assertEqual(scliff["net_active_blocks_after"], 2)
        self.assertEqual(scliff["other_constraints_blocking"], [])

        # Competing constraint: 65536 B dynamic SMEM (1 block/SM) + 64 regs (4 blocks/SM)
        # Register cliff alone CANNOT unlock another block because SMEM caps active blocks at 1!
        occ_blocked = compute_occupancy("sm_120", registers=64, dynamic_smem_bytes=65536, block_threads=256)
        self.assertTrue(occ_blocked["valid_launch"])
        self.assertEqual(occ_blocked["active_blocks_per_sm"], 1)
        self.assertIn("smem", occ_blocked["next_register_cliff"]["other_constraints_blocking"])
        self.assertEqual(occ_blocked["next_register_cliff"]["occupancy_gain_pct"], 0.0)
        self.assertTrue(occ_blocked["smem_requires_opt_in"])

        # Static SMEM > 48 KiB (49152 B) is invalid without dynamic opt-in
        occ_static_over = compute_occupancy("sm_120", registers=32, smem_bytes=65536, block_threads=256)
        self.assertFalse(occ_static_over["valid_launch"])
        self.assertEqual(occ_static_over["active_blocks_per_sm"], 0)

        # sm_86 max_blocks_per_sm=16 vs sm_89 max_blocks_per_sm=24 with 64-thread blocks (2 warps/block)
        occ_86 = compute_occupancy("sm_86", registers=16, smem_bytes=0, block_threads=64)
        occ_89 = compute_occupancy("sm_89", registers=16, smem_bytes=0, block_threads=64)
        self.assertEqual(occ_86["active_blocks_per_sm"], 16)
        self.assertEqual(occ_89["active_blocks_per_sm"], 24)

    def test_curated_vs_live_separation_no_gpu_calls_offline(self) -> None:
        called = []

        def fail_if_called(cmd: list[str]) -> tuple[int, str, str]:
            called.append(cmd)
            raise AssertionError("GPU query must not be invoked in offline mode")

        info = build_chip_info(chip="rtx_5090", live=False, runner=fail_if_called)
        self.assertEqual(called, [])
        self.assertEqual(info["curated_reference"]["source"], "curated_reference")
        self.assertFalse(info["live_query"]["queried"])

        # Now test mocked --live mode (still zero real GPU calls!)
        def fake_live(cmd: list[str]) -> tuple[int, str, str]:
            if "nvidia-smi" in cmd[0]:
                return 0, "0, NVIDIA GeForce RTX 5090, 12.0, 570.12, 32607, 2520, 14001, 310.5, 62\n", ""
            return 0, json.dumps({
                "ok": True,
                "devices": [{
                    "index": 0,
                    "name": "NVIDIA GeForce RTX 5090",
                    "sm_arch": "sm_120",
                    "l2_cache_bytes": 96 * 1024 * 1024,
                }],
            }), ""

        live_info = build_chip_info(
            chip="rtx_5090",
            live=True,
            nvidia_smi_path="/fake/nvidia-smi",
            cuda_query_cmd=["/fake/cuda_xray_runner", "--device-info"],
            runner=fake_live,
        )
        self.assertTrue(live_info["live_query"]["queried"])
        self.assertTrue(live_info["live_query"]["nvidia_smi"]["available"])
        self.assertEqual(live_info["live_query"]["nvidia_smi"]["devices"][0]["sm_arch"], "sm_120")
        self.assertTrue(live_info["live_query"]["cuda_query"]["available"])
        # Curated block remains untouched
        self.assertEqual(live_info["curated_reference"]["chip"]["sm_count"], 170)


class TestToolchainDiscovery(unittest.TestCase):
    def test_nsight_opt_autodiscovery_prefers_newest_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            opt = Path(td)
            old_ncu = opt / "nsight-compute" / "2024.3.0" / "ncu"
            new_ncu = opt / "nsight-compute" / "2025.4.1" / "ncu"
            old_nsys = opt / "nsight-systems" / "2024.6.1" / "nsys"
            new_nsys = opt / "nsight-systems" / "2025.5.2" / "bin" / "nsys"
            for p in (old_ncu, new_ncu, old_nsys, new_nsys):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                p.chmod(p.stat().st_mode | stat.S_IXUSR)

            empty_env = {"PATH": ""}
            self.assertEqual(discover_ncu(env=empty_env, opt_root=opt), str(new_ncu))
            self.assertEqual(discover_nsys(env=empty_env, opt_root=opt), str(new_nsys))

    def test_ab_toolchain_mismatch_refused(self) -> None:
        parent = {"cuda_version": "13.0.48", "cxx_id": "GNU", "cxx_version": "13.3.0", "sm_arch": "sm_120a"}
        cand = {"cuda_version": "13.1.115", "cxx_id": "GNU", "cxx_version": "15.1.0", "sm_arch": "sm_120a"}
        res = check_ab_toolchains(parent, cand)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "mismatch")
        self.assertEqual(len(res["diffs"]), 2)

        allowed = check_ab_toolchains(parent, cand, allow_mismatch=True)
        self.assertTrue(allowed["ok"])
        self.assertEqual(allowed["status"], "mismatch_allowed")


if __name__ == "__main__":
    unittest.main()
