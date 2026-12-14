"""Offline unit tests for Council audit fixes in analyzer.py (C11), chip_profiles.py (C02/C10), and toolchain.py (C18).

Runs 100% CPU-only with CUDA_VISIBLE_DEVICES="" and zero GPU execution.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from cuda_xray.analyzer import analyze_file
from cuda_xray.chip_profiles import (
    BRIEF_MAX_BYTES,
    CHIP_PROFILES,
    TARGET_ARCHS,
    build_chip_info,
    compute_occupancy,
    format_arch_brief,
    format_chip_brief,
    format_chip_list_brief,
    validate_chip_arch,
)
from cuda_xray.toolchain import (
    check_ab_toolchains,
    compare_toolchain_receipts,
    compare_toolchains,
    detect_toolchain,
    validate_compare_args,
)

SAMPLE_VALID_PTX_SM120A = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry vec_add_demo(
    .param .u64 p_a,
    .param .u64 p_b
)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_a];
    ld.global.v4.f32 {%r0, %r1, %r2, %r3}, [%rd1];
    bar.sync 0;
    st.global.v4.f32 [%rd1], {%r0, %r1, %r2, %r3};
    ret;
}
"""

SAMPLE_SASS_SM120A = """\
\tcode for sm_120a
\t\tFunction : vec_add_demo
\t/*0000*/                   LDG.E.128 R4, [R2.64] ;
\t/*0010*/                   BAR.SYNC 0x0 ;
\t/*0020*/                   STG.E.128 [R2.64], R4 ;
\t/*0030*/                   EXIT ;
"""


class TestAnalyzerFailClosedAndNoFabricatedMetrics(unittest.TestCase):
    """Claim C11: reject unsupported PTX .target, reject corrupt cubin/SASS elf_arch spoofing, never fabricate 0/100%."""

    def test_ptx_unsupported_target_rejected_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for bad_target in ("sm_80", "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_103", "sm_75"):
                ptx_path = tmp / f"kernel_{bad_target}.ptx"
                ptx_path.write_text(
                    SAMPLE_VALID_PTX_SM120A.replace(".target sm_120a", f".target {bad_target}"),
                    encoding="utf-8",
                )
                # Must raise ValueError both when tools are absent AND under normal discovery
                with self.assertRaises(ValueError, msg=f"Expected ValueError for .target {bad_target} without tools"):
                    analyze_file(
                        ptx_path,
                        arch="sm_120a",
                        ptxas_path="/nonexistent/ptxas",
                        cuobjdump_path="/nonexistent/cuobjdump",
                    )
                with self.assertRaises(ValueError, msg=f"Expected ValueError for .target {bad_target} with default tools"):
                    analyze_file(ptx_path, arch="sm_120a")

    def test_junk_cubin_rejected_even_with_sass_sidecar_and_missing_cuobjdump(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sass_path = tmp / "sidecar.sass"
            sass_path.write_text(SAMPLE_SASS_SM120A, encoding="utf-8")
            ptxas_log = tmp / "sidecar.ptxas"
            ptxas_log.write_text(
                "ptxas info : Compiling entry function 'vec_add_demo' for 'sm_120a'\n"
                "ptxas info : Used 32 registers, used 1 barriers, 0 bytes smem\n",
                encoding="utf-8",
            )

            # Case 1: non-ELF junk bytes claimed as .cubin
            junk_cubin = tmp / "junk.cubin"
            junk_cubin.write_bytes(b"NOT_AN_ELF_BINARY_AT_ALL")
            res_junk = analyze_file(
                junk_cubin,
                arch="sm_120a",
                cuobjdump_path="/nonexistent/cuobjdump",
                sass_file=sass_path,
                ptxas_log=ptxas_log,
            )
            self.assertFalse(res_junk["ok"])
            self.assertIn("ELF", res_junk["error"])

            # Case 2: file starting with \x7fELF magic, but cuobjdump is absent so ELF cannot be verified
            fake_elf_cubin = tmp / "unverified.cubin"
            fake_elf_cubin.write_bytes(b"\x7fELF" + b"\x00" * 60)
            res_unverified = analyze_file(
                fake_elf_cubin,
                arch="sm_120a",
                cuobjdump_path="/nonexistent/cuobjdump",
                sass_file=sass_path,
                ptxas_log=ptxas_log,
            )
            self.assertFalse(res_unverified["ok"])
            self.assertIn("cuobjdump", res_unverified["error"].lower())

    def test_ptx_with_sass_sidecar_never_sets_elf_arch_without_cuobjdump(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ptx_path = tmp / "valid.ptx"
            ptx_path.write_text(SAMPLE_VALID_PTX_SM120A, encoding="utf-8")
            sass_path = tmp / "sidecar.sass"
            sass_path.write_text(SAMPLE_SASS_SM120A, encoding="utf-8")

            res = analyze_file(
                ptx_path,
                arch="sm_120a",
                ptxas_path="/nonexistent/ptxas",
                cuobjdump_path="/nonexistent/cuobjdump",
                sass_file=sass_path,
            )
            self.assertTrue(res["ok"], res)
            self.assertIsNone(res["elf_arch"])

    def test_missing_ptxas_and_cuobjdump_never_fabricates_zero_or_100pct_occupancy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ptx_path = tmp / "valid_sm120a.ptx"
            ptx_path.write_text(SAMPLE_VALID_PTX_SM120A, encoding="utf-8")

            res = analyze_file(
                ptx_path,
                arch="sm_120a",
                block_threads=256,
                ptxas_path="/nonexistent/ptxas",
                cuobjdump_path="/nonexistent/cuobjdump",
            )
            self.assertTrue(res["ok"], res)
            self.assertIsNone(res["elf_arch"])
            self.assertIn("ptxas", res["missing_tools"])
            self.assertIn("cuobjdump", res["missing_tools"])
            self.assertTrue(any("ptxas" in lim.lower() for lim in res["limitations"]))
            self.assertTrue(any("cuobjdump" in lim.lower() for lim in res["limitations"]))

            self.assertEqual(res["kernel_count"], 1)
            k = res["kernels"][0]
            self.assertEqual(k["short_name"], "vec_add_demo")
            self.assertEqual(k["arch"], "sm_120a")

            # Unmeasured compiler metrics MUST be None, NEVER fabricated 0
            for field in (
                "registers",
                "smem_bytes",
                "cmem_bytes",
                "stack_bytes",
                "local_mem_bytes",
                "spill_stores",
                "spill_loads",
                "barriers_ptxas",
            ):
                self.assertIn(field, k)
                self.assertIsNone(k[field], f"Expected {field} to be None when ptxas/cuobjdump missing")
                self.assertIn(field, k["unavailable_fields"])

            # Occupancy MUST NOT fabricate 100.0% or 0 regs/smem, while preserving all schema keys
            occ = k["occupancy"]
            ref_occ_keys = set(compute_occupancy("sm_120a", registers=32, smem_bytes=0, block_threads=256).keys())
            self.assertTrue(ref_occ_keys.issubset(set(occ.keys())))
            self.assertIsNone(occ["registers_per_thread"])
            self.assertIsNone(occ["static_smem_bytes"])
            self.assertIsNone(occ["total_smem_bytes"])
            self.assertIsNone(occ["theoretical_occupancy_pct"])
            self.assertIsNone(occ["active_blocks_per_sm"])
            self.assertIsNone(occ["active_warps_per_sm"])
            self.assertIn("unavailable_reason", occ)
            self.assertIn("ptxas", occ["unavailable_reason"].lower())
            self.assertIn("theoretical_occupancy_pct", k["unavailable_fields"])
            self.assertIn("ptxas", k["unavailable_reasons"]["theoretical_occupancy_pct"].lower())

            # PTX instructions are still genuinely parsed
            self.assertEqual(k["bar_sync_count"], 1)
            self.assertEqual(k["instructions"]["source"], "ptx")
            self.assertEqual(k["instructions"]["global_loads"]["128b"], 1)

            # Spill heuristic must report unknown rather than false ok
            spill_h = [h for h in k["heuristics"] if h["name"] == "local_memory_spill_heuristic"][0]
            self.assertEqual(spill_h["severity"], "unknown")
            self.assertIsNone(spill_h["evidence"]["stack_bytes"])


class TestChipProfilesValidationAndBriefFormatters(unittest.TestCase):
    """Claims C02-brief & C10-chip-info: reject conflicting chip/arch and keep brief outputs strictly < 5 KB."""

    def test_conflicting_chip_and_arch_raises_value_error(self) -> None:
        mismatches = (
            ("rtx_4090", "sm_86"),
            ("rtx_4090", "sm_120"),
            ("rtx_4090", "sm_120a"),
            ("rtx_5090", "sm_89"),
            ("rtx_3090", "sm_120"),
            ("gb10", "sm_120a"),
            ("rtx_4090", "sm_90"),
        )
        for chip, arch in mismatches:
            with self.assertRaises(ValueError, msg=f"validate_chip_arch({chip!r}, {arch!r}) must raise"):
                validate_chip_arch(chip, arch)
            with self.assertRaises(ValueError, msg=f"build_chip_info(chip={chip!r}, arch={arch!r}) must raise"):
                build_chip_info(chip=chip, arch=arch, live=False)
            with self.assertRaises(ValueError, msg=f"build_chip_info(..., brief=True) must raise"):
                build_chip_info(chip=chip, arch=arch, brief=True, live=False)

    def test_compatible_chip_and_arch_pairs_succeed(self) -> None:
        compatible = (
            ("rtx_3090", "sm_86", "sm_86"),
            ("rtx_4090", "sm_89", "sm_89"),
            ("rtx_5090", "sm_120", "sm_120"),
            ("rtx_5090", "sm_120a", "sm_120a"),
            ("gb10", "sm_121", "sm_121"),
            ("gb10", "sm_121a", "sm_121a"),
        )
        for chip, arch, expected_eff in compatible:
            prof, eff = validate_chip_arch(chip, arch)
            self.assertIsNotNone(prof)
            self.assertEqual(eff, expected_eff)

            full_res = build_chip_info(chip=chip, arch=arch, live=False)
            self.assertEqual(full_res["curated_reference"]["chip"]["chip_id"], prof.chip_id)
            self.assertEqual(full_res["curated_reference"]["requested_arch"], expected_eff)

            brief_res = build_chip_info(chip=chip, arch=arch, brief=True, live=False)
            self.assertTrue(brief_res["curated_reference"]["brief"])
            self.assertEqual(brief_res["curated_reference"]["chip"]["chip_id"], prof.chip_id)
            self.assertEqual(brief_res["curated_reference"]["requested_arch"], expected_eff)

    def test_format_chip_list_brief_strictly_under_5kb_and_preserves_full_mode(self) -> None:
        brief_direct = format_chip_list_brief()
        brief_wrapped = build_chip_info(list_all=True, brief=True, live=False)
        full_wrapped = build_chip_info(list_all=True, brief=False, live=False)

        brief_direct_bytes = len(json.dumps(brief_direct, indent=2).encode("utf-8"))
        brief_wrapped_bytes = len(json.dumps(brief_wrapped, indent=2).encode("utf-8"))
        full_wrapped_bytes = len(json.dumps(full_wrapped, indent=2).encode("utf-8"))

        self.assertLess(brief_direct_bytes, BRIEF_MAX_BYTES)
        self.assertLess(brief_wrapped_bytes, BRIEF_MAX_BYTES)
        self.assertLess(brief_wrapped_bytes, 5000)
        # Full mode remains intact and far larger than brief mode
        self.assertGreater(full_wrapped_bytes, 300_000)
        self.assertEqual(len(full_wrapped["curated_reference"]["chips"]), len(CHIP_PROFILES))

        # Every single SKU ID is discoverable in brief list output
        self.assertEqual(brief_direct["total_skus"], len(CHIP_PROFILES))
        all_listed_ids: set[str] = set()
        for arch_blk in brief_direct["architectures"].values():
            all_listed_ids.update(tok.strip() for tok in arch_blk["all_sku_ids"].split(",") if tok.strip())
        self.assertEqual(all_listed_ids, set(CHIP_PROFILES.keys()))

    def test_format_arch_brief_strictly_under_5kb_for_all_targets(self) -> None:
        for arch in TARGET_ARCHS:
            brief_direct = format_arch_brief(arch)
            brief_wrapped = build_chip_info(arch=arch, brief=True, live=False)
            full_wrapped = build_chip_info(arch=arch, brief=False, live=False)

            brief_direct_bytes = len(json.dumps(brief_direct, indent=2).encode("utf-8"))
            brief_wrapped_bytes = len(json.dumps(brief_wrapped, indent=2).encode("utf-8"))
            full_wrapped_bytes = len(json.dumps(full_wrapped, indent=2).encode("utf-8"))

            self.assertLess(brief_direct_bytes, BRIEF_MAX_BYTES, f"format_arch_brief({arch}) exceeded 5 KB")
            self.assertLess(brief_wrapped_bytes, BRIEF_MAX_BYTES, f"build_chip_info(arch={arch}, brief=True) exceeded 5 KB")
            self.assertLess(brief_wrapped_bytes, full_wrapped_bytes)
            self.assertEqual(brief_direct["sku_count"], len(full_wrapped["curated_reference"]["matching_chips"]))
            self.assertEqual(len(brief_direct["chips"]), brief_direct["sku_count"])

        with self.assertRaises(ValueError):
            format_arch_brief("sm_90")

    def test_format_chip_brief_compact_and_accurate(self) -> None:
        brief_5090 = format_chip_brief("rtx_5090")
        size_bytes = len(json.dumps(brief_5090, indent=2).encode("utf-8"))
        self.assertLess(size_bytes, 1500)
        self.assertEqual(brief_5090["chip"]["chip_id"], "rtx_5090")
        self.assertEqual(brief_5090["chip"]["arch"], "sm_120")
        self.assertEqual(brief_5090["chip"]["sm_count"], 170)
        self.assertEqual(brief_5090["chip"]["memory_gb"], 32.0)


class TestToolchainFailClosedCompare(unittest.TestCase):
    """Claim C18: enforce normalize_arch on compare helpers and reject one-sided compare args."""

    def test_compare_toolchains_rejects_unsupported_sm_arch(self) -> None:
        for bad_sm in ("sm_80", "sm_90", "sm_90a", "sm_100", "sm_103", "sm_75"):
            tc_bad = {"cuda_version": "13.1.115", "sm_arch": bad_sm}
            tc_good = {"cuda_version": "13.1.115", "sm_arch": "sm_120a"}

            with self.assertRaises(ValueError, msg=f"Both sides {bad_sm} must raise ValueError"):
                compare_toolchains(tc_bad, tc_bad)
            with self.assertRaises(ValueError, msg=f"Parent {bad_sm} must raise ValueError"):
                compare_toolchains(tc_bad, tc_good)
            with self.assertRaises(ValueError, msg=f"Candidate {bad_sm} must raise ValueError"):
                compare_toolchains(tc_good, tc_bad)
            with self.assertRaises(ValueError, msg=f"check_ab_toolchains must raise even with allow_mismatch=True"):
                check_ab_toolchains(tc_bad, tc_bad, allow_mismatch=True)
            with self.assertRaises(ValueError, msg=f"detect_toolchain(sm_arch={bad_sm!r}) must raise ValueError"):
                detect_toolchain(sm_arch=bad_sm)

    def test_compare_toolchains_normalizes_valid_sm_arch(self) -> None:
        p = {"cuda_version": "13.1.115", "sm_arch": "SM_120A"}
        c = {"cuda_version": "13.1.115", "sm_arch": "120a"}
        diffs, missing = compare_toolchains(p, c)
        self.assertEqual(diffs, [])
        self.assertEqual(missing, [])
        res = check_ab_toolchains(p, c)
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "match")

    def test_validate_compare_args_rejects_one_sided_flags(self) -> None:
        self.assertIsNone(validate_compare_args(None, None))
        self.assertIsNone(validate_compare_args("", "   "))

        with self.assertRaises(ValueError) as ctx_p:
            validate_compare_args("parent.json", None)
        self.assertIn("--compare-candidate", str(ctx_p.exception))

        with self.assertRaises(ValueError) as ctx_c:
            validate_compare_args(None, "candidate.json")
        self.assertIn("--compare-parent", str(ctx_c.exception))

        with self.assertRaises(ValueError):
            validate_compare_args("parent.json", "   ")

        pair = validate_compare_args("parent.json", "candidate.json")
        self.assertEqual(pair, (Path("parent.json"), Path("candidate.json")))

    def test_compare_toolchain_receipts_enforces_arch_and_args(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_ok = tmp / "parent_120a.json"
            c_ok = tmp / "cand_120a.json"
            p_bad = tmp / "parent_90.json"
            c_bad = tmp / "cand_90.json"
            p_list = tmp / "not_obj.json"

            p_ok.write_text(json.dumps({"cuda_version": "13.1.115", "sm_arch": "sm_120a"}), encoding="utf-8")
            c_ok.write_text(json.dumps({"cuda_version": "13.1.115", "sm_arch": "sm_120a"}), encoding="utf-8")
            p_bad.write_text(json.dumps({"cuda_version": "13.1.115", "sm_arch": "sm_90"}), encoding="utf-8")
            c_bad.write_text(json.dumps({"cuda_version": "13.1.115", "sm_arch": "sm_90"}), encoding="utf-8")
            p_list.write_text("[]", encoding="utf-8")

            res_ok = compare_toolchain_receipts(p_ok, c_ok)
            self.assertTrue(res_ok["ok"])
            self.assertEqual(res_ok["status"], "match")

            with self.assertRaises(ValueError):
                compare_toolchain_receipts(p_bad, c_bad)
            with self.assertRaises(ValueError):
                compare_toolchain_receipts(p_ok, None)
            with self.assertRaises(ValueError):
                compare_toolchain_receipts(None, c_ok)
            with self.assertRaises(ValueError):
                compare_toolchain_receipts(p_list, c_ok)


if __name__ == "__main__":
    unittest.main()
