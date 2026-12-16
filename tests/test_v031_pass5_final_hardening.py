"""Pass-5 final hardening & release-readiness regression tests for cuda-xray v0.3.1.

100% offline paired positive and negative controls covering:
(A) Merged artifact requirements, non-ELF .cubin rejection, missing secondary files, and .a static archives.
(B) Selected-HCA policy verification independent of diagnostics dict presence/emptiness.
(C) Dash-operator headerless NCCL rows in mixed logs (both orders).
(D) Exact perftest header column position mapping and strict bracketed unit validation.
(E) Multi-rail NCCL ceiling proof requirement + shared-physical-port paired controls.
(F) Analyzer C-style block comment stripping before PTX .target scanning + fleet multi --port conflict checks.
"""
from __future__ import annotations

import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cuda_xray import arch_check, diff_tester, fabric, fleet
from cuda_xray.analyzer import analyze_file


def _host_isa() -> str:
    return arch_check.normalize_host_isa(platform.machine()) or "x86_64"


def _host_e_machine() -> int:
    return 183 if _host_isa() == "aarch64" else 62


def _make_elf_with_sections(e_machine: int, section_names: list[str]) -> bytes:
    """Build a valid minimal 64-bit little-endian ELF with a real .shstrtab and named sections."""
    shstrtab = bytearray(b"\x00")
    offsets: list[int] = [0]
    all_names = list(section_names) + [".shstrtab"]
    for name in all_names:
        offsets.append(len(shstrtab))
        shstrtab.extend(name.encode("ascii") + b"\x00")

    ehdr_size = 64
    shstr_off = ehdr_size
    shstr_sz = len(shstrtab)
    shoff = shstr_off + shstr_sz
    shentsize = 64
    shnum = 1 + len(all_names)
    shstrndx = shnum - 1

    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        1,          # ET_REL
        e_machine,
        1,          # EV_CURRENT
        0,          # e_entry
        0,          # e_phoff
        shoff,      # e_shoff
        0,          # e_flags
        ehdr_size,  # e_ehsize
        0,          # e_phentsize
        0,          # e_phnum
        shentsize,  # e_shentsize
        shnum,      # e_shnum
        shstrndx,   # e_shstrndx
    )

    shdrs = bytearray(b"\x00" * 64)  # SHT_NULL
    for idx, name in enumerate(all_names):
        name_off = offsets[idx + 1]
        if name == ".shstrtab":
            shdrs.extend(struct.pack("<IIQQQQIIQQ", name_off, 3, 0, 0, shstr_off, shstr_sz, 0, 0, 1, 0))
        else:
            shdrs.extend(struct.pack("<IIQQQQIIQQ", name_off, 1, 0, 0, 0, 0, 0, 0, 1, 0))
    return bytes(ehdr + shstrtab + shdrs)


def _make_ar_archive(members: list[tuple[str, bytes]]) -> bytes:
    """Build a valid POSIX/GNU `ar` archive (`!<arch>\\n`) containing named binary members."""
    out = bytearray(b"!<arch>\n")
    for name, payload in members:
        label = (name + "/").encode("ascii")[:16].ljust(16, b" ")
        header = (
            label
            + b"0".ljust(12, b" ")     # mtime
            + b"0".ljust(6, b" ")      # uid
            + b"0".ljust(6, b" ")      # gid
            + b"100644".ljust(8, b" ") # mode
            + str(len(payload)).encode("ascii").ljust(10, b" ")
            + b"`\n"
        )
        assert len(header) == 60
        out.extend(header)
        out.extend(payload)
        if len(payload) % 2 == 1:
            out.extend(b"\n")
    return bytes(out)


def _make_diff_spec(
    *,
    base_entry: dict,
    cand_entry: dict,
    kernel_name: str = "k_test",
    sm_arch: str = "sm_120a",
) -> dict:
    cmd = [sys.executable, "-c", "pass"]
    b = {"label": "baseline", "function_name": kernel_name, "diff_cmd": cmd, **base_entry}
    c = {"label": "candidate", "function_name": kernel_name, "diff_cmd": cmd, **cand_entry}
    return {
        "schema": "cuda-xray-diff-spec/1",
        "id": "pass5-hardening",
        "device": {
            "sm_arch": sm_arch,
            "device_index": 0,
            "device_uuid": "GPU-11111111-1111-1111-1111-111111111111",
        },
        "toolchain": {"sm_arch": sm_arch},
        "inputs": [{"name": "a", "dtype": "f32", "elements": "M*N"}],
        "output_elements": "M*N",
        "cases": [{"id": "c0", "shape": {"M": 8, "N": 8}, "seed": 1, "dtype": "f32"}],
        "variants": [b, c],
    }


def _has_nvcc_and_ar() -> bool:
    return bool(shutil.which("nvcc") and shutil.which("ar") and shutil.which("cuobjdump"))


class TestPass5A_ArtifactMergingCubinAndStaticArchives(unittest.TestCase):
    def test_non_elf_cubin_fails_closed_whether_binary_only_or_both_binary_and_cubin(self) -> None:
        """Non-ELF .cubin or merged binary+cubin must fail closed with 0 runner launches."""
        for label, cand_fields in [
            ("binary_only_cubin_suffix", lambda p: {"binary": str(p)}),
            ("both_binary_and_cubin_same_cubin", lambda p: {"binary": str(p), "cubin": str(p)}),
            ("both_binary_and_cubin_same_bin", lambda p: {"binary": str(p), "cubin": str(p)}),
        ]:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                base_bin = tmp / "base.o"
                base_bin.write_bytes(_make_elf_with_sections(_host_e_machine(), [".text"]))
                cand_name = "bad.bin" if "same_bin" in label else "bad.cubin"
                cand_file = tmp / cand_name
                cand_file.write_bytes(b"not a CUDA image")

                spec = _make_diff_spec(
                    base_entry={"binary": str(base_bin)},
                    cand_entry=cand_fields(cand_file),
                )
                with mock.patch("cuda_xray.diff_tester._subprocess_variant_exec", side_effect=AssertionError("runner must not launch")):
                    report = diff_tester.run_diff_test(spec)
                self.assertFalse(report["ok"])
                self.assertTrue(report["pre_exec_blocked"])
                self.assertEqual(report["cases_total"], 0)
                self.assertEqual(report["cases_passed"], 0)
                err_txt = str(report.get("error") or "")
                self.assertIn("variant 'candidate'", err_txt)
                self.assertTrue(
                    any(c in err_txt for c in ("NO_CUDA_IMAGE", "ENTRY_NOT_FOUND", "ARCH_COMPAT_BLOCKED")),
                    f"Unexpected error for {label}: {err_txt}",
                )

    def test_missing_secondary_cubin_or_source_fails_closed(self) -> None:
        """Valid primary host object + missing secondary cubin/source must fail closed with BINARY_NOT_FOUND."""
        for sec_field, sec_name in [("cubin", "missing.cubin"), ("source", "missing.ptx")]:
            with self.subTest(field=sec_field), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                base_bin = tmp / "base.o"
                cand_bin = tmp / "cand.o"
                plain_elf = _make_elf_with_sections(_host_e_machine(), [".text"])
                base_bin.write_bytes(plain_elf)
                cand_bin.write_bytes(plain_elf)

                spec = _make_diff_spec(
                    base_entry={"binary": str(base_bin)},
                    cand_entry={"binary": str(cand_bin), sec_field: str(tmp / sec_name)},
                )
                with mock.patch("cuda_xray.diff_tester._subprocess_variant_exec", side_effect=AssertionError("runner must not launch")):
                    report = diff_tester.run_diff_test(spec)
                self.assertFalse(report["ok"])
                self.assertTrue(report["pre_exec_blocked"])
                self.assertEqual(report["cases_total"], 0)
                self.assertIn("BINARY_NOT_FOUND", str(report.get("error") or ""))
                self.assertIn("variant 'candidate'", str(report.get("error") or ""))

    def test_ar_archive_cuda_section_scanner_positive_and_negative(self) -> None:
        """Pure-Python ar scanner detects CUDA sections inside archive members and passes plain archives."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            plain_obj = _make_elf_with_sections(_host_e_machine(), [".text", ".data"])
            cuda_obj = _make_elf_with_sections(_host_e_machine(), [".text", ".nv_fatbin"])
            plain_ar = tmp / "libplain.a"
            cuda_ar = tmp / "libcuda.a"
            plain_ar.write_bytes(_make_ar_archive([("plain.o", plain_obj)]))
            cuda_ar.write_bytes(_make_ar_archive([("plain.o", plain_obj), ("gpu.o", cuda_obj)]))

            self.assertTrue(arch_check.is_ar_archive(plain_ar))
            self.assertTrue(arch_check.is_ar_archive(cuda_ar))
            self.assertFalse(arch_check.ar_archive_has_cuda_device_sections(plain_ar))
            self.assertTrue(arch_check.ar_archive_has_cuda_device_sections(cuda_ar))

            # When cuobjdump is unavailable, CUDA-bearing .a archive MUST fail closed before launching runners.
            base_bin = tmp / "base.o"
            base_bin.write_bytes(plain_obj)
            spec = _make_diff_spec(
                base_entry={"binary": str(base_bin)},
                cand_entry={"binary": str(cuda_ar)},
            )
            with mock.patch.object(arch_check, "_resolve_cuobjdump_bin", return_value="/nonexistent/cuobjdump"), \
                 mock.patch.object(arch_check.shutil, "which", return_value=None), \
                 mock.patch("cuda_xray.diff_tester._subprocess_variant_exec", side_effect=AssertionError("runner must not launch")):
                report = diff_tester.run_diff_test(spec)
            self.assertFalse(report["ok"])
            self.assertTrue(report["pre_exec_blocked"])
            self.assertEqual(report["cases_total"], 0)
            err_txt = str(report.get("error") or "")
            self.assertIn("variant 'candidate'", err_txt)
            self.assertTrue(
                any(c in err_txt for c in ("ARCH_COMPAT_BLOCKED", "NO_CUDA_IMAGE", "CUOBJDUMP_MISSING")),
                f"Unexpected error: {err_txt}",
            )

    def test_ar_archive_incompatible_sm86_blocks_via_path_specific_inspector(self) -> None:
        """Static .a archive must be passed to check_arch_portability (not short-circuited) and block sm_86 on sm_120a."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            plain_obj = _make_elf_with_sections(_host_e_machine(), [".text"])
            cuda_obj = _make_elf_with_sections(_host_e_machine(), [".text", ".nv_fatbin"])
            base_bin = tmp / "base.o"
            base_bin.write_bytes(plain_obj)
            cand_ar = tmp / "libkern.a"
            cand_ar.write_bytes(_make_ar_archive([("k_sm86.o", cuda_obj)]))
            spec = _make_diff_spec(
                base_entry={"binary": str(base_bin)},
                cand_entry={"binary": str(cand_ar)},
            )
            inspected: list[str] = []
            real_check = arch_check.check_arch_portability

            def _fake_check(**kw):
                p = Path(str(kw.get("input_path") or "")).resolve()
                inspected.append(str(p))
                if p == cand_ar.resolve():
                    return {
                        "ok": False,
                        "findings": [
                            {"severity": "ERROR", "code": "ARCH_INCOMPATIBLE", "message": "archive contains sm_86 only"}
                        ],
                    }
                return real_check(**kw)

            with mock.patch.object(diff_tester, "check_arch_portability", side_effect=_fake_check), \
                 mock.patch("cuda_xray.diff_tester._subprocess_variant_exec", side_effect=AssertionError("runner must not launch")):
                report = diff_tester.run_diff_test(spec)
            self.assertIn(str(cand_ar.resolve()), inspected)
            self.assertFalse(report["ok"])
            self.assertTrue(report["pre_exec_blocked"])
            self.assertIn("ARCH_INCOMPATIBLE", str(report.get("error") or ""))
            self.assertIn("variant 'candidate'", str(report.get("error") or ""))

    @unittest.skipUnless(_has_nvcc_and_ar(), "nvcc, ar, and cuobjdump required for real static archive test")
    def test_real_nvcc_ar_archive_sm86_blocks_on_sm120a(self) -> None:
        """End-to-end real nvcc+ar sm_86 archive blocks on sm_120a with 0 runner launches."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cu = tmp / "k.cu"
            cu.write_text('extern "C" __global__ void k_test(float *x) { x[0] = 1.0f; }\n', encoding="utf-8")
            obj = tmp / "k.o"
            subprocess.run(
                ["nvcc", "-c", "-gencode", "arch=compute_86,code=sm_86", str(cu), "-o", str(obj)],
                check=True,
                capture_output=True,
            )
            archive = tmp / "libk.a"
            subprocess.run(["ar", "rcs", str(archive), str(obj)], check=True, capture_output=True)

            base_bin = tmp / "base.o"
            base_bin.write_bytes(_make_elf_with_sections(_host_e_machine(), [".text"]))
            spec = _make_diff_spec(
                base_entry={"binary": str(base_bin)},
                cand_entry={"binary": str(archive)},
                sm_arch="sm_120a",
            )
            with mock.patch("cuda_xray.diff_tester._subprocess_variant_exec", side_effect=AssertionError("runner must not launch")):
                report = diff_tester.run_diff_test(spec)
            self.assertFalse(report["ok"])
            self.assertTrue(report["pre_exec_blocked"])
            self.assertEqual(report["cases_total"], 0)
            self.assertIn("ARCH_INCOMPATIBLE", str(report.get("error") or ""))
            self.assertIn("variant 'candidate'", str(report.get("error") or ""))


class TestPass5B_SelectedHCAPolicyWithoutDiagnostics(unittest.TestCase):
    def _two_hca_report(self, *, include_diagnostics: bool, include_unavail: bool) -> dict:
        report = {
            "schema": fabric.FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [
                {
                    "name": "mlx5_0",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "netdev": "eth0",
                    "pfc_enabled": None,
                    "ecn_enabled": None,
                    "degraded_reasons": [],
                },
                {
                    "name": "mlx5_1",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "netdev": "eth1",
                    "pfc_enabled": None,
                    "ecn_enabled": True,
                    "degraded_reasons": [],
                },
            ],
            "nccl": {"tcp_fallback_risk": False},
        }
        if include_diagnostics:
            report["diagnostics"] = {}
        if include_unavail:
            report["unavailable_fields"] = ["mlx5_0.pfc_enabled", "mlx5_0.ecn_enabled"]
        else:
            report["unavailable_fields"] = []
        return report

    def test_missing_or_empty_diagnostics_still_withholds_unverified_hca_only(self) -> None:
        ib_log = (
            "RDMA_Write_BW\n"
            "#bytes #iterations BW peak[MB/sec] BW average[MB/sec] MsgRate[Mpps]\n"
            "65536 1000 22000.0 21500.0 0.34\n"
        )
        for label, inc_diag, inc_unavail in [
            ("diagnostics_removed_with_unavail", False, True),
            ("diagnostics_empty_without_unavail", True, False),
            ("diagnostics_removed_without_unavail", False, False),
        ]:
            with self.subTest(case=label):
                rep = self._two_hca_report(include_diagnostics=inc_diag, include_unavail=inc_unavail)
                res_unverified = fabric.run_comm_bench(
                    tool="ib-write-bw",
                    perftest_log_text=ib_log,
                    fabric_info=rep,
                    hca="mlx5_0",
                )
                self.assertFalse(res_unverified["authorized_for_dossier"])
                self.assertIn("POLICY_VISIBILITY_UNAVAILABLE", res_unverified["diagnostics"]["codes"])

                res_verified = fabric.run_comm_bench(
                    tool="ib-write-bw",
                    perftest_log_text=ib_log,
                    fabric_info=rep,
                    hca="mlx5_1",
                )
                self.assertTrue(res_verified["authorized_for_dossier"])
                self.assertNotIn("POLICY_VISIBILITY_UNAVAILABLE", res_verified["diagnostics"]["codes"])


class TestPass5C_DashOperatorHeaderlessNCCLMixedLogs(unittest.TestCase):
    def test_mixed_perftest_and_headerless_dash_operator_nccl_row_rejected_both_orders(self) -> None:
        ib_log = (
            "RDMA_Write_BW\n"
            "#bytes #iterations BW peak[MB/sec] BW average[MB/sec] MsgRate[Mpps]\n"
            "65536 1000 22000.0 21500.0 0.34\n"
        )
        dash_nccl_row = "1024 256 float - -1 15.10 0.07 0.07 0 14.85 0.07 0.07 1\n"
        fab = {
            "schema": fabric.FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [
                {
                    "name": "mlx5_0",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "ecn_enabled": True,
                    "degraded_reasons": [],
                }
            ],
            "nccl": {"tcp_fallback_risk": False},
        }
        for order_name, combined in [
            ("perftest_then_nccl_dash", ib_log + dash_nccl_row),
            ("nccl_dash_then_perftest", dash_nccl_row + ib_log),
        ]:
            with self.subTest(order=order_name):
                res = fabric.run_comm_bench(tool="ib-write-bw", perftest_log_text=combined, fabric_info=fab)
                self.assertFalse(res["ok"])
                self.assertFalse(res["authorized_for_dossier"])
                self.assertIn("COMM_TOOL_MISMATCH", res["diagnostics"]["codes"])
                self.assertEqual(res["points"], [])


class TestPass5D_PerftestColumnMappingAndStrictBracketUnits(unittest.TestCase):
    def _fab_25gbs(self) -> dict:
        return {
            "schema": fabric.FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [
                {
                    "name": "mlx5_0",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "ecn_enabled": True,
                    "degraded_reasons": [],
                }
            ],
            "nccl": {"tcp_fallback_risk": False},
        }

    def test_msgrate_before_bw_columns_maps_exact_indices_positive_and_negative(self) -> None:
        fab = self._fab_25gbs()
        # Over ceiling: peak=35.5 GBps, avg=32000 MB/sec (32.0 GB/s), MsgRate=15.625 Mpps
        bad_log = (
            "RDMA_Write_BW\n"
            "#bytes #iterations MsgRate[Mpps] BW peak[GBps] BW average[MB/sec]\n"
            "2048 1000 15.625 35.5 32000\n"
        )
        res_bad = fabric.run_comm_bench(tool="ib-write-bw", perftest_log_text=bad_log, fabric_info=fab)
        self.assertFalse(res_bad["authorized_for_dossier"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res_bad["diagnostics"]["codes"])
        self.assertEqual(len(res_bad["points"]), 1)
        self.assertAlmostEqual(res_bad["points"][0]["bw_peak_gbs"], 35.5, places=4)
        self.assertAlmostEqual(res_bad["points"][0]["busbw_gbs"], 32.0, places=4)
        self.assertAlmostEqual(res_bad["points"][0]["msg_rate_mpps"], 15.625, places=4)

        # Within ceiling: peak=23.0 GBps, avg=22000 MB/sec (22.0 GB/s), MsgRate=15.625 Mpps
        ok_log = (
            "RDMA_Write_BW\n"
            "#bytes #iterations MsgRate[Mpps] BW peak[GBps] BW average[MB/sec]\n"
            "2048 1000 15.625 23.0 22000\n"
        )
        res_ok = fabric.run_comm_bench(tool="ib-write-bw", perftest_log_text=ok_log, fabric_info=fab)
        self.assertTrue(res_ok["authorized_for_dossier"])
        self.assertAlmostEqual(res_ok["points"][0]["bw_peak_gbs"], 23.0, places=4)
        self.assertAlmostEqual(res_ok["points"][0]["busbw_gbs"], 22.0, places=4)
        self.assertAlmostEqual(res_ok["points"][0]["msg_rate_mpps"], 15.625, places=4)

    def test_msgrate_between_bw_columns_maps_exact_indices(self) -> None:
        fab = self._fab_25gbs()
        log = (
            "RDMA_Write_BW\n"
            "#bytes #iterations BW peak[MB/sec] MsgRate[Mpps] BW average[GBps]\n"
            "1024 1000 23000 0.1 32\n"
        )
        res = fabric.run_comm_bench(tool="ib-write-bw", perftest_log_text=log, fabric_info=fab)
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res["diagnostics"]["codes"])
        self.assertAlmostEqual(res["points"][0]["bw_peak_gbs"], 23.0, places=4)
        self.assertAlmostEqual(res["points"][0]["busbw_gbs"], 32.0, places=4)
        self.assertAlmostEqual(res["points"][0]["msg_rate_mpps"], 0.1, places=4)

    def test_unbracketed_or_unknown_units_fail_closed(self) -> None:
        fab = self._fab_25gbs()
        for label, hdr in [
            ("bare_gbps", "#bytes #iterations BW peak GBps BW average GBps"),
            ("bare_furlongs", "#bytes #iterations BW peak Furlongs BW average Furlongs"),
            ("bracketed_furlongs", "#bytes #iterations BW peak[Furlongs] BW average[Furlongs]"),
        ]:
            with self.subTest(case=label):
                log = f"RDMA_Write_BW\n{hdr}\n1024 1000 35.5 32\n"
                res = fabric.run_comm_bench(tool="ib-write-bw", perftest_log_text=log, fabric_info=fab)
                self.assertFalse(res["ok"])
                self.assertFalse(res["authorized_for_dossier"])
                self.assertIn("INVALID_BENCHMARK_MEASUREMENT", res["diagnostics"]["codes"])


class TestPass5E_MultiRailCeilingsAndSharedPortControls(unittest.TestCase):
    def _mock_probe(self, hca_specs: list[dict], *, env: dict[str, str] | None = None) -> dict:
        sysfs: dict[str, str] = {}
        dev_names = [s["name"] for s in hca_specs]
        for idx, s in enumerate(hca_specs):
            name = s["name"]
            netdev = s["netdev"]
            base = f"/sys/class/infiniband/{name}/ports/1"
            sysfs[f"{base}/state"] = "4: ACTIVE"
            sysfs[f"{base}/rate"] = "200 Gb/sec (4X HDR)"
            sysfs[f"{base}/link_layer"] = "Ethernet"
            sysfs[f"{base}/gids/0"] = f"0000:0000:0000:0000:0000:ffff:c633:64{10 + idx:02x}"
            sysfs[f"{base}/gid_attrs/types/0"] = "RoCE v2"
            sysfs[f"{base}/gid_attrs/ndevs/0"] = netdev
            sysfs[f"/sys/class/net/{netdev}/operstate"] = "up"
            sysfs[f"/sys/class/net/{netdev}/mtu"] = "4200"
            if s.get("phys_port_id") is not None:
                sysfs[f"/sys/class/net/{netdev}/phys_port_id"] = str(s["phys_port_id"])
            if s.get("board_id") is not None:
                sysfs[f"/sys/class/infiniband/{name}/board_id"] = str(s["board_id"])

        def _listdir(path: str) -> list[str] | None:
            if path == "/sys/class/infiniband":
                return list(dev_names)
            for s in hca_specs:
                if path == f"/sys/class/infiniband/{s['name']}/ports":
                    return ["1"]
                if path == f"/sys/class/infiniband/{s['name']}/ports/1/gids":
                    return ["0"]
            return None

        return fabric.probe_fabric(
            read_file_fn=lambda p: sysfs.get(p),
            list_dir_fn=_listdir,
            env=dict(env or {}),
            run_fn=lambda *a, **k: (1, "", ""),
        )

    def test_shared_port_grouping_corroboration_and_nccl_ib_hca_exact_selection(self) -> None:
        # 1. No phys_port_id -> naming_heuristic, hardware_corroborated=False
        rep_heur = self._mock_probe([
            {"name": "rocep1s0f0", "netdev": "enp1s0f0"},
            {"name": "roceP2p1s0f0", "netdev": "enP2p1s0f0"},
        ])
        groups = rep_heur["shared_physical_port_groups"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["grouping_basis"], "naming_heuristic")
        self.assertFalse(groups[0]["hardware_corroborated"])

        # 2. Equal phys_port_id (via /sys/class/net/<netdev>/phys_port_id) -> hardware_id, hardware_corroborated=True
        rep_hw = self._mock_probe(
            [
                {"name": "rocep1s0f0", "netdev": "enp1s0f0", "phys_port_id": "001122334455"},
                {"name": "roceP2p1s0f0", "netdev": "enP2p1s0f0", "phys_port_id": "001122334455"},
            ],
            env={"NCCL_IB_HCA": "=rocep1s0f0"},
        )
        groups_hw = rep_hw["shared_physical_port_groups"]
        self.assertEqual(len(groups_hw), 1)
        self.assertEqual(groups_hw[0]["grouping_basis"], "hardware_id")
        self.assertTrue(groups_hw[0]["hardware_corroborated"])
        self.assertEqual(groups_hw[0]["configured_hcas"], ["rocep1s0f0"])

        # 3. Distinct phys_port_id -> NOT grouped even when PCI suffixes match
        rep_dist = self._mock_probe(
            [
                {"name": "rocep1s0f0", "netdev": "enp1s0f0", "phys_port_id": "port-a"},
                {"name": "roceP2p1s0f0", "netdev": "enP2p1s0f0", "phys_port_id": "port-b"},
            ],
            env={"NCCL_IB_HCA": "=rocep1s0f0"},
        )
        self.assertEqual(rep_dist["shared_physical_port_groups"], [])
        self.assertEqual(rep_dist["nccl"]["env"]["NCCL_IB_HCA"], "=rocep1s0f0")

    def test_unproven_multi_rail_nccl_keeps_single_rail_ceiling(self) -> None:
        """NCCL log proving only NET/IB/0 must stay bound to 25 GB/s even if --hca lists 2 HCAs."""
        # 64 MiB (67108864 B) / 2097.152 us = 32.0 GB/s algbw & busbw for 2-rank allreduce
        nccl_single_rail = (
            "host0:1:1 [0] NCCL INFO NET/IB : Using [0]mlx5_0:1/RoCE\n"
            "host0:1:1 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0\n"
            "host0:1:1 [0] NCCL INFO Channel 00/0 : 1[0] -> 0[0] [receive] via NET/IB/0\n"
            "# size count type redop root time algbw busbw #wrong time algbw busbw #wrong\n"
            "67108864 16777216 float sum -1 2097.152 32.00 32.00 0 2097.152 32.00 32.00 0\n"
        )
        fab_two = {
            "schema": fabric.FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [
                {
                    "name": "mlx5_0",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "ecn_enabled": True,
                    "phys_port_id": "port-a",
                    "degraded_reasons": [],
                },
                {
                    "name": "mlx5_1",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "ecn_enabled": True,
                    "phys_port_id": "port-b",
                    "degraded_reasons": [],
                },
            ],
            "nccl": {"tcp_fallback_risk": False},
        }
        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=nccl_single_rail,
            fabric_info=fab_two,
            hca="mlx5_0,mlx5_1",
            ranks=2,
        )
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res["diagnostics"]["codes"])
        self.assertAlmostEqual(res["roofline"]["fabric_line_rate_gbs"], 25.0, places=4)
        self.assertEqual(res["execution_config"]["executed_hcas"], ["mlx5_0"])

    def test_tentative_shared_port_group_never_doubles_ceiling_even_with_two_channels(self) -> None:
        """Uncorroborated naming-heuristic sibling HCAs must stay at single-port 25 GB/s ceiling."""
        nccl_two_dev = (
            "host0:1:1 [0] NCCL INFO NET/IB : Using [0]rocep1s0f0:1/RoCE [1]roceP2p1s0f0:1/RoCE\n"
            "host0:1:1 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0\n"
            "host0:1:1 [0] NCCL INFO Channel 01/0 : 0[0] -> 1[0] [send] via NET/IB/1\n"
            "# size count type redop root time algbw busbw #wrong time algbw busbw #wrong\n"
            "67108864 16777216 float sum -1 2097.152 32.00 32.00 0 2097.152 32.00 32.00 0\n"
        )
        fab_shared = {
            "schema": fabric.FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [
                {
                    "name": "rocep1s0f0",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "ecn_enabled": True,
                    "degraded_reasons": [],
                },
                {
                    "name": "roceP2p1s0f0",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "ecn_enabled": True,
                    "degraded_reasons": [],
                },
            ],
            "shared_physical_port_groups": [
                {
                    "physical_port_key": "s0f0",
                    "hcas": ["rocep1s0f0", "roceP2p1s0f0"],
                    "grouping_basis": "naming_heuristic",
                    "hardware_corroborated": False,
                }
            ],
            "nccl": {"tcp_fallback_risk": False},
        }
        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=nccl_two_dev,
            fabric_info=fab_shared,
            hca="rocep1s0f0,roceP2p1s0f0",
            ranks=2,
        )
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res["diagnostics"]["codes"])
        self.assertAlmostEqual(res["roofline"]["fabric_line_rate_gbs"], 25.0, places=4)

    def test_proven_two_independent_rails_upgrades_ceiling_and_authorizes(self) -> None:
        """Positive control: 2 active independent HCAs + log proving both NET/IB/0 and NET/IB/1 -> 50 GB/s ceiling."""
        nccl_dual_rail = (
            "host0:1:1 [0] NCCL INFO NET/IB : Using [0]mlx5_0:1/RoCE [1]mlx5_1:1/RoCE\n"
            "host0:1:1 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0\n"
            "host0:1:1 [0] NCCL INFO Channel 01/0 : 0[0] -> 1[0] [send] via NET/IB/1\n"
            "# size count type redop root time algbw busbw #wrong time algbw busbw #wrong\n"
            "67108864 16777216 float sum -1 2097.152 32.00 32.00 0 2097.152 32.00 32.00 0\n"
        )
        fab_two = {
            "schema": fabric.FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [
                {
                    "name": "mlx5_0",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "ecn_enabled": True,
                    "phys_port_id": "port-a",
                    "degraded_reasons": [],
                },
                {
                    "name": "mlx5_1",
                    "state": "ACTIVE",
                    "active_speed_gbps": 200.0,
                    "theoretical_line_rate_gbs": 25.0,
                    "ecn_enabled": True,
                    "phys_port_id": "port-b",
                    "degraded_reasons": [],
                },
            ],
            "shared_physical_port_groups": [],
            "nccl": {"tcp_fallback_risk": False},
        }
        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=nccl_dual_rail,
            fabric_info=fab_two,
            hca="mlx5_0,mlx5_1",
            ranks=2,
        )
        self.assertTrue(res["authorized_for_dossier"])
        self.assertAlmostEqual(res["roofline"]["fabric_line_rate_gbs"], 50.0, places=4)
        self.assertEqual(res["execution_config"]["executed_hcas"], ["mlx5_0", "mlx5_1"])


class TestPass5F_AnalyzerCommentsAndFleetMultiPort(unittest.TestCase):
    def test_ptx_block_comment_before_target_caught_when_tools_absent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            primary = tmp / "primary.ptx"
            primary.write_text(
                ".version 8.5\n"
                "/* architecture */ .target sm_120a\n"
                ".address_size 64\n"
                ".visible .entry k() { ret; }\n",
                encoding="utf-8",
            )
            sidecar = tmp / "sidecar_86.ptx"
            sidecar.write_text(
                ".version 8.5\n"
                ".target sm_86\n"
                ".address_size 64\n"
                ".visible .entry k() { ret; }\n",
                encoding="utf-8",
            )
            res = analyze_file(
                primary,
                arch="sm_86",
                ptx_file=sidecar,
                ptxas_path="/nonexistent/ptxas",
                cuobjdump_path="/nonexistent/cuobjdump",
            )
            self.assertFalse(res["ok"])
            self.assertIn("Primary PTX target mismatch", res["error"])

            # Positive control: matching block-commented .target sm_86 succeeds
            primary_ok = tmp / "primary_ok.ptx"
            primary_ok.write_text(
                ".version 8.5\n"
                "/* multi-line\n architecture */ .target sm_86\n"
                ".address_size 64\n"
                ".visible .entry k() { ret; }\n",
                encoding="utf-8",
            )
            res_ok = analyze_file(
                primary_ok,
                arch="sm_86",
                ptxas_path="/nonexistent/ptxas",
                cuobjdump_path="/nonexistent/cuobjdump",
            )
            self.assertTrue(res_ok["ok"])
            self.assertEqual(res_ok["arch"], "sm_86")

    def test_fleet_comm_bench_rejects_repeated_conflicting_port_flags(self) -> None:
        nodes = {
            "n0": {"host": "198.51.100.10", "user": "ops"},
            "n1": {"host": "198.51.100.11", "user": "ops"},
        }
        with self.assertRaises(ValueError):
            fleet._build_comm_bench_node_args(
                ["n0", "n1"],
                nodes,
                ["--tool", "ib-write-bw", "--port", "1234", "--port", "4321"],
                port=1234,
            )
        with self.assertRaises(ValueError):
            fleet._build_comm_bench_node_args(
                ["n0", "n1"],
                nodes,
                ["--tool", "ib-write-bw", "--port=1234", "--port=4321"],
                port=1234,
            )
        with self.assertRaises(ValueError):
            fleet._build_comm_bench_node_args(
                ["n0", "n1"],
                nodes,
                ["--tool", "ib-write-bw", "--port", "1234", "--port", "4321"],
                port=None,
            )

        # Positive control: single consistent --port 1234 with port=1234 succeeds
        ok_args = fleet._build_comm_bench_node_args(
            ["n0", "n1"],
            nodes,
            ["--tool", "ib-write-bw", "--port", "1234"],
            port=1234,
        )
        self.assertIn("--role", ok_args["n0"])
        self.assertIn("--role", ok_args["n1"])


if __name__ == "__main__":
    unittest.main()
