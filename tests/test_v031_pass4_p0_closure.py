"""Pass-4 surgical P0 closure & polish regression tests for cuda-xray v0.3.1.

100% offline CPU-only paired positive and negative controls covering Pass-2 review findings 1-5 and polish items.
"""
from __future__ import annotations

import json
import platform
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cuda_xray import arch_check, comm_analyzer, diff_tester, fabric, fleet, gpu_guard, profiler
from cuda_xray.analyzer import analyze_file


def _host_isa() -> str:
    return arch_check.normalize_host_isa(platform.machine()) or "x86_64"


def _make_elf_with_sections(e_machine: int, section_names: list[str]) -> bytes:
    """Build a valid minimal 64-bit little-endian ELF with a real .shstrtab and named sections."""
    shstrtab = bytearray(b"\x00")
    offsets: list[int] = [0]
    all_names = list(section_names) + [".shstrtab"]
    for name in all_names:
        offsets.append(len(shstrtab))
        shstrtab.extend(name.encode("ascii") + b"\x00")

    # Layout: [64-byte ehdr] [shstrtab] [section headers: null + len(all_names)]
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


def _healthy_fabric(hcas: list[str] | None = None) -> dict:
    names = hcas or ["mlx5_0"]
    return {
        "schema": fabric.FABRIC_SCHEMA,
        "ok": True,
        "fabric_health": "HEALTHY",
        "hcas": [
            {
                "name": name,
                "state": "ACTIVE",
                "active_speed_gbps": 200.0,
                "theoretical_line_rate_gbs": 25.0,
                "netdev": f"eth{idx}",
                "degraded_reasons": [],
            }
            for idx, name in enumerate(names)
        ],
        "nccl": {"tcp_fallback_risk": False},
    }


class TestPass4P01DiffTestClosure(unittest.TestCase):
    def _spec(
        self,
        *,
        baseline: dict,
        candidate: dict,
        sm_arch: str = "sm_120a",
        chip: str | None = None,
    ) -> dict:
        dev: dict = {
            "sm_arch": sm_arch,
            "device_index": 0,
            "device_uuid": "GPU-11111111-1111-1111-1111-111111111111",
        }
        if chip is not None:
            dev["chip"] = chip
        return {
            "schema": "cuda-xray-diff-spec/1",
            "id": "pass4-p01",
            "device": dev,
            "toolchain": {"sm_arch": sm_arch},
            "inputs": [{"name": "a", "dtype": "f32", "elements": "M*N"}],
            "output_elements": "M*N",
            "cases": [{"id": "c0", "shape": {"M": 8, "N": 8}, "seed": 1, "dtype": "f32"}],
            "variants": [
                {"label": "baseline", "function_name": "B", **baseline},
                {"label": "candidate", "function_name": "B", **candidate},
            ],
        }

    def test_non_elf_fatbin_and_explicit_cubin_garbage_blocked_pre_exec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ok_ptx = tmp / "ok.ptx"
            ok_ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry B() { ret; }\n", encoding="utf-8")

            # Case 1: explicit candidate.cubin containing non-ELF garbage bytes
            bad_cubin = tmp / "bad_blob.bin"
            bad_cubin.write_bytes(b"not a CUDA image")
            spec_cubin = self._spec(
                baseline={"binary": str(ok_ptx), "diff_cmd": [sys.executable, "-c", "pass"]},
                candidate={"cubin": str(bad_cubin), "diff_cmd": [sys.executable, "-c", "pass"]},
            )
            with mock.patch("cuda_xray.diff_tester._subprocess_variant_exec", side_effect=AssertionError("runner must not launch")):
                res = diff_tester.run_diff_test(spec_cubin)
            self.assertFalse(res["ok"])
            self.assertTrue(res["pre_exec_blocked"])
            self.assertEqual(res["cases_total"], 0)
            self.assertEqual(res["cases_passed"], 0)

            # Case 2: non-ELF .fatbin container (with 0xBA55ED50 magic) returning ARCH_INCOMPATIBLE
            fatbin_p = tmp / "86.fatbin"
            fatbin_p.write_bytes(b"\x50\xed\x55\xba\x01\x00\x10\x00" + b"\x00" * 32)
            self.assertTrue(arch_check.is_fatbin_magic(fatbin_p))
            spec_fb = self._spec(
                baseline={"binary": str(ok_ptx), "diff_cmd": [sys.executable, "-c", "pass"]},
                candidate={"binary": str(fatbin_p), "diff_cmd": [sys.executable, "-c", "pass"]},
            )
            real_check = arch_check.check_arch_portability
            inspected_paths: list[str] = []

            def _path_specific_fb(**kw):
                ip = Path(str(kw.get("input_path") or "")).resolve()
                inspected_paths.append(str(ip))
                if ip == fatbin_p.resolve():
                    return {
                        "ok": False,
                        "findings": [{"severity": "ERROR", "code": "ARCH_INCOMPATIBLE", "message": "sm_86 fatbin incompatible with sm_120a"}],
                    }
                return real_check(**kw)

            with mock.patch("cuda_xray.diff_tester.check_arch_portability", side_effect=_path_specific_fb), \
                 mock.patch("subprocess.run", side_effect=AssertionError("runner must not launch")):
                res_fb = diff_tester.run_diff_test(spec_fb)
            self.assertFalse(res_fb["ok"])
            self.assertTrue(res_fb["pre_exec_blocked"])
            self.assertIn(str(fatbin_p.resolve()), inspected_paths)
            self.assertIn("variant 'candidate'", res_fb["error"])
            self.assertIn("ARCH_INCOMPATIBLE", res_fb["error"])

    def test_missing_requested_device_entry_blocked_pre_exec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ptx_b = tmp / "b.ptx"
            ptx_b.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry B() { ret; }\n", encoding="utf-8")
            ptx_other = tmp / "other.ptx"
            ptx_other.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry Other() { ret; }\n", encoding="utf-8")
            spec = self._spec(
                baseline={"binary": str(ptx_b), "diff_cmd": [sys.executable, "-c", "pass"]},
                candidate={"binary": str(ptx_other), "diff_cmd": [sys.executable, "-c", "pass"]},
            )
            with mock.patch("subprocess.run", side_effect=AssertionError("runner must not launch")):
                res = diff_tester.run_diff_test(spec)
            self.assertFalse(res["ok"])
            self.assertTrue(res["pre_exec_blocked"])
            self.assertIn("ENTRY_NOT_FOUND", res["error"])
            self.assertEqual(res["cases_total"], 0)

    def test_cuda_bearing_host_elf_blocked_when_cuobjdump_absent_while_plain_elf_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            mach = 62 if _host_isa() == "x86_64" else 183
            cuda_obj = tmp / "incompatible.o"
            cuda_obj.write_bytes(_make_elf_with_sections(mach, [".text", ".nv_fatbin"]))
            plain_obj = tmp / "plain_adapter.o"
            plain_obj.write_bytes(_make_elf_with_sections(mach, [".text", ".data"]))

            self.assertTrue(arch_check.elf_has_cuda_device_sections(cuda_obj))
            self.assertFalse(arch_check.elf_has_cuda_device_sections(plain_obj))

            ok_ptx = tmp / "ok.ptx"
            ok_ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry B() { ret; }\n", encoding="utf-8")
            spec_cuda = self._spec(
                baseline={"binary": str(ok_ptx), "diff_cmd": [sys.executable, "-c", "pass"]},
                candidate={"binary": str(cuda_obj), "diff_cmd": [sys.executable, "-c", "pass"]},
            )
            cuobjdump_missing = {
                "ok": False,
                "findings": [
                    {"severity": "ERROR", "code": "CUOBJDUMP_UNAVAILABLE", "message": "cuobjdump missing"},
                    {"severity": "ERROR", "code": "IMAGE_INVENTORY_INCOMPLETE", "message": "Cannot inventory host ELF."},
                ],
            }
            real_check = arch_check.check_arch_portability
            inspected_paths: list[str] = []

            def _path_specific_missing_dump(**kw):
                ip = Path(str(kw.get("input_path") or "")).resolve()
                inspected_paths.append(str(ip))
                if ip == cuda_obj.resolve():
                    return cuobjdump_missing
                return real_check(**kw)

            with mock.patch("cuda_xray.diff_tester.check_arch_portability", side_effect=_path_specific_missing_dump), \
                 mock.patch("subprocess.run", side_effect=AssertionError("runner must not launch")):
                res_cuda = diff_tester.run_diff_test(spec_cuda)
            self.assertFalse(res_cuda["ok"])
            self.assertTrue(res_cuda["pre_exec_blocked"])
            self.assertIn(str(cuda_obj.resolve()), inspected_paths)
            self.assertIn("variant 'candidate'", res_cuda["error"])
            self.assertIn("CUOBJDUMP_UNAVAILABLE", res_cuda["error"])

            # Plain host ELF without CUDA sections is NOT blocked by missing cuobjdump
            with mock.patch("cuda_xray.diff_tester.check_arch_portability", return_value=cuobjdump_missing):
                errs_plain = diff_tester._check_artifact_portability_errors(
                    plain_obj,
                    sm_arch="sm_120a",
                    target_host_isa=_host_isa(),
                    function_name="B",
                    is_device_artifact=False,
                )
            self.assertEqual(errs_plain, [])

    def test_failed_launch_does_not_fabricate_observed_chip_or_host_isa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ok_ptx = tmp / "ok.ptx"
            ok_ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry B() { ret; }\n", encoding="utf-8")
            fail_cmd = [sys.executable, "-c", "import sys; sys.exit(1)"]
            spec = self._spec(
                baseline={"binary": str(ok_ptx), "diff_cmd": fail_cmd},
                candidate={"binary": str(ok_ptx), "diff_cmd": fail_cmd},
                sm_arch="sm_120a",
                chip="rtx_5090",
            )
            res = diff_tester.run_diff_test(spec)
            self.assertFalse(res["ok"])
            self.assertEqual(res["bug_category"], "BASELINE_EXEC_ERROR")
            self.assertEqual(res["cases_executed"], 0)
            self.assertEqual(res["cases_total"], 0)
            self.assertIsNone(res["observed_host_isa"])
            self.assertNotIn("observed_chip", res)


class TestPass4P02GpuGuardTwoColumnRows(unittest.TestCase):
    def _fake_smi(self, apps_stdout: str):
        gpu_stdout = "0, NVIDIA GeForce RTX 5090, GPU-11111111-1111-1111-1111-111111111111, 2, 420, 32607\n"

        def _fake(cmd, **kw):
            joined = " ".join(cmd)
            if "--query-compute-apps" in joined:
                return subprocess.CompletedProcess(cmd, 0, stdout=apps_stdout, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=gpu_stdout, stderr="")

        return _fake

    def test_two_column_process_rows_denied_even_non_strict_and_allow_gui(self) -> None:
        for row, expected_code in (
            ("789, /usr/bin/chromium\n", "DESKTOP_GUI_PROCESSES_DETECTED"),
            ("789, /usr/bin/python3\n", "ACTIVE_COMPUTE_PROCESSES_DETECTED"),
        ):
            with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"):
                res = gpu_guard.check_gpu_status(
                    strict_inventory=False,
                    allow_gui_procs=True,
                    ignore_process_patterns=["chromium", "python"],
                    run_fn=self._fake_smi(row),
                    proc_cmdline_fn=lambda pid: None,
                )
            self.assertFalse(res["safe_to_benchmark"], row)
            self.assertEqual(res["ignored_gui_procs"], [])
            self.assertEqual(len(res["processes"]), 1)
            self.assertIsNone(res["processes"][0]["used_memory_mib"])
            self.assertTrue(any(expected_code in r for r in res["reasons"]), res["reasons"])

    def test_three_column_valid_gui_row_admitted_under_allow_gui(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"):
            res = gpu_guard.check_gpu_status(
                strict_inventory=False,
                allow_gui_procs=True,
                run_fn=self._fake_smi("789, /usr/bin/chromium, 512\n"),
                proc_cmdline_fn=lambda pid: "/usr/bin/chromium --type=gpu-process",
            )
        self.assertTrue(res["safe_to_benchmark"], res)
        self.assertEqual(len(res["ignored_gui_procs"]), 1)


class TestPass4P03FabricSelectedHcaPolicyAndStandaloneFlag(unittest.TestCase):
    _EDGE = "node-a:10:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0\n"
    _ROW = (
        "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong\n"
        "        1024           256     float     sum      -1    15.10    0.07    0.07      0    14.85    0.07    0.07      0\n"
    )

    def test_unrelated_hca_ecn_cannot_certify_selected_hca_without_policy(self) -> None:
        files = {
            "/sys/class/infiniband/mlx5_0/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/mlx5_0/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/mlx5_0/ports/1/rate": "200 Gb/sec (4X HDR)\n",
            "/sys/class/infiniband/mlx5_0/ports/1/gids/0": "0000:0000:0000:0000:0000:ffff:c000:020a\n",
            "/sys/class/infiniband/mlx5_0/ports/1/gid_attrs/types/0": "RoCE v2\n",
            "/sys/class/infiniband/mlx5_0/ports/1/gid_attrs/ndevs/0": "eth0\n",
            "/sys/class/infiniband/mlx5_1/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/mlx5_1/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/mlx5_1/ports/1/rate": "200 Gb/sec (4X HDR)\n",
            "/sys/class/infiniband/mlx5_1/ports/1/gids/0": "0000:0000:0000:0000:0000:ffff:c000:020b\n",
            "/sys/class/infiniband/mlx5_1/ports/1/gid_attrs/types/0": "RoCE v2\n",
            "/sys/class/infiniband/mlx5_1/ports/1/gid_attrs/ndevs/0": "eth1\n",
            "/sys/class/net/eth1/ecn/roce_np/enable/3": "1\n",
        }
        lister = lambda p: (
            ["mlx5_0", "mlx5_1"] if p == "/sys/class/infiniband"
            else ["1"] if p.endswith("/ports")
            else ["0"] if p.endswith(("/gids", "/ndevs"))
            else []
        )
        rep = fabric.probe_fabric(
            read_file_fn=lambda p: files.get(p),
            list_dir_fn=lister,
            run_fn=lambda cmd: (1, "", "permission denied"),
            env={},
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertEqual(rep["fabric_health"], "HEALTHY")

        # Benchmarking mlx5_0 (whose pfc_enabled & ecn_enabled are None) MUST NOT authorize!
        r0 = fabric.run_comm_bench(
            tool="nccl-allreduce",
            hca="mlx5_0",
            fabric_info=rep,
            run_fn=lambda argv: (0, self._EDGE + self._ROW, ""),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(r0["authorized_for_dossier"])
        self.assertIn("POLICY_VISIBILITY_UNAVAILABLE", r0["diagnostics"]["codes"])

        # Benchmarking mlx5_1 (which HAS verified ECN=1) DOES authorize!
        r1 = fabric.run_comm_bench(
            tool="nccl-allreduce",
            hca="mlx5_1",
            fabric_info=rep,
            run_fn=lambda argv: (0, self._EDGE + self._ROW, ""),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(r1["authorized_for_dossier"], r1)

        # Standalone policy_visibility_unavailable=True flag withholds authorization
        fab_flag = _healthy_fabric(["mlx5_0"])
        fab_flag["diagnostics"] = {
            "policy_visibility_unavailable": True,
            "codes": ["POLICY_VISIBILITY_UNAVAILABLE"],
        }
        rf = fabric.run_comm_bench(
            tool="nccl-allreduce",
            hca="mlx5_0",
            fabric_info=fab_flag,
            run_fn=lambda argv: (0, self._EDGE + self._ROW, ""),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(rf["authorized_for_dossier"])
        self.assertIn("POLICY_VISIBILITY_UNAVAILABLE", rf["diagnostics"]["codes"])


class TestPass4P04NcclWarnToolIsolationAndUnavailableWrong(unittest.TestCase):
    _IB = (
        "RDMA_Write_BW Test\n"
        "#bytes #iterations BW peak[MB/sec] BW average[MB/sec] MsgRate[Mpps]\n"
        "16777216 1000 23500 23000 0.0014\n"
    )
    _EDGE = "node-a:10:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0\n"
    _ROW_13 = "1024 256 float sum -1 15.10 0.07 0.07 0 14.85 0.07 0.07 0\n"

    def test_mixed_perftest_and_nccl_warn_rejected_both_orders(self) -> None:
        nccl_warn_frag = "NCCL WARN retry\n1024 256 float sum -1 15.10 0.07 0.07 0 14.85 0.07 0.07 1\n"
        fab = _healthy_fabric(["mlx5_0"])
        for mixed in (self._IB + nccl_warn_frag, nccl_warn_frag + self._IB):
            res = fabric.run_comm_bench(
                tool="ib-write-bw",
                perftest_log_text=mixed,
                fabric_info=fab,
                memlock_limit_fn=lambda: (-1, -1),
            )
            self.assertFalse(res["ok"])
            self.assertFalse(res["authorized_for_dossier"])
            self.assertIn("COMM_TOOL_MISMATCH", res["diagnostics"]["codes"])

    def test_na_wrong_column_never_collapses_to_zero(self) -> None:
        row_na = "1024 256 float sum -1 15.10 0.07 0.07 N/A 14.85 0.07 0.07 N/A\n"
        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=self._EDGE + row_na,
            fabric_info=_healthy_fabric(["mlx5_0"]),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("VERIFICATION_UNAVAILABLE", res["diagnostics"]["codes"])
        self.assertIsNone(res["points"][0]["wrong_count"])

    def test_headerless_nccl_table_rejects_mixed_13_and_9_col_rows(self) -> None:
        row_9 = "2048 512 float sum -1 20.10 0.10 0.10 0\n"
        res_bad = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=self._EDGE + self._ROW_13 + row_9,
            fabric_info=_healthy_fabric(["mlx5_0"]),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res_bad["ok"])
        self.assertFalse(res_bad["authorized_for_dossier"])
        self.assertIn("INVALID_BENCHMARK_ROW", res_bad["diagnostics"]["codes"])

        # Positive control: two consistent 13-col headerless rows authorize cleanly
        row_13_b = "2048 512 float sum -1 20.10 0.10 0.10 0 19.80 0.10 0.10 0\n"
        res_ok = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=self._EDGE + self._ROW_13 + row_13_b,
            fabric_info=_healthy_fabric(["mlx5_0"]),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertTrue(res_ok["authorized_for_dossier"])


class TestPass4P05UnitsNestedAliasesReversedHeaderAndMultiRail(unittest.TestCase):
    def test_nested_in_place_rate_alias_conflict_rejected(self) -> None:
        payload = json.dumps([
            {"bytes": 1024, "bw_gbs": 12.0, "in_place": {"bw_gbs": 12.0, "bw_gbps": 160.0}}
        ])
        res = fabric.run_comm_bench(
            tool="ib-write-bw",
            perftest_log_text=payload,
            fabric_info=_healthy_fabric(["mlx5_0"]),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("CONFLICTING_RATE_UNITS", res["diagnostics"]["codes"])

    def test_case_sensitive_GBps_vs_Gbps_and_unknown_unit_rejection(self) -> None:
        fab = _healthy_fabric(["mlx5_0"])
        # Uppercase GBps = Gigabytes/sec -> 35.5 and 32 exceed 25 GB/s ceiling!
        log_bytes = (
            "RDMA_Write_BW Test\n"
            "#bytes #iterations BW peak[GBps] BW average[GBps] MsgRate[Mpps]\n"
            "1024 1000 35.5 32.0 0.01\n"
        )
        res_b = fabric.run_comm_bench(
            tool="ib-write-bw",
            perftest_log_text=log_bytes,
            fabric_info=fab,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res_b["ok"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res_b["diagnostics"]["codes"])

        # Lowercase b (Gbps) = Gigabits/sec -> 160 Gbps = 20 GB/s <= 25 GB/s -> authorized!
        log_bits = (
            "RDMA_Write_BW Test\n"
            "#bytes #iterations BW peak[Gbps] BW average[Gbps] MsgRate[Mpps]\n"
            "1024 1000 160.0 160.0 0.01\n"
        )
        res_bits = fabric.run_comm_bench(
            tool="ib-write-bw",
            perftest_log_text=log_bits,
            fabric_info=fab,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(res_bits["ok"], res_bits)
        self.assertAlmostEqual(res_bits["points"][0]["busbw_gbs"], 20.0, places=3)

        # Unknown unit rejected rather than defaulted to MB/s
        log_unk = (
            "RDMA_Write_BW Test\n"
            "#bytes #iterations BW peak[FurlongsPerFortnight] BW average[FurlongsPerFortnight]\n"
            "1024 1000 10.0 10.0\n"
        )
        res_u = fabric.run_comm_bench(
            tool="ib-write-bw",
            perftest_log_text=log_unk,
            fabric_info=fab,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res_u["ok"])
        self.assertIn("INVALID_BENCHMARK_MEASUREMENT", res_u["diagnostics"]["codes"])

    def test_reversed_perftest_header_rejected(self) -> None:
        log_rev = (
            "RDMA_Write_BW Test\n"
            "#bytes #iterations BW average[GB/sec] BW peak[MB/sec]\n"
            "1024 1000 32.0 0.1\n"
        )
        res = fabric.run_comm_bench(
            tool="ib-write-bw",
            perftest_log_text=log_rev,
            fabric_info=_healthy_fabric(["mlx5_0"]),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("INVALID_BENCHMARK_MEASUREMENT", res["diagnostics"]["codes"])

    def test_offline_perftest_import_never_sums_multi_hca_ceiling(self) -> None:
        log_32 = (
            "RDMA_Write_BW Test\n"
            "#bytes #iterations BW peak[MB/sec] BW average[GB/sec] MsgRate[Mpps]\n"
            "16777216 1000 35500 32.0 0.0014\n"
        )
        res = fabric.run_comm_bench(
            tool="ib-write-bw",
            hca="mlx5_0,mlx5_1",
            perftest_log_text=log_32,
            fabric_info=_healthy_fabric(["mlx5_0", "mlx5_1"]),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("UNSUPPORTED_COMM_BENCH_OPTIONS", res["diagnostics"]["codes"])
        self.assertEqual(res["roofline"]["fabric_line_rate_gbs"], 25.0)


class TestPass4PolishItems(unittest.TestCase):
    def test_profiler_object_memory_model_and_explicit_discrete_flag(self) -> None:
        obj_only_mm = SimpleNamespace(memory_model="discrete")
        self.assertFalse(profiler.is_unified_memory_target(chip_profile=obj_only_mm, cc="12.1"))

        csv_text = (
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","k_disc","lts__d_sectors_fill_sysmem.sum","sector","2"\n'
            '"0","k_disc","lts__t_sectors_op_write.sum","sector","1"\n'
        )
        out = profiler.parse_ncu_csv(csv_text, arch="sm_86", unified_memory=False)
        km = out["kernels"][0]
        self.assertEqual(km["memory_counter_source"], "dram")
        self.assertIsNone(km["dram_bytes"])
        self.assertEqual(km["l2_write_bytes"], 32)

    def test_analyzer_validates_primary_ptx_target_even_with_sidecar_ptx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p120 = tmp / "120a.ptx"
            p120.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry B() { ret; }\n", encoding="utf-8")
            p86 = tmp / "86.ptx"
            p86.write_text(".version 8.0\n.target sm_86\n.address_size 64\n.visible .entry B() { ret; }\n", encoding="utf-8")
            res = analyze_file(p120, arch="sm_86", ptx_file=p86, ptxas_path="/absent", cuobjdump_path="/absent")
            self.assertFalse(res["ok"])
            self.assertIn("Primary PTX target mismatch", res["error"])

    def test_server_with_peer_rejected_and_fleet_conflicting_port_rejected(self) -> None:
        res = fabric.run_comm_bench(
            tool="ib-write-bw",
            role="server",
            peer="192.0.2.10",
            run_fn=lambda argv: (0, "", ""),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res["ok"])
        self.assertIn("UNSUPPORTED_COMM_BENCH_OPTIONS", res["diagnostics"]["codes"])

        with self.assertRaises(ValueError):
            fleet._build_comm_bench_node_args(
                ["a", "b"],
                {"a": {"host": "a.example"}, "b": {"host": "b.example"}},
                ["--tool", "ib-write-bw", "--port", "4321"],
                port=1234,
            )

    def test_comm_analyzer_requires_post_gap_evidence_not_unrelated_max_delay(self) -> None:
        diags = comm_analyzer._detect_comm_opt_diagnostics([
            {
                "rank": "rank0",
                "gaps_over_20ms_count": 1,
                "max_inter_collective_gap_ms": 25.0,
                "max_launch_delay_us": 500.0,
            }
        ])
        self.assertFalse(any(d["code"] == "PROXY_WAKEUP_GAP_SUSPECTED" for d in diags))


if __name__ == "__main__":
    unittest.main()
