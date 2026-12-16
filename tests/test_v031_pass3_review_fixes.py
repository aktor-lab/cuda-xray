"""Pass-3 universal offline regression tests for v0.3.1 review fixes (P0 #1-#5 and P1 #6-#12).

100% CPU-only and deterministic (no GPU, no network, no external nvcc required).
"""
from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cuda_xray import arch_check, comm_analyzer, diff_tester, dossier, fabric, fleet, gpu_guard, profiler
from cuda_xray.analyzer import analyze_file


def _host_isa() -> str:
    return arch_check.normalize_host_isa(platform.machine()) or "x86_64"


def _make_minimal_elf(e_machine: int) -> bytes:
    """Create a minimal 64-byte little-endian 64-bit ELF header for the given e_machine."""
    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    return e_ident + struct.pack("<HHIQQQIHHHHHH", 2, e_machine, 1, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0)


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "cuda_xray.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


class TestP01AndP18DiffTestPreExecAndCounts(unittest.TestCase):
    def _base_spec(self, *, baseline_fields: dict, candidate_fields: dict, target_arch: str = "sm_120a") -> dict:
        b = {"label": "baseline", **baseline_fields}
        c = {"label": "candidate", **candidate_fields}
        return {
            "schema": "cuda-xray-diff-spec/1",
            "function_name": "vec_add",
            "device": {
                "sm_arch": target_arch,
                "device_index": 0,
                "device_uuid": "GPU-11111111-1111-1111-1111-111111111111",
            },
            "tolerance": {"rtol": 1e-5, "atol": 1e-6, "dtype": "f32"},
            "inputs": [{"name": "a", "dtype": "f32", "elements": "M*N"}],
            "output_elements": "M*N",
            "cases": [{"id": "case0", "shape": {"M": 8, "N": 8}, "seed": 1, "dtype": "f32"}],
            "variants": [b, c],
        }

    def test_sm86_ptx_against_sm120_blocked_pre_exec_zero_runner_launches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ptx_bad = tmp / "cand.ptx"
            ptx_bad.write_text(".version 8.0\n.target sm_86\n.address_size 64\n.visible .entry vec_add() { ret; }\n", encoding="utf-8")
            ptx_ok = tmp / "base.ptx"
            ptx_ok.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry vec_add() { ret; }\n", encoding="utf-8")
            spec = self._base_spec(
                baseline_fields={"binary": str(ptx_ok), "diff_cmd": [sys.executable, "-c", "print('ran')"]},
                candidate_fields={"binary": str(ptx_bad), "diff_cmd": [sys.executable, "-c", "print('ran')"]},
                target_arch="sm_120",
            )
            calls: list[str] = []

            def _spy_exec(label: str, cmd_spec, case_dir: Path, case_spec: dict, canary_bytes: int):
                calls.append(label)
                raise AssertionError("Runner must never execute when pre-exec compatibility fails")

            res = diff_tester.run_diff_test(spec, exec_fn=_spy_exec)
            self.assertFalse(res["ok"])
            self.assertTrue(res["pre_exec_blocked"])
            self.assertEqual(calls, [])
            self.assertEqual(res["cases_attempted"], 0)
            self.assertEqual(res["cases_executed"], 0)
            self.assertEqual(res["cases_total"], 0)
            self.assertEqual(res["cases_passed"], 0)
            self.assertIsNone(res["observed_host_isa"])
            self.assertEqual(res["cases_tested"], [])

    def test_foreign_elf_via_cubin_alias_blocked_pre_exec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_ptx = tmp / "base.ptx"
            base_ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry vec_add() { ret; }\n", encoding="utf-8")
            foreign_machine = 183 if _host_isa() == "x86_64" else 62
            foreign_elf = tmp / "foreign.cubin"
            foreign_elf.write_bytes(_make_minimal_elf(foreign_machine))
            spec = self._base_spec(
                baseline_fields={"binary": str(base_ptx), "diff_cmd": [sys.executable, "-c", "pass"]},
                candidate_fields={"cubin": str(foreign_elf), "diff_cmd": [sys.executable, "-c", "pass"]},
            )
            with mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must not be called")):
                res = diff_tester.run_diff_test(spec)
            self.assertFalse(res["ok"])
            self.assertTrue(res["pre_exec_blocked"])
            self.assertEqual(res["bug_category"], "HOST_ISA_MISMATCH")
            self.assertEqual(res["cases_total"], 0)
            self.assertEqual(res["cases_passed"], 0)

    def test_conflicting_toolchain_sm_arch_blocked_pre_exec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ok_ptx = tmp / "ok.ptx"
            ok_ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry vec_add() { ret; }\n", encoding="utf-8")
            spec = self._base_spec(
                baseline_fields={"binary": str(ok_ptx), "diff_cmd": [sys.executable, "-c", "pass"]},
                candidate_fields={"binary": str(ok_ptx), "diff_cmd": [sys.executable, "-c", "pass"]},
                target_arch="sm_120a",
            )
            spec["toolchain"] = {"sm_arch": "sm_86"}
            with mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must not be called")):
                res = diff_tester.run_diff_test(spec)
            self.assertFalse(res["ok"])
            self.assertTrue(res["pre_exec_blocked"])
            self.assertEqual(res["bug_category"], "ARCH_COMPAT_BLOCKED")

    def test_missing_candidate_diff_cmd_blocks_before_baseline_executes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ok_ptx = tmp / "ok.ptx"
            ok_ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry vec_add() { ret; }\n", encoding="utf-8")
            marker = tmp / "baseline_ran.flag"
            spec = self._base_spec(
                baseline_fields={"binary": str(ok_ptx), "diff_cmd": [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"]},
                candidate_fields={"binary": str(ok_ptx)},  # missing diff_cmd!
            )
            res = diff_tester.run_diff_test(spec)
            self.assertFalse(res["ok"])
            self.assertTrue(res["pre_exec_blocked"])
            self.assertEqual(res["bug_category"], "MISSING_DIFF_CMD")
            self.assertFalse(marker.exists(), "Baseline must NEVER run when candidate diff_cmd is missing")
            self.assertEqual(res["cases_attempted"], 0)
            self.assertEqual(res["cases_executed"], 0)

    def test_bare_executable_path_resolution_matches_posix_path_not_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cwd_dir = tmp / "cwd"
            bin_dir = tmp / "bin"
            cwd_dir.mkdir()
            bin_dir.mkdir()
            foreign_machine = 183 if _host_isa() == "x86_64" else 62
            cwd_tool = cwd_dir / "my_diff_tool"
            cwd_tool.write_bytes(_make_minimal_elf(foreign_machine))
            cwd_tool.chmod(0o755)
            path_tool = bin_dir / "my_diff_tool"
            path_tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            path_tool.chmod(0o755)

            old_cwd = os.getcwd()
            old_path = os.environ.get("PATH", "")
            try:
                os.chdir(cwd_dir)
                os.environ["PATH"] = f"{bin_dir}:{old_path}"
                resolved = diff_tester.resolve_argv0_executable("my_diff_tool")
                self.assertEqual(resolved, path_tool.resolve())
                resolved_rel = diff_tester.resolve_argv0_executable("./my_diff_tool")
                self.assertEqual(resolved_rel, cwd_tool.resolve())
            finally:
                os.chdir(old_cwd)
                os.environ["PATH"] = old_path

    def test_valid_mixed_image_minor_mismatch_warn_not_falsely_blocked(self) -> None:
        fake_check = {
            "ok": True,
            "findings": [
                {"code": "CUBIN_MINOR_MISMATCH_RECOMPILE", "severity": "WARN", "message": "PTX fallback covers entry"},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            art = tmp / "mixed.cubin"
            art.write_bytes(_make_minimal_elf(62 if _host_isa() == "x86_64" else 183))
            with mock.patch("cuda_xray.diff_tester.check_arch_portability", return_value=fake_check):
                errs = diff_tester._check_artifact_portability_errors(
                    art,
                    sm_arch="sm_121",
                    target_host_isa=_host_isa(),
                    function_name="vec_add",
                    is_device_artifact=True,
                )
            self.assertEqual(errs, [])

    def test_cli_diff_test_pre_exec_rejection_reports_zero_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_ptx = tmp / "base.ptx"
            base_ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry vec_add() { ret; }\n", encoding="utf-8")
            foreign_machine = 183 if _host_isa() == "x86_64" else 62
            foreign_elf = tmp / "foreign.cubin"
            foreign_elf.write_bytes(_make_minimal_elf(foreign_machine))
            spec_p = tmp / "spec.json"
            out_p = tmp / "out.json"
            spec_p.write_text(
                json.dumps(
                    self._base_spec(
                        baseline_fields={"binary": str(base_ptx), "diff_cmd": [sys.executable, "-c", "pass"]},
                        candidate_fields={"cubin": str(foreign_elf), "diff_cmd": [sys.executable, "-c", "pass"]},
                    )
                ),
                encoding="utf-8",
            )
            rc, out, err = _run_cli(["diff-test", "--spec", str(spec_p), "--out", str(out_p)])
            self.assertEqual(rc, 2, err)
            summary = json.loads(out)
            self.assertFalse(summary["ok"])
            self.assertEqual(summary["cases_attempted"], 0)
            self.assertEqual(summary["cases_executed"], 0)
            self.assertEqual(summary["cases_total"], 0)
            self.assertEqual(summary["cases_passed"], 0)


class TestP02UnifiedBoundedGuiExemption(unittest.TestCase):
    def _fake_smi(self, apps_stdout: str):
        gpu_stdout = "0, NVIDIA GeForce RTX 5090, GPU-11111111-1111-1111-1111-111111111111, 2, 420, 32607\n"

        def _fake(cmd, **kw):
            joined = " ".join(cmd)
            if "--query-compute-apps" in joined:
                return subprocess.CompletedProcess(cmd, 0, stdout=apps_stdout, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=gpu_stdout, stderr="")

        return _fake

    def test_ignore_pattern_never_overrides_compute_process(self) -> None:
        apps = "4001, /usr/bin/python3, 300\n"
        with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"):
            res = gpu_guard.check_gpu_status(
                strict_inventory=True,
                allow_gui_procs=True,
                ignore_process_patterns=["python"],
                run_fn=self._fake_smi(apps),
                proc_cmdline_fn=lambda pid: "/usr/bin/python3 train.py",
            )
        self.assertFalse(res["safe_to_benchmark"])
        self.assertTrue(any("ACTIVE_COMPUTE_PROCESSES_DETECTED" in r for r in res["reasons"]), res["reasons"])
        self.assertEqual(res["ignored_gui_procs"], [])

    def test_allow_gui_and_ignore_pattern_still_enforce_vram_cap(self) -> None:
        apps = "4002, /usr/lib/chromium/chromium, 2300\n"
        with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"):
            res = gpu_guard.check_gpu_status(
                strict_inventory=True,
                allow_gui_procs=True,
                ignore_process_patterns=["chromium"],
                max_gui_proc_mib=2048.0,
                run_fn=self._fake_smi(apps),
                proc_cmdline_fn=lambda pid: "/usr/lib/chromium/chromium --type=gpu-process",
            )
        self.assertFalse(res["safe_to_benchmark"])
        self.assertTrue(any("DESKTOP_GUI_PROCESSES_DETECTED" in r for r in res["reasons"]), res["reasons"])
        self.assertEqual(res["ignored_gui_procs"], [])

    def test_missing_or_negative_vram_never_admitted_even_non_strict(self) -> None:
        self.assertFalse(gpu_guard.is_known_gui_process("/usr/lib/xorg/Xorg", used_memory_mib=None))
        self.assertFalse(gpu_guard.is_known_gui_process("/usr/lib/xorg/Xorg", used_memory_mib=-1.0))
        apps = "4003, /usr/lib/xorg/Xorg, [N/A]\n"
        with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"):
            res = gpu_guard.check_gpu_status(
                strict_inventory=False,
                allow_gui_procs=True,
                ignore_process_patterns=["xorg"],
                run_fn=self._fake_smi(apps),
                proc_cmdline_fn=lambda pid: "/usr/lib/xorg/Xorg",
            )
        self.assertFalse(res["safe_to_benchmark"])
        self.assertEqual(res["ignored_gui_procs"], [])


class TestP03FabricAuthorizationAffirmativeHealth(unittest.TestCase):
    _GOOD_NCCL_LOG = (
        "node-a:10:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0\n"
        "#                                                              out-of-place                       in-place          \n"
        "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong\n"
        "#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)       \n"
        "     1048576        262144     float     sum      -1    100.0   10.49   10.49      0    100.0   10.49   10.49      0\n"
        "     4194304       1048576     float     sum      -1    350.0   11.98   11.98      0    350.0   11.98   11.98      0\n"
    )

    def test_down_hca_only_fabric_info_never_authorizes_dossier(self) -> None:
        bad_fabric = {"hcas": [{"name": "roce0", "state": "DOWN", "theoretical_line_rate_gbs": 25.0}]}
        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=self._GOOD_NCCL_LOG,
            fabric_info=bad_fabric,
            counter_before={"port_xmit_data": 0, "port_rcv_data": 0},
            counter_after={"port_xmit_data": 100000, "port_rcv_data": 100000},
        )
        self.assertFalse(res["authorized_for_dossier"])
        self.assertTrue(res["diagnostics"]["codes"], res["diagnostics"])

    def test_missing_ok_and_fabric_health_never_authorizes_dossier(self) -> None:
        incomplete_fabric = {
            "schema": fabric.FABRIC_SCHEMA,
            "hcas": [{"name": "roce0", "state": "ACTIVE", "theoretical_line_rate_gbs": 25.0}],
        }
        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=self._GOOD_NCCL_LOG,
            fabric_info=incomplete_fabric,
            counter_before={"port_xmit_data": 0, "port_rcv_data": 0},
            counter_after={"port_xmit_data": 100000, "port_rcv_data": 100000},
        )
        self.assertFalse(res["authorized_for_dossier"])

    def test_rx_out_of_buffer_marks_degraded_and_unprivileged_policy_withholds_auth(self) -> None:
        files_err = {
            "/sys/class/infiniband/roce0/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/roce0/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/roce0/ports/1/rate": "200 Gb/sec (4X HDR)\n",
            "/sys/class/infiniband/roce0/ports/1/hw_counters/rx_out_of_buffer": "42\n",
            "/sys/class/infiniband/roce0/ports/1/gid_attrs/ndevs/0": "eth0\n",
            "/sys/class/net/eth0/ecn/roce_np/enable/3": "1\n",
        }
        lister = lambda p: (
            ["roce0"] if p == "/sys/class/infiniband"
            else ["1"] if p.endswith("/ports")
            else ["0"] if p.endswith("/ndevs")
            else ["rx_out_of_buffer"] if p.endswith("/hw_counters")
            else []
        )
        res_err = fabric.probe_fabric(
            read_file_fn=lambda p: files_err.get(p),
            list_dir_fn=lister,
            run_fn=lambda cmd: (1, "", "unavail"),
            env={},
        )
        self.assertEqual(res_err["fabric_health"], "DEGRADED")
        self.assertTrue(res_err["diagnostics"]["hard_link_failures"])
        self.assertTrue(res_err["diagnostics"]["cumulative_error_counters"])

        files_unpriv = {
            "/sys/class/infiniband/roce0/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/roce0/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/roce0/ports/1/rate": "200 Gb/sec (4X HDR)\n",
            "/sys/class/infiniband/roce0/ports/1/gid_attrs/ndevs/0": "eth0\n",
        }
        res_unpriv = fabric.probe_fabric(
            read_file_fn=lambda p: files_unpriv.get(p),
            list_dir_fn=lister,
            run_fn=lambda cmd: (1, "", "permission denied"),
            env={},
        )
        self.assertEqual(res_unpriv["fabric_health"], "HEALTHY")
        self.assertEqual(res_unpriv["diagnostics"]["hard_link_failures"], [])
        self.assertTrue(res_unpriv["diagnostics"]["policy_visibility_unavailable"])
        self.assertIn("POLICY_VISIBILITY_UNAVAILABLE", res_unpriv["diagnostics"]["codes"])

        cb = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=self._GOOD_NCCL_LOG,
            fabric_info=res_unpriv,
            counter_before={"port_xmit_data": 0, "port_rcv_data": 0},
            counter_after={"port_xmit_data": 100000, "port_rcv_data": 100000},
        )
        self.assertFalse(cb["authorized_for_dossier"])
        self.assertIn("POLICY_VISIBILITY_UNAVAILABLE", cb["diagnostics"]["codes"])


class TestP04StrictNcclParserReassemblyAndBoundaries(unittest.TestCase):
    _HDR = (
        "node-a:10:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0\n"
        "#                                                              out-of-place                       in-place          \n"
        "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong\n"
        "#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)       \n"
    )

    def test_bad_wrong_token_rejected_not_coerced_to_zero(self) -> None:
        log = self._HDR + (
            "     1048576        262144     float     sum      -1    100.0   10.49   10.49    bad    100.0   10.49   10.49      0\n"
        )
        res = fabric.run_comm_bench(tool="nccl-allreduce", nccl_log_text=log)
        self.assertFalse(res["ok"])
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("INVALID_BENCHMARK_ROW", res["diagnostics"]["codes"])

    def test_truncated_row_alongside_valid_row_rejected_and_wrong_flagged(self) -> None:
        log = self._HDR + (
            "     1048576        262144     float     sum      -1    100.0   10.49   10.49      0    100.0   10.49   10.49      0\n"
            "     4194304       1048576     float     sum      -1    350.0   11.98   11.98      1\n"
        )
        res = fabric.run_comm_bench(tool="nccl-allreduce", nccl_log_text=log)
        self.assertFalse(res["ok"])
        self.assertIn("INVALID_BENCHMARK_ROW", res["diagnostics"]["codes"])
        self.assertIn("COLLECTIVE_VERIFICATION_WRONG", res["diagnostics"]["codes"])

    def test_standalone_diag_between_split_fragments_and_glued_prefixes(self) -> None:
        log = self._HDR + (
            "     1048576        262144     floatnode-a:100:100 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [receive] via NET/IB/0\n"
            "     sum      -1    100.0   10.49   10.49      0    100.0   10.49   10.49      0\n"
            "     4194304       1048576     float     sum      -1\n"
            "node-a:100:100 [0] NCCL WARN standalone diag between newline fragments\n"
            "    350.0   11.98   15.10node-a:10:10 [0] NCCL INFO inline glued number\n"
            "      0    350.0   11.98   15.10      0\n"
        )
        pts = fabric.parse_nccl_tests_output(log)
        self.assertEqual(len(pts), 2)
        self.assertEqual(pts[0]["dtype"], "float")
        self.assertAlmostEqual(pts[1]["busbw_gbs"], 15.10, places=2)
        self.assertAlmostEqual(pts[1]["out_of_place"]["busbw_gbs"], 15.10, places=2)

    def test_net_ibunknown_rejected_and_mixed_tool_families_both_orders(self) -> None:
        t = fabric.parse_nccl_debug_transport(
            "node-a:10:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IBUnknown/0\n"
        )
        self.assertEqual(t["transport_status"], "unknown")

        mixed_a = (
            " RDMA_Write_BW Test\n"
            " #bytes     #iterations    BW peak[MB/sec]    BW average[MB/sec]   MsgRate[Mpps]\n"
            " 1048576    1000           12000.0            11500.0              0.01\n"
            "node-a:10:10 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] via NET/IB/0\n"
            "#       size         count      type   redop    root     time   algbw   busbw #wrong\n"
        )
        mixed_b = (
            "node-a:10:10 [0] NCCL INFO Channel 00 : 0[0] -> 1[0] via NET/IB/0\n"
            "#       size         count      type   redop    root     time   algbw   busbw #wrong\n"
            " RDMA_Write_BW Test\n"
        )
        for txt in (mixed_a, mixed_b):
            res = fabric.run_comm_bench(tool="ib-write-bw", perftest_log_text=txt)
            self.assertFalse(res["ok"])
            self.assertTrue(
                "COMM_TOOL_MISMATCH" in res["diagnostics"]["codes"]
                or "CONFLICTING_TOOL_FAMILIES" in res["diagnostics"]["codes"],
                res["diagnostics"]["codes"],
            )


class TestP05PerColumnUnitsAndConflictingJsonRates(unittest.TestCase):
    def test_mixed_unit_perftest_headers_parsed_independently(self) -> None:
        log = (
            " RDMA_Write_BW Test\n"
            " #bytes     #iterations    BW peak[MB/sec]    BW average[GB/sec]   MsgRate[Mpps]\n"
            " 1048576    1000           23500.0            32.0                 0.01\n"
        )
        pts = fabric.parse_rdma_perftest_output(log)
        self.assertEqual(len(pts), 1)
        self.assertAlmostEqual(pts[0]["bw_peak_gbs"], 23.5, places=3)
        self.assertAlmostEqual(pts[0]["busbw_gbs"], 32.0, places=3)

        healthy_fab = {
            "schema": fabric.FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "diagnostics": {"hard_link_failures": [], "policy_visibility_warnings": []},
            "hcas": [{"name": "roce0", "state": "ACTIVE", "theoretical_line_rate_gbs": 25.0}],
        }
        res = fabric.run_comm_bench(tool="ib-write-bw", perftest_log_text=log, fabric_info=healthy_fab)
        self.assertFalse(res["ok"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res["diagnostics"]["codes"])

    def test_conflicting_json_rate_aliases_rejected(self) -> None:
        payload = json.dumps([{"bytes": 1024, "bw_gbs": 12.0, "bw_gbps": 160.0}])
        res = fabric.run_comm_bench(tool="ib-write-bw", perftest_log_text=payload)
        self.assertFalse(res["ok"])
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("CONFLICTING_RATE_UNITS", res["diagnostics"]["codes"])


class TestP16NcuUnitsAndCoherentMemoryEvidence(unittest.TestCase):
    def test_explicit_discrete_chip_profile_overrides_cc_12_1(self) -> None:
        fake_disc = SimpleNamespace(chip_id="custom_disc", unified_memory=False, memory_model="discrete")
        self.assertFalse(profiler.is_unified_memory_target(chip_profile=fake_disc, cc="12.1", arch="sm_121"))

    def test_ksector_msector_scaling_and_unknown_unit_warning(self) -> None:
        csv_text = (
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","k_uni","lts__d_sectors_fill_sysmem.sum","Ksector","1000"\n'
            '"0","k_uni","lts__t_sectors_op_write.sum","Msector","1"\n'
            '"0","k_uni","lts__t_sectors_evict_first.sum","weird_unit","50"\n'
        )
        out = profiler.parse_ncu_csv(csv_text, unified_memory=True)
        km = out["kernels"][0]
        self.assertEqual(km["memory_counter_source"], "lts_sysmem")
        self.assertEqual(km["hbm_or_dram_bytes_read"], 1_000_000 * 32)
        self.assertEqual(km["l2_write_bytes"], 1_000_000 * 32)
        self.assertTrue(any("weird_unit" in w for w in out["warnings"]))

    def test_discrete_dram_and_lts_write_do_not_switch_to_lts_sysmem(self) -> None:
        csv_text = (
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","k_disc","dram__bytes.sum","Mbyte","64"\n'
            '"0","k_disc","dram__bytes_read.sum","Mbyte","40"\n'
            '"0","k_disc","dram__bytes_write.sum","Mbyte","24"\n'
            '"0","k_disc","lts__t_sectors_op_write.sum","sector","100000"\n'
        )
        out = profiler.parse_ncu_csv(csv_text, unified_memory=False)
        km = out["kernels"][0]
        self.assertEqual(km["memory_counter_source"], "dram")
        self.assertEqual(km["dram_bytes"], 64_000_000)
        self.assertEqual(km["dram_read_bytes"], 40_000_000)
        self.assertEqual(km["dram_write_bytes"], 24_000_000)
        self.assertEqual(km["l2_write_bytes"], 100_000 * 32)


class TestP17AnalyzerTargetConsistencyAndDynamicAdvisories(unittest.TestCase):
    def test_cu_with_mismatched_sidecar_ptx_fails_closed_even_without_nvcc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cu = tmp / "empty.cu"
            cu.write_text("__global__ void k() {}\n", encoding="utf-8")
            ptx = tmp / "a.ptx"
            ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry k() { ret; }\n", encoding="utf-8")
            res = analyze_file(cu, arch="sm_86", ptx_file=ptx, nvcc_path="/nonexistent/nvcc")
            self.assertFalse(res["ok"])
            self.assertIn("Sidecar PTX target mismatch", res["error"])

            res_ok = analyze_file(cu, arch="sm_120a", ptx_file=ptx, nvcc_path="/nonexistent/nvcc")
            self.assertTrue(res_ok["ok"], res_ok)
            self.assertEqual(res_ok["artifact_provenance"], "unverified_sidecar")

    def test_chip_derives_arch_and_rejects_contradictory_chip_arch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ptx86 = tmp / "k86.ptx"
            ptx86.write_text(".version 8.0\n.target sm_86\n.address_size 64\n.visible .entry k() { ret; }\n", encoding="utf-8")
            res = analyze_file(ptx86, chip="rtx_3090", ptxas_path="/nonexistent/ptxas", cuobjdump_path="/nonexistent/cuobjdump")
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["arch"], "sm_86")
            self.assertEqual(res["chip"], "rtx_3090")

            with self.assertRaises(ValueError):
                analyze_file(ptx86, chip="rtx_3090", arch="sm_120", ptxas_path="/nonexistent/ptxas")

            rc, out, err = _run_cli(["analyze", str(ptx86), "--chip", "rtx_3090", "--arch", "sm_120"])
            self.assertEqual(rc, 2)
            payload = json.loads(err or out)
            self.assertFalse(payload["ok"])

    def test_dossier_advisories_use_dynamic_catalog_and_generic_buffer_terms(self) -> None:
        adv_text = dossier.ARCH_STALL_MENUS["sm_121"]["long_scoreboard"]
        self.assertNotIn("24 MiB", adv_text)
        self.assertNotIn("273 GB/s", adv_text)
        self.assertNotIn("prefill", adv_text.lower())
        self.assertNotIn("48 SMs", dossier.ARCH_STALL_MENUS["sm_121"]["sm_underfill"])

        custom_sku = SimpleNamespace(l2_cache_mib=16.0, sm_count=32, peak_dram_bw_gbs=320.0, unified_memory=True)
        advs = dossier.build_sku_roofline_advisories("sm_121", chip_prof=custom_sku)
        evict_adv = next(a for a in advs if a["code"] == "SMALL_L2_EVICT_FIRST_ADVISORY")
        self.assertEqual(evict_adv["l2_cache_mib"], 16.0)
        self.assertEqual(evict_adv["sm_count"], 32)
        self.assertIn("16 MiB L2", evict_adv["message"])
        self.assertNotIn("prefill", evict_adv["message"].lower())


class TestP19MultiHcaControlsAndPhysicalGrouping(unittest.TestCase):
    def test_unsupported_comm_bench_combinations_rejected(self) -> None:
        res1 = fabric.run_comm_bench(tool="ib-write-bw", hca="roce0,roce1", role="server")
        self.assertFalse(res1["ok"])
        self.assertIn("UNSUPPORTED_COMM_BENCH_OPTIONS", res1["diagnostics"]["codes"])

        res2 = fabric.run_comm_bench(tool="nccl-allreduce", role="server", peer="192.0.2.10", port=18515)
        self.assertFalse(res2["ok"])
        self.assertIn("UNSUPPORTED_COMM_BENCH_OPTIONS", res2["diagnostics"]["codes"])

    def test_fleet_rejects_contradictory_shared_role_across_nodes(self) -> None:
        with self.assertRaises(ValueError):
            fleet._build_comm_bench_node_args(
                ["node_a", "node_b"],
                {"node_a": {}, "node_b": {}},
                ["--tool", "ib-write-bw", "--role", "server"],
            )

    def test_hca_filter_mismatch_nccl_ib_hca_prefix_and_hardware_port_id_grouping(self) -> None:
        files = {
            "/sys/class/infiniband/rocep1s0f0/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/rate": "200 Gb/sec (4X HDR)\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/phys_port_id": "111111111111\n",
            "/sys/class/infiniband/rocep1s0f0/board_id": "BOARD_A\n",
            "/sys/class/infiniband/roceP2p1s0f0/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/roceP2p1s0f0/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/roceP2p1s0f0/ports/1/rate": "200 Gb/sec (4X HDR)\n",
            "/sys/class/infiniband/roceP2p1s0f0/ports/1/phys_port_id": "222222222222\n",
            "/sys/class/infiniband/roceP2p1s0f0/board_id": "BOARD_B\n",
        }
        lister = lambda p: ["rocep1s0f0", "roceP2p1s0f0"] if p == "/sys/class/infiniband" else (["1"] if p.endswith("/ports") else [])

        res = fabric.probe_fabric(
            read_file_fn=lambda p: files.get(p),
            list_dir_fn=lister,
            run_fn=lambda cmd: (1, "", ""),
            env={"NCCL_IB_HCA": "roce"},
        )
        self.assertEqual(res["shared_physical_port_groups"], [])
        self.assertEqual(len(res["hcas"]), 2)

        res_miss = fabric.probe_fabric(
            hca_filter="rocep1s0f0,roce_missing",
            read_file_fn=lambda p: files.get(p),
            list_dir_fn=lister,
            run_fn=lambda cmd: (1, "", ""),
            env={},
        )
        self.assertEqual(res_miss["missing_requested_hcas"], ["roce_missing"])
        self.assertIn("HCA_FILTER_MISMATCH", res_miss["diagnostics"]["codes"])

        is_excl, rules = fabric._parse_nccl_hca_filter_list("^roceP2p1s0f0")
        self.assertTrue(is_excl)
        matched = [h for h in ["rocep1s0f0", "roceP2p1s0f0"] if not fabric._nccl_hca_matches(h, rules)]
        self.assertEqual(matched, ["rocep1s0f0"])


class TestP110PlatformAndLimitBoundaries(unittest.TestCase):
    def test_non_cx7_prepost_is_warn_not_degraded(self) -> None:
        files = {
            "/sys/class/infiniband/roce0/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/roce0/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/roce0/ports/1/rate": "200 Gb/sec (4X HDR)\n",
            "/sys/class/infiniband/roce0/hca_type": "MT4125\n",
            "/sys/class/infiniband/roce0/ports/1/gid_attrs/ndevs/0": "eth0\n",
            "/sys/class/net/eth0/ecn/roce_np/enable/3": "1\n",
        }
        lister = lambda p: (
            ["roce0"] if p == "/sys/class/infiniband"
            else ["1"] if p.endswith("/ports")
            else ["0"] if p.endswith("/ndevs")
            else ["rx_out_of_buffer"] if p.endswith("/hw_counters")
            else []
        )
        res = fabric.probe_fabric(
            read_file_fn=lambda p: files.get(p),
            list_dir_fn=lister,
            run_fn=lambda cmd: (1, "", ""),
            env={"NCCL_IB_PREPOST_RECEIVE_WORK_REQUESTS": "1"},
        )
        self.assertEqual(res["fabric_health"], "HEALTHY")
        haz = [w for w in res["preflight_advisories"] if w.get("code") == "CX7_PREPOST_WORK_REQUEST_HAZARD"]
        self.assertEqual(len(haz), 1)
        self.assertEqual(haz[0]["severity"], "WARN")

    def test_memlock_source_labels_capture_host_vs_local(self) -> None:
        fab = {
            "schema": fabric.FABRIC_SCHEMA,
            "ok": True,
            "fabric_health": "HEALTHY",
            "diagnostics": {"hard_link_failures": [], "policy_visibility_warnings": []},
            "hcas": [{"name": "roce0", "state": "ACTIVE", "theoretical_line_rate_gbs": 25.0}],
            "memlock_soft_bytes": 134217728,
            "memlock_hard_bytes": 134217728,
            "memlock_unlimited": False,
        }
        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            nccl_log_text=TestP03FabricAuthorizationAffirmativeHealth._GOOD_NCCL_LOG,
            fabric_info=fab,
            counter_before={"port_xmit_data": 0, "port_rcv_data": 0},
            counter_after={"port_xmit_data": 100000, "port_rcv_data": 100000},
        )
        self.assertEqual(res["memlock_source"], "capture_host")
        self.assertEqual(res["memlock_soft_bytes"], 134217728)

    def test_unrounded_order13_ratio_4k_page_and_x86_rtc_boundaries(self) -> None:
        d_below = arch_check.inspect_host_uma_diagnostics(
            page_size_fn=lambda: 65536,
            read_file_fn=lambda p: "Node 0, zone Normal 8193 0 0 0 0 0 0 0 0 0 0 0 0 1\n" if p == "/proc/buddyinfo" else None,
            host_isa="x86_64",
            adjtimex_status=0,
        )
        codes_below = {w["code"] for w in d_below["findings"]}
        self.assertIn("O13_FRAGMENTATION_WARNING", codes_below)
        self.assertNotIn("RTC_SYSTOHC_EC_MAILBOX_RISK", codes_below)

        d_exact = arch_check.inspect_host_uma_diagnostics(
            page_size_fn=lambda: 65536,
            read_file_fn=lambda p: "Node 0, zone Normal 8192 0 0 0 0 0 0 0 0 0 0 0 0 1\n" if p == "/proc/buddyinfo" else None,
            host_isa="x86_64",
        )
        self.assertNotIn("O13_FRAGMENTATION_WARNING", {w["code"] for w in d_exact["findings"]})

        d_4k = arch_check.inspect_host_uma_diagnostics(
            page_size_fn=lambda: 4096,
            read_file_fn=lambda p: "1\n" if p == "/sys/module/nvidia_uvm/parameters/uvm_pack_sysmem_leaf_tables" else None,
            env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            host_isa="x86_64",
        )
        self.assertNotIn("UVM_LEAF_PACKING_EXPANDABLE_SEGMENTS_WARNING", {w["code"] for w in d_4k["findings"]})


class TestP111SameRankProxyWakeupCorrelation(unittest.TestCase):
    def test_cross_rank_split_does_not_trigger_proxy_wakeup_gap(self) -> None:
        diags = comm_analyzer._detect_comm_opt_diagnostics([
            {
                "rank": "rank0",
                "gaps_over_20ms_count": 1,
                "max_inter_collective_gap_ms": 25.0,
                "tiny_collective_count": 3,
                "tiny_collective_bytes_known_count": 3,
                "collective_count": 3,
            },
            {
                "rank": "rank1",
                "max_launch_delay_us": 500.0,
            },
        ])
        codes = [d["code"] for d in diags]
        self.assertIn("TINY_COLLECTIVE_FUSION_OPPORTUNITY", codes)
        self.assertNotIn("PROXY_WAKEUP_GAP_SUSPECTED", codes)

    def test_same_rank_gap_and_post_gap_delay_triggers_proxy_wakeup(self) -> None:
        diags = comm_analyzer._detect_comm_opt_diagnostics([
            {
                "rank": "rank0",
                "gaps_over_20ms_count": 1,
                "max_inter_collective_gap_ms": 28.5,
                "max_post_gap_launch_delay_us": 420.0,
                "collective_count": 4,
            },
            {
                "rank": "rank1",
                "gaps_over_20ms_count": 0,
                "max_launch_delay_us": 20.0,
                "collective_count": 4,
            },
        ])
        pw = [d for d in diags if d["code"] == "PROXY_WAKEUP_GAP_SUSPECTED"]
        self.assertEqual(len(pw), 1)
        self.assertEqual(pw[0]["evidence"]["affected_ranks"], ["rank0"])


if __name__ == "__main__":
    unittest.main()
