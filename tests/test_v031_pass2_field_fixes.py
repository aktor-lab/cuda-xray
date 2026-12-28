"""Offline CPU-only regression tests for cuda-xray v0.3.1 Pass 2 field-bug fixes.

Covers all 8 universal fixes (unit + CLI, positive & negative fail-closed controls):
  1. P0 pre-exec ELF/ISA/CUDA-arch safety gate in diff-test (zero subprocess calls on rejection)
  2. Slash-form NCCL 2.28+ payload channels (Channel 00/0 : ... via NET/IB/0)
  3. Demuxing interleaved NCCL INFO / NCCL WARN lines splitting nccl-tests data rows
  4. Truthful diff-test cases_total / cases_passed in receipts and CLI --out summaries
  5. Fabric authorization honesty (FABRIC_REPORT_MISSING), POLICY_VISIBILITY_UNAVAILABLE,
     fleet fabric multi-HCA + paired comm-bench role/peer/port/multi-HCA controls,
     and NON_PHYSICAL_NEGATIVE_INTERCEPT guard for alpha_us < 0
  6. Injectable RLIMIT_MEMLOCK preflight check (LOW_MEMLOCK_LIMIT < 64 MiB)
  7. Workstation GPU process classification (desktop_gui vs compute, distinct denial codes,
     generic --type=gpu-process admission, configurable --max-gui-proc-mib default 2048 MiB)
  8. Standard CUDA toolkit cuobjdump fallback when PATH omits CUDA bin dirs
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import arch_check, cli, diff_tester, fabric, fleet, gpu_guard
from test_adversarial_recheck1 import _make_recheck_spec, _write_affirmative_runner
from test_diff_pick_stats import _good_exec, _make_spec


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


def _elf_bytes(e_machine: int) -> bytes:
    return b"\x7fELF\x02\x01" + bytes(12) + int(e_machine).to_bytes(2, "little") + bytes(44)


def _completed(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _healthy_200g_fabric(hcas: list[str] | None = None) -> dict:
    names = hcas or ["rocep1s0f0"]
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
                "netdev": f"en{idx}s0f0np0",
                "degraded_reasons": [],
            }
            for idx, name in enumerate(names)
        ],
        "nccl": {"tcp_fallback_risk": False},
    }


def _make_sysfs_hooks(files: dict[str, str]):
    norm = {k.rstrip("/"): v for k, v in files.items()}

    def read_fn(path: str) -> str | None:
        return norm.get(path.rstrip("/"))

    def list_fn(path: str) -> list[str] | None:
        prefix = path.rstrip("/") + "/"
        kids = {p[len(prefix):].split("/", 1)[0] for p in norm if p.startswith(prefix)}
        return sorted(kids) if kids else None

    return read_fn, list_fn


# ---------------------------------------------------------------------------
# Items 1 & 4: diff-test P0 Pre-Exec Safety Gate & Truthful Case Counts
# ---------------------------------------------------------------------------

class TestDiffTestPreExecAndCounts(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_item1_foreign_elf_rejected_before_subprocess_run(self) -> None:
        foreign_elf = self.root / "foreign_runner"
        # aarch64 ELF (183) on an x86_64 host
        foreign_elf.write_bytes(_elf_bytes(183))
        foreign_elf.chmod(0o755)

        spec = _make_spec(self.root)
        spec["variants"][0]["diff_cmd"] = [str(foreign_elf)]
        spec["variants"][1]["diff_cmd"] = [str(foreign_elf)]

        with patch("platform.machine", return_value="x86_64"), patch("subprocess.run") as mock_run:
            res = diff_tester.run_diff_test(spec)
            mock_run.assert_not_called()

        self.assertFalse(res["ok"])
        self.assertFalse(res["eligible_for_pick"])
        self.assertTrue(res.get("pre_exec_blocked"))
        self.assertEqual(res["bug_category"], "HOST_ISA_MISMATCH")
        self.assertEqual(res["cases_total"], 0)
        self.assertEqual(res["cases_passed"], 0)
        self.assertIn("HOST_ISA_MISMATCH", str(res.get("errors")))

    def test_item1_non_executable_and_incompatible_ptx_blocked_pre_exec(self) -> None:
        # 1. Non-executable binary (chmod 0o644) -> BINARY_NOT_EXECUTABLE, zero subprocess calls
        non_exec = self.root / "no_exec_bin"
        non_exec.write_bytes(_elf_bytes(62))
        non_exec.chmod(0o644)
        spec1 = _make_spec(self.root)
        spec1["variants"][0]["diff_cmd"] = [str(non_exec)]
        spec1["variants"][1]["diff_cmd"] = [str(non_exec)]

        with patch("platform.machine", return_value="x86_64"), patch("subprocess.run") as mock_run:
            res1 = diff_tester.run_diff_test(spec1)
            mock_run.assert_not_called()
        self.assertFalse(res1["ok"])
        self.assertEqual(res1["bug_category"], "BINARY_NOT_EXECUTABLE")
        self.assertTrue(res1.get("pre_exec_blocked"))

        # 2. Incompatible sm_120a PTX targeting sm_121a -> ARCH_COMPAT_BLOCKED, zero subprocess calls
        bad_ptx = self.root / "bad_accel.ptx"
        bad_ptx.write_text(".version 9.1\n.target sm_120a\n.visible .entry k() { ret; }\n", encoding="utf-8")
        runner = _write_affirmative_runner(self.root / "runner.py")
        spec2 = _make_recheck_spec(self.root, runner)
        spec2["device"]["sm_arch"] = "sm_121a"
        spec2["variants"][1]["binary"] = str(bad_ptx)

        with patch("platform.machine", return_value="x86_64"), patch("subprocess.run") as mock_run:
            res2 = diff_tester.run_diff_test(spec2)
            mock_run.assert_not_called()
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["bug_category"], "ARCH_COMPAT_BLOCKED")
        self.assertTrue(res2.get("pre_exec_blocked"))

    def test_item1_cli_baseline_override_blocks_foreign_elf_before_exec(self) -> None:
        foreign_elf = self.root / "foreign_arm_cli"
        foreign_elf.write_bytes(_elf_bytes(183))
        foreign_elf.chmod(0o755)
        runner = _write_affirmative_runner(self.root / "runner.py")
        spec = _make_recheck_spec(self.root, runner)
        spec_path = self.root / "spec.json"
        out_path = self.root / "receipt.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")

        with patch("platform.machine", return_value="x86_64"), patch("subprocess.run") as mock_run:
            rc, out, _ = _run_cli([
                "diff-test",
                "--spec", str(spec_path),
                "--baseline", str(foreign_elf),
                "--out", str(out_path),
            ])
            mock_run.assert_not_called()
        self.assertEqual(rc, 2)
        summ = json.loads(out)
        self.assertFalse(summ["ok"])
        self.assertTrue(summ.get("pre_exec_blocked"))
        self.assertEqual(summ["bug_category"], "HOST_ISA_MISMATCH")
        self.assertEqual(summ["cases_total"], 0)
        self.assertEqual(summ["cases_passed"], 0)

    def test_item4_truthful_diff_test_case_counts_in_receipt_and_cli_summary(self) -> None:
        runner = _write_affirmative_runner(self.root / "runner.py")
        spec = _make_recheck_spec(self.root, runner)
        spec_path = self.root / "spec.json"
        out_path = self.root / "diff_receipt.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")

        rc, out, err = _run_cli(["diff-test", "--spec", str(spec_path), "--out", str(out_path)])
        self.assertEqual(rc, 0, err or out)
        summ = json.loads(out)
        full = json.loads(out_path.read_text(encoding="utf-8"))
        expected_cases = sum(len(vr["cases"]) for vr in full["variants"])
        self.assertGreaterEqual(expected_cases, 3)
        self.assertEqual(full["cases_total"], expected_cases)
        self.assertEqual(full["cases_passed"], expected_cases)
        self.assertEqual(summ["cases_total"], expected_cases)
        self.assertEqual(summ["cases_passed"], expected_cases)

        # Partial comparison failure: corrupt 1 candidate output -> cases_executed == cases_attempted, cases_passed == total - 1
        spec_fail = _make_spec(self.root)
        call_n = {"i": 0}

        def _one_bad_cand(variant, shape, inputs, guarded_out, canary_bytes, out_bytes):
            call_n["i"] += 1
            ok, out_buf, post_in, err_s = _good_exec(variant, shape, inputs, guarded_out, canary_bytes, out_bytes)
            if variant["label"] == "vec4" and call_n["i"] == 2:
                # Flip interior float sign/exponent byte so both sides execute and comparison fails on this case
                mut = bytearray(out_buf)
                mut[canary_bytes + 3] ^= 0x40
                return True, bytes(mut), post_in, err_s
            return ok, out_buf, post_in, err_s

        res_partial = diff_tester.run_diff_test(spec_fail, exec_fn=_one_bad_cand)
        self.assertFalse(res_partial["ok"])
        self.assertGreaterEqual(res_partial["cases_total"], 3)
        self.assertEqual(res_partial["cases_attempted"], res_partial["cases_executed"])
        self.assertEqual(res_partial["cases_passed"], res_partial["cases_total"] - 1)
        summ_partial = cli._summarize_for_out("diff-test", res_partial, str(out_path))
        self.assertEqual(summ_partial["cases_total"], res_partial["cases_total"])
        self.assertEqual(summ_partial["cases_passed"], res_partial["cases_passed"])


# ---------------------------------------------------------------------------
# Items 2 & 3: Slash-Form NCCL Channels & Interleaved NCCL INFO/WARN Demux
# ---------------------------------------------------------------------------

class TestNcclSlashChannelsAndInterleavedLogs(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_item2_slash_form_nccl_228_channels_verified_and_socket_rejected(self) -> None:
        slash_ib_log = """\
node-a:123:123 [0] NCCL INFO Bootstrap : Using eth0:192.0.2.10<0>
node-a:123:123 [0] NCCL INFO NET/IB : Using [0]rocep1s0f0:1/RoCE
node-a:123:123 [0] NCCL INFO Using network IB
node-a:123:123 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [receive] via NET/IB/0
node-a:123:123 [0] NCCL INFO Channel 00/1 : 0[0] -> 1[0] [send] via NET/IB/0
node-a:123:123 [0] NCCL INFO Channel 01/0 : 0[0] -> 1[0] [receive] via NET/IB/0/GDRDMA
node-a:123:123 [0] NCCL INFO Channel 01/1 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
        1024           256     float     sum      -1    15.10    0.07    0.07      0    14.85    0.07    0.07      0
    16777216       4194304     float     sum      -1   790.00   21.24   21.24      0   781.00   21.48   21.48      0
"""
        parsed = fabric.parse_nccl_debug_transport(slash_ib_log)
        self.assertEqual(parsed["transport_status"], "rdma_verified", parsed)
        self.assertFalse(parsed["tcp_fallback_detected"])
        self.assertEqual(parsed["missing_channels"], [])
        self.assertEqual(parsed["edge_coverage"]["rdma_edges"], 4)
        self.assertEqual(parsed["edges"][0]["subchannel"], 0)
        self.assertEqual(parsed["edges"][1]["subchannel"], 1)

        # CLI positive path
        fab_p = self.root / "fabric.json"
        log_p = self.root / "nccl_slash.log"
        fab_p.write_text(json.dumps(_healthy_200g_fabric()), encoding="utf-8")
        log_p.write_text(slash_ib_log, encoding="utf-8")
        rc, out, err = _run_cli([
            "comm-bench", "--tool", "nccl-allreduce",
            "--fabric-json", str(fab_p),
            "--nccl-log", str(log_p),
        ])
        self.assertEqual(rc, 0, err or out)
        res = json.loads(out)
        self.assertTrue(res["ok"])
        self.assertTrue(res["authorized_for_dossier"])
        self.assertEqual(res["transport_status"], "rdma_verified")

        # Negative control: slash-form Socket fallback MUST still fail closed
        slash_sock = slash_ib_log.replace("via NET/IB/0/GDRDMA", "via NET/Socket/0")
        res_sock = fabric.run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=_healthy_200g_fabric(),
            nccl_log_text=slash_sock,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res_sock["ok"])
        self.assertEqual(res_sock["exit_code"], 2)
        self.assertFalse(res_sock["authorized_for_dossier"])
        self.assertIn("TCP_FALLBACK_DETECTED", res_sock["diagnostics"]["codes"])

        # Negative control: unknown transport MUST remain unknown
        slash_unk = slash_ib_log.replace("via NET/IB/0", "via NET/MysteryPlugin/0")
        parsed_unk = fabric.parse_nccl_debug_transport(slash_unk)
        self.assertEqual(parsed_unk["transport_status"], "unknown")

    def test_item3_interleaved_nccl_info_warn_demux_and_fail_closed_controls(self) -> None:
        interleaved_log = """\
node-a:10:10 [0] NCCL INFO Bootstrap : Using eth0:192.0.2.10<0>
node-a:10:10 [0] NCCL INFO NET/IB : Using [0]rocep1s0f0:1/RoCE
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
        1024           256     float     sum      -1node-a:10:10 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0
       15.10    0.07    0.07      0    14.85    0.07    0.07      0
       65536         16384     float     sum      -1   18.00    3.64 node-a:10:10 [0] NCCL WARN Transient retry notice
node-a:10:10 [0] NCCL INFO Channel 00/0 : 1[0] -> 0[0] [receive] via NET/IB/0
        3.64      0    17.50    3.74    3.74      0
    16777216       4194304     float     sum      -1  790.00   21.24   21.24      0   781.00   21.48   21.48      0
"""
        pts = fabric.parse_nccl_tests_output(interleaved_log)
        self.assertEqual([p["bytes"] for p in pts], [1024, 65536, 16777216])
        self.assertAlmostEqual(pts[1]["busbw_gbs"], 3.74, places=2)
        self.assertAlmostEqual(pts[1]["out_of_place"]["busbw_gbs"], 3.64, places=2)

        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=_healthy_200g_fabric(),
            nccl_log_text=interleaved_log,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["transport_status"], "rdma_verified")
        self.assertTrue(res["authorized_for_dossier"])
        self.assertEqual(len(res["points"]), 3)

        # Negative 1: split row WITHOUT interleaved NCCL diag is NOT joined
        no_diag_split = """\
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
       65536         16384     float     sum      -1
       18.00    3.64    3.64      0    17.50    3.74    3.74      0
"""
        self.assertEqual(fabric.parse_nccl_tests_output(no_diag_split), [])

        # Negative 2: interleaved diag splitting a row with #wrong = 1 STILL fails closed
        wrong_interleaved = interleaved_log.replace("3.74      0", "3.74      1")
        res_wrong = fabric.run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=_healthy_200g_fabric(),
            nccl_log_text=wrong_interleaved,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res_wrong["ok"])
        self.assertEqual(res_wrong["exit_code"], 2)
        self.assertIn("COLLECTIVE_VERIFICATION_WRONG", res_wrong["diagnostics"]["codes"])

        # Negative 3: interleaved diag splitting a row with impossible rate (> 25 GB/s) STILL fails closed
        over_interleaved = interleaved_log.replace("781.00   21.48   21.48", "524.29   32.00   32.00")
        res_over = fabric.run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=_healthy_200g_fabric(),
            nccl_log_text=over_interleaved,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res_over["ok"])
        self.assertEqual(res_over["exit_code"], 2)
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", res_over["diagnostics"]["codes"])


# ---------------------------------------------------------------------------
# Items 5 & 6: Fabric Auth Honesty, Policy Visibility, Fleet Multi-HCA/Paired,
#              Negative Alpha Guard, and RLIMIT_MEMLOCK Preflight
# ---------------------------------------------------------------------------

class TestFabricFleetAlphaAndMemlock(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_item5a_live_one_point_comm_bench_without_fabric_is_unauthorized(self) -> None:
        ib_one_pt = (
            "RDMA_Write_BW Test\n"
            "#bytes  #iterations  BW peak[MB/sec]   BW average[MB/sec]  MsgRate[Mpps]\n"
            "16777216  1000  23500.00  23000.00   0.0014\n"
        )
        res = fabric.run_comm_bench(
            tool="ib-write-bw",
            fabric_info=None,
            run_fn=lambda _argv: (0, ib_one_pt, ""),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["fabric_attached"])
        self.assertFalse(res["authorized_for_dossier"])
        self.assertIn("FABRIC_REPORT_MISSING", res["diagnostics"]["codes"])

        # With verified healthy fabric attached -> authorized_for_dossier=True
        res_with_fab = fabric.run_comm_bench(
            tool="ib-write-bw",
            fabric_info=_healthy_200g_fabric(),
            run_fn=lambda _argv: (0, ib_one_pt, ""),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(res_with_fab["ok"])
        self.assertTrue(res_with_fab["fabric_attached"])
        self.assertTrue(res_with_fab["authorized_for_dossier"])
        self.assertNotIn("FABRIC_REPORT_MISSING", res_with_fab["diagnostics"]["codes"])

    def test_item5b_unprivileged_policy_visibility_separated_from_hard_link_failure(self) -> None:
        # Unprivileged host: active 200G port, but mlnx_qos/ECN/dmabuf/switch_policy unreadable
        files = {
            "/sys/class/infiniband/rocep1s0f0/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/rate": "200 Gb/sec (4X NDR)\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/active_mtu": "4096\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/max_mtu": "4096\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/gids/3": "0000:0000:0000:0000:0000:ffff:c000:020a\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/gid_attrs/types/3": "RoCE v2\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/gid_attrs/ndevs/3": "enp1s0f0np0\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/counters/rx_out_of_buffer": "0\n",
        }
        r_fn, l_fn = _make_sysfs_hooks(files)
        rep = fabric.probe_fabric(
            chip="gb10",
            run_fn=lambda _cmd: (-1, "", "permission denied"),
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={},
            find_library_fn=lambda _: None,
            host_isa="aarch64",
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["fabric_health"], "HEALTHY")
        self.assertIsNone(rep["switch_policy_verified"])
        self.assertTrue(rep["diagnostics"]["policy_visibility_unavailable"])
        self.assertIn("POLICY_VISIBILITY_UNAVAILABLE", rep["diagnostics"]["codes"])
        self.assertEqual(rep["diagnostics"]["hard_link_failures"], [])

        # Hard link failure (DOWN + rx_out_of_buffer drops) populates hard_link_failures
        bad_files = dict(files)
        bad_files["/sys/class/infiniband/rocep1s0f0/ports/1/state"] = "1: DOWN\n"
        bad_files["/sys/class/infiniband/rocep1s0f0/ports/1/counters/rx_out_of_buffer"] = "42\n"
        r_bad, l_bad = _make_sysfs_hooks(bad_files)
        rep_bad = fabric.probe_fabric(
            chip="gb10",
            run_fn=lambda _cmd: (-1, "", "permission denied"),
            read_file_fn=r_bad,
            list_dir_fn=l_bad,
            env={},
            find_library_fn=lambda _: None,
            host_isa="aarch64",
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(rep_bad["ok"])
        self.assertEqual(rep_bad["fabric_health"], "DEGRADED")
        self.assertTrue(any("LINK_NOT_ACTIVE:DOWN" in x for x in rep_bad["diagnostics"]["hard_link_failures"]))
        self.assertTrue(any("rx_out_of_buffer=42" in x for x in rep_bad["diagnostics"]["hard_link_failures"]))

    def test_item5c_comm_bench_role_peer_port_and_fleet_paired_controls(self) -> None:
        # 1. comm-bench server vs client argv generation
        srv_cmds: list[list[str]] = []
        cli_cmds: list[list[str]] = []
        ib_out = (
            "RDMA_Write_BW Test\n"
            "#bytes  #iterations  BW peak[MB/sec]   BW average[MB/sec]  MsgRate[Mpps]\n"
            "16777216  1000  23500.00  23000.00   0.0014\n"
        )
        res_srv = fabric.run_comm_bench(
            tool="ib-write-bw",
            fabric_info=_healthy_200g_fabric(["rocep1s0f0", "roceP2p1s0f0"]),
            hca="rocep1s0f0",
            role="server",
            port=18515,
            run_fn=lambda argv: (srv_cmds.append(list(argv)), (0, ib_out, ""))[1],
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(res_srv["ok"], res_srv)
        self.assertIn("-p", srv_cmds[0])
        self.assertIn("18515", srv_cmds[0])
        self.assertNotIn("192.0.2.10", srv_cmds[0])
        self.assertEqual(res_srv["execution_config"]["role"], "server")
        self.assertEqual(res_srv["execution_config"]["port"], 18515)
        self.assertEqual(res_srv["execution_config"]["requested_hcas"], ["rocep1s0f0"])
        self.assertEqual(res_srv["execution_config"]["executed_hcas"], ["rocep1s0f0"])

        # Multi-HCA on single-process ib-write-bw MUST fail closed with UNSUPPORTED_COMM_BENCH_OPTIONS
        res_multi_ib = fabric.run_comm_bench(
            tool="ib-write-bw",
            fabric_info=_healthy_200g_fabric(["rocep1s0f0", "roceP2p1s0f0"]),
            hca="rocep1s0f0,roceP2p1s0f0",
            role="server",
            port=18515,
            run_fn=lambda argv: (0, ib_out, ""),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res_multi_ib["ok"])
        self.assertIn("UNSUPPORTED_COMM_BENCH_OPTIONS", res_multi_ib["diagnostics"]["codes"])

        res_cli = fabric.run_comm_bench(
            tool="ib-write-bw",
            fabric_info=_healthy_200g_fabric(["rocep1s0f0", "roceP2p1s0f0"]),
            hca="rocep1s0f0",
            role="client",
            peer="192.0.2.10",
            port=18515,
            run_fn=lambda argv: (cli_cmds.append(list(argv)), (0, ib_out, ""))[1],
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(res_cli["ok"], res_cli)
        self.assertEqual(cli_cmds[0][-1], "192.0.2.10")
        self.assertIn("-p", cli_cmds[0])
        self.assertIn("18515", cli_cmds[0])

        # Client role without peer fails closed with MISSING_PEER_HOST
        res_no_peer = fabric.run_comm_bench(
            tool="ib-write-bw",
            role="client",
            port=18515,
            run_fn=lambda argv: (0, ib_out, ""),
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertFalse(res_no_peer["ok"])
        self.assertIn("MISSING_PEER_HOST", res_no_peer["diagnostics"]["codes"])

        # 2. Fleet paired two-host comm-bench assigns distinct server/client roles, peer IP, isolated port, and HCAs
        cfg = {
            "schema": fleet.FLEET_SCHEMA,
            "sites": {"site_a": {}},
            "nodes": {
                "node_a": {
                    "site": "site_a", "host": "node-a.example.internal",
                    "host_isa": "aarch64", "chip": "gb10", "arch": "sm_121a",
                    "device_uuid": "GPU-a",
                    "rdma_fabric": {"hcas": ["rocep1s0f0", "roceP2p1s0f0"], "ip": "192.0.2.10", "link_gbps": 200},
                },
                "node_b": {
                    "site": "site_a", "host": "node-b.example.internal",
                    "host_isa": "aarch64", "chip": "gb10", "arch": "sm_121a",
                    "device_uuid": "GPU-b",
                    "rdma_fabric": {"hcas": ["rocep1s0f0", "roceP2p1s0f0"], "ip": "192.0.2.11", "link_gbps": 200},
                },
            },
            "clusters": {
                "pair": {"site": "site_a", "nodes": ["node_a", "node_b"], "transport": "rocev2"},
            },
        }
        plan = fleet.plan_fleet_action(
            cfg,
            "comm-bench",
            cluster="pair",
            args=["--tool", "ib-write-bw"],
            server_node="node_a",
            port=18515,
            hca_map={"node_a": "rocep1s0f0", "node_b": "rocep1s0f0"},
        )
        self.assertTrue(plan["ok"])
        self.assertIn("--role", plan["node_args"]["node_a"])
        self.assertIn("server", plan["node_args"]["node_a"])
        self.assertIn("--port", plan["node_args"]["node_a"])
        self.assertIn("18515", plan["node_args"]["node_a"])
        self.assertIn("--hca", plan["node_args"]["node_a"])
        self.assertIn("rocep1s0f0", plan["node_args"]["node_a"])
        self.assertIn("--role", plan["node_args"]["node_b"])
        self.assertIn("client", plan["node_args"]["node_b"])
        self.assertIn("--peer", plan["node_args"]["node_b"])
        self.assertIn("192.0.2.10", plan["node_args"]["node_b"])
        self.assertNotEqual(plan["node_args"]["node_a"], plan["node_args"]["node_b"])

        # Fleet execute dispatches distinct per-node commands
        dispatched: dict[str, list[str]] = {}

        def fake_ssh(argv, **_kw):
            host = argv[-2]
            cmd = shlex.split(argv[-1])
            phase = cmd[3] if cmd[0] == "python3" else cmd[1]
            if phase == "execute":
                dispatched[host] = cmd
            if phase == "cleanup":
                return _completed(json.dumps({"ok": True, "run_id": cmd[4], "group_empty": True, "released": True}))
            return _completed(json.dumps({"ok": True, "safe_to_benchmark": True, "reservation_blocked": False}))

        run_res = fleet.run_fleet_comm_bench(
            cfg,
            "pair",
            args=["--tool", "ib-write-bw"],
            server_node="node_a",
            port=18515,
            exec_fn=fake_ssh,
        )
        self.assertTrue(run_res["ok"], run_res)
        self.assertIn("server", dispatched["node-a.example.internal"])
        self.assertIn("client", dispatched["node-b.example.internal"])
        self.assertIn("192.0.2.10", dispatched["node-b.example.internal"])
        self.assertNotIn("192.0.2.10", dispatched["node-a.example.internal"])

    def test_item5d_negative_alpha_intercept_guard(self) -> None:
        # High-message latency grows faster than linear -> negative OLS intercept alpha_us < 0
        pts = [
            {"bytes": 1_000_000, "time_us": 50.0},
            {"bytes": 16_000_000, "time_us": 600.0},
            {"bytes": 64_000_000, "time_us": 3200.0},
        ]
        fit = fabric.fit_alpha_beta(pts)
        self.assertIsNotNone(fit["alpha_us"])
        self.assertLess(fit["alpha_us"], 0.0)
        self.assertFalse(fit["alpha_physical_valid"])
        self.assertIsNone(fit["half_bw_msg_bytes"])
        self.assertIn("NON_PHYSICAL_NEGATIVE_INTERCEPT", fit["warnings"])

        # Positive physical intercept
        good_pts = [
            {"bytes": 1024, "time_us": 15.0},
            {"bytes": 16_777_216, "time_us": 780.0},
        ]
        good_fit = fabric.fit_alpha_beta(good_pts)
        self.assertGreater(good_fit["alpha_us"], 0.0)
        self.assertTrue(good_fit["alpha_physical_valid"])
        self.assertEqual(good_fit["warnings"], [])

        # End-to-end in run_comm_bench
        neg_log = """\
node-a:1:1 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0
node-a:1:1 [0] NCCL INFO Channel 00/0 : 1[0] -> 0[0] [receive] via NET/IB/0
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
     1000000        250000     float     sum      -1    50.00   20.00   20.00      0    50.00   20.00   20.00      0
    16000000       4000000     float     sum      -1   660.00   24.24   24.24      0   660.00   24.24   24.24      0
    64000000      16000000     float     sum      -1  3200.00   20.00   20.00      0  3200.00   20.00   20.00      0
"""
        res = fabric.run_comm_bench(
            tool="nccl-allreduce",
            fabric_info=_healthy_200g_fabric(),
            nccl_log_text=neg_log,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertTrue(res["ok"], res)
        self.assertLess(res["roofline"]["alpha_us"], 0.0)
        self.assertFalse(res["roofline"]["alpha_physical_valid"])
        self.assertIn("NON_PHYSICAL_NEGATIVE_INTERCEPT", res["roofline"]["warnings"])
        self.assertIn("NON_PHYSICAL_NEGATIVE_INTERCEPT", res["diagnostics"]["codes"])

    def test_item6_injectable_rlimit_memlock_preflight(self) -> None:
        files = {
            "/sys/class/infiniband/rocep1s0f0/ports/1/state": "4: ACTIVE\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/link_layer": "Ethernet\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/rate": "200 Gb/sec (4X NDR)\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/active_mtu": "4096\n",
            "/sys/class/infiniband/rocep1s0f0/ports/1/max_mtu": "4096\n",
        }
        r_fn, l_fn = _make_sysfs_hooks(files)

        # 1. Low finite memlock (8 MiB < 64 MiB) -> LOW_MEMLOCK_LIMIT
        rep_low = fabric.probe_fabric(
            chip="gb10",
            run_fn=lambda _c: (-1, "", ""),
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={},
            find_library_fn=lambda _: None,
            memlock_limit_fn=lambda: (8 * 1024 * 1024, 8 * 1024 * 1024),
        )
        self.assertEqual(rep_low["memlock_soft_bytes"], 8 * 1024 * 1024)
        self.assertEqual(rep_low["memlock_hard_bytes"], 8 * 1024 * 1024)
        self.assertFalse(rep_low["memlock_unlimited"])
        self.assertIn("LOW_MEMLOCK_LIMIT", rep_low["diagnostics"]["codes"])
        self.assertTrue(any(a["code"] == "LOW_MEMLOCK_LIMIT" for a in rep_low["preflight_advisories"]))

        # 2. /proc/self/limits parsing path (65536 bytes < 64 MiB)
        files_lim = dict(files)
        files_lim["/proc/self/limits"] = (
            "Limit                     Soft Limit           Hard Limit           Units\n"
            "Max locked memory         65536                65536                bytes\n"
        )
        r_lim, l_lim = _make_sysfs_hooks(files_lim)
        rep_proc = fabric.probe_fabric(
            chip="gb10",
            run_fn=lambda _c: (-1, "", ""),
            read_file_fn=r_lim,
            list_dir_fn=l_lim,
            env={},
            find_library_fn=lambda _: None,
        )
        self.assertEqual(rep_proc["memlock_soft_bytes"], 65536)
        self.assertFalse(rep_proc["memlock_unlimited"])
        self.assertIn("LOW_MEMLOCK_LIMIT", rep_proc["diagnostics"]["codes"])

        # 3. Unlimited memlock -> clean, no LOW_MEMLOCK_LIMIT
        rep_unlim = fabric.probe_fabric(
            chip="gb10",
            run_fn=lambda _c: (-1, "", ""),
            read_file_fn=r_fn,
            list_dir_fn=l_fn,
            env={},
            find_library_fn=lambda _: None,
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertIsNone(rep_unlim["memlock_soft_bytes"])
        self.assertTrue(rep_unlim["memlock_unlimited"])
        self.assertNotIn("LOW_MEMLOCK_LIMIT", rep_unlim["diagnostics"]["codes"])

        # 4. comm-bench surfaces memlock fields & LOW_MEMLOCK_LIMIT
        ib_log = (
            "RDMA_Write_BW Test\n"
            "#bytes  #iterations  BW peak[MB/sec]   BW average[MB/sec]  MsgRate[Mpps]\n"
            "16777216  1000  23500.00  23000.00   0.0014\n"
        )
        cb_low = fabric.run_comm_bench(
            tool="ib-write-bw",
            fabric_info=_healthy_200g_fabric(),
            perftest_log_text=ib_log,
            memlock_limit_fn=lambda: (16 * 1024 * 1024, 16 * 1024 * 1024),
        )
        self.assertEqual(cb_low["memlock_soft_bytes"], 16 * 1024 * 1024)
        self.assertFalse(cb_low["memlock_unlimited"])
        self.assertIn("LOW_MEMLOCK_LIMIT", cb_low["diagnostics"]["codes"])


# ---------------------------------------------------------------------------
# Items 7 & 8: Workstation GUI Process Classification & cuobjdump Fallback
# ---------------------------------------------------------------------------

class TestGuiClassificationAndCuobjdumpFallback(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _mock_smi(self, apps_stdout: str, gpu_stdout: str = "0, NVIDIA GeForce RTX 5090, GPU-11111111-2222-3333-4444-555555555555, 2, 650, 32607\n"):
        def run_fn(cmd, *, env=None, timeout=10.0):
            if any("query-compute-apps" in a for a in cmd):
                return _completed(apps_stdout, 0)
            return _completed(gpu_stdout, 0)
        return run_fn

    def test_item7_process_classification_distinct_reasons_and_2048mib_electron_cap(self) -> None:
        lock_p = self.root / "gpu.lock"
        apps_gui = (
            "101, /usr/lib/xorg/Xorg, 220\n"
            "102, /usr/bin/kwin_wayland, 310\n"
            "103, /opt/desktop-shell/app-helper, 640\n"
        )
        cmdlines = {
            101: "/usr/lib/xorg/Xorg :0",
            102: "/usr/bin/kwin_wayland",
            103: "/opt/desktop-shell/app-helper --type=gpu-process --enable-features=UseOzonePlatform",
        }

        # 1. Strict default (no --allow-gui-procs) NEVER auto-exempts GUI processes & emits DESKTOP_GUI_PROCESSES_DETECTED
        strict = gpu_guard.check_gpu_status(
            strict_inventory=True,
            lock_path=lock_p,
            run_fn=self._mock_smi(apps_gui),
            proc_cmdline_fn=cmdlines.get,
        )
        self.assertFalse(strict["safe_to_benchmark"])
        self.assertEqual(len(strict["processes"]), 3)
        self.assertTrue(all(p["process_class"] == "desktop_gui" for p in strict["processes"]))
        self.assertTrue(any("DESKTOP_GUI_PROCESSES_DETECTED" in r for r in strict["reasons"]))
        self.assertFalse(any("ACTIVE_COMPUTE_PROCESSES_DETECTED" in r for r in strict["reasons"]))

        # 2. Opt-in --allow-gui-procs admits Wayland/Xorg + generic --type=gpu-process up to default 2048 MiB
        admitted = gpu_guard.check_gpu_status(
            strict_inventory=True,
            allow_gui_procs=True,
            lock_path=lock_p,
            run_fn=self._mock_smi(apps_gui),
            proc_cmdline_fn=cmdlines.get,
        )
        self.assertTrue(admitted["safe_to_benchmark"], admitted)
        self.assertEqual(admitted["processes"], [])
        self.assertEqual(len(admitted["ignored_gui_procs"]), 3)
        self.assertTrue(all(p["process_class"] == "desktop_gui" for p in admitted["ignored_gui_procs"]))

        # 3. Oversized GUI process (> 2048 MiB default, or > custom max_gui_proc_mib) STILL fails closed
        heavy_gui = "104, /usr/bin/chromium, 2400\n"
        heavy_res = gpu_guard.check_gpu_status(
            strict_inventory=True,
            allow_gui_procs=True,
            lock_path=lock_p,
            run_fn=self._mock_smi(heavy_gui),
        )
        self.assertFalse(heavy_res["safe_to_benchmark"])
        self.assertEqual(heavy_res["processes"][0]["process_class"], "desktop_gui")
        self.assertTrue(any("DESKTOP_GUI_PROCESSES_DETECTED" in r for r in heavy_res["reasons"]))

        # 4. Spoofed python3 --type=gpu-process MUST remain compute & fail closed with ACTIVE_COMPUTE_PROCESSES_DETECTED
        spoof_apps = "209, /usr/bin/python3, 450\n"
        spoof_res = gpu_guard.check_gpu_status(
            strict_inventory=True,
            allow_gui_procs=True,
            lock_path=lock_p,
            run_fn=self._mock_smi(spoof_apps),
            proc_cmdline_fn=lambda _pid: "/usr/bin/python3 --type=gpu-process train.py",
        )
        self.assertFalse(spoof_res["safe_to_benchmark"])
        self.assertEqual(spoof_res["processes"][0]["process_class"], "compute")
        self.assertTrue(any("ACTIVE_COMPUTE_PROCESSES_DETECTED" in r for r in spoof_res["reasons"]))

        # 5. CLI --max-gui-proc-mib flag
        with patch.object(cli, "check_gpu_status", wraps=gpu_guard.check_gpu_status) as spy:
            with patch("cuda_xray.gpu_guard._default_run", side_effect=self._mock_smi("105, /usr/bin/chromium, 600\n")):
                rc_ok, out_ok, _ = _run_cli([
                    "worker-status", "--strict-inventory",
                    "--allow-gui-procs", "--max-gui-proc-mib", "1024",
                    "--lock-path", str(lock_p),
                ])
                self.assertEqual(rc_ok, 0, out_ok)
                self.assertTrue(json.loads(out_ok)["safe_to_benchmark"])
                self.assertEqual(spy.call_args.kwargs["max_gui_proc_mib"], 1024.0)

    def test_item8_cuobjdump_standard_toolkit_fallback_and_absent_determinism(self) -> None:
        fake_cuda_bin = self.root / "cuda_bin"
        fake_cuda_bin.mkdir()
        fake_cuobjdump = fake_cuda_bin / "cuobjdump"
        fake_cuobjdump.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_cuobjdump.chmod(0o755)

        # When PATH lacks cuobjdump, fallback discovers standard CUDA toolkit bin dir
        with patch("shutil.which", return_value=None), patch(
            "cuda_xray.toolchain.discover_cuda_bin_dirs", return_value=[fake_cuda_bin]
        ):
            self.assertEqual(arch_check._resolve_cuobjdump_bin(), str(fake_cuobjdump))

        # When simulated nvcc-absent CI disables discover_cuda_bin_dirs, stays deterministic ("cuobjdump")
        with patch("shutil.which", return_value=None), patch(
            "cuda_xray.toolchain.discover_cuda_bin_dirs", return_value=[]
        ):
            self.assertEqual(arch_check._resolve_cuobjdump_bin(), "cuobjdump")


if __name__ == "__main__":
    unittest.main()
