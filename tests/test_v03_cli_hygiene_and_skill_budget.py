"""v0.3.0 CLI end-to-end integration, fleet-CLI contract round-trip, public hygiene, and SKILL.md budget tests.

100% offline CPU-only (zero GPU execution, zero remote SSH calls).
"""
from __future__ import annotations

import ast
import contextlib
import io
import ipaddress
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cuda_xray
from cuda_xray import cli, comm_analyzer, diff_tester, fabric, fleet, gpu_guard, pick
from test_adversarial_recheck1 import _good_bench_slot, _make_recheck_spec, _write_affirmative_runner
from test_diff_pick_stats import _good_exec, _make_spec


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


def _completed(stdout: str = "", rc: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], rc, stdout, stderr)


def _sample_fleet_dict() -> dict:
    return {
        "schema": fleet.FLEET_SCHEMA,
        "sites": {
            "site_a": {"interconnect_domain": "roce_tor_1"},
            "site_b": {"interconnect_domain": "roce_tor_2", "wan_rtt_ms": 18.0},
        },
        "nodes": {
            "node_a": {
                "site": "site_a",
                "host": "node-a.example.internal",
                "port": 22,
                "host_isa": "aarch64",
                "chip": "gb10",
                "arch": "sm_121a",
                "device_uuid": "GPU-11111111-2222-3333-4444-555555555555",
                "cuda_xray_bin": "cuda-xray",
                "gpu_lock_path": "/tmp/cuda_xray_test_a.lock",
                "reservation_check_cmd": ["check-res", "--json"],
                "rdma_fabric": {"hca": "mlx5_0", "gid_index": 3, "link_gbps": 200},
            },
            "node_b": {
                "site": "site_a",
                "host": "node-b.example.internal",
                "port": 22,
                "host_isa": "aarch64",
                "chip": "gb10",
                "arch": "sm_121a",
                "device_uuid": "GPU-22222222-3333-4444-5555-666666666666",
                "cuda_xray_bin": "cuda-xray",
                "gpu_lock_path": "/tmp/cuda_xray_test_b.lock",
            },
        },
        "clusters": {
            "pair_a": {
                "site": "site_a",
                "nodes": ["node_a", "node_b"],
                "transport": "rocev2",
                "expected_rtt_ms": 0.05,
            },
        },
    }


def _sample_fabric_json(rate_gbs: float = 25.0) -> dict:
    return {
        "schema": fabric.FABRIC_SCHEMA,
        "ok": True,
        "host_isa": "aarch64",
        "chip": "gb10",
        "memory_model": "unified_lpddr5x",
        "hcas": [
            {
                "name": "mlx5_0",
                "netdev": "eth0",
                "state": "ACTIVE",
                "active_speed_gbps": rate_gbs * 8.0,
                "theoretical_line_rate_gbs": rate_gbs,
                "degraded_reasons": [],
                "ports": [
                    {
                        "port": 1,
                        "state": "ACTIVE",
                        "link_layer": "Ethernet",
                        "rate_gbps": rate_gbs * 8.0,
                        "rate_gbs": rate_gbs,
                        "roce_v2": True,
                    }
                ],
            }
        ],
        "gpudirect_rdma": {"status": "unified_coherent"},
        "nccl": {"env": {}},
        "fabric_health": "HEALTHY",
        "unavailable_fields": [],
        "errors": [],
        "exit_code": 0,
    }


def _sample_nccl_log(*, transport: str = "IB") -> str:
    net_line = (
        "NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/IB/0\n"
        "NCCL INFO Channel 00 : 1[0] -> 0[0] [receive] via NET/IB/0\n"
        if transport == "IB"
        else (
            "NCCL INFO NET/Socket : Using [0]eth0:192.0.2.10<0>\n"
            "NCCL INFO Channel 00 : 0[0] -> 1[0] [send] via NET/Socket/0\n"
        )
    )
    return (
        "# nThread 1 nGpus 1 minBytes 65536 maxBytes 67108864 step: 2(factor) warmup iters: 5 iters: 20\n"
        "NCCL INFO Using network " + ("IB" if transport == "IB" else "Socket") + "\n"
        + net_line
        + "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong\n"
        "#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)\n"
        "       65536         16384     float     sum      -1    18.00    3.64    3.64      0    17.50    3.74    3.74      0\n"
        "     1048576        262144     float     sum      -1    65.00   16.13   16.13      0    64.00   16.38   16.38      0\n"
        "    16777216       4194304     float     sum      -1   820.00   20.46   20.46      0   815.00   20.59   20.59      0\n"
        "    67108864      16777216     float     sum      -1  3240.00   20.71   20.71      0  3230.00   20.78   20.78      0\n"
    )


def _sample_perftest_log() -> str:
    return (
        "---------------------------------------------------------------------------------------\n"
        "                    RDMA_Write BW Test\n"
        " #bytes     #iterations    BW peak[MB/sec]    BW average[MB/sec]   MsgRate[Mpps]\n"
        " 65536      1000           12000.00           11800.00             0.180000\n"
        " 1048576    1000           21500.00           21200.00             0.020200\n"
        " 16777216   1000           22500.00           22400.00             0.001335\n"
        "---------------------------------------------------------------------------------------\n"
    )


def _sample_rank_csv(start_offset_ns: int = 0, comm_extra_ns: int = 0) -> str:
    # Two kernels: compute + NCCL collective with known overlap
    t0 = 1_000_000 + start_offset_ns
    t1 = t0 + 2_000_000
    c0 = t0 + 1_000_000
    c1 = c0 + 4_000_000 + comm_extra_ns
    return (
        "Start (ns),Duration (ns),Name,Device,Context,Stream\n"
        f"{t0},{t1 - t0},gemm_f16_kernel,0,1,7\n"
        f"{c0},{c1 - c0},ncclDevKernel_AllReduce_RING_LL,0,1,8\n"
    )


def _sample_clock_sync_receipt() -> dict:
    return {
        "schema": comm_analyzer.CLOCK_SYNC_SCHEMA,
        "method": "ptp_chrony_receipt",
        "step_detected": False,
        "ranks": {
            "rank0": {
                "offset_us": 2.0,
                "root_dispersion_us": 5.0,
            },
            "rank1": {
                "offset_us": -1.0,
                "root_dispersion_us": 6.0,
            },
        },
    }


class TestV03HygieneVersionAndSkillBudget(unittest.TestCase):
    def test_version_consistency_pyproject_init_and_cli(self) -> None:
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "0.6.1"', pyproject)
        self.assertIn("dependencies = []", pyproject)
        self.assertEqual(cuda_xray.__version__, "0.6.1")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                cli.build_parser().parse_args(["--version"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("cuda-xray 0.6.1", buf.getvalue())

    def test_skill_md_byte_budget_and_required_references(self) -> None:
        skill_path = REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md"
        raw = skill_path.read_bytes()
        self.assertLess(
            len(raw),
            12000,
            f"skills/cuda-xray/SKILL.md is {len(raw)} bytes, exceeding 12000-byte budget",
        )
        text = raw.decode("utf-8")
        refs_dir = REPO_ROOT / "skills" / "cuda-xray" / "references"
        for ref in ("WORKFLOWS.md", "DISTRIBUTED.md", "PORTABILITY.md", "PLAYBOOK.md", "RUNNER_CONTRACT.md"):
            self.assertTrue((refs_dir / ref).is_file(), f"Missing reference file: {ref}")
            self.assertIn(f"references/{ref}", text, f"SKILL.md missing link to references/{ref}")

    def test_all_markdown_relative_links_resolve(self) -> None:
        link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
        md_files = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "skills" / "cuda-xray").rglob("*.md"))
        broken: list[str] = []
        checked = 0
        for md in md_files:
            content = md.read_text(encoding="utf-8")
            for match in link_re.finditer(content):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel = target.split("#", 1)[0]
                if not rel:
                    continue
                checked += 1
                if not (md.parent / rel).resolve().exists():
                    broken.append(f"{md.relative_to(REPO_ROOT)} -> {target}")
        self.assertGreater(checked, 10)
        self.assertEqual(broken, [], f"Broken relative Markdown links: {broken}")

    def test_public_repo_hygiene_gate(self) -> None:
        # Check tracked files + key workspace paths for strict public-repo hygiene
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=REPO_ROOT, text=True
        ).splitlines()
        candidates: set[Path] = {REPO_ROOT / p for p in tracked}
        for folder in ("src", "tests", "skills", "docs"):
            root_sub = REPO_ROOT / folder
            if root_sub.is_dir():
                for p in root_sub.rglob("*"):
                    if p.is_file() and "__pycache__" not in p.parts:
                        candidates.add(p)
        for top in ("README.md", "pyproject.toml"):
            if (REPO_ROOT / top).is_file():
                candidates.add(REPO_ROOT / top)

        ip_re = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
        home_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+")
        ts_re = re.compile(r"\." + r"ts\.net\b", re.IGNORECASE)
        secret_re = re.compile(
            r"(?:"
            + r"ghp_[A-Za-z0-9]{20,}"
            + r"|gho_[A-Za-z0-9]{20,}"
            + r"|github_pat_[A-Za-z0-9_]{20,}"
            + r"|hf_[A-Za-z0-9]{20,}"
            + r"|AKIA[0-9A-Z]{16}"
            + r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
            + r")"
        )
        # Construct private/CGNAT IPv4 networks from integer addresses to keep literals out of source
        cgnat = ipaddress.IPv4Network((0x64400000, 10))
        rfc1918 = (
            ipaddress.IPv4Network((0x0A000000, 8)),
            ipaddress.IPv4Network((0xAC100000, 12)),
            ipaddress.IPv4Network((0xC0A80000, 16)),
        )

        violations: list[str] = []
        for path in sorted(candidates):
            if not path.is_file() or path.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".pyc"):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = path.relative_to(REPO_ROOT)
            for lineno, line in enumerate(text.splitlines(), 1):
                for m in ip_re.finditer(line):
                    try:
                        ip = ipaddress.ip_address(m.group(0))
                    except ValueError:
                        continue
                    if ip in cgnat:
                        violations.append(f"CGNAT IP {ip} at {rel}:{lineno}")
                    elif any(ip in net for net in rfc1918):
                        violations.append(f"RFC1918 IP {ip} at {rel}:{lineno}")
                if home_re.search(line):
                    violations.append(f"hardcoded home path at {rel}:{lineno}")
                if ts_re.search(line):
                    violations.append(f"tailnet hostname at {rel}:{lineno}")
                if secret_re.search(line):
                    violations.append(f"secret token pattern at {rel}:{lineno}")
        self.assertEqual(violations, [], f"Public-repo hygiene violations: {violations}")

    def test_python39_ast_and_annotation_compatibility(self) -> None:
        py_files = list((REPO_ROOT / "src").rglob("*.py")) + list((REPO_ROOT / "tests").rglob("*.py"))
        self.assertGreater(len(py_files), 15)
        issues: list[str] = []
        for p in sorted(py_files):
            src = p.read_text(encoding="utf-8")
            rel = p.relative_to(REPO_ROOT)
            try:
                tree = ast.parse(src, filename=str(rel), feature_version=(3, 9))
            except SyntaxError as exc:
                issues.append(f"{rel}: Python 3.9 syntax error: {exc}")
                continue
            has_future = any(
                isinstance(n, ast.ImportFrom)
                and n.module == "__future__"
                and any(a.name == "annotations" for a in n.names)
                for n in tree.body[:10]
            )
            if not has_future:
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        anns = [node.returns] + [
                            a.annotation
                            for a in (node.args.args + node.args.kwonlyargs + node.args.posonlyargs)
                        ]
                        for ann in anns:
                            if ann is not None and any(
                                isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
                                for sub in ast.walk(ann)
                            ):
                                issues.append(f"{rel}:{node.lineno}: PEP 604 union annotation without future annotations")
                                break
        self.assertEqual(issues, [], f"Python 3.9 compatibility issues: {issues}")

    def test_all_v02_and_v03_subcommands_registered(self) -> None:
        parser = cli.build_parser()
        sub_action = next(a for a in parser._actions if isinstance(a, cli.argparse._SubParsersAction))
        names = set(sub_action.choices.keys())
        expected_v02 = {
            "worker-status", "chip-info", "toolchain", "analyze", "profile",
            "analyze-trace", "capture", "replay", "dossier", "world-model",
            "diff-test", "pick", "read-pick", "llmprobe", "engine-benchmark",
        }
        expected_v03 = {"fabric-info", "comm-bench", "analyze-comm", "fleet", "arch-check"}
        expected_v04 = {"topo-info", "parallel-plan"}
        self.assertTrue(expected_v02.issubset(names))
        self.assertTrue(expected_v03.issubset(names))
        self.assertTrue(expected_v04.issubset(names))


class TestV03CliEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cli_fabric_info_healthy_degraded_and_out_summary(self) -> None:
        out_file = self.root / "fabric.json"
        healthy = _sample_fabric_json()
        with patch.object(cli, "probe_fabric", return_value=healthy) as mocked:
            rc, out, _ = _run_cli([
                "fabric-info", "--hca", "mlx5_0", "--chip", "gb10",
                "--require-roce", "--require-gdr", "--policy-mode", "lossy_ecn",
                "--out", str(out_file), "--json",
            ])
        self.assertEqual(rc, 0)
        summary = json.loads(out)
        self.assertEqual(summary["schema"], fabric.FABRIC_SCHEMA)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["hca_count"], 1)
        self.assertEqual(json.loads(out_file.read_text(encoding="utf-8"))["fabric_health"], "HEALTHY")
        mocked.assert_called_once_with(
            hca_filter="mlx5_0",
            chip="gb10",
            require_roce=True,
            require_gdr=True,
            policy_mode="lossy_ecn",
        )

        degraded = {**healthy, "ok": False, "fabric_health": "DEGRADED", "exit_code": 2}
        with patch.object(cli, "probe_fabric", return_value=degraded):
            rc2, out2, _ = _run_cli(["fabric-info", "--require-roce"])
        self.assertEqual(rc2, 2)
        self.assertEqual(json.loads(out2)["fabric_health"], "DEGRADED")

    def test_cli_comm_bench_nccl_log_and_tcp_fallback_gate(self) -> None:
        fab_path = self.root / "fabric.json"
        fab_path.write_text(json.dumps(_sample_fabric_json()), encoding="utf-8")
        ib_log = self.root / "nccl_ib.log"
        ib_log.write_text(_sample_nccl_log(transport="IB"), encoding="utf-8")
        tcp_log = self.root / "nccl_tcp.log"
        tcp_log.write_text(_sample_nccl_log(transport="Socket"), encoding="utf-8")
        out_path = self.root / "comm_ib.json"

        rc, out, _ = _run_cli([
            "comm-bench", "--tool", "nccl-allreduce", "--ranks", "2",
            "--fabric-json", str(fab_path), "--nccl-log", str(ib_log),
            "--min-bytes", "64K", "--max-bytes", "64M", "--iters", "20", "--warmup", "5",
            "--out", str(out_path),
        ])
        self.assertEqual(rc, 0, out)
        summary = json.loads(out)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["transport_status"], "rdma_verified")
        self.assertEqual(summary["point_count"], 4)
        full = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(full["schema"], fabric.COMM_BENCH_SCHEMA)

        # Silent TCP fallback fails closed (exit 2)
        rc_tcp, out_tcp, _ = _run_cli([
            "comm-bench", "--tool", "nccl-allreduce", "--ranks", "2",
            "--fabric-json", str(fab_path), "--nccl-log", str(tcp_log),
        ])
        self.assertEqual(rc_tcp, 2)
        res_tcp = json.loads(out_tcp)
        self.assertTrue(res_tcp["diagnostics"]["tcp_fallback_detected"])

        # Explicit --allow-tcp allows diagnostic exit 0 while still recording socket transport
        rc_allow, out_allow, _ = _run_cli([
            "comm-bench", "--tool", "nccl-allreduce", "--ranks", "2",
            "--fabric-json", str(fab_path), "--nccl-log", str(tcp_log), "--allow-tcp",
        ])
        self.assertEqual(rc_allow, 0)
        self.assertEqual(json.loads(out_allow)["transport_status"], "socket")

    def test_cli_comm_bench_perftest_and_ibverbs_ring_ledger(self) -> None:
        fab_path = self.root / "fabric.json"
        fab_path.write_text(json.dumps(_sample_fabric_json()), encoding="utf-8")
        pt_log = self.root / "ib_write_bw.log"
        pt_log.write_text(_sample_perftest_log(), encoding="utf-8")

        rc_pt, out_pt, _ = _run_cli([
            "comm-bench", "--tool", "ib_write_bw", "--fabric-json", str(fab_path),
            "--perftest-log", str(pt_log), "--hca", "mlx5_0", "--gid-index", "3",
            "--peer-host", "node-b.example.internal",
        ])
        self.assertEqual(rc_pt, 0, out_pt)
        pt_res = json.loads(out_pt)
        self.assertEqual(pt_res["tool_family"], "rdma_perftest")
        self.assertEqual(len(pt_res["points"]), 3)

        ledger_path = self.root / "ring_ledger.json"
        ledger_path.write_text(json.dumps({
            "schema": fabric.IBVERBS_LEDGER_SCHEMA,
            "collective": "all_reduce",
            "ranks": 2,
            "qp_generation": 1,
            "operations": [
                {
                    "step": 0,
                    "rank": 0,
                    "peer": 1,
                    "opcode": "RDMA_WRITE_WITH_IMM",
                    "wr_seq": 0,
                    "qp_generation": 1,
                    "payload_bytes": 1048576,
                    "time_us": 60.0,
                    "completion_status": "IBV_WC_SUCCESS",
                    "receiver_verified": True,
                    "receiver_wr_seq": 0,
                    "checksum_ok": True,
                },
                {
                    "step": 0,
                    "rank": 1,
                    "peer": 0,
                    "opcode": "RDMA_WRITE_WITH_IMM",
                    "wr_seq": 0,
                    "qp_generation": 1,
                    "payload_bytes": 1048576,
                    "time_us": 62.0,
                    "completion_status": "IBV_WC_SUCCESS",
                    "receiver_verified": True,
                    "receiver_wr_seq": 0,
                    "checksum_ok": True,
                },
            ],
        }), encoding="utf-8")
        # Tool defaults to ibverbs-ring when --ledger-json is passed
        rc_lg, out_lg, _ = _run_cli(["comm-bench", "--ledger-json", str(ledger_path), "--fabric-json", str(fab_path)])
        self.assertEqual(rc_lg, 0, out_lg)
        self.assertEqual(json.loads(out_lg)["tool_family"], "ibverbs_ring")

    def test_cli_comm_bench_compare_parent_candidate_and_errors(self) -> None:
        fab = _sample_fabric_json()
        p_res = fabric.run_comm_bench(
            tool="nccl-allreduce", fabric_info=fab, ranks=2, nccl_log_text=_sample_nccl_log(transport="IB")
        )
        c_res = fabric.run_comm_bench(
            tool="nccl-allreduce", fabric_info=fab, ranks=2, nccl_log_text=_sample_nccl_log(transport="IB")
        )
        pt_res = fabric.run_comm_bench(
            tool="ib_write_bw", fabric_info=fab, perftest_log_text=_sample_perftest_log()
        )
        p_file = self.root / "parent.json"
        c_file = self.root / "cand.json"
        pt_file = self.root / "perftest.json"
        p_file.write_text(json.dumps(p_res), encoding="utf-8")
        c_file.write_text(json.dumps(c_res), encoding="utf-8")
        pt_file.write_text(json.dumps(pt_res), encoding="utf-8")

        rc_ok, out_ok, _ = _run_cli(["comm-bench", "--compare-parent", str(p_file), "--compare-candidate", str(c_file)])
        self.assertEqual(rc_ok, 0)
        self.assertTrue(json.loads(out_ok)["comparable"])

        rc_mis, out_mis, _ = _run_cli(["comm-bench", "--compare-parent", str(p_file), "--compare-candidate", str(pt_file)])
        self.assertEqual(rc_mis, 2)
        self.assertEqual(json.loads(out_mis)["code"], "COMM_TOOL_MISMATCH")

        rc_one, _, err_one = _run_cli(["comm-bench", "--compare-parent", str(p_file)])
        self.assertEqual(rc_one, 1)
        self.assertIn("--compare-candidate", err_one)

        rc_notool, _, _ = _run_cli(["comm-bench"])
        self.assertEqual(rc_notool, 1)

    def test_cli_comm_bench_p0_tool_mismatch_doca_log_and_conflicting_logs(self) -> None:
        fab_path = self.root / "fabric.json"
        fab_path.write_text(json.dumps(_sample_fabric_json()), encoding="utf-8")
        pt_log = self.root / "rdma.log"
        pt_log.write_text(_sample_perftest_log(), encoding="utf-8")
        nccl_log = self.root / "nccl.log"
        nccl_log.write_text(_sample_nccl_log(transport="IB"), encoding="utf-8")
        doca_log = self.root / "doca.log"
        doca_log.write_text(
            "DOCA Perftest (doca_perftest) - RDMA Write BW\n"
            "#bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]\n"
            "16777216   500            194.00             192.00               0.0014\n",
            encoding="utf-8",
        )

        # --tool nccl-allreduce --perftest-log rdma.log MUST exit 2 with COMM_TOOL_MISMATCH
        rc_mix, out_mix, _ = _run_cli([
            "comm-bench", "--tool", "nccl-allreduce", "--fabric-json", str(fab_path), "--perftest-log", str(pt_log)
        ])
        self.assertEqual(rc_mix, 2)
        d_mix = json.loads(out_mix)
        self.assertFalse(d_mix["ok"])
        self.assertFalse(d_mix["authorized_for_dossier"])
        self.assertIn("COMM_TOOL_MISMATCH", d_mix["diagnostics"]["codes"])
        self.assertEqual(d_mix["points"], [])

        # --tool ib-write-bw --doca-log doca.log MUST exit 2 with COMM_TOOL_MISMATCH
        rc_d_bad, out_d_bad, _ = _run_cli([
            "comm-bench", "--tool", "ib-write-bw", "--fabric-json", str(fab_path), "--doca-log", str(doca_log)
        ])
        self.assertEqual(rc_d_bad, 2)
        self.assertIn("COMM_TOOL_MISMATCH", json.loads(out_d_bad)["diagnostics"]["codes"])

        # --tool doca-perftest --doca-log doca.log passes cleanly (exit 0)
        rc_d_ok, out_d_ok, _ = _run_cli([
            "comm-bench", "--tool", "doca-perftest", "--fabric-json", str(fab_path), "--doca-log", str(doca_log)
        ])
        self.assertEqual(rc_d_ok, 0, out_d_ok)
        self.assertEqual(json.loads(out_d_ok)["tool_family"], "doca_perftest")

        # Conflicting multiple log flags (--nccl-log + --perftest-log) fail closed (exit 2)
        rc_multi, out_multi, _ = _run_cli([
            "comm-bench", "--tool", "nccl-allreduce", "--fabric-json", str(fab_path),
            "--nccl-log", str(nccl_log), "--perftest-log", str(pt_log),
        ])
        self.assertEqual(rc_multi, 2)
        self.assertIn("COMM_TOOL_MISMATCH", json.loads(out_multi)["diagnostics"]["codes"])

    def test_cli_comm_bench_json_p0_repro_matrix(self) -> None:
        fab_path = self.root / "fab.json"
        fab_path.write_text(json.dumps({
            "schema": "cuda-xray-fabric/1",
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [{"name": "roce0", "state": "ACTIVE", "active_speed_gbps": 200, "theoretical_line_rate_gbs": 25}],
        }), encoding="utf-8")
        cases = {
            "control": [{"bytes": 16777216, "bw_gbs": 24, "tool_family": "doca_perftest"}],
            "avg": [{"bytes": 16777216, "bw_avg_gbs": 32}],
            "empty": [{"bytes": 16777216}],
            "rdma": [{"bytes": 16777216, "bw_gbs": 22, "tool_family": "rdma_perftest"}],
        }
        out_files: dict[str, Path] = {}
        results: dict[str, tuple[int, dict]] = {}
        for name, payload in cases.items():
            in_p = self.root / f"{name}.json"
            in_p.write_text(json.dumps(payload), encoding="utf-8")
            rc, out, _ = _run_cli([
                "comm-bench", "--tool", "doca-perftest", "--doca-log", str(in_p), "--fabric-json", str(fab_path)
            ])
            res_obj = json.loads(out)
            rep_p = self.root / f"{name}_report.json"
            rep_p.write_text(out, encoding="utf-8")
            out_files[name] = rep_p
            results[name] = (rc, res_obj)

        # control passes and self-compares at 1.0
        rc_c, d_c = results["control"]
        self.assertEqual(rc_c, 0)
        self.assertTrue(d_c["ok"] and d_c["authorized_for_dossier"])
        self.assertAlmostEqual(d_c["roofline"]["peak_busbw_gbs"], 24.0, places=4)
        rc_cmp_c, out_cmp_c, _ = _run_cli([
            "comm-bench", "--compare-parent", str(out_files["control"]), "--compare-candidate", str(out_files["control"])
        ])
        self.assertEqual(rc_cmp_c, 0)
        self.assertTrue(json.loads(out_cmp_c)["comparable"])
        self.assertAlmostEqual(json.loads(out_cmp_c)["peak_busbw_ratio"], 1.0, places=6)

        # avg fails with IMPOSSIBLE_DIRECTIONAL_RATE (32.0 GB/s, 128%)
        rc_a, d_a = results["avg"]
        self.assertEqual(rc_a, 2)
        self.assertFalse(d_a["ok"] or d_a["authorized_for_dossier"])
        self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", d_a["diagnostics"]["codes"])
        self.assertAlmostEqual(d_a["roofline"]["peak_busbw_gbs"], 32.0, places=2)
        self.assertAlmostEqual(d_a["roofline"]["line_rate_efficiency_pct"], 128.0, places=2)

        # empty fails with NO_BENCHMARK_POINTS and empty points
        rc_e, d_e = results["empty"]
        self.assertEqual(rc_e, 2)
        self.assertFalse(d_e["ok"] or d_e["authorized_for_dossier"])
        self.assertEqual(d_e["points"], [])

        # rdma row under doca-perftest fails with COMM_TOOL_MISMATCH and empty points
        rc_r, d_r = results["rdma"]
        self.assertEqual(rc_r, 2)
        self.assertFalse(d_r["ok"] or d_r["authorized_for_dossier"])
        self.assertIn("COMM_TOOL_MISMATCH", d_r["diagnostics"]["codes"])
        self.assertEqual(d_r["points"], [])

        # Comparing control against avg, empty, or rdma all fail closed (exit 2, comparable=False)
        for bad_name in ("avg", "empty", "rdma"):
            rc_cmp, out_cmp, _ = _run_cli([
                "comm-bench", "--compare-parent", str(out_files["control"]),
                "--compare-candidate", str(out_files[bad_name]),
            ])
            self.assertEqual(rc_cmp, 2)
            self.assertFalse(json.loads(out_cmp)["comparable"])

    def test_cli_comm_bench_pass3_conflicting_units_and_time_repro(self) -> None:
        fab_path = self.root / "fab_p3.json"
        fab_path.write_text(json.dumps({
            "schema": "cuda-xray-fabric/1",
            "ok": True,
            "fabric_health": "HEALTHY",
            "hcas": [{"name": "roce0", "state": "ACTIVE", "active_speed_gbps": 200, "theoretical_line_rate_gbs": 25}],
        }), encoding="utf-8")
        cases = {
            "control": [{"bytes": 16777216, "bw_avg_gbs": 24, "bw_avg_gbps": 192}],
            "solo": [{"bytes": 16777216, "bw_avg_gbps": 256}],
            "both": [{"bytes": 16777216, "bw_avg_gbs": 24, "bw_avg_gbps": 256}],
            "time": [{"bytes": 16777216, "bw_avg_gbs": 24, "time_us": 524.288}],
        }
        rep_files: dict[str, Path] = {}
        for name, payload in cases.items():
            in_p = self.root / f"p3_{name}.json"
            in_p.write_text(json.dumps(payload), encoding="utf-8")
            rc, out, _ = _run_cli([
                "comm-bench", "--tool", "doca-perftest", "--doca-log", str(in_p), "--fabric-json", str(fab_path)
            ])
            rep_p = self.root / f"p3_{name}_rep.json"
            rep_p.write_text(out, encoding="utf-8")
            rep_files[name] = rep_p
            d = json.loads(out)
            if name == "control":
                self.assertEqual(rc, 0)
                self.assertTrue(d["ok"] and d["authorized_for_dossier"])
                self.assertAlmostEqual(d["roofline"]["peak_busbw_gbs"], 24.0, places=4)
                self.assertAlmostEqual(d["roofline"]["line_rate_efficiency_pct"], 96.0, places=2)
            else:
                self.assertEqual(rc, 2, name)
                self.assertFalse(d["ok"] or d["authorized_for_dossier"], name)
                self.assertIn("IMPOSSIBLE_DIRECTIONAL_RATE", d["diagnostics"]["codes"], name)
                self.assertAlmostEqual(d["roofline"]["peak_busbw_gbs"], 32.0, places=2)
                self.assertAlmostEqual(d["roofline"]["line_rate_efficiency_pct"], 128.0, places=2)

        rc_self, out_self, _ = _run_cli([
            "comm-bench", "--compare-parent", str(rep_files["control"]), "--compare-candidate", str(rep_files["control"])
        ])
        self.assertEqual(rc_self, 0)
        self.assertTrue(json.loads(out_self)["comparable"])
        self.assertAlmostEqual(json.loads(out_self)["peak_busbw_ratio"], 1.0, places=6)

        for bad_name in ("solo", "both", "time"):
            rc_c, out_c, _ = _run_cli([
                "comm-bench", "--compare-parent", str(rep_files["control"]),
                "--compare-candidate", str(rep_files[bad_name]),
            ])
            self.assertEqual(rc_c, 2, bad_name)
            self.assertFalse(json.loads(out_c)["comparable"], bad_name)

    def test_cli_analyze_comm_verified_unverified_and_nic_counters(self) -> None:
        r0 = self.root / "rank0.csv"
        r1 = self.root / "rank1.csv"
        r0.write_text(_sample_rank_csv(0, 0), encoding="utf-8")
        r1.write_text(_sample_rank_csv(0, 0), encoding="utf-8")
        cs = self.root / "clock_sync.json"
        cs.write_text(json.dumps(_sample_clock_sync_receipt()), encoding="utf-8")
        nic_csv = self.root / "rank0_nic.csv"
        nic_csv.write_text("counter,delta\nport_rcv_errors,0\n", encoding="utf-8")
        nic_json = self.root / "rank1_nic.json"
        nic_json.write_text(json.dumps({"port_rcv_errors": 0}), encoding="utf-8")
        out_file = self.root / "comm_analysis.json"

        rc, out, _ = _run_cli([
            "analyze-comm",
            "--rank-trace", f"rank0={r0}",
            "--rank-trace", f"rank1={r1}",
            "--clock-sync-receipt", str(cs),
            "--max-skew-us", "500",
            "--nic-counters", f"rank0={nic_csv}",
            "--nic-counters", f"rank1={nic_json}",
            "--out", str(out_file),
            "--json",
        ])
        self.assertEqual(rc, 0, out)
        summ = json.loads(out)
        self.assertTrue(summ["ok"])
        self.assertTrue(summ["authorized_for_dossier"])
        self.assertTrue(summ["clock_sync_verified"])
        self.assertEqual(json.loads(out_file.read_text(encoding="utf-8"))["schema"], comm_analyzer.COMM_ANALYSIS_SCHEMA)

        # Missing clock-sync receipt fails closed (exit 2)
        rc_unv, out_unv, _ = _run_cli(["analyze-comm", "--rank-trace", f"rank0={r0}", "--rank-trace", f"rank1={r1}"])
        self.assertEqual(rc_unv, 2)
        self.assertFalse(json.loads(out_unv)["authorized_for_dossier"])

        # --allow-unverified-skew returns diagnostic exit 0, still unauthorized for dossier
        rc_diag, out_diag, _ = _run_cli([
            "analyze-comm", "--rank-trace", f"rank0={r0}", "--rank-trace", f"rank1={r1}", "--allow-unverified-skew"
        ])
        self.assertEqual(rc_diag, 0)
        res_diag = json.loads(out_diag)
        self.assertFalse(res_diag["authorized_for_dossier"])
        self.assertFalse(res_diag["clock_sync"]["verified"])

    def test_cli_fleet_validate_and_plan_including_cross_site_exit_3(self) -> None:
        cfg = _sample_fleet_dict()
        fpath = self.root / "fleet.json"
        fpath.write_text(json.dumps(cfg), encoding="utf-8")

        rc_val, out_val, _ = _run_cli(["fleet", "validate", "--fleet", str(fpath)])
        self.assertEqual(rc_val, 0, out_val)
        vdata = json.loads(out_val)
        self.assertTrue(vdata["ok"])
        self.assertEqual(vdata["node_count"], 2)

        rc_plan, out_plan, _ = _run_cli([
            "fleet", "plan", "--fleet", str(fpath), "--cluster", "pair_a", "--probed-rtt-ms", "0.1"
        ])
        self.assertEqual(rc_plan, 0, out_plan)
        pdata = json.loads(out_plan)
        self.assertEqual(pdata["schema"], fleet.FLEET_PLAN_SCHEMA)
        self.assertEqual(pdata["targets"], ["node_a", "node_b"])
        self.assertTrue(pdata["plan_sha256"])

        # High probed RTT triggers physics block (exit 3)
        rc_rtt, out_rtt, _ = _run_cli([
            "fleet", "plan", "--fleet", str(fpath), "--cluster", "pair_a", "--probed-rtt-ms", "15.0"
        ])
        self.assertEqual(rc_rtt, 3)
        self.assertEqual(json.loads(out_rtt)["code"], "CROSS_SITE_COLLECTIVE_BLOCKED")

        # WAN transport triggers exit 3 on validate and plan
        bad_cfg = _sample_fleet_dict()
        bad_cfg["clusters"]["pair_a"]["transport"] = "wan"
        bad_path = self.root / "bad_fleet.json"
        bad_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
        rc_bval, out_bval, _ = _run_cli(["fleet", "validate", "--fleet", str(bad_path)])
        self.assertEqual(rc_bval, 3)
        self.assertEqual(json.loads(out_bval)["code"], "CROSS_SITE_COLLECTIVE_BLOCKED")

    def test_cli_fleet_runtime_subcommands_and_out_dir(self) -> None:
        cfg = _sample_fleet_dict()
        fpath = self.root / "fleet.json"
        fpath.write_text(json.dumps(cfg), encoding="utf-8")
        out_dir = self.root / "fleet_out"

        captured_args: list[tuple[str, list[str]]] = []

        def fake_ssh_run(self_ssh, node, command, *, connect_s=10, timeout_s=300):
            if command[0] == "python3":
                phase = command[3]
                run_id = command[4]
                if phase == "cleanup":
                    return {"ok": True, "run_id": run_id, "group_empty": True, "released": True}
                if phase == "execute":
                    # command = ["python3", "-m", "cuda_xray.fleet", phase, run_id, lock, timeout, dev, bin, subcmd, ...]
                    captured_args.append((command[9], list(command[10:])))
                return {"ok": True, "safe_to_benchmark": True, "reservation_blocked": False}
            captured_args.append((command[1], list(command[2:])))
            return {"ok": True, "safe_to_benchmark": True, "reservation_blocked": False}

        with patch.object(fleet.SSHTransport, "run", fake_ssh_run):
            rc_st, _, _ = _run_cli(["fleet", "status", "--fleet", str(fpath), "--site", "site_a", "--out-dir", str(out_dir)])
            self.assertEqual(rc_st, 0)
            self.assertTrue((out_dir / "fleet_status.json").is_file())
            self.assertTrue((out_dir / "node_a.json").is_file())

            rc_fb, _, _ = _run_cli(["fleet", "fabric", "--fleet", str(fpath), "--node", "node_a"])
            self.assertEqual(rc_fb, 0)

            rc_pr, _, _ = _run_cli([
                "fleet", "profile", "--fleet", str(fpath), "--node", "node_a",
                "--", "--chip", "gb10", "--", "./my_bench",
            ])
            self.assertEqual(rc_pr, 0)

            rc_pk, _, _ = _run_cli([
                "fleet", "pick", "--fleet", str(fpath), "--node", "node_a",
                "--spec", "s.json", "--diff-receipt", "r.json",
            ])
            self.assertEqual(rc_pk, 0)

            rc_cb, _, _ = _run_cli([
                "fleet", "comm-bench", "--fleet", str(fpath), "--cluster", "pair_a",
                "--tool", "nccl-allreduce", "--probed-rtt-ms", "0.05",
            ])
            self.assertEqual(rc_cb, 0)

        # Verify missing required selectors fail with exit 1
        self.assertEqual(_run_cli(["fleet", "profile", "--fleet", str(fpath)])[0], 1)
        self.assertEqual(_run_cli(["fleet", "pick", "--fleet", str(fpath)])[0], 1)
        self.assertEqual(_run_cli(["fleet", "comm-bench", "--fleet", str(fpath)])[0], 1)

        # Verify inner `--` was preserved for profile passthrough
        prof_calls = [args for cmd, args in captured_args if cmd == "profile"]
        self.assertEqual(prof_calls, [["--chip", "gb10", "--", "./my_bench"]])

    def test_fleet_remote_command_builders_roundtrip_with_cli_parser(self) -> None:
        parser = cli.build_parser()
        cfg = _sample_fleet_dict()
        node = cfg["nodes"]["node_a"]

        # 1. Exact worker-status command built by fleet._status_command
        ws_cmd = fleet._status_command(node)
        self.assertEqual(ws_cmd[0], "cuda-xray")
        ws_ns = parser.parse_args(ws_cmd[1:])
        self.assertTrue(ws_ns.strict_inventory)
        self.assertEqual(ws_ns.lock_path, node["gpu_lock_path"])
        self.assertEqual(ws_ns.device_uuid, node["device_uuid"])
        self.assertEqual(json.loads(ws_ns.reservation_cmd), node["reservation_check_cmd"])

        # 2. Every remote command constructed by fleet._run for fabric, profile, pick, comm-bench
        observed_cli_argvs: list[list[str]] = []

        def intercept_run(self_ssh, node_obj, command, *, connect_s=10, timeout_s=300):
            if command[0] == "python3":
                phase = command[3]
                if phase == "cleanup":
                    return {"ok": True, "run_id": command[4], "group_empty": True, "released": True}
                # command[8:] is [cuda_xray_bin, subcmd, ...]; command[9:] is [subcmd, ...]
                observed_cli_argvs.append(list(command[9:]))
                return {"ok": True, "safe_to_benchmark": True, "reservation_blocked": False}
            observed_cli_argvs.append(list(command[1:]))
            return {"ok": True, "safe_to_benchmark": True, "reservation_blocked": False}

        with patch.object(fleet.SSHTransport, "run", intercept_run):
            self.assertTrue(fleet.run_fleet_status(cfg, node="node_a")["ok"])
            self.assertTrue(fleet.run_fleet_fabric(cfg, node="node_a")["ok"])
            self.assertTrue(fleet.run_fleet_profile(cfg, "node_a", args=["--chip", "gb10", "--", "./bench"])["ok"])
            self.assertTrue(
                fleet.run_fleet_pick(cfg, "node_a", args=["--spec", "s.json", "--diff-receipt", "r.json"])["ok"]
            )
            self.assertTrue(
                fleet.run_fleet_comm_bench(cfg, "pair_a", args=["--tool", "nccl-allreduce", "--ranks", "2"])["ok"]
            )

        seen_subcmds = set()
        for argv in observed_cli_argvs:
            ns = parser.parse_args(argv)
            seen_subcmds.add(ns.command)
        self.assertEqual(seen_subcmds, {"worker-status", "fabric-info", "profile", "pick", "comm-bench"})

    def test_cli_worker_status_strict_inventory_and_reservation_cmd(self) -> None:
        lock = str(self.root / "gpu.lock")
        # Clear GPU + clear reservation hook -> exit 0
        clear_runner = lambda cmd, **kw: (
            _completed("") if "--query-compute-apps" in " ".join(cmd)
            else _completed("0,GPU-11111111-2222-3333-4444-555555555555,0,12,8192") if "--query-gpu" in " ".join(cmd)
            else _completed(json.dumps({"reserved": False}))
        )
        with patch.object(gpu_guard, "_default_run", side_effect=clear_runner):
            rc_ok, out_ok, _ = _run_cli([
                "worker-status", "--strict-inventory", "--lock-path", lock,
                "--device-uuid", "GPU-11111111-2222-3333-4444-555555555555",
                "--reservation-cmd", json.dumps(["check-res", "--json"]),
                "--reservation-timeout-s", "5",
            ])
        self.assertEqual(rc_ok, 0, out_ok)
        d_ok = json.loads(out_ok)
        self.assertTrue(d_ok["safe_to_benchmark"])
        self.assertFalse(d_ok["reservation_blocked"])

        # Reserved hook -> exit 2
        reserved_runner = lambda cmd, **kw: (
            _completed("") if "--query-compute-apps" in " ".join(cmd)
            else _completed("0,GPU-11111111-2222-3333-4444-555555555555,0,12,8192") if "--query-gpu" in " ".join(cmd)
            else _completed(json.dumps({"reserved": True, "reason": "booked"}))
        )
        with patch.object(gpu_guard, "_default_run", side_effect=reserved_runner):
            rc_res, out_res, _ = _run_cli([
                "worker-status", "--strict-inventory", "--lock-path", lock,
                "--reservation-cmd", json.dumps(["check-res", "--json"]),
            ])
        self.assertEqual(rc_res, 2)
        d_res = json.loads(out_res)
        self.assertTrue(d_res["reservation_blocked"])
        self.assertFalse(d_res["safe_to_benchmark"])

        # Malformed JSON --reservation-cmd still emits JSON receipt and fails closed (exit 2)
        with patch.object(gpu_guard, "_default_run", side_effect=clear_runner):
            rc_bad, out_bad, _ = _run_cli([
                "worker-status", "--strict-inventory", "--lock-path", lock,
                "--reservation-cmd", "{not-json",
            ])
        self.assertEqual(rc_bad, 2)
        self.assertTrue(json.loads(out_bad)["reservation_blocked"])

    def test_cli_arch_check_ptx_shifts_smem_and_mem_pressure(self) -> None:
        ptx_path = self.root / "k.ptx"
        ptx_path.write_text(".version 9.1\n.target sm_120\n.visible .entry k_main() { ret; }\n", encoding="utf-8")
        out_path = self.root / "arch.json"

        rc, out, _ = _run_cli([
            "arch-check",
            "--input", str(ptx_path),
            "--entry", "k_main",
            "--source-chip", "rtx_5090",
            "--source-host-isa", "x86_64",
            "--target-chip", "gb10",
            "--target-arch", "sm_121a",
            "--target-host-isa", "x86_64",
            "--grid-ctas", "192",
            "--resident-ctas-per-sm", "1",
            "--dynamic-smem-bytes", "49152",
            "--out", str(out_path),
        ])
        self.assertEqual(rc, 0, out)
        summ = json.loads(out)
        self.assertTrue(summ["portable"])
        self.assertFalse(summ["runtime_verified"])
        full = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(full["shifts"]["wave_quantization"]["target_eff_pct"], 100.0)

        # Exceeding SMEM limit via --dynamic-smem-bytes fails closed (exit 2)
        rc_smem, out_smem, _ = _run_cli([
            "arch-check", "--target-chip", "gb10", "--dynamic-smem-bytes", "101377"
        ])
        self.assertEqual(rc_smem, 2)
        self.assertFalse(json.loads(out_smem)["ok"])

        # Swap in --mem-pressure-json fails closed (exit 2)
        mp_file = self.root / "mem.json"
        mp_file.write_text(json.dumps({"swap_in_bytes": 4096}), encoding="utf-8")
        rc_mp, out_mp, _ = _run_cli([
            "arch-check", "--target-chip", "gb10", "--mem-pressure-json", str(mp_file)
        ])
        self.assertEqual(rc_mp, 2)
        self.assertFalse(json.loads(out_mp)["ok"])

    def test_cli_arch_check_receipt_binding_and_analyze_json(self) -> None:
        spec = _make_spec(self.root)
        spec["device"].update(host_isa="x86_64", chip="rtx_5090")
        with patch("platform.machine", return_value="x86_64"):
            receipt = diff_tester.run_diff_test(spec, exec_fn=_good_exec)
        r_path = self.root / "diff_receipt.json"
        r_path.write_text(json.dumps(receipt), encoding="utf-8")

        rc_match, out_match, _ = _run_cli([
            "arch-check",
            "--receipt", str(r_path),
            "--target-chip", "rtx_5090",
            "--target-arch", "sm_120a",
            "--target-host-isa", "amd64",
            "--target-device-uuid", spec["device"]["device_uuid"],
        ])
        self.assertEqual(rc_match, 0, out_match)

        rc_cross, out_cross, _ = _run_cli([
            "arch-check",
            "--receipt", str(r_path),
            "--target-chip", "gb10",
            "--target-arch", "sm_121a",
            "--target-host-isa", "aarch64",
            "--target-device-uuid", "GPU-99999999-9999-9999-9999-999999999999",
        ])
        self.assertEqual(rc_cross, 2)
        codes = {f["code"] for f in json.loads(out_cross)["findings"]}
        self.assertIn("CROSS_ARCH_RECEIPT_REJECTED", codes)

        an_path = self.root / "analyze.json"
        an_path.write_text(json.dumps({
            "ok": True,
            "arch": "sm_120a",
            "input_kind": "cubin",
            "kernels": [{"kernel": "k_fast"}],
        }), encoding="utf-8")
        rc_an, out_an, _ = _run_cli([
            "arch-check", "--analyze-json", str(an_path), "--target-arch", "sm_121a"
        ])
        self.assertEqual(rc_an, 2)
        self.assertFalse(json.loads(out_an)["portable"])

    def test_cli_dossier_comm_json_fabric_json_host_isa_and_world_model(self) -> None:
        r0 = self.root / "r0.csv"
        r1 = self.root / "r1.csv"
        r0.write_text(_sample_rank_csv(), encoding="utf-8")
        r1.write_text(_sample_rank_csv(), encoding="utf-8")
        comm_res = comm_analyzer.analyze_comm(
            {"rank0": str(r0), "rank1": str(r1)},
            clock_sync_receipt=_sample_clock_sync_receipt(),
        )
        self.assertTrue(comm_res["authorized_for_dossier"])
        comm_path = self.root / "comm.json"
        comm_path.write_text(json.dumps(comm_res), encoding="utf-8")
        fab_path = self.root / "fab.json"
        fab_path.write_text(json.dumps(_sample_fabric_json()), encoding="utf-8")
        prof_path = self.root / "prof.json"
        prof_path.write_text(json.dumps({
            "schema": "cuda-xray-profile/1",
            "ok": True,
            "timeline": {
                "ok": True,
                "whole_application_e2e_established": True,
                "gpu_trace_span_established": True,
                "multi_device": False,
                "host_gap_pct": 4.0,
                "overlap_ratio": 1.0,
                "app_wall_us": 10000.0,
                "top_kernels": [
                    {
                        "kernel": "ncclDevKernel_AllReduce_RING_LL",
                        "short_name": "ncclDevKernel_AllReduce_RING_LL",
                        "exclusive_us": 2400.0,
                        "exclusive_share_pct": 30.0,
                        "app_e2e_share_pct": 24.0,
                        "gpu_span_share_pct": 30.0,
                    }
                ],
            },
            "kernel_metrics": {
                "ok": True,
                "kernel": "ncclDevKernel_AllReduce_RING_LL",
                "sol_bw_pct": 91.0,
                "sol_compute_pct": 25.0,
            },
        }), encoding="utf-8")
        wm_path = self.root / "wm.json"
        dos_json = self.root / "dos.json"

        # comm_opt clears the 88% SOL veto when comm_analysis is verified and active
        rc, out, _ = _run_cli([
            "dossier",
            "--kernel", "ncclDevKernel_AllReduce_RING_LL",
            "--chip", "gb10",
            "--profile-json", str(prof_path),
            "--comm-json", str(comm_path),
            "--fabric-json", str(fab_path),
            "--expected-host-isa", "aarch64",
            "--observed-host-isa", "arm64",
            "--world-model", str(wm_path),
            "--hypothesis", "overlap allreduce chunks with backward GEMM",
            "--hypothesis-class", "comm_opt",
            "--json-out", str(dos_json),
            "--json",
        ])
        self.assertEqual(rc, 0, out)
        d = json.loads(out)
        self.assertTrue(d["authorized"])
        self.assertEqual(d["comm_regime"], "COMM_BOUND")
        self.assertEqual(d["fabric_summary"]["fabric_health"], "HEALTHY")

        # Mismatched host ISA fails closed (exit 3)
        rc_isa, out_isa, _ = _run_cli([
            "dossier",
            "--kernel", "ncclDevKernel_AllReduce_RING_LL",
            "--chip", "gb10",
            "--profile-json", str(prof_path),
            "--comm-json", str(comm_path),
            "--expected-host-isa", "aarch64",
            "--observed-host-isa", "x86_64",
            "--world-model", str(wm_path),
            "--hypothesis-class", "topology",
            "--json",
        ])
        self.assertEqual(rc_isa, 3)
        self.assertEqual(json.loads(out_isa)["gate"]["status"], "BLOCK_IDENTITY_MISMATCH")

        # world-model add accepts comm_opt and topology kinds
        rc_wm, out_wm, _ = _run_cli([
            "world-model", "add", "--file", str(wm_path),
            "--target", "ncclDevKernel_AllReduce_RING_LL",
            "--dossier-json", str(dos_json),
            "--id", "c1", "--kind", "comm_opt",
            "--hypothesis", "bucket fusion", "--status", "KEEP",
        ])
        self.assertEqual(rc_wm, 0, out_wm)
        self.assertEqual(json.loads(out_wm)["attempts"], 1)

    def test_cli_diff_test_pick_and_read_pick_host_isa_and_chip_binding(self) -> None:
        runner = _write_affirmative_runner(self.root / "runner.py")
        spec = _make_recheck_spec(self.root, runner)
        spec["device"].update(
            device_index=0,
            device_uuid="GPU-1ab00000-0000-0000-0000-000000000000",
            chip="rtx_5090",
        )
        spec_path = self.root / "spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        receipt_path = self.root / "diff_receipt.json"
        cache_path = self.root / "pick_cache.json"

        # diff-test with matching --expected-host-isa / --expected-chip
        with patch("platform.machine", return_value="x86_64"), patch.object(
            cli, "run_diff_test", wraps=diff_tester.run_diff_test
        ):
            with patch.object(diff_tester, "_subprocess_variant_exec", side_effect=lambda *a, **kw: (True, b"", None, "")):
                pass
        # Use direct CLI call with patched exec_fn via run_diff_test wrapper
        orig_diff = diff_tester.run_diff_test
        with patch("platform.machine", return_value="x86_64"), patch.object(
            cli,
            "run_diff_test",
            side_effect=lambda s, **kw: orig_diff(s, exec_fn=_good_exec, **kw),
        ):
            rc_dt, out_dt, _ = _run_cli([
                "diff-test", "--spec", str(spec_path),
                "--expected-host-isa", "amd64", "--expected-chip", "rtx_5090",
                "--out", str(receipt_path),
            ])
            self.assertEqual(rc_dt, 0, out_dt)

            # Wrong expected host ISA fails closed (exit 2)
            rc_dt_bad, _, _ = _run_cli([
                "diff-test", "--spec", str(spec_path),
                "--expected-host-isa", "aarch64", "--expected-chip", "rtx_5090",
            ])
            self.assertEqual(rc_dt_bad, 2)

        # pick with matching vs mismatched --expected-host-isa / --expected-chip
        orig_pick = pick.run_pick
        with patch("platform.machine", return_value="x86_64"), patch.object(
            cli,
            "run_pick",
            side_effect=lambda s, **kw: orig_pick(s, bench_fn=_good_bench_slot, **kw),
        ):
            rc_pk_bad, _, _ = _run_cli([
                "pick", "--spec", str(spec_path), "--diff-receipt", str(receipt_path),
                "--rounds", "2", "--cache", str(cache_path),
                "--expected-host-isa", "aarch64", "--expected-chip", "rtx_5090",
            ])
            self.assertEqual(rc_pk_bad, 2)
            self.assertFalse(cache_path.exists())

            rc_pk_ok, out_pk_ok, _ = _run_cli([
                "pick", "--spec", str(spec_path), "--diff-receipt", str(receipt_path),
                "--rounds", "2", "--cache", str(cache_path),
                "--expected-host-isa", "x86_64", "--expected-chip", "rtx_5090",
            ])
            self.assertEqual(rc_pk_ok, 0, out_pk_ok)
            pk_res = json.loads(out_pk_ok)

        # read-pick with matching vs mismatched --expected-host-isa / --expected-chip
        rc_rp_ok, out_rp_ok, _ = _run_cli([
            "read-pick",
            "--spec-id", spec["id"],
            "--sm", "sm_120a",
            "--spec", str(spec_path),
            "--workload-digest", pk_res["workload_digest"],
            "--expected-sha256", pk_res["winner_binary_sha256"],
            "--expected-host-isa", "AMD64",
            "--expected-chip", "rtx_5090",
            "--cache", str(cache_path),
        ])
        self.assertEqual(rc_rp_ok, 0, out_rp_ok)
        self.assertTrue(json.loads(out_rp_ok)["found"])

        rc_rp_bad, out_rp_bad, _ = _run_cli([
            "read-pick",
            "--spec-id", spec["id"],
            "--sm", "sm_120a",
            "--spec", str(spec_path),
            "--workload-digest", pk_res["workload_digest"],
            "--expected-sha256", pk_res["winner_binary_sha256"],
            "--expected-host-isa", "aarch64",
            "--expected-chip", "rtx_5090",
            "--cache", str(cache_path),
        ])
        self.assertEqual(rc_rp_bad, 1)
        self.assertFalse(json.loads(out_rp_bad)["found"])

    def test_cli_parse_byte_size_validation(self) -> None:
        self.assertEqual(cli._parse_byte_size("8"), 8)
        self.assertEqual(cli._parse_byte_size("64K"), 65536)
        self.assertEqual(cli._parse_byte_size("256M"), 268435456)
        self.assertEqual(cli._parse_byte_size("1GiB"), 1073741824)
        for bad in ("0", "-1", "", "abc", "12X"):
            with self.assertRaises(ValueError):
                cli._parse_byte_size(bad)

    def test_cli_nic_counters_arg_validation(self) -> None:
        for bad in (["no_equals"], ["=path.csv"], ["rank0="]):
            with self.assertRaises(ValueError):
                cli._parse_nic_counters_arg(bad)

    def test_cli_fleet_plan_action_inference_and_passthrough(self) -> None:
        fpath = self.root / "fleet.json"
        fpath.write_text(json.dumps(_sample_fleet_dict()), encoding="utf-8")

        # Explicit --action status
        rc_st, out_st, _ = _run_cli(["fleet", "plan", "--fleet", str(fpath), "--action", "status", "--site", "site_a"])
        self.assertEqual(rc_st, 0)
        self.assertEqual(json.loads(out_st)["action"], "status")

        # Inferred pick action from --spec
        rc_pk, out_pk, _ = _run_cli([
            "fleet", "plan", "--fleet", str(fpath), "--node", "node_a",
            "--spec", "s.json", "--diff-receipt", "r.json",
        ])
        self.assertEqual(rc_pk, 0, out_pk)
        pk_plan = json.loads(out_pk)
        self.assertEqual(pk_plan["action"], "pick")
        self.assertEqual(pk_plan["args"], ["--spec", "s.json", "--diff-receipt", "r.json"])

        # Inferred profile action from passthrough args
        rc_pr, out_pr, _ = _run_cli([
            "fleet", "plan", "--fleet", str(fpath), "--node", "node_a",
            "--", "--chip", "gb10", "--", "./bench",
        ])
        self.assertEqual(rc_pr, 0, out_pr)
        pr_plan = json.loads(out_pr)
        self.assertEqual(pr_plan["action"], "profile")
        self.assertEqual(pr_plan["args"], ["--chip", "gb10", "--", "./bench"])

    def test_cli_fleet_out_writes_summary_and_file(self) -> None:
        fpath = self.root / "fleet.json"
        fpath.write_text(json.dumps(_sample_fleet_dict()), encoding="utf-8")
        out_file = self.root / "plan.json"
        rc, out, _ = _run_cli([
            "fleet", "plan", "--fleet", str(fpath), "--cluster", "pair_a", "--out", str(out_file)
        ])
        self.assertEqual(rc, 0)
        self.assertTrue(out_file.is_file())
        summ = json.loads(out)
        self.assertEqual(summ["out"], str(out_file))
        self.assertTrue(summ["plan_sha256"])

    def test_cli_arch_check_host_elf_mismatch_exit_2(self) -> None:
        elf_path = self.root / "plugin.so"
        # Minimal 64-bit little-endian x86_64 ELF header (e_machine=62)
        elf_path.write_bytes(b"\x7fELF\x02\x01" + bytes(12) + (62).to_bytes(2, "little"))
        with patch("cuda_xray.arch_check._dump", return_value="64-bit ELF: sm=121a\n.text.k_main\n"):
            rc, out, _ = _run_cli([
                "arch-check",
                "--input", str(elf_path),
                "--target-arch", "sm_121a",
                "--target-host-isa", "aarch64",
            ])
        self.assertEqual(rc, 2)
        codes = {f["code"] for f in json.loads(out)["findings"]}
        self.assertIn("HOST_ISA_MISMATCH", codes)

    def test_cli_dossier_unverified_comm_blocks_with_exit_3(self) -> None:
        comm_bad = self.root / "comm_bad.json"
        comm_bad.write_text(json.dumps({
            "schema": comm_analyzer.COMM_ANALYSIS_SCHEMA,
            "ok": False,
            "authorized_for_dossier": False,
            "comm_regime": "UNVERIFIED",
            "clock_sync": {"verified": False},
            "summary": {},
        }), encoding="utf-8")
        wm_path = self.root / "wm2.json"
        rc, out, _ = _run_cli([
            "dossier",
            "--kernel", "k_comm",
            "--chip", "gb10",
            "--comm-json", str(comm_bad),
            "--world-model", str(wm_path),
            "--hypothesis-class", "comm_opt",
            "--json",
        ])
        self.assertEqual(rc, 3)
        self.assertEqual(json.loads(out)["gate"]["status"], "BLOCK_COMM_EVIDENCE_INVALID")


if __name__ == "__main__":
    unittest.main()
