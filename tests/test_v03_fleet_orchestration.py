"""Offline fleet, reservation and supervisor failure tests."""
import json
import os
import sys
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from cuda_xray import fleet as f, gpu_guard as guard


def config():
    return dict(schema=f.FLEET_SCHEMA, sites={"east": {}, "west": {}}, nodes={
        "a": dict(site="east", host="a.example.internal", host_isa="aarch64",
                  chip="gb10", arch="sm_121a", device_uuid="GPU-a"),
        "b": dict(site="east", host="b.example.internal", host_isa="x86_64",
                  chip="rtx_5090", arch="sm_120a", device_uuid="GPU-b"),
    }, clusters={"pair": dict(site="east", nodes=["b", "a"], transport="rocev2")})


def completed(data, rc=0):
    return subprocess.CompletedProcess([], rc, data if isinstance(data, str) else json.dumps(data), "")


class FakeSSH:
    def __init__(self):
        self.calls = []
        self.answers = {}

    def __call__(self, argv, **kwargs):
        self.argv, self.kwargs = argv, kwargs
        host = argv[-2].split("@")[-1].split(".")[0]
        cmd = shlex.split(argv[-1])
        phase = cmd[3] if cmd[0] == "python3" else cmd[1]
        self.calls.append((host, phase))
        reply = self.answers.get((host, phase))
        if isinstance(reply, BaseException):
            raise reply
        if reply is not None:
            return reply
        if phase == "cleanup":
            return completed(dict(ok=True, run_id=cmd[4], group_empty=True, released=True))
        return completed(dict(ok=True, safe_to_benchmark=True, reservation_blocked=False, origin=host))


class FleetTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.a, self.b = self.cfg["nodes"].values()
        self.cluster = self.cfg["clusters"]["pair"]
        self.ssh = FakeSSH()

    def collective(self, **kw):
        return f.run_fleet_comm_bench(self.cfg, "pair", exec_fn=self.ssh, **kw)

    def blocked(self, **kw):
        result = self.collective(**kw)
        self.assertEqual((result["code"], result["exit_code"]), ("CROSS_SITE_COLLECTIVE_BLOCKED", 3))
        self.assertFalse(self.ssh.calls)

    def test_alias_hidden_site(self):
        self.b["site"] = "west"
        self.blocked()

    def test_misdeclared_cluster(self):
        self.cluster["site"] = "west"
        self.blocked()

    def test_expected_rtt(self):
        self.cluster["expected_rtt_ms"] = 15
        self.blocked(probed_rtt_ms=0.01)

    def test_probed_rtt(self):
        self.blocked(probed_rtt_ms=15)

    def test_overlay(self):
        for name in ("wan", "tcp", "tailscale", "overlay"):
            self.cluster["transport"] = name
            self.blocked()
            with self.assertRaises(ValueError):
                f.load_fleet_config(self.cfg)

    def test_duplicate_endpoint(self):
        self.b.update(host=self.a["host"].upper() + ".", port=22, user="other")
        with self.assertRaises(ValueError):
            self.collective()
        self.assertFalse(self.ssh.calls)

    def test_duplicate_uuid(self):
        self.b["device_uuid"] = "GPU-a"
        with self.assertRaises(ValueError):
            self.collective()

    def test_fuzz_fields(self):
        for field in ("host", "user", "gpu_lock_path", "cuda_xray_bin"):
            for value in ("-oProxyCommand=x", "x; id", "$(whoami)", "x\n", "`id`", "a|b", "x\0", "x&y", "x>y"):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.a[field] = value
                    self.collective()
            self.a.pop(field)
            self.a["host"] = "a.example.internal"
        self.assertFalse(self.ssh.calls)

    def test_unknown_command_key(self):
        self.a["command"] = "untrusted"
        with self.assertRaises(ValueError):
            self.collective()

    def test_bad_ids(self):
        for group in ("sites", "nodes", "clusters"):
            for key in ("-o", "a\n", "a" * 65, "1node"):
                self.cfg[group][key] = {}
                with self.assertRaises(ValueError):
                    f.load_fleet_config(self.cfg)
                del self.cfg[group][key]

    def test_invalid_policy(self):
        for key, value in (("allow_cross_site_collectives", True), ("max_collective_rtt_ms", 0),
                           ("max_collective_rtt_ms", float("inf")), ("max_collective_rtt_ms", float("nan")),
                           ("ssh_connect_timeout_s", 31), ("command_timeout_s", True),
                           ("require_reservation_clear", 1)):
            self.cfg["policy"] = {key: value}
            with self.assertRaises(ValueError):
                self.collective()

    def test_invalid_node(self):
        for field, value in (("arch", "sm_120a"), ("host_isa", "arm"), ("site", "missing"),
                             ("port", False), ("reservation_check_cmd", "raw")):
            cfg = config()
            cfg["nodes"]["a"][field] = value
            with self.assertRaises(ValueError):
                f.load_fleet_config(cfg)

    def test_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fleet.json"
            raw = json.dumps(self.cfg).encode()
            path.write_bytes(raw)
            self.assertEqual(f.load_fleet_config(path), f.load_fleet_config(self.cfg))
            for invalid in (raw.replace(b'"east": {}', b'"east": {}, "east": {}'),
                            raw + b" " * 1024**2, raw.replace(b"GPU-a", b"\xff"),
                            raw.replace(b'"east": {}', b'"east": {"wan_rtt_ms":1e999}')):
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    f.load_fleet_config(path)

    def test_canonical_plan(self):
        first = f.plan_fleet_action(self.cfg, "comm-bench", cluster="pair")
        self.assertEqual(first["targets"], ["a", "b"])
        self.assertNotIn("policy", self.cfg)
        reordered = dict(reversed(list(self.cfg.items())))
        self.assertEqual(first, f.plan_fleet_action(reordered, "comm-bench", cluster="pair"))
        self.a["port"] = 2222
        second = f.plan_fleet_action(self.cfg, "comm-bench", cluster="pair")
        self.assertNotEqual(first["plan_sha256"], second["plan_sha256"])

    def test_ssh_argv(self):
        self.a.update(user="bench", port=2222, reservation_check_cmd=["check", "--json", "a; b"])
        f.run_fleet_status(self.cfg, node="a", exec_fn=self.ssh)
        self.assertEqual(self.ssh.argv[-5:-1], ["-p", "2222", "--", "bench@a.example.internal"])
        self.assertIn("ForwardAgent=no", self.ssh.argv)
        self.assertIn("BatchMode=yes", self.ssh.argv)
        self.assertIs(self.ssh.kwargs["shell"], False)
        self.assertEqual(self.ssh.kwargs["stdin"], subprocess.DEVNULL)
        cmd = shlex.split(self.ssh.argv[-1])
        self.assertIn("--strict-inventory", cmd)
        self.assertEqual(json.loads(cmd[-1]), self.a["reservation_check_cmd"])

    def test_cross_site_read(self):
        self.a["site"] = "west"
        for run in (f.run_fleet_status, f.run_fleet_fabric):
            result = run(self.cfg, exec_fn=self.ssh)
            self.assertTrue(result["ok"])
            self.assertEqual(result["targets"], ["b", "a"])
            for key in ("a", "b"):
                row = result["nodes"][key]
                self.assertEqual(row["receipt"]["origin"], key)
                for field in ("chip", "arch", "host_isa", "device_uuid"):
                    self.assertEqual(row[field], self.cfg["nodes"][key][field])

    def test_single_node_actions(self):
        self.a["site"] = "west"
        for run in (f.run_fleet_profile, f.run_fleet_pick):
            self.assertTrue(run(self.cfg, "a", exec_fn=self.ssh)["ok"])
            self.assertEqual(self.ssh.calls[-3:], [("a", p) for p in ("prepare", "execute", "cleanup")])

    def test_second_denies(self):
        self.ssh.answers["b", "prepare"] = completed(dict(safe_to_benchmark=True, reservation_blocked=True), 2)
        result = self.collective()
        self.assertEqual(result["code"], "RESERVATION_HELD")
        self.assertEqual(result["exit_code"], 2)
        self.assertEqual(self.ssh.calls, [("a", "prepare"), ("b", "prepare"), ("a", "cleanup")])

    def test_missing_hook_verdict(self):
        self.a["reservation_check_cmd"] = ["check"]
        self.ssh.answers["a", "prepare"] = completed(dict(safe_to_benchmark=True))
        self.assertFalse(self.collective()["ok"])
        self.assertEqual(self.ssh.calls, [("a", "prepare")])

    def test_reverse_rollback(self):
        self.cfg["nodes"]["c"] = dict(host="c.example.internal", site="east")
        self.cluster["nodes"].insert(0, "c")
        self.ssh.answers["c", "prepare"] = completed(dict(safe_to_benchmark=False))
        self.assertEqual(self.collective()["code"], "REMOTE_GPU_BUSY")
        self.assertEqual(self.ssh.calls, [("a", "prepare"), ("b", "prepare"), ("c", "prepare"),
                                          ("b", "cleanup"), ("a", "cleanup")])

    def test_malformed_preflight(self):
        for reply in (completed(""), completed('{"ok":'), completed({}, 255),
                      subprocess.TimeoutExpired("ssh", 1), completed("a" * (1024**2 + 1))):
            self.ssh.answers["b", "prepare"] = reply
            self.assertFalse(self.collective()["ok"])
            self.assertEqual(self.ssh.calls[-2:], [("b", "cleanup"), ("a", "cleanup")])
        self.assertFalse(any(p == "execute" for _, p in self.ssh.calls))

    def test_interrupt_and_timeout(self):
        for exc in (KeyboardInterrupt(), subprocess.TimeoutExpired("ssh", 1), EOFError()):
            self.ssh.answers["b", "execute"] = exc
            self.ssh.answers["b", "cleanup"] = completed(dict(ok=False, reason="group still alive"))
            result = self.collective()
            self.assertEqual(result["exit_code"], 2)
            self.assertFalse(result["ok"])
            row = result["nodes"]["b"]
            self.assertEqual(row["state"], "QUARANTINED")
            self.assertIn("group still alive", row["quarantine_reason"])
            self.assertEqual(self.ssh.calls[-1], ("a", "cleanup"))

    def test_stale_cleanup(self):
        self.ssh.answers["a", "cleanup"] = completed(dict(ok=True, run_id="old", group_empty=True, released=True))
        self.assertEqual(self.collective()["code"], "QUARANTINED")

    def test_provenance_conflict(self):
        self.ssh.answers["b", "execute"] = completed(dict(ok=True, device_uuid="GPU-other"))
        self.assertFalse(self.collective()["ok"])

    def test_collective_success(self):
        result = self.collective(probed_rtt_ms=0.5)
        self.assertTrue(result["ok"])
        self.assertEqual(result["schema"], "cuda-xray-fleet-run/1")
        self.assertEqual(self.ssh.calls[:2], [("a", "prepare"), ("b", "prepare")])
        self.assertEqual(self.ssh.calls[-2:], [("b", "cleanup"), ("a", "cleanup")])

    def test_fleet_fabric_forwards_chip_and_hca(self):
        self.a["rdma_fabric"] = {"hca": "rocep1s0f0", "gid_index": 3, "link_gbps": 200}
        res1 = f.run_fleet_fabric(self.cfg, node="a", exec_fn=self.ssh)
        self.assertTrue(res1["ok"])
        cmd1 = shlex.split(self.ssh.argv[-1])
        self.assertEqual(cmd1, ["cuda-xray", "fabric-info", "--chip", "gb10", "--hca", "rocep1s0f0"])

        self.a["rdma_fabric"] = {"hcas": ["rocep1s0f0", "roceP2p1s0f0"], "link_gbps": 200}
        res2 = f.run_fleet_fabric(self.cfg, node="a", exec_fn=self.ssh)
        self.assertTrue(res2["ok"])
        cmd2 = shlex.split(self.ssh.argv[-1])
        self.assertEqual(cmd2, ["cuda-xray", "fabric-info", "--chip", "gb10"])

        res3 = f.run_fleet_fabric(self.cfg, node="a", hca="roceP2p1s0f0", exec_fn=self.ssh)
        self.assertTrue(res3["ok"])
        cmd3 = shlex.split(self.ssh.argv[-1])
        self.assertEqual(cmd3, ["cuda-xray", "fabric-info", "--chip", "gb10", "--hca", "roceP2p1s0f0"])

        for bad_rdma in ({"hca": "mlx5_0; id"}, {"hca": "-x"}, {"hcas": []}, {"hcas": ["roce0", "$(id)"]}):
            self.a["rdma_fabric"] = bad_rdma
            with self.assertRaises(ValueError):
                f.load_fleet_config(self.cfg)


class GuardTests(unittest.TestCase):
    def probe(self, *, rows="0,GPU-a,0,1,128", apps="", hook=None, **kw):
        runner = Mock(side_effect=[completed(apps), completed(rows), hook])
        with tempfile.TemporaryDirectory() as tmp:
            return guard.check_gpu_status(lock_path=Path(tmp) / "gpu.lock", run_fn=runner, **kw)

    def test_default_unchanged(self):
        status = self.probe(rows="")
        self.assertTrue(status["safe_to_benchmark"])
        self.assertNotIn("reservation_blocked", status)
        self.assertNotIn("swap_used_kib", status)

    def test_strict_inventory(self):
        for rows in ("", "bad", "0,GPU-a,N/A,1,128", "0,GPU-a,0,N/A,128",
                     "0,GPU-a,0,1,NaN", "0,GPU-a,0,1,128\nbad"):
            status = self.probe(rows=rows, strict_inventory=True, allow_probe_failure=True)
            self.assertFalse(status["safe_to_benchmark"])
            self.assertIn("STRICT_INVENTORY_INCOMPLETE", status["reasons"])

    def test_invalid_process(self):
        for apps in ("bad", "?,app,1", "123,app,N/A"):
            status = self.probe(apps=apps, strict_inventory=True, ignore_pids=[123])
            self.assertFalse(status["safe_to_benchmark"])

    def test_reserved_idle(self):
        for data in ({"reserved": True}, {"safe_to_use": False}, {"allowed": False},
                     {"allowed": 1}, {}, "bad", '{"reserved":true,"reserved":false}'):
            status = self.probe(hook=completed(data), reservation_check_cmd=["check"])
            self.assertTrue(status["reservation_blocked"])
            self.assertFalse(status["safe_to_benchmark"])
            self.assertIn("reservation", status["reasons"][0])

    def test_hook_errors(self):
        for error in (completed({}, 1), subprocess.TimeoutExpired("check", 1), OSError("missing")):
            status = self.probe(hook=error, reservation_check_cmd=["check"])
            self.assertTrue(status["reservation_blocked"])
            self.assertTrue(status["reservation_reason"])

    def test_invalid_argv(self):
        for cmd in ([], "", "check", [" "], [1], ["check", ""]):
            self.assertTrue(self.probe(reservation_check_cmd=cmd)["reservation_blocked"])

    def test_clear(self):
        status = self.probe(hook=completed(dict(reserved=False)), reservation_check_cmd=["check"],
                            strict_inventory=True)
        self.assertTrue(status["safe_to_benchmark"])
        self.assertFalse(status["reservation_blocked"])

    def test_memory(self):
        data = guard.read_host_memory_pressure(lambda _: "MemAvailable: 999 kB\nSwapTotal: 7 kB\nSwapFree: 3 kB")
        self.assertEqual(data["swap_used_kib"], 4)
        self.assertTrue(data["memory_pressure_warning"])
        self.assertEqual(self.probe(mem_info_reader=lambda: data)["mem_available_kib"], 999)
        self.assertIsNone(self.probe(mem_info_reader=dict)["swap_used_kib"])

    def test_gb10_unified_na_strict_inventory_and_host_isa(self):
        # Real GB10 6-column idle output with [N/A] / [Not Supported] VRAM passes --strict-inventory
        gb10_uuid = "GPU-00000000-0000-0000-0000-000000000001"
        for na_pair in ("[N/A], [N/A]", "[Not Supported], [Not Supported]"):
            row = f"0, NVIDIA GB10, {gb10_uuid}, 0 %, {na_pair}"
            status = self.probe(rows=row, strict_inventory=True, host_isa="arm64")
            self.assertTrue(status["ok"], status)
            self.assertTrue(status["safe_to_benchmark"], status)
            self.assertEqual(status["host_isa"], "aarch64")
            self.assertEqual(status["gpus"][0]["memory_model"], "unified")
            self.assertEqual(status["gpus"][0]["name"], "NVIDIA GB10")
            self.assertIsNone(status["gpus"][0]["memory_used_mib"])
            self.assertIsNone(status["gpus"][0]["memory_total_mib"])

        # Discrete GPU with [N/A] VRAM MUST STILL FAIL STRICT_INVENTORY_INCOMPLETE
        disc_uuid = "GPU-00000000-0000-0000-0000-000000000002"
        disc_na = f"0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {disc_uuid}, 0, [N/A], [N/A]"
        st_disc = self.probe(rows=disc_na, strict_inventory=True, host_isa="amd64")
        self.assertFalse(st_disc["ok"])
        self.assertFalse(st_disc["safe_to_benchmark"])
        self.assertEqual(st_disc["host_isa"], "x86_64")
        self.assertEqual(st_disc["gpus"][0]["memory_model"], "discrete")
        self.assertIn("STRICT_INVENTORY_INCOMPLETE", st_disc["reasons"])

        # Blank VRAM, half-missing VRAM, or truncated rows on GB10 STILL FAIL STRICT_INVENTORY_INCOMPLETE
        for bad_row in (
            f"0, NVIDIA GB10, {gb10_uuid}, 0, , ",
            f"0, NVIDIA GB10, {gb10_uuid}, 0, 128, [N/A]",
            f"0, NVIDIA GB10, {gb10_uuid}, N/A, [N/A], [N/A]",
            f"0, NVIDIA GB10, {gb10_uuid}, 0, [N/A]",
        ):
            st_bad = self.probe(rows=bad_row, strict_inventory=True)
            self.assertFalse(st_bad["safe_to_benchmark"], bad_row)
            self.assertIn("STRICT_INVENTORY_INCOMPLETE", st_bad["reasons"])

    def test_strict_inventory_rejects_unavailable_uuid_and_name_on_gb10(self):
        valid_uuid = "GPU-00000000-0000-0000-0000-000000000001"
        ok_status = self.probe(
            rows=f"0, NVIDIA GB10, {valid_uuid}, 0, [N/A], [N/A]",
            strict_inventory=True,
            host_isa="aarch64",
        )
        self.assertTrue(ok_status["ok"])
        self.assertTrue(ok_status["safe_to_benchmark"])
        self.assertEqual(ok_status["reasons"], [])

        for bad_uuid in ("", "[N/A]", "N/A", "[Not Supported]", "Not Supported", "unknown", "none", "-"):
            st = self.probe(
                rows=f"0, NVIDIA GB10, {bad_uuid}, 0, [N/A], [N/A]",
                strict_inventory=True,
                host_isa="aarch64",
            )
            self.assertFalse(st["ok"], f"uuid={bad_uuid!r}")
            self.assertFalse(st["safe_to_benchmark"], f"uuid={bad_uuid!r}")
            self.assertEqual(st["reasons"], ["STRICT_INVENTORY_INCOMPLETE"], f"uuid={bad_uuid!r}")

        for bad_name in ("", "[N/A]", "N/A", "[Not Supported]", "unknown"):
            st = self.probe(
                rows=f"0, {bad_name}, {valid_uuid}, 0, 100, 1024",
                strict_inventory=True,
                host_isa="x86_64",
            )
            self.assertFalse(st["ok"], f"name={bad_name!r}")
            self.assertFalse(st["safe_to_benchmark"], f"name={bad_name!r}")
            self.assertEqual(st["reasons"], ["STRICT_INVENTORY_INCOMPLETE"], f"name={bad_name!r}")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lock = str(Path(tmp.name) / "gpu.lock")
        self.args = ["a" * 32, self.lock, "5", ""]
        self.status = ["cuda-xray", "worker-status", "--strict-inventory"]

    @patch.object(f, "_run_bounded", return_value=completed(dict(safe_to_benchmark=True)))
    def test_nonblocking_claim(self, probe):
        self.assertTrue(f._worker("prepare", *self.args, *self.status)["safe_to_benchmark"])
        other = ["b" * 32, *self.args[1:]]
        self.assertFalse(f._worker("prepare", *other, *self.status)["safe_to_benchmark"])
        self.assertFalse(f._worker("cleanup", *other)["ok"])
        self.assertEqual(probe.call_count, 1)
        self.assertTrue(f._worker("cleanup", *self.args)["released"])
        with self.assertRaises(ValueError):
            f._worker("execute", *self.args, "cuda-xray", "profile")

    @patch.object(f, "_run_bounded", return_value=completed(dict(safe_to_benchmark=True)))
    def test_supervisor_loss(self, probe):
        f._worker("prepare", *self.args, *self.status)
        with patch.object(f, "_supervise", side_effect=EOFError()), self.assertRaises(EOFError):
            f._worker("execute", *self.args, "cuda-xray", "pick")
        self.assertFalse(f._worker("cleanup", *self.args)["ok"])
        with self.assertRaises(ValueError):
            f._worker("execute", *self.args, "cuda-xray", "pick")

    def test_local_cpu_only_session(self):
        cancel = Path(self.lock + ".cancel")
        mark = Mock()
        report = f._supervise([sys.executable, "-c",
                               "import json, os; print(json.dumps(dict(own=os.getsid(0)==os.getpid())))"],
                              5, cancel, dict(os.environ), mark)
        self.assertTrue(report["own"])
        mark.assert_called_once()

    def test_capture_limit(self):
        with self.assertRaisesRegex(ValueError, "oversized"):
            f._run_bounded([sys.executable, "-c", "print('x' * 1100000)"], timeout=5)

    def test_local_cancel(self):
        cancel = Path(self.lock + ".cancel")
        cancel.touch()
        mark = Mock()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            f._supervise([sys.executable, "-c", "import time; time.sleep(10)"],
                         5, cancel, dict(os.environ), mark)
        mark.assert_called_once()

    @patch.object(f.os, "killpg")
    @patch.object(f.time, "monotonic", side_effect=[0, 2, 3, 5])
    def test_kill_escalation(self, clock, kill):
        with self.assertRaisesRegex(RuntimeError, "still present"):
            f._stop_group(Mock(pid=123))
        self.assertEqual([c.args for c in kill.call_args_list], [(123, signal.SIGTERM), (123, signal.SIGKILL)])
