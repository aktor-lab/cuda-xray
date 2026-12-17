"""CPU-only tests for independent, supervised fleet picks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from cuda_xray import fleet as f, fleet_dispatch as d, gpu_guard as guard


def config():
    cfg = dict(schema=f.FLEET_SCHEMA, sites={"east": {}, "west": {}}, nodes={
        "a": dict(site="east", host="localhost", transport="local", host_isa="x86_64",
                  chip="rtx_5090", arch="sm_120a", device_uuid="GPU-a"),
        "b": dict(site="west", host="b.example", host_isa="aarch64",
                  chip="gb10", arch="sm_121a", device_uuid="GPU-b")})
    jobs = {}
    for key, node in cfg["nodes"].items():
        node["reservation_check_cmd"] = ["/bin/echo", '{"reserved":false}']
        jobs[key] = dict(spec="/work/spec", spec_sha256=key * 64, diff_receipt="/work/diff",
                         diff_receipt_sha256=key * 64, out_dir="/work/" + key)
    return cfg, jobs


class Peer:
    def __init__(self, *, damage=None, parallel=False):
        self.damage = damage
        self.calls = []
        self.barrier = threading.Barrier(2, timeout=3) if parallel else None

    def run(self, node, cmd, **kwargs):
        uuid = node["device_uuid"]
        a = uuid == "GPU-a"
        phase = cmd[2] if cmd[1] == "__fleet-worker" else cmd[1]
        self.calls.append((uuid, phase))
        gpu = dict(uuid=uuid, index=0, chip=node["chip"], compute_cap="12.0" if a else "12.1")
        if phase == "topo-info":
            if a and self.damage == "arch":
                gpu["compute_cap"] = "12.1"
            return dict(ok=True, gpus=[gpu], host_isa=node["host_isa"])
        if phase == "prepare":
            denied = a and self.damage == "busy"
            return dict(ok=True, safe_to_benchmark=not denied, reservation_blocked=denied, gpus=[gpu])
        if phase == "cleanup":
            return dict(ok=True, run_id=cmd[3], released=True, group_empty=not (a and self.damage == "group"))
        assert phase == "execute"
        if self.barrier:
            self.barrier.wait()
        job = json.loads(cmd[-1])
        receipt = dict(ok=True, schema=d.PICK_SCHEMA, run_id=cmd[3], status="PICKED",
                       winner_selected=True, cache_written=False,
                       observed_device_uuid=uuid, host_isa=node["host_isa"], chip=node["chip"],
                       sm_arch=node["arch"], cold_l2_verified=True, winner_label="a", lock_released=True,
                       winner_binary_sha256="e"*64, spec_sha256=job["spec_sha256"], pick_sha256="c"*64,
                       diff_receipt_sha256=job["diff_receipt_sha256"], out=job["out_dir"] + "/pick.json")
        if a and self.damage == "tie":
            receipt.update(winner_selected=False, status="NO_WINNER", winner_label=None, winner_binary_sha256=None)
        if a and self.damage in receipt:
            receipt[self.damage] = "wrong"
        return receipt


class DispatchTests(unittest.TestCase):
    def test_tie_is_valid_without_a_winner(self):
        result = d.run_dispatch(*config(), transport=Peer(damage="tie"))
        self.assertTrue(result["ok"])
        self.assertFalse(result["nodes"]["a"]["receipt"]["winner_selected"])

    def test_scoped_inventory(self):
        from cuda_xray.topo import probe_topology
        commands = []
        def fake(cmd):
            commands.append(cmd)
            if cmd[0] == "nvidia-smi":
                return 0, "0,GPU-a,NVIDIA RTX PRO 4500 Blackwell,00000000:01:00.0,32623,4,4,16,16,12.0,Disabled,Default,200,200", ""
            return 1, "", ""
        for uuid in ("GPU-a", "GPU-b"):
            commands.clear()
            res = probe_topology(device_uuid=uuid, run_fn=fake, read_file_fn=lambda p: None,
                                 list_dir_fn=lambda p: [], env={})
            probes = [c for c in commands if c[0] in ("nvidia-smi", "lspci")]
            self.assertEqual(len(probes), 1)
            self.assertEqual(probes[0][1:3], ["-i", uuid])
            self.assertEqual(res["ok"], uuid == "GPU-a")
            if res["ok"]:
                self.assertEqual(res["gpus"][0]["power_default_w"], 200)

    def test_overlap(self):
        peer = Peer(parallel=True)
        result = d.run_dispatch(*config(), transport=peer)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["comparison_scope"], "within_node_only")
        self.assertNotIn("winner_label", result)
        self.assertEqual({k for k,p in peer.calls if p == "cleanup"}, {"GPU-a", "GPU-b"})

    def test_failed_node_isolated(self):
        for field in ("observed_device_uuid", "host_isa", "sm_arch", "chip", "run_id", "spec_sha256",
                      "diff_receipt_sha256", "lock_released", "group", "busy", "arch"):
            with self.subTest(field=field):
                peer = Peer(damage=field)
                result = d.run_dispatch(*config(), transport=peer)
                self.assertFalse(result["ok"])
                self.assertTrue(result["nodes"]["b"]["ok"])
                if field in ("busy", "arch"):
                    self.assertNotIn(("GPU-a", "execute"), peer.calls)
                if field == "group":
                    self.assertEqual(result["nodes"]["a"]["state"], "QUARANTINED")

    def test_validation_precedes_transport(self):
        for damage in ("device", "hook", "extra"):
            cfg, jobs = config()
            peer = Peer()
            if damage == "device":
                cfg["nodes"]["b"]["device_uuid"] = "GPU-a"
            elif damage == "hook":
                del cfg["nodes"]["b"]["reservation_check_cmd"]
            else:
                jobs["b"]["args"] = ["--bogus"]
            with self.assertRaises(ValueError):
                d.run_dispatch(cfg, jobs, transport=peer)
            self.assertFalse(peer.calls)

    def test_local_and_remote(self):
        cfg, _ = config()
        seen = []
        def execute(argv, **kwargs):
            seen.append(argv)
            return subprocess.CompletedProcess(argv, 0, '{"ok":true}', '')
        for node in cfg["nodes"].values():
            f.SSHTransport(execute).run(node, f._topo_command(node))
        self.assertEqual(seen[0], ["cuda-xray", "topo-info", "--device-uuid", "GPU-a"])
        self.assertEqual(seen[1][0], "ssh")
        self.assertTrue(f.discover_configured(cfg, transport=Peer())["ok"])
        cfg["nodes"]["a"]["proxy_jump"] = "proxy"
        with self.assertRaises(ValueError):
            f.load_fleet_config(cfg)

    def test_edition_evidence(self):
        node = dict(chip="rtx_pro_4500_blackwell_workstation", device_uuid="GPU-a", arch="sm_120a")
        gpu = dict(name="NVIDIA RTX PRO 4500 Blackwell", uuid="GPU-a", compute_cap="12.0",
                   memory_total_mib=32623, power_default_w=200, power_max_w=200)
        f._check_topo_binding(node, dict(ok=True, gpus=[gpu]))
        for field, bad in (("power_max_w", 165), ("memory_total_mib", 16000), ("uuid", "GPU-b")):
            with self.assertRaises(ValueError):
                f._check_topo_binding(node, dict(ok=True, gpus=[dict(gpu, **{field:bad})]))

    def test_revoke_stops_pgid(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = []
            def lost():
                raise RuntimeError("lease lost")
            with self.assertRaisesRegex(RuntimeError, "lease lost"):
                f._supervise([sys.executable, "-c", "import time; time.sleep(20)"], 5,
                             Path(tmp)/"cancel", dict(os.environ), lambda: events.append("empty"), recheck=lost)
            self.assertEqual(events, ["empty"])

    def test_isolated_cli_supervisor_and_real_lock(self):
        # Only the inventory and timing engine are synthetic. Exercise both entry
        # points through subprocesses, real lock/PGID handling and on-disk files.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, jobs = config()
            del jobs["b"]
            node = cfg["nodes"]["a"]
            wrapper = root/"cuda-xray"
            node.update(gpu_lock_path=str(root/"gpu.lock"), cuda_xray_bin=str(wrapper))
            wrapper.write_text(f"""#!{sys.executable}
import json, sys, os
sys.path.insert(0, {str(Path(f.__file__).resolve().parents[1])!r})
from cuda_xray import cli, fleet_dispatch as d
gpu = dict(index=0, uuid='GPU-a', chip='rtx_5090', compute_cap='12.0')
if sys.argv[1] in ('topo-info','worker-status'):
    print(json.dumps(dict(ok=True, gpus=[gpu], host_isa='x86_64',
                          safe_to_benchmark=True, reservation_blocked=False)))
    sys.exit(0)
def pick(spec, **kw):
    assert kw['gpu_preflight_fn']()['safe_to_benchmark']
    assert kw['auto_telemetry'] and kw['require_raw_telemetry'] and not kw['write_cache']
    return dict(ok=True, schema=d.PICK_SCHEMA, status='PICKED', winner_label='v',
                winner_selected=True, cache_written=False,
                winner_binary_sha256='0'*64, cold_l2_verified=True,
                observed_device_uuid='GPU-a', host_isa='x86_64', chip='rtx_5090', sm_arch='sm_120a',
                diff_receipt_sha256=kw['diff_receipt']['receipt_sha256'])
def status(**kw):
    assert kw['strict_inventory'] and kw['device_uuid']=='GPU-a'
    assert json.load(open(os.environ['CUDA_XRAY_GPU_LOCK']))['pid'] == os.getpid()
    return dict(ok=True, safe_to_benchmark=True, lock_held_by_self=True, reservation_blocked=False)
d.run_pick, d.guard.check_gpu_status = pick, status
sys.exit(cli.main())
""")
            wrapper.chmod(0o700)
            raw = b'{"work":1}'
            (root/"spec").write_bytes(raw)
            diff = dict(schema=d.SCHEMA, observed_device_uuid="GPU-a", observed_host_isa="x86_64",
                        observed_chip="rtx_5090")
            diff["receipt_sha256"] = d.compute_receipt_sha256(diff)
            (root/"diff").write_text(json.dumps(diff))
            jobs["a"].update(spec=str(root/"spec"), spec_sha256=d.sha256(raw).hexdigest(),
                             diff_receipt=str(root/"diff"), diff_receipt_sha256=diff["receipt_sha256"],
                             out_dir=str(root/"result"))
            result = d.run_dispatch(cfg, jobs)
            self.assertTrue(result["ok"], result)
            r = result["nodes"]["a"]
            self.assertEqual(d.sha256((root/"result/pick.json").read_bytes()).hexdigest(),
                             r["receipt"]["pick_sha256"])
            self.assertEqual(diff, json.loads((root/"result/diff.json").read_text()))
            self.assertFalse(list(root.glob("*.fleet")))
            self.assertFalse(guard.resolve_gpu_lock_path(node["gpu_lock_path"], device_key="GPU-a").exists())
            self.assertFalse(d.run_dispatch(cfg, jobs)["ok"])
            jobs["a"]["out_dir"] = str(root/"result2")
            (root/"diff").write_text(json.dumps(dict(diff, changed=True)))
            self.assertFalse(d.run_dispatch(cfg, jobs)["ok"])
            self.assertFalse((root/"result2").exists())
