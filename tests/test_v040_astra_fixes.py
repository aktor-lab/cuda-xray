"""CPU-only regression controls for v0.4 capture, placement and planning."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

from cuda_xray import cli, comm_analyzer as comm, fleet, gpu_guard, parallelism, topo
from test_v040_comm_and_fleet import _write_multi_gpu_sqlite
from test_v040_topo_and_parallelism import _make_fake_env


def trace(**kwargs):
    return dict(host_id="worker", capture_id="step", clock_domain="monotonic",
                kernels=[dict(name="gemm", start_ns=0, end_ns=1000000)]) | kwargs


class CaptureTests(unittest.TestCase):
    def test_shared_clock_evidence(self):
        def analyze(a, b):
            return comm.analyze_comm({"a": a, "b": b}, single_host=True)

        self.assertTrue(analyze(trace(), trace(hostname="WORKER"))["authorized_for_dossier"])
        for field in ("host_id", "capture_id", "clock_domain"):
            partial = trace()
            partial.pop(field)
            for a, b in ((partial, partial), (trace(), partial), (trace(), trace(**{field: " "})),
                         (trace(), trace(**{field: "other"})), (trace(), trace(hostname="other"))):
                result = analyze(a, b)
                self.assertFalse(result["authorized_for_dossier"])
                self.assertNotEqual(result["clock_sync_mode"], "single_host_monotonic")
                self.assertEqual(result["exit_code"], 2)

    def test_sqlite_source_identity(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "step.sqlite"
            _write_multi_gpu_sqlite(path)
            con = sqlite3.connect(path)
            try:
                con.executescript("""
                    CREATE TABLE TARGET_INFO_SYSTEM_ENV(name TEXT);
                    INSERT INTO TARGET_INFO_SYSTEM_ENV VALUES ('PATH');
                """)
                self.assertIsNone(comm.extract_rank_trace(path, rank_id="a")["host_id"])
                self.assertTrue(comm.analyze_comm(single_host_sqlite=path)["authorized_for_dossier"])
                con.executescript("""
                    CREATE TABLE TARGET_INFO_HOST(hostname TEXT);
                    INSERT INTO TARGET_INFO_HOST VALUES ('worker');
                """)
                self.assertFalse(comm.analyze_comm({"a": path, "b": path}, single_host=True)["ok"])
                self.assertTrue(comm.analyze_comm(single_host_sqlite=path)["ok"])
                con.executescript("INSERT INTO TARGET_INFO_HOST VALUES ('other');")
                self.assertFalse(comm.analyze_comm(single_host_sqlite=path)["authorized_for_dossier"])
            finally:
                con.close()

    def test_sqlite_zero_duration_device_stays_in_rank_set(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "step.sqlite"
            _write_multi_gpu_sqlite(path)
            self.assertTrue(comm.analyze_comm(single_host_sqlite=path)["authorized_for_dossier"])
            con = sqlite3.connect(path)
            try:
                con.executescript('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET "end"=start WHERE deviceId=1;')
            finally:
                con.close()
            partial = comm.analyze_comm(single_host_sqlite=path)
            self.assertEqual(partial["ranks"], 2)
            self.assertFalse(partial["authorized_for_dossier"])
            self.assertNotEqual(partial["exit_code"], 0)

    def test_positive_activity_required_on_every_rank(self):
        self.assertTrue(comm.analyze_comm({"a": trace(), "b": trace()})["ok"])
        for kernels in ([], [dict(name="gemm", start_ns=10, end_ns=10)]):
            for first in (trace(), trace(kernels=kernels)):
                result = comm.analyze_comm({"a": first, "b": trace(kernels=kernels)})
                self.assertFalse(result["authorized_for_dossier"])
                self.assertEqual(result["comm_regime"], "UNVERIFIED")
                self.assertNotEqual(result["exit_code"], 0)

    def test_pipeline_coverage_and_microbatches(self):
        ranks = {"a": trace(), "b": trace()}
        for count in (0, -1):
            self.assertFalse(comm.analyze_comm(ranks, pp_size=2, microbatches=count)["ok"])
            self.assertFalse(comm.analyze_comm({"a": trace(microbatches=count), "b": trace()}, pp_size=2)["ok"])
        full = comm.analyze_comm(ranks, pp_size=2, microbatches=1)["pipeline_analysis"]
        self.assertEqual(full["measured_bubble_fraction"], 0)
        partial = comm.analyze_comm(ranks, pp_size=3)["pipeline_analysis"]
        self.assertEqual((partial["stages"], partial["expected_stages"]), (2, 3))
        self.assertFalse(partial["stage_coverage_complete"])
        unsynced = comm.analyze_comm({"a": trace(), "b": trace(host_id="b")}, pp_size=2)["pipeline_analysis"]
        for report in (partial, unsynced):
            self.assertIsNone(report["measured_bubble_fraction"])
            self.assertIsNone(report["makespan_ms"])
            self.assertEqual(report["per_stage"][0]["rank_local_gap_fraction"], 0)

    def test_ep_requires_complete_payloads(self):
        def rank(sizes):
            return trace(kernels=[dict(name="ncclAllToAll", start_ns=i * 200000,
                                       end_ns=i * 200000 + 100000, payload_bytes=size)
                                  for i, size in enumerate(sizes)])

        for sizes, skew in (([100, None], False), ([100, 100], False), ([50, 50], True)):
            result = comm.analyze_comm({"a": rank([100, 100]), "b": rank(sizes)}, ep_size=2)
            codes = {d["code"] for d in result["comm_diagnostics"]}
            self.assertEqual("EXPERT_PARALLEL_LOAD_SKEW" in codes, skew)
            if None in sizes:
                self.assertIsNone(result["expert_parallel_analysis"]["bytes_max_to_median_ratio"])


def config():
    return dict(schema=fleet.FLEET_SCHEMA, sites={"east": {}, "west": {}}, nodes={
        "a": dict(site="east", host="alpha", device_uuid="GPU-a",
                  devices=[dict(gpu_index=0), dict(gpu_index=1)], rdma_fabric={"ip": "192.0.2.1"}),
        "b": dict(site="east", host="beta"),
        "c": dict(site="west", host="gamma", rdma_fabric={"ip": "192.0.2.3"}),
    }, clusters={"pair": dict(site="east", nodes=["a:0", "a:1"], transport="pcie")})


class Inventory:
    def __init__(self):
        self.calls = []
        self.rows = [dict(index=0, uuid="GPU-a"), dict(index=1, uuid="GPU-b")]
        self.changed = False

    def run(self, node, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd[1] == "topo-info":
            return dict(ok=True, gpus=self.rows, hca_numa_map={"mlx5_0": 0})
        if cmd[3] == "prepare":
            index = int(cmd[cmd.index("--device-index") + 1])
            row = self.rows[0 if self.changed else index]
            return dict(ok=True, safe_to_benchmark=True, reservation_blocked=False, gpus=[row])
        if cmd[3] == "cleanup":
            return dict(ok=True, released=True, group_empty=True, run_id=cmd[4])
        return dict(ok=True)


class FleetTests(unittest.TestCase):
    def test_identity_across_phases(self):
        inv = Inventory()
        result = fleet.run_fleet_comm_bench(config(), "pair", transport=inv)
        self.assertTrue(result["ok"], result)
        for i, uuid in enumerate(("GPU-a", "GPU-b")):
            rank = result["placement"]["ranks"][i]
            self.assertEqual((rank["gpu_index"], rank["device_uuid"], rank["cuda_visible_devices"]), (i, uuid, uuid))
            calls = [c for c in inv.calls if len(c) > 7 and c[7] == uuid]
            self.assertEqual([c[3] for c in calls], ["prepare", "execute", "cleanup"])
            self.assertEqual({c[5] for c in calls}, {f"~/.cuda-xray/gpu.{uuid}.lock"})
            prepare = calls[0]
            self.assertEqual(prepare[prepare.index("--device-index") + 1], str(i))
            self.assertEqual(prepare[prepare.index("--device-uuid") + 1], uuid)
        self.assertNotIn("--device-uuid", fleet._status_command(config()["nodes"]["a"], gpu_index=1))
        self.assertIn("GPU-a", fleet._status_command(config()["nodes"]["a"]))

    def test_stale_duplicate_or_changed_inventory(self):
        for fault in ("stale", "duplicate", "changed"):
            cfg, inv = config(), Inventory()
            if fault == "stale":
                cfg["nodes"]["a"]["devices"][1]["device_uuid"] = "GPU-a"
            elif fault == "duplicate":
                inv.rows[1]["uuid"] = "GPU-a"
            else:
                inv.changed = True
            result = fleet.run_fleet_comm_bench(cfg, "pair", transport=inv)
            self.assertFalse(result["ok"])
            self.assertFalse(any("execute" in c for c in inv.calls))
            if fault == "changed":
                self.assertEqual(sum("cleanup" in c for c in inv.calls), 2)
            else:
                self.assertFalse(any("prepare" in c for c in inv.calls))

    def test_worker_binding_and_strict_inventory(self):
        def runner(args, **kw):
            data = "1, NVIDIA GPU, GPU-b, 0, 0, 8192" if "--query-gpu=" in args[1] else ""
            return CompletedProcess(args, 0, data, "")

        with tempfile.TemporaryDirectory() as root:
            lock = str(Path(root) / "gpu.lock")
            for idx in (0, 1):
                status = gpu_guard.check_gpu_status(device_index=idx, device_uuid="GPU-b", lock_path=lock,
                                                    strict_inventory=True, run_fn=runner)
                self.assertEqual(status["safe_to_benchmark"], idx == 1, status)
            args = ["a" * 32, lock, "5", "GPU-b"]
            cmd = fleet._status_command({}, gpu_index=1, device_uuid="GPU-b")
            with patch.object(fleet, "_run_bounded", return_value=CompletedProcess([], 0, '{"safe_to_benchmark":true}', "")) as probe:
                fleet._worker("prepare", *args, *cmd)
                self.assertEqual(probe.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-b")
            with self.assertRaises(ValueError):
                fleet._worker("execute", *args[:-1], "GPU-a", "cuda-xray", "comm-bench")
            self.assertTrue(fleet._worker("cleanup", *args)["released"])

    def test_effective_peer_locality_before_transport(self):
        for members in (["a", "b"], ["a:1", "b:0"]):
            cfg = config()
            cfg["clusters"]["pair"].update(nodes=members, transport="ib")
            args = ["--tool", "ib-write-bw"]
            for peer in ("alpha", "192.0.2.1"):
                result = fleet.plan_fleet_action(cfg, "comm-bench", cluster="pair", args=args,
                                                 peer_map={members[1]: peer})
                self.assertTrue(result["ok"])
            for peer in ("gamma", "192.0.2.3", "unknown"):
                transport = Mock()
                result = fleet.run_fleet_comm_bench(cfg, "pair", args=args, transport=transport,
                                                   peer_map={members[1]: peer})
                self.assertEqual((result["exit_code"], result["code"]), (3, "CROSS_SITE_COLLECTIVE_BLOCKED"))
                transport.run.assert_not_called()
            cfg["nodes"]["a"]["rdma_fabric"] = {"peer_ip": "gamma"}
            self.assertEqual(fleet.plan_fleet_action(cfg, "comm-bench", cluster="pair", args=args)["exit_code"], 3)

    def test_placement_port(self):
        for tool, paired in (("nccl-allreduce", False), ("ib-write-bw", True)):
            plan = fleet.plan_fleet_action(config(), "comm-bench", cluster="pair", args=["--tool", tool], port=29999)
            self.assertEqual(plan["placement"]["master_port"], 29999)
            self.assertEqual("--port" in plan.get("node_args", {}).get("a:0", []), paired)

    def test_null_uuid(self):
        cfg = config()
        self.assertTrue(fleet.load_fleet_config(cfg))
        cfg["nodes"]["a"]["devices"][0]["device_uuid"] = None
        with self.assertRaises(ValueError):
            fleet.load_fleet_config(cfg)

    def test_discovery_inventory(self):
        for failure in (dict(ok=False, errors=["probe failed"]), dict(ok=True, exit_code=2), dict(ok=True, gpus=[])):
            result = fleet.discover_fleet(["alpha"], transport=Mock(run=Mock(return_value=failure)))
            self.assertFalse(result["ok"])
            self.assertTrue(result["errors"])
            self.assertIsNone(result["fleet"])
        draft = fleet.discover_fleet(["alpha", "beta"], transport=Inventory())["fleet"]
        self.assertNotIn("expected_rtt_ms", draft["clusters"]["site_a_rdma"])


def probe(**kwargs):
    run, read, ls, env = _make_fake_env(**kwargs)
    return topo.probe_topology(run_fn=run, read_file_fn=read, list_dir_fn=ls, env=env)


QUERY = "\n".join(f"{i}, GPU-{i}, NVIDIA GeForce RTX 5090, 0001:0{i+1}:00.0, 32768, 5, 5, 16, 16"
                  for i in range(3))
MATRIX = """GPU0 GPU1 GPU2  CPU Affinity  NUMA Affinity
GPU0 X NV4 SYS 0-7 0
GPU1 NV4 X SYS 0-7 0
GPU2 SYS SYS X 8-15 1"""


class TopologyTests(unittest.TestCase):
    def test_failed_inventory(self):
        result = probe()
        self.assertFalse(result["ok"])
        self.assertNotEqual(result["p2p_status"], "single_gpu")
        self.assertTrue(probe(query_csv=QUERY)["ok"])

    def test_visibility(self):
        plan_default = parallelism.plan_parallelism(gpus_spec="rtx5090:3")
        self.assertEqual(plan_default["recommended"]["layout"], "single_gpu")
        self.assertEqual(plan_default["recommended_cuda_visible_devices"], "0")
        self.assertIsNotNone(plan_default["parallel_utilization_advice"])
        self.assertEqual(cli._summarize_for_out("parallel-plan", plan_default, "plan.json")["recommended_cuda_visible_devices"],
                         plan_default["recommended"]["cuda_visible_devices"])
        plan = parallelism.plan_parallelism(gpus_spec="rtx5090:3", optimize_for="multi_gpu_latency")
        self.assertEqual(plan["recommended_cuda_visible_devices"], "0,1")
        self.assertEqual(cli._summarize_for_out("parallel-plan", plan, "plan.json")["recommended_cuda_visible_devices"],
                         plan["recommended"]["cuda_visible_devices"])
        for mask in ("2", "GPU-2", "", "-1"):
            report = probe(query_csv=QUERY, env={"CUDA_VISIBLE_DEVICES": mask})
            self.assertEqual(report["gpu_count"], 3)
            if mask in ("", "-1"):
                with self.assertRaises(ValueError):
                    parallelism.plan_parallelism(topo_info=report)
                continue
            plan = parallelism.plan_parallelism(topo_info=report)
            self.assertEqual(len(plan["physical_gpus"]), 3)
            self.assertEqual(report["recommended_ordering"]["ordered_indices"], [2])
            self.assertIn("CUDA_VISIBLE_DEVICES_SUBSET", plan["warning_codes"])
            self.assertTrue(all(c["gpu_indices"] == [2] for c in plan["candidates"]))

    def test_mixed_interconnect(self):
        report = probe(query_csv=QUERY, topo_text=MATRIX)
        self.assertNotEqual(report["p2p_status"], "nvlink")
        plan = parallelism.plan_parallelism(topo_info=report)
        links = {c["tp"]: c["interconnect"] for c in plan["candidates"] if c["layout"] == "tp"}
        self.assertEqual(links[2]["kind"], "nvlink")
        self.assertEqual(links[3]["kind"], "cross_numa_pcie")
        self.assertLess(links[3]["effective_bw_gbs"], links[2]["effective_bw_gbs"])

    def test_mixed_header_and_nonzero_indices(self):
        for index in (0, 2):
            a, b = f"GPU{index}", f"GPU{index+1}"
            result = topo.parse_nvidia_smi_topo(
                f"{a} {b}  NIC0\tCPU Affinity  NUMA Affinity\n{a} X PIX SYS 0-7 0\n{b} PIX X PIX 8-15 1\n"
                "NIC Legend:\n NIC0: mlx5_0")
            self.assertEqual(result["gpu_matrix"][a][b], "PIX")
            self.assertEqual(result["gpu_cpu_affinity"][a], "0-7")
            self.assertEqual(result["gpu_numa_affinity"][b], 1)
            self.assertEqual(result["gpu_nic_affinity"][a]["mlx5_0"], "SYS")

    def test_acs_domains(self):
        for domain in ("0000", "0001"):
            bridge = (f"{domain}:00:01.0 PCI bridge: Root Port\n"
                      " Bus: primary=00, secondary=01, subordinate=03\n ACSCtl: ReqRedir+ CmpltRedir+")
            report = probe(query_csv=QUERY, lspci_text=bridge)
            self.assertEqual("PCIE_ACS_P2P_BLOCKED" in report["diagnostic_codes"], domain == "0001")

    def test_planner_dimensions_and_memory(self):
        self.assertTrue(parallelism.plan_parallelism(gpus_spec="rtx5090", kv_bits=8)["ok"])
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                parallelism.plan_parallelism(topo_info={"gpus": [{"memory_total_gib": bad}] * 2})
            for field in ("params_b", "quant_bits", "kv_bits", "num_heads", "head_dim", "vocab_size",
                          "layers", "context_len", "concurrency", "kv_heads", "moe_experts", "active_experts"):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    parallelism.plan_parallelism(gpus_spec="rtx5090", **{field: bad})
