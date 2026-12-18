"""CPU-only unit and CLI tests for cuda-xray v0.5.2:
  1. Single-device-by-default placement policy in `parallel-plan` + `--optimize-for`
  2. `fabric-info` (`probe_fabric`) with default `read_file_fn=None` on GB10 / netdev
  3. `surrogate score` accepting positional `ptx_path` alongside `--ptx`
  4. `SKILL.md` budget & single-device / cross-model reuse policy documentation

100% offline CPU-only (zero GPU execution, zero remote SSH calls).
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cuda_xray
from cuda_xray import cli, fabric, parallelism

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PTX = """\
.version 8.7
.target sm_120a
.address_size 64

.visible .entry vec_gemv_k(
    .param .u64 ptr_a,
    .param .u64 ptr_b
)
.maxntid 256, 1, 1
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd1, [ptr_a];
    ld.param.u64 %rd2, [ptr_b];
    ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd1];
    fma.rn.f32 %f1, %f2, %f3, %f4;
    st.global.v4.u32 [%rd2], {%r1, %r2, %r3, %r4};
    ret;
}
"""


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


class TestV052ParallelPlanSingleDeviceDefault(unittest.TestCase):
    def test_fitting_model_defaults_to_single_gpu_and_emits_advice(self) -> None:
        # 95.2B @ 5.2 bpw (~63.2 GiB) fits comfortably on one 128 GiB GB10 (112 GiB usable).
        plan = parallelism.plan_parallelism(
            gpus_spec="dgx-spark:2",
            layers=40,
            hidden_size=3072,
            kv_heads=1,
            num_heads=16,
            head_dim=256,
            vocab_size=262144,
            params_b=95.2,
            quant_bits=5.2,
            context_len=8192,
            interconnect="rocev2_200g",
        )
        self.assertEqual(plan["optimize_for"], "single_device_default")
        self.assertEqual(plan["recommended"]["layout"], "single_gpu")
        self.assertEqual(plan["recommended"]["tp"], 1)
        self.assertEqual(plan["recommended"]["pp"], 1)
        self.assertEqual(plan["recommended"]["ep"], 1)
        self.assertEqual(plan["recommended_cuda_visible_devices"], "0")
        self.assertTrue(plan["recommended"]["fits"])
        # Multi-GPU candidates stay visible in candidates for transparency
        layouts = {c["layout"] for c in plan["candidates"]}
        self.assertTrue({"single_gpu", "tp", "pp"}.issubset(layouts))
        advice = plan["parallel_utilization_advice"]
        self.assertIsInstance(advice, str)
        self.assertIn("tp=1", advice)
        self.assertIn("remaining 1 GPU(s)", advice)
        self.assertIn("--optimize-for multi_gpu_latency", advice)

    def test_multi_gpu_latency_flag_restores_sharding_for_fitting_model(self) -> None:
        plan = parallelism.plan_parallelism(
            gpus_spec="dgx-spark:2",
            layers=40,
            hidden_size=3072,
            kv_heads=1,
            num_heads=16,
            head_dim=256,
            vocab_size=262144,
            params_b=95.2,
            quant_bits=5.2,
            context_len=8192,
            interconnect="rocev2_200g",
            optimize_for="multi_gpu_latency",
        )
        self.assertEqual(plan["optimize_for"], "multi_gpu_latency")
        self.assertEqual(plan["recommended"]["layout"], "tp")
        self.assertEqual(plan["recommended"]["tp"], 2)
        self.assertIsNone(plan["parallel_utilization_advice"])

    def test_overflowing_model_still_shards_under_default_policy(self) -> None:
        # 200B @ 8 bpw (~196 GiB) cannot fit on a single GB10 (112 GiB usable), so multi-GPU is chosen by default.
        plan = parallelism.plan_parallelism(
            gpus_spec="dgx-spark:2",
            layers=80,
            hidden_size=8192,
            kv_heads=8,
            params_b=200.0,
            quant_bits=8.0,
            context_len=4096,
            interconnect="rocev2_200g",
        )
        single = next(c for c in plan["candidates"] if c["layout"] == "single_gpu")
        self.assertFalse(single["fits"])
        self.assertNotEqual(plan["recommended"]["layout"], "single_gpu")
        self.assertTrue(plan["recommended"]["fits"])
        self.assertIsNone(plan["parallel_utilization_advice"])

    def test_heterogeneous_single_gpu_selects_fitting_gpu_with_best_bw(self) -> None:
        # Small 8B model fits on both RTX 5090 (1792 GB/s) and DGX Spark (273 GB/s) -> picks RTX 5090 (index 0)
        small = parallelism.plan_parallelism(
            gpus_spec="rtx5090,dgx-spark",
            layers=32,
            hidden_size=4096,
            kv_heads=8,
            params_b=8.0,
            quant_bits=4.0,
        )
        self.assertEqual(small["recommended"]["layout"], "single_gpu")
        self.assertEqual(small["recommended"]["gpu_indices"], [0])

        # 60B @ 4-bit (~31+ GiB + KV) exceeds RTX 5090 usable VRAM, fits only on DGX Spark (index 1)
        medium = parallelism.plan_parallelism(
            gpus_spec="rtx5090,dgx-spark",
            layers=64,
            hidden_size=5120,
            kv_heads=8,
            params_b=60.0,
            quant_bits=4.0,
            context_len=8192,
        )
        self.assertEqual(medium["recommended"]["layout"], "single_gpu")
        self.assertEqual(medium["recommended"]["gpu_indices"], [1])

    def test_single_gpu_host_emits_no_multi_gpu_advice(self) -> None:
        plan = parallelism.plan_parallelism(gpus_spec="dgx-spark:1", params_b=8.0, quant_bits=4.0)
        self.assertEqual(plan["recommended"]["layout"], "single_gpu")
        self.assertIsNone(plan["parallel_utilization_advice"])

    def test_cli_parallel_plan_both_optimize_for_modes(self) -> None:
        base_argv = [
            "parallel-plan",
            "--gpus", "dgx-spark:2",
            "--layers", "40",
            "--hidden-size", "3072",
            "--kv-heads", "1",
            "--num-heads", "16",
            "--head-dim", "256",
            "--vocab-size", "262144",
            "--params-b", "95.2",
            "--quant-bits", "5.2",
            "--context-len", "8192",
            "--interconnect", "rocev2_200g",
            "--json",
        ]
        rc1, out1, _ = _run_cli(base_argv)
        self.assertEqual(rc1, 0, out1)
        j1 = json.loads(out1)
        self.assertEqual(j1["recommended"]["layout"], "single_gpu")
        self.assertEqual(j1["recommended"]["tp"], 1)
        self.assertIsNotNone(j1["parallel_utilization_advice"])

        rc2, out2, _ = _run_cli(base_argv + ["--optimize-for", "multi_gpu_latency"])
        self.assertEqual(rc2, 0, out2)
        j2 = json.loads(out2)
        self.assertEqual(j2["recommended"]["layout"], "tp")
        self.assertEqual(j2["recommended"]["tp"], 2)
        self.assertIsNone(j2["parallel_utilization_advice"])


class TestV052FabricInfoDefaultReaderAndSurrogatePositional(unittest.TestCase):
    def test_probe_fabric_gb10_with_default_read_file_fn_none_does_not_crash(self) -> None:
        # Simulate rdma link returning a RoCE netdev while read_file_fn is left at default None
        # (triggers the /sys/class/net/<netdev>/phys_port_id & phys_switch_id fallback path).
        rdma_json = json.dumps([
            {
                "ifname": "rocep1s0f0",
                "port": 1,
                "state": "ACTIVE",
                "physical_state": "LINK_UP",
                "netdev": "enp1s0f0np0",
            }
        ])

        def fake_run(cmd):
            if cmd[:2] == ["rdma", "link"]:
                return (0, rdma_json, "")
            return (1, "", "unavailable")

        res = fabric.probe_fabric(
            chip="gb10",
            run_fn=fake_run,
            read_file_fn=None,
            list_dir_fn=lambda _: None,
            env={},
            find_library_fn=lambda _: None,
            host_isa="aarch64",
            kernel_release="6.8.0-generic",
            memlock_limit_fn=lambda: (-1, -1),
        )
        self.assertEqual(res["chip"], "gb10")
        self.assertEqual(res["memory_model"], "unified_coherent")
        self.assertEqual(len(res["hcas"]), 1)
        self.assertEqual(res["hcas"][0]["netdev"], "enp1s0f0np0")

    def test_surrogate_score_accepts_positional_and_flag_ptx_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ptx_f = Path(tmp) / "cand.ptx"
            ptx_f.write_text(SAMPLE_PTX, encoding="utf-8")

            rc_pos, out_pos, err_pos = _run_cli(["surrogate", "score", str(ptx_f), "--arch", "sm_120a", "--json"])
            self.assertEqual(rc_pos, 0, err_pos or out_pos)
            j_pos = json.loads(out_pos)

            rc_flag, out_flag, err_flag = _run_cli(["surrogate", "score", "--ptx", str(ptx_f), "--arch", "sm_120a", "--json"])
            self.assertEqual(rc_flag, 0, err_flag or out_flag)
            j_flag = json.loads(out_flag)

            self.assertEqual(j_pos["verdict"], j_flag["verdict"])
            self.assertEqual(j_pos["arch"], "sm_120a")
            self.assertEqual(j_pos, j_flag)

            # Missing both -> clean exit 1
            rc_miss, _, _ = _run_cli(["surrogate", "score", "--arch", "sm_120a", "--json"])
            self.assertEqual(rc_miss, 1)

            # Conflicting positional and --ptx -> clean exit 1
            rc_conf, _, _ = _run_cli(["surrogate", "score", str(ptx_f), "--ptx", str(Path(tmp) / "other.ptx"), "--json"])
            self.assertEqual(rc_conf, 1)

    def test_version_and_skill_md_policy_notes(self) -> None:
        self.assertEqual(cuda_xray.__version__, "0.6.1")
        skill_path = REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md"
        raw = skill_path.read_bytes()
        self.assertLess(len(raw), 12000)
        text = raw.decode("utf-8")
        self.assertIn("Single-device default", text)
        self.assertIn("Cross-model reuse first", text)


if __name__ == "__main__":
    unittest.main()
