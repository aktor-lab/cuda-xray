"""Comprehensive non-mocked CPU-only regression tests for cuda-xray v0.6.1 field fixes.

Covers all 7 field-bug areas plus updated SKILL.md workflow policy:
  1. `race --graduate`: shape-key multiplication guard & live harness probe, `--generate-code`
     on accelerated `sm_XXa` targets, header-aware `bench-cache` + `--cache-dir` isolation,
     `nvcc` wrapper `cuobjdump` discovery + `--cuobjdump`, `--max-clock-drift-pct` &
     unlocked-desktop handling when `timing_drift_pct < 0.5%`.
  2. `inspect`: `--decode-only` burst windowing / warmup-gap pruning, whole-trace macro-gap
     idle inflation guard, `--baseline`/`--merged` `>10%` launch-count skew warning/guard,
     and dropping redundant `Next Command: ... dev-check ...` line.
  3. `check`: `Arch-Check (...): PASS (verdict=PORTABLE)` instead of `verdict=None`, and
     suppressing `MISSING_L2_EVICT_FIRST` on intentionally L2-resident `_l2` / `evict_last` kernels.
  4. `ablate`: empty `{exp_csv}` preservation for 0-toggle arms (`anchor_off`) under `argparse`.
  5. `build-fast`: `-arch=` / `-I` include flags, Zig target & `--build-flag` pass-through,
     and suppressing CMake `-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache` hint on pure Zig projects.
  6. `SKILL.md`: `inspect --out` flag fix, `< 12,000` byte budget, and 2-tier/roofline-stop policy.
  7. Lachesis `verify-sync`: `cvt.rna.tf32.f32`, standalone `mma.sync.aligned.m16n8k32...e4m3`,
     and warp-private SMEM `bar.warp.sync` false-positive elimination (with negative control).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU execution, Python 3.9+ compatible.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

_KLIB_WB_PATCHER = None


def setUpModule() -> None:
    global _KLIB_WB_PATCHER
    _KLIB_WB_PATCHER = patch.dict(os.environ, {"CUDA_XRAY_KLIB_WRITEBACK": "0"})
    _KLIB_WB_PATCHER.start()


def tearDownModule() -> None:
    if _KLIB_WB_PATCHER is not None:
        _KLIB_WB_PATCHER.stop()

import cuda_xray
from cuda_xray import (
    ablate,
    agent_workflow,
    arch_check,
    bench_kernel,
    build_fast,
    cli,
    lachesis,
    multi_kernel,
    pick,
    toolchain,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _create_sqlite_with_rows(
    db_path: Path,
    strings: dict[int, str],
    kernel_rows: list[tuple],
    runtime_rows: list[tuple] | None = None,
) -> None:
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        cur.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER,
                streamId INTEGER, mangledName INTEGER, demangledName INTEGER, shortName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
                graphId INTEGER, graphNodeId INTEGER, registersPerThread INTEGER,
                localMemoryPerThread INTEGER, localMemoryTotal INTEGER
            )
            """
        )
        cur.execute(
            'CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, "end" INTEGER, nameId INTEGER, correlationId INTEGER)'
        )
        cur.executemany("INSERT INTO StringIds VALUES (?, ?)", list(strings.items()))
        cur.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            kernel_rows,
        )
        if runtime_rows:
            cur.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)", runtime_rows)
        con.commit()
    finally:
        con.close()


class TestV061RaceGraduateFixes(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    def test_shape_key_multiplication_guard_explicit_override_and_live_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ptx_f = root / "topk.ptx"
            ptx_f.write_text(
                ".version 8.7\n.target sm_121a\n.address_size 64\n"
                ".visible .entry topk_k(.param .u64 a) {\n"
                "  .reg .f32 %f<4>;\n  add.f32 %f1, %f2, %f3;\n  ret;\n}\n",
                encoding="utf-8",
            )

            # 1. Dry-run plan on T=1,L=131072,K=2048,Z=130000 MUST NOT multiply to 34.9T elems!
            rc, out, err = _run_cli([
                "race", "--graduate", "--dry-run-plan",
                "--baseline", str(ptx_f),
                "--candidate", str(ptx_f),
                "--entry", "topk_k",
                "--arch", "sm_121a",
                "--shapes", "T=1,L=131072,K=2048,Z=130000",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            plan = json.loads(out)
            self.assertTrue(plan["ok"])
            self.assertLessEqual(plan["output_elements"], bench_kernel.MAX_AUTO_OUTPUT_ELEMENTS)
            self.assertEqual(plan["output_elements"], 2048)
            self.assertEqual(plan["ephemeral_diff_spec"]["base_output_elements"], 2048)
            self.assertNotEqual(plan["ephemeral_diff_spec"]["output_elements"], "T*L*K*Z")
            self.assertIn("output_elements_warning", plan)

            # 2. Explicit --output-elements expression ("T*K") and integer ("1024")
            rc_expr, out_expr, err_expr = _run_cli([
                "race", "--graduate", "--dry-run-plan",
                "--baseline", str(ptx_f),
                "--candidate", str(ptx_f),
                "--entry", "topk_k",
                "--arch", "sm_121a",
                "--shapes", "T=2,L=131072,K=1024,Z=130000",
                "--output-elements", "T*K",
                "--json",
            ])
            self.assertEqual(rc_expr, 0, err_expr)
            plan_expr = json.loads(out_expr)
            self.assertEqual(plan_expr["output_elements"], 2048)
            self.assertEqual(plan_expr["output_elements_source"], "explicit")
            self.assertEqual(plan_expr["ephemeral_diff_spec"]["output_elements"], "T*K")

            # 3. Non-mocked live harness probe reads exact output_elements=64 on huge multi-key shape!
            runner_src = """#!{py}
import json, struct, sys, time
args = sys.argv[1:]
kv = {{}}
i = 0
while i < len(args):
    a = args[i]
    if a == "--grad-mode":
        kv["grad_mode"] = True
        i += 1
    elif a.startswith("--") and i + 1 < len(args):
        kv[a[2:]] = args[i + 1]
        i += 2
    else:
        i += 1
mode = kv.get("mode", "bench")
variant = kv.get("variant", "baseline")
slot = kv.get("slot", "r0_s0_" + variant)
run_nonce = kv.get("run-nonce", "")
bsha = kv.get("binary-sha256", "")
warmup = int(kv.get("warmup", "1"))
iters = int(kv.get("iters", "5"))
l2_flush_mib = int(kv.get("l2-flush-mib", "0"))
canary_bytes = int(kv.get("canary-bytes", "256"))
n = 64
output_bytes = int(kv.get("output-bytes", str(n * 4)))
dev_uuid = "GPU-11111111-2222-3333-4444-555555555555"
dims = {{"T": 1, "L": 131072, "K": 2048, "Z": 130000}}
if kv.get("shape-json"):
    dims = {{str(k): int(v) for k, v in json.loads(kv["shape-json"]).items()}}
if mode == "diff":
    with open(kv["input-x"], "rb") as fin:
        raw_x = fin.read()
    xs = struct.unpack("<" + "f" * n, raw_x[: n * 4])
    payload = struct.pack("<" + "f" * n, *[x * 2.0 + 1.0 for x in xs])
    with open(kv["output-file"], "rb") as fpre:
        pre = fpre.read()
    lead = pre[:canary_bytes]
    trail = pre[canary_bytes + output_bytes : canary_bytes + output_bytes + canary_bytes]
    with open(kv["output-file"], "wb") as fout:
        fout.write(lead + payload + trail)
    print(json.dumps({{
        "ok": True, "mode": "diff", "variant": variant, "slot": slot,
        "inputs_immutable": True, "kernel": "topk_k", "function_name": "topk_k",
        "device": "Synthetic Blackwell GPU", "device_index": 0, "device_uuid": dev_uuid,
        "sm_arch": "sm_120a", "dtype": "f32", "shape": dims,
        "output_elements": n, "output_bytes": output_bytes, "canary_bytes": canary_bytes,
        "binary_sha256": bsha, "canary_ok": True,
    }}))
    sys.exit(0)
t_start = time.time()
time.sleep(0.002)
t_req = time.time()
time.sleep(0.001)
t_ack = time.time()
time.sleep(0.002)
t_end = time.time()
clk = {clk_mhz} if (variant == "candidate" and "r1" in slot) else 2460.0
samples = [{med_us}] * max(1, iters)
print(json.dumps({{
    "ok": True, "mode": "bench", "variant": variant, "slot": slot,
    "inputs_immutable": True, "kernel": "topk_k", "function_name": "topk_k",
    "device": "Synthetic Blackwell GPU", "device_index": 0, "device_uuid": dev_uuid,
    "sm_arch": "sm_120a", "dtype": "f32", "shape": dims,
    "output_elements": n, "warmup": warmup, "warmup_executed": warmup, "iters": iters,
    "l2_cache_bytes": 64 * 1024 * 1024, "l2_flushed_bytes": l2_flush_mib * 1024 * 1024,
    "measurement_start_s": t_start, "measurement_end_s": t_end, "run_nonce": run_nonce,
    "binary_sha256": bsha, "canary_ok": True,
    "clock_sm_mhz": clk, "power_w": 180.0, "temp_c": 65.0,
    "telemetry_device_uuid": dev_uuid,
    "telemetry_sample_intervals_s": [[t_req, t_ack]],
    "telemetry_samples": [
        {{"t_req_s": t_req, "t_ack_s": t_ack, "device_uuid": dev_uuid, "clock_sm_mhz": clk, "power_w": 180.0, "temp_c": 65.0}}
    ],
    "median_us": {med_us}, "raw_samples_us": samples,
}}))
"""
            base_bin = root / "base_topk.py"
            cand_bin = root / "cand_topk.py"
            # Candidate has 2512 MHz vs 2460 MHz (~2.11% SM clock jitter) with 0.0% timing drift!
            base_bin.write_text(runner_src.format(py=sys.executable, med_us=100.0, clk_mhz=2460.0), encoding="utf-8")
            cand_bin.write_text(runner_src.format(py=sys.executable, med_us=70.0, clk_mhz=2512.0), encoding="utf-8")
            base_bin.chmod(0o755)
            cand_bin.chmod(0o755)

            grad_res = bench_kernel.run_bench_kernel_graduate(
                baseline=base_bin,
                candidate=cand_bin,
                entry="topk_k",
                arch="sm_120a",
                shapes=["T=1,L=131072,K=2048,Z=130000"],
                rounds=2,
                warmup=1,
                iters=5,
                l2_flush_mib=192,
                auto_telemetry=False,
                graduate_fn=lambda **kw: {"ok": True, "verdict": "GRADUATED", "entry": kw["entry"]},
            )
            self.assertTrue(grad_res["ok"], grad_res)
            self.assertEqual(grad_res["verdict"], "GRADUATED")
            self.assertEqual(grad_res["ephemeral_diff_spec"]["base_output_elements"], 64)
            self.assertEqual(grad_res["ephemeral_diff_spec"]["output_elements"], 64)

    def test_compile_uses_generate_code_hashes_headers_and_respects_cache_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc_dir = root / "include"
            inc_dir.mkdir()
            hdr = inc_dir / "tile_helper.cuh"
            hdr.write_text("#define TILE_VAL 1\n", encoding="utf-8")
            cu = root / "bench_k.cu"
            cu.write_text('#include "tile_helper.cuh"\n__global__ void k() {}\n', encoding="utf-8")

            custom_cache = root / "custom_cache_dir"
            seen_cmds: list[list[str]] = []

            def fake_nvcc_run(cmd, **kwargs):
                seen_cmds.append(list(cmd))
                out_idx = cmd.index("-o") + 1
                out_p = Path(cmd[out_idx])
                out_p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                out_p.chmod(0o755)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            # 1. Cold compile on sm_121a: emits --generate-code=arch=compute_121a,code=[sm_121a]
            #    and places binary strictly INSIDE custom_cache/bench-cache (NOT root/bench-cache)!
            b1, err1, hit1 = bench_kernel._compile_standalone_cu(
                cu,
                arch="sm_121a",
                include_dirs=[str(inc_dir)],
                cache_dir=custom_cache,
                run_fn=fake_nvcc_run,
            )
            self.assertIsNone(err1)
            self.assertIsNotNone(b1)
            self.assertFalse(hit1)
            self.assertIn("--generate-code=arch=compute_121a,code=[sm_121a]", seen_cmds[0])
            self.assertNotIn("-arch=sm_121a", seen_cmds[0])
            self.assertTrue(str(b1).startswith(str(custom_cache / "bench-cache")))
            self.assertFalse((root / "bench-cache").exists())

            # 2. Warm cache hit when neither .cu nor .cuh changed
            b2, err2, hit2 = bench_kernel._compile_standalone_cu(
                cu,
                arch="sm_121a",
                include_dirs=[str(inc_dir)],
                cache_dir=custom_cache,
                run_fn=fake_nvcc_run,
            )
            self.assertIsNone(err2)
            self.assertTrue(hit2)
            self.assertEqual(b1, b2)
            self.assertEqual(len(seen_cmds), 1)

            # 3. Edit ONLY the #included local .cuh header -> MUST invalidate bench-cache!
            hdr.write_text("#define TILE_VAL 2\n", encoding="utf-8")
            b3, err3, hit3 = bench_kernel._compile_standalone_cu(
                cu,
                arch="sm_121a",
                include_dirs=[str(inc_dir)],
                cache_dir=custom_cache,
                run_fn=fake_nvcc_run,
            )
            self.assertIsNone(err3)
            self.assertFalse(hit3)
            self.assertNotEqual(b1, b3)
            self.assertEqual(len(seen_cmds), 2)

            # 4. Non-accelerated sm_120 still emits -arch=sm_120; cache_dir="off" bypasses cache
            b4, err4, hit4 = bench_kernel._compile_standalone_cu(
                cu,
                arch="sm_120",
                include_dirs=[str(inc_dir)],
                cache_dir="off",
                run_fn=fake_nvcc_run,
            )
            self.assertIsNone(err4)
            self.assertFalse(hit4)
            self.assertIn("-arch=sm_120", seen_cmds[-1])
            self.assertIsNotNone(b4)

    def test_cuobjdump_resolved_from_nvcc_wrapper_and_explicit_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_cuda_bin = root / "opt_cuda_134" / "bin"
            real_cuda_bin.mkdir(parents=True)
            real_nvcc = real_cuda_bin / "nvcc"
            real_cuobjdump = real_cuda_bin / "cuobjdump"
            real_nvcc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            real_cuobjdump.write_text(
                "#!/bin/sh\n"
                "echo 'Fatbin elf code:'\n"
                "echo 'arch = sm_120a'\n"
                "echo 'sm = 120a'\n",
                encoding="utf-8",
            )
            real_nvcc.chmod(0o755)
            real_cuobjdump.chmod(0o755)

            # Wrapper ~/.local/bin/nvcc referencing real_nvcc (cuobjdump is NOT on PATH!)
            local_bin = root / "local_bin"
            local_bin.mkdir()
            nvcc_wrap = local_bin / "nvcc"
            nvcc_wrap.write_text(f'#!/bin/sh\nexec "{real_nvcc}" "$@"\n', encoding="utf-8")
            nvcc_wrap.chmod(0o755)

            discovered = toolchain.discover_cuda_tool("cuobjdump", env={"PATH": str(local_bin)})
            self.assertEqual(discovered, str(real_cuobjdump))

            # Explicit --cuobjdump override works directly in arch_check._resolve_cuobjdump_bin & CLI
            self.assertEqual(arch_check._resolve_cuobjdump_bin(real_cuobjdump), str(real_cuobjdump))
            p_rc = cli.build_parser().parse_args([
                "race", "--graduate", "--baseline", "a.cu", "--candidate", "b.cu",
                "--cuobjdump", str(real_cuobjdump), "--max-clock-drift-pct", "3.5",
            ])
            self.assertEqual(p_rc.cuobjdump, str(real_cuobjdump))
            self.assertAlmostEqual(p_rc.max_clock_drift_pct, 3.5)

    def test_unlocked_desktop_clock_drift_handling_and_explicit_override(self) -> None:
        # 2.08% SM clock drift (2460 -> 2512 MHz), 0.0% timing drift, 1.0 C temp drift
        samples = [
            {"variant": "baseline", "slot": "r0_s0", "median_us": 100.0, "clock_sm_mhz": 2460.0, "power_w": 180.0, "temp_c": 65.0},
            {"variant": "candidate", "slot": "r0_s1", "median_us": 75.0, "clock_sm_mhz": 2512.0, "power_w": 175.0, "temp_c": 66.0},
            {"variant": "baseline", "slot": "r0_s2", "median_us": 100.0, "clock_sm_mhz": 2460.0, "power_w": 180.0, "temp_c": 65.0},
        ]
        # 1. Default discrete limit + timing_drift < 0.5% -> cleanly accepted with warning
        d_ok = pick.evaluate_telemetry_drift(
            samples,
            max_clock_drift_pct=2.0,
            within_round_timing_drift_pct=0.0,
            across_round_timing_drift_pct=0.0,
            explicit_clock_drift_limit=False,
        )
        self.assertTrue(d_ok["ok"], d_ok)
        self.assertTrue(d_ok["clock_drift_relaxed"])
        self.assertTrue(d_ok["warnings"])

        # 2. High timing drift (>= 0.5%) -> NOT relaxed (fail closed!)
        d_high_t = pick.evaluate_telemetry_drift(
            samples,
            max_clock_drift_pct=2.0,
            within_round_timing_drift_pct=0.8,
            across_round_timing_drift_pct=0.2,
            explicit_clock_drift_limit=False,
        )
        self.assertFalse(d_high_t["ok"])
        self.assertFalse(d_high_t["clock_drift_relaxed"])

        # 3. Explicit --max-clock-drift-pct 2.0 -> strictly enforced (fail closed!)
        d_strict = pick.evaluate_telemetry_drift(
            samples,
            max_clock_drift_pct=2.0,
            within_round_timing_drift_pct=0.0,
            across_round_timing_drift_pct=0.0,
            explicit_clock_drift_limit=True,
        )
        self.assertFalse(d_strict["ok"])

        # 4. Explicit --max-clock-drift-pct 3.0 -> accepted cleanly
        d_exp = pick.evaluate_telemetry_drift(
            samples,
            max_clock_drift_pct=3.0,
            within_round_timing_drift_pct=0.8,
            across_round_timing_drift_pct=0.2,
            explicit_clock_drift_limit=True,
        )
        self.assertTrue(d_exp["ok"])

        # 5. Runtime runner failure banner after GO_TO_GPU should not say "fix CPU pre-gate blocker first"
        banner = bench_kernel.format_bench_kernel_verdict({
            "verdict": "REVERT",
            "verdict_detail": "REVERT (RUNNER_EXECUTION_FAILED)",
            "aborted_before_gpu": False,
            "errors": ["candidate runner failed (rc=2)"],
            "dev_check": {"verdict": "GO_TO_GPU", "resources": {"registers": 48, "local_mem_bytes": 0, "spill_stores": 0, "spill_loads": 0}, "verify_sync": {"status": "SKIPPED_PURE_ALU"}},
            "elapsed_s": 1.2,
        })
        self.assertNotIn("fix CPU pre-gate blocker first", banner)
        self.assertIn("Runner Failed:", banner)


class TestV061InspectFixes(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    def test_decode_only_prunes_pre_prefill_warmup_and_avoids_idle_inflation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "plain_128k.sqlite"
            ms = 1_000_000
            strings = {
                1: "_Z16prefill_128k_gemmPKfPf",
                2: "prefill_128k_gemm",
                3: "_Z15decode_gemv_128PKfPf",
                4: "decode_gemv_128",
                5: "cudaStreamSynchronize",
            }
            rows: list[tuple] = []
            # Tiny graphed warmup token at t = 6,670 ms (6 kernels)
            t = 6_670 * ms
            for _ in range(6):
                rows.append((t, t + 50_000, 0, 1, 7, 3, 4, 4, 48, 1, 1, 256, 1, 1, 0, 0, 1, 10, 48, 0, 0))
                t += 52_000
            # 44-second ungraphed 128K prefill (t = 6,700 ms .. 50,500 ms)
            t = 6_700 * ms
            for _ in range(44):
                rows.append((t, t + 990 * ms, 0, 1, 7, 1, 2, 2, 128, 1, 1, 256, 1, 1, 0, 0, 0, 0, 64, 0, 0))
                t += 995 * ms
            # Steady-state graphed decode cluster at t = 50,500 ms .. 50,600 ms (100 dense kernels, ~96% busy)
            t = 50_500 * ms
            for _ in range(100):
                rows.append((t, t + 960_000, 0, 1, 7, 3, 4, 4, 48, 1, 1, 256, 1, 1, 0, 0, 2, 20, 48, 0, 0))
                t += 980_000
            rt_rows = [(50_500 * ms + i * ms, 50_500 * ms + i * ms + 1000, 5, i) for i in range(60)]
            _create_sqlite_with_rows(db, strings, rows, runtime_rows=rt_rows)

            res = agent_workflow.run_next(db, chip="gb10", decode_only=True)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["bottleneck"]["short_name"], "decode_gemv_128")
            self.assertGreater(res["summary"]["gpu_busy_pct"], 90.0)
            self.assertLess(res["summary"]["gpu_idle_pct"], 10.0)
            self.assertGreaterEqual(res["window"]["dropped_warmup_bursts"], 1)
            self.assertNotEqual(res["tier"], agent_workflow.TIER_0)
            # Redundant `Next Command: ... dev-check ...` line dropped when RECOMMENDED_NEXT_COMMAND is present!
            self.assertIn("RECOMMENDED_NEXT_COMMAND:", res["action_card"])
            self.assertNotIn("Next Command:", res["action_card"])
            self.assertIn("dev-check", res["next_command"])  # JSON field preserved for backward compat

    def test_whole_trace_macro_gaps_do_not_falsely_classify_prefill_as_tier0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "prefill_session.sqlite"
            ms = 1_000_000
            strings = {
                1: "_Z16moe_w1_prefill_kPKfPf",
                2: "moe_w1_prefill_k",
                3: "cudaDeviceSynchronize",
            }
            rows: list[tuple] = []
            # Init kernel at t = 100 ms
            rows.append((100 * ms, 102 * ms, 0, 1, 7, 1, 2, 2, 96, 1, 1, 256, 1, 1, 0, 0, 0, 0, 64, 0, 0))
            # 15-second model-load gap, then warm prefill burst 1 (15,100..15,600 ms, 98% busy)
            t = 15_100 * ms
            for _ in range(50):
                rows.append((t, t + 9_800_000, 0, 1, 7, 1, 2, 2, 96, 1, 1, 256, 1, 1, 0, 0, 0, 0, 64, 0, 0))
                t += 10_000_000
            # 3-second inter-request gap, then warm prefill burst 2 (18,600..19,100 ms, 98% busy)
            t = 18_600 * ms
            for _ in range(50):
                rows.append((t, t + 9_800_000, 0, 1, 7, 1, 2, 2, 96, 1, 1, 256, 1, 1, 0, 0, 0, 0, 64, 0, 0))
                t += 10_000_000
            rt_rows = [(15_100 * ms + i * 500_000, 15_100 * ms + i * 500_000 + 2_000_000, 3, i) for i in range(60)]
            _create_sqlite_with_rows(db, strings, rows, runtime_rows=rt_rows)

            res = agent_workflow.run_next(db, chip="gb10", decode_only=False)
            self.assertTrue(res["ok"], res)
            self.assertGreaterEqual(res["summary"]["macro_idle_gap_count"], 2)
            self.assertGreater(res["summary"]["active_burst_busy_pct"], 95.0)
            self.assertNotEqual(res["tier"], agent_workflow.TIER_0)
            self.assertIn("Active Bursts:", res["action_card"])
            self.assertIn("--min-ts-ms", res["action_card"])

    def test_merged_attribution_launch_count_skew_warns_and_guards_false_spillover(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_db = root / "base_29r.sqlite"
            merg_db = root / "merg_36r.sqlite"
            strings = {
                1: "edited_screen_k",
                2: "untouched_norm_k",
            }
            # Baseline: 29 rounds (edited=100 us/rnd, untouched=50 us/rnd)
            b_rows = []
            t = 1_000_000
            for _ in range(29):
                b_rows.append((t, t + 100_000, 0, 1, 7, 1, 1, 1, 64, 1, 1, 256, 1, 1, 0, 0, 1, 1, 48, 0, 0))
                t += 105_000
                b_rows.append((t, t + 50_000, 0, 1, 7, 2, 2, 2, 64, 1, 1, 256, 1, 1, 0, 0, 1, 2, 32, 0, 0))
                t += 55_000
            _create_sqlite_with_rows(base_db, strings, b_rows)

            # Merged: 36 rounds (+24.1% launch count skew!), edited faster (70 us/rnd), untouched IDENTICAL per-call (50 us/rnd)
            m_rows = []
            t = 1_000_000
            for _ in range(36):
                m_rows.append((t, t + 70_000, 0, 1, 7, 1, 1, 1, 64, 1, 1, 256, 1, 1, 0, 0, 1, 1, 48, 0, 0))
                t += 75_000
                m_rows.append((t, t + 50_000, 0, 1, 7, 2, 2, 2, 64, 1, 1, 256, 1, 1, 0, 0, 1, 2, 32, 0, 0))
                t += 55_000
            _create_sqlite_with_rows(merg_db, strings, m_rows)

            # 1. Default rounds=1 -> detects >10% launch skew, warns, and guards false spillover alarm!
            res_skew = multi_kernel.attribute_nsys(
                baseline_sqlite=base_db,
                merged_sqlite=merg_db,
                edited_kernels=["edited_screen_k"],
            )
            self.assertTrue(res_skew["ok"])
            self.assertTrue(res_skew["launch_count_skew"]["detected"])
            self.assertGreater(res_skew["launch_count_skew"]["skew_pct"], 10.0)
            self.assertTrue(any(w["code"] == "LAUNCH_COUNT_SKEW" for w in res_skew["warnings"]))
            self.assertTrue(res_skew["spillover"]["skew_guarded"])
            self.assertFalse(res_skew["spillover"]["interaction_detected"])
            self.assertEqual(res_skew["spillover"]["recommended_action"], "SPECIFY_ROUNDS")
            self.assertIn("LAUNCH_COUNT_SKEW", res_skew["summary_text"])

            # 2. Explicit --rounds-baseline 29 --rounds-merged 36 -> clean per-round attribution (-30 us/round!)
            res_norm = multi_kernel.attribute_nsys(
                baseline_sqlite=base_db,
                merged_sqlite=merg_db,
                edited_kernels=["edited_screen_k"],
                rounds_baseline=29,
                rounds_merged=36,
            )
            self.assertFalse(res_norm["launch_count_skew"]["detected"])
            self.assertFalse(res_norm["spillover"]["interaction_detected"])
            self.assertAlmostEqual(res_norm["totals"]["edited_delta_us"], -30.0, places=2)
            self.assertAlmostEqual(res_norm["totals"]["untouched_delta_us"], 0.0, places=2)


class TestV061CheckFixes(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    def test_check_populates_arch_check_verdict_portable_not_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ptx_f = Path(td) / "port.ptx"
            ptx_f.write_text(
                ".version 8.7\n.target sm_120\n.address_size 64\n"
                ".visible .entry vec_ok(.param .u64 a) {\n"
                "  .reg .f32 %f<4>;\n  add.f32 %f1, %f2, %f3;\n  ret;\n}\n",
                encoding="utf-8",
            )
            res = agent_workflow.run_check(
                ptx_f,
                arch="sm_120",
                target_arch="sm_121a",
                entry="vec_ok",
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["arch_check"]["verdict"], "PORTABLE")
            self.assertIn("Arch-Check (sm_121a): PASS (verdict=PORTABLE)", res["summary_text"])
            self.assertNotIn("verdict=None", res["summary_text"])

            # Non-portable target (sm_120a PTX -> sm_121a) emits NOT_PORTABLE, never None
            ptx_a = Path(td) / "nonport.ptx"
            ptx_a.write_text(
                ".version 8.7\n.target sm_120a\n.address_size 64\n"
                ".visible .entry vec_a(.param .u64 a) {\n"
                "  .reg .f32 %f<4>;\n  add.f32 %f1, %f2, %f3;\n  ret;\n}\n",
                encoding="utf-8",
            )
            res_np = agent_workflow.run_check(
                ptx_a,
                arch="sm_120a",
                target_arch="sm_121a",
                entry="vec_a",
            )
            self.assertFalse(res_np["ok"])
            self.assertEqual(res_np["arch_check"]["verdict"], "NOT_PORTABLE")
            self.assertIn("verdict=NOT_PORTABLE", res_np["summary_text"])
            self.assertNotIn("verdict=None", res_np["summary_text"])

    def test_check_suppresses_missing_l2_evict_first_on_l2_resident_kernels(self) -> None:
        loads = "\n".join(f"  ld.global.u32 %r{i}, [%rd1+{i*4}];" for i in range(16))
        ptx_stream = (
            ".version 8.7\n.target sm_120a\n.address_size 64\n"
            ".visible .entry k(.param .u64 a) {\n"
            "  .reg .b32 %r<20>; .reg .f32 %f<4>; .reg .b64 %rd<2>;\n"
            f"{loads}\n  fma.rn.f32 %f1, %f2, %f3, %f1;\n  ret;\n}}\n"
        )
        # 1. Intentionally L2-resident `_l2` kernel -> suppressed
        _, warns_l2 = agent_workflow._lint_blackwell_antipatterns(
            source_text=None,
            ptx_text=ptx_stream,
            arch="sm_120a",
            kernel_rec={"short_name": "df2q_int4_screen_score_b8_l2", "kernel": "_Z28df2q_int4_screen_score_b8_l2PKf"},
        )
        self.assertNotIn("MISSING_L2_EVICT_FIRST", {w["code"] for w in warns_l2})

        # 2. Streaming `_cs` kernel without evict hints -> still warns
        _, warns_cs = agent_workflow._lint_blackwell_antipatterns(
            source_text=None,
            ptx_text=ptx_stream,
            arch="sm_120a",
            kernel_rec={"short_name": "df2q_int4_screen_score_b8_cs", "kernel": "_Z28df2q_int4_screen_score_b8_csPKf"},
        )
        self.assertIn("MISSING_L2_EVICT_FIRST", {w["code"] for w in warns_cs})

        # 3. Kernel explicitly using L2::evict_last -> suppressed
        ptx_evict_last = ptx_stream.replace("ld.global.u32 %r0", "ld.global.L2::evict_last.u32 %r0")
        _, warns_el = agent_workflow._lint_blackwell_antipatterns(
            source_text=None,
            ptx_text=ptx_evict_last,
            arch="sm_120a",
            kernel_rec={"short_name": "custom_gemv_k", "kernel": "custom_gemv_k"},
        )
        self.assertNotIn("MISSING_L2_EVICT_FIRST", {w["code"] for w in warns_el})


class TestV061AblateAndBuildFastFixes(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    def test_ablate_run_handles_empty_exp_csv_under_real_argparse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            probe = root / "probe_argparse.py"
            probe.write_text(
                "import argparse, json\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--exp-csv', required=True)\n"
                "args = ap.parse_args()\n"
                "on = [t for t in args.exp_csv.split(',') if t]\n"
                "ms = 10.0 - 1.5 * ('a' in on) - 0.5 * ('b' in on)\n"
                "print(json.dumps({'ok': True, 'ms_per_round': ms, 'seen_csv': args.exp_csv}))\n",
                encoding="utf-8",
            )
            plan = ablate.plan_ablation(["a", "b"], design="loo")
            # Unquoted `--exp-csv {exp_csv}` previously failed argparse rc=2 on anchor_off!
            res = ablate.run_ablation(
                plan=plan,
                cmd_template=f"{sys.executable} {probe} --exp-csv {{exp_csv}}",
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["errors"], [])
            by_id = {r["run_id"]: r for r in res["runs"]}
            self.assertAlmostEqual(by_id["anchor_off"]["metric"], 10.0, places=4)
            self.assertAlmostEqual(by_id["anchor_on"]["metric"], 8.0, places=4)

            # Also verify `--exp-csv={exp_csv}` and `{exp_flags}` token rendering directly
            self.assertEqual(
                ablate._render_ablation_argv("probe --exp-csv {exp_csv}", exp_flags="", exp_csv="", run_id="anchor_off", replicate=1),
                ["probe", "--exp-csv", ""],
            )
            self.assertEqual(
                ablate._render_ablation_argv("probe --exp-csv {exp_csv}", exp_flags="--exp a,b", exp_csv="a,b", run_id="r0", replicate=1),
                ["probe", "--exp-csv", "a,b"],
            )
            self.assertEqual(
                ablate._render_ablation_argv("probe --exp-csv={exp_csv}", exp_flags="", exp_csv="", run_id="anchor_off", replicate=1),
                ["probe", "--exp-csv="],
            )
            self.assertEqual(
                ablate._render_ablation_argv("probe {exp_flags} --id {run_id}", exp_flags="", exp_csv="", run_id="anchor_off", replicate=1),
                ["probe", "--id", "anchor_off"],
            )
            self.assertEqual(
                ablate._render_ablation_argv("probe {exp_flags} --id {run_id}", exp_flags="--exp a,b", exp_csv="a,b", run_id="r0", replicate=1),
                ["probe", "--exp", "a,b", "--id", "r0"],
            )

    def test_ablate_quoted_shell_template_preserves_embedded_exp_flags_as_single_argv(self) -> None:
        # Compound/quoted tokens embedding `{exp_flags}` must stay a single argv element
        self.assertEqual(
            ablate._render_ablation_argv(
                'bash -c "./run.sh {exp_flags}"',
                exp_flags="--exp a,b",
                exp_csv="a,b",
                run_id="r0",
                replicate=1,
            ),
            ["bash", "-c", "./run.sh --exp a,b"],
        )
        # Empty exp_flags on anchor_off must preserve all 3 argv elements for `bash -c`
        empty_bash = ablate._render_ablation_argv(
            'bash -c "./run.sh {exp_flags}"',
            exp_flags="",
            exp_csv="",
            run_id="anchor_off",
            replicate=1,
        )
        self.assertEqual(len(empty_bash), 3)
        self.assertEqual(empty_bash[:2], ["bash", "-c"])
        self.assertEqual(empty_bash[2].strip(), "./run.sh")

        # Env-var-prefixed quoted `bash -c` template stays intact as 3 argv elements
        self.assertEqual(
            ablate._render_ablation_argv(
                'bash -c "CUDA_VISIBLE_DEVICES=0 ./run.sh {exp_flags}"',
                exp_flags="--exp a,b",
                exp_csv="a,b",
                run_id="r0",
                replicate=1,
            ),
            ["bash", "-c", "CUDA_VISIBLE_DEVICES=0 ./run.sh --exp a,b"],
        )
        empty_env_bash = ablate._render_ablation_argv(
            'bash -c "CUDA_VISIBLE_DEVICES=0 ./run.sh {exp_flags}"',
            exp_flags="",
            exp_csv="",
            run_id="anchor_off",
            replicate=1,
        )
        self.assertEqual(len(empty_env_bash), 3)
        self.assertEqual(empty_env_bash[:2], ["bash", "-c"])
        self.assertEqual(empty_env_bash[2].strip(), "CUDA_VISIBLE_DEVICES=0 ./run.sh")

        # Non-mocked end-to-end execution through real `bash -c` verifies flags arrive inside the script
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            probe = root / "probe_flags.py"
            probe.write_text(
                "import argparse, json\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--exp', default='')\n"
                "args = ap.parse_args()\n"
                "on = [t for t in args.exp.split(',') if t]\n"
                "ms = 12.0 - 2.0 * ('a' in on) - 1.0 * ('b' in on)\n"
                "print(json.dumps({'ok': True, 'ms_per_round': ms, 'seen_exp': args.exp}))\n",
                encoding="utf-8",
            )
            plan = ablate.plan_ablation(["a", "b"], design="loo")
            res = ablate.run_ablation(
                plan=plan,
                cmd_template=f'bash -c "TEST_ABLATE_ENV=1 {sys.executable} {probe} {{exp_flags}}"',
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["errors"], [])
            by_id = {r["run_id"]: r for r in res["runs"]}
            self.assertAlmostEqual(by_id["anchor_off"]["metric"], 12.0, places=4)
            self.assertAlmostEqual(by_id["anchor_on"]["metric"], 9.0, places=4)

    def test_build_fast_zig_arch_includes_target_build_flags_and_no_cmake_hint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "include").mkdir()
            (root / "extra_inc").mkdir()
            (root / "zig" / "kernels" / "cuda").mkdir(parents=True)
            cu = root / "zig" / "kernels" / "cuda" / "screen.cu"
            cu.write_text("__global__ void screen_k() {}\n", encoding="utf-8")
            (root / "build.zig").write_text(
                'pub fn build(b: *std.Build) void {\n'
                '  exe.addIncludePath(b.path("include"));\n'
                '  const sm = b.option([]const u8, "sm", "CUDA arch");\n'
                '  const step = b.step("native", "Build native");\n'
                '}\n',
                encoding="utf-8",
            )

            # 1. Explicit --arch, -I, --target, --build-flag on pure Zig project
            rc, out, err = _run_cli([
                "build-fast",
                "--build-dir", str(root),
                "--tu", "zig/kernels/cuda/screen.cu",
                "--target", "native",
                "--arch", "sm_120a",
                "-I", str(root / "extra_inc"),
                "--build-flag", "-Dsm=120",
                "--build-flag", "-Doptimize=fast",
                "--plan", "--json",
            ])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["detected_build_systems"], ["zig"])
            self.assertIn("-arch=sm_120a", res["compile_step"]["argv"])
            self.assertIn(str(root / "extra_inc"), res["compile_step"]["argv"])
            self.assertIn(str(root / "include"), res["compile_step"]["argv"])
            self.assertEqual(
                res["relink_step"]["argv"][1:],
                ["build", "native", "-Dsm=120", "-Doptimize=fast"],
            )
            # CMake ccache launcher hint MUST be suppressed on pure Zig projects!
            self.assertIsNone(res["ccache"]["cmake_hint"])
            self.assertIsNone(res["ccache"]["recommendation"])
            self.assertNotIn("CMAKE_CUDA_COMPILER_LAUNCHER", res["summary_text"])

            # 2. Without --arch, infer -arch=sm_120 from `--build-flag -Dsm=120`
            res2 = build_fast.run_build_fast(
                build_dir=root,
                tu="zig/kernels/cuda/screen.cu",
                target="native",
                build_flags=["-Dsm=120", "-Doptimize=fast"],
                which_fn=lambda name: f"/usr/bin/{name}" if name in ("zig", "nvcc", "ccache") else None,
            )
            self.assertIn("-arch=sm_120", res2["compile_step"]["argv"])
            self.assertIsNone(res2["ccache"]["recommendation"])
            self.assertNotIn("CMAKE_CUDA_COMPILER_LAUNCHER", res2["summary_text"])


class TestV061LachesisAndSkillFixes(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    def test_lachesis_cvt_rna_tf32_and_standalone_fp8_e4m3_mma(self) -> None:
        tf32_ptx = (
            ".version 8.7\n.target sm_120a\n.address_size 64\n"
            ".visible .entry tf32_k(.param .u64 p0) {\n"
            "  .reg .b32 %r<4>; .reg .f32 %f<4>; .reg .b64 %rd<2>;\n"
            "  ld.param.u64 %rd1, [p0];\n"
            "  ld.global.f32 %f1, [%rd1];\n"
            "  cvt.rna.tf32.f32 %r1, %f1;\n"
            "  st.global.b32 [%rd1], %r1;\n"
            "  ret;\n}\n"
        )
        fp8_mma_ptx = (
            ".version 8.7\n.target sm_120a\n.address_size 64\n"
            ".visible .entry fp8_mma_k(.param .u64 p0) {\n"
            "  .reg .b32 %r<12>; .reg .f32 %f<8>; .reg .b64 %rd<2>;\n"
            "  ld.param.u64 %rd1, [p0];\n"
            "  mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%f1,%f2,%f3,%f4}, {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};\n"
            "  st.global.f32 [%rd1], %f1;\n"
            "  ret;\n}\n"
        )

        # Static inspection + safe normalization pass
        ins_t = lachesis.inspect_blackwell_ops(tf32_ptx)
        self.assertEqual(ins_t["cvt_tf32_count"], 1)
        norm_t, meta_t = lachesis.normalize_safe_blackwell_noops(tf32_ptx)
        self.assertTrue(meta_t["noops_normalized"])
        self.assertEqual(meta_t["cvt_tf32_count"], 1)
        self.assertIn("mov.b32 %r1, %f1;", norm_t)

        ins_m = lachesis.inspect_blackwell_ops(fp8_mma_ptx)
        self.assertEqual(ins_m["fp8_mma_count"], 1)
        norm_m, meta_m = lachesis.normalize_safe_blackwell_noops(fp8_mma_ptx)
        self.assertTrue(meta_m["noops_normalized"])
        self.assertEqual(meta_m["fp8_mma_count"], 1)
        self.assertIn("xor.b32 %f1, %f1, %r1;", norm_m)

        # Real CPU-only evtchk verification (when evtchk is present on host)
        evtchk_bin, _ = lachesis.discover_evtchk()
        if evtchk_bin:
            with tempfile.TemporaryDirectory() as td:
                p_tf32 = Path(td) / "tf32.ptx"
                p_fp8 = Path(td) / "fp8_mma.ptx"
                p_tf32.write_text(tf32_ptx, encoding="utf-8")
                p_fp8.write_text(fp8_mma_ptx, encoding="utf-8")

                r_tf32 = lachesis.verify_ptx_sync(ptx_path=p_tf32, allow_blackwell_shims=False, evtchk_bin=evtchk_bin)
                self.assertTrue(r_tf32["ok"], r_tf32)
                self.assertEqual(r_tf32["status"], "DECODED")

                r_fp8 = lachesis.verify_ptx_sync(ptx_path=p_fp8, allow_blackwell_shims=False, evtchk_bin=evtchk_bin)
                self.assertTrue(r_fp8["ok"], r_fp8)
                self.assertEqual(r_fp8["status"], "DECODED")

    def test_lachesis_warp_private_smem_bar_warp_sync_no_false_positive(self) -> None:
        warp_smem_ptx = (
            ".version 8.7\n.target sm_120a\n.address_size 64\n"
            ".visible .entry warp_priv_smem_k(.param .u64 p0) {\n"
            "  .shared .align 4 .b32 smem[64];\n"
            "  .reg .b32 %r<6>; .reg .b64 %rd<2>;\n"
            "  ld.param.u64 %rd1, [p0];\n"
            "  mov.u32 %r1, smem;\n"
            "  st.shared.u32 [%r1], %r2;\n"
            "  bar.warp.sync 0xffffffff;\n"
            "  ld.shared.u32 %r3, [%r1];\n"
            "  st.global.u32 [%rd1], %r3;\n"
            "  ret;\n}\n"
        )
        ext = lachesis.extract_litmus_params_from_ptx(warp_smem_ptx)
        self.assertTrue(ext["warp_private_smem_sync"])
        self.assertNotIn("cta-barsync", ext["matched_templates"])
        self.assertNotIn("shared_mem_rw_no_barrier", ext["detected_primitives"])

        # Negative control: ZERO barriers at all -> MUST still match cta-barsync(barrier=False)!
        no_bar_ptx = warp_smem_ptx.replace("  bar.warp.sync 0xffffffff;\n", "")
        ext_bad = lachesis.extract_litmus_params_from_ptx(no_bar_ptx)
        self.assertFalse(ext_bad["warp_private_smem_sync"])
        self.assertIn("cta-barsync", ext_bad["matched_templates"])
        self.assertFalse(ext_bad["extracted_params"]["cta-barsync"]["params"]["barrier"])
        self.assertIn("shared_mem_rw_no_barrier", ext_bad["detected_primitives"])

        # Real CPU-only evtchk verification (when installed)
        evtchk_bin, _ = lachesis.discover_evtchk()
        if evtchk_bin:
            with tempfile.TemporaryDirectory() as td:
                p_ok = Path(td) / "warp_priv.ptx"
                p_bad = Path(td) / "no_bar.ptx"
                p_ok.write_text(warp_smem_ptx, encoding="utf-8")
                p_bad.write_text(no_bar_ptx, encoding="utf-8")

                r_ok = lachesis.verify_sync_from_ptx(ptx_path=p_ok, evtchk_bin=evtchk_bin)
                self.assertTrue(r_ok["ok"], r_ok)
                self.assertEqual(r_ok["exit_code"], 0)
                self.assertNotIn("cta-barsync", r_ok["matched_templates"])

                r_bad = lachesis.verify_sync_from_ptx(ptx_path=p_bad, evtchk_bin=evtchk_bin)
                self.assertFalse(r_bad["ok"])
                self.assertEqual(r_bad["exit_code"], 2)
                self.assertIn("cta-barsync", r_bad["mode_b"]["failed_templates"])

    def test_skill_md_out_flag_budget_and_standing_policy(self) -> None:
        self.assertEqual(cuda_xray.__version__, "0.6.2")
        skill_path = REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md"
        raw = skill_path.read_bytes()
        self.assertLessEqual(len(raw), 12000, f"SKILL.md is {len(raw)} bytes (> 12,000)")
        text = raw.decode("utf-8")
        # `inspect` example uses `--out` instead of `--json-out`
        self.assertIn("--state-file .cuda-xray/session_state.json --out next.json", text)
        for line in text.splitlines():
            if "inspect" in line:
                self.assertNotIn("--json-out", line)
        # Standing workflow policy codified cleanly
        self.assertIn("2-Tier Verification", text)
        self.assertIn("Hard Roofline-Stop", text)
        self.assertIn("1 Worker per GPU", text)


if __name__ == "__main__":
    unittest.main()
