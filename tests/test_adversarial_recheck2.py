"""Permanent paired valid + invalid regression tests for every 58a2 Recheck 2 finding,
plus a positive simulated README end-to-end CLI workflow (CPU-only, zero GPU calls).
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import unittest

from cuda_xray.analyzer import analyze_file
from cuda_xray.capture import capture_from_nsys_csv, replay_capture
from cuda_xray.diff_tester import (
    _canonical_digest,
    build_canonical_spec_manifest,
    resolve_argv0_executable,
    run_diff_test,
    verify_diff_receipt,
)
from cuda_xray.dossier import build_dossier, canonical_kernel_id, record_attempt
from cuda_xray.pick import read_pick, run_pick
from cuda_xray.profiler import parse_ncu_csv, parse_nsys_timeline
from cuda_xray.toolchain import discover_cuda_tool

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"
TC_120A = {
    "cuda_version": "13.1.115",
    "sm_arch": "sm_120a",
    "cxx_id": "GNU",
    "cxx_version": "15.2.0",
    "flags": ["-O3"],
}


def _write_cli_runner(
    path: Path,
    *,
    a_samples: list[float] = (100.0, 100.0, 100.0),
    b_samples: list[float] = (80.0, 80.0, 80.0),
    a_reported_med: float | None = None,
    b_reported_med: float | None = None,
    bench_out_override: int | None = None,
    bench_dtype: str = "f32",
    bench_mode: str = "bench",
    device_a: str = "lab-gpu0",
    device_b: str = "lab-gpu0",
    device_index_a: int = 0,
    device_index_b: int = 0,
    device_uuid_a: str = "GPU-aaaa0000-0000-0000-0000-000000000000",
    device_uuid_b: str = "GPU-aaaa0000-0000-0000-0000-000000000000",
    omit_slot: bool = False,
    omit_raw: bool = False,
    omit_nonce: bool = False,
    omit_interval: bool = False,
    iters_override: object = None,
    omit_iters: bool = False,
    fixed_ts: float | None = None,
    bad_nonce: str | None = None,
    telem_uuid_override: str | None = None,
    telem_offset_s: float = 0.0,
) -> Path:
    code = f"""#!{sys.executable}
import json, os, statistics, struct, sys, time
from pathlib import Path

mode = sys.argv[1]
var = sys.argv[2]
is_a = var in ("A", "base")
dev = {device_a!r} if is_a else {device_b!r}
dev_idx = {device_index_a!r} if is_a else {device_index_b!r}
dev_uuid = {device_uuid_a!r} if is_a else {device_uuid_b!r}

if mode == "diff":
    n = int(sys.argv[3])
    in_a = Path(sys.argv[4])
    in_b = Path(sys.argv[5])
    out_f = Path(sys.argv[6])
    cbytes = int(sys.argv[7])
    a = in_a.read_bytes()
    b = in_b.read_bytes()
    g = bytearray(out_f.read_bytes())
    elems = len(a) // 4
    vals_a = struct.unpack("<" + "f" * elems, a)
    vals_b = struct.unpack("<" + "f" * elems, b)
    out_vals = [x * 1.25 + y for x, y in zip(vals_a, vals_b)]
    payload = struct.pack("<" + "f" * elems, *out_vals)
    g[cbytes : cbytes + len(payload)] = payload
    out_f.write_bytes(bytes(g))
    print(json.dumps({{
        "ok": True,
        "mode": "diff",
        "variant": var,
        "sm_arch": "sm_120",
        "device": dev,
        "device_index": dev_idx,
        "device_uuid": dev_uuid,
        "dtype": "f32",
        "output_elements": elems,
        "output_bytes": len(payload),
        "canary_bytes": cbytes,
        "inputs_immutable": True,
    }}))
elif mode == "bench":
    n = int(sys.argv[3])
    mib = int(sys.argv[4])
    warm = int(sys.argv[5])
    slot = sys.argv[6]
    nonce = sys.argv[7] if len(sys.argv) > 7 else os.environ.get("CUDA_XRAY_RUN_NONCE", "")
    samples = {list(a_samples)!r} if is_a else {list(b_samples)!r}
    rep_med = ({a_reported_med!r} if is_a else {b_reported_med!r})
    if rep_med is None:
        rep_med = float(statistics.median(samples))
    out_el = {bench_out_override!r} if {bench_out_override is not None!r} else n
    t0 = {fixed_ts!r} if {fixed_ts is not None!r} else time.time()
    time.sleep(0.002)
    t1 = {fixed_ts!r} if {fixed_ts is not None!r} else time.time()
    t_mid = (t0 + t1) / 2.0 + {telem_offset_s!r}
    rec = {{
        "ok": True,
        "mode": {bench_mode!r},
        "variant": var,
        "sm_arch": "sm_120",
        "device": dev,
        "device_index": dev_idx,
        "device_uuid": dev_uuid,
        "dtype": {bench_dtype!r},
        "n": n,
        "output_elements": out_el,
        "warmup": warm,
        "median_us": rep_med,
        "l2_cache_bytes": 96 << 20,
        "l2_flushed_bytes": mib << 20,
        "telemetry_device_uuid": {telem_uuid_override!r} if {telem_uuid_override is not None!r} else dev_uuid,
        "telemetry_sample_intervals_s": [[t0 + (t1 - t0) * 0.25 + {telem_offset_s!r}, t0 + (t1 - t0) * 0.75 + {telem_offset_s!r}]],
        "telemetry_timestamps_s": [t_mid],
        "clock_sm_mhz": 2100.0,
        "power_w": 300.0,
        "temp_c": 55.0,
    }}
    if not {omit_iters!r}:
        rec["iters"] = {iters_override!r} if {iters_override is not None!r} else len(samples)
    if not {omit_interval!r}:
        rec["measurement_start_s"] = t0
        rec["measurement_end_s"] = t1
        rec["timestamp"] = t1
    if not {omit_slot!r}:
        rec["slot"] = slot
    if not {omit_raw!r}:
        rec["raw_samples_us"] = samples
    if not {omit_nonce!r} and nonce:
        rec["run_nonce"] = {bad_nonce!r} if {bad_nonce is not None!r} else nonce
    print(json.dumps(rec))
"""
    path.write_text(code, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_spec(tmp: Path, runner: Path, *, bench_cmd0: str | None = None, output_elements: str = "N", include_dev_name: bool = True, n: int = 4096) -> dict:
    dev: dict = {"sm_arch": "sm_120a", "l2_cache_mib": 96.0}
    if include_dev_name:
        dev["name"] = "lab-gpu0"
    bcmd_prefix = [bench_cmd0] if bench_cmd0 else [sys.executable, str(runner)]
    return {
        "id": "recheck2_target",
        "device": dev,
        "toolchain": copy.deepcopy(TC_120A),
        "base_shape": {"N": n},
        "inputs": [
            {"name": "a", "elements": output_elements, "dtype": "f32"},
            {"name": "b", "elements": output_elements, "dtype": "f32"},
        ],
        "output_elements": output_elements,
        "output_dtype": "f32",
        "variants": [
            {
                "label": k,
                "binary": str(runner),
                "function_name": k,
                "diff_cmd": [sys.executable, str(runner), "diff", "{variant}", "{N}", "{input_a}", "{input_b}", "{output_file}", "{canary_bytes}"],
                "bench_cmd": [*bcmd_prefix, "bench", "{variant}", "{N}", "{l2_flush_mib}", "{warmup}", "{slot}", "{run_nonce}"],
            }
            for k in ("A", "B")
        ],
    }


class TestRecheck2_P0_3_TiedRawSamplesAndFreshnessCLI(unittest.TestCase):
    """P0-3: Identical 100 us raw samples with conflicting medians via CLI -> NO winner, NO cache write; require slot/raw_samples/iters/freshness."""

    def test_tied_raw_samples_with_conflicting_medians_cli_refuses_no_winner_no_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Exact adversarial counterexample via real CLI: raw=[100,100,100] on both arms, biased reported medians A=100.9, B=99.1!
            bias_runner = _write_cli_runner(
                tmp / "bias_runner.py",
                a_samples=[100.0, 100.0, 100.0],
                b_samples=[100.0, 100.0, 100.0],
                a_reported_med=100.9,
                b_reported_med=99.1,
            )
            spec_p = tmp / "spec_bias.json"
            rec_p = tmp / "rec_bias.json"
            cache_p = tmp / "cache_bias.json"
            spec_p.write_text(json.dumps(_make_spec(tmp, bias_runner)), encoding="utf-8")

            p_dt = subprocess.run(
                [sys.executable, "-m", "cuda_xray", "diff-test", "--spec", str(spec_p), "--out", str(rec_p)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_dt.returncode, 0, p_dt.stderr)

            p_pk = subprocess.run(
                [
                    sys.executable, "-m", "cuda_xray", "pick",
                    "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                    "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "160",
                    "--cache", str(cache_p),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_pk.returncode, 2, p_pk.stdout)
            out_bias = json.loads(p_pk.stdout)
            self.assertFalse(out_bias["ok"])
            self.assertEqual(out_bias["status"], "REFUSED_RUNNER_MISMATCH")
            self.assertIsNone(out_bias.get("winner_label"))
            self.assertFalse(cache_p.exists())

            # 2. Tied valid raw=[100,100,100] with honest median=100.0 -> explicit NO_WINNER, NO cache write!
            tie_runner = _write_cli_runner(
                tmp / "tie_runner.py",
                a_samples=[100.0, 100.0, 100.0],
                b_samples=[100.0, 100.0, 100.0],
            )
            spec_tie = _make_spec(tmp, tie_runner)
            rec_tie = run_diff_test(spec_tie)
            c_tie = tmp / "cache_tie.json"
            pk_tie = run_pick(spec_tie, diff_receipt=rec_tie, rounds=3, warmup=2, l2_flush_mib=160, cache_path=c_tie)
            self.assertTrue(pk_tie["ok"], pk_tie)
            self.assertEqual(pk_tie["status"], "NO_WINNER")
            self.assertFalse(pk_tie["winner_selected"])
            self.assertIsNone(pk_tie["winner_label"])
            self.assertFalse(pk_tie["cache_written"])
            self.assertFalse(c_tie.exists())
            self.assertFalse(pk_tie["comparisons"]["B"]["statistically_significant"])

            # 3. Missing slot, missing raw_samples, contradictory iters, repeated timestamp=1, wrong run_nonce -> ALL refused!
            for tag, kw in (
                ("omit_slot", {"omit_slot": True}),
                ("omit_raw", {"omit_raw": True}),
                ("bad_iters", {"iters_override": 20}),
                ("same_ts", {"fixed_ts": 1.0}),
                ("bad_nonce", {"bad_nonce": "stale_nonce"}),
            ):
                r_bad = _write_cli_runner(tmp / f"r_{tag}.py", **kw)
                sp = _make_spec(tmp, r_bad)
                rc = run_diff_test(sp)
                c_bad = tmp / f"cache_{tag}.json"
                pk = run_pick(sp, diff_receipt=rc, rounds=2, warmup=2, l2_flush_mib=160, cache_path=c_bad)
                self.assertFalse(pk["ok"], f"{tag} should have failed: {pk}")
                self.assertEqual(pk["status"], "REFUSED_RUNNER_MISMATCH")
                self.assertFalse(c_bad.exists())

            # 4. Valid control: genuine speedup [100,100,100] vs [80,80,80], matching slot/iters/nonce/increasing ts -> PICKED B!
            good_runner = _write_cli_runner(tmp / "good_runner.py")
            sp_ok = _make_spec(tmp, good_runner)
            rc_ok = run_diff_test(sp_ok)
            c_ok = tmp / "cache_ok.json"
            pk_ok = run_pick(sp_ok, diff_receipt=rc_ok, rounds=2, warmup=2, l2_flush_mib=160, cache_path=c_ok)
            self.assertTrue(pk_ok["ok"], pk_ok)
            self.assertEqual(pk_ok["winner_label"], "B")
            self.assertTrue(c_ok.is_file())


class TestRecheck2_P0_1_BareExecutablePathResolution(unittest.TestCase):
    """P0-1: Bare executable name resolves ONLY via PATH (matching execvp), NEVER hashing a CWD decoy."""

    def test_bare_executable_hashes_path_file_and_detects_edits_over_cwd_decoy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cwd_dir = tmp / "cwd"
            bin_dir = tmp / "pathbin"
            cwd_dir.mkdir()
            bin_dir.mkdir()

            # Decoy in CWD (NOT on PATH) vs real executable on PATH
            cwd_decoy = _write_cli_runner(cwd_dir / "measure_cmd", b_samples=[80.0, 80.0, 80.0])
            path_real = _write_cli_runner(bin_dir / "measure_cmd", b_samples=[80.0, 80.0, 80.0])
            diff_runner = _write_cli_runner(tmp / "diff_r.py")

            old_cwd = os.getcwd()
            old_path = os.environ.get("PATH", "")
            try:
                os.chdir(cwd_dir)
                os.environ["PATH"] = f"{bin_dir}:{old_path}"

                # Bare name MUST resolve to bin_dir/measure_cmd, NOT cwd_dir/measure_cmd!
                self.assertEqual(resolve_argv0_executable("measure_cmd"), path_real.resolve())
                self.assertNotEqual(resolve_argv0_executable("measure_cmd"), cwd_decoy.resolve())

                spec = _make_spec(tmp, diff_runner, bench_cmd0="measure_cmd")
                receipt = run_diff_test(spec)
                self.assertTrue(receipt["ok"], receipt)

                # Valid control passes
                c_ok = tmp / "cache_path_ok.json"
                pk_ok = run_pick(spec, diff_receipt=receipt, rounds=2, warmup=2, l2_flush_mib=160, cache_path=c_ok)
                self.assertTrue(pk_ok["ok"], pk_ok)
                self.assertEqual(pk_ok["winner_label"], "B")

                # Edit the real PATH executable (80.0 -> 65.0) while leaving CWD decoy untouched -> MUST invalidate!
                path_real.write_text(path_real.read_text(encoding="utf-8").replace("80.0", "65.0"), encoding="utf-8")
                ok_v, _ = verify_diff_receipt(receipt, spec=spec)
                self.assertFalse(ok_v)
                c_bad = tmp / "cache_path_bad.json"
                pk_bad = run_pick(spec, diff_receipt=receipt, rounds=2, warmup=2, l2_flush_mib=160, cache_path=c_bad)
                self.assertFalse(pk_bad["ok"])
                self.assertEqual(pk_bad["status"], "REFUSED_DIFF_TEST")
                self.assertFalse(c_bad.exists())
            finally:
                os.chdir(old_cwd)
                os.environ["PATH"] = old_path


class TestRecheck2_P0_2_WorkloadReconciliationAndSameDevice(unittest.TestCase):
    """P0-2: Reconcile tested vs timed output_elements/dtype/mode, enforce same device across arms even without spec device.name, and require --n in native runner."""

    def test_2n_vs_n_mismatch_dtype_mode_and_cross_device_arms_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Diff tested 2*N = 8192 elements, bench timed only 4096 -> REFUSED!
            r_half = _write_cli_runner(tmp / "r_half.py", bench_out_override=4096)
            sp_2n = _make_spec(tmp, r_half, output_elements="2*N", n=4096)
            rc_2n = run_diff_test(sp_2n)
            self.assertTrue(rc_2n["ok"], rc_2n)
            c_half = tmp / "cache_half.json"
            pk_half = run_pick(sp_2n, diff_receipt=rc_2n, rounds=2, warmup=2, l2_flush_mib=160, cache_path=c_half)
            self.assertFalse(pk_half["ok"])
            self.assertEqual(pk_half["status"], "REFUSED_RUNNER_MISMATCH")
            self.assertFalse(c_half.exists())

            # Valid control: bench matches 2*N = 8192 -> PICKED!
            r_full = _write_cli_runner(tmp / "r_full.py", bench_out_override=8192)
            sp_2n_ok = _make_spec(tmp, r_full, output_elements="2*N", n=4096)
            rc_2n_ok = run_diff_test(sp_2n_ok)
            pk_2n_ok = run_pick(sp_2n_ok, diff_receipt=rc_2n_ok, rounds=2, warmup=2, l2_flush_mib=160, write_cache=False)
            self.assertTrue(pk_2n_ok["ok"], pk_2n_ok)

            # 2. Wrong bench dtype or mode -> REFUSED!
            for tag, kw in (("wrong_dtype", {"bench_dtype": "f16"}), ("wrong_mode", {"bench_mode": "diff"})):
                rb = _write_cli_runner(tmp / f"r_{tag}.py", **kw)
                sp = _make_spec(tmp, rb)
                rc = run_diff_test(sp)
                pk = run_pick(sp, diff_receipt=rc, rounds=2, warmup=2, l2_flush_mib=160, write_cache=False)
                self.assertFalse(pk["ok"], f"{tag} should fail")
                self.assertEqual(pk["status"], "REFUSED_RUNNER_MISMATCH")

            # 3. Spec lacking device.name: arms reporting DIFFERENT devices ("gpu0" vs "gpu1") -> REFUSED in diff-test AND pick!
            r_split_dev = _write_cli_runner(tmp / "r_split_dev.py", device_a="gpu0", device_b="gpu1")
            sp_noname = _make_spec(tmp, r_split_dev, include_dev_name=False)
            rc_split = run_diff_test(sp_noname)
            self.assertFalse(rc_split["ok"])

            # Valid control without spec device.name when both arms consistently report "gpu0" -> PASSES!
            r_same_dev = _write_cli_runner(tmp / "r_same_dev.py", device_a="gpu0", device_b="gpu0")
            sp_noname_ok = _make_spec(tmp, r_same_dev, include_dev_name=False)
            rc_same = run_diff_test(sp_noname_ok)
            self.assertTrue(rc_same["ok"], rc_same)
            self.assertEqual(rc_same["observed_device_name"], "gpu0")
            pk_same = run_pick(sp_noname_ok, diff_receipt=rc_same, rounds=2, warmup=2, l2_flush_mib=160, write_cache=False)
            self.assertTrue(pk_same["ok"], pk_same)

            # 4. Bundled native runner requires explicit --n in both diff and bench modes!
            cu_src = (REPO_ROOT / "src" / "cuda_xray" / "native" / "cuda_xray_runner.cu").read_text(encoding="utf-8")
            self.assertIn("explicit positive --n is required in both diff and bench modes", cu_src)


class TestRecheck2_P0_4_LosslessCppKernelAttribution(unittest.TestCase):
    """P0-4: Preserve qualified C++ namespaces, template arguments, and exact case; prove mangled<->demangled equivalence."""

    def test_qualified_templates_and_case_preserved_paired_valid_and_invalid(self) -> None:
        self.assertNotEqual(canonical_kernel_id("one::reduce<float>"), canonical_kernel_id("two::reduce<int>"))
        self.assertNotEqual(canonical_kernel_id("foo<int>"), canonical_kernel_id("foo<double>"))
        self.assertNotEqual(canonical_kernel_id("b"), canonical_kernel_id("B"))
        self.assertEqual(canonical_kernel_id("void one::reduce<float>(float*, int)"), "one::reduce<float>(float*,int)")
        self.assertEqual(canonical_kernel_id("_ZN3one6reduceIfEEvPT_i"), "one::reduce<float>(float*,int)")

        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"

            # Invalid cross-namespace, cross-template, cross-overload, and wrong-case attributions MUST BLOCK!
            for row_k, req_k in (
                ("one::reduce<float>", "two::reduce<int>"),
                ("foo<int>", "foo<double>"),
                ("b", "B"),
                ("one::reduce<float>", "reduce"),
                ("_Z3fooPi", "_Z3fooPf"),
                ("void foo(float*)", "foo(int*)"),
            ):
                ncu = parse_ncu_csv(f"{hdr}0,{row_k},sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n")
                d = build_dossier(kernel_name=req_k, profile={"ok": True, "kernel_metrics": ncu}, world_model_path=wm)
                self.assertFalse(d["ok"], f"{row_k} must NOT authorize {req_k}!")
                self.assertEqual(d["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

            # Valid controls: exact qualified overload, proven mangled<->demangled equivalence, exact template, exact case PASS!
            for row_k, req_k in (
                ("void one::reduce<float>(float*, int)", "_ZN3one6reduceIfEEvPT_i"),
                ("void one::reduce<float>(float*, int)", "one::reduce<float>(float*, int)"),
                ("foo<int>", "foo<int>"),
                ("B", "B"),
            ):
                ncu = parse_ncu_csv(f"{hdr}0,\"{row_k}\",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n")
                d = build_dossier(kernel_name=req_k, profile={"ok": True, "kernel_metrics": ncu}, world_model_path=wm)
                self.assertTrue(d["ok"], f"Valid control {row_k} -> {req_k} failed: {d}")

            # World-model attempt tracking also separates one::reduce<float> vs two::reduce<int> and b vs B!
            wm_sep = Path(td) / "wm_sep.json"
            record_attempt(wm_sep, target="one::reduce<float>", attempt_id="a1", kind="structural", hypothesis="h1", status="FAIL")
            record_attempt(wm_sep, target="one::reduce<float>", attempt_id="a2", kind="structural", hypothesis="h2", status="FAIL")
            prof_one = {"ok": True, "kernel_metrics": {"ok": True, "kernels": [{"kernel": "one::reduce<float>", "sol_bw_pct": 30.0}]}}
            prof_two = {"ok": True, "kernel_metrics": {"ok": True, "kernels": [{"kernel": "two::reduce<int>", "sol_bw_pct": 30.0}]}}
            self.assertFalse(build_dossier(kernel_name="one::reduce<float>", profile=prof_one, world_model_path=wm_sep)["ok"])
            self.assertTrue(build_dossier(kernel_name="two::reduce<int>", profile=prof_two, world_model_path=wm_sep)["ok"])


class TestRecheck2_P1_3_P1_5_P1_6_P1_7_PartialClosures(unittest.TestCase):
    """Paired valid + invalid tests for P1-3 (PTX/SMEM/barrier sidecars), P1-5 (GPU span vs app E2E), P1-6 (replay geometry), and P1-7 (cache conflicts)."""

    def test_p1_3_ptx_sidecar_and_smem_barrier_override_validation(self) -> None:
        nvcc = discover_cuda_tool("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cu = tmp / "k.cu"
            cu.write_text(
                'extern "C" __global__ void matvec_smem_demo(const float* a, float* out, int n) {\n'
                '  __shared__ float tile[32][32];\n'
                '  int i = threadIdx.x; tile[i/32][i%32] = a[i]; __syncthreads(); out[i] = tile[i%32][i/32];\n'
                '}\n',
                encoding="utf-8",
            )
            cubin = tmp / "k120a.cubin"
            p = subprocess.run([nvcc, "-cubin", "-arch=sm_120a", "-Xptxas=-v", str(cu), "-o", str(cubin)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            good_log = tmp / "good.log"
            good_log.write_text(p.stderr, encoding="utf-8")

            # Valid control: matching ptxas log passes
            r_ok = analyze_file(cubin, arch="sm_120a", block_threads=256, ptxas_log=good_log)
            self.assertTrue(r_ok["ok"], r_ok)
            regs = r_ok["kernels"][0]["registers"]
            self.assertEqual(r_ok["kernels"][0]["smem_bytes"], 4096)

            # Invalid 1: sm_89 PTX sidecar with phantom kernel `test` -> FAILS!
            bad_ptx = tmp / "bad89.ptx"
            bad_ptx.write_text(".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry test() { ret; }\n", encoding="utf-8")
            self.assertFalse(analyze_file(cubin, arch="sm_120a", ptx_file=bad_ptx)["ok"])

            # Invalid 2: same-register log overriding SMEM 4096 -> 49152 -> FAILS!
            bad_smem_log = tmp / "bad_smem.log"
            bad_smem_log.write_text(
                f"ptxas info : Compiling entry function 'matvec_smem_demo' for 'sm_120a'\n"
                f"ptxas info : Used {regs} registers, used 1 barriers, 49152 bytes smem\n",
                encoding="utf-8",
            )
            self.assertFalse(analyze_file(cubin, arch="sm_120a", ptxas_log=bad_smem_log)["ok"])

            # Invalid 3: same-register, same-SMEM log overriding barriers 1 -> 12 -> FAILS!
            bad_bar_log = tmp / "bad_bar.log"
            bad_bar_log.write_text(
                f"ptxas info : Compiling entry function 'matvec_smem_demo' for 'sm_120a'\n"
                f"ptxas info : Used {regs} registers, used 12 barriers, 4096 bytes smem\n",
                encoding="utf-8",
            )
            self.assertFalse(analyze_file(cubin, arch="sm_120a", ptxas_log=bad_bar_log)["ok"])

    def test_p1_5_gpu_span_vs_whole_application_e2e_distinction(self) -> None:
        tl = parse_nsys_timeline("Start (ns),Duration (ns),Name\n0,50000,foo\n50000,50000,bar\n")
        self.assertTrue(tl["gpu_trace_span_established"])
        self.assertFalse(tl["whole_application_e2e_established"])
        self.assertIn("GPU trace span", tl["e2e_scope_note"])

    def test_p1_6_replay_requires_shape_id_or_complete_geometry_and_rejects_nested_contradictions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            from cuda_xray.capture import compute_capture_digest, normalize_launch_record
            ent_foo = normalize_launch_record({
                "kernel": "foo",
                "grid": [1, 1, 1],
                "block": [256, 1, 1],
                "shared_mem_bytes": 0,
                "shapes": {"M": 5, "N": 37, "K": 19},
            })
            cap = {
                "schema": "cuda-xray-capture/1",
                "ok": True,
                "engine": "test",
                "entries": [ent_foo],
                "shapes_digest": compute_capture_digest([ent_foo]),
            }

            # Invalid 1: kernel-only receipt -> FAILS!
            self.assertFalse(replay_capture(cap, replay_cmd_template=["echo", '{"ok":true,"kernel":"foo"}'])["ok"])
            # Invalid 2: contradictory nested shapes & grid -> FAILS!
            self.assertFalse(
                replay_capture(
                    cap,
                    replay_cmd_template=["echo", '{"ok":true,"kernel":"foo","shapes":{"M":42},"grid":[10,20,30]}'],
                )["ok"]
            )
            # Invalid 3: matching shape_id BUT contradictory nested shapes -> FAILS!
            self.assertFalse(
                replay_capture(
                    cap,
                    replay_cmd_template=["echo", '{"ok":true,"kernel":"foo","shape_id":"{shape_id}","shapes":{"M":42}}'],
                )["ok"]
            )
            # Valid 1: matching shape_id -> PASSES!
            self.assertTrue(
                replay_capture(cap, replay_cmd_template=["echo", '{"ok":true,"kernel":"foo","shape_id":"{shape_id}"}'])["ok"]
            )
            # Valid 2: complete equivalent geometry (including shared_mem_bytes) + all semantic shapes -> PASSES!
            self.assertTrue(
                replay_capture(
                    cap,
                    replay_cmd_template=[
                        "echo",
                        '{"ok":true,"kernel":"foo","grid":[1,1,1],"block":[256,1,1],"shared_mem_bytes":0,"shapes":{"M":5,"N":37,"K":19}}',
                    ],
                )["ok"]
            )

    def test_p1_7_read_pick_recomputes_spec_rejects_old_digest_conflict_and_tampered_entries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_cli_runner(tmp / "r.py")
            spec = _make_spec(tmp, runner)
            rc = run_diff_test(spec)
            cache = tmp / "pick.json"
            picked = run_pick(spec, diff_receipt=rc, rounds=2, warmup=2, l2_flush_mib=160, cache_path=cache)
            self.assertTrue(picked["ok"], picked)

            # Valid control: matching spec + manifest_sha256 hits
            hit = read_pick(
                spec_id=spec["id"], sm_arch="sm_120a",
                workload_digest=picked["workload_digest"],
                expected_winner_sha256=picked["winner_binary_sha256"],
                manifest_sha256=picked["manifest_sha256"],
                spec=spec, cache_path=cache,
            )
            self.assertIsNotNone(hit)
            self.assertEqual(hit["winner_label"], "B")

            # Invalid 1: old manifest_sha256 passed alongside CHANGED spec (flags, function, or device) -> MUST return None!
            for mut in ("flags", "function", "device"):
                sp2 = copy.deepcopy(spec)
                if mut == "flags":
                    sp2["toolchain"]["flags"] = ["-G"]
                elif mut == "function":
                    sp2["variants"][1]["function_name"] = "changed_fn"
                else:
                    sp2["device"]["name"] = "other-gpu"
                self.assertIsNone(
                    read_pick(
                        spec_id=spec["id"], sm_arch="sm_120a",
                        workload_digest=picked["workload_digest"],
                        expected_winner_sha256=picked["winner_binary_sha256"],
                        manifest_sha256=picked["manifest_sha256"],
                        spec=sp2, cache_path=cache,
                    ),
                    f"Changed spec ({mut}) with old manifest_sha256 must NOT hit!",
                )

            # Invalid 2: mutating embedded winner_label, device, or toolchain in pick.json -> MUST return None!
            orig_text = cache.read_text(encoding="utf-8")
            for patch in (
                {"winner_label": "A"},
                {"device": {"name": "other", "sm_arch": "sm_86"}},
                {"toolchain": {}},
            ):
                data = json.loads(orig_text)
                ent = next(iter(data["by_sm"]["sm_120a"].values()))
                ent.update(patch)
                cache.write_text(json.dumps(data), encoding="utf-8")
                self.assertIsNone(
                    read_pick(
                        spec_id=spec["id"], sm_arch="sm_120a",
                        workload_digest=picked["workload_digest"],
                        expected_winner_sha256=picked["winner_binary_sha256"],
                        manifest_sha256=picked["manifest_sha256"],
                        cache_path=cache,
                    ),
                    f"Tampered cache entry {patch} must NOT hit!",
                )


class TestRecheck2_P2_SimulatedReadmeWorkflow(unittest.TestCase):
    """P2: Positive end-to-end CLI workflow parsed directly from documented RUNNER_CONTRACT.md specs."""

    def test_simulated_readme_spec_workflow_end_to_end_cpu_only(self) -> None:
        import shutil

        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        contract_text = (REPO_ROOT / "skills" / "cuda-xray" / "references" / "RUNNER_CONTRACT.md").read_text(encoding="utf-8")
        # Extract BOTH documented JSON spec blocks from RUNNER_CONTRACT.md:
        # 1) runner_spec.json (for cuda_generic_runner) and 2) diff_spec.json (for diff-test / pick)
        json_blocks = [json.loads(m.group(1)) for m in re.finditer(r"```json\s*(\{.*?\})\s*```", contract_text, re.DOTALL)]
        runner_spec_doc = next((b for b in json_blocks if "module_path" in b and "args" in b), None)
        diff_spec_doc = next((b for b in json_blocks if "variants" in b and "base_shape" in b), None)
        self.assertIsNotNone(runner_spec_doc, "RUNNER_CONTRACT.md must contain a complete runner_spec.json block")
        self.assertIsNotNone(diff_spec_doc, "RUNNER_CONTRACT.md must contain a complete diff_spec.json block")
        assert runner_spec_doc is not None and diff_spec_doc is not None

        self.assertIn("toolchain", diff_spec_doc)
        self.assertEqual(len(diff_spec_doc["inputs"]), 2)
        self.assertIn("--n", diff_spec_doc["variants"][0]["diff_cmd"])
        self.assertIn("--device", diff_spec_doc["variants"][0]["bench_cmd"])
        self.assertIn("runner_base.json", diff_spec_doc["variants"][0]["diff_cmd"])
        self.assertIn("runner_vec4.json", diff_spec_doc["variants"][1]["diff_cmd"])
        self.assertIn("CUDA_VISIBLE_DEVICES", readme_text)
        self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID", contract_text)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sim_uuid = "GPU-5090aaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

            # Real compiled nvcc -O3 CLI/schema parity verification against the EXACT documented diff_cmd/bench_cmd flags!
            nvcc = shutil.which("nvcc")
            if nvcc:
                real_bin = tmp / "real_cuda_generic_runner"
                env_cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="")
                comp = subprocess.run(
                    [
                        nvcc, "-std=c++17", "-O3", "-arch=sm_120a",
                        str(REPO_ROOT / "src" / "cuda_xray" / "native" / "cuda_generic_runner.cu"),
                        "-lcuda", "-o", str(real_bin),
                    ],
                    capture_output=True, text=True, env=env_cpu, check=False,
                )
                self.assertEqual(comp.returncode, 0, f"nvcc compile failed:\n{comp.stderr}")
                dummy_cubin = tmp / "base.ptx"
                dummy_cubin.write_text(".version 8.7\n.target sm_120a\n.entry kernel_base() { ret; }\n", encoding="utf-8")
                rspec = copy.deepcopy(runner_spec_doc)
                rspec["module_path"] = str(dummy_cubin)
                rspec_p = tmp / "runner_base.json"
                rspec_p.write_text(json.dumps(rspec), encoding="utf-8")
                # Substitute exact diff_cmd template from RUNNER_CONTRACT.md for an odd-tail shape (N=4099)
                in_a_p = tmp / "in_a_4099.bin"
                in_b_p = tmp / "in_b_4099.bin"
                in_a_p.write_bytes(b"\x00" * (4099 * 4))
                in_b_p.write_bytes(b"\x00" * (4099 * 4))
                out_p = tmp / "out_4099.bin"
                subs_diff = {
                    "./cuda_generic_runner": str(real_bin),
                    "runner_base.json": str(rspec_p),
                    "{N}": "4099",
                    "{input_a}": str(in_a_p),
                    "{input_b}": str(in_b_p),
                    "{output_file}": str(out_p),
                    "{canary_bytes}": "256",
                }
                real_diff_argv = [subs_diff.get(t, t) for t in diff_spec_doc["variants"][0]["diff_cmd"]] + ["--validate-spec"]
                p_val_diff = subprocess.run(real_diff_argv, capture_output=True, text=True, env=env_cpu, check=False)
                self.assertEqual(p_val_diff.returncode, 0, f"Documented diff_cmd rejected by real binary:\n{p_val_diff.stderr}")
                vd = json.loads(p_val_diff.stdout)
                self.assertEqual(vd["n"], 4099)
                self.assertEqual(vd["grid"], [17, 1, 1])  # ceil(4099 / 256) == 17

                subs_bench = {
                    "./cuda_generic_runner": str(real_bin),
                    "runner_base.json": str(rspec_p),
                    "{N}": "4096",
                    "{warmup}": "2",
                    "{l2_flush_mib}": "192",
                    "{slot}": "r1_s0_base",
                    "{run_nonce}": "deadbeef",
                }
                real_bench_argv = [subs_bench.get(t, t) for t in diff_spec_doc["variants"][0]["bench_cmd"]] + ["--validate-spec"]
                p_val_bench = subprocess.run(real_bench_argv, capture_output=True, text=True, env=env_cpu, check=False)
                self.assertEqual(p_val_bench.returncode, 0, f"Documented bench_cmd rejected by real binary:\n{p_val_bench.stderr}")
                vb = json.loads(p_val_bench.stdout)
                self.assertEqual(vb["n"], 4096)
                self.assertEqual(vb["grid"], [16, 1, 1])

            # Host-simulated CPU runner implementing the exact RUNNER_CONTRACT.md CLI flags & telemetry contract (fast N=4096)
            sim_runner = tmp / "cuda_generic_runner"
            sim_runner.write_text(
                f"""#!{sys.executable}
import hashlib, json, os, statistics, struct, sys, time
from pathlib import Path

args = sys.argv[1:]
def _get(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default

mode = _get("--mode")
var = _get("--variant")
dev_id = int(_get("--device", "0"))
n = int(_get("--n"))
dev_uuid = {sim_uuid!r}
bin_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

if mode == "diff":
    in_a = Path(_get("--input-a"))
    in_b = Path(_get("--input-b"))
    out_f = Path(_get("--output-file"))
    cbytes = int(_get("--canary-bytes"))
    a_b, b_b = in_a.read_bytes(), in_b.read_bytes()
    assert len(a_b) == n * 4 and len(b_b) == n * 4
    va = struct.unpack("<" + "f" * n, a_b)
    vb = struct.unpack("<" + "f" * n, b_b)
    vo = [x * 1.25 + y for x, y in zip(va, vb)]
    g = bytearray(out_f.read_bytes())
    g[cbytes : cbytes + n * 4] = struct.pack("<" + "f" * n, *vo)
    out_f.write_bytes(bytes(g))
    print(json.dumps({{
        "ok": True, "mode": "diff", "variant": var, "device": "NVIDIA GeForce RTX 5090",
        "device_index": dev_id, "device_uuid": dev_uuid,
        "sm_arch": "sm_120", "dtype": "f32", "n": n, "elements": n, "output_elements": n,
        "output_bytes": n * 4, "canary_bytes": cbytes, "inputs_immutable": True,
        "binary_sha256": bin_sha,
    }}))
elif mode == "bench":
    warm = int(_get("--warmup", "2"))
    mib = int(_get("--l2-flush-mib", "192"))
    slot = _get("--slot", "")
    nonce = _get("--run-nonce", "") or os.environ.get("CUDA_XRAY_RUN_NONCE", "")
    t0 = time.time()
    time.sleep(0.004)
    ta = time.time()
    time.sleep(0.002)
    tb = time.time()
    time.sleep(0.002)
    t1 = time.time()
    samples = [100.0, 100.2, 99.8] if var == "base" else [72.0, 72.1, 71.9]
    print(json.dumps({{
        "ok": True, "mode": "bench", "variant": var, "device": "NVIDIA GeForce RTX 5090",
        "device_index": dev_id, "device_uuid": dev_uuid, "sm_arch": "sm_120", "dtype": "f32",
        "n": n, "output_elements": n, "warmup": warm, "iters": len(samples),
        "median_us": statistics.median(samples), "raw_samples_us": samples,
        "slot": slot, "run_nonce": nonce, "binary_sha256": bin_sha,
        "measurement_start_s": t0, "measurement_end_s": t1, "timestamp": t1,
        "l2_cache_bytes": 96 << 20, "l2_flushed_bytes": mib << 20,
        "telemetry_device_uuid": dev_uuid,
        "telemetry_sample_intervals_s": [[ta, tb]],
        "telemetry_timestamps_s": [tb],
        "telemetry_samples": [{{"t_req_s": ta, "t_ack_s": tb, "uuid": dev_uuid, "clock_sm_mhz": 2520.0, "power_w": 310.0, "temp_c": 62.0}}],
        "clock_sm_mhz": 2520.0, "power_w": 310.0, "temp_c": 62.0,
    }}))
""",
                encoding="utf-8",
            )
            sim_runner.chmod(sim_runner.stat().st_mode | stat.S_IXUSR)

            spec = copy.deepcopy(diff_spec_doc)
            spec["base_shape"] = {"N": 4096}
            for v in spec["variants"]:
                v["binary"] = str(sim_runner)
                v["diff_cmd"] = [str(sim_runner) if t == "./cuda_generic_runner" else t for t in v["diff_cmd"]]
                v["bench_cmd"] = [str(sim_runner) if t == "./cuda_generic_runner" else t for t in v["bench_cmd"]]

            spec_p = tmp / "diff_spec.json"
            rec_p = tmp / "diff_receipt.json"
            cache_p = tmp / "pick.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")

            env_sim = os.environ.copy()
            env_sim["CUDA_VISIBLE_DEVICES"] = ""

            # 1. CLI diff-test
            p1 = subprocess.run([str(WRAPPER), "diff-test", "--spec", str(spec_p), "--out", str(rec_p)], capture_output=True, text=True, check=False, env=env_sim)
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
            self.assertTrue(json.loads(p1.stdout)["eligible_for_pick"])

            # 2. CLI pick (3 ABBA rounds with --require-raw-telemetry)
            p2 = subprocess.run(
                [str(WRAPPER), "pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p), "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "192", "--require-raw-telemetry", "--cache", str(cache_p)],
                capture_output=True, text=True, check=False, env=env_sim,
            )
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            pk = json.loads(p2.stdout)
            self.assertEqual(pk["winner_label"], "vec4")
            self.assertEqual(pk["execution_order"], ["base", "vec4", "vec4", "base"] * 3)

            # 3. CLI read-pick --spec
            p3 = subprocess.run(
                [
                    str(WRAPPER), "read-pick",
                    "--spec-id", spec["id"], "--sm", "sm_120a", "--spec", str(spec_p),
                    "--workload-digest", pk["workload_digest"],
                    "--expected-sha256", pk["winner_binary_sha256"],
                    "--cache", str(cache_p),
                ],
                capture_output=True, text=True, check=False, env=env_sim,
            )
            self.assertEqual(p3.returncode, 0, p3.stdout + p3.stderr)
            rp = json.loads(p3.stdout)
            self.assertTrue(rp["found"])
            self.assertEqual(rp["entry"]["winner_label"], "vec4")


if __name__ == "__main__":
    unittest.main()
