"""Permanent paired valid + invalid regression tests covering every Recheck 4 finding from 33d14786:
- P0-2: Unified lossless full kernel identity across analysis, NCU, Systems, replay & attempt history
        (anonymous namespaces, spaced namespaces, cross-source overload conflicts, bare-name history bypass, uncertain aliases).
- P0-3 (Device): Versioned receipts (cuda-xray-diff-receipt/3) rejecting older incomplete receipts before warmup,
        and strict NVIDIA CUDA GPU/MIG UUID validation everywhere (rejecting 1, "1", "N/A").
- P0-3 (Freshness): Strictly positive, non-overlapping measurement intervals wholly contained within controller
        invocation times (+/- 5 ms documented clock precision), rejecting 24h-shifted, 80s-overlapping, and zero-duration runs.
- P1-2: Replay full kernel identity (blocking short-name collapse across overloads), explicit 3-axis geometry
        (rejecting empty `{}` / partial dim3), and recomputed tensor-inclusive shape_id & shapes_digest.
- P1-3: Complete telemetry acquisition interval [t_req, t_ack] wholly within [measurement_start_s, measurement_end_s]
        (rejecting pre-started queries that finish inside the window).
- P2: Strict `output_elements` contract (rejecting `elements` alone when `output_elements` is omitted).

100% CPU-only (zero GPU calls, zero network calls).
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

from cuda_xray.capture import compute_capture_digest, normalize_launch_record, replay_capture, validate_capture_manifest
from cuda_xray.diff_tester import SCHEMA as DIFF_SCHEMA, compute_receipt_sha256, validate_cuda_uuid
from cuda_xray.dossier import build_dossier, canonical_kernel_id, record_attempt
from cuda_xray.pick import CLOCK_PRECISION_TOLERANCE_S, run_pick
from cuda_xray.profiler import parse_ncu_csv, parse_nsys_timeline

REPO_ROOT = Path(__file__).resolve().parents[1]
TC_120A = {
    "cuda_version": "13.1.115",
    "sm_arch": "sm_120a",
    "cxx_id": "GNU",
    "cxx_version": "15.2.0",
    "flags": ["-O3"],
}
UUID_0 = "GPU-00000000-1111-2222-3333-444444444444"
UUID_1 = "GPU-99999999-8888-7777-6666-555555555555"


def _write_recheck4_runner(path: Path) -> Path:
    code = f"""#!{sys.executable}
import json, os, statistics, struct, sys, time
from pathlib import Path

mode = sys.argv[1]
var = sys.argv[2]
is_a = var in ("A", "base")
cfg = json.loads(os.environ.get("XRAY_R4_CFG", "{{}}"))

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
    va = struct.unpack("<" + "f" * elems, a)
    vb = struct.unpack("<" + "f" * elems, b)
    vo = [x * 1.25 + y for x, y in zip(va, vb)]
    payload = struct.pack("<" + "f" * elems, *vo)
    g[cbytes : cbytes + len(payload)] = payload
    out_f.write_bytes(bytes(g))
    print(json.dumps({{
        "ok": True,
        "mode": "diff",
        "variant": var,
        "sm_arch": "sm_120",
        "device": "NVIDIA GeForce RTX 5090",
        "device_index": cfg.get("diff_device_index", 0),
        "device_uuid": cfg.get("diff_device_uuid", {UUID_0!r}),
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
    samples = cfg.get("a_samples", [100.0, 100.0, 100.0]) if is_a else cfg.get("b_samples", [80.0, 80.0, 80.0])
    med = float(statistics.median(samples))

    t0 = time.time()
    time.sleep(0.004)
    t1 = time.time()

    iv_mode = cfg.get("interval_mode", "normal")
    if iv_mode == "shift_24h":
        t0 -= 86400.0
        t1 -= 86400.0
    elif iv_mode == "overlap_80s":
        t0 -= 80.0
    elif iv_mode == "zero_duration":
        t1 = t0
    elif iv_mode == "future_10s":
        t0 += 10.0
        t1 += 10.0

    t_req = t0 + (t1 - t0) * 0.25
    t_ack = t0 + (t1 - t0) * 0.75
    if cfg.get("telem_started_before_ms") is not None:
        t_req = t0 - float(cfg["telem_started_before_ms"]) / 1000.0
        t_ack = t0 + (t1 - t0) * 0.5

    dev_uuid = cfg.get("bench_device_uuid", {UUID_0!r})
    rec = {{
        "ok": True,
        "mode": "bench",
        "variant": var,
        "sm_arch": "sm_120",
        "device": "NVIDIA GeForce RTX 5090",
        "device_index": cfg.get("bench_device_index", 0),
        "device_uuid": dev_uuid,
        "dtype": "f32",
        "n": n,
        "slot": slot,
        "warmup": warm,
        "iters": len(samples),
        "run_nonce": nonce,
        "measurement_start_s": t0,
        "measurement_end_s": t1,
        "timestamp": t1,
        "median_us": med,
        "raw_samples_us": samples,
        "l2_cache_bytes": 96 << 20,
        "l2_flushed_bytes": mib << 20,
        "telemetry_device_uuid": cfg.get("telem_device_uuid", dev_uuid),
        "telemetry_sample_intervals_s": [[t_req, t_ack]],
        "telemetry_timestamps_s": [t_ack],
        "clock_sm_mhz": 2500.0,
        "power_w": 300.0,
        "temp_c": 60.0,
    }}
    if cfg.get("elements_only"):
        rec["elements"] = n
    else:
        rec["output_elements"] = n
    for dk in cfg.get("drop_keys", []):
        rec.pop(dk, None)
    print(json.dumps(rec))
"""
    path.write_text(code, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_r4_spec(runner: Path) -> dict:
    return {
        "id": "recheck4_target",
        "device": {"name": "NVIDIA GeForce RTX 5090", "sm_arch": "sm_120a", "l2_cache_mib": 96.0},
        "toolchain": copy.deepcopy(TC_120A),
        "base_shape": {"N": 4096},
        "inputs": [
            {"name": "a", "elements": "N", "dtype": "f32"},
            {"name": "b", "elements": "N", "dtype": "f32"},
        ],
        "output_elements": "N",
        "output_dtype": "f32",
        "variants": [
            {
                "label": k,
                "binary": str(runner),
                "function_name": k,
                "diff_cmd": [sys.executable, str(runner), "diff", "{variant}", "{N}", "{input_a}", "{input_b}", "{output_file}", "{canary_bytes}"],
                "bench_cmd": [sys.executable, str(runner), "bench", "{variant}", "{N}", "{l2_flush_mib}", "{warmup}", "{slot}", "{run_nonce}"],
            }
            for k in ("A", "B")
        ],
    }


def _cli(args: list[str], *, cfg: dict | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    if cfg is not None:
        env["XRAY_R4_CFG"] = json.dumps(cfg)
    return subprocess.run([sys.executable, "-m", "cuda_xray", *args], capture_output=True, text=True, check=False, env=env)


class TestRecheck4_P0_2_UnifiedIdentityAnonSpacesHistory(unittest.TestCase):
    """P0-2: Anonymous/spaced namespaces, cross-source overload conflict, bare-name history bypass, uncertain aliases."""

    def test_anonymous_and_spaced_namespaces_preserved(self) -> None:
        id_foo = canonical_kernel_id("_ZN12_GLOBAL__N_13fooEPi")
        id_bar = canonical_kernel_id("_ZN12_GLOBAL__N_13barEPf")
        self.assertEqual(id_foo, "(anonymous namespace)::foo(int*)")
        self.assertEqual(id_bar, "(anonymous namespace)::bar(float*)")
        self.assertNotEqual(id_foo, id_bar)
        self.assertEqual(canonical_kernel_id("void (anonymous namespace)::foo(int*)"), id_foo)

        sp_foo = canonical_kernel_id("void ns :: sub :: foo(int*)")
        sp_bar = canonical_kernel_id("void ns :: sub :: bar(int*)")
        self.assertEqual(sp_foo, "ns::sub::foo(int*)")
        self.assertEqual(sp_bar, "ns::sub::bar(int*)")
        self.assertNotEqual(sp_foo, sp_bar)

        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
            ncu_anon = parse_ncu_csv(f'{hdr}0,"_ZN12_GLOBAL__N_13fooEPi",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n')
            # Negative: _ZN12_GLOBAL__N_13fooEPi MUST NOT authorize _ZN12_GLOBAL__N_13barEPf!
            d_bad = build_dossier(kernel_name="_ZN12_GLOBAL__N_13barEPf", profile={"ok": True, "kernel_metrics": ncu_anon}, world_model_path=wm)
            self.assertFalse(d_bad["ok"])
            self.assertEqual(d_bad["gate"]["status"], "BLOCK_MISSING_EVIDENCE")
            # Positive: exact demangled anonymous namespace overload DOES pass!
            d_ok = build_dossier(kernel_name="void (anonymous namespace)::foo(int*)", profile={"ok": True, "kernel_metrics": ncu_anon}, world_model_path=wm)
            self.assertTrue(d_ok["ok"], d_ok)

            # Spaced namespace negative + positive
            ncu_sp = parse_ncu_csv(f'{hdr}0,"void ns :: sub :: foo(int*)",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n')
            self.assertFalse(build_dossier(kernel_name="ns::sub::bar(int*)", profile={"ok": True, "kernel_metrics": ncu_sp}, world_model_path=wm)["ok"])
            self.assertTrue(build_dossier(kernel_name="ns::sub::foo(int*)", profile={"ok": True, "kernel_metrics": ncu_sp}, world_model_path=wm)["ok"])

    def test_cross_source_overload_split_and_bare_history_bypass_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"

            # 1. Cross-source split: NCU has foo(int*) at 86% SOL, Systems has foo(float*) at 50% GPU share -> bare `foo` MUST BLOCK!
            ncu_int = parse_ncu_csv(f'{hdr}0,"void foo(int*)",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,86\n')
            tl_flt = parse_nsys_timeline('Start (ns),Duration (ns),Name\n0,50000,"void foo(float*)"\n50000,50000,other\n')
            d_split = build_dossier(
                kernel_name="foo",
                profile={"ok": True, "kernel_metrics": ncu_int, "timeline": tl_flt},
                world_model_path=wm,
            )
            self.assertFalse(d_split["ok"], "Cross-source split across foo(int*) and foo(float*) MUST NOT pass!")
            self.assertEqual(d_split["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # Positive control: NCU has foo(int*) (70% SOL => 30% headroom) and Systems has _Z3fooPi -> SAME full identity -> PASSES!
            ncu_int_ok = parse_ncu_csv(f'{hdr}0,"void foo(int*)",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,70\n')
            tl_int = parse_nsys_timeline('Start (ns),Duration (ns),Name\n0,50000,"_Z3fooPi"\n50000,50000,other\n')
            d_same = build_dossier(
                kernel_name="foo",
                profile={"ok": True, "kernel_metrics": ncu_int_ok, "timeline": tl_int},
                world_model_path=wm,
            )
            self.assertTrue(d_same["ok"], d_same)
            self.assertEqual(d_same["canonical_kernel"], "foo(int*)")
            self.assertEqual(d_same["gate"]["gpu_span_share_pct"], 50.0)
            self.assertFalse(d_same["gate"]["whole_application_e2e_established"])

            # 2. Attempt-history bypass: 2 failures on _Z3fooPi MUST block `_Z3fooPi`, `foo(int*)`, AND bare `foo`!
            wm_cap = Path(td) / "wm_cap.json"
            record_attempt(wm_cap, target="_Z3fooPi", attempt_id="a1", kind="structural", hypothesis="h1", status="REJECT")
            record_attempt(wm_cap, target="_Z3fooPi", attempt_id="a2", kind="structural", hypothesis="h2", status="REJECT")
            ncu_int_low = parse_ncu_csv(f'{hdr}0,"void foo(int*)",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n')
            for spelling in ("_Z3fooPi", "foo(int*)", "foo"):
                d_blk = build_dossier(
                    kernel_name=spelling,
                    profile={"ok": True, "kernel_metrics": ncu_int_low},
                    world_model_path=wm_cap,
                )
                self.assertFalse(d_blk["ok"], f"{spelling!r} bypassed hard 2-attempt cap!")
                self.assertEqual(d_blk["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # Positive control: distinct overload foo(float*) has 0 failures and STILL passes!
            ncu_flt_low = parse_ncu_csv(f'{hdr}0,"void foo(float*)",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n')
            d_flt = build_dossier(
                kernel_name="foo(float*)",
                profile={"ok": True, "kernel_metrics": ncu_flt_low},
                world_model_path=wm_cap,
            )
            self.assertTrue(d_flt["ok"], d_flt)

            # 3. Uncertain/conflicting alias attached to _Z3fooPi MUST NOT authorize _Z3fooPf!
            prof_bad_alias = {
                "ok": True,
                "kernel_metrics": {
                    "ok": True,
                    "kernels": [{"kernel": "_Z3fooPi", "proven_aliases": ["_Z3fooPf", "foo(float*)"], "sol_compute_pct": 30.0}],
                },
            }
            self.assertFalse(build_dossier(kernel_name="_Z3fooPf", profile=prof_bad_alias, world_model_path=wm)["ok"])
            self.assertFalse(build_dossier(kernel_name="foo(float*)", profile=prof_bad_alias, world_model_path=wm)["ok"])


class TestRecheck4_P0_3_VersionedReceiptsAndStrictCudaUuid(unittest.TestCase):
    """P0-3 (Device): Versioned receipts reject older incomplete receipts before warmup; strict CUDA UUID format everywhere."""

    def test_reject_older_v2_receipt_before_warmup_and_reject_malformed_uuids(self) -> None:
        # Strict UUID helper unit checks
        self.assertIsNotNone(validate_cuda_uuid(UUID_0)[0])
        for bad_u in (1, "1", "N/A", "unknown", "GPU-123", "", True, None):
            self.assertIsNone(validate_cuda_uuid(bad_u)[0], f"UUID {bad_u!r} must be rejected")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_recheck4_runner(tmp / "runner.py")
            spec = _make_r4_spec(runner)
            spec_p = tmp / "spec.json"
            rec_p = tmp / "rec.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")

            # Diff rejects numeric 1, "1", and "N/A" as device_uuid!
            for bad_u in (1, "1", "N/A"):
                p = _cli(["diff-test", "--spec", str(spec_p)], cfg={"diff_device_uuid": bad_u})
                self.assertEqual(p.returncode, 2, f"diff-test must reject malformed UUID {bad_u!r}")

            # Valid v3 receipt
            p_dt = _cli(["diff-test", "--spec", str(spec_p), "--out", str(rec_p)], cfg={})
            self.assertEqual(p_dt.returncode, 0, p_dt.stdout + p_dt.stderr)
            rec = json.loads(p_dt.stdout)
            self.assertEqual(rec["schema"], DIFF_SCHEMA)
            self.assertEqual(rec["schema"], "cuda-xray-diff-receipt/3")

            # Populate valid cache with winner B first so we also prove zero overwrite on invalid evidence!
            cache_p = tmp / "pick.json"
            p_win = _cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "160", "--cache", str(cache_p)],
                cfg={},
            )
            self.assertEqual(p_win.returncode, 0, p_win.stdout + p_win.stderr)
            before_bytes = cache_p.read_bytes()

            # Simulate authentic previous-version (7d227f66) v2 receipt lacking observed_device_index & observed_device_uuid!
            old_v2 = copy.deepcopy(rec)
            old_v2["schema"] = "cuda-xray-diff-receipt/2"
            old_v2.pop("observed_device_index", None)
            old_v2.pop("observed_device_uuid", None)
            old_v2["receipt_sha256"] = old_v2["receipt_digest"] = compute_receipt_sha256(old_v2)
            old_v2_p = tmp / "old_v2_rec.json"
            old_v2_p.write_text(json.dumps(old_v2), encoding="utf-8")

            # Verify ZERO warmup calls occur via Python API AND CLI rejects with exit 2 and zero cache change!
            calls = []
            def _forbid(*a, **kw):
                calls.append(a)
                raise AssertionError("Warmup/bench MUST NOT execute for older v2 receipt!")

            r_v2 = run_pick(spec, diff_receipt=old_v2, rounds=2, warmup=1, l2_flush_mib=160, bench_fn=_forbid, cache_path=cache_p)
            self.assertFalse(r_v2["ok"])
            self.assertEqual(r_v2["status"], "REFUSED_DIFF_TEST")
            self.assertEqual(len(calls), 0)
            self.assertEqual(cache_p.read_bytes(), before_bytes)

            p_v2_cli = _cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(old_v2_p),
                 "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "160", "--cache", str(cache_p)],
                cfg={"bench_device_index": 1, "bench_device_uuid": UUID_1},
            )
            self.assertEqual(p_v2_cli.returncode, 2)
            self.assertEqual(cache_p.read_bytes(), before_bytes)

            # Bench/telemetry malformed UUIDs (1, "1", "N/A") -> exit 2, zero cache change!
            for bad_u in (1, "1", "N/A"):
                p_b = _cli(
                    ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                     "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "160", "--cache", str(cache_p)],
                    cfg={"bench_device_uuid": bad_u},
                )
                self.assertEqual(p_b.returncode, 2, f"bench must reject malformed UUID {bad_u!r}")
                self.assertEqual(cache_p.read_bytes(), before_bytes)

                p_t = _cli(
                    ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                     "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "160", "--cache", str(cache_p)],
                    cfg={"telem_device_uuid": bad_u},
                )
                self.assertEqual(p_t.returncode, 2, f"telemetry must reject malformed UUID {bad_u!r}")
                self.assertEqual(cache_p.read_bytes(), before_bytes)


class TestRecheck4_P0_3_SlotFreshnessAndTelemetryAndP2Counts(unittest.TestCase):
    """P0-3 (Freshness), P1-3 (Complete telemetry acquisition), and P2 (explicit output_elements contract)."""

    def test_24h_shift_80s_overlap_zero_duration_prestarted_telemetry_and_elements_only_rejected(self) -> None:
        self.assertGreater(CLOCK_PRECISION_TOLERANCE_S, 0.0)
        self.assertLessEqual(CLOCK_PRECISION_TOLERANCE_S, 0.01)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_recheck4_runner(tmp / "runner.py")
            spec = _make_r4_spec(runner)
            spec_p = tmp / "spec.json"
            rec_p = tmp / "rec.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")

            p_dt = _cli(["diff-test", "--spec", str(spec_p), "--out", str(rec_p)], cfg={})
            self.assertEqual(p_dt.returncode, 0, p_dt.stdout + p_dt.stderr)

            # Seed existing cache with valid winner B
            pop_cache = tmp / "pop_pick.json"
            p_win = _cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "160", "--cache", str(pop_cache)],
                cfg={},
            )
            self.assertEqual(p_win.returncode, 0, p_win.stdout + p_win.stderr)
            before_bytes = pop_cache.read_bytes()

            invalid_cfgs = {
                "shifted_back_24h": {"interval_mode": "shift_24h"},
                "overlap_80s_early": {"interval_mode": "overlap_80s"},
                "zero_duration": {"interval_mode": "zero_duration"},
                "future_10s": {"interval_mode": "future_10s"},
                "telem_started_25_87ms_before_window": {"telem_started_before_ms": 25.87},
                "telem_point_only_no_intervals": {"drop_keys": ["telemetry_sample_intervals_s"]},
                "elements_only_without_output_elements": {"elements_only": True},
            }
            for tag, icfg in invalid_cfgs.items():
                # Test against BOTH a fresh cache AND the populated cache!
                fresh_c = tmp / f"fresh_{tag}.json"
                p_f = _cli(
                    ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                     "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "160", "--cache", str(fresh_c)],
                    cfg=icfg,
                )
                self.assertEqual(p_f.returncode, 2, f"{tag} should fail on fresh cache: {p_f.stdout}")
                self.assertFalse(fresh_c.exists(), f"{tag} created fresh cache!")

                p_p = _cli(
                    ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                     "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "160", "--cache", str(pop_cache)],
                    cfg=icfg,
                )
                self.assertEqual(p_p.returncode, 2, f"{tag} should fail on populated cache: {p_p.stdout}")
                self.assertEqual(pop_cache.read_bytes(), before_bytes, f"{tag} modified populated cache!")

    def test_readme_bench_adapter_rejects_prestarted_query_finishing_inside_window(self) -> None:
        """Reproduce the exact P1-3 counterexample against README.md's bench_adapter.py:
        a telemetry query that started BEFORE measurement_start_s and returned INSIDE [t0, t1] MUST be rejected!
        """
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        m_py = re.search(r"```python\s*(# bench_adapter\.py.*?)```", readme_text, re.DOTALL)
        self.assertIsNotNone(m_py)
        adapter_src = m_py.group(1)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Runner waits 40ms before starting its 30ms measurement window [t0, t1]
            # Meanwhile a slow nvidia-smi stub takes 55ms per call:
            # - Poll #1 starts at T=0 (40ms BEFORE t0!) and returns at T=55ms (15ms INSIDE [t0, t1]!)
            # - Poll #2 starts at T=65ms (inside [t0, t1]) and returns at T=120ms (50ms AFTER t1!)
            # Neither query is wholly inside [t0, t1] -> adapter MUST REJECT!
            sim_runner = tmp / "cuda_xray_runner"
            sim_runner.write_text(
                f"""#!{sys.executable}
import json, time
time.sleep(0.04)
t0 = time.time()
time.sleep(0.05)
t1 = time.time()
print(json.dumps({{
    "ok": True, "mode": "bench", "device_index": 0, "device_uuid": {UUID_0!r},
    "measurement_start_s": t0, "measurement_end_s": t1, "timestamp": t1,
}}))
""",
                encoding="utf-8",
            )
            sim_runner.chmod(sim_runner.stat().st_mode | stat.S_IXUSR)
            adapter_p = tmp / "bench_adapter.py"
            adapter_p.write_text(adapter_src.replace("./cuda_xray_runner", str(sim_runner)), encoding="utf-8")

            fake_bin = tmp / "fakebin"
            fake_bin.mkdir()
            fake_smi = fake_bin / "nvidia-smi"
            fake_smi.write_text(
                f"""#!/bin/sh
if [ -n "${{SIM_SMI_SLEEP_S:-}}" ] && [ "$SIM_SMI_SLEEP_S" != "0" ]; then
  sleep "$SIM_SMI_SLEEP_S"
fi
printf '{UUID_0}, 2520, 310.0, 62\\n'
""",
                encoding="utf-8",
            )
            fake_smi.chmod(fake_smi.stat().st_mode | stat.S_IXUSR)

            env_slow = os.environ.copy()
            env_slow["PATH"] = f"{fake_bin}:{env_slow.get('PATH', '')}"
            env_slow["CUDA_VISIBLE_DEVICES"] = ""
            env_slow["SIM_SMI_SLEEP_S"] = "0.075"
            p_pre = subprocess.run([sys.executable, str(adapter_p), "--device", "0"], capture_output=True, text=True, check=False, env=env_slow)
            self.assertNotEqual(p_pre.returncode, 0, "Query starting before measurement_start_s MUST be rejected!")

            # Positive control: fast query (<2 ms) completes wholly inside [t0, t1] -> PASSES with telemetry_sample_intervals_s!
            env_fast = dict(env_slow, SIM_SMI_SLEEP_S="0")
            p_ok = subprocess.run([sys.executable, str(adapter_p), "--device", "0"], capture_output=True, text=True, check=False, env=env_fast)
            self.assertEqual(p_ok.returncode, 0, p_ok.stdout + p_ok.stderr)
            out_ok = json.loads(p_ok.stdout)
            self.assertTrue(len(out_ok["telemetry_sample_intervals_s"]) >= 1)
            for s0, s1 in out_ok["telemetry_sample_intervals_s"]:
                self.assertGreaterEqual(s0, out_ok["measurement_start_s"])
                self.assertLessEqual(s1, out_ok["measurement_end_s"])


class TestRecheck4_P1_2_ReplayFullIdentityExplicitGeomTensors(unittest.TestCase):
    """P1-2: Replay rejects short-name collapse across overloads, empty/partial grid objects, and edited tensor dtypes."""

    def test_replay_overloads_explicit_dim3_and_tensor_dtype_tamper(self) -> None:
        # 1. Two overloads (_Z3fooPi and _Z3fooPf): bare short-name "foo" receipt MUST FAIL (0/2)!
        e_int = normalize_launch_record({
            "kernel": "_Z3fooPi", "grid": [1, 1, 1], "block": [128, 1, 1],
            "shared_mem_bytes": 0, "shapes": {"N": 64},
            "tensors": [{"name": "x", "dtype": "f32", "shape": [64]}],
        })
        e_flt = normalize_launch_record({
            "kernel": "_Z3fooPf", "grid": [1, 1, 1], "block": [128, 1, 1],
            "shared_mem_bytes": 0, "shapes": {"N": 64},
            "tensors": [{"name": "x", "dtype": "f32", "shape": [64]}],
        })
        cap = {
            "schema": "cuda-xray-capture/1",
            "ok": True,
            "engine": "test",
            "entries": [e_int, e_flt],
            "shapes_digest": compute_capture_digest([e_int, e_flt]),
        }

        r_short = replay_capture(
            cap,
            replay_cmd_template=[
                "echo",
                '{"ok":true,"kernel":"foo","grid":[1,1,1],"block":[128,1,1],"shared_mem_bytes":0,"shapes":{"N":64},"tensors":[{"name":"x","dtype":"f32","shape":[64]}]}',
            ],
        )
        self.assertFalse(r_short["ok"])
        self.assertEqual(r_short["passed_count"], 0)

        # Positive control: exact full kernel identity {kernel} PASSES 2/2!
        r_full = replay_capture(
            cap,
            replay_cmd_template=[
                "echo",
                '{"ok":true,"kernel":"{kernel}","grid":[1,1,1],"block":[128,1,1],"shared_mem_bytes":0,"shapes":{"N":64},"tensors":[{"name":"x","dtype":"f32","shape":[64]}]}',
            ],
        )
        self.assertTrue(r_full["ok"], r_full)
        self.assertEqual(r_full["passed_count"], 2)

        # 2. Empty grid `{}` or partial grid `{"x":1}` or `[1]` for unit grid [1,1,1] -> MUST FAIL!
        for bad_grid in ("{}", '{"x":1}', "[1]", '"1"'):
            r_bg = replay_capture(
                cap,
                replay_cmd_template=[
                    "echo",
                    f'{{"ok":true,"kernel":"{{kernel}}","grid":{bad_grid},"block":[128,1,1],"shared_mem_bytes":0,"shapes":{{"N":64}},"tensors":[{{"name":"x","dtype":"f32","shape":[64]}}]}}',
                ],
            )
            self.assertFalse(r_bg["ok"], f"Implicit/empty grid {bad_grid} must fail!")

        # Positive control: explicit 3-axis dict {"x":1,"y":1,"z":1} PASSES!
        r_dict3 = replay_capture(
            cap,
            replay_cmd_template=[
                "echo",
                '{"ok":true,"kernel":"{kernel}","grid":{"x":1,"y":1,"z":1},"block":{"x":128,"y":1,"z":1},"shared_mem_bytes":0,"shapes":{"N":64},"tensors":[{"name":"x","dtype":"f32","shape":[64]}]}',
            ],
        )
        self.assertTrue(r_dict3["ok"], r_dict3)

        # 3. Editing captured tensor dtype from f32 to f16 MUST invalidate BOTH shapes_digest AND recomputed shape_id!
        tampered_cap = copy.deepcopy(cap)
        tampered_cap["entries"][0]["tensors"][0]["dtype"] = "f16"
        errs_1 = validate_capture_manifest(tampered_cap)
        self.assertTrue(len(errs_1) >= 2, f"Expected both shape_id and shapes_digest failures, got {errs_1}")
        self.assertFalse(replay_capture(tampered_cap, replay_cmd_template=["echo", '{"ok":true,"shape_id":"{shape_id}"}'])["ok"])

        # Even if attacker recomputes top-level shapes_digest without fixing shape_id -> STILL rejected!
        tampered_cap["shapes_digest"] = compute_capture_digest(tampered_cap["entries"])
        errs_2 = validate_capture_manifest(tampered_cap)
        self.assertTrue(any("shape_id" in e for e in errs_2), errs_2)
        self.assertFalse(replay_capture(tampered_cap, replay_cmd_template=["echo", '{"ok":true,"shape_id":"{shape_id}"}'])["ok"])


if __name__ == "__main__":
    unittest.main()
