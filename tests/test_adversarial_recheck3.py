"""Permanent paired valid + invalid regression tests covering every Recheck 3 finding from 7d227f66:
- P0-1: Explicit NO_WINNER on ties/near-ties/inconclusive runs, zero writes, byte-for-byte preservation of prior winners via CLI.
- P0-2: Complete C++ overload signatures and proven aliases only (no cross-overload or bare-to-qualified authorization).
- P0-3: Device UUID + CUDA ordinal consistency across diff/bench/telemetry, per-slot run_nonce & measurement interval,
        in-window UUID-matched telemetry, and CUDA_VISIBLE_DEVICES visibility remapping in README bench_adapter.py.
- P1-1: Strict integral counts (rejecting absent, fractional, boolean, or inconsistent N/output_elements/iters/L2).
- P1-2: Replay distinguishing launch fields including dynamic shared_mem_bytes (512 vs 4096 B) and contradictions.
- P1-4: Strict separation of GPU-only trace span vs whole-application E2E across profiler, pre-gate, and dossier text.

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

from cuda_xray.capture import compute_capture_digest, normalize_launch_record, replay_capture
from cuda_xray.diff_tester import run_diff_test
from cuda_xray.dossier import build_dossier, canonical_kernel_id, evaluate_pre_gate
from cuda_xray.pick import read_pick, run_pick
from cuda_xray.profiler import parse_ncu_csv, parse_nsys_timeline

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"
TC_120A = {
    "cuda_version": "13.1.115",
    "sm_arch": "sm_120a",
    "cxx_id": "GNU",
    "cxx_version": "15.2.0",
    "flags": ["-O3"],
}
UUID_0 = "GPU-00000000-1111-2222-3333-444444444444"
UUID_1 = "GPU-99999999-8888-7777-6666-555555555555"


def _write_env_driven_runner(path: Path) -> Path:
    """Single immutable runner controlled via env vars so same-manifest sequences share ONE identical manifest_sha256!"""
    code = f"""#!{sys.executable}
import json, os, statistics, struct, sys, time
from pathlib import Path

mode = sys.argv[1]
var = sys.argv[2]
is_a = var in ("A", "base")

cfg = json.loads(os.environ.get("XRAY_SIM_CFG", "{{}}"))
dev = cfg.get("device_a", "NVIDIA GeForce RTX 5090") if is_a else cfg.get("device_b", "NVIDIA GeForce RTX 5090")
dev_idx = cfg.get("device_index_a", 0) if is_a else cfg.get("device_index_b", 0)
dev_uuid = cfg.get("device_uuid_a", {UUID_0!r}) if is_a else cfg.get("device_uuid_b", {UUID_0!r})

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
    rec = {{
        "ok": True,
        "mode": "diff",
        "variant": var,
        "sm_arch": "sm_120",
        "device": dev,
        "device_index": dev_idx,
        "device_uuid": dev_uuid,
        "dtype": "f32",
        "output_elements": cfg.get("diff_out_elements", elems),
        "output_bytes": len(payload),
        "canary_bytes": cbytes,
        "inputs_immutable": True,
    }}
    if cfg.get("diff_omit_device_index"):
        rec.pop("device_index", None)
    if cfg.get("diff_omit_device_uuid"):
        rec.pop("device_uuid", None)
    print(json.dumps(rec))
elif mode == "bench":
    n = int(sys.argv[3])
    mib = int(sys.argv[4])
    warm = int(sys.argv[5])
    slot = sys.argv[6]
    nonce = sys.argv[7] if len(sys.argv) > 7 else os.environ.get("CUDA_XRAY_RUN_NONCE", "")
    samples = cfg.get("a_samples", [100.0, 100.0, 100.0]) if is_a else cfg.get("b_samples", [80.0, 80.0, 80.0])
    rep_med = cfg.get("a_reported_med") if is_a else cfg.get("b_reported_med")
    if rep_med is None:
        rep_med = float(statistics.median(samples))

    t0 = time.time()
    time.sleep(0.002)
    t1 = time.time()
    t_off = float(cfg.get("telem_offset_s", 0.0))
    t_req = t0 + (t1 - t0) * 0.25 + t_off
    t_ack = t0 + (t1 - t0) * 0.75 + t_off
    if cfg.get("telem_after_end_s") is not None:
        t_req = t1 + float(cfg["telem_after_end_s"]) - 0.001
        t_ack = t1 + float(cfg["telem_after_end_s"])
    if cfg.get("telem_start_before_s") is not None:
        t_req = t0 - float(cfg["telem_start_before_s"])
        t_ack = t0 + (t1 - t0) * 0.5

    # Optionally replay first slot's nonce on later slots (proves per-slot nonce check!)
    if cfg.get("reuse_first_nonce_file"):
        nf = Path(cfg["reuse_first_nonce_file"])
        if nf.exists():
            nonce = nf.read_text(encoding="utf-8").strip()
        elif not slot.startswith("warmup_"):
            nf.write_text(nonce, encoding="utf-8")

    rec = {{
        "ok": True,
        "mode": "bench",
        "variant": var,
        "sm_arch": "sm_120",
        "device": dev,
        "device_index": cfg.get("bench_device_index_override", dev_idx),
        "device_uuid": dev_uuid,
        "dtype": "f32",
        "n": cfg.get("bench_n_override", n),
        "output_elements": cfg.get("bench_out_override", n),
        "slot": slot,
        "warmup": warm,
        "iters": cfg.get("iters_override", len(samples)),
        "run_nonce": nonce,
        "measurement_start_s": cfg.get("fixed_start_s", t0),
        "measurement_end_s": cfg.get("fixed_end_s", t1),
        "timestamp": cfg.get("fixed_end_s", t1),
        "median_us": rep_med,
        "raw_samples_us": samples,
        "l2_cache_bytes": cfg.get("l2_cache_bytes_override", 96 << 20),
        "l2_flushed_bytes": cfg.get("l2_flushed_bytes_override", mib << 20),
        "telemetry_device_uuid": cfg.get("telem_uuid_override", dev_uuid),
        "telemetry_sample_intervals_s": [[t_req, t_ack]],
        "telemetry_timestamps_s": [t_ack],
        "clock_sm_mhz": 2500.0,
        "power_w": 300.0,
        "temp_c": 60.0,
    }}
    if "extra_elements" in cfg:
        rec["elements"] = cfg["extra_elements"]
    for dk in cfg.get("drop_keys", []):
        rec.pop(dk, None)
    print(json.dumps(rec))
"""
    path.write_text(code, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_recheck3_spec(runner: Path, *, include_dev_name: bool = True, n: int = 4096) -> dict:
    dev: dict = {"sm_arch": "sm_120a", "l2_cache_mib": 96.0}
    if include_dev_name:
        dev["name"] = "NVIDIA GeForce RTX 5090"
    return {
        "id": "recheck3_target",
        "device": dev,
        "toolchain": copy.deepcopy(TC_120A),
        "base_shape": {"N": n},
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


def _run_cli(args: list[str], *, sim_cfg: dict | None = None, extra_env: dict | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    if sim_cfg is not None:
        env["XRAY_SIM_CFG"] = json.dumps(sim_cfg)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "cuda_xray", *args],
        capture_output=True, text=True, check=False, env=env,
    )


class TestRecheck3_P0_1_NoWinnerAndPriorCachePreservationCLI(unittest.TestCase):
    """P0-1: Ties/near-ties return explicit NO_WINNER with zero writes and leave prior winners byte-for-byte intact via CLI."""

    def test_cli_fresh_tie_and_same_manifest_sequence_preserves_prior_winner_byte_for_byte(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_env_driven_runner(tmp / "runner.py")
            spec = _make_recheck3_spec(runner)
            spec_p = tmp / "spec.json"
            rec_p = tmp / "diff_receipt.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")

            # Diff-test once for this canonical manifest
            p_dt = _run_cli(["diff-test", "--spec", str(spec_p), "--out", str(rec_p)], sim_cfg={})
            self.assertEqual(p_dt.returncode, 0, p_dt.stdout + p_dt.stderr)
            rec = json.loads(p_dt.stdout)
            self.assertTrue(rec["eligible_for_pick"])

            # 1. Fresh cache + honest tie (100 vs 100) via CLI -> NO_WINNER, cache NOT created, read-pick misses!
            fresh_cache = tmp / "fresh_pick.json"
            p_fresh_tie = _run_cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(fresh_cache)],
                sim_cfg={"a_samples": [100.0, 100.0, 100.0], "b_samples": [100.0, 100.0, 100.0]},
            )
            self.assertEqual(p_fresh_tie.returncode, 0, p_fresh_tie.stdout + p_fresh_tie.stderr)
            out_ft = json.loads(p_fresh_tie.stdout)
            self.assertTrue(out_ft["ok"])
            self.assertEqual(out_ft["status"], "NO_WINNER")
            self.assertFalse(out_ft["winner_selected"])
            self.assertIsNone(out_ft["winner_label"])
            self.assertFalse(out_ft["cache_written"])
            self.assertFalse(fresh_cache.exists(), "Honest tie on fresh cache MUST NOT create pick.json!")

            p_rp_fresh = _run_cli([
                "read-pick", "--spec-id", spec["id"], "--sm", "sm_120a", "--spec", str(spec_p),
                "--workload-digest", rec["workload_digest"],
                "--expected-sha256", rec["binaries"]["A"]["binary_sha256"],
                "--cache", str(fresh_cache),
            ])
            self.assertEqual(p_rp_fresh.returncode, 1)
            self.assertFalse(json.loads(p_rp_fresh.stdout)["found"])

            # 2. Same-manifest sequence on populated cache:
            #    Step 2a: Significant B (100 vs 80) -> PICKED B and persisted!
            pop_cache = tmp / "populated_pick.json"
            p_win_b = _run_cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(pop_cache)],
                sim_cfg={"a_samples": [100.0, 100.0, 100.0], "b_samples": [80.0, 80.0, 80.0]},
            )
            self.assertEqual(p_win_b.returncode, 0, p_win_b.stdout + p_win_b.stderr)
            out_b = json.loads(p_win_b.stdout)
            self.assertEqual(out_b["status"], "PICKED")
            self.assertTrue(out_b["winner_selected"])
            self.assertEqual(out_b["winner_label"], "B")
            self.assertTrue(out_b["cache_written"])
            self.assertTrue(pop_cache.is_file())
            before_bytes = pop_cache.read_bytes()

            #    Step 2b: Same manifest, rejected biased run (100/100 raw vs 100.9/99.1 reported) -> exit 2, B unchanged!
            p_bias = _run_cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(pop_cache)],
                sim_cfg={
                    "a_samples": [100.0, 100.0, 100.0], "b_samples": [100.0, 100.0, 100.0],
                    "a_reported_med": 100.9, "b_reported_med": 99.1,
                },
            )
            self.assertEqual(p_bias.returncode, 2, p_bias.stdout)
            self.assertEqual(json.loads(p_bias.stdout)["status"], "REFUSED_RUNNER_MISMATCH")
            self.assertEqual(pop_cache.read_bytes(), before_bytes, "Rejected biased run MUST leave pick.json byte-for-byte unchanged!")

            #    Step 2c: Same manifest, honest tie (100/100 raw & reported) -> NO_WINNER, B unchanged byte-for-byte!
            p_tie = _run_cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(pop_cache)],
                sim_cfg={"a_samples": [100.0, 100.0, 100.0], "b_samples": [100.0, 100.0, 100.0]},
            )
            self.assertEqual(p_tie.returncode, 0, p_tie.stdout + p_tie.stderr)
            out_tie = json.loads(p_tie.stdout)
            self.assertEqual(out_tie["status"], "NO_WINNER")
            self.assertIsNone(out_tie["winner_label"])
            self.assertFalse(out_tie["cache_written"])
            self.assertEqual(pop_cache.read_bytes(), before_bytes, "Honest tie MUST preserve prior winner B byte-for-byte!")

            #    Step 2d: Same manifest, near tie within formatting tolerance (100/100 raw vs 100.005/99.995 reported) -> NO_WINNER, B unchanged!
            p_nt1 = _run_cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(pop_cache)],
                sim_cfg={
                    "a_samples": [100.0, 100.0, 100.0], "b_samples": [100.0, 100.0, 100.0],
                    "a_reported_med": 100.005, "b_reported_med": 99.995,
                },
            )
            self.assertEqual(p_nt1.returncode, 0, p_nt1.stdout + p_nt1.stderr)
            out_nt1 = json.loads(p_nt1.stdout)
            self.assertEqual(out_nt1["status"], "NO_WINNER")
            self.assertIsNone(out_nt1["winner_label"])
            self.assertFalse(out_nt1["cache_written"])
            self.assertEqual(pop_cache.read_bytes(), before_bytes, "Near tie (formatting tolerance) MUST preserve B byte-for-byte!")

            #    Step 2e: Near tie below min-speedup threshold (100 vs 99.8 raw, --min-speedup-pct 1.0) -> NO_WINNER, B unchanged!
            p_nt2 = _run_cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "160",
                 "--min-speedup-pct", "1.0", "--cache", str(pop_cache)],
                sim_cfg={"a_samples": [100.0, 100.0, 100.0], "b_samples": [99.8, 99.8, 99.8]},
            )
            self.assertEqual(p_nt2.returncode, 0, p_nt2.stdout + p_nt2.stderr)
            self.assertEqual(json.loads(p_nt2.stdout)["status"], "NO_WINNER")
            self.assertEqual(pop_cache.read_bytes(), before_bytes, "Below-threshold near tie MUST preserve B byte-for-byte!")

            #    Step 2f: Verify CLI read-pick still returns B cleanly!
            p_rp_b = _run_cli([
                "read-pick", "--spec-id", spec["id"], "--sm", "sm_120a", "--spec", str(spec_p),
                "--workload-digest", out_b["workload_digest"],
                "--expected-sha256", out_b["winner_binary_sha256"],
                "--cache", str(pop_cache),
            ])
            self.assertEqual(p_rp_b.returncode, 0, p_rp_b.stdout + p_rp_b.stderr)
            rp_b = json.loads(p_rp_b.stdout)
            self.assertTrue(rp_b["found"])
            self.assertEqual(rp_b["entry"]["winner_label"], "B")


class TestRecheck3_P0_2_OverloadSignaturesAndProvenAliases(unittest.TestCase):
    """P0-2: Preserve complete C++ overload parameter lists and proven aliases only."""

    def test_overload_signatures_and_proven_aliases_paired_controls(self) -> None:
        self.assertEqual(canonical_kernel_id("_Z3fooPi"), "foo(int*)")
        self.assertEqual(canonical_kernel_id("_Z3fooPf"), "foo(float*)")
        self.assertNotEqual(canonical_kernel_id("_Z3fooPi"), canonical_kernel_id("_Z3fooPf"))
        self.assertEqual(canonical_kernel_id("void foo(int *)"), "foo(int*)")
        self.assertEqual(canonical_kernel_id("void foo(const float*)"), "foo(float const*)")

        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"

            # Negative controls: cross-overload mangled/demangled and incomplete qualified targets MUST BLOCK!
            for row_k, req_k in (
                ("_Z3fooPi", "_Z3fooPf"),
                ("void foo(float*)", "foo(int*)"),
                ("void foo(float*)", "_Z3fooPi"),
                ("void one::reduce<float>(float*, int)", "one::reduce<float>"),
                ("void one::reduce<float>(float*, int)", "one::reduce<float>(float*, long)"),
                ("void one::reduce<float>(float*, int)", "reduce"),
            ):
                ncu = parse_ncu_csv(f'{hdr}0,"{row_k}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n')
                d = build_dossier(kernel_name=req_k, profile={"ok": True, "kernel_metrics": ncu}, world_model_path=wm)
                self.assertFalse(d["ok"], f"Profile for {row_k!r} must NOT authorize {req_k!r}!")
                self.assertEqual(d["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

            # Negative control: two overloads in profile + bare target `foo` -> BLOCK_AMBIGUOUS_KERNEL!
            ncu_amb = parse_ncu_csv(
                f'{hdr}0,"void foo(int*)",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n'
                f'1,"void foo(float*)",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,35\n'
            )
            d_amb = build_dossier(kernel_name="foo", profile={"ok": True, "kernel_metrics": ncu_amb}, world_model_path=wm)
            self.assertFalse(d_amb["ok"])
            self.assertEqual(d_amb["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # Positive controls: matching overload signatures & proven mangled<->demangled equivalence PASS!
            for row_k, req_k in (
                ("_Z3fooPi", "void foo(int*)"),
                ("_Z3fooPi", "foo(int*)"),
                ("void foo(float*)", "_Z3fooPf"),
                ("_ZN3one6reduceIfEEvPT_i", "void one::reduce<float>(float*, int)"),
                ("_Z17example_axpy_vec4PKfS0_Pfm", "example_axpy_vec4(const float*, const float*, float*, unsigned long)"),
                ("_Z17example_axpy_vec4PKfS0_Pfm", "example_axpy_vec4"),
            ):
                ncu = parse_ncu_csv(f'{hdr}0,"{row_k}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n')
                d = build_dossier(kernel_name=req_k, profile={"ok": True, "kernel_metrics": ncu}, world_model_path=wm)
                self.assertTrue(d["ok"], f"Valid equivalence {row_k!r} -> {req_k!r} failed: {d}")

            # Positive control: explicit proven alias authorizes ONLY that alias, not a different overload
            prof_alias = {
                "ok": True,
                "kernel_metrics": {
                    "ok": True,
                    "kernels": [{
                        "kernel": "_Z3fooPi",
                        "proven_aliases": ["foo_int_alias"],
                        "sol_compute_pct": 30.0,
                    }],
                },
            }
            self.assertTrue(build_dossier(kernel_name="foo_int_alias", profile=prof_alias, world_model_path=wm)["ok"])
            self.assertFalse(build_dossier(kernel_name="foo_float_alias", profile=prof_alias, world_model_path=wm)["ok"])


class TestRecheck3_P0_3_DeviceUuidOrdinalAndPerSlotProvenance(unittest.TestCase):
    """P0-3 & P1-3: Device UUID/ordinal across diff/bench/telemetry, per-slot nonce & interval, in-window telemetry, visibility remapping."""

    def test_device_uuid_ordinal_nonce_interval_and_delayed_telemetry_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_env_driven_runner(tmp / "runner.py")
            spec = _make_recheck3_spec(runner)
            spec_p = tmp / "spec.json"
            rec_p = tmp / "rec.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")

            # Diff negative: missing device_index or device_uuid, or split ordinal 0 vs 1 on same model name -> FAIL!
            for tag, dcfg in (
                ("diff_no_idx", {"diff_omit_device_index": True}),
                ("diff_no_uuid", {"diff_omit_device_uuid": True}),
                ("diff_split_idx", {"device_index_a": 0, "device_index_b": 1}),
                ("diff_split_uuid", {"device_uuid_a": UUID_0, "device_uuid_b": UUID_1}),
            ):
                p = _run_cli(["diff-test", "--spec", str(spec_p)], sim_cfg=dcfg)
                self.assertEqual(p.returncode, 2, f"{tag} should fail diff-test")

            # Valid diff-test on GPU 0 (UUID_0)
            p_dt = _run_cli(["diff-test", "--spec", str(spec_p), "--out", str(rec_p)], sim_cfg={})
            self.assertEqual(p_dt.returncode, 0, p_dt.stdout + p_dt.stderr)
            rec = json.loads(p_dt.stdout)
            self.assertEqual(rec["observed_device_index"], 0)
            self.assertEqual(rec["observed_device_uuid"], UUID_0)

            # Bench negatives: ALL must fail with exit 2 and ZERO cache write!
            reuse_file = tmp / "first_nonce.txt"
            bad_cases = {
                "same_name_diff_ordinal_0_vs_1": {"device_index_a": 0, "device_index_b": 1},
                "same_name_diff_uuid": {"device_uuid_a": UUID_0, "device_uuid_b": UUID_1},
                "diff_gpu0_bench_gpu1": {"device_index_a": 1, "device_index_b": 1, "device_uuid_a": UUID_1, "device_uuid_b": UUID_1},
                "omit_nonce_and_interval": {"drop_keys": ["run_nonce", "measurement_start_s", "measurement_end_s", "timestamp"]},
                "omit_nonce_only": {"drop_keys": ["run_nonce"]},
                "omit_interval_only": {"drop_keys": ["measurement_start_s", "measurement_end_s"]},
                "reused_slot0_nonce_on_slot1": {"reuse_first_nonce_file": str(reuse_file)},
                "non_advancing_interval": {"fixed_start_s": 1000.0, "fixed_end_s": 1000.5},
                "telem_wrong_uuid": {"telem_uuid_override": UUID_1},
                "telem_omitted_uuid": {"drop_keys": ["telemetry_device_uuid"]},
                "telem_omitted_timestamps": {"drop_keys": ["telemetry_sample_intervals_s", "telemetry_timestamps_s"]},
                "telem_delayed_259ms_after_end": {"telem_after_end_s": 0.259},
                "telem_before_start": {"telem_offset_s": -1.0},
            }
            for tag, bcfg in bad_cases.items():
                if reuse_file.exists():
                    reuse_file.unlink()
                c_p = tmp / f"cache_{tag}.json"
                p = _run_cli(
                    ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                     "--rounds", "2", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(c_p)],
                    sim_cfg=bcfg,
                )
                self.assertEqual(p.returncode, 2, f"{tag} should be refused: {p.stdout}")
                self.assertFalse(c_p.exists(), f"{tag} wrote cache!")

            # Positive control: consistent device/ordinal/UUID, per-slot nonces, advancing interval, in-window telemetry -> PICKED B!
            c_ok = tmp / "cache_ok.json"
            p_ok = _run_cli(
                ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                 "--rounds", "2", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(c_ok)],
                sim_cfg={},
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stdout + p_ok.stderr)
            out_ok = json.loads(p_ok.stdout)
            self.assertEqual(out_ok["status"], "PICKED")
            self.assertEqual(out_ok["winner_label"], "B")
            self.assertEqual(out_ok["observed_device_uuid"], UUID_0)
            self.assertEqual(out_ok["observed_device_index"], 0)

    def test_readme_bench_adapter_visibility_mapping_and_delayed_stub_rejection(self) -> None:
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        m_py = re.search(r"```python\s*(# bench_adapter\.py.*?)```", readme_text, re.DOTALL)
        self.assertIsNotNone(m_py)
        adapter_src = m_py.group(1)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sim_runner = tmp / "cuda_xray_runner"
            sim_runner.write_text(
                f"""#!{sys.executable}
import json, sys, time
t0 = time.time()
time.sleep(0.06)
t1 = time.time()
print(json.dumps({{
    "ok": True, "mode": "bench", "device_index": 0, "device_uuid": {UUID_1!r},
    "measurement_start_s": t0, "measurement_end_s": t1, "timestamp": t1,
}}))
""",
                encoding="utf-8",
            )
            sim_runner.chmod(sim_runner.stat().st_mode | stat.S_IXUSR)
            adapter_p = tmp / "bench_adapter.py"
            adapter_p.write_text(adapter_src.replace("./cuda_xray_runner", str(sim_runner)), encoding="utf-8")

            # Fake nvidia-smi that maps physical GPU "1" -> UUID_1 and physical GPU "0" -> UUID_0,
            # and supports SIM_SMI_DELAY_S to reproduce the 259 ms delayed-stub bug!
            fake_bin = tmp / "fakebin"
            fake_bin.mkdir()
            fake_smi = fake_bin / "nvidia-smi"
            fake_smi.write_text(
                f"""#!/bin/sh
target="0"
while [ $# -gt 0 ]; do
  if [ "$1" = "-i" ]; then
    shift
    target="$1"
  fi
  shift
done
if [ -n "${{SIM_SMI_DELAY_S:-}}" ]; then
  sleep "$SIM_SMI_DELAY_S"
fi
case "$target" in
  0) uid="{UUID_0}" ;;
  1) uid="{UUID_1}" ;;
  *) uid="$target" ;;
esac
printf '%s, 2520, 310.0, 62\\n' "$uid"
""",
                encoding="utf-8",
            )
            fake_smi.chmod(fake_smi.stat().st_mode | stat.S_IXUSR)

            base_env = os.environ.copy()
            base_env["PATH"] = f"{fake_bin}:{base_env.get('PATH', '')}"
            # Visibility remapping: CUDA ordinal 0 maps to physical GPU 1 (UUID_1)!
            base_env["CUDA_VISIBLE_DEVICES"] = "1,0"

            # Positive: in-window reading on mapped physical GPU 1 matches UUID_1 -> succeeds!
            p_good = subprocess.run(
                [sys.executable, str(adapter_p), "--device", "0"],
                capture_output=True, text=True, check=False, env=base_env,
            )
            self.assertEqual(p_good.returncode, 0, p_good.stdout + p_good.stderr)
            out_g = json.loads(p_good.stdout)
            self.assertEqual(out_g["telemetry_device_uuid"], UUID_1)
            self.assertTrue(any(out_g["measurement_start_s"] <= ts <= out_g["measurement_end_s"] for ts in out_g["telemetry_timestamps_s"]))

            # Negative 1: delayed nvidia-smi stub (sleeps 259 ms so reading arrives after measurement_end_s) -> REJECTED!
            env_delayed = dict(base_env, SIM_SMI_DELAY_S="0.259")
            p_delayed = subprocess.run(
                [sys.executable, str(adapter_p), "--device", "0"],
                capture_output=True, text=True, check=False, env=env_delayed,
            )
            self.assertNotEqual(p_delayed.returncode, 0, "Delayed stub (259ms post-interval) telemetry MUST fail!")
            self.assertIn("inside measured interval", p_delayed.stderr)

            # Negative 2: visibility mapping points to wrong GPU (CUDA_VISIBLE_DEVICES=0 -> UUID_0 != runner UUID_1) -> REJECTED!
            env_wrong = dict(base_env, CUDA_VISIBLE_DEVICES="0")
            p_wrong_uuid = subprocess.run(
                [sys.executable, str(adapter_p), "--device", "0"],
                capture_output=True, text=True, check=False, env=env_wrong,
            )
            self.assertNotEqual(p_wrong_uuid.returncode, 0, "Mismatched GPU UUID across visibility remapping MUST fail!")


class TestRecheck3_P1_1_StrictIntegralCounts(unittest.TestCase):
    """P1-1: Reject absent, fractional, boolean, or inconsistent counts across diff and bench."""

    def test_reject_absent_fractional_boolean_and_inconsistent_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_env_driven_runner(tmp / "runner.py")
            spec = _make_recheck3_spec(runner)
            spec_p = tmp / "spec.json"
            rec_p = tmp / "rec.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")

            # Diff negative: fractional output_elements = 4096.9 or boolean device_index = True -> FAIL!
            self.assertEqual(_run_cli(["diff-test", "--spec", str(spec_p)], sim_cfg={"diff_out_elements": 4096.9}).returncode, 2)
            self.assertEqual(_run_cli(["diff-test", "--spec", str(spec_p)], sim_cfg={"device_index_a": True}).returncode, 2)

            p_dt = _run_cli(["diff-test", "--spec", str(spec_p), "--out", str(rec_p)], sim_cfg={})
            self.assertEqual(p_dt.returncode, 0, p_dt.stdout + p_dt.stderr)

            bad_counts = {
                "missing_iters": {"drop_keys": ["iters"]},
                "fractional_iters": {"iters_override": 3.1},
                "boolean_iters": {"iters_override": True},
                "fractional_N": {"bench_n_override": 4096.9},
                "boolean_N": {"bench_n_override": True},
                "fractional_output_elements": {"bench_out_override": 4096.9},
                "boolean_output_elements": {"bench_out_override": True},
                "inconsistent_elements": {"extra_elements": 2048},
                "fractional_device_index": {"bench_device_index_override": 0.5},
                "boolean_device_index": {"bench_device_index_override": False},
                "fractional_l2_cache": {"l2_cache_bytes_override": float(96 << 20) + 0.5},
                "fractional_l2_flush": {"l2_flushed_bytes_override": float(160 << 20) + 0.5},
            }
            for tag, bcfg in bad_counts.items():
                c_p = tmp / f"cache_{tag}.json"
                p = _run_cli(
                    ["pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                     "--rounds", "2", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(c_p)],
                    sim_cfg=bcfg,
                )
                self.assertEqual(p.returncode, 2, f"{tag} should be refused: {p.stdout}")
                self.assertFalse(c_p.exists())


class TestRecheck3_P1_2_ReplayDistinguishingFieldsIncludingSmem(unittest.TestCase):
    """P1-2: Replay requires exact shape_id OR all distinguishing launch fields including dynamic shared_mem_bytes."""

    def test_smem_512_vs_4096_distinction_and_contradictions(self) -> None:
        e1 = normalize_launch_record({
            "kernel": "tile_k", "grid": [16, 1, 1], "block": [256, 1, 1],
            "shared_mem_bytes": 512, "shapes": {"M": 64, "N": 64},
        })
        e2 = normalize_launch_record({
            "kernel": "tile_k", "grid": [16, 1, 1], "block": [256, 1, 1],
            "shared_mem_bytes": 4096, "shapes": {"M": 64, "N": 64},
        })
        self.assertNotEqual(e1["shape_id"], e2["shape_id"])
        cap = {
            "schema": "cuda-xray-capture/1",
            "ok": True,
            "engine": "test",
            "entries": [e1, e2],
            "shapes_digest": compute_capture_digest([e1, e2]),
        }

        # Negative 1: Identical geometry receipts omitting shared_mem_bytes -> MUST FAIL!
        r_omit_smem = replay_capture(
            cap,
            replay_cmd_template=["echo", '{"ok":true,"kernel":"tile_k","grid":[16,1,1],"block":[256,1,1],"shapes":{"M":64,"N":64}}'],
        )
        self.assertFalse(r_omit_smem["ok"])

        # Negative 2: Wrong shared_mem_bytes (512 for both launches) -> launch 2 (4096) MUST FAIL!
        r_wrong_smem = replay_capture(
            cap,
            replay_cmd_template=["echo", '{"ok":true,"kernel":"tile_k","grid":[16,1,1],"block":[256,1,1],"shared_mem_bytes":512,"shapes":{"M":64,"N":64}}'],
        )
        self.assertFalse(r_wrong_smem["ok"])

        # Negative 3: Fractional/boolean shared_mem_bytes -> MUST FAIL!
        r_frac_smem = replay_capture(
            cap,
            replay_cmd_template=["echo", '{"ok":true,"kernel":"tile_k","grid":[16,1,1],"block":[256,1,1],"shared_mem_bytes":512.5,"shapes":{"M":64,"N":64}}'],
        )
        self.assertFalse(r_frac_smem["ok"])

        # Negative 4: Matching shape_id BUT contradictory shared_mem_bytes -> MUST FAIL!
        r_contra = replay_capture(
            cap,
            replay_cmd_template=["echo", '{"ok":true,"kernel":"tile_k","shape_id":"{shape_id}","shared_mem_bytes":9999}'],
        )
        self.assertFalse(r_contra["ok"])

        # Positive 1: Exact matching shape_id -> PASSES both!
        r_sid = replay_capture(
            cap,
            replay_cmd_template=["echo", '{"ok":true,"kernel":"tile_k","shape_id":"{shape_id}"}'],
        )
        self.assertTrue(r_sid["ok"], r_sid)

        # Positive 2: Complete distinguishing fields including exact {shared_mem_bytes} -> PASSES both!
        r_full = replay_capture(
            cap,
            replay_cmd_template=[
                "echo",
                '{"ok":true,"kernel":"tile_k","grid":[16,1,1],"block":[256,1,1],"shared_mem_bytes":{shared_mem_bytes},"shapes":{"M":64,"N":64}}',
            ],
        )
        self.assertTrue(r_full["ok"], r_full)


class TestRecheck3_P1_4_GpuSpanSeparateFromApplicationE2E(unittest.TestCase):
    """P1-4: Keep GPU-only trace span strictly separate from whole-application E2E throughout profiler, gates, and dossier text."""

    def test_gpu_only_span_never_claims_application_e2e_in_profiler_gate_or_dossier_text(self) -> None:
        tl = parse_nsys_timeline("Start (ns),Duration (ns),Name\n0,50000,hot_k\n50000,50000,other_k\n")
        self.assertTrue(tl["gpu_trace_span_established"])
        self.assertFalse(tl["whole_application_e2e_established"])
        self.assertFalse(tl["application_e2e_established"])

        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            d_gpu = build_dossier(
                kernel_name="hot_k",
                profile={"ok": True, "timeline": tl},
                world_model_path=wm,
            )
            # P0-1: GPU-only trace span is DIAGNOSTIC ONLY and MUST NOT authorize optimization!
            self.assertFalse(d_gpu["ok"], d_gpu)
            self.assertEqual(d_gpu["gate"]["status"], "BLOCK_MISSING_EVIDENCE")
            self.assertEqual(d_gpu["gate"]["share_scope"], "gpu_trace_span_diagnostic_only")
            self.assertTrue(d_gpu["gate"]["gpu_trace_span_established"])
            self.assertFalse(d_gpu["gate"]["whole_application_e2e_established"])
            self.assertEqual(d_gpu["gate"]["gpu_span_share_pct"], 50.0)
            self.assertIsNone(d_gpu["gate"]["e2e_share_pct"])
            self.assertIn("gpu_span_share=`50.0`%", d_gpu["markdown"])
            self.assertIn("diagnostic only; does not authorize", d_gpu["markdown"])
            self.assertNotIn("app_e2e_share=`50.0`%", d_gpu["markdown"])
            self.assertIn("diagnostic only", d_gpu["gate"]["reason"])

            # Positive control: explicit caller-supplied verified application E2E share -> labeled application_e2e!
            g_app = evaluate_pre_gate(sol_bw_pct=86.0, e2e_share_pct=12.0)
            self.assertTrue(g_app["passed"])
            self.assertEqual(g_app["share_scope"], "application_e2e")
            self.assertTrue(g_app["whole_application_e2e_established"])
            self.assertFalse(g_app["gpu_trace_span_established"])
            self.assertEqual(g_app["e2e_share_pct"], 12.0)
            self.assertIsNone(g_app["gpu_span_share_pct"])
            self.assertIn("application E2E share", g_app["reason"])


if __name__ == "__main__":
    unittest.main()
