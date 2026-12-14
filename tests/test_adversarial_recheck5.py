"""Permanent paired positive + negative regression tests covering all three Recheck 5 findings from e7e42c5d:
- P0: Symmetric attempt accounting across full resolved identity, historical bare names, and proven aliases
      (CLI record/query matrix covering bare->full, full->bare, mixed histories, proven aliases, ambiguous history,
      and separate overload controls).
- P1 (Device): Strict non-placeholder string device names (no numeric/bool coercion, rejects 42, '42', 'N/A')
      and pre-warmup reconciliation of all observed device fields against explicit manifest fields (0 warmup/timed calls).
- P1 (Capture/Replay): Strict JSONL & Nsight Systems CSV launch geometry validation before deriving IDs
      (no defaults, padding, or float truncation) and full dynamic SMEM alias reconciliation on capture and replay.

100% CPU-only (zero GPU calls, zero network calls).
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from cuda_xray.capture import (
    capture_from_jsonl_file,
    capture_from_nsys_csv,
    compute_capture_digest,
    normalize_launch_record,
    replay_capture,
)
from cuda_xray.diff_tester import compute_receipt_sha256, validate_device_name, verify_diff_receipt
from cuda_xray.pick import run_pick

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


def _cli(args: list[str], *, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, "-m", "cuda_xray", *args], capture_output=True, text=True, check=False, env=env)


def _write_r5_runner(path: Path) -> Path:
    code = f"""#!{sys.executable}
import json, os, statistics, struct, sys, time
from pathlib import Path

mode = sys.argv[1]
var = sys.argv[2]
is_a = var in ("A", "base")
cfg = json.loads(os.environ.get("XRAY_R5_CFG", "{{}}"))

if mode == "diff":
    n = int(sys.argv[3])
    in_a, in_b, out_f, cbytes = Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]), int(sys.argv[7])
    a, b = in_a.read_bytes(), in_b.read_bytes()
    g = bytearray(out_f.read_bytes())
    elems = len(a) // 4
    va = struct.unpack("<" + "f" * elems, a)
    vb = struct.unpack("<" + "f" * elems, b)
    payload = struct.pack("<" + "f" * elems, *[x * 1.25 + y for x, y in zip(va, vb)])
    g[cbytes : cbytes + len(payload)] = payload
    out_f.write_bytes(bytes(g))
    print(json.dumps({{
        "ok": True,
        "mode": "diff",
        "variant": var,
        "sm_arch": "sm_120",
        "device": cfg.get("device", "NVIDIA GeForce RTX 5090"),
        "device_index": cfg.get("device_index", 0),
        "device_uuid": cfg.get("device_uuid", {UUID_0!r}),
        "dtype": "f32",
        "output_elements": elems,
        "output_bytes": len(payload),
        "canary_bytes": cbytes,
        "inputs_immutable": True,
    }}))
elif mode == "bench":
    n, mib, warm, slot = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    nonce = sys.argv[7] if len(sys.argv) > 7 else os.environ.get("CUDA_XRAY_RUN_NONCE", "")
    samples = [100.0, 100.0, 100.0] if is_a else [80.0, 80.0, 80.0]
    t0 = time.time()
    time.sleep(0.003)
    t1 = time.time()
    uid = cfg.get("device_uuid", {UUID_0!r})
    print(json.dumps({{
        "ok": True,
        "mode": "bench",
        "variant": var,
        "sm_arch": "sm_120",
        "device": cfg.get("device", "NVIDIA GeForce RTX 5090"),
        "device_index": cfg.get("device_index", 0),
        "device_uuid": uid,
        "dtype": "f32",
        "n": n,
        "output_elements": n,
        "slot": slot,
        "warmup": warm,
        "iters": len(samples),
        "run_nonce": nonce,
        "measurement_start_s": t0,
        "measurement_end_s": t1,
        "timestamp": t1,
        "median_us": float(statistics.median(samples)),
        "raw_samples_us": samples,
        "l2_cache_bytes": 96 << 20,
        "l2_flushed_bytes": mib << 20,
        "telemetry_device_uuid": uid,
        "telemetry_sample_intervals_s": [[t0 + (t1 - t0) * 0.25, t0 + (t1 - t0) * 0.75]],
        "telemetry_timestamps_s": [t0 + (t1 - t0) * 0.75],
        "clock_sm_mhz": 2500.0,
        "power_w": 300.0,
        "temp_c": 60.0,
    }}))
"""
    path.write_text(code, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class TestRecheck5_P0_SymmetricAttemptHistoryCLI(unittest.TestCase):
    """P0: CLI record/query matrix across bare, full, mangled, mixed, proven-alias, ambiguous, and separate-overload histories."""

    def test_cli_record_query_matrix_mixed_aliases_ambiguity_and_separate_overload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            prof_int = tmp / "prof_int.json"
            prof_int.write_text(json.dumps({
                "ok": True,
                "kernel_metrics": {
                    "ok": True,
                    "kernels": [{
                        "kernel": "_Z3fooPi",
                        "proven_aliases": ["foo_int_alias"],
                        "sol_compute_pct": 30.0,
                    }],
                },
            }), encoding="utf-8")

            prof_flt = tmp / "prof_flt.json"
            prof_flt.write_text(json.dumps({
                "ok": True,
                "kernel_metrics": {
                    "ok": True,
                    "kernels": [{
                        "kernel": "_Z3fooPf",
                        "sol_compute_pct": 30.0,
                    }],
                },
            }), encoding="utf-8")

            prof_both = tmp / "prof_both.json"
            prof_both.write_text(json.dumps({
                "ok": True,
                "kernel_metrics": {
                    "ok": True,
                    "kernels": [
                        {"kernel": "_Z3fooPi", "sol_compute_pct": 30.0},
                        {"kernel": "_Z3fooPf", "sol_compute_pct": 30.0},
                    ],
                },
            }), encoding="utf-8")

            def _add(wm: Path, target: str, aid: str, *, extra_args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
                return _cli([
                    "world-model", "add", "--file", str(wm), "--target", target, "--id", aid,
                    "--kind", "structural", "--hypothesis", f"hyp {aid}", "--status", "REJECT",
                    *(extra_args or []),
                ])

            def _dos(wm: Path, kernel: str, prof: Path) -> tuple[int, dict]:
                p = _cli([
                    "dossier", "--kernel", kernel, "--arch", "sm_120a",
                    "--profile-json", str(prof), "--world-model", str(wm), "--json",
                ])
                return p.returncode, json.loads(p.stdout)

            # 1. Record 2 bare `foo` rejections -> ALL spellings (`foo`, `foo(int*)`, `_Z3fooPi`, `foo_int_alias`) MUST BLOCK!
            wm_bare = tmp / "wm_bare.json"
            self.assertEqual(_add(wm_bare, "foo", "a1").returncode, 0)
            self.assertEqual(_add(wm_bare, "foo", "a2").returncode, 0)
            for q in ("foo", "foo(int*)", "_Z3fooPi", "foo_int_alias"):
                rc, obj = _dos(wm_bare, q, prof_int)
                self.assertEqual(rc, 3, f"bare history must block {q!r}: {obj}")
                self.assertEqual(obj["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                self.assertEqual(obj["failed_structural_attempts"], 2)

            # 2. Mixed history: 1 bare `foo` + 1 full `_Z3fooPi` -> ALL spellings MUST count 2 and BLOCK!
            wm_mix = tmp / "wm_mix.json"
            self.assertEqual(_add(wm_mix, "foo", "m1").returncode, 0)
            self.assertEqual(_add(wm_mix, "_Z3fooPi", "m2").returncode, 0)
            for q in ("foo", "foo(int*)", "_Z3fooPi", "foo_int_alias"):
                rc, obj = _dos(wm_mix, q, prof_int)
                self.assertEqual(rc, 3, f"mixed history must block {q!r}: {obj}")
                self.assertEqual(obj["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                self.assertEqual(obj["failed_structural_attempts"], 2)

            # 3. Proven alias history: 2 under `foo_int_alias`, and mixed 1 `foo_int_alias` + 1 `_Z3fooPi` -> ALL BLOCK!
            for tag, recs in (
                ("alias_two", [("foo_int_alias", "x1"), ("foo_int_alias", "x2")]),
                ("alias_mix", [("foo_int_alias", "y1"), ("_Z3fooPi", "y2")]),
            ):
                wm_al = tmp / f"wm_{tag}.json"
                for rt, aid in recs:
                    self.assertEqual(_add(wm_al, rt, aid).returncode, 0)
                for q in ("foo", "foo(int*)", "_Z3fooPi", "foo_int_alias"):
                    rc, obj = _dos(wm_al, q, prof_int)
                    self.assertEqual(rc, 3, f"{tag} must block {q!r}: {obj}")
                    self.assertEqual(obj["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                    self.assertEqual(obj["failed_structural_attempts"], 2)

            # 4. CLI `world-model add --profile-json` binds recorded bare target directly to full `foo(int*)`!
            wm_bound = tmp / "wm_bound.json"
            p_b1 = _add(wm_bound, "foo", "b1", extra_args=["--profile-json", str(prof_int)])
            self.assertEqual(p_b1.returncode, 0, p_b1.stderr)
            self.assertEqual(json.loads(p_b1.stdout)["canonical_target"], "foo(int*)")
            wm_disk = json.loads(wm_bound.read_text(encoding="utf-8"))
            self.assertEqual(wm_disk["attempts"][0]["canonical_target"], "foo(int*)")

            # 5. Ambiguous history MUST block as BLOCK_AMBIGUOUS_KERNEL!
            # 5a. Profile has BOTH foo(int*) and foo(float*), while history has bare `foo` -> ambiguous!
            rc_amb1, obj_amb1 = _dos(wm_bare, "foo(int*)", prof_both)
            self.assertEqual(rc_amb1, 3)
            self.assertEqual(obj_amb1["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
            # 5b. Mixed history has bare `foo` + `foo(int*)`, querying `foo(float*)` -> bare `foo` is ambiguous across overloads!
            rc_amb2, obj_amb2 = _dos(wm_mix, "foo(float*)", prof_flt)
            self.assertEqual(rc_amb2, 3)
            self.assertEqual(obj_amb2["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # 6. Positive control: full-identity `_Z3fooPi` failures block int overload yet leave distinct float overload eligible!
            wm_full = tmp / "wm_full.json"
            self.assertEqual(_add(wm_full, "_Z3fooPi", "f1").returncode, 0)
            self.assertEqual(_add(wm_full, "_Z3fooPi", "f2").returncode, 0)
            for q in ("foo", "foo(int*)", "_Z3fooPi"):
                rc, obj = _dos(wm_full, q, prof_int)
                self.assertEqual(rc, 3, obj)
                self.assertEqual(obj["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            for q in ("foo(float*)", "_Z3fooPf"):
                rc, obj = _dos(wm_full, q, prof_flt)
                self.assertEqual(rc, 0, f"Distinct float overload {q!r} should remain eligible: {obj}")
                self.assertEqual(obj["failed_structural_attempts"], 0)


class TestRecheck5_P1_StrictDeviceNamesAndPreWarmupManifestMatch(unittest.TestCase):
    """P1 (Device): Reject coerced/placeholder device names and reconcile observed vs manifest device fields before warmup (0 calls)."""

    def test_reject_numeric_placeholder_device_names_and_conflicting_v3_receipt_zero_calls(self) -> None:
        # Unit checks for validate_device_name
        self.assertIsNotNone(validate_device_name("NVIDIA GeForce RTX 5090")[0])
        for bad_dev in (42, "42", "N/A", "n/a", "unknown", "unknown-device", "none", "", "   ", True, None, "---"):
            self.assertIsNone(validate_device_name(bad_dev)[0], f"Device name {bad_dev!r} must be rejected")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_r5_runner(tmp / "runner.py")
            # Unpinned spec.device (no `name` key): runners returning 42, "42", "N/A", "unknown" MUST FAIL diff-test!
            spec_unpinned = {
                "id": "r5_unpinned",
                "device": {"sm_arch": "sm_120a", "l2_cache_mib": 96.0},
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
                        "label": k, "binary": str(runner), "function_name": k,
                        "diff_cmd": [sys.executable, str(runner), "diff", "{variant}", "{N}", "{input_a}", "{input_b}", "{output_file}", "{canary_bytes}"],
                        "bench_cmd": [sys.executable, str(runner), "bench", "{variant}", "{N}", "{l2_flush_mib}", "{warmup}", "{slot}", "{run_nonce}"],
                    }
                    for k in ("A", "B")
                ],
            }
            sp_un = tmp / "spec_unpinned.json"
            sp_un.write_text(json.dumps(spec_unpinned), encoding="utf-8")
            for bad_dev in (42, "42", "N/A", "unknown", "unknown-device"):
                p = _cli(["diff-test", "--spec", str(sp_un)], env_extra={"XRAY_R5_CFG": json.dumps({"device": bad_dev})})
                self.assertEqual(p.returncode, 2, f"Unpinned diff-test must reject device={bad_dev!r}")

            # Explicit pinned spec.device (name + device_index + device_uuid)
            spec_pin = copy.deepcopy(spec_unpinned)
            spec_pin["id"] = "r5_pinned"
            spec_pin["device"].update(name="NVIDIA GeForce RTX 5090", device_index=0, device_uuid=UUID_0)
            sp_pin = tmp / "spec_pin.json"
            rec_pin = tmp / "rec_pin.json"
            cache_pin = tmp / "pick_pin.json"
            sp_pin.write_text(json.dumps(spec_pin), encoding="utf-8")

            # Positive control: valid diff + pick + populated cache
            p_dt = _cli(["diff-test", "--spec", str(sp_pin), "--out", str(rec_pin)], env_extra={"XRAY_R5_CFG": "{}"})
            self.assertEqual(p_dt.returncode, 0, p_dt.stdout + p_dt.stderr)
            p_pk = _cli(
                ["pick", "--spec", str(sp_pin), "--diff-receipt", str(rec_pin),
                 "--rounds", "2", "--warmup", "2", "--l2-flush-mib", "160", "--cache", str(cache_pin)],
                env_extra={"XRAY_R5_CFG": "{}"},
            )
            self.assertEqual(p_pk.returncode, 0, p_pk.stdout + p_pk.stderr)
            self.assertEqual(json.loads(p_pk.stdout)["winner_label"], "B")
            before_bytes = cache_pin.read_bytes()

            # Synthetic checksum-consistent v3 receipts whose observed UUID, ordinal, or name conflicts with manifest
            # MUST fail verify_diff_receipt AND run_pick with ZERO warmup/timed calls and ZERO cache changes!
            base_rec = json.loads(rec_pin.read_text(encoding="utf-8"))
            for tag, patch in (
                ("obs_uuid_conflict", {"observed_device_uuid": UUID_1}),
                ("obs_idx_conflict", {"observed_device_index": 1}),
                ("obs_name_conflict", {"observed_device_name": "NVIDIA GeForce RTX 4090"}),
                ("obs_name_placeholder", {"observed_device_name": "N/A"}),
                ("obs_name_int", {"observed_device_name": 42}),
            ):
                bad_rec = copy.deepcopy(base_rec)
                bad_rec.update(patch)
                bad_rec["receipt_sha256"] = bad_rec["receipt_digest"] = compute_receipt_sha256(bad_rec)

                ok_v, errs_v = verify_diff_receipt(bad_rec, spec=spec_pin, require_pick_eligible=True)
                self.assertFalse(ok_v, f"{tag} should fail verify_diff_receipt!")

                calls = []
                def _forbid(*a, **kw):
                    calls.append(a)
                    raise AssertionError(f"{tag} launched warmup/bench before refusing!")

                r_bad = run_pick(spec_pin, diff_receipt=bad_rec, rounds=2, warmup=2, l2_flush_mib=160, bench_fn=_forbid, cache_path=cache_pin)
                self.assertFalse(r_bad["ok"])
                self.assertEqual(r_bad["status"], "REFUSED_DIFF_TEST")
                self.assertEqual(len(calls), 0, f"{tag} must make ZERO warmup/bench calls!")
                self.assertEqual(cache_pin.read_bytes(), before_bytes)


class TestRecheck5_P1_StrictCaptureGeometryAndSmemAliases(unittest.TestCase):
    """P1 (Capture/Replay): Validate JSONL & CSV geometry before deriving IDs; reconcile all dynamic SMEM aliases."""

    def test_reject_incomplete_truncated_jsonl_and_csv_and_conflicting_smem_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # 1. Invalid JSONL rows MUST fail CLI capture (non-zero exit, ok=False, zero entries, no signed ID!)
            bad_jsonl_cases = {
                "kernel_only": '{"kernel": "foo"}\n',
                "empty_grid_frac_block_frac_smem": '{"kernel": "foo", "grid": [], "block": [128.3], "shared_mem_bytes": 0.1}\n',
                "partial_grid_dict": '{"kernel": "foo", "grid": {"x": 1}, "block": [128, 1, 1], "shared_mem_bytes": 0}\n',
                "missing_smem": '{"kernel": "foo", "grid": [1, 1, 1], "block": [128, 1, 1]}\n',
                "conflicting_smem_aliases": '{"kernel": "foo", "grid": [1, 1, 1], "block": [128, 1, 1], "shared_mem_bytes": 512, "dynamic_shared_mem_bytes": 4096}\n',
                "bool_smem": '{"kernel": "foo", "grid": [1, 1, 1], "block": [128, 1, 1], "shared_mem_bytes": true}\n',
            }
            for tag, content in bad_jsonl_cases.items():
                jf = tmp / f"{tag}.jsonl"
                jf.write_text(content, encoding="utf-8")
                res = capture_from_jsonl_file(jf)
                self.assertFalse(res["ok"], f"{tag} should fail capture: {res}")
                self.assertEqual(res["entries"], [])
                self.assertIsNone(res["shapes_digest"])
                p_cli = _cli(["capture", "--from-jsonl", str(jf)])
                self.assertNotEqual(p_cli.returncode, 0, f"CLI capture must reject {tag}")

            # Positive JSONL control
            good_jf = tmp / "good.jsonl"
            good_jf.write_text(
                '{"kernel": "foo", "grid": [1, 1, 1], "block": [128, 1, 1], "shared_mem_bytes": 512, "dynamic_shared_mem_bytes": 512}\n',
                encoding="utf-8",
            )
            res_ok = capture_from_jsonl_file(good_jf)
            self.assertTrue(res_ok["ok"], res_ok)
            self.assertEqual(res_ok["entries"][0]["shared_mem_bytes"], 512)

            # 2. Invalid Nsight Systems CSV exports (missing columns, blank cell, fractional dim, missing DymSMem) -> MUST FAIL!
            bad_csv_cases = {
                "missing_grdz_blkz": (
                    "Start (ns),Duration (ns),GrdX,GrdY,BlkX,BlkY,DymSMem (MB),Name\n"
                    "0,1000,1,1,128,1,0.0,foo\n"
                ),
                "fractional_blkx": (
                    "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (MB),Name\n"
                    "0,1000,1,1,1,128.3,1,1,0.0,foo\n"
                ),
                "blank_grdy": (
                    "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (MB),Name\n"
                    "0,1000,1,,1,128,1,1,0.0,foo\n"
                ),
                "missing_dymsmem": (
                    "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Name\n"
                    "0,1000,1,1,1,128,1,1,foo\n"
                ),
            }
            for tag, content in bad_csv_cases.items():
                cf = tmp / f"{tag}.csv"
                cf.write_text(content, encoding="utf-8")
                res = capture_from_nsys_csv(cf)
                self.assertFalse(res["ok"], f"CSV {tag} should fail capture: {res}")
                self.assertEqual(res["entries"], [])
                p_cli = _cli(["capture", "--from-nsys", str(cf)])
                self.assertNotEqual(p_cli.returncode, 0, f"CLI capture --from-nsys must reject {tag}")

            # Positive CSV control (both DymSMem and DynSMem work)
            good_cf = tmp / "good.csv"
            good_cf.write_text(
                "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,StcSMem (B),DynSMem (B),Name\n"
                "0,1000,4,1,1,256,1,1,1024,512,foo\n",
                encoding="utf-8",
            )
            res_csv_ok = capture_from_nsys_csv(good_cf)
            self.assertTrue(res_csv_ok["ok"], res_csv_ok)
            self.assertEqual(res_csv_ok["entries"][0]["shared_mem_bytes"], 512)

            # 3. Replay MUST reject conflicting `dynamic_shared_mem_bytes` / `dynamic_smem_bytes` alongside matching `shared_mem_bytes`!
            e1 = normalize_launch_record({"kernel": "tile_k", "grid": [4, 1, 1], "block": [128, 1, 1], "shared_mem_bytes": 512})
            e2 = normalize_launch_record({"kernel": "tile_k", "grid": [4, 1, 1], "block": [128, 1, 1], "shared_mem_bytes": 4096})
            cap = {
                "schema": "cuda-xray-capture/1",
                "ok": True,
                "engine": "test",
                "entries": [e1, e2],
                "shapes_digest": compute_capture_digest([e1, e2]),
            }
            for alias_k in ("dynamic_shared_mem_bytes", "dynamic_smem_bytes", "dyn_smem_bytes", "dyn_smem"):
                r_bad = replay_capture(
                    cap,
                    replay_cmd_template=[
                        "echo",
                        f'{{"ok":true,"kernel":"tile_k","grid":[4,1,1],"block":[128,1,1],"shared_mem_bytes":{{shared_mem_bytes}},"{alias_k}":9999}}',
                    ],
                )
                self.assertFalse(r_bad["ok"], f"Conflicting {alias_k} alongside matching shared_mem_bytes MUST fail!")
                self.assertEqual(r_bad["passed_count"], 0)

            # Positive replay control with agreeing aliases passes 2/2!
            r_good = replay_capture(
                cap,
                replay_cmd_template=[
                    "echo",
                    '{"ok":true,"kernel":"tile_k","grid":[4,1,1],"block":[128,1,1],"shared_mem_bytes":{shared_mem_bytes},"dynamic_shared_mem_bytes":{shared_mem_bytes}}',
                ],
            )
            self.assertTrue(r_good["ok"], r_good)
            self.assertEqual(r_good["passed_count"], 2)


if __name__ == "__main__":
    unittest.main()
