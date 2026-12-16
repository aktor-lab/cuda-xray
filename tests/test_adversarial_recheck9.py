"""Permanent adversarial regression tests for adversarial recheck #9 findings (85db6dc0).

Covers paired positive and negative controls for every finding at its common source:
  - P0-1 (`shift.log`/`multi.log`): Shifting baseline across multi-arm candidates fails during real CLI
          `diff-test` in BOTH candidate orders (`[A,B,C]` and `[A,C,B]`) AND during `verify_diff_receipt`
          on synthetic receipts (0 timing calls, unchanged fresh/populated caches); stable 3-arm control
          selects and verifies B.
  - P0-2 (`extra.log` `alias0..5` & `dupe0..1`): All 6 permutations of `[stable_name (30%), _Z3fooPi (95%),
          _Z3fooPf (97%)]` and both permutations of `[foo(int*) (30%), _Z3fooPi (95%)]` block conflicting
          equivalent rows regardless of query spelling, row order, or history, while unrelated overloads stay
          independent.
  - P0-3 (`extra.log` `chain0..1` + cycles + forks): Transitive multi-hop explicit alias chains
          (`stable_name -> mid_name -> foo(int*)` and 3-hop) reconcile in BOTH directions; cycles and
          forked chains fail closed conservatively while keeping independent overloads untouched.
  - P1 (`receipt.log`): Swapped-seed case reports (genuine seed 2047 injected into seed 1337 manifest)
          and inconsistent/non-zero/non-finite error maxima (`max_abs_err=42`, `max_rel_err="inf"`,
          negative or non-zero on bit-exact) are refused with 0 timing calls and unchanged fresh/populated caches.
"""
from __future__ import annotations

import copy
import itertools
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cuda_xray.diff_tester import compute_receipt_sha256

UUID_0 = "GPU-11111111-2222-3333-4444-555555555555"


def _cli(args: list[str], *, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [str(WRAPPER), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )


def _make_profile(rows: list[tuple[str, float, list[str] | None]], *, share_pct: float = 40.0) -> dict:
    ncu_k = []
    tl_k = []
    for kname, sol, aliases in rows:
        kn: dict = {
            "kernel": kname,
            "sol_bw_pct": sol,
            "sol_memory_pct": sol,
            "sol_compute_pct": sol,
            "top_stalls": [{"stall": "long_scoreboard", "value": 40.0, "unit": "%"}],
        }
        kt: dict = {
            "kernel": kname,
            "exclusive_share_pct": share_pct,
            "gpu_span_share_pct": share_pct,
            "e2e_share_pct": None,
            "duration_us": 100.0,
        }
        if aliases is not None:
            kn["proven_aliases"] = list(aliases)
            kt["proven_aliases"] = list(aliases)
        ncu_k.append(kn)
        tl_k.append(kt)
    return {
        "ok": True,
        "kernel_metrics": {"ok": True, "kernels": ncu_k},
        "timeline": {
            "ok": True,
            "gpu_trace_span_established": True,
            "whole_application_e2e_established": False,
            "e2e_share_established": False,
            "top_kernels": tl_k,
        },
    }


def _make_multi_arm_runner(path: Path) -> Path:
    """Simulated runner supporting 3 arms (A, B, C) and optional shifting baseline A across passes."""
    script = f"""#!{sys.executable}
import json, os, struct, sys, time
from pathlib import Path

call_log = os.environ.get("SIM_CALL_LOG")
if call_log:
    with open(call_log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"argv": sys.argv[1:]}}) + "\\n")

cfg = json.loads(os.environ.get("SIM_CFG", "{{}}"))
args = sys.argv[1:]
def arg(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default

mode = arg("--mode")
variant = arg("--variant", "A")
n = int(arg("--n", "0"))

if mode == "diff":
    a_bytes = Path(arg("--input-a")).read_bytes()
    b_bytes = Path(arg("--input-b")).read_bytes()
    out_p = Path(arg("--output-file"))
    cb = int(arg("--canary-bytes", "256"))
    raw = out_p.read_bytes()
    a_vals = struct.unpack(f"<{{n}}f", a_bytes)
    b_vals = struct.unpack(f"<{{n}}f", b_bytes)

    offset = 0.0
    if cfg.get("shift_mode"):
        state_file = Path(cfg["state_file"])
        counts = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {{}}
        if variant == "A":
            k = f"A_{{n}}"
            seen = int(counts.get(k, 0))
            counts[k] = seen + 1
            state_file.write_text(json.dumps(counts), encoding="utf-8")
            offset = 0.0 if seen == 0 else 1.0
        elif variant == "C":
            offset = 1.0
        else:
            offset = 0.0

    payload = struct.pack(f"<{{n}}f", *[x + y + offset for x, y in zip(a_vals, b_vals)])
    out_p.write_bytes(raw[:cb] + payload + raw[cb + len(payload):])
    print(json.dumps({{
        "ok": True,
        "mode": "diff",
        "variant": variant,
        "sm_arch": "sm_120",
        "device": "NVIDIA GeForce RTX 5090",
        "device_index": 0,
        "device_uuid": {UUID_0!r},
        "dtype": "f32",
        "output_elements": n,
        "output_bytes": n * 4,
        "canary_bytes": cb,
        "inputs_immutable": True,
    }}))
    raise SystemExit(0)

if mode == "bench":
    slot = arg("--slot", os.environ.get("CUDA_XRAY_SLOT", ""))
    nonce = arg("--run-nonce", os.environ.get("CUDA_XRAY_RUN_NONCE", ""))
    warmup = int(arg("--warmup", "2"))
    flush_mib = int(arg("--l2-flush-mib", "192"))
    t0 = time.time()
    time.sleep(0.002)
    t_req = time.time()
    time.sleep(0.001)
    t_ack = time.time()
    time.sleep(0.002)
    t1 = time.time()
    timings = cfg.get("timings", {{"A": [100.0, 100.0, 100.0], "B": [70.0, 70.0, 70.0], "C": [60.0, 60.0, 60.0]}})
    raw_us = timings.get(variant, [100.0, 100.0, 100.0])
    print(json.dumps({{
        "ok": True,
        "mode": "bench",
        "variant": variant,
        "sm_arch": "sm_120",
        "device": "NVIDIA GeForce RTX 5090",
        "device_index": 0,
        "device_uuid": {UUID_0!r},
        "dtype": "f32",
        "N": n,
        "output_elements": n,
        "warmup": warmup,
        "iters": len(raw_us),
        "slot": slot,
        "run_nonce": nonce,
        "measurement_start_s": t0,
        "measurement_end_s": t1,
        "l2_cache_bytes": 96 * 1024 * 1024,
        "l2_flushed_bytes": flush_mib * 1024 * 1024,
        "raw_samples_us": raw_us,
        "median_us": sorted(raw_us)[len(raw_us) // 2],
        "clock_sm_mhz": 2400.0,
        "power_w": 350.0,
        "temp_c": 62.0,
        "telemetry_device_uuid": {UUID_0!r},
        "telemetry_sample_intervals_s": [[t_req, t_ack]],
    }}))
    raise SystemExit(0)

raise SystemExit(2)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _make_spec(runner: Path, *, labels: list[str], seed: int = 1337) -> dict:
    return {
        "id": "recheck9.multi",
        "output_dtype": "f32",
        "parity_mode": "bit_exact",
        "atol": 0.0,
        "rtol": 0.0,
        "canary_bytes": 256,
        "seed": seed,
        "output_elements": "N",
        "base_shape": {"N": 1024},
        "inputs": [
            {"name": "a", "elements": "N", "dtype": "f32", "init": "rand"},
            {"name": "b", "elements": "N", "dtype": "f32", "init": "rand"},
        ],
        "device": {
            "name": "NVIDIA GeForce RTX 5090",
            "sm_arch": "sm_120a",
            "device_index": 0,
            "device_uuid": UUID_0,
            "l2_cache_mib": 96.0,
        },
        "toolchain": {
            "cuda_version": "13.1.115",
            "sm_arch": "sm_120a",
            "cxx_id": "GNU",
            "cxx_version": "15.2.0",
            "flags": ["-O3"],
        },
        "variants": [
            {
                "label": lbl,
                "binary": str(runner),
                "function_name": f"axpy_{lbl}",
                "diff_cmd": [
                    str(runner), "--mode", "diff", "--variant", lbl, "--n", "{N}",
                    "--input-a", "{input_a}", "--input-b", "{input_b}",
                    "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}",
                ],
                "bench_cmd": [
                    str(runner), "--mode", "bench", "--variant", lbl, "--n", "{N}",
                    "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}",
                    "--slot", "{slot}", "--run-nonce", "{run_nonce}",
                ],
            }
            for lbl in labels
        ],
    }


class TestRecheck9_BaselineStabilityAndReceiptVerification(unittest.TestCase):
    """P0-1 (multi-arm baseline consistency) and P1 (manifest input hash re-derivation & zero error maxima)."""

    def test_p0_1_shifting_baseline_rejected_in_both_orders_and_stable_3arm_control_picks_b(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            runner = _make_multi_arm_runner(td_p / "multi_runner.py")
            cache_p = td_p / "pick.json"
            fresh_cache_p = td_p / "fresh_pick.json"

            # 1. Valid 3-arm positive control: stable A, fast B (70us), slower C (90us) -> picks B!
            spec_ok_p = td_p / "spec_ok.json"
            spec_ok_p.write_text(json.dumps(_make_spec(runner, labels=["A", "B", "C"])), encoding="utf-8")
            rec_ok_p = td_p / "rec_ok.json"
            stable_cfg = {"shift_mode": False, "timings": {"A": [100.0, 100.0, 100.0], "B": [70.0, 70.0, 70.0], "C": [90.0, 90.0, 90.0]}}
            self.assertEqual(
                _cli(["diff-test", "--spec", str(spec_ok_p), "--out", str(rec_ok_p)], env_extra={"SIM_CFG": json.dumps(stable_cfg)}).returncode,
                0,
            )
            p_pick = _cli(
                [
                    "pick", "--spec", str(spec_ok_p), "--diff-receipt", str(rec_ok_p),
                    "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "192",
                    "--cache", str(cache_p),
                ],
                env_extra={"SIM_CFG": json.dumps(stable_cfg)},
            )
            self.assertEqual(p_pick.returncode, 0, p_pick.stderr)
            out_ok = json.loads(p_pick.stdout)
            self.assertEqual(out_ok["winner_label"], "B")
            baseline_cache_bytes = cache_p.read_bytes()

            # Read-pick verifies B
            p_rp = _cli([
                "read-pick", "--spec-id", "recheck9.multi", "--sm", "sm_120a",
                "--spec", str(spec_ok_p), "--workload-digest", out_ok["workload_digest"],
                "--expected-sha256", out_ok["winner_binary_sha256"], "--cache", str(cache_p),
            ])
            self.assertEqual(p_rp.returncode, 0)
            self.assertTrue(json.loads(p_rp.stdout)["found"])

            # 2. Shifting baseline A across BOTH candidate orders (`[A, B, C]` and `[A, C, B]`)!
            for order_tag, labels in (("ABC", ["A", "B", "C"]), ("ACB", ["A", "C", "B"])):
                spec_s_p = td_p / f"spec_{order_tag}.json"
                spec_s_p.write_text(json.dumps(_make_spec(runner, labels=labels)), encoding="utf-8")
                rec_s_p = td_p / f"rec_{order_tag}.json"
                state_p = td_p / f"state_{order_tag}.json"
                shift_cfg = {"shift_mode": True, "state_file": str(state_p)}

                p_diff = _cli(
                    ["diff-test", "--spec", str(spec_s_p), "--out", str(rec_s_p)],
                    env_extra={"SIM_CFG": json.dumps(shift_cfg)},
                )
                self.assertEqual(p_diff.returncode, 2, f"{order_tag}: shifting baseline must fail diff-test")
                rec_s = json.loads(rec_s_p.read_text(encoding="utf-8"))
                self.assertFalse(rec_s["ok"])
                self.assertFalse(rec_s["eligible_for_pick"])
                if order_tag == "ABC":
                    self.assertEqual(rec_s["bug_category"], "BASELINE_NONDETERMINISTIC")

                # Attempting `pick` with that failed receipt makes ZERO timing calls and leaves caches untouched!
                zero_log = td_p / f"calls_{order_tag}.jsonl"
                for c_target, existed in ((fresh_cache_p, False), (cache_p, True)):
                    pp = _cli(
                        [
                            "pick", "--spec", str(spec_s_p), "--diff-receipt", str(rec_s_p),
                            "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "192",
                            "--cache", str(c_target),
                        ],
                        env_extra={"SIM_CALL_LOG": str(zero_log)},
                    )
                    self.assertEqual(pp.returncode, 2)
                    self.assertEqual(json.loads(pp.stdout)["status"], "REFUSED_DIFF_TEST")
                    self.assertFalse(zero_log.exists())
                    if existed:
                        self.assertEqual(cache_p.read_bytes(), baseline_cache_bytes)
                    else:
                        self.assertFalse(fresh_cache_p.exists())

            # 3. Synthetic 3-arm receipt where arm 0 & arm 1 each look pairwise-equal but have DIFFERENT baseline hashes!
            synth_shift = json.loads(rec_ok_p.read_text(encoding="utf-8"))
            alt_sha = "a" * 64
            synth_shift["variants"][1]["cases"][0]["comparison"]["baseline_output_sha256"] = alt_sha
            synth_shift["variants"][1]["cases"][0]["comparison"]["candidate_output_sha256"] = alt_sha
            sha = compute_receipt_sha256(synth_shift)
            synth_shift["receipt_sha256"] = sha
            synth_shift["receipt_digest"] = sha
            synth_p = td_p / "synth_shift.json"
            synth_p.write_text(json.dumps(synth_shift, indent=2), encoding="utf-8")
            zero_log = td_p / "calls_synth_shift.jsonl"
            for c_target, existed in ((fresh_cache_p, False), (cache_p, True)):
                pp = _cli(
                    [
                        "pick", "--spec", str(spec_ok_p), "--diff-receipt", str(synth_p),
                        "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "192",
                        "--cache", str(c_target),
                    ],
                    env_extra={"SIM_CALL_LOG": str(zero_log)},
                )
                self.assertEqual(pp.returncode, 2)
                self.assertEqual(json.loads(pp.stdout)["status"], "REFUSED_DIFF_TEST")
                self.assertFalse(zero_log.exists())
                if existed:
                    self.assertEqual(cache_p.read_bytes(), baseline_cache_bytes)
                else:
                    self.assertFalse(fresh_cache_p.exists())

    def test_p1_swapped_seed_reports_and_inconsistent_error_maxima_refused_zero_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            runner = _make_multi_arm_runner(td_p / "r2.py")
            spec_1337_p = td_p / "spec_1337.json"
            spec_2047_p = td_p / "spec_2047.json"
            spec_1337_p.write_text(json.dumps(_make_spec(runner, labels=["A", "B"], seed=1337)), encoding="utf-8")
            spec_2047_p.write_text(json.dumps(_make_spec(runner, labels=["A", "B"], seed=2047)), encoding="utf-8")
            rec_1337_p = td_p / "rec_1337.json"
            rec_2047_p = td_p / "rec_2047.json"
            cache_p = td_p / "pick.json"
            fresh_cache_p = td_p / "fresh_pick.json"

            self.assertEqual(_cli(["diff-test", "--spec", str(spec_1337_p), "--out", str(rec_1337_p)]).returncode, 0)
            self.assertEqual(_cli(["diff-test", "--spec", str(spec_2047_p), "--out", str(rec_2047_p)]).returncode, 0)

            # Populate cache with real B winner on seed 1337
            p_ok = _cli([
                "pick", "--spec", str(spec_1337_p), "--diff-receipt", str(rec_1337_p),
                "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "192",
                "--cache", str(cache_p),
            ])
            self.assertEqual(p_ok.returncode, 0)
            baseline_cache_bytes = cache_p.read_bytes()

            base_rec = json.loads(rec_1337_p.read_text(encoding="utf-8"))
            rec_2047 = json.loads(rec_2047_p.read_text(encoding="utf-8"))

            def _resign(obj: dict) -> dict:
                r = copy.deepcopy(obj)
                sha = compute_receipt_sha256(r)
                r["receipt_sha256"] = sha
                r["receipt_digest"] = sha
                return r

            tampered: list[tuple[str, dict]] = []

            # 1. Genuine seed 2047 case reports transplanted into seed 1337 receipt!
            r_seed = copy.deepcopy(base_rec)
            r_seed["variants"] = copy.deepcopy(rec_2047["variants"])
            tampered.append(("swapped_seed_2047_in_1337", _resign(r_seed)))

            # 2. max_abs_err = 42 on bitwise_equal=true
            r_abs = copy.deepcopy(base_rec)
            r_abs["variants"][0]["cases"][0]["comparison"]["max_abs_err"] = 42
            tampered.append(("max_abs_err_42", _resign(r_abs)))

            # 3. max_rel_err = "inf"
            r_rel_inf = copy.deepcopy(base_rec)
            r_rel_inf["variants"][0]["cases"][0]["comparison"]["max_rel_err"] = "inf"
            tampered.append(("max_rel_err_inf", _resign(r_rel_inf)))

            # 4. Non-zero tiny max_rel_err = 1e-6 on bitwise_equal=true
            r_rel_nz = copy.deepcopy(base_rec)
            r_rel_nz["variants"][0]["cases"][0]["comparison"]["max_rel_err"] = 1e-6
            tampered.append(("max_rel_err_nonzero", _resign(r_rel_nz)))

            # 5. Negative max_abs_err = -0.1
            r_neg = copy.deepcopy(base_rec)
            r_neg["variants"][0]["cases"][0]["comparison"]["max_abs_err"] = -0.1
            tampered.append(("max_abs_err_negative", _resign(r_neg)))

            for tag, bad_rec in tampered:
                bad_p = td_p / f"{tag}.json"
                bad_p.write_text(json.dumps(bad_rec, indent=2), encoding="utf-8")
                zero_log = td_p / f"calls_{tag}.jsonl"
                for c_target, existed in ((fresh_cache_p, False), (cache_p, True)):
                    pp = _cli(
                        [
                            "pick", "--spec", str(spec_1337_p), "--diff-receipt", str(bad_p),
                            "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "192",
                            "--cache", str(c_target),
                        ],
                        env_extra={"SIM_CALL_LOG": str(zero_log)},
                    )
                    self.assertEqual(pp.returncode, 2, f"{tag} must be refused before warmup")
                    self.assertEqual(json.loads(pp.stdout)["status"], "REFUSED_DIFF_TEST", tag)
                    self.assertFalse(zero_log.exists(), f"{tag} executed timing calls!")
                    if existed:
                        self.assertEqual(cache_p.read_bytes(), baseline_cache_bytes)
                    else:
                        self.assertFalse(fresh_cache_p.exists())


class TestRecheck9_EquivalentRowsAndTransitiveAliasChains(unittest.TestCase):
    """P0-2 (equivalent row conflict across permutations) and P0-3 (transitive multi-hop alias chains & cycles)."""

    def test_p0_2_all_six_alias_permutations_and_duplicate_canonical_rows_block_consistently(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm_equiv.json"
            prof_keep = td_p / "prof_keep.json"
            prof_keep.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, ["stable_name"])])), encoding="utf-8")
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_p), "--target", "foo(int*)",
                    "--profile-json", str(prof_keep), "--id", "k1",
                    "--kind", "structural", "--hypothesis", "keep_alias", "--status", "KEEP",
                ]).returncode,
                0,
            )

            hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
            base_rows = [
                ("stable_name", 30),
                ("_Z3fooPi", 95),
                ("_Z3fooPf", 97),
            ]
            # 1. ALL 6 permutations of `[stable_name (30%), _Z3fooPi (95%), _Z3fooPf (97%)]`!
            for p_idx, perm in enumerate(itertools.permutations(base_rows)):
                csv_p = td_p / f"alias_perm_{p_idx}.csv"
                prof_p = td_p / f"alias_perm_{p_idx}.json"
                lines = [hdr] + [
                    f'{i},"{k}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,{v}\n'
                    for i, (k, v) in enumerate(perm)
                ]
                csv_p.write_text("".join(lines), encoding="utf-8")
                self.assertEqual(_cli(["profile", "--ncu-csv", str(csv_p), "--out", str(prof_p)]).returncode, 0)

                # Every spelling of the integer kernel MUST BLOCK (never authorize at 30%!)
                for qk in ("stable_name", "foo(int*)", "_Z3fooPi"):
                    pq = _cli([
                        "dossier", "--kernel", qk, "--arch", "sm_120a",
                        "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                    ])
                    self.assertEqual(pq.returncode, 3, f"perm {p_idx} query {qk} must block: {pq.stdout}")
                    self.assertEqual(json.loads(pq.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

                # Independent float overload sees its own 97% SOL saturation cleanly!
                p_flt = _cli([
                    "dossier", "--kernel", "foo(float*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_flt.returncode, 3)
                self.assertEqual(json.loads(p_flt.stdout)["gate"]["status"], "BLOCK_SOL_SATURATED")

            # 2. WITHOUT aliases: duplicate canonical rows `foo(int*)` (30%) and `_Z3fooPi` (95%) in BOTH orders!
            wm_noal = td_p / "wm_noal.json"
            for d_idx, perm in enumerate([
                [("foo(int*)", 30), ("_Z3fooPi", 95)],
                [("_Z3fooPi", 95), ("foo(int*)", 30)],
            ]):
                csv_p = td_p / f"dupe_{d_idx}.csv"
                prof_p = td_p / f"dupe_{d_idx}.json"
                lines = [hdr] + [
                    f'{i},"{k}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,{v}\n'
                    for i, (k, v) in enumerate(perm)
                ]
                csv_p.write_text("".join(lines), encoding="utf-8")
                self.assertEqual(_cli(["profile", "--ncu-csv", str(csv_p), "--out", str(prof_p)]).returncode, 0)

                for qk in ("foo(int*)", "_Z3fooPi", "void foo(int *)"):
                    pq = _cli([
                        "dossier", "--kernel", qk, "--arch", "sm_120a",
                        "--profile-json", str(prof_p), "--world-model", str(wm_noal), "--json",
                    ])
                    self.assertEqual(pq.returncode, 3, f"dupe {d_idx} query {qk} must block: {pq.stdout}")
                    self.assertEqual(json.loads(pq.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

    def test_p0_3_transitive_alias_chains_both_directions_cycles_and_independent_overloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prof_s = td_p / "prof_s.json"
            prof_m = td_p / "prof_m.json"
            prof_i = td_p / "prof_i.json"
            prof_f = td_p / "prof_f.json"
            prof_link_sm = td_p / "prof_link_sm.json"
            prof_link_mi = td_p / "prof_link_mi.json"

            prof_s.write_text(json.dumps(_make_profile([("stable_name", 30.0, None)])), encoding="utf-8")
            prof_m.write_text(json.dumps(_make_profile([("mid_name", 30.0, None)])), encoding="utf-8")
            prof_i.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, None)])), encoding="utf-8")
            prof_f.write_text(json.dumps(_make_profile([("foo(float*)", 30.0, None)])), encoding="utf-8")
            prof_link_sm.write_text(json.dumps(_make_profile([("mid_name", 30.0, ["stable_name"])])), encoding="utf-8")
            prof_link_mi.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, ["mid_name"])])), encoding="utf-8")

            # 1. Forward chain (`chain0`): 2 dossier-bound REJECTs on `stable_name`, then link `stable_name -> mid_name -> foo(int*)`!
            wm_fwd = td_p / "wm_chain_fwd.json"
            dos_s = td_p / "dos_s.json"
            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "stable_name", "--arch", "sm_120a",
                    "--profile-json", str(prof_s), "--world-model", str(wm_fwd),
                    "--json-out", str(dos_s), "--json",
                ]).returncode,
                0,
            )
            for aid in ("r1", "r2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_fwd), "--target", "stable_name",
                        "--dossier-json", str(dos_s), "--id", aid,
                        "--kind", "structural", "--hypothesis", f"h_{aid}", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
            # Establish 2-hop chain `stable_name -> mid_name` and `mid_name -> foo(int*)`
            _cli(["dossier", "--kernel", "mid_name", "--arch", "sm_120a", "--profile-json", str(prof_link_sm), "--world-model", str(wm_fwd), "--json"])
            _cli(["dossier", "--kernel", "foo(int*)", "--arch", "sm_120a", "--profile-json", str(prof_link_mi), "--world-model", str(wm_fwd), "--json"])

            # ALL THREE spellings MUST now block with 2 failures and resolve to `foo(int*)`!
            for qk, pf in (("stable_name", prof_s), ("mid_name", prof_m), ("foo(int*)", prof_i)):
                pq = _cli([
                    "dossier", "--kernel", qk, "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_fwd), "--json",
                ])
                self.assertEqual(pq.returncode, 3, f"chain0 {qk} should block: {pq.stdout}")
                out = json.loads(pq.stdout)
                self.assertEqual(out["canonical_kernel"], "foo(int*)")
                self.assertEqual(out["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                self.assertEqual(out["gate"]["failed_structural_attempts"], 2)

            # Independent float control stays eligible (0 failures)!
            p_f0 = _cli([
                "dossier", "--kernel", "foo(float*)", "--arch", "sm_120a",
                "--profile-json", str(prof_f), "--world-model", str(wm_fwd), "--json",
            ])
            self.assertEqual(p_f0.returncode, 0, p_f0.stdout)
            self.assertEqual(json.loads(p_f0.stdout)["gate"]["failed_structural_attempts"], 0)

            # 2. Reverse chain (`chain1`): 2 REJECTs on exact `foo(int*)`, then link `stable_name -> mid_name -> foo(int*)`!
            wm_rev = td_p / "wm_chain_rev.json"
            for aid in ("e1", "e2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_rev), "--target", "foo(int*)",
                        "--id", aid, "--kind", "structural", "--hypothesis", f"h_{aid}", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
            _cli(["dossier", "--kernel", "mid_name", "--arch", "sm_120a", "--profile-json", str(prof_link_sm), "--world-model", str(wm_rev), "--json"])
            _cli(["dossier", "--kernel", "foo(int*)", "--arch", "sm_120a", "--profile-json", str(prof_link_mi), "--world-model", str(wm_rev), "--json"])

            for qk, pf in (("stable_name", prof_s), ("mid_name", prof_m), ("foo(int*)", prof_i)):
                pq = _cli([
                    "dossier", "--kernel", qk, "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_rev), "--json",
                ])
                self.assertEqual(pq.returncode, 3, f"chain1 {qk} should block: {pq.stdout}")
                out = json.loads(pq.stdout)
                self.assertEqual(out["canonical_kernel"], "foo(int*)")
                self.assertEqual(out["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                self.assertEqual(out["gate"]["failed_structural_attempts"], 2)

            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "foo(float*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_f), "--world-model", str(wm_rev), "--json",
                ]).returncode,
                0,
            )

            # 3. Alias cycle handling (`cyc_a -> cyc_b -> cyc_a`) + unrelated exact overload preserved
            wm_cyc = td_p / "wm_cycle.json"
            wm_cyc.write_text(json.dumps({
                "schema": "cuda-xray-world-model/1",
                "target": "foo(int*)",
                "canonical_target": "foo(int*)",
                "arch": "sm_120a",
                "proven_alias_map": {
                    "cyc_a": ["cyc_b"],
                    "cyc_b": ["cyc_a"],
                },
                "attempts": [],
            }), encoding="utf-8")
            prof_ca = td_p / "prof_ca.json"
            prof_ca.write_text(json.dumps(_make_profile([("cyc_a", 30.0, None)])), encoding="utf-8")
            p_cyc = _cli([
                "dossier", "--kernel", "cyc_a", "--arch", "sm_120a",
                "--profile-json", str(prof_ca), "--world-model", str(wm_cyc), "--json",
            ])
            self.assertEqual(p_cyc.returncode, 3)
            self.assertEqual(json.loads(p_cyc.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
            # Plain world-model add on cyclic alias rejected (exit 2)
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_cyc), "--target", "cyc_a",
                    "--id", "c1", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT",
                ]).returncode,
                2,
            )
            # Unrelated exact overload stays eligible!
            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_i), "--world-model", str(wm_cyc), "--json",
                ]).returncode,
                0,
            )


if __name__ == "__main__":
    unittest.main()
