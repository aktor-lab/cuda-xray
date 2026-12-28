"""Permanent adversarial regression tests + valid controls for every Phase 1 Recheck 1 finding.

Covers all 4 open P0s, all 8 P1 residuals, and P2 dossier budget (CPU-only, zero GPU calls).
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from cuda_xray.analyzer import analyze_file, parse_sass
from cuda_xray.capture import capture_from_command, capture_from_nsys_csv, replay_capture
from cuda_xray.chip_profiles import build_chip_info, compute_occupancy
from cuda_xray.diff_tester import (
    _canonical_digest,
    build_canonical_spec_manifest,
    ensure_aligned_and_odd_cases,
    is_warp_aligned_shape,
    pack_elements,
    run_diff_test,
    verify_diff_receipt,
)
from cuda_xray.dossier import build_dossier, load_world_model, record_attempt
from cuda_xray.pick import read_pick, run_pick
from cuda_xray.profiler import parse_ncu_csv, parse_nsys_timeline, run_profile
from cuda_xray.toolchain import discover_cuda_tool

TC_120A = {
    "cuda_version": "13.1.115",
    "sm_arch": "sm_120a",
    "cxx_id": "GNU",
    "cxx_version": "15.2.0",
    "flags": ["-O3"],
}


def _write_affirmative_runner(path: Path, *, cand_us: float = 80.0) -> Path:
    path.write_text(
        f"""import json, os, struct, sys
from pathlib import Path

mode = sys.argv[1]
var = sys.argv[2]
if mode == "diff":
    n = int(sys.argv[3])
    in_a = Path(sys.argv[4])
    in_b = Path(sys.argv[5])
    out_f = Path(sys.argv[6])
    cbytes = int(sys.argv[7])
    bad = os.environ.get("BAD_MODE", "")
    a = in_a.read_bytes()
    b = in_b.read_bytes()
    g = bytearray(out_f.read_bytes())
    payload = bytearray(a)
    if bad == "residue2" and var == "B" and (n % 4) == 2:
        # Corrupt the final element on residue-2 lengths only
        payload[-4:] = struct.pack("<f", 9999.0)
    elif bad == "near" and var == "B":
        v0 = struct.unpack("<f", payload[:4])[0]
        payload[:4] = struct.pack("<f", v0 + 1e-4)
    g[cbytes : cbytes + len(payload)] = payload
    out_f.write_bytes(bytes(g))
    if bad == "silent":
        sys.exit(0)
    rec = {{
        "ok": True,
        "mode": "bench" if bad == "wrong_mode" else "diff",
        "variant": var,
        "sm_arch": "sm_86" if bad == "wrong_sm" else "sm_120",
        "device": "other-gpu" if bad == "wrong_dev" else "lab",
        "device_index": 0,
        "device_uuid": "GPU-1ab00000-0000-0000-0000-000000000000",
        "dtype": "i32" if bad == "wrong_dtype" else "f32",
        "output_elements": 1 if bad == "wrong_count" else n,
        "output_bytes": len(payload),
        "canary_bytes": cbytes,
        "inputs_immutable": False if bad == "bad_immut" else True,
    }}
    print(json.dumps(rec))
elif mode == "bench":
    import time
    n = int(sys.argv[3])
    mib = int(sys.argv[4])
    warm = int(sys.argv[5])
    slot = sys.argv[6]
    med = 100.0 if var == "A" else {cand_us}
    t0 = time.time()
    time.sleep(0.002)
    t1 = time.time()
    uid = "GPU-1ab00000-0000-0000-0000-000000000000"
    print(json.dumps({{
        "ok": True,
        "mode": "bench",
        "variant": var,
        "sm_arch": "sm_120",
        "device": "lab",
        "device_index": 0,
        "device_uuid": uid,
        "dtype": "f32",
        "n": n,
        "output_elements": n,
        "slot": slot,
        "warmup": warm,
        "iters": 3,
        "run_nonce": os.environ.get("CUDA_XRAY_RUN_NONCE", ""),
        "measurement_start_s": t0,
        "measurement_end_s": t1,
        "timestamp": t1,
        "median_us": med,
        "raw_samples_us": [med, med, med],
        "l2_cache_bytes": 96 << 20,
        "l2_flushed_bytes": mib << 20,
        "telemetry_device_uuid": uid,
        "telemetry_sample_intervals_s": [[t0 + (t1 - t0) * 0.25, t0 + (t1 - t0) * 0.75]],
        "telemetry_timestamps_s": [(t0 + t1) / 2.0],
        "clock_sm_mhz": 2100.0,
        "power_w": 300.0,
        "temp_c": 55.0,
    }}))
""",
        encoding="utf-8",
    )
    return path


def _make_recheck_spec(tmp: Path, runner_p: Path, *, bench_script_tok: str | None = None, n: int = 4096) -> dict:
    btok = bench_script_tok or str(runner_p)
    return {
        "id": "target",
        "device": {"sm_arch": "sm_120a", "name": "lab", "l2_cache_mib": 96.0},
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
                "binary": str(runner_p),
                "function_name": k,
                "diff_cmd": [sys.executable, str(runner_p), "diff", "{variant}", "{N}", "{input_a}", "{input_b}", "{output_file}", "{canary_bytes}"],
                "bench_cmd": [sys.executable, btok, "bench", "{variant}", "{N}", "{l2_flush_mib}", "{warmup}", "{slot}"],
            }
            for k in ("A", "B")
        ],
    }


def _good_bench_slot(v: dict, slot: str, warm: bool, mib: int, *, n: int = 4096) -> dict:
    med = 100.0 if v["label"] == "A" else 80.0
    t0 = time.time()
    time.sleep(0.001)
    t1 = time.time()
    ta = t0 + (t1 - t0) * 0.25
    tb = t0 + (t1 - t0) * 0.75
    uid = "GPU-1ab00000-0000-0000-0000-000000000000"
    return {
        "ok": True,
        "mode": "bench",
        "variant": v["label"],
        "sm_arch": "sm_120",
        "device": "lab",
        "device_index": 0,
        "device_uuid": uid,
        "dtype": "f32",
        "n": n,
        "output_elements": n,
        "slot": slot,
        "warmup": 2,
        "iters": 3,
        "run_nonce": os.environ.get("CUDA_XRAY_RUN_NONCE", ""),
        "measurement_start_s": t0,
        "measurement_end_s": t1,
        "timestamp": t1,
        "median_us": med,
        "raw_samples_us": [med, med, med],
        "l2_cache_bytes": 96 << 20,
        "l2_flushed_bytes": mib << 20,
        "telemetry_device_uuid": uid,
        "telemetry_sample_intervals_s": [[ta, tb]],
        "telemetry_timestamps_s": [tb],
        "clock_sm_mhz": 2100.0,
        "power_w": 300.0,
        "temp_c": 55.0,
    }


class TestRecheck1_P0_1_ExpandedAdapterReceiptStaleness(unittest.TestCase):
    """P0-1: Expanded placeholder runner scripts must be hashed; edits/deletions/variable execs fail with 0 timing calls & 0 cache writes."""

    def test_expanded_adapter_control_edit_delete_and_dynamic_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_affirmative_runner(tmp / "runner.py")
            adapter = _write_affirmative_runner(tmp / "adapter-4096.py", cand_us=80.0)
            spec = _make_recheck_spec(tmp, runner, bench_script_tok=str(tmp / "adapter-{N}.py"))

            # Valid control: expanded adapter hashed, diff-test & pick pass and persist cache
            receipt = run_diff_test(spec)
            self.assertTrue(receipt["ok"], receipt)
            self.assertTrue(receipt["eligible_for_pick"])
            ok_v, errs_v = verify_diff_receipt(receipt, spec=spec)
            self.assertTrue(ok_v, errs_v)

            cache_ok = tmp / "ok_cache.json"
            picked_ok = run_pick(spec, diff_receipt=receipt, rounds=2, warmup=2, l2_flush_mib=160, cache_path=cache_ok)
            self.assertTrue(picked_ok["ok"], picked_ok)
            self.assertEqual(picked_ok["winner_label"], "B")
            self.assertTrue(cache_ok.is_file())

            # Adversarial 1: edit expanded adapter-4096.py (80 -> 65 us) after diff-test -> MUST reject before timing!
            adapter.write_text(adapter.read_text(encoding="utf-8").replace("80.0", "65.0"), encoding="utf-8")
            ok_ed, _ = verify_diff_receipt(receipt, spec=spec)
            self.assertFalse(ok_ed)
            calls: list[str] = []
            cache_bad = tmp / "bad_edit_cache.json"
            r_ed = run_pick(
                spec, diff_receipt=receipt, rounds=2, warmup=2, l2_flush_mib=160, cache_path=cache_bad,
                bench_fn=lambda v, s, w, m: (calls.append(s), _good_bench_slot(v, s, w, m))[1],
            )
            self.assertFalse(r_ed["ok"])
            self.assertEqual(r_ed["status"], "REFUSED_DIFF_TEST")
            self.assertEqual(calls, [])
            self.assertFalse(cache_bad.exists())

            # Adversarial 2: delete expanded adapter-4096.py -> MUST reject before timing!
            adapter.unlink()
            ok_del, _ = verify_diff_receipt(receipt, spec=spec)
            self.assertFalse(ok_del)
            cache_del = tmp / "bad_del_cache.json"
            r_del = run_pick(
                spec, diff_receipt=receipt, rounds=2, warmup=2, l2_flush_mib=160, cache_path=cache_del,
                bench_fn=lambda v, s, w, m: (calls.append(s), _good_bench_slot(v, s, w, m))[1],
            )
            self.assertFalse(r_del["ok"])
            self.assertEqual(r_del["status"], "REFUSED_DIFF_TEST")
            self.assertEqual(calls, [])
            self.assertFalse(cache_del.exists())

            # Adversarial 3: dynamic/unresolved variable executable path adapter-{slot}.py -> rejected up front!
            spec_dyn = _make_recheck_spec(tmp, runner, bench_script_tok=str(tmp / "adapter-{slot}.py"))
            with self.assertRaises(ValueError):
                build_canonical_spec_manifest(spec_dyn)


class TestRecheck1_P0_2_TailsAlignmentAndAffirmativeDiff(unittest.TestCase):
    """P0-2: Every missing residue per relevant dim, real warp alignment, affirmative diff runner receipts, wide runner math."""

    def test_tails_alignment_metadata_and_gemm_per_dim_coverage(self) -> None:
        # N=37 (residue 1) must generate warp-aligned 64 AND missing residues 2 & 3!
        c37 = ensure_aligned_and_odd_cases(None, {"N": 37})
        ns37 = [c["shape"]["N"] for c in c37]
        self.assertIn(37, ns37)
        self.assertTrue(any(n >= 32 and n % 32 == 0 for n in ns37))
        self.assertEqual({n % 4 for n in ns37 if n % 32 != 0}, {1, 2, 3})

        # N=36 must NOT count as warp-aligned!
        self.assertFalse(is_warp_aligned_shape({"N": 36}))
        c36 = ensure_aligned_and_odd_cases(None, {"N": 36})
        ns36 = [c["shape"]["N"] for c in c36]
        self.assertTrue(any(n >= 32 and n % 32 == 0 for n in ns36))
        self.assertEqual({n % 4 for n in ns36 if n % 4 != 0}, {1, 2, 3})

        # batch=1 metadata must NOT suppress vector tails on N=128!
        c_meta = ensure_aligned_and_odd_cases(None, {"N": 128, "batch": 1})
        ns_meta = [c["shape"]["N"] for c in c_meta]
        self.assertEqual({n % 4 for n in ns_meta if n % 4 != 0}, {1, 2, 3})

        # GEMM {M: 64, N: 128, K: 64} gets per-dimension isolated tails across residues 1,2,3 + combined!
        c_gemm = ensure_aligned_and_odd_cases(None, {"M": 64, "N": 128, "K": 64})
        for dim in ("M", "N", "K"):
            iso_res = {
                c["shape"][dim] % 4
                for c in c_gemm
                if c["shape"][dim] % 32 != 0
                and all(c["shape"][o] % 32 == 0 for o in ("M", "N", "K") if o != dim)
            }
            self.assertEqual(iso_res, {1, 2, 3}, f"Missing isolated residues for {dim}: {c_gemm}")

    def test_residue2_defect_caught_on_n37_and_silent_or_lying_diff_runners_rejected(self) -> None:
        import os
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_affirmative_runner(tmp / "runner.py")
            spec37 = _make_recheck_spec(tmp, runner, n=37)
            old_bad = os.environ.get("BAD_MODE")
            try:
                # Residue-2 defect MUST fail even when base_shape is N=37!
                os.environ["BAD_MODE"] = "residue2"
                r_res2 = run_diff_test(spec37)
                self.assertFalse(r_res2["ok"])
                self.assertFalse(r_res2["eligible_for_pick"])

                # Silent runner and lying metadata runners MUST ALL fail!
                spec4096 = _make_recheck_spec(tmp, runner, n=4096)
                for bad in ("silent", "wrong_sm", "wrong_dev", "wrong_count", "wrong_mode", "wrong_dtype", "bad_immut"):
                    os.environ["BAD_MODE"] = bad
                    r = run_diff_test(spec4096)
                    self.assertFalse(r["ok"], f"BAD_MODE={bad} should have failed!")
                    self.assertFalse(r["eligible_for_pick"])

                # Valid control passes!
                os.environ["BAD_MODE"] = ""
                r_ok = run_diff_test(spec37)
                self.assertTrue(r_ok["ok"], r_ok)
                self.assertTrue(r_ok["eligible_for_pick"])
            finally:
                if old_bad is None:
                    os.environ.pop("BAD_MODE", None)
                else:
                    os.environ["BAD_MODE"] = old_bad


class TestRecheck1_P0_3_TimingValidityAndUnroundedDrift(unittest.TestCase):
    """P0-3: Require full normalized slot identity, consistent measured L2, freshness, warmup, valid raw samples, unrounded drift."""

    def test_omitted_identity_stale_slot_late_l2_and_unrounded_temp_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_affirmative_runner(tmp / "runner.py")
            spec = _make_recheck_spec(tmp, runner)
            receipt = run_diff_test(spec)
            self.assertTrue(receipt["ok"])

            # Valid control
            r_ctrl = run_pick(spec, diff_receipt=receipt, rounds=2, warmup=2, l2_flush_mib=160, write_cache=False, bench_fn=_good_bench_slot)
            self.assertTrue(r_ctrl["ok"], r_ctrl)
            self.assertTrue(r_ctrl["cold_l2_verified"])
            self.assertEqual(r_ctrl["actual_l2_bytes_observed"], 96 << 20)

            # Omitted required fields -> MUST fail with cold_l2_verified=False!
            for drop_key in ("sm_arch", "device", "variant", "n", "l2_cache_bytes", "warmup", "power_w"):
                def _drop(v, s, w, m, _k=drop_key):
                    d = _good_bench_slot(v, s, w, m)
                    if not w:
                        d.pop(_k)
                    return d

                cache = tmp / f"cache_drop_{drop_key}.json"
                r = run_pick(spec, diff_receipt=receipt, rounds=2, warmup=2, l2_flush_mib=160, cache_path=cache, bench_fn=_drop)
                self.assertFalse(r["ok"], f"Dropping {drop_key} should fail!")
                self.assertFalse(cache.exists())
                if drop_key == "l2_cache_bytes":
                    self.assertFalse(r.get("cold_l2_verified"))

            # Adversarial slot corruptions: uppercase N=123, stale slot, zero warmup, bad raw_samples, late L2 jump, 85.004 C!
            muts = {
                "upper_N": lambda d, s: d.update(N=123),
                "stale_slot": lambda d, s: d.update(slot="cached"),
                "zero_ts": lambda d, s: d.update(timestamp=0),
                "zero_warmup": lambda d, s: d.update(warmup=0),
                "neg_samples": lambda d, s: d.update(raw_samples_us=[-5.0, 0.0]),
                "bad_med_samples": lambda d, s: d.update(raw_samples_us=[50.0, 50.0, 50.0]),
                "late_l2": lambda d, s: d.update(l2_cache_bytes=256 << 20, l2_flushed_bytes=320 << 20) if s.startswith("r1") else None,
                "temp_85_004": lambda d, s: d.update(temp_c=85.004),
            }
            for name, fn in muts.items():
                def _b(v, s, w, m, _fn=fn):
                    d = _good_bench_slot(v, s, w, m)
                    if not w:
                        _fn(d, s)
                    return d

                cache = tmp / f"cache_{name}.json"
                r = run_pick(spec, diff_receipt=receipt, rounds=2, warmup=2, l2_flush_mib=160, cache_path=cache, bench_fn=_b)
                self.assertFalse(r["ok"], f"Mutation {name} should fail: {r}")
                self.assertFalse(cache.exists())


class TestRecheck1_P0_4_DossierHistoryUnroundedAndValidEvidence(unittest.TestCase):
    """P0-4: Persist fresh world-model, validate enums/targets, reject failed/partial/unnamed profiles, unrounded thresholds."""

    def test_world_model_persistence_validation_and_profile_gating(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Fresh world-model path MUST persist to disk!
            fresh_wm = tmp / "fresh_wm.json"
            prof_b40 = {"ok": True, "kernel_metrics": {"ok": True, "kernels": [{"kernel": "B", "sol_bw_pct": 40.0}]}}
            d_fresh = build_dossier(kernel_name="B", profile=prof_b40, world_model_path=fresh_wm)
            self.assertTrue(d_fresh["ok"])
            self.assertTrue(fresh_wm.is_file())

            # Stale canonical_target, malformed status ('FAIL '), malformed kind ('structuraI') -> BLOCK_INVALID_WORLD_MODEL!
            wm = tmp / "hist.json"
            record_attempt(wm, target="B", attempt_id="a1", kind="structural", hypothesis="h1", status="FAIL")
            record_attempt(wm, target="B", attempt_id="a2", kind="structural", hypothesis="h2", status="FAIL")
            for k, bad_v in (("canonical_target", "A"), ("status", "FAIL "), ("kind", "structuraI")):
                obj = load_world_model(wm)
                obj["attempts"][0][k] = bad_v
                m = tmp / f"mal_{k}.json"
                m.write_text(json.dumps(obj), encoding="utf-8")
                d_bad = build_dossier(kernel_name="B", sol_bw_pct=15.0, world_model_path=m)
                self.assertFalse(d_bad["ok"], f"Malformed {k}={bad_v!r} must block!")
                self.assertEqual(d_bad["gate"]["status"], "BLOCK_INVALID_WORLD_MODEL")

            # Failed ncu (rc=2) with partial CSV + even succeeding fallback MUST NOT leak stale 30% SOL into dossier!
            hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,B,sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n"
            for fb in (None, ["fb"]):
                def _runner(cmd, _hdr=hdr):
                    if cmd[0] == "fb":
                        return 0, json.dumps({"ok": True, "median_us": 18.0}), ""
                    return 2, _hdr, "ERR_NVGPUCTRPERM" if fb else "error"

                prof = run_profile(cmd=["dummy"], runner=_runner, nsys_path="/nonexistent", fallback_cmd=fb)
                d_p = build_dossier(kernel_name="B", profile=prof, world_model_path=fresh_wm)
                self.assertFalse(d_p["ok"], f"Stale/failed profile (fb={fb}) must not authorize dossier!")

            # Unnamed summary dict must NOT authorize!
            d_un = build_dossier(kernel_name="B", profile={"ok": True, "kernel_metrics": {"sol_compute_pct": 30.0}}, world_model_path=fresh_wm)
            self.assertFalse(d_un["ok"])

            # Unrounded SOL 85.004% and unrounded exclusive share 1.999% MUST block!
            ncu_85004 = parse_ncu_csv(
                "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
                "0,B,sm__throughput.avg.pct_of_peak_sustained_elapsed,%,85.004\n"
            )
            self.assertAlmostEqual(ncu_85004["sol_compute_pct"], 85.004, places=5)
            d_85 = build_dossier(kernel_name="B", profile={"ok": True, "kernel_metrics": ncu_85004}, world_model_path=fresh_wm)
            self.assertFalse(d_85["ok"])

            tl_1999 = parse_nsys_timeline("Start (ns),Duration (ns),Name\n0,1999,B\n1999,98001,A\n")
            d_199 = build_dossier(kernel_name="B", profile={"ok": True, "timeline": tl_1999}, world_model_path=fresh_wm)
            self.assertFalse(d_199["ok"])


class TestRecheck1_P1_1_BitwiseDefaultAndDualPoisonValidation(unittest.TestCase):
    """P1-1: Bitwise equality required for pick selection; full validation of alternate integer poison rerun."""

    def test_positive_tol_alone_cannot_authorize_pick_and_dual_poison_validates_all(self) -> None:
        import os
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_affirmative_runner(tmp / "runner.py")
            spec = _make_recheck_spec(tmp, runner)
            spec["atol"] = 0.001  # Positive tolerance alone MUST NOT downgrade explicit bit_exact selection!
            old_bad = os.environ.get("BAD_MODE")
            try:
                os.environ["BAD_MODE"] = "near"
                rc_bit = run_diff_test(dict(spec, parity_mode="bit_exact"))
                self.assertFalse(rc_bit["ok"])
                self.assertFalse(rc_bit["eligible_for_pick"])

                # Even with explicit legacy parity_mode="tolerance", unequal outputs remain ineligible for pick without allow_tolerance_parity!
                spec_tol = dict(spec, parity_mode="tolerance")
                rc_tol = run_diff_test(spec_tol)
                self.assertTrue(rc_tol["ok"])
                self.assertFalse(rc_tol["all_bitwise_equal"])
                self.assertFalse(rc_tol["eligible_for_pick"])
                p_res = run_pick(spec_tol, diff_receipt=rc_tol, write_cache=False, bench_fn=_good_bench_slot)
                self.assertFalse(p_res["ok"])
                self.assertEqual(p_res["status"], "REFUSED_DIFF_TEST")
            finally:
                if old_bad is None:
                    os.environ.pop("BAD_MODE", None)
                else:
                    os.environ["BAD_MODE"] = old_bad

            # Dual poison rerun validation for u8 0xA5 outputs
            spec_u8 = _make_recheck_spec(tmp, runner, n=32)
            spec_u8["device"]["device_index"] = 0
            spec_u8["device"]["device_uuid"] = "GPU-1ab00000-0000-0000-0000-000000000000"
            spec_u8["output_dtype"] = "u8"
            for inp in spec_u8["inputs"]:
                inp["dtype"] = "u8"

            for mode, expect_ok in (("ok", True), ("corrupt", False), ("missing", False), ("different", False), ("unwritten", False)):
                def _dual(v, sh, ins, g, c, n, _m=mode):
                    alt = g[c] == 0x5A and v["label"] == "B"
                    aft = ({"a": b"bad", "b": ins["b"]} if _m == "corrupt" else None if _m == "missing" else ins) if alt else ins
                    res_b = b"\x08" if (alt and _m == "different") else b"\xa5"
                    out_buf = g if _m == "unwritten" else g[:c] + res_b * n + g[-c:]
                    return True, out_buf, aft, ""

                rc_u8 = run_diff_test(spec_u8, exec_fn=_dual)
                self.assertEqual(rc_u8["ok"], expect_ok, f"dual poison mode={mode}: {rc_u8}")
                self.assertEqual(rc_u8["eligible_for_pick"], expect_ok)


class TestRecheck1_P1_2_P1_3_OccupancyElfBarriersAndAnalyzer(unittest.TestCase):
    """P1-2 & P1-3: Zero-thread rejection, ELF EIATTR_NUM_BARRIERS on sparse barrier IDs, sidecar agreement, TMA control & FP4 scale separation."""

    def test_zero_threads_elf_barriers_sidecars_and_sass_separation(self) -> None:
        # P1-2: block_threads=0 MUST be invalid_launch!
        occ0 = compute_occupancy("sm_120", registers=32, block_threads=0)
        self.assertFalse(occ0["valid_launch"])
        self.assertEqual(occ0["active_blocks_per_sm"], 0)

        # P1-3 SASS: UTMACMDFLUSH -> tma_control_count (not tma_count); OMMA...E2M1...UE4M3 -> nvfp4_ops=1, fp8_ops=0!
        sass_sample = (
            "code for sm_120a\n"
            "  Function : k_tma_fp4\n"
            "  /*0000*/ UTMALDG.1D [R2], [UR4] ;\n"
            "  /*0010*/ UTMACMDFLUSH ;\n"
            "  /*0020*/ OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X R4, R4, R8, RZ, R0, R11, URZ ;\n"
            "  /*0030*/ BAR.SYNC.DEFER_BLOCKING 0x3 ;\n"
            "  /*0040*/ EXIT ;\n"
        )
        _, parsed = parse_sass(sass_sample)
        st = parsed["k_tma_fp4"]
        self.assertEqual(st["tma_count"], 1)
        self.assertEqual(st["tma_control_count"], 1)
        self.assertEqual(st["nvfp4_ops"], 1)
        self.assertEqual(st["fp8_ops"], 0)
        self.assertEqual(st["allocated_barriers_est"], 4)

        # Real ptxas + cuobjdump ELF EIATTR_NUM_BARRIERS check on sparse `bar.sync 3;` (64 threads sm_120 -> 6 blocks/SM!)
        ptxas = discover_cuda_tool("ptxas")
        if ptxas:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                ptx_p = tmp / "highest.ptx"
                ptx_p.write_text(
                    ".version 9.1\n.target sm_120\n.address_size 64\n"
                    ".visible .entry b() {\nbar.sync 3;\nret;\n}\n",
                    encoding="utf-8",
                )
                cubin_p = tmp / "highest.cubin"
                p = subprocess.run([ptxas, "-v", "-arch=sm_120", str(ptx_p), "-o", str(cubin_p)], capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)

                res_cubin = analyze_file(cubin_p, arch="sm_120", block_threads=64)
                self.assertTrue(res_cubin["ok"], res_cubin)
                k = res_cubin["kernels"][0]
                self.assertEqual(k["barriers_elf"], 4)
                self.assertEqual(k["effective_barriers_for_occupancy"], 4)
                self.assertEqual(k["occupancy"]["active_blocks_per_sm"], 6)

                # Sidecar cannot rescue corrupt cubin!
                bad_cubin = tmp / "bad.cubin"
                bad_cubin.write_bytes(b"NOT_AN_ELF")
                log_good = tmp / "good.log"
                log_good.write_text(p.stderr, encoding="utf-8")
                res_bad = analyze_file(bad_cubin, arch="sm_120", ptxas_log=log_good)
                self.assertFalse(res_bad["ok"])

                # Mismatched ptxas log (wrong arch OR wrong regs OR phantom kernel) MUST fail!
                log_wrong_arch = tmp / "wrong_arch.log"
                log_wrong_arch.write_text(
                    "ptxas info : Compiling entry function 'b' for 'sm_86'\n"
                    "ptxas info : Used 4 registers, used 4 barriers\n",
                    encoding="utf-8",
                )
                self.assertFalse(analyze_file(cubin_p, arch="sm_120", ptxas_log=log_wrong_arch)["ok"])

                log_wrong_regs = tmp / "wrong_regs.log"
                log_wrong_regs.write_text(
                    "ptxas info : Compiling entry function 'b' for 'sm_120'\n"
                    "ptxas info : Used 32 registers, used 4 barriers\n",
                    encoding="utf-8",
                )
                self.assertFalse(analyze_file(cubin_p, arch="sm_120", ptxas_log=log_wrong_regs)["ok"])

                log_phantom = tmp / "phantom.log"
                log_phantom.write_text(
                    "ptxas info : Compiling entry function 'phantom_k' for 'sm_120'\n"
                    "ptxas info : Used 16 registers, used 0 barriers\n",
                    encoding="utf-8",
                )
                self.assertFalse(analyze_file(cubin_p, arch="sm_120", ptxas_log=log_phantom)["ok"])


class TestRecheck1_P1_4_P1_5_ComputeSplitDramAndSystemsMultiDevice(unittest.TestCase):
    """P1-4 & P1-5: Split DRAM read-only stays incomplete, per-kernel missing_metrics, Graph ID header, summary & multi-device gating."""

    def test_split_dram_per_kernel_missing_and_multidevice_summary_gating(self) -> None:
        # P1-4: Read-only DRAM counter without write -> dram_bytes is None & missing_metrics notes dram_bytes_write!
        ncu_ro = parse_ncu_csv(
            "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
            "0,k1,sm__throughput.avg.pct_of_peak_sustained_elapsed,%,40.0\n"
            "0,k1,dram__bytes_read.sum,byte,2048\n"
            "1,k2,dram__throughput.avg.pct_of_peak_sustained_elapsed,%,50.0\n"
        )
        self.assertTrue(ncu_ro["ok"])
        k1 = ncu_ro["kernels"][0]
        k2 = ncu_ro["kernels"][1]
        self.assertIsNone(k1["dram_bytes"])
        self.assertEqual(k1["dram_read_bytes"], 2048.0)
        self.assertIn("dram_bytes", k1["missing_metrics"])
        self.assertIn("dram_bytes_write", k1["missing_metrics"])
        # Per-kernel missing_metrics differs cleanly between k1 and k2
        self.assertIn("sol_bw_pct", k1["missing_metrics"])
        self.assertNotIn("sol_bw_pct", k2["missing_metrics"])
        self.assertIn("sol_compute_pct", k2["missing_metrics"])

        # P1-5: Summary CSV and multi-device trace do NOT establish application E2E share; Graph ID header recognized!
        tl_sum = parse_nsys_timeline("Time (%),Total Time (ns),Instances,Name\n100,9000,1,B\n")
        self.assertFalse(tl_sum["application_e2e_established"])
        self.assertIsNone(tl_sum["top_kernels"][0]["exclusive_share_pct"])

        tl_multi = parse_nsys_timeline(
            "Start (ns),Duration (ns),Device,Name,Graph ID\n"
            "0,100000,0,A,1\n"
            "1000,3000,0,B,0\n"
            "1000,3000,1,C,0\n"
            "20000,5000,0,[CUDA memcpy HtoD],0\n"
        )
        self.assertTrue(tl_multi["multi_device"])
        self.assertFalse(tl_multi["application_e2e_established"])
        self.assertTrue(tl_multi["cuda_graphs"]["available"])
        self.assertTrue(tl_multi["cuda_graphs"]["uses_cuda_graphs"])
        self.assertIsNone(tl_multi["top_kernels"][0]["exclusive_share_pct"])

        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            self.assertFalse(build_dossier(kernel_name="B", profile={"ok": True, "timeline": tl_sum}, world_model_path=wm)["ok"])
            self.assertFalse(build_dossier(kernel_name="A", profile={"ok": True, "timeline": tl_multi}, world_model_path=wm)["ok"])


class TestRecheck1_P1_6_7_8_P2_CaptureCacheLiveAndBudget(unittest.TestCase):
    """P1-6, P1-7, P1-8, P2: Capture isolation/replay/SMEM units, cache manifest & corruption, live validation, dossier budget."""

    def test_capture_isolation_replay_identity_and_nsys_smem_units(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            reused = tmp / "reuse.jsonl"
            reused.write_text('{"kernel":"old_k","grid":[1,1,1],"block":[64,1,1],"shapes":{"M":64}}\n', encoding="utf-8")

            # Reusing path with /bin/true MUST NOT credit old_k!
            cap_empty = capture_from_command(["/bin/true"], capture_jsonl_path=reused)
            self.assertFalse(cap_empty["ok"])
            self.assertEqual(cap_empty["total_launches"], 0)

            # Real nsys CSV: StcSMem (MB)=0.001, DymSMem (MB)=0.000 -> 1000 B static, 0 B dynamic launch SMEM (not 1049 B!)
            nsys_f = tmp / "tr.csv"
            nsys_f.write_text(
                "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,StcSMem (MB),DymSMem (MB),SrcMemKd,DstMemKd,Device,Strm,Name\n"
                "0,100000,1,1,1,256,1,1,0.001,0.000,,,offline (0),1,foo\n",
                encoding="utf-8",
            )
            cap_ns = capture_from_nsys_csv(nsys_f)
            self.assertTrue(cap_ns["ok"])
            e0 = cap_ns["entries"][0]
            self.assertEqual(e0["shared_mem_bytes"], 0)
            self.assertEqual(e0["dynamic_shared_mem_bytes"], 0)
            self.assertEqual(e0["static_shared_mem_bytes"], 1000)

            # Replay rejects wrong-kernel JSON, missing-kernel JSON, and kernel-only JSON; accepts matching shape_id!
            r_wrong = replay_capture(cap_ns, replay_cmd_template=["echo", '{"ok":true,"kernel":"wrong"}'])
            self.assertFalse(r_wrong["ok"])
            self.assertFalse(r_wrong["verified"])
            r_nok = replay_capture(cap_ns, replay_cmd_template=["echo", '{"ok":true}'])
            self.assertFalse(r_nok["ok"])
            r_ok = replay_capture(cap_ns, replay_cmd_template=["echo", '{"ok":true,"kernel":"{kernel}","shape_id":"{shape_id}"}'])
            self.assertTrue(r_ok["ok"])
            self.assertTrue(r_ok["verified"])

    def test_cache_manifest_binding_corrupted_entries_and_toolchain_target_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = _write_affirmative_runner(tmp / "runner.py")
            spec = _make_recheck_spec(tmp, runner)
            rc = run_diff_test(spec)
            cache = tmp / "pick.json"
            picked = run_pick(spec, diff_receipt=rc, rounds=2, warmup=2, l2_flush_mib=160, cache_path=cache, bench_fn=_good_bench_slot)
            self.assertTrue(picked["ok"])

            # Valid read_pick requires manifest_sha256 (or spec)
            self.assertIsNone(
                read_pick(
                    spec_id="target", sm_arch="sm_120a",
                    workload_digest=picked["workload_digest"],
                    expected_winner_sha256=picked["winner_binary_sha256"],
                    cache_path=cache,
                )
            )
            hit = read_pick(
                spec_id="target", sm_arch="sm_120a",
                workload_digest=picked["workload_digest"],
                expected_winner_sha256=picked["winner_binary_sha256"],
                manifest_sha256=picked["manifest_sha256"],
                cache_path=cache,
            )
            self.assertIsNotNone(hit)
            self.assertEqual(hit["winner_label"], "B")

            # Mutating device, flags, or function_name -> cache miss!
            for kind in ("device", "flags", "function"):
                ss = copy.deepcopy(spec)
                if kind == "device":
                    ss["device"]["name"] = "other"
                elif kind == "flags":
                    ss["toolchain"]["flags"] = ["-G"]
                else:
                    ss["variants"][1]["function_name"] = "another"
                m_new = _canonical_digest(build_canonical_spec_manifest(ss))
                self.assertIsNone(
                    read_pick(
                        spec_id="target", sm_arch="sm_120a",
                        workload_digest=picked["workload_digest"],
                        expected_winner_sha256=picked["winner_binary_sha256"],
                        manifest_sha256=m_new,
                        cache_path=cache,
                    )
                )

            # Corrupted embedded sm_arch / spec_id / winner_label -> rejected!
            raw = json.loads(cache.read_text(encoding="utf-8"))
            entry = next(iter(raw["by_sm"]["sm_120a"].values()))
            entry.update(sm_arch="sm_86", spec_id="wrong", winner_label="never_tested")
            cache.write_text(json.dumps(raw), encoding="utf-8")
            self.assertIsNone(
                read_pick(
                    spec_id="target", sm_arch="sm_120a",
                    workload_digest=picked["workload_digest"],
                    expected_winner_sha256=picked["winner_binary_sha256"],
                    manifest_sha256=picked["manifest_sha256"],
                    cache_path=cache,
                )
            )

            # Missing toolchain OR cross-SM toolchain (sm_86 for sm_120a) -> REFUSED_TOOLCHAIN_MISMATCH!
            spec_notc = copy.deepcopy(spec)
            del spec_notc["toolchain"]
            rc_notc = run_diff_test(spec_notc)
            self.assertEqual(run_pick(spec_notc, diff_receipt=rc_notc, write_cache=False, bench_fn=_good_bench_slot)["status"], "REFUSED_TOOLCHAIN_MISMATCH")

            spec_xsm = copy.deepcopy(spec)
            spec_xsm["toolchain"]["sm_arch"] = "sm_86"
            rc_xsm = run_diff_test(spec_xsm)
            # Pre-exec compatibility now blocks cross-SM toolchain before any diff runner executes
            self.assertFalse(rc_xsm["ok"])
            self.assertTrue(rc_xsm.get("pre_exec_blocked"))
            self.assertEqual(run_pick(spec_xsm, diff_receipt=rc_xsm, write_cache=False, bench_fn=_good_bench_slot)["status"], "REFUSED_DIFF_TEST")
            # Defense-in-depth: even if a synthetically re-signed passing diff_receipt were supplied, run_pick still refuses cross-SM toolchain
            from cuda_xray.diff_tester import compute_receipt_sha256
            rc_xsm_forged = copy.deepcopy(rc_notc)
            rc_xsm_forged["manifest_sha256"] = rc_xsm["manifest_sha256"]
            rc_xsm_forged["canonical_manifest"] = rc_xsm["canonical_manifest"]
            rc_xsm_forged["workload_digest"] = rc_xsm["workload_digest"]
            sig = compute_receipt_sha256(rc_xsm_forged)
            rc_xsm_forged["receipt_sha256"] = sig
            rc_xsm_forged["receipt_digest"] = sig
            self.assertEqual(run_pick(spec_xsm, diff_receipt=rc_xsm_forged, write_cache=False, bench_fn=_good_bench_slot)["status"], "REFUSED_TOOLCHAIN_MISMATCH")

    def test_live_empty_device_rejected_and_dossier_preserves_all_sections_under_unicode_flood(self) -> None:
        # P1-8: Empty device object [{}] MUST NOT report available=True!
        bad_live = build_chip_info(
            chip="rtx_3090", live=True, nvidia_smi_path="/nonexistent",
            cuda_query_cmd=["/fake/runner", "--device-info"],
            runner=lambda cmd: (0, json.dumps({"ok": True, "devices": [{}]}), ""),
        )
        self.assertFalse(bad_live["live_query"]["cuda_query"]["available"])

        # Target mismatch in live query flagged explicitly
        mismatch_live = build_chip_info(
            chip="rtx_5090", live=True, nvidia_smi_path="/nonexistent",
            cuda_query_cmd=["/fake/runner", "--device-info"],
            runner=lambda cmd: (0, json.dumps({"ok": True, "devices": [{"index": 0, "name": "RTX 3090", "sm_arch": "sm_86", "l2_cache_bytes": 6291456}]}), ""),
        )
        self.assertTrue(mismatch_live["live_query"]["cuda_query"]["available"])
        self.assertFalse(mismatch_live["live_query"]["target_consistency"]["consistent"])

        # P2: 20,000-emoji hypothesis AND tight max_bytes=1024 MUST preserve ALL 5 section headers!
        with tempfile.TemporaryDirectory() as td:
            wm = Path(td) / "wm.json"
            for opts in ({"hypothesis": "\U0001f4bb" * 20000, "max_bytes": 50000}, {"hypothesis": "x", "max_bytes": 1024}):
                d = build_dossier(kernel_name="B", sol_bw_pct=15.0, world_model_path=wm, **opts)
                self.assertLessEqual(d["dossier_bytes"], min(opts["max_bytes"], 14999))
                self.assertEqual(d["dossier_bytes"], len(d["markdown"].encode("utf-8")))
                headers = [ln for ln in d["markdown"].splitlines() if ln.startswith("## ")]
                self.assertEqual(len(headers), 5, f"Missing sections for {opts}: {headers}")


if __name__ == "__main__":
    unittest.main()
