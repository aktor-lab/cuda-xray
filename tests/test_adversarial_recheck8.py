"""Permanent adversarial regression tests for adversarial recheck #8 findings (a840665a).

Covers paired positive and negative controls for every finding at its common source:
  - P0-1 (`bound.log`): Alias linked to a shortened head (`one::foo`, `foo<float>`) reconciles across
          head, alias, AND exact full signature in both directions; each attempt counted once; adding
          a second overload blocks conservatively; sibling namespaces/templates remain isolated.
  - P0-2 (`mixed/saturation.csv`): Bare row at 30% alongside saturated `_Z3fooPi` (95%) and `_Z3fooPf`
          (97%) (in any row order, or 2-row bare+overload) NEVER authorizes `foo(int*)` at 30%;
          shorthand blocks as ambiguous while exact queries see their own 95%/97% saturated metrics.
  - P1-1 (`extra.log`): Shared ambiguous alias (`stable_name` on both `foo(int*)` and `foo(float*)`)
          NEVER transfers float REJECTs onto exact `foo(int*)` even when the current integer row lists
          `stable_name`, while direct queries on `stable_name` still block as ambiguous.
  - P1-2 (`receipt.log`/`prior.log`): Synthetic v3 receipts with passing top-level summaries and
          recomputed checksums but inconsistent variant/case evidence (mismatched deployment shape,
          failed bit equality, failed trailing canary, failed variant, empty variants, missing cases,
          failed input immutability, poison/NaN, wrong roles) are refused with 0 runner calls and
          unchanged fresh/populated caches.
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


def _make_profile(
    rows: list[tuple[str, float, list[str] | None]],
    *,
    share_pct: float = 40.0,
) -> dict:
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


def _make_sim_runner(path: Path) -> Path:
    script = f"""#!{sys.executable}
import json, os, struct, sys, time
from pathlib import Path

call_log = os.environ.get("SIM_CALL_LOG")
if call_log:
    with open(call_log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"argv": sys.argv[1:]}}) + "\\n")

args = sys.argv[1:]
def arg(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default

mode = arg("--mode")
variant = arg("--variant", "base")
n = int(arg("--n", "0"))
is_b = variant != "base"

if mode == "diff":
    a_bytes = Path(arg("--input-a")).read_bytes()
    b_bytes = Path(arg("--input-b")).read_bytes()
    out_p = Path(arg("--output-file"))
    cb = int(arg("--canary-bytes", "256"))
    raw = out_p.read_bytes()
    a_vals = struct.unpack(f"<{{n}}f", a_bytes)
    b_vals = struct.unpack(f"<{{n}}f", b_bytes)
    payload = struct.pack(f"<{{n}}f", *[x + y for x, y in zip(a_vals, b_vals)])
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
    raw_us = [70.0, 70.0, 70.0] if is_b else [100.0, 100.0, 100.0]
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


def _make_spec(runner: Path) -> dict:
    return {
        "id": "recheck8.axpy",
        "output_dtype": "f32",
        "parity_mode": "bit_exact",
        "atol": 0.0,
        "rtol": 0.0,
        "canary_bytes": 256,
        "seed": 1337,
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
                "label": "base",
                "binary": str(runner),
                "function_name": "axpy_base",
                "diff_cmd": [
                    str(runner), "--mode", "diff", "--variant", "base", "--n", "{N}",
                    "--input-a", "{input_a}", "--input-b", "{input_b}",
                    "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}",
                ],
                "bench_cmd": [
                    str(runner), "--mode", "bench", "--variant", "base", "--n", "{N}",
                    "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}",
                    "--slot", "{slot}", "--run-nonce", "{run_nonce}",
                ],
            },
            {
                "label": "vec4",
                "binary": str(runner),
                "function_name": "axpy_vec4",
                "diff_cmd": [
                    str(runner), "--mode", "diff", "--variant", "vec4", "--n", "{N}",
                    "--input-a", "{input_a}", "--input-b", "{input_b}",
                    "--output-file", "{output_file}", "--canary-bytes", "{canary_bytes}",
                ],
                "bench_cmd": [
                    str(runner), "--mode", "bench", "--variant", "vec4", "--n", "{N}",
                    "--warmup", "{warmup}", "--l2-flush-mib", "{l2_flush_mib}",
                    "--slot", "{slot}", "--run-nonce", "{run_nonce}",
                ],
            },
        ],
    }


class TestRecheck8_KernelIdentityAndEvidence(unittest.TestCase):
    """P0-1, P0-2, P1-1: Unified kernel identity across head-linked aliases, saturation rows, and shared aliases."""

    def test_p0_1_alias_linked_to_shortened_head_blocks_exact_head_and_alias_queries_and_counts_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for full_sig, head_name, alias_name, second_ov, sibling_sig in (
                ("one::foo(int*)", "one::foo", "stable_name", "one::foo(float*)", "two::foo(int*)"),
                ("foo<float>(float*)", "foo<float>", "stable_tmpl", "foo<float>(float*, int)", "foo<int>(int*)"),
            ):
                tag = abs(hash(full_sig))
                wm_p = td_p / f"wm_{tag}.json"
                prof_exact = td_p / f"prof_exact_{tag}.json"
                prof_head = td_p / f"prof_head_{tag}.json"
                prof_alias_only = td_p / f"prof_alias_{tag}.json"
                prof_link = td_p / f"prof_link_{tag}.json"
                prof_sib = td_p / f"prof_sib_{tag}.json"
                prof_second = td_p / f"prof_second_{tag}.json"
                dos_exact = td_p / f"dos_exact_{tag}.json"
                dos_alias = td_p / f"dos_alias_{tag}.json"

                prof_exact.write_text(json.dumps(_make_profile([(full_sig, 30.0, None)])), encoding="utf-8")
                prof_head.write_text(json.dumps(_make_profile([(head_name, 30.0, None)])), encoding="utf-8")
                prof_alias_only.write_text(json.dumps(_make_profile([(alias_name, 30.0, None)])), encoding="utf-8")
                prof_link.write_text(json.dumps(_make_profile([(head_name, 30.0, [alias_name])])), encoding="utf-8")
                prof_sib.write_text(json.dumps(_make_profile([(sibling_sig, 30.0, None)])), encoding="utf-8")
                prof_second.write_text(json.dumps(_make_profile([(second_ov, 30.0, None)])), encoding="utf-8")

                # 1. Dossier-bound KEEP for exact full signature
                p_k = _cli([
                    "dossier", "--kernel", full_sig, "--arch", "sm_120a",
                    "--profile-json", str(prof_exact), "--world-model", str(wm_p),
                    "--json-out", str(dos_exact), "--json",
                ])
                self.assertEqual(p_k.returncode, 0, p_k.stdout)
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_p), "--target", full_sig,
                        "--dossier-json", str(dos_exact), "--id", "k1",
                        "--kind", "structural", "--hypothesis", "keep_base", "--status", "KEEP",
                    ]).returncode,
                    0,
                )

                # 2. Dossier-bound FIRST REJECT on `alias_name` (before link) -> after linking, exact query must count EXACTLY 1 (not 2)!
                p_da = _cli([
                    "dossier", "--kernel", alias_name, "--arch", "sm_120a",
                    "--profile-json", str(prof_alias_only), "--world-model", str(wm_p),
                    "--json-out", str(dos_alias), "--json",
                ])
                self.assertEqual(p_da.returncode, 0, p_da.stdout)
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_p), "--target", alias_name,
                        "--dossier-json", str(dos_alias), "--id", "r1",
                        "--kind", "structural", "--hypothesis", "fail1", "--status", "REJECT",
                    ]).returncode,
                    0,
                )

                # Profile explicitly links `alias_name` to shortened `head_name` -> counts 1 failure (passes!)
                p_link1 = _cli([
                    "dossier", "--kernel", head_name, "--arch", "sm_120a",
                    "--profile-json", str(prof_link), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_link1.returncode, 0, p_link1.stdout)
                self.assertEqual(json.loads(p_link1.stdout)["gate"]["failed_structural_attempts"], 1)

                # Exact query sees EXACTLY 1 failure (counted once!) and passes!
                p_ex1 = _cli([
                    "dossier", "--kernel", full_sig, "--arch", "sm_120a",
                    "--profile-json", str(prof_exact), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_ex1.returncode, 0, p_ex1.stdout)
                self.assertEqual(json.loads(p_ex1.stdout)["gate"]["failed_structural_attempts"], 1)

                # 3. Second REJECT on `alias_name` -> ALL THREE (head, alias, AND exact full signature) MUST block with 2 failures!
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_p), "--target", alias_name,
                        "--dossier-json", str(dos_alias), "--id", "r2",
                        "--kind", "structural", "--hypothesis", "fail2", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
                for qk, pf in (
                    (head_name, prof_head),
                    (alias_name, prof_alias_only),
                    (full_sig, prof_exact),
                ):
                    pq = _cli([
                        "dossier", "--kernel", qk, "--arch", "sm_120a",
                        "--profile-json", str(pf), "--world-model", str(wm_p), "--json",
                    ])
                    self.assertEqual(pq.returncode, 3, f"{qk} should block with 2 failures: {pq.stdout}")
                    out = json.loads(pq.stdout)
                    self.assertEqual(out["canonical_kernel"], full_sig)
                    self.assertEqual(out["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                    self.assertEqual(out["gate"]["failed_structural_attempts"], 2)

                # 4. Sibling namespace/template stays completely independent and PASSES (0 failures)
                p_sib = _cli([
                    "dossier", "--kernel", sibling_sig, "--arch", "sm_120a",
                    "--profile-json", str(prof_sib), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_sib.returncode, 0, p_sib.stdout)
                self.assertEqual(json.loads(p_sib.stdout)["gate"]["failed_structural_attempts"], 0)

                # 5. Adding a second overload sharing `head_name` makes the head-linked alias attempts AMBIGUOUS -> all fail closed!
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_p), "--target", second_ov,
                        "--id", "s1", "--kind", "structural", "--hypothesis", "second_ov", "--status", "KEEP",
                    ]).returncode,
                    0,
                )
                for qk, pf in (
                    (head_name, prof_head),
                    (alias_name, prof_alias_only),
                    (full_sig, prof_exact),
                    (second_ov, prof_second),
                ):
                    p_amb = _cli([
                        "dossier", "--kernel", qk, "--arch", "sm_120a",
                        "--profile-json", str(pf), "--world-model", str(wm_p), "--json",
                    ])
                    self.assertEqual(p_amb.returncode, 3, f"{qk} should block as ambiguous after 2nd overload")
                    self.assertEqual(json.loads(p_amb.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

    def test_p0_2_bare_row_30_never_authorizes_saturated_95_97_overloads_regardless_of_row_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm_sat.json"
            # Seed KEEP for `foo(int*)` just like the adversarial reproduction
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_p), "--target", "foo(int*)",
                    "--id", "k1", "--kind", "structural", "--hypothesis", "keep_int", "--status", "KEEP",
                ]).returncode,
                0,
            )

            hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
            csv_orders = {
                "bare_first_30_95_97": (
                    hdr
                    + '0,"foo",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n'
                    + '1,"_Z3fooPi",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,95\n'
                    + '2,"_Z3fooPf",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,97\n'
                ),
                "overloads_first_97_95_30": (
                    hdr
                    + '0,"_Z3fooPf",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,97\n'
                    + '1,"_Z3fooPi",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,95\n'
                    + '2,"foo",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n'
                ),
                "two_rows_bare_30_and_int_95": (
                    hdr
                    + '0,"foo",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n'
                    + '1,"_Z3fooPi",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,95\n'
                ),
            }
            for tag, csv_text in csv_orders.items():
                csv_p = td_p / f"{tag}.csv"
                prof_p = td_p / f"{tag}_prof.json"
                csv_p.write_text(csv_text, encoding="utf-8")
                pr = _cli(["profile", "--ncu-csv", str(csv_p), "--out", str(prof_p)])
                self.assertEqual(pr.returncode, 0, pr.stderr)

                # Shorthand `foo` MUST BLOCK as ambiguous (NEVER authorize `foo(int*)` at 30%!)
                p_bare = _cli([
                    "dossier", "--kernel", "foo", "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_bare.returncode, 3, f"{tag}: bare `foo` must block, got {p_bare.stdout}")
                self.assertEqual(json.loads(p_bare.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

                # Exact integer query MUST BLOCK:
                # - 3-row (30/95/97) -> `foo` is ambiguous across 2 overloads, so exact `foo(int*)` sees ONLY 95% (BLOCK_SOL_SATURATED)
                # - 2-row (foo 30% + _Z3fooPi 95%, unique overload) -> `foo` & `_Z3fooPi` both resolve to `foo(int*)` -> BLOCK_AMBIGUOUS_KERNEL!
                p_int = _cli([
                    "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_int.returncode, 3, f"{tag}: exact int must block: {p_int.stdout}")
                out_int = json.loads(p_int.stdout)
                if "_Z3fooPf" in csv_text:
                    self.assertEqual(out_int["gate"]["status"], "BLOCK_SOL_SATURATED")
                    self.assertAlmostEqual(out_int["gate"]["max_sol_pct"], 95.0, places=2)
                else:
                    self.assertEqual(out_int["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

                if "_Z3fooPf" in csv_text:
                    p_flt = _cli([
                        "dossier", "--kernel", "foo(float*)", "--arch", "sm_120a",
                        "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                    ])
                    self.assertEqual(p_flt.returncode, 3)
                    out_flt = json.loads(p_flt.stdout)
                    self.assertEqual(out_flt["gate"]["status"], "BLOCK_SOL_SATURATED")
                    self.assertAlmostEqual(out_flt["gate"]["max_sol_pct"], 97.0, places=2)

            # Qualified head + saturated overload in same profile: `one::foo` 30% + `one::foo(int*)` 95% -> `one::foo` blocks!
            prof_q = td_p / "prof_q_sat.json"
            prof_q.write_text(
                json.dumps(_make_profile([("one::foo", 30.0, None), ("one::foo(int*)", 95.0, None)])),
                encoding="utf-8",
            )
            p_qh = _cli([
                "dossier", "--kernel", "one::foo", "--arch", "sm_120a",
                "--profile-json", str(prof_q), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_qh.returncode, 3)
            self.assertEqual(json.loads(p_qh.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # Positive control: single-row `_Z3fooPi` at 30% (no competing rows) -> both `foo` and `foo(int*)` PASS!
            csv_ok = td_p / "single_ok.csv"
            prof_ok = td_p / "single_ok_prof.json"
            csv_ok.write_text(
                hdr + '0,"_Z3fooPi",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n',
                encoding="utf-8",
            )
            self.assertEqual(_cli(["profile", "--ncu-csv", str(csv_ok), "--out", str(prof_ok)]).returncode, 0)
            for qk in ("foo", "foo(int*)"):
                p_ok = _cli([
                    "dossier", "--kernel", qk, "--arch", "sm_120a",
                    "--profile-json", str(prof_ok), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_ok.returncode, 0, f"positive control {qk} failed: {p_ok.stdout}")
                self.assertAlmostEqual(json.loads(p_ok.stdout)["gate"]["max_sol_pct"], 30.0, places=2)

    def test_p1_1_shared_ambiguous_alias_never_transfers_failures_between_exact_overloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm_shared.json"
            prof_int_al = td_p / "prof_int_al.json"
            prof_int_noal = td_p / "prof_int_noal.json"
            prof_flt_al = td_p / "prof_flt_al.json"
            prof_both = td_p / "prof_both.json"
            prof_alias_only = td_p / "prof_alias_only.json"

            prof_int_al.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, ["stable_name"])])), encoding="utf-8")
            prof_int_noal.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, None)])), encoding="utf-8")
            prof_flt_al.write_text(json.dumps(_make_profile([("foo(float*)", 30.0, ["stable_name"])])), encoding="utf-8")
            prof_both.write_text(
                json.dumps(_make_profile([("foo(int*)", 30.0, ["stable_name"]), ("foo(float*)", 30.0, ["stable_name"])])),
                encoding="utf-8",
            )
            prof_alias_only.write_text(json.dumps(_make_profile([("stable_name", 30.0, None)])), encoding="utf-8")

            # Record KEEP on exact foo(int*) with `stable_name`, then TWO REJECTs on exact foo(float*) with `stable_name`
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_p), "--target", "foo(int*)",
                    "--profile-json", str(prof_int_al), "--id", "k1",
                    "--kind", "structural", "--hypothesis", "keep_int", "--status", "KEEP",
                ]).returncode,
                0,
            )
            for aid in ("f1", "f2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_p), "--target", "foo(float*)",
                        "--profile-json", str(prof_flt_al), "--id", aid,
                        "--kind", "structural", "--hypothesis", f"flt_{aid}", "--status", "REJECT",
                    ]).returncode,
                    0,
                )

            # Exact `foo(int*)` WITH `stable_name` on the row MUST STILL PASS (0 failures)!
            for pf_label, pf in (("with_alias", prof_int_al), ("without_alias", prof_int_noal), ("both_rows", prof_both)):
                p_int = _cli([
                    "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_int.returncode, 0, f"exact int ({pf_label}) must NOT inherit float rejects: {p_int.stdout}")
                out_i = json.loads(p_int.stdout)
                self.assertEqual(out_i["gate"]["failed_structural_attempts"], 0)
                self.assertNotIn("stable_name", out_i.get("proven_aliases", []))

            # Exact `foo(float*)` MUST BLOCK (2 failures)!
            p_flt = _cli([
                "dossier", "--kernel", "foo(float*)", "--arch", "sm_120a",
                "--profile-json", str(prof_flt_al), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_flt.returncode, 3)
            self.assertEqual(json.loads(p_flt.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            self.assertEqual(json.loads(p_flt.stdout)["gate"]["failed_structural_attempts"], 2)

            # Direct query on ambiguous `stable_name` MUST BLOCK as ambiguous!
            for pf in (prof_alias_only, prof_both):
                p_al = _cli([
                    "dossier", "--kernel", "stable_name", "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_al.returncode, 3)
                self.assertEqual(json.loads(p_al.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")


class TestRecheck8_P1_ReceiptVariantAndCaseEvidence(unittest.TestCase):
    """P1-2: Synthetic v3 receipts with inconsistent variant/case evidence refused before any runner calls."""

    def test_p1_2_inconsistent_variant_and_case_evidence_refused_with_zero_calls_and_unchanged_caches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            runner = _make_sim_runner(td_p / "sim_runner.py")
            spec_p = td_p / "spec.json"
            spec_p.write_text(json.dumps(_make_spec(runner)), encoding="utf-8")
            rec_p = td_p / "valid_receipt.json"
            cache_p = td_p / "pick.json"
            fresh_cache_p = td_p / "fresh_pick.json"

            # 1. Positive control: valid diff-test + valid pick populates cache with winner `vec4`
            self.assertEqual(_cli(["diff-test", "--spec", str(spec_p), "--out", str(rec_p)]).returncode, 0)
            p_pick = _cli([
                "pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "192",
                "--cache", str(cache_p),
            ])
            self.assertEqual(p_pick.returncode, 0, p_pick.stderr)
            self.assertEqual(json.loads(p_pick.stdout)["winner_label"], "vec4")
            baseline_cache_bytes = cache_p.read_bytes()

            valid_rec = json.loads(rec_p.read_text(encoding="utf-8"))

            def _resign(r_obj: dict) -> dict:
                r = copy.deepcopy(r_obj)
                sha = compute_receipt_sha256(r)
                r["receipt_sha256"] = sha
                r["receipt_digest"] = sha
                return r

            tampered: list[tuple[str, dict]] = []

            # (a) Mismatched deployment shape in case[0]
            r1 = copy.deepcopy(valid_rec)
            r1["variants"][0]["cases"][0]["shape"] = {"N": 512}
            tampered.append(("mismatched_deployment_shape", _resign(r1)))

            # (b) Failed bit equality with top-level summary still True
            r2 = copy.deepcopy(valid_rec)
            r2["variants"][0]["cases"][0]["comparison"]["bitwise_equal"] = False
            r2["variants"][0]["cases"][0]["comparison"]["candidate_output_sha256"] = "f" * 64
            tampered.append(("failed_bit_equality", _resign(r2)))

            # (c) Lying bitwise_equal=True with mismatched output hashes
            r3 = copy.deepcopy(valid_rec)
            r3["variants"][0]["cases"][0]["comparison"]["candidate_output_sha256"] = "e" * 64
            tampered.append(("lying_bitwise_equal_hashes", _resign(r3)))

            # (d) Failed trailing canary on candidate
            r4 = copy.deepcopy(valid_rec)
            r4["variants"][0]["cases"][0]["candidate_canaries"]["trailing_ok"] = False
            tampered.append(("failed_trailing_canary", _resign(r4)))

            # (e) Failed variant flag while top-level ok=True
            r5 = copy.deepcopy(valid_rec)
            r5["variants"][0]["ok"] = False
            tampered.append(("failed_variant_summary", _resign(r5)))

            # (f) Empty variant list
            r6 = copy.deepcopy(valid_rec)
            r6["variants"] = []
            tampered.append(("empty_variant_list", _resign(r6)))

            # (g) Missing odd-tail case
            r7 = copy.deepcopy(valid_rec)
            r7["variants"][0]["cases"] = r7["variants"][0]["cases"][:-1]
            tampered.append(("missing_case_coverage", _resign(r7)))

            # (h) Failed input immutability
            r8 = copy.deepcopy(valid_rec)
            r8["variants"][0]["cases"][0]["inputs_immutable"] = False
            tampered.append(("failed_input_immutability", _resign(r8)))

            # (i) Non-zero poison untouched
            r9 = copy.deepcopy(valid_rec)
            r9["variants"][0]["cases"][0]["comparison"]["poison_untouched_candidate"] = 1
            tampered.append(("nonzero_poison_untouched", _resign(r9)))

            # (j) Non-zero NaN count
            r10 = copy.deepcopy(valid_rec)
            r10["variants"][0]["cases"][0]["comparison"]["nan_count_candidate"] = 1
            tampered.append(("nonzero_nan_count", _resign(r10)))

            # (k) Wrong candidate role
            r11 = copy.deepcopy(valid_rec)
            r11["variants"][0]["candidate_label"] = "base"
            tampered.append(("wrong_candidate_role", _resign(r11)))

            for tag, bad_rec in tampered:
                bad_p = td_p / f"{tag}.json"
                bad_p.write_text(json.dumps(bad_rec, indent=2), encoding="utf-8")
                zero_log = td_p / f"calls_{tag}.jsonl"
                for target_cache, existed in ((fresh_cache_p, False), (cache_p, True)):
                    pp = _cli(
                        [
                            "pick", "--spec", str(spec_p), "--diff-receipt", str(bad_p),
                            "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "192",
                            "--cache", str(target_cache),
                        ],
                        env_extra={"SIM_CALL_LOG": str(zero_log)},
                    )
                    self.assertEqual(pp.returncode, 2, f"{tag} must be refused before warmup")
                    self.assertEqual(json.loads(pp.stdout)["status"], "REFUSED_DIFF_TEST", tag)
                    self.assertFalse(zero_log.exists(), f"{tag} ran runner calls despite invalid case evidence!")
                    if existed:
                        self.assertEqual(cache_p.read_bytes(), baseline_cache_bytes, f"{tag} altered populated cache")
                    else:
                        self.assertFalse(fresh_cache_p.exists(), f"{tag} created fresh cache")


if __name__ == "__main__":
    unittest.main()
