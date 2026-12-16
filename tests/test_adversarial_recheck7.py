"""Permanent adversarial regression tests for adversarial recheck #7 findings (e2f4a69e).

Covers paired positive and negative controls for every finding at its common source:
  - P0-1: Local bare/shorthand dossier queries NEVER persist into `proven_alias_map`; CLI KEEP followed
          by overload switch rejects plain bare REJECTs, supports dossier/profile-bound REJECTs on both
          overloads without poisoning exact queries, and handles pre-existing ambiguous persisted aliases
          conservatively while keeping exact overloads independent when no attempts exist under the alias.
  - P0-2: Complete namespace (`one::foo`, `(anonymous namespace)::foo`) and template (`foo<float>`,
          `ns::foo<float>`) head reconciliation in BOTH directions (full history -> parameterless profile/query,
          and parameterless history -> full-signature query), plus ambiguity & isolation controls.
  - P1:   Synthetic v3 receipts with contradictory redundant top-level fields (`receipt.device.index`,
          `receipt.device.uuid`, `device_digest`, `workload_digest`, `shapes_digest`, `binaries`) and
          recomputed checksums are refused BEFORE any runner calls (0 calls) with fresh and populated
          caches untouched.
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

from cuda_xray.diff_tester import _canonical_digest, compute_receipt_sha256

UUID_0 = "GPU-11111111-2222-3333-4444-555555555555"
UUID_1 = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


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
    kernel_name: str,
    *,
    proven_aliases: list[str] | None = None,
    sol_bw: float = 30.0,
    sol_cmp: float = 30.0,
    share_pct: float = 40.0,
) -> dict:
    k_ncu: dict = {
        "kernel": kernel_name,
        "sol_memory_pct": sol_bw,
        "sol_compute_pct": sol_cmp,
        "top_stalls": [{"stall": "long_scoreboard", "value": 40.0, "unit": "%"}],
    }
    k_tl: dict = {
        "kernel": kernel_name,
        "exclusive_share_pct": share_pct,
        "gpu_span_share_pct": share_pct,
        "e2e_share_pct": None,
        "duration_us": 100.0,
    }
    if proven_aliases is not None:
        k_ncu["proven_aliases"] = list(proven_aliases)
        k_tl["proven_aliases"] = list(proven_aliases)
    return {
        "ok": True,
        "kernel_metrics": {"ok": True, "kernels": [k_ncu]},
        "timeline": {
            "ok": True,
            "gpu_trace_span_established": True,
            "whole_application_e2e_established": False,
            "e2e_share_established": False,
            "top_kernels": [k_tl],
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
        "id": "recheck7.axpy",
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


class TestRecheck7_P0_LocalShorthandVsAliasesAndQualifiedHeads(unittest.TestCase):
    """P0-1 and P0-2: Keep local queries out of proven_alias_map, preserve overload independence, and reconcile qualified/template heads."""

    def test_p0_1_cli_keep_then_overload_switch_plain_and_dossier_bound_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm.json"
            prof_int = td_p / "prof_int.json"
            prof_flt = td_p / "prof_flt.json"
            dos_int = td_p / "dos_int.json"
            dos_flt = td_p / "dos_flt.json"
            prof_int.write_text(json.dumps(_make_profile("foo(int*)")), encoding="utf-8")
            prof_flt.write_text(json.dumps(_make_profile("foo(float*)")), encoding="utf-8")

            # 1. Bare query `foo` for `foo(int*)` + dossier-bound KEEP MUST NOT persist `foo` as a permanent alias!
            p_di = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_int), "--world-model", str(wm_p),
                "--json-out", str(dos_int), "--json",
            ])
            self.assertEqual(p_di.returncode, 0, p_di.stderr)
            self.assertEqual(json.loads(p_di.stdout)["canonical_kernel"], "foo(int*)")
            self.assertEqual(json.loads(p_di.stdout)["proven_aliases"], [])

            p_keep = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo",
                "--dossier-json", str(dos_int), "--id", "k1",
                "--kind", "structural", "--hypothesis", "keep_int", "--status", "KEEP",
            ])
            self.assertEqual(p_keep.returncode, 0, p_keep.stderr)
            self.assertEqual(json.loads(p_keep.stdout)["canonical_target"], "foo(int*)")
            wm_after_keep = json.loads(wm_p.read_text(encoding="utf-8"))
            self.assertEqual(wm_after_keep.get("proven_alias_map", {}), {})

            # 2. After switching to `foo(float*)`, plain bare REJECTs MUST FAIL (exit 2) and NOT write integer rejections!
            wm_bytes_before = wm_p.read_bytes()
            for aid in ("p_rej1", "p_rej2"):
                p_plain = _cli([
                    "world-model", "add", "--file", str(wm_p), "--target", "foo",
                    "--id", aid, "--kind", "structural", "--hypothesis", "plain_fail", "--status", "REJECT",
                ])
                self.assertEqual(p_plain.returncode, 2)
                self.assertIn("--profile-json", p_plain.stderr)
            self.assertEqual(wm_p.read_bytes(), wm_bytes_before)

            # 3. Dossier-bound REJECTs for `foo(float*)` MUST bind to `foo(float*)` without poisoning `foo(int*)`!
            p_df = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_flt), "--world-model", str(wm_p),
                "--json-out", str(dos_flt), "--json",
            ])
            self.assertEqual(p_df.returncode, 0, p_df.stderr)
            self.assertEqual(json.loads(p_df.stdout)["canonical_kernel"], "foo(float*)")

            for aid in ("f_rej1", "f_rej2"):
                p_fr = _cli([
                    "world-model", "add", "--file", str(wm_p), "--target", "foo",
                    "--dossier-json", str(dos_flt), "--id", aid,
                    "--kind", "structural", "--hypothesis", f"flt_{aid}", "--status", "REJECT",
                ])
                self.assertEqual(p_fr.returncode, 0, p_fr.stderr)
                self.assertEqual(json.loads(p_fr.stdout)["canonical_target"], "foo(float*)")

            wm_after_flt = json.loads(wm_p.read_text(encoding="utf-8"))
            self.assertEqual(wm_after_flt.get("proven_alias_map", {}), {})

            # 4. Float queries (bare with float profile & exact) MUST block (2 failures),
            #    while integer queries (bare with int profile & exact) MUST PASS (0 failures)!
            for qk in ("foo", "foo(float*)"):
                p_fb = _cli([
                    "dossier", "--kernel", qk, "--arch", "sm_120a",
                    "--profile-json", str(prof_flt), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_fb.returncode, 3, f"float query {qk} should block")
                out_fb = json.loads(p_fb.stdout)
                self.assertEqual(out_fb["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                self.assertEqual(out_fb["gate"]["failed_structural_attempts"], 2)

            for qk in ("foo", "foo(int*)"):
                p_io = _cli([
                    "dossier", "--kernel", qk, "--arch", "sm_120a",
                    "--profile-json", str(prof_int), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_io.returncode, 0, f"int query {qk} should pass: {p_io.stdout}")
                out_io = json.loads(p_io.stdout)
                self.assertEqual(out_io["gate"]["failed_structural_attempts"], 0)

    def test_p0_1_ambiguous_persisted_alias_keeps_exact_overloads_independent_unless_ambiguous_attempts_exist(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prof_int = td_p / "prof_int.json"
            prof_flt = td_p / "prof_flt.json"
            prof_alias = td_p / "prof_alias.json"
            prof_int.write_text(json.dumps(_make_profile("foo(int*)")), encoding="utf-8")
            prof_flt.write_text(json.dumps(_make_profile("foo(float*)")), encoding="utf-8")
            prof_alias.write_text(json.dumps(_make_profile("shared_alias")), encoding="utf-8")

            # Case A: Pre-existing ambiguous `proven_alias_map`, NO attempts recorded under `shared_alias`
            wm_a = td_p / "wm_a.json"
            wm_a.write_text(json.dumps({
                "schema": "cuda-xray-world-model/1",
                "target": "foo(int*)",
                "canonical_target": "foo(int*)",
                "arch": "sm_120a",
                "proven_alias_map": {
                    "shared_alias": ["foo(float*)", "foo(int*)"],
                    "foo": ["foo(int*)"],  # Legacy accidental bare-head entry
                },
                "attempts": [
                    {"id": "k1", "target": "foo(int*)", "canonical_target": "foo(int*)", "kind": "structural", "hypothesis": "h", "status": "KEEP"},
                    {"id": "r1", "target": "foo(float*)", "canonical_target": "foo(float*)", "kind": "structural", "hypothesis": "h", "status": "REJECT"},
                    {"id": "r2", "target": "foo(float*)", "canonical_target": "foo(float*)", "kind": "structural", "hypothesis": "h", "status": "REJECT"},
                ],
            }), encoding="utf-8")

            # Direct query on ambiguous alias -> BLOCK_AMBIGUOUS_KERNEL; plain add -> exit 2
            p_amb = _cli([
                "dossier", "--kernel", "shared_alias", "--arch", "sm_120a",
                "--profile-json", str(prof_alias), "--world-model", str(wm_a), "--json",
            ])
            self.assertEqual(p_amb.returncode, 3)
            self.assertEqual(json.loads(p_amb.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_a), "--target", "shared_alias",
                    "--id", "x1", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT",
                ]).returncode,
                2,
            )
            # Legacy bare-head map entry MUST NOT allow plain `world-model add --target foo`!
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_a), "--target", "foo",
                    "--id", "x2", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT",
                ]).returncode,
                2,
            )
            # Exact overloads remain independent: foo(int*) PASSES (0 failures), foo(float*) BLOCKS (2 failures)!
            p_int = _cli([
                "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_int), "--world-model", str(wm_a), "--json",
            ])
            self.assertEqual(p_int.returncode, 0, p_int.stdout)
            self.assertEqual(json.loads(p_int.stdout)["gate"]["failed_structural_attempts"], 0)
            p_flt = _cli([
                "dossier", "--kernel", "foo(float*)", "--arch", "sm_120a",
                "--profile-json", str(prof_flt), "--world-model", str(wm_a), "--json",
            ])
            self.assertEqual(p_flt.returncode, 3)
            self.assertEqual(json.loads(p_flt.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # Case B: Historical attempt WAS recorded under `shared_alias` -> exact queries MUST fail closed conservatively!
            wm_b = td_p / "wm_b.json"
            wm_b_obj = json.loads(wm_a.read_text(encoding="utf-8"))
            wm_b_obj["attempts"].append({
                "id": "hist_amb",
                "target": "shared_alias",
                "canonical_target": "shared_alias",
                "kind": "structural",
                "hypothesis": "old",
                "status": "REJECT",
            })
            wm_b.write_text(json.dumps(wm_b_obj), encoding="utf-8")
            for qk, pf in (("foo(int*)", prof_int), ("foo(float*)", prof_flt), ("shared_alias", prof_alias)):
                pb = _cli([
                    "dossier", "--kernel", qk, "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_b), "--json",
                ])
                self.assertEqual(pb.returncode, 3, f"expected conservative ambiguity block for {qk}")
                self.assertEqual(json.loads(pb.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

    def test_p0_2_namespace_and_template_head_reconciliation_both_directions_ambiguity_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. Disappearing parameter lists: full-signature failures -> parameterless qualified/template profile & query MUST block!
            for full_sig, paramless_head, sibling_head in (
                ("one::foo(int*)", "one::foo", "two::foo"),
                ("foo<float>(float*)", "foo<float>", "foo<int>"),
                ("(anonymous namespace)::foo(int*)", "(anonymous namespace)::foo", "(anonymous namespace)::bar"),
                ("ns::foo<float>(float*)", "ns::foo<float>", "ns::foo<int>"),
            ):
                wm = td_p / f"wm_{abs(hash(full_sig))}.json"
                p_full = td_p / f"pf_{abs(hash(full_sig))}.json"
                p_head = td_p / f"ph_{abs(hash(full_sig))}.json"
                p_sib = td_p / f"ps_{abs(hash(full_sig))}.json"
                p_full.write_text(json.dumps(_make_profile(full_sig)), encoding="utf-8")
                p_head.write_text(json.dumps(_make_profile(paramless_head)), encoding="utf-8")
                p_sib.write_text(json.dumps(_make_profile(sibling_head)), encoding="utf-8")

                for aid in ("r1", "r2"):
                    self.assertEqual(
                        _cli([
                            "world-model", "add", "--file", str(wm), "--target", full_sig,
                            "--id", aid, "--kind", "structural", "--hypothesis", "h", "--status", "REJECT",
                        ]).returncode,
                        0,
                    )
                # Exact full signature blocks
                q_exact = _cli([
                    "dossier", "--kernel", full_sig, "--arch", "sm_120a",
                    "--profile-json", str(p_full), "--world-model", str(wm), "--json",
                ])
                self.assertEqual(q_exact.returncode, 3)
                self.assertEqual(json.loads(q_exact.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

                # Parameterless profile & query reporting ONLY complete namespace/template head MUST ALSO block!
                q_head = _cli([
                    "dossier", "--kernel", paramless_head, "--arch", "sm_120a",
                    "--profile-json", str(p_head), "--world-model", str(wm), "--json",
                ])
                self.assertEqual(q_head.returncode, 3, f"{paramless_head} failed to inherit {full_sig} failures: {q_head.stdout}")
                out_h = json.loads(q_head.stdout)
                self.assertEqual(out_h["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                self.assertEqual(out_h["gate"]["failed_structural_attempts"], 2)

                # Sibling namespace / template head stays completely isolated and PASSES!
                q_sib = _cli([
                    "dossier", "--kernel", sibling_head, "--arch", "sm_120a",
                    "--profile-json", str(p_sib), "--world-model", str(wm), "--json",
                ])
                self.assertEqual(q_sib.returncode, 0, f"sibling {sibling_head} should stay isolated: {q_sib.stdout}")
                self.assertEqual(json.loads(q_sib.stdout)["gate"]["failed_structural_attempts"], 0)

            # 2. Mixed histories (reverse direction): 1 failure on parameterless head + 1 failure on full signature -> BLOCKS!
            for full_sig, paramless_head in (
                ("one::foo(int*)", "one::foo"),
                ("foo<float>(float*)", "foo<float>"),
            ):
                wm_m = td_p / f"wm_mix_{abs(hash(full_sig))}.json"
                p_full = td_p / f"pf_mix_{abs(hash(full_sig))}.json"
                p_full.write_text(json.dumps(_make_profile(full_sig)), encoding="utf-8")
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_m), "--target", paramless_head,
                        "--id", "m1", "--kind", "structural", "--hypothesis", "h1", "--status", "FAIL",
                    ]).returncode,
                    0,
                )
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_m), "--target", full_sig,
                        "--id", "m2", "--kind", "structural", "--hypothesis", "h2", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
                q_m = _cli([
                    "dossier", "--kernel", full_sig, "--arch", "sm_120a",
                    "--profile-json", str(p_full), "--world-model", str(wm_m), "--json",
                ])
                self.assertEqual(q_m.returncode, 3, f"mixed history {paramless_head}+{full_sig} should block")
                out_m = json.loads(q_m.stdout)
                self.assertEqual(out_m["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                self.assertEqual(out_m["gate"]["failed_structural_attempts"], 2)

            # 3. Ambiguity controls: two overloads sharing `one::foo` or `foo<float>` -> parameterless query fails closed!
            wm_amb = td_p / "wm_ns_amb.json"
            p_one_head = td_p / "p_one_head.json"
            p_one_int = td_p / "p_one_int.json"
            p_one_flt = td_p / "p_one_flt.json"
            p_one_head.write_text(json.dumps(_make_profile("one::foo")), encoding="utf-8")
            p_one_int.write_text(json.dumps(_make_profile("one::foo(int*)")), encoding="utf-8")
            p_one_flt.write_text(json.dumps(_make_profile("one::foo(float*)")), encoding="utf-8")

            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_amb), "--target", "one::foo(int*)",
                    "--id", "o1", "--kind", "structural", "--hypothesis", "h", "--status", "KEEP",
                ]).returncode,
                0,
            )
            for aid in ("f1", "f2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_amb), "--target", "one::foo(float*)",
                        "--id", aid, "--kind", "structural", "--hypothesis", "h", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
            # Parameterless `one::foo` MUST fail closed as ambiguous!
            q_one_amb = _cli([
                "dossier", "--kernel", "one::foo", "--arch", "sm_120a",
                "--profile-json", str(p_one_head), "--world-model", str(wm_amb), "--json",
            ])
            self.assertEqual(q_one_amb.returncode, 3)
            self.assertEqual(json.loads(q_one_amb.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
            # Positive overload controls: exact `one::foo(int*)` PASSES (0 failures), exact `one::foo(float*)` BLOCKS (2 failures)!
            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "one::foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(p_one_int), "--world-model", str(wm_amb), "--json",
                ]).returncode,
                0,
            )
            q_one_flt = _cli([
                "dossier", "--kernel", "one::foo(float*)", "--arch", "sm_120a",
                "--profile-json", str(p_one_flt), "--world-model", str(wm_amb), "--json",
            ])
            self.assertEqual(q_one_flt.returncode, 3)
            self.assertEqual(json.loads(q_one_flt.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")


class TestRecheck7_P1_RedundantReceiptCopyReconciliation(unittest.TestCase):
    """P1: Synthetic v3 receipts with contradictory top-level device/digest copies rejected with 0 calls and unchanged cache."""

    def test_p1_conflicting_synthetic_receipt_copies_refused_before_any_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            runner = _make_sim_runner(td_p / "sim_runner.py")
            spec_p = td_p / "spec.json"
            spec_p.write_text(json.dumps(_make_spec(runner)), encoding="utf-8")
            rec_p = td_p / "valid_receipt.json"
            cache_p = td_p / "pick.json"
            fresh_cache_p = td_p / "fresh_pick.json"

            # 1. Positive control: real diff-test + real pick populates cache with winner `vec4`
            p_diff = _cli(["diff-test", "--spec", str(spec_p), "--out", str(rec_p)])
            self.assertEqual(p_diff.returncode, 0, p_diff.stderr)
            p_pick = _cli([
                "pick", "--spec", str(spec_p), "--diff-receipt", str(rec_p),
                "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "192",
                "--cache", str(cache_p),
            ])
            self.assertEqual(p_pick.returncode, 0, p_pick.stderr)
            self.assertEqual(json.loads(p_pick.stdout)["winner_label"], "vec4")
            baseline_cache_bytes = cache_p.read_bytes()

            valid_rec = json.loads(rec_p.read_text(encoding="utf-8"))

            def _resign(rec_obj: dict, *, recompute_dev_digest: bool = True) -> dict:
                r = copy.deepcopy(rec_obj)
                if recompute_dev_digest:
                    r["device_digest"] = _canonical_digest(r["device"])
                sha = compute_receipt_sha256(r)
                r["receipt_sha256"] = sha
                r["receipt_digest"] = sha
                return r

            # 2. Construct synthetic v3 receipts where canonical_manifest & observed_device_* are untouched,
            #    redundant top-level copies are mutated, AND device_digest + receipt_sha256 are recomputed!
            tampered_cases: list[tuple[str, dict]] = []

            r_idx = copy.deepcopy(valid_rec)
            r_idx["device"]["index"] = 1
            tampered_cases.append(("device_copy_conflicting_index", _resign(r_idx)))

            r_uuid = copy.deepcopy(valid_rec)
            r_uuid["device"]["uuid"] = UUID_1
            tampered_cases.append(("device_copy_conflicting_uuid", _resign(r_uuid)))

            r_name = copy.deepcopy(valid_rec)
            r_name["device"]["name"] = "NVIDIA GeForce RTX 4090"
            tampered_cases.append(("device_copy_conflicting_name", _resign(r_name)))

            r_ddig = copy.deepcopy(valid_rec)
            r_ddig["device_digest"] = "0" * 64
            tampered_cases.append(("device_digest_mismatch", _resign(r_ddig, recompute_dev_digest=False)))

            r_wdig = copy.deepcopy(valid_rec)
            r_wdig["workload_digest"] = "1" * 64
            tampered_cases.append(("workload_digest_mismatch", _resign(r_wdig)))

            r_sdig = copy.deepcopy(valid_rec)
            r_sdig["shapes_digest"] = "2" * 64
            tampered_cases.append(("shapes_digest_mismatch", _resign(r_sdig)))

            r_bin = copy.deepcopy(valid_rec)
            r_bin["binaries"]["vec4"]["binary_sha256"] = "3" * 64
            tampered_cases.append(("binaries_copy_mismatch", _resign(r_bin)))

            for tag, bad_rec in tampered_cases:
                bad_rec_p = td_p / f"{tag}.json"
                bad_rec_p.write_text(json.dumps(bad_rec, indent=2), encoding="utf-8")
                zero_log = td_p / f"calls_{tag}.jsonl"
                for target_cache, existed in ((fresh_cache_p, False), (cache_p, True)):
                    pp = _cli(
                        [
                            "pick", "--spec", str(spec_p), "--diff-receipt", str(bad_rec_p),
                            "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "192",
                            "--cache", str(target_cache),
                        ],
                        env_extra={"SIM_CALL_LOG": str(zero_log)},
                    )
                    self.assertEqual(pp.returncode, 2, f"{tag} should fail pick")
                    self.assertEqual(json.loads(pp.stdout)["status"], "REFUSED_DIFF_TEST", tag)
                    self.assertFalse(zero_log.exists(), f"{tag} executed runner calls before refusing receipt!")
                    if existed:
                        self.assertEqual(cache_p.read_bytes(), baseline_cache_bytes, f"{tag} modified populated cache")
                    else:
                        self.assertFalse(fresh_cache_p.exists(), f"{tag} created fresh cache")


if __name__ == "__main__":
    unittest.main()
