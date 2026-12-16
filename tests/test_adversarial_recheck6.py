"""Permanent adversarial regression tests for adversarial recheck #6 findings (8454d862).

Covers paired positive and negative controls for every finding at its common source:
  - P0-1: Transactional single-lock world-model initialization & updates (deterministic concurrent init + 2 appends)
  - P0-2: Overload/profile transitions & rejection of uncertain parameterless targets with actionable instructions
  - P0-3: Persisted `proven_alias_map`, disappearing aliases, dossier-bound alias adds, bare-only evidence,
          mixed histories, independent overloads, and updated documented CLI workflow
  - P1-1: Shared strict validation & reconciliation of ALL supplied device identity synonyms
          (`device_index`/`index`, `device_uuid`/`uuid`, telemetry UUID synonyms) across spec, diff-test,
          receipts, bench, telemetry, and cache (fresh & populated caches, zero runner calls on conflict)
  - P1-2: Strict reconciliation of EVERY recognized Nsight Systems CSV dimension & SMEM column after unit
          conversion (including duplicate columns) and `block` vs `threads` across capture, manifest, and replay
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
import threading
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cuda_xray.capture import (
    capture_from_jsonl_file,
    capture_from_nsys_csv,
    replay_capture,
    validate_capture_manifest,
)
from cuda_xray.diff_tester import (
    _canonical_digest,
    compute_receipt_sha256,
    run_diff_test,
    verify_diff_receipt,
)
import cuda_xray.dossier as dossier_mod
from cuda_xray.dossier import build_dossier, load_world_model, record_attempt
from cuda_xray.pick import _compute_cache_entry_sha256, read_pick, run_pick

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
    sol_bw: float = 55.0,
    sol_cmp: float = 30.0,
    share_pct: float = 40.0,
) -> dict:
    k_ncu: dict = {
        "kernel": kernel_name,
        "sol_memory_pct": sol_bw,
        "sol_compute_pct": sol_cmp,
        "top_stalls": [{"stall": "long_scoreboard", "value": 42.0, "unit": "%"}],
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
        "kernel_metrics": {
            "ok": True,
            "kernels": [k_ncu],
        },
        "timeline": {
            "ok": True,
            "gpu_trace_span_established": True,
            "whole_application_e2e_established": False,
            "e2e_share_established": False,
            "top_kernels": [k_tl],
        },
    }


def _make_sim_runner(path: Path) -> Path:
    """Create a pure-CPU simulated runner that counts EVERY invocation in SIM_CALL_LOG."""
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
    out_vals = [x + y for x, y in zip(a_vals, b_vals)]
    payload = struct.pack(f"<{{n}}f", *out_vals)
    out_p.write_bytes(raw[:cb] + payload + raw[cb + len(payload):])
    rec = {{
        "ok": True,
        "mode": "diff",
        "variant": variant,
        "sm_arch": "sm_120",
        "device": "NVIDIA GeForce RTX 5090",
        "device_index": cfg.get("diff_device_index", 0),
        "device_uuid": cfg.get("diff_device_uuid", {UUID_0!r}),
        "dtype": "f32",
        "output_elements": n,
        "output_bytes": n * 4,
        "canary_bytes": cb,
        "inputs_immutable": True,
    }}
    if "diff_extra" in cfg:
        rec.update(cfg["diff_extra"])
    print(json.dumps(rec))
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
    raw_us = cfg.get("b_us", [70.0, 70.0, 70.0]) if is_b else cfg.get("a_us", [100.0, 100.0, 100.0])
    dev_uuid = cfg.get("bench_device_uuid", {UUID_0!r})
    rec = {{
        "ok": True,
        "mode": "bench",
        "variant": variant,
        "sm_arch": "sm_120",
        "device": "NVIDIA GeForce RTX 5090",
        "device_index": cfg.get("bench_device_index", 0),
        "device_uuid": dev_uuid,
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
        "telemetry_device_uuid": cfg.get("telem_device_uuid", dev_uuid),
        "telemetry_sample_intervals_s": [[t_req, t_ack]],
    }}
    if "bench_extra" in cfg:
        rec.update(cfg["bench_extra"])
    print(json.dumps(rec))
    raise SystemExit(0)

raise SystemExit(2)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _make_spec(runner: Path, *, device_extra: dict | None = None) -> dict:
    dev: dict = {
        "name": "NVIDIA GeForce RTX 5090",
        "sm_arch": "sm_120a",
        "l2_cache_mib": 96.0,
    }
    if device_extra:
        dev.update(device_extra)
    tc = {
        "cuda_version": "13.1.115",
        "sm_arch": "sm_120a",
        "cxx_id": "GNU",
        "cxx_version": "15.2.0",
        "flags": ["-O3"],
    }
    return {
        "id": "recheck6.axpy",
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
        "device": dev,
        "toolchain": tc,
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


class TestRecheck6_P0_WorldModelConcurrencyAndIdentity(unittest.TestCase):
    """P0-1, P0-2, P0-3: Transactional concurrency, overload transitions, and persisted aliases."""

    def test_p0_1_deterministic_concurrent_init_and_two_appends_preserve_all_writes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wm_path = Path(td) / "world_model.json"
            prof = _make_profile("foo(int*)", proven_aliases=["foo_alias"])

            # Deterministic race: pause `build_dossier` right after source collection (before it acquires the single lock),
            # run TWO concurrent `record_attempt` appends on the fresh path, then release `build_dossier`!
            orig_collect = dossier_mod._collect_source_groups
            entered_once = threading.Event()
            release_dossier = threading.Event()
            call_count = {"n": 0}

            def hooked_collect(*args, **kwargs):
                res = orig_collect(*args, **kwargs)
                call_count["n"] += 1
                if call_count["n"] == 1:
                    entered_once.set()
                    assert release_dossier.wait(timeout=10.0), "timed out waiting for concurrent appends"
                return res

            dossier_out: dict = {}

            def run_init_dossier():
                with mock.patch.object(dossier_mod, "_collect_source_groups", side_effect=hooked_collect):
                    dossier_out["res"] = build_dossier(
                        kernel_name="foo",
                        arch="sm_120a",
                        profile=prof,
                        world_model_path=wm_path,
                    )

            t_dos = threading.Thread(target=run_init_dossier)
            t_dos.start()
            self.assertTrue(entered_once.wait(timeout=5.0))

            # Append two failed structural attempts concurrently while `build_dossier` is mid-flight!
            record_attempt(
                wm_path,
                target="foo(int*)",
                attempt_id="a1",
                kind="structural",
                hypothesis="h1",
                status="FAIL",
                arch="sm_120a",
            )
            record_attempt(
                wm_path,
                target="foo(int*)",
                attempt_id="a2",
                kind="structural",
                hypothesis="h2",
                status="REJECT",
                arch="sm_120a",
            )
            release_dossier.set()
            t_dos.join(timeout=10.0)
            self.assertFalse(t_dos.is_alive())

            # `build_dossier` re-read latest locked state: saw BOTH a1 & a2 and did NOT clobber them!
            res_init = dossier_out["res"]
            self.assertFalse(res_init["ok"])
            self.assertEqual(res_init["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            self.assertEqual(res_init["gate"]["failed_structural_attempts"], 2)

            on_disk = load_world_model(wm_path, allow_create=False)
            self.assertEqual([a["id"] for a in on_disk["attempts"]], ["a1", "a2"])
            self.assertEqual(on_disk.get("proven_alias_map", {}).get("foo_alias"), ["foo(int*)"])

            # Subsequent exact query also blocks cleanly with both attempts intact
            res_after = build_dossier(
                kernel_name="foo(int*)",
                arch="sm_120a",
                profile=prof,
                world_model_path=wm_path,
            )
            self.assertFalse(res_after["ok"])
            self.assertEqual(res_after["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            self.assertEqual(res_after["gate"]["failed_structural_attempts"], 2)

    def test_p0_1_real_multiprocess_concurrent_init_and_appends(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_path = td_p / "wm_mp.json"
            prof_p = td_p / "prof.json"
            prof_p.write_text(json.dumps(_make_profile("foo(int*)")), encoding="utf-8")

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            p_dos = subprocess.Popen(
                [
                    str(WRAPPER), "dossier", "--kernel", "foo", "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_path), "--json",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            p_a1 = subprocess.Popen(
                [
                    str(WRAPPER), "world-model", "add", "--file", str(wm_path),
                    "--target", "foo(int*)", "--id", "mp1", "--kind", "structural",
                    "--hypothesis", "h1", "--status", "FAIL",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            p_a2 = subprocess.Popen(
                [
                    str(WRAPPER), "world-model", "add", "--file", str(wm_path),
                    "--target", "foo(int*)", "--id", "mp2", "--kind", "structural",
                    "--hypothesis", "h2", "--status", "REJECT",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            for p in (p_dos, p_a1, p_a2):
                p.communicate(timeout=30)
            self.assertEqual(p_a1.returncode, 0)
            self.assertEqual(p_a2.returncode, 0)
            self.assertIn(p_dos.returncode, (0, 3))

            # Both mp1 and mp2 MUST survive on disk and block any subsequent dossier query!
            wm_disk = json.loads(wm_path.read_text(encoding="utf-8"))
            ids = {a["id"] for a in wm_disk["attempts"]}
            self.assertEqual(ids, {"mp1", "mp2"})
            p_q = _cli([
                "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_p), "--world-model", str(wm_path), "--json",
            ])
            self.assertEqual(p_q.returncode, 3)
            self.assertEqual(json.loads(p_q.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

    def test_p0_2_profile_overload_change_rejects_uncertain_bare_add_and_isolates_overloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm.json"
            prof_int = td_p / "prof_int.json"
            prof_flt = td_p / "prof_flt.json"
            dos_flt = td_p / "dos_flt.json"
            prof_int.write_text(json.dumps(_make_profile("foo(int*)")), encoding="utf-8")
            prof_flt.write_text(json.dumps(_make_profile("foo(float*)")), encoding="utf-8")

            # 1. Initialize world-model on foo(int*) via bare query
            p0 = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_int), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p0.returncode, 0)
            self.assertEqual(json.loads(p0.stdout)["canonical_kernel"], "foo(int*)")

            # 2. Profile switches to foo(float*); plain bare `world-model add --target foo` MUST FAIL with actionable hint!
            before_bytes = wm_p.read_bytes()
            p_bad = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo", "--id", "f1",
                "--kind", "structural", "--hypothesis", "h1", "--status", "FAIL",
            ])
            self.assertEqual(p_bad.returncode, 2)
            self.assertIn("--profile-json", p_bad.stderr)
            self.assertEqual(wm_p.read_bytes(), before_bytes)

            # 3. Negative control: --profile-json that does not contain requested target MUST FAIL!
            p_missing = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "nonexistent",
                "--profile-json", str(prof_flt), "--id", "x1",
                "--kind", "structural", "--hypothesis", "h", "--status", "FAIL",
            ])
            self.assertEqual(p_missing.returncode, 2)

            # 4. Run dossier on foo(float*) emitting --json-out, then record two failures bound to foo(float*)
            p_df = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_flt), "--world-model", str(wm_p),
                "--json-out", str(dos_flt), "--json",
            ])
            self.assertEqual(p_df.returncode, 0)
            self.assertEqual(json.loads(p_df.stdout)["canonical_kernel"], "foo(float*)")

            p_a1 = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo",
                "--dossier-json", str(dos_flt), "--id", "f1",
                "--kind", "structural", "--hypothesis", "h1", "--status", "FAIL",
            ])
            self.assertEqual(p_a1.returncode, 0, p_a1.stderr)
            self.assertEqual(json.loads(p_a1.stdout)["canonical_target"], "foo(float*)")

            p_a2 = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo",
                "--profile-json", str(prof_flt), "--id", "f2",
                "--kind", "structural", "--hypothesis", "h2", "--status", "REJECT",
            ])
            self.assertEqual(p_a2.returncode, 0, p_a2.stderr)
            self.assertEqual(json.loads(p_a2.stdout)["canonical_target"], "foo(float*)")
            self.assertEqual(json.loads(p_a2.stdout)["failed_structural_attempts"], 2)

            # 5. foo(float*) is now BLOCKED (2 failures), while independent foo(int*) stays ELIGIBLE (0 failures)!
            p_flt_blk = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_flt), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_flt_blk.returncode, 3)
            self.assertEqual(json.loads(p_flt_blk.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            p_int_ok = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_int), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_int_ok.returncode, 0)
            self.assertEqual(json.loads(p_int_ok.stdout)["gate"]["failed_structural_attempts"], 0)

            # 6. Parameterless qualified target (`ns::foo`) also rejected when `ns::foo(int*)` is tracked without source!
            wm_ns = td_p / "wm_ns.json"
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_ns), "--target", "ns::foo(int*)",
                    "--id", "n1", "--kind", "structural", "--hypothesis", "h1", "--status", "FAIL",
                ]).returncode,
                0,
            )
            p_ns_bad = _cli([
                "world-model", "add", "--file", str(wm_ns), "--target", "ns::foo",
                "--id", "n2", "--kind", "structural", "--hypothesis", "h2", "--status", "FAIL",
            ])
            self.assertEqual(p_ns_bad.returncode, 2)
            self.assertIn("--profile-json", p_ns_bad.stderr)

    def test_p0_3_persisted_aliases_disappearing_alias_dossier_bound_bare_only_and_mixed_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm_alias.json"
            prof_alias = td_p / "prof_alias.json"
            prof_no_alias = td_p / "prof_no_alias.json"
            prof_only_alias = td_p / "prof_only_alias.json"
            prof_bare = td_p / "prof_bare.json"
            dos_alias = td_p / "dos_alias.json"

            prof_alias.write_text(
                json.dumps(_make_profile("foo(int*)", proven_aliases=["stable_alias"])),
                encoding="utf-8",
            )
            prof_no_alias.write_text(json.dumps(_make_profile("foo(int*)")), encoding="utf-8")
            prof_only_alias.write_text(json.dumps(_make_profile("stable_alias")), encoding="utf-8")
            prof_bare.write_text(json.dumps(_make_profile("foo")), encoding="utf-8")

            # 1. Dossier with alias initializes persisted proven_alias_map and writes dossier JSON
            p0 = _cli([
                "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_alias), "--world-model", str(wm_p),
                "--json-out", str(dos_alias), "--json",
            ])
            self.assertEqual(p0.returncode, 0)
            d0 = json.loads(p0.stdout)
            self.assertIn("stable_alias", d0.get("proven_aliases", []))

            # 2. Dossier-bound alias add (`--target stable_alias --dossier-json dos_alias.json`) MUST SUCCEED!
            p1 = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "stable_alias",
                "--dossier-json", str(dos_alias), "--id", "al1",
                "--kind", "structural", "--hypothesis", "h1", "--status", "FAIL",
            ])
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertEqual(json.loads(p1.stdout)["canonical_target"], "foo(int*)")

            # 3. Second alias add WITHOUT --profile-json/--dossier-json resolves via persisted proven_alias_map!
            p2 = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "stable_alias",
                "--id", "al2", "--kind", "structural", "--hypothesis", "h2", "--status", "REJECT",
            ])
            self.assertEqual(p2.returncode, 0, p2.stderr)
            self.assertEqual(json.loads(p2.stdout)["canonical_target"], "foo(int*)")
            self.assertEqual(json.loads(p2.stdout)["failed_structural_attempts"], 2)

            # 4. Disappearing alias: profile with foo(int*) and NO proven_aliases STILL blocks (2 failures)!
            p_no_al = _cli([
                "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_no_alias), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_no_al.returncode, 3)
            self.assertEqual(json.loads(p_no_al.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # 5. Profile that ONLY reports `stable_alias` STILL blocks via persisted proven_alias_map!
            p_only_al = _cli([
                "dossier", "--kernel", "stable_alias", "--arch", "sm_120a",
                "--profile-json", str(prof_only_alias), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_only_al.returncode, 3)
            self.assertEqual(json.loads(p_only_al.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # 6. Bare-only profile (`foo`, no params, no aliases) after 2 full-signature failures MUST block!
            p_bare = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_bare), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_bare.returncode, 3)
            self.assertEqual(json.loads(p_bare.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            self.assertEqual(json.loads(p_bare.stdout)["gate"]["failed_structural_attempts"], 2)

            # 7. Adding a second overload `foo(float*)` makes bare-only `prof_bare.json` AMBIGUOUS -> fail closed!
            p_flt = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo(float*)",
                "--id", "fl1", "--kind", "structural", "--hypothesis", "hf", "--status", "KEEP",
            ])
            self.assertEqual(p_flt.returncode, 0, p_flt.stderr)
            p_bare_amb = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_bare), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_bare_amb.returncode, 3)
            self.assertEqual(json.loads(p_bare_amb.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # 8. Ambiguous persisted alias (same alias mapped to two overloads) fails closed on BOTH add and dossier!
            prof_flt_shared = td_p / "prof_flt_shared.json"
            prof_flt_shared.write_text(
                json.dumps(_make_profile("foo(float*)", proven_aliases=["stable_alias"])),
                encoding="utf-8",
            )
            p_bind_shared = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo(float*)",
                "--profile-json", str(prof_flt_shared), "--id", "fl2",
                "--kind", "structural", "--hypothesis", "hf2", "--status", "KEEP",
            ])
            self.assertEqual(p_bind_shared.returncode, 0, p_bind_shared.stderr)
            p_add_amb = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "stable_alias",
                "--id", "amb1", "--kind", "structural", "--hypothesis", "ha", "--status", "FAIL",
            ])
            self.assertEqual(p_add_amb.returncode, 2)
            p_dos_amb = _cli([
                "dossier", "--kernel", "stable_alias", "--arch", "sm_120a",
                "--profile-json", str(prof_only_alias), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_dos_amb.returncode, 3)
            self.assertEqual(json.loads(p_dos_amb.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # 9. Mixed history: historical bare `foo` + full `foo(int*)` sum to 2 and block `foo(int*)`!
            wm_mix = td_p / "wm_mix.json"
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_mix), "--target", "foo",
                    "--id", "m1", "--kind", "structural", "--hypothesis", "hb", "--status", "FAIL",
                ]).returncode,
                0,
            )
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_mix), "--target", "foo(int*)",
                    "--id", "m2", "--kind", "structural", "--hypothesis", "hi", "--status", "REJECT",
                ]).returncode,
                0,
            )
            p_mix = _cli([
                "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_no_alias), "--world-model", str(wm_mix), "--json",
            ])
            self.assertEqual(p_mix.returncode, 3)
            self.assertEqual(json.loads(p_mix.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            self.assertEqual(json.loads(p_mix.stdout)["gate"]["failed_structural_attempts"], 2)


class TestRecheck6_P1_DeviceSynonymsAndCaptureReconciliation(unittest.TestCase):
    """P1-1 (device synonyms across spec/receipt/bench/telemetry/cache) and P1-2 (CSV & replay reconciliation)."""

    def test_p1_1_device_synonyms_matching_and_conflicting_controls_zero_calls_and_cache_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            runner = _make_sim_runner(td_p / "sim_runner.py")
            call_log = td_p / "calls.jsonl"
            cache_p = td_p / "pick.json"
            fresh_cache = td_p / "fresh_pick.json"

            # 1. POSITIVE CONTROL: matching synonyms (`device_index=0, index=0`, `device_uuid=UUID_0, uuid=UUID_0`)
            spec_match = _make_spec(
                runner,
                device_extra={"device_index": 0, "index": 0, "device_uuid": UUID_0, "uuid": UUID_0},
            )
            spec_match_p = td_p / "spec_match.json"
            spec_match_p.write_text(json.dumps(spec_match), encoding="utf-8")
            rec_match_p = td_p / "rec_match.json"

            p_diff = _cli(
                ["diff-test", "--spec", str(spec_match_p), "--out", str(rec_match_p)],
                env_extra={"SIM_CALL_LOG": str(call_log)},
            )
            self.assertEqual(p_diff.returncode, 0, p_diff.stderr)
            rec_match = json.loads(rec_match_p.read_text(encoding="utf-8"))
            self.assertTrue(rec_match["eligible_for_pick"])

            p_pick = _cli(
                [
                    "pick", "--spec", str(spec_match_p), "--diff-receipt", str(rec_match_p),
                    "--rounds", "3", "--warmup", "2", "--l2-flush-mib", "192",
                    "--cache", str(cache_p),
                ],
                env_extra={"SIM_CALL_LOG": str(call_log)},
            )
            self.assertEqual(p_pick.returncode, 0, p_pick.stderr)
            pick_ok = json.loads(p_pick.stdout)
            self.assertEqual(pick_ok["status"], "PICKED")
            self.assertEqual(pick_ok["winner_label"], "vec4")
            self.assertTrue(cache_p.is_file())
            baseline_cache_bytes = cache_p.read_bytes()

            # Positive read-pick with matching synonyms
            p_rp_ok = _cli([
                "read-pick",
                "--spec-id", spec_match["id"],
                "--sm", "sm_120a",
                "--spec", str(spec_match_p),
                "--workload-digest", pick_ok["workload_digest"],
                "--expected-sha256", pick_ok["winner_binary_sha256"],
                "--cache", str(cache_p),
            ])
            self.assertEqual(p_rp_ok.returncode, 0, p_rp_ok.stderr)
            self.assertTrue(json.loads(p_rp_ok.stdout)["found"])

            # 2. NEGATIVE CONTROLS ON SPEC SYNONYMS: zero runner calls, fresh cache untouched, populated cache unchanged!
            bad_device_extras = [
                {"device_index": 0, "index": 1, "device_uuid": UUID_0, "uuid": UUID_0},
                {"device_index": 0, "index": "bad", "device_uuid": UUID_0},
                {"device_index": 0, "index": True, "device_uuid": UUID_0},
                {"device_index": 0, "index": None, "device_uuid": UUID_0},
                {"device_index": 0, "device_uuid": UUID_0, "uuid": UUID_1},
                {"device_index": 0, "device_uuid": UUID_0, "uuid": "N/A"},
                {"device_index": 0, "device_uuid": UUID_0, "uuid": None},
            ]
            for idx_case, bad_extra in enumerate(bad_device_extras):
                bad_spec_p = td_p / f"bad_spec_{idx_case}.json"
                bad_spec_p.write_text(json.dumps(_make_spec(runner, device_extra=bad_extra)), encoding="utf-8")
                zero_log = td_p / f"zero_calls_{idx_case}.jsonl"

                # diff-test rejects before ANY runner call
                pd = _cli(
                    ["diff-test", "--spec", str(bad_spec_p)],
                    env_extra={"SIM_CALL_LOG": str(zero_log)},
                )
                self.assertEqual(pd.returncode, 2, f"case {idx_case}: {bad_extra}")
                self.assertFalse(zero_log.exists(), f"diff-test invoked runner on conflicting synonyms {bad_extra}")

                # pick rejects before ANY warmup/bench call on fresh cache AND populated cache
                for c_target, existed in ((fresh_cache, False), (cache_p, True)):
                    pp = _cli(
                        [
                            "pick", "--spec", str(bad_spec_p), "--diff-receipt", str(rec_match_p),
                            "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "192",
                            "--cache", str(c_target),
                        ],
                        env_extra={"SIM_CALL_LOG": str(zero_log)},
                    )
                    self.assertEqual(pp.returncode, 2, f"pick case {idx_case}: {bad_extra}")
                    self.assertFalse(zero_log.exists(), f"pick invoked runner on conflicting synonyms {bad_extra}")
                    if existed:
                        self.assertEqual(cache_p.read_bytes(), baseline_cache_bytes)
                    else:
                        self.assertFalse(fresh_cache.exists())

                # read-pick rejects conflicting spec synonyms
                prp = _cli([
                    "read-pick",
                    "--spec-id", spec_match["id"],
                    "--sm", "sm_120a",
                    "--spec", str(bad_spec_p),
                    "--workload-digest", pick_ok["workload_digest"],
                    "--expected-sha256", pick_ok["winner_binary_sha256"],
                    "--cache", str(cache_p),
                ])
                self.assertEqual(prp.returncode, 1, f"read-pick accepted conflicting synonyms {bad_extra}")

            # 3. NEGATIVE CONTROLS ON RUNNER & TELEMETRY SYNONYMS (populated cache stays byte-for-byte unchanged!)
            for name, sim_cfg in (
                ("diff_runner_conflicting_index", {"diff_extra": {"index": 1}}),
                ("diff_runner_conflicting_uuid", {"diff_extra": {"uuid": UUID_1}}),
            ):
                p_dr = _cli(
                    ["diff-test", "--spec", str(spec_match_p)],
                    env_extra={"SIM_CFG": json.dumps(sim_cfg)},
                )
                self.assertEqual(p_dr.returncode, 2, name)

            for name, sim_cfg in (
                ("bench_runner_conflicting_index", {"bench_extra": {"index": 1}}),
                ("bench_runner_invalid_index", {"bench_extra": {"index": "bad"}}),
                ("bench_runner_conflicting_uuid", {"bench_extra": {"uuid": UUID_1}}),
                ("bench_telem_conflicting_block_uuid", {"bench_extra": {"telemetry": {"device_uuid": UUID_1}}}),
                ("bench_telem_invalid_block_uuid", {"bench_extra": {"telemetry": {"uuid": "N/A"}}}),
            ):
                p_br = _cli(
                    [
                        "pick", "--spec", str(spec_match_p), "--diff-receipt", str(rec_match_p),
                        "--rounds", "2", "--warmup", "1", "--l2-flush-mib", "192",
                        "--cache", str(cache_p),
                    ],
                    env_extra={"SIM_CFG": json.dumps(sim_cfg)},
                )
                self.assertEqual(p_br.returncode, 2, name)
                self.assertEqual(json.loads(p_br.stdout)["status"], "REFUSED_RUNNER_MISMATCH", name)
                self.assertEqual(cache_p.read_bytes(), baseline_cache_bytes)

            # 4. Tampered cache entry with conflicting device synonyms rejected by read-pick
            bad_cache = td_p / "bad_cache.json"
            cdata = json.loads(baseline_cache_bytes.decode("utf-8"))
            sm_bucket = cdata["by_sm"]["sm_120a"]
            key = next(iter(sm_bucket))
            ent = copy.deepcopy(sm_bucket[key])
            ent["device"]["index"] = 1  # Conflicts with device_index=0!
            ent["entry_sha256"] = _compute_cache_entry_sha256(ent)
            sm_bucket[key] = ent
            bad_cache.write_text(json.dumps(cdata, indent=2), encoding="utf-8")
            self.assertIsNone(
                read_pick(
                    spec_id=spec_match["id"],
                    sm_arch="sm_120a",
                    workload_digest=pick_ok["workload_digest"],
                    expected_winner_sha256=pick_ok["winner_binary_sha256"],
                    manifest_sha256=pick_ok["manifest_sha256"],
                    cache_path=bad_cache,
                )
            )

    def test_p1_2_nsys_csv_multi_column_reconciliation_and_replay_block_vs_threads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. POSITIVE CSV CONTROLS: matching DymSMem/DynSMem across units + matching duplicate GrdX + matching StcSMem
            csv_ok = td_p / "nsys_ok.csv"
            csv_ok.write_text(
                "Start (ns),Duration (ns),GrdX,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,StcSMem (KB),StcSMem (B),DymSMem (KB),DynSMem (B),Name\n"
                "1000,50000,8,8,1,1,128,1,1,1,1000,0.512,512,k_si_match\n"
                "60000,50000,4,4,2,1,256,1,1,0,0,1.024,1024,k_kib_check\n",
                encoding="utf-8",
            )
            cap_ok_p = td_p / "cap_ok.json"
            p_cap_ok = _cli(["capture", "--from-nsys", str(csv_ok), "--out", str(cap_ok_p)])
            self.assertEqual(p_cap_ok.returncode, 0, p_cap_ok.stderr)
            cap_ok = json.loads(cap_ok_p.read_text(encoding="utf-8"))
            self.assertTrue(cap_ok["ok"])
            by_k = {e["kernel"]: e for e in cap_ok["entries"]}
            self.assertEqual(by_k["k_si_match"]["shared_mem_bytes"], 512)
            self.assertEqual(by_k["k_si_match"]["static_shared_mem_bytes"], 1000)
            self.assertEqual(by_k["k_kib_check"]["shared_mem_bytes"], 1024)

            # Also verify KiB vs B agreement (1 KiB == 1024 B)
            csv_kib = td_p / "nsys_kib.csv"
            csv_kib.write_text(
                "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (KiB),DynSMem (B),Name\n"
                "1000,50000,4,1,1,128,1,1,1,1024,k_kib_exact\n",
                encoding="utf-8",
            )
            res_kib = capture_from_nsys_csv(csv_kib)
            self.assertTrue(res_kib["ok"])
            self.assertEqual(res_kib["entries"][0]["shared_mem_bytes"], 1024)

            # 2. NEGATIVE CSV CONTROLS: conflicting DymSMem vs DynSMem, unit-mismatch KiB vs B, duplicate cols, StcSMem conflict
            bad_csvs = {
                "dym_vs_dyn_bytes": (
                    "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (B),DynSMem (B),Name\n"
                    "1000,50000,4,1,1,128,1,1,512,4096,k_bad\n"
                ),
                "kib_vs_si_1000": (
                    "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (KiB),DynSMem (B),Name\n"
                    "1000,50000,4,1,1,128,1,1,1,1000,k_bad\n"
                ),
                "dup_dym_smem_conflict": (
                    "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (B),DymSMem (B),Name\n"
                    "1000,50000,4,1,1,128,1,1,512,1024,k_bad\n"
                ),
                "dup_grdx_conflict": (
                    "Start (ns),Duration (ns),GrdX,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (B),Name\n"
                    "1000,50000,4,8,1,1,128,1,1,512,k_bad\n"
                ),
                "stc_smem_conflict": (
                    "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,StcSMem (B),StcSMem (KB),DymSMem (B),Name\n"
                    "1000,50000,4,1,1,128,1,1,512,1,512,k_bad\n"
                ),
                "unrecognized_smem_unit": (
                    "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (GB),Name\n"
                    "1000,50000,4,1,1,128,1,1,1,k_bad\n"
                ),
            }
            for tag, content in bad_csvs.items():
                p_bad_csv = td_p / f"{tag}.csv"
                p_bad_csv.write_text(content, encoding="utf-8")
                pr = _cli(["capture", "--from-nsys", str(p_bad_csv)])
                self.assertEqual(pr.returncode, 1, f"{tag} should fail CLI capture")
                out = json.loads(pr.stdout)
                self.assertFalse(out["ok"], tag)
                self.assertIsNone(out["shapes_digest"], tag)

            # 3. JSONL & Manifest & Replay `block` vs `threads` reconciliation!
            jl_ok = td_p / "cap_ok.jsonl"
            jl_ok.write_text(
                json.dumps({"kernel": "k1", "grid": [4, 1, 1], "block": [128, 1, 1], "threads": [128, 1, 1], "shared_mem_bytes": 512}) + "\n"
                + json.dumps({"kernel": "k2", "grid": [8, 1, 1], "block": [256, 1, 1], "shared_mem_bytes": 0}) + "\n",
                encoding="utf-8",
            )
            man_ok = capture_from_jsonl_file(jl_ok)
            self.assertTrue(man_ok["ok"])
            self.assertEqual(len(man_ok["entries"]), 2)

            # Conflicting block vs threads or null threads in JSONL rejected
            jl_bad = td_p / "cap_bad.jsonl"
            jl_bad.write_text(
                json.dumps({"kernel": "k1", "grid": [4, 1, 1], "block": [128, 1, 1], "threads": [32, 1, 1], "shared_mem_bytes": 512}) + "\n",
                encoding="utf-8",
            )
            self.assertFalse(capture_from_jsonl_file(jl_bad)["ok"])

            # Manifest with conflicting `threads` injected rejected before replay runs
            man_bad = copy.deepcopy(man_ok)
            man_bad["entries"][0]["threads"] = [32, 1, 1]
            self.assertTrue(validate_capture_manifest(man_bad))
            called = {"n": 0}

            def count_runner(cmd, env):
                called["n"] += 1
                return 0, json.dumps({"ok": True}), ""

            rep_man_bad = replay_capture(man_bad, replay_cmd_template=["echo", "{kernel}"], runner=count_runner)
            self.assertFalse(rep_man_bad["ok"])
            self.assertEqual(called["n"], 0)

            # Replay receipt with matching `block` AND `threads` -> PASS (2/2)!
            def runner_match(cmd, env):
                k = cmd[1]
                sid = cmd[2]
                blk = [int(x) for x in cmd[3].split(",")]
                return 0, json.dumps({"ok": True, "kernel": k, "shape_id": sid, "block": blk, "threads": blk}), ""

            rep_ok = replay_capture(
                man_ok,
                replay_cmd_template=["sim", "{kernel}", "{shape_id}", "{block}"],
                runner=runner_match,
            )
            self.assertTrue(rep_ok["ok"])
            self.assertEqual(rep_ok["verified_count"], 2)

            # Replay receipt with `block=[128,1,1]` and contradictory `threads=[32,1,1]` (EVEN WITH valid shape_id!) -> FAIL (0/2)!
            def runner_conflict_threads(cmd, env):
                k = cmd[1]
                sid = cmd[2]
                blk = [int(x) for x in cmd[3].split(",")]
                return 0, json.dumps({"ok": True, "kernel": k, "shape_id": sid, "block": blk, "threads": [32, 1, 1]}), ""

            rep_bad = replay_capture(
                man_ok,
                replay_cmd_template=["sim", "{kernel}", "{shape_id}", "{block}"],
                runner=runner_conflict_threads,
            )
            self.assertFalse(rep_bad["ok"])
            self.assertEqual(rep_bad["verified_count"], 0)
            self.assertTrue(all("threads" in (r.get("error") or "") for r in rep_bad["results"]))

            # Replay receipt with null/invalid `threads` -> FAIL (0/2)!
            def runner_null_threads(cmd, env):
                k = cmd[1]
                sid = cmd[2]
                blk = [int(x) for x in cmd[3].split(",")]
                return 0, json.dumps({"ok": True, "kernel": k, "shape_id": sid, "block": blk, "threads": None}), ""

            rep_null = replay_capture(
                man_ok,
                replay_cmd_template=["sim", "{kernel}", "{shape_id}", "{block}"],
                runner=runner_null_threads,
            )
            self.assertFalse(rep_null["ok"])
            self.assertEqual(rep_null["verified_count"], 0)


if __name__ == "__main__":
    unittest.main()
