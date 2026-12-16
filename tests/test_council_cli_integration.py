"""Offline CLI integration tests for Wave 2A wiring across all cuda-xray subcommands."""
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
from unittest import mock

from cuda_xray.cli import build_parser, main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        rc = cli_main(argv)
    return rc, buf_out.getvalue(), buf_err.getvalue()


def _create_minimal_nsys_sqlite(path: Path) -> None:
    """Create a tiny valid Nsight Systems SQLite fixture for offline CLI capture/profile/trace tests."""
    conn = sqlite3.connect(str(path))
    cur = conn.cursor()
    cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    cur.execute("CREATE TABLE TARGET_INFO_GPU (id INTEGER PRIMARY KEY, name TEXT, uuid TEXT)")
    cur.execute(
        """
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER,
            end INTEGER,
            deviceId INTEGER,
            streamId INTEGER,
            gridX INTEGER,
            gridY INTEGER,
            gridZ INTEGER,
            blockX INTEGER,
            blockY INTEGER,
            blockZ INTEGER,
            staticSharedMemory INTEGER,
            dynamicSharedMemory INTEGER,
            shortName INTEGER,
            demangledName INTEGER,
            mangledName INTEGER,
            globalPid INTEGER,
            graphId INTEGER
        )
        """
    )
    cur.execute("INSERT INTO StringIds VALUES (1, 'rmsnorm_f16')")
    cur.execute("INSERT INTO StringIds VALUES (2, 'rmsnorm_f16(float const*, float*, int)')")
    cur.execute("INSERT INTO StringIds VALUES (3, '_Z11rmsnorm_f16PKfPfi')")
    cur.execute("INSERT INTO TARGET_INFO_GPU VALUES (0, 'NVIDIA GeForce RTX 5090', 'GPU-50900000-0000-0000-0000-000000000000')")
    # 50 ms exclusive GPU time inside a 100 ms app wall => 50% E2E share
    pid = (12345 << 24)
    cur.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (1_000_000, 51_000_000, 0, 7, 128, 1, 1, 256, 1, 1, 0, 1024, 1, 2, 3, pid, 0),
    )
    conn.commit()
    conn.close()


class TestCouncilCLIIntegration(unittest.TestCase):
    """End-to-end offline verification of all Wave 2A CLI subcommands, flags, and guardrails."""

    def test_chip_info_brief_sizes_and_conflict_rejection(self) -> None:
        rc_list, out_list, err_list = _run_cli(["chip-info", "--list", "--brief"])
        self.assertEqual(rc_list, 0, err_list)
        self.assertLess(len(out_list.encode("utf-8")), 5120, f"chip-info --list --brief exceeded 5 KB: {len(out_list)}")
        d_list = json.loads(out_list)
        self.assertTrue(d_list["curated_reference"]["brief"])
        self.assertEqual(d_list["curated_reference"]["total_skus"], 111)

        rc_arch, out_arch, err_arch = _run_cli(["chip-info", "--arch", "sm_120a", "--brief"])
        self.assertEqual(rc_arch, 0, err_arch)
        self.assertLess(len(out_arch.encode("utf-8")), 5120, f"chip-info --arch sm_120a --brief exceeded 5 KB: {len(out_arch)}")
        d_arch = json.loads(out_arch)
        self.assertTrue(d_arch["curated_reference"]["brief"])

        # Conflicting --chip + --arch must fail closed with exit 1 and structured JSON error
        rc_conf, _, err_conf = _run_cli(["chip-info", "--chip", "rtx_4090", "--arch", "sm_86"])
        self.assertEqual(rc_conf, 1)
        err_obj = json.loads(err_conf)
        self.assertFalse(err_obj["ok"])
        self.assertIn("sm_89", err_obj["error"])

        # --brief + --full mutually exclusive -> exit 1
        rc_bf, _, err_bf = _run_cli(["chip-info", "--list", "--brief", "--full"])
        self.assertEqual(rc_bf, 1)
        self.assertFalse(json.loads(err_bf)["ok"])

    def test_toolchain_one_sided_compare_and_sm90_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_tc = tmp / "parent.json"
            c_tc = tmp / "cand.json"
            p_tc.write_text(json.dumps({"cuda_version": "13.1.115", "sm_arch": "sm_90"}), encoding="utf-8")
            c_tc.write_text(json.dumps({"cuda_version": "13.1.115", "sm_arch": "sm_90"}), encoding="utf-8")

            # One-sided --compare-parent must exit 1 (never silently run discovery)
            rc_one, out_one, err_one = _run_cli(["toolchain", "--compare-parent", str(p_tc)])
            self.assertEqual(rc_one, 1)
            self.assertEqual(out_one.strip(), "")
            self.assertFalse(json.loads(err_one)["ok"])
            self.assertIn("--compare-candidate", json.loads(err_one)["error"])

            # One-sided --compare-candidate must also exit 1
            rc_one2, _, err_one2 = _run_cli(["toolchain", "--compare-candidate", str(c_tc)])
            self.assertEqual(rc_one2, 1)
            self.assertIn("--compare-parent", json.loads(err_one2)["error"])

            # Unsupported sm_90 in compare receipts must fail closed (exit 1)
            rc_sm90, _, err_sm90 = _run_cli(["toolchain", "--compare-parent", str(p_tc), "--compare-candidate", str(c_tc)])
            self.assertEqual(rc_sm90, 1)
            self.assertIn("sm_90", json.loads(err_sm90)["error"])

    def test_replay_flag_order_filters_and_out_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = tmp / "trace.sqlite"
            _create_minimal_nsys_sqlite(db)
            cap_p = tmp / "capture.json"
            rc_cap, out_cap, err_cap = _run_cli(["capture", "--from-nsys-sqlite", str(db), "--engine", "test_eng", "--out", str(cap_p)])
            self.assertEqual(rc_cap, 0, err_cap)
            cap_sum = json.loads(out_cap)
            self.assertTrue(cap_sum["ok"])
            self.assertEqual(cap_sum["entry_count"], 1)
            self.assertEqual(cap_sum["out"], str(cap_p))
            cap_full = json.loads(cap_p.read_text(encoding="utf-8"))
            sid = cap_full["entries"][0]["shape_id"]

            # Flags AFTER positional capture_json (C15 fix)
            rep_out1 = tmp / "replay1.json"
            rc_r1, out_r1, err_r1 = _run_cli([
                "replay", str(cap_p), "--out", str(rep_out1), "--kernel", "rmsnorm", "--shape-id", sid, "--smem", "1024", "--json", "--",
                sys.executable, "-c",
                'import json, sys; print(json.dumps({"ok": True, "kernel": sys.argv[1], "shape_id": sys.argv[2]}))',
                "{kernel}", "{shape_id}",
            ])
            self.assertEqual(rc_r1, 0, err_r1 + out_r1)
            self.assertTrue(rep_out1.is_file())
            self.assertTrue(json.loads(out_r1)["verified"])
            self.assertEqual(json.loads(rep_out1.read_text(encoding="utf-8"))["verified_count"], 1)

            # Backward-compatible flags BEFORE positional capture_json
            rep_out2 = tmp / "replay2.json"
            rc_r2, out_r2, err_r2 = _run_cli([
                "replay", "--out", str(rep_out2), "--allow-unverified", str(cap_p), "--",
                sys.executable, "-c", "print('ok')",
            ])
            self.assertEqual(rc_r2, 0, err_r2 + out_r2)
            self.assertTrue(rep_out2.is_file())
            self.assertEqual(json.loads(out_r2)["passed_count"], 1)

            # Option-like arguments after -- (e.g. --custom-opt, --help) must pass through untouched
            rep_out3 = tmp / "replay3.json"
            rc_r3, out_r3, err_r3 = _run_cli([
                "replay", str(cap_p), "--out", str(rep_out3), "--json", "--",
                sys.executable, "-c",
                'import json, sys; print(json.dumps({"ok": sys.argv[3:] == ["--custom-opt", "--help"], "kernel": sys.argv[1], "shape_id": sys.argv[2]}))',
                "{kernel}", "{shape_id}", "--custom-opt", "--help",
            ])
            self.assertEqual(rc_r3, 0, err_r3 + out_r3)
            self.assertTrue(json.loads(out_r3)["verified"])

            # Empty remainder after -- still fails closed with exit code 2
            rc_empty, _, err_empty = _run_cli(["replay", str(cap_p), "--json", "--"])
            self.assertEqual(rc_empty, 2)
            self.assertIn("replay requires a command template after --", err_empty)

    def test_dossier_chip_arch_derivation_ncu_launch_id_and_manual_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ncu_csv = tmp / "ncu.csv"
            ncu_csv.write_text(
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                '"0","demo_k","gpu__time_duration.sum","us","200.0"\n'
                '"0","demo_k","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","40.0"\n'
                '"0","demo_k","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","45.0"\n'
                '"0","demo_k","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","20.0"\n'
                '"1","demo_k","gpu__time_duration.sum","us","220.0"\n'
                '"1","demo_k","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","94.0"\n'
                '"1","demo_k","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","95.0"\n'
                '"1","demo_k","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","30.0"\n',
                encoding="utf-8",
            )
            prof_p = tmp / "profile.json"
            rc_p, _, err_p = _run_cli(["profile", "--ncu-csv", str(ncu_csv), "--chip", "rtx_4090", "--out", str(prof_p)])
            self.assertEqual(rc_p, 0, err_p)

            wm_p = tmp / "wm.json"
            # 1. --chip rtx_4090 without --arch derives sm_89 automatically; --ncu-launch-id 0 picks 40% SOL launch -> PASS
            rc_d0, out_d0, err_d0 = _run_cli([
                "dossier", "--kernel", "demo_k", "--chip", "rtx_4090",
                "--profile-json", str(prof_p), "--ncu-launch-id", "0",
                "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(rc_d0, 0, err_d0 + out_d0)
            d0 = json.loads(out_d0)
            self.assertEqual(d0["arch"], "sm_89")
            self.assertTrue(d0["authorized"])

            # 2. --ncu-launch-id 1 picks 95% SOL launch -> BLOCK_SOL_SATURATED (exit 3)
            rc_d1, out_d1, _ = _run_cli([
                "dossier", "--kernel", "demo_k", "--chip", "rtx_4090",
                "--profile-json", str(prof_p), "--ncu-launch-id", "1",
                "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(rc_d1, 3)
            self.assertEqual(json.loads(out_d1)["gate"]["status"], "BLOCK_SOL_SATURATED")

            # 3. Conflicting --chip rtx_4090 + --arch sm_86 -> fail closed (non-zero)
            rc_bad, _, err_bad = _run_cli([
                "dossier", "--kernel", "demo_k", "--chip", "rtx_4090", "--arch", "sm_86",
                "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
            ])
            self.assertNotEqual(rc_bad, 0)
            self.assertIn("sm_89", json.loads(err_bad)["error"])

            # 4. --diagnostic-manual-override marks authorized=False (exit 3)
            rc_man, out_man, _ = _run_cli([
                "dossier", "--kernel", "demo_k", "--chip", "rtx_4090",
                "--sol-bw-pct", "40", "--e2e-share-pct", "20",
                "--diagnostic-manual-override", "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(rc_man, 3)
            d_man = json.loads(out_man)
            self.assertFalse(d_man["authorized"])

            # 5. profile --nsys-csv + --app-wall-ms fails closed non-zero
            nsys_csv = tmp / "nsys.csv"
            nsys_csv.write_text("Start (ns),End (ns),Name\n0,100000,demo_k\n", encoding="utf-8")
            rc_csv, _, err_csv = _run_cli(["profile", "--nsys-csv", str(nsys_csv), "--app-wall-ms", "10.0"])
            self.assertNotEqual(rc_csv, 0)
            self.assertIn("--nsys-sqlite", json.loads(err_csv)["error"])

    def test_profile_new_flags_and_shlex_split_forwarding(self) -> None:
        captured: dict = {}

        def _fake_run_profile(**kwargs):
            captured.update(kwargs)
            return {"schema": "cuda-xray-profile/1", "ok": True, "chip": kwargs.get("chip"), "missing_metrics": [], "errors": []}

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_p = tmp / "prof.json"
            with mock.patch("cuda_xray.cli.run_profile", side_effect=_fake_run_profile):
                rc, out, err = _run_cli([
                    "profile",
                    "--chip", "rtx_5090",
                    "--launch-skip", "5",
                    "--launch-count", "20",
                    "--emit-wall-receipt", str(tmp / "wall.json"),
                    "--keep-sqlite", str(tmp / "kept.sqlite"),
                    "--child-device-uuid", "GPU-1111",
                    "--child-workload", "decode_128",
                    "--child-iters", "4",
                    "--child-binary-sha256", "a" * 64,
                    "--fallback-cmd", 'python3 -c "print(\'hello world\')" --arg "with spaces"',
                    "--out", str(out_p),
                    "--", "./engine", "--flag", "1",
                ])
            self.assertEqual(rc, 0, err)
            self.assertTrue(out_p.is_file())
            self.assertTrue(json.loads(out)["ok"])
            self.assertEqual(captured["launch_skip"], 5)
            self.assertEqual(captured["launch_count"], 20)
            self.assertEqual(captured["emit_wall_receipt_path"], str(tmp / "wall.json"))
            self.assertEqual(captured["keep_sqlite_path"], str(tmp / "kept.sqlite"))
            self.assertEqual(captured["child_device_uuid"], "GPU-1111")
            self.assertEqual(captured["child_workload"], "decode_128")
            self.assertEqual(captured["child_iters"], 4)
            self.assertEqual(captured["child_binary_sha256"], "a" * 64)
            self.assertEqual(
                captured["fallback_cmd"],
                ["python3", "-c", "print('hello world')", "--arg", "with spaces"],
            )
            self.assertEqual(captured["cmd"], ["./engine", "--flag", "1"])

    def test_world_model_add_fusion_byte_volume_algorithmic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wm_p = Path(td) / "wm.json"
            for idx, kind in enumerate(("fusion", "byte_volume", "algorithmic")):
                rc, out, err = _run_cli([
                    "world-model", "add",
                    "--file", str(wm_p),
                    "--target", "rmsnorm_f16",
                    "--id", f"a{idx}",
                    "--kind", kind,
                    "--hypothesis", f"test {kind}",
                    "--status", "KEEP",
                    "--arch", "sm_120a",
                ])
                self.assertEqual(rc, 0, err)
                self.assertEqual(json.loads(out)["attempts"], idx + 1)

    def test_pick_new_flags_forwarding(self) -> None:
        captured: dict = {}

        def _fake_run_pick(spec, **kwargs):
            captured.update(kwargs)
            return {"schema": "cuda-xray-pick/1", "ok": True, "status": "PICKED", "winner_label": "v1", "cache_written": False}

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec_p = tmp / "spec.json"
            spec_p.write_text(json.dumps({"id": "demo", "variants": []}), encoding="utf-8")
            out_p = tmp / "pick_out.json"
            with mock.patch("cuda_xray.cli.run_pick", side_effect=_fake_run_pick):
                rc, out, err = _run_cli([
                    "pick",
                    "--spec", str(spec_p),
                    "--diff-receipt", str(tmp / "diff.json"),
                    "--auto-telemetry",
                    "--rotate-schedule",
                    "--preflight-gpu",
                    "--gpu-lock-path", str(tmp / "gpu.lock"),
                    "--out", str(out_p),
                ])
            self.assertEqual(rc, 0, err)
            self.assertTrue(captured["auto_telemetry"])
            self.assertTrue(captured["rotate_schedule"])
            self.assertTrue(captured["check_gpu_preflight"])
            self.assertEqual(captured["gpu_lock_path"], str(tmp / "gpu.lock"))
            self.assertTrue(out_p.is_file())
            self.assertEqual(json.loads(out)["winner_label"], "v1")

    def test_worker_status_analyze_trace_and_llmprobe_cli_dispatch(self) -> None:
        # 1. worker-status dispatch (mocked offline so zero real GPU query occurs)
        with mock.patch(
            "cuda_xray.cli.check_gpu_status",
            return_value={"schema": "cuda-xray-gpu-guard/1", "ok": True, "busy": False, "safe_to_benchmark": True, "reasons": []},
        ) as m_ws:
            rc_ws, out_ws, err_ws = _run_cli(["worker-status", "--device-index", "0", "--max-util-pct", "10", "--json"])
            self.assertEqual(rc_ws, 0, err_ws)
            self.assertTrue(json.loads(out_ws)["safe_to_benchmark"])
            m_ws.assert_called_once_with(device_index=0, device_uuid=None, lock_path=None, max_util_pct=10.0)

        # 2. analyze-trace end-to-end offline (testing both --profile/--source-root and --profile-json/--src-dir aliases)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src_dir = tmp / "src"
            src_dir.mkdir()
            (src_dir / "norm.cu").write_text(
                "__global__ void rmsnorm_f16(const float* x, float* y, int n) {\n  if (threadIdx.x < n) y[threadIdx.x] = x[threadIdx.x];\n}\n",
                encoding="utf-8",
            )
            db = tmp / "trace.sqlite"
            _create_minimal_nsys_sqlite(db)
            prof_p = tmp / "profile.json"
            rc_pr, _, err_pr = _run_cli(["profile", "--nsys-sqlite", str(db), "--app-wall-ms", "100.0", "--out", str(prof_p)])
            self.assertEqual(rc_pr, 0, err_pr)

            trace_out = tmp / "trace_map.json"
            rc_at, out_at, err_at = _run_cli([
                "analyze-trace", "--profile-json", str(prof_p), "--src-dir", str(src_dir),
                "--chip", "rtx_5090", "--top-n", "5", "--out", str(trace_out), "--json",
            ])
            self.assertEqual(rc_at, 0, err_at + out_at)
            at_sum = json.loads(out_at)
            self.assertTrue(at_sum["ok"])
            self.assertEqual(at_sum["matched_hotspot_count"], 1)
            at_full = json.loads(trace_out.read_text(encoding="utf-8"))
            self.assertEqual(at_full["hotspots"][0]["base_name"], "rmsnorm_f16")

            # Also verify --profile and --source-root alias names parse identically
            rc_at2, out_at2, err_at2 = _run_cli([
                "analyze-trace", "--profile", str(prof_p), "--source-root", str(src_dir), "--top-n", "3",
            ])
            self.assertEqual(rc_at2, 0, err_at2)
            self.assertEqual(json.loads(out_at2)["matched_hotspot_count"], 1)

            # 3. llmprobe AND engine-benchmark alias offline CLI run with mock local scripts
            base_scr = tmp / "base_eng.py"
            cand_scr = tmp / "cand_eng.py"
            base_scr.write_text('import json; print(json.dumps({"decode_tok_s": 100.0, "wall_ms": 50.0, "output_text": "hello"}))\n', encoding="utf-8")
            cand_scr.write_text('import json; print(json.dumps({"decode_tok_s": 135.0, "wall_ms": 37.0, "output_text": "hello"}))\n', encoding="utf-8")
            prompts_file = tmp / "prompts.txt"
            prompts_file.write_text("Explain CUDA warp scheduling.\n", encoding="utf-8")

            lp_out = tmp / "llmprobe.json"
            rc_lp, out_lp, err_lp = _run_cli([
                "llmprobe",
                "--baseline-cmd", f"{sys.executable} {base_scr}",
                "--candidate-cmd", f"{sys.executable} {cand_scr}",
                "--prompts-file", str(prompts_file),
                "--warmup", "1",
                "--blocks", "2",
                "--rotate-schedule",
                "--require-exact-output-match",
                "--out", str(lp_out),
                "--json",
            ])
            self.assertEqual(rc_lp, 0, err_lp + out_lp)
            lp_sum = json.loads(out_lp)
            self.assertTrue(lp_sum["ok"])
            self.assertEqual(lp_sum["status"], "CANDIDATE_FASTER")
            self.assertTrue(lp_out.is_file())

            # engine-benchmark alias with --rounds alias
            rc_eb, out_eb, err_eb = _run_cli([
                "engine-benchmark",
                "--baseline-cmd", f"{sys.executable} {base_scr}",
                "--candidate-cmd", f"{sys.executable} {cand_scr}",
                "--prompts", "Hello world",
                "--warmup", "0",
                "--rounds", "2",
            ])
            self.assertEqual(rc_eb, 0, err_eb + out_eb)
            self.assertEqual(json.loads(out_eb)["status"], "CANDIDATE_FASTER")

    def test_help_smoke_for_all_new_subcommands(self) -> None:
        parser = build_parser()
        for subcmd in ("worker-status", "analyze-trace", "llmprobe", "engine-benchmark", "chip-info", "toolchain", "profile", "capture", "replay", "dossier"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as sysex:
                    parser.parse_args([subcmd, "--help"])
            self.assertEqual(sysex.exception.code, 0, f"--help failed for {subcmd}")

        # Verify launcher script smoke offline
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        proc = subprocess.run([str(WRAPPER), "chip-info", "--list", "--brief"], capture_output=True, text=True, env=env, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertLess(len(proc.stdout.encode("utf-8")), 5120)


if __name__ == "__main__":
    unittest.main()
