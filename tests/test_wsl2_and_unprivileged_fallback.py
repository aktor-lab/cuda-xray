"""Offline unit tests for WSL2 detection, Windows-vs-Linux ERR_NVGPUCTRPERM remediation,
nsys 0-kernel handling & WSL2-safe flags, and UNPRIVILEGED_TIMING_ONLY fallback across
toolchain, profiler, capture, dossier, CLI, and native/cuda_xray_hook.h (100% CPU-only).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest

from cuda_xray.capture import capture_from_jsonl_file, capture_from_nsys_csv, capture_from_nsys_sqlite
from cuda_xray.cli import _summarize_for_out
from cuda_xray.dossier import STRICT_MAX_DOSSIER_BYTES, build_dossier, record_attempt
from cuda_xray.profiler import (
    EXPECTED_NCU_METRICS,
    build_nsys_profile_cmd,
    parse_ncu_csv,
    parse_nsys_sqlite,
    parse_nsys_timeline,
    run_profile,
)
from cuda_xray.toolchain import (
    check_wsl2_cuda_traps,
    detect_environment_diagnostics,
    detect_toolchain,
    detect_wsl2,
    ncu_permission_remediation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "src" / "cuda_xray" / "native"


def _make_zero_kernel_sqlite(
    path: Path,
    *,
    include_kernel_table: bool,
    runtime_rows: int = 3,
) -> None:
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        con.execute("INSERT INTO StringIds VALUES (1, 'cudaLaunchKernel')")
        if runtime_rows > 0:
            con.execute(
                'CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, "end" INTEGER, nameId INTEGER, globalTid INTEGER)'
            )
            for idx in range(runtime_rows):
                s = 1_000_000 + idx * 500_000
                con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, 1, ?)", (s, s + 100_000, 4242 << 24))
        if include_kernel_table:
            con.execute(
                'CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ('
                'start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, '
                'demangledName INTEGER, shortName INTEGER, mangledName INTEGER, '
                'gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, '
                'staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, registersPerThread INTEGER, graphId INTEGER)'
            )
        con.commit()
    finally:
        con.close()


class TestWSL2DetectionAndToolchain(unittest.TestCase):
    def test_detect_wsl2_via_injectable_probes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            linux_ver = tmp / "linux_version"
            linux_osrel = tmp / "linux_osrelease"
            wsl_ver = tmp / "wsl_version"
            wsl_osrel = tmp / "wsl_osrelease"

            linux_ver.write_text("Linux version 6.8.0-generic (gcc 13.2.0)\n", encoding="utf-8")
            linux_osrel.write_text("6.8.0-generic\n", encoding="utf-8")
            wsl_ver.write_text("Linux version 5.15.153.1-microsoft-standard-WSL2\n", encoding="utf-8")
            wsl_osrel.write_text("5.15.153.1-microsoft-standard-WSL2\n", encoding="utf-8")

            # Native Linux: no signals
            native = detect_wsl2(env={}, proc_version_path=linux_ver, proc_osrelease_path=linux_osrel)
            self.assertFalse(native["is_wsl2"])
            self.assertEqual(native["signals"], [])
            self.assertIsNone(native["distro_name"])

            # /proc/version match
            via_ver = detect_wsl2(env={}, proc_version_path=wsl_ver, proc_osrelease_path=linux_osrel)
            self.assertTrue(via_ver["is_wsl2"])
            self.assertIn("proc_version", via_ver["signals"])

            # /proc/sys/kernel/osrelease match
            via_os = detect_wsl2(env={}, proc_version_path=linux_ver, proc_osrelease_path=wsl_osrel)
            self.assertTrue(via_os["is_wsl2"])
            self.assertIn("proc_osrelease", via_os["signals"])

            # WSL_DISTRO_NAME env var match
            via_env = detect_wsl2(
                env={"WSL_DISTRO_NAME": "Ubuntu-24.04"},
                proc_version_path=linux_ver,
                proc_osrelease_path=linux_osrel,
            )
            self.assertTrue(via_env["is_wsl2"])
            self.assertEqual(via_env["distro_name"], "Ubuntu-24.04")
            self.assertIn("env:WSL_DISTRO_NAME", via_env["signals"])

    def test_wsl2_cuda_traps_shadowing_and_clean_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wsl_lib = tmp / "usr_lib_wsl_lib"
            sys_lib = tmp / "usr_lib_x86_64"
            wsl_lib.mkdir()
            sys_lib.mkdir()

            # Missing /usr/lib/wsl/lib/libcuda.so.1 -> warning
            missing = check_wsl2_cuda_traps(env={}, wsl_lib_dir=wsl_lib, shadow_lib_dirs=(sys_lib,))
            self.assertFalse(missing["wsl_libcuda_present"])
            self.assertTrue(any("libcuda.so.1" in w for w in missing["warnings"]))

            # Present WSL bridge + clean symlink inside sys_lib -> zero warnings
            wsl_libcuda = wsl_lib / "libcuda.so.1"
            wsl_libcuda.write_bytes(b"ELF-WSL")
            (sys_lib / "libcuda.so.1").symlink_to(wsl_libcuda)
            clean = check_wsl2_cuda_traps(env={}, wsl_lib_dir=wsl_lib, shadow_lib_dirs=(sys_lib,))
            self.assertTrue(clean["wsl_libcuda_present"])
            self.assertEqual(clean["shadowing_libcuda_paths"], [])
            self.assertEqual(clean["warnings"], [])

            # Native Linux libcuda.so.1 shadowing /usr/lib/wsl/lib -> explicit trap warning
            (sys_lib / "libcuda.so.1").unlink()
            shadow = sys_lib / "libcuda.so.1"
            shadow.write_bytes(b"ELF-NATIVE-LINUX-DRIVER")
            trapped = check_wsl2_cuda_traps(env={}, wsl_lib_dir=wsl_lib, shadow_lib_dirs=(sys_lib,))
            self.assertEqual(trapped["shadowing_libcuda_paths"], [str(shadow)])
            self.assertTrue(any("shadowing /usr/lib/wsl/lib" in w for w in trapped["warnings"]))

    def test_detect_toolchain_surfaces_wsl2_vs_linux_remediation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wsl_osrel = tmp / "osrelease"
            wsl_osrel.write_text("5.15.153.1-microsoft-standard-WSL2\n", encoding="utf-8")
            linux_osrel = tmp / "linux_osrelease"
            linux_osrel.write_text("6.8.0-generic\n", encoding="utf-8")
            wsl_lib = tmp / "wsl_lib"
            wsl_lib.mkdir()
            (wsl_lib / "libcuda.so.1").write_bytes(b"WSL")

            tc_wsl = detect_toolchain(
                env={"PATH": "", "WSL_DISTRO_NAME": "Ubuntu"},
                opt_root=tmp,
                proc_version_path=wsl_osrel,
                proc_osrelease_path=wsl_osrel,
                wsl_lib_dir=wsl_lib,
                shadow_lib_dirs=(),
            )
            env_wsl = tc_wsl["environment"]
            self.assertTrue(env_wsl["is_wsl2"])
            self.assertEqual(env_wsl["platform"], "wsl2")
            rem_wsl = env_wsl["ncu_counter_remediation"]
            self.assertFalse(rem_wsl["linux_modprobe_applies"])
            joined_steps = " ".join(rem_wsl["steps"])
            self.assertIn("NVIDIA Control Panel", joined_steps)
            self.assertIn("Manage GPU Performance Counters", joined_steps)
            self.assertIn("wsl --shutdown", joined_steps)
            prereqs = env_wsl["wsl2_prerequisites"]
            self.assertIn("R525+", prereqs["windows_host_driver"])
            self.assertIn("R545+", prereqs["windows_host_driver"])
            self.assertIn("CuptiUseRawGpuTimestamps=false", prereqs["nsys_cupti_caveats"])

            tc_linux = detect_toolchain(
                env={"PATH": ""},
                opt_root=tmp,
                proc_version_path=linux_osrel,
                proc_osrelease_path=linux_osrel,
            )
            env_linux = tc_linux["environment"]
            self.assertFalse(env_linux["is_wsl2"])
            self.assertEqual(env_linux["platform"], "linux")
            rem_linux = env_linux["ncu_counter_remediation"]
            self.assertTrue(rem_linux["linux_modprobe_applies"])
            self.assertIn("NVreg_RestrictProfilingToAdminUsers=0", " ".join(rem_linux["steps"]))


class TestNsysWSL2FlagsAndZeroKernelHandling(unittest.TestCase):
    def test_build_nsys_profile_cmd_wsl2_safe_vs_native_linux(self) -> None:
        wsl_argv, wsl_env = build_nsys_profile_cmd("/fake/nsys", "/tmp/rep", ["./app", "--iters", "4"], is_wsl2=True, env={})
        self.assertIn("--sample=none", wsl_argv)
        self.assertIn("--cpuctxsw=none", wsl_argv)
        self.assertIn("--backtrace=none", wsl_argv)
        self.assertIn("--trace=cuda,nvtx,osrt", wsl_argv)
        self.assertNotIn("--sample=cpu", wsl_argv)
        self.assertFalse(any(a.startswith("--gpu-metrics-device") for a in wsl_argv))
        self.assertEqual(wsl_env.get("NSYS_CONFIG_DIRECTIVES"), "CuptiUseRawGpuTimestamps=false")

        # Preserves existing user directives without clobbering
        _, wsl_env_merged = build_nsys_profile_cmd(
            "/fake/nsys",
            "/tmp/rep",
            ["./app"],
            is_wsl2=True,
            env={"NSYS_CONFIG_DIRECTIVES": "FooBar=1"},
        )
        self.assertEqual(wsl_env_merged["NSYS_CONFIG_DIRECTIVES"], "FooBar=1;CuptiUseRawGpuTimestamps=false")

        # Respects explicit user CuptiUseRawGpuTimestamps override
        _, wsl_env_keep = build_nsys_profile_cmd(
            "/fake/nsys",
            "/tmp/rep",
            ["./app"],
            is_wsl2=True,
            env={"NSYS_CONFIG_DIRECTIVES": "CuptiUseRawGpuTimestamps=true"},
        )
        self.assertEqual(wsl_env_keep["NSYS_CONFIG_DIRECTIVES"], "CuptiUseRawGpuTimestamps=true")

        # Native Linux preserves exact original flags and empty env overrides
        lin_argv, lin_env = build_nsys_profile_cmd("/fake/nsys", "/tmp/rep", ["./app"], is_wsl2=False, env={})
        self.assertIn("--trace=cuda", lin_argv)
        self.assertIn("--sample=none", lin_argv)
        self.assertIn("--cpuctxsw=none", lin_argv)
        self.assertEqual(lin_env, {})

    def test_parse_nsys_sqlite_zero_kernels_missing_and_empty_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_missing = tmp / "missing_kernel_tbl.sqlite"
            db_empty = tmp / "empty_kernel_tbl.sqlite"
            _make_zero_kernel_sqlite(db_missing, include_kernel_table=False, runtime_rows=4)
            _make_zero_kernel_sqlite(db_empty, include_kernel_table=True, runtime_rows=2)

            res_missing = parse_nsys_sqlite(db_missing, is_wsl2=True)
            self.assertFalse(res_missing["ok"])
            self.assertEqual(res_missing["diagnostic_code"], "nsys_no_kernel_activity")
            self.assertEqual(res_missing["kernel_row_count"], 0)
            self.assertEqual(res_missing["runtime_api_row_count"], 4)
            self.assertFalse(res_missing["has_kernel_table"])
            self.assertTrue(res_missing["is_wsl2"])
            self.assertIn("CUPTI_ACTIVITY_KIND_KERNEL", res_missing["error"])
            self.assertIn("CuptiUseRawGpuTimestamps=false", " ".join(res_missing["remediation"]["steps"]))

            res_empty = parse_nsys_sqlite(db_empty, is_wsl2=True)
            self.assertFalse(res_empty["ok"])
            self.assertEqual(res_empty["diagnostic_code"], "nsys_no_kernel_activity")
            self.assertEqual(res_empty["kernel_row_count"], 0)
            self.assertEqual(res_empty["runtime_api_row_count"], 2)
            self.assertTrue(res_empty["has_kernel_table"])
            self.assertIn("R525+", " ".join(res_empty["remediation"]["steps"]))

    def test_parse_nsys_timeline_skipped_and_header_only_csv(self) -> None:
        skipped = parse_nsys_timeline("SKIPPED: trace.sqlite does not contain CUDA trace data.\n", is_wsl2=True)
        self.assertFalse(skipped["ok"])
        self.assertEqual(skipped["diagnostic_code"], "nsys_no_kernel_activity")
        self.assertEqual(skipped["kernel_row_count"], 0)

        hdr_only = parse_nsys_timeline("Start (ns),Duration (ns),Name\n", is_wsl2=True)
        self.assertFalse(hdr_only["ok"])
        self.assertEqual(hdr_only["diagnostic_code"], "nsys_no_kernel_activity")
        self.assertEqual(hdr_only["kernel_row_count"], 0)

    def test_capture_from_nsys_sqlite_and_csv_zero_kernels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_empty = tmp / "empty.sqlite"
            db_missing = tmp / "missing.sqlite"
            csv_empty = tmp / "empty.csv"
            _make_zero_kernel_sqlite(db_empty, include_kernel_table=True, runtime_rows=2)
            _make_zero_kernel_sqlite(db_missing, include_kernel_table=False, runtime_rows=2)
            csv_empty.write_text(
                "Start (ns),Duration (ns),GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,DymSMem (B),Name\n",
                encoding="utf-8",
            )

            cap_empty = capture_from_nsys_sqlite(db_empty, is_wsl2=True)
            self.assertFalse(cap_empty["ok"])
            self.assertEqual(cap_empty["diagnostic_code"], "nsys_no_kernel_activity")
            self.assertIn("cuda_xray_hook.h", cap_empty["error"])

            cap_missing = capture_from_nsys_sqlite(db_missing, is_wsl2=True)
            self.assertFalse(cap_missing["ok"])
            self.assertEqual(cap_missing["diagnostic_code"], "nsys_no_kernel_activity")

            cap_csv = capture_from_nsys_csv(csv_empty, is_wsl2=True)
            self.assertFalse(cap_csv["ok"])
            self.assertEqual(cap_csv["diagnostic_code"], "nsys_no_kernel_activity")


class TestWSL2ErrNvgputrpermAndUnprivilegedFallback(unittest.TestCase):
    def test_ncu_err_nvgpuctrperm_wsl2_vs_linux_remediation(self) -> None:
        err_txt = "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters\n"
        wsl_res = parse_ncu_csv(err_txt, is_wsl2=True)
        self.assertFalse(wsl_res["ok"])
        self.assertEqual(wsl_res["permission_error"], "ERR_NVGPUCTRPERM")
        self.assertFalse(wsl_res["remediation"]["linux_modprobe_applies"])
        self.assertIn("NVIDIA Control Panel", " ".join(wsl_res["warnings"]))
        self.assertIn("wsl --shutdown", " ".join(wsl_res["warnings"]))

        lin_res = parse_ncu_csv(err_txt, is_wsl2=False)
        self.assertFalse(lin_res["ok"])
        self.assertEqual(lin_res["permission_error"], "ERR_NVGPUCTRPERM")
        self.assertTrue(lin_res["remediation"]["linux_modprobe_applies"])
        self.assertIn("NVreg_RestrictProfilingToAdminUsers=0", " ".join(lin_res["warnings"]))

    def test_locked_down_wsl2_profile_and_dossier_unprivileged_timing_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_ncu = tmp / "ncu"
            fake_nsys = tmp / "nsys"
            for p in (fake_ncu, fake_nsys):
                p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                p.chmod(p.stat().st_mode | stat.S_IXUSR)

            seen_nsys_argv: list[str] = []

            def _wsl2_blocked_runner(cmd: list[str]) -> tuple[int, str, str]:
                if cmd[0] == str(fake_nsys) and cmd[1] == "profile":
                    seen_nsys_argv[:] = list(cmd)
                    rep_base = Path(cmd[cmd.index("-o") + 1])
                    rep_base.with_suffix(".nsys-rep").write_bytes(b"NSYSREP")
                    _make_zero_kernel_sqlite(rep_base.with_suffix(".sqlite"), include_kernel_table=False, runtime_rows=5)
                    return 0, "", ""
                if cmd[0] == str(fake_nsys) and cmd[1] == "stats":
                    return 0, "SKIPPED: trace.sqlite does not contain CUDA trace data.\n", ""
                if cmd[0] == str(fake_ncu):
                    return 1, "", "==ERROR== ERR_NVGPUCTRPERM - Permission denied\n"
                if cmd[0] == "cuda_events_fb":
                    return (
                        0,
                        json.dumps({
                            "ok": True,
                            "kernel": "gemm_wsl_k",
                            "duration_us": 142.75,
                            "calls": 10,
                            "app_wall_ms": 18.4,
                            "timing_source": "cuda_events",
                        }),
                        "",
                    )
                return 1, "", "unexpected"

            # Even with emit_wall_receipt_path set, 0-kernel nsys under WSL2 does NOT crash;
            # it classifies nsys_no_kernel_activity and falls through to --fallback-cmd!
            prof = run_profile(
                cmd=["./my_app"],
                fallback_cmd=["cuda_events_fb"],
                emit_wall_receipt_path=tmp / "wall.json",
                chip="rtx_5090",
                ncu_path=str(fake_ncu),
                nsys_path=str(fake_nsys),
                runner=_wsl2_blocked_runner,
                is_wsl2=True,
            )
            self.assertTrue(prof["ok"])
            self.assertEqual(prof["profile_mode"], "UNPRIVILEGED_TIMING_ONLY")
            self.assertTrue(prof["environment"]["is_wsl2"])
            self.assertIn("--sample=none", seen_nsys_argv)
            self.assertIn("--cpuctxsw=none", seen_nsys_argv)
            self.assertIn("--backtrace=none", seen_nsys_argv)
            self.assertIn("--trace=cuda,nvtx,osrt", seen_nsys_argv)
            self.assertEqual(
                prof["nsys_invocation"]["env_overrides"]["NSYS_CONFIG_DIRECTIVES"],
                "CuptiUseRawGpuTimestamps=false",
            )
            self.assertEqual(prof["timeline"]["diagnostic_code"], "nsys_no_kernel_activity")
            self.assertEqual(prof["timeline"]["runtime_api_row_count"], 5)
            self.assertEqual(prof["kernel_metrics"]["permission_error"], "ERR_NVGPUCTRPERM")
            self.assertFalse(prof["kernel_metrics"]["remediation"]["linux_modprobe_applies"])
            self.assertTrue(prof["fallback"]["triggered"])
            self.assertTrue(prof["fallback"]["ok"])
            self.assertEqual(prof["fallback"]["duration_us"], 142.75)
            self.assertEqual(prof["fallback"]["app_wall_ms"], 18.4)
            self.assertEqual(set(prof["missing_metrics"]), set(EXPECTED_NCU_METRICS))
            self.assertIn("unprivileged_guidance", prof)

            # Verify compact CLI --out summary surfaces WSL2 + UNPRIVILEGED_TIMING_ONLY status
            cli_sum = _summarize_for_out("profile", prof, str(tmp / "profile.json"))
            self.assertEqual(cli_sum["profile_mode"], "UNPRIVILEGED_TIMING_ONLY")
            self.assertTrue(cli_sum["is_wsl2"])
            self.assertEqual(cli_sum["nsys_diagnostic_code"], "nsys_no_kernel_activity")
            self.assertEqual(cli_sum["ncu_permission_error"], "ERR_NVGPUCTRPERM")
            self.assertEqual(cli_sum["fallback_duration_us"], 142.75)

            # Dossier consumes UNPRIVILEGED_TIMING_ONLY profile:
            # - fail-closed (authorized=False, ok=False)
            # - explicit UNPRIVILEGED_TIMING_ONLY degraded status
            # - WSL2 Windows NVIDIA Control Panel + wsl --shutdown remediation (not Linux modprobe!)
            # - actionable guidance pointing to analyze, cuda_xray_hook.h/--fallback-cmd, diff-test, pick
            wm = tmp / "wm.json"
            dos = build_dossier(
                kernel_name="gemm_wsl_k",
                chip="rtx_5090",
                profile=prof,
                world_model_path=wm,
            )
            self.assertFalse(dos["ok"])
            self.assertFalse(dos["authorized"])
            self.assertTrue(dos["degraded"])
            self.assertEqual(dos["gate"]["status"], "UNPRIVILEGED_TIMING_ONLY")
            self.assertEqual(dos["fallback_timing"]["duration_us"], 142.75)
            self.assertEqual(dos["fallback_timing"]["app_wall_ms"], 18.4)
            self.assertLessEqual(dos["dossier_bytes"], STRICT_MAX_DOSSIER_BYTES)
            self.assertIn("UNPRIVILEGED_TIMING_ONLY", dos["markdown"])
            self.assertIn("NVIDIA Control Panel", dos["markdown"])
            self.assertIn("wsl --shutdown", dos["markdown"])
            self.assertIn("cuda-xray analyze", dos["markdown"])
            self.assertIn("cuda_xray_hook.h", dos["markdown"])
            self.assertIn("pick", dos["markdown"])
            self.assertFalse(dos["gate"]["remediation"]["ncu"]["linux_modprobe_applies"])

            # Strict --require-same-run-e2e STILL blocks as BLOCK_MISSING_EVIDENCE (fail-closed!)
            dos_strict = build_dossier(
                kernel_name="gemm_wsl_k",
                chip="rtx_5090",
                profile=prof,
                world_model_path=wm,
                require_same_run_e2e=True,
            )
            self.assertFalse(dos_strict["ok"])
            self.assertEqual(dos_strict["gate"]["status"], "BLOCK_MISSING_EVIDENCE")

            # Hard 2-attempt structural cap STILL overrides UNPRIVILEGED_TIMING_ONLY!
            record_attempt(wm, target="gemm_wsl_k", attempt_id="a1", kind="structural", hypothesis="h1", status="REJECT")
            record_attempt(wm, target="gemm_wsl_k", attempt_id="a2", kind="structural", hypothesis="h2", status="REJECT")
            dos_cap = build_dossier(
                kernel_name="gemm_wsl_k",
                chip="rtx_5090",
                profile=prof,
                world_model_path=wm,
            )
            self.assertEqual(dos_cap["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # Native Linux ERR_NVGPUCTRPERM preserves modprobe NVreg_RestrictProfilingToAdminUsers=0 remediation!
            prof_lin = run_profile(
                cmd=["./my_app"],
                chip="rtx_5090",
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent/nsys",
                runner=lambda c: (1, "", "==ERROR== ERR_NVGPUCTRPERM - Permission denied\n"),
                is_wsl2=False,
            )
            self.assertFalse(prof_lin["ok"])
            self.assertTrue(prof_lin["kernel_metrics"]["remediation"]["linux_modprobe_applies"])
            dos_lin = build_dossier(
                kernel_name="gemm_wsl_k",
                chip="rtx_5090",
                profile=prof_lin,
                world_model_path=tmp / "wm_lin.json",
            )
            self.assertEqual(dos_lin["gate"]["status"], "BLOCK_MISSING_EVIDENCE")
            self.assertTrue(dos_lin["gate"]["remediation"]["ncu"]["linux_modprobe_applies"])
            self.assertIn("NVreg_RestrictProfilingToAdminUsers=0", dos_lin["markdown"])
            self.assertNotIn("wsl --shutdown", dos_lin["markdown"])

    def test_direct_fallback_cmd_only_profile_mode(self) -> None:
        prof = run_profile(
            fallback_cmd=["direct_fb"],
            chip="rtx_5090",
            runner=lambda c: (0, '{"ok": true, "kernel": "my_op", "duration_us": 55.25}', ""),
            is_wsl2=True,
        )
        self.assertTrue(prof["ok"])
        self.assertEqual(prof["profile_mode"], "UNPRIVILEGED_TIMING_ONLY")
        self.assertEqual(prof["fallback"]["reason"], "EXPLICIT_FALLBACK_ONLY")
        self.assertEqual(prof["fallback"]["duration_us"], 55.25)
        self.assertEqual(prof["fallback"]["kernel"], "my_op")
        self.assertEqual(set(prof["missing_metrics"]), set(EXPECTED_NCU_METRICS))

    def test_native_cuda_xray_hook_h_timed_launch_and_fallback_json_cpu_only(self) -> None:
        cxx = shutil.which("g++") or shutil.which("c++")
        if not cxx:
            self.skipTest("C++ compiler not found on PATH")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "test_hook.cpp"
            bin_p = tmp / "test_hook"
            jsonl_p = tmp / "launches.jsonl"
            src.write_text(
                '#include "cuda_xray_hook.h"\n'
                "struct FakeDim3 { unsigned int x, y, z; };\n"
                "int main() {\n"
                "    FakeDim3 g{64, 1, 1}, b{256, 1, 1};\n"
                '    CUDA_XRAY_RECORD_TIMED_LAUNCH("hot_gemm", g, b, 4096, 210.5, "\\"M\\":%d,\\"N\\":%d", 16, 4096);\n'
                '    CUDA_XRAY_RECORD_TIMED_LAUNCH("fast_norm", g, b, 1024, 18.25, "\\"M\\":%d", 16);\n'
                '    CUDA_XRAY_PRINT_FALLBACK_TIMING("hot_gemm", 210.5);\n'
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            comp = subprocess.run(
                [cxx, "-std=c++11", "-O2", f"-I{NATIVE_DIR}", str(src), "-o", str(bin_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)

            run_env = dict(os.environ)
            run_env["CUDA_XRAY_CAPTURE_OUT"] = str(jsonl_p)
            run_env["CUDA_VISIBLE_DEVICES"] = ""
            exec_res = subprocess.run([str(bin_p)], env=run_env, capture_output=True, text=True, check=False)
            self.assertEqual(exec_res.returncode, 0, exec_res.stderr)

            # Ingest JSONL via capture_from_jsonl_file -> ranked by total_duration_us
            cap = capture_from_jsonl_file(jsonl_p, engine="wsl2_fallback")
            self.assertTrue(cap["ok"], cap)
            self.assertEqual(cap["unique_shapes"], 2)
            self.assertEqual(cap["entries"][0]["kernel"], "hot_gemm")
            self.assertAlmostEqual(cap["entries"][0]["total_duration_us"], 210.5, places=2)
            self.assertEqual(cap["entries"][1]["kernel"], "fast_norm")

            # Use the exact same binary as --fallback-cmd in run_profile!
            prof = run_profile(fallback_cmd=[str(bin_p)], is_wsl2=True)
            self.assertTrue(prof["ok"], prof)
            self.assertEqual(prof["profile_mode"], "UNPRIVILEGED_TIMING_ONLY")
            self.assertEqual(prof["fallback"]["kernel"], "hot_gemm")
            self.assertAlmostEqual(prof["fallback"]["duration_us"], 210.5, places=2)


if __name__ == "__main__":
    unittest.main()
