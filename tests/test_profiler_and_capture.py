"""Offline tests for Nsight profiler (fake ncu/nsys + ERR_NVGPUCTRPERM fallback) and shape capture/replay."""
from __future__ import annotations

import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

from cuda_xray.capture import (
    capture_from_command,
    compile_capture_hook_so,
    replay_capture,
)
from cuda_xray.profiler import EXPECTED_NCU_METRICS, parse_ncu_csv, parse_nsys_timeline, run_profile

FAKE_NCU_CSV = '''"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"0","gemm_nvfp4_k64","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","62.5"
"0","gemm_nvfp4_k64","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","66.0"
"0","gemm_nvfp4_k64","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","34.0"
"0","gemm_nvfp4_k64","sm__warps_active.avg.pct_of_peak_sustained_active","%","54.2"
"0","gemm_nvfp4_k64","l1tex__t_sector_hit_rate.pct","%","41.5"
"0","gemm_nvfp4_k64","lts__t_sector_hit_rate.pct","%","73.8"
"0","gemm_nvfp4_k64","dram__bytes_read.sum","Mbyte","64.0"
"0","gemm_nvfp4_k64","dram__bytes_write.sum","Mbyte","16.0"
"0","gemm_nvfp4_k64","gpu__time_duration.sum","usecond","120.0"
"0","gemm_nvfp4_k64","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","44.2"
"0","gemm_nvfp4_k64","smsp__warp_issue_stalled_wait_per_warp_active.pct","%","18.5"
"0","gemm_nvfp4_k64","smsp__warp_issue_stalled_barrier_per_warp_active.pct","%","11.0"
"0","gemm_nvfp4_k64","smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct","%","7.2"
"0","gemm_nvfp4_k64","smsp__warp_issue_stalled_not_selected_per_warp_active.pct","%","5.1"
"0","gemm_nvfp4_k64","smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct","%","2.0"
'''

FAKE_NSYS_TIMELINE_CSV = '''Start (ns),End (ns),Name,Graph
0,120000,gemm_nvfp4_k64,1
125000,165000,rmsnorm_f16,1
265000,385000,gemm_nvfp4_k64,1
410000,450000,rope_f16,0
'''


class TestProfilerAndFallback(unittest.TestCase):
    def test_parse_ncu_and_nsys_with_roofline_floor(self) -> None:
        ncu = parse_ncu_csv(FAKE_NCU_CSV, peak_bw_gbs=1792.0, ideal_bytes=64e6)
        self.assertTrue(ncu["ok"])
        self.assertEqual(ncu["sol_bw_pct"], 62.5)
        self.assertEqual(ncu["sol_compute_pct"], 34.0)
        self.assertEqual(ncu["achieved_occupancy_pct"], 54.2)
        self.assertEqual(ncu["l1_hit_pct"], 41.5)
        self.assertEqual(ncu["l2_hit_pct"], 73.8)
        self.assertEqual(len(ncu["top_stalls"]), 5)
        self.assertEqual(ncu["top_stalls"][0]["stall"], "long_scoreboard")
        self.assertEqual(ncu["missing_metrics"], [])
        # DRAM bytes: 80 MB (SI) vs 64 MB (SI) ideal -> 1.25x amplification
        self.assertAlmostEqual(ncu["roofline"]["dram_amplification_ratio"], 1.25, places=2)
        self.assertGreater(ncu["roofline"]["roofline_gap_ratio"], 1.0)

        tl = parse_nsys_timeline(FAKE_NSYS_TIMELINE_CSV, top_n=3, gap_threshold_us=5.0)
        self.assertTrue(tl["ok"])
        self.assertEqual(tl["top_kernels"][0]["short_name"], "gemm_nvfp4_k64")
        self.assertEqual(tl["top_kernels"][0]["calls"], 2)
        self.assertGreater(tl["host_gap_pct"], 20.0)
        self.assertEqual(tl["gap_count"], 3)
        self.assertAlmostEqual(tl["largest_gap_us"], 100.0, places=2)
        self.assertTrue(tl["cuda_graphs"]["uses_cuda_graphs"])
        self.assertEqual(tl["cuda_graphs"]["graph_launches"], 3)
        self.assertEqual(tl["cuda_graphs"]["eager_launches"], 1)

    def test_fake_profiler_err_nvgpuctrperm_triggers_fallback_with_explicit_missing_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            opt = Path(td)
            fake_ncu = opt / "nsight-compute" / "2025.4.1" / "ncu"
            fake_ncu.parent.mkdir(parents=True, exist_ok=True)
            fake_ncu.write_text(
                "#!/bin/sh\n"
                "echo '==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters' >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            fake_ncu.chmod(fake_ncu.stat().st_mode | stat.S_IXUSR)

            fake_fb = opt / "fake_events_runner.py"
            fake_fb.write_text(
                f"#!{sys.executable}\n"
                "import json; print(json.dumps({'ok': True, 'duration_us': 94.5}))\n",
                encoding="utf-8",
            )
            fake_fb.chmod(fake_fb.stat().st_mode | stat.S_IXUSR)

            res = run_profile(
                cmd=["/bin/true"],
                fallback_cmd=[sys.executable, str(fake_fb)],
                chip="rtx_5090",
                ideal_bytes=64 * 1024 * 1024,
                ncu_path=str(fake_ncu),
                nsys_path="/nonexistent/nsys",
                opt_root=opt,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["fallback"]["triggered"])
            self.assertEqual(res["fallback"]["reason"], "ERR_NVGPUCTRPERM")
            self.assertEqual(res["fallback"]["mode"], "cuda_events_runner")
            self.assertEqual(res["fallback"]["duration_us"], 94.5)
            self.assertEqual(set(res["missing_metrics"]), set(EXPECTED_NCU_METRICS))
            self.assertIsNone(res["kernel_metrics"]["sol_bw_pct"])
            self.assertEqual(res["kernel_metrics"]["duration_us"], 94.5)


class TestCaptureAndReplay(unittest.TestCase):
    def test_compile_ld_preload_hook_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_so = Path(td) / "libcuda_xray_capture.so"
            res = compile_capture_hook_so(out_so)
            self.assertTrue(res["ok"], res)
            self.assertTrue(out_so.is_file())

    def test_capture_and_replay_arbitrary_engine_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_engine = tmp / "fake_engine.py"
            fake_engine.write_text(
                "import json, os\n"
                "out = os.environ['CUDA_XRAY_CAPTURE_OUT']\n"
                "with open(out, 'w') as fh:\n"
                "  fh.write(json.dumps({'kernel': 'gemm_k', 'grid': [64, 1, 1], 'block': [256, 1, 1], 'shared_mem_bytes': 4096, 'shapes': {'M': 16, 'N': 1024, 'K': 2560}, 'in_cuda_graph': True, 'duration_us': 55.0}) + '\\n')\n"
                "  fh.write(json.dumps({'kernel': 'gemm_k', 'grid': [64, 1, 1], 'block': [256, 1, 1], 'shared_mem_bytes': 4096, 'shapes': {'M': 16, 'N': 1024, 'K': 2560}, 'in_cuda_graph': True, 'duration_us': 57.0}) + '\\n')\n"
                "  fh.write(json.dumps({'kernel': 'norm_k', 'grid': [16, 1, 1], 'block': [128, 1, 1], 'shared_mem_bytes': 1024, 'shapes': {'M': 16, 'N': 2560, 'K': 1}, 'duration_us': 12.0}) + '\\n')\n",
                encoding="utf-8",
            )
            cap_json = tmp / "capture.json"
            cap = capture_from_command(
                [sys.executable, str(fake_engine)],
                engine="custom-engine",
                out_path=cap_json,
            )
            self.assertTrue(cap["ok"])
            self.assertEqual(cap["total_launches"], 3)
            self.assertEqual(cap["unique_shapes"], 2)
            self.assertEqual(cap["entries"][0]["kernel"], "gemm_k")
            self.assertEqual(cap["entries"][0]["call_count"], 2)

            # Positive replay
            fake_replayer = tmp / "replayer.py"
            fake_replayer.write_text(
                "import json, sys\n"
                "args = sys.argv[1:]\n"
                "def _arg(flag): return args[args.index(flag) + 1] if flag in args else None\n"
                "print(json.dumps({'ok': True, 'kernel': _arg('--kernel'), 'grid': _arg('--grid'), "
                "'block': _arg('--block'), 'shared_mem_bytes': int(_arg('--smem')), "
                "'M': int(_arg('--m')), 'N': int(_arg('--n')), 'K': int(_arg('--k')), 'args': args}))\n",
                encoding="utf-8",
            )
            rep = replay_capture(
                cap_json,
                replay_cmd_template=[
                    sys.executable, str(fake_replayer),
                    "--kernel", "{kernel}", "--grid", "{grid}", "--block", "{block}",
                    "--smem", "{shared_mem_bytes}", "--m", "{M}", "--n", "{N}", "--k", "{K}",
                ],
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["replayed_count"], 2)
            self.assertIn("2560", rep["results"][0]["result"]["args"])

            # Negative replay failure
            rep_fail = replay_capture(
                cap_json,
                replay_cmd_template=[sys.executable, "-c", "import sys; sys.exit(1)"],
                max_shapes=1,
            )
            self.assertFalse(rep_fail["ok"])
            self.assertEqual(rep_fail["passed_count"], 0)

    def test_ld_preload_hook_cpu_driver_stub_regex_and_symbol_resolution(self) -> None:
        import shutil
        import subprocess
        if not shutil.which("cc"):
            self.skipTest("C compiler `cc` not found on PATH")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hook_so = tmp / "hook.so"
            comp = compile_capture_hook_so(hook_so)
            self.assertTrue(comp["ok"], comp)

            stub_lib_c = tmp / "stub_cuda.c"
            stub_lib_c.write_text(
                'typedef int CUresult; typedef void* CUfunction; typedef void* CUstream;\n'
                'CUresult cuFuncGetName(const char** name, CUfunction f) { (void)f; *name = "demo_gemm_k"; return 0; }\n'
                'CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz,\n'
                '                        unsigned bx, unsigned by, unsigned bz,\n'
                '                        unsigned smem, CUstream s, void** p, void** e) {\n'
                '    (void)f;(void)gx;(void)gy;(void)gz;(void)bx;(void)by;(void)bz;(void)smem;(void)s;(void)p;(void)e; return 0; }\n',
                encoding="utf-8",
            )
            stub_so = tmp / "libstubcuda.so"
            self.assertEqual(subprocess.run(["cc", "-O2", "-shared", "-fPIC", str(stub_lib_c), "-o", str(stub_so)]).returncode, 0)
            stub_main_c = tmp / "stub_main.c"
            stub_main_c.write_text(
                'typedef int CUresult; typedef void* CUfunction; typedef void* CUstream;\n'
                'extern CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz,\n'
                '                               unsigned bx, unsigned by, unsigned bz,\n'
                '                               unsigned smem, CUstream s, void** p, void** e);\n'
                'int main(void) { return cuLaunchKernel((CUfunction)0x1234, 4, 2, 1, 128, 1, 1, 2048, (CUstream)0, (void**)0, (void**)0); }\n',
                encoding="utf-8",
            )
            stub_bin = tmp / "stub_bin"
            self.assertEqual(
                subprocess.run(["cc", "-O2", str(stub_main_c), f"-L{tmp}", "-lstubcuda", f"-Wl,-rpath,{tmp}", "-o", str(stub_bin)]).returncode,
                0,
            )
            cap = capture_from_command(
                [str(stub_bin)],
                ld_preload=hook_so,
                kernel_filter="^demo_gemm.*",
                out_path=tmp / "cap.json",
            )
            self.assertTrue(cap["ok"], cap)
            self.assertEqual(cap["unique_shapes"], 1)
            ev = cap["entries"][0]
            self.assertEqual(ev["kernel"], "demo_gemm_k")
            self.assertTrue(ev["symbol_resolved"])
            self.assertFalse(ev["semantic_shapes_available"])
            self.assertIn("interposition_limitations", cap)


if __name__ == "__main__":
    unittest.main()
