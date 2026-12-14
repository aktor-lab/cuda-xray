"""Offline tests for `cuda-xray analyze`: real nvcc/ptxas/cuobjdump cross-compilation across all 6 SMs + SASS/PTX heuristics."""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from cuda_xray.analyzer import analyze_file, parse_ptx, parse_sass
from cuda_xray.chip_profiles import TARGET_ARCHS
from cuda_xray.toolchain import discover_cuda_tool

SAMPLE_KERNEL_CU = r'''
extern "C" __global__ void matvec_smem_demo(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n) {
    __shared__ float tile[32][32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int r = tid / 32;
    int c = tid % 32;
    tile[r][c] = (idx < n) ? a[idx] : 0.0f;
    __syncthreads();
    float v = tile[c][r];
    __syncthreads();
    if (idx < n) {
        out[idx] = v + b[idx];
    }
}
'''

FAKE_SASS_SPILL_AND_FP8 = r'''
	code for sm_120a
		Function : kernel_fp8_spill
	/*0000*/                   STL [R1+0x0], R4 ;
	/*0010*/                   LDL R5, [R1+0x0] ;
	/*0020*/                   LDG.E R6, [R2.64] ;
	/*0030*/                   LDG.E R7, [R2.64+0x4] ;
	/*0040*/                   STS [R8], R6 ;
	/*0050*/                   BAR.SYNC 0x0 ;
	/*0060*/                   LDS R9, [R8] ;
	/*0070*/                   BAR.SYNC 0x0 ;
	/*0080*/                   QMMA.16832.F32.E4M3 R10, R6, R7, R10 ;
	/*0090*/                   OMMA.16864.F32.E2M1 R10, R6, R7, R10 ;
	/*00a0*/                   STG.E [R12.64], R10 ;
	/*00b0*/                   EXIT ;
'''


class TestAnalyzerOfflineCrossCompile(unittest.TestCase):
    def test_real_cross_compile_all_six_sm_targets_cu_ptx_cubin(self) -> None:
        nvcc = discover_cuda_tool("nvcc")
        ptxas = discover_cuda_tool("ptxas")
        cuobjdump = discover_cuda_tool("cuobjdump")
        self.assertIsNotNone(nvcc, "nvcc must be discovered in /usr/local/cuda/bin or PATH")
        self.assertIsNotNone(ptxas, "ptxas must be discovered in /usr/local/cuda/bin or PATH")
        self.assertIsNotNone(cuobjdump, "cuobjdump must be discovered in /usr/local/cuda/bin or PATH")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cu_path = tmp / "sample.cu"
            cu_path.write_text(SAMPLE_KERNEL_CU, encoding="utf-8")

            for arch in TARGET_ARCHS:
                # 1. Analyze .cu offline
                res_cu = analyze_file(cu_path, arch=arch, block_threads=256)
                self.assertTrue(res_cu["ok"], f".cu analysis failed on {arch}: {res_cu}")
                self.assertEqual(res_cu["arch"], arch)
                self.assertGreaterEqual(res_cu["kernel_count"], 1)
                k = res_cu["kernels"][0]
                self.assertEqual(k["short_name"], "matvec_smem_demo")
                self.assertGreater(k["registers"], 0)
                self.assertEqual(k["smem_bytes"], 4096)
                self.assertGreaterEqual(k["bar_sync_count"], 2)
                self.assertGreater(k["occupancy"]["theoretical_occupancy_pct"], 0.0)
                self.assertIn("next_register_cliff", k["occupancy"])
                self.assertIn("next_smem_cliff", k["occupancy"])
                # Verify all heuristics are explicitly labeled kind="heuristic"
                self.assertTrue(k["heuristics"])
                for h in k["heuristics"]:
                    self.assertEqual(h["kind"], "heuristic")
                # Power-of-two [32][32] shared array bank conflict heuristic triggered
                bank_h = [h for h in k["heuristics"] if h["name"] == "smem_bank_conflict_heuristic"]
                self.assertTrue(bank_h and bank_h[0]["evidence"]["power_of_two_2d_shared_decl"])

                # 2. Generate real .ptx and analyze .ptx offline via ptxas -v
                ptx_path = tmp / f"sample_{arch}.ptx"
                proc_ptx = subprocess.run(
                    [nvcc, "-ptx", f"-arch={arch}", str(cu_path), "-o", str(ptx_path)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc_ptx.returncode, 0, proc_ptx.stderr)
                res_ptx = analyze_file(ptx_path, arch=arch, block_threads=256)
                self.assertTrue(res_ptx["ok"], f".ptx analysis failed on {arch}: {res_ptx}")
                self.assertEqual(res_ptx["kernels"][0]["registers"], k["registers"])
                self.assertGreaterEqual(res_ptx["kernels"][0]["bar_sync_count"], 2)

                # 3. Generate real .cubin and analyze .cubin offline via cuobjdump (no nvdisasm assumed!)
                cubin_path = tmp / f"sample_{arch}.cubin"
                proc_cubin = subprocess.run(
                    [nvcc, "-cubin", f"-arch={arch}", str(cu_path), "-o", str(cubin_path)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc_cubin.returncode, 0, proc_cubin.stderr)
                res_cubin = analyze_file(cubin_path, arch=arch, block_threads=256)
                self.assertTrue(res_cubin["ok"], f".cubin analysis failed on {arch}: {res_cubin}")
                k_cub = res_cubin["kernels"][0]
                self.assertEqual(k_cub["registers"], k["registers"])
                self.assertEqual(k_cub["smem_bytes"], 4096)
                if res_cubin["sass_available"]:
                    self.assertIn(k_cub["instructions"]["source"], ("sass", "sass+ptx"))
                    self.assertGreater(k_cub["instructions"]["total_instructions"], 0)
                    self.assertGreaterEqual(k_cub["bar_sync_count"], 2)
                else:
                    self.assertTrue(any("nvdisasm" in lim.lower() or "sass" in lim.lower() for lim in res_cubin["limitations"]))
                    self.assertIsNone(k_cub["bar_sync_count"])
                    self.assertIn("bar_sync_count", k_cub["unavailable_fields"])

    def test_analyze_bundled_cuda_runner_offline(self) -> None:
        runner_cu = Path(__file__).resolve().parents[1] / "src" / "cuda_xray" / "native" / "cuda_xray_runner.cu"
        res = analyze_file(runner_cu, arch="sm_120a", block_threads=256)
        self.assertTrue(res["ok"], res)
        names = {k["short_name"] for k in res["kernels"]}
        self.assertIn("cuda_xray_l2_flush_kernel", names)
        self.assertIn("example_axpy_base", names)
        self.assertIn("example_axpy_vec4", names)

    def test_sass_parser_spills_bar_sync_and_fp8_nvfp4_warnings(self) -> None:
        arch, parsed = parse_sass(FAKE_SASS_SPILL_AND_FP8)
        self.assertEqual(arch, "sm_120a")
        st = parsed["kernel_fp8_spill"]
        self.assertEqual(st["bar_sync_count"], 2)
        self.assertEqual(st["local_loads"], 1)
        self.assertEqual(st["local_stores"], 1)
        self.assertEqual(st["global_loads"]["32b"], 2)
        self.assertEqual(st["tensor_ops"]["qmma"], 1)
        self.assertEqual(st["tensor_ops"]["omma"], 1)
        self.assertGreaterEqual(st["fp8_ops"], 1)
        self.assertGreaterEqual(st["nvfp4_ops"], 1)

        # Feed SASS + ptxas log into analyze_file on sm_86 -> should emit FP8 & NVFP4 unsupported warnings!
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_cubin = tmp / "fake.cubin"
            fake_cubin.write_bytes(b"\x7fELF")
            sass_f = tmp / "fake.sass"
            sass_f.write_text(FAKE_SASS_SPILL_AND_FP8.replace("code for sm_120a", "code for sm_86"), encoding="utf-8")
            ptxas_f = tmp / "fake.ptxas"
            ptxas_f.write_text(
                "ptxas info : Compiling entry function 'kernel_fp8_spill' for 'sm_86'\n"
                "ptxas info : Function properties for kernel_fp8_spill\n"
                "    32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
                "ptxas info : Used 64 registers, used 2 barriers, 8192 bytes smem\n",
                encoding="utf-8",
            )
            def _mock_cuobjdump(cmd: list[str]) -> tuple[int, str, str]:
                if "--dump-elf" in cmd:
                    return (
                        0,
                        "64-bit ELF: type=ET_EXEC, ABI=8, sm=86, toolkit=13.1\n"
                        ".nv.info\n"
                        "  Value: function: kernel_fp8_spill(0x1) register count: 64\n"
                        ".text.kernel_fp8_spill\n",
                        "",
                    )
                return 1, "", "mocked"

            res = analyze_file(
                fake_cubin,
                arch="sm_86",
                sass_file=sass_f,
                ptxas_log=ptxas_f,
                runner=_mock_cuobjdump,
            )
            self.assertTrue(res["ok"])
            k = res["kernels"][0]
            self.assertEqual(k["bar_sync_count"], 2)
            self.assertEqual(k["spill_stores"], 16)
            topics = {n["topic"] for n in k["fp8_nvfp4_isa_notes"]}
            self.assertIn("fp8_unsupported", topics)
            self.assertIn("nvfp4_unsupported", topics)
            spill_h = [h for h in k["heuristics"] if h["name"] == "local_memory_spill_heuristic"][0]
            self.assertEqual(spill_h["severity"], "high")
            self.assertEqual(spill_h["kind"], "heuristic")

    def test_negative_broken_cu_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "broken.cu"
            bad.write_text("__global__ void bad( { syntax error ???", encoding="utf-8")
            res = analyze_file(bad, arch="sm_120")
            self.assertFalse(res["ok"])
            self.assertIn("error", res)


if __name__ == "__main__":
    unittest.main()
