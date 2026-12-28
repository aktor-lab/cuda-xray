"""CPU-only unit tests for all 7 Round-2 v0.4.1 fixes and `cuda-xray bench-kernel`.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero GPU execution, zero remote SSH.
"""
from __future__ import annotations

import array
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray import agent_workflow, analyzer, arch_check, bench_kernel, cli, diff_tester, dossier, pick
from test_adversarial_recheck1 import _good_bench_slot, _make_recheck_spec, _write_affirmative_runner


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


def _make_ptx(target: str, entry: str = "my_kern", body: str = "ret;") -> str:
    return (
        f".version 9.1\n.target {target}\n.address_size 64\n"
        f".visible .entry {entry}()\n{{\n{body}\n}}\n"
    )


def _create_pdl_and_template_sqlite(path: Path) -> None:
    """Create a synthetic nsys SQLite with Blackwell same-stream PDL overlap and mangled template instantiations."""
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    con.execute(
        """
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, deviceId INTEGER, contextId INTEGER,
            streamId INTEGER, mangledName INTEGER, demangledName INTEGER, shortName INTEGER,
            gridX INTEGER, gridY INTEGER, gridZ INTEGER,
            blockX INTEGER, blockY INTEGER, blockZ INTEGER,
            staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
            graphId INTEGER, graphNodeId INTEGER, registersPerThread INTEGER,
            localMemoryPerThread INTEGER, localMemoryTotal INTEGER
        )
        """
    )
    strings = [
        (1, "_ZN6basalt7kernels45_GLOBAL__N__99c1f880_12_dfly2_qsa_cu_4fbbc6f823gqa_batch_splitk_kernelILb0ELi2ELi8EEv13DflyQsaKvView"),
        (2, "void basalt::kernels::(anonymous namespace)::gqa_batch_splitk_kernel<false, 2, 8>(DflyQsaKvView)"),
        (3, "DflyQsaKvView"),
        (4, "_ZN6basalt7kernels45_GLOBAL__N__99c1f880_12_dfly2_qsa_cu_4fbbc6f823gqa_batch_splitk_kernelILb0ELi4ELi8EEv13DflyQsaKvView"),
        (5, "void basalt::kernels::(anonymous namespace)::gqa_batch_splitk_kernel<false, 4, 8>(DflyQsaKvView)"),
        (6, "fn_hc_w8192_dn8_s8"),
        (7, "fn_hc_w8192_dn8_s8"),
        (8, "fn_hc_w8192_dn8_s8"),
        (9, "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__6c3248e3_15_qsa_dec_attn_cu_393adede13attn_chunk_v2ILi0ELb1EEEvv"),
        (10, "void basalt::kernels::q4_moe::(anonymous namespace)::attn_chunk_v2<0, true>()"),
        (11, "E"),
    ]
    con.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)

    # Same streamId=7:
    # 1) gqa_batch_splitk_kernel<false, 2, 8> runs [0, 100_000] (100 us)
    # 2) fn_hc_w8192_dn8_s8 starts via PDL at 10_000 and ends at 120_000 (raw 110 us, but 90 us is PDL wait, only 20 us critical path!)
    # 3) gqa_batch_splitk_kernel<false, 4, 8> runs [120_000, 200_000] (80 us) -> grouped total with <2,8> = 180 us!
    # 4) attn_chunk_v2<0, true> runs [200_000, 230_000] (30 us), shortName in SQLite was 'E'
    rows = [
        (0, 100_000, 0, 1, 7, 1, 2, 3, 48, 1, 1, 256, 1, 1, 0, 0, 1, 1, 64, 0, 0),
        (10_000, 120_000, 0, 1, 7, 6, 7, 8, 64, 1, 1, 256, 1, 1, 0, 0, 1, 2, 48, 0, 0),
        (120_000, 200_000, 0, 1, 7, 4, 5, 3, 48, 1, 1, 256, 1, 1, 0, 0, 1, 3, 72, 0, 0),
        (200_000, 230_000, 0, 1, 7, 9, 10, 11, 32, 1, 1, 256, 1, 1, 0, 0, 1, 4, 56, 0, 0),
    ]
    con.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    con.commit()
    con.close()


class TestV041Round2Fixes(unittest.TestCase):
    # Bug 1: arch-check & diff-test sm_120a on sm_120 hardware + sm_121a on sm_121 hardware
    def test_fix1_arch_check_sm120a_on_sm120_and_sm121a_on_sm121(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p120a = Path(td) / "k120a.ptx"
            p120a.write_text(_make_ptx("sm_120a", "my_kern"), encoding="utf-8")
            for sku in ("rtx_pro_6000_blackwell_workstation", "rtx_5090", "rtx_pro_4500_blackwell_workstation"):
                res = arch_check.check_arch_portability(input_path=p120a, target_chip=sku, entry="my_kern")
                self.assertTrue(res["ok"], f"sm_120a should run on {sku}: {res}")
                self.assertEqual(res["exit_code"], 0)
            # Cross-arch sm_120a -> gb10 (sm_121) MUST still fail closed!
            res_cross = arch_check.check_arch_portability(input_path=p120a, target_chip="gb10", entry="my_kern")
            self.assertFalse(res_cross["ok"])
            self.assertIn("ARCH_ACCEL_INCOMPATIBLE", {f["code"] for f in res_cross["findings"]})

            # sm_121a -> gb10 (sm_121) MUST succeed, while sm_121a -> rtx_5090 (sm_120) MUST fail!
            p121a = Path(td) / "k121a.ptx"
            p121a.write_text(_make_ptx("sm_121a", "my_kern"), encoding="utf-8")
            res_gb10 = arch_check.check_arch_portability(input_path=p121a, target_chip="gb10", entry="my_kern")
            self.assertTrue(res_gb10["ok"], res_gb10)
            res_gb10_to_5090 = arch_check.check_arch_portability(input_path=p121a, target_chip="rtx_5090", entry="my_kern")
            self.assertFalse(res_gb10_to_5090["ok"])
            self.assertIn("ARCH_ACCEL_INCOMPATIBLE", {f["code"] for f in res_gb10_to_5090["findings"]})

    # Bug 2: pick --allow-tolerance-parity honors tolerance-mode diff receipts
    def test_fix2_pick_allow_tolerance_parity(self) -> None:
        import os
        with tempfile.TemporaryDirectory() as td:
            runner_p = _write_affirmative_runner(Path(td) / "runner.py")
            spec = _make_recheck_spec(Path(td), runner_p)
            spec["parity_mode"] = "tolerance"
            spec["atol"] = 0.001
            spec["rtol"] = 0.001
            rec_path = Path(td) / "diff_tol.json"
            old_bad = os.environ.get("BAD_MODE")
            try:
                os.environ["BAD_MODE"] = "near"
                diff_res = diff_tester.run_diff_test(spec, out_path=rec_path)
            finally:
                if old_bad is None:
                    os.environ.pop("BAD_MODE", None)
                else:
                    os.environ["BAD_MODE"] = old_bad
            self.assertTrue(diff_res["ok"], diff_res)
            self.assertTrue(diff_res["parity_passed"])
            self.assertEqual(diff_res["parity_mode"], "tolerance")
            self.assertFalse(diff_res["all_bitwise_equal"])
            self.assertFalse(diff_res["eligible_for_pick"])

            # Without --allow-tolerance-parity, pick still refuses by default
            refused = pick.run_pick(
                spec,
                diff_receipt=rec_path,
                rounds=2,
                warmup=1,
                l2_flush_mib=192,
                write_cache=False,
                bench_fn=_good_bench_slot,
            )
            self.assertFalse(refused["ok"])
            self.assertEqual(refused["status"], "REFUSED_DIFF_TEST")

            # With allow_tolerance_parity=True, pick authorizes and picks the faster candidate!
            picked = pick.run_pick(
                spec,
                diff_receipt=rec_path,
                rounds=3,
                warmup=1,
                l2_flush_mib=192,
                write_cache=False,
                allow_tolerance_parity=True,
                bench_fn=_good_bench_slot,
            )
            self.assertTrue(picked["ok"], picked)
            self.assertEqual(picked["status"], "PICKED")
            self.assertTrue(picked["allow_tolerance_parity"])
            self.assertEqual(picked["parity_mode"], "tolerance")

    # Bug 3: next Blackwell PDL overlap correction + template grouping + mangled suffix demangling
    def test_fix3_next_pdl_overlap_and_template_grouping(self) -> None:
        # First verify demangle_short_name directly fixes mangled suffix leaks
        m1 = "_ZN6basalt7kernels45_GLOBAL__N__99c1f880_12_dfly2_qsa_cu_4fbbc6f823gqa_batch_splitk_kernelILb0ELi2ELi8EEv13DflyQsaKvView"
        m2 = "_ZN6basalt7kernels6q4_moe48_GLOBAL__N__6c3248e3_15_qsa_dec_attn_cu_393adede13attn_chunk_v2ILi0ELb1EEEvv"
        m3 = "_ZN6basalt7kernels46_GLOBAL__N__e5c6e676_13_gdn_window_cu_d7c0359720rec_split_seg_kernelILi8ELi8EEEv6SegRow"
        self.assertEqual(analyzer.demangle_short_name(m1), "gqa_batch_splitk_kernel")
        self.assertEqual(analyzer.demangle_short_name(m2), "attn_chunk_v2")
        self.assertEqual(analyzer.demangle_short_name(m3), "rec_split_seg_kernel")

        with tempfile.TemporaryDirectory() as td:
            sq = Path(td) / "trace.sqlite"
            _create_pdl_and_template_sqlite(sq)
            res = agent_workflow.run_next(sq, chip="rtx_pro_6000_blackwell_workstation")
            self.assertTrue(res["ok"], res)
            # gqa_batch_splitk_kernel (<2,8>=100us + <4,8>=80us = 180us) MUST beat PDL-inflated fn_hc_w8192_dn8_s8 (raw 110us -> crit 20us)!
            bn = res["bottleneck"]
            self.assertEqual(bn["short_name"], "gqa_batch_splitk_kernel")
            self.assertEqual(bn["instantiation_count"], 2)
            self.assertAlmostEqual(bn["critical_path_ms"], 0.18, places=2)
            # Verify PDL overlap was detected and corrected on fn_hc_w8192_dn8_s8
            pdl_names = {p["short_name"]: p for p in res["pdl_overlaps"]}
            self.assertIn("fn_hc_w8192_dn8_s8", pdl_names)
            self.assertAlmostEqual(pdl_names["fn_hc_w8192_dn8_s8"]["raw_ms"], 0.11, places=2)
            self.assertAlmostEqual(pdl_names["fn_hc_w8192_dn8_s8"]["critical_path_ms"], 0.02, places=2)
            self.assertIn("PDL Overlap Corrected", res["action_card"])
            # Verify no leaked 'DflyQsaKvView' or 'E' short names
            top_names = [k["short_name"] for k in res["top_kernels"]]
            self.assertNotIn("DflyQsaKvView", top_names)
            self.assertNotIn("E", top_names)
            self.assertIn("attn_chunk_v2", top_names)

    # Bug 4: dev-check linter (no false-positive MISSING_L2_EVICT_FIRST on .v4.u32 / KV-cache) + multi-entry reporting
    def test_fix4_dev_check_linter_and_multi_instantiation(self) -> None:
        # 4a. 128-bit .v4.u32 loads MUST NOT trigger MISSING_L2_EVICT_FIRST on sm_120a
        v4_loads = "\n".join(f"    ld.global.v4.u32 {{%r1,%r2,%r3,%r4}}, [%rd1+{i*16}];" for i in range(16))
        ptx_v4 = (
            ".version 8.7\n.target sm_120a\n.address_size 64\n"
            ".visible .entry dense_gemv_v4() {\n"
            "    .reg .b32 %r<8>; .reg .f32 %f<4>; .reg .b64 %rd<2>;\n"
            + v4_loads
            + "\n    fma.rn.f32 %f1, %f2, %f3, %f1;\n    ret;\n}\n"
        )
        _, warns_v4 = agent_workflow._lint_blackwell_antipatterns(
            source_text=None,
            ptx_text=ptx_v4,
            arch="sm_120a",
            kernel_rec={"kernel": "dense_gemv_v4", "short_name": "dense_gemv_v4"},
        )
        self.assertNotIn("MISSING_L2_EVICT_FIRST", {w["code"] for w in warns_v4})

        # 4b. L2-beneficial KV-cache/GQA kernel MUST NOT trigger MISSING_L2_EVICT_FIRST
        scalar_loads = "\n".join(f"    ld.global.f32 %f1, [%rd1+{i*4}];" for i in range(16))
        ptx_kv = (
            ".version 8.7\n.target sm_120a\n.address_size 64\n"
            ".visible .entry gqa_batch_splitk_kernel() {\n"
            "    .reg .f32 %f<4>; .reg .b64 %rd<2>;\n"
            + scalar_loads
            + "\n    fma.rn.f32 %f1, %f2, %f3, %f1;\n    ret;\n}\n"
        )
        _, warns_kv = agent_workflow._lint_blackwell_antipatterns(
            source_text=None,
            ptx_text=ptx_kv,
            arch="sm_120a",
            kernel_rec={"kernel": "gqa_batch_splitk_kernel", "short_name": "gqa_batch_splitk_kernel"},
        )
        self.assertNotIn("MISSING_L2_EVICT_FIRST", {w["code"] for w in warns_kv})

        # 4c. Multi-instantiation reporting sorted by worst spills / register pressure
        with tempfile.TemporaryDirectory() as td:
            ptx_file = Path(td) / "multi.ptx"
            ptx_file.write_text(
                _make_ptx("sm_120a", "my_tpl_clean") + "\n.visible .entry my_tpl_heavy() { ret; }\n",
                encoding="utf-8",
            )
            fake_analyze = {
                "ok": True,
                "kernels": [
                    {
                        "kernel": "my_tpl_clean",
                        "short_name": "my_tpl",
                        "registers": 48,
                        "smem_bytes": 4096,
                        "local_mem_bytes": 0,
                        "stack_bytes": 0,
                        "spill_stores": 0,
                        "spill_loads": 0,
                        "occupancy": {"theoretical_occupancy_pct": 100.0, "limiter": "none"},
                        "verify_sync_gate": {"applicable": False},
                    },
                    {
                        "kernel": "my_tpl_heavy",
                        "short_name": "my_tpl",
                        "registers": 128,
                        "smem_bytes": 16384,
                        "local_mem_bytes": 64,
                        "stack_bytes": 64,
                        "spill_stores": 32,
                        "spill_loads": 32,
                        "occupancy": {"theoretical_occupancy_pct": 33.3, "limiter": "registers"},
                        "verify_sync_gate": {"applicable": False},
                    },
                ],
                "cache_hits": {},
            }
            with patch.object(agent_workflow, "analyze_file", return_value=fake_analyze):
                dc = agent_workflow.run_dev_check(ptx_file, arch="sm_120a", entry="my_tpl")
            self.assertEqual(dc["matched_entry_count"], 2)
            # Worst-spill instantiation MUST be first and selected!
            self.assertEqual(dc["matched_entries"][0]["kernel"], "my_tpl_heavy")
            self.assertEqual(dc["matched_entries"][1]["kernel"], "my_tpl_clean")
            self.assertEqual(dc["kernel"], "my_tpl_heavy")
            self.assertEqual(dc["verdict"], "FIX_BEFORE_GPU")
            self.assertIn("Matched Entries (2", dc["summary_text"])

    # Bug 5: graduate abba_timing.speedup_pct extracts pick/3 winner_stats.speedup_pct / geom_speedup_pct
    def test_fix5_graduate_extract_speedup_pct_from_winner_stats(self) -> None:
        p1 = {"ok": True, "status": "PICKED", "winner_label": "q4", "winner_stats": {"speedup_pct": 4.427}}
        p2 = {"ok": True, "status": "PICKED", "winner_label": "q4", "winner_stats": {"geom_speedup_pct": 6.53}}
        p3 = {"ok": True, "status": "PICKED", "winner_label": "q4", "comparisons": {"q4": {"geom_speedup_pct_exact": 5.12}}}
        self.assertAlmostEqual(agent_workflow._extract_speedup_pct(p1), 4.427, places=3)
        self.assertAlmostEqual(agent_workflow._extract_speedup_pct(p2), 6.53, places=2)
        self.assertAlmostEqual(agent_workflow._extract_speedup_pct(p3), 5.12, places=2)

    # Bug 6(a): chip-info --live concise by default, --full for full catalog
    def test_fix6a_chip_info_live_concise_by_default(self) -> None:
        fake_live = {"nvidia_smi": {"available": False, "devices": []}, "cuda_query": {"available": False, "devices": []}}
        with patch("cuda_xray.chip_profiles.query_live_devices", return_value=fake_live):
            rc_brief, out_brief, _ = _run_cli(["chip-info", "--live"])
            self.assertEqual(rc_brief, 0)
            self.assertLess(len(out_brief.encode("utf-8")), 6000, "chip-info --live must be concise by default")

            rc_full, out_full, _ = _run_cli(["chip-info", "--live", "--full"])
            self.assertEqual(rc_full, 0)
            self.assertGreater(len(out_full.encode("utf-8")), 50000, "chip-info --live --full should emit full catalog")

    # Bug 6(b): --nvcc-flag "-O3" accepted cleanly without argparse failure
    def test_fix6b_nvcc_flag_leading_dash(self) -> None:
        parser = cli.build_parser()
        args_an = parser.parse_args(["analyze", "foo.cu", "--nvcc-flag", "-O3", "--nvcc-flag", "--fmad=false"])
        self.assertEqual(args_an.nvcc_flag, ["-O3", "--fmad=false"])
        args_dc = parser.parse_args(["dev-check", "foo.cu", "--nvcc-flag", "-O3", "--nvcc-flag", "-lineinfo"])
        self.assertEqual(args_dc.nvcc_flag, ["-O3", "-lineinfo"])

    # Bug 6(c): dossier --next-json fallback when NCU is blocked by RmProfilingAdminOnly=1
    def test_fix6c_dossier_next_json_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sq = Path(td) / "trace.sqlite"
            _create_pdl_and_template_sqlite(sq)
            nxt_path = Path(td) / "next.json"
            nxt = agent_workflow.run_next(sq, chip="rtx_pro_6000_blackwell_workstation", out_path=nxt_path)
            self.assertTrue(nxt["ok"])

            wm_path = Path(td) / "wm.json"
            dos_json = Path(td) / "dossier.json"
            rc, out, err = _run_cli([
                "dossier",
                "--kernel",
                "gqa_batch_splitk_kernel",
                "--chip",
                "rtx_pro_6000_blackwell_workstation",
                "--next-json",
                str(nxt_path),
                "--world-model",
                str(wm_path),
                "--hypothesis",
                "use Q_ROWS=4 split-K",
                "--hypothesis-class",
                "structural",
                "--json-out",
                str(dos_json),
                "--json",
            ])
            self.assertEqual(rc, 0, f"dossier --next-json should authorize >=2% kernel: out={out} err={err}")
            obj = json.loads(dos_json.read_text(encoding="utf-8"))
            self.assertTrue(obj["ok"])
            self.assertTrue(obj["authorized"])

    # Bug 6(d): diff-test checks variant["binary"] for function_name instead of failing ENTRY_NOT_FOUND on separate diff_cmd[0]
    def test_fix6d_diff_test_external_cubin_runner(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Fake host ELF runner (x86_64) that has CUDA sections (e.g. L2 flush) but does NOT define target fn_name
            runner_exe = tdp / "external_runner"
            elf_hdr = bytearray(64)
            elf_hdr[0:4] = b"\x7fELF"
            elf_hdr[4] = 2
            elf_hdr[5] = 1
            elf_hdr[18:20] = (62).to_bytes(2, "little")
            runner_exe.write_bytes(bytes(elf_hdr))
            runner_exe.chmod(runner_exe.stat().st_mode | stat.S_IXUSR)

            # Separate PTX artifact that DOES define target function_name `df2q_gqa_split`
            ptx_a = tdp / "base.ptx"
            ptx_b = tdp / "cand.ptx"
            ptx_a.write_text(_make_ptx("sm_120a", "df2q_gqa_split"), encoding="utf-8")
            ptx_b.write_text(_make_ptx("sm_120a", "df2q_gqa_split"), encoding="utf-8")

            spec = {
                "spec_id": "ext_cubin_test",
                "device": {"name": "RTX PRO 6000", "sm_arch": "sm_120", "chip": "rtx_pro_6000_blackwell_workstation", "host_isa": "x86_64"},
                "seed": 42,
                "base_shape": {"n": 16},
                "inputs": [{"name": "x", "dtype": "f32", "elements": "n"}],
                "output_dtype": "f32",
                "output_elements": "n",
                "variants": [
                    {
                        "label": "base",
                        "binary": str(ptx_a),
                        "function_name": "df2q_gqa_split",
                        "diff_cmd": [str(runner_exe), "{binary}"],
                    },
                    {
                        "label": "cand",
                        "binary": str(ptx_b),
                        "function_name": "df2q_gqa_split",
                        "diff_cmd": [str(runner_exe), "{binary}"],
                    },
                ],
            }
            manifest = diff_tester.build_canonical_spec_manifest(spec)

            def _fake_port(input_path, *, entry=None, target_arch=None, target_host_isa=None, **_kw):
                p = Path(input_path).resolve()
                if p == runner_exe.resolve():
                    if entry:
                        return {"ok": False, "findings": [{"severity": "ERROR", "code": "ENTRY_NOT_FOUND", "message": f"No image defines {entry}"}]}
                    return {"ok": True, "findings": []}
                return {"ok": True, "findings": []}

            with patch.object(diff_tester, "elf_has_cuda_device_sections", side_effect=lambda p: Path(p).resolve() == runner_exe.resolve()), \
                 patch.object(diff_tester, "check_arch_portability", side_effect=_fake_port), \
                 patch.object(diff_tester.platform, "machine", return_value="x86_64"):
                errs, code = diff_tester._pre_exec_validate_diff_test(
                    spec["variants"],
                    manifest,
                    exec_fn=None,
                    expected_host_isa="x86_64",
                    expected_chip="rtx_pro_6000_blackwell_workstation",
                )
            self.assertEqual(errs, [], f"External cubin runner should not require fn_name in diff_cmd[0]: {errs}")
            self.assertEqual(code, "NONE")


class TestBenchKernel(unittest.TestCase):
    def test_scaffold_generation_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_cu = Path(td) / "bench_gqa.cu"
            rc, out, err = _run_cli(["bench-kernel", "--scaffold", "gqa_splitk", "--out", str(out_cu)])
            self.assertEqual(rc, 0, err)
            self.assertTrue(out_cu.is_file())
            txt = out_cu.read_text(encoding="utf-8")
            self.assertIn("__global__ void gqa_splitk", txt)
            self.assertIn("_xray_l2_flush_kernel", txt)
            self.assertIn("cudaEventElapsedTime", txt)
            self.assertIn("--dump-out", txt)

    def test_aborts_before_gpu_when_dev_check_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_cu = Path(td) / "base.cu"
            cand_cu = Path(td) / "cand.cu"
            base_cu.write_text("__global__ void k() {}", encoding="utf-8")
            cand_cu.write_text("__global__ void k() {}", encoding="utf-8")

            called_gpu = {"count": 0}

            def _never_run(*_a, **_kw):
                called_gpu["count"] += 1
                raise AssertionError("GPU runner must NOT be invoked when dev-check fails!")

            bad_dc = {
                "ok": False,
                "verdict": "FIX_BEFORE_GPU",
                "resources": {"registers": 128, "local_mem_bytes": 64, "spill_stores": 32, "spill_loads": 32},
                "verify_sync": {"status": "SKIPPED_PURE_ALU"},
                "blockers": [{"code": "LOCAL_MEM_SPILLS", "message": "spills detected"}],
            }
            res = bench_kernel.run_bench_kernel(
                baseline=base_cu,
                candidate=cand_cu,
                arch="sm_120a",
                dev_check_fn=lambda *_a, **_kw: bad_dc,
                run_fn=_never_run,
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["verdict"], "REVERT")
            self.assertTrue(res["aborted_before_gpu"])
            self.assertEqual(called_gpu["count"], 0)
            self.assertEqual(res["exit_code"], 2)

    def test_no_gpu_dry_run_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_cu = Path(td) / "base.cu"
            cand_cu = Path(td) / "cand.cu"
            base_cu.write_text("__global__ void k() {}", encoding="utf-8")
            cand_cu.write_text("__global__ void k() {}", encoding="utf-8")

            good_dc = {
                "ok": True,
                "verdict": "GO_TO_GPU",
                "resources": {"registers": 48, "local_mem_bytes": 0, "spill_stores": 0, "spill_loads": 0},
                "verify_sync": {"status": "SKIPPED_PURE_ALU"},
                "blockers": [],
            }
            res = bench_kernel.run_bench_kernel(
                baseline=base_cu,
                candidate=cand_cu,
                arch="sm_120a",
                shapes=["N=32768"],
                no_gpu=True,
                dev_check_fn=lambda *_a, **_kw: good_dc,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["verdict"], "DRY_RUN_CPU_OK")
            self.assertFalse(res["runtime_verified"])
            self.assertEqual(res["exit_code"], 0)

    def test_keep_and_revert_verdicts_with_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_bin = Path(td) / "base.bin"
            cand_bin = Path(td) / "cand.bin"
            base_bin.write_bytes(b"bin")
            cand_bin.write_bytes(b"bin")

            def _fake_runner_keep(cmd, **_kw):
                # Write identical FP64 dump file
                dump_idx = cmd.index("--dump-out") + 1
                arr = array.array("d", [1.0, 2.0, 3.0, 4.0])
                Path(cmd[dump_idx]).write_bytes(arr.tobytes())
                is_base = "base.bin" in cmd[0]
                med = 50.0 if is_base else 40.0
                payload = json.dumps({"ok": True, "median_us": med, "raw_samples_us": [med] * 5})
                return subprocess.CompletedProcess(cmd, 0, payload + "\n", "")

            res_keep = bench_kernel.run_bench_kernel(
                baseline=base_bin,
                candidate=cand_bin,
                shapes=["N=4"],
                warmup=2,
                iters=5,
                atol=1e-4,
                rtol=1e-4,
                run_fn=_fake_runner_keep,
            )
            self.assertTrue(res_keep["ok"], res_keep)
            self.assertEqual(res_keep["verdict"], "KEEP")
            self.assertAlmostEqual(res_keep["timing"]["speedup_pct"], 20.0, places=1)
            self.assertTrue(res_keep["parity"]["ok"])
            self.assertEqual(res_keep["parity"]["max_abs"], 0.0)
            self.assertAlmostEqual(res_keep["parity"]["cos"], 1.0, places=6)
            self.assertIn("KEEP (+20.0% standalone", res_keep["summary_text"])
            self.assertEqual(len(res_keep["summary_text"].splitlines()), 5)

            # Fast-but-buggy (+40% standalone) PARITY_FAIL -> SALVAGE_CANDIDATE (preserve branch instead of flat revert)
            def _fake_runner_bad_parity(cmd, **_kw):
                dump_idx = cmd.index("--dump-out") + 1
                is_base = "base.bin" in cmd[0]
                vals = [1.0, 2.0, 3.0, 4.0] if is_base else [1.0, 9.9, 3.0, 4.0]
                Path(cmd[dump_idx]).write_bytes(array.array("d", vals).tobytes())
                med = 50.0 if is_base else 30.0
                payload = json.dumps({"ok": True, "median_us": med, "raw_samples_us": [med] * 5})
                return subprocess.CompletedProcess(cmd, 0, payload + "\n", "")

            res_salvage = bench_kernel.run_bench_kernel(
                baseline=base_bin,
                candidate=cand_bin,
                shapes=["N=4"],
                atol=1e-4,
                rtol=1e-4,
                run_fn=_fake_runner_bad_parity,
            )
            self.assertFalse(res_salvage["ok"])
            self.assertEqual(res_salvage["verdict"], "SALVAGE_CANDIDATE")
            self.assertTrue(res_salvage["preserve_branch"])
            self.assertIn("PARITY_FAIL", res_salvage["verdict_detail"])
            self.assertEqual(res_salvage["exit_code"], 2)

            # Slow/marginal (+4% standalone) PARITY_FAIL -> REVERT
            def _fake_runner_slow_bad_parity(cmd, **_kw):
                dump_idx = cmd.index("--dump-out") + 1
                is_base = "base.bin" in cmd[0]
                vals = [1.0, 2.0, 3.0, 4.0] if is_base else [1.0, 9.9, 3.0, 4.0]
                Path(cmd[dump_idx]).write_bytes(array.array("d", vals).tobytes())
                med = 50.0 if is_base else 48.0
                payload = json.dumps({"ok": True, "median_us": med, "raw_samples_us": [med] * 5})
                return subprocess.CompletedProcess(cmd, 0, payload + "\n", "")

            res_fail = bench_kernel.run_bench_kernel(
                baseline=base_bin,
                candidate=cand_bin,
                shapes=["N=4"],
                atol=1e-4,
                rtol=1e-4,
                run_fn=_fake_runner_slow_bad_parity,
            )
            self.assertFalse(res_fail["ok"])
            self.assertEqual(res_fail["verdict"], "REVERT")
            self.assertIn("PARITY_FAIL", res_fail["verdict_detail"])
            self.assertEqual(res_fail["exit_code"], 2)


if __name__ == "__main__":
    unittest.main()
