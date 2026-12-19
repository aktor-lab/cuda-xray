"""CPU-only unit and integration tests for cuda-xray v0.5.1 field-discovered fixes.

Covers all 6 v0.5.1 code improvements + Blackwell experience seed + version consistency:
  1. Lachesis `verify-sync` & `dev-check` Blackwell PTX coverage:
     - `.L1::no_allocate.L2::evict_first.v8.b32` / `.v8.u32` / `.v4.u32` & `.L2::cache_hint`
     - `cp.async.bulk.prefetch.L2.global` (including non-triggering of spurious TMA litmus)
     - `.extern .func cudaGraphSetConditional` / `call.uni cudaGraphSetConditional(...)`
  2. Decode-only window scoping in `next`, `next --compare`, and `attribute-nsys`:
     - `--decode-only` (CUDA graph transition, prefill burst prefix, NVTX decode range)
     - `--nvtx-range`, `--after-kernel`, `--min-ts-ms`, `--max-ts-ms`
     - `--json-out` alias for `--out` on `next`
  3. `diff-test` / `arch-check` PTX 9.x support + PTX-only fallback (`metadata_source: "ptx_fallback"`)
     when `cuobjdump` is absent + demangled/substring `--entry` matching (fail-closed on 0 or >1)
  4. GB10 (`sm_121a`) chip-aware `pick` ABBA telemetry defaults (`clock 5%`, `power 50%`, `temp 10 C`,
     strict `2.0%` timing drift) + `lts__d_sectors_fill_sysmem.sum * 32` counter note
  5. `bench-kernel` multi-shape CLI convenience (repeatable & semicolon-separated `--shapes`)
  6. Seeded overnight generic Blackwell patterns in `experience.py`

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero GPU execution.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest import mock

import cuda_xray
from cuda_xray import (
    agent_workflow,
    arch_check,
    bench_kernel,
    cli,
    diff_tester,
    experience,
    lachesis,
    multi_kernel,
    pick,
)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


def _elf64_le(e_machine: int) -> bytes:
    hdr = bytearray(64)
    hdr[0:4] = b"\x7fELF"
    hdr[4] = 2  # ELFCLASS64
    hdr[5] = 1  # ELFDATA2LSB
    hdr[6] = 1
    hdr[16:18] = (2).to_bytes(2, "little")
    hdr[18:20] = int(e_machine).to_bytes(2, "little")
    return bytes(hdr)


def _build_prefill_decode_sqlite(
    path: Path,
    *,
    mode: str = "prefill_burst",
    decode_scale: float = 1.0,
) -> None:
    """Create a realistic Nsight Systems SQLite trace with initial prefill + steady-state decode."""
    con = sqlite3.connect(str(path))
    cur = con.cursor()
    cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    cur.execute(
        """
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER,
            "end" INTEGER,
            deviceId INTEGER,
            contextId INTEGER,
            streamId INTEGER,
            mangledName INTEGER,
            demangledName INTEGER,
            shortName INTEGER,
            gridX INTEGER,
            gridY INTEGER,
            gridZ INTEGER,
            blockX INTEGER,
            blockY INTEGER,
            blockZ INTEGER,
            staticSharedMemory INTEGER,
            dynamicSharedMemory INTEGER,
            localMemoryPerThread INTEGER,
            localMemoryTotal INTEGER,
            registersPerThread INTEGER,
            graphId INTEGER,
            graphNodeId INTEGER,
            correlationId INTEGER
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE NVTX_EVENTS (
            start INTEGER,
            "end" INTEGER,
            text TEXT,
            textId INTEGER
        )
        """
    )

    strings = {
        1: "_Z16prefill_gemm_bigPKfS0_Pfiii",
        2: "prefill_gemm_big(const float*, const float*, float*, int, int, int)",
        3: "Kernel2",
        4: "_Z18decode_gemv_planarPKhPKfPfii",
        5: "decode_gemv_planar(const unsigned char*, const float*, float*, int, int)",
        6: "decode_gemv_planar",
        7: "_Z15decode_gqa_kernPKfPfii",
        8: "decode_gqa_kern(const float*, float*, int, int)",
        9: "decode_gqa_kern",
        10: "prefill_phase",
        11: "decode_step",
    }
    cur.executemany("INSERT INTO StringIds VALUES (?, ?)", list(strings.items()))

    rows = []
    # Prefill burst at t = [10 ms .. 70 ms]: 3 large Kernel2 prefill calls (20 ms each = 60 ms total!)
    t_ns = 10_000_000
    corr = 100
    for _ in range(3):
        dur = 20_000_000
        rows.append((
            t_ns, t_ns + dur, 0, 1, 7,
            1, 2, 3,
            256, 1, 1, 128, 1, 1,
            16384, 0, 0, 0, 64,
            0, 0, corr,
        ))
        t_ns += dur + 500_000
        corr += 1
    prefill_end_ns = t_ns

    # Steady-state decode at t = [80 ms .. ~100 ms]: 20 decode rounds (gemv + gqa)
    t_ns = 80_000_000
    decode_start_ns = t_ns
    g_id = 42 if mode == "cuda_graph" else 0
    for _ in range(20):
        d1 = int(round(300_000 * decode_scale))  # 300 us
        rows.append((
            t_ns, t_ns + d1, 0, 1, 7,
            4, 5, 6,
            128, 1, 1, 128, 1, 1,
            4096, 0, 0, 0, 48,
            g_id, g_id, corr,
        ))
        t_ns += d1 + 10_000
        corr += 1
        d2 = 100_000  # 100 us
        rows.append((
            t_ns, t_ns + d2, 0, 1, 7,
            7, 8, 9,
            64, 1, 1, 128, 1, 1,
            2048, 0, 0, 0, 40,
            g_id, g_id, corr,
        ))
        t_ns += d2 + 10_000
        corr += 1
    decode_end_ns = t_ns

    cur.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )

    if mode == "nvtx_decode":
        cur.execute('INSERT INTO NVTX_EVENTS (start, "end", text, textId) VALUES (?, ?, ?, ?)', (10_000_000, prefill_end_ns, "prefill_phase", 10))
        cur.execute('INSERT INTO NVTX_EVENTS (start, "end", text, textId) VALUES (?, ?, ?, ?)', (decode_start_ns, decode_end_ns, "decode_step", 11))

    con.commit()
    con.close()


class TestGap1LachesisBlackwellPtxCoverage(unittest.TestCase):
    """Gap 1: Combined L1/L2 cache hints, cp.async.bulk.prefetch, and cudaGraphSetConditional."""

    SAMPLE_3OPS_PTX = """\
.version 8.8
.target sm_121a
.address_size 64

.extern .func cudaGraphSetConditional (
    .param .b64 cudaGraphSetConditional_param_0,
    .param .b32 cudaGraphSetConditional_param_1
);

.visible .entry bw_gb10_cond_stream(
    .param .u64 p_in,
    .param .u64 p_cond,
    .param .u32 p_val
)
{
    .shared .align 4 .u32 smem[64];
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_cond];
    ld.param.u32 %r12, [p_val];
    cp.async.bulk.prefetch.L2.global [%rd1], 256;
    ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%r1,%r2,%r3,%r4,%r5,%r6,%r7,%r8}, [%rd1];
    ld.global.L1::no_allocate.L2::evict_first.v8.u32 {%r1,%r2,%r3,%r4,%r5,%r6,%r7,%r8}, [%rd1+32];
    ld.global.L1::no_allocate.L2::evict_first.v4.u32 {%r1,%r2,%r3,%r4}, [%rd1+64];
    ld.global.L2::cache_hint.v4.u32 {%r1,%r2,%r3,%r4}, [%rd1+80], %rd3;
    st.shared.u32 [smem], %r1;
    bar.sync 0;
    ld.shared.u32 %r9, [smem];
    membar.gl;
    atom.global.add.u32 %r10, [%rd1], 1;
    setp.eq.u32 %p1, %r9, 0;
    @%p1 bra $L__DONE;
    {
        .param .b64 param0;
        st.param.b64 [param0+0], %rd2;
        .param .b32 param1;
        st.param.b32 [param1+0], %r12;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
$L__DONE:
    ret;
}
"""

    def test_safe_noop_normalization_preserves_sync_and_records_all_3_ops(self) -> None:
        norm_ptx, meta = lachesis.normalize_safe_blackwell_noops(self.SAMPLE_3OPS_PTX)
        self.assertTrue(meta["noops_normalized"])
        kinds = {op["kind"] for op in meta["normalized_ops"]}
        self.assertEqual(kinds, {"cache_policy_hint", "l2_bulk_prefetch", "device_graph_conditional"})
        self.assertEqual(meta["stripped_cache_hints"]["L1::no_allocate"], 3)
        self.assertEqual(meta["stripped_cache_hints"]["L2::evict_first"], 3)
        self.assertEqual(meta["stripped_cache_hints"]["L2::cache_hint"], 1)
        self.assertEqual(meta["l2_bulk_prefetch_count"], 1)
        self.assertEqual(meta["device_graph_conditional_count"], 1)

        non_comment = "\n".join(
            ln.split("//", 1)[0] for ln in norm_ptx.splitlines() if ln.split("//", 1)[0].strip()
        )
        # All 3 unsupported no-op constructs stripped cleanly
        self.assertNotIn("L1::no_allocate", non_comment)
        self.assertNotIn("L2::evict_first", non_comment)
        self.assertNotIn("L2::cache_hint", non_comment)
        self.assertNotIn("cp.async.bulk.prefetch", non_comment)
        self.assertNotIn("cudaGraphSetConditional", non_comment)
        # Underlying wide loads + ALL sync/memory/branch edges preserved intact!
        self.assertIn("ld.global.v8.b32", non_comment)
        self.assertIn("ld.global.v8.u32", non_comment)
        self.assertIn("ld.global.v4.u32 {%r1,%r2,%r3,%r4}, [%rd1+80];", non_comment)
        self.assertIn("st.shared.u32 [smem], %r1;", non_comment)
        self.assertIn("bar.sync 0;", non_comment)
        self.assertIn("ld.shared.u32 %r9, [smem];", non_comment)
        self.assertIn("membar.gl;", non_comment)
        self.assertIn("atom.global.add.u32 %r10, [%rd1], 1;", non_comment)
        self.assertIn("@%p1 bra $L__DONE;", non_comment)

    def test_l2_bulk_prefetch_does_not_trigger_false_tma_litmus(self) -> None:
        prefetch_only = """\
.version 8.8
.target sm_121a
.address_size 64
.visible .entry prefetch_stream(.param .u64 p0) {
    .reg .b32 %r<10>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [p0];
    cp.async.bulk.prefetch.L2.global [%rd1], 128;
    ld.global.L1::no_allocate.L2::evict_first.v8.u32 {%r1,%r2,%r3,%r4,%r5,%r6,%r7,%r8}, [%rd1];
    ret;
}
"""
        ext = lachesis.extract_litmus_params_from_ptx(prefetch_only)
        self.assertFalse(ext["applicable"])
        self.assertNotIn("tma-mbarrier-ring", ext["matched_templates"])
        self.assertEqual(ext["primitive_counts"].get("cp.async.bulk.prefetch"), 1)

    def test_verify_ptx_sync_auto_recovers_all_3_ops_without_allow_blackwell_shims(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ptx_p = Path(td) / "bw3.ptx"
            ptx_p.write_text(self.SAMPLE_3OPS_PTX, encoding="utf-8")
            fake_bin = Path(td) / "fake_evtchk"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)

            seen_texts: list[str] = []

            def fake_run(cmd, **kwargs):
                txt = Path(cmd[1]).read_text(encoding="utf-8")
                seen_texts.append(txt)
                non_c = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("//"))
                if ".L2::evict_first" in non_c:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="NOTCOV\tk.ptx\t-\tnot read: .L2::evict_first\n", stderr=""
                    )
                if "cp.async.bulk.prefetch" in non_c:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="NOTCOV\tk.ptx\t-\tno source: cp.async.bulk.prefetch.L2.global\n", stderr=""
                    )
                if "cudaGraphSetConditional" in non_c:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="REFUSED\tk.ptx\t-\trefused: .func cudaGraphSetConditional\n", stderr=""
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="DECODED\tk.ptx\t-\n", stderr="")

            res = lachesis.verify_ptx_sync(
                ptx_path=ptx_p,
                entry="bw_gb10_cond_stream",
                allow_blackwell_shims=False,
                evtchk_bin=fake_bin,
                run_fn=fake_run,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["status"], "DECODED")
            self.assertEqual(res["decode_mode"], "native_evtchk_normalized_noops")
            self.assertTrue(res["noops_normalized"])
            self.assertFalse(res["shims_applied"])
            self.assertEqual(len(seen_texts), 2)
            kinds = {op["kind"] for op in res["normalized_ops"]}
            self.assertEqual(kinds, {"cache_policy_hint", "l2_bulk_prefetch", "device_graph_conditional"})

            # Also verify live against real evtchk when installed on host!
            real_bin, _ = lachesis.discover_evtchk()
            if real_bin:
                r_live = lachesis.verify_ptx_sync(
                    ptx_path=ptx_p,
                    entry="bw_gb10_cond_stream",
                    allow_blackwell_shims=False,
                    evtchk_bin=real_bin,
                )
                self.assertTrue(r_live["ok"], r_live)
                self.assertEqual(r_live["status"], "DECODED")


class TestGap2NextAndAttributeNsysWindowScoping(unittest.TestCase):
    """Gap 2: --decode-only, --nvtx-range, --after-kernel, --min-ts-ms/--max-ts-ms, --json-out."""

    def test_decode_only_trims_prefill_burst_and_reports_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sq = Path(td) / "trace.sqlite"
            _build_prefill_decode_sqlite(sq, mode="prefill_burst")

            # Unscoped: prefill Kernel2 / prefill_gemm_big (60 ms) dominates #1 bottleneck!
            full = agent_workflow.run_next(sq)
            self.assertTrue(full["ok"])
            self.assertEqual(full["bottleneck"]["short_name"], "prefill_gemm_big")

            # --decode-only: drops prefill burst -> decode_gemv_planar is #1!
            dec = agent_workflow.run_next(sq, decode_only=True)
            self.assertTrue(dec["ok"], dec)
            self.assertEqual(dec["bottleneck"]["short_name"], "decode_gemv_planar")
            win = dec["window"]
            self.assertTrue(win["scoped"])
            self.assertTrue(win["trimmed"])
            self.assertEqual(win["method"], "decode_only:after_prefill_burst")
            self.assertEqual(win["dropped_kernels"], 3)
            self.assertEqual(win["kept_kernels"], 40)
            self.assertAlmostEqual(win["start_ms"], 80.0, places=2)
            self.assertIn("Window: [80.00 ms,", dec["action_card"])

    def test_decode_only_cuda_graph_and_nvtx_and_explicit_filters(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. CUDA Graph steady-state auto-detection
            sq_cg = Path(td) / "cg.sqlite"
            _build_prefill_decode_sqlite(sq_cg, mode="cuda_graph")
            res_cg = agent_workflow.run_next(sq_cg, decode_only=True)
            self.assertTrue(res_cg["ok"])
            self.assertEqual(res_cg["window"]["method"], "decode_only:cuda_graph_steady_state")
            self.assertEqual(res_cg["bottleneck"]["short_name"], "decode_gemv_planar")
            self.assertEqual(res_cg["window"]["dropped_kernels"], 3)

            # 2. NVTX decode auto-detection + explicit --nvtx-range
            sq_nv = Path(td) / "nvtx.sqlite"
            _build_prefill_decode_sqlite(sq_nv, mode="nvtx_decode")
            res_nv_auto = agent_workflow.run_next(sq_nv, decode_only=True)
            self.assertEqual(res_nv_auto["window"]["method"], "decode_only:nvtx_decode")
            self.assertEqual(res_nv_auto["bottleneck"]["short_name"], "decode_gemv_planar")

            res_nv_exp = agent_workflow.run_next(sq_nv, nvtx_range="decode_step")
            self.assertEqual(res_nv_exp["window"]["method"], "nvtx_range")
            self.assertEqual(res_nv_exp["window"]["kept_kernels"], 40)

            with self.assertRaises(ValueError):
                agent_workflow.run_next(sq_nv, nvtx_range="nonexistent_range_xyz")

            # 3. --after-kernel & --min-ts-ms / --max-ts-ms
            res_ak = agent_workflow.run_next(sq_cg, after_kernel="Kernel2")
            self.assertEqual(res_ak["window"]["method"], "after_kernel")
            self.assertEqual(res_ak["bottleneck"]["short_name"], "decode_gemv_planar")
            self.assertEqual(res_ak["window"]["kept_kernels"], 40)

            res_ts = agent_workflow.run_next(sq_cg, min_ts_ms=80.0, max_ts_ms=85.0)
            self.assertEqual(res_ts["window"]["method"], "ts_bounds")
            self.assertGreater(res_ts["window"]["kept_kernels"], 0)
            self.assertLess(res_ts["window"]["kept_kernels"], 40)
            self.assertGreaterEqual(res_ts["window"]["start_ms"], 80.0)
            self.assertLessEqual(res_ts["window"]["end_ms"], 85.0)

    def test_next_json_out_alias_and_compare_and_attribute_nsys_decode_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_sq = Path(td) / "base.sqlite"
            cand_sq = Path(td) / "cand.sqlite"
            _build_prefill_decode_sqlite(base_sq, mode="prefill_burst", decode_scale=1.0)
            _build_prefill_decode_sqlite(cand_sq, mode="prefill_burst", decode_scale=0.5)

            out_json = Path(td) / "next_out.json"
            rc, out, err = _run_cli([
                "next", str(cand_sq),
                "--compare", str(base_sq),
                "--decode-only",
                "--json-out", str(out_json),
            ])
            self.assertEqual(rc, 0, err)
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["bottleneck"]["short_name"], "decode_gemv_planar")
            self.assertTrue(payload["compare"]["baseline_window"]["trimmed"])
            # Candidate decode_gemv_planar dropped from 6000 us -> 3000 us (-3000 us)!
            wins = {w["short_name"]: w["delta_us"] for w in payload["compare"]["top_wins"]}
            self.assertLess(wins.get("decode_gemv_planar", 0.0), -2500.0)

            # attribute-nsys with --decode-only via CLI
            rc_a, out_a, err_a = _run_cli([
                "attribute-nsys",
                "--baseline", str(base_sq),
                "--merged", str(cand_sq),
                "--edited-kernels", "decode_gemv_planar",
                "--rounds-baseline", "20",
                "--rounds-merged", "20",
                "--decode-only",
                "--json",
            ])
            self.assertEqual(rc_a, 0, err_a)
            attr = json.loads(out_a)
            self.assertTrue(attr["ok"])
            self.assertTrue(attr["window"]["baseline"]["trimmed"])
            self.assertTrue(attr["window"]["merged"]["trimmed"])
            # Prefill Kernel2 was trimmed out; only decode kernels remain!
            k_names = {k["short_name"] for k in attr["kernels"]}
            self.assertNotIn("Kernel2", k_names)
            self.assertIn("decode_gemv_planar", k_names)
            self.assertAlmostEqual(attr["totals"]["delta_us_per_round"], -150.0, delta=2.0)


class TestGap3DiffTestPtx9FallbackAndDemangledEntry(unittest.TestCase):
    """Gap 3: PTX 9.x support, PTX-only fallback without cuobjdump, demangled/substring --entry."""

    PTX_94_MANGLED = """\
.version 9.4
.target sm_120a
.address_size 64

.visible .entry _Z20gqa_trunk_mma_splitkPKfPfiii(
    .param .u64 p0
)
{
    ret;
}

.visible .entry _ZN4attn16flash_mqa_helperEPKfPf(
    .param .u64 p0
)
{
    ret;
}
"""

    def test_ptx_94_accepted_and_invalid_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p94 = Path(td) / "k94.ptx"
            p94.write_text(self.PTX_94_MANGLED, encoding="utf-8")
            res = arch_check.check_arch_portability(
                input_path=p94,
                entry="gqa_trunk_mma_splitk",
                target_arch="sm_120a",
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["metadata_source"], "ptx_direct")
            self.assertEqual(res["images"][0]["ptx_version"], "9.4")

            # Invalid old version on sm_120a still fails closed
            p85 = Path(td) / "k85.ptx"
            p85.write_text(self.PTX_94_MANGLED.replace("9.4", "8.5"), encoding="utf-8")
            res85 = arch_check.check_arch_portability(input_path=p85, target_arch="sm_120a")
            self.assertFalse(res85["ok"])
            self.assertIn("PTX_METADATA_UNVERIFIED", {f["code"] for f in res85["findings"]})

    def test_demangled_and_substring_entry_matching_and_fail_closed_ambiguity(self) -> None:
        entries = [
            "_Z20gqa_trunk_mma_splitkPKfPfiii",
            "_ZN4attn16flash_mqa_helperEPKfPf",
            "_Z14gemv_tile_v1_aPKfPf",
            "_Z14gemv_tile_v1_bPKfPf",
        ]
        # Exact demangled base match
        sym, err, _ = arch_check.resolve_entry_symbol(entries, "gqa_trunk_mma_splitk")
        self.assertIsNone(err)
        self.assertEqual(sym, "_Z20gqa_trunk_mma_splitkPKfPfiii")

        # Nested namespace demangled match
        sym2, err2, _ = arch_check.resolve_entry_symbol(entries, "flash_mqa_helper")
        self.assertIsNone(err2)
        self.assertEqual(sym2, "_ZN4attn16flash_mqa_helperEPKfPf")

        # Ambiguous substring fails closed
        sym_a, err_a, m_a = arch_check.resolve_entry_symbol(entries, "gemv_tile_v1")
        self.assertIsNone(sym_a)
        self.assertEqual(err_a, "AMBIGUOUS_ENTRY")
        self.assertEqual(len(m_a), 2)

        # Missing entry fails closed
        sym_m, err_m, _ = arch_check.resolve_entry_symbol(entries, "does_not_exist")
        self.assertIsNone(sym_m)
        self.assertEqual(err_m, "ENTRY_NOT_FOUND")

        # Ambiguous check through check_arch_portability fails closed
        with tempfile.TemporaryDirectory() as td:
            p_amb = Path(td) / "amb.ptx"
            p_amb.write_text(
                ".version 9.4\n.target sm_120a\n.address_size 64\n"
                ".visible .entry _Z14gemv_tile_v1_aPKfPf() { ret; }\n"
                ".visible .entry _Z14gemv_tile_v1_bPKfPf() { ret; }\n",
                encoding="utf-8",
            )
            r_amb = arch_check.check_arch_portability(
                input_path=p_amb, entry="gemv_tile_v1", target_arch="sm_120a"
            )
            self.assertFalse(r_amb["ok"])
            self.assertIn("AMBIGUOUS_ENTRY", {f["code"] for f in r_amb["findings"]})

    def test_ptx_fallback_when_cuobjdump_unavailable_in_arch_check_and_diff_test(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cubin_b = root / "base.cubin"
            cubin_c = root / "cand.cubin"
            ptx_b = root / "base.ptx"
            ptx_c = root / "cand.ptx"
            cubin_b.write_bytes(_elf64_le(190))
            cubin_c.write_bytes(_elf64_le(190))
            ptx_b.write_text(self.PTX_94_MANGLED, encoding="utf-8")
            ptx_c.write_text(self.PTX_94_MANGLED, encoding="utf-8")

            def missing_cuobjdump(cmd):
                raise FileNotFoundError("No such file or directory: 'cuobjdump'")

            # Direct arch_check with sibling .ptx fallback -> metadata_source == "ptx_fallback"
            ac = arch_check.check_arch_portability(
                input_path=cubin_b,
                entry="gqa_trunk_mma_splitk",
                target_arch="sm_120a",
                run_fn=missing_cuobjdump,
            )
            self.assertTrue(ac["ok"], ac)
            self.assertEqual(ac["metadata_source"], "ptx_fallback")
            self.assertIn("PTX_FALLBACK_METADATA", {f["code"] for f in ac["findings"]})

            # Without sibling/explicit .ptx -> still fails closed with CUOBJDUMP_UNAVAILABLE
            orphan = root / "orphan.cubin"
            orphan.write_bytes(_elf64_le(190))
            ac_fail = arch_check.check_arch_portability(
                input_path=orphan,
                entry="gqa_trunk_mma_splitk",
                target_arch="sm_120a",
                run_fn=missing_cuobjdump,
            )
            self.assertFalse(ac_fail["ok"])
            self.assertIn("CUOBJDUMP_UNAVAILABLE", {f["code"] for f in ac_fail["findings"]})

            # End-to-end diff-test with unmangled function_name + cubin + PTX 9.4 fallback when cuobjdump is absent
            spec = {
                "id": "v051-ptx94-fallback",
                "device": {
                    "name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                    "sm_arch": "sm_120a",
                    "device_index": 0,
                    "device_uuid": "GPU-11111111-2222-3333-4444-555555555555",
                },
                "output_dtype": "f32",
                "output_elements": "N",
                "base_shape": {"N": 64},
                "inputs": [{"name": "x", "elements": "N", "dtype": "f32"}],
                "variants": [
                    {
                        "label": "base",
                        "binary": str(cubin_b),
                        "ptx": str(ptx_b),
                        "function_name": "gqa_trunk_mma_splitk",
                    },
                    {
                        "label": "cand",
                        "binary": str(cubin_c),
                        "ptx": str(ptx_c),
                        "function_name": "gqa_trunk_mma_splitk",
                    },
                ],
            }

            def stub_exec(variant, shape, inputs_map, guarded_out, canary_b, out_b):
                vals = diff_tester.unpack_elements(inputs_map["x"], "f32")
                payload = diff_tester.pack_elements([float(v) * 2.0 for v in vals], "f32")
                buf = guarded_out[:canary_b] + payload + guarded_out[canary_b + out_b :]
                return True, buf, dict(inputs_map), ""

            with mock.patch.object(arch_check, "_dump", side_effect=FileNotFoundError("cuobjdump missing")):
                rec = diff_tester.run_diff_test(spec, exec_fn=stub_exec)
            self.assertTrue(rec["ok"], rec)
            self.assertEqual(rec.get("metadata_source"), "ptx_fallback")


class TestGap4Gb10ChipAwarePickTelemetryDefaults(unittest.TestCase):
    """Gap 4: GB10 SoC chip-aware ABBA telemetry defaults + strict 2.0% timing drift."""

    def _make_pick_fixture(self, root: Path, *, chip: str, sm_arch: str, dev_name: str):
        base_ptx = root / "base.ptx"
        cand_ptx = root / "cand.ptx"
        ptx_txt = f".version 9.1\n.target {sm_arch}\n.address_size 64\n.visible .entry kern_mma() {{ ret; }}\n"
        base_ptx.write_text(ptx_txt, encoding="utf-8")
        cand_ptx.write_text(ptx_txt, encoding="utf-8")
        tc = {
            "cuda_version": "13.0",
            "nvcc_version": "13.0.48",
            "driver_version": "580.65",
            "sm_arch": sm_arch,
            "cxx_compiler": "g++ 13",
            "flags": ["-O3"],
        }
        spec = {
            "id": f"gb10-defaults-{chip}",
            "device": {
                "name": dev_name,
                "chip": chip,
                "sm_arch": sm_arch,
                "device_index": 0,
                "device_uuid": "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                "l2_cache_mib": 24,
            },
            "toolchain": tc,
            "output_dtype": "f32",
            "output_elements": "N",
            "base_shape": {"N": 64},
            "inputs": [{"name": "x", "elements": "N", "dtype": "f32"}],
            "variants": [
                {"label": "scalar", "binary": str(base_ptx), "function_name": "kern_mma", "toolchain": tc},
                {"label": "mma", "binary": str(cand_ptx), "function_name": "kern_mma", "toolchain": tc},
            ],
        }

        def stub_diff(variant, shape, inputs_map, guarded_out, canary_b, out_b):
            vals = diff_tester.unpack_elements(inputs_map["x"], "f32")
            payload = diff_tester.pack_elements([float(v) + 1.0 for v in vals], "f32")
            buf = guarded_out[:canary_b] + payload + guarded_out[canary_b + out_b :]
            return True, buf, dict(inputs_map), ""

        receipt = diff_tester.run_diff_test(spec, exec_fn=stub_diff)
        self.assertTrue(receipt["ok"], receipt)
        return spec, receipt

    def test_gb10_defaults_accept_mma_vs_scalar_power_and_temp_ramp_but_reject_timing_drift(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec_gb10, rec_gb10 = self._make_pick_fixture(
                root, chip="gb10", sm_arch="sm_121a", dev_name="NVIDIA GB10"
            )
            cache_p = root / "pick_cache.json"

            # Simulate real GB10 SoC MMA (~28.5 W) vs scalar (~19.0 W) -> ~33% power delta, +6.0 C ramp, 0.38% timing drift!
            slot_idx = {"n": 0}

            def make_bench_fn(*, timing_drift_pct: float = 0.38, power_drift_ramp_pct: float = 0.0):
                slot_idx["n"] = 0

                def _bench(variant, slot, is_warmup, flush_mib, run_nonce=None):
                    t0 = time.time()
                    lbl = variant["label"]
                    if is_warmup:
                        return {
                            "ok": True,
                            "variant": lbl,
                            "slot": slot,
                            "run_nonce": run_nonce,
                            "warmup": 2,
                            "warmup_executed": 2,
                            "device_uuid": "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                            "chip": "gb10",
                        }
                    k = slot_idx["n"]
                    slot_idx["n"] += 1
                    is_mma = lbl == "mma"
                    # Rock-solid timing for scalar (100 us + tiny drift) vs fast mma (35 us)
                    drift_mult = 1.0 + (timing_drift_pct / 100.0) * (k / 11.0)
                    med = (35.0 if is_mma else 100.0) * drift_mult
                    samples = [med] * 10
                    pwr_base = 28.5 if is_mma else 19.0
                    pwr = pwr_base * (1.0 + (power_drift_ramp_pct / 100.0) * (k / 11.0))
                    clk = 2400.0 if is_mma else 2480.0  # ~3.3% clock diff (<5% GB10 default, >2% discrete default)
                    temp = 58.0 + 0.6 * k  # +6.6 C passive ramp (<10 C GB10 default, >5 C discrete default)
                    t1 = time.time()
                    if t1 <= t0:
                        t1 = t0 + 1e-6
                    mid = 0.5 * (t0 + t1)
                    return {
                        "ok": True,
                        "mode": "bench",
                        "variant": lbl,
                        "function_name": "kern_mma",
                        "slot": slot,
                        "run_nonce": run_nonce,
                        "sm_arch": "sm_121a",
                        "chip": "gb10",
                        "device": "NVIDIA GB10",
                        "device_index": 0,
                        "device_uuid": "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                        "dtype": "f32",
                        "output_elements": 64,
                        "shape": {"N": 64},
                        "warmup": 2,
                        "warmup_executed": 2,
                        "iters": 10,
                        "raw_samples_us": samples,
                        "median_us": med,
                        "l2_cache_bytes": 24 * 1024 * 1024,
                        "l2_flushed_bytes": max(flush_mib, 192) * 1024 * 1024,
                        "measurement_start_s": t0,
                        "measurement_end_s": t1,
                        "telemetry_device_uuid": "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                        "telemetry_timestamps_s": [0.5 * (t0 + mid), 0.5 * (mid + t1)],
                        "telemetry_sample_intervals_s": [[t0, mid], [mid, t1]],
                        "clock_sm_mhz": clk,
                        "power_w": pwr,
                        "temp_c": temp,
                    }

                return _bench

            # 1. GB10 auto-defaults -> PICKED cleanly with gb10_soc profile & NCU counter note!
            r_gb10 = pick.run_pick(
                spec_gb10,
                diff_receipt=rec_gb10,
                chip="gb10",
                rounds=3,
                warmup=2,
                l2_flush_mib=192,
                cache_path=cache_p,
                bench_fn=make_bench_fn(timing_drift_pct=0.38),
            )
            self.assertTrue(r_gb10["ok"], r_gb10)
            self.assertEqual(r_gb10["status"], "PICKED")
            self.assertEqual(r_gb10["winner_label"], "mma")
            self.assertEqual(r_gb10["telemetry_defaults_profile"], "gb10_soc")
            self.assertEqual(r_gb10["drift"]["thresholds"]["max_clock_drift_pct"], 5.0)
            self.assertEqual(r_gb10["drift"]["thresholds"]["max_power_drift_pct"], 50.0)
            self.assertEqual(r_gb10["drift"]["thresholds"]["max_temp_drift_c"], 10.0)
            self.assertEqual(r_gb10["drift"]["thresholds"]["max_timing_drift_pct"], 2.0)
            self.assertIn("lts__d_sectors_fill_sysmem.sum * 32", r_gb10["ncu_memory_counter_note"])

            # 2. Explicit CLI override on GB10 (e.g. max_power_drift_pct=15.0) overrides default -> REJECTED_DRIFT!
            r_override = pick.run_pick(
                spec_gb10,
                diff_receipt=rec_gb10,
                chip="gb10",
                rounds=3,
                warmup=2,
                l2_flush_mib=192,
                max_power_drift_pct=15.0,
                write_cache=False,
                bench_fn=make_bench_fn(timing_drift_pct=0.38, power_drift_ramp_pct=25.0),
            )
            self.assertFalse(r_override["ok"])
            self.assertEqual(r_override["status"], "REJECTED_DRIFT")

            # 3. Strict 2.0% timing drift gate stays UNCHANGED on GB10 -> 5.0% timing drift MUST reject!
            r_tdrift = pick.run_pick(
                spec_gb10,
                diff_receipt=rec_gb10,
                chip="gb10",
                rounds=3,
                warmup=2,
                l2_flush_mib=192,
                write_cache=False,
                bench_fn=make_bench_fn(timing_drift_pct=5.0),
            )
            self.assertFalse(r_tdrift["ok"])
            self.assertEqual(r_tdrift["status"], "REJECTED_DRIFT")

            # 4. Discrete GPU thresholds remain strict (2.0 / 10.0 / 5.0)
            disc_cfg = pick.resolve_pick_telemetry_thresholds(chip="rtx_5090", sm_arch="sm_120a")
            self.assertFalse(disc_cfg["is_gb10"])
            self.assertEqual(disc_cfg["profile"], "discrete_gpu")
            self.assertEqual(disc_cfg["max_clock_drift_pct"], 2.0)
            self.assertEqual(disc_cfg["max_power_drift_pct"], 10.0)
            self.assertEqual(disc_cfg["max_temp_drift_c"], 5.0)
            self.assertIsNone(disc_cfg["ncu_memory_counter_note"])


class TestGap5BenchKernelMultiShapeCli(unittest.TestCase):
    """Gap 5: bench-kernel repeatable and semicolon-separated --shapes support."""

    def test_parse_shapes_spec_all_forms(self) -> None:
        self.assertEqual(bench_kernel.parse_shapes_spec(None), ["default"])
        self.assertEqual(bench_kernel.parse_shapes_spec("N=32768"), ["N=32768"])
        self.assertEqual(
            bench_kernel.parse_shapes_spec("M=1,N=4096;M=4,N=4096"),
            ["M=1,N=4096", "M=4,N=4096"],
        )
        self.assertEqual(
            bench_kernel.parse_shapes_spec(["M=1,N=4096", "M=4,N=4096"]),
            ["M=1,N=4096", "M=4,N=4096"],
        )
        self.assertEqual(
            bench_kernel.parse_shapes_spec(["M=1,N=4096;M=4,N=4096", "M=8,N=4096"]),
            ["M=1,N=4096", "M=4,N=4096", "M=8,N=4096"],
        )

    def test_cli_bench_kernel_repeatable_and_semicolon_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runner_py = root / "mock_runner.py"
            runner_py.write_text(
                "import json, sys\n"
                "args = sys.argv[1:]\n"
                "variant = args[0]\n"
                "shape = args[1]\n"
                "us = 20.0 if variant == 'baseline' else 12.0\n"
                "print(json.dumps({'ok': True, 'shape': shape, 'median_us': us, 'raw_samples_us': [us]*5, 'output_values': [1.0, 2.0, 3.0]}))\n",
                encoding="utf-8",
            )
            tpl = f"{cli.sys.executable} {runner_py} {{variant}} {{shape}}"

            # 1. Repeatable --shapes
            rc1, out1, err1 = _run_cli([
                "bench-kernel",
                "--runner", tpl,
                "--shapes", "M=1,N=4096",
                "--shapes", "M=4,N=4096",
                "--skip-dev-check",
                "--json",
            ])
            self.assertEqual(rc1, 0, err1)
            r1 = json.loads(out1)
            self.assertEqual(r1["verdict"], "KEEP")
            self.assertEqual(r1["shapes"], ["M=1,N=4096", "M=4,N=4096"])
            self.assertEqual(len(r1["per_shape"]), 2)
            self.assertIn("Shapes (2):", r1["summary_text"])

            # 2. Semicolon-separated --shapes
            rc2, out2, err2 = _run_cli([
                "bench-kernel",
                "--runner", tpl,
                "--shapes", "M=1,N=4096;M=4,N=4096",
                "--skip-dev-check",
                "--json",
            ])
            self.assertEqual(rc2, 0, err2)
            r2 = json.loads(out2)
            self.assertEqual(r2["verdict"], "KEEP")
            self.assertEqual(r2["shapes"], ["M=1,N=4096", "M=4,N=4096"])
            self.assertEqual(len(r2["per_shape"]), 2)


class TestGap6And7ExperienceSeedsAndVersion(unittest.TestCase):
    """Gap 6 & 7: 7 seeded Blackwell experience lessons + v0.5.1 version & public hygiene."""

    def test_all_7_overnight_blackwell_patterns_seeded_and_queryable(self) -> None:
        expected_ids = {
            "gb10-planar-v8-streaming-bw",
            "bw-mxfp4-block-scale-grouped-moe",
            "bw-sparse-gqa-mma-splitk-2bar",
            "bw-tc-fp8-sparse-mqa-indexer",
            "bw-2row-ilp-smem-recurrence-prefill",
            "bw-cuda-graph-conditional-if",
            "bw-l2-budget-pinning-lowbit-proj",
        }
        builtin_ids = {e["id"] for e in experience.BUILTIN_EXPERIENCES}
        self.assertTrue(expected_ids.issubset(builtin_ids), expected_ids - builtin_ids)

        # Query GB10 planar v8 streaming
        q1 = experience.query_experiences(
            arch="sm_121a", bottleneck="memory_bound", family="gemv", query_text="planar v8 evict_first", top_k=3
        )
        self.assertIn("gb10-planar-v8-streaming-bw", [r["id"] for r in q1["results"]])

        # Query MXFP4 grouped MoE
        q2 = experience.query_experiences(
            arch="sm_120a", bottleneck="compute_bound", family="moe", query_text="mxfp4 e2m1 e4m3 nibble", top_k=3
        )
        self.assertEqual(q2["results"][0]["id"], "bw-mxfp4-block-scale-grouped-moe")

        # Query CUDA Graph Conditional IF
        q3 = experience.query_experiences(
            arch="sm_120a", bottleneck="sync_bound", query_text="cudaGraphNodeTypeConditional conditional", top_k=3
        )
        self.assertEqual(q3["results"][0]["id"], "bw-cuda-graph-conditional-if")

        # Version check
        self.assertEqual(cuda_xray.__version__, "0.6.2")


if __name__ == "__main__":
    unittest.main()
