"""CPU-only regressions for PTX analysis, check, cache and evtchk receipts."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cuda_xray import agent_workflow as workflow, analyzer, lachesis, ptx_cache as cache


HEADER = ".version 8.7\n.target sm_120a\n.address_size 64\n"
INLINE = HEADER + """.weak .entry k() {
    /* @%p1 bar.sync 1; */
    st.shared.b32 [x], %r1; L: @!%guard /* gap */ barrier.cta.sync 0x3;
    ld.shared.b32 %r2, [x]; ret; }
"""


def completed(output, rc=0, stderr=""):
    def run(cmd, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        return subprocess.CompletedProcess(cmd, rc, output, stderr)
    return run


class TestCpuHardening(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_statement_boundaries_and_comments(self):
        path = self.root / "test.ptx"
        path.write_text(INLINE)
        arch, functions = analyzer.parse_ptx(INLINE)
        assert arch == "sm_120a"
        assert functions["k"]["total_instructions"] == 4
        info = lachesis.extract_litmus_params_from_ptx(INLINE)
        assert info["primitive_counts"] == {"bar.sync": 1}
        assert info["extracted_params"]["cta-barsync"]["params"]["barrier_id"] == 3
        with patch.object(analyzer, "discover_cuda_tool", return_value=None):
            result = workflow.run_dev_check(path, evtchk_bin=self.root / "missing")
        assert result["exit_code"] == 2
        assert [(b["code"], b["line"]) for b in result["blockers"] if "line" in b] == [("PREDICATED_BAR_SYNC", 6)]

    def test_compact_unguarded_and_no_phantom_calls(self):
        text = HEADER + """.func helper() { bar.sync 0; }
    .entry k() { st.shared.b32 [x], %r1; /* call helper; */ ld.shared.b32 %r2, [x]; }
    """
        assert lachesis.slice_ptx_entry(text)["included_funcs"] == []
        path = self.root / "compact.ptx"
        path.write_text(text)
        with patch.object(analyzer, "discover_cuda_tool", return_value=None):
            result = workflow.run_dev_check(path, evtchk_bin=self.root / "missing")
        assert "UNGUARDED_SMEM_HAZARD" in {b["code"] for b in result["blockers"]}

    def test_multiline_predicate_and_nested_scopes(self):
        text = HEADER + """.entry k() {
            .loc 1 5 0
            { mov.u32 %r1, 0; @p0
            bar.sync 1; }
            /* } */
            @%p1 bra.uni target;
            target: red.release.gpu.global.add.u32 [a], 1;
        }"""
        info = lachesis.extract_litmus_params_from_ptx(text)
        assert info["primitive_counts"] == {"bar.sync": 1, "atom.global": 1, "bra.uni": 1}
        assert workflow._lint_predicated_bar_sync_ptx(text)[0]["line"] == 6

    def test_barrier_aliases_and_mixed_radix(self):
        for stats in [
            analyzer.parse_ptx(".entry k() { bar.sync 3; bar.sync 0x03; bar.sync 0xA; }")[1]["k"],
            analyzer.parse_sass("Function : k\n/*00*/ BAR.SYNC 3;\n/*01*/ BAR.SYNC 0x03;\n/*02*/ BAR.SYNC 0xa;")[1]["k"],
        ]:
            assert stats["distinct_barriers_used"] == 2
            assert stats["allocated_barriers_est"] == 11

    def test_tma_init_must_precede_first_use(self):
        text = """.entry k() {
            mbarrier.init.shared.b64 [a], 1;
            mbarrier.arrive.shared.b64 _, [a];
            bar.sync 0;
            mbarrier.try_wait.parity.shared.b64 %p, [a], 0;
        }"""
        result = lachesis.extract_litmus_params_from_ptx(text)
        assert not result["extracted_params"]["tma-mbarrier-ring"]["params"]["init_barrier"]

    def test_barriers_around_pair_do_not_protect_it(self):
        text = ".entry k() { bar.sync 0; st.shared.b32 [a], %r1; ld.shared.b32 %r2, [a]; bar.sync 1; }"
        result = lachesis.extract_litmus_params_from_ptx(text)
        assert result["extracted_params"]["cta-barsync"]["params"]["placement"] != "between"

    def test_bad_entry_cannot_pass(self):
        for text in [
            ".entry k() { ret;", ".entry k() { ret; } /*", ".entry k() { ret; }}",
            ".entry k() { ret; }\n.entry k() { ret; }", ".entry k();", ".entry k() { \x00 }",
        ]:
            with self.subTest(text=text):
                path = self.root / "bad.ptx"
                path.write_text(HEADER + text)
                result = workflow.run_dev_check(path, evtchk_bin=self.root / "missing")
                assert not result["ok"] and result["exit_code"] != 0

    def test_bad_baseline_fails_closed(self):
        for baseline in [
            "{", "null", "[]", "{}", '{"kernels":[42]}',
            '{"resources":{"spill_loads":-1}}', '{"registers":1e999}',
        ]:
            with self.subTest(baseline=baseline):
                path = self.root / "test.ptx"
                path.write_text(HEADER + ".entry k() { ret; }")
                bp = self.root / "base.json"
                bp.write_text(baseline)
                result = workflow.run_check(path, baseline_path=bp)
                assert not result["ok"] and result["verdict"] == "INVALID_INPUT"

    def test_malformed_audit_is_never_clean(self):
        for output in [
            "error", "AUDIT\tk", "AUDIT\tk\tdisagreements nope", "AUDIT\tk\tdisagreements -1",
            "AUDIT\tk\tdisagreements 0\nDIS\tcase", "AUDIT\tk\tdisagreements 1\tdisagreements 0",
            "AUDIT\tk\tdisagreements 0\nAUDIT\tk\tdisagreements 0", "AUDIT\tk\tdisagreements " + "9" * 5000,
        ]:
            with self.subTest(output=output):
                res = lachesis.verify_litmus_sync(template="cta-barsync", audit=True, evtchk_bin=sys.executable,
                                                  run_fn=completed(output))
                assert not res["ok"] and res["verdict"] != "clean"

    def test_incomplete_or_failed_decoder(self):
        for output, rc in [
            ("DECODED\tk.ptx\tREFUSED", 0), ("DECODED\tk.ptx\t-\tREFUSED", 0),
            ("DECODED\tk.ptx\t-", 7), ("DECODED", 0), ("DECODED\tk.ptx\t-\nREFUSED\tk.ptx\t-", 0),
            ("DECODED\tk.ptx\t-\twarning: " + "9" * 5000 + " guarded bra.uni", 0),
        ]:
            with self.subTest(output=output, rc=rc):
                path = self.root / "test.ptx"
                path.write_text(HEADER + ".entry k() { ret; }")
                res = lachesis.verify_ptx_sync(ptx_path=path, evtchk_bin=sys.executable, run_fn=completed(output, rc))
                assert not res["ok"] and res["exit_code"] == 2

    def test_malformed_litmus(self):
        for output, rc in [
            ("PASS\tk\t-\tclean, undecided", 0), ("PASS\tk\t-\tclean\trefused\tchecked", 0),
            ("PASS\tk\t-\tclean", 2), ("GARBAGE\tk\t-\tclean", 0), ("PASS\tk\t-\tcleaned", 0),
            ("PASS\tk\t-\tclean\trefused", 0), ("PASS\tk\t-\tclean\nMISS\tk\t-\tbad [race]", 0),
        ]:
            with self.subTest(output=output, rc=rc):
                res = lachesis.verify_litmus_sync(template="cta-barsync", evtchk_bin=sys.executable,
                                                  run_fn=completed(output, rc))
                assert not res["ok"]

    def test_runner_errors_are_structured(self):
        def failed(*args, **kwargs):
            raise OSError("could not execute")

        path = self.root / "test.ptx"
        path.write_text(HEADER + ".entry k() { ret; }")
        for result in [
            lachesis.verify_ptx_sync(ptx_path=path, evtchk_bin=sys.executable, run_fn=failed),
            lachesis.verify_litmus_sync(template="cta-barsync", evtchk_bin=sys.executable, run_fn=failed),
        ]:
            assert not result["ok"] and result["code"] == "EVTCHK_FAILED"

    def test_invalid_index_is_a_miss_and_repaired(self):
        key = cache.compute_ptx_sha256(INLINE)
        cold = lachesis.parse_ptx_module(INLINE, cache_dir=self.root)
        assert not cold["index_cache_hit"]
        for bad in [{"entries": [{}]}, {"line_count": []}, {"header_ranges": [[-1, 2]]},
                    {"funcs": ["bad"]}, {"func_order": ["bad"]}]:
            idx = cache.lookup_ptx_index(key, cache_dir=self.root)
            cache.store_ptx_index(key, dict(idx, **bad), cache_dir=self.root)
            assert lachesis.parse_ptx_module(INLINE, cache_dir=self.root) == cold
            assert lachesis.parse_ptx_module(INLINE, cache_dir=self.root)["index_cache_hit"]

    def test_compile_key_covers_location_transitive_headers_and_compiler(self):
        def key(path):
            return cache.compute_cu_cache_key(path, arch="sm_120a", kind="ptx", nvcc_bin=str(compiler),
                                              nvcc_flags=["-I", str(include)])

        compiler = self.root / "compiler"
        compiler.write_text("#!/bin/sh\necho test\n")
        compiler.chmod(0o755)
        include = self.root / "inc"
        include.mkdir()
        x, y = self.root / "x.cu", self.root / "y.cu"
        for path in (x, y):
            path.write_text("#include <0.h>\n")
        for i in range(10):
            (include / f"{i}.h").write_text(f'#include "{i+1}.h"\n')
        end = include / "10.h"
        end.write_text("first")
        first = key(x)
        assert first == key(x) != key(y)
        end.write_text("other")
        second = key(x)
        assert first != second
        compiler.write_text("#!/bin/sh\necho changed\n")
        assert second != key(x)

    def test_artifact_log_integrity(self):
        key = "a" * 64
        ptx = cache.store_cached_ptx(key, INLINE, ptxas_log="old", cache_dir=self.root)
        cache.store_cached_ptx(key, INLINE, cache_dir=self.root)
        assert cache.lookup_cached_ptx(key, cache_dir=self.root) == (INLINE, "")
        ptx.write_text("truncated")
        assert cache.lookup_cached_ptx(key, cache_dir=self.root) is None
        cubin = cache.store_cached_cubin(key, b"\x7fELFcontents", ptxas_log="regs", cache_dir=self.root)
        cubin.write_bytes(b"\x7fELFtruncated")
        assert cache.lookup_cached_cubin(key, cache_dir=self.root) is None

    def test_multi_entry_gate_checks_the_other_variant(self):
        path = self.root / "multi.ptx"
        path.write_text(HEADER + ".entry a() { ret; }\n.entry b() { bar.sync 1; ret; }")
        result = workflow.run_dev_check(path, evtchk_bin=sys.executable, run_fn=completed("REFUSED\tb.ptx\t-"))
        assert result["kernel"] == "a"
        assert result["verify_sync_by_kernel"]["a"]["status"] == "SKIPPED_PURE_ALU"
        assert result["verify_sync_by_kernel"]["b"]["ran"]
        assert result["exit_code"] == 2

    def test_baseline_matches_exact_symbol_before_pressure(self):
        path = self.root / "test.ptx"
        path.write_text(HEADER + ".entry k() { ret; }")
        bp = self.root / "base.json"
        bp.write_text('{"matched_entries":[{"kernel":"k2","registers":64},{"kernel":"k","registers":24}]}')
        assert workflow.run_check(path, entry="k", baseline_path=bp)["baseline_diff"]["baseline_registers"] == 24

    def test_normalization_keeps_following_sync(self):
        for op in [
            "cp.async.bulk.prefetch.L2.global [p], 16;",
            "cvt.rna.tf32.f32 %r2, %f1;",
            "abs.s32 %r2, %r1;",
            "call.uni cudaGraphSetConditional, (p);",
            "ld.global.L2::cache_hint.u32 %r0, [%rd1], %rd2;",
        ]:
            with self.subTest(op=op):
                text = ".entry k() {\n " + op + " bar.sync 2; fence.sc.gpu;\n}"
                for normalize in (lachesis.normalize_safe_blackwell_noops, lachesis.normalize_blackwell_ptx):
                    normalized, _ = normalize(text)
                    _, st = analyzer.parse_ptx(normalized)
                    assert st["k"]["bar_sync_count"] == st["k"]["membar_count"] == 1

    def test_invalid_timeout_is_a_usage_error(self):
        for value in [float("nan"), float("inf"), 0, -1]:
            with self.subTest(value=value):
                for verify in (lachesis.verify_ptx_sync, lachesis.verify_sync_from_ptx, lachesis.verify_litmus_sync):
                    opts = {"template": "cta-barsync"} if verify is lachesis.verify_litmus_sync else {"ptx_path": "unused"}
                    result = verify(**opts, timeout_s=value)
                    assert result["code"] == "INVALID_INPUT" and result["exit_code"] == 1

    def test_disabled_cache_includes_secondary_scans(self):
        path = self.root / "big.ptx"
        path.write_text(HEADER + ".entry k() {\n" + "  mov.u32 %r1, 0;\n" * 1000 + "  bar.sync 0;\n}\n")
        root = self.root / "cache"
        env = patch.dict("os.environ", {cache.CACHE_DIR_ENV: str(root)})
        env.start()
        self.addCleanup(env.stop)
        with patch.object(analyzer, "discover_cuda_tool", return_value=None):
            result = workflow.run_dev_check(path, use_cache=False, evtchk_bin=sys.executable,
                                            run_fn=completed("DECODED\tk.ptx\t-"))
        assert result["ok"] and result["verify_sync"]["status"] == "DECODED_NO_LITMUS_MATCH"
        assert not root.exists()

    def test_audit_agreement_is_not_a_clean_litmus(self):
        path = self.root / "test.ptx"
        path.write_text(HEADER + ".entry k() { st.shared.b32 [x], %r1; ld.shared.b32 %r2, [x]; }")

        def run(cmd, **kwargs):
            if "--audit" in cmd:
                return completed("AUDIT\tk.litmus\tprograms 1\tcandidates 2\tdisagreements 0")(cmd, **kwargs)
            return completed("DECODED\tk.ptx\t-")(cmd, **kwargs)

        result = lachesis.verify_sync_from_ptx(ptx_path=path, audit=True, evtchk_bin=sys.executable, run_fn=run)
        assert result["ok"] and result["verification_status"] == "AUDIT_AGREEMENT"
        assert result["mode_b"]["all_clean"] is None

    def test_cache_path_is_confined(self):
        assert cache.store_cached_ptx("../escape", INLINE, cache_dir=self.root) is None
        assert not (self.root / "escape.ptx").exists()

    def test_ordered_memory_spaces(self):
        source = ".entry k() { ld.acquire.gpu.global.u32 %r, [p]; st.release.cta.shared::cta.u16 [q], %r; }"
        st = analyzer.parse_ptx(source)[1]["k"]
        assert st["global_loads"]["32b"] == 1
        assert st["shared_stores"]["16b"] == 1

    def test_invalid_cubin_meta_is_not_used(self):
        key = "a" * 64
        meta = {"elf_info": {"barriers_by_fn": {"k": "bad"}}, "resource_usage_text": "header"}
        cache.store_cached_cubin_meta(key, meta, cache_dir=self.root)
        assert cache.lookup_cached_cubin_meta(key, cache_dir=self.root) is None

    def test_failed_retry_cannot_decode(self):
        path = self.root / "test.ptx"
        path.write_text(HEADER + ".entry k() {\n ld.global.L2::evict_first.u32 %r, [p];\n ret;\n}")
        responses = iter([completed("REFUSED\tk.ptx\t-"), completed("DECODED\tk.ptx\t-", 1)])
        result = lachesis.verify_ptx_sync(ptx_path=path, evtchk_bin=sys.executable,
                                         run_fn=lambda *a, **kw: next(responses)(*a, **kw))
        assert not result["ok"] and result["code"] == "EVTCHK_FAILED"

    def test_failed_ptx_compile_cannot_skip_verification(self):
        path = self.root / "source.cu"
        path.write_text("// fake compiler test")

        def runner(cmd):
            if "-cubin" in cmd:
                return 0, "", "ptxas info : Compiling entry function 'k' for 'sm_120a'\nptxas info : Used 32 registers"
            if "-ptx" in cmd:
                return 1, "", "cannot produce PTX"
            return 0, "", ""

        with patch.object(analyzer, "discover_cuda_tool", return_value="fake"):
            result = analyzer.analyze_file(path, arch="sm_120a", runner=runner, dev_mode=True)
        assert not result["ok"] and "PTX" in result["error"]
