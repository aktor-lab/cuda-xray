from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

_KLIB_WB_PATCHER = None


def setUpModule() -> None:
    global _KLIB_WB_PATCHER
    _KLIB_WB_PATCHER = patch.dict(os.environ, {"CUDA_XRAY_KLIB_WRITEBACK": "0"})
    _KLIB_WB_PATCHER.start()


def tearDownModule() -> None:
    if _KLIB_WB_PATCHER is not None:
        _KLIB_WB_PATCHER.stop()

from cuda_xray.bench_kernel import _probe_harness_output_elements, run_bench_kernel_graduate

from cuda_xray.agent_workflow import run_graduate
from cuda_xray.bench_kernel import render_bench_scaffold
from cuda_xray.cli import main
from cuda_xray.eviction import audit_pick, audit_screen
from cuda_xray.tournament import render_tournament_harness


def pick():
    order = list("ABBABAAB")
    rows = [dict(variant=v, slot=f"r{i//4}_s{i%4}_{v}", l2_cache_bytes=2**24,
                 l2_flushed_bytes=2**28, l2_eviction_method="clean_read", l2_eviction_checksum=i+1) for i, v in enumerate(order)]
    return dict(ok=True, winner_selected=True, winner_label="B", speedup_pct=6,
                cold_l2_verified=True, rounds=2, variant_labels=["A", "B"],
                actual_l2_bytes_observed=2**24, execution_order=order, raw_samples=rows)


class EvictionTests(unittest.TestCase):
    def test_strict_graduation(self):
        with tempfile.TemporaryDirectory() as root:
            ptx, diff, receipt = [Path(root)/k for k in ("cand.ptx", "diff.json", "pick.json")]
            ptx.write_text(".visible .entry my_k() { ret; }\n")
            diff.write_text(json.dumps(dict(ok=True, parity_passed=True, kl_divergence=0.0)))
            for method, checksum, expected in (("clean_read", 17, True), ("dirty_write", 17, False),
                                               (None, 17, False), ("clean_read", None, False)):
                data = pick()
                last = data["raw_samples"][-1]
                for field, value in (("l2_eviction_method", method), ("l2_eviction_checksum", checksum)):
                    if value is None:
                        del last[field]
                    else:
                        last[field] = value
                data["eviction_audit"] = {"ok": True}
                receipt.write_text(json.dumps(data))
                result = run_graduate(ptx_path=ptx, arch="sm_120a", entry="my_k",
                                      diff_receipt=diff, pick_json=receipt, require_clean_eviction=True)
                self.assertEqual(result["gates"]["abba_timing"]["ok"], expected)
                if not expected:
                    self.assertFalse(result["ok"])

    def test_combined_race_requires_all_slots_before_graduation(self):
        with tempfile.TemporaryDirectory() as root:
            base, cand, binary, out = [Path(root)/k for k in ("b.cu", "c.cu", "runner", "out.json")]
            for p in (base, cand, binary):
                p.touch()
            for method in ("clean_read", "dirty_write", None):
                data = pick()
                data["raw_samples"][-1]["l2_eviction_method"] = method
                grad = Mock(return_value={"ok": True, "verdict": "GRADUATED"})
                result = run_bench_kernel_graduate(
                    baseline=base, candidate=cand, entry="example", arch="sm_120a",
                    out_path=out, require_clean_eviction=True,
                    analyze_fn=Mock(return_value={"ok": True, "kernels": [{"kernel": "example"}]}),
                    compile_fn=Mock(return_value=(binary, None, False)),
                    diff_fn=Mock(return_value={"ok": True, "parity_passed": True}),
                    pick_fn=Mock(return_value=data), graduate_fn=grad)
                self.assertEqual(grad.called, method == "clean_read", result)
                self.assertEqual(result["ok"], grad.called)
                evidence = json.loads(out.read_text())["eviction_evidence"]
                self.assertEqual(audit_pick(evidence), audit_pick(data))
                with redirect_stdout(io.StringIO()) as capture:
                    code = main(["race", "--audit-eviction", str(out)])
                self.assertEqual(code, 0 if grad.called else 2)
                self.assertEqual(json.loads(capture.getvalue()), audit_pick(data))

    def test_bad_evidence(self):
        self.assertTrue(audit_pick(pick())["ok"])
        for field, value in (("l2_eviction_method", "read_write"), ("slot", "r0_s0_A"),
                             ("l2_eviction_checksum", True), ("l2_eviction_checksum", -1),
                             ("l2_eviction_checksum", 2**64), ("l2_eviction_checksum", 1.0),
                             ("l2_cache_bytes", True), ("l2_flushed_bytes", 2**27)):
            data = pick()
            data["raw_samples"][3][field] = value
            self.assertFalse(audit_pick(data)["ok"])
        for field in ("execution_order", "raw_samples", "variant_labels", "cold_l2_verified"):
            data = pick()
            del data[field]
            self.assertFalse(audit_pick(data)["ok"])

    def test_dirty_only_gain(self):
        shape = dict(bit_diff_bf16=0, bit_diff_f16=0,
                     cold_single_dirty=dict(base_us=115.168, cand_us=88.448),
                     cold_single_clean=dict(base_us=60.848, cand_us=59.648),
                     cold_ring_clean=dict(base_us=58.987, cand_us=57.589))
        data = {"variants": {"v": {"parity_ok": True, "shapes": {"s": shape}}}}
        result = audit_screen(data, 3)
        self.assertFalse(result["ok"])
        self.assertEqual(result["unconfirmed_count"], 1)
        self.assertTrue(audit_screen(data, 2)["ok"])
        del shape["cold_ring_clean"]
        with self.assertRaises(ValueError):
            audit_screen(data, 3)

    def test_metadata_probe_keeps_clean_mode_usable(self):
        for method, size in (("dirty_write", "0"), ("clean_read", "1")):
            with patch.dict("os.environ", CUDA_XRAY_L2_EVICTION_METHOD=method):
                runner = Mock(return_value=(0, '{"output_elements": 37}'))
                result = _probe_harness_output_elements(Path("runner"), "N=37", run_fn=runner)
                self.assertEqual(result["output_elements"], 37)
                cmd = runner.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--l2-flush-mib") + 1], size)

    def test_scaffold_reporting(self):
        native = Path(__file__).resolve().parents[1] / "src/cuda_xray/native"
        for text in ((native / "cuda_generic_runner.cu").read_text(),
                     (native / "cuda_xray_runner.cu").read_text(),
                     render_bench_scaffold("example"),
                     render_tournament_harness(kernel_name="example", variant_names=["v"])):
            self.assertIn("CUDA_XRAY_L2_EVICTION_METHOD", text)
            self.assertIn('raw_out = "dirty_write"', text)
            self.assertIn('raw_out == "clean_read"', text)
            self.assertIn("l2_eviction_method", text)
            self.assertIn("__ldca(", text)
            start = text.index("cudaEventRecord(ev_start")
            stop = text.index("cudaEventRecord(ev_stop", start)
            self.assertIn("clean_read", text[start-750:start])
            self.assertNotIn("clean_read", text[start:stop])
            self.assertNotIn("l2_flush", text[start:stop])
            self.assertIn("l2_eviction_checksum +=", text[stop:])
            self.assertIn("l2_eviction_checksum", text[text.index("l2_eviction_checksum +=")+24:])
