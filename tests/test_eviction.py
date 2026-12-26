import json
from pathlib import Path
import tempfile
import unittest

from cuda_xray.agent_workflow import run_graduate
from cuda_xray.bench_kernel import render_bench_scaffold
from cuda_xray.eviction import audit_pick, audit_screen
from cuda_xray.tournament import render_tournament_harness


def pick():
    order = list("ABBABAAB")
    rows = [dict(variant=v, slot=f"r{i//4}_s{i%4}_{v}", l2_cache_bytes=2**24,
                 l2_flushed_bytes=2**28, l2_eviction_method="clean_read") for i, v in enumerate(order)]
    return dict(ok=True, winner_selected=True, winner_label="B", speedup_pct=6,
                cold_l2_verified=True, rounds=2, variant_labels=["A", "B"],
                actual_l2_bytes_observed=2**24, execution_order=order, raw_samples=rows)


class EvictionTests(unittest.TestCase):
    def test_strict_graduation(self):
        with tempfile.TemporaryDirectory() as root:
            ptx, diff, receipt = [Path(root)/k for k in ("cand.ptx", "diff.json", "pick.json")]
            ptx.write_text(".visible .entry my_k() { ret; }\n")
            diff.write_text(json.dumps(dict(ok=True, parity_passed=True, kl_divergence=0.0)))
            for method, expected in (("clean_read", True), ("dirty_write", False), (None, False)):
                data = pick()
                data["raw_samples"][-1]["l2_eviction_method"] = method
                data["eviction_audit"] = {"ok": True}
                receipt.write_text(json.dumps(data))
                result = run_graduate(ptx_path=ptx, arch="sm_120a", entry="my_k",
                                      diff_receipt=diff, pick_json=receipt, require_clean_eviction=True)
                self.assertEqual(result["gates"]["abba_timing"]["ok"], expected)
                if not expected:
                    self.assertFalse(result["ok"])

    def test_bad_evidence(self):
        self.assertTrue(audit_pick(pick())["ok"])
        for field, value in (("l2_eviction_method", "read_write"), ("slot", "r0_s0_A"),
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

    def test_scaffold_reporting(self):
        for text in (render_bench_scaffold("example"),
                     render_tournament_harness(kernel_name="example", variant_names=["v"])):
            self.assertIn(r'\"l2_eviction_method\":\"dirty_write\"', text)
