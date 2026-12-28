import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cuda_xray.paired_prefill import compare_prefill


class TestPairedPrefill(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = {
            "passed": True, "failures": [],
            "greedy_payload_settings": {"temperature": 0, "top_k": 1, "seed": 42},
            "prefill_ladder": [{"target_tokens": 64, "trials": [
                {"prompt_tokens": 64, "rendered_len": 64, "cache_n": 0,
                 "cold_prefill_tokens": 64, "rendered_sha256": digit * 64,
                 "token_ids": [0, 7], "finish_reason": "stop",
                 "prefill_graph_launches": 1, "graph_delta": {"prefill": 1},
                 "ttft_ms": ms} for digit, ms in (("a", 9), ("b", 11))
            ]}],
        }

    def run_pair(self, candidate, **kwargs):
        a, b = self.root / "a.json", self.root / "b.json"
        a.write_text(json.dumps(self.data))
        b.write_text(json.dumps(candidate))
        return compare_prefill(a, b, **kwargs)

    def test_denominators(self):
        other = copy.deepcopy(self.data)
        other["prefill_ladder"][0]["trials"][1]["ttft_ms"] = 7
        out = self.run_pair(other)
        self.assertFalse(out["kernel_activation_verified"])
        self.assertAlmostEqual(out["widths"][0]["ttft_reduction_pct"], 20)
        self.assertEqual(out["widths"][0]["speedup_x"], 1.25)
        self.assertNotEqual(out["baseline_sha256"], out["candidate_sha256"])

    def test_bad_trials(self):
        for change in ({"token_ids": [1]}, {"token_ids": [False, 7]}, {"finish_reason": "length"},
                       {"rendered_sha256": "c" * 64}, {"cache_n": 1}, {"cache_n": False},
                       {"prefill_graph_launches": 2, "graph_delta": {"prefill": 2}},
                       {"graph_delta": {}}, {"cold_prefill_tokens": 63},
                       {"ttft_ms": 0}, {"ttft_ms": float("nan")}, {"ttft_ms": float("inf")}):
            other = copy.deepcopy(self.data)
            other["prefill_ladder"][0]["trials"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_pair(other)

    def test_incomplete_or_unmatched(self):
        for change in ({"passed": False}, {"failures": ["cache"]}, {"prefill_ladder": []},
                       {"prefill_ladder": self.data["prefill_ladder"] * 2},
                       {"greedy_payload_settings": {"temperature": 0, "top_k": 1, "seed": 0}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_pair(dict(self.data, **change))
        other = copy.deepcopy(self.data)
        other["prefill_ladder"][0]["trials"].pop()
        with self.assertRaises(ValueError):
            self.run_pair(other)

    def test_repeated_inputs_in_both_arms(self):
        self.data["prefill_ladder"][0]["trials"][1]["rendered_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.run_pair(self.data)

    def add_width(self):
        block = copy.deepcopy(self.data["prefill_ladder"][0])
        block["target_tokens"] = 2048
        for row, digit in zip(block["trials"], "cd"):
            row.update(prompt_tokens=2048, rendered_len=2048, cold_prefill_tokens=2048,
                       rendered_sha256=digit * 64)
        self.data["prefill_ladder"].append(block)

    def test_isolated_length_errors_and_full_hashes(self):
        self.add_width()
        for row in self.data["prefill_ladder"][0]["trials"]:
            row.update(prompt_tokens=69, rendered_len=69, cold_prefill_tokens=69)
        other = copy.deepcopy(self.data)
        other["prefill_ladder"][1]["trials"][1]["ttft_ms"] = 7
        out = self.run_pair(other, report_width_errors=True)
        self.assertFalse(out["ok"])
        self.assertEqual([w["target_tokens"] for w in out["widths"]], [2048])
        self.assertEqual(out["widths"][0]["speedup_x"], 1.25)
        self.assertEqual(out["width_errors"][0]["target_tokens"], 64)
        self.assertEqual(len(out["width_errors"][0]["errors"]), 4)
        self.assertIn("got 69", out["error"])
        for arm, source in (("baseline", self.data), ("candidate", other)):
            self.assertEqual(out[arm + "_sha256"], hashlib.sha256(json.dumps(source).encode()).hexdigest())
            self.assertEqual(out[arm + "_rendered_sha256"]["64"], ["a"*64, "b"*64])
        with self.assertRaises(ValueError):
            self.run_pair(other)

    def test_duplicate_across_rejected_width(self):
        self.add_width()
        other = copy.deepcopy(self.data)
        other["prefill_ladder"][0]["trials"][0].update(prompt_tokens=69, rendered_sha256="c"*64)
        out = self.run_pair(other, report_width_errors=True)
        self.assertFalse(out["ok"])
        self.assertEqual(out["widths"], [])
        self.assertIn("repeated cold input", out["width_errors"][1]["errors"][0])

    def test_no_partial_results_for_invalid_source(self):
        self.add_width()
        with self.assertRaises(ValueError):
            self.run_pair(dict(self.data, passed=False), report_width_errors=True)

    def long_pair(self):
        def request(n, cached, graph, digest):
            return dict(prompt_tokens=n, cached_tokens=cached, cache_n=cached,
                        completion_tokens=2, token_ids=[1, 2], finish_reason="stop",
                        round_identity_ok=True, ttft_ms=200, total_s=0.5, decode_s=0.3,
                        graph_delta=graph, rendered_sha256=digest * 64,
                        usage={"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": cached}},
                        timings={"cache_n": cached, "prompt_n": n - cached},
                        metrics_reconcile={"captured": True, "flare_prefill_tokens_delta": n - cached},
                        scheduler_reason_delta=dict(executions_delta={"ordinary": 1},
                                                    execution_ms_delta={"ordinary": 50},
                                                    had_discovery=False, had_timing_refresh=False))
        self.data.update(split_cold=request(5120, 0, {"prefill": 13}, "c"),
                         split_warm_same=request(5120, 5120, {"restore": 1, "resume": 1}, "c"),
                         long_cached_suffix=request(5129, 5100, {"restore": 1, "prefill": 1}, "d"),
                         rendered_common_prefix_tokens=5104, long_cached_hit_ok=True,
                         split_cold_eq_warm={"exact": True})
        return copy.deepcopy(self.data)

    def test_long_opt_in_and_independent_times(self):
        other = self.long_pair()
        other["long_cached_suffix"].update(ttft_ms=220, total_s=0.45, decode_s=0.23)
        self.assertNotIn("long_context", self.run_pair(other))
        out = self.run_pair(other, long_context=True)
        self.assertTrue(out["ok"])
        cases = out["long_context"]["cases"]
        self.assertTrue(cases["split_warm_same"]["candidate"]["sparse_prefill_zero"])
        suffix = cases["long_cached_suffix"]
        self.assertEqual(suffix["baseline"]["uncached_tokens"], 29)
        self.assertAlmostEqual(suffix["ttft_change_pct"], 10)
        self.assertAlmostEqual(suffix["wall_change_pct"], -10)

    def test_long_mismatch(self):
        for change in (dict(cache_n=0), dict(cached_tokens=0), dict(finish_reason="length"),
                       dict(token_ids=[1, 3]), dict(rendered_sha256="e"*64), dict(prompt_tokens=5130),
                       dict(graph_delta={"restore": 1}), dict(graph_delta={"restore": 1, "prefill": 2}),
                       dict(ttft_ms=float("nan")), dict(scheduler_reason_delta=None), dict(total_s=0.01)):
            with self.subTest(change=change):
                other = self.long_pair()
                other["long_cached_suffix"].update(change)
                out = self.run_pair(other, long_context=True)
                self.assertFalse(out["ok"])
                cases = out["long_context"]["cases"]
                self.assertTrue(cases["long_cached_suffix"]["exclusions"])
                self.assertNotIn("ttft_change_pct", cases["long_cached_suffix"])
                self.assertIn("wall_change_pct", cases["split_cold"])
                json.dumps(out, allow_nan=False)

    def test_long_missing_and_sparse(self):
        other = self.long_pair()
        del other["split_cold"]
        other["split_warm_same"]["graph_delta"] = {}
        out = self.run_pair(other, long_context=True)
        self.assertFalse(out["ok"])
        self.assertTrue(all(c["exclusions"] for c in out["long_context"]["cases"].values()))

    def test_long_refresh_and_ladder(self):
        other = self.long_pair()
        other["prefill_ladder"][0]["trials"][0]["prompt_tokens"] = 69
        scheduler = other["split_warm_same"]["scheduler_reason_delta"]
        scheduler["executions_delta"]["timing_refresh"] = 1
        scheduler["execution_ms_delta"]["timing_refresh"] = 10
        scheduler["had_timing_refresh"] = True
        out = self.run_pair(other, report_width_errors=True, long_context=True)
        self.assertFalse(out["ok"])
        self.assertEqual(out["width_errors"][0]["target_tokens"], 64)
        cases = out["long_context"]["cases"]
        self.assertIn("timing refresh mismatch", cases["split_warm_same"]["exclusions"])
        self.assertEqual(cases["split_warm_same"]["candidate"]["scheduler_reason_delta"], scheduler)
        self.assertIn("ttft_change_pct", cases["long_cached_suffix"])
