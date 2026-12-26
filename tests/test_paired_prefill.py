import copy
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

    def run_pair(self, candidate):
        a, b = self.root / "a.json", self.root / "b.json"
        a.write_text(json.dumps(self.data))
        b.write_text(json.dumps(candidate))
        return compare_prefill(a, b)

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
