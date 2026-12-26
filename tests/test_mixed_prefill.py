import json
from pathlib import Path
import tempfile
import unittest

from cuda_xray.mixed_prefill import compare_mixed_prefill


def row(i, ms, cached=0, launches=1):
    return dict(id=str(i), eval_domain="test", rendered_input_ids_sha256=f"{i:064x}",
                shared_prompt_match_ok=True, rendered_input_ids_len=10, prompt_tokens=10,
                cache_n=cached, cached_tokens=cached, prompt_ms=ms, graph_delta=dict(prefill=launches),
                timings=dict(cache_n=cached, prompt_n=10-cached, prompt_ms=ms),
                completion_tokens=1, token_ids=[i], finish_reason="stop")


def receipt(rows):
    rate = 1000 * sum(10-r["cache_n"] for r in rows) / sum(r["prompt_ms"] for r in rows)
    return dict(model="example", max_tokens=8, gate_status=dict(passed=True),
                greedy_payload_settings=dict(temperature=0, top_p=1, top_k=1, seed=42),
                five_domain=dict(num_prompts=len(rows), prompts=rows, total_spec_program_rounds=0,
                                 agg_prefill_tok_s=round(rate, 2)))


class MixedPrefillTests(unittest.TestCase):
    def compare(self, a, b):
        with tempfile.TemporaryDirectory() as folder:
            left, right = Path(folder)/"left", Path(folder)/"right"
            left.write_text(json.dumps(a))
            right.write_text(json.dumps(b))
            return compare_mixed_prefill(left, right)

    def test_outlier_retained_and_order_reported(self):
        report = self.compare(receipt([row(1, 50), row(2, 150)]), receipt([row(2, 100), row(1, 900)]))
        self.assertFalse(report["same_order"])
        cohort = report["cohorts"]["cold_matched_launches"]
        self.assertEqual(cohort["rate_change_pct"], -80)
        self.assertEqual(cohort["candidate"]["prompt_ms"], 1000)
        self.assertEqual(report["rows"][0]["cohort_time_share_pct"], [25, 90])
        self.assertEqual(report["rows"][0]["cohort_time_change_pp"], 425)
        self.assertEqual(sum(r["delta_ms"] for r in report["rows"]), cohort["delta_ms"])

    def test_cohorts_and_denominator(self):
        a = receipt([row(1, 10, 4), row(2, 15), row(3, 25, 2)])
        b = receipt([row(1, 10, 4), row(2, 15, 0, 3), row(3, 25, 1, 2)])
        report = self.compare(a, b)
        self.assertEqual(report["all_rows"]["baseline"]["uncached_tok_s"], 480)
        self.assertEqual(report["all_rows"]["candidate"]["uncached_tok_s"], 500)
        self.assertEqual(report["excluded_from_rate_comparison"], ["2", "3"])
        self.assertEqual(report["rows"][2]["exclusions"], ["cache_mismatch", "launch_mismatch"])
        self.assertNotIn("rate_change_pct", report["all_rows"])
        self.assertNotIn("rate_change_pct", report["cohorts"]["cold_changed_launches"])
        self.assertEqual(report["cohorts"]["cached_matched_launches"]["rate_change_pct"], 0)

    def test_data_errors(self):
        a = receipt([row(1, 10)])
        for k, v in (("id", "2"), ("token_ids", [2]), ("finish_reason", "length"),
                     ("rendered_input_ids_sha256", "a"*64), ("prompt_ms", float("nan")),
                     ("cached_tokens", 1), ("graph_delta", {}), ("prompt_ms", 0)):
            b = receipt([row(1, 10)])
            b["five_domain"]["prompts"][0][k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                self.compare(a, b)

    def test_incompatible_panels(self):
        a = receipt([row(1, 10)])
        for field, value in (("total_spec_program_rounds", 1), ("agg_prefill_tok_s", 999),
                             ("num_prompts", 2)):
            b = receipt([row(1, 10)])
            b["five_domain"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.compare(a, b)
        with self.assertRaises(ValueError):
            self.compare(a, receipt([row(1, 10), row(1, 10)]))
