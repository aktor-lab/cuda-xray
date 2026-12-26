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

    def traced(self, left, right, mutate=None):
        with tempfile.TemporaryDirectory() as folder:
            paths, traces = [], []
            for arm, widths in (("a", left), ("b", right)):
                path = Path(folder) / arm
                r = row(1, 25, launches=len(widths))
                r.update(t_mono_start_s=2.5)
                data = receipt([r])
                data.update(arm_label=arm, order_mode="original")
                graphs = [dict(idx=i, correlationId=i+10, graph_width=f"prefill{w}")
                          for i, w in enumerate(widths)]
                record = dict(r, stage="five_domain", position_in_panel=0,
                              expected_prefill_launches=len(widths), nsys_prefill_launches_matched=len(widths),
                              actual_prefill_graph_widths=[g["graph_width"] for g in graphs],
                              graphs=[dict(g) for g in graphs])
                trace = dict(arm_label=arm, order_mode="original", replay_json_path=arm,
                             exact_prefill_launch_count_match=True, total_nsys_prefill_graphs=len(widths),
                             expected_prom_prefill_launches=len(widths), attributed_requests=[record],
                             all_prefill_graphs_raw=graphs)
                if arm == "b" and mutate:
                    mutate(trace, record)
                paths.append(path)
                path.write_text(json.dumps(data))
                traces.append(path.with_suffix(".trace"))
                traces[-1].write_text(json.dumps(trace))
            return compare_mixed_prefill(*paths, baseline_trace=traces[0], candidate_trace=traces[1])

    def test_width_order_matters(self):
        same = self.traced([64, 512], [64, 512])
        self.assertEqual(same["scope"], "profiled_diagnostic_only")
        self.assertEqual(same["cohorts"]["cold_matched_widths"]["rate_change_pct"], 0)
        changed = self.traced([64, 512], [512, 64])
        self.assertEqual(changed["excluded_from_rate_comparison"], ["1"])
        self.assertEqual(changed["rows"][0]["launches"], [2, 2])
        self.assertFalse(changed["rows"][0]["width_sequence_match"])
        self.assertNotIn("rate_change_pct", changed["cohorts"]["cold_changed_widths"])
        other = self.traced([256], [64, 256])
        self.assertEqual(other["rows"][0]["exclusions"], ["launch_mismatch", "width_sequence_mismatch"])

    def test_invalid_trace(self):
        with self.assertRaises(ValueError):
            compare_mixed_prefill("a", "b", baseline_trace="a.trace")
        for change in (lambda t, r: t.update(arm_label="a"),
                       lambda t, r: t.update(replay_json_path="different"),
                       lambda t, r: t.update(exact_prefill_launch_count_match=False),
                       lambda t, r: t.update(total_nsys_prefill_graphs=3),
                       lambda t, r: r.update(t_mono_start_s=2.6),
                       lambda t, r: r.update(position_in_panel=1),
                       lambda t, r: r.update(expected_prefill_launches=True),
                       lambda t, r: r.update(actual_prefill_graph_widths=[]),
                       lambda t, r: r["graphs"].reverse(),
                       lambda t, r: t["all_prefill_graphs_raw"].reverse(),
                       lambda t, r: r["graphs"][0].update(graph_width="prefill4096"),
                       lambda t, r: t.update(attributed_requests=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.traced([64, 256], [64, 256], change)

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
