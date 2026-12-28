import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cuda_xray.paired_concurrency import compare_concurrency


def wave(mode, wall, count=2):
    rows = []
    for i in range(count):
        cached = 0 if mode == "cold" else 2 + i % 2
        rows.append(dict(idx=i, id=str(i % 16), rendered_input_sha256=f"{i % 16:064x}",
                         cached_prompt_tokens=cached, uncached_prompt_tokens=3 - cached,
                         prompt_tokens=3, completion_tokens=2, token_ids=[1, 2],
                         sha_ids=hashlib.sha256(b"1,2").hexdigest(), finish_reason="length",
                         ttft_s=0.25, decode_s=0.5))
    result = dict(concurrency=count, cache_mode=mode, items=rows, wall_s=wall,
                  wall_e2e_tok_s=2 * count / wall)
    for field in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens", "uncached_prompt_tokens"):
        result["total_" + field] = sum(r[field] for r in rows)
    return result


def receipt(arm, wall):
    return dict(suite="pl02_matched_conc", tag=f"test_{arm}_r1", model_id="model",
                sampling_payload=dict(temperature=0, top_p=1, top_k=1, seed=0),
                levels=[2], max_tokens=2, cold_seed="a", warm_seed="b", pool_ids=["0", "1"],
                modes=dict(cold=dict(cache_mode="cold", results=dict(c2=wave("cold", wall)),
                                     prime_info=dict(unique_system_prefix_per_request=True, cold_seed="a")),
                           warm=dict(cache_mode="warm", results=dict(c2=wave("warm", wall)),
                                     prime_info=dict(primed_count=2, warm_seed="b", prime_wall_s=1))))


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = receipt("ctrl", 2)
        self.cand = receipt("cand", 1)

    def compare(self, repeats=1):
        a, b = self.root / "a", self.root / "b"
        a.write_text(json.dumps(self.base))
        b.write_text(json.dumps(self.cand))
        return compare_concurrency([a] * repeats, [b] * repeats)

    def test_wall_and_slots(self):
        self.cand["modes"]["warm"]["results"]["c2"]["items"].reverse()
        result = self.compare()
        self.assertTrue(result["ok"])
        self.assertEqual(result["waves"]["cold_c2"]["median_paired_gain_pct"], 100)
        pair = result["waves"]["warm_c2"]["pairs"][0]
        self.assertEqual(pair["candidate"]["wall_e2e_tok_s"], 4)
        self.assertEqual(pair["candidate"]["cache_state"], "partially_warm")

    def test_same_total_different_cache_slots(self):
        for row in self.cand["modes"]["warm"]["results"]["c2"]["items"]:
            row["cached_prompt_tokens"] = 3 - row["idx"]
            row["uncached_prompt_tokens"] = row["idx"]
        for arm in (self.base, self.cand):
            arm["modes"]["warm"]["results"]["c2"]["prom_delta"] = {"graphs": {"prefill": 1}}
        result = self.compare()
        self.assertEqual(result["waves"]["warm_c2"]["launch_matched"]["matched_pairs"], 0)
        self.assertFalse(result["ok"])
        self.assertEqual(result["excluded_pairs"], 1)
        warm = result["waves"]["warm_c2"]
        self.assertNotIn("median_paired_gain_pct", warm)
        self.assertNotIn("speedup_x", warm["pairs"][0])
        self.assertEqual(warm["pairs"][0]["cache_mismatch_slots"], [0, 1])

    def test_missing_and_invalid_launches_are_never_matches(self):
        for count in (None, True, 1.0, -1, 0, "1"):
            with self.subTest(count=count):
                for arm in (self.base, self.cand):
                    cell = arm["modes"]["cold"]["results"]["c2"]
                    cell["prom_delta"] = {"graphs": {"prefill": count}}
                result = self.compare()
                self.assertTrue(result["ok"])
                cold = result["waves"]["cold_c2"]
                self.assertIsNone(cold["pairs"][0]["prefill_launch_match"])
                self.assertEqual(cold["launch_matched"]["matched_pairs"], 0)
                self.assertNotIn("median_paired_gain_pct", cold["launch_matched"])
                self.assertEqual(result["launch_match_excluded_pairs"], 2)

    def test_launch_subset_and_strict_exit(self):
        paths = {"ctrl": [], "cand": []}
        for rep, counts in enumerate(((2, 2), (3, 2), (3, None)), 1):
            for arm, wall, count in zip(paths, (2, rep), counts):
                data = receipt(arm, wall)
                data["tag"] = f"test_{arm}_r{rep}"
                cold = data["modes"]["cold"]["results"]["c2"]
                if count is not None:
                    cold["prom_delta"] = {"graphs": {"prefill": count}}
                warm = data["modes"]["warm"]["results"]["c2"]
                for row in warm["items"]:
                    row.update(cached_prompt_tokens=3, uncached_prompt_tokens=0)
                warm.update(total_cached_prompt_tokens=6, total_uncached_prompt_tokens=0,
                            prom_delta={"graphs": {"prefill": 0}})
                p = self.root / data["tag"]
                p.write_text(json.dumps(data))
                paths[arm].append(p)
        a, b = paths.values()
        self.assertTrue(compare_concurrency(a[:1], b[:1], require_matched_launches=True)["ok"])
        result = compare_concurrency(a, b, require_matched_launches=True)
        self.assertFalse(result["ok"])
        self.assertEqual(result["launch_match_excluded_pairs"], 2)
        cold = result["waves"]["cold_c2"]
        self.assertEqual(cold["median_paired_gain_pct"], 0)
        self.assertEqual(cold["launch_matched"]["median_paired_gain_pct"], 100)
        self.assertEqual(cold["launch_matched"]["repeats"], ["r1"])
        self.assertEqual(cold["pairs"][1]["launch_match_exclusions"], ["launch_mismatch"])
        self.assertEqual(cold["pairs"][2]["launch_match_exclusions"], ["candidate_missing_launches"])
        warm = result["waves"]["warm_c2"]["launch_matched"]
        self.assertEqual(warm["matched_pairs"], 3)
        self.assertEqual(warm["candidate"], {"wall_s": 6, "completion_tokens": 12, "wall_e2e_tok_s": 2})

    def test_invalid_inputs(self):
        for field, value in (("idx", 1), ("id", "other"), ("rendered_input_sha256", "a" * 64),
                             ("token_ids", [2, 1]), ("finish_reason", "stop"), ("decode_s", 1),
                             ("ttft_s", float("nan")), ("cached_prompt_tokens", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.cand = receipt("cand", 1)
                row = self.cand["modes"]["cold"]["results"]["c2"]["items"][0]
                row[field] = value
                if field == "token_ids":
                    row["sha_ids"] = hashlib.sha256(b"2,1").hexdigest()
                self.compare()

    def test_invalid_setup(self):
        cell = self.cand["modes"]["warm"]["results"]["c2"]
        for obj, field, value in [(cell, "wall_s", 0), (cell, "wall_e2e_tok_s", 5),
                                  (cell, "total_prompt_tokens", 7), (self.cand, "warm_seed", "other"),
                                  (self.cand["sampling_payload"], "top_k", True),
                                  (self.cand, "tag", "test_cand_r2")]:
            old = obj[field]
            obj[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.compare()
            obj[field] = old
        with self.assertRaises(ValueError):
            self.compare(2)

    def test_shared_prefix(self):
        for arm in (self.base, self.cand):
            arm.update(wave("warm", 2, 32), suite="pl02_matched_warm_c32_16x2",
                       unique_primed_prefixes=16, prime_wall_s=3)
        self.assertTrue(self.compare()["ok"])
        self.cand["items"][16]["id"] = "1"
        with self.assertRaises(ValueError):
            self.compare()


class SameCoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = [self.root / mode for mode in ("m1", "d3")]
        self.manifest = self.root / "pins.json"
        self.data = []
        for i, times in enumerate(((10.78, 132.41, 132.51, 132.76), (8.76, 256.33, 256.63, 256.92))):
            data = receipt("cand", 2)
            data.update(tag=self.paths[i].name + "_cand_r1", levels=[4], pool_ids=list("0123"))
            for mode, block in data["modes"].items():
                cell = wave(mode, 2, 4)
                block["results"] = {"c4": cell}
                launches = int(mode == "cold")
                if not launches:
                    block["prime_info"]["primed_count"] = 4
                    for row in cell["items"]:
                        row.update(cached_prompt_tokens=3, uncached_prompt_tokens=0)
                    cell.update(total_cached_prompt_tokens=12, total_uncached_prompt_tokens=0)
                for row, ms in zip(cell["items"], times):
                    row["ttft_s"] = ms / 1000
                cell.update(prefill_graph_launches=launches, p50_ttft_ms=(132.46, 256.48)[i],
                            p95_ttft_ms=times[-1], round_stats={"spec_rounds": i},
                            prom_delta={"graphs": dict(prefill=launches, speculative=i, decode=1-i)})
            self.data.append(data)
        self.pin()

    def pin(self):
        self.pins = []
        for path, data in zip(self.paths, self.data):
            path.write_text(json.dumps(data))
            self.pins.append(dict(tag=data["tag"], core_sha256="b"*64,
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    def compare(self, **kwargs):
        self.manifest.write_text(json.dumps(self.pins))
        return compare_concurrency([self.paths[0]], [self.paths[1]], same_core_m1_vs_d3=self.manifest, **kwargs)

    def test_explicit_and_raw_median(self):
        with self.assertRaises(ValueError):
            compare_concurrency([self.paths[0]], [self.paths[1]])
        result = self.compare()
        self.assertTrue(result["ok"])
        self.assertEqual(result["core_sha256"], "b"*64)
        pair = result["waves"]["warm_c4"]["pairs"][0]
        self.assertAlmostEqual(pair["baseline"]["p50_ttft_ms"], 132.46)
        self.assertAlmostEqual(pair["candidate"]["p50_ttft_ms"], 256.48)
        self.paths.reverse()
        with self.assertRaises(ValueError):
            self.compare()

    def test_pins(self):
        for key, value in (("tag", "bad"), ("sha256", "d"*64), ("core_sha256", "c"*64),
                           ("core_sha256", "short")):
            self.pin()
            self.pins[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.compare()
        self.pins.pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_rebound_invalid_evidence(self):
        data = self.data[1]
        cell = data["modes"]["warm"]["results"]["c4"]
        for obj, key, value in ((data, "tag", "d3_ctrl_r1"), (data, "tag", "d3_cand_r2"),
                                (data, "core_sha256", "a"*64), (data["sampling_payload"], "seed", 7),
                                (cell, "p50_ttft_ms", 256.92), (cell, "prefill_graph_launches", 1),
                                (cell["prom_delta"]["graphs"], "speculative", 0),
                                (cell["items"][0], "finish_reason", "stop")):
            old = obj.get(key)
            obj[key] = value
            self.pin()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.compare()
            if old is None:
                obj.pop(key)
            else:
                obj[key] = old

    def test_explicit_single_mode(self):
        for mode, other in (("warm", "cold"), ("cold", "warm")):
            with self.subTest(mode=mode):
                saved = [data["modes"].pop(other) for data in self.data]
                self.pin()
                with self.assertRaises(ValueError):
                    self.compare()
                with self.assertRaises(ValueError):
                    self.compare(cache_mode=other)
                with self.assertRaises(ValueError):
                    compare_concurrency([self.paths[0]], [self.paths[1]], cache_mode=mode)
                report = self.compare(cache_mode=mode)
                self.assertTrue(report["ok"])
                self.assertEqual(list(report["waves"]), [mode + "_c4"])
                self.assertEqual(len(report["unknown_job_tags"]), 2)
                for data, block in zip(self.data, saved):
                    data["modes"][other] = block
                    self.pin()
                    if data is self.data[0]:
                        with self.assertRaises(ValueError):
                            self.compare(cache_mode=mode)
                self.assertIn(other + "_c4", self.compare(cache_mode=mode)["unselected_waves"])

    def test_missing_selected_arm(self):
        self.data[1]["modes"].pop("warm")
        self.pin()
        with self.assertRaisesRegex(ValueError, "missing selected warm"):
            self.compare(cache_mode="warm")

    def test_partial_and_different_launches(self):
        for data in self.data:
            cell = data["modes"]["warm"]["results"]["c4"]
            cell["items"][0].update(cached_prompt_tokens=2, uncached_prompt_tokens=1)
            cell.update(total_cached_prompt_tokens=11, total_uncached_prompt_tokens=1,
                        prefill_graph_launches=1)
            cell["prom_delta"]["graphs"]["prefill"] = 1
        cold = self.data[1]["modes"]["cold"]["results"]["c4"]
        cold["prefill_graph_launches"] = cold["prom_delta"]["graphs"]["prefill"] = 2
        self.pin()
        for mode, reason in (("warm", "partial_cache"), ("cold", "launch_mismatch")):
            report = self.compare(cache_mode=mode)
            self.assertFalse(report["ok"])
            wave = report["waves"][mode + "_c4"]
            self.assertEqual(wave["launch_matched"]["matched_pairs"], 0)
            self.assertEqual(wave["pairs"][0]["launch_match_exclusions"], [reason])
            self.assertNotIn("speedup_x", wave["pairs"][0])

    def test_failed_provenance(self):
        for pin in self.pins:
            pin.update(job_id="job-1", job_state="succeeded")
        self.assertEqual(self.compare(cache_mode="warm")["unknown_job_tags"], [])
        self.pins[0]["job_state"] = "failed"
        with self.assertRaisesRegex(ValueError, "unsuccessful job"):
            self.compare(cache_mode="warm")
        self.data[1]["job"] = {"id": "job-1", "state": "failed"}
        self.pin()
        self.pins[1].update(job_id="job-1", job_state="succeeded")
        with self.assertRaisesRegex(ValueError, "unsuccessful job"):
            self.compare(cache_mode="warm")


class RefreshTests(unittest.TestCase):
    def audit(self, mutate=None, enabled=True):
        with tempfile.TemporaryDirectory() as root:
            paths = [[], []]
            for i, count in enumerate([0, 1, 0], 1):
                for side, arm in enumerate(("ctrl", "cand")):
                    data = receipt(arm, 2 - side)
                    data["tag"] = f"test_{arm}_r{i}"
                    for block in data["modes"].values():
                        cell = block["results"]["c2"]
                        n = count + int(i == 3 and side == 1)
                        cell["prom_delta"] = dict(graphs=dict(prefill=1), timing_refresh_count=n,
                                                  timing_refresh_ms=n * (1 + side))
                    if mutate and side and i == 1:
                        mutate(data["modes"]["cold"]["results"]["c2"])
                    path = Path(root) / data["tag"]
                    path.write_text(json.dumps(data))
                    paths[side].append(path)
            return compare_concurrency(*paths, timing_refresh_sensitivity=enabled)

    def test_subsets(self):
        result = self.audit()
        self.assertTrue(result["ok"])
        wave = result["waves"]["cold_c2"]
        self.assertEqual(wave["launch_matched"]["matched_pairs"], 3)
        s = wave["timing_refresh_sensitivity"]
        self.assertEqual(s["equal_count"]["repeats"], ["r1", "r2"])
        self.assertEqual(s["zero_refresh"]["repeats"], ["r1"])
        self.assertEqual(s["equal_count"]["candidate"],
                         dict(completion_tokens=8, wall_s=2, wall_e2e_tok_s=4))
        self.assertEqual(wave["pairs"][2]["equal_count_exclusions"], ["refresh_count_mismatch"])
        self.assertNotIn("timing_refresh_sensitivity", self.audit(enabled=False)["waves"]["cold_c2"])

    def test_launch_exclusion(self):
        result = self.audit(lambda cell: cell["prom_delta"]["graphs"].update(prefill=2))
        s = result["waves"]["cold_c2"]["timing_refresh_sensitivity"]
        self.assertEqual(s["equal_count"]["repeats"], ["r2"])
        self.assertEqual(s["zero_refresh"], dict(matched_pairs=0, excluded_pairs=3, repeats=[]))

    def test_invalid_telemetry(self):
        for change in (lambda c: c.update(timing_refresh_ms=1),
                       lambda c: c["prom_delta"].pop("timing_refresh_count"),
                       lambda c: c["prom_delta"].pop("timing_refresh_ms"),
                       lambda c: c["prom_delta"].update(timing_refresh_count=False),
                       lambda c: c["prom_delta"].update(timing_refresh_ms=float("nan")),
                       lambda c: c["prom_delta"].update(timing_refresh_ms=-1),
                       lambda c: c["prom_delta"].update(timing_refresh_count=1),
                       lambda c: c["prom_delta"].update(scheduler_execution_ns=dict(timing_refresh=9))):
            result = self.audit(change)
            self.assertTrue(result["cache_launch_ok"])
            self.assertFalse(result["ok"])
            s = result["waves"]["cold_c2"]["timing_refresh_sensitivity"]
            self.assertEqual(s["invalid_repeats"], ["r1"])
            self.assertEqual(s["zero_refresh"]["matched_pairs"], 0)
