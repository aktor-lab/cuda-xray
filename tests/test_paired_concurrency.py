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
        result = self.compare()
        self.assertFalse(result["ok"])
        self.assertEqual(result["excluded_pairs"], 1)
        warm = result["waves"]["warm_c2"]
        self.assertNotIn("median_paired_gain_pct", warm)
        self.assertNotIn("speedup_x", warm["pairs"][0])
        self.assertEqual(warm["pairs"][0]["cache_mismatch_slots"], [0, 1])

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
