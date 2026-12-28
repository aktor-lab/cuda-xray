"""Offline checks. Optional capture replays mutate temporary copies only."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from cuda_xray.capped_abba import _compare, _greedy, compare_abba


class TestABBA(unittest.TestCase):
    def test_orders(self):
        slots = {k: dict(decode_tok_s=v, e2e_tok_s=v/2,
                         requests_detail=[dict(id="x", cached=1, uncached=0, launches=0)])
                 for k, v in zip(("a1", "b1", "b2", "a2"), (10, 11, 24, 20))}
        result = _compare(slots)
        self.assertAlmostEqual(result["paired_gain_pct"]["AB"]["decode_tok_s"], 10)
        self.assertAlmostEqual(result["paired_gain_pct"]["BA"]["decode_tok_s"], 20)
        self.assertAlmostEqual(result["median_gain_pct"]["e2e_tok_s"], 15)
        for key in ("cached", "uncached", "launches"):
            row = slots["a2"]["requests_detail"][0]
            row[key] += 1
            with self.assertRaises(ValueError):
                _compare(slots)
            row[key] -= 1

    def test_greedy(self):
        for k, value in (("seed", 42), ("top_k", True), ("temperature", 1), ("top_p", .9)):
            settings = dict(temperature=0, top_p=1, top_k=1, seed=0)
            settings[k] = value
            with self.assertRaises(ValueError):
                _greedy(dict(sampling_payload=settings, max_tokens=128))

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            pins = Path(tmp)/"pins.json"
            pins.write_text(json.dumps(dict(ctrl_core_sha256="a"*64, cand_core_sha256="b"*64,
                                            flare_binary_sha256="c"*64, sha256={})))
            self.assertFalse(compare_abba(tmp, pins)["ok"])


@unittest.skipUnless(os.getenv("XRAY_ABBA_PINS"), "optional pinned ABBA captures")
class TestCapturedABBA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pins = self.root/"pins.json"
        self.manifest = json.loads(Path(os.environ["XRAY_ABBA_PINS"]).read_bytes())
        self.base = Path(os.environ["XRAY_ABBA_RECEIPTS"])
        for name in self.manifest["sha256"]:
            self.assertEqual(name, Path(name).name)
            (self.root/name).write_bytes((self.base/name).read_bytes())

    def audit(self):
        self.pins.write_text(json.dumps(self.manifest))
        return compare_abba(self.root, self.pins)

    def test_replay_and_pin(self):
        report = self.audit()
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(len(report["telemetry"]), 8)
        self.assertEqual(len(report["sources_sha256"]), 9)
        self.assertEqual(len(report["excluded_from_timing"]["priming"]), 10)
        self.manifest["sha256"]["paired_m1_b2.json"] = "0"*64
        self.assertFalse(self.audit()["ok"])

    def test_rehashed_failures(self):
        name = "paired_d3_b1.json"
        panel = "workload.panel1_fresh5."
        row = panel+"items.0."
        for path, replacement in (
            ("core_sha256", "0"*64), ("flare_binary_sha256", "0"*64), ("slot_meta.arm", "ctrl"),
            ("models_payload.data.0.created", 1), ("health_generate_status", 500),
            ("clean_exit_rc", 1), ("kv_metrics_end.flare_host_kv_pages", 1),
            ("vram_telemetry_mib.peak_physical_vram_mib", 40000),
            (panel+"sampling_payload.top_k", 2), (panel+"summary.total_wall_s", 1),
            (panel+"summary.tau_spec", 5), (panel+"summary.ms_per_round", 0),
            (row+"token_ids.0", -1), (row+"finish_reason", "stop"),
            (row+"rendered_input_sha256", "1"*64), (row+"cached_prompt_tokens", -1),
            (row+"prefill_graph_launches", 2), (row+"round_stats.spec_rounds", 1),
            (row+"decode_s", 0)):
            with self.subTest(path=path):
                data = json.loads((self.base/name).read_bytes())
                obj = data
                *keys, field = path.split(".")
                for key in keys:
                    obj = obj[int(key) if key.isdigit() else key]
                obj[int(field) if field.isdigit() else field] = replacement
                self.replace(name, data)

    def replace(self, name, data):
        raw = json.dumps(data).encode()
        (self.root/name).write_bytes(raw)
        self.manifest["sha256"][name] = hashlib.sha256(raw).hexdigest()
        result = self.audit()
        self.assertFalse(result["ok"])
        self.assertNotIn("comparisons", result)

    def test_disjoint(self):
        name = "predeclared_panels.json"
        for field in ("id", "rendered_input_sha256"):
            plan = json.loads((self.base/name).read_bytes())
            plan["panel2_disjoint5"][1][field] = plan["panel1_fresh5"][0][field]
            self.replace(name, plan)
