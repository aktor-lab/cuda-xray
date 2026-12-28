import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter

from cuda_xray.paired_decode import CATEGORY, PANELS, compare_decode


def fixture(panel, mode, arm, rep, speed):
    suite, size = PANELS[panel]
    rows = []
    for i in range(size):
        key = f"{panel}-{i}"
        cat = list(CATEGORY)[i % len(CATEGORY)]
        dec = 1 / speed if mode == "d3" and arm == "cand" and cat == "code" else 1
        stats = dict(spec_rounds=0, verif_rounds=4, spec_emitted=0, accepted_drafts=0)
        if mode == "d3":
            stats.update(spec_rounds=3, verif_rounds=2, spec_emitted=4, accepted_drafts=2)
        rows.append(dict(id=key, category=cat, domain=cat if panel == "fresh40" else CATEGORY[cat],
                         rendered_input_sha256=hashlib.sha256(key.encode()).hexdigest(),
                         cached_prompt_tokens=1, uncached_prompt_tokens=2, prompt_tokens=3,
                         token_ids=list(range(5)), sha_ids=hashlib.sha256(b"0,1,2,3,4").hexdigest(),
                         finish_reason="length", completion_tokens=5, decode_s=dec, ttft_s=1,
                         total_s=dec+1, decode_tok_s=4/dec, e2e_tok_s=5/(dec+1), round_stats=stats))
    counts = {k: v*size for k, v in rows[0]["round_stats"].items()}
    dec = sum(r["decode_s"] for r in rows)
    wall = dec + size + 1
    rounds = counts["spec_rounds"] or counts["verif_rounds"]
    summary = dict(counts, max_tokens_cap=5, total_completion_tokens=size*5, total_decode_s=dec,
                   total_wall_s=wall, decode_tok_s=4*size/dec, e2e_tok_s=5*size/wall,
                   total_decode_tokens=4*size, total_decode_rounds=rounds, ms_per_round=dec*1000/rounds,
                   tau_spec=4*size/rounds, tau_verif=4*size/counts["verif_rounds"])
    summary.update(tau=summary["tau_verif"], tau_by_verif_rounds=summary["tau_verif"],
                   tau_by_spec_rounds=summary["tau_spec"])
    data = dict(suite=suite, tag=f"{mode}_{arm}_{rep}", model_id="test", max_tokens=5,
                count=size, items=rows, summary=summary, round_stats=counts,
                sampling_payload=dict(temperature=0, top_p=1, top_k=1, seed=0))
    if panel == "disjoint30":
        data["disjoint_audit"] = dict(n_items=size, categories=Counter(r["category"] for r in rows),
                                      excluded_overlap_ids=["excluded"], id_overlap_with_fresh40=0,
                                      text_sha256_overlap_with_fresh40=0)
    return data


class TestDecode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for panel in PANELS:
            for mode in ("m1", "d3"):
                for arm in ("ctrl", "cand"):
                    for i, speed in enumerate((0.9, 1.04, 1.5), 1):
                        data = fixture(panel, mode, arm, f"r{i}", speed)
                        path = self.root / f'paired_{data["tag"]}_{panel}.json'
                        path.write_text(json.dumps(data))
        self.path = self.root / "paired_d3_cand_r2_disjoint30.json"

    def test_denominators(self):
        report = compare_decode(self.root)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(len(report["sources_sha256"]), 24)
        self.assertEqual(report["sources_sha256"][self.path.name], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(report["source_disjoint_audit"]["excluded_overlap_ids"], ["excluded"])
        self.assertEqual([(x["mode"], x["domain"], x["metric"]) for x in report["confirmed"]],
                         [("d3", "code", "decode_tok_s")])
        panel = report["panels"]["fresh40"]
        code = panel["d3"]["code"]
        self.assertAlmostEqual(code["metrics"]["decode_tok_s"]["median_gain_pct"], 4)
        self.assertAlmostEqual(code["pooled"]["cand"]["decode_tok_s"], 12/(1/0.9+1/1.04+1/1.5))
        base = panel["d3"]["overall"]["pooled"]["ctrl"]
        self.assertAlmostEqual(base["e2e_tok_s"], 200/81)
        self.assertEqual(base["tau_verif"], 2)
        self.assertAlmostEqual(base["tau_per_decode_round"], 4/3)
        self.assertAlmostEqual(base["ms_per_round"], 1000/3)
        self.assertEqual(panel["m1"]["code"]["pooled"]["ctrl"]["ms_per_round"], 250)

    def test_unreplicated(self):
        self.path.write_text(json.dumps(fixture("disjoint30", "d3", "cand", "r2", 1.029999)))
        result = compare_decode(self.root)
        self.assertTrue(result["ok"])
        self.assertEqual(result["confirmed"], [])

    def test_reject_bad_evidence(self):
        original = self.path.read_text()
        for change in (dict(decode_s=True), dict(decode_s=float("nan")), dict(id="other"),
                       dict(finish_reason="stop"), dict(token_ids=[1]*5), dict(sha_ids="wrong"),
                       dict(cached_prompt_tokens=0, uncached_prompt_tokens=3), dict(domain="tool_json"),
                       dict(round_stats={}), dict(total_s=0.1)):
            data = json.loads(original)
            data["items"][0].update(change)
            self.path.write_text(json.dumps(data))
            with self.subTest(change=change):
                report = compare_decode(self.root)
                self.assertFalse(report["ok"])
                self.assertNotIn("panels", report)
                self.assertEqual(report["confirmed"], [])

    def test_bad_metadata(self):
        original = self.path.read_text()
        for change in (dict(tag="m1_ctrl_r1"), dict(sampling_payload={"temperature": 0}),
                       dict(model_id="other"), dict(passed=False), dict(summary={}), dict(count=2)):
            self.path.write_text(json.dumps(dict(json.loads(original), **change)))
            self.assertFalse(compare_decode(self.root)["ok"])
        self.path.unlink()
        self.assertFalse(compare_decode(self.root)["ok"])

    def test_actual_overlap(self):
        for path in self.root.glob("*disjoint30.json"):
            data = json.loads(path.read_text())
            data["items"][0]["rendered_input_sha256"] = hashlib.sha256(b"fresh40-0").hexdigest()
            path.write_text(json.dumps(data))
        report = compare_decode(self.root)
        self.assertEqual(report["errors"][0]["error"], "shared rendered hash")
        self.assertFalse(report["ok"])
