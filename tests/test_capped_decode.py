import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cuda_xray.capped_decode import compare_capped
from test_paired_decode import fixture


class TestCapped(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pins = {}
        for stage, prefix, summary, field in (
            ("stage_b", "qual", "qual_job_extended", "sweep_telemetry"),
            ("p3", "p3", "p3_job2", "serve_telemetry"),
        ):
            core = hashlib.sha256(stage.encode()).hexdigest()
            self.pins[stage] = dict(directory=".", core_sha256=core, sha256={})
            for mode in ("m1", "d3"):
                run = dict(mode=mode, same_core_all_exact=True, within_vram_ceiling=True)
                run[field] = dict(
                    core_sha256=core, memory_limit="30G", kv_cache_limit=1048576,
                    kv_cache_extend="off", mtp_draft_tokens=0 if mode == "m1" else 3,
                    clean_exit_rc=0, vram_telemetry_mib=dict(
                        peak_physical_vram_mib=22000, vram_ceiling_mib=32607, within_vram_ceiling=True),
                    host_memory_telemetry=dict(vmstat_delta=dict(pswpin=1, pswpout=9), peak_vm_swap_bytes=0))
                for panel, name, cap in (("fresh40", "fresh40_256", 256), ("disjoint30", "disjoint30", 128)):
                    doc = fixture(panel, mode, "ctrl", "r1", 1)
                    tag = "p3_all41_30g_" if stage == "p3" else "qual_stage_b_prod_"
                    doc.update(tag=tag+mode, model_id="Hy4.1-Flash", max_tokens=cap)
                    doc["summary"]["max_tokens_cap"] = cap
                    for i, row in enumerate(doc["items"]):
                        row["finish_reason"] = "stop"
                        if stage == "stage_b":
                            n = 2 if not i and mode == "m1" else 1
                            row.update(prefill_graph_launches=n, graph_delta=dict(prefill=n))
                    if stage == "stage_b":
                        doc["graph_delta"] = dict(prefill=sum(r["prefill_graph_launches"] for r in doc["items"]))
                        doc["summary"]["graph_delta"] = doc["graph_delta"]
                    run[name+"_summary"] = doc["summary"]
                    self.save(stage, f"{prefix}_{mode}_{name}.json", doc)
                self.save(stage, f"{summary}_{mode}_summary.json", run)

    def save(self, stage, name, doc):
        raw = json.dumps(doc).encode()
        (self.root/name).write_bytes(raw)
        self.pins[stage]["sha256"][name] = hashlib.sha256(raw).hexdigest()

    def audit(self):
        path = self.root/"pins.json"
        path.write_text(json.dumps(self.pins))
        return compare_capped(self.root, path)

    def test_scopes(self):
        result = self.audit()
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["confirmed"], [])
        self.assertEqual(result["passes_per_panel"], 1)
        self.assertEqual(result["telemetry"]["stage_b_m1"]["vmstat_delta"]["pswpout"], 9)
        for label, panels in result["comparisons"].items():
            for panel, size in (("fresh40_256", 40), ("disjoint30", 30)):
                p = panels[panel]
                full = p["domains"]["overall"]["decode_only"]
                self.assertEqual(full["baseline"]["requests"], size)
                self.assertNotIn("e2e_gain_pct", full)
                matched = p["domains"]["overall"]["launch_matched"]
                if label.startswith("p3"):
                    self.assertIsNone(matched)
                    self.assertEqual(len(p["launch_exclusions"]), size)
                else:
                    self.assertEqual(matched["baseline"]["requests"], size-1)
                    self.assertEqual(matched["candidate"]["wall_s"], sum(
                        x["total_s"] for x in json.loads(
                            (self.root/f"qual_d3_{panel}.json").read_bytes())["items"][1:]))
                    self.assertEqual(len(p["launch_exclusions"]), 1)

    def test_stage_only_and_pins(self):
        del self.pins["p3"]
        self.assertTrue(self.audit()["ok"])
        self.pins["stage_b"]["sha256"]["qual_m1_disjoint30.json"] = "0"*64
        self.assertFalse(self.audit()["ok"])

    def test_core_pin(self):
        self.pins["stage_b"]["core_sha256"] = "1"*64
        self.assertFalse(self.audit()["ok"])

    def test_repin_does_not_bypass_identity(self):
        name = "qual_d3_disjoint30.json"
        raw = (self.root/name).read_bytes()
        for field, value in (("cached_prompt_tokens", 0), ("rendered_input_sha256", "0"*64),
                             ("token_ids", [1]*5), ("finish_reason", "length"),
                             ("prefill_graph_launches", 2), ("round_stats", {})):
            doc = json.loads(raw)
            row = doc["items"][1]
            row[field] = value
            if field == "cached_prompt_tokens":
                row["uncached_prompt_tokens"] = 3
            if field == "token_ids":
                row["sha_ids"] = hashlib.sha256(b"1,1,1,1,1").hexdigest()
            self.save("stage_b", name, doc)
            self.assertFalse(self.audit()["ok"], field)

    def test_panel_overlap(self):
        for stage, prefix in (("stage_b", "qual"), ("p3", "p3")):
            for mode in ("m1", "d3"):
                name = f"{prefix}_{mode}_disjoint30.json"
                doc = json.loads((self.root/name).read_bytes())
                first = json.loads((self.root/f"{prefix}_{mode}_fresh40_256.json").read_bytes())
                doc["items"][0]["rendered_input_sha256"] = first["items"][0]["rendered_input_sha256"]
                self.save(stage, name, doc)
        self.assertIn("shared rendered hash", self.audit()["errors"][0])

    def test_wrong_greedy_or_summary(self):
        name = "qual_m1_fresh40_256.json"
        raw = (self.root/name).read_bytes()
        for key in ("sampling_payload", "summary"):
            doc = json.loads(raw)
            doc[key] = dict(doc[key], **({"top_k": 2} if key == "sampling_payload" else {"extra": 1}))
            self.save("stage_b", name, doc)
            self.assertFalse(self.audit()["ok"])
