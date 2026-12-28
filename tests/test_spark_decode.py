import hashlib
import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from cuda_xray.spark_decode import compare_spark


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fixture(mode, order, panel, arm):
    nested = panel == "five_domain"
    tag = f"{mode}_{order}_{arm}"
    if nested:
        keys = [0, 1, 2, 9, 3, 12, 21, 30, 6, 15, 24, 33, 8, 17, 26, 35, 5, 14, 23, 32]
        if order == "BA_reord":
            keys = [3, *keys[:4], -1, *keys[5:]]
    else:
        keys = [18, 1, 10, 30, 68, 63, 45, 52, 32, 21, 2, 12, 31, 65, 56, 46, 49, 37, 22, 3]
    rows = []
    d = int(mode == "d3")
    v, s = 2-d, 2*d
    ms = 100 if arm == "ctrl" else 80
    for i, index in enumerate(keys):
        name = ("heldout_" if nested else "fresh_") + f"{index:04d}"
        if index == -1:
            name = "disjoint_probe_242"
        cat, domain = [("chat_en", "chat"), ("code", "code"), ("reasoning_high", "reasoning"),
                       ("tool_json", "tools"), ("long_context_gt10k", "long_context")][index % 5]
        checks = dict(gen_matches_comp=True, timings_match_prom=True, depth_sums_match=True,
                      draft_rounds_match_depth1=True, hist_rounds_match=True, hist_drafts_match=True,
                      terminal_clip_valid=True)
        metrics = dict(captured=True, checks=checks, flare_prefill_tokens_delta=8,
                       flare_generated_tokens_delta=3, prefill_bonus_tokens=1, decode_tokens_from_prom=2,
                       flare_verification_request_rounds_delta=v, flare_draft_request_rounds_delta=d,
                       flare_verification_draft_tokens_delta=d, flare_accepted_draft_tokens_delta=d,
                       terminal_bonus_clipped=0, spec_program_rounds_total=s,
                       spec_terminal_noop_rounds=1 if d else None, spec_emitted_tokens_total=2*d,
                       spec_accepted_drafts_total=d, spec_offered_drafts_total=d, spec_gpu_ms_total=s*10)
        row = dict(id=name, category=cat, reasoning_effort="high" if domain == "reasoning" else "no_think",
                   rendered_input_ids_sha256=digest(name), rendered_input_ids_len=9,
                   prompt_tokens=9, cached_tokens=1, cache_n=1, completion_tokens=3, token_ids=[1, 2, 3],
                   finish_reason="stop", decode_tokens=2, verification_rounds=v, draft_rounds=d,
                   draft_n=d, draft_n_accepted=d, timings_draft_n=d, timings_draft_n_accepted=d,
                   round_identity_ok=True, spec_rounds_by_bw={"b1_w1": s}, metrics_reconcile=metrics,
                   graph_delta=dict(decode=v, prefill=1, speculative=s),
                   timings=dict(predicted_per_second=2000/ms, cache_n=1, prompt_n=8, predicted_n=3, predicted_ms=ms,
                                draft_n=d, draft_n_accepted=d),
                   usage=dict(prompt_tokens=9, completion_tokens=3, total_tokens=12,
                              prompt_tokens_details=dict(cached_tokens=1)),
                   predicted_ms=ms, decode_tok_s=2000/ms, tau=2/v, ms_per_round=ms/v)
        if nested:
            row.update(position_in_panel=i, eval_index=index, eval_domain=domain,
                       shared_prompt_match_ok=True, shared_prompt_match_errors=[],
                       rendered_mode="chat_completions", prompt_text_sha256=digest(name))
        rows.append(row)
    n = len(rows)
    data = dict(prompts=rows, total_decode_tokens=2*n, total_verification_rounds=v*n,
                total_draft_n=d*n, total_draft_n_accepted=d*n, all_round_identity_ok=True,
                agg_decode_tok_s=2000/ms, agg_ms_per_round=ms/v, agg_tau=2/v)
    page = dict(host_delta_pswpin=60000, host_delta_pswpout=2, peak_proc_vmswap_mib=1)
    greedy = dict(temperature=0.0, top_p=1.0, top_k=1, seed=42)
    if nested:
        data.update(num_prompts=n, total_draft_rounds=d*n, total_spec_program_rounds=s*n, total_completion_tokens=3*n,
                    total_terminal_bonus_clipped=0, agg_gpu_ms_per_spec_round=10 if d else None)
        return dict(harness_version="v4_s2live_mixed_prefill_replay_compare_compatible",
                    arm_label=tag, greedy_payload_settings=greedy, model="Hy4.1-Flash", max_tokens=256,
                    order_mode="original" if order == "AB_orig" else "reordered_h0003_first",
                    gate_status=dict(passed=True, failures=[]), swap_audit=page, five_domain=data, **page)
    audit = dict(n_items=n, id_overlap_with_locked=0, sha256_overlap_with_locked=0,
                 excluded_overlap_ids=["fresh_0027", "fresh_0042"], item_ids=[r["id"] for r in rows],
                 categories=Counter(r["category"] for r in rows))
    return dict(tag=tag, greedy_payload_settings=greedy, suite="spark_disjoint20_greedy",
                exact_parity_vs_ref="20/20", passed=True, failures=[], disjoint_audit=audit,
                swap_and_paging=page, agg_gpu_ms_per_round=20 if d else None, **data)


class SparkTests(unittest.TestCase):
    def audit(self, mode="d3", change=None, corrupt=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = []
            for order in ("AB_orig", "BA_reord"):
                for panel in ("five_domain", "disjoint20"):
                    pair = dict(order=order, panel=panel)
                    for arm in ("ctrl", "cand"):
                        doc = fixture(mode, order, panel, arm)
                        if change:
                            change(doc, arm, panel)
                        text = json.dumps(doc)
                        pair[arm] = digest(text)
                        path = root / f"{panel}_{mode}_{order}_{arm}.json"
                        path.write_text(text)
                    pairs.append(pair)
            if corrupt:
                path.write_text(text+" ")
            pins = root / "pins.json"
            pins.write_text(json.dumps(dict(mode=mode, pairs=pairs)))
            return compare_spark(root, pins)

    def test_modes(self):
        for mode in ("d3", "m1"):
            r = self.audit(mode)
            self.assertTrue(r["ok"], r["errors"])
            self.assertIn("overall/pooled_ratio", r["confirmed"])
            self.assertEqual(len(r["overlap"]["ids"]), 0)
            a = r["pairs"]["BA_reord/five_domain"]["domains"]["overall"]["ctrl"]
            self.assertEqual(a["n"], 20)
            self.assertEqual(a["gpu_ms_per_verif"], 20 if mode == "d3" else None)
            self.assertEqual(a["gpu_ms_per_spec"], 10 if mode == "d3" else None)
            self.assertEqual(next(iter(r["sources"].values()))["paging"]["host_delta_pswpout"], 2)

    def test_one_panel_only(self):
        def neutral(doc, arm, panel):
            if panel == "disjoint20" and arm == "cand":
                doc.update(agg_decode_tok_s=20, agg_ms_per_round=100)
                for row in doc["prompts"]:
                    row.update(predicted_ms=100, ms_per_round=100, decode_tok_s=20)
                    row["timings"].update(predicted_ms=100, predicted_per_second=20)
        report = self.audit(change=neutral)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["confirmed"], [])

    def test_bad_pin(self):
        r = self.audit(corrupt=True)
        self.assertFalse(r["ok"])
        self.assertEqual(r["exclusions"], ["BA_reord/disjoint20"])
        self.assertEqual(r["confirmed"], [])

    def test_overlap(self):
        def overlap(doc, arm, panel):
            if panel == "disjoint20":
                doc["prompts"][0]["rendered_input_ids_sha256"] = digest("heldout_0000")
        r = self.audit(change=overlap)
        self.assertFalse(r["ok"])
        self.assertEqual(r["overlap"]["rendered_sha256"], [digest("heldout_0000")])

    def test_malformed(self):
        for field, value in (("token_ids", [3, 2, 1]), ("finish_reason", "length"), ("cache_n", 0),
                             ("rendered_input_ids_sha256", "0"*64), ("verification_rounds", 2),
                             ("ms_per_round", 101), ("metrics_reconcile", {})):
            def change(doc, arm, panel):
                if arm == "cand":
                    doc.get("five_domain", doc)["prompts"][0][field] = value
            self.assertFalse(self.audit(change=change)["ok"], field)

    def test_panel_gates(self):
        for field, value in (("tag", "bad"), ("agg_gpu_ms_per_round", 10), ("passed", False),
                             ("greedy_payload_settings", {}), ("swap_and_paging", {})):
            def change(doc, arm, panel):
                if panel == "disjoint20":
                    doc[field] = value
            self.assertFalse(self.audit(change=change)["ok"], field)
