"""Offline, manifest-pinned Spark c1 ABBA audit. No device access."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from .paired_concurrency import _check, _count, _time
from .paired_decode import ARMS, CATEGORY, MODES

ORDERS = ("AB_orig", "BA_reord")
PANELS = ("five_domain", "disjoint20")
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 42}
PROBE = "disjoint_probe_242"


def _unique(items):
    obj = dict(items)
    _check(len(obj) == len(items), "duplicate JSON key")
    return obj


def _invalid_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def _load(data):
    return json.loads(data, object_pairs_hook=_unique, parse_constant=_invalid_constant)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def _equal(actual, expected, label):
    _check(type(actual) is type(expected) and actual == expected, label)


def _near(value, expected, digits, label):
    _check(_time(value) and abs(value - expected) <= .500001 * 10**-digits, label)


def _row(r, mode, nested, i):
    k = r["id"]
    _check(isinstance(k, str) and k and not r.get("error") and not r.get("failures")
           and r.get("passed", True) is True, "failed request")
    cat = r["category"]
    _check(cat in CATEGORY and r["reasoning_effort"] == ("high" if cat == "reasoning_high" else "no_think")
           and _sha(r["rendered_input_ids_sha256"]), "workload")
    if nested:
        _equal(r["position_in_panel"], i, "panel position")
        _check(r["shared_prompt_match_ok"] is True and r["shared_prompt_match_errors"] == []
               and _sha(r["prompt_text_sha256"]) and r["rendered_mode"] == "chat_completions"
               and r["eval_domain"] == {"chat_multilingual": "chat", "long_and_prose": "long_context",
                                        "tool_json": "tools"}.get(CATEGORY[cat], CATEGORY[cat]), "input")
        _check(type(r["eval_index"]) is int and
               (k == PROBE if r["eval_index"] == -1 else k == f"heldout_{r['eval_index']:04d}"), "index")
    p, c, n = r["prompt_tokens"], r["cache_n"], r["completion_tokens"]
    cap = 256 if nested else 128
    ids = r["token_ids"]
    _check(_count(p, 1) and _count(c) and c <= p and _count(n, 2) and n <= cap
           and isinstance(ids, list) and len(ids) == n and all(_count(x) for x in ids)
           and (r["finish_reason"] == "stop" or (r["finish_reason"] == "length" and n == cap)), "tokens")
    t, u, m = r["timings"], r["usage"], r["metrics_reconcile"]
    v, a, d, dr = (r[x] for x in ("verification_rounds", "draft_n_accepted", "draft_n", "draft_rounds"))
    s, clip = m["spec_program_rounds_total"], m["terminal_bonus_clipped"]
    _check(_count(v, 1) and all(_count(x) for x in (a, d, dr, s, clip))
           and a <= d <= 3 * dr and dr <= min(v, d) and clip <= 1
           and v + a - clip == n - 1 and r["round_identity_ok"] is True
           and m["captured"] is True and {"gen_matches_comp", "timings_match_prom", "depth_sums_match",
           "draft_rounds_match_depth1", "hist_rounds_match", "hist_drafts_match",
           "terminal_clip_valid"} <= m["checks"].keys() and all(x is True for x in m["checks"].values()),
           "round identity")
    _equal(r["graph_delta"].get("speculative", 0), s, "speculative launches")
    _check(_count(r["graph_delta"]["prefill"], 1), "missing prefill launches")
    if mode == "m1":
        _check(_count(r["graph_delta"]["decode"], 1), "missing decode launches")
        _check(s == d == clip == m["spec_gpu_ms_total"] == 0 and m["spec_terminal_noop_rounds"] is None,
               "M1 speculation")
    else:
        _check(s in (v, v+1) and _time(m["spec_gpu_ms_total"]), "D3 program rounds")
        _equal(m["spec_terminal_noop_rounds"], s-v, "noop rounds")
        _equal(sum(r["spec_rounds_by_bw"].values()), s, "graph rounds")
    for obj, expected in (
        (r, dict(rendered_input_ids_len=p, cached_tokens=c, decode_tokens=n-1,
                 timings_draft_n=d, timings_draft_n_accepted=a)),
        (t, dict(cache_n=c, prompt_n=p-c, predicted_n=n)),
        (u, dict(prompt_tokens=p, completion_tokens=n, total_tokens=p+n)),
        (u["prompt_tokens_details"], dict(cached_tokens=c)),
        (m, dict(flare_prefill_tokens_delta=p-c, flare_generated_tokens_delta=n, prefill_bonus_tokens=1,
                 decode_tokens_from_prom=n-1, flare_verification_request_rounds_delta=v,
                 flare_draft_request_rounds_delta=dr, flare_verification_draft_tokens_delta=d,
                 flare_accepted_draft_tokens_delta=a, spec_emitted_tokens_total=n-1 if s else 0,
                 spec_accepted_drafts_total=a, spec_offered_drafts_total=d)),
    ):
        for field, value in expected.items():
            _equal(obj[field], value, field)
    for field, value in (("draft_n", d), ("draft_n_accepted", a)):
        _equal(t.get(field, 0), value, field)
    ms = t["predicted_ms"]
    _check(_time(ms), "predicted_ms")
    _near(t["predicted_per_second"], 1000*(n-1)/ms, 7, "raw decode rate")
    _near(r["predicted_ms"], ms, 2, "rounded predicted_ms")
    _near(r["decode_tok_s"], 1000*(n-1)/ms, 3, "decode rate")
    _near(r["tau"], (n-1)/v, 4, "tau")
    _near(r["ms_per_round"], ms/v, 3, "ms/round")
    return (k, r["rendered_input_ids_sha256"], cat, p, tuple(ids), r["finish_reason"],
            r.get("prompt_text_sha256"), c)


def _stats(rows):
    tokens = sum(r["decode_tokens"] for r in rows)
    ms = math.fsum(r["timings"]["predicted_ms"] for r in rows)
    v = sum(r["verification_rounds"] for r in rows)
    s = sum(r["metrics_reconcile"]["spec_program_rounds_total"] for r in rows)
    gpu = math.fsum(r["metrics_reconcile"]["spec_gpu_ms_total"] for r in rows)
    return dict(n=len(rows), decode_tokens=tokens, predicted_ms=ms, verification_rounds=v,
                spec_rounds=s, gpu_ms=gpu, decode_tok_s=1000*tokens/ms, tau_verif=tokens/v,
                ms_per_verif=ms/v, gpu_ms_per_verif=gpu/v if s else None,
                gpu_ms_per_spec=gpu/s if s else None, tau_spec=tokens/s if s else None)


def _panel(doc, panel, mode, order, arm, info):
    nested = panel == PANELS[0]
    tag = f"{mode}_{order}_{arm}"
    page = doc["swap_audit" if nested else "swap_and_paging"]
    info["paging"] = page
    _check(all(_count(page[x]) for x in ("host_delta_pswpin", "host_delta_pswpout"))
           and type(page["peak_proc_vmswap_mib"]) in (int, float)
           and math.isfinite(page["peak_proc_vmswap_mib"]) and page["peak_proc_vmswap_mib"] >= 0, "paging")
    greedy = doc["greedy_payload_settings"]
    _check(type(greedy["top_k"]) is int and type(greedy["seed"]) is int, "sampling types")
    _check(greedy == GREEDY and not any(isinstance(x, bool) for x in greedy.values()), "greedy")
    gate = doc["gate_status"] if nested else doc
    info["failures"] = gate["failures"]
    _check(gate["passed"] is True and gate["failures"] == [] and not doc.get("error"), "failed gate")
    if nested:
        _check(doc["harness_version"] == "v4_s2live_mixed_prefill_replay_compare_compatible", "harness")
        _check(doc["arm_label"] == tag and doc["max_tokens"] == 256 and doc["model"] == "Hy4.1-Flash"
               and doc["order_mode"] == ("original" if order == ORDERS[0] else "reordered_h0003_first"),
               "five-domain workload")
        for key in ("host_delta_pswpin", "host_delta_pswpout"):
            _equal(doc[key], page[key], key)
        data = doc["five_domain"]
    else:
        data = doc
        audit = doc["disjoint_audit"]
        info["excluded_overlap_ids"] = audit["excluded_overlap_ids"]
        _check(doc["tag"] == tag and doc["suite"] == "spark_disjoint20_greedy"
               and doc["exact_parity_vs_ref"] in (None, "20/20")
               and audit["n_items"] == 20 and audit["id_overlap_with_locked"] == 0
               and audit["sha256_overlap_with_locked"] == 0, "disjoint metadata or overlap")
    rows = data["prompts"]
    _check(len(rows) == 20 + int(nested and order == ORDERS[1])
           and data["all_round_identity_ok"] is True, "panel size or identity")
    identities = []
    for i, row in enumerate(rows):
        try:
            identities.append(_row(row, mode, nested, i))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"row {i}: {exc}") from exc
    ids = [x[0] for x in identities]
    _check(len(set(ids)) == len(set(x[1] for x in identities)) == len(rows), "duplicate input")
    if nested:
        original = [0, 1, 2, 9, 3, 12, 21, 30, 6, 15, 24, 33, 8, 17, 26, 35, 5, 14, 23, 32]
        indices = original if order == ORDERS[0] else [3, *original[:4], -1, *original[5:]]
        _check([r["eval_index"] for r in rows] == indices, "locked panel order")
        _check(data["num_prompts"] == len(rows) and
               (PROBE not in ids if order == ORDERS[0] else ids[5] == PROBE), "probe/order")
    else:
        indices = [18, 1, 10, 30, 68, 63, 45, 52, 32, 21, 2, 12, 31, 65, 56, 46, 49, 37, 22, 3]
        _check(ids == [f"fresh_{x:04d}" for x in indices]
               and info["excluded_overlap_ids"] == ["fresh_0027", "fresh_0042"], "disjoint workload")
        _check(audit["item_ids"] == ids and audit["categories"] == Counter(x[2] for x in identities)
               and not set(ids).intersection(info["excluded_overlap_ids"]), "disjoint order or exclusions")
    stats = _stats(rows)
    info["all_rows"] = stats
    for field in ("decode_tokens", "verification_rounds", "draft_n", "draft_n_accepted"):
        _equal(data["total_"+field], sum(r[field] for r in rows), field)
    if nested:
        _equal(data["total_draft_rounds"], sum(r["draft_rounds"] for r in rows), "total drafts")
        _equal(data["total_spec_program_rounds"], stats["spec_rounds"], "total spec")
        _equal(data["total_completion_tokens"], stats["decode_tokens"]+len(rows), "total completion")
        _equal(data["total_terminal_bonus_clipped"],
               sum(r["metrics_reconcile"]["terminal_bonus_clipped"] for r in rows), "total clip")
    # The harness aggregates already rounded request milliseconds.
    ms = math.fsum(r["predicted_ms"] for r in rows)
    digits = 3 if nested else 4
    _near(data["agg_decode_tok_s"], 1000*stats["decode_tokens"]/ms, digits, "aggregate decode")
    _near(data["agg_ms_per_round"], ms/stats["verification_rounds"], digits, "aggregate ms")
    _near(data["agg_tau"], stats["tau_verif"], 4 if nested else 6, "aggregate tau")
    gpu = data["agg_gpu_ms_per_spec_round" if nested else "agg_gpu_ms_per_round"]
    if mode == "d3":
        _near(gpu, stats["gpu_ms_per_spec" if nested else "gpu_ms_per_verif"], digits, "aggregate GPU")
    else:
        _check(gpu is None, "unexpected M1 GPU")
    return identities, rows


def _compare(rows_a, rows_b):
    by_domain = {}
    keep = [i for i, r in enumerate(rows_a) if r["id"] != PROBE]
    for domain in ["overall", *sorted(set(CATEGORY.values()))]:
        idx = [i for i in keep if domain == "overall" or CATEGORY[rows_a[i]["category"]] == domain]
        _check(idx, f"missing domain {domain}")
        a, b = (_stats([rows[i] for i in idx]) for rows in (rows_a, rows_b))
        ratios = [rows_a[i]["timings"]["predicted_ms"]/rows_b[i]["timings"]["predicted_ms"]
                  for i in idx]
        by_domain[domain] = dict(ctrl=a, cand=b, median_request_ratio=median(ratios),
                                 pooled_ratio=b["decode_tok_s"]/a["decode_tok_s"])
    return by_domain


def compare_spark(receipts, pins):
    result = dict(ok=False, sources={}, pairs={}, exclusions=[], confirmed=[], overlap={},
                  errors=[], scope="c1 decode only, paging reported separately")
    try:
        raw = Path(pins).read_bytes()
        result["manifest_sha256"] = _digest(raw)
        manifest = _load(raw)
        mode = manifest["mode"]
        _check(mode in MODES and set(manifest) == {"mode", "pairs"}, "manifest")
        result["mode"] = mode
        expected = [(order, panel) for order in ORDERS for panel in PANELS]
        _check([(p["order"], p["panel"]) for p in manifest["pairs"]] == expected, "expected AB then BA panels")
        history = {}
        for pair in manifest["pairs"]:
            order, panel = pair["order"], pair["panel"]
            key = order + "/" + panel
            _check(set(pair) == {"order", "panel", *ARMS}, "pair keys")
            arms = []
            for arm in ARMS:
                filename = f"{panel}_{mode}_{order}_{arm}.json"
                info = result["sources"][filename] = {"expected_sha256": pair[arm]}
                try:
                    path = Path(receipts)/filename
                    _check(not path.is_symlink() and path.is_file(), "missing regular file")
                    data = path.read_bytes()
                    info["sha256"] = _digest(data)
                    _check(info["sha256"] == pair[arm], "SHA256 mismatch")
                    arms.append(_panel(_load(data), panel, mode, order, arm, info))
                except (OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError) as exc:
                    result["errors"].append(f"{filename}: {exc}")
            if len(arms) != 2:
                result["exclusions"].append(key)
                continue
            (left, a), (right, b) = arms
            if left != right:
                result["errors"].append(f"{key}: ordered inputs, cache or outputs differ")
                result["exclusions"].append(key)
                continue
            history[order, panel] = left
            result["pairs"][key] = dict(
                inputs=[dict(id=x[0], rendered_sha256=x[1], cached=x[-1], category=x[2],
                             prompt_tokens=x[3], finish=x[5], completion_tokens=len(x[4]),
                             prefill_launches=[r["graph_delta"]["prefill"] for r in (a[i], b[i])])
                        for i, x in enumerate(left)],
                excluded_from_comparison=[x[0] for x in left if x[0] == PROBE],
                domains=_compare(a, b))
        if result["errors"]:
            return result
        for i, field in enumerate(("ids", "rendered_sha256")):
            a, b = ({x[i] for order in ORDERS for x in history[order, p]} for p in PANELS)
            result["overlap"][field] = sorted(a & b)
        for panel in PANELS:
            first, second = [history[o, panel] for o in ORDERS]
            if panel == "five_domain":
                _check(first[4][0] == "heldout_0003" and second[0][0] == first[4][0], "reorder")
                first = [first[4], *first[:4], *first[5:]]
                second = second[:5] + second[6:]
            _check([x[:-1] for x in first] == [x[:-1] for x in second], "repeat workload or output drift")
            result["overlap"][panel] = dict(repeated_inputs=len(first),
                cache_changes=[x[0] for x, y in zip(first, second) if x[-1] != y[-1]])
        _check(not result["overlap"]["ids"] and not result["overlap"]["rendered_sha256"],
               "cross-panel overlap")
        result["repeat_medians"] = {}
        for domain in result["pairs"]["AB_orig/five_domain"]["domains"]:
            for metric in ("pooled_ratio", "median_request_ratio"):
                ratios = {p: [result["pairs"][o+"/"+p]["domains"][domain][metric]
                              for o in ORDERS] for p in PANELS}
                label = domain + "/" + metric
                result["repeat_medians"][label] = {p: median(v) for p, v in ratios.items()}
                if all(min(v) >= 1.03 for v in ratios.values()):
                    result["confirmed"].append(label)
        result["ok"] = True
    except (OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError) as exc:
        result["errors"].append(str(exc))
    return result
