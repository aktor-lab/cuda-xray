"""Audit a locked three-repeat, two-panel c1 decode experiment offline."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from .paired_concurrency import _check, _count, _time


PANELS = {"fresh40": ("qual_final_fresh40", 40), "disjoint30": ("fresh30_disjoint", 30)}
DOMAINS = {
    "chat_multilingual": ("chat_en", "chat_de", "chat_zh"),
    "long_and_prose": ("long_context_gt10k", "human_prose"),
    "reasoning": ("reasoning_high", "reasoning_no_think"),
    "code": ("code",), "tool_json": ("tool_json",),
}
CATEGORY = {category: domain for domain, categories in DOMAINS.items() for category in categories}
COUNTERS = ("spec_rounds", "verif_rounds", "spec_emitted", "accepted_drafts")
MODES = ("m1", "d3")
ARMS = ("ctrl", "cand")
REPEATS = ("r1", "r2", "r3")
METRICS = ("decode_tok_s", "e2e_tok_s")


def _close(value, expected, tolerance=1e-8):
    return _time(value) and math.isclose(value, expected, abs_tol=tolerance, rel_tol=1e-9)


def _identity(row, panel, mode, cap):
    _check(isinstance(row, dict) and row.get("passed", True) is True and not row.get("failures")
           and not row.get("error"), "invalid request")
    key, cat = row.get("id"), row.get("category")
    _check(isinstance(key, str) and key and isinstance(cat, str) and cat in CATEGORY
           and row.get("domain") == (cat if panel == "fresh40" else CATEGORY[cat]), "invalid ID or domain")
    sha = row.get("rendered_input_sha256")
    _check(isinstance(sha, str) and re.fullmatch("[a-f0-9]{64}", sha), "invalid rendered hash")
    pt, cached = row.get("prompt_tokens"), row.get("cached_prompt_tokens")
    cold, n = row.get("uncached_prompt_tokens"), row.get("completion_tokens")
    _check(_count(pt, 1) and _count(cached) and _count(cold) and cached + cold == pt, "invalid cache")
    ids = row.get("token_ids")
    _check(_count(n, 2) and n <= cap and isinstance(ids, list) and len(ids) == n
           and all(_count(i) for i in ids) and row.get("finish_reason") in ("stop", "length")
           and (row["finish_reason"] != "length" or n == cap), "invalid completion")
    _check(hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest() == row.get("sha_ids"),
           "token digest mismatch")
    dec, total, first = (row.get(k) for k in ("decode_s", "total_s", "ttft_s"))
    _check(_time(dec) and _time(total) and _time(first) and first + dec <= total + 1e-6
           and _close(row.get("decode_tok_s"), (n-1)/dec)
           and _close(row.get("e2e_tok_s"), n/total), "invalid timing or rate")
    rs = row.get("round_stats")
    _check(isinstance(rs, dict) and all(_count(rs.get(k)) for k in COUNTERS), "invalid round counters")
    spec, verif, emitted, accepted = (rs[k] for k in COUNTERS)
    if mode == "m1":
        _check(spec == emitted == accepted == 0 and verif == n-1, "invalid M1 accounting")
    else:
        _check(verif > 0 and spec in (verif, verif + 1) and emitted == verif + accepted == n-1
               and accepted <= 3 * verif, "invalid D3 accounting")
    return key, sha, cat, pt, cached, ids, row["finish_reason"]


def _stats(rows, wall=None):
    n = len(rows)
    completion = sum(r["completion_tokens"] for r in rows)
    tokens = completion - n
    dec = math.fsum(r["decode_s"] for r in rows)
    request_s = math.fsum(r["total_s"] for r in rows)
    if wall is None:
        wall = request_s
    _check(_time(wall) and wall + 1e-6 >= request_s, "invalid c1 wall time")
    totals = {k: sum(r["round_stats"][k] for r in rows) for k in COUNTERS}
    verif = totals["verif_rounds"]
    rounds = totals["spec_rounds"] or verif
    return dict(totals, requests=n, completion_tokens=completion, decode_tokens=tokens,
                decode_s=dec, wall_s=wall, decode_tok_s=tokens/dec, e2e_tok_s=completion/wall,
                decode_rounds=rounds, tau_verif=tokens/verif, tau_per_decode_round=tokens/rounds,
                ms_per_round=1000*dec/rounds, ms_per_verif_round=1000*dec/verif)


def _validate(doc, panel, tag, *, mode=None):
    suite, size = PANELS[panel]
    _check(isinstance(doc, dict) and doc.get("suite") == suite and doc.get("tag") == tag
           and doc.get("passed", True) is True and not doc.get("failures") and not doc.get("error")
           and _count(doc.get("concurrency", 1)) and doc.get("concurrency", 1) == 1, "wrong suite, tag or verdict")
    model, settings = doc.get("model_id"), doc.get("sampling_payload")
    _check(isinstance(model, str) and model and isinstance(settings, dict)
           and type(settings.get("temperature")) in (int, float) and settings["temperature"] == 0
           and _count(settings.get("top_k")) and settings["top_k"] == 1
           and _time(settings.get("top_p")) and settings["top_p"] == 1 and _count(settings.get("seed")),
           "invalid model or greedy settings")
    rows, summary, counters = doc.get("items"), doc.get("summary"), doc.get("round_stats")
    _check(isinstance(rows, list) and len(rows) == size and isinstance(summary, dict)
           and isinstance(counters, dict), "missing items, summary or counters")
    cap = summary.get("max_tokens_cap")
    _check(_count(cap, 2) and doc.get("max_tokens", cap) == cap and doc.get("count", size) == size
           and summary.get("n_items", size) == size, "wrong count or token limit")
    identity = []
    for i, row in enumerate(rows):
        try:
            identity.append(_identity(row, panel, mode or tag.split("_")[0], cap))
        except ValueError as exc:
            raise ValueError(f"request {i}: {exc}") from exc
    _check(all(len({x[i] for x in identity}) == size for i in (0, 1)), "duplicate ID or input")
    _check({CATEGORY[x[2]] for x in identity} == set(DOMAINS), "missing domain")
    _check(_time(summary.get("total_wall_s")), "missing wall time")
    stats = _stats(rows, summary["total_wall_s"])
    for k in COUNTERS:
        _check(all(_count(obj.get(k)) and obj[k] == stats[k] for obj in (summary, counters)),
               f"inconsistent {k}")
    _check(summary.get("total_completion_tokens") == stats["completion_tokens"]
           and _close(summary.get("total_decode_s"), stats["decode_s"])
           and all(_close(summary.get(k), stats[k]) for k in METRICS)
           and _close(summary.get("ms_per_round"), stats["ms_per_round"], 0.000501),
           "summary disagrees with requests")
    if panel == "fresh40":
        _check(doc.get("count") == size and doc.get("max_tokens") == cap
               and summary.get("total_decode_rounds") == stats["decode_rounds"]
               and _close(summary.get("tau_by_spec_rounds"), stats["tau_per_decode_round"])
               and _close(summary.get("tau_by_verif_rounds"), stats["tau_verif"])
               and _close(summary.get("tau"), stats["tau_verif"]), "invalid panel round summary")
    else:
        _check(summary.get("total_decode_tokens") == stats["decode_tokens"]
               and _close(summary.get("tau_spec"), stats["tau_per_decode_round"], 0.0000501)
               and _close(summary.get("tau_verif"), stats["tau_verif"], 0.0000501),
               "invalid disjoint round summary")
    audit = doc.get("disjoint_audit")
    if panel == "disjoint30":
        _check(isinstance(audit, dict) and audit.get("n_items") == size
               and audit.get("categories") == Counter(x[2] for x in identity)
               and all(_count(audit.get(k)) and audit[k] == 0 for k in
                       ("id_overlap_with_fresh40", "text_sha256_overlap_with_fresh40")),
               "invalid disjoint audit")
        excluded = audit.get("excluded_overlap_ids")
        _check(isinstance(excluded, list) and all(isinstance(k, str) and k for k in excluded)
               and len(set(excluded)) == len(excluded)
               and not set(excluded).intersection(x[0] for x in identity), "invalid overlap exclusions")
    return (model, settings, cap), identity, audit


def _compare(docs, domain):
    series, pooled = {}, {}
    for arm in ARMS:
        waves, combined = [], []
        for rep in REPEATS:
            doc = docs[arm, rep]
            rows = doc["items"]
            wall = doc["summary"]["total_wall_s"]
            if domain != "overall":
                rows = [r for r in rows if CATEGORY[r["category"]] == domain]
                wall = None
            waves.append(_stats(rows, wall))
            combined.extend(rows)
        series[arm] = waves
        pooled[arm] = _stats(combined, math.fsum(w["wall_s"] for w in waves))
    metrics = {}
    for k in METRICS:
        ratios = [b[k]/a[k] for a, b in zip(series["ctrl"], series["cand"])]
        metrics[k] = {"paired_ratios": ratios, "median_ratio": median(ratios),
                      "median_gain_pct": 100*(median(ratios)-1)}
    return {"by_repeat": series, "pooled": pooled, "metrics": metrics}


def _unique_fields(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs), "duplicate JSON field")
    return result


def compare_decode(directory):
    """Reject the entire comparison if any required repeat fails validation."""
    sources, errors, docs, identities, audits = {}, [], {}, {}, {}
    common = None
    for panel in PANELS:
        for mode in MODES:
            runs = docs[panel, mode] = {}
            for arm in ARMS:
                for rep in REPEATS:
                    tag = f"{mode}_{arm}_{rep}"
                    name = f"paired_{tag}_{panel}.json"
                    try:
                        raw = (Path(directory) / name).read_bytes()
                        sources[name] = hashlib.sha256(raw).hexdigest()
                        doc = json.loads(raw, object_pairs_hook=_unique_fields)
                        meta, rows, audit = _validate(doc, panel, tag)
                        if common is None:
                            common = meta
                        _check(meta == common, "model, sampling or cap changed")
                        _check(audits.setdefault(panel, audit) == audit, "source exclusions changed")
                        reference = identities.setdefault(panel, rows)
                        for i, (left, right) in enumerate(zip(reference, rows)):
                            _check(left == right, f"request {i} identity, cache, output or finish mismatch")
                        runs[arm, rep] = doc
                    except (ValueError, OSError, OverflowError) as exc:
                        errors.append({"file": name, "error": str(exc)})
    if len(identities) == 2:
        if set(audits["disjoint30"]["excluded_overlap_ids"]).intersection(x[0] for x in identities["fresh40"]):
            errors.append({"error": "excluded IDs present in fresh40"})
        for i, label in enumerate(("ID", "rendered hash")):
            overlap = set.intersection(*({row[i] for row in rows} for rows in identities.values()))
            if overlap:
                errors.append({"error": f"shared {label}", "overlap": sorted(overlap)})
    result = {"ok": not errors, "sources_sha256": sources, "errors": errors,
              "source_disjoint_audit": audits.get("disjoint30"), "confirmed": []}
    if errors:
        return result
    model, settings, cap = common
    result.update(model_id=model, sampling_payload=settings, max_tokens=cap,
                  repeats=list(REPEATS), disjoint_rendered_hashes=True,
                  workload={p: [{"id": r[0], "rendered_sha256": r[1], "category": r[2],
                                 "prompt_tokens": r[3], "cached_tokens": r[4], "finish_reason": r[6]}
                                for r in rows] for p, rows in identities.items()},
                  denominators={"decode": "sum(completion_tokens - 1) / sum(decode_s)",
                                "overall_e2e": "completion_tokens / panel wall seconds",
                                "domain_e2e": "completion_tokens / sum(request total_s)",
                                "decode_rounds": "M1 verification rounds or D3 speculative rounds",
                                "tau_verif": "decode_tokens / verif_rounds",
                                "tau_per_decode_round": "decode_tokens / decode_rounds",
                                "ms_per_round": "1000 * decode_s / decode_rounds"})
    result["panels"] = panels = {panel: {} for panel in PANELS}
    for mode in MODES:
        for panel in PANELS:
            panels[panel][mode] = {}
        for domain in ("overall", *DOMAINS):
            for panel in PANELS:
                panels[panel][mode][domain] = _compare(docs[panel, mode], domain)
            for k in METRICS:
                values = {p: panels[p][mode][domain]["metrics"][k] for p in PANELS}
                if all(v["median_ratio"] >= 1.03 for v in values.values()):
                    result["confirmed"].append(dict(mode=mode, domain=domain, metric=k,
                                                   gains_pct={p: v["median_gain_pct"] for p, v in values.items()}))
    return result
