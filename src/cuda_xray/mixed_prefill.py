"""Descriptive prefill audit across separate five-domain jobs."""

import hashlib
import json
import math
from pathlib import Path
import re

from .paired_concurrency import _check, _count, _time


def _totals(rows):
    tokens = sum(r["prompt_tokens"] for r in rows)
    cached = sum(r["cache_n"] for r in rows)
    ms = math.fsum(r["prompt_ms"] for r in rows)
    return {"prompt_tokens": tokens, "cached_tokens": cached, "uncached_tokens": tokens - cached,
            "prompt_ms": ms, "uncached_tok_s": (tokens - cached) * 1000 / ms}


def _trace(path, replay, doc, index):
    raw = Path(path).read_bytes()
    trace = json.loads(raw)
    _check(isinstance(trace, dict) and trace.get("exact_prefill_launch_count_match") is True,
           "trace launch check missing or failed")
    for field in ("arm_label", "order_mode"):
        value = trace.get(field)
        _check(isinstance(value, str) and value and value == doc.get(field), f"trace {field} mismatch")
    source = trace.get("replay_json_path")
    _check(isinstance(source, str) and Path(source).name == Path(replay).name, "wrong trace replay")
    records, graphs = trace.get("attributed_requests"), trace.get("all_prefill_graphs_raw")
    _check(isinstance(records, list) and isinstance(graphs, list), "missing trace rows")
    for field in ("total_nsys_prefill_graphs", "expected_prom_prefill_launches"):
        _check(_count(trace.get(field)) and trace[field] == len(graphs), "trace total mismatch")

    # Consume every launch in order, even those outside the measured panel.
    offset, seen, panel = 0, set(), {}
    for rec in records:
        _check(isinstance(rec, dict), "invalid attributed request")
        launches = rec.get("expected_prefill_launches")
        matched, details = rec.get("nsys_prefill_launches_matched"), rec.get("graphs")
        _check(_count(launches) and _count(matched) and launches == matched
               and isinstance(details, list) and len(details) == launches
               and offset + launches <= len(graphs), "incomplete trace coverage")
        widths = []
        for detail in details:
            graph = graphs[offset]
            _check(isinstance(graph, dict) and isinstance(detail, dict) and _count(graph.get("idx"))
                   and graph["idx"] == offset, "invalid raw graph order")
            cid, width = graph.get("correlationId"), graph.get("graph_width")
            _check(_count(cid) and cid not in seen and _count(detail.get("correlationId"))
                   and detail["correlationId"] == cid, "trace correlation mismatch")
            _check(isinstance(width, str) and re.fullmatch("prefill[1-9][0-9]*", width)
                   and detail.get("graph_width") == width, "invalid or inconsistent graph width")
            seen.add(cid)
            widths.append(width)
            offset += 1
        _check(widths == rec.get("actual_prefill_graph_widths"), "trace width sequence mismatch")
        if rec.get("stage") != "five_domain":
            continue
        key = rec.get("id")
        _check(isinstance(key, str) and key in index and key not in panel, "unexpected trace prompt")
        pos, row = index[key]
        _check(_count(rec.get("position_in_panel")) and pos == len(panel) == rec["position_in_panel"]
               and launches == row["graph_delta"]["prefill"], f"{key}: trace order or count mismatch")
        for field in ("prompt_tokens", "cache_n", "prompt_ms", "t_mono_start_s", "eval_domain"):
            _check(field in row and row[field] is not None and type(rec.get(field)) is type(row[field])
                   and rec[field] == row[field], f"{key}: trace {field} mismatch")
        panel[key] = widths
    _check(offset == len(graphs) and panel.keys() == index.keys(), "incomplete trace attribution")
    return panel, {"sha256": hashlib.sha256(raw).hexdigest(), "arm_label": trace["arm_label"],
                   "total_launches": offset, "panel_launches": sum(map(len, panel.values()))}


def _read(path, trace_path):
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    _check(isinstance(doc, dict), "expected a five-domain receipt")
    gate = doc.get("gate_status")
    _check(isinstance(gate, dict) and gate.get("passed") is True and not gate.get("failures"),
           "source gate missing or failed")
    model, cap, greedy = (doc.get(k) for k in ("model", "max_tokens", "greedy_payload_settings"))
    _check(isinstance(model, str) and model and _count(cap, 1), "invalid model or token cap")
    _check(isinstance(greedy, dict) and type(greedy.get("temperature")) in (float, int)
           and greedy["temperature"] == 0 and _count(greedy.get("top_k")) and greedy["top_k"] == 1
           and _time(greedy.get("top_p")) and greedy["top_p"] == 1 and _count(greedy.get("seed")),
           "invalid greedy settings")
    panel = doc.get("five_domain")
    _check(isinstance(panel, dict), "missing five_domain")
    rows, rounds = panel.get("prompts"), panel.get("total_spec_program_rounds")
    _check(isinstance(rows, list) and rows and _count(panel.get("num_prompts"), 1)
           and len(rows) == panel["num_prompts"] and _count(rounds), "invalid panel metadata")
    index = {}
    for position, row in enumerate(rows):
        _check(isinstance(row, dict), "invalid prompt")
        key = row.get("id")
        _check(isinstance(key, str) and key and key not in index, "missing or duplicate prompt ID")
        index[key] = position, row
        sha, domain = row.get("rendered_input_ids_sha256"), row.get("eval_domain")
        _check(isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha)
               and isinstance(domain, str) and domain and row.get("shared_prompt_match_ok") is True,
               f"{key}: invalid input identity")
        n, cached, ms = row.get("prompt_tokens"), row.get("cache_n"), row.get("prompt_ms")
        timing, graph = row.get("timings"), row.get("graph_delta")
        _check(_count(n, 1) and _count(cached) and cached <= n and _time(ms)
               and isinstance(timing, dict) and _time(timing.get("prompt_ms"))
               and abs(timing["prompt_ms"] - ms) <= 0.005001, f"{key}: invalid prompt timing or counts")
        for record, field, expected in ((row, "rendered_input_ids_len", n), (row, "cached_tokens", cached),
                                        (timing, "cache_n", cached), (timing, "prompt_n", n - cached)):
            _check(_count(record.get(field)) and record[field] == expected, f"{key}: inconsistent {field}")
        _check(isinstance(graph, dict) and _count(graph.get("prefill"), int(n > cached)),
               f"{key}: invalid prefill launch count")
        ids = row.get("token_ids")
        _check(isinstance(ids, list) and 0 < len(ids) <= cap and all(_count(i) for i in ids)
               and _count(row.get("completion_tokens")) and len(ids) == row["completion_tokens"]
               and row.get("finish_reason") in ("stop", "length"), f"{key}: invalid completion")
    reported = panel.get("agg_prefill_tok_s")
    _check(_time(reported) and abs(_totals(rows)["uncached_tok_s"] - reported) <= 0.005001,
           "reported aggregate differs from summed uncached tokens / summed prompt time")
    trace = _trace(trace_path, path, doc, index) if trace_path is not None else (None, None)
    return (model, cap, greedy, rounds > 0), index, hashlib.sha256(raw).hexdigest(), trace


def _summary(pairs):
    a, b = (_totals([pair[i] for pair in pairs]) for i in (0, 1))
    return {"count": len(pairs), "baseline": a, "candidate": b,
            "delta_ms": b["prompt_ms"] - a["prompt_ms"]}


def compare_mixed_prefill(baseline, candidate, *, baseline_trace=None, candidate_trace=None):
    """Report every request. Only compare rates within cache and launch matched groups."""
    _check((baseline_trace is None) == (candidate_trace is None), "provide both trace files together")
    meta, left, sha, (lw, lt) = _read(baseline, baseline_trace)
    other, right, digest, (rw, rt) = _read(candidate, candidate_trace)
    if lt:
        _check(lt["arm_label"] != rt["arm_label"], "duplicate trace arm")
    _check(meta == other and left.keys() == right.keys(), "different settings, decode modes or prompt IDs")
    groups, rows = {}, []
    for key, (i, a) in left.items():
        j, b = right[key]
        for field in ("eval_domain", "rendered_input_ids_sha256", "prompt_tokens", "token_ids", "finish_reason"):
            _check(a[field] == b[field], f"{key}: {field} mismatch")
        cache = "cold" if not a["cache_n"] else "cached"
        reasons = []
        if a["cache_n"] != b["cache_n"]:
            cache = "cache_mismatch"
            reasons.append(cache)
        launches = [r["graph_delta"]["prefill"] for r in (a, b)]
        if launches[0] != launches[1]:
            reasons.append("launch_mismatch")
        group = cache + ("_matched_launches" if launches[0] == launches[1] else "_changed_launches")
        evidence = {}
        if lt:
            same = lw[key] == rw[key]
            evidence = {"width_sequences": [lw[key], rw[key]], "width_sequence_match": same}
            if not same:
                reasons.append("width_sequence_mismatch")
            if launches[0] == launches[1]:
                group = cache + ("_matched_widths" if same else "_changed_widths")
        groups.setdefault(group, []).append((a, b))
        rows.append({**evidence, "id": key, "domain": a["eval_domain"], "positions": [i, j], "cohort": group,
                     "exclusions": reasons, "prompt_tokens": a["prompt_tokens"], "launches": launches,
                     "cached_tokens": [a["cache_n"], b["cache_n"]],
                     "prompt_ms": [a["prompt_ms"], b["prompt_ms"]], "delta_ms": b["prompt_ms"] - a["prompt_ms"]})
    cohorts = {name: _summary(pairs) for name, pairs in groups.items()}
    for name, cohort in cohorts.items():
        base, cand = cohort["baseline"], cohort["candidate"]
        if name in ("cold_matched_launches", "cached_matched_launches",
                    "cold_matched_widths", "cached_matched_widths") and base["uncached_tok_s"]:
            cohort["rate_change_pct"] = 100 * (cand["uncached_tok_s"] / base["uncached_tok_s"] - 1)
    for row in rows:
        cohort = cohorts[row["cohort"]]
        base, cand = cohort["baseline"], cohort["candidate"]
        row["cohort_time_share_pct"] = [100 * t / side["prompt_ms"]
                                        for t, side in zip(row["prompt_ms"], (base, cand))]
        row["cohort_time_change_pp"] = 100 * row["delta_ms"] / base["prompt_ms"]
    scope = {"scope": "profiled_diagnostic_only", "traces": [lt, rt]} if lt else {"scope": "descriptive_only"}
    return {**scope, "model": meta[0], "speculative": meta[3],
            "baseline_sha256": sha, "candidate_sha256": digest, "sampling": meta[2],
            "excluded_from_rate_comparison": [r["id"] for r in rows if r["exclusions"]],
            "same_order": list(left) == list(right), "exact_requests": len(rows),
            "all_rows": _summary([pair for pairs in groups.values() for pair in pairs]),
            "cohorts": cohorts, "rows": rows}
