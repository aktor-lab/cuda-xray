"""Audit cold prefill ladders without inferring kernel activation from launch counts."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median


def _positive_int(value):
    return type(value) is int and value > 0


def _read(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("passed") is not True or data.get("failures"):
        raise ValueError(f"{path}: missing or failed source verdict")
    settings = data.get("greedy_payload_settings")
    if (not isinstance(settings, dict) or type(settings.get("temperature")) not in (int, float)
            or settings["temperature"] != 0 or type(settings.get("top_k")) is not int
            or settings["top_k"] != 1):
        raise ValueError(f"{path}: require explicit temperature=0 and top_k=1")
    ladder = data.get("prefill_ladder")
    if not isinstance(ladder, list) or not ladder:
        raise ValueError(f"{path}: expected a nonempty prefill_ladder")
    widths = {}
    for block in ladder:
        if not isinstance(block, dict):
            raise ValueError(f"{path}: invalid ladder block")
        width = block.get("target_tokens")
        trials = block.get("trials")
        if not _positive_int(width) or width in widths or not isinstance(trials, list) or not trials:
            raise ValueError(f"{path}: invalid or repeated width or empty trials")
        widths[width] = trials
    return hashlib.sha256(raw).hexdigest(), settings, widths, data


def _validate(row, width, where):
    if not isinstance(row, dict):
        raise ValueError(f"{where}: invalid trial")
    for field in ("prompt_tokens", "rendered_len", "cold_prefill_tokens", "cache_n"):
        expected = 0 if field == "cache_n" else width
        if type(row.get(field)) is not int or row[field] != expected:
            raise ValueError(f"{where}: expected {field}={expected}, got {row.get(field)!r}")
    if _rendered_hash(row) is None:
        raise ValueError(f"{where}: missing or invalid rendered input hash")
    ids = row.get("token_ids")
    if (not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids)
            or row.get("finish_reason") not in ("stop", "length")):
        raise ValueError(f"{where}: invalid greedy output or finish reason")
    count = row.get("prefill_graph_launches")
    graph = row.get("graph_delta")
    if (not _positive_int(count) or not isinstance(graph, dict)
            or not _positive_int(graph.get("prefill")) or graph["prefill"] != count):
        raise ValueError(f"{where}: missing or inconsistent prefill launches")
    ms = row.get("ttft_ms")
    if type(ms) not in (int, float) or not 0 < ms < math.inf:
        raise ValueError(f"{where}: invalid ttft_ms")


def _rendered_hash(row):
    digest = row.get("rendered_sha256") if isinstance(row, dict) else None
    return digest if isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) else None


def _input_counts(ladder):
    # Include excluded trials so a repeated input never passes by iteration order.
    return Counter(_rendered_hash(row) for rows in ladder.values() for row in rows)


def _width_errors(width, left, right, counts):
    errors = []
    if len(left) != len(right):
        errors.append(f"M{width}: trial counts differ")
    for arm, trials, seen in zip(("baseline", "candidate"), (left, right), counts):
        for i, row in enumerate(trials):
            label = f"M{width} trial {i} {arm}"
            try:
                _validate(row, width, label)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if seen[row["rendered_sha256"]] > 1:
                errors.append(f"{label}: repeated cold input")
    if not errors:
        for i, (x, y) in enumerate(zip(left, right)):
            for key in ("rendered_sha256", "prefill_graph_launches", "token_ids", "finish_reason"):
                if x[key] != y[key]:
                    errors.append(f"M{width} trial {i}: {key} mismatch")
    return errors


_CASES = ("split_cold", "split_warm_same", "long_cached_suffix")


def _count(value, expected):
    return type(value) is int and value == expected


def _scheduler(value):
    if not isinstance(value, dict):
        return False
    counts, times = value.get("executions_delta"), value.get("execution_ms_delta")
    return (isinstance(counts, dict) and bool(counts) and isinstance(times, dict)
            and counts.keys() == times.keys() and all(_positive_int(n) for n in counts.values())
            and all(type(t) in (float, int) and 0 <= t < math.inf for t in times.values())
            and all(value.get("had_" + key) is (key in counts)
                    for key in ("discovery", "timing_refresh")))


def _long_arm(doc, case):
    row = doc.get(case)
    if not isinstance(row, dict):
        return {}, ["missing request"]
    fields = ("prompt_tokens", "cached_tokens", "cache_n", "completion_tokens", "finish_reason",
              "ttft_ms", "total_s", "graph_delta", "scheduler_reason_delta")
    evidence = {k: row.get(k) for k in fields}
    evidence["rendered_sha256"] = _rendered_hash(row)
    errors = []
    for key, value in evidence.items():
        try:
            json.dumps(value, allow_nan=False)
        except ValueError:
            evidence[key] = None
            errors.append(f"nonfinite {key}")
    parity = doc.get("long_cached_parity_vs_ref" if case == "long_cached_suffix" else "split_parity_vs_ref")
    if parity is not None and (not isinstance(parity, dict) or parity.get("exact") is not True):
        errors.append("failed source parity")
    if not _scheduler(row.get("scheduler_reason_delta")):
        errors.append("invalid scheduler evidence")
    ids = row.get("token_ids")
    if (not evidence["rendered_sha256"] or not isinstance(ids, list) or not ids
            or not _count(row.get("completion_tokens"), len(ids))
            or any(type(i) is not int or i < 0 for i in ids)
            or row.get("finish_reason") not in ("stop", "length")
            or row.get("round_identity_ok") is not True):
        errors.append("invalid identity, output or finish")
    ttft, wall, decode = row.get("ttft_ms"), row.get("total_s"), row.get("decode_s")
    if (not all(type(t) in (float, int) and 0 < t < math.inf for t in (ttft, wall, decode))
            or ttft > wall * 1000 or abs(wall - ttft / 1000 - decode) > 0.000106):
        errors.append("inconsistent TTFT or wall time")

    n, cached = row.get("prompt_tokens"), row.get("cache_n")
    if not _positive_int(n) or type(cached) is not int or not 0 <= cached <= n:
        return evidence, errors + ["invalid prompt or cache count"]
    cold = evidence["uncached_tokens"] = n - cached
    usage, timing, metrics = (row.get(k) for k in ("usage", "timings", "metrics_reconcile"))
    if (not all(isinstance(obj, dict) for obj in (usage, timing, metrics))
            or not isinstance(usage.get("prompt_tokens_details"), dict)
            or not _count(usage["prompt_tokens_details"].get("cached_tokens"), cached)
            or not _count(usage.get("prompt_tokens"), n)
            or not _count(row.get("cached_tokens"), cached)
            or not _count(timing.get("cache_n"), cached)
            or not _count(timing.get("prompt_n"), cold)
            or metrics.get("captured") is not True
            or not _count(metrics.get("flare_prefill_tokens_delta"), cold)):
        errors.append("inconsistent cache accounting")

    graph = row.get("graph_delta")
    if not isinstance(graph, dict) or any(type(v) is not int or v < 0 for v in graph.values()):
        return evidence, errors + ["invalid graph counters"]
    launches = graph.get("prefill")
    if case == "split_cold":
        if cached or not _positive_int(launches) or launches < 2:
            errors.append("expected cold split prefill")
    elif case == "split_warm_same":
        if (cold or not graph.get("restore") or not graph.get("resume")
                or not _count(graph.get("prefill", 0), 0)):
            errors.append("expected full restore and resume without prefill")
        elif "prefill" not in graph and not errors:
            launches = 0
            evidence["sparse_prefill_zero"] = True
        replay = doc.get("split_cold_eq_warm")
        original = doc.get("split_cold")
        if (not isinstance(replay, dict) or replay.get("exact") is not True
                or not isinstance(original, dict) or any(original.get(k) != row.get(k) for k in
                   ("rendered_sha256", "prompt_tokens", "token_ids", "finish_reason"))):
            errors.append("cold and warm replay differ")
    else:
        prefix, original = doc.get("rendered_common_prefix_tokens"), doc.get("split_cold")
        evidence["common_prefix_tokens"] = prefix if _positive_int(prefix) else None
        if (doc.get("long_cached_hit_ok") is not True or not _positive_int(prefix)
                or not isinstance(original, dict) or not _positive_int(original.get("prompt_tokens"))
                or not 4096 <= cached <= prefix <= min(n, original["prompt_tokens"])
                or not cold or _rendered_hash(original) in (None, evidence["rendered_sha256"])
                or not graph.get("restore") or not _positive_int(launches)):
            errors.append("invalid long prefix reuse or suffix prefill")
    if "prefill_graph_launches" in row and not _count(row["prefill_graph_launches"], launches):
        errors.append("conflicting prefill counters")
    evidence["prefill_launches"] = launches
    return evidence, errors


def _long_context(left, right):
    cases = {}
    for case in _CASES:
        base, a_errors = _long_arm(left, case)
        cand, b_errors = _long_arm(right, case)
        reasons = [f"baseline: {e}" for e in a_errors] + [f"candidate: {e}" for e in b_errors]
        for field in ("prompt_tokens", "rendered_sha256", "cache_n", "common_prefix_tokens",
                      "finish_reason", "prefill_launches"):
            if base.get(field) != cand.get(field):
                reasons.append(field + " mismatch")
        if base and cand and left[case].get("token_ids") != right[case].get("token_ids"):
            reasons.append("token_ids mismatch")
        entry = cases[case] = {"baseline": base, "candidate": cand, "exclusions": reasons}
        if not reasons:
            a = base["scheduler_reason_delta"]
            b = cand["scheduler_reason_delta"]
            entry["scheduler_counts_equal"] = a["executions_delta"] == b["executions_delta"]
            if a["had_timing_refresh"] != b["had_timing_refresh"]:
                reasons.append("timing refresh mismatch")
        if not reasons:
            for field, name in (("ttft_ms", "ttft"), ("total_s", "wall")):
                entry[name + "_change_pct"] = 100 * (cand[field] / base[field] - 1)
    return {"ok": not any(v["exclusions"] for v in cases.values()),
            "graph_widths_verified": False, "cases": cases}


def compare_prefill(baseline, candidate, *, report_width_errors=False, long_context=False):
    """Match ordered, unique cold trials and recompute both ratios from raw times."""
    a_hash, a_settings, a, left = _read(baseline)
    b_hash, b_settings, b, right = _read(candidate)
    if a_settings != b_settings or a.keys() != b.keys():
        raise ValueError("Sampling settings or ladder widths differ")
    results, excluded = [], []
    counts = _input_counts(a), _input_counts(b)
    for width in sorted(a):
        errors = _width_errors(width, a[width], b[width], counts)
        if errors:
            if not report_width_errors:
                raise ValueError(errors[0])
            excluded.append({"target_tokens": width, "errors": errors})
            continue
        base = median(t["ttft_ms"] for t in a[width])
        cand = median(t["ttft_ms"] for t in b[width])
        results.append({
            "target_tokens": width, "trial_count": len(a[width]),
            "prefill_launches_per_trial": [t["prefill_graph_launches"] for t in a[width]],
            "baseline_median_ttft_ms": base, "candidate_median_ttft_ms": cand,
            "ttft_reduction_pct": 100 * (1 - cand / base),
            "speedup_x": base / cand,
        })
    report = {"ok": not excluded, "baseline_sha256": a_hash, "candidate_sha256": b_hash,
              "kernel_activation_verified": False, "widths": results}
    if excluded:
        report["error"] = excluded[0]["errors"][0]
        report["width_errors"] = excluded
        for arm, ladder in (("baseline", a), ("candidate", b)):
            report[arm + "_rendered_sha256"] = {
                str(width): [_rendered_hash(row) for row in trials] for width, trials in ladder.items()}
    if long_context:
        report["long_context"] = _long_context(left, right)
        report["ok"] = report["ok"] and report["long_context"]["ok"]
    return report
