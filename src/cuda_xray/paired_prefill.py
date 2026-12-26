"""Audit cold prefill ladders without inferring kernel activation from launch counts."""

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
    return hashlib.sha256(raw).hexdigest(), settings, widths


def _validate(row, width, where):
    if not isinstance(row, dict):
        raise ValueError(f"{where}: invalid trial")
    for field in ("prompt_tokens", "rendered_len", "cold_prefill_tokens", "cache_n"):
        expected = 0 if field == "cache_n" else width
        if type(row.get(field)) is not int or row[field] != expected:
            raise ValueError(f"{where}: expected {field}={expected}")
    sha = row.get("rendered_sha256")
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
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


def compare_prefill(baseline, candidate):
    """Match ordered, unique cold trials and recompute both ratios from raw times."""
    a_hash, a_settings, a = _read(baseline)
    b_hash, b_settings, b = _read(candidate)
    if a_settings != b_settings or a.keys() != b.keys():
        raise ValueError("Sampling settings or ladder widths differ")
    results = []
    seen = set()
    for width in sorted(a):
        if len(a[width]) != len(b[width]):
            raise ValueError(f"M{width}: trial counts differ")
        launches = []
        for i, (x, y) in enumerate(zip(a[width], b[width])):
            label = f"M{width} trial {i}"
            _validate(x, width, label + " baseline")
            _validate(y, width, label + " candidate")
            for key in ("rendered_sha256", "prefill_graph_launches", "token_ids", "finish_reason"):
                if x[key] != y[key]:
                    raise ValueError(f"{label}: {key} mismatch")
            if x["rendered_sha256"] in seen:
                raise ValueError(f"{label}: repeated cold input")
            seen.add(x["rendered_sha256"])
            launches.append(x["prefill_graph_launches"])
        base = median(t["ttft_ms"] for t in a[width])
        cand = median(t["ttft_ms"] for t in b[width])
        results.append({
            "target_tokens": width, "trial_count": len(launches),
            "prefill_launches_per_trial": launches,
            "baseline_median_ttft_ms": base, "candidate_median_ttft_ms": cand,
            "ttft_reduction_pct": 100 * (1 - cand / base),
            "speedup_x": base / cand,
        })
    return {"ok": True, "baseline_sha256": a_hash, "candidate_sha256": b_hash,
            "kernel_activation_verified": False, "widths": results}
