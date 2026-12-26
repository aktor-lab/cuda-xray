"""Offline wall throughput audit for matched cold and warm request waves."""

import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _count(n, minimum=0):
    return type(n) is int and n >= minimum


def _time(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _launch_count(cell):
    # Sparse counters omit zero values. Absence cannot establish equal schedules.
    delta = cell.get("prom_delta")
    graphs = delta.get("graphs") if isinstance(delta, dict) else None
    count = graphs.get("prefill") if isinstance(graphs, dict) else None
    if count is None:
        return None, "missing"
    if not _count(count, int(cell["total_uncached_prompt_tokens"] > 0)):
        return None, "invalid"
    return count, "reported"


def _launch_summary(pairs):
    selected = [p for p in pairs if not p["launch_match_exclusions"]]
    result = {"matched_pairs": len(selected), "excluded_pairs": len(pairs) - len(selected),
              "repeats": [p["repeat"] for p in selected]}
    if selected:
        result["median_paired_gain_pct"] = 100 * (median(p["speedup_x"] for p in selected) - 1)
        for arm in ("baseline", "candidate"):
            tokens = sum(p[arm]["completion_tokens"] for p in selected)
            wall = math.fsum(p[arm]["wall_s"] for p in selected)
            result[arm] = {"completion_tokens": tokens, "wall_s": wall, "wall_e2e_tok_s": tokens / wall}
    return result


def _cell(cell, mode, n, pool, limit):
    _check(isinstance(cell, dict) and _count(cell.get("concurrency"), 1)
           and cell["concurrency"] == n, "invalid concurrency")
    items = cell.get("items")
    wall = cell.get("wall_s")
    _check(isinstance(items, list) and len(items) == n and _time(wall), "invalid wave or wall_s")
    by_slot = {}
    for row in items:
        _check(isinstance(row, dict), "invalid request")
        slot = row.get("idx")
        _check(_count(slot) and slot < n and slot not in by_slot, "invalid or duplicate slot")
        by_slot[slot] = row
        key = row.get("id")
        _check(isinstance(key, str) and key and (pool is None or pool[slot] == key), "invalid request ID")
        digest = row.get("rendered_input_sha256")
        _check(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest), "invalid input hash")
        prompt = row.get("prompt_tokens")
        cached = row.get("cached_prompt_tokens")
        cold = row.get("uncached_prompt_tokens")
        _check(_count(prompt, 1) and _count(cached) and _count(cold) and cached + cold == prompt,
               "inconsistent prompt accounting")
        _check(mode != "cold" or cached == 0, "cache hit in cold wave")
        ids = row.get("token_ids")
        ct = row.get("completion_tokens")
        _check(_count(ct, 1) and (limit is None or ct <= limit) and isinstance(ids, list)
               and len(ids) == ct and all(_count(i) for i in ids), "invalid completion")
        encoded = ",".join(map(str, ids)).encode("ascii")
        _check(row.get("sha_ids") == hashlib.sha256(encoded).hexdigest(), "output hash mismatch")
        _check(row.get("finish_reason") in ("length", "stop"), "invalid finish reason")
        first, decode = row.get("ttft_s"), row.get("decode_s")
        _check(_time(first) and (_time(decode) or (ct == 1 and type(decode) in (float, int) and decode == 0))
               and first + decode <= wall + 1e-6, "invalid request timing or wall shorter than request")
    for field in ("prompt_tokens", "cached_prompt_tokens", "uncached_prompt_tokens", "completion_tokens"):
        total = cell.get("total_" + field)
        _check(_count(total) and total == sum(r[field] for r in items), "bad total_" + field)
    cached = cell["total_cached_prompt_tokens"]
    _check(mode != "warm" or cached > 0, "warm wave has no cache hits")
    rate = cell["total_completion_tokens"] / wall
    reported = cell.get("wall_e2e_tok_s")
    _check(_time(reported) and math.isclose(rate, reported, rel_tol=1e-8), "wall throughput mismatch")
    state = "cold" if not cached else ("partially_warm" if cell["total_uncached_prompt_tokens"] else "fully_warm")
    launches, status = _launch_count(cell)
    return by_slot, {"prefill_launches": launches, "prefill_launch_status": status,
                     "cache_state": state, "wall_s": wall, "wall_e2e_tok_s": rate, "cached_tokens": cached,
                     "uncached_tokens": cell["total_uncached_prompt_tokens"],
                     "completion_tokens": cell["total_completion_tokens"]}


def _pins(path):
    raw = Path(path).read_bytes()
    entries = json.loads(raw)
    _check(isinstance(entries, list) and entries, "expected a nonempty receipt pin list")
    pins = {}
    for entry in entries:
        _check(isinstance(entry, dict) and set(entry) == {"tag", "sha256", "core_sha256"},
               "expected tag, sha256 and core_sha256 in each pin")
        for field in ("sha256", "core_sha256"):
            value = entry[field]
            _check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
                   and value != "0" * 64, f"invalid {field}")
        tag = entry["tag"]
        _check(isinstance(tag, str) and tag not in pins, "duplicate or invalid receipt tag")
        pins[tag] = entry["sha256"]
    _check(len(set(pins.values())) == len(pins), "duplicate receipt digest")
    cores = {entry["core_sha256"] for entry in entries}
    _check(len(cores) == 1, "different core hashes")
    return pins, {"core_sha256": cores.pop(), "operator_manifest_sha256": hashlib.sha256(raw).hexdigest(),
                  "baseline_policy": "m1", "candidate_policy": "d3"}


def _mode_stats(cell, stats, policy):
    delta = cell.get("prom_delta")
    graphs = delta.get("graphs") if isinstance(delta, dict) else None
    _check(isinstance(graphs, dict) and _count(graphs.get("speculative"))
           and _count(graphs.get("decode")), "missing or invalid mode counters")
    spec = graphs["speculative"]
    _check((spec == 0 and graphs["decode"] > 0) if policy == "m1" else spec > 0,
           "graph counters contradict decode mode")
    rounds = cell.get("round_stats")
    _check(isinstance(rounds, dict) and _count(rounds.get("spec_rounds"))
           and rounds["spec_rounds"] == spec, "inconsistent speculative rounds")
    launches = stats["prefill_launches"]
    _check(launches is not None and _count(cell.get("prefill_graph_launches"))
           and cell["prefill_graph_launches"] == launches, "inconsistent prefill launches")
    p50 = median(row["ttft_s"] for row in cell["items"]) * 1000
    _check(_time(cell.get("p50_ttft_ms")) and math.isclose(cell["p50_ttft_ms"], p50, abs_tol=0.005),
           "incorrect p50 TTFT")
    stats.update(p50_ttft_ms=p50, speculative_launches=spec, decode_launches=graphs["decode"])


def _read(path, *, expected_policy=None, pins=None, core=None):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    _check(isinstance(data, dict) and data.get("passed", True) is True and not data.get("failures"),
           "invalid or failed source")
    sampling = data.get("sampling_payload")
    _check(isinstance(sampling, dict) and type(sampling.get("temperature")) in (float, int)
           and sampling["temperature"] == 0 and _count(sampling.get("top_k")) and sampling["top_k"] == 1
           and _time(sampling.get("top_p")) and sampling["top_p"] == 1 and _count(sampling.get("seed")),
           "expected explicit greedy sampling")
    tag = data.get("tag")
    match = re.fullmatch(r"(.+)_(ctrl|cand)_(r[0-9]+)", tag) if isinstance(tag, str) else None
    _check(match, "expected <policy>_ctrl_rN or <policy>_cand_rN tag")
    policy, arm, repeat = match.groups()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_policy:
        _check(policy == expected_policy and arm == "cand", "expected M1 then D3 candidate tags")
        _check(pins.pop(tag, None) == sha, "missing or mismatched receipt pin")
        _check(data.get("core_sha256", core) == core, "conflicting embedded core hash")
    model = data.get("model_id")
    _check(isinstance(model, str) and model, "missing model")
    suite = data.get("suite")
    meta = (suite, model, sampling, "m1_vs_d3" if expected_policy else policy)
    cells = {}
    if suite == "pl02_matched_warm_c32_16x2":
        _check(data.get("unique_primed_prefixes") == 16 and _time(data.get("prime_wall_s")),
               "invalid shared prefix setup")
        rows, stats = _cell(data, "warm", 32, None, None)
        _check(len({r["id"] for r in rows.values()}) == 16, "expected 16 distinct prefixes")
        for idx in range(16):
            for field in ("id", "rendered_input_sha256"):
                _check(rows[idx][field] == rows[idx + 16][field], "shared prefix identity mismatch")
        cells["warm_c32_16x2"] = rows, stats
    else:
        _check(suite == "pl02_matched_conc", "unsupported concurrency suite")
        pool, levels, limit = data.get("pool_ids"), data.get("levels"), data.get("max_tokens")
        _check(isinstance(levels, list) and levels and all(_count(n, 1) for n in levels)
               and len(set(levels)) == len(levels) and _count(limit, 1), "invalid levels or token cap")
        _check(isinstance(pool, list) and len(pool) >= max(levels)
               and all(isinstance(k, str) and k for k in pool) and len(set(pool)) == len(pool),
               "invalid request pool")
        modes = data.get("modes")
        _check(isinstance(modes, dict) and set(modes) == {"cold", "warm"}, "expected cold and warm modes")
        meta += (pool, levels, limit)
        for mode in ("cold", "warm"):
            block = modes[mode]
            _check(isinstance(block, dict) and block.get("cache_mode") == mode, "wrong cache mode")
            info = block.get("prime_info")
            seed = mode + "_seed"
            _check(isinstance(info, dict) and isinstance(data.get(seed), str) and data[seed]
                   and info.get(seed) == data[seed], "missing or inconsistent cache seed")
            if mode == "warm":
                _check(_count(info.get("primed_count")) and info["primed_count"] == len(pool)
                       and _time(info.get("prime_wall_s")), "invalid warm priming")
            else:
                _check(info.get("unique_system_prefix_per_request") is True, "missing cold isolation")
            results = block.get("results")
            _check(isinstance(results, dict) and set(results) == {f"c{n}" for n in levels},
                   "missing or extra concurrency level")
            for n in levels:
                cell = results[f"c{n}"]
                _check(isinstance(cell, dict) and cell.get("cache_mode") == mode, "wrong wave mode")
                cells[f"{mode}_c{n}"] = _cell(cell, mode, n, pool, limit)
    seeds = (data.get("cold_seed"), data.get("warm_seed"))
    if expected_policy:
        _check(suite == "pl02_matched_conc", "expected matched cold and warm waves")
        for mode, block in modes.items():
            for level, cell in block["results"].items():
                _mode_stats(cell, cells[f"{mode}_{level}"][1], policy)
    return meta, arm, repeat, seeds, cells, sha


def compare_concurrency(baselines, candidates, *, require_matched_launches=False, same_core_m1_vs_d3=None):
    """Exclude cache mismatches from ratios. Reject any identity or timing failure."""
    _check(baselines and len(baselines) == len(candidates), "expected equal nonempty arm lists")
    series, sources = {}, {}
    cross = same_core_m1_vs_d3 is not None
    pins, evidence = _pins(same_core_m1_vs_d3) if cross else (None, {})
    common = None
    excluded = 0
    options = {"pins": pins, "core": evidence["core_sha256"]} if cross else {}
    for base, cand in zip(baselines, candidates):
        meta, arm, rep, seeds, left, sha = _read(base, expected_policy="m1" if cross else None, **options)
        other, role, repeat, other_seeds, right, digest = _read(cand, expected_policy="d3" if cross else None, **options)
        expected = ("cand", "cand") if cross else ("ctrl", "cand")
        _check((arm, role) == expected and rep == repeat and rep not in sources,
               "mislabeled arms, unmatched or repeated run")
        _check(meta == other and seeds == other_seeds and (common is None or common == meta),
               "incompatible suite, policy, model, sampling, seeds or workload")
        common = meta
        sources[rep] = {"baseline_sha256": sha, "candidate_sha256": digest}
        for name, (a, x) in left.items():
            b, y = right[name]
            mismatches = []
            for slot, row in a.items():
                for field in ("id", "rendered_input_sha256", "prompt_tokens", "token_ids", "finish_reason"):
                    _check(row[field] == b[slot][field], f"{rep} {name} slot {slot}: {field} mismatch")
                if row["cached_prompt_tokens"] != b[slot]["cached_prompt_tokens"]:
                    mismatches.append(slot)
            reasons = ["cache_mismatch"] if mismatches else []
            counts = (x["prefill_launches"], y["prefill_launches"])
            if None in counts:
                launch_match = None
                for arm_name, stats in (("baseline", x), ("candidate", y)):
                    if stats["prefill_launches"] is None:
                        reasons.append(f"{arm_name}_{stats['prefill_launch_status']}_launches")
            else:
                launch_match = counts[0] == counts[1]
                if not launch_match:
                    reasons.append("launch_mismatch")
            pair = {"prefill_launch_match": launch_match, "launch_match_exclusions": reasons,
                    "repeat": rep, "baseline": x, "candidate": y, "cache_mismatch_slots": mismatches,
                    "exact_requests": len(a)}
            if mismatches:
                excluded += 1
            else:
                pair["speedup_x"] = y["wall_e2e_tok_s"] / x["wall_e2e_tok_s"]
            series.setdefault(name, []).append(pair)
    _check(not pins, "unused receipt pins")
    waves = {}
    for name, pairs in series.items():
        ratios = [p["speedup_x"] for p in pairs if "speedup_x" in p]
        waves[name] = {"pairs": pairs, "matched_pairs": len(ratios),
                       "launch_matched": _launch_summary(pairs)}
        if len(ratios) == len(pairs):
            waves[name]["median_paired_gain_pct"] = 100 * (median(ratios) - 1)
    rejected = sum(w["launch_matched"]["excluded_pairs"] for w in waves.values())
    return {"ok": excluded == 0 and (not require_matched_launches or rejected == 0),
            "require_matched_launches": require_matched_launches, "launch_match_excluded_pairs": rejected,
            "excluded_pairs": excluded, "suite": common[0],
            "policy": common[3], **evidence, "sources": sources, "waves": waves}
