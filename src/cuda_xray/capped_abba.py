"""Pinned ABBA comparisons from nested raw c1 receipts and panel declarations."""

import hashlib
import math
from pathlib import Path
import re
from statistics import median

from .capped_decode import _parse, _read, _runtime
from .paired_concurrency import _check, _count, _time
from .paired_decode import CATEGORY, COUNTERS, DOMAINS, MODES, _close, _identity, _stats

PANELS = ("panel1_fresh5", "panel2_disjoint5")
SLOTS = ("a1", "b1", "b2", "a2")
GREEDY = dict(temperature=0, top_p=1, top_k=1, seed=0)


def _greedy(doc):
    payload = doc["sampling_payload"]
    _check(payload == GREEDY and not any(isinstance(v, bool) for v in payload.values())
           and type(payload["top_k"]) is type(payload["seed"]) is int
           and doc["max_tokens"] == 128 and doc.get("passed", True) is True
           and not doc.get("error") and not doc.get("failures"), "sampling, cap or verdict")


def _declaration(plan):
    _greedy(plan)
    info = plan["panel_matching_summary"]
    audit = info["source_disjoint30_audit"]
    _check(plan["speculative_logprobs_requests"] == 0 and info["disjoint_ids"] is True
           and info["disjoint_rendered_hashes"] is True and info["disjoint_from_smoke3"] is True
           and audit["n_items"] == 30 and audit["id_overlap_with_fresh40"] == 0
           and audit["text_sha256_overlap_with_fresh40"] == 0, "source overlap or workload")
    entries = [plan["warmup_prompt"]]
    for i, name in enumerate(PANELS):
        rows = plan[name]
        _check(len(rows) == info["prompts_per_panel"] == info["domains_each"] == 5
               and {x["locked_domain"] for x in rows} == set(DOMAINS)
               and all(x["source_panel"] == ("fresh40", "disjoint30")[i] for x in rows)
               and sum(x["expected_prompt_tokens"] for x in rows) == info[f"panel{i+1}_total_prompt_tokens"],
               "wrong panel composition")
        entries.extend(rows)
    ids = {x["id"] for x in entries}
    excluded = audit["excluded_overlap_ids"]
    _check(all(isinstance(x["id"], str) and x["id"] and re.fullmatch("[0-9a-f]{64}", x["rendered_input_sha256"])
               for x in entries), "invalid reference identity")
    _check(len(ids) == len({x["rendered_input_sha256"] for x in entries}) == 11
           and isinstance(excluded, list) and len(set(excluded)) == len(excluded)
           and not ids.intersection(excluded), "overlapping IDs, rendered inputs or exclusions")
    return entries[1:]


def _boot(doc, slot, spec, mode, pins):
    arm = "ctrl" if slot.startswith("a") else "cand"
    label = mode + "_" + slot
    _check(doc["label"] == spec["slot"] == label and doc["slot_meta"] == spec
           and spec["pair"] == ("AB" if slot.endswith("1") else "BA") and spec["arm"] == arm
           and spec["mtp_draft_tokens"] == doc["mtp_draft_tokens"]
           and doc["flare_binary_sha256"] == pins["flare_binary_sha256"]
           and doc.get("passed", True) is True and not doc.get("error") and not doc.get("failures"),
           "slot, runtime or run verdict")
    result = _runtime(doc, mode, pins[arm+"_core_sha256"])
    ready = doc["loading_receipt"]["ready"]
    model, = doc["models_payload"]["data"]
    _check(ready["status_code"] == doc["health_generate_status"] == 200 and ready["body"]["status"] == "ok"
           and _close(doc["ready_s"], ready["elapsed_s"]) and model["id"] == doc["workload"]["model_id"] == "Hy4.1-Flash"
           and model["max_model_len"] == 1048576 and _count(model["created"], 1), "health or model")
    for field in ("kv_metrics_ready", "kv_metrics_end"):
        kv = doc[field]
        _check(kv["flare_total_kv_tokens"] == kv["flare_device_kv_pages"] * kv["flare_kv_page_tokens"]
               == 1048576 and kv["flare_host_kv_pages"] == kv["flare_device_kv_pages_demoted_total"] == 0,
               "KV capacity or spill")
    result.update(created=model["created"], health_generate_status=doc["health_generate_status"])
    return result


def _priming(work, plan, entries):
    warm = work["priming"]["neutral_warmup"]
    prime = work["priming"]["prefix_prime_10"]
    _check(warm["id"] == plan["warmup_prompt"]["id"] and warm["completion_tokens"] == 16
           and len(prime) == 10, "priming sequence")
    for row, ref in zip(prime, entries):
        _check(row["id"] == ref["id"] and row["prompt_tokens"] == ref["expected_prompt_tokens"]
               and _count(row["cached_prompt_tokens"]) and _count(row["uncached_prompt_tokens"])
               and row["cached_prompt_tokens"] + row["uncached_prompt_tokens"] == row["prompt_tokens"]
               and _count(row["prefill_graph_launches"]), "invalid priming row")
    return prime


def _panel(doc, refs, name, label, mode):
    _greedy(doc)
    rows, summary = doc["items"], doc["summary"]
    _check(doc["slot"] == label and doc["panel"] == name and len(rows) == summary["n_items"] == 5
           and summary["exact_parity_vs_stage_b"] is True, "panel or parity")
    requests = []
    for r, ref in zip(rows, refs):
        identity = _identity(dict(r, domain=r["locked_domain"]), "disjoint30", mode, 128)
        k, sha, category, pt, cached, ids, finish = identity
        _check((k, sha, category, pt, ids, finish, r["sha_ids"], CATEGORY[category]) ==
               tuple(ref[f] for f in ("id", "rendered_input_sha256", "category", "expected_prompt_tokens",
                                      "stage_b_ref_token_ids_128", "expected_finish_at_128",
                                      "stage_b_ref_sha_128", "locked_domain")), f"{k}: reference mismatch")
        _check(len(ids) == 128 and finish == "length" and all(_count(i) for i in ref["stage_b_ref_token_ids_128"]),
               "invalid locked completion")
        prefill = r["prefill_graph_launches"]
        graphs = r["graph_delta"]
        rs = r["round_stats"]
        _check(_count(prefill, int(cached < pt)) and graphs.get("prefill", 0) == prefill
               and graphs.get("speculative", 0) == rs["spec_rounds"]
               and graphs.get("decode", 0) == (rs["verif_rounds"] if mode == "m1" else 0),
               f"{k}: launch mismatch")
        _check(_count(rs["spec_offered"]) and rs["accepted_drafts"] <= rs["spec_offered"]
               <= 3 * rs["spec_rounds"] and (_time(rs["spec_gpu_ms"]) if mode == "d3"
                                            else rs["spec_gpu_ms"] == 0), "draft or GPU counters")
        sched = r["scheduler_reason_delta"]
        refresh = sched["executions_delta"].get("timing_refresh", 0)
        _check(_count(refresh) and sched["had_timing_refresh"] is (refresh > 0), "scheduler counters")
        requests.append(dict(id=k, domain=CATEGORY[category], rendered_sha256=sha, cached=cached, uncached=pt-cached, launches=prefill,
                             timing_refresh=refresh, discovery=sched["had_discovery"]))
    stats = _stats(rows, summary["total_wall_s"])
    for key in COUNTERS:
        _check(all(_count(obj[key]) and obj[key] == stats[key] for obj in (summary, doc["round_stats"])),
               f"inconsistent {key}")
    for key in ("prompt_tokens", "cached_prompt_tokens", "uncached_prompt_tokens", "completion_tokens"):
        _check(summary["total_"+key] == sum(r[key] for r in rows), key)
    launches = sum(x["launches"] for x in requests)
    _check(summary["graph_delta"] == doc["graph_delta"] and doc["graph_delta"].get("prefill", 0) == launches
           and summary["zero_prefill_launches"] is (launches == 0)
           and summary["all_fully_cached"] is (summary["total_uncached_prompt_tokens"] == 0)
           and summary["total_decode_tokens"] == stats["decode_tokens"]
           and summary["decode_rounds"] == stats["decode_rounds"], "panel totals")
    for key, field in (("total_decode_s", "decode_s"), ("decode_tok_s", "decode_tok_s"),
                       ("wall_e2e_tok_s", "e2e_tok_s"), ("ms_per_round", "ms_per_round"),
                       ("tau_spec", "tau_per_decode_round"), ("tau_verif", "tau_verif")):
        _check(_close(summary[key], stats[field]), key)
    sched = doc["scheduler_reason_delta"]
    refresh = sum(x["timing_refresh"] for x in requests)
    _check(sched == summary["scheduler_reason_delta"] and sched["had_timing_refresh"] is (refresh > 0)
           and sched["executions_delta"].get("timing_refresh", 0) == refresh, "panel scheduler totals")
    _check(doc["round_stats"]["spec_offered"] == sum(r["round_stats"]["spec_offered"] for r in rows),
           "panel draft total")
    gpu = math.fsum(r["round_stats"]["spec_gpu_ms"] for r in rows)
    _check(all(math.isclose(x["spec_gpu_ms"], gpu) for x in (summary, doc["round_stats"])), "GPU totals")
    for key, rounds in (("ms_per_round_gpu_spec", "spec_rounds"), ("ms_per_round_gpu_verif", "verif_rounds")):
        if mode == "d3":
            _check(_close(summary[key], gpu/stats[rounds]), key)
        else:
            _check(gpu == 0 and summary[key] is None, key)
    stats.update(requests_detail=requests, spec_gpu_ms=gpu, prefill_launches=launches,
                 total_cached_prompt_tokens=summary["total_cached_prompt_tokens"],
                 total_uncached_prompt_tokens=summary["total_uncached_prompt_tokens"],
                 fully_cached=summary["all_fully_cached"])
    return stats


def _compare(slots):
    pairs = {}
    for pair, a, b in (("AB", "a1", "b1"), ("BA", "a2", "b2")):
        left, right = slots[a], slots[b]
        for x, y in zip(left["requests_detail"], right["requests_detail"]):
            _check(all(x[k] == y[k] for k in ("id", "cached", "uncached", "launches")),
                   f"{pair} cache or launch mismatch at {x['id']}")
        pairs[pair] = {k: 100*(right[k]/left[k]-1) for k in ("decode_tok_s", "e2e_tok_s")}
    return dict(paired_gain_pct=pairs, median_gain_pct={
        k: median([pairs["AB"][k], pairs["BA"][k]]) for k in pairs["AB"]})


def compare_abba(directory, manifest):
    result = dict(ok=False, sources_sha256={}, telemetry={}, panels={}, errors=[],
                  denominators=dict(decode="sum(completion_tokens - 1) / sum(decode_s)",
                                    e2e="sum(completion_tokens) / measured panel wall seconds",
                                    tau_verif="decode_tokens / verification rounds",
                                    tau_per_decode_round="decode_tokens / decode rounds",
                                    ms_per_round="1000 * decode_s / decode rounds",
                                    decode_rounds="M1 verification rounds or D3 speculative rounds"))
    try:
        raw = Path(manifest).read_bytes()
        result["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        pins = _parse(raw)
        fields = {"ctrl_core_sha256", "cand_core_sha256", "flare_binary_sha256"}
        _check(set(pins) == fields | {"sha256"} and all(re.fullmatch("[a-f0-9]{64}", pins[f]) for f in fields)
               and pins["ctrl_core_sha256"] != pins["cand_core_sha256"], "invalid pins")
        result["runtime_pins"] = {k: pins[k] for k in sorted(fields)}

        def read(name):
            return _read(Path(directory), name, pins["sha256"], result["sources_sha256"])

        plan = read("predeclared_panels.json")
        result["source_audit"] = plan["panel_matching_summary"]
        entries = _declaration(plan)
        prime = None
        for mode in MODES:
            schedule = plan["abba_schedule"][mode+"_slots"]
            _check(len(schedule) == 4, "incomplete ABBA schedule")
            panels = result["panels"][mode] = {name: {} for name in PANELS}
            last = 0
            for slot, spec in zip(SLOTS, schedule):
                label = mode+"_"+slot
                try:
                    doc = read("paired_"+label+".json")
                    boot = _boot(doc, slot, spec, mode, pins)
                    result["telemetry"][label] = boot
                    _check(boot["created"] > last, "ABBA boot order")
                    last = boot["created"]
                    work = doc["workload"]
                    current = _priming(work, plan, entries)
                    if prime is None:
                        prime = current
                    _check(prime == current, "priming differs")
                    for name in PANELS:
                        panels[name][slot] = _panel(work[name], plan[name], name, label, mode)
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{label}: {exc}") from exc
        _check(result["sources_sha256"] == pins["sha256"], "unused source pins")
        result["excluded_from_timing"] = dict(warmup=plan["warmup_prompt"]["id"],
                                              priming=[x["id"] for x in prime])
        result["comparisons"] = {mode: {p: _compare(result["panels"][mode][p]) for p in PANELS}
                                 for mode in MODES}
        result["ok"] = True
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, AttributeError) as exc:
        result["errors"].append(str(exc))
    return result
