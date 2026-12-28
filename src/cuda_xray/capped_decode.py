"""Audit one capped decode pass per panel, with pinned run telemetry."""

import hashlib
import json
from pathlib import Path
import re

from .paired_concurrency import _check, _count, _time
from .paired_decode import CATEGORY, DOMAINS, MODES, _stats, _unique_fields, _validate


# Receipt stem, tag prefix, job summary stem, telemetry key.
BUILDS = {
    "stage_b": ("qual", "qual_stage_b_prod", "qual_job_extended", "sweep_telemetry"),
    "p3": ("p3", "p3_all41_30g", "p3_job2", "serve_telemetry"),
}
PANELS = {"fresh40_256": ("fresh40", 256), "disjoint30": ("disjoint30", 128)}


def _invalid(value):
    raise ValueError(f"invalid JSON number {value}")


def _parse(raw):
    return json.loads(raw, object_pairs_hook=_unique_fields, parse_constant=_invalid)


def _read(directory, name, pins, sources):
    path = directory / name
    _check(path.is_file() and not path.is_symlink(), f"missing regular file {name}")
    raw = path.read_bytes()
    sources[name] = hashlib.sha256(raw).hexdigest()
    _check(sources[name] == pins[name], f"SHA256 mismatch for {name}")
    return _parse(raw)


def _telemetry(job, key, mode, core):
    t = job[key]
    _check(job["mode"] == mode and job["same_core_all_exact"] is True
           and job["within_vram_ceiling"] is True and not job.get("failures")
           and not job.get("error") and job.get("passed", True) is True, "failed run or mode")
    return _runtime(t, mode, core)


def _runtime(t, mode, core):
    _check(t["core_sha256"] == core and t["memory_limit"] == "30G"
           and t["kv_cache_limit"] == 1048576 and t["kv_cache_extend"] == "off"
           and t["mtp_draft_tokens"] == (3 if mode == "d3" else 0)
           and t.get("nsys_instrumented", False) is False
           and _count(t["clean_exit_rc"]) and t["clean_exit_rc"] == 0, "core or serving configuration")
    vram = t["vram_telemetry_mib"]
    peak = vram["peak_physical_vram_mib"]
    _check(vram["vram_ceiling_mib"] == 32607 and vram["within_vram_ceiling"] is True
           and _time(peak) and peak <= 32607, "VRAM cap")
    host = t["host_memory_telemetry"]
    paging = host["vmstat_delta"]
    _check(all(_count(paging[k]) for k in ("pswpin", "pswpout"))
           and _count(host["peak_vm_swap_bytes"]), "paging counters")
    return dict(core_sha256=core, peak_mib=peak, vmstat_delta=paging,
                peak_vm_swap_bytes=host["peak_vm_swap_bytes"])


def _launches(doc):
    counts = []
    for r in doc["items"]:
        explicit = r.get("prefill_graph_launches")
        graph = r.get("graph_delta", {}).get("prefill")
        minimum = int(r["uncached_prompt_tokens"] > 0)
        if explicit is None and graph is None:
            counts.append(None)
        else:
            _check(_count(explicit, minimum) and _count(graph, minimum) and explicit == graph,
                   f"invalid launch counters for {r['id']}")
            counts.append(graph)
    total = doc.get("graph_delta", {}).get("prefill")
    _check(total == doc["summary"].get("graph_delta", {}).get("prefill"), "run launch total mismatch")
    if None not in counts:
        _check(_count(total) and total == sum(counts), "launch total mismatch")
    return counts


def _rates(a, b, with_e2e):
    left, right = _stats(a), _stats(b)
    result = dict(baseline=left, candidate=right,
                  decode_gain_pct=100*(right["decode_tok_s"]/left["decode_tok_s"]-1))
    if with_e2e:
        result["e2e_gain_pct"] = 100*(right["e2e_tok_s"]/left["e2e_tok_s"]-1)
    else:
        for stats in (left, right):
            del stats["wall_s"], stats["e2e_tok_s"]
    return result


def _pair(base, cand):
    a, la = base
    b, lb = cand
    matched, excluded = [], []
    for i, (x, y) in enumerate(zip(la, lb)):
        if x is not None and x == y:
            matched.append(i)
        else:
            excluded.append(dict(id=a[i]["id"], baseline=x, candidate=y,
                                 reason="missing" if None in (x, y) else "mismatch"))
    domains = {}
    for domain in ("overall", *DOMAINS):
        idx = [i for i, row in enumerate(a) if domain == "overall" or CATEGORY[row["category"]] == domain]
        keep = [i for i in idx if i in matched]
        domains[domain] = dict(
            decode_only=_rates([a[i] for i in idx], [b[i] for i in idx], False),
            launch_matched=_rates([a[i] for i in keep], [b[i] for i in keep], True) if keep else None)
    return dict(domains=domains, launch_exclusions=excluded,
                matched_launch_counts={a[i]["id"]: la[i] for i in matched})


def compare_capped(directory, manifest):
    report = dict(ok=False, passes_per_panel=1, sources_sha256={}, telemetry={}, errors=[],
                  confirmed=[], denominators=dict(
                      decode="sum(completion_tokens - 1) / sum(decode_s)",
                      launch_matched_e2e="sum(completion_tokens) / sum(matched request total_s)",
                      decode_rounds="M1 verif_rounds or D3 spec_rounds including terminal no-ops",
                      tau_verif="decode_tokens / verif_rounds",
                      tau_per_decode_round="decode_tokens / decode_rounds",
                      ms_per_round="1000 * decode_s / decode_rounds"))
    try:
        raw = Path(manifest).read_bytes()
        report["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        pins = _parse(raw)
        _check(set(pins) in ({"stage_b"}, set(BUILDS)), "expected stage_b with optional p3")
        root = Path(directory).resolve(strict=True)
        docs, reference, cores = {}, {}, set()
        for build, pin in pins.items():
            _check(set(pin) == {"directory", "core_sha256", "sha256"}, "invalid build pins")
            core = pin["core_sha256"]
            _check(re.fullmatch("[0-9a-f]{64}", core) and core not in cores, "invalid or reused core")
            cores.add(core)
            path = Path(pin["directory"])
            folder = (root / path).resolve(strict=True)
            _check(not path.is_absolute() and folder.is_relative_to(root), "invalid receipt directory")
            prefix, tag, job_prefix, key = BUILDS[build]
            hashes = pin["sha256"]
            _check(isinstance(hashes, dict), "expected filename to SHA256 mapping")
            sources = report["sources_sha256"][build] = {}
            for mode in MODES:
                job = _read(folder, f"{job_prefix}_{mode}_summary.json", hashes, sources)
                report["telemetry"][build+"_"+mode] = _telemetry(job, key, mode, core)
                for name, (panel, cap) in PANELS.items():
                    filename = f"{prefix}_{mode}_{name}.json"
                    doc = _read(folder, filename, hashes, sources)
                    try:
                        meta, rows, audit = _validate(doc, panel, f"{tag}_{mode}", mode=mode)
                        _check(meta == ("Hy4.1-Flash", dict(temperature=0, top_p=1, top_k=1, seed=0), cap),
                               "greedy settings, model or cap")
                        _check(doc.get("core_sha256", core) == core
                               and doc["summary"] == job[name+"_summary"], "core or run summary mismatch")
                        expected = reference.setdefault(name, rows)
                        for i, row in enumerate(rows):
                            _check(row == expected[i], f"request {i} input, cache, IDs or finish differ")
                        if audit is not None:
                            _check(report.setdefault("disjoint_audit", audit) == audit, "exclusions differ")
                        docs[build, mode, name] = doc["items"], _launches(doc)
                    except (ValueError, KeyError) as exc:
                        raise ValueError(f"{filename}: {exc}") from exc
            _check(hashes == sources, "unused file pins")
        first, second = (reference[k] for k in PANELS)
        excluded = report["disjoint_audit"]["excluded_overlap_ids"]
        _check(not set(excluded).intersection(r[0] for r in first), "excluded ID reused")
        for index, field in ((0, "ID"), (1, "rendered hash")):
            overlap = {r[index] for r in first} & {r[index] for r in second}
            _check(not overlap, f"shared {field}: {sorted(overlap)}")
        report["workload"] = {
            panel: [dict(id=r[0], rendered_sha256=r[1], category=r[2], prompt_tokens=r[3],
                         cached_tokens=r[4], completion_tokens=len(r[5]), finish=r[6]) for r in rows]
            for panel, rows in reference.items()}
        comparisons = {"stage_b_m1_to_d3": (("stage_b", "m1"), ("stage_b", "d3"))}
        if "p3" in pins:
            for mode in MODES:
                comparisons[f"p3_to_stage_b_{mode}"] = (("p3", mode), ("stage_b", mode))
        report["comparisons"] = {
            label: {p: _pair(docs[a + (p,)], docs[b + (p,)]) for p in PANELS}
            for label, (a, b) in comparisons.items()}
        report["disjoint_rendered_hashes"] = True
        report["ok"] = True
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, AttributeError) as exc:
        report["errors"].append(str(exc))
    return report
