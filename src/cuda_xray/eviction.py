"""Offline cold-L2 evidence checks. Method tags describe runner behavior."""

import math


def slot_evidence(pick):
    """Retain the fields needed to repeat a race audit after temporary files expire."""
    evidence = {key: pick.get(key) for key in (
        "cold_l2_verified", "actual_l2_bytes_observed", "rounds", "variant_labels", "execution_order"
    )}
    fields = ("variant", "slot", "l2_cache_bytes", "l2_flushed_bytes",
              "l2_eviction_method", "l2_eviction_checksum")
    samples = pick.get("raw_samples")
    if isinstance(samples, list):
        evidence["raw_samples"] = [
            {key: row.get(key) for key in fields} if isinstance(row, dict) else None
            for row in samples
        ]
    return evidence


def audit_pick(pick):
    """Recompute evidence from every timed slot, never trust a summary flag alone."""
    samples = pick.get("raw_samples")
    order = pick.get("execution_order")
    errors = []
    methods = {}
    if pick.get("cold_l2_verified") is not True:
        errors.append("missing cold-L2 size verification")
    if not isinstance(samples, list) or not samples or not isinstance(order, list) or len(order) != len(samples):
        return {"ok": False, "errors": errors + ["missing or incomplete timed slots"], "methods": {}}
    expected = pick.get("variant_labels")
    if (not all(isinstance(x, str) and x for x in order) or len(set(order)) < 2
            or not isinstance(expected, list) or not all(isinstance(x, str) for x in expected)
            or set(expected) != set(order)):
        errors.append("variant coverage mismatch")
    rounds = pick.get("rounds")
    width = 2 * len(expected) if isinstance(expected, list) else 0
    if type(rounds) is not int or rounds < 2 or width * rounds != len(samples):
        errors.append("incomplete ABBA schedule")
    elif not errors:
        for i in range(0, len(order), width):
            seq = order[i:i+width]
            if seq != seq[::-1] or sorted(seq[:width//2]) != sorted(expected):
                errors.append("invalid ABBA coverage")
                break
    size = pick.get("actual_l2_bytes_observed")
    for i, row in enumerate(samples):
        if not isinstance(row, dict):
            errors.append(f"invalid timed slot {i}")
            continue
        method = row.get("l2_eviction_method")
        if method not in ("clean_read", "dirty_write"):
            method = "unknown"
        methods[method] = methods.get(method, 0) + 1
        checksum = row.get("l2_eviction_checksum")
        if method == "clean_read" and (type(checksum) is not int or not 0 <= checksum < 2**64):
            errors.append(f"slot {i} missing or invalid read checksum")
        if not width or row.get("variant") != order[i] or row.get("slot") != f"r{i//width}_s{i%width}_{order[i]}":
            errors.append(f"slot {i} identity mismatch")
        flushed = row.get("l2_flushed_bytes")
        if (type(size) is not int or size <= 0 or type(row.get("l2_cache_bytes")) is not int
                or row["l2_cache_bytes"] != size or type(flushed) is not int
                or flushed <= max(128 * 1024**2, size)):
            errors.append(f"slot {i} invalid eviction size")
    if methods.get("dirty_write"):
        errors.append("dirty writes can charge L2 writeback to the timed kernel")
    if methods.get("unknown"):
        errors.append("unknown eviction method")
    return {"ok": not errors, "methods": methods, "errors": errors}


def _gain(shape, name):
    timing = shape.get(name)
    if not isinstance(timing, dict):
        raise ValueError(f"missing {name}")
    base, cand = timing.get("base_us"), timing.get("cand_us")
    if not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (base, cand)):
        raise ValueError(f"invalid {name} timing")
    return 100 * (base / cand - 1)


def audit_screen(data, threshold):
    """Contrast dirty singles with clean singles and steady-state clean rings."""
    variants = data.get("variants")
    if not isinstance(variants, dict) or not variants or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("expected named variants and a positive gain threshold")
    rows = []
    for label, variant in variants.items():
        shapes = variant.get("shapes") if isinstance(variant, dict) else None
        if not isinstance(shapes, dict) or not shapes or variant.get("parity_ok") is not True:
            raise ValueError(f"{label}: missing shapes or failed parity")
        for key, shape in shapes.items():
            if not isinstance(shape, dict) or not all(type(shape.get(k)) is int and shape[k] == 0
                                                     for k in ("bit_diff_bf16", "bit_diff_f16")):
                raise ValueError(f"{label}/{key}: missing or failed bit parity")
            dirty = _gain(shape, "cold_single_dirty")
            single = _gain(shape, "cold_single_clean")
            ring = _gain(shape, "cold_ring_clean")
            rows.append({"variant": label, "shape": key, "dirty_gain_pct": dirty,
                         "clean_gain_pct": single, "ring_gain_pct": ring,
                         "unconfirmed": dirty >= threshold and min(single, ring) < threshold})
    count = sum(r["unconfirmed"] for r in rows)
    return {"ok": not count, "scope": "screen_only", "threshold_pct": threshold,
            "unconfirmed_count": count, "rows": rows}
