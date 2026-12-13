"""Warm palindromic ABBA variant picker with cold-L2 flush, drift rejection, paired CIs, and per-SM cache.

Hard invariants:
  1. Mandatory verified `diff-test` receipt tied to binaries, device identity, and shapes.
  2. Warmup runs followed by palindromic ABBA scheduling (`A, B, B, A` or `V0..Vk-1, Vk-1..V0`).
  3. Actual L2 cache flush strictly > 128 MiB AND strictly > device L2 cache between every timed run,
     verified from runner telemetry (`l2_flushed_bytes >= required_bytes`).
  4. Clock, power, thermal, and baseline timing drift rejection (`REJECTED_DRIFT`).
  5. Paired Student-t 95% CI and anytime-valid Normal-Mixture SPRT confidence sequence.
  6. Atomic, lock-protected persistent per-SM `pick.json` cache + `read_pick` query API.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
from typing import Any, Callable, Iterator, Sequence

from .chip_profiles import ChipProfile, normalize_arch, required_l2_flush_mib, resolve_chip_profile
from .diff_tester import (
    _canonical_digest,
    _resolve_variant_binary_digest,
    ensure_aligned_and_odd_cases,
    verify_diff_receipt,
)
from .stats import paired_speedup_stats

PICK_SCHEMA = "cuda-xray-pick/1"
CACHE_SCHEMA = "cuda-xray-pick-cache/1"
CACHE_ENV = "CUDA_XRAY_PICK_CACHE"
DEFAULT_CACHE = "~/.cuda-xray/pick.json"

# BenchExecFn(variant_spec, slot_name, is_warmup, l2_flush_mib) -> dict with:
#   ok: bool, median_us: float, l2_flushed_bytes: int,
#   clock_sm_mhz: float | None, clock_mem_mhz: float | None,
#   power_w: float | None, temp_c: float | None, error: str | None
BenchExecFn = Callable[[dict[str, Any], str, bool, int], "dict[str, Any]"]


def _resolve_cache_path(cache_path: Path | str | None = None) -> Path:
    raw = str(cache_path) if cache_path is not None else os.environ.get(CACHE_ENV, DEFAULT_CACHE)
    return Path(raw).expanduser().resolve()


@contextmanager
def _locked_cache(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = path.with_suffix(path.suffix + ".lock")
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def load_pick_cache(cache_path: Path | str | None = None) -> dict[str, Any]:
    path = _resolve_cache_path(cache_path)
    if not path.is_file():
        return {"schema": CACHE_SCHEMA, "by_sm": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"schema": CACHE_SCHEMA, "by_sm": {}}
    if not isinstance(data, dict) or not isinstance(data.get("by_sm"), dict):
        return {"schema": CACHE_SCHEMA, "by_sm": {}}
    return data


def save_pick_entry(
    entry: dict[str, Any],
    *,
    sm_arch: str,
    spec_id: str,
    shapes_digest: str,
    cache_path: Path | str | None = None,
) -> Path:
    """Atomically persist a per-SM winner entry into `pick.json`."""
    path = _resolve_cache_path(cache_path)
    norm_sm = normalize_arch(sm_arch)
    key = f"{spec_id}::{shapes_digest[:12]}"
    with _locked_cache(path):
        data = load_pick_cache(path)
        by_sm = data.setdefault("by_sm", {})
        sm_bucket = by_sm.setdefault(norm_sm, {})
        sm_bucket[key] = entry
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return path


def read_pick(
    *,
    spec_id: str,
    sm_arch: str,
    shapes_digest: str | None = None,
    expected_winner_sha256: str | None = None,
    cache_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Engine-side helper: return verified cached winner for (sm_arch, spec_id) or None (never guesses)."""
    norm_sm = normalize_arch(sm_arch)
    data = load_pick_cache(cache_path)
    sm_bucket = (data.get("by_sm") or {}).get(norm_sm)
    if not isinstance(sm_bucket, dict):
        return None
    if shapes_digest:
        entry = sm_bucket.get(f"{spec_id}::{shapes_digest[:12]}")
        if not isinstance(entry, dict):
            return None
        if entry.get("shapes_digest") != shapes_digest:
            return None
    else:
        matches = [v for k, v in sm_bucket.items() if k.startswith(f"{spec_id}::") and isinstance(v, dict)]
        if len(matches) != 1:
            return None
        entry = matches[0]
    if expected_winner_sha256 and entry.get("winner_binary_sha256") != expected_winner_sha256:
        return None
    return entry


def build_palindromic_schedule(labels: Sequence[str], rounds: int) -> list[list[str]]:
    """Build warm palindromic ABBA schedule per round: [V0..Vk-1, Vk-1..V0]."""
    fwd = list(labels)
    rev = list(reversed(fwd))
    return [fwd + rev for _ in range(max(1, int(rounds)))]


def _subprocess_bench_exec(
    variant: dict[str, Any],
    slot_name: str,
    is_warmup: bool,
    l2_flush_mib: int,
) -> dict[str, Any]:
    cmd_tmpl = variant.get("bench_cmd") or variant.get("cmd")
    if not cmd_tmpl:
        return {"ok": False, "error": f"variant {variant.get('label')!r} missing 'bench_cmd'"}
    tokens = cmd_tmpl.split() if isinstance(cmd_tmpl, str) else [str(t) for t in cmd_tmpl]
    l2_flush_bytes = int(l2_flush_mib) * 1024 * 1024
    subs = {
        "variant": str(variant.get("label", "")),
        "binary": str(variant.get("binary") or ""),
        "kernel": str(variant.get("function_name") or variant.get("kernel") or ""),
        "slot": slot_name,
        "warmup": "1" if is_warmup else "0",
        "l2_flush_mib": str(l2_flush_mib),
        "l2_flush_bytes": str(l2_flush_bytes),
    }
    cmd = []
    for tok in tokens:
        r = tok
        for k, v in subs.items():
            r = r.replace("{" + k + "}", v)
        cmd.append(r)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[:300] or f"rc={proc.returncode}"}
    for ln in reversed((proc.stdout or "").splitlines()):
        s = ln.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    obj.setdefault("ok", True)
                    return obj
            except ValueError:
                continue
    return {"ok": False, "error": "bench command did not emit JSON result"}


def evaluate_telemetry_drift(
    samples: Sequence[dict[str, Any]],
    *,
    max_clock_drift_pct: float = 2.0,
    max_power_drift_pct: float = 10.0,
    max_temp_drift_c: float = 5.0,
    max_temp_c: float = 85.0,
    timing_drift_pct: float | None = None,
    max_timing_drift_pct: float = 2.0,
) -> dict[str, Any]:
    """Check clock, power, thermal, and baseline timing drift against rejection thresholds."""
    clocks = [float(s["clock_sm_mhz"]) for s in samples if s.get("clock_sm_mhz") is not None]
    powers = [float(s["power_w"]) for s in samples if s.get("power_w") is not None]
    temps = [float(s["temp_c"]) for s in samples if s.get("temp_c") is not None]

    violations: list[str] = []

    clock_drift_pct: float | None = None
    if len(clocks) >= 2:
        med_c = statistics.median(clocks)
        if med_c > 0:
            clock_drift_pct = round((max(clocks) - min(clocks)) / med_c * 100.0, 3)
            if clock_drift_pct > max_clock_drift_pct:
                violations.append(
                    f"SM clock drift {clock_drift_pct:.2f}% ({min(clocks):.0f}-{max(clocks):.0f} MHz) > {max_clock_drift_pct:.2f}%"
                )

    power_drift_pct: float | None = None
    if len(powers) >= 2:
        med_p = statistics.median(powers)
        if med_p > 0:
            power_drift_pct = round((max(powers) - min(powers)) / med_p * 100.0, 3)
            if power_drift_pct > max_power_drift_pct:
                violations.append(
                    f"Power drift {power_drift_pct:.2f}% ({min(powers):.1f}-{max(powers):.1f} W) > {max_power_drift_pct:.2f}%"
                )

    temp_drift_c: float | None = None
    max_temp_obs: float | None = None
    if temps:
        max_temp_obs = round(max(temps), 2)
        if max_temp_obs > max_temp_c:
            violations.append(f"GPU temperature {max_temp_obs:.1f} C > max_temp_c {max_temp_c:.1f} C")
        if len(temps) >= 2:
            temp_drift_c = round(max(temps) - min(temps), 2)
            if temp_drift_c > max_temp_drift_c:
                violations.append(
                    f"Thermal drift {temp_drift_c:.1f} C ({min(temps):.1f}-{max(temps):.1f} C) > {max_temp_drift_c:.1f} C"
                )

    if timing_drift_pct is not None and timing_drift_pct > max_timing_drift_pct:
        violations.append(f"ABBA baseline timing drift {timing_drift_pct:.2f}% > {max_timing_drift_pct:.2f}%")

    return {
        "ok": len(violations) == 0,
        "clock_drift_pct": clock_drift_pct,
        "power_drift_pct": power_drift_pct,
        "temp_drift_c": temp_drift_c,
        "max_temp_c_observed": max_temp_obs,
        "timing_drift_pct": timing_drift_pct,
        "violations": violations,
    }


def run_pick(
    spec: dict[str, Any],
    *,
    diff_receipt: dict[str, Any] | Path | str | None,
    rounds: int = 3,
    warmup: int = 2,
    l2_flush_mib: int | None = None,
    max_clock_drift_pct: float = 2.0,
    max_power_drift_pct: float = 10.0,
    max_temp_drift_c: float = 5.0,
    max_temp_c: float = 85.0,
    max_timing_drift_pct: float = 2.0,
    min_speedup_pct: float = 0.0,
    cache_path: Path | str | None = None,
    write_cache: bool = True,
    bench_fn: BenchExecFn | None = None,
) -> dict[str, Any]:
    """Verify diff-test receipt, run warm palindromic ABBA with cold-L2 flush & drift guard, persist per-SM winner."""
    variants = list(spec.get("variants") or [])
    if len(variants) < 2:
        raise ValueError("pick spec requires at least 2 variants")
    spec_id = str(spec.get("id") or "unnamed-spec")
    device = dict(spec.get("device") or {})
    if not device.get("sm_arch"):
        raise ValueError("pick spec requires device.sm_arch")
    norm_sm = normalize_arch(device["sm_arch"])

    # 1. Mandatory diff-test receipt verification
    if diff_receipt is None:
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_DIFF_TEST",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": ["Mandatory diff-test receipt missing; run `cuda-xray diff-test` before `pick`."],
        }
    if isinstance(diff_receipt, (str, Path)):
        p_rec = Path(diff_receipt)
        if not p_rec.is_file():
            return {
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_DIFF_TEST",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Diff-test receipt file not found: {p_rec}"],
            }
        receipt_obj = json.loads(p_rec.read_text(encoding="utf-8"))
    else:
        receipt_obj = dict(diff_receipt)

    diff_ok, diff_errors = verify_diff_receipt(receipt_obj, spec=spec, device=device)
    if not diff_ok:
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_DIFF_TEST",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": diff_errors,
        }

    # 2. Enforce cold-L2 flush strictly > 128 MiB AND strictly > device L2 size
    chip_prof: ChipProfile | None = None
    if device.get("chip"):
        chip_prof = resolve_chip_profile(device["chip"])
    device_l2_mib = float(device.get("l2_cache_mib") or (chip_prof.l2_cache_mib if chip_prof else 128.0))
    eff_flush_mib = required_l2_flush_mib(chip=chip_prof, device_l2_mib=device_l2_mib, requested_mib=l2_flush_mib)
    if eff_flush_mib <= 128 or eff_flush_mib <= device_l2_mib:
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_L2_FLUSH",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "l2_flush_mib": eff_flush_mib,
            "device_l2_mib": device_l2_mib,
            "errors": [
                f"l2_flush_mib={eff_flush_mib} must be strictly > 128 MiB AND strictly > device L2 ({device_l2_mib} MiB)."
            ],
        }
    required_flush_bytes = eff_flush_mib * 1024 * 1024

    exec_bench = bench_fn or _subprocess_bench_exec
    by_label = {str(v["label"]): v for v in variants}
    labels = [str(v["label"]) for v in variants]
    base_label = labels[0]

    # 3. Warmup phase
    warmup_runs: list[dict[str, Any]] = []
    for w_idx in range(max(1, int(warmup))):
        for lbl in labels:
            res = exec_bench(by_label[lbl], f"warmup_{w_idx}_{lbl}", True, eff_flush_mib)
            warmup_runs.append({"slot": f"warmup_{w_idx}_{lbl}", "variant": lbl, "ok": bool(res.get("ok"))})
            if not res.get("ok"):
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "WARMUP_FAILED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "errors": [f"Warmup failed for {lbl}: {res.get('error', 'unknown error')}"],
                }

    # 4. Timed warm palindromic ABBA rounds with verified cold-L2 flush between EVERY run
    schedule = build_palindromic_schedule(labels, rounds)
    execution_order: list[str] = []
    telemetry_samples: list[dict[str, Any]] = []
    per_round_variant_us: dict[str, list[float]] = {lbl: [] for lbl in labels}
    base_half_drifts: list[float] = []
    raw_timed: list[dict[str, Any]] = []

    for r_idx, seq in enumerate(schedule):
        round_vals: dict[str, list[float]] = {lbl: [] for lbl in labels}
        for s_idx, lbl in enumerate(seq):
            slot = f"r{r_idx}_s{s_idx}_{lbl}"
            execution_order.append(lbl)
            res = exec_bench(by_label[lbl], slot, False, eff_flush_mib)
            if not res.get("ok") or res.get("median_us") is None:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "BENCH_FAILED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "errors": [f"Timed run {slot} failed: {res.get('error', 'missing median_us')}"],
                }
            flushed = int(res.get("l2_flushed_bytes") or 0)
            if flushed < required_flush_bytes:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_L2_FLUSH_UNVERIFIED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "errors": [
                        f"Timed run {slot} reported l2_flushed_bytes={flushed} < required {required_flush_bytes} B "
                        f"({eff_flush_mib} MiB)."
                    ],
                }
            dur = float(res["median_us"])
            round_vals[lbl].append(dur)
            telemetry_samples.append({
                "slot": slot,
                "variant": lbl,
                "median_us": dur,
                "l2_flushed_bytes": flushed,
                "clock_sm_mhz": res.get("clock_sm_mhz"),
                "clock_mem_mhz": res.get("clock_mem_mhz"),
                "power_w": res.get("power_w"),
                "temp_c": res.get("temp_c"),
            })
            raw_timed.append(telemetry_samples[-1])

        # Each variant appears twice symmetrically in palindromic round -> pair mean cancels linear drift
        for lbl in labels:
            per_round_variant_us[lbl].append(sum(round_vals[lbl]) / len(round_vals[lbl]))
        if len(round_vals[base_label]) >= 2 and round_vals[base_label][0] > 0:
            d_pct = abs(round_vals[base_label][-1] - round_vals[base_label][0]) / round_vals[base_label][0] * 100.0
            base_half_drifts.append(d_pct)

    max_obs_timing_drift = round(max(base_half_drifts, default=0.0), 3)

    # 5. Clock / power / thermal / timing drift gate
    drift = evaluate_telemetry_drift(
        telemetry_samples,
        max_clock_drift_pct=max_clock_drift_pct,
        max_power_drift_pct=max_power_drift_pct,
        max_temp_drift_c=max_temp_drift_c,
        max_temp_c=max_temp_c,
        timing_drift_pct=max_obs_timing_drift,
        max_timing_drift_pct=max_timing_drift_pct,
    )
    if not drift["ok"]:
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REJECTED_DRIFT",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "l2_flush_mib": eff_flush_mib,
            "execution_order": execution_order,
            "drift": drift,
            "errors": list(drift["violations"]),
        }

    # 6. Paired CIs vs baseline & winner selection
    base_rounds = per_round_variant_us[base_label]
    comparisons: dict[str, dict[str, Any]] = {}
    winner_label = base_label
    winner_stats: dict[str, Any] = {
        "speedup_ratio": 1.0,
        "speedup_pct": 0.0,
        "geom_speedup_pct": 0.0,
        "ci_low_pct": 0.0,
        "ci_high_pct": 0.0,
        "statistically_significant": False,
    }
    best_speedup = 0.0

    for lbl in labels[1:]:
        st = paired_speedup_stats(
            base_rounds,
            per_round_variant_us[lbl],
            lower_is_better=True,
            drift_pct=max_obs_timing_drift,
        )
        comparisons[lbl] = st
        sp = float(st["geom_speedup_pct"] or 0.0)
        if st["statistically_significant"] and sp > max(best_speedup, float(min_speedup_pct)):
            best_speedup = sp
            winner_label = lbl
            winner_stats = st

    cases = ensure_aligned_and_odd_cases(spec.get("cases"), spec.get("base_shape"))
    shapes_digest = _canonical_digest([{"label": c["label"], "kind": c["kind"], "shape": c["shape"]} for c in cases])
    winner_sha = _resolve_variant_binary_digest(by_label[winner_label])

    cache_entry = {
        "spec_id": spec_id,
        "sm_arch": norm_sm,
        "device": device,
        "shapes_digest": shapes_digest,
        "winner_label": winner_label,
        "winner_binary_sha256": winner_sha,
        "baseline_label": base_label,
        "diff_receipt_digest": receipt_obj["receipt_digest"],
        "l2_flush_mib": eff_flush_mib,
        "rounds": len(schedule),
        "warmup": max(1, int(warmup)),
        "winner_stats": winner_stats,
        "picked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    saved_path: str | None = None
    if write_cache:
        saved_path = str(
            save_pick_entry(
                cache_entry,
                sm_arch=norm_sm,
                spec_id=spec_id,
                shapes_digest=shapes_digest,
                cache_path=cache_path,
            )
        )

    return {
        "schema": PICK_SCHEMA,
        "ok": True,
        "status": "PICKED",
        "spec_id": spec_id,
        "sm_arch": norm_sm,
        "device": device,
        "shapes_digest": shapes_digest,
        "diff_receipt_digest": receipt_obj["receipt_digest"],
        "l2_flush_mib": eff_flush_mib,
        "cold_l2_verified": True,
        "warmup_count": len(warmup_runs),
        "rounds": len(schedule),
        "execution_order": execution_order,
        "drift": drift,
        "per_round_variant_us": {k: [round(x, 4) for x in v] for k, v in per_round_variant_us.items()},
        "comparisons": comparisons,
        "winner_label": winner_label,
        "winner_binary_sha256": winner_sha,
        "winner_stats": winner_stats,
        "cache_path": saved_path,
    }
