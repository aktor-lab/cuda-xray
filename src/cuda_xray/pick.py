"""Warm palindromic ABBA variant picker with cold-L2 flush, strict telemetry & drift rejection, log-space paired CIs, and per-SM cache.

Hard invariants:
  1. Mandatory verified `diff-test` receipt verified BEFORE warmup AND re-verified BEFORE cache write
     against canonical manifest (rehashed binaries & runner executables, ordered roles, functions,
     argv, exact timed workload `base_shape`, policy, device identity, and toolchain).
  2. Warmup launches inside measured runner context + palindromic ABBA scheduling (`A, B, B, A` or `V0..Vk-1, Vk-1..V0`).
  3. Actual L2 cache flush strictly > 128 MiB AND strictly > max(spec_l2, runner_reported_l2) on EVERY timed run.
  4. Runner identity/workload validation (`variant`, `sm_arch`, `device`, `n`/shape) on EVERY timed slot.
  5. Mandatory fresh finite hardware telemetry (`clock_sm_mhz`, `power_w`, `temp_c`) per slot plus
     within-round AND across-round baseline timing drift rejection (`REJECTED_DRIFT` / `REFUSED_MISSING_TELEMETRY`).
  6. Exact log-space paired Student-t 95% CI with Holm-Bonferroni multiplicity correction across candidates.
  7. Atomic, lock-protected persistent per-SM `pick.json` cache with strict `read_pick` lookup.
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

from .chip_profiles import ChipProfile, base_arch, normalize_arch, required_l2_flush_mib, resolve_chip_profile
from .diff_tester import (
    _canonical_digest,
    build_canonical_spec_manifest,
    verify_diff_receipt,
)
from .stats import holm_bonferroni_adjust, paired_speedup_stats
from .toolchain import check_ab_toolchains

PICK_SCHEMA = "cuda-xray-pick/2"
CACHE_SCHEMA = "cuda-xray-pick-cache/2"
CACHE_ENV = "CUDA_XRAY_PICK_CACHE"
DEFAULT_CACHE = "~/.cuda-xray/pick.json"

BenchExecFn = Callable[[dict[str, Any], str, bool, int], "dict[str, Any]"]
TelemetryFn = Callable[[str], "dict[str, Any]"]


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
    if not isinstance(data, dict) or data.get("schema") != CACHE_SCHEMA or not isinstance(data.get("by_sm"), dict):
        return {"schema": CACHE_SCHEMA, "by_sm": {}}
    return data


def _cache_entry_key(spec_id: str, workload_digest: str, manifest_sha256: str) -> str:
    return f"{spec_id}::{workload_digest[:12]}::{manifest_sha256[:12]}"


def save_pick_entry(
    entry: dict[str, Any],
    *,
    sm_arch: str,
    spec_id: str,
    workload_digest: str,
    manifest_sha256: str,
    cache_path: Path | str | None = None,
) -> Path:
    """Atomically persist a per-SM winner entry into `pick.json`."""
    path = _resolve_cache_path(cache_path)
    norm_sm = normalize_arch(sm_arch)
    key = _cache_entry_key(spec_id, workload_digest, manifest_sha256)
    with _locked_cache(path):
        data = load_pick_cache(path)
        by_sm = data.setdefault("by_sm", {})
        sm_bucket = by_sm.setdefault(norm_sm, {})
        sm_bucket[key] = entry
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return path


def _validate_cache_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    req = (
        "schema", "spec_id", "sm_arch", "workload_digest", "manifest_sha256",
        "winner_label", "winner_binary_sha256", "diff_receipt_sha256", "device",
    )
    if any(not entry.get(k) for k in req):
        return False
    return entry.get("schema") == PICK_SCHEMA


def read_pick(
    *,
    spec_id: str,
    sm_arch: str,
    workload_digest: str,
    expected_winner_sha256: str,
    manifest_sha256: str | None = None,
    expected_device_name: str | None = None,
    expected_toolchain: dict[str, Any] | None = None,
    cache_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Engine-side helper: return verified cached winner ONLY on exact SM, workload, binary SHA, and optional device/toolchain match.

    Requires `workload_digest` AND `expected_winner_sha256` so stale entries can never silently match.
    """
    if not workload_digest or not expected_winner_sha256:
        return None
    norm_sm = normalize_arch(sm_arch)
    data = load_pick_cache(cache_path)
    sm_bucket = (data.get("by_sm") or {}).get(norm_sm)
    if not isinstance(sm_bucket, dict):
        return None

    candidates: list[dict[str, Any]] = []
    if manifest_sha256:
        k = _cache_entry_key(spec_id, workload_digest, manifest_sha256)
        v = sm_bucket.get(k)
        if _validate_cache_entry(v):
            candidates.append(v)
    else:
        prefix = f"{spec_id}::{workload_digest[:12]}::"
        for k, v in sm_bucket.items():
            if k.startswith(prefix) and _validate_cache_entry(v):
                candidates.append(v)

    matched: list[dict[str, Any]] = []
    for entry in candidates:
        if entry.get("workload_digest") != workload_digest:
            continue
        if entry.get("winner_binary_sha256") != expected_winner_sha256:
            continue
        if manifest_sha256 and entry.get("manifest_sha256") != manifest_sha256:
            continue
        if expected_device_name and (entry.get("device") or {}).get("name") != expected_device_name:
            continue
        if expected_toolchain is not None:
            tc_chk = check_ab_toolchains(entry.get("toolchain"), expected_toolchain, require_known=True)
            if not tc_chk["ok"]:
                continue
        matched.append(entry)

    return matched[0] if len(matched) == 1 else None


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
    *,
    warmup_iters: int = 5,
    base_shape: dict[str, Any] | None = None,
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
        "warmup": str(max(1, int(warmup_iters))),
        "is_warmup": "1" if is_warmup else "0",
        "l2_flush_mib": str(l2_flush_mib),
        "l2_flush_bytes": str(l2_flush_bytes),
    }
    for k, v in (base_shape or {}).items():
        subs[str(k)] = str(v)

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
                    return obj
            except ValueError:
                continue
    return {"ok": False, "error": "bench command did not emit JSON result"}


def _finite_pos(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f > 0.0) else None


def evaluate_telemetry_drift(
    samples: Sequence[dict[str, Any]],
    *,
    max_clock_drift_pct: float = 2.0,
    max_power_drift_pct: float = 10.0,
    max_temp_drift_c: float = 5.0,
    max_temp_c: float = 85.0,
    within_round_timing_drift_pct: float | None = None,
    across_round_timing_drift_pct: float | None = None,
    max_timing_drift_pct: float = 2.0,
    require_hardware_telemetry: bool = True,
) -> dict[str, Any]:
    """Validate fresh finite telemetry on every slot and reject clock, power, thermal, or timing drift."""
    clocks: list[float] = []
    powers: list[float] = []
    temps: list[float] = []
    missing_slots: list[str] = []

    for idx, s in enumerate(samples):
        c = _finite_pos(s.get("clock_sm_mhz"))
        p = _finite_pos(s.get("power_w"))
        t = _finite_pos(s.get("temp_c"))
        if c is not None:
            clocks.append(c)
        if p is not None:
            powers.append(p)
        if t is not None:
            temps.append(t)
        if c is None or p is None or t is None:
            missing_slots.append(str(s.get("slot") or f"slot_{idx}"))

    violations: list[str] = []
    telemetry_complete = len(missing_slots) == 0 and len(samples) > 0
    if require_hardware_telemetry and not telemetry_complete:
        violations.append(
            f"Missing fresh finite hardware telemetry (clock_sm_mhz/power_w/temp_c) on {len(missing_slots)}/{len(samples)} timed slots"
        )

    clock_drift_pct: float | None = None
    if len(clocks) >= 2:
        med_c = statistics.median(clocks)
        clock_drift_pct = round((max(clocks) - min(clocks)) / med_c * 100.0, 3)
        if clock_drift_pct > max_clock_drift_pct:
            violations.append(
                f"SM clock drift {clock_drift_pct:.2f}% ({min(clocks):.0f}-{max(clocks):.0f} MHz) > {max_clock_drift_pct:.2f}%"
            )

    power_drift_pct: float | None = None
    if len(powers) >= 2:
        med_p = statistics.median(powers)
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

    if within_round_timing_drift_pct is not None and within_round_timing_drift_pct > max_timing_drift_pct:
        violations.append(
            f"Within-round ABBA baseline timing drift {within_round_timing_drift_pct:.2f}% > {max_timing_drift_pct:.2f}%"
        )
    if across_round_timing_drift_pct is not None and across_round_timing_drift_pct > max_timing_drift_pct:
        violations.append(
            f"Across-round baseline timing drift {across_round_timing_drift_pct:.2f}% > {max_timing_drift_pct:.2f}%"
        )

    eff_timing_drift = max(
        float(within_round_timing_drift_pct or 0.0),
        float(across_round_timing_drift_pct or 0.0),
    )

    return {
        "ok": len(violations) == 0,
        "telemetry_complete": telemetry_complete,
        "clock_drift_pct": clock_drift_pct,
        "power_drift_pct": power_drift_pct,
        "temp_drift_c": temp_drift_c,
        "max_temp_c_observed": max_temp_obs,
        "within_round_timing_drift_pct": within_round_timing_drift_pct,
        "across_round_timing_drift_pct": across_round_timing_drift_pct,
        "timing_drift_pct": round(eff_timing_drift, 3),
        "violations": violations,
    }


def _validate_slot_identity(
    res: dict[str, Any],
    *,
    expected_label: str,
    expected_fn: str,
    expected_sm: str,
    expected_device_name: str,
    expected_base_shape: dict[str, Any],
    slot: str,
) -> list[str]:
    """Validate runner-reported identity, SM, device, and workload match the authorized spec."""
    errs: list[str] = []
    if res.get("ok") is not True:
        errs.append(f"{slot}: runner did not report ok=true ({res.get('error') or res.get('ok')!r})")
    dur = _finite_pos(res.get("median_us"))
    if dur is None:
        errs.append(f"{slot}: invalid or non-positive median_us={res.get('median_us')!r}")

    rep_var = res.get("variant")
    if rep_var is not None:
        allowed_vars = {expected_label}
        if expected_fn:
            allowed_vars.add(expected_fn)
        if str(rep_var) not in allowed_vars:
            errs.append(f"{slot}: runner reported variant={rep_var!r}, expected {sorted(allowed_vars)}")

    rep_sm = res.get("sm_arch")
    if rep_sm is not None:
        try:
            rep_base = base_arch(str(rep_sm))
            exp_base = base_arch(expected_sm)
            if rep_base != exp_base:
                errs.append(f"{slot}: runner reported sm_arch={rep_sm!r}, expected {expected_sm!r}")
        except ValueError:
            errs.append(f"{slot}: runner reported invalid sm_arch={rep_sm!r}")

    rep_dev = res.get("device")
    if rep_dev is not None and expected_device_name and expected_device_name != "unknown-device":
        if str(rep_dev).strip() != expected_device_name.strip():
            errs.append(f"{slot}: runner reported device={rep_dev!r}, expected {expected_device_name!r}")

    # Check reported workload dimensions (n, M, N, K, size, etc.)
    shape_lower = {k.lower(): v for k, v in expected_base_shape.items()}
    for key in ("n", "m", "k", "size", "len"):
        if key in res and key in shape_lower:
            if int(res[key]) != int(shape_lower[key]):
                errs.append(f"{slot}: runner reported {key}={res[key]} != spec base_shape {key}={shape_lower[key]}")
    if isinstance(res.get("shape"), dict):
        for sk, sv in res["shape"].items():
            if sk.lower() in shape_lower and sv != shape_lower[sk.lower()]:
                errs.append(f"{slot}: runner reported shape[{sk!r}]={sv} != spec {shape_lower[sk.lower()]}")
    return errs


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
    alpha: float = 0.05,
    cache_path: Path | str | None = None,
    write_cache: bool = True,
    bench_fn: BenchExecFn | None = None,
    telemetry_fn: TelemetryFn | None = None,
) -> dict[str, Any]:
    """Verify diff receipt, run warm palindromic ABBA with cold-L2 & drift guard, and persist per-SM winner."""
    variants = list(spec.get("variants") or [])
    if len(variants) < 2:
        raise ValueError("pick spec requires at least 2 variants")
    spec_id = str(spec.get("id") or "unnamed-spec")
    device = dict(spec.get("device") or {})
    if not device.get("sm_arch"):
        raise ValueError("pick spec requires device.sm_arch")
    norm_sm = normalize_arch(device["sm_arch"])
    if int(rounds) < 2:
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_INSUFFICIENT_ROUNDS",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": [f"rounds={rounds} < 2; at least 2 paired ABBA rounds are required for Student-t inference."],
        }

    # 1. Mandatory diff-test receipt verification BEFORE any warmup or benchmark calls!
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
        try:
            receipt_obj = json.loads(p_rec.read_text(encoding="utf-8"))
        except ValueError as exc:
            return {
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_DIFF_TEST",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Malformed diff-test receipt JSON: {exc}"],
            }
    else:
        receipt_obj = dict(diff_receipt)

    diff_ok, diff_errors = verify_diff_receipt(receipt_obj, spec=spec, device=device, require_pick_eligible=True)
    if not diff_ok:
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_DIFF_TEST",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": diff_errors,
        }

    manifest = build_canonical_spec_manifest(spec, device=device)
    manifest_sha256 = _canonical_digest(manifest)
    workload_digest = manifest["workload_digest"]
    base_shape = manifest["base_shape"]

    # 2. Enforce A/B toolchain agreement if per-variant toolchains are supplied
    base_tc = variants[0].get("toolchain") or spec.get("toolchain")
    for cand in variants[1:]:
        cand_tc = cand.get("toolchain") or spec.get("toolchain")
        if base_tc is not None or cand_tc is not None:
            tc_res = check_ab_toolchains(base_tc, cand_tc, require_known=True)
            if not tc_res["ok"]:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_TOOLCHAIN_MISMATCH",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "toolchain_check": tc_res,
                    "errors": [tc_res["message"]],
                }

    # 3. Enforce cold-L2 flush strictly > 128 MiB AND strictly > device L2 size
    chip_prof: ChipProfile | None = resolve_chip_profile(device["chip"]) if device.get("chip") else None
    spec_l2_mib = float(device.get("l2_cache_mib") or (chip_prof.l2_cache_mib if chip_prof else 128.0))
    eff_flush_mib = required_l2_flush_mib(chip=chip_prof, device_l2_mib=spec_l2_mib, requested_mib=l2_flush_mib)
    if eff_flush_mib <= 128 or eff_flush_mib <= spec_l2_mib:
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_L2_FLUSH",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "l2_flush_mib": eff_flush_mib,
            "device_l2_mib": spec_l2_mib,
            "errors": [
                f"l2_flush_mib={eff_flush_mib} must be strictly > 128 MiB AND strictly > device L2 ({spec_l2_mib} MiB)."
            ],
        }
    min_flush_bytes = max(128 * 1024 * 1024 + 1, eff_flush_mib * 1024 * 1024)

    def _default_bench(v: dict[str, Any], slot: str, is_w: bool, fm: int) -> dict[str, Any]:
        return _subprocess_bench_exec(v, slot, is_w, fm, warmup_iters=max(1, int(warmup)), base_shape=base_shape)

    exec_bench = bench_fn or _default_bench
    by_label = {str(v["label"]): v for v in variants}
    manifest_by_label = {v["label"]: v for v in manifest["variants"]}
    labels = [str(v["label"]) for v in variants]
    base_label = labels[0]
    expected_dev_name = str(manifest["device"].get("name") or "unknown-device")

    # 4. Warmup phase (note: external CUDA subprocesses also receive `{warmup}` to warm their own measured context)
    warmup_runs: list[dict[str, Any]] = []
    for w_idx in range(max(1, int(warmup))):
        for lbl in labels:
            res = exec_bench(by_label[lbl], f"warmup_{w_idx}_{lbl}", True, eff_flush_mib)
            warmup_runs.append({"slot": f"warmup_{w_idx}_{lbl}", "variant": lbl, "ok": res.get("ok") is True})
            if res.get("ok") is not True:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "WARMUP_FAILED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "errors": [f"Warmup failed for {lbl}: {res.get('error', 'unknown error')}"],
                }

    # 5. Timed warm palindromic ABBA rounds with strict per-slot identity, actual L2, and telemetry checks
    schedule = build_palindromic_schedule(labels, rounds)
    execution_order: list[str] = []
    raw_samples: list[dict[str, Any]] = []
    per_round_variant_us: dict[str, list[float]] = {lbl: [] for lbl in labels}
    base_within_drifts: list[float] = []
    base_all_slots: list[float] = []
    max_observed_l2_bytes = int(spec_l2_mib * 1024 * 1024)

    for r_idx, seq in enumerate(schedule):
        round_vals: dict[str, list[float]] = {lbl: [] for lbl in labels}
        for s_idx, lbl in enumerate(seq):
            slot = f"r{r_idx}_s{s_idx}_{lbl}"
            execution_order.append(lbl)
            res = exec_bench(by_label[lbl], slot, False, eff_flush_mib)
            if telemetry_fn is not None:
                telem = telemetry_fn(slot) or {}
                for tk in ("clock_sm_mhz", "clock_mem_mhz", "power_w", "temp_c"):
                    if res.get(tk) is None and telem.get(tk) is not None:
                        res[tk] = telem[tk]

            slot_errs = _validate_slot_identity(
                res,
                expected_label=lbl,
                expected_fn=manifest_by_label[lbl]["function_name"],
                expected_sm=norm_sm,
                expected_device_name=expected_dev_name,
                expected_base_shape=base_shape,
                slot=slot,
            )
            if slot_errs:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_RUNNER_MISMATCH",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "errors": slot_errs,
                }

            # Verify actual runner-reported L2 cache size AND flushed bytes (>128 MiB AND >reported L2!)
            rep_l2_b = res.get("l2_cache_bytes")
            if rep_l2_b is None and res.get("l2_cache_mib") is not None:
                rep_l2_b = int(float(res["l2_cache_mib"]) * 1024 * 1024)
            if rep_l2_b is not None:
                max_observed_l2_bytes = max(max_observed_l2_bytes, int(rep_l2_b))
            required_bytes_now = max(min_flush_bytes, max_observed_l2_bytes + 1)
            flushed = int(res.get("l2_flushed_bytes") or 0)
            if flushed < required_bytes_now:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_L2_FLUSH_UNVERIFIED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "errors": [
                        f"Timed run {slot} reported l2_flushed_bytes={flushed} < required {required_bytes_now} B "
                        f"(must exceed both 128 MiB and actual device L2 {max_observed_l2_bytes} B)."
                    ],
                }

            dur = float(res["median_us"])
            round_vals[lbl].append(dur)
            if lbl == base_label:
                base_all_slots.append(dur)
            raw_samples.append({
                "round": r_idx,
                "slot": slot,
                "variant": lbl,
                "median_us": dur,
                "l2_cache_bytes": int(rep_l2_b) if rep_l2_b is not None else None,
                "l2_flushed_bytes": flushed,
                "clock_sm_mhz": _finite_pos(res.get("clock_sm_mhz")),
                "clock_mem_mhz": _finite_pos(res.get("clock_mem_mhz")),
                "power_w": _finite_pos(res.get("power_w")),
                "temp_c": _finite_pos(res.get("temp_c")),
                "runner_raw_samples_us": res.get("raw_samples_us"),
            })

        for lbl in labels:
            per_round_variant_us[lbl].append(sum(round_vals[lbl]) / len(round_vals[lbl]))
        if len(round_vals[base_label]) >= 2:
            b0, b1 = round_vals[base_label][0], round_vals[base_label][-1]
            base_within_drifts.append(abs(b1 - b0) / b0 * 100.0)

    within_drift = round(max(base_within_drifts, default=0.0), 3)
    across_drift = (
        round((max(base_all_slots) - min(base_all_slots)) / statistics.median(base_all_slots) * 100.0, 3)
        if len(base_all_slots) >= 2 else 0.0
    )

    # 6. Fresh hardware telemetry & within/across-round drift rejection
    drift = evaluate_telemetry_drift(
        raw_samples,
        max_clock_drift_pct=max_clock_drift_pct,
        max_power_drift_pct=max_power_drift_pct,
        max_temp_drift_c=max_temp_drift_c,
        max_temp_c=max_temp_c,
        within_round_timing_drift_pct=within_drift,
        across_round_timing_drift_pct=across_drift,
        max_timing_drift_pct=max_timing_drift_pct,
        require_hardware_telemetry=True,
    )
    if not drift["ok"]:
        status = "REFUSED_MISSING_TELEMETRY" if not drift["telemetry_complete"] else "REJECTED_DRIFT"
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": status,
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "l2_flush_mib": eff_flush_mib,
            "cold_l2_verified": True,
            "execution_order": execution_order,
            "raw_samples": raw_samples,
            "drift": drift,
            "errors": list(drift["violations"]),
        }

    # 7. Exact log-space paired Student-t CIs + Holm-Bonferroni multiplicity correction across candidates
    base_rounds = per_round_variant_us[base_label]
    comparisons: dict[str, dict[str, Any]] = {}
    cand_pvals: dict[str, float] = {}
    m_cands = len(labels) - 1
    # Adjust CI alpha by Bonferroni (alpha / m) so CI exclusion is conservative for multiple arms
    eff_alpha = float(alpha) / max(1, m_cands)

    for lbl in labels[1:]:
        st = paired_speedup_stats(
            base_rounds,
            per_round_variant_us[lbl],
            lower_is_better=True,
            alpha=eff_alpha,
            drift_pct=drift["timing_drift_pct"],
            min_pairs=2,
        )
        comparisons[lbl] = st
        cand_pvals[lbl] = float(st["p_value"])

    holm = holm_bonferroni_adjust(cand_pvals, alpha=alpha)
    winner_label = base_label
    winner_stats: dict[str, Any] = {
        "ok": True,
        "speedup_ratio": 1.0,
        "speedup_pct": 0.0,
        "geom_speedup_pct": 0.0,
        "ci_low_pct": 0.0,
        "ci_high_pct": 0.0,
        "p_value": 1.0,
        "holm_adjusted_p_value": 1.0,
        "statistically_significant": False,
    }
    best_speedup = 0.0

    for lbl in labels[1:]:
        st = comparisons[lbl]
        st["holm"] = holm[lbl]
        is_sig = bool(st["ok"] and st["statistically_significant"] and holm[lbl]["holm_significant"])
        st["multiplicity_adjusted_significant"] = is_sig
        sp = float(st["geom_speedup_pct"] or 0.0)
        if is_sig and sp > max(best_speedup, float(min_speedup_pct)):
            best_speedup = sp
            winner_label = lbl
            winner_stats = st

    # 8. Re-verify receipt & on-disk artifacts RIGHT BEFORE saving cache (TOCTOU guard!)
    re_ok, re_errs = verify_diff_receipt(receipt_obj, spec=spec, device=device, require_pick_eligible=True)
    if not re_ok:
        return {
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_DIFF_TEST",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": ["Pre-save re-verification failed: " + "; ".join(re_errs)],
        }

    winner_sha = manifest_by_label[winner_label]["binary_sha256"]
    cache_entry = {
        "schema": PICK_SCHEMA,
        "spec_id": spec_id,
        "sm_arch": norm_sm,
        "device": manifest["device"],
        "toolchain": manifest.get("toolchain") or variants[0].get("toolchain"),
        "base_shape": base_shape,
        "workload_digest": workload_digest,
        "shapes_digest": receipt_obj["shapes_digest"],
        "manifest_sha256": manifest_sha256,
        "winner_label": winner_label,
        "winner_binary_sha256": winner_sha,
        "baseline_label": base_label,
        "diff_receipt_sha256": receipt_obj["receipt_sha256"],
        "l2_flush_mib": eff_flush_mib,
        "actual_l2_bytes_observed": max_observed_l2_bytes,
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
                workload_digest=workload_digest,
                manifest_sha256=manifest_sha256,
                cache_path=cache_path,
            )
        )

    return {
        "schema": PICK_SCHEMA,
        "ok": True,
        "status": "PICKED",
        "spec_id": spec_id,
        "sm_arch": norm_sm,
        "device": manifest["device"],
        "base_shape": base_shape,
        "workload_digest": workload_digest,
        "shapes_digest": receipt_obj["shapes_digest"],
        "manifest_sha256": manifest_sha256,
        "diff_receipt_sha256": receipt_obj["receipt_sha256"],
        "diff_receipt_digest": receipt_obj["receipt_sha256"],
        "l2_flush_mib": eff_flush_mib,
        "actual_l2_bytes_observed": max_observed_l2_bytes,
        "cold_l2_verified": True,
        "warmup_count": len(warmup_runs),
        "rounds": len(schedule),
        "execution_order": execution_order,
        "raw_samples": raw_samples,
        "drift": drift,
        "per_round_variant_us": {k: [round(x, 4) for x in v] for k, v in per_round_variant_us.items()},
        "comparisons": comparisons,
        "winner_label": winner_label,
        "winner_binary_sha256": winner_sha,
        "winner_stats": winner_stats,
        "cache_path": saved_path,
    }
