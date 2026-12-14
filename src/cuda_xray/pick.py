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
import secrets
import statistics
import subprocess
from typing import Any, Callable, Iterator, Sequence

from .chip_profiles import ChipProfile, base_arch, normalize_arch, required_l2_flush_mib, resolve_chip_profile
from .diff_tester import (
    _canonical_digest,
    build_canonical_spec_manifest,
    resolve_argv0_executable,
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


def _compute_cache_entry_sha256(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    return _canonical_digest(body)


def _validate_cache_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    req = (
        "schema", "spec_id", "sm_arch", "workload_digest", "manifest_sha256",
        "winner_label", "winner_binary_sha256", "baseline_label", "diff_receipt_sha256",
        "device", "toolchain", "variant_labels", "variant_hashes", "entry_sha256",
    )
    if any(not entry.get(k) for k in req):
        return False
    if entry.get("schema") != PICK_SCHEMA:
        return False
    if entry.get("entry_sha256") != _compute_cache_entry_sha256(entry):
        return False
    vlabels = entry.get("variant_labels")
    vhashes = entry.get("variant_hashes")
    if not isinstance(vlabels, list) or not isinstance(vhashes, dict):
        return False
    w_lbl = entry.get("winner_label")
    b_lbl = entry.get("baseline_label")
    if w_lbl not in vlabels or b_lbl not in vlabels:
        return False
    if vhashes.get(w_lbl) != entry.get("winner_binary_sha256"):
        return False
    dev = entry.get("device")
    if not isinstance(dev, dict) or not str(dev.get("name") or "").strip() or not dev.get("sm_arch"):
        return False
    tc = entry.get("toolchain")
    if not isinstance(tc, dict) or not check_ab_toolchains(tc, tc, require_known=True)["ok"]:
        return False
    try:
        norm_entry_sm = normalize_arch(str(entry["sm_arch"]))
        norm_dev_sm = normalize_arch(str(dev["sm_arch"]))
        norm_tc_sm = normalize_arch(str(tc.get("sm_arch") or ""))
    except ValueError:
        return False
    if norm_dev_sm != norm_entry_sm:
        return False
    if base_arch(norm_tc_sm) != base_arch(norm_entry_sm):
        return False
    return True


def read_pick(
    *,
    spec_id: str,
    sm_arch: str,
    workload_digest: str,
    expected_winner_sha256: str,
    manifest_sha256: str | None = None,
    spec: dict[str, Any] | None = None,
    expected_device_name: str | None = None,
    expected_toolchain: dict[str, Any] | None = None,
    cache_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Engine-side helper: return verified cached winner ONLY on exact full-manifest, SM, workload, binary SHA, and identity match.

    Whenever `spec` is supplied, recomputes its canonical manifest and rejects any conflict with a supplied
    `manifest_sha256`, `spec_id`, `sm_arch`, `workload_digest`, `device`, or `toolchain`.
    """
    eff_manifest_sha = manifest_sha256
    eff_device_name = expected_device_name
    eff_toolchain = expected_toolchain
    if spec is not None:
        try:
            spec_manifest = build_canonical_spec_manifest(spec)
        except (ValueError, FileNotFoundError):
            return None
        computed_msha = _canonical_digest(spec_manifest)
        # Never ignore a changed spec when an older manifest_sha256 is also provided!
        if eff_manifest_sha and eff_manifest_sha != computed_msha:
            return None
        eff_manifest_sha = computed_msha
        if spec_manifest["spec_id"] != spec_id:
            return None
        if spec_manifest["workload_digest"] != workload_digest:
            return None
        if normalize_arch(spec_manifest["device"]["sm_arch"]) != normalize_arch(sm_arch):
            return None
        sdev_name = str(spec_manifest["device"].get("name") or "").strip()
        if sdev_name and sdev_name != "unknown-device":
            if eff_device_name and eff_device_name != sdev_name:
                return None
            eff_device_name = sdev_name
        spec_tc = spec_manifest.get("toolchain") or (spec.get("variants") or [{}])[0].get("toolchain")
        if spec_tc is not None:
            if eff_toolchain is not None and not check_ab_toolchains(eff_toolchain, spec_tc, require_known=True)["ok"]:
                return None
            eff_toolchain = spec_tc

    if not spec_id or not workload_digest or not expected_winner_sha256 or not eff_manifest_sha:
        return None
    norm_sm = normalize_arch(sm_arch)
    data = load_pick_cache(cache_path)
    sm_bucket = (data.get("by_sm") or {}).get(norm_sm)
    if not isinstance(sm_bucket, dict):
        return None

    k = _cache_entry_key(spec_id, workload_digest, eff_manifest_sha)
    entry = sm_bucket.get(k)
    if not _validate_cache_entry(entry):
        return None

    if entry.get("spec_id") != spec_id:
        return None
    if normalize_arch(str(entry.get("sm_arch"))) != norm_sm:
        return None
    if entry.get("workload_digest") != workload_digest:
        return None
    if entry.get("manifest_sha256") != eff_manifest_sha:
        return None
    if entry.get("winner_binary_sha256") != expected_winner_sha256:
        return None
    if eff_device_name and (entry.get("device") or {}).get("name") != eff_device_name:
        return None
    if eff_toolchain is not None:
        tc_chk = check_ab_toolchains(entry.get("toolchain"), eff_toolchain, require_known=True)
        if not tc_chk["ok"]:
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
    *,
    warmup_iters: int = 5,
    base_shape: dict[str, Any] | None = None,
    run_nonce: str = "",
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
        "run_nonce": run_nonce,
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

    # Execute the EXACT canonical PATH-resolved argv[0] hashed in canonical_manifest!
    try:
        cmd[0] = str(resolve_argv0_executable(cmd[0]))
    except (ValueError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc)}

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
        clock_drift_pct = (max(clocks) - min(clocks)) / med_c * 100.0
        if clock_drift_pct > max_clock_drift_pct:
            violations.append(
                f"SM clock drift {clock_drift_pct:.4f}% ({min(clocks):.0f}-{max(clocks):.0f} MHz) > {max_clock_drift_pct:.4f}%"
            )

    power_drift_pct: float | None = None
    if len(powers) >= 2:
        med_p = statistics.median(powers)
        power_drift_pct = (max(powers) - min(powers)) / med_p * 100.0
        if power_drift_pct > max_power_drift_pct:
            violations.append(
                f"Power drift {power_drift_pct:.4f}% ({min(powers):.1f}-{max(powers):.1f} W) > {max_power_drift_pct:.4f}%"
            )

    temp_drift_c: float | None = None
    max_temp_obs: float | None = None
    if temps:
        max_temp_obs = max(temps)
        if max_temp_obs > max_temp_c:
            violations.append(f"GPU temperature {max_temp_obs:.4f} C > max_temp_c {max_temp_c:.4f} C")
        if len(temps) >= 2:
            temp_drift_c = max(temps) - min(temps)
            if temp_drift_c > max_temp_drift_c:
                violations.append(
                    f"Thermal drift {temp_drift_c:.4f} C ({min(temps):.1f}-{max(temps):.1f} C) > {max_temp_drift_c:.4f} C"
                )

    if within_round_timing_drift_pct is not None and within_round_timing_drift_pct > max_timing_drift_pct:
        violations.append(
            f"Within-round ABBA baseline timing drift {within_round_timing_drift_pct:.4f}% > {max_timing_drift_pct:.4f}%"
        )
    if across_round_timing_drift_pct is not None and across_round_timing_drift_pct > max_timing_drift_pct:
        violations.append(
            f"Across-round baseline timing drift {across_round_timing_drift_pct:.4f}% > {max_timing_drift_pct:.4f}%"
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
        "timing_drift_pct": eff_timing_drift,
        "violations": violations,
    }


def _validate_slot_identity(
    res: dict[str, Any],
    *,
    expected_label: str,
    expected_fn: str,
    expected_sm: str,
    expected_device_name: str,
    observed_device_name: str | None,
    expected_base_shape: dict[str, Any],
    expected_dtype: str,
    expected_output_elements: int,
    expected_warmup: int,
    slot: str,
    run_nonce: str,
    prev_timestamp: float | None = None,
) -> tuple[list[str], float | None, float | None, list[float], str | None]:
    """Strictly require full normalized identity, tested-vs-timed workload match, freshness, warmup,
    and valid positive `raw_samples_us`; ALWAYS returns recomputed median from `raw_samples_us` only!
    """
    errs: list[str] = []
    if res.get("ok") is not True:
        errs.append(f"{slot}: runner did not report ok=true ({res.get('error') or res.get('ok')!r})")

    # Mode reconciliation: require affirmative 'bench' mode if present or reject wrong mode!
    rep_mode = res.get("mode")
    if rep_mode is None or str(rep_mode).strip().lower() != "bench":
        errs.append(f"{slot}: runner missing or mismatched mode={rep_mode!r}, expected 'bench'")

    # Mandatory variant match
    rep_var = res.get("variant")
    if rep_var is None or str(rep_var).strip() == "":
        errs.append(f"{slot}: runner omitted required 'variant' field (expected {expected_label!r})")
    elif str(rep_var) != expected_label:
        errs.append(f"{slot}: runner reported variant={rep_var!r}, expected {expected_label!r}")

    # Mandatory SM target match (device base SM e.g. sm_120 matches build target sm_120a)
    rep_sm = res.get("sm_arch")
    if rep_sm is None or str(rep_sm).strip() == "":
        errs.append(f"{slot}: runner omitted required 'sm_arch' field (expected {expected_sm!r})")
    else:
        try:
            norm_rep = normalize_arch(str(rep_sm))
            norm_exp = normalize_arch(expected_sm)
            if base_arch(norm_rep) != base_arch(norm_exp):
                errs.append(f"{slot}: runner reported sm_arch={rep_sm!r}, expected {expected_sm!r}")
            elif norm_rep.endswith("a") and norm_exp.endswith("a") and norm_rep != norm_exp:
                errs.append(f"{slot}: runner reported sm_arch={rep_sm!r}, expected {expected_sm!r}")
        except ValueError:
            errs.append(f"{slot}: runner reported invalid sm_arch={rep_sm!r}")

    # Mandatory device name match AND cross-arm/cross-stage same-device consistency (even when spec omits device.name!)
    rep_dev_raw = res.get("device")
    got_dev: str | None = str(rep_dev_raw).strip() if rep_dev_raw is not None else ""
    if not got_dev:
        errs.append(f"{slot}: runner omitted required non-empty 'device' field")
        got_dev = None
    else:
        if expected_device_name and expected_device_name != "unknown-device" and got_dev != expected_device_name.strip():
            errs.append(f"{slot}: runner reported device={got_dev!r}, expected {expected_device_name!r}")
        if observed_device_name and got_dev != observed_device_name:
            errs.append(
                f"{slot}: runner reported device={got_dev!r}, inconsistent with earlier/diff device {observed_device_name!r}"
            )

    # Mandatory dtype reconciliation against diff-tested output_dtype!
    rep_dtype = res.get("dtype")
    if rep_dtype is None or str(rep_dtype).strip() == "":
        errs.append(f"{slot}: runner omitted required 'dtype' field (expected {expected_dtype!r})")
    elif str(rep_dtype).strip().lower() != expected_dtype.lower():
        errs.append(f"{slot}: runner reported dtype={rep_dtype!r}, expected {expected_dtype!r}")

    # Mandatory case-insensitive workload dimension matching (catches omitted dims AND uppercase N=123!)
    res_lower_vals: dict[str, list[Any]] = {}
    for rk, rv in res.items():
        res_lower_vals.setdefault(str(rk).lower(), []).append(rv)
    if isinstance(res.get("shape"), dict):
        for sk, sv in res["shape"].items():
            res_lower_vals.setdefault(str(sk).lower(), []).append(sv)
    for dk, dv in expected_base_shape.items():
        if not (isinstance(dv, int) and not isinstance(dv, bool)):
            continue
        vals = res_lower_vals.get(str(dk).lower())
        if not vals:
            errs.append(f"{slot}: runner omitted required workload dimension {dk!r} (expected {dv})")
            continue
        for got_v in vals:
            if isinstance(got_v, bool):
                errs.append(f"{slot}: runner reported boolean for dimension {dk!r}")
                continue
            try:
                if int(got_v) != int(dv):
                    errs.append(f"{slot}: runner reported {dk}={got_v!r} != spec base_shape {dk}={dv}")
            except (TypeError, ValueError):
                errs.append(f"{slot}: runner reported non-integer {dk}={got_v!r}")

    # Reconcile timed output element count against diff-tested `base_output_elements`!
    raw_out_elems = res.get("output_elements")
    if raw_out_elems is None:
        raw_out_elems = res.get("elements")
    if raw_out_elems is None or isinstance(raw_out_elems, bool):
        errs.append(
            f"{slot}: runner omitted required 'output_elements' (expected diff-tested count {expected_output_elements})"
        )
    else:
        try:
            if int(raw_out_elems) != int(expected_output_elements):
                errs.append(
                    f"{slot}: runner timed output_elements={int(raw_out_elems)} != diff-tested workload {expected_output_elements}"
                )
        except (TypeError, ValueError):
            errs.append(f"{slot}: runner reported non-integer output_elements={raw_out_elems!r}")

    # Mandatory slot freshness & run_nonce binding + strictly increasing timestamps!
    rep_slot = res.get("slot")
    if rep_slot is None or str(rep_slot).strip() == "":
        errs.append(f"{slot}: runner omitted required 'slot' field (expected {slot!r})")
    elif str(rep_slot) != slot:
        errs.append(f"{slot}: stale or mismatched slot id {rep_slot!r} (expected {slot!r})")

    rep_nonce = res.get("run_nonce")
    if rep_nonce is not None and str(rep_nonce) != run_nonce:
        errs.append(f"{slot}: stale or mismatched run_nonce {rep_nonce!r} (expected {run_nonce!r})")

    cur_ts: float | None = prev_timestamp
    if "timestamp" in res and res["timestamp"] is not None:
        ts_v = _finite_pos(res["timestamp"])
        if ts_v is None:
            errs.append(f"{slot}: invalid or non-positive timestamp={res['timestamp']!r}")
        else:
            if prev_timestamp is not None and ts_v <= prev_timestamp:
                errs.append(f"{slot}: non-increasing/repeated timestamp {ts_v} <= previous {prev_timestamp}")
            cur_ts = ts_v

    # Warmup requirement
    req_w = max(1, int(expected_warmup))
    rep_w = res.get("warmup")
    if rep_w is None or isinstance(rep_w, bool):
        errs.append(f"{slot}: runner omitted required 'warmup' count (expected >= {req_w})")
    else:
        try:
            if int(rep_w) < req_w:
                errs.append(f"{slot}: runner reported warmup={rep_w} < required {req_w}")
        except (TypeError, ValueError):
            errs.append(f"{slot}: runner reported invalid warmup={rep_w!r}")

    # MANDATORY valid positive raw_samples_us; check iteration count; recompute median ONLY from raw samples!
    parsed_s: list[float] = []
    recomputed_med: float | None = None
    raw_s = res.get("raw_samples_us")
    if not isinstance(raw_s, list) or len(raw_s) == 0:
        errs.append(f"{slot}: runner omitted required non-empty 'raw_samples_us' list")
    else:
        for sv in raw_s:
            fv = _finite_pos(sv)
            if fv is None:
                errs.append(f"{slot}: raw_samples_us contains non-positive or non-finite value {sv!r}")
                break
            parsed_s.append(fv)
        if len(parsed_s) == len(raw_s):
            recomputed_med = float(statistics.median(parsed_s))

    # Reconcile reported `iters` against actual `len(raw_samples_us)`!
    if "iters" in res and res["iters"] is not None:
        rep_iters = res["iters"]
        if isinstance(rep_iters, bool):
            errs.append(f"{slot}: invalid boolean iters={rep_iters!r}")
        else:
            try:
                it_i = int(rep_iters)
                if it_i < 1:
                    errs.append(f"{slot}: iters={it_i} must be >= 1")
                elif parsed_s and len(parsed_s) != it_i:
                    errs.append(f"{slot}: iters={it_i} disagrees with len(raw_samples_us)={len(parsed_s)}")
            except (TypeError, ValueError):
                errs.append(f"{slot}: invalid non-integer iters={rep_iters!r}")

    # Reconcile reported `median_us` (if present) tightly against recomputed raw-sample median!
    if "median_us" in res and res["median_us"] is not None:
        rep_dur = _finite_pos(res.get("median_us"))
        if rep_dur is None:
            errs.append(f"{slot}: invalid or non-positive median_us={res.get('median_us')!r}")
        elif recomputed_med is not None:
            # Strict 0.01% formatting tolerance ONLY — rejects biased medians like 100.9 vs [100,100,100]!
            if abs(recomputed_med - rep_dur) > max(1e-6, 1e-4 * recomputed_med):
                errs.append(
                    f"{slot}: reported median_us={rep_dur} conflicts with recomputed median(raw_samples_us)={recomputed_med:.6f}"
                )

    return errs, cur_ts, recomputed_med, parsed_s, got_dev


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

    # 2. Enforce known A/B toolchains AND exact target SM compatibility for EVERY variant!
    base_tc = variants[0].get("toolchain") or spec.get("toolchain")
    for idx_v, v_obj in enumerate(variants):
        v_tc = v_obj.get("toolchain") or spec.get("toolchain")
        if not isinstance(v_tc, dict) or not v_tc:
            return {
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_TOOLCHAIN_MISMATCH",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Variant {v_obj.get('label')!r} missing required toolchain metadata (CUDA/SM/C++/flags)."],
            }
        tc_sm = v_tc.get("sm_arch")
        if not tc_sm:
            return {
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_TOOLCHAIN_MISMATCH",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Variant {v_obj.get('label')!r} toolchain missing required 'sm_arch'."],
            }
        try:
            norm_tc_sm = normalize_arch(str(tc_sm))
        except ValueError as exc:
            return {
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_TOOLCHAIN_MISMATCH",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Variant {v_obj.get('label')!r} toolchain has invalid sm_arch {tc_sm!r}: {exc}"],
            }
        if norm_tc_sm != norm_sm and base_arch(norm_tc_sm) != base_arch(norm_sm):
            return {
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_TOOLCHAIN_MISMATCH",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [
                    f"Variant {v_obj.get('label')!r} toolchain targets {norm_tc_sm!r}, incompatible with device target {norm_sm!r}."
                ],
            }
        if idx_v > 0:
            tc_res = check_ab_toolchains(base_tc, v_tc, require_known=True)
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

    run_nonce = secrets.token_hex(8)

    def _default_bench(v: dict[str, Any], slot: str, is_w: bool, fm: int) -> dict[str, Any]:
        return _subprocess_bench_exec(
            v, slot, is_w, fm, warmup_iters=max(1, int(warmup)), base_shape=base_shape, run_nonce=run_nonce
        )

    exec_bench = bench_fn or _default_bench
    by_label = {str(v["label"]): v for v in variants}
    manifest_by_label = {v["label"]: v for v in manifest["variants"]}
    labels = [str(v["label"]) for v in variants]
    base_label = labels[0]
    expected_dev_name = str(manifest["device"].get("name") or "unknown-device")
    expected_dtype = str(manifest["output_dtype"])
    expected_out_elems = int(manifest["base_output_elements"])

    # 4. Warmup phase (note: external CUDA subprocesses also receive `{warmup}` and `{run_nonce}`)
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

    # 5. Timed warm palindromic ABBA rounds with strict per-slot identity, raw-sample-only medians, actual L2, and telemetry
    schedule = build_palindromic_schedule(labels, rounds)
    execution_order: list[str] = []
    raw_samples: list[dict[str, Any]] = []
    per_round_variant_us: dict[str, list[float]] = {lbl: [] for lbl in labels}
    base_within_drifts: list[float] = []
    base_all_slots: list[float] = []
    observed_l2_bytes_list: list[int] = []
    observed_bench_device: str | None = (
        str(receipt_obj["observed_device_name"]).strip()
        if receipt_obj.get("observed_device_name")
        else None
    )
    prev_timestamp: float | None = None
    req_warmup = max(1, int(warmup))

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

            slot_errs, prev_timestamp, recomputed_med, parsed_raw_samples, got_dev = _validate_slot_identity(
                res,
                expected_label=lbl,
                expected_fn=manifest_by_label[lbl]["function_name"],
                expected_sm=norm_sm,
                expected_device_name=expected_dev_name,
                observed_device_name=observed_bench_device,
                expected_base_shape=base_shape,
                expected_dtype=expected_dtype,
                expected_output_elements=expected_out_elems,
                expected_warmup=req_warmup,
                slot=slot,
                run_nonce=run_nonce,
                prev_timestamp=prev_timestamp,
            )
            if slot_errs or recomputed_med is None:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_RUNNER_MISMATCH",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "errors": slot_errs or [f"{slot}: unable to recompute median from raw_samples_us"],
                }
            if observed_bench_device is None and got_dev:
                observed_bench_device = got_dev

            # STRICTLY REQUIRE actual runner-reported positive L2 cache size (NEVER fall back to spec L2!)
            rep_l2_raw = res.get("l2_cache_bytes")
            rep_l2_f = _finite_pos(rep_l2_raw)
            if rep_l2_f is None and res.get("l2_cache_mib") is not None:
                mib_f = _finite_pos(res.get("l2_cache_mib"))
                if mib_f is not None:
                    rep_l2_f = mib_f * 1024.0 * 1024.0
            if rep_l2_f is None:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_L2_FLUSH_UNVERIFIED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "errors": [
                        f"Timed run {slot} omitted required measured l2_cache_bytes; cannot verify cold-L2 eviction."
                    ],
                }
            rep_l2_b = int(round(rep_l2_f))
            if observed_l2_bytes_list and rep_l2_b != observed_l2_bytes_list[0]:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_L2_FLUSH_UNVERIFIED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "errors": [
                        f"Timed run {slot} reported inconsistent l2_cache_bytes={rep_l2_b} vs earlier {observed_l2_bytes_list[0]}; "
                        "device L2 must remain consistent across all timed slots."
                    ],
                }
            observed_l2_bytes_list.append(rep_l2_b)
            max_observed_l2_bytes = max(observed_l2_bytes_list)
            required_bytes_now = max(min_flush_bytes, max_observed_l2_bytes + 1)

            flushed_f = _finite_pos(res.get("l2_flushed_bytes"))
            flushed = int(round(flushed_f)) if flushed_f is not None else 0
            if flushed < required_bytes_now:
                return {
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_L2_FLUSH_UNVERIFIED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "errors": [
                        f"Timed run {slot} reported l2_flushed_bytes={flushed} < required {required_bytes_now} B "
                        f"(must exceed both 128 MiB and actual device L2 {max_observed_l2_bytes} B)."
                    ],
                }

            # ALWAYS compute inference and drift strictly from the recomputed median of `raw_samples_us`!
            dur = recomputed_med
            round_vals[lbl].append(dur)
            if lbl == base_label:
                base_all_slots.append(dur)
            raw_samples.append({
                "round": r_idx,
                "slot": slot,
                "variant": lbl,
                "device": got_dev,
                "median_us": dur,
                "recomputed_median_us": dur,
                "reported_median_us": _finite_pos(res.get("median_us")),
                "l2_cache_bytes": rep_l2_b,
                "l2_flushed_bytes": flushed,
                "warmup": int(res["warmup"]),
                "clock_sm_mhz": _finite_pos(res.get("clock_sm_mhz")),
                "clock_mem_mhz": _finite_pos(res.get("clock_mem_mhz")),
                "power_w": _finite_pos(res.get("power_w")),
                "temp_c": _finite_pos(res.get("temp_c")),
                "runner_raw_samples_us": parsed_raw_samples,
            })

        for lbl in labels:
            per_round_variant_us[lbl].append(sum(round_vals[lbl]) / len(round_vals[lbl]))
        if len(round_vals[base_label]) >= 2:
            b0, b1 = round_vals[base_label][0], round_vals[base_label][-1]
            base_within_drifts.append(abs(b1 - b0) / b0 * 100.0)

    max_observed_l2_bytes = max(observed_l2_bytes_list)
    within_drift = max(base_within_drifts, default=0.0)
    across_drift = (
        (max(base_all_slots) - min(base_all_slots)) / statistics.median(base_all_slots) * 100.0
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
    eff_cached_dev = dict(manifest["device"])
    if observed_bench_device and (not eff_cached_dev.get("name") or eff_cached_dev.get("name") == "unknown-device"):
        eff_cached_dev["name"] = observed_bench_device
    cache_entry = {
        "schema": PICK_SCHEMA,
        "spec_id": spec_id,
        "sm_arch": norm_sm,
        "device": eff_cached_dev,
        "observed_device_name": observed_bench_device,
        "toolchain": manifest.get("toolchain") or variants[0].get("toolchain"),
        "base_shape": base_shape,
        "base_output_elements": expected_out_elems,
        "output_dtype": expected_dtype,
        "workload_digest": workload_digest,
        "shapes_digest": receipt_obj["shapes_digest"],
        "manifest_sha256": manifest_sha256,
        "variant_labels": list(labels),
        "variant_hashes": {lbl: manifest_by_label[lbl]["binary_sha256"] for lbl in labels},
        "winner_label": winner_label,
        "winner_binary_sha256": winner_sha,
        "baseline_label": base_label,
        "diff_receipt_sha256": receipt_obj["receipt_sha256"],
        "l2_flush_mib": eff_flush_mib,
        "actual_l2_bytes_observed": max_observed_l2_bytes,
        "rounds": len(schedule),
        "warmup": req_warmup,
        "run_nonce": run_nonce,
        "winner_stats": winner_stats,
        "picked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    cache_entry["entry_sha256"] = _compute_cache_entry_sha256(cache_entry)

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
