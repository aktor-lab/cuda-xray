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
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import shlex
import statistics
import subprocess
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:
    fcntl = None  # type: ignore[assignment]

from .arch_check import binding_errors, memory_pressure_error, normalize_host_isa
from .chip_profiles import ChipProfile, base_arch, normalize_arch, required_l2_flush_mib, resolve_chip_profile
from .methodology import evaluate_control_variance
from .diff_tester import (
    TENSOR_HASH_KEYS,
    _canonical_digest,
    build_canonical_spec_manifest,
    reconcile_device_index,
    reconcile_device_uuid,
    require_strict_int,
    resolve_argv0_executable,
    validate_cuda_uuid,
    validate_device_name,
    verify_diff_receipt,
)
from .gpu_guard import check_gpu_status
from .stats import holm_bonferroni_adjust, paired_speedup_stats
from .telemetry_collector import TelemetryCollector, ensure_pci_bus_id_env, resolve_binary_sha256
from .toolchain import check_ab_toolchains

PICK_SCHEMA = "cuda-xray-pick/3"
CACHE_SCHEMA = "cuda-xray-pick-cache/3"
CACHE_ENV = "CUDA_XRAY_PICK_CACHE"
DEFAULT_CACHE = "~/.cuda-xray/pick.json"
# Documented wall-clock rounding/serialization tolerance between controller `time.time()` and runner `%.6f` timestamps.
CLOCK_PRECISION_TOLERANCE_S = 0.005

DISCRETE_PICK_TELEMETRY_DEFAULTS: dict[str, float] = {
    "max_clock_drift_pct": 2.0,
    "max_power_drift_pct": 10.0,
    "max_temp_drift_c": 5.0,
}
GB10_PICK_TELEMETRY_DEFAULTS: dict[str, float] = {
    "max_clock_drift_pct": 5.0,
    "max_power_drift_pct": 50.0,
    "max_temp_drift_c": 10.0,
}
GB10_NCU_MEMORY_COUNTER_NOTE = (
    "GB10 (gb20b / sm_121a) unified-memory SoC lacks dram__* NCU counters; "
    "compute off-L2 sysmem read bytes via lts__d_sectors_fill_sysmem.sum * 32."
)


def is_gb10_pick_target(
    *,
    chip: str | None = None,
    expected_chip: str | None = None,
    device: dict[str, Any] | None = None,
    receipt: dict[str, Any] | None = None,
    sm_arch: str | None = None,
) -> bool:
    """Return True when the pick target is GB10 / DGX Spark (`chip == 'gb10'` or `sm_121`/`sm_121a`)."""
    for cand_chip in (
        chip,
        expected_chip,
        (device or {}).get("chip") if isinstance(device, dict) else None,
        (receipt or {}).get("observed_chip") if isinstance(receipt, dict) else None,
    ):
        if not cand_chip:
            continue
        s = str(cand_chip).strip().lower()
        if s in ("gb10", "gb20b", "dgx_spark", "dgx spark", "nvidia dgx spark"):
            return True
        try:
            prof = resolve_chip_profile(str(cand_chip))
            if prof.chip_id == "gb10" or base_arch(prof.arch) == "sm_121":
                return True
        except ValueError:
            pass
    if sm_arch:
        try:
            if base_arch(normalize_arch(str(sm_arch))) == "sm_121":
                return True
        except ValueError:
            pass
    dname = str((device or {}).get("name") or "").strip().lower() if isinstance(device, dict) else ""
    if "gb10" in dname or "gb20b" in dname or "dgx spark" in dname:
        return True
    return False


def resolve_pick_telemetry_thresholds(
    *,
    chip: str | None = None,
    expected_chip: str | None = None,
    device: dict[str, Any] | None = None,
    receipt: dict[str, Any] | None = None,
    sm_arch: str | None = None,
    max_clock_drift_pct: float | None = None,
    max_power_drift_pct: float | None = None,
    max_temp_drift_c: float | None = None,
    max_timing_drift_pct: float = 2.0,
) -> dict[str, Any]:
    """Resolve chip-aware ABBA telemetry drift thresholds (GB10 SoC vs discrete GPU) without weakening timing drift."""
    is_gb10 = is_gb10_pick_target(
        chip=chip,
        expected_chip=expected_chip,
        device=device,
        receipt=receipt,
        sm_arch=sm_arch,
    )
    base_defaults = GB10_PICK_TELEMETRY_DEFAULTS if is_gb10 else DISCRETE_PICK_TELEMETRY_DEFAULTS
    eff_clock = float(base_defaults["max_clock_drift_pct"] if max_clock_drift_pct is None else max_clock_drift_pct)
    eff_power = float(base_defaults["max_power_drift_pct"] if max_power_drift_pct is None else max_power_drift_pct)
    eff_temp = float(base_defaults["max_temp_drift_c"] if max_temp_drift_c is None else max_temp_drift_c)
    eff_timing = float(max_timing_drift_pct)
    return {
        "is_gb10": is_gb10,
        "profile": "gb10_soc" if is_gb10 else "discrete_gpu",
        "max_clock_drift_pct": eff_clock,
        "max_power_drift_pct": eff_power,
        "max_temp_drift_c": eff_temp,
        "max_timing_drift_pct": eff_timing,
        "ncu_memory_counter_note": GB10_NCU_MEMORY_COUNTER_NOTE if is_gb10 else None,
    }

BenchExecFn = Callable[[dict[str, Any], str, bool, int], "dict[str, Any]"]
TelemetryFn = Callable[[str], "dict[str, Any]"]


def _resolve_cache_path(cache_path: Path | str | None = None) -> Path:
    raw = str(cache_path) if cache_path is not None else os.environ.get(CACHE_ENV, DEFAULT_CACHE)
    return Path(raw).expanduser().resolve()


def _snapshot_file_sha256(path: Path) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, None
    return True, hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def _locked_cache(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = path.with_suffix(path.suffix + ".lock")
    if fcntl is not None:
        with lock_file.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return
    # Cross-platform fallback (e.g. native Windows) using exclusive atomic lockfile creation.
    deadline = time.monotonic() + 30.0
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for cache lockfile {lock_file}")
            time.sleep(0.02)
    try:
        yield
    finally:
        try:
            lock_file.unlink()
        except OSError:
            pass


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
    if not isinstance(dev, dict) or not dev.get("sm_arch"):
        return False
    dev_name_ok, dev_name_err = validate_device_name(dev.get("name"), "device.name")
    if dev_name_err is not None or dev_name_ok is None:
        return False
    if entry.get("observed_device_name") is not None:
        obs_dn, obs_dn_err = validate_device_name(entry.get("observed_device_name"), "observed_device_name")
        if obs_dn_err is not None or obs_dn is None:
            return False
        if dev_name_ok != "unknown-device" and obs_dn != dev_name_ok:
            return False

    dev_uuid, dev_uuid_err = reconcile_device_uuid(dev, keys=("device_uuid", "uuid"), required=False, prefix="device.")
    if dev_uuid_err is not None:
        return False
    obs_uuid: str | None = None
    if "observed_device_uuid" in entry and entry["observed_device_uuid"] is not None:
        obs_uuid, obs_uuid_err = validate_cuda_uuid(entry["observed_device_uuid"], "observed_device_uuid")
        if obs_uuid_err is not None or obs_uuid is None:
            return False
        if dev_uuid is not None and obs_uuid != dev_uuid:
            return False
    elif dev_uuid is not None:
        obs_uuid = dev_uuid
    if obs_uuid is None:
        return False

    dev_idx, dev_idx_err = reconcile_device_index(dev, keys=("device_index", "index"), required=False, prefix="device.")
    if dev_idx_err is not None:
        return False
    obs_idx: int | None = None
    if "observed_device_index" in entry and entry["observed_device_index"] is not None:
        obs_idx, obs_idx_err = require_strict_int(entry["observed_device_index"], "observed_device_index", min_val=0)
        if obs_idx_err is not None or obs_idx is None:
            return False
        if dev_idx is not None and obs_idx != dev_idx:
            return False
    elif dev_idx is not None:
        obs_idx = dev_idx
    if obs_idx is None:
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


def _matches_arch(expected: str | None, actual: str) -> bool:
    try:
        return expected is None or normalize_arch(expected) == actual
    except ValueError:
        return False


def read_pick(
    *,
    spec_id: str,
    sm_arch: str,
    workload_digest: str,
    expected_winner_sha256: str,
    manifest_sha256: str | None = None,
    spec: dict[str, Any] | None = None,
    expected_host_isa: str | None = None,
    expected_chip: str | None = None,
    expected_arch: str | None = None,
    expected_device_uuid: str | None = None,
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

    if not _matches_arch(expected_arch, norm_sm):
        return None
    if expected_device_uuid is not None and entry.get("observed_device_uuid") != expected_device_uuid:
        return None
    # Legacy v3 entries can have a declared device.chip but no observations.
    # Explicit expectations always require the new top-level bindings.
    if binding_errors(entry.get("host_isa"), entry.get("chip"), norm_sm,
                      expected_host_isa=expected_host_isa, expected_chip=expected_chip):
        return None
    if "host_isa" in entry or "chip" in entry:
        for dev in (entry["device"], spec_manifest["device"] if spec is not None else {}):
            if binding_errors(entry.get("host_isa"), entry.get("chip"), norm_sm,
                              expected_host_isa=dev.get("host_isa"), expected_chip=dev.get("chip")):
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
    if spec is not None:
        sdev = (spec.get("device") or {}) if isinstance(spec, dict) else {}
        suuid, suuid_err = reconcile_device_uuid(sdev, keys=("device_uuid", "uuid"), required=False, prefix="spec.device.")
        if suuid_err is not None:
            return None
        edev = entry.get("device") if isinstance(entry.get("device"), dict) else {}
        edev_uuid, _ = reconcile_device_uuid(edev, keys=("device_uuid", "uuid"), required=False)
        euuid = entry.get("observed_device_uuid") if entry.get("observed_device_uuid") is not None else edev_uuid
        if suuid is not None and euuid != suuid:
            return None
        sidx, sidx_err = reconcile_device_index(sdev, keys=("device_index", "index"), required=False, prefix="spec.device.")
        if sidx_err is not None:
            return None
        edev_idx, _ = reconcile_device_index(edev, keys=("device_index", "index"), required=False)
        eidx = entry.get("observed_device_index") if entry.get("observed_device_index") is not None else edev_idx
        if sidx is not None and eidx != sidx:
            return None
    if eff_toolchain is not None:
        tc_chk = check_ab_toolchains(entry.get("toolchain"), eff_toolchain, require_known=True)
        if not tc_chk["ok"]:
            return None
    return entry


def build_palindromic_schedule(
    labels: Sequence[str],
    rounds: int,
    *,
    rotate: bool = False,
) -> list[list[str]]:
    """Build warm palindromic ABBA schedule per round: [V0..Vk-1, Vk-1..V0].

    When `rotate=True`, shifts the starting variant cyclically each round (`r % len(labels)`)
    before forming the palindrome, balancing first-slot ordering effects across rounds while
    preserving palindromic drift cancellation within every round.
    """
    fwd = list(labels)
    n_rounds = max(1, int(rounds))
    if not rotate or len(fwd) < 2:
        rev = list(reversed(fwd))
        return [fwd + rev for _ in range(n_rounds)]
    sched: list[list[str]] = []
    k = len(fwd)
    for r_idx in range(n_rounds):
        shift = r_idx % k
        rot = fwd[shift:] + fwd[:shift]
        sched.append(rot + list(reversed(rot)))
    return sched


def _subprocess_bench_exec(
    variant: dict[str, Any],
    slot_name: str,
    is_warmup: bool,
    l2_flush_mib: int,
    *,
    warmup_iters: int = 5,
    base_shape: dict[str, Any] | None = None,
    run_nonce: str = "",
    expected_subs: dict[str, str] | None = None,
    expected_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    cmd_tmpl = variant.get("bench_cmd") or variant.get("cmd")
    if not cmd_tmpl:
        return {"ok": False, "error": f"variant {variant.get('label')!r} missing 'bench_cmd'"}
    tokens = shlex.split(cmd_tmpl) if isinstance(cmd_tmpl, str) else [str(t) for t in cmd_tmpl]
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
    for k, v in (expected_subs or {}).items():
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

    child_env = ensure_pci_bus_id_env(os.environ.copy())
    child_env["CUDA_XRAY_SLOT"] = slot_name
    if run_nonce:
        child_env["CUDA_XRAY_RUN_NONCE"] = run_nonce
    for ek, ev in (expected_env or {}).items():
        child_env[str(ek)] = str(ev)

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False, env=child_env)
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


PAIRED_METRIC_KEYS: tuple[str, ...] = ("ms_per_round", "tau", "tok_s", "wall_agg")
_RE_PTX_ATOMIC_GLOBAL_ADD = re.compile(r"\b(?:atom|red)(?:\.[A-Za-z0-9_]+)*\.global(?:\.[A-Za-z0-9_]+)*\.add\b")


def summarize_paired_metrics(
    samples: Sequence[Mapping[str, Any]],
    *,
    base_label: str | None = None,
    ptx_text: str | None = None,
    tau_cv_warn_pct: float = 2.5,
) -> dict[str, Any]:
    """Summarize paired speculative-decoding / latency metrics (`ms_per_round`, `tau`, `tok_s`, `wall_agg`).

    Analyzes hardware `ms_per_round` independently from acceptance length `tau` and `tok_s`, and
    emits `NON_DETERMINISTIC_TAU_WARNING` when `CV(tau) > 2.5%` across repeated slots of the same
    arm or when `atom.global.add` / `red.global.add` appears in modified PTX.
    """
    by_variant: dict[str, dict[str, list[float]]] = {}
    variant_order: list[str] = []
    any_present = False
    for s in samples:
        v = str(s.get("variant") or s.get("label") or "default")
        if v not in by_variant:
            variant_order.append(v)
            by_variant[v] = {k: [] for k in PAIRED_METRIC_KEYS}
        pm = s.get("paired_metrics") if isinstance(s.get("paired_metrics"), Mapping) else {}
        for k in PAIRED_METRIC_KEYS:
            raw_v = pm.get(k) if k in pm else s.get(k)
            fv = _finite_pos(raw_v)
            if fv is not None:
                by_variant[v][k].append(fv)
                any_present = True

    warnings: list[dict[str, Any]] = []
    per_variant: dict[str, dict[str, Any]] = {}
    high_cv_variants: list[dict[str, Any]] = []
    for v in variant_order:
        v_summary: dict[str, Any] = {}
        for k in PAIRED_METRIC_KEYS:
            vals = by_variant[v][k]
            if not vals:
                continue
            mean_v = float(statistics.mean(vals))
            med_v = float(statistics.median(vals))
            std_v = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
            cv_pct = (std_v / mean_v * 100.0) if (mean_v > 0.0 and len(vals) >= 2) else 0.0
            v_summary[k] = {
                "samples": [round(x, 6) for x in vals],
                "mean": round(mean_v, 6),
                "median": round(med_v, 6),
                "std": round(std_v, 6),
                "cv_pct": round(cv_pct, 3),
            }
            if k == "tau" and len(vals) >= 2 and cv_pct > float(tau_cv_warn_pct):
                high_cv_variants.append({"variant": v, "tau_cv_pct": round(cv_pct, 3), "tau_samples": vals})
        if v_summary:
            per_variant[v] = v_summary

    atomic_add_in_ptx = bool(ptx_text and _RE_PTX_ATOMIC_GLOBAL_ADD.search(ptx_text))
    if high_cv_variants:
        desc = ", ".join(f"{x['variant']} CV(tau)={x['tau_cv_pct']:.2f}%" for x in high_cv_variants)
        warnings.append({
            "code": "NON_DETERMINISTIC_TAU_WARNING",
            "severity": "WARNING",
            "message": (
                f"Non-deterministic speculative acceptance length `tau` detected across identical slots "
                f"({desc} > {tau_cv_warn_pct:.1f}% threshold). Judge hardware speedup from `ms_per_round` "
                "rather than noisy `tok_s` greedy-flip swings."
            ),
            "variants": high_cv_variants,
        })
    if atomic_add_in_ptx:
        warnings.append({
            "code": "NON_DETERMINISTIC_TAU_WARNING",
            "severity": "WARNING",
            "message": (
                "Detected `atom.global.add` / `red.global.add` in PTX: non-deterministic floating-point "
                "reduction order can cause 1-ULP greedy token flips (`tau` variance). Evaluate hardware "
                "speedup via `ms_per_round` alongside `tau` and `tok_s`."
            ),
            "ptx_atomic_global_add": True,
        })

    deltas_vs_base: dict[str, dict[str, Any]] = {}
    eff_base = base_label if (base_label and base_label in per_variant) else (variant_order[0] if variant_order else None)
    if eff_base and eff_base in per_variant:
        b_sum = per_variant[eff_base]
        for v in variant_order:
            if v == eff_base or v not in per_variant:
                continue
            c_sum = per_variant[v]
            d_rec: dict[str, Any] = {}
            for k in PAIRED_METRIC_KEYS:
                if k in b_sum and k in c_sum and b_sum[k]["median"] > 0.0:
                    bm = b_sum[k]["median"]
                    cm = c_sum[k]["median"]
                    pct = (cm - bm) / bm * 100.0
                    d_rec[f"{k}_delta_pct"] = round(pct, 3)
                    if k == "ms_per_round":
                        d_rec["hw_speedup_pct"] = round((bm - cm) / bm * 100.0, 3)
            if d_rec:
                deltas_vs_base[v] = d_rec

    return {
        "present": any_present or atomic_add_in_ptx,
        "baseline_label": eff_base,
        "per_variant": per_variant,
        "deltas_vs_baseline": deltas_vs_base,
        "atomic_global_add_detected": atomic_add_in_ptx,
        "non_deterministic_tau": bool(warnings),
        "warnings": warnings,
    }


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
    explicit_clock_drift_limit: bool = False,
) -> dict[str, Any]:
    """Validate fresh finite telemetry on every slot and reject clock, power, thermal, or timing drift."""
    clocks: list[float] = []
    temps: list[float] = []
    missing_slots: list[str] = []
    variant_order: list[str] = []
    variant_slot_mean_powers: dict[str, list[float]] = {}
    variant_slot_min_powers: dict[str, list[float]] = {}
    variant_slot_max_powers: dict[str, list[float]] = {}
    variant_slot_us: dict[str, list[float]] = {}

    for idx, s in enumerate(samples):
        v_key = str(s.get("variant") or s.get("label") or "default")
        if v_key not in variant_slot_mean_powers:
            variant_order.append(v_key)
            variant_slot_mean_powers[v_key] = []
            variant_slot_min_powers[v_key] = []
            variant_slot_max_powers[v_key] = []
            variant_slot_us[v_key] = []
        s_us = _finite_pos(s.get("median_us"))
        if s_us is not None:
            variant_slot_us[v_key].append(s_us)

        raw_readings = s.get("telemetry_samples")
        if isinstance(raw_readings, list) and len(raw_readings) > 0:
            slot_ok = True
            slot_powers: list[float] = []
            for r_obj in raw_readings:
                if not isinstance(r_obj, dict):
                    slot_ok = False
                    break
                rc = _finite_pos(r_obj.get("clock_sm_mhz"))
                rp = _finite_pos(r_obj.get("power_w"))
                rt = _finite_pos(r_obj.get("temp_c"))
                if rc is None or rp is None or rt is None:
                    slot_ok = False
                    break
                clocks.append(rc)
                slot_powers.append(rp)
                temps.append(rt)
            if slot_powers:
                variant_slot_mean_powers[v_key].append(float(statistics.mean(slot_powers)))
                variant_slot_min_powers[v_key].append(float(min(slot_powers)))
                variant_slot_max_powers[v_key].append(float(max(slot_powers)))
            if not slot_ok:
                missing_slots.append(str(s.get("slot") or f"slot_{idx}"))
        else:
            c = _finite_pos(s.get("clock_sm_mhz"))
            p = _finite_pos(s.get("power_w"))
            t = _finite_pos(s.get("temp_c"))
            if c is not None:
                clocks.append(c)
            if p is not None:
                variant_slot_mean_powers[v_key].append(p)
                variant_slot_min_powers[v_key].append(p)
                variant_slot_max_powers[v_key].append(p)
            if t is not None:
                temps.append(t)
            if c is None or p is None or t is None:
                missing_slots.append(str(s.get("slot") or f"slot_{idx}"))

    violations: list[str] = []
    drift_warnings: list[str] = []
    telemetry_complete = len(missing_slots) == 0 and len(samples) > 0
    if require_hardware_telemetry and not telemetry_complete:
        violations.append(
            f"Missing fresh finite hardware telemetry (clock_sm_mhz/power_w/temp_c) on {len(missing_slots)}/{len(samples)} timed slots"
        )

    eff_timing_drift = max(
        float(within_round_timing_drift_pct or 0.0),
        float(across_round_timing_drift_pct or 0.0),
    )
    has_timing_drift_metrics = (
        within_round_timing_drift_pct is not None and across_round_timing_drift_pct is not None
    )
    temp_ok_for_relax = (
        (not temps or max(temps) <= max_temp_c)
        and (len(temps) < 2 or (max(temps) - min(temps)) <= max_temp_drift_c)
    )

    clock_drift_pct: float | None = None
    clock_drift_relaxed = False
    if len(clocks) >= 2:
        med_c = statistics.median(clocks)
        clock_drift_pct = (max(clocks) - min(clocks)) / med_c * 100.0
        if clock_drift_pct > max_clock_drift_pct:
            # Clean unlocked-desktop handling: on non-clock-locked workstation GPUs, a single
            # 1-2 bin boost step (<= 3.0% SM clock jitter) does NOT invalidate ABBA timing when
            # both within-round and across-round baseline timing drift are < 0.5% and thermals are stable.
            if (
                not explicit_clock_drift_limit
                and has_timing_drift_metrics
                and eff_timing_drift < 0.5
                and clock_drift_pct <= 3.0
                and temp_ok_for_relax
            ):
                clock_drift_relaxed = True
                drift_warnings.append(
                    f"Unlocked-desktop SM clock jitter {clock_drift_pct:.4f}% "
                    f"({min(clocks):.0f}-{max(clocks):.0f} MHz <= 3.0000%) accepted because "
                    f"ABBA timing drift {eff_timing_drift:.4f}% < 0.5000% (pass --max-clock-drift-pct to override)."
                )
            else:
                violations.append(
                    f"SM clock drift {clock_drift_pct:.4f}% ({min(clocks):.0f}-{max(clocks):.0f} MHz) > {max_clock_drift_pct:.4f}%"
                )

    # Per-variant across-round power drift on slot means (avoids false REJECTED_DRIFT from
    # intra-slot prefill+decode phase swings or cross-arm Tensor Core vs scalar power differences).
    per_variant_power_drift: dict[str, float] = {}
    per_variant_mean_power_w: dict[str, float] = {}
    worst_var: str | None = None
    worst_var_range: tuple[float, float] | None = None
    for v_key in variant_order:
        p_means = variant_slot_mean_powers.get(v_key) or []
        p_mins = variant_slot_min_powers.get(v_key) or []
        p_maxs = variant_slot_max_powers.get(v_key) or []
        if p_means:
            per_variant_mean_power_w[v_key] = round(float(statistics.mean(p_means)), 3)
        if len(p_means) >= 2:
            med_v = float(statistics.median(p_means))
            if med_v > 0.0:
                mean_drift = (max(p_means) - min(p_means)) / med_v * 100.0
                min_env_drift = (max(p_mins) - min(p_mins)) / med_v * 100.0 if len(p_mins) >= 2 else 0.0
                max_env_drift = (max(p_maxs) - min(p_maxs)) / med_v * 100.0 if len(p_maxs) >= 2 else 0.0
                v_drift = max(mean_drift, min_env_drift, max_env_drift)
                per_variant_power_drift[v_key] = round(v_drift, 4)
                if worst_var is None or v_drift > per_variant_power_drift.get(worst_var, -1.0):
                    worst_var = v_key
                    worst_var_range = (min(p_mins or p_means), max(p_maxs or p_means))

    power_drift_pct: float | None = None
    if per_variant_power_drift:
        power_drift_pct = max(per_variant_power_drift.values())
        if power_drift_pct > max_power_drift_pct:
            lo_w, hi_w = worst_var_range if worst_var_range is not None else (0.0, 0.0)
            violations.append(
                f"Power drift {power_drift_pct:.4f}% in variant `{worst_var}` "
                f"({lo_w:.1f}-{hi_w:.1f} W across slots) > {max_power_drift_pct:.4f}%"
            )
    elif any(variant_slot_mean_powers.values()):
        power_drift_pct = 0.0

    # Informative cross-variant power & perf/watt telemetry (NEVER a drift violation!)
    cross_variant_power_delta_w: dict[str, float] = {}
    cross_variant_power_delta_pct: dict[str, float] = {}
    perf_per_watt_delta_pct: dict[str, float] = {}
    if len(variant_order) >= 2:
        base_v = variant_order[0]
        base_w = per_variant_mean_power_w.get(base_v)
        base_us_list = variant_slot_us.get(base_v) or []
        base_med_us = float(statistics.median(base_us_list)) if base_us_list else None
        if base_w is not None and base_w > 0.0:
            for cand_v in variant_order[1:]:
                cand_w = per_variant_mean_power_w.get(cand_v)
                if cand_w is not None and cand_w > 0.0:
                    cross_variant_power_delta_w[cand_v] = round(cand_w - base_w, 3)
                    cross_variant_power_delta_pct[cand_v] = round((cand_w - base_w) / base_w * 100.0, 2)
                    cand_us_list = variant_slot_us.get(cand_v) or []
                    cand_med_us = float(statistics.median(cand_us_list)) if cand_us_list else None
                    if base_med_us is not None and cand_med_us is not None and cand_med_us > 0.0:
                        # Perf/watt = (1 / latency) / power => ratio = (base_us * base_w) / (cand_us * cand_w)
                        ppw_ratio = (base_med_us * base_w) / (cand_med_us * cand_w)
                        perf_per_watt_delta_pct[cand_v] = round((ppw_ratio - 1.0) * 100.0, 2)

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

    return {
        "ok": len(violations) == 0,
        "telemetry_complete": telemetry_complete,
        "clock_drift_pct": clock_drift_pct,
        "clock_drift_relaxed": clock_drift_relaxed,
        "power_drift_pct": power_drift_pct,
        "power_drift_scope": "per_variant_across_rounds",
        "per_variant_power_drift_pct": per_variant_power_drift,
        "per_variant_mean_power_w": per_variant_mean_power_w,
        "cross_variant_power_delta_w": cross_variant_power_delta_w,
        "cross_variant_power_delta_pct": cross_variant_power_delta_pct,
        "perf_per_watt_delta_pct": perf_per_watt_delta_pct,
        "temp_drift_c": temp_drift_c,
        "max_temp_c_observed": max_temp_obs,
        "within_round_timing_drift_pct": within_round_timing_drift_pct,
        "across_round_timing_drift_pct": across_round_timing_drift_pct,
        "timing_drift_pct": eff_timing_drift,
        "warnings": drift_warnings,
        "violations": violations,
    }


def validate_slot_telemetry(
    res: dict[str, Any],
    *,
    slot: str,
    expected_device_uuid: str | None,
    measurement_start_s: float | None,
    measurement_end_s: float | None,
    invocation_start_s: float,
    invocation_end_s: float,
    require_raw_telemetry: bool = False,
) -> tuple[list[str], bool, dict[str, float] | None]:
    """Shared strict CUDA UUID-matched, in-window raw telemetry reconciliation for `pick` slots.

    Validates:
      - `telemetry_device_uuid` matches `expected_device_uuid`
      - non-empty `telemetry_sample_intervals_s` wholly inside BOTH `[measurement_start_s, measurement_end_s]`
        AND `[invocation_start_s - tol, invocation_end_s + tol]`
      - `telemetry_timestamps_s` length matches `telemetry_sample_intervals_s` and each timestamp lies inside its
        corresponding `[t_req_s, t_ack_s]` reading interval (rejecting unrelated timestamps!)
      - `telemetry_sample_count == len(telemetry_samples) == len(telemetry_sample_intervals_s)`
      - every per-reading dict in `telemetry_samples` matches `expected_device_uuid`, matches its interval, and
        carries finite positive `clock_sm_mhz`, `power_w`, and `temp_c`
      - reported summary `clock_sm_mhz` (median), `power_w` (median), `temp_c` (max) agree with raw-derived values!
    """
    errs: list[str] = []
    m_start = measurement_start_s
    m_end = measurement_end_s
    got_dev_uuid = expected_device_uuid
    telem_block = res.get("telemetry") if isinstance(res.get("telemetry"), dict) else {}
    has_raw_samples_field = (
        "telemetry_samples" in res
        or (isinstance(telem_block, dict) and "samples" in telem_block)
    )
    has_hw_telem = (
        any(_finite_pos(res.get(tk)) is not None for tk in ("clock_sm_mhz", "power_w", "temp_c"))
        or has_raw_samples_field
        or require_raw_telemetry
    )
    telem_provenance_ok = False
    derived_telem_summary: dict[str, float] | None = None
    if not has_hw_telem:
        return errs, telem_provenance_ok, derived_telem_summary

    telem_uuid_fields: dict[str, Any] = {}
    if "telemetry_device_uuid" in res:
        telem_uuid_fields["telemetry_device_uuid"] = res["telemetry_device_uuid"]
    if isinstance(telem_block, dict):
        if "device_uuid" in telem_block:
            telem_uuid_fields["telemetry.device_uuid"] = telem_block["device_uuid"]
        if "uuid" in telem_block:
            telem_uuid_fields["telemetry.uuid"] = telem_block["uuid"]
    telem_uuid, tuuid_err = reconcile_device_uuid(
        telem_uuid_fields,
        keys=("telemetry_device_uuid", "telemetry.device_uuid", "telemetry.uuid"),
        required=True,
    )
    if tuuid_err is not None or telem_uuid is None:
        errs.append(f"{slot}: telemetry invalid/missing {tuuid_err}")
    elif got_dev_uuid and telem_uuid != got_dev_uuid:
        errs.append(
            f"{slot}: telemetry device_uuid={telem_uuid!r} does not match measured runner device_uuid={got_dev_uuid!r}"
        )

    has_top_iv = "telemetry_sample_intervals_s" in res and res["telemetry_sample_intervals_s"] is not None
    has_blk_iv = isinstance(telem_block, dict) and "sample_intervals_s" in telem_block and telem_block["sample_intervals_s"] is not None
    if has_top_iv and has_blk_iv and res["telemetry_sample_intervals_s"] != telem_block["sample_intervals_s"]:
        errs.append(f"{slot}: conflicting telemetry_sample_intervals_s vs telemetry.sample_intervals_s")
    raw_intervals = (
        res["telemetry_sample_intervals_s"]
        if has_top_iv
        else (telem_block.get("sample_intervals_s") if has_blk_iv else None)
    )
    parsed_iv: list[tuple[float, float]] = []
    bad_iv = False
    if not isinstance(raw_intervals, list) or len(raw_intervals) == 0:
        errs.append(
            f"{slot}: telemetry omitted required 'telemetry_sample_intervals_s' "
            "([query_start_s, query_end_s] pairs proving complete acquisition within measured interval)"
        )
        bad_iv = True
    else:
        for pair in raw_intervals:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                errs.append(f"{slot}: telemetry_sample_intervals_s entry must be [start_s, end_s], got {pair!r}")
                bad_iv = True
                break
            t_req = _finite_pos(pair[0])
            t_ack = _finite_pos(pair[1])
            if t_req is None or t_ack is None or t_ack < t_req:
                errs.append(f"{slot}: telemetry_sample_intervals_s contains invalid interval {pair!r}")
                bad_iv = True
                break
            parsed_iv.append((t_req, t_ack))
        if not bad_iv and m_start is not None and m_end is not None:
            out_of_win = [
                (a, b) for (a, b) in parsed_iv
                if not (
                    m_start <= a <= b <= m_end
                    and invocation_start_s - CLOCK_PRECISION_TOLERANCE_S <= a <= b <= invocation_end_s + CLOCK_PRECISION_TOLERANCE_S
                )
            ]
            if out_of_win:
                errs.append(
                    f"{slot}: stale or out-of-window telemetry acquisition interval(s) {out_of_win} outside "
                    f"measured [{m_start:.6f}, {m_end:.6f}] / controller [{invocation_start_s:.6f}, {invocation_end_s:.6f}]"
                )
                bad_iv = True

    raw_ts_list = (
        res["telemetry_timestamps_s"]
        if ("telemetry_timestamps_s" in res and res["telemetry_timestamps_s"] is not None)
        else (telem_block.get("timestamps_s") if isinstance(telem_block, dict) else None)
    )
    parsed_ts: list[float] = []
    if raw_ts_list is not None:
        if not isinstance(raw_ts_list, list) or (parsed_iv and len(raw_ts_list) != len(parsed_iv)):
            errs.append(f"{slot}: telemetry_timestamps_s length conflicts with telemetry_sample_intervals_s")
            bad_iv = True
        elif m_start is not None and m_end is not None:
            for idx_ts, ts_item in enumerate(raw_ts_list):
                tf = _finite_pos(ts_item)
                if tf is None or not (
                    m_start <= tf <= m_end
                    and invocation_start_s - CLOCK_PRECISION_TOLERANCE_S <= tf <= invocation_end_s + CLOCK_PRECISION_TOLERANCE_S
                ):
                    errs.append(f"{slot}: stale or invalid telemetry_timestamps_s entry {ts_item!r}")
                    bad_iv = True
                    break
                if idx_ts < len(parsed_iv):
                    iv0, iv1 = parsed_iv[idx_ts]
                    if not (iv0 - 1e-4 <= tf <= iv1 + 1e-4):
                        errs.append(
                            f"{slot}: telemetry_timestamps_s[{idx_ts}]={tf:.6f} disagrees with "
                            f"telemetry_sample_intervals_s[{idx_ts}]=[{iv0:.6f}, {iv1:.6f}]"
                        )
                        bad_iv = True
                        break
                parsed_ts.append(tf)

    raw_samples_list = (
        res["telemetry_samples"]
        if "telemetry_samples" in res
        else (telem_block.get("samples") if isinstance(telem_block, dict) and "samples" in telem_block else None)
    )
    if has_raw_samples_field or require_raw_telemetry:
        if not isinstance(raw_samples_list, list) or len(raw_samples_list) == 0:
            errs.append(f"{slot}: telemetry_samples must be a non-empty list of validated per-reading NVML dicts")
            bad_iv = True
        else:
            if parsed_iv and len(raw_samples_list) != len(parsed_iv):
                errs.append(
                    f"{slot}: len(telemetry_samples)={len(raw_samples_list)} != len(telemetry_sample_intervals_s)={len(parsed_iv)}"
                )
                bad_iv = True
            if "telemetry_sample_count" in res and res["telemetry_sample_count"] is not None:
                got_sc, sc_err = require_strict_int(res["telemetry_sample_count"], "telemetry_sample_count", min_val=1)
                if sc_err is not None or got_sc != len(raw_samples_list):
                    errs.append(
                        f"{slot}: telemetry_sample_count={res['telemetry_sample_count']!r} != len(telemetry_samples)={len(raw_samples_list)}"
                    )
                    bad_iv = True
            raw_clks: list[float] = []
            raw_pwrs: list[float] = []
            raw_tmps: list[float] = []
            for idx_r, sr in enumerate(raw_samples_list):
                if not isinstance(sr, dict):
                    errs.append(f"{slot}: telemetry_samples[{idx_r}] must be an object")
                    bad_iv = True
                    break
                sr_uuid, sr_uerr = reconcile_device_uuid(sr, keys=("uuid", "device_uuid"), required=True, prefix=f"telemetry_samples[{idx_r}].")
                if sr_uerr is not None or sr_uuid is None:
                    errs.append(f"{slot}: {sr_uerr}")
                    bad_iv = True
                    break
                if got_dev_uuid and sr_uuid != got_dev_uuid:
                    errs.append(
                        f"{slot}: telemetry_samples[{idx_r}] uuid={sr_uuid!r} != measured runner device_uuid={got_dev_uuid!r}"
                    )
                    bad_iv = True
                    break
                sr_t0 = _finite_pos(sr.get("t_req_s"))
                sr_t1 = _finite_pos(sr.get("t_ack_s"))
                if sr_t0 is None or sr_t1 is None or sr_t1 < sr_t0:
                    errs.append(f"{slot}: telemetry_samples[{idx_r}] invalid [t_req_s, t_ack_s]=[{sr.get('t_req_s')!r}, {sr.get('t_ack_s')!r}]")
                    bad_iv = True
                    break
                if m_start is not None and m_end is not None and not (
                    m_start <= sr_t0 <= sr_t1 <= m_end
                    and invocation_start_s - CLOCK_PRECISION_TOLERANCE_S <= sr_t0 <= sr_t1 <= invocation_end_s + CLOCK_PRECISION_TOLERANCE_S
                ):
                    errs.append(
                        f"{slot}: telemetry_samples[{idx_r}] window [{sr_t0:.6f}, {sr_t1:.6f}] falls outside "
                        f"measured [{m_start:.6f}, {m_end:.6f}] / controller [{invocation_start_s:.6f}, {invocation_end_s:.6f}]"
                    )
                    bad_iv = True
                    break
                if idx_r < len(parsed_iv):
                    iv0, iv1 = parsed_iv[idx_r]
                    if abs(iv0 - sr_t0) > 1e-4 or abs(iv1 - sr_t1) > 1e-4:
                        errs.append(
                            f"{slot}: telemetry_samples[{idx_r}] interval [{sr_t0}, {sr_t1}] conflicts with telemetry_sample_intervals_s[{idx_r}]=[{iv0}, {iv1}]"
                        )
                        bad_iv = True
                        break
                if idx_r < len(parsed_ts) and not (sr_t0 - 1e-4 <= parsed_ts[idx_r] <= sr_t1 + 1e-4):
                    errs.append(
                        f"{slot}: telemetry_timestamps_s[{idx_r}]={parsed_ts[idx_r]:.6f} outside telemetry_samples[{idx_r}]=[{sr_t0:.6f}, {sr_t1:.6f}]"
                    )
                    bad_iv = True
                    break
                rc = _finite_pos(sr.get("clock_sm_mhz"))
                rp = _finite_pos(sr.get("power_w"))
                rt = _finite_pos(sr.get("temp_c"))
                if rc is None or rp is None or rt is None:
                    errs.append(f"{slot}: telemetry_samples[{idx_r}] missing finite positive clock_sm_mhz/power_w/temp_c")
                    bad_iv = True
                    break
                raw_clks.append(rc)
                raw_pwrs.append(rp)
                raw_tmps.append(rt)
            if not bad_iv and raw_clks:
                d_clk = float(statistics.median(raw_clks))
                d_pwr = float(statistics.median(raw_pwrs))
                d_tmp = float(max(raw_tmps))
                derived_telem_summary = {"clock_sm_mhz": d_clk, "power_w": d_pwr, "temp_c": d_tmp}
                for mk, dv in derived_telem_summary.items():
                    rep_v = _finite_pos(res.get(mk))
                    if rep_v is not None and abs(rep_v - dv) > max(0.05, 1e-3 * dv):
                        errs.append(
                            f"{slot}: reported {mk}={rep_v} conflicts with derived value {dv:.4f} from raw telemetry_samples"
                        )
                        bad_iv = True

    if not bad_iv and parsed_iv and telem_uuid and (not got_dev_uuid or telem_uuid == got_dev_uuid):
        telem_provenance_ok = True
    return errs, telem_provenance_ok, derived_telem_summary


def _validate_slot_identity(
    res: dict[str, Any],
    *,
    expected_label: str,
    expected_fn: str,
    expected_binary_sha256: str | None = None,
    expected_sm: str,
    expected_device: dict[str, Any],
    observed_device_sig: tuple[str, int, str] | None,
    expected_base_shape: dict[str, Any],
    expected_dtype: str,
    expected_output_elements: int,
    expected_warmup: int,
    slot: str,
    slot_nonce: str,
    invocation_start_s: float,
    invocation_end_s: float,
    prev_start_s: float | None = None,
    prev_end_s: float | None = None,
    prev_timestamp: float | None = None,
    require_raw_telemetry: bool = False,
) -> tuple[list[str], float | None, float | None, float | None, float | None, list[float], tuple[str, int, str] | None, bool, dict[str, float] | None]:
    """Strictly require full normalized identity, exact device (name, ordinal, UUID), tested-vs-timed workload match,
    integral counts, per-slot run_nonce, advancing measurement interval, UUID-matched in-window telemetry,
    and valid positive `raw_samples_us`; ALWAYS returns recomputed median from `raw_samples_us` only!
    """
    errs: list[str] = []
    if res.get("ok") is not True:
        errs.append(f"{slot}: runner did not report ok=true ({res.get('error') or res.get('ok')!r})")

    # Mode reconciliation: require affirmative 'bench' mode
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

    # Mandatory FULL device identity (actual non-placeholder device name string, exact CUDA ordinal, strict CUDA UUID)
    got_dev, dev_err = validate_device_name(res.get("device"), "device")
    if dev_err is not None or got_dev is None:
        errs.append(f"{slot}: runner invalid/missing {dev_err}")
    if "device_index" not in res:
        got_dev_idx, idx_err = None, "device_index missing (expected non-negative exact integer)"
    else:
        got_dev_idx, idx_err = reconcile_device_index(res, keys=("device_index", "index"), required=True)
    if idx_err is not None or got_dev_idx is None:
        errs.append(f"{slot}: runner invalid/missing {idx_err}")
    if "device_uuid" not in res:
        got_dev_uuid, uuid_err = None, "device_uuid missing (expected valid NVIDIA CUDA GPU/MIG UUID)"
    else:
        got_dev_uuid, uuid_err = reconcile_device_uuid(res, keys=("device_uuid", "uuid"), required=True)
    if uuid_err is not None or got_dev_uuid is None:
        errs.append(f"{slot}: runner invalid/missing {uuid_err}")

    got_dev_sig: tuple[str, int, str] | None = (
        (got_dev, got_dev_idx, got_dev_uuid)
        if (got_dev is not None and got_dev_idx is not None and got_dev_uuid is not None)
        else None
    )
    if got_dev_sig is not None:
        exp_dev_name = str(expected_device.get("name") or "").strip()
        if exp_dev_name and exp_dev_name != "unknown-device" and got_dev != exp_dev_name:
            errs.append(f"{slot}: runner reported device={got_dev!r}, expected {exp_dev_name!r}")
        exp_dev_idx, exp_idx_err = reconcile_device_index(
            expected_device, keys=("device_index", "index"), required=False, prefix="spec.device."
        )
        if exp_idx_err is not None:
            errs.append(f"{slot}: spec invalid {exp_idx_err}")
        elif exp_dev_idx is not None and got_dev_idx != exp_dev_idx:
            errs.append(f"{slot}: runner reported device_index={got_dev_idx!r}, expected {exp_dev_idx!r}")
        exp_dev_uuid, exp_uuid_err = reconcile_device_uuid(
            expected_device, keys=("device_uuid", "uuid"), required=False, prefix="spec.device."
        )
        if exp_uuid_err is not None:
            errs.append(f"{slot}: spec invalid {exp_uuid_err}")
        elif exp_dev_uuid is not None and got_dev_uuid != exp_dev_uuid:
            errs.append(f"{slot}: runner reported device_uuid={got_dev_uuid!r}, expected {exp_dev_uuid!r}")
        if observed_device_sig is not None and got_dev_sig != observed_device_sig:
            errs.append(
                f"{slot}: runner reported device identity {got_dev_sig!r}, inconsistent with earlier/diff device {observed_device_sig!r}"
            )

    # Mandatory dtype reconciliation against diff-tested output_dtype!
    rep_dtype = res.get("dtype")
    if rep_dtype is None or str(rep_dtype).strip() == "":
        errs.append(f"{slot}: runner omitted required 'dtype' field (expected {expected_dtype!r})")
    elif str(rep_dtype).strip().lower() != expected_dtype.lower():
        errs.append(f"{slot}: runner reported dtype={rep_dtype!r}, expected {expected_dtype!r}")

    # Mandatory strict-integer case-insensitive workload dimension matching (rejects 4096.9, True, strings!)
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
            got_i, d_err = require_strict_int(got_v, f"dimension {dk!r}", min_val=1)
            if d_err is not None or got_i is None:
                errs.append(f"{slot}: runner invalid {d_err}")
            elif got_i != int(dv):
                errs.append(f"{slot}: runner reported {dk}={got_i} != spec base_shape {dk}={dv}")

    # Reconcile timed `output_elements` strictly as exact int against diff-tested `base_output_elements`
    # (contract requires `output_elements` explicitly; if `elements` is ALSO reported, it must agree!)
    if "output_elements" not in res or res["output_elements"] is None:
        errs.append(
            f"{slot}: runner omitted required 'output_elements' (expected diff-tested count {expected_output_elements})"
        )
    else:
        got_oc, oc_err = require_strict_int(res["output_elements"], "output_elements", min_val=1)
        if oc_err is not None or got_oc is None:
            errs.append(f"{slot}: runner invalid {oc_err}")
        elif got_oc != int(expected_output_elements):
            errs.append(
                f"{slot}: runner timed output_elements={got_oc} != diff-tested workload {expected_output_elements}"
            )
    if "elements" in res and res["elements"] is not None:
        got_el, el_err = require_strict_int(res["elements"], "elements", min_val=1)
        if el_err is not None or got_el is None:
            errs.append(f"{slot}: runner invalid {el_err}")
        elif got_el != int(expected_output_elements):
            errs.append(
                f"{slot}: runner timed elements={got_el} != diff-tested workload {expected_output_elements}"
            )

    # Mandatory per-slot identity, MANDATORY per-slot run_nonce, and MANDATORY positive, non-overlapping
    # measurement interval wholly contained within the controller's actual invocation window!
    rep_slot = res.get("slot")
    if rep_slot is None or str(rep_slot).strip() == "":
        errs.append(f"{slot}: runner omitted required 'slot' field (expected {slot!r})")
    elif str(rep_slot) != slot:
        errs.append(f"{slot}: stale or mismatched slot id {rep_slot!r} (expected {slot!r})")

    rep_nonce = res.get("run_nonce")
    if rep_nonce is None or str(rep_nonce).strip() == "":
        errs.append(f"{slot}: runner omitted required per-slot 'run_nonce' (expected {slot_nonce!r})")
    elif str(rep_nonce) != slot_nonce:
        errs.append(f"{slot}: stale or mismatched run_nonce {rep_nonce!r} (expected {slot_nonce!r})")

    m_start = _finite_pos(res.get("measurement_start_s"))
    m_end = _finite_pos(res.get("measurement_end_s"))
    cur_start_s = prev_start_s
    cur_end_s = prev_end_s
    if m_start is None or m_end is None:
        errs.append(
            f"{slot}: runner omitted or reported invalid measurement interval "
            f"(measurement_start_s={res.get('measurement_start_s')!r}, measurement_end_s={res.get('measurement_end_s')!r})"
        )
    else:
        if m_end <= m_start:
            errs.append(
                f"{slot}: measurement interval must have strictly positive duration "
                f"(measurement_end_s={m_end} <= measurement_start_s={m_start})"
            )
        if prev_end_s is not None and m_start < prev_end_s:
            errs.append(
                f"{slot}: overlapping measurement interval measurement_start_s={m_start} < previous measurement_end_s={prev_end_s}"
            )
        if prev_end_s is not None and m_end <= prev_end_s:
            errs.append(f"{slot}: non-advancing measurement_end_s {m_end} <= previous {prev_end_s}")
        if m_start < invocation_start_s - CLOCK_PRECISION_TOLERANCE_S or m_end > invocation_end_s + CLOCK_PRECISION_TOLERANCE_S:
            errs.append(
                f"{slot}: measurement interval [{m_start:.6f}, {m_end:.6f}] falls outside controller invocation window "
                f"[{invocation_start_s:.6f}, {invocation_end_s:.6f}] (tolerance +/-{CLOCK_PRECISION_TOLERANCE_S}s)"
            )
        cur_start_s = m_start
        cur_end_s = m_end

    cur_ts: float | None = prev_timestamp
    if "timestamp" in res and res["timestamp"] is not None:
        ts_v = _finite_pos(res["timestamp"])
        if ts_v is None:
            errs.append(f"{slot}: invalid or non-positive timestamp={res['timestamp']!r}")
        else:
            if prev_timestamp is not None and ts_v <= prev_timestamp:
                errs.append(f"{slot}: non-increasing/repeated timestamp {ts_v} <= previous {prev_timestamp}")
            if m_start is not None and m_end is not None and (
                ts_v < m_start - CLOCK_PRECISION_TOLERANCE_S or ts_v > m_end + CLOCK_PRECISION_TOLERANCE_S
            ):
                errs.append(
                    f"{slot}: timestamp={ts_v} inconsistent with measurement interval [{m_start}, {m_end}]"
                )
            cur_ts = ts_v

    # Warmup requirement (strict integer); if runner also reports `warmup_executed`, require it >= req_w
    req_w = max(1, int(expected_warmup))
    got_w, w_err = require_strict_int(res.get("warmup"), "warmup", min_val=req_w)
    if w_err is not None or got_w is None:
        errs.append(f"{slot}: runner invalid/missing {w_err}")
    if "warmup_executed" in res and res["warmup_executed"] is not None:
        got_we, we_err = require_strict_int(res.get("warmup_executed"), "warmup_executed", min_val=req_w)
        if we_err is not None or got_we is None:
            errs.append(f"{slot}: runner invalid {we_err}")

    # MANDATORY valid positive raw_samples_us; MANDATORY integral iters == len(raw_samples_us); recompute median ONLY from raw samples!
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

    # MANDATORY exact integer `iters` matching `len(raw_samples_us)`!
    got_iters, it_err = require_strict_int(res.get("iters"), "iters", min_val=1)
    if it_err is not None or got_iters is None:
        errs.append(f"{slot}: runner invalid/missing {it_err}")
    elif parsed_s and len(parsed_s) != got_iters:
        errs.append(f"{slot}: iters={got_iters} disagrees with len(raw_samples_us)={len(parsed_s)}")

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

    # Validate optional/required runner-reported executable binary_sha256 against canonical manifest!
    if "binary_sha256" in res and res["binary_sha256"] is not None:
        got_bsha = str(res["binary_sha256"]).strip().lower()
        if len(got_bsha) != 64 or any(ch not in "0123456789abcdef" for ch in got_bsha):
            errs.append(f"{slot}: runner reported invalid binary_sha256={res['binary_sha256']!r}")
        elif expected_binary_sha256 and got_bsha != expected_binary_sha256.lower():
            errs.append(
                f"{slot}: runner reported binary_sha256={got_bsha!r} conflicts with manifest {expected_binary_sha256.lower()!r}"
            )
    elif require_raw_telemetry and expected_binary_sha256:
        errs.append(f"{slot}: runner omitted required binary_sha256 under strict raw-telemetry protocol")

    # Validate strict CUDA UUID-matched & complete-acquisition in-window telemetry (ALL intervals, timestamps, & raw readings)!
    t_errs, telem_provenance_ok, derived_telem_summary = validate_slot_telemetry(
        res,
        slot=slot,
        expected_device_uuid=got_dev_uuid,
        measurement_start_s=m_start,
        measurement_end_s=m_end,
        invocation_start_s=invocation_start_s,
        invocation_end_s=invocation_end_s,
        require_raw_telemetry=require_raw_telemetry,
    )
    errs.extend(t_errs)

    return errs, cur_start_s, cur_end_s, cur_ts, recomputed_med, parsed_s, got_dev_sig, telem_provenance_ok, derived_telem_summary


def _select_winner(
    labels: list[str], per_round_variant_us: dict[str, list[float]], *,
    alpha: float, drift_pct: float, min_speedup_pct: float,
) -> tuple[str | None, dict[str, Any] | None, dict[str, dict[str, Any]], list[str]]:
    """Apply the same statistical decision to live trials and replayed receipts."""
    base_label = labels[0]
    # Exact log-space paired Student-t CIs + Holm-Bonferroni step-down multiplicity correction across candidates.
    #    All internal p-value and speedup-margin comparisons use full-precision unrounded floats (`*_exact`);
    #    simultaneous CIs use conservative Bonferroni alpha (`alpha / m`), while FWER p-value testing uses
    #    step-down Holm-Bonferroni at family-wise `alpha`.
    base_rounds = per_round_variant_us[base_label]
    comparisons: dict[str, dict[str, Any]] = {}
    cand_pvals: dict[str, float] = {}
    m_cands = len(labels) - 1
    eff_alpha = float(alpha) / max(1, m_cands)

    for lbl in labels[1:]:
        st = paired_speedup_stats(
            base_rounds,
            per_round_variant_us[lbl],
            lower_is_better=True,
            alpha=eff_alpha,
            drift_pct=drift_pct,
            min_pairs=2,
        )
        comparisons[lbl] = st
        cand_pvals[lbl] = float(st["p_value_exact"] if st.get("p_value_exact") is not None else st["p_value"])

    holm = holm_bonferroni_adjust(cand_pvals, alpha=alpha)
    winner_label: str | None = None
    winner_stats: dict[str, Any] | None = None
    best_speedup = 0.0
    tied_candidates: list[str] = []
    _tie_eps = 1e-9

    for lbl in labels[1:]:
        st = comparisons[lbl]
        st["holm"] = holm[lbl]
        is_sig = bool(st["ok"] and st["statistically_significant"] and holm[lbl]["holm_significant"])
        st["multiplicity_adjusted_significant"] = is_sig
        sp_raw = st.get("geom_speedup_pct_exact")
        sp = float(sp_raw if sp_raw is not None else (st.get("geom_speedup_pct") or 0.0))
        if not is_sig or sp <= float(min_speedup_pct):
            continue
        if winner_label is None or sp > best_speedup + _tie_eps:
            best_speedup = sp
            winner_label = lbl
            winner_stats = st
            tied_candidates = [lbl]
        elif abs(sp - best_speedup) <= _tie_eps:
            tied_candidates.append(lbl)

    return winner_label, winner_stats, comparisons, tied_candidates


def run_pick(
    spec: dict[str, Any],
    *,
    diff_receipt: dict[str, Any] | Path | str | None,
    chip: str | None = None,
    expected_host_isa: str | None = None,
    expected_chip: str | None = None,
    expected_arch: str | None = None,
    expected_device_uuid: str | None = None,
    mem_pressure_check: Callable[[], dict[str, Any] | bool] | None = None,
    rounds: int = 3,
    warmup: int = 2,
    l2_flush_mib: int | None = None,
    max_clock_drift_pct: float | None = None,
    max_power_drift_pct: float | None = None,
    max_temp_drift_c: float | None = None,
    max_temp_c: float = 85.0,
    max_timing_drift_pct: float = 2.0,
    min_speedup_pct: float = 0.0,
    alpha: float = 0.05,
    cache_path: Path | str | None = None,
    write_cache: bool = True,
    require_raw_telemetry: bool = False,
    auto_telemetry: bool = False,
    telemetry_collector: TelemetryCollector | None = None,
    rotate_schedule: bool = False,
    check_gpu_preflight: bool = False,
    gpu_preflight_fn: Callable[[], dict[str, Any]] | None = None,
    gpu_lock_path: Path | str | None = None,
    allow_tolerance_parity: bool = False,
    bench_fn: BenchExecFn | None = None,
    telemetry_fn: TelemetryFn | None = None,
) -> dict[str, Any]:
    """Verify diff receipt, run warm palindromic ABBA with cold-L2 & drift guard, and persist per-SM winner.

    Optional mem_pressure_check runs before warmup and after each slot. Return
    True for a quiet interval or a dict of swap/reclaim deltas and MiB headroom.

    Multi-candidate tie policy:
      - `NO_WINNER` protects against ties or inconclusive margins *against baseline* (never defaults to
        baseline and never writes cache).
      - When two or more distinct candidates BOTH beat baseline with Bonferroni-adjusted CI exclusion
        and Holm-Bonferroni step-down significance and tie in exact geometric speedup, the first
        significant candidate in spec order is selected deterministically and all tied candidates are
        recorded in `tied_candidates`.
    """
    variants = list(spec.get("variants") or [])
    if len(variants) < 2:
        raise ValueError("pick spec requires at least 2 variants")
    spec_id = str(spec.get("id") or "unnamed-spec")
    device = dict(spec.get("device") or {})
    if not device.get("sm_arch"):
        raise ValueError("pick spec requires device.sm_arch")
    norm_sm = normalize_arch(device["sm_arch"])

    eff_cache_path = _resolve_cache_path(cache_path)
    cache_existed_before, cache_sha256_before = _snapshot_file_sha256(eff_cache_path)
    prov_manifest_sha256: str | None = None
    prov_workload_digest: str | None = None
    prov_shapes_digest: str | None = None
    prov_receipt_sha256: str | None = None
    prov_variant_labels: list[str] | None = None
    prov_variant_hashes: dict[str, str] | None = None
    prov_obs_dev: tuple[str, int, str] | None = None
    bindings: dict[str, Any] = {}
    prov_run_nonce: str | None = None
    owned_collector: TelemetryCollector | None = None

    def _stop_owned_collector() -> None:
        nonlocal owned_collector
        if owned_collector is not None:
            try:
                owned_collector.stop()
            finally:
                owned_collector = None

    def _finalize(payload: dict[str, Any]) -> dict[str, Any]:
        _stop_owned_collector()
        c_after_exists, c_after_sha = _snapshot_file_sha256(eff_cache_path)
        out = dict(payload)
        out.update(bindings)
        if prov_manifest_sha256 is not None:
            out.setdefault("manifest_sha256", prov_manifest_sha256)
        if prov_workload_digest is not None:
            out.setdefault("workload_digest", prov_workload_digest)
        if prov_shapes_digest is not None:
            out.setdefault("shapes_digest", prov_shapes_digest)
        if prov_receipt_sha256 is not None:
            out.setdefault("diff_receipt_sha256", prov_receipt_sha256)
            out.setdefault("diff_receipt_digest", prov_receipt_sha256)
        if prov_variant_labels is not None:
            out.setdefault("variant_labels", list(prov_variant_labels))
        if out.get("cold_l2_verified") is True:
            from .eviction import audit_pick
            out["eviction_audit"] = audit_pick(out)
        if prov_variant_hashes is not None:
            out.setdefault("variant_hashes", dict(prov_variant_hashes))
        if prov_obs_dev is not None:
            out.setdefault("observed_device_name", prov_obs_dev[0])
            out.setdefault("observed_device_index", prov_obs_dev[1])
            out.setdefault("observed_device_uuid", prov_obs_dev[2])
        if prov_run_nonce is not None:
            out.setdefault("run_nonce", prov_run_nonce)
        out.setdefault("resolved_cache_path", str(eff_cache_path))
        out["cache_existed_before"] = cache_existed_before
        out["cache_sha256_before"] = cache_sha256_before
        out["cache_existed_after"] = c_after_exists
        out["cache_sha256_after"] = c_after_sha
        out["cache_preserved_byte_for_byte"] = (
            cache_existed_before == c_after_exists and cache_sha256_before == c_after_sha
        )
        return out

    if int(rounds) < 2:
        return _finalize({
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_INSUFFICIENT_ROUNDS",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": [f"rounds={rounds} < 2; at least 2 paired ABBA rounds are required for Student-t inference."],
        })

    # 1. Mandatory diff-test receipt verification BEFORE any warmup or benchmark calls!
    if diff_receipt is None:
        return _finalize({
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_DIFF_TEST",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": ["Mandatory diff-test receipt missing; run `cuda-xray diff-test` before `pick`."],
        })
    if isinstance(diff_receipt, (str, Path)):
        p_rec = Path(diff_receipt)
        if not p_rec.is_file():
            return _finalize({
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_DIFF_TEST",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Diff-test receipt file not found: {p_rec}"],
            })
        try:
            receipt_obj = json.loads(p_rec.read_text(encoding="utf-8"))
        except ValueError as exc:
            return _finalize({
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_DIFF_TEST",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Malformed diff-test receipt JSON: {exc}"],
            })
    else:
        receipt_obj = dict(diff_receipt)

    if isinstance(receipt_obj, dict):
        if receipt_obj.get("receipt_sha256"):
            prov_receipt_sha256 = str(receipt_obj["receipt_sha256"])
        if receipt_obj.get("shapes_digest"):
            prov_shapes_digest = str(receipt_obj["shapes_digest"])

    diff_ok, diff_errors = verify_diff_receipt(
        receipt_obj,
        spec=spec,
        device=device,
        allow_tolerance_parity=allow_tolerance_parity,
        expected_host_isa=expected_host_isa,
        expected_chip=expected_chip,
    )
    if not _matches_arch(expected_arch, norm_sm):
        diff_errors.append("CROSS_ARCH_RECEIPT_REJECTED: architecture mismatch")
    if diff_ok and expected_device_uuid is not None and receipt_obj.get("observed_device_uuid") != expected_device_uuid:
        diff_errors.append("CROSS_ARCH_RECEIPT_REJECTED: device_uuid mismatch")
    if not diff_ok or diff_errors:
        return _finalize({
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_DIFF_TEST",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": diff_errors,
        })

    if receipt_obj.get("observed_chip") is not None:
        bindings["chip"] = receipt_obj["observed_chip"]
    manifest = build_canonical_spec_manifest(spec, device=device)
    manifest_sha256 = _canonical_digest(manifest)
    workload_digest = manifest["workload_digest"]
    base_shape = manifest["base_shape"]
    prov_manifest_sha256 = manifest_sha256
    prov_workload_digest = workload_digest
    prov_variant_labels = [str(v["label"]) for v in manifest["variants"]]
    prov_variant_hashes = {str(v["label"]): str(v["binary_sha256"]) for v in manifest["variants"]}

    # 2. Enforce known A/B toolchains AND exact target SM compatibility for EVERY variant!
    base_tc = variants[0].get("toolchain") or spec.get("toolchain")
    for idx_v, v_obj in enumerate(variants):
        v_tc = v_obj.get("toolchain") or spec.get("toolchain")
        if not isinstance(v_tc, dict) or not v_tc:
            return _finalize({
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_TOOLCHAIN_MISMATCH",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Variant {v_obj.get('label')!r} missing required toolchain metadata (CUDA/SM/C++/flags)."],
            })
        tc_sm = v_tc.get("sm_arch")
        if not tc_sm:
            return _finalize({
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_TOOLCHAIN_MISMATCH",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Variant {v_obj.get('label')!r} toolchain missing required 'sm_arch'."],
            })
        try:
            norm_tc_sm = normalize_arch(str(tc_sm))
        except ValueError as exc:
            return _finalize({
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_TOOLCHAIN_MISMATCH",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [f"Variant {v_obj.get('label')!r} toolchain has invalid sm_arch {tc_sm!r}: {exc}"],
            })
        if norm_tc_sm != norm_sm and base_arch(norm_tc_sm) != base_arch(norm_sm):
            return _finalize({
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_TOOLCHAIN_MISMATCH",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "errors": [
                    f"Variant {v_obj.get('label')!r} toolchain targets {norm_tc_sm!r}, incompatible with device target {norm_sm!r}."
                ],
            })
        if idx_v > 0:
            tc_res = check_ab_toolchains(base_tc, v_tc, require_known=True)
            if not tc_res["ok"]:
                return _finalize({
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_TOOLCHAIN_MISMATCH",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "toolchain_check": tc_res,
                    "errors": [tc_res["message"]],
                })

    # 3. Enforce cold-L2 flush strictly > 128 MiB AND strictly > device L2 size
    chip_prof: ChipProfile | None = resolve_chip_profile(device["chip"]) if device.get("chip") else None
    raw_l2 = device.get("l2_cache_mib")
    if raw_l2 is None and chip_prof is not None and chip_prof.l2_cache_mib is not None:
        raw_l2 = chip_prof.l2_cache_mib
    spec_l2_mib = float(raw_l2) if raw_l2 is not None else 128.0
    eff_flush_mib = required_l2_flush_mib(chip=chip_prof, device_l2_mib=spec_l2_mib, requested_mib=l2_flush_mib)
    if eff_flush_mib <= 128 or eff_flush_mib <= spec_l2_mib:
        return _finalize({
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
        })
    min_flush_bytes = max(128 * 1024 * 1024 + 1, eff_flush_mib * 1024 * 1024)

    run_nonce = secrets.token_hex(8)
    prov_run_nonce = run_nonce
    _bench_accepts_nonce = False
    if bench_fn is not None:
        try:
            sig = inspect.signature(bench_fn)
            _bench_accepts_nonce = "run_nonce" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            _bench_accepts_nonce = False

    def _invoke_bench(
        v: dict[str, Any],
        slot: str,
        is_w: bool,
        fm: int,
        s_nonce: str,
        *,
        exp_subs: dict[str, str] | None = None,
        exp_env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if bench_fn is None:
            return _subprocess_bench_exec(
                v,
                slot,
                is_w,
                fm,
                warmup_iters=max(1, int(warmup)),
                base_shape=base_shape,
                run_nonce=s_nonce,
                expected_subs=exp_subs,
                expected_env=exp_env,
            )
        prev_env: dict[str, str | None] = {
            "CUDA_XRAY_RUN_NONCE": os.environ.get("CUDA_XRAY_RUN_NONCE"),
            "CUDA_XRAY_SLOT": os.environ.get("CUDA_XRAY_SLOT"),
        }
        os.environ["CUDA_XRAY_RUN_NONCE"] = s_nonce
        os.environ["CUDA_XRAY_SLOT"] = slot
        for ek, ev in (exp_env or {}).items():
            prev_env[ek] = os.environ.get(ek)
            os.environ[ek] = ev
        try:
            if _bench_accepts_nonce:
                return bench_fn(v, slot, is_w, fm, run_nonce=s_nonce)  # type: ignore[call-arg]
            return bench_fn(v, slot, is_w, fm)
        finally:
            for ek, old_v in prev_env.items():
                if old_v is None:
                    os.environ.pop(ek, None)
                else:
                    os.environ[ek] = old_v

    by_label = {str(v["label"]): v for v in variants}
    manifest_by_label = {v["label"]: v for v in manifest["variants"]}
    labels = [str(v["label"]) for v in variants]
    base_label = labels[0]
    expected_dtype = str(manifest["output_dtype"])
    expected_out_elems = int(manifest["base_output_elements"])

    # Require complete validated observed device identity from diff receipt BEFORE running ANY warmup!
    r_dname, r_dname_err = validate_device_name(receipt_obj.get("observed_device_name"), "receipt.observed_device_name")
    r_didx, r_didx_err = require_strict_int(receipt_obj.get("observed_device_index"), "receipt.observed_device_index", min_val=0)
    r_duuid, r_duuid_err = validate_cuda_uuid(receipt_obj.get("observed_device_uuid"), "receipt.observed_device_uuid")
    if (
        r_dname_err is not None
        or r_dname is None
        or r_didx_err is not None
        or r_didx is None
        or r_duuid_err is not None
        or r_duuid is None
    ):
        return _finalize({
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_DIFF_TEST",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": [
                "Diff receipt missing complete validated device identity (non-placeholder observed_device_name, exact integer "
                "observed_device_index, valid CUDA observed_device_uuid); refusing before warmup."
            ],
        })
    observed_dev_sig: tuple[str, int, str] = (r_dname, r_didx, r_duuid)
    prov_obs_dev = observed_dev_sig

    # Propagate verified diff-receipt expectations (including quantized_xq_sha256 & device UUID!) into EVERY warmup & timed slot!
    req_dep_hashes: dict[str, str] = {}
    raw_dep_th = receipt_obj.get("deployment_tensor_hashes")
    if isinstance(raw_dep_th, dict):
        for tk, tv in raw_dep_th.items():
            sv = str(tv or "").strip().lower()
            if sv:
                req_dep_hashes[str(tk)] = sv

    def _slot_expected_bindings(lbl: str) -> tuple[dict[str, str], dict[str, str]]:
        b_sha = str(manifest_by_label[lbl]["binary_sha256"]).strip().lower()
        subs_out: dict[str, str] = {
            "expected_device_uuid": r_duuid,
            "expected_binary_sha256": b_sha,
        }
        env_out: dict[str, str] = {
            "CUDA_XRAY_EXPECTED_DEVICE_UUID": r_duuid,
            "CUDA_XRAY_EXPECTED_BINARY_SHA256": b_sha,
        }
        key_map = {
            "raw_input_a_sha256": ("expected_raw_a_sha256", "CUDA_XRAY_EXPECTED_RAW_A_SHA256"),
            "raw_input_b_sha256": ("expected_raw_b_sha256", "CUDA_XRAY_EXPECTED_RAW_B_SHA256"),
            "weights_sha256": ("expected_weights_sha256", "CUDA_XRAY_EXPECTED_WEIGHTS_SHA256"),
            "prequant_x_sha256": ("expected_prequant_x_sha256", "CUDA_XRAY_EXPECTED_PREQUANT_X_SHA256"),
            "quantized_xq_sha256": ("expected_quantized_xq_sha256", "CUDA_XRAY_EXPECTED_QUANTIZED_XQ_SHA256"),
            "input_digest_sha256": ("expected_input_digest_sha256", "CUDA_XRAY_EXPECTED_INPUT_DIGEST_SHA256"),
        }
        for tk, (sub_k, env_k) in key_map.items():
            if tk in req_dep_hashes:
                subs_out[sub_k] = req_dep_hashes[tk]
                env_out[env_k] = req_dep_hashes[tk]
        return subs_out, env_out

    def _make_refused_slot(
        slot_name: str,
        s_nonce: str,
        lbl: str,
        c_start: float,
        c_end: float,
        raw_res: dict[str, Any],
        errs: list[str],
        *,
        is_warmup: bool = False,
    ) -> dict[str, Any]:
        return {
            "slot": slot_name,
            "run_nonce": s_nonce,
            "variant": lbl,
            "is_warmup": is_warmup,
            "controller_start_s": c_start,
            "controller_end_s": c_end,
            "errors": list(errs),
            "raw_response": dict(raw_res) if isinstance(raw_res, dict) else {"raw": raw_res},
        }

    observed_cross_slot_hashes: dict[str, str] = {}

    # 3b. Optional GPU contention & lockfile preflight before warmup
    gpu_preflight_res: dict[str, Any] | None = None
    if check_gpu_preflight or gpu_preflight_fn is not None:
        if gpu_preflight_fn is not None:
            gpu_preflight_res = dict(gpu_preflight_fn())
        else:
            gpu_preflight_res = check_gpu_status(
                device_index=r_didx,
                device_uuid=r_duuid,
                lock_path=gpu_lock_path,
            )
        if not gpu_preflight_res.get("safe_to_benchmark", False):
            return _finalize({
                "schema": PICK_SCHEMA,
                "ok": False,
                "status": "REFUSED_GPU_BUSY",
                "spec_id": spec_id,
                "sm_arch": norm_sm,
                "gpu_preflight": gpu_preflight_res,
                "errors": list(gpu_preflight_res.get("reasons") or ["GPU busy or locked before benchmark"]),
            })

    # 3c. Optional built-in continuous telemetry collector (NVML ctypes / streaming nvidia-smi)
    eff_collector: TelemetryCollector | None = telemetry_collector
    use_auto_telem = bool(auto_telemetry or eff_collector is not None)
    if eff_collector is None and auto_telemetry:
        owned_collector = TelemetryCollector(
            device_uuid=r_duuid,
            device_index=r_didx,
            poll_interval_ms=5,
            backend="auto",
        )
        owned_collector.start()
        eff_collector = owned_collector

    def _maybe_attach_binary_sha256(lbl_name: str, slot_res: dict[str, Any]) -> None:
        if not use_auto_telem or slot_res.get("binary_sha256") is not None:
            return
        v_bin = by_label[lbl_name].get("binary") or by_label[lbl_name].get("cubin") or by_label[lbl_name].get("source")
        if v_bin:
            resolved_sha, sha_err = resolve_binary_sha256(v_bin)
            if sha_err is None and resolved_sha is not None:
                slot_res["binary_sha256"] = resolved_sha

    def _pressure_errors() -> list[str]:
        if mem_pressure_check is None:
            return []
        try:
            error = memory_pressure_error(mem_pressure_check(), eff_flush_mib)
        except Exception as exc:
            error = f"Memory pressure check failed: {exc}"
        return [error] if error else []

    def _binding_errors(res: dict[str, Any]) -> list[str]:
        host = normalize_host_isa(res.get("host_isa", platform.machine()))
        chip = res.get("chip", bindings.get("chip"))
        errors = binding_errors(host, chip, norm_sm, expected_host_isa=bindings.get(
            "host_isa", receipt_obj.get("observed_host_isa")), expected_chip=bindings.get("chip"))
        if not host:
            errors.append("HOST_ISA_MISMATCH: invalid runner host_isa")
        if not errors:
            bindings["host_isa"] = host
            if chip is not None:
                bindings["chip"] = chip
        return errors + _pressure_errors()

    pressure_errors = _pressure_errors()
    if pressure_errors:
        return _finalize(dict(schema=PICK_SCHEMA, ok=False, status="REFUSED_MEMORY_PRESSURE",
                              spec_id=spec_id, sm_arch=norm_sm, errors=pressure_errors))

    # 4. Warmup phase (every warmup slot gets its own fresh per-slot nonce, verified diff expectations,
    #    and strict identity/binary/device/tensor-hash validation BEFORE advancing to timed rounds!)
    req_warmup = max(1, int(warmup))
    warmup_runs: list[dict[str, Any]] = []
    for w_idx in range(req_warmup):
        for lbl in labels:
            w_slot = f"warmup_{w_idx}_{lbl}"
            w_nonce = f"{run_nonce}:{w_slot}:{secrets.token_hex(4)}"
            w_subs, w_env = _slot_expected_bindings(lbl)
            w_start_s = time.time()
            res = _invoke_bench(
                by_label[lbl], w_slot, True, eff_flush_mib, w_nonce,
                exp_subs=w_subs, exp_env=w_env,
            )
            w_end_s = time.time()
            if isinstance(res, dict) and res.get("ok") is True:
                _maybe_attach_binary_sha256(lbl, res)
            w_rec: dict[str, Any] = {
                "slot": w_slot,
                "run_nonce": w_nonce,
                "variant": lbl,
                "ok": res.get("ok") is True,
                "controller_start_s": w_start_s,
                "controller_end_s": w_end_s,
                "warmup_requested": req_warmup,
                "warmup_executed": res.get("warmup_executed", res.get("warmup")),
                "prewarm_iters_executed": res.get("prewarm_iters_executed"),
            }
            for wk in (
                "measurement_start_s", "measurement_end_s", "binary_sha256",
                "device_uuid", "telemetry_sample_count", *TENSOR_HASH_KEYS,
            ):
                if res.get(wk) is not None:
                    w_rec[wk] = res[wk]
            warmup_runs.append(w_rec)

            if res.get("ok") is not True:
                w_err = [f"Warmup failed for {lbl}: {res.get('error', 'unknown error')}"]
                return _finalize({
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "WARMUP_FAILED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "warmup_runs": warmup_runs,
                    "rejected_slots": [_make_refused_slot(w_slot, w_nonce, lbl, w_start_s, w_end_s, res, w_err, is_warmup=True)],
                    "errors": w_err,
                })

            # Strict warmup identity, binary_sha256, device_uuid, and tensor/Q8_1 hash validation BEFORE timing!
            w_errs = _binding_errors(res)
            if res.get("variant") is not None and str(res.get("variant")) != lbl:
                w_errs.append(f"{w_slot}: warmup variant={res.get('variant')!r} != expected {lbl!r}")
            if res.get("slot") is not None and str(res.get("slot")) != w_slot:
                w_errs.append(f"{w_slot}: warmup slot={res.get('slot')!r} != expected {w_slot!r}")
            if res.get("run_nonce") is not None and str(res.get("run_nonce")) != w_nonce:
                w_errs.append(f"{w_slot}: warmup run_nonce mismatch")
            wb_exp = str(manifest_by_label[lbl]["binary_sha256"]).strip().lower()
            if res.get("binary_sha256") is not None:
                wb_got = str(res["binary_sha256"]).strip().lower()
                if wb_got != wb_exp:
                    w_errs.append(f"{w_slot}: warmup binary_sha256={wb_got!r} conflicts with manifest {wb_exp!r}")
            elif require_raw_telemetry:
                w_errs.append(f"{w_slot}: warmup omitted required binary_sha256 under strict raw-telemetry protocol")
            if res.get("device_uuid") is not None:
                w_du, w_du_err = validate_cuda_uuid(res.get("device_uuid"), "warmup.device_uuid")
                if w_du_err is not None or w_du != r_duuid:
                    w_errs.append(f"{w_slot}: warmup device_uuid={res.get('device_uuid')!r} conflicts with receipt {r_duuid!r}")
            elif require_raw_telemetry:
                w_errs.append(f"{w_slot}: warmup omitted required device_uuid under strict raw-telemetry protocol")

            if req_dep_hashes:
                for tk, exp_v in req_dep_hashes.items():
                    got_v = str(res.get(tk) or "").strip().lower()
                    if not got_v:
                        w_errs.append(f"{w_slot}: warmup omitted required tensor hash {tk!r} (expected {exp_v!r})")
                    elif got_v != exp_v:
                        w_errs.append(f"{w_slot}: warmup {tk}={got_v!r} conflicts with diff-tested {exp_v!r}")
            for tk in TENSOR_HASH_KEYS:
                if res.get(tk) is not None:
                    gv = str(res[tk]).strip().lower()
                    if len(gv) != 64 or any(ch not in "0123456789abcdef" for ch in gv):
                        w_errs.append(f"{w_slot}: invalid warmup {tk}={res[tk]!r} (expected 64-hex sha256)")
                    elif tk in observed_cross_slot_hashes and observed_cross_slot_hashes[tk] != gv:
                        w_errs.append(
                            f"{w_slot}: inconsistent warmup cross-arm {tk}={gv!r} vs earlier {observed_cross_slot_hashes[tk]!r}"
                        )
                    else:
                        observed_cross_slot_hashes[tk] = gv
            if w_errs:
                return _finalize({
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_RUNNER_MISMATCH",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "warmup_runs": warmup_runs,
                    "rejected_slots": [_make_refused_slot(w_slot, w_nonce, lbl, w_start_s, w_end_s, res, w_errs, is_warmup=True)],
                    "errors": w_errs,
                })

    # 5. Timed warm palindromic ABBA rounds with per-slot nonce, full device UUID/ordinal identity,
    #    positive non-overlapping measurement intervals contained within controller invocation,
    #    complete in-window UUID telemetry acquisition, raw-sample-only medians, and actual L2 verification
    schedule = build_palindromic_schedule(labels, rounds, rotate=rotate_schedule)
    execution_order: list[str] = []
    raw_samples: list[dict[str, Any]] = []
    per_round_variant_us: dict[str, list[float]] = {lbl: [] for lbl in labels}
    base_within_drifts: list[float] = []
    base_all_slots: list[float] = []
    observed_l2_bytes_list: list[int] = []

    prev_start_s: float | None = None
    prev_end_s: float | None = None
    prev_timestamp: float | None = None

    for r_idx, seq in enumerate(schedule):
        round_vals: dict[str, list[float]] = {lbl: [] for lbl in labels}
        for s_idx, lbl in enumerate(seq):
            slot = f"r{r_idx}_s{s_idx}_{lbl}"
            slot_nonce = f"{run_nonce}:{slot}:{secrets.token_hex(6)}"
            s_subs, s_env = _slot_expected_bindings(lbl)
            execution_order.append(lbl)
            inv_start_s = time.time()
            res = _invoke_bench(
                by_label[lbl], slot, False, eff_flush_mib, slot_nonce,
                exp_subs=s_subs, exp_env=s_env,
            )
            inv_end_s = time.time()
            if isinstance(res, dict) and res.get("ok") is True:
                _maybe_attach_binary_sha256(lbl, res)
            if telemetry_fn is not None:
                telem = telemetry_fn(slot) or {}
                for tk in (
                    "clock_sm_mhz", "clock_mem_mhz", "power_w", "temp_c",
                    "telemetry_device_uuid", "telemetry_sample_intervals_s",
                    "telemetry_timestamps_s", "telemetry_timestamp_s",
                    "telemetry_samples", "telemetry_sample_count", "telemetry",
                ):
                    if res.get(tk) is None and telem.get(tk) is not None:
                        res[tk] = telem[tk]
            if eff_collector is not None and isinstance(res, dict) and res.get("ok") is True:
                has_existing_raw = (
                    isinstance(res.get("telemetry_samples"), list)
                    and len(res["telemetry_samples"]) > 0
                )
                if not has_existing_raw:
                    m_s = _finite_pos(res.get("measurement_start_s"))
                    m_e = _finite_pos(res.get("measurement_end_s"))
                    auto_payload = eff_collector.build_slot_payload(
                        measurement_start_s=m_s,
                        measurement_end_s=m_e,
                        device_uuid=str(res.get("device_uuid") or r_duuid),
                    )
                    if auto_payload is not None:
                        for tk, tv in auto_payload.items():
                            if res.get(tk) is None and tv is not None:
                                res[tk] = tv

            (
                slot_errs,
                prev_start_s,
                prev_end_s,
                prev_timestamp,
                recomputed_med,
                parsed_raw_samples,
                got_dev_sig,
                telem_prov_ok,
                derived_telem_summary,
            ) = _validate_slot_identity(
                res,
                expected_label=lbl,
                expected_fn=manifest_by_label[lbl]["function_name"],
                expected_binary_sha256=manifest_by_label[lbl]["binary_sha256"],
                expected_sm=norm_sm,
                expected_device=manifest["device"],
                observed_device_sig=observed_dev_sig,
                expected_base_shape=base_shape,
                expected_dtype=expected_dtype,
                expected_output_elements=expected_out_elems,
                expected_warmup=req_warmup,
                slot=slot,
                slot_nonce=slot_nonce,
                invocation_start_s=inv_start_s,
                invocation_end_s=inv_end_s,
                prev_start_s=prev_start_s,
                prev_end_s=prev_end_s,
                prev_timestamp=prev_timestamp,
                require_raw_telemetry=require_raw_telemetry,
            )
            slot_errs.extend(_binding_errors(res))
            if slot_errs or recomputed_med is None or got_dev_sig is None:
                final_slot_errs = slot_errs or [f"{slot}: unable to recompute median from raw_samples_us"]
                return _finalize({
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_RUNNER_MISMATCH",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "warmup_runs": warmup_runs,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "rejected_slots": [_make_refused_slot(slot, slot_nonce, lbl, inv_start_s, inv_end_s, res, final_slot_errs)],
                    "errors": final_slot_errs,
                })
            if observed_dev_sig is None:
                observed_dev_sig = got_dev_sig

            # STRICTLY REQUIRE exact integral runner-reported positive L2 cache size (NEVER fall back to spec L2!)
            rep_l2_b, l2_err = require_strict_int(res.get("l2_cache_bytes"), "l2_cache_bytes", min_val=1)
            if l2_err is not None or rep_l2_b is None:
                l2_errs = [
                    f"Timed run {slot} invalid/omitted required measured {l2_err or 'l2_cache_bytes'}; cannot verify cold-L2 eviction."
                ]
                return _finalize({
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_L2_FLUSH_UNVERIFIED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "warmup_runs": warmup_runs,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "rejected_slots": [_make_refused_slot(slot, slot_nonce, lbl, inv_start_s, inv_end_s, res, l2_errs)],
                    "errors": l2_errs,
                })
            if observed_l2_bytes_list and rep_l2_b != observed_l2_bytes_list[0]:
                l2_errs = [
                    f"Timed run {slot} reported inconsistent l2_cache_bytes={rep_l2_b} vs earlier {observed_l2_bytes_list[0]}; "
                    "device L2 must remain consistent across all timed slots."
                ]
                return _finalize({
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_L2_FLUSH_UNVERIFIED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "warmup_runs": warmup_runs,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "rejected_slots": [_make_refused_slot(slot, slot_nonce, lbl, inv_start_s, inv_end_s, res, l2_errs)],
                    "errors": l2_errs,
                })
            observed_l2_bytes_list.append(rep_l2_b)
            max_observed_l2_bytes = max(observed_l2_bytes_list)
            required_bytes_now = max(min_flush_bytes, max_observed_l2_bytes + 1)

            flushed, fl_err = require_strict_int(res.get("l2_flushed_bytes"), "l2_flushed_bytes", min_val=1)
            if fl_err is not None or flushed is None or flushed < required_bytes_now:
                fl_errs = [
                    f"Timed run {slot} reported l2_flushed_bytes={res.get('l2_flushed_bytes')!r} < required {required_bytes_now} B "
                    f"(must be an exact integer exceeding both 128 MiB and actual device L2 {max_observed_l2_bytes} B)."
                ]
                return _finalize({
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_L2_FLUSH_UNVERIFIED",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "warmup_runs": warmup_runs,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "rejected_slots": [_make_refused_slot(slot, slot_nonce, lbl, inv_start_s, inv_end_s, res, fl_errs)],
                    "errors": fl_errs,
                })

            # Enforce exact deployment tensor byte-hash binding against receipt AND across ALL arms/slots!
            th_errs: list[str] = []
            if req_dep_hashes:
                for tk, exp_v in req_dep_hashes.items():
                    got_v = str(res.get(tk) or "").strip().lower()
                    if not got_v:
                        th_errs.append(f"{slot}: bench runner omitted required tensor hash {tk!r} (expected {exp_v!r})")
                    elif got_v != exp_v:
                        th_errs.append(f"{slot}: bench runner {tk}={got_v!r} conflicts with diff-tested {exp_v!r}")
            # Cross-slot & cross-arm tensor/input hash consistency (rejects different arm input hashes!)
            for tk in TENSOR_HASH_KEYS:
                if res.get(tk) is not None:
                    gv = str(res[tk]).strip().lower()
                    if len(gv) != 64 or any(ch not in "0123456789abcdef" for ch in gv):
                        th_errs.append(f"{slot}: invalid {tk}={res[tk]!r} (expected 64-hex sha256)")
                    elif tk in observed_cross_slot_hashes and observed_cross_slot_hashes[tk] != gv:
                        th_errs.append(
                            f"{slot}: inconsistent cross-arm {tk}={gv!r} vs earlier {observed_cross_slot_hashes[tk]!r}"
                        )
                    else:
                        observed_cross_slot_hashes[tk] = gv
                elif tk in observed_cross_slot_hashes:
                    th_errs.append(
                        f"{slot}: omitted {tk!r} reported by earlier slots (expected {observed_cross_slot_hashes[tk]!r})"
                    )
            if th_errs:
                return _finalize({
                    "schema": PICK_SCHEMA,
                    "ok": False,
                    "status": "REFUSED_RUNNER_MISMATCH",
                    "spec_id": spec_id,
                    "sm_arch": norm_sm,
                    "cold_l2_verified": False,
                    "warmup_runs": warmup_runs,
                    "execution_order": execution_order,
                    "raw_samples": raw_samples,
                    "rejected_slots": [_make_refused_slot(slot, slot_nonce, lbl, inv_start_s, inv_end_s, res, th_errs)],
                    "errors": th_errs,
                })

            # Retain complete raw per-reading telemetry provenance, controller windows, and warmup details
            telem_blk = res.get("telemetry") if isinstance(res.get("telemetry"), dict) else {}
            raw_telem_intervals = (
                res.get("telemetry_sample_intervals_s")
                if isinstance(res.get("telemetry_sample_intervals_s"), list)
                else (telem_blk.get("sample_intervals_s") if isinstance(telem_blk.get("sample_intervals_s"), list) else [])
            )
            raw_telem_timestamps = (
                res.get("telemetry_timestamps_s")
                if isinstance(res.get("telemetry_timestamps_s"), list)
                else (telem_blk.get("timestamps_s") if isinstance(telem_blk.get("timestamps_s"), list) else [])
            )
            raw_telem_samples = (
                res.get("telemetry_samples")
                if isinstance(res.get("telemetry_samples"), list)
                else (telem_blk.get("samples") if isinstance(telem_blk.get("samples"), list) else [])
            )
            raw_telem_uuid = (
                res.get("telemetry_device_uuid")
                or telem_blk.get("device_uuid")
                or telem_blk.get("uuid")
            )

            # ALWAYS compute inference and drift strictly from the recomputed median of `raw_samples_us`!
            dur = recomputed_med
            round_vals[lbl].append(dur)
            if lbl == base_label:
                base_all_slots.append(dur)
            sample_rec: dict[str, Any] = {
                "round": r_idx,
                "slot": slot,
                "run_nonce": slot_nonce,
                "variant": lbl,
                "device": got_dev_sig[0],
                "device_index": got_dev_sig[1],
                "device_uuid": got_dev_sig[2],
                "controller_start_s": inv_start_s,
                "controller_end_s": inv_end_s,
                "measurement_start_s": prev_start_s,
                "measurement_end_s": prev_end_s,
                "telemetry_provenance_ok": telem_prov_ok,
                "telemetry_device_uuid": raw_telem_uuid,
                "telemetry_sample_intervals_s": raw_telem_intervals,
                "telemetry_timestamps_s": raw_telem_timestamps,
                "telemetry_samples": raw_telem_samples,
                "telemetry_sample_count": len(raw_telem_samples) if raw_telem_samples else len(raw_telem_intervals),
                "median_us": dur,
                "recomputed_median_us": dur,
                "reported_median_us": _finite_pos(res.get("median_us")),
                "l2_cache_bytes": rep_l2_b,
                "l2_flushed_bytes": flushed,
                "l2_eviction_method": res.get("l2_eviction_method", "unknown"),
                "l2_eviction_checksum": res.get("l2_eviction_checksum"),
                "warmup_requested": req_warmup,
                "warmup": int(res["warmup"]),
                "warmup_executed": res.get("warmup_executed", int(res["warmup"])),
                "prewarm_iters_executed": res.get("prewarm_iters_executed"),
                "iters": int(res["iters"]),
                "clock_sm_mhz": (
                    derived_telem_summary["clock_sm_mhz"]
                    if derived_telem_summary is not None
                    else _finite_pos(res.get("clock_sm_mhz"))
                ),
                "clock_mem_mhz": _finite_pos(res.get("clock_mem_mhz")),
                "power_w": (
                    derived_telem_summary["power_w"]
                    if derived_telem_summary is not None
                    else _finite_pos(res.get("power_w"))
                ),
                "temp_c": (
                    derived_telem_summary["temp_c"]
                    if derived_telem_summary is not None
                    else _finite_pos(res.get("temp_c"))
                ),
                "runner_raw_samples_us": parsed_raw_samples,
            }
            if res.get("binary_sha256") is not None:
                sample_rec["binary_sha256"] = str(res["binary_sha256"]).strip().lower()
            if res.get("input_digest_sha256") is not None:
                sample_rec["input_digest_sha256"] = str(res["input_digest_sha256"])
            for tk in TENSOR_HASH_KEYS:
                if res.get(tk) is not None:
                    sample_rec[tk] = str(res[tk]).strip().lower()
            paired_slot: dict[str, float] = {}
            for pk in PAIRED_METRIC_KEYS:
                pv = _finite_pos(res.get(pk))
                if pv is not None:
                    paired_slot[pk] = pv
            if paired_slot:
                sample_rec["paired_metrics"] = paired_slot
            raw_samples.append(sample_rec)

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

    # 6. Fresh hardware telemetry & within/across-round drift rejection (chip-aware defaults for GB10 SoC)
    telem_cfg = resolve_pick_telemetry_thresholds(
        chip=chip,
        expected_chip=expected_chip,
        device=manifest["device"],
        receipt=receipt_obj,
        sm_arch=norm_sm,
        max_clock_drift_pct=max_clock_drift_pct,
        max_power_drift_pct=max_power_drift_pct,
        max_temp_drift_c=max_temp_drift_c,
        max_timing_drift_pct=max_timing_drift_pct,
    )
    drift = evaluate_telemetry_drift(
        raw_samples,
        max_clock_drift_pct=telem_cfg["max_clock_drift_pct"],
        max_power_drift_pct=telem_cfg["max_power_drift_pct"],
        max_temp_drift_c=telem_cfg["max_temp_drift_c"],
        max_temp_c=max_temp_c,
        within_round_timing_drift_pct=within_drift,
        across_round_timing_drift_pct=across_drift,
        max_timing_drift_pct=telem_cfg["max_timing_drift_pct"],
        require_hardware_telemetry=True,
        explicit_clock_drift_limit=(max_clock_drift_pct is not None),
    )
    drift["telemetry_defaults_profile"] = telem_cfg["profile"]
    drift["thresholds"] = {
        "max_clock_drift_pct": telem_cfg["max_clock_drift_pct"],
        "max_power_drift_pct": telem_cfg["max_power_drift_pct"],
        "max_temp_drift_c": telem_cfg["max_temp_drift_c"],
        "max_temp_c": float(max_temp_c),
        "max_timing_drift_pct": telem_cfg["max_timing_drift_pct"],
    }
    if telem_cfg.get("ncu_memory_counter_note"):
        drift["ncu_memory_counter_note"] = telem_cfg["ncu_memory_counter_note"]
    if not drift["ok"]:
        status = "REFUSED_MISSING_TELEMETRY" if not drift["telemetry_complete"] else "REJECTED_DRIFT"
        return _finalize({
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": status,
            "winner_selected": False,
            "cache_written": False,
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "device": manifest["device"],
            "base_shape": base_shape,
            "l2_flush_mib": eff_flush_mib,
            "actual_l2_bytes_observed": max_observed_l2_bytes,
            "cold_l2_verified": True,
            "warmup_count": len(warmup_runs),
            "warmup_runs": warmup_runs,
            "rounds": len(schedule),
            "execution_order": execution_order,
            "raw_samples": raw_samples,
            "telemetry_defaults_profile": telem_cfg["profile"],
            "drift": drift,
            "cache_path": None,
            "errors": list(drift["violations"]),
            **({"ncu_memory_counter_note": telem_cfg["ncu_memory_counter_note"]} if telem_cfg.get("ncu_memory_counter_note") else {}),
        })

    # 7. Compare all candidates using paired trials and multiplicity correction.
    winner_label, winner_stats, comparisons, tied_candidates = _select_winner(
        labels, per_round_variant_us, alpha=alpha, drift_pct=drift["timing_drift_pct"],
        min_speedup_pct=min_speedup_pct,
    )

    # 8. Re-verify receipt & on-disk artifacts RIGHT BEFORE finalizing decision or saving cache (TOCTOU guard!)
    re_ok, re_errs = verify_diff_receipt(
        receipt_obj,
        spec=spec,
        device=device,
        require_pick_eligible=True,
        allow_tolerance_parity=allow_tolerance_parity,
    )
    if not re_ok:
        return _finalize({
            "schema": PICK_SCHEMA,
            "ok": False,
            "status": "REFUSED_DIFF_TEST",
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "errors": ["Pre-save re-verification failed: " + "; ".join(re_errs)],
        })

    paired_summary = summarize_paired_metrics(raw_samples, base_label=base_label)
    pick_warnings: list[dict[str, Any]] = list(paired_summary.get("warnings") or [])

    base_round_samples = per_round_variant_us.get(base_label) or []
    cand_round_samples: list[float] | None = None
    for lbl in labels:
        if lbl != base_label and per_round_variant_us.get(lbl):
            cand_round_samples = per_round_variant_us[lbl]
            break
    control_variance = evaluate_control_variance(
        base_round_samples,
        candidate_samples=cand_round_samples,
        metric_name="baseline_round_us",
    )
    if control_variance.get("detected"):
        cstats = control_variance["control_stats"]
        pick_warnings.append({
            "code": "CONTROL_VARIANCE_DETECTED",
            "severity": "WARNING",
            "message": (
                f"Baseline control rounds varied significantly across repeats "
                f"(min={cstats['min']}, max={cstats['max']}, mean={cstats['mean']}, "
                f"std={cstats['std']}, cv={cstats['cv_pct']}%). "
                "Prefer fixed-depth / replicated ABBA comparison before rejecting candidates."
            ),
            "control_stats": cstats,
            "recommendations": control_variance["recommendations"],
        })

    # Explicit NO_WINNER on tied, near-tied, or inconclusive evidence: NEVER default to baseline and NEVER write/overwrite cache!
    if winner_label is None or winner_stats is None:
        return _finalize({
            "schema": PICK_SCHEMA,
            "ok": True,
            "status": "NO_WINNER",
            "winner_selected": False,
            "cache_written": False,
            "reason": (
                "No candidate achieved a statistically significant speedup over baseline "
                f"(min_speedup_pct={min_speedup_pct}, alpha={alpha}); no winner selected and cache preserved unchanged."
            ),
            "spec_id": spec_id,
            "sm_arch": norm_sm,
            "device": manifest["device"],
            "observed_device_name": observed_dev_sig[0] if observed_dev_sig else None,
            "observed_device_index": observed_dev_sig[1] if observed_dev_sig else None,
            "observed_device_uuid": observed_dev_sig[2] if observed_dev_sig else None,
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
            "warmup_runs": warmup_runs,
            "rounds": len(schedule),
            "execution_order": execution_order,
            "raw_samples": raw_samples,
            "telemetry_defaults_profile": telem_cfg["profile"],
            "drift": drift,
            "control_variance": control_variance,
            "per_round_variant_us": {k: [round(x, 4) for x in v] for k, v in per_round_variant_us.items()},
            "comparisons": comparisons,
            "winner_label": None,
            "winner_binary_sha256": None,
            "winner_stats": None,
            "cache_path": None,
            **({"paired_metrics": paired_summary} if paired_summary.get("present") else {}),
            **({"warnings": pick_warnings} if pick_warnings else {}),
            **({"ncu_memory_counter_note": telem_cfg["ncu_memory_counter_note"]} if telem_cfg.get("ncu_memory_counter_note") else {}),
        })

    winner_sha = manifest_by_label[winner_label]["binary_sha256"]
    eff_cached_dev = dict(manifest["device"])
    if observed_dev_sig is not None:
        if not eff_cached_dev.get("name") or eff_cached_dev.get("name") == "unknown-device":
            eff_cached_dev["name"] = observed_dev_sig[0]
        eff_cached_dev.setdefault("device_index", observed_dev_sig[1])
        eff_cached_dev.setdefault("device_uuid", observed_dev_sig[2])
    cache_entry = {
        **bindings,
        "schema": PICK_SCHEMA,
        "spec_id": spec_id,
        "sm_arch": norm_sm,
        "device": eff_cached_dev,
        "observed_device_name": observed_dev_sig[0] if observed_dev_sig else None,
        "observed_device_index": observed_dev_sig[1] if observed_dev_sig else None,
        "observed_device_uuid": observed_dev_sig[2] if observed_dev_sig else None,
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

    return _finalize({
        "schema": PICK_SCHEMA,
        "ok": True,
        "status": "PICKED",
        "winner_selected": True,
        "cache_written": bool(saved_path),
        "spec_id": spec_id,
        "sm_arch": norm_sm,
        "device": manifest["device"],
        "observed_device_name": observed_dev_sig[0] if observed_dev_sig else None,
        "observed_device_index": observed_dev_sig[1] if observed_dev_sig else None,
        "observed_device_uuid": observed_dev_sig[2] if observed_dev_sig else None,
        "base_shape": base_shape,
        "workload_digest": workload_digest,
        "shapes_digest": receipt_obj["shapes_digest"],
        "manifest_sha256": manifest_sha256,
        "diff_receipt_sha256": receipt_obj["receipt_sha256"],
        "diff_receipt_digest": receipt_obj["receipt_sha256"],
        "parity_mode": receipt_obj.get("parity_mode"),
        "allow_tolerance_parity": bool(allow_tolerance_parity),
        "tolerance": receipt_obj.get("tolerance"),
        "l2_flush_mib": eff_flush_mib,
        "actual_l2_bytes_observed": max_observed_l2_bytes,
        "cold_l2_verified": True,
        "warmup_count": len(warmup_runs),
        "warmup_runs": warmup_runs,
        "rounds": len(schedule),
        "rotate_schedule": bool(rotate_schedule),
        "execution_order": execution_order,
        "raw_samples": raw_samples,
        "telemetry_defaults_profile": telem_cfg["profile"],
        "drift": drift,
        "control_variance": control_variance,
        "per_round_variant_us": {k: [round(x, 4) for x in v] for k, v in per_round_variant_us.items()},
        "comparisons": comparisons,
        "family_alpha": float(alpha),
        "explicit_clock_drift_limit": max_clock_drift_pct is not None,
        "tie_policy": "first_in_spec_order_among_significant_winners",
        "tied_candidates": list(tied_candidates) if len(tied_candidates) > 1 else [],
        "winner_label": winner_label,
        "winner_binary_sha256": winner_sha,
        "winner_stats": winner_stats,
        "cache_path": saved_path,
        **({"paired_metrics": paired_summary} if paired_summary.get("present") else {}),
        **({"warnings": pick_warnings} if pick_warnings else {}),
        **({"ncu_memory_counter_note": telem_cfg["ncu_memory_counter_note"]} if telem_cfg.get("ncu_memory_counter_note") else {}),
    })
