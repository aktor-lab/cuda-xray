"""Core optimization methodology primitives: KL-tolerance parity, salvage triage, and control variance.

Centralizes the shared decision policies used across `diff-test`, `race`, `pick`,
`graduate`, `ablate`, and the stateful coach so every verb applies consistent,
anti-regression semantics:
  - `kl_tol` default parity mode for floating-point inference kernels (`max_kl = 0.001`),
    with `bit_exact` explicitly opt-in for deterministic integer/layout/index transforms.
  - First-class `SALVAGE_CANDIDATE` verdict whenever a fast candidate (`>= +10%` standalone
    OR `>= +5%` E2E) fails parity/KL, preserving the branch and emitting ordered root-cause
    debugging steps instead of instructing an immediate revert.
  - First-class `CONTROL_VARIANCE_DETECTED` diagnostic when repeated baseline control runs
    exhibit self-drift or spread overlapping candidate delta, recommending variance-controlled
    fixed-depth / replicated-ABBA evaluation instead of blind candidate discard.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Sequence

DEFAULT_PARITY_MODE = "kl_tol"
VALID_PARITY_MODES: tuple[str, ...] = ("kl_tol", "bit_exact", "tolerance")
CLI_PARITY_MODES: tuple[str, ...] = ("kl_tol", "bit_exact")

# Grounded on production FP16/BF16 Tensor Core prefill receipts:
# clean KL-matched kernels sit around +6.5e-5 to +6.9e-5 KL delta while broken
# low-precision paths exceed +7.9e-3 KL delta. 0.001 gives ~10x safety margin on both sides.
DEFAULT_MAX_KL = 0.001

DEFAULT_SALVAGE_STANDALONE_PCT = 10.0
DEFAULT_SALVAGE_E2E_PCT = 5.0

DEFAULT_CONTROL_CV_THRESHOLD_PCT = 1.5
DEFAULT_CONTROL_SPREAD_THRESHOLD_PCT = 2.0

INT_DTYPES: frozenset[str] = frozenset({"i32", "u32", "i16", "u16", "i8", "u8"})
FLOAT_DTYPES: frozenset[str] = frozenset({"f32", "f64", "f16", "bf16"})

# Sensible non-logit float tolerances for `kl_tol` mode when explicit atol/rtol are not supplied.
KL_TOL_DTYPE_DEFAULTS: dict[str, tuple[float, float]] = {
    "bf16": (2e-2, 2e-2),
    "f16": (5e-3, 5e-3),
    "f32": (1e-4, 1e-4),
    "f64": (1e-6, 1e-6),
}


def normalize_parity_mode(
    mode: str | None,
    *,
    dtype: str | None = None,
    allow_legacy_tolerance: bool = True,
) -> str:
    """Resolve and validate parity mode (`kl_tol`, `bit_exact`, or optional legacy `tolerance`).

    When `mode` is omitted (`None`), floating-point inference dtypes default to `kl_tol`,
    while integer dtypes default to `bit_exact`.
    """
    if mode is None or str(mode).strip() == "":
        if dtype is not None and str(dtype).strip().lower() in INT_DTYPES:
            return "bit_exact"
        return DEFAULT_PARITY_MODE

    norm = str(mode).strip().lower().replace("-", "_")
    allowed = VALID_PARITY_MODES if allow_legacy_tolerance else CLI_PARITY_MODES
    if norm not in allowed:
        raise ValueError(f"Invalid parity_mode {mode!r}; expected one of {allowed}.")
    return norm


def resolve_kl_tol_bounds(
    dtype: str,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> tuple[float, float]:
    """Return effective `(atol, rtol)` for `kl_tol` mode, applying dtype defaults if unset."""
    dt = str(dtype or "f32").strip().lower()
    a = float(atol)
    r = float(rtol)
    if dt in FLOAT_DTYPES and a == 0.0 and r == 0.0:
        return KL_TOL_DTYPE_DEFAULTS[dt]
    return a, r


def compute_softmax_kl_delta(
    base_vals: Sequence[float],
    cand_vals: Sequence[float],
) -> tuple[float, bool]:
    """Compute numerically stable forward softmax KL(P_base || P_cand) and top-1 argmax match.

    Returns `(kl_delta, top1_match)`. For non-empty finite float sequences, KL is always >= 0.0.
    """
    n = min(len(base_vals), len(cand_vals))
    if n == 0:
        return 0.0, True

    b_floats = [float(base_vals[i]) for i in range(n)]
    c_floats = [float(cand_vals[i]) for i in range(n)]
    if not all(math.isfinite(x) for x in b_floats) or not all(math.isfinite(x) for x in c_floats):
        return float("inf"), False

    b_max_idx = max(range(n), key=lambda i: b_floats[i])
    c_max_idx = max(range(n), key=lambda i: c_floats[i])
    top1_match = b_max_idx == c_max_idx

    if b_floats == c_floats:
        return 0.0, True

    b_m = b_floats[b_max_idx]
    c_m = c_floats[c_max_idx]
    b_exps = [math.exp(x - b_m) for x in b_floats]
    c_exps = [math.exp(x - c_m) for x in c_floats]
    b_lse = b_m + math.log(sum(b_exps))
    c_lse = c_m + math.log(sum(c_exps))
    b_sum = sum(b_exps)

    kl = 0.0
    for i in range(n):
        p = b_exps[i] / b_sum
        if p > 0.0:
            log_p = b_floats[i] - b_lse
            log_q = c_floats[i] - c_lse
            kl += p * (log_p - log_q)
    return max(0.0, float(kl)), top1_match


def evaluate_salvage_candidate(
    *,
    speedup_pct: float | None = None,
    e2e_speedup_pct: float | None = None,
    parity_ok: bool = True,
    kl_ok: bool = True,
    bug_category: str | None = None,
    failure_summary: str | None = None,
    standalone_threshold_pct: float = DEFAULT_SALVAGE_STANDALONE_PCT,
    e2e_threshold_pct: float = DEFAULT_SALVAGE_E2E_PCT,
    branch_ref: str | None = None,
    patch_path: str | None = None,
    candidate_label: str | None = None,
) -> dict[str, Any]:
    """Classify whether a parity-failing but fast candidate should be salvaged instead of reverted.

    Triggers `SALVAGE_CANDIDATE` when parity or KL fails AND either:
      - standalone speedup >= `standalone_threshold_pct` (default +10.0%), OR
      - E2E speedup >= `e2e_threshold_pct` (default +5.0%).
    """
    parity_failed = (not bool(parity_ok)) or (not bool(kl_ok))
    standalone_fast = (
        speedup_pct is not None
        and math.isfinite(float(speedup_pct))
        and float(speedup_pct) >= float(standalone_threshold_pct)
    )
    e2e_fast = (
        e2e_speedup_pct is not None
        and math.isfinite(float(e2e_speedup_pct))
        and float(e2e_speedup_pct) >= float(e2e_threshold_pct)
    )
    is_salvage = bool(parity_failed and (standalone_fast or e2e_fast))

    if not is_salvage:
        return {
            "is_salvage_candidate": False,
            "verdict": None,
            "preserve_branch": False,
            "salvage_guidance": None,
        }

    reason_parts: list[str] = []
    if standalone_fast and speedup_pct is not None:
        reason_parts.append(f"+{float(speedup_pct):.2f}% standalone (>= +{float(standalone_threshold_pct):.1f}%)")
    if e2e_fast and e2e_speedup_pct is not None:
        reason_parts.append(f"+{float(e2e_speedup_pct):.2f}% E2E (>= +{float(e2e_threshold_pct):.1f}%)")

    summary = (
        failure_summary
        or (f"Parity/KL check failed (bug_category={bug_category})" if bug_category else "Parity/KL check failed")
    )

    ordered_debug_steps = [
        "1. Preserve the candidate branch/patch behind a runtime toggle (do NOT revert or discard the fast path).",
        "2. Isolate the first-diff boundary (layer, token position, tensor index, KV-cache/prefix-staging bucket, or dispatch shape) against baseline.",
        "3. Inspect tail/mask bounds, cross-bucket cache invariance, and shared-memory/barrier synchronization (`cuda-xray check` + `verify-sync`).",
        "4. Fix the root-cause defect on the fast path while preserving its memory-access and compute layout.",
        "5. Re-run `cuda-xray check` and `--parity-mode kl_tol` verification (plus `lean-proof` if sync/index eligible) before considering revert.",
    ]

    return {
        "is_salvage_candidate": True,
        "verdict": "SALVAGE_CANDIDATE",
        "preserve_branch": True,
        "branch_metadata": {
            "candidate_label": candidate_label,
            "branch_ref": branch_ref,
            "patch_path": patch_path,
            "do_not_revert": True,
        },
        "salvage_guidance": {
            "trigger_reason": "Major speedup with fixable parity/KL defect: " + " and ".join(reason_parts),
            "observed_speedup_pct": round(float(speedup_pct), 4) if speedup_pct is not None else None,
            "observed_e2e_speedup_pct": round(float(e2e_speedup_pct), 4) if e2e_speedup_pct is not None else None,
            "standalone_threshold_pct": float(standalone_threshold_pct),
            "e2e_threshold_pct": float(e2e_threshold_pct),
            "bug_category": bug_category,
            "parity_failure_summary": summary,
            "ordered_debug_steps": ordered_debug_steps,
        },
    }


def evaluate_control_variance(
    control_samples: Sequence[float],
    *,
    candidate_value: float | None = None,
    candidate_samples: Sequence[float] | None = None,
    metric_name: str = "metric",
    cv_threshold_pct: float = DEFAULT_CONTROL_CV_THRESHOLD_PCT,
    spread_threshold_pct: float = DEFAULT_CONTROL_SPREAD_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Detect baseline/control self-drift across repeated control runs.

    Emits `CONTROL_VARIANCE_DETECTED` when `len(control_samples) >= 2` and either:
      - control `cv_pct > cv_threshold_pct`, OR
      - control `spread_pct > spread_threshold_pct`, OR
      - control spread overlaps/exceeds candidate delta (`spread > 0` and
        `abs(candidate_mean - control_mean) <= 1.5 * spread`).
    """
    vals = [float(x) for x in control_samples if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))]
    if len(vals) < 2:
        return {
            "detected": False,
            "code": None,
            "metric_name": metric_name,
            "control_stats": {
                "samples": [round(v, 6) for v in vals],
                "count": len(vals),
                "min": round(min(vals), 6) if vals else None,
                "max": round(max(vals), 6) if vals else None,
                "spread": 0.0 if vals else None,
                "spread_pct": 0.0 if vals else None,
                "mean": round(vals[0], 6) if vals else None,
                "std": 0.0 if vals else None,
                "cv_pct": 0.0 if vals else None,
            },
            "candidate_mean": None,
            "delta_vs_control_mean": None,
            "overlaps_candidate_delta": False,
            "do_not_blind_reject": False,
            "recommendations": [],
        }

    c_min = min(vals)
    c_max = max(vals)
    c_mean = statistics.mean(vals)
    c_std = statistics.stdev(vals)
    c_spread = c_max - c_min
    denom = abs(c_mean) if abs(c_mean) > 1e-12 else 1.0
    cv_pct = (c_std / denom) * 100.0
    spread_pct = (c_spread / denom) * 100.0

    cand_mean: float | None = None
    if candidate_samples:
        cvals = [
            float(x)
            for x in candidate_samples
            if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
        ]
        if cvals:
            cand_mean = statistics.mean(cvals)
    if cand_mean is None and candidate_value is not None and math.isfinite(float(candidate_value)):
        cand_mean = float(candidate_value)

    delta_vs_ctrl = (cand_mean - c_mean) if cand_mean is not None else None
    overlaps = bool(
        delta_vs_ctrl is not None
        and c_spread > 0.0
        and abs(delta_vs_ctrl) <= (1.5 * c_spread + 1e-12)
    )
    detected = bool(
        (cv_pct > float(cv_threshold_pct))
        or (spread_pct > float(spread_threshold_pct))
        or overlaps
    )

    recommendations = (
        [
            "Pin speculative draft depth / disable adaptive prefix-limit cutoff before judging candidate acceptance.",
            "Fix RNG seed and run matched warmup before measurement (avoid cold-boot scheduler drift).",
            "Use replicated interleaved ABBA panels (`--replicates >= 2`) so control noise is paired out.",
            "Separate per-round kernel latency (`ms_per_round`) from acceptance/trajectory (`tau`, `verif_rounds`) rather than blindly discarding the candidate.",
        ]
        if detected
        else []
    )

    return {
        "detected": detected,
        "code": "CONTROL_VARIANCE_DETECTED" if detected else None,
        "metric_name": metric_name,
        "control_stats": {
            "samples": [round(v, 6) for v in vals],
            "count": len(vals),
            "min": round(c_min, 6),
            "max": round(c_max, 6),
            "spread": round(c_spread, 6),
            "spread_pct": round(spread_pct, 4),
            "mean": round(c_mean, 6),
            "std": round(c_std, 6),
            "cv_pct": round(cv_pct, 4),
        },
        "candidate_mean": round(cand_mean, 6) if cand_mean is not None else None,
        "delta_vs_control_mean": round(delta_vs_ctrl, 6) if delta_vs_ctrl is not None else None,
        "overlaps_candidate_delta": overlaps,
        "do_not_blind_reject": detected,
        "recommendations": recommendations,
    }
