"""Pure-stdlib paired statistical inference for fixed-horizon warm ABBA GPU benchmarks.

All confidence intervals and two-sided Student-t p-values are computed consistently in
log-ratio space and then back-transformed to percentage speedups via `expm1(...) * 100`.
No invalid/non-positive samples are silently dropped; paired comparisons require `n >= 2`
matched positive finite observations. Supports Holm-Bonferroni step-down multiplicity
correction across multiple candidate variants (distinct from conservative Bonferroni
simultaneous CIs at `alpha / m`).

Full-precision unrounded floats are preserved in `*_exact` fields so downstream selection
and `holm_bonferroni_adjust` never lose precision to display rounding.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Sequence

# Exact two-sided Student-t critical values for df=1..30 at standard alpha levels.
_T_TABLE: dict[float, dict[int, float]] = {
    0.10: {
        1: 6.31375, 2: 2.91999, 3: 2.35336, 4: 2.13185, 5: 2.01505,
        6: 1.94318, 7: 1.89458, 8: 1.85955, 9: 1.83311, 10: 1.81246,
        11: 1.79588, 12: 1.78229, 13: 1.77093, 14: 1.76131, 15: 1.75305,
        16: 1.74588, 17: 1.73961, 18: 1.73406, 19: 1.72913, 20: 1.72472,
        21: 1.72074, 22: 1.71714, 23: 1.71387, 24: 1.71088, 25: 1.70814,
        26: 1.70562, 27: 1.70329, 28: 1.70113, 29: 1.69913, 30: 1.69726,
    },
    0.05: {
        1: 12.70620, 2: 4.30265, 3: 3.18245, 4: 2.77645, 5: 2.57058,
        6: 2.44691, 7: 2.36462, 8: 2.30600, 9: 2.26216, 10: 2.22814,
        11: 2.20099, 12: 2.17881, 13: 2.16037, 14: 2.14479, 15: 2.13145,
        16: 2.11991, 17: 2.10982, 18: 2.10092, 19: 2.09302, 20: 2.08596,
        21: 2.07961, 22: 2.07387, 23: 2.06866, 24: 2.06390, 25: 2.05954,
        26: 2.05553, 27: 2.05183, 28: 2.04841, 29: 2.04523, 30: 2.04227,
    },
    0.01: {
        1: 63.65674, 2: 9.92484, 3: 5.84091, 4: 4.60409, 5: 4.03214,
        6: 3.70743, 7: 3.49948, 8: 3.35539, 9: 3.24984, 10: 3.16927,
        11: 3.10581, 12: 3.05454, 13: 3.01228, 14: 2.97684, 15: 2.94671,
        16: 2.92078, 17: 2.89823, 18: 2.87844, 19: 2.86093, 20: 2.84534,
        21: 2.83136, 22: 2.81876, 23: 2.80734, 24: 2.79694, 25: 2.78744,
        26: 2.77871, 27: 2.77068, 28: 2.76326, 29: 2.75639, 30: 2.75000,
    },
}


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-float(z) / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Acklam rational approximation for standard normal inverse CDF."""
    p = float(p)
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        raise ValueError(f"p must be strictly in (0, 1), got {p}")
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_it = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) using math.lgamma + Lentz CF."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value via regularized incomplete beta function."""
    t = abs(float(t_stat))
    eff_df = max(float(df), 1.0)
    if not math.isfinite(t):
        return 0.0
    if t == 0.0:
        return 1.0
    x = eff_df / (eff_df + t * t)
    p = _reg_inc_beta(0.5 * eff_df, 0.5, x)
    return min(1.0, max(0.0, p))


def student_t_critical(df: float, alpha: float = 0.05) -> float:
    """Exact two-sided Student-t critical value for degrees of freedom `df` via bisection."""
    eff_alpha = float(alpha)
    if not math.isfinite(eff_alpha) or not (0.0 < eff_alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    eff_df = max(float(df), 1.0)
    int_df = int(round(eff_df))
    if abs(eff_df - int_df) < 1e-9 and 1 <= int_df <= 30:
        for key_a, tbl in _T_TABLE.items():
            if abs(eff_alpha - key_a) < 1e-9:
                return tbl[int_df]
    # Exact monotonic bisection inverting student_t_two_sided_p(t, df) == alpha
    lo = 0.0
    hi = max(2.0, norm_ppf(1.0 - eff_alpha / 2.0) * 2.0)
    while student_t_two_sided_p(hi, eff_df) > eff_alpha and hi < 1e9:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, eff_df) > eff_alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _validate_positive_finite(values: Sequence[Any], name: str) -> list[float]:
    out: list[float] = []
    for idx, x in enumerate(values):
        if x is None or isinstance(x, bool):
            raise ValueError(f"{name}[{idx}] is invalid ({x!r}); positive finite number required")
        try:
            f = float(x)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}[{idx}] is non-numeric ({x!r})") from exc
        if not math.isfinite(f) or f <= 0.0:
            raise ValueError(f"{name}[{idx}] must be > 0 and finite, got {x!r}")
        out.append(f)
    return out


def paired_speedup_stats(
    baseline_vals: Sequence[float],
    candidate_vals: Sequence[float],
    *,
    lower_is_better: bool = True,
    alpha: float = 0.05,
    drift_pct: float | None = None,
    min_noise_floor_pct: float = 0.25,
    min_pairs: int = 2,
) -> dict[str, Any]:
    """Compute exact log-space paired Student-t speedup %, CI, and consistent p-value.

    Strict invariants:
      - Never drops invalid/zero/NaN samples silently; any invalid slot returns `ok=False`
        and `statistically_significant=False` (or unequal paired lengths return `ok=False`).
      - Requires at least `min_pairs` (>= 2) paired observations before declaring significance.
      - Point estimate, adjusted SE, Student-t CI, and exact two-sided p-value are ALL computed
        in log-ratio space; CI endpoints are back-transformed via `expm1(...) * 100`.
    """
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if drift_pct is not None and (not math.isfinite(float(drift_pct)) or float(drift_pct) < 0.0):
        raise ValueError(f"drift_pct must be finite and >= 0, got {drift_pct}")

    def _invalid(reason: str) -> dict[str, Any]:
        return {
            "ok": False,
            "error": reason,
            "n_base": len(baseline_vals),
            "n_cand": len(candidate_vals),
            "paired": len(baseline_vals) == len(candidate_vals),
            "baseline_median": None,
            "candidate_median": None,
            "speedup_ratio": None,
            "speedup_pct": None,
            "speedup_pct_exact": None,
            "geom_speedup_pct": None,
            "geom_speedup_pct_exact": None,
            "mean_log_ratio": None,
            "mean_log_ratio_exact": None,
            "se_log": None,
            "se_log_exact": None,
            "drift_adjusted_se_log": None,
            "drift_adjusted_se_log_exact": None,
            "df": 0.0,
            "alpha": float(alpha),
            "ci_low_pct": None,
            "ci_low_pct_exact": None,
            "ci_high_pct": None,
            "ci_high_pct_exact": None,
            "p_value": 1.0,
            "p_value_exact": 1.0,
            "noise_floor_pct": float(min_noise_floor_pct),
            "statistically_significant": False,
        }

    if len(baseline_vals) != len(candidate_vals):
        return _invalid(f"unpaired sample lengths: baseline={len(baseline_vals)} vs candidate={len(candidate_vals)}")
    try:
        b_raw = _validate_positive_finite(baseline_vals, "baseline")
        c_raw = _validate_positive_finite(candidate_vals, "candidate")
    except ValueError as exc:
        return _invalid(str(exc))

    n = len(b_raw)
    if n < max(2, int(min_pairs)):
        b_med = statistics.median(b_raw) if b_raw else None
        c_med = statistics.median(c_raw) if c_raw else None
        ratio = ((b_med / c_med) if lower_is_better else (c_med / b_med)) if (b_med and c_med) else None
        out = _invalid(f"insufficient paired observations: n={n} < required min_pairs={max(2, int(min_pairs))}")
        out["baseline_median"] = round(b_med, 4) if b_med is not None else None
        out["candidate_median"] = round(c_med, 4) if c_med is not None else None
        out["speedup_ratio"] = round(ratio, 4) if ratio is not None else None
        out["speedup_pct"] = round((ratio - 1.0) * 100.0, 3) if ratio is not None else None
        return out

    # Log-ratio > 0 means candidate is BETTER than baseline
    log_ratios = [
        math.log(b / c) if lower_is_better else math.log(c / b)
        for b, c in zip(b_raw, c_raw)
    ]
    mean_lr = sum(log_ratios) / n
    var_lr = sum((x - mean_lr) ** 2 for x in log_ratios) / (n - 1)
    se_lr = math.sqrt(var_lr / n)
    df = float(n - 1)

    # All variance inflation stays in log-ratio space
    drift_log = (math.log1p(abs(float(drift_pct)) / 100.0) / math.sqrt(2.0)) if drift_pct is not None else 0.0
    floor_log = math.log1p(max(0.0, float(min_noise_floor_pct)) / 100.0)
    eff_noise_log = max(floor_log, drift_log)
    adj_se_lr = math.sqrt(se_lr * se_lr + drift_log * drift_log + (0.5 * floor_log) ** 2)

    t_crit = student_t_critical(df, alpha=alpha)
    half_width_lr = t_crit * adj_se_lr
    ci_low_lr = mean_lr - half_width_lr
    ci_high_lr = mean_lr + half_width_lr

    if adj_se_lr > 0.0:
        t_stat = mean_lr / adj_se_lr
        p_val = student_t_two_sided_p(t_stat, df)
    else:
        t_stat = float("inf") if mean_lr != 0.0 else 0.0
        p_val = 0.0 if mean_lr != 0.0 else 1.0

    ci_low_pct = math.expm1(ci_low_lr) * 100.0
    ci_high_pct = math.expm1(ci_high_lr) * 100.0
    geom_speedup_pct = math.expm1(mean_lr) * 100.0
    eff_noise_pct = math.expm1(eff_noise_log) * 100.0

    b_med_raw = statistics.median(b_raw)
    c_med_raw = statistics.median(c_raw)
    speedup_ratio = (b_med_raw / c_med_raw) if lower_is_better else (c_med_raw / b_med_raw)
    speedup_pct = (speedup_ratio - 1.0) * 100.0

    # Strict consistency: CI excludes 0 in log space <=> p_val < alpha, AND magnitude clears noise floor
    significant = (ci_low_lr > 0.0 or ci_high_lr < 0.0) and (p_val < alpha) and (abs(mean_lr) > eff_noise_log)

    return {
        "ok": True,
        "error": None,
        "n_base": n,
        "n_cand": n,
        "paired": True,
        "baseline_median": round(b_med_raw, 4),
        "candidate_median": round(c_med_raw, 4),
        "speedup_ratio": round(speedup_ratio, 4),
        "speedup_pct": round(speedup_pct, 3),
        "speedup_pct_exact": float(speedup_pct),
        "geom_speedup_pct": round(geom_speedup_pct, 3),
        "geom_speedup_pct_exact": float(geom_speedup_pct),
        "mean_log_ratio": round(mean_lr, 6),
        "mean_log_ratio_exact": float(mean_lr),
        "se_log": round(se_lr, 6),
        "se_log_exact": float(se_lr),
        "drift_adjusted_se_log": round(adj_se_lr, 6),
        "drift_adjusted_se_log_exact": float(adj_se_lr),
        "df": round(df, 2),
        "alpha": float(alpha),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else None,
        "ci_low_pct": round(ci_low_pct, 3),
        "ci_low_pct_exact": float(ci_low_pct),
        "ci_high_pct": round(ci_high_pct, 3),
        "ci_high_pct_exact": float(ci_high_pct),
        "p_value": round(p_val, 6),
        "p_value_exact": float(p_val),
        "noise_floor_pct": round(eff_noise_pct, 3),
        "statistically_significant": bool(significant),
    }


def holm_bonferroni_adjust(p_values: dict[str, float], *, alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down multiplicity correction using full-precision floats internally.

    Display keys (`raw_p_value`, `holm_adjusted_p_value`, `holm_alpha_threshold`) are rounded
    for JSON readability; exact unrounded values are preserved in `*_exact` keys and used for
    all step-down rejection comparisons.
    """
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(((k, float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True
    eff_alpha = float(alpha)
    for rank, (label, p_exact) in enumerate(ordered):
        factor = m - rank
        p_adj = min(1.0, max(running_max, p_exact * factor))
        running_max = p_adj
        threshold = eff_alpha / factor
        rejected = still_rejecting and (p_exact < threshold)
        if not rejected:
            still_rejecting = False
        out[label] = {
            "raw_p_value": round(p_exact, 6),
            "raw_p_value_exact": p_exact,
            "holm_adjusted_p_value": round(p_adj, 6),
            "holm_adjusted_p_value_exact": p_adj,
            "holm_alpha_threshold": round(threshold, 6),
            "holm_alpha_threshold_exact": threshold,
            "holm_significant": bool(rejected),
        }
    return out


def required_reps_for_mde(
    sigma_pct: float,
    mde_pct: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    min_reps: int = 3,
    max_reps: int = 20,
) -> int:
    """Minimum paired repetitions required to detect `mde_pct` at given power."""
    if mde_pct <= 0:
        return max_reps
    z_a = norm_ppf(1.0 - float(alpha) / 2.0)
    z_b = norm_ppf(float(power))
    n_raw = ((z_a + z_b) * max(float(sigma_pct), 0.1) / float(mde_pct)) ** 2
    return max(int(min_reps), min(int(max_reps), int(math.ceil(n_raw))))
