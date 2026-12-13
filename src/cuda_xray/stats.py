"""Pure-stdlib paired statistical inference for warm ABBA GPU microbenchmarks.

Provides exact small-sample Student-t critical values (df=1..30 + Cornish-Fisher),
Acklam normal quantile approximation, Wallace two-sided Student-t p-values,
paired log-ratio delta CIs with drift variance inflation, anytime-valid Normal-Mixture
SPRT confidence sequences, and palindromic ABBA pairing.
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
    if p <= 0.0 or p >= 1.0:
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


def student_t_critical(df: float, alpha: float = 0.05) -> float:
    """Two-sided Student-t critical value for degrees of freedom `df`."""
    eff_alpha = min(max(float(alpha), 1e-6), 0.5)
    eff_df = max(float(df), 1.0)
    int_df = int(round(eff_df))
    if abs(eff_df - int_df) < 1e-6 and 1 <= int_df <= 30:
        for key_a, tbl in _T_TABLE.items():
            if abs(eff_alpha - key_a) < 1e-6:
                return tbl[int_df]
    z = norm_ppf(1.0 - eff_alpha / 2.0)
    z2 = z * z
    g1 = (z2 * z + z) / 4.0
    g2 = (5.0 * z2 * z2 * z + 16.0 * z2 * z + 3.0 * z) / 96.0
    g3 = (3.0 * (z ** 7) + 19.0 * (z ** 5) + 17.0 * z2 * z - 15.0 * z) / 384.0
    return z + g1 / eff_df + g2 / (eff_df * eff_df) + g3 / (eff_df ** 3)


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Two-sided Student-t p-value via Wallace normal approximation."""
    t = abs(float(t_stat))
    eff_df = max(float(df), 1.0)
    if eff_df >= 100.0:
        return min(1.0, max(0.0, 2.0 * (1.0 - norm_cdf(t))))
    z = math.sqrt(eff_df * math.log(1.0 + (t * t) / eff_df)) * (1.0 - 1.0 / (4.0 * eff_df))
    return min(1.0, max(0.0, 2.0 * (1.0 - norm_cdf(z))))


def mixture_sprt_ci(
    log_ratios: Sequence[float],
    *,
    alpha: float = 0.05,
    tau: float = 0.015,
    sigma_floor: float = 0.0035,
) -> dict[str, float]:
    """Anytime-valid Normal-Mixture SPRT confidence sequence & p-value on log-ratios."""
    xs = [float(x) for x in log_ratios]
    n = len(xs)
    if n == 0:
        return {"mean_log": 0.0, "half_width_log": 1.0, "low_pct": -100.0, "high_pct": 100.0, "p_seq": 1.0}
    mean_x = sum(xs) / n
    var_x = sum((x - mean_x) ** 2 for x in xs) / (n - 1) if n >= 2 else sigma_floor * sigma_floor
    sigma2 = max(var_x, sigma_floor * sigma_floor)
    tau2 = max(float(tau) ** 2, 1e-8)

    ratio = (n * tau2) / sigma2
    prefactor = (sigma2 * (sigma2 + n * tau2)) / ((n * n) * tau2)
    log_term = 2.0 * math.log(1.0 / max(float(alpha), 1e-9)) + math.log(1.0 + ratio)
    hw = math.sqrt(max(0.0, prefactor * log_term))

    exponent = min(((n * n) * tau2 * (mean_x * mean_x)) / (2.0 * sigma2 * (sigma2 + n * tau2)), 50.0)
    e_val = math.sqrt(sigma2 / (sigma2 + n * tau2)) * math.exp(exponent)
    p_seq = min(1.0, 1.0 / max(e_val, 1e-12))

    return {
        "mean_log": round(mean_x, 6),
        "half_width_log": round(hw, 6),
        "low_pct": round(math.expm1(mean_x - hw) * 100.0, 3),
        "high_pct": round(math.expm1(mean_x + hw) * 100.0, 3),
        "p_seq": round(p_seq, 6),
    }


def paired_speedup_stats(
    baseline_us: Sequence[float],
    candidate_us: Sequence[float],
    *,
    lower_is_better: bool = True,
    alpha: float = 0.05,
    drift_pct: float | None = None,
    min_noise_floor_pct: float = 0.25,
) -> dict[str, Any]:
    """Compute paired (or Welch) speedup %, ratio, Student-t CI95, and anytime-valid CS.

    Positive speedup_pct means candidate is BETTER than baseline (lower latency when
    `lower_is_better=True`, or higher throughput when `lower_is_better=False`).
    """
    b_raw = [float(x) for x in baseline_us if x is not None and math.isfinite(float(x)) and float(x) > 0]
    c_raw = [float(x) for x in candidate_us if x is not None and math.isfinite(float(x)) and float(x) > 0]
    if not b_raw or not c_raw:
        return {
            "n_base": len(b_raw),
            "n_cand": len(c_raw),
            "paired": False,
            "baseline_median": None,
            "candidate_median": None,
            "speedup_ratio": None,
            "speedup_pct": None,
            "geom_speedup_pct": None,
            "se_pct": None,
            "drift_adjusted_se_pct": None,
            "df": 0.0,
            "ci_low_pct": None,
            "ci_high_pct": None,
            "anytime_ci_low_pct": None,
            "anytime_ci_high_pct": None,
            "p_value": 1.0,
            "p_seq": 1.0,
            "noise_floor_pct": float(min_noise_floor_pct),
            "statistically_significant": False,
        }

    # Convert to higher-is-better rates when lower_is_better=True so log(c_rate / b_rate) > 0 means faster.
    b_rate = [1.0 / x for x in b_raw] if lower_is_better else b_raw
    c_rate = [1.0 / x for x in c_raw] if lower_is_better else c_raw

    b_med_raw = statistics.median(b_raw)
    c_med_raw = statistics.median(c_raw)
    speedup_ratio = (b_med_raw / c_med_raw) if lower_is_better else (c_med_raw / b_med_raw)

    paired = len(b_rate) == len(c_rate)
    if paired:
        log_ratios = [math.log(cr / br) for br, cr in zip(b_rate, c_rate)]
        n = len(log_ratios)
        mean_lr = sum(log_ratios) / n
        geom_speedup_pct = math.expm1(mean_lr) * 100.0
        if n >= 2:
            sd_lr = math.sqrt(sum((x - mean_lr) ** 2 for x in log_ratios) / (n - 1))
            se_lr = sd_lr / math.sqrt(n)
            se_pct = se_lr * 100.0
            df = float(n - 1)
        else:
            se_pct = max(float(min_noise_floor_pct), (abs(float(drift_pct)) / math.sqrt(2.0)) if drift_pct else float(min_noise_floor_pct))
            se_lr = se_pct / 100.0
            df = 1.0
        msprt = mixture_sprt_ci(log_ratios, alpha=alpha, sigma_floor=max(0.002, float(min_noise_floor_pct) / 100.0))
    else:
        b_logs = [math.log(x) for x in b_rate]
        c_logs = [math.log(x) for x in c_rate]
        mean_b = sum(b_logs) / len(b_logs)
        mean_c = sum(c_logs) / len(c_logs)
        mean_lr = mean_c - mean_b
        geom_speedup_pct = math.expm1(mean_lr) * 100.0
        var_b = (sum((x - mean_b) ** 2 for x in b_logs) / (len(b_logs) - 1)) if len(b_logs) >= 2 else (min_noise_floor_pct / 100.0) ** 2
        var_c = (sum((x - mean_c) ** 2 for x in c_logs) / (len(c_logs) - 1)) if len(c_logs) >= 2 else (min_noise_floor_pct / 100.0) ** 2
        vb = var_b / len(b_logs)
        vc = var_c / len(c_logs)
        se_lr = math.sqrt(vb + vc)
        se_pct = se_lr * 100.0
        if (vb + vc) > 0 and len(b_logs) >= 2 and len(c_logs) >= 2:
            df = ((vb + vc) ** 2) / ((vb * vb) / (len(b_logs) - 1) + (vc * vc) / (len(c_logs) - 1))
        else:
            df = float(max(1, min(len(b_logs), len(c_logs))))
        synth_logs = [mean_lr] * min(len(b_logs), len(c_logs))
        msprt = mixture_sprt_ci(synth_logs, alpha=alpha, sigma_floor=max(0.002, se_lr))

    speedup_pct = (speedup_ratio - 1.0) * 100.0
    drift_sigma = (abs(float(drift_pct)) / math.sqrt(2.0)) if drift_pct is not None else 0.0
    eff_noise_floor = max(float(min_noise_floor_pct), drift_sigma)
    drift_adj_se = math.sqrt(se_pct * se_pct + drift_sigma * drift_sigma + (min_noise_floor_pct * 0.5) ** 2)

    t_crit = student_t_critical(df, alpha=alpha)
    half_width = t_crit * drift_adj_se
    ci_low = geom_speedup_pct - half_width
    ci_high = geom_speedup_pct + half_width

    t_stat = geom_speedup_pct / max(drift_adj_se, 1e-6)
    p_val = student_t_two_sided_p(t_stat, df)
    significant = (ci_low > 0.0 or ci_high < 0.0) and abs(geom_speedup_pct) > eff_noise_floor

    return {
        "n_base": len(b_raw),
        "n_cand": len(c_raw),
        "paired": paired,
        "baseline_median": round(b_med_raw, 4),
        "candidate_median": round(c_med_raw, 4),
        "speedup_ratio": round(speedup_ratio, 4),
        "speedup_pct": round(speedup_pct, 3),
        "geom_speedup_pct": round(geom_speedup_pct, 3),
        "se_pct": round(se_pct, 3),
        "drift_adjusted_se_pct": round(drift_adj_se, 3),
        "df": round(df, 2),
        "ci_low_pct": round(ci_low, 3),
        "ci_high_pct": round(ci_high, 3),
        "anytime_ci_low_pct": msprt["low_pct"],
        "anytime_ci_high_pct": msprt["high_pct"],
        "p_value": round(p_val, 6),
        "p_seq": msprt["p_seq"],
        "noise_floor_pct": round(eff_noise_floor, 3),
        "statistically_significant": bool(significant),
    }


def required_reps_for_mde(
    sigma_pct: float,
    mde_pct: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    min_reps: int = 2,
    max_reps: int = 20,
) -> int:
    """Minimum paired repetitions required to detect `mde_pct` at given power."""
    if mde_pct <= 0:
        return max_reps
    z_a = norm_ppf(1.0 - float(alpha) / 2.0)
    z_b = norm_ppf(float(power))
    n_raw = ((z_a + z_b) * max(float(sigma_pct), 0.1) / float(mde_pct)) ** 2
    return max(int(min_reps), min(int(max_reps), int(math.ceil(n_raw))))
