"""Small statistics helpers shared by the comparison / gate-analysis scripts.

The editor asked for "appropriate statistical comparisons and uncertainty
estimates", so the paired tests used in the response letter are implemented once
here (NumPy only; SciPy is used when available for the exact t / Wilcoxon
p-values, with a normal approximation otherwise).

All functions take paired samples (same utterances / folds / seeds, same order)
and are NaN-aware.
"""

from typing import Dict, Sequence

import numpy as np


def _clean_pair(a: Sequence, b: Sequence):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(
            "paired samples must have the same length, got {} and {}".format(
                a.shape[0], b.shape[0]
            )
        )
    keep = ~(np.isnan(a) | np.isnan(b))
    return a[keep], b[keep]


def _p_from_t(t: float, df: int) -> float:
    try:
        from scipy import stats

        return float(2.0 * stats.t.sf(abs(t), df=df))
    except Exception:
        import math

        return float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / math.sqrt(2.0)))))


def paired_t_test(a: Sequence, b: Sequence) -> Dict[str, float]:
    """Two-sided paired t-test on ``a - b``.

    Returns ``mean_diff``, ``std_diff``, ``t``, ``p``, ``dz`` (Cohen's d for
    paired data) and ``n``. ``dz`` is the effect size to report next to the
    p-value; it is the mean difference in units of its own standard deviation.
    """
    a, b = _clean_pair(a, b)
    n = a.size
    if n < 2:
        return {"mean_diff": float("nan"), "std_diff": float("nan"), "t": float("nan"),
                "p": float("nan"), "dz": float("nan"), "n": int(n)}
    d = a - b
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    if sd == 0.0:
        # A perfectly constant difference has no sampling variance: either the
        # two conditions are identical (p = 1) or the shift is exact (p = 0).
        if mean == 0.0:
            return {"mean_diff": 0.0, "std_diff": 0.0, "t": 0.0, "p": 1.0,
                    "dz": 0.0, "n": int(n)}
        sign = 1.0 if mean > 0 else -1.0
        return {"mean_diff": mean, "std_diff": 0.0, "t": sign * float("inf"),
                "p": 0.0, "dz": sign * float("inf"), "n": int(n)}
    t = mean / (sd / np.sqrt(n))
    return {
        "mean_diff": mean,
        "std_diff": sd,
        "t": float(t),
        "p": _p_from_t(t, n - 1),
        "dz": float(mean / sd),
        "n": int(n),
    }


def wilcoxon(a: Sequence, b: Sequence) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank test (SciPy), sign-test fallback."""
    a, b = _clean_pair(a, b)
    d = a - b
    n = d.size
    if n < 2:
        return {"stat": float("nan"), "p": float("nan"), "n": int(n)}
    try:
        from scipy import stats

        res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        return {"stat": float(res.statistic), "p": float(res.pvalue), "n": int(n)}
    except Exception:
        # Sign test: conservative, distribution-free fallback.
        pos = int(np.sum(d > 0))
        k = min(pos, n - pos)
        try:
            from scipy import stats as _s

            p = float(min(1.0, 2.0 * _s.binom.cdf(k, n, 0.5)))
        except Exception:
            p = float("nan")
        return {"stat": float(k), "p": p, "n": int(n)}


def bootstrap_ci(
    values: Sequence, n_boot: int = 10000, ci: float = 0.95, seed: int = 0
) -> Dict[str, float]:
    """Percentile bootstrap CI of the **mean** of ``values``.

    Use it for the uncertainty of an aggregated metric (e.g. the mean UW-ACC
    over folds), as opposed to the spread across runs.
    """
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(np.mean(x)),
        "lo": float(np.quantile(means, alpha)),
        "hi": float(np.quantile(means, 1.0 - alpha)),
        "n": int(x.size),
    }


def describe(values: Sequence) -> Dict[str, float]:
    """Mean, sample std, standard error and n (NaNs dropped)."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "sem": float("nan"), "n": 0}
    std = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
    return {
        "mean": float(np.mean(x)),
        "std": std,
        "sem": std / np.sqrt(x.size) if x.size > 1 else 0.0,
        "n": int(x.size),
    }
