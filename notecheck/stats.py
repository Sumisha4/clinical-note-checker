"""Statistics (plan section 5): paired bootstrap over visits, H1/H2 decisions, Holm."""
from __future__ import annotations

from typing import Callable

import numpy as np

N_BOOT = 10_000
SEED = 20261109
CI_LEVEL = 0.95
H2_MARGIN = -0.05   # "non-inferior": lower bound of the difference above -5 points


def _visit_index(visits) -> list[np.ndarray]:
    visits = np.asarray(visits)
    uniq, inv = np.unique(visits, return_inverse=True)
    return [np.flatnonzero(inv == i) for i in range(len(uniq))]


def paired_bootstrap(
    visits,
    score_a,
    score_b,
    target,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = N_BOOT,
    seed: int = SEED,
    level: float = CI_LEVEL,
) -> dict:
    """Difference metric(A) - metric(B) with a percentile interval.

    Visits are resampled with replacement; both systems are scored on the same
    resample, so the interval is for the paired difference. A resample in which
    the metric is undefined (no target statement drawn) is discarded and counted.
    """
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    target = np.asarray(target, dtype=bool)
    groups = _visit_index(visits)
    rng = np.random.default_rng(seed)
    a = np.empty(n_boot)
    b = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        a[i] = metric(score_a[idx], target[idx])
        b[i] = metric(score_b[idx], target[idx])
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = a - b
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    n_le = int((d <= 0).sum())
    n_ge = int((d >= 0).sum())
    return {
        "a": float(metric(score_a, target)),
        "b": float(metric(score_b, target)),
        "diff": float(metric(score_a, target) - metric(score_b, target)),
        "a_ci": [float(np.quantile(a, lo_q)), float(np.quantile(a, hi_q))],
        "b_ci": [float(np.quantile(b, lo_q)), float(np.quantile(b, hi_q))],
        "diff_ci": [float(np.quantile(d, lo_q)), float(np.quantile(d, hi_q))],
        # two-sided bootstrap p-value with add-one smoothing (for Holm on secondary results)
        "p_value": min(1.0, 2 * (min(n_le, n_ge) + 1) / (len(d) + 1)),
        "n_boot": int(n_boot),
        "n_boot_used": int(len(d)),
        "n_visits": len(groups),
        "seed": int(seed),
    }


def bootstrap_ci(visits, score, target, metric, n_boot=N_BOOT, seed=SEED, level=CI_LEVEL) -> dict:
    """Interval for a single system's metric (same resampling scheme)."""
    r = paired_bootstrap(visits, score, score, target, metric, n_boot, seed, level)
    return {"value": r["a"], "ci": r["a_ci"], "n_boot_used": r["n_boot_used"], "n_visits": r["n_visits"]}


def h1_outperforms(diff_ci) -> bool:
    """H1 on one test set: the 95% interval of ours - MiniCheck excludes zero from above."""
    return diff_ci[0] > 0


def h2_non_inferior(diff_ci, margin: float = H2_MARGIN) -> bool:
    """H2 on one test set: lower bound of ours - Claude above -5 points."""
    return diff_ci[0] > margin


def holm(p_values) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
