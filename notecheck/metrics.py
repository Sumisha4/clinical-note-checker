"""Ranking metrics (plan section 5). A higher score means "more likely wrong".

Discrete quantities are kept in integers: the review budget is given in whole
percent and the number of reviewed statements is ``k = budget_pct * N // 100``.
Ties in the score are resolved in expectation (uniformly random order inside a
tied group), so a system that outputs few distinct scores gets no free ordering.
"""
from __future__ import annotations

import numpy as np

PRIMARY_BUDGET_PCT = 10
CURVE_BUDGETS_PCT = tuple(range(0, 31))


def budget_k(n: int, budget_pct: int) -> int:
    if not isinstance(budget_pct, (int, np.integer)):
        raise TypeError("budget_pct must be a whole number of percent")
    return int(budget_pct) * int(n) // 100


def _tie_groups(scores: np.ndarray, target: np.ndarray):
    """Sizes and target counts of tied-score groups, best score first."""
    order = np.argsort(-scores, kind="stable")
    s, t = scores[order], target[order].astype(np.int64)
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    sizes = np.diff(np.r_[starts, len(s)])
    tgt = np.add.reduceat(t, starts) if len(s) else np.zeros(0, dtype=np.int64)
    return sizes, tgt


def expected_hits_at(scores, target, ks) -> np.ndarray:
    """Expected number of targets among the top k, for each k in ``ks``."""
    scores = np.asarray(scores, dtype=float)
    target = np.asarray(target, dtype=bool)
    if scores.shape != target.shape or scores.ndim != 1:
        raise ValueError("scores and target must be 1-D and the same length")
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN")
    sizes, tgt = _tie_groups(scores, target)
    cum_n = np.r_[0, np.cumsum(sizes)]
    cum_t = np.r_[0, np.cumsum(tgt)]
    out = np.empty(len(ks), dtype=float)
    for j, k in enumerate(ks):
        g = int(np.searchsorted(cum_n, k, side="right")) - 1   # full groups taken
        hits = float(cum_t[g])
        rem = k - int(cum_n[g])
        if rem > 0:
            hits += tgt[g] * rem / sizes[g]
        out[j] = hits
    return out


def review_budget_recall(scores, target, budget_pct: int = PRIMARY_BUDGET_PCT) -> float:
    """Share of targets caught when only the top ``budget_pct`` % of statements is reviewed."""
    return float(recall_curve(scores, target, (budget_pct,))[0])


def recall_curve(scores, target, budgets_pct=CURVE_BUDGETS_PCT) -> np.ndarray:
    target = np.asarray(target, dtype=bool)
    total = int(target.sum())
    if total == 0:
        return np.full(len(budgets_pct), np.nan)
    ks = [budget_k(len(target), b) for b in budgets_pct]
    return expected_hits_at(scores, target, ks) / total


def max_recall(n: int, n_targets: int, budget_pct: int = PRIMARY_BUDGET_PCT) -> float:
    """Best recall any ranking can reach at this budget (below 1 when targets outnumber k)."""
    if n_targets == 0:
        return float("nan")
    return min(budget_k(n, budget_pct), n_targets) / n_targets


def average_precision(scores, target) -> float:
    """Area under the precision-recall curve (step-wise; a tied group is one threshold)."""
    scores = np.asarray(scores, dtype=float)
    target = np.asarray(target, dtype=bool)
    total = int(target.sum())
    if total == 0:
        return float("nan")
    sizes, tgt = _tie_groups(scores, target)
    cum_n = np.cumsum(sizes)
    cum_t = np.cumsum(tgt)
    precision = cum_t / cum_n
    return float(np.sum(precision * tgt) / total)


def binary_prf(flag, target) -> dict:
    """Precision, recall and F1 of a yes/no judgement (used for the clinician ceiling)."""
    flag = np.asarray(flag, dtype=bool)
    target = np.asarray(target, dtype=bool)
    tp = int((flag & target).sum())
    n_flag, n_tgt = int(flag.sum()), int(target.sum())
    p = tp / n_flag if n_flag else float("nan")
    r = tp / n_tgt if n_tgt else float("nan")
    f = 2 * tp / (n_flag + n_tgt) if (n_flag + n_tgt) else float("nan")
    return {"tp": tp, "flagged": n_flag, "targets": n_tgt, "precision": p, "recall": r, "f1": f}
