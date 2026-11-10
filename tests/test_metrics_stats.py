import numpy as np
import pytest

from notecheck import metrics, stats


def test_budget_k_is_integer_floor():
    assert metrics.budget_k(2072, 10) == 207
    assert metrics.budget_k(9, 10) == 0
    assert metrics.budget_k(100, 0) == 0
    with pytest.raises(TypeError):
        metrics.budget_k(100, 0.1)


def test_recall_no_ties_hand_computed():
    # 20 statements, top 10% = 2 reviewed; targets ranked 1st and 5th -> 1 of 2 caught
    scores = np.arange(20, 0, -1.0)
    target = np.zeros(20, bool)
    target[[0, 4]] = True
    assert metrics.review_budget_recall(scores, target, 10) == 0.5
    assert metrics.review_budget_recall(scores, target, 25) == 1.0
    assert metrics.review_budget_recall(scores, target, 0) == 0.0


def test_recall_ties_are_resolved_in_expectation():
    # all 10 scores tied, 2 targets, k = 5 -> expected hits 2 * 5/10 = 1 -> recall 0.5
    scores = np.zeros(10)
    target = np.array([1, 1] + [0] * 8, bool)
    assert metrics.review_budget_recall(scores, target, 50) == pytest.approx(0.5)
    # order of the input must not matter
    assert metrics.review_budget_recall(scores, target[::-1], 50) == pytest.approx(0.5)


def test_recall_boundary_group():
    # scores: one clear top item (non-target), then 4 tied with 2 targets; k = 3
    scores = np.array([9.0, 5, 5, 5, 5, 1, 1, 1, 1, 1])
    target = np.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    # top group gives 0, remaining 2 slots from a group of 4 holding 2 targets -> 1 expected
    assert metrics.review_budget_recall(scores, target, 30) == pytest.approx(0.5)


def test_recall_undefined_without_targets_and_max_recall():
    assert np.isnan(metrics.review_budget_recall(np.arange(10.0), np.zeros(10, bool), 10))
    assert metrics.max_recall(4922, 629, 10) == 492 / 629
    assert metrics.max_recall(2072, 61, 10) == 1.0


def test_average_precision():
    scores = np.array([4.0, 3, 2, 1])
    target = np.array([1, 0, 1, 0], bool)
    assert metrics.average_precision(scores, target) == pytest.approx((1 / 1 + 2 / 3) / 2)
    # a single tied group is one threshold: precision = prevalence
    assert metrics.average_precision(np.zeros(4), target) == pytest.approx(0.5)


def test_binary_prf():
    r = metrics.binary_prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert (r["tp"], r["precision"], r["recall"], r["f1"]) == (1, 0.5, 0.5, 0.5)


def _toy(seed=0, n_visits=30, per=20):
    rng = np.random.default_rng(seed)
    visits = np.repeat(np.arange(n_visits), per)
    target = rng.random(n_visits * per) < 0.1
    good = target * 1.0 + rng.normal(0, 0.5, target.size)
    noise = rng.normal(0, 1, target.size)
    return visits, target, good, noise


def test_paired_bootstrap_identical_systems_give_zero():
    visits, target, good, _ = _toy()
    r = stats.paired_bootstrap(visits, good, good, target, metrics.review_budget_recall, n_boot=200)
    assert r["diff"] == 0 and r["diff_ci"] == [0.0, 0.0]
    assert not stats.h1_outperforms(r["diff_ci"])
    assert stats.h2_non_inferior(r["diff_ci"])


def test_paired_bootstrap_detects_a_real_gap_and_is_deterministic():
    visits, target, good, noise = _toy()
    r1 = stats.paired_bootstrap(visits, good, noise, target, metrics.review_budget_recall, n_boot=500)
    r2 = stats.paired_bootstrap(visits, good, noise, target, metrics.review_budget_recall, n_boot=500)
    assert r1 == r2
    assert r1["diff_ci"][0] > 0 and stats.h1_outperforms(r1["diff_ci"])
    assert r1["diff_ci"][0] <= r1["diff"] <= r1["diff_ci"][1]
    rev = stats.paired_bootstrap(visits, noise, good, target, metrics.review_budget_recall, n_boot=500)
    assert not stats.h2_non_inferior(rev["diff_ci"])


def test_bootstrap_resamples_whole_visits():
    # the only target sits in one visit: about (1 - 1/n)^n of resamples have none and are dropped
    visits = np.repeat(np.arange(5), 10)
    target = np.zeros(50, bool)
    target[3] = True
    r = stats.paired_bootstrap(visits, np.arange(50.0), np.arange(50.0), target,
                               metrics.review_budget_recall, n_boot=2000)
    assert 0.25 < 1 - r["n_boot_used"] / r["n_boot"] < 0.41   # (4/5)^5 = 0.328


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert stats.holm([]) == []
