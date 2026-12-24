import numpy as np
import pytest

from fraudlab.metrics import bootstrap_ci, lift_at_top, summarize
from fraudlab.models import IsotonicCalibrator
from fraudlab.thresholds import (
    best_cost_threshold,
    decision_cost,
    expected_value_flags,
    threshold_for_alert_rate,
    threshold_for_precision,
)


def test_decision_cost_counts_missed_amount_and_reviews():
    y = np.array([1, 1, 0, 0])
    amount = np.array([100.0, 40.0, 10.0, 10.0])
    flagged = np.array([True, False, True, False])
    # missed fraud: 40. reviews: 2 * 5
    assert decision_cost(y, amount, flagged, review_cost=5.0) == pytest.approx(50.0)


def test_flagging_nothing_costs_the_fraud_amount():
    y = np.array([1, 0, 1])
    amount = np.array([30.0, 5.0, 70.0])
    assert decision_cost(y, amount, np.zeros(3, dtype=bool), 5.0) == pytest.approx(100.0)


def test_best_cost_threshold_flags_only_worthwhile_transactions():
    y = np.array([1, 1, 0, 0, 0])
    amount = np.array([500.0, 2.0, 10.0, 10.0, 10.0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    # flagging the first row saves 500 for a 5 review; the second fraud is only worth 2
    thr = best_cost_threshold(y, amount, scores, review_cost=5.0)
    assert thr == pytest.approx(0.9)


def test_best_cost_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    scores = np.round(rng.random(300), 2)  # many ties
    y = (rng.random(300) < 0.1 + 0.4 * scores).astype(int)
    amount = rng.uniform(1, 200, 300)
    thr = best_cost_threshold(y, amount, scores, review_cost=8.0)
    candidates = [np.inf] + list(np.unique(scores))
    costs = [decision_cost(y, amount, scores >= c, 8.0) for c in candidates]
    chosen = decision_cost(y, amount, scores >= thr, 8.0)
    assert chosen == pytest.approx(min(costs))


def test_best_cost_threshold_returns_inf_when_review_is_too_expensive():
    y = np.array([1, 0, 0])
    amount = np.array([3.0, 1.0, 1.0])
    scores = np.array([0.9, 0.5, 0.1])
    assert best_cost_threshold(y, amount, scores, review_cost=50.0) == float("inf")


def test_threshold_for_precision():
    y = np.array([1, 1, 0, 1, 0, 0])
    scores = np.array([0.95, 0.9, 0.8, 0.6, 0.4, 0.1])
    thr = threshold_for_precision(y, scores, min_precision=1.0)
    assert thr == pytest.approx(0.9)
    assert threshold_for_precision(y, scores, min_precision=1.1) == float("inf")


def test_threshold_for_alert_rate_flags_about_that_share():
    scores = np.linspace(0, 1, 1000)
    thr = threshold_for_alert_rate(scores, 0.05)
    assert abs((scores >= thr).mean() - 0.05) < 0.005
    with pytest.raises(ValueError):
        threshold_for_alert_rate(scores, 0.0)


def test_expected_value_rule_gives_big_transactions_a_lower_bar():
    prob = np.array([0.02, 0.02])
    amount = np.array([1000.0, 20.0])
    flags = expected_value_flags(prob, amount, review_cost=5.0)
    assert flags.tolist() == [True, False]


def test_isotonic_calibrator_is_monotone_and_bounded():
    rng = np.random.default_rng(1)
    raw = rng.random(2000)
    y = (rng.random(2000) < raw**3).astype(int)
    cal = IsotonicCalibrator().fit(raw, y)
    grid = np.linspace(-0.5, 1.5, 50)
    out = cal.transform(grid)
    assert np.all(np.diff(out) >= -1e-12)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_summarize_reports_cost_and_savings():
    y = np.array([1, 1, 0, 0, 0, 0])
    amount = np.array([100.0, 100.0, 10.0, 10.0, 10.0, 10.0])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    flagged = np.array([True, True, True, False, False, False])
    m = summarize(y, amount, scores, flagged, review_cost=5.0)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)
    assert m["cost"] == pytest.approx(15.0)
    assert m["cost_no_model"] == pytest.approx(200.0)
    assert m["savings_pct"] == pytest.approx(92.5)


def test_lift_at_top_for_a_perfect_ranking():
    y = np.array([1] + [0] * 99)
    scores = np.linspace(1, 0, 100)
    assert lift_at_top(y, scores, 0.01) == pytest.approx(100.0)


def test_bootstrap_ci_is_deterministic_and_ordered():
    rng = np.random.default_rng(2)
    y = (rng.random(500) < 0.1).astype(int)
    scores = y * 0.5 + rng.random(500) * 0.6
    a = bootstrap_ci(y, scores, n_boot=50, seed=4)
    assert a == bootstrap_ci(y, scores, n_boot=50, seed=4)
    assert 0.0 <= a[0] <= a[1] <= 1.0
