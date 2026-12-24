"""Ways to turn a score into a flag, each tied to a business rule."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def decision_cost(y: np.ndarray, amount: np.ndarray, flagged: np.ndarray, review_cost: float) -> float:
    """Money lost to missed fraud plus the cost of reviewing every flagged transaction.

    A flagged fraud is stopped, so only its review cost is paid. A missed fraud loses its amount.
    """
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    missed = float(np.sum(np.asarray(amount)[y & ~flagged]))
    return missed + review_cost * float(flagged.sum())


def best_cost_threshold(y: np.ndarray, amount: np.ndarray, scores: np.ndarray, review_cost: float) -> float:
    """Score cut-off (flag when score >= cut-off) that minimises ``decision_cost``.

    Returns ``inf`` when flagging nothing is cheapest. Tied scores are never split.
    """
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype=float)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    s, fraud_amount = scores[order], np.where(y, amount, 0.0)[order]

    n = len(s)
    k = np.arange(0, n + 1)
    cost = fraud_amount.sum() - np.concatenate([[0.0], np.cumsum(fraud_amount)]) + review_cost * k
    valid = np.ones(n + 1, dtype=bool)
    valid[1:n] = s[:-1] > s[1:]
    cost = np.where(valid, cost, np.inf)
    best = int(np.argmin(cost))
    return float("inf") if best == 0 else float(s[best - 1])


def threshold_for_precision(y: np.ndarray, scores: np.ndarray, min_precision: float) -> float:
    """Lowest cut-off whose precision on ``y`` is at least ``min_precision`` (highest recall)."""
    precision, _, thresholds = precision_recall_curve(y, scores)
    ok = np.flatnonzero(precision[:-1] >= min_precision)
    return float(thresholds[ok[0]]) if len(ok) else float("inf")


def threshold_for_alert_rate(scores: np.ndarray, rate: float) -> float:
    """Cut-off that flags about ``rate`` of all transactions (a fixed review budget)."""
    if not 0.0 < rate < 1.0:
        raise ValueError("rate must be between 0 and 1")
    return float(np.quantile(np.asarray(scores, dtype=float), 1.0 - rate))


def expected_value_flags(prob: np.ndarray, amount: np.ndarray, review_cost: float) -> np.ndarray:
    """Flag a transaction when the expected loss from skipping it exceeds the cost of reviewing it.

    Needs calibrated probabilities. A 2% chance of fraud on 1,000 dollars is worth a 5 dollar
    review, while the same 2% on 20 dollars is not, so large transactions get a lower bar.
    """
    return np.asarray(prob) * np.asarray(amount) >= review_cost
