"""Evaluation helpers."""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudlab.thresholds import decision_cost


def summarize(
    y: np.ndarray, amount: np.ndarray, scores: np.ndarray, flagged: np.ndarray, review_cost: float
) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    flagged = np.asarray(flagged).astype(bool)
    tp = int(np.sum(flagged & (y == 1)))
    n_flagged = int(flagged.sum())
    no_model = decision_cost(y, amount, np.zeros(len(y), dtype=bool), review_cost)
    cost = decision_cost(y, amount, flagged, review_cost)
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": tp / n_flagged if n_flagged else 0.0,
        "recall": tp / int(y.sum()) if y.sum() else 0.0,
        "flagged_rate": n_flagged / len(y),
        "cost": cost,
        "cost_no_model": no_model,
        "savings_pct": 100.0 * (no_model - cost) / no_model if no_model else 0.0,
    }


def lift_at_top(y: np.ndarray, scores: np.ndarray, fraction: float = 0.01) -> float:
    """Fraud rate in the top-scored ``fraction`` of transactions divided by the overall rate."""
    y = np.asarray(y).astype(float)
    if y.sum() == 0:
        return 0.0
    k = max(1, int(round(len(y) * fraction)))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(y[top].mean() / y.mean())


def bootstrap_ci(
    y: np.ndarray,
    scores: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = average_precision_score,
    n_boot: int = 200,
    seed: int = 0,
) -> Tuple[float, float]:
    """95% percentile interval for ``metric`` from resampling transactions with replacement."""
    y, scores = np.asarray(y), np.asarray(scores)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        values.append(metric(y[idx], scores[idx]))
    if not values:
        return 0.0, 0.0
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)
