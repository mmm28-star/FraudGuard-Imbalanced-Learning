"""Models and probability calibration."""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_models(seed: int = 0) -> Dict[str, object]:
    return {
        "logistic": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
        "gbm": HistGradientBoostingClassifier(max_iter=200, random_state=seed),
        "gbm_weighted": HistGradientBoostingClassifier(
            max_iter=200, class_weight="balanced", random_state=seed
        ),
    }


def fraud_scores(model, X) -> np.ndarray:
    """Probability of the fraud class."""
    return model.predict_proba(X)[:, 1]


class IsotonicCalibrator:
    """Maps raw scores to calibrated probabilities with isotonic regression.

    Class weighting inflates the scores of the rare class, so a weighted model's raw score
    is not a probability. Calibrating on held-out data repairs that, and the calibrated
    value can then be compared with a transaction amount and a review cost.
    """

    def __init__(self) -> None:
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self._iso.fit(scores, y)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return self._iso.predict(scores)
