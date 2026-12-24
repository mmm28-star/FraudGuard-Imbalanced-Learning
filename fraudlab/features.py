"""Feature engineering that only looks at the past of each card.

Every velocity feature for a transaction is computed from earlier transactions on the same
card, so the features of a row never change when later rows are added or removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraudlab.data import CATEGORIES

MAX_GAP_SECONDS = 7 * 86400


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a numeric feature frame aligned with ``df``."""
    d = df.reset_index(drop=True)
    ts = d["timestamp"].to_numpy().astype("datetime64[s]").astype("int64")
    order = np.lexsort((ts, d["card_id"].to_numpy()))
    card = d["card_id"].to_numpy()[order]
    t = ts[order]
    amt = d["amount"].to_numpy()[order].astype(float)

    n = len(d)
    count_1h = np.zeros(n)
    count_24h = np.zeros(n)
    prior_mean = np.full(n, np.nan)
    gap = np.full(n, float(MAX_GAP_SECONDS))

    bounds = np.flatnonzero(np.r_[True, card[1:] != card[:-1], True]) if n else np.array([0])
    for s, e in zip(bounds[:-1], bounds[1:]):
        tt, aa = t[s:e], amt[s:e]
        idx = np.arange(e - s)
        count_1h[s:e] = idx - np.searchsorted(tt, tt - 3600, side="left")
        count_24h[s:e] = idx - np.searchsorted(tt, tt - 86400, side="left")
        prior_sum = np.cumsum(aa) - aa
        prior_mean[s:e] = np.where(idx > 0, prior_sum / np.maximum(idx, 1), np.nan)
        gap[s + 1 : e] = np.minimum(tt[1:] - tt[:-1], MAX_GAP_SECONDS)

    def unsort(values: np.ndarray) -> np.ndarray:
        out = np.empty(n)
        out[order] = values
        return out

    amount = d["amount"].to_numpy().astype(float)
    prior = unsort(prior_mean)
    prior = np.where(np.isnan(prior), amount, prior)
    hour = d["timestamp"].dt.hour.to_numpy()

    feats = pd.DataFrame(
        {
            "amount": amount,
            "log_amount": np.log1p(amount),
            "hour": hour,
            "is_night": (hour < 6).astype(int),
            "is_foreign": d["is_foreign"].astype(int).to_numpy(),
            "new_device": d["new_device"].astype(int).to_numpy(),
            "is_online": d["is_online"].astype(int).to_numpy(),
            "txn_count_1h": unsort(count_1h),
            "txn_count_24h": unsort(count_24h),
            "amount_vs_card_mean": amount / np.maximum(prior, 0.01),
            "secs_since_prev": unsort(gap),
        }
    )
    for name in CATEGORIES:
        feats[f"cat_{name}"] = (d["merchant_category"] == name).astype(int).to_numpy()
    feats.index = df.index
    return feats
