"""Chronological train, validation and test split."""
from __future__ import annotations

from typing import Tuple

import pandas as pd


def time_split(
    df: pd.DataFrame, fractions: Tuple[float, float, float] = (0.6, 0.2, 0.2)
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by time so the model is always scored on transactions that come after its training data.

    The frame must already be sorted by ``timestamp``. A cut point is moved forward past any run
    of identical timestamps, so no timestamp appears on both sides of a boundary.
    """
    if abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) <= 0:
        raise ValueError("fractions must be positive and sum to 1")
    ts = df["timestamp"]
    if not ts.is_monotonic_increasing:
        raise ValueError("df must be sorted by timestamp")

    n = len(df)
    values = ts.to_numpy()
    cuts = []
    for frac in (fractions[0], fractions[0] + fractions[1]):
        i = int(n * frac)
        while 0 < i < n and values[i] == values[i - 1]:
            i += 1
        cuts.append(i)
    return df.iloc[: cuts[0]], df.iloc[cuts[0] : cuts[1]], df.iloc[cuts[1] :]
