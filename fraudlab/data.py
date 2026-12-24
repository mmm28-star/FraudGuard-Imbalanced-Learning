"""Synthetic card transactions with injected fraud patterns.

No real data is used. The generator produces ordinary spending for a set of cards and
then injects two fraud patterns:

* card testing: a burst of small online purchases, usually from a new device, followed a few
  minutes later by one larger purchase
* night raid: a single large purchase in the small hours, often foreign
* stealthy: one purchase only a little above the card's normal size, in the daytime, at home,
  on a known device. It is close to indistinguishable from normal spending, so no model can
  catch all fraud.

Normal spending also contains things that look suspicious: trips abroad, and short bursts of
small online purchases. That overlap is what makes the detection problem non-trivial.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = [
    "grocery",
    "fuel",
    "restaurant",
    "travel",
    "electronics",
    "online_retail",
    "entertainment",
    "utilities",
]
_CATEGORY_P = np.array([0.24, 0.12, 0.18, 0.05, 0.07, 0.20, 0.08, 0.06])
_HOUR_WEIGHTS = np.array(
    [1, 1, 1, 1, 1, 2, 4, 6, 8, 9, 9, 10, 11, 10, 9, 9, 10, 11, 11, 10, 8, 6, 3, 2], dtype=float
)
_ONLINE_FRACTION = {"online_retail": 0.95, "electronics": 0.45, "travel": 0.5}
_BIG_TICKET = ["electronics", "online_retail", "travel"]
_COLUMNS = [
    "card_id", "timestamp", "amount", "merchant_category", "is_online", "is_foreign", "new_device", "is_fraud",
]


def generate_transactions(
    n_cards: int = 1500, n_days: int = 45, fraud_rate: float = 0.006, seed: int = 0
) -> pd.DataFrame:
    """Return transactions sorted by time with a 0/1 ``is_fraud`` label."""
    if n_cards < 1 or n_days < 1:
        raise ValueError("n_cards and n_days must be positive")
    if not 0.0 < fraud_rate < 0.2:
        raise ValueError("fraud_rate must be between 0 and 0.2")

    rng = np.random.default_rng(seed)
    card_mean = rng.lognormal(mean=3.4, sigma=0.5, size=n_cards)
    card_rate = rng.uniform(0.6, 2.5, size=n_cards)
    counts = rng.poisson(card_rate * n_days)
    card_id = np.repeat(np.arange(n_cards), counts)
    n = len(card_id)

    day = rng.integers(0, n_days, n)
    hour = rng.choice(24, n, p=_HOUR_WEIGHTS / _HOUR_WEIGHTS.sum())
    seconds = day * 86400 + hour * 3600 + rng.integers(0, 3600, n)
    amount = card_mean[card_id] * rng.lognormal(0.0, 0.6, n)
    category = rng.choice(len(CATEGORIES), n, p=_CATEGORY_P)
    online_p = np.array([_ONLINE_FRACTION.get(CATEGORIES[c], 0.1) for c in category])
    is_online = rng.random(n) < online_p
    is_foreign = rng.random(n) < 0.03
    new_device = is_online & (rng.random(n) < 0.03)

    # About 5% of cards take a three-day trip: more foreign purchases and larger baskets.
    trip_start = np.full(n_cards, -10)
    travellers = rng.random(n_cards) < 0.05
    trip_start[travellers] = rng.integers(0, max(1, n_days - 3), travellers.sum())
    on_trip = (day >= trip_start[card_id]) & (day < trip_start[card_id] + 3)
    is_foreign = np.where(on_trip, rng.random(n) < 0.8, is_foreign)
    amount = np.round(amount * np.where(on_trip, 1.5, 1.0), 2).clip(min=0.5)

    legit = pd.DataFrame(
        {
            "card_id": card_id,
            "seconds": seconds,
            "amount": amount,
            "merchant_category": [CATEGORIES[c] for c in category],
            "is_online": is_online,
            "is_foreign": is_foreign,
            "new_device": new_device,
            "is_fraud": 0,
        }
    )

    # Short bursts of small online purchases that are legitimate (a shopping session).
    base = rng.choice(n, size=int(0.03 * n), replace=False)
    reps = rng.integers(1, 4, size=len(base))
    src = np.repeat(base, reps)
    extra = pd.DataFrame(
        {
            "card_id": card_id[src],
            "seconds": seconds[src] + rng.integers(30, 900, len(src)),
            "amount": np.round(rng.uniform(2, 15, len(src)), 2),
            "merchant_category": "online_retail",
            "is_online": True,
            "is_foreign": is_foreign[src],
            "new_device": new_device[src],
            "is_fraud": 0,
        }
    )
    legit = pd.concat([legit, extra], ignore_index=True)
    n_rows = len(legit)

    fraud_rows = []
    n_events = max(1, int(n_rows * fraud_rate / 3.0))
    horizon = n_days * 86400
    for _ in range(n_events):
        card = int(rng.integers(0, n_cards))
        mean = card_mean[card]
        pattern = rng.random()
        if pattern < 0.5:
            t = int(rng.integers(0, horizon - 3600))
            foreign = bool(rng.random() < 0.5)
            device = bool(rng.random() < 0.8)
            for _ in range(int(rng.integers(3, 6))):
                t += int(rng.integers(20, 120))
                fraud_rows.append(
                    (card, t, round(float(rng.uniform(1, 15)), 2), "online_retail", True, foreign, device)
                )
            t += int(rng.integers(120, 600))
            fraud_rows.append(
                (
                    card, t, round(float(mean * rng.uniform(2, 10)), 2),
                    str(rng.choice(_BIG_TICKET)), True, foreign, device,
                )
            )
        elif pattern < 0.8:
            day_i = int(rng.integers(0, n_days))
            t = day_i * 86400 + int(rng.integers(1, 5)) * 3600 + int(rng.integers(0, 3600))
            online = bool(rng.random() < 0.7)
            fraud_rows.append(
                (
                    card,
                    t,
                    round(float(mean * rng.uniform(1.5, 8)), 2),
                    str(rng.choice(_BIG_TICKET)),
                    online,
                    bool(rng.random() < 0.5),
                    bool(online and rng.random() < 0.3),
                )
            )
        else:
            t = int(rng.integers(0, n_days)) * 86400 + int(rng.integers(9, 20)) * 3600 + int(rng.integers(0, 3600))
            fraud_rows.append(
                (card, t, round(float(mean * rng.uniform(1.2, 3)), 2), str(rng.choice(CATEGORIES)), False, False, False)
            )
    fraud = pd.DataFrame(
        fraud_rows,
        columns=["card_id", "seconds", "amount", "merchant_category", "is_online", "is_foreign", "new_device"],
    )
    fraud["is_fraud"] = 1

    df = pd.concat([legit, fraud], ignore_index=True)
    df["timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(df["seconds"], unit="s")
    df = df.sort_values(["timestamp", "card_id"], kind="stable").reset_index(drop=True)
    return df[_COLUMNS]
