import numpy as np
import pandas as pd
import pytest

from fraudlab.data import CATEGORIES, generate_transactions
from fraudlab.features import build_features
from fraudlab.split import time_split


@pytest.fixture(scope="module")
def df():
    return generate_transactions(n_cards=300, n_days=30, fraud_rate=0.01, seed=3)


def test_generator_is_reproducible():
    a = generate_transactions(n_cards=50, n_days=10, seed=1)
    b = generate_transactions(n_cards=50, n_days=10, seed=1)
    pd.testing.assert_frame_equal(a, b)
    c = generate_transactions(n_cards=50, n_days=10, seed=2)
    assert not a.equals(c)


def test_generator_output_shape_and_order(df):
    assert df["timestamp"].is_monotonic_increasing
    assert set(df["is_fraud"].unique()) == {0, 1}
    assert df["amount"].min() >= 0.5
    assert set(df["merchant_category"]) <= set(CATEGORIES)
    assert 0.002 < df["is_fraud"].mean() < 0.03


def test_generator_validates_arguments():
    with pytest.raises(ValueError):
        generate_transactions(n_cards=0)
    with pytest.raises(ValueError):
        generate_transactions(fraud_rate=0.5)


def _toy():
    return pd.DataFrame(
        {
            "card_id": [1, 1, 1, 2, 1],
            "timestamp": pd.to_datetime(
                ["2026-01-01 10:00:00", "2026-01-01 10:20:00", "2026-01-01 12:00:00",
                 "2026-01-01 10:30:00", "2026-01-02 09:00:00"]
            ),
            "amount": [10.0, 30.0, 20.0, 99.0, 40.0],
            "merchant_category": ["fuel"] * 5,
            "is_online": [False] * 5,
            "is_foreign": [False] * 5,
            "new_device": [False] * 5,
            "is_fraud": [0] * 5,
        }
    )


def test_velocity_counts_use_only_the_past():
    f = build_features(_toy())
    # card 1 rows are index 0, 1, 2, 4 in time order
    assert f["txn_count_1h"].tolist() == [0, 1, 0, 0, 0]
    assert f["txn_count_24h"].tolist() == [0, 1, 2, 0, 3]


def test_amount_vs_card_mean_and_gap():
    f = build_features(_toy())
    assert f.loc[0, "amount_vs_card_mean"] == pytest.approx(1.0)  # first transaction has no history
    assert f.loc[1, "amount_vs_card_mean"] == pytest.approx(30.0 / 10.0)
    assert f.loc[2, "amount_vs_card_mean"] == pytest.approx(20.0 / 20.0)
    assert f.loc[1, "secs_since_prev"] == 20 * 60


def test_features_do_not_change_when_the_future_is_removed(df):
    cutoff = df["timestamp"].quantile(0.6)
    past = df[df["timestamp"] <= cutoff].reset_index(drop=True)
    full = build_features(df)
    partial = build_features(past)
    n = len(past)
    pd.testing.assert_frame_equal(full.iloc[:n].reset_index(drop=True), partial, check_exact=False)


def test_feature_columns_are_numeric_and_complete(df):
    f = build_features(df)
    assert len(f) == len(df)
    assert not f.isna().any().any()
    assert all(np.issubdtype(t, np.number) for t in f.dtypes)
    assert all(f"cat_{c}" in f.columns for c in CATEGORIES)


def test_time_split_is_chronological(df):
    train, val, test = time_split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert abs(len(train) / len(df) - 0.6) < 0.02


def test_time_split_rejects_bad_input(df):
    with pytest.raises(ValueError):
        time_split(df, fractions=(0.5, 0.2, 0.2))
    with pytest.raises(ValueError):
        time_split(df.sort_values("amount"))
