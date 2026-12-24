"""Run the full experiment: generate, featurise, split in time, train, calibrate, decide, evaluate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from fraudlab.data import generate_transactions
from fraudlab.features import build_features
from fraudlab.metrics import bootstrap_ci, lift_at_top, summarize
from fraudlab.models import IsotonicCalibrator, fraud_scores, make_models
from fraudlab.split import time_split
from fraudlab.thresholds import (
    best_cost_threshold,
    expected_value_flags,
    threshold_for_alert_rate,
)

STRATEGIES = ["fixed_0.5", "cost_threshold", "expected_value", "alert_budget_1pct"]


def run_experiment(
    n_cards: int = 1500,
    n_days: int = 45,
    fraud_rate: float = 0.006,
    review_cost: float = 5.0,
    seed: int = 0,
    out_dir: str | None = None,
) -> Dict[str, object]:
    df = generate_transactions(n_cards, n_days, fraud_rate, seed)
    X = build_features(df)
    y = df["is_fraud"].to_numpy()
    amount = df["amount"].to_numpy()

    train, val, test = time_split(df)
    i_tr, i_va, i_te = train.index.to_numpy(), val.index.to_numpy(), test.index.to_numpy()

    rows: List[Dict[str, object]] = []
    curves: Dict[str, tuple] = {}
    for name, model in make_models(seed).items():
        model.fit(X.iloc[i_tr], y[i_tr])
        s_val = fraud_scores(model, X.iloc[i_va])
        s_test = fraud_scores(model, X.iloc[i_te])

        calibrator = IsotonicCalibrator().fit(s_val, y[i_va])
        p_val, p_test = calibrator.transform(s_val), calibrator.transform(s_test)

        cost_thr = best_cost_threshold(y[i_va], amount[i_va], p_val, review_cost)
        budget_thr = threshold_for_alert_rate(s_val, 0.01)
        flags = {
            "fixed_0.5": s_test >= 0.5,
            "cost_threshold": p_test >= cost_thr,
            "expected_value": expected_value_flags(p_test, amount[i_te], review_cost),
            "alert_budget_1pct": s_test >= budget_thr,
        }
        lo, hi = bootstrap_ci(y[i_te], s_test, seed=seed)
        lift = lift_at_top(y[i_te], s_test, 0.01)
        for strategy in STRATEGIES:
            m = summarize(y[i_te], amount[i_te], s_test, flags[strategy], review_cost)
            rows.append({"model": name, "strategy": strategy, "pr_auc_ci": [lo, hi], "lift_top1pct": lift, **m})
        curves[name] = (y[i_te], s_test)

    result = {
        "config": {
            "n_cards": n_cards, "n_days": n_days, "fraud_rate": fraud_rate,
            "review_cost": review_cost, "seed": seed,
        },
        "data": {
            "transactions": int(len(df)),
            "fraud_rate_observed": float(y.mean()),
            "train": int(len(train)), "validation": int(len(val)), "test": int(len(test)),
            "test_fraud": int(y[i_te].sum()),
        },
        "results": rows,
    }
    if out_dir:
        write_outputs(result, curves, Path(out_dir))
    return result


def to_markdown(result: Dict[str, object]) -> str:
    cfg, data = result["config"], result["data"]
    lines = [
        f"Transactions: {data['transactions']:,} (fraud rate {data['fraud_rate_observed']:.2%}). "
        f"Test set: {data['test']:,} rows, {data['test_fraud']} fraud. "
        f"Review cost: {cfg['review_cost']:.2f} per alert.",
        "",
        "| Model | Strategy | PR-AUC | Precision | Recall | Flagged | Cost | Saved vs no model |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in result["results"]:
        lines.append(
            f"| {r['model']} | {r['strategy']} | {r['pr_auc']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
            f"{r['flagged_rate']:.2%} | {r['cost']:,.0f} | {r['savings_pct']:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(result: Dict[str, object], curves: Dict[str, tuple], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    (out / "results.md").write_text(to_markdown(result))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (y_true, score) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, score)
        ax.plot(recall, precision, label=name)
    base = float(np.mean(next(iter(curves.values()))[0]))
    ax.axhline(base, color="grey", linestyle="--", label=f"base rate {base:.2%}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall on the test period")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-cards", type=int, default=1500)
    p.add_argument("--n-days", type=int, default=45)
    p.add_argument("--fraud-rate", type=float, default=0.006)
    p.add_argument("--review-cost", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    result = run_experiment(a.n_cards, a.n_days, a.fraud_rate, a.review_cost, a.seed, a.out)
    print(to_markdown(result))


if __name__ == "__main__":
    main()
