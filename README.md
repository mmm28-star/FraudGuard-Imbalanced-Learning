# FraudGuard: Imbalanced Learning for Card Fraud

![tests](https://github.com/mmm28-star/FraudGuard-Imbalanced-Learning/actions/workflows/tests.yml/badge.svg)

Fraud is rare, so accuracy is a useless score and a 0.5 cut-off is rarely the right one. This project works through the practical side of that: class weighting, probability calibration, and decision rules that use the transaction amount and the cost of a manual review.

The data is synthetic: 109,720 card transactions over 45 days from 1,500 cards, with 0.57% labelled fraud. The first 60% of the timeline trains the models, the next 20% is used to calibrate scores and pick cut-offs, and the last 20% (21,944 transactions, 148 fraud) is the test period.

## Pipeline

```mermaid
flowchart LR
    A[Synthetic transactions] --> B[Past-only card features]
    B --> C{Chronological split}
    C -->|60%| D[Train]
    C -->|20%| E[Validation]
    C -->|20%| F[Test]
    D --> G[Logistic, GBM, weighted GBM]
    G --> H[Raw scores]
    E --> I[Isotonic calibration and cut-offs]
    H --> I
    I --> J[Four decision rules]
    F --> K[Cost and recall report]
    J --> K
```

## What is compared

Models: logistic regression and gradient boosting, the latter with and without balanced class weights.

Per card, using only earlier transactions: number of transactions in the last hour and last 24 hours, seconds since the previous transaction (capped at 7 days), and the amount relative to the card's running mean. Per transaction: amount, log amount, hour, night flag, foreign flag, new-device flag, online flag and merchant category.

Decision rules:

| Strategy | Rule |
|---|---|
| `fixed_0.5` | Flag when the raw model score is at least 0.5 |
| `cost_threshold` | Flag when the calibrated probability is at least the cut-off that minimised cost on the validation period |
| `expected_value` | Flag when calibrated probability times amount is at least the review cost |
| `alert_budget_1pct` | Flag the top 1% of scores, set from the validation period |

## Results on the test period

| Model | Strategy | PR-AUC | Precision | Recall | Flagged | Cost | Saved vs no model |
|---|---|---|---|---|---|---|---|
| logistic | fixed_0.5 | 0.759 | 0.111 | 0.885 | 5.37% | 6,722 | 26.7% |
| logistic | cost_threshold | 0.759 | 0.896 | 0.581 | 0.44% | 2,743 | 70.1% |
| logistic | expected_value | 0.759 | 0.528 | 0.446 | 0.57% | 2,111 | 77.0% |
| logistic | alert_budget_1pct | 0.759 | 0.480 | 0.818 | 1.15% | 2,643 | 71.2% |
| gbm | fixed_0.5 | 0.785 | 0.875 | 0.709 | 0.55% | 4,465 | 51.3% |
| gbm | cost_threshold | 0.785 | 0.442 | 0.824 | 1.26% | 3,409 | 62.8% |
| gbm | expected_value | 0.785 | 0.641 | 0.554 | 0.58% | 2,842 | 69.0% |
| gbm | alert_budget_1pct | 0.785 | 0.422 | 0.824 | 1.32% | 3,474 | 62.1% |
| gbm_weighted | fixed_0.5 | 0.846 | 0.293 | 0.872 | 2.01% | 2,979 | 67.5% |
| gbm_weighted | cost_threshold | 0.846 | 0.630 | 0.851 | 0.91% | 2,100 | 77.1% |
| gbm_weighted | expected_value | 0.846 | 0.776 | 0.608 | 0.53% | 1,581 | 82.7% |
| gbm_weighted | alert_budget_1pct | 0.846 | 0.487 | 0.872 | 1.21% | 2,104 | 77.1% |

![Precision-recall curves](results/pr_curve.png)

## Takeaways

- **The decision rule changes the cost more than the model does.** The same logistic model costs 2,111 with the expected-value rule and 6,722 with a fixed 0.5 cut-off. Doing nothing costs 9,166.
- **A 0.5 cut-off is a poor default for class-weighted models.** Weighting pushes scores up. The logistic model flags 5.37% of transactions at 11.1% precision. Calibrating the scores first, then choosing the cut-off by cost, fixes this.
- **The expected-value rule is cheapest for all three models** (2,111, 2,842 and 1,581), because it does not spend a review on a small transaction. The price is recall: 44.6%, 55.4% and 60.8%. If the aim is to catch every fraud event, for example to stop card testing early, a cost-threshold or alert-budget rule is the better choice.
- **The weighted gradient boosting model is best on both ranking and cost:** PR-AUC 0.846 (95% interval 0.785 to 0.908) and a cost of 1,581, which is 82.7% below doing nothing. Its interval overlaps those of the other two models, so with 148 fraud cases in the test period the gap should not be over-read.
- **No strategy reaches full recall at useful precision.** About one fraud event in five is generated as a stealthy purchase that looks like normal spending.

## Run it yourself

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m fraudlab.run --out results
python -m pytest -q
```

The run takes about a minute and a half on a laptop and is deterministic for a given seed. Options: `--n-cards`, `--n-days`, `--fraud-rate`, `--review-cost`, `--seed`, `--out`. The code runs on Python 3.9 or newer.

## Code map

```
fraudlab/
  data.py         synthetic transactions and fraud patterns
  features.py     per-card velocity and amount features (past data only)
  split.py        chronological train, validation and test split
  models.py       logistic regression, gradient boosting, isotonic calibration
  thresholds.py   cost, expected-value, precision and alert-budget rules
  metrics.py      PR-AUC, lift, savings, bootstrap intervals
  run.py          the full experiment and report writer
tests/            24 tests, including a check that features never use future rows
results/          results.md, results.json and pr_curve.png from the default run
```

## Known limitations

- All data is synthetic. The numbers describe how the methods behave on this generator, not on real card traffic.
- One seed and 148 fraud cases in the test period. The bootstrap intervals show how wide the uncertainty is.
- The cost model is simple: a missed fraud loses its amount, and every alert costs a fixed 5.00 to review.
- Calibration and the cost cut-off are fitted on the same validation slice.
- Models use default hyperparameters and are not tuned.
- Real fraud labels arrive late (chargebacks take weeks), and fraud patterns change over time. Neither is modelled here.
