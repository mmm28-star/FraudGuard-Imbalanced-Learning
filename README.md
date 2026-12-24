# FraudGuard: Imbalanced Learning for Card Fraud

![tests](https://github.com/mmm28-star/FraudGuard-Imbalanced-Learning/actions/workflows/tests.yml/badge.svg)

A walkthrough of what goes wrong, and what helps, when the thing you want to find is rare. In the test period of this project 148 of 21,944 transactions are fraud. Each section below is one idea, with the code that implements it and the number it produced.

## Idea 1: accuracy tells you nothing

A model that calls every transaction legitimate is 99.33% accurate here and catches no fraud at all. So this project scores models by PR-AUC, precision and recall, and by cost.

## Idea 2: weight the rare class, then calibrate

Class weights make a model pay more attention to fraud, but they push its scores upward, so a score of 0.5 no longer means a 50% chance. Isotonic regression on a held-out validation period maps the scores back to probabilities (`fraudlab/models.py`).

## Idea 3: choose the alert rule by what a mistake costs

A missed fraud loses the transaction amount. Every alert costs 5.00 of reviewer time. Take a transaction with a 2% chance of being fraud: on 1,000 the expected loss is 20, which is worth a 5.00 review. On 20 the expected loss is 0.40, which is not. The `expected_value` rule flags a transaction when probability times amount reaches the review cost. It is compared with three simpler rules in `fraudlab/thresholds.py`.

## How the pieces fit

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
    I --> J[Four alert rules]
    F --> K[Cost and recall report]
    J --> K
```

## What it found

Cost on the test period, where doing nothing costs 9,166:

| Model | Fixed 0.5 cut-off | Expected-value rule | Recall under that rule |
|---|---|---|---|
| Logistic regression | 6,722 | 2,111 | 44.6% |
| Gradient boosting | 4,465 | 2,842 | 55.4% |
| Weighted gradient boosting | 2,979 | 1,581 | 60.8% |

Choosing the rule moved the cost far more than choosing the model. The expected-value rule is cheapest because it skips small transactions, which is also why its recall is lower. The weighted gradient boosting model ranked fraud best (PR-AUC 0.846) and ended 82.7% below the do-nothing cost. All 12 model and rule combinations are in `results/results.md`.

![Precision-recall curves](results/pr_curve.png)

## Run it yourself

```
make install
make run      # writes results/
make test
```

Or without make: `pip install -r requirements.txt -r requirements-dev.txt`, then `python -m fraudlab.run --out results`.

## Code map

```
fraudlab/
  data.py         transactions and fraud patterns
  features.py     per-card velocity features, past rows only
  split.py        chronological split
  models.py       models and isotonic calibration
  thresholds.py   the four alert rules
  metrics.py      PR-AUC, lift, savings, bootstrap
  run.py          the experiment
tests/            24 tests
results/          output of the default run
```

## Scope

The transactions come from a generator in `fraudlab/data.py`. The comparison between methods is the point, and the figures are not a claim about real card traffic.
