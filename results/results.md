Transactions: 109,720 (fraud rate 0.57%). Test set: 21,944 rows, 148 fraud. Review cost: 5.00 per alert.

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
