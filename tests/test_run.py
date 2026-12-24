import json

from fraudlab.run import STRATEGIES, run_experiment, to_markdown


def test_small_experiment_end_to_end(tmp_path):
    result = run_experiment(n_cards=250, n_days=30, fraud_rate=0.01, seed=5, out_dir=str(tmp_path))

    assert len(result["results"]) == 3 * len(STRATEGIES)
    base_rate = result["data"]["fraud_rate_observed"]
    for row in result["results"]:
        assert row["pr_auc"] > base_rate  # every model beats chance on the test period
        assert 0.0 <= row["recall"] <= 1.0
        assert row["cost"] <= row["cost_no_model"] + 5.0 * row["flagged_rate"] * result["data"]["test"] + 1e-6

    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "pr_curve.png").stat().st_size > 1000
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["config"]["seed"] == 5
    assert "expected_value" in (tmp_path / "results.md").read_text()


def test_same_seed_gives_the_same_numbers():
    a = run_experiment(n_cards=150, n_days=20, fraud_rate=0.015, seed=9)
    b = run_experiment(n_cards=150, n_days=20, fraud_rate=0.015, seed=9)
    assert a["results"] == b["results"]


def test_markdown_table_has_one_row_per_result():
    result = run_experiment(n_cards=150, n_days=20, fraud_rate=0.015, seed=1)
    table = [line for line in to_markdown(result).splitlines() if line.startswith("| ") and "---" not in line]
    assert len(table) == len(result["results"]) + 1  # plus header
