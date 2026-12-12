import json

import numpy as np
import pandas as pd
import pytest

from experiments.charge_transfer.extract import SIGNALS, THERMAL
from experiments.charge_transfer.run import design, fit_predict, partitions
from experiments.charge_transfer.score import EXPECTED, HERE, summarize


def test_history_is_causal():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.uniform(.75, 1, (42, len(SIGNALS))), columns=SIGNALS)
    x["target"] = rng.normal(size=len(x))
    full = design(x)
    for end in (1, 5, 14, 33):
        cut = x.iloc[:end].assign(target=np.nan)
        pd.testing.assert_frame_equal(full.iloc[:end], design(cut), check_exact=True)
    no_temp = design(x.drop(columns=THERMAL))
    assert not no_temp.columns.str.contains("temp|heating|cooling").any()
    assert "target" not in full


def test_kit_groups_stay_together():
    index = pd.Index([f"P{group:03d}-{rep}" for group in range(1, 77) for rep in [1, 2, 3]], name="cell")
    rule = partitions(pd.DataFrame(index=index), "kit")["holdout"]
    assert [len(rule[k]) for k in ("train", "valid", "test")] == [138, 45, 45]
    for part in rule.values():
        assert len({name.split("-")[0] for name in part}) * 3 == len(part)


def test_overlapping_cells_rejected():
    with pytest.raises(ValueError, match="Training cells"):
        fit_predict(None, None, ["A", "B"], ["B", "C"])


def test_saved_comparison():
    base = HERE / "results"
    plans = json.loads((base / "plans.json").read_text())
    assert set(plans) == set(EXPECTED)
    by_cell = pd.read_csv(base / "cell_errors.csv", float_precision="round_trip")
    for task, folds in plans.items():
        seen = set()
        for rule in folds.values():
            assert not seen.intersection(rule["test"])
            assert not set(rule["test"]).intersection(rule["train"] + rule.get("valid", []))
            assert sum(rule["weights"].values()) == pytest.approx(1)
            assert min(rule["weights"].values()) > 0 and len(rule["weights"]) <= 3
            assert rule["network"] in {"balance_60", "balance_120", "balance_240"}
            seen.update(rule["test"])
        assert seen == set(by_cell.loc[by_cell.task == task, "cell"])
    pd.testing.assert_frame_equal(summarize(by_cell), pd.read_csv(base / "summary.csv"), atol=6e-11, rtol=0)
