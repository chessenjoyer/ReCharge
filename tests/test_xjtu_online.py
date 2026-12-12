import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.xjtu_online import experiment as online


def observations():
    index = pd.MultiIndex.from_tuples(
        [("A", "1", 1), ("A", "1", 3), ("A", "1", 4), ("A", "2", 1), ("A", "2", 2)],
        names=online.KEY,
    )
    return pd.Series([1., .9, .8, .7, .85], index=index)


@pytest.mark.parametrize("lag", [0, 0.5, 1])
def test_smoothing_uses_only_the_prefix_of_each_battery(lag):
    values = observations()
    full = online.smooth(values, 3, lag)
    for stop in range(1, len(values) + 1):
        pd.testing.assert_series_equal(online.smooth(values.iloc[:stop], 3, lag), full.iloc[:stop])
    assert full.iloc[3] == values.iloc[3]
    if lag == 0:
        np.testing.assert_allclose(full, [1., .95, .875, .7, .775])


@pytest.mark.parametrize("order", [[1, 0], [1, 1]])
def test_wrong_cycle_order_is_rejected(order):
    with pytest.raises(ValueError, match="ordered"):
        online.smooth(observations().iloc[order], 3, 0)


def test_validation_recipe_is_verified_before_reading_test(tmp_path, monkeypatch):
    (tmp_path / "plan.json").write_text(json.dumps({"span": 9}))
    monkeypatch.setattr(online, "selection", lambda: ({"span": 1}, None))
    monkeypatch.setattr(online, "_controls", lambda _: pytest.fail("opened test data"))
    with pytest.raises(ValueError, match="validation-only"):
        online.score(tmp_path)


def test_cell_resampling_reproduces_the_reported_difference():
    root = Path(online.__file__).parent / "results"
    cells = pd.read_csv(root / "test_cells.csv")
    macro = pd.read_csv(root / "comparison.csv", index_col="group").loc["macro"]
    changes = online.paired_changes(cells, draws=40).set_index("metric")
    for metric in online.METRICS:
        expected = macro["blind_filtered_" + metric] - macro["blind_" + metric]
        assert changes.at[metric, "delta"] == pytest.approx(expected)


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "count", "nonfinite"])
def test_paired_scores_reject_incomplete_runs(corruption):
    from soh.xjtu.evaluation import regime_scores

    root = Path(online.__file__).parent / "results"
    cells = pd.read_csv(root / "test_cells.csv")
    if corruption == "missing":
        cells = cells.iloc[1:]
    elif corruption == "duplicate":
        cells = pd.concat([cells, cells.iloc[:1]])
    elif corruption == "count":
        cells.loc[0, "rows"] += 1
    else:
        cells.loc[0, "mape_pct"] = np.nan
    with pytest.raises(ValueError):
        regime_scores(cells)


def test_all_plans_checked_before_first_test_read(tmp_path, monkeypatch):
    from shutil import copyfile

    from experiments.xjtu_balance import compare
    from experiments.xjtu_local import blend
    from experiments.xjtu_stream import evaluate
    from recharge.online import run

    for source, folder, files in (
        (evaluate.ROOT / "results", tmp_path, ["postprocessing.json", "matched_plan.json"]),
        (compare.OUT, tmp_path / "balance", ["weights.json", "shape.json"]),
        (blend.OUT, tmp_path / "local", ["weights.json"]),
    ):
        folder.mkdir(exist_ok=True)
        for name in files:
            copyfile(source / name, folder / name)
    (tmp_path / "local/weights.json").write_text("{}")
    monkeypatch.setattr(evaluate, "replay", lambda *_: pytest.fail("opened test data"))
    with pytest.raises(ValueError, match="weights.json"):
        run("score", tmp_path)


@pytest.mark.parametrize(("score", "model"), [
    ("1.4448", "blind"), ("0.7653", "blind"),
    ("1.0953", "blind_filtered"), ("0.8532", "blind_filtered"),
])
def test_readme_uses_paired_runs_and_the_validation_winner(tmp_path, score, model):
    from shutil import copytree

    from recharge.verification import check_online_table
    from soh.constants import PROJECT_ROOT

    location = "experiments/xjtu_online/results"
    copytree(PROJECT_ROOT / location, tmp_path / location)
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    (tmp_path / "README.md").write_text(readme, encoding="utf-8")
    check_online_table(tmp_path)
    (tmp_path / "README.md").write_text(readme.replace(score, "0.1111"), encoding="utf-8")
    with pytest.raises(ValueError, match=model):
        check_online_table(tmp_path)
