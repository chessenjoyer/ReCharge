import json
from shutil import copyfile

import pandas as pd
import pytest

from benchmarks.peng_online_selection import CURRENT, SELECTED, load_test_baseline, score, select
from soh.constants import PROCESSED_RESULTS
from soh.peng import online_selection


@pytest.mark.parametrize("damage", ["missing_battery", "cycle_count", "missing_rmse"])
def test_score_rejects_an_incomplete_macro_average(tmp_path, damage):
    roster = "selections/peng_test_roster.csv"
    (tmp_path / roster).parent.mkdir()
    copyfile(PROCESSED_RESULTS / roster, tmp_path / roster)
    path = "peng_cnn_blend/by_cell.csv"
    (tmp_path / path).parent.mkdir()
    baseline = pd.read_csv(PROCESSED_RESULTS / path).query("method == 'selected'").copy()
    if damage == "missing_battery":
        baseline = baseline[baseline.cell != "2C_battery-4"]
    elif damage == "cycle_count":
        baseline.iloc[0, baseline.columns.get_loc("rows")] += 1
    else:
        baseline.iloc[0, baseline.columns.get_loc("rmse_pp")] = float("nan")
    baseline.to_csv(tmp_path / path, index=False)
    with pytest.raises(ValueError, match="Peng's archive|Invalid baseline test scores"):
        load_test_baseline(tmp_path)


def test_score_requires_a_validation_method_for_each_test_group(tmp_path):
    source = PROCESSED_RESULTS / "peng_online_selection"
    copyfile(source / "plans.json", tmp_path / "plans.json")
    summary = pd.read_csv(source / "validation_summary.csv")
    summary.loc[summary.method != "current", "method"] = None
    summary.to_csv(tmp_path / "validation_summary.csv", index=False)
    with pytest.raises(ValueError, match="Validation summary and locked plan differ"):
        score(PROCESSED_RESULTS, tmp_path)
    assert not (tmp_path / "test_cells.csv").exists()


def test_select_reads_validation_only_and_requires_both_metrics(tmp_path):
    base = tmp_path / "peng_cnn_blend"
    base.mkdir()
    groups = [f"g{i}" for i in range(11)]
    baseline = pd.DataFrame({"group": groups, "selected_val_rmse": 1., "selected_val_mape": 1.})
    baseline.to_csv(base / "by_group_validation.csv", index=False)
    for name in ("only_rmse", "balanced", "equal"):
        path = tmp_path / name
        path.mkdir()
        scores = pd.DataFrame(1., index=pd.Index(groups, name="group"), columns=CURRENT + SELECTED)
        if name == "only_rmse":
            scores.loc[:, SELECTED] = [.5, 1.05]
        else:
            scores.loc["g0", SELECTED] = [.9, .8]
        scores.to_csv(path / "validation_summary.csv")
        (path / "plans.json").write_text(json.dumps({g: {"method_seed": 12} for g in groups}))
    output = tmp_path / "summary"
    output.mkdir()
    select(tmp_path, output, ("only_rmse", "balanced", "equal"))
    plans = json.loads((output / "plans.json").read_bytes())
    assert plans["g0"] == {"method": "balanced", "config": {"method_seed": 12}}
    assert plans["g1"]["method"] == "current"
    with pytest.raises(ValueError, match="Protocol changed"):
        select(tmp_path, output, ("only_rmse",))


def test_published_selection_round_trip(tmp_path):
    select(PROCESSED_RESULTS, tmp_path)
    score(PROCESSED_RESULTS, tmp_path)
    archive = PROCESSED_RESULTS / "peng_online_selection"
    assert json.loads((tmp_path / "plans.json").read_bytes()) == json.loads((archive / "plans.json").read_bytes())
    for path in archive.glob("*.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / path.name), pd.read_csv(path))


@pytest.mark.parametrize("damage", ["omitted", "new_config", "changed_winner", "scores", "shortlist"])
def test_corrupt_selection_stops_before_reading_test_data(tmp_path, monkeypatch, damage):
    select(PROCESSED_RESULTS, tmp_path)
    plans = tmp_path / "plans.json"
    plan = json.loads(plans.read_bytes())
    summary = tmp_path / "validation_summary.csv"
    frame = pd.read_csv(summary)
    if damage == "omitted":
        del plan["MIT"]
    elif damage == "new_config":
        plan["MIT"]["config"]["block"] += 1
    elif damage == "changed_winner":
        plan["MIT"] = {"method": "current", "config": {}}
        frame.loc[frame.group == "MIT", "method"] = "current"
    elif damage == "scores":
        frame.loc[frame.group == "MIT", SELECTED] = 0.
    else:
        path = tmp_path / "validation_candidates.csv"
        pd.read_csv(path).iloc[1:].to_csv(path, index=False)
    plans.write_text(json.dumps(plan))
    frame.to_csv(summary, index=False)
    monkeypatch.setattr(online_selection, "load_test_baseline", lambda root: pytest.fail("Test data opened"))
    with pytest.raises(ValueError, match="locked|frozen|validation"):
        score(PROCESSED_RESULTS, tmp_path)
    assert not (tmp_path / "test_cells.csv").exists()


def test_no_candidate_can_hide_a_missing_test_seed(tmp_path, monkeypatch):
    select(PROCESSED_RESULTS, tmp_path)
    read = pd.read_csv

    def remove_seed(path, *args, **kwargs):
        frame = read(path, *args, **kwargs)
        if path.name == "test_cells.csv" and path.parent.name == "peng_innovation_filter":
            return frame.loc[~((frame.group == "MIT") & (frame.model == "selected") & (frame.seed == 4))]
        return frame

    monkeypatch.setattr(pd, "read_csv", remove_seed)
    with pytest.raises(ValueError, match="Different test keys"):
        score(PROCESSED_RESULTS, tmp_path)
    assert not (tmp_path / "comparison.csv").exists()
