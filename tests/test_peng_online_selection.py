import json

import pandas as pd
import pytest

from benchmarks.peng_online_selection import CURRENT, SELECTED, select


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
