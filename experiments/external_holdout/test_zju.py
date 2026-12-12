"""Guards for pairing and for the boundary between the charge and the discharge."""

import json

import numpy as np
import pandas as pd

from experiments.external_holdout import zju


def samples():
    records = {}
    for cycle in zju.CYCLES:
        signals = dict(Current_A=[1.5]*601, Voltage_V=[4.2]*601, Temp_C=[25]*601, Q_Ah=[1.]*601)
        records[f"Charge_{cycle:03}"] = dict(Cycle_ID=cycle, Record_Info=signals,
                                               Summary_Info={"Q_Ah": 1.1})
        records[f"Discharge_{cycle:03}"] = dict(Summary_Info={"Q_Ah": 1.25})
    return records


def test_forecast_signals_ignore_all_capacity_fields_and_discharge_metadata():
    data = samples()
    x = zju.charge_signals(json.dumps(data))
    for k in zju.CYCLES:
        c = data[f"Charge_{k:03}"]
        del c["Record_Info"]["Q_Ah"], c["Summary_Info"], data[f"Discharge_{k:03}"]
    pd.testing.assert_frame_equal(x, zju.charge_signals(json.dumps(data)))
    expected_q = 1.5 * 600 / 3600 / 1.25
    np.testing.assert_allclose(x[["q", "above3.8", "above4.1", "above4.19"]], expected_q)


def test_no_label_for_terminal_charge_and_no_clipping(monkeypatch):
    data = samples()
    del data["Discharge_010"]
    data["Discharge_002"]["Summary_Info"]["Q_Ah"] = 1.30
    monkeypatch.setattr(zju, "read_cell", lambda *_: json.dumps(data))
    target = zju.labels(None, ["CC_1"])
    assert len(target) == 9
    assert target.at[("CC_1", 2)] == 1.04


def test_transfer_reads_no_zju_labels_or_training_cells(monkeypatch, tmp_path):
    from experiments.external_holdout import transfer
    from experiments.xjtu_frontier import run_charge as trial

    plan = json.loads((trial.RESULTS / "plan.json").read_bytes())
    monkeypatch.setattr(trial, "fingerprint", lambda: plan["source"])
    train = pd.DataFrame(index=pd.MultiIndex.from_product([list(trial.FOLDS), [1]], names=trial.KEY))
    test = pd.DataFrame(index=pd.MultiIndex.from_product([transfer.TEST, [1]], names=zju.KEY))

    def reference(path):
        assert path == trial.REFERENCE / "validation.csv.gz"
        return train.assign(target=.97)

    def features(_, cells):
        assert cells == transfer.TEST
        return test.assign(q=.88)

    def forbidden(*_):
        raise AssertionError("ZJU labels read before scoring")

    def estimate(x, y, query, seed):
        assert x is train
        np.testing.assert_array_equal(y, np.full(42, .97))
        assert seed in range(5)
        pd.testing.assert_index_equal(query.index, test.index)
        return pd.DataFrame({key: .89 for key in plan["weights"]}, index=query.index)

    monkeypatch.setattr(trial, "check_plan", lambda folder: plan)
    monkeypatch.setattr(trial, "load_table", reference)
    monkeypatch.setattr(trial, "features", lambda *_: train)
    monkeypatch.setattr(trial, "estimate", estimate)
    monkeypatch.setattr(zju, "labels", forbidden)
    monkeypatch.setattr(zju, "features", features)
    transfer.predict(None, None, tmp_path)
    assert len(list(tmp_path.glob("pred_*.csv"))) == 5
    assert json.loads((tmp_path / "plan.json").read_bytes())["weights"] == plan["weights"]


def test_published_scores_cover_the_same_six_cells_and_five_seeds():
    from experiments.external_holdout.run import SEEDS, TEST

    for folder in ("results", "transfer_results"):
        root = zju.ROOT / folder
        scores = pd.read_csv(root / "cells.csv")
        summary = pd.read_csv(root / "summary.csv")
        assert not scores.duplicated(["window", "model", "cell", "seed"]).any()
        for (window, model), part in scores.groupby(["window", "model"]):
            assert set(part.cell) == set(TEST)
            assert set(part.seed) == set(SEEDS)
            assert len(part) == len(TEST) * len(SEEDS)
            expected = 58 if window == "all" else 52
            assert (part.groupby("seed").cycles.sum() == expected).all()
            cols = ["rmse_pp", "mape_pct"]
            values = part.groupby("seed")[cols].mean().median()
            macro = summary[(summary.window == window) & (summary.model == model) & (summary.group == "macro")]
            np.testing.assert_allclose(macro[cols].to_numpy(), values.to_numpy()[None], atol=1e-12, rtol=0)


def test_single_catboost_choice_uses_only_development():
    from experiments.external_holdout.single import choose

    folder = zju.ROOT / "results"
    dev = pd.read_csv(folder / "validation.csv", float_precision="round_trip")
    saved = json.loads((folder / "single_plan.json").read_bytes())
    assert set(dev.cell) == set(json.loads((folder / "plan.json").read_bytes())["training"])
    winner, scores = choose(dev)
    assert winner == saved["selected"] == min(scores, key=lambda key: scores[key]["rmse_pp"])
    assert set(pd.read_csv(folder / "single.csv").model) == {winner}
