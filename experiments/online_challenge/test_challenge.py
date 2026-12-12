import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.xjtu_frontier import run_charge as trial
from experiments.online_challenge import compare, measured, nested, paper_check, sensitivity
from experiments.online_challenge.audit_raw import inspect_cycle
from experiments.online_challenge.pairs import endpoints

HERE = Path(__file__).parent


def test_no_neighbors_across_cells_or_missing_records():
    idx = pd.MultiIndex.from_arrays([["one"]*4+["two"]*2, [0,1,3,4,5,6]],names=trial.KEY)
    x = pd.DataFrame(index=idx)
    mapping = pd.DataFrame({"raw":[0,1,2,4,5,6]},index=idx)
    np.testing.assert_array_equal(endpoints(x, mapping), [0,1,4,5])


def test_cut_at_first_discharge_without_time_reset():
    record = dict(relative_time_min=[0.,1.,2.,3.,4.],current_A=[1.,1.,.1,-.7,-.1],
                  voltage_V=[3.,3.8,4.2,3.8,3.5],temperature_C=[22,23,24,32,31])
    assert inspect_cycle(record)==0


def test_matched_benchmark(tmp_path):
    compare.compare(HERE/"predictions",HERE.parent/"charge_pinn/results",tmp_path)
    for name in ("scoreboard","by_cell","by_group","paired"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path/f"{name}.csv"),pd.read_csv(HERE/f"results/{name}.csv"),
                                      rtol=0,atol=1.e-9)


def test_separate_proofs(tmp_path):
    for name, run in [("measured",measured.score),("nested",nested.evaluate)]:
        path = HERE/(name+"_results")
        run(path,tmp_path/name)
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path/name/"summary.csv"),pd.read_csv(path/"summary.csv"),
                                      rtol=0,atol=1.e-9)


def test_reject_swapped_pair_plan(tmp_path):
    path = HERE/"predictions"
    plan = json.loads((path/"pair_plan.json").read_bytes())
    plan["weights"]={"anchor":1.0}
    (tmp_path/"pair_plan.json").write_text(json.dumps(plan))
    (tmp_path/"pair_oof.csv.gz").write_bytes((path/"pair_oof.csv.gz").read_bytes())
    with pytest.raises(ValueError,match="Invalid pair-model selection"):
        compare.check_paired(tmp_path,trial.load_table(trial.REFERENCE/"validation.csv.gz"))


def test_audit_and_cell_sets():
    data = pd.read_csv(HERE/"results/charge_audit.csv")
    assert set(data.loc[data.role=="test","cell"]) == set(trial.TEST)
    assert set(data.loc[data.role=="train","cell"]) == set(trial.FOLDS)
    assert data.discharge_samples.sum()==0
    assert (data.prefix_matches+data.missing).equals(data.rows)
    raw = data[data.cell.isin(set(measured.TRAIN)|set(measured.TEST))]
    assert len(raw)==31 and raw.max_label_difference_ah.max()<1e-10
    assert raw.loc[raw.role=="test","rows"].sum()==2572
    assert raw.missing.sum()==0


def test_published_peng_arms_and_isolated_predictions(tmp_path):
    root = HERE / "peng_results"
    labels = trial.load_table(trial.TEST_LABELS)
    metrics = ["rmse_pp", "mape_pct", "archived_pp"]
    gpu = pd.read_csv(root / "gpu_cells.csv")
    runs = []
    for (group, seed), reference in gpu.groupby(["group", "seed"]):
        test = labels[labels.group == group]
        pred = compare.aligned(root / "isolated_gpu" / f"{group}_{seed}.csv.gz", test.index)
        result = compare.measure(pred, test, seed)
        pd.testing.assert_frame_equal(result, reference[result.columns].reset_index(drop=True),
                                      atol=1e-10, rtol=0)
        runs.append((group, seed))
    assert len(runs) == 15
    classical = pd.read_csv(root / "peng_cells.csv")
    assert set(classical.cell) == set(trial.TEST)
    assert len(classical) == 325
    assert not classical.duplicated(["cell", "model", "seed"]).any()
    for table, keys, filename in [
        (classical, ["group", "model"], "peng_summary"),
        (gpu, ["group"], "gpu_summary"),
    ]:
        avg = table.groupby(keys + ["seed"])[metrics].mean()
        avg.groupby(level=keys).median().to_csv(tmp_path / f"{filename}.csv")
    paper_check.winners(tmp_path, tmp_path)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "paper_winners.csv"),
                                  pd.read_csv(root / "paper_winners.csv"), atol=1e-10, rtol=0)


def test_sensitivity_from_cell_predictions():
    actual = sensitivity.summarize()
    expected = pd.read_csv(HERE / "results/sensitivity.csv", dtype={"seed": "Int64"})
    pd.testing.assert_frame_equal(actual.fillna({"omitted": ""}), expected.fillna({"omitted": ""}),
                                  rtol=0, atol=1e-9)
    full = actual[actual.omitted.isna() & actual.seed.isna()].set_index("reference")
    board = pd.read_csv(HERE / "results/scoreboard.csv", index_col="model")
    for metric in sensitivity.METRICS:
        assert full.loc["PIKAN_opt", "recharge_" + metric] == pytest.approx(
            board.loc["recharge_pairs", "test_" + metric], abs=1e-10)
