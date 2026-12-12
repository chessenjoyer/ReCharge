"""Run with python audit_xjtu.py /path/to/ReCharge. Requires NumPy and pandas.
Independent re-scoring of the saved XJTU forecasts, commit e2be4f6. No fitting.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["cell", "original_row"]
GROUPS = ["XJTU-" + x for x in ["2C", "3C", "R2.5", "R3", "RW", "satellite"]]
METRICS = ["rmse_pp", "mape_pct"]
EXTERNAL = ["liang", "plain", "zhang", "sc_pinn", "gru"]
MIX = "expanded"


def read(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Bad checksum {path}")
    return pd.read_csv(path, float_precision="round_trip").set_index(KEY, verify_integrity=True)


def cell_scores(pred, truth, seed):
    if not pred.index.equals(truth.index) or not np.isfinite(pred.to_numpy()).all():
        raise ValueError("Invalid prediction index or value")
    err = pred.sub(truth.target, axis=0)
    rmse = (err**2).groupby(level="cell").mean().pow(0.5)
    mape = err.div(truth.target, axis=0).abs().groupby(level="cell").mean()
    cell = pd.DataFrame(dict(rmse_pp=100*rmse.stack(), mape_pct=100*mape.stack()))
    cell.index.names = ["cell", "model"]
    cell = cell.reset_index()
    return cell.assign(seed=seed, group=cell.cell.map(truth.groupby(level="cell").group.first()),
                       rows=cell.cell.map(truth.groupby(level="cell").size()))


def load_data(repo):
    exp = repo / "experiments"
    folder = exp / "benchmark26"
    results = folder / "results"
    expected_hashes = {
        folder / "protocol.json": "e1651dff9f780161555f6f1e86bef45475aed123e9b66fc47931d0803bbcf9b8",
        results / "forecasts.json": "d3a4e8ccbf73b4185cef7518cf3e268162c8ca39b9ca039619af7f2c7bc60684",
        exp / "online_comparisons/lock.json": "5a652f121071523aa277b95098f368ede05b15b6955c9f8802e703dd07c15824",
    }
    for path, digest in expected_hashes.items():
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"{path} differs from release e2be4f6")
    protocol = json.loads((folder / "protocol.json").read_bytes())
    selection = (results / "selection.json").read_bytes().replace(b"\r\n", b"\n")
    seal = json.loads((results / "forecasts.json").read_bytes())
    assert hashlib.sha256(selection).hexdigest() == seal["selection"]
    plan = json.loads(selection)
    assert plan["best_external"] == "liang"
    assert plan["weights"][MIX] == {"balance_rmse": .52, "cyclic_rmse": .17, "zhang": .31}
    truth = read(exp / "xjtu_transfer_boost/results/test.csv.gz", protocol["inputs"]["test.csv.gz"])
    assert len(truth)==5587 and truth.target.gt(0).all()
    assert set(truth.index.get_level_values("cell")) == set(protocol["test"])
    assert not set(protocol["test"]).intersection(protocol["dev"])
    assert len(protocol["dev"])==42 and len(protocol["test"])==13
    match = exp / "online_comparisons"
    cal = json.loads((match / "lock.json").read_bytes())["early"]
    early = pd.concat([read(match / f"predictions/early-{g}.csv.gz", cal[g]["sha256"])
                       for g in GROUPS[:3]], verify_integrity=True)
    assert len(early)==1872 and early.retained.min()>=100 and early.index.isin(truth.index).all()
    directories = dict(base=exp/"xjtu_frontier/charge_results",
                       paired=exp/"online_challenge/predictions")
    for model in ["zhang", "plain", "liang"]:
        directories[model] = exp / "xjtu_paper26/results" / model
    for model in ["gru", "sc_pinn", "pgkan"]:
        directories[model] = results / model
    for model in ["liu", "yohannes", "wang"]:
        directories[model] = exp / "charge_pinn/results" / model
    all_runs, subset = [], []
    for seed in range(5):
        data = {}
        for model, directory in directories.items():
            name = ("pair" if model=="paired" else "pred")+f"_{seed}.csv.gz"
            forecast = read(directory/name, seal[f"{model}/{name}"])
            if len(forecast) != len(truth) or not forecast.index.isin(truth.index).all():
                raise ValueError(f"Wrong row set {model}")
            data[model] = forecast.loc[truth.index]
        predictions = data.pop("base")
        pairs = data.pop("paired")
        for model, block in data.items():
            predictions[model] = block.pred
        for model, weights in plan["weights"].items():
            base = pairs if model == "recharge_pairs" else predictions
            assert np.isclose(sum(weights.values()), 1) and min(weights.values()) >= 0
            predictions[model] = sum(base[k]*w for k,w in weights.items())
        all_runs.append(cell_scores(predictions, truth, seed))
        part = predictions.loc[early.index, [MIX, "recharge", "liang"]].copy()
        part["eta_q"] = early.eta_q
        subset.append(cell_scores(part, truth.loc[early.index], seed))
    table = pd.concat(all_runs)
    by = ["cell", "seed", "model"]
    expected = pd.read_csv(results / "by_cell.csv").set_index(by).sort_index()
    actual = table.set_index(by, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(actual[expected.columns], expected, atol=1e-10, rtol=0)
    return table, pd.concat(subset)


def macro(table):
    runs = table.groupby(["group", "model", "seed"])[METRICS].mean()
    return runs.groupby(["group","model"]).median()


def robustness(table):
    def view(frame, key):
        return frame.groupby(key)[METRICS].mean()
    def aggregate(set_of_cells):
        return view(macro(set_of_cells), "model")
    pooled = table.assign(sse=table.rmse_pp**2*table.rows, ape=table.mape_pct*table.rows)
    p = pooled.groupby(["model","seed"])[["sse","ape","rows"]].sum()
    per_row = pd.DataFrame({"rmse_pp":np.sqrt(p.sse/p.rows), "mape_pct":p.ape/p.rows})
    outcomes = {"six_modes": aggregate(table), "direct":aggregate(table[table.group.isin(GROUPS[:3])]),
                "interpolated":aggregate(table[table.group.isin(GROUPS[3:])]),
                "equal_cells": view(table, ["model","seed"]).groupby("model").median(),
                "pooled_rows": per_row.groupby("model").median()}
    for group in GROUPS:
        outcomes["without_"+group] = aggregate(table[table.group!=group])
    for cell in sorted(table.cell.unique()):
        outcomes["without_cell_"+cell] = aggregate(table[table.cell!=cell])
    for seed in range(5):
        outcomes["seed_"+str(seed)] = aggregate(table[table.seed==seed])
    return pd.concat(outcomes, names=["view","model"]).reset_index()


def exact_swap(a, b, groups, level):
    # A swap moves both metrics and all 5 seeds of a whole cell or a whole mode.
    names = np.arange(len(groups)) if level=="cell" else np.array([GROUPS.index(g) for g in groups])
    n = 1 << len(np.unique(names))
    mask = ((np.arange(n)[:,None] >> names[None,:]) & 1).astype(bool)
    delta = np.zeros((n, 2))
    for group in GROUPS:
        sel = groups==group
        m = mask[:,sel,None,None]
        left = np.where(m,b[sel],a[sel]).mean(axis=1)
        right = np.where(m,a[sel],b[sel]).mean(axis=1)
        delta += (np.median(left, axis=1)-np.median(right, axis=1))/len(GROUPS)
    assert np.allclose(delta,-delta[::-1],atol=1e-12)
    return n, delta[0], (np.abs(delta) >= np.abs(delta[0])-1e-12).mean(axis=0)


def tests(table):
    ids = ["group","cell","seed"]
    blocks = {m: f.set_index(ids).sort_index()[METRICS] for m,f in table.groupby("model")}
    cell_groups = blocks[MIX].index.get_level_values("group").to_numpy()[::5]
    def cube(name):
        return blocks[name].to_numpy().reshape(13,5,2)
    records = []
    for model in EXTERNAL + ["recharge","balance_rmse"]:
        a,b = cube(MIX), cube(model)
        group_scores = macro(table)
        mode_delta = group_scores.xs(MIX,level="model")-group_scores.xs(model,level="model")
        for level in ("cell","mode"):
            n, diff, p = exact_swap(a,b,cell_groups,level)
            np.testing.assert_allclose(diff,mode_delta.mean(),atol=1e-12)
            for i,metric in enumerate(METRICS):
                records.append(dict(reference=model,metric=metric,level=level,permutations=n,
                                    delta=diff[i],p_two_sided=p[i],
                                    cells_won=int((np.median(a,1)[:,i]<np.median(b,1)[:,i]).sum()),
                                    modes_won=int((mode_delta[metric]<0).sum())))
    df = pd.DataFrame(records)
    for level in ("cell","mode"):
        f = df[(df.level==level)&df.reference.isin(EXTERNAL)].sort_values("p_two_sided")
        # Exploratory Holm adjustment for five external neural models x two metrics.
        adj = np.maximum.accumulate(f.p_two_sided.to_numpy()*np.arange(len(f),0,-1))
        df.loc[f.index,"holm_10"] = np.minimum(1,adj)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    table,early = load_data(args.repo)
    assert len(table)==13*5*15
    slices = robustness(table)
    trial = tests(table)
    early_modes = macro(early)
    pair = table.groupby(["group","cell","model"])[METRICS].median().unstack()
    pair.columns = [f"{m}_{k}" for k,m in pair.columns]
    for name, result in [("sensitivity",slices),("paired_tests",trial),("by_cell",pair.reset_index()),
                         ("peng_3_8",early_modes.reset_index()),("by_mode",macro(table).reset_index())]:
        result.to_csv(args.out/f"{name}.csv",index=False,float_format="%.12g")
    print("55 forecast files, 13 cells, 5587 cycles and 975 per-cell scores verified.")
    print(trial[trial.reference=="liang"].round(6).to_string(index=False))
    print(early_modes.groupby("model").mean().round(6))


if __name__=="__main__":
    main()
