"""Rebuild ten-seed XJTU scores. The repeated seed 0 is an audit, never an eleventh run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["cell","original_row"]
METRICS = ["rmse_pp","mape_pct"]
ID = ["cell","group","seed","model"]


def load(path, digest, index=None):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Different SHA-256 for {path}")
    frame = pd.read_csv(path, float_precision="round_trip").set_index(KEY)
    if not frame.index.is_unique:
        raise ValueError("Duplicated forecast keys")
    if index is None:
        return frame
    pd.testing.assert_index_equal(frame.index.sort_values(),index.sort_values())
    return frame.loc[index]


def main(repo, run):
    exp = repo/"experiments"
    previous = exp/"benchmark26/results"
    base = exp/"xjtu_frontier/charge_results"
    hashes = json.loads((previous/"forecasts.json").read_bytes())
    reference = json.loads((base/"sha256.json").read_bytes())["../../xjtu_transfer_boost/results/test.csv.gz"]
    truth = load(exp/"xjtu_transfer_boost/results/test.csv.gz",reference)
    fresh = json.loads((run/"run.json").read_bytes())
    assert len(truth)==5587 and truth.target.gt(0).all() and reference==fresh["test_labels"]
    parts=[]
    for seed in range(10):
        name = f"pred_{seed}.csv.gz"
        if seed<5:
            p=load(base/name,hashes[f"base/{name}"],truth.index)
            p["zhang"]=load(exp/"xjtu_paper26/results/zhang"/name,hashes[f"zhang/{name}"],truth.index).pred
        else:
            p=load(run/name,fresh["forecasts"][str(seed)],truth.index)
        if seed==0:
            repeated=load(run/name,fresh["forecasts"]["0"],truth.index)
            for k in ["balance_rmse","cyclic_rmse","zhang"]:
                np.testing.assert_array_equal(p[k].to_numpy(),repeated[k].to_numpy())
            print("All 3 x 5,587 saved single-model forecasts replayed exactly for seed 0.")
        blend={"trees":[.72,.28,0.], "expanded":[.52,.17,.31]}
        x=p[["balance_rmse","cyclic_rmse","zhang"]].to_numpy()
        for model, w in blend.items():
            residual=100*(x @ w - truth.target)
            scores=pd.DataFrame({"sq":residual**2, "ape":(residual/truth.target).abs(),"group":truth.group})
            split=scores.groupby(["cell","group"]).mean().reset_index()
            parts.append(split.assign(seed=seed, model=model, rmse_pp=np.sqrt(split.sq), mape_pct=split.ape))
    all_cells=pd.concat(parts,ignore_index=True)[ID+METRICS]
    assert len(all_cells)==260 and not all_cells.duplicated(ID).any() and np.isfinite(all_cells[METRICS]).all().all()
    existing=pd.read_csv(previous/"by_cell.csv")
    existing=existing[existing.model=="expanded"].set_index(ID)
    new=pd.read_csv(run/"by_cell.csv").set_index(ID)
    np.testing.assert_allclose(all_cells.set_index(ID).loc[existing.index,METRICS],
                               existing[METRICS],atol=1e-10,rtol=0)
    # Training-time blends may use float32 for the neural output. The original
    # paper combines the saved component CSVs in float64. Use this rule throughout.
    err=all_cells.set_index(ID).loc[new.index,METRICS]-new[METRICS]
    np.testing.assert_allclose(err.to_numpy(),0.,atol=5e-6,rtol=0)
    print("Max training-time vs. CSV-reconstructed score difference",err.abs().max().to_dict())
    all_cells.to_csv(run/"by_cell_10.csv",index=False)
    modes=all_cells.groupby(["model","group","seed"])[METRICS].mean().groupby(["model","group"]).median()
    print("Mean across regimes of seed medians",modes.groupby(level="model").mean(),sep="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    main(args.repo,args.run)
