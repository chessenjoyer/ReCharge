"""Extra robustness check. Only development cells, with weights fitted within each outer fold."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.xjtu_frontier import run_charge as trial
from soh.online.estimators import estimate
from soh.online.selection import combine, metrics, select
from .compare import aligned, measure


def split(outer):
    groups = {}
    folds = {}
    for group, roles in trial.ROSTER.items():
        others = [name for name, f in roles["development"].items() if f != outer]
        for j, cell in enumerate(others):
            folds[cell] = (j + len(groups)) % 3
        groups[group] = others
    return folds


def inner_fit(data, out):
    if any(out.glob("selection_*.json")):
        raise FileExistsError("Use a fresh destination for nested training")
    dev = trial.load_table(trial.REFERENCE/"validation.csv.gz")
    x = trial.features(data, trial.FOLDS)
    for outer in range(3):
        fold = split(outer)
        sub = x.loc[x.index.get_level_values("cell").isin(fold)]
        ids = sub.index.get_level_values("cell").map(fold)
        y = dev.loc[sub.index, "target"].to_numpy()
        predictions = []
        for inner in range(3):
            mask = ids == inner
            predictions.append(estimate(sub[~mask], y[~mask], sub[mask], 42))
            print("outer", outer, "inner", inner, flush=True)
        oof = pd.concat(predictions, verify_integrity=True).loc[sub.index]
        plan = choose(oof, dev.loc[oof.index])
        out.mkdir(exist_ok=True, parents=True)
        oof.to_csv(out/f"inner_{outer}.csv.gz")
        with (out/f"selection_{outer}.json").open("x", encoding="utf-8") as file:
            json.dump(dict(plan=plan, inner=fold, outer=outer), file, indent=2)


def choose(oof, dev):
    y = dev.target.to_numpy()
    cells = dev.index.get_level_values("cell")
    selected = select(oof, y)
    selected["single"] = min(oof, key=lambda k:metrics(oof[k].to_numpy()-y, y, cells)["rmse_pp"])
    return selected


def evaluate(folder, out):
    dev = trial.load_table(trial.REFERENCE/"validation.csv.gz")
    cells = dev.index.get_level_values("cell")
    plans = []
    for outer in range(3):
        fold = split(outer)
        tag = json.loads((folder/f"selection_{outer}.json").read_bytes())
        train = dev.loc[dev.fold != outer]
        if (set(train.index.get_level_values("cell")) != set(fold) or tag["inner"] != fold
                or set(fold) & set(trial.TEST) or len(fold) != 28):
            raise ValueError("Invalid nested split")
        oof = aligned(folder/f"inner_{outer}.csv.gz", train.index)
        selection = choose(oof, train)
        if any(tag["plan"][key] != selection[key] for key in ["weights", "single", "network"]):
            raise ValueError("Inner validation mismatch")
        plans.append(selection)
    # The previously saved outer predictions are unblended and each excludes a whole outer fold.
    forecasts = aligned(trial.RESULTS/"validation.csv.gz", dev.index)
    dev["group"] = cells.map({c: g for g, mode in trial.ROSTER.items() for c in mode["development"]})
    samples = []
    for outer, plan in enumerate(plans):
        sample = forecasts.loc[dev.fold == outer]
        table = pd.DataFrame(dict(single=sample[plan["single"]], blend=combine(sample, plan["weights"])),
                             index=sample.index)
        samples.append(measure(table, dev.loc[sample.index], 42).assign(outer=outer))
    scores = pd.concat(samples, ignore_index=True)
    by_group = scores.groupby(["group", "model"])[["rmse_pp", "mape_pct"]].mean().unstack()
    by_group.columns = [m+"_"+k for k,m in by_group.columns]
    by_group.loc["macro"] = by_group.mean()
    out.mkdir(exist_ok=True, parents=True)
    scores.to_csv(out/"cells.csv",index=False)
    by_group.to_csv(out/"summary.csv")
    print(by_group.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Data/cache/frontier"))
    parser.add_argument("--out", type=Path, default=Path("runs/nested"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if not args.replay:
            inner_fit(args.data, args.out)
        evaluate(args.replay or args.out, args.out)
