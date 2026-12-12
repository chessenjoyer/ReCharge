"""Only 2C, 3C and R2.5 in both fitting and evaluation. No interpolated targets."""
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

MODES = ("XJTU-2C", "XJTU-3C", "XJTU-R2.5")
TRAIN = {c:f for mode in MODES for c,f in trial.ROSTER[mode]["development"].items()}
TEST = [c for mode in MODES for c in trial.ROSTER[mode]["test"]]


def load_partition(ref, cells):
    original = trial.load_table(ref)
    frame = original.loc[original.index.get_level_values("cell").isin(cells)]
    if not np.isfinite(frame.target).all() or not (frame.target > 0).all():
        raise ValueError("Invalid measured labels")
    return frame


def fit(data, out):
    if (out/"plan.json").exists():
        raise FileExistsError("Use an empty output folder")
    out.mkdir(exist_ok=True, parents=True)
    x = trial.features(data, TRAIN)
    y = load_partition(trial.REFERENCE/"validation.csv.gz", TRAIN).loc[x.index, "target"].to_numpy()
    cells = x.index.get_level_values("cell")
    folds = cells.map(TRAIN)
    parts = []
    for f in sorted(set(folds)):
        mask = folds == f
        parts.append(estimate(x[~mask], y[~mask], x[mask], 42))
        print("fold", f, flush=True)
    oof = pd.concat(parts, verify_integrity=True).loc[x.index]
    oof.to_csv(out/"validation.csv.gz")
    plan = select(oof, y)
    errors = {k:metrics(oof[k].to_numpy()-y, y, cells) for k in oof}
    plan.update(source=trial.fingerprint(), train=TRAIN, test=TEST, n_train=len(y), seeds=list(trial.SEEDS),
                single=min(errors, key=lambda k:errors[k]["rmse_pp"]), candidates=errors)
    with (out/"plan.json").open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)
    print("Fixed on validation",plan["weights"],plan["validation"],flush=True)
    query = trial.features(data, TEST)
    for seed in trial.SEEDS:
        pred = estimate(x, y, query, seed)
        cols = list(dict.fromkeys(["anchor", plan["network"], plan["single"], *plan["weights"]]))
        pred[cols].to_csv(out/f"pred_{seed}.csv.gz")
        print(seed, flush=True)


def score(folder, out):
    dev = load_partition(trial.REFERENCE/"validation.csv.gz", TRAIN)
    oof = aligned(folder/"validation.csv.gz", dev.index)
    plan = json.loads((folder/"plan.json").read_bytes())
    y = dev.target.to_numpy()
    best = select(oof, y)
    cells = dev.index.get_level_values("cell")
    single = min(oof, key=lambda k: metrics(oof[k].to_numpy()-y, y, cells)["rmse_pp"])
    if (best["weights"] != plan["weights"] or single != plan["single"] or plan["train"] != TRAIN
            or plan["test"] != TEST or set(TEST) & set(TRAIN) or plan["source"] != trial.fingerprint()):
        raise ValueError("Selection or split changed")
    labels = load_partition(trial.TEST_LABELS, TEST)
    if len(labels)!=2572 or set(labels.group)!=set(MODES):
        raise ValueError("Unexpected rows")
    records = []
    for seed in trial.SEEDS:
        pred = aligned(folder/f"pred_{seed}.csv.gz", labels.index)
        table = pd.DataFrame(dict(anchor=pred.anchor, network=pred[best["network"]], single=pred[single],
                                  blend=combine(pred, best["weights"])), index=pred.index)
        records.append(measure(table, labels, seed))
    frame = pd.concat(records)
    scores = frame.groupby(["group","seed","model"])[["rmse_pp","mape_pct"]].mean()
    agg = scores.groupby(level=["group","model"]).median().unstack()
    agg.columns = [m+"_"+k for k,m in agg.columns]
    agg.loc["macro"] = agg.mean()
    out.mkdir(exist_ok=True, parents=True)
    agg.to_csv(out/"summary.csv")
    frame.to_csv(out/"cells.csv",index=False)
    print(agg.round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Data/cache/frontier"))
    parser.add_argument("--out", type=Path, default=Path("runs/measured"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if not args.replay:
            fit(args.data, args.out)
        score(args.replay or args.out, args.out)
