"""Post hoc transfer control. Fit to XJTU only, without any ZJU calibration."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.external_holdout import zju
from experiments.external_holdout.run import TEST, WINDOWS
from experiments.xjtu_frontier import run_charge as trial
from soh.online.selection import combine, metrics


def fixed_recipe():
    plan = trial.check_plan(trial.RESULTS)
    if plan["source"] != trial.fingerprint() or len(trial.FOLDS) != 42:
        raise ValueError("The fixed XJTU source or split changed")
    if set(trial.FOLDS).intersection(TEST) or set(trial.FOLDS).intersection(trial.TEST):
        raise ValueError("Training includes held-out cells")
    return dict(weights=plan["weights"], network=plan["network"], source=plan["source"],
                seeds=plan["seeds"], xjtu_training=list(trial.FOLDS), zju_test=TEST,
                windows=WINDOWS, zju_source=zju.VERSION)


def predict(xjtu, data, out):
    recipe = fixed_recipe()
    with (out / "plan.json").open("x", encoding="utf-8") as file:
        json.dump(recipe, file, indent=2)
    x = trial.features(xjtu, recipe["xjtu_training"])
    ref = trial.load_table(trial.REFERENCE / "validation.csv.gz")
    pd.testing.assert_index_equal(x.index.sort_values(), ref.index.sort_values())
    y = ref.loc[x.index, "target"].to_numpy()
    query = zju.features(data, recipe["zju_test"])
    print(f"Training on {len(x)} XJTU records. Predicting {len(query)} ZJU charges.", flush=True)
    digests = {}
    for seed in recipe["seeds"]:
        pred = trial.estimate(x, y, query, seed)
        pred["blend"] = combine(pred, recipe["weights"])
        pred["network"] = pred[recipe["network"]]
        pred["q"] = query.q
        path = out / f"pred_{seed}.csv"
        pred.to_csv(path)
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"Saved seed {seed}", flush=True)
    (out / "forecasts.json").write_text(json.dumps(digests, indent=2), encoding="utf-8")


def score(data, out):
    plan = json.loads((out / "plan.json").read_bytes())
    if plan != fixed_recipe():
        raise ValueError("Unexpected transfer recipe")
    digests = json.loads((out / "forecasts.json").read_bytes())
    runs = []
    idx = pd.MultiIndex.from_product([TEST, zju.CYCLES], names=zju.KEY)
    for seed in plan["seeds"]:
        path = out / f"pred_{seed}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests[path.name]:
            raise ValueError(f"{path}: forecast file changed")
        table = pd.read_csv(path, float_precision="round_trip").set_index(zju.KEY, verify_integrity=True)
        pd.testing.assert_index_equal(table.index, idx)
        np.testing.assert_allclose(table.blend, combine(table, plan["weights"]), rtol=0, atol=1e-12)
        runs.append(table.assign(seed=seed))
    targets = zju.labels(data, TEST)
    rows = []
    for frame in runs:
        matched = frame.loc[targets.index].assign(target=targets).reset_index()
        for window, start in WINDOWS.items():
            for cell, part in matched[matched.cycle >= start].groupby("cell"):
                y = part.target.to_numpy()
                for model in ["q", "anchor", "network", "blend"]:
                    result = metrics(part[model].to_numpy() - y, y, part.cell.to_numpy())
                    rows.append(dict(window=window, group=cell.split("_")[0], cell=cell, model=model,
                                     seed=int(part.seed.iloc[0]), cycles=len(y), **result))
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "cells.csv", index=False)
    by_seed = pd.concat([cells, cells.assign(group="macro")]).groupby(
        ["window", "group", "model", "seed"]).agg(
        cells=("cell", "nunique"), cycles=("cycles", "sum"),
        rmse_pp=("rmse_pp", "mean"), mape_pct=("mape_pct", "mean"))
    by_seed.to_csv(out / "by_seed.csv")
    summary = by_seed.groupby(level=["window", "group", "model"]).median()
    summary.to_csv(out / "summary.csv")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score", "all"))
    parser.add_argument("--xjtu", type=Path, default=Path("Data/cache/frontier"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/zju_transfer"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if args.stage in ("predict", "all"):
            predict(args.xjtu, args.data, args.out)
        if args.stage in ("score", "all"):
            score(args.data, args.out)
