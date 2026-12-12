"""Post hoc transfer of the frozen XJTU recipe on the 72 nonthermal inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.xjtu_frontier import run_charge as trial
from soh.online.estimators import network_predictions
from soh.online.selection import combine, metrics
from .fit import read
from .source import PLAN, ROOT, TEST, digest


def recipe():
    saved = trial.check_plan(trial.RESULTS)
    if saved["source"] != trial.fingerprint() or len(trial.FOLDS) != 42:
        raise ValueError("Unexpected XJTU configuration")
    if set(trial.FOLDS) & (set(TEST) | set(trial.TEST)):
        raise ValueError("Incompatible cell split")
    return dict(train=list(trial.FOLDS), test=TEST, weights=saved["weights"],
                network=saved["network"], seeds=saved["seeds"], source=saved["source"])


def predict(data, xjtu, out):
    query = read(data / "test.csv.gz").drop(columns="order")
    cfg = recipe()
    x = trial.features(xjtu, cfg["train"])
    columns = [k for k in x if not any(t in k for t in ("temp", "heating", "cooling"))]
    if columns != list(query) or len(columns) != 72 or set(query.index.get_level_values("cell")) != set(TEST):
        raise ValueError("Feature mismatch")
    with (out / "plan.json").open("x", encoding="utf-8") as file:
        json.dump(cfg, file, indent=2)
    x = x[columns]
    y = trial.load_table(trial.REFERENCE / "validation.csv.gz").loc[x.index, "target"].to_numpy()
    cells = x.index.get_level_values("cell")
    w = 1 / cells.value_counts().loc[cells].to_numpy()
    w /= w.mean()
    print("Source", x.shape, "target", query.shape, flush=True)
    sha = {}
    for seed in cfg["seeds"]:
        pred = pd.DataFrame(index=query.index)
        net = network_predictions(x, y, query, w, seed)
        pred[cfg["network"]] = net[cfg["network"]]
        for name, anchor in (("balance_rmse", "anchor"), ("cyclic_rmse", "cyclic")):
            model = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                                      loss_function="RMSE", random_seed=seed, thread_count=2,
                                      allow_writing_files=False, verbose=False)
            model.fit(x, (y - x[anchor].to_numpy())*100, sample_weight=w)
            pred[name] = query[anchor].to_numpy() + model.predict(query, thread_count=2)/100
        pred["blend"] = combine(pred, cfg["weights"])
        path = out / f"pred_{seed}.csv.gz"
        pred.to_csv(path)
        sha[path.name] = digest(path)
        print("Saved", seed, flush=True)
    (out / "forecasts.json").write_text(json.dumps(sha, indent=2), encoding="utf-8")


def score(out):
    cfg = json.loads((out / "plan.json").read_bytes())
    if cfg != recipe():
        raise ValueError("Transfer recipe changed")
    hashes = json.loads((out / "forecasts.json").read_bytes())
    query = pd.read_csv(ROOT / "results" / "predictions.csv.gz", usecols=["cell", "row", "seed"])
    idx = pd.MultiIndex.from_frame(query[query.seed == 0][["cell", "row"]])
    y = read(ROOT / "results" / "test_targets.csv.gz")
    rows = []
    for seed in PLAN["seeds"]:
        path = out / f"pred_{seed}.csv.gz"
        if digest(path) != hashes[path.name]:
            raise ValueError("Predictions changed")
        pred = read(path)
        pd.testing.assert_index_equal(pred.index, idx)
        np.testing.assert_allclose(pred.blend, combine(pred, cfg["weights"]), atol=1e-12, rtol=0.)
        for cell, part in y.groupby(level="cell"):
            for name in pred:
                delta = pred.loc[part.index, name] - part.target
                vals = metrics(delta.to_numpy(), part.target.to_numpy(), part.index.get_level_values("cell"))
                rows.append(dict(cell=cell, model=name, seed=seed, rows=len(part), **vals))
    scores = pd.DataFrame(rows)
    macro = scores.groupby(["model", "seed"]).agg(rows=("rows", "sum"),
        rmse_pp=("rmse_pp", "mean"), mape_pct=("mape_pct", "mean")).reset_index()
    all_scores = pd.concat([scores, macro.assign(cell="macro")])
    summary = all_scores.groupby(["cell", "model"])[["rows", "rmse_pp", "mape_pct"]].median()
    return scores, summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("all", "score"))
    cli.add_argument("--xjtu", type=Path, default=Path("Data/cache/frontier"))
    cli.add_argument("--data", type=Path)
    cli.add_argument("--out", type=Path, default=ROOT / "transfer_results")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if args.stage == "all":
            predict(args.data, args.xjtu, args.out)
        rows, summary = score(args.out)
        if args.stage == "all":
            rows.to_csv(args.out / "by_seed.csv", index=False)
            summary.to_csv(args.out / "summary.csv")
        print(summary.round(6).to_string())
