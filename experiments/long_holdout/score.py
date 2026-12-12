"""Only after both sets of predictions have been saved, compute test labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.online.selection import combine, metrics
from .lock import locked
from .signals import KEY, targets
from .source import PLAN, ROOT, TEST, digest


def read_predictions(out):
    seal = json.loads((out / "sealed.json").read_bytes())
    for name in ("plan.json", "predictions.csv.gz"):
        if digest(out / name) != seal[name]:
            raise ValueError(f"{name} changed after prediction")
    pred = pd.read_csv(out / "predictions.csv.gz", float_precision="round_trip")
    template = pred[pred.seed == 0][[*KEY, "order"]].reset_index(drop=True)
    if set(template.cell) != set(TEST) or template.duplicated(KEY).any():
        raise ValueError("Invalid prediction roster")
    if set(pred.seed) != set(PLAN["seeds"]):
        raise ValueError("Unexpected seeds")
    for seed, part in pred.groupby("seed"):
        pd.testing.assert_frame_equal(part[[*KEY, "order"]].reset_index(drop=True), template)
    return pred


def summarize(pred, y, plan):
    if set(y.index.get_level_values("cell")) != set(TEST) or y.index.has_duplicates:
        raise ValueError("Invalid holdout labels")
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Invalid discharge integral")
    pred = pred.join(y, on=KEY, how="left", validate="many_to_one")
    if pred.target.count() != len(y) * len(PLAN["seeds"]):
        raise ValueError("Missing predictions for scored discharges")
    pred["network"] = pred[plan["network"]]
    pred["best_single"] = pred[plan["best_single"]]
    pred["blend"] = combine(pred, plan["weights"])
    pred["blend_mae"] = combine(pred, plan["sensitivity"]["weights"])
    pred = pred[pred.target.notna()].copy()
    methods = ["q", "anchor", "ridge", "direct_catboost", "network", "best_single", "blend", "blend_mae"]
    if not np.isfinite(pred[methods]).all().all():
        raise ValueError("Nonfinite prediction")
    rows = []
    masks = [np.ones(len(pred), dtype=bool), pred.order <= 100, pred.order > 100]
    for window, mask in zip(PLAN["slices"], masks, strict=True):
        for (cell, seed), part in pred.loc[mask].groupby(["cell", "seed"]):
            target = part.target.to_numpy()
            for model in methods:
                delta = part[model].to_numpy() - target
                vals = metrics(delta, target, part.cell.to_numpy())
                rows.append(dict(window=window, cell=cell, seed=seed, cycles=len(part),
                                 model=model, mae_pp=100*np.abs(delta).mean(), **vals))
    scores = pd.DataFrame(rows)
    groups = ["window", "seed", "model"]
    fields = ["rmse_pp", "mape_pct", "mae_pp"]
    average = scores.groupby(groups)[fields].mean()
    average["cycles"] = scores.groupby(groups).cycles.sum()
    combined = pd.concat([scores, average.reset_index().assign(cell="macro")], ignore_index=True)
    summary = combined.groupby(["window", "cell", "model"])[["cycles", *fields]].median()
    summary["cycles"] = summary.cycles.astype(int)
    return scores, summary


def evaluate(folder, data=None):
    config = locked(folder, data)
    pred = read_predictions(folder)
    path = folder / "test_targets.csv.gz"
    if data is not None:
        y = targets(data, TEST)
        if path.exists():
            raise FileExistsError("Use score without --data to replay, labels are already present")
        y.to_csv(path)
    else:
        y = pd.read_csv(path, float_precision="round_trip").set_index(KEY, verify_integrity=True).target
    return summarize(pred, y, config)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "results")
    cli.add_argument("--data", type=Path)
    args = cli.parse_args()
    with threadpool_limits(2):
        scores, summary = evaluate(args.out, args.data)
    if args.data:
        scores.to_csv(args.out / "by_seed.csv", index=False)
        summary.to_csv(args.out / "summary.csv")
    else:
        expected = pd.read_csv(args.out / "summary.csv")
        pd.testing.assert_frame_equal(summary.reset_index(), expected, rtol=0., atol=1e-9)
    print(summary.round(5).to_string())
