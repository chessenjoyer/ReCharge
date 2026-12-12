"""Choose a single residual CatBoost on saved validation predictions, then score it."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments.external_holdout import zju
from soh.online.selection import metrics

CANDIDATES = ("balance_mae", "balance_rmse", "charge_mae", "cyclic_rmse")


def errors(part, name):
    return metrics((part[name] - part.target).to_numpy(), part.target.to_numpy(), part.cell.to_numpy())


def choose(validation):
    values = {name: errors(validation, name) for name in CANDIDATES}
    return min(CANDIDATES, key=lambda name: values[name]["rmse_pp"]), values


def compare(folder):
    validation = pd.read_csv(folder / "validation.csv", float_precision="round_trip")
    plan = json.loads((folder / "plan.json").read_bytes())
    if set(validation.cell) != set(plan["training"]) or validation.duplicated(zju.KEY).any():
        raise ValueError("Unexpected validation set")
    model, values = choose(validation)
    selection = dict(selected=model, validation=values)
    (folder / "single_plan.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(selection, flush=True)

    path = folder / "predictions.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != (folder / "forecast.sha256").read_text().strip():
        raise ValueError("Forecast mismatch")
    pred = pd.read_csv(path, float_precision="round_trip")
    keys = ["seed", *zju.KEY]
    expected = pd.MultiIndex.from_product([plan["seeds"], plan["heldout"], zju.CYCLES], names=keys)
    pd.testing.assert_index_equal(pd.MultiIndex.from_frame(pred[keys]), expected)
    labels = pd.read_csv(folder / "scored.csv", usecols=[*zju.KEY, "target"]).drop_duplicates()
    full = pred.merge(labels, on=zju.KEY, validate="many_to_one", how="left")
    rows = []
    for window, start in plan["windows"].items():
        matched = full[full.target.notna() & (full.cycle >= start)]
        for (seed, cell), part in matched.groupby(["seed", "cell"]):
            rows.append(dict(window=window, group=cell.split("_")[0], cell=cell, model=model,
                             seed=seed, cycles=len(part), **errors(part, model)))
    cells = pd.DataFrame(rows)
    cells.to_csv(folder / "single_cells.csv", index=False)
    by_seed = pd.concat([cells, cells.assign(group="macro")]).groupby(
        ["window", "group", "model", "seed"]).agg(
        cells=("cell", "nunique"), cycles=("cycles", "sum"),
        rmse_pp=("rmse_pp", "mean"), mape_pct=("mape_pct", "mean"))
    summary = by_seed.groupby(level=["window", "group", "model"]).median()
    summary.to_csv(folder / "single.csv")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/zju"))
    compare(parser.parse_args().out)
