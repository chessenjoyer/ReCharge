"""Report validation outliers without modifying, censoring or reselecting any labels."""
import argparse
from pathlib import Path

import pandas as pd

from .fit import read
from .lock import locked
from .score import read_predictions
from .source import ROOT
from soh.online.selection import combine


def summarize(folder):
    config = locked(folder)
    table = read(folder / "validation.csv.gz")
    table["blend"] = combine(table, config["weights"])
    table["blend_mae"] = combine(table, config["sensitivity"]["weights"])
    rows = []
    for cell, part in table.groupby(level="cell"):
        for method in ("blend", "blend_mae", "direct_catboost"):
            sq = (100 * (part[method] - part.target))**2
            top = sq.idxmax()
            rows.append(dict(cell=cell, rows=len(part), method=method, rmse_pp=sq.mean()**.5,
                             max_sse_share_pct=100*sq.max()/sq.sum(), row=top[1],
                             target_pct=100*part.target.at[top], predicted_pct=100*part[method].at[top],
                             charged_pct=100*part.q.at[top]))
    return pd.DataFrame(rows)


def blocks(folder):
    """Descriptive post hoc slices. Never called by the training and selection code."""
    plan = locked(folder)
    test = read_predictions(folder)
    test["blend"] = combine(test, plan["weights"])
    data = test.join(read(folder / "test_targets.csv.gz"), on=["cell", "row"], how="inner")
    data["start"] = 1 + ((data.order - 1) // 500) * 500
    for model in ("blend", "direct_catboost"):
        data[model] = (100 * (data[model] - data.target))**2
    seeds = data.groupby(["cell", "start", "seed"]).agg(
        rows=("target", "size"), end=("order", "max"), target=("target", "mean"),
        network_rmse_pp=("blend", "mean"), catboost_rmse_pp=("direct_catboost", "mean"))
    seeds["target"] *= 100
    for col in ("network_rmse_pp", "catboost_rmse_pp"):
        seeds[col] = seeds[col]**.5
    return seeds.groupby(level=["cell", "start"]).median()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "results")
    folder = cli.parse_args().out
    summary = summarize(folder)
    print(summary.round(4).to_string(index=False))
    summary.to_csv(folder / "validation_cells.csv", index=False)
    blocks(folder).to_csv(folder / "blocks.csv")
