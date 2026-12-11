"""Stress test a frozen charge estimator with one load profile omitted at fit time."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.xjtu_balance import observer
from experiments.xjtu_balance.experiment import OUT, estimate, prepare
from experiments.xjtu_pooled.protocol import GROUPS, Protocol, flatten, targets
from experiments.xjtu_stream.evaluate import load
from soh.metrics import pooled_scores


def transfer(protocol, cache):
    development = protocol.development
    plan = json.loads((OUT / "plan.json").read_bytes())["choice"]
    trees = json.loads((OUT / "observer_plan.json").read_bytes())["choice"]
    rule = json.loads((OUT / "shape.json").read_bytes())
    if rule["span"] != 1 or set(rule["weights"]) != {"balance", "observer", "trees"}:
        raise ValueError("This diagnostic is for the frozen shape ensemble only")
    w = rule["weights"]
    ref = load(OUT / "validation.csv.gz").join(
        load(OUT / "observer_validation.csv.gz").prediction.rename("observer"))
    reference = sum(ref[name] * (weight / 100) for name, weight in w.items())
    data = {c.cell_id: prepare(cache, c.cell_id, c.X, c.rows) for c in flatten(development)}
    derived = {name: observer.observer(x) for name, x in data.items()}
    for group in GROUPS:
        train = [cell for g in GROUPS if g != group for cell in development[g]]
        valid = development[group]
        if {c.cell_id for c in valid} & {c.cell_id for c in train}:
            raise ValueError("Cell overlap")
        inputs = np.concatenate([data[c.cell_id] for c in valid])
        query = np.concatenate([derived[c.cell_id] for c in valid])
        choices = {name: [plan[name]] for name in ("balance", "trees")}
        raw = estimate(train, data, inputs, 42, choices)
        estim = {name: raw[f"{name}_{plan[name]}"] for name in choices}
        estim["observer"] = observer.fit(train, derived, query, 42, [int(trees.split("_")[1])])[trees]
        yhat = sum(estim[name] * (weight / 100) for name, weight in w.items())
        rmse, mape = pooled_scores(targets(valid, 2.), yhat)
        base = pooled_scores(ref.target.xs(group), reference.xs(group))
        print(group, base, rmse, mape, flush=True)
        yield dict(group=group, train_cells=len(train), held_cells=len(valid), rows=len(query),
                   seen_rmse_pp=base[0], unseen_rmse_pp=rmse, seen_mape_pct=base[1], unseen_mape_pct=mape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        table = pd.DataFrame(transfer(Protocol(args.artifacts), args.cache))
        table.to_csv(OUT / "transfer.csv", index=False)
