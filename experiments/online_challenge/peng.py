"""Refit Peng et al. Table 10 classical arms on the original XJTU training contexts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.peng.data import (article_archive, author_api, build_features, cell_rows, read_cells,
                           source_bounds, split_paths, targets, training_context)

ARMS = {"ridge": ["raw", "srl"], "gbdt": ["raw", "srl", "history"]}


def cell_predictions(author, train, test):
    bounds = source_bounds(train)
    views = ARMS["gbdt"]
    x_train = build_features(train, *bounds, views, author, age_last=False)
    x_test = build_features(test, *bounds, views, author, age_last=False)
    y = targets(train, 2.)
    for seed in range(5):
        ix, context = training_context(author, y, seed)
        for method, variants in ARMS.items():
            for view in variants:
                prediction = author.models[method](x_train[view][ix], y[ix], x_test[view], seed)
                yield seed, method, view, context, prediction


def refit(sources, output):
    path = sources / "peng_srl_soh"
    author = author_api(path)
    roster, _ = article_archive(path)
    archive = path / "results/battery/bexp56_strict_rerun.jsonl"
    original = {}
    for line in archive.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["unit"].startswith("XJTU-") and r["backbone"] in ARMS:
            original[(r["unit"], r["seed"], r["backbone"], r["view"])] = r
    rows = []
    for group, split in roster.items():
        if not group.startswith("XJTU-"):
            continue
        data = sources / "wang_pinn4soh_full/data"
        paths = split_paths(data, "XJTU", None, split, author)
        train, test = (read_cells(part, split, author) for part in paths)
        if {c.cell_id for c in train} & {c.cell_id for c in test}:
            raise ValueError("Train and evaluation overlap")
        ids, _ = cell_rows(test)
        forecasts = list(cell_predictions(author, train, test))
        y = targets(test, 2.)
        for seed, method, view, context, pred in forecasts:
            ref = original[(group, seed, method, view)]
            if ref["n_train_rows"] != context["rows"] or ref["n_test_rows"] != len(y):
                raise ValueError("Context or test sample size differs from the paper")
            for name in sorted(set(ids)):
                m = ids == name
                error = pred[m] - y[m]
                rows.append(dict(group=group, cell=name, seed=seed, model=method+"_"+view,
                                 context=context["sample_sha256"], n_train=context["rows"], n=int(m.sum()),
                                 rmse_pp=100*np.sqrt(np.mean(error**2)),
                                 mape_pct=100*np.mean(np.abs(error/y[m])),
                                 archived_pp=100*ref["per_cell"][name]))
        print(group, len(forecasts), "fits", flush=True)
    table = pd.DataFrame(rows)
    if len(table) != 325 or table.duplicated(["cell", "model", "seed"]).any():
        raise ValueError("Missing or repeated combination")
    output.mkdir(exist_ok=True, parents=True)
    table.to_csv(output/"peng_cells.csv", index=False)
    metrics = ["rmse_pp", "mape_pct", "archived_pp"]
    seeds = table.groupby(["group", "model", "seed"])[metrics].mean()
    agg = seeds.groupby(level=["group", "model"]).median()
    agg.to_csv(output/"peng_summary.csv")
    print(agg.groupby(level="model").mean())
    print("Maximum cell RMSE difference, pp", (table.rmse_pp-table.archived_pp).abs().max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/peng_refit"))
    args = parser.parse_args()
    with threadpool_limits(2):
        refit(args.sources.resolve(), args.out)
