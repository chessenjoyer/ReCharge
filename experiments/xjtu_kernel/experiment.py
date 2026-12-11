"""Select additive kernels on held-out development cells before test inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import Protocol, KEY, GROUPS, flatten
from experiments.xjtu_kernel.model import features, predict
from soh.peng.data import targets
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
GZIP = {"method": "gzip", "mtime": 0}
COLUMNS = ["voltage mean", "voltage std", "voltage kurtosis", "voltage skewness",
           "CC Q", "CC charge time", "voltage slope", "voltage entropy",
           "current mean", "current std", "current kurtosis", "current skewness",
           "CV Q", "CV charge time", "current slope", "current entropy"]


def support(cells, arrays):
    x = np.concatenate([arrays[c.cell_id] for c in cells])
    y = targets(cells, 2.)
    starts = np.cumsum([0] + [len(c.X) for c in cells])
    idx = np.concatenate([np.linspace(a, b - 1, min(32, b - a), dtype=int)
                          for a, b in zip(starts[:-1], starts[1:], strict=True)])
    return x[idx], y[idx]


def select(protocol, output):
    cells = flatten(protocol.development)
    table = protocol.rows(cells).assign(target=targets(cells, 2.))
    table["fold"] = table.cell.map(protocol.fold_of)
    preds, recipes = {}, {}
    for span in (5, 15, 31):
        arrays = {c.cell_id: features(c.rows, c.X, span) for c in cells}
        for fold in range(3):
            source, valid = map(flatten, protocol.split(fold))
            if {c.cell_id for c in source} & {c.cell_id for c in valid}:
                raise ValueError("Overlapping folds")
            mask = table.fold.to_numpy() == fold
            np.testing.assert_array_equal(table.loc[mask, "cell"], protocol.rows(valid).cell)
            train, y = support(source, arrays)
            query = np.concatenate([arrays[c.cell_id] for c in valid])
            for view in ("median", "log"):
                for width, penalty, score in predict(train, y, query, view, (.3, 1., 3.), (.003, .01, .1)):
                    name = f"{span}_{view}_{width}_{penalty}"
                    recipes[name] = dict(span=span, view=view, width=width, penalty=penalty)
                    preds.setdefault(name, np.full(len(table), np.nan))[mask] = score
            print("span", span, "fold", fold, flush=True)
    y = table.target.to_numpy()[:, None]
    error = np.column_stack(list(preds.values())) - y
    if not np.isfinite(error).all():
        raise ValueError("Missing validation predictions")
    metrics = []
    for group in GROUPS:
        mask = table.group == group
        metrics.append([np.sqrt((error[mask] ** 2).mean(axis=0)), (abs(error[mask]) / y[mask]).mean(axis=0)])
    rmse, mape = 100 * np.mean(metrics, axis=0)
    trials = pd.DataFrame(recipes).T.assign(rmse_pp=rmse, mape_pct=mape, criterion=rmse + mape)
    best = trials.criterion.idxmin()
    print(trials.sort_values("criterion").head(12))
    locked(output / "selection.json", dict(roster=protocol.manifest(), parameters=recipes[best]))
    trials.to_csv(output / "trials.csv", index=False)
    table["prediction"] = preds[best]
    table.set_index(KEY, verify_integrity=True).sort_index().to_csv(output / "validation.csv.gz", compression=GZIP)


def locked_parameters(protocol, output):
    settings = json.loads((output / "selection.json").read_bytes())
    if protocol.manifest() != settings["roster"]:
        raise ValueError("Battery roster differs from development")
    trials = pd.read_csv(output / "trials.csv")
    winner = trials.loc[(trials.rmse_pp + trials.mape_pct).idxmin()]
    choice = dict(span=int(winner.span), view=winner["view"],
                  width=float(winner.width), penalty=float(winner.penalty))
    if choice != settings["parameters"]:
        raise ValueError("Parameters differ from validation")
    return choice


def score(protocol, output):
    params = locked_parameters(protocol, output)
    cells = flatten(protocol.development)
    arrays = {c.cell_id: features(c.rows, c.X, params["span"]) for c in cells}
    train, y = support(cells, arrays)
    blocks, keys = [], []
    for group in GROUPS:
        for path in protocol.heldout[group]:
            x = pd.read_csv(path, usecols=COLUMNS)[COLUMNS].to_numpy(dtype=float)
            rows = np.flatnonzero(np.isfinite(x).all(axis=1))
            blocks.append(features(rows, x[rows], params["span"]))
            keys.extend((group, path.stem, row) for row in rows)
    _, _, pred = next(predict(train, y, np.vstack(blocks), params["view"],
                              [params["width"]], [params["penalty"]]))
    table = pd.DataFrame(keys, columns=KEY).set_index(KEY, verify_integrity=True)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite test predictions")
    # Deterministic fit. The five identical columns align with ensemble run IDs.
    for seed in range(5):
        table[f"prediction__s{seed}"] = pred
    table.sort_index().to_csv(output / "test.csv.gz", compression=GZIP)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=3):
        data = Protocol(args.artifacts)
        if list(data.api.data.FEATURE_COLS) != COLUMNS:
            raise ValueError("Signal order changed")
        (select if args.stage == "select" else score)(data, args.output)
