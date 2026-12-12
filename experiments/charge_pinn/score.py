"""Verify development selections first, then evaluate the frozen test predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_frontier import run_charge as ref
from soh.online.selection import metrics
from .run import CHECKPOINTS


def verify(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    # Restore the training dtype from the shortest decimal float32 representation in CSV.
    oof = ref.load_table(folder / "validation.csv.gz").astype(np.float32)
    dev = ref.load_table(ref.REFERENCE / "validation.csv.gz")
    pd.testing.assert_index_equal(dev.index.sort_values(), oof.index.sort_values())
    y = dev.loc[oof.index, "target"].to_numpy()
    ids = oof.index.get_level_values("cell")
    if set(ids) != set(ref.FOLDS) or set(ids).intersection(ref.TEST):
        raise ValueError("Unexpected validation cells")
    if list(oof) != list(map(str, CHECKPOINTS)) or not np.isfinite(oof.to_numpy()).all():
        raise ValueError("Invalid checkpoints")
    curve = {int(k): metrics(oof[k].to_numpy()-y, y, ids) for k in oof}
    epoch = min(curve, key=lambda e: curve[e]["rmse_pp"])
    if plan["validation"]["epoch"] != epoch or plan["seeds"] not in [[0], list(ref.SEEDS)]:
        raise ValueError("Validation selection or seeds changed")
    for metric, value in curve[epoch].items():
        np.testing.assert_allclose(value, plan["validation"][metric], atol=1e-10, rtol=0)
    return plan


def score(folder, *, check=False):
    plan = verify(folder)
    forecasts = {s: ref.load_table(folder / f"pred_{s}.csv.gz") for s in plan["seeds"]}
    labels = ref.load_table(ref.TEST_LABELS)
    if set(labels.index.get_level_values("cell")) != set(ref.TEST):
        raise ValueError("Unexpected test cells")
    if not np.isfinite(labels.target).all() or (labels.target <= 0).any():
        raise ValueError("Invalid target")
    cells = []
    for seed, table in forecasts.items():
        pd.testing.assert_index_equal(labels.index.sort_values(), table.index.sort_values())
        if list(table) != ["pred"] or not np.isfinite(table.pred).all():
            raise ValueError("Invalid predictions")
        for cell, rows in table.groupby(level="cell"):
            truth = labels.loc[rows.index]
            group = truth.group.unique().item()
            y = truth.target.to_numpy()
            errors = metrics(rows.pred.to_numpy()-y, y, np.repeat(cell, len(y)))
            cells.append(dict(seed=seed, group=group, cell=cell, rows=len(y), **errors))
    data = pd.DataFrame(cells)
    runs = data.groupby(["group", "seed"])[["rmse_pp", "mape_pct"]].mean()
    result = runs.groupby(level="group").median().loc[list(ref.ROSTER)]
    result.loc["macro"] = result.mean()
    tables = {"cells.csv": data, "seeds.csv": runs.reset_index(), "summary.csv": result.reset_index()}
    for name, table in tables.items():
        if check:
            pd.testing.assert_frame_equal(
                table, pd.read_csv(folder / name), check_exact=False, atol=1e-10, rtol=0
            )
        else:
            table.to_csv(folder / name, index=False)
    print(folder.name, plan["validation"], plan["seeds"])
    print(result.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--check", action="store_true", help="Compare the release without overwriting it")
    args = parser.parse_args()
    for path in args.folders:
        score(path, check=args.check)
