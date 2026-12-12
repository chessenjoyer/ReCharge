"""Only after both predictions are fixed, derive the following discharge label."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.long_holdout.fit import read
from experiments.long_holdout.signals import KEY
from soh.online.selection import metrics
from .fit import hashes
from .signals import raw_table, references
from .source import PLAN, ROOT, TEST, digest

MODELS = ["balance_240", "direct_catboost", "q", "anchor"]


def check(folder, data=None):
    seal = json.loads((folder / "seal.json").read_bytes())
    for name in ("plan.json", "predictions.csv.gz"):
        if digest(folder / name) != seal[name]:
            raise ValueError(f"{name} changed")
    saved = json.loads((folder / "plan.json").read_bytes())
    if saved["plan"] != PLAN or hashes() != saved["code"]:
        raise ValueError("Primary protocol changed")
    alt = json.loads((folder / "gap_seal.json").read_bytes())
    for name in ("sensitivity.json", "gap.py", "refit_gap.py"):
        body = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(body).hexdigest() != alt[name]:
            raise ValueError("Sensitivity code changed")
    if alt["pred"] != digest(folder / "capped.csv.gz"):
        raise ValueError("Alternate predictions changed")
    if data is not None and (saved["query"] != digest(data / "test.csv.gz") or
                             alt["query"] != digest(data / "test_capped.csv.gz")):
        raise ValueError("Query features changed")
    a = pd.read_csv(folder / "predictions.csv.gz", float_precision="round_trip")
    b = pd.read_csv(folder / "capped.csv.gz", float_precision="round_trip")
    pd.testing.assert_frame_equal(a[KEY + ["seed"]], b[KEY + ["seed"]])
    for cell in TEST:
        group = a[a.cell == cell]
        if set(group.seed) != set(PLAN["seeds"]):
            raise ValueError("Missing seed")
        first = group[group.seed == 0].row.to_numpy()
        if len(np.unique(first)) != len(first):
            raise ValueError("Duplicate rows")
        for _, seed in group.groupby("seed"):
            np.testing.assert_array_equal(seed.row, first)
    for model in MODELS:
        np.testing.assert_allclose(a.loc[a.cell == "CX2_8", model],
                                   b.loc[b.cell == "CX2_8", model], atol=1e-7, rtol=0.)
    return a, b


def coverage(data, primary, labels):
    rows = []
    for cell in TEST:
        raw = raw_table(data, cell)
        all_rows = primary.loc[(primary.cell == cell) & (primary.seed == 0), "row"]
        size = raw.loc[raw.step == 7].groupby("row").size().reindex(all_rows, fill_value=0)
        valid = labels.loc[cell]
        rows.append(dict(cell=cell, predicted=len(all_rows), no_discharge=int((size == 0).sum()),
                         one_sample=int((size == 1).sum()), missing_completion=int((size >= 2).sum()-len(valid)),
                         scored=len(valid)))
    return pd.DataFrame(rows)


def scores(a, b, y):
    if set(y.index.get_level_values("cell")) != set(TEST) or not np.isfinite(y.target).all() or (y.target <= 0).any():
        raise ValueError("Invalid labels. Do not filter by capacity.")
    records = []
    for mode, table in (("primary", a), ("capped", b)):
        paired = table.join(y, on=KEY, how="inner", validate="many_to_one")
        if len(paired) != len(y)*len(PLAN["seeds"]):
            raise ValueError("Missing predictions")
        for (cell, seed), part in paired.groupby(["cell", "seed"]):
            for phase in ["all", *part.phase.unique()]:
                z = part if phase == "all" else part[part.phase == phase]
                for model in MODELS:
                    err = z[model].to_numpy() - z.target.to_numpy()
                    vals = metrics(err, z.target.to_numpy(), z.cell.to_numpy())
                    records.append(dict(mode=mode, cell=cell, seed=seed, phase=phase, model=model,
                                        count=len(err), **vals))
    detail = pd.DataFrame(records)
    mean = detail[detail.phase == "all"].groupby(["mode", "model", "seed"]).agg(
        count=("count", "sum"), rmse_pp=("rmse_pp", "mean"), mape_pct=("mape_pct", "mean"))
    combined = pd.concat([detail, mean.reset_index().assign(cell="macro", phase="all")])
    summary = combined.groupby(["mode", "cell", "phase", "model"])[["count", "rmse_pp", "mape_pct"]].median()
    return detail, summary


def evaluate(folder, data=None):
    a, b = check(folder, data)
    if data is not None:
        y = references(data)
        coverage(data, a, y).to_csv(folder / "coverage.csv", index=False)
        y[["target"]].to_csv(folder / "test_targets.csv.gz")
        y[["phase"]].to_csv(folder / "phase.csv.gz")
    else:
        y = read(folder / "test_targets.csv.gz").join(read(folder / "phase.csv.gz"))
    return scores(a, b, y)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "results")
    cli.add_argument("--data", type=Path)
    args = cli.parse_args()
    detail, summary = evaluate(args.out, args.data)
    if args.data:
        detail.to_csv(args.out / "by_seed.csv", index=False)
        summary.to_csv(args.out / "summary.csv")
    else:
        pd.testing.assert_frame_equal(pd.read_csv(args.out / "summary.csv"), summary.reset_index(),
                                      atol=1e-9, rtol=0)
    print(summary.round(5).to_string())
