"""Descriptive sensitivity of the frozen comparisons. No fitting or selection."""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
METRICS = ["rmse_pp", "mape_pct"]


def summarize(root=HERE):
    cells = pd.read_csv(root / "results/by_cell.csv")
    pairs = cells[cells.model.isin(["liu", "recharge_pairs"])]
    if pairs.duplicated(["cell", "model", "seed"]).any() or len(pairs) != 13 * 2 * 5:
        raise ValueError("Incomplete paired comparison")
    by_seed = pairs.groupby(["group", "seed", "model"])[METRICS].mean().unstack()
    if by_seed.isna().any().any() or len(by_seed) != 6 * 5:
        raise ValueError("Both models must cover every group and seed")
    group = by_seed.groupby(level="group").median()
    peng = pd.read_csv(root / "peng_results/paper_winners.csv", index_col="group")
    pd.testing.assert_index_equal(group.index, peng.sort_index().index)

    rows = []

    def record(reference, omitted, seed, candidate, baseline):
        row = dict(reference=reference, omitted=omitted, seed=seed)
        for key, a, b in zip(METRICS, candidate, baseline, strict=True):
            row["recharge_" + key] = a
            row["reference_" + key] = b
            row["reduction_pct_" + key] = 100 * (1 - a / b)
        rows.append(row)

    for skip in [None, *group.index]:
        ids = group.index if skip is None else group.index.drop(skip)
        avg = group.loc[ids].mean().unstack()
        record("PIKAN_opt", skip, None, avg.loc[METRICS, "recharge_pairs"], avg.loc[METRICS, "liu"])
        author = peng.loc[ids].mean(numeric_only=True)
        record("Peng_refit", skip, None, author[["filtered_pp", "filtered_pct"]],
               author[["refit_pp", "refit_pct"]])
    for seed, sample in by_seed.groupby(level="seed"):
        avg = sample.mean().unstack()
        record("PIKAN_opt", None, seed, avg.loc[METRICS, "recharge_pairs"], avg.loc[METRICS, "liu"])
    return pd.DataFrame(rows).astype({"seed": "Int64"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/paired_check/sensitivity.csv"))
    path = parser.parse_args().out
    path.parent.mkdir(parents=True, exist_ok=True)
    table = summarize()
    table.to_csv(path, index=False)
    print(table.round(5).to_string(index=False))
