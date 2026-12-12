"""Recompute the paired cell bootstrap for the ten-seed comparison."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METRICS = ["rmse_pp", "mape_pct"]
MODES = ["XJTU-" + name for name in ("2C", "3C", "R2.5", "R3", "RW", "satellite")]


def read_scores(path, n_cells):
    """Require one pair of predictions for every cell and seed."""
    df = pd.read_csv(path)
    keys = ["cell", "seed", "model"]
    scores = df[METRICS].to_numpy()
    if (len(df) != n_cells * 10 * 2 or df.cell.nunique() != n_cells
            or df[keys].isna().any().any() or df.duplicated(keys).any()
            or set(df.model) != {"expanded", "trees"} or set(df.seed) != set(range(10))
            or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError(f"{path}: expected complete, unique pairs of cell scores for seeds 0–9")
    return df


def block(frame):
    """Resample whole cells within one regime, retaining both methods and all seeds."""
    ordered = frame.sort_values(["cell", "seed", "model"], ascending=[True, True, False])
    values = ordered[METRICS].to_numpy().reshape(-1, 10, 2, 2)  # cell, seed, B/H, metric
    n = len(values)
    draws = np.array(list(product(range(n), repeat=n)))
    return np.median(values[draws].mean(axis=1), axis=1), values.mean(axis=0)


def contrast(values):
    return np.concatenate([values, values[..., 1:2, :] - values[..., :1, :]], axis=-2)


def assess(scope, frames):
    draws, scores = zip(*(block(frame) for frame in frames))
    bootstrap = contrast(np.asarray(list(product(*draws))).mean(axis=1))
    first, second, estimate = [
        contrast(np.median(np.array(scores)[:, seeds], axis=1).mean(axis=0))
        for seeds in (slice(5), slice(5, 10), slice(10))
    ]
    per_seed = contrast(np.mean(scores, axis=0))
    limits = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    for k, model in enumerate(["trees", "expanded", "H-B"]):
        for j, metric in enumerate(METRICS):
            values = per_seed[:, k, j]
            yield dict(
                scope=scope, metric=metric, model=model, first5=first[k, j],
                second5=second[k, j], estimate=estimate[k, j],
                low=limits[0, k, j], high=limits[1, k, j], seed_mean=values.mean(),
                seed_sd=values.std(ddof=1), seed_min=values.min(), seed_max=values.max(),
                wins=(per_seed[:, 2, j] < 0).sum(), draws=len(bootstrap),
            )


def recompute(root=ROOT):
    x = read_scores(root / "seeds_xjtu/by_cell_10.csv", 13)
    c = read_scores(root / "seeds_cs2/scores.csv", 4)
    if (set(x.group) != set(MODES) or x.group.isna().any()
            or x.groupby("cell").group.nunique().max() != 1
            or x.groupby("group").cell.nunique().loc[MODES].tolist() != [2, 3, 2, 2, 2, 2]):
        raise ValueError("Unexpected XJTU test split")
    groups = [x.loc[x.group == mode] for mode in MODES]
    cohorts = [("XJTU", groups), ("direct", groups[:3]),
               ("reconstructed", groups[3:]), ("CS2", [c])]
    result = pd.DataFrame(row for name, frames in cohorts for row in assess(name, frames))
    first = result.set_index(["scope", "metric", "model"]).first5
    names = {"macro": "XJTU", "direct": "direct", "retrospective": "reconstructed"}
    for row in pd.read_csv(root / "ablation.csv").iloc[:6].itertuples():
        for model in ["trees", "expanded"]:
            np.testing.assert_allclose(first.loc[names[row.scope], row.metric, model],
                                       getattr(row, model), rtol=0, atol=2e-8)
    np.testing.assert_allclose(
        [first.loc["CS2", metric, model] for metric in METRICS for model in ("trees", "expanded")],
        [0.57448854, 0.57364332, 0.52723668, 0.54216804], atol=2e-8, rtol=0,
    )
    return result


def verify(result):
    pd.testing.assert_frame_equal(
        result, pd.read_csv(ROOT / "intervals.csv"), check_exact=False, rtol=0, atol=2e-11
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare all fields with intervals.csv")
    parser.add_argument("--out", type=Path, help="optionally save a new CSV")
    args = parser.parse_args()
    table = recompute()
    if args.check:
        verify(table)
        print("Verified all 24 rows against paper/intervals.csv.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False, float_format="%.12g")
    print(table.loc[table.model == "H-B", ["scope", "metric", "estimate", "low", "high", "wins", "draws"]]
          .round(5).to_string(index=False))
