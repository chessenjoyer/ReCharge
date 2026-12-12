"""Shared scoring and paired uncertainty for the six XJTU regimes."""

import numpy as np
import pandas as pd

from soh.constants import PROCESSED_RESULTS

GROUPS = ("XJTU-2C", "XJTU-3C", "XJTU-R2.5", "XJTU-R3", "XJTU-RW", "XJTU-satellite")
SEEDS = tuple(range(5))
METRICS = ["rmse_pp", "mape_pct"]


def smooth(series, span, lag):
    """Use only the current estimate and earlier observations from this cell."""
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError("Cycles must be strictly ordered within each cell")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("Invalid input to causal smoother")
    if span == 1:
        return series

    def ema(x):
        return x.groupby(level=["group", "cell"], sort=False).transform(
            lambda part: part.ewm(span=span, adjust=False).mean()
        )

    level = ema(series)
    return level + lag * (level - ema(level))


def regime_scores(cells, *, include_peng=True):
    """Mean over cells, median over the five seeds, then equal weight per regime."""
    key = ["group", "cell", "model", "seed"]
    blocks = cells.groupby(["group", "cell"])
    expected = len(SEEDS) * cells.model.nunique()
    if (cells[key].isna().any().any() or cells.duplicated(key).any()
            or set(cells.group) != set(GROUPS) or set(cells.seed) != set(SEEDS)
            or (blocks.size() != expected).any() or (blocks.rows.nunique() != 1).any()):
        raise ValueError("Every model and seed must cover the same cells and cycle counts")
    if not np.isfinite(cells[METRICS]).all().all():
        raise ValueError("Non-finite XJTU cell scores")

    runs = cells.groupby(["group", "model", "seed"])[METRICS].mean()
    summary = runs.groupby(["group", "model"]).median().unstack()
    summary.columns = [f"{model}_{metric}" for metric, model in summary]
    summary = summary.loc[list(GROUPS)]
    if include_peng:
        published = pd.read_csv(PROCESSED_RESULTS / "selections/published_peng.csv", index_col="group")
        summary["peng_rmse_pp"] = published.loc[summary.index, "rmse_pp"]
    summary.loc["macro"] = summary.mean()
    return summary


def paired_changes(cells, draws=10000, seed=42, *, reference="blind", model="blind_filtered"):
    """Resample whole cells within each regime and retain the five paired runs."""
    rng = np.random.default_rng(seed)
    pair = cells[cells.model.isin([reference, model])]
    pair = pair.set_index(["group", "cell", "seed", "model"], verify_integrity=True)
    changes = []
    for group in GROUPS:
        data = pair.xs(group, level="group")
        names = data.index.unique("cell")
        order = pd.MultiIndex.from_product([names, SEEDS, [reference, model]])
        values = data.reindex(order)[METRICS].to_numpy().reshape(len(names), len(SEEDS), 2, 2)
        if len(data) != len(order) or not np.isfinite(values).all():
            raise ValueError(f"{group}: invalid cell pairs")
        ids = rng.integers(len(names), size=(draws, len(names)))
        # Row zero is the observed estimate using every battery exactly once.
        ids = np.vstack([np.arange(len(names)), ids])
        medians = np.median(values[ids].mean(axis=1), axis=1)
        changes.append(medians[:, 1] - medians[:, 0])
    delta = np.mean(changes, axis=0)
    lower, upper = np.quantile(delta[1:], [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(metric=METRICS, delta=delta[0], lower=lower, upper=upper))


def paired_intervals(cells, comparisons):
    rows = []
    for model, reference in comparisons:
        delta = paired_changes(cells, reference=reference, model=model)
        rows.append(delta.assign(model=model, reference=reference))
    return pd.concat(rows, ignore_index=True)
