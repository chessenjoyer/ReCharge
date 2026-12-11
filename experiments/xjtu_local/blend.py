"""Choose within-regime weights on development cells before held-out evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_local.experiment import OUT
from experiments.xjtu_online.experiment import paired_changes
from experiments.xjtu_pooled.protocol import GROUPS, KEY
from experiments.xjtu_stream.matched import BOOST, NET, LOCAL, TREE, choose, load, paired
from soh.constants import PROCESSED_RESULTS
from soh.metrics import pooled_scores, summarize
from soh.peng.protocol import locked


def weights(part):
    """Integer percentage weights summing to 100. Ties prefer less ExtraTrees."""
    y = part.target.to_numpy()[:, None]
    curve, tree, local = (part[key].to_numpy()[:, None] for key in [NET, BOOST, "prediction"])
    best = None
    for extra in range(101):
        boost = np.arange(101 - extra) / 100
        error = curve + (tree - curve) * boost + (local - curve) * (extra / 100) - y
        score = np.sqrt((error**2).mean(axis=0)) + (abs(error) / y).mean(axis=0)
        i = int(score.argmin())
        if best is None or score[i] < best[0]:
            best = score[i], i, extra
    _, cat, local = best
    return dict(curve=(100 - local - cat) / 100, catboost=cat / 100, extra=local / 100)


def select():
    matched = paired("development")
    new = load(OUT / "validation.csv.gz")
    pd.testing.assert_index_equal(matched.index, new.index)
    np.testing.assert_array_equal(matched.fold, new.fold)
    np.testing.assert_allclose(matched.target, new.target, atol=1e-9, rtol=0)
    old = choose(matched)
    plans, rows = {}, []
    for group, part in matched.join(new.prediction).groupby(level="group"):
        w = weights(part)
        plans[group] = w
        base = old[group] * part[BOOST] + (1 - old[group]) * part[NET]
        mix = w["curve"] * part[NET] + w["catboost"] * part[BOOST] + w["extra"] * part.prediction
        for model, pred in (("curve", part[NET]), ("catboost", part[BOOST]), ("extra", part.prediction),
                            ("pair", base), ("blend", mix)):
            rmse, mape = pooled_scores(part.target, pred)
            rows.append(dict(group=group, model=model, rmse_pp=rmse, mape_pct=mape))
    return plans, old, pd.DataFrame(rows)


def forecasts(plans, old):
    extra = load(OUT / "test.csv.gz")
    if set(extra.columns) != {f"prediction__s{i}" for i in range(5)}:
        raise ValueError("Held-out ExtraTrees predictions must not include labels")
    for folder, model in ((LOCAL, NET), (TREE, BOOST)):
        names = [f"{model}__s{i}" for i in range(5)]
        block = pd.read_csv(folder / "test.csv.gz", usecols=KEY + names)
        part = block.set_index(KEY, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(extra.index, part.index)
        extra = extra.join(part)
    blocks = []
    for group, part in extra.groupby(level="group"):
        w = plans[group]
        for seed in range(5):
            curve, cat, tree = [part[f"{model}__s{seed}"] for model in (NET, BOOST, "prediction")]
            pair = old[group] * cat + (1 - old[group]) * curve
            mix = w["curve"] * curve + w["catboost"] * cat + w["extra"] * tree
            values = dict(curve=curve, catboost=cat, extra=tree, pair=pair, blend=mix)
            blocks.append((group, seed, pd.DataFrame(values)))
    return blocks


def evaluate(output, plans, old):
    predictions = forecasts(plans, old)
    target = paired("test").target
    records = []
    for group, seed, table in predictions:
        truth = target.xs(group, drop_level=False)
        pd.testing.assert_index_equal(table.index, truth.index)
        for model in table:
            _, cells = summarize(table.index.get_level_values("cell"), truth, table[model])
            records.append(cells.assign(group=group, model=model, seed=seed))
    cells = pd.concat(records, ignore_index=True)
    summary = cells.groupby(["group", "model", "seed"])[["rmse_pp", "mape_pct"]].mean()
    summary = summary.groupby(["group", "model"]).median().unstack()
    summary.columns = [f"{name}_{metric}" for metric, name in summary]
    summary = summary.loc[list(GROUPS)]
    peng = pd.read_csv(PROCESSED_RESULTS / "selections/published_peng.csv").set_index("group")
    summary["peng_rmse_pp"] = peng.loc[summary.index, "rmse_pp"]
    summary.loc["macro"] = summary.mean()
    cells.to_csv(output / "cells.csv", index=False)
    summary.to_csv(output / "comparison.csv")
    intervals = []
    for reference in ("pair", "extra", "catboost", "curve"):
        pair = cells[cells.model.isin([reference, "blend"])].copy()
        pair["model"] = pair.model.map({reference: "blind", "blend": "blind_filtered"})
        intervals.append(paired_changes(pair).assign(model="blend", reference=reference))
    pd.concat(intervals).to_csv(output / "intervals.csv", index=False)
    print(summary.round(5).to_string())


def replay(stage, output):
    output.mkdir(parents=True, exist_ok=True)
    plans, old, trials = select()
    lock = output / "weights.json"
    if stage in ("all", "select"):
        locked(lock, plans)
        trials.to_csv(output / "validation_metrics.csv", index=False)
        print(trials.groupby("model")[["rmse_pp", "mape_pct"]].mean())
    if stage in ("all", "score"):
        if json.loads(lock.read_bytes()) != plans:
            raise ValueError("Weights differ from validation")
        evaluate(output, plans, old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "select", "score"), required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    replay(args.stage, args.output)
