"""Choose two independent, regime-blind ensembles before opening test predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_online.experiment import _check_roster, paired_changes, smooth
from experiments.xjtu_stream.evaluate import BOOST, ERRORS, GROUPS, ROOT, load
from soh.metrics import summarize
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
KERNEL = ROOT.parent / "xjtu_kernel/results"
BOOST_BLIND = ROOT.parent / "xjtu_blind_boost/results"
# Each set has at most five trained members, including individual initializations.
SETS = {
    "wang16": [("stream", "kernel"), ("stream", "boost"), ("kernel", "boost")],
    "trace": [("balance", "trees", "krr"), ("direct", "trees", "krr"), ("counted", "trees", "krr")],
}
SPANS = (1, 3, 7, 15)


def predictions(validation):
    suffix = "validation.csv.gz" if validation else "test.csv.gz"
    stream = load(ROOT / "results" / ("blind_" + suffix if validation else "predictions.csv.gz"))
    if validation:
        _check_roster(stream, "development")
        df = stream.rename(columns={"prediction": "stream"}).copy()
    else:
        df = stream.filter(regex=r"^blind__").rename(columns=lambda c: c.replace("blind__", "stream__"))
    for folder, name, model in ((KERNEL, suffix, "kernel"), (BOOST_BLIND, suffix, "boost"),
                                (OUT, suffix, None), (OUT, "krr_" + suffix, "krr"),
                                (OUT, "observer_" + suffix, "observer")):
        data = load(folder / name)
        pd.testing.assert_index_equal(df.index, data.index)
        if validation:
            np.testing.assert_array_equal(df.fold, data.pop("fold"))
            np.testing.assert_allclose(df.target, data.pop("target"), rtol=0, atol=1e-9)
        elif {"target", "fold", "capacity"}.intersection(data.columns):
            raise ValueError("Held-out estimates must be independent of labels")
        if model:
            data = data.rename(columns=lambda c: c.replace("prediction", model))
        df = df.join(data, validate="one_to_one")
    return df


def simplex(size):
    if size == 2:
        return np.array([(i, 100 - i) for i in range(101)])
    if size == 3:
        return np.array([(i, j, 100 - i - j) for i in range(101) for j in range(101 - i)])
    raise ValueError("Unsupported ensemble size")


def optimize(target, candidates, names):
    grid = simplex(len(names))
    scores = np.zeros((len(grid), 2))
    for group in GROUPS:
        y = target.xs(group).to_numpy()[:, None]
        errors = candidates.xs(group)[list(names)].to_numpy() - y
        for start in range(0, len(grid), 256):
            section = slice(start, start + 256)
            delta = errors @ grid[section].T
            scores[section, 0] += np.sqrt(np.mean(delta**2, axis=0))
            scores[section, 1] += np.mean(np.abs(delta) / y, axis=0)
    scores /= len(GROUPS)
    i = scores.sum(axis=1).argmin()
    weights = {k: int(w) for k, w in zip(names, grid[i], strict=True) if w}
    return weights, scores[i]


def select(df):
    trials, plan = [], {}
    for span in SPANS:
        table = df.drop(columns=["target", "fold"]).apply(lambda x: smooth(x, span, 0))
        for scenario, sets in SETS.items():
            for names in sets:
                weights, (rmse, mape) = optimize(df.target, table, names)
                trials.append(dict(scenario=scenario, span=span, weights=json.dumps(weights, sort_keys=True),
                                   rmse_pp=rmse, mape_pct=mape, criterion=rmse + mape))
    for names in (("balance", "observer", "krr"), ("balance", "observer", "trees"),
                  ("observer", "trees", "krr")):
        weights, (rmse, mape) = optimize(df.target, df, names)
        trials.append(dict(scenario="shape", span=1, weights=json.dumps(weights, sort_keys=True),
                           rmse_pp=rmse, mape_pct=mape, criterion=rmse + mape))
    trials = pd.DataFrame(trials)
    for scenario, frame in trials.groupby("scenario"):
        best = frame.loc[frame.criterion.idxmin()]
        plan[scenario] = dict(span=int(best.span), weights=json.loads(best.weights))
    return plan, trials


def apply_plan(frame, plan):
    output = {}
    for seed in range(5):
        suffix = f"__s{seed}"
        base = {name: frame[name + suffix] for name in
                ("stream", "kernel", "boost", "counted", "balance", "direct", "trees", "krr", "observer")}
        base["stream"] = smooth(base["stream"], 3, 0)
        for group, rule in plan.items():
            blend = sum(frame[name + suffix] * (w / 100) for name, w in rule["weights"].items())
            base[group] = smooth(blend, rule["span"], 0)
        output[seed] = pd.DataFrame(base)
    return output


def evaluate(output, plan):
    estimates = predictions(False)
    forecasts = apply_plan(estimates, plan)
    # First access to held-out labels, after all forecasts for all seeds.
    reference = load(BOOST / "test.csv.gz")
    _check_roster(reference, "test")
    pd.testing.assert_index_equal(estimates.index, reference.index)
    records, slices = [], []
    for seed, table in forecasts.items():
        present = estimates.trace_available.astype(bool)
        for label, mask in (("under_1.5_Ah", present & (table.counted < .75)),
                            ("at_least_1.5_Ah", present & (table.counted >= .75)), ("missing", ~present)):
            if mask.any():
                errors = table[mask].sub(reference.target[mask], axis=0).abs()
                for name, mae in errors.mean().items():
                    slices.append(dict(model=name, seed=seed, charge=label, rows=len(errors),
                                       cells=errors.index.get_level_values("cell").nunique(), mae_pp=100 * mae))
        for group, rows in table.groupby(level="group"):
            y = reference.target.loc[rows.index]
            for name in table.columns:
                _, cells = summarize(rows.index.get_level_values("cell"), y, rows[name])
                records.append(cells.assign(group=group, model=name, seed=seed))
    cells = pd.concat(records, ignore_index=True)
    by_seed = cells.groupby(["group", "model", "seed"])[ERRORS].mean()
    summary = by_seed.groupby(["group", "model"]).median().unstack()
    summary.columns = [f"{name}_{metric}" for metric, name in summary]
    summary = summary.loc[list(GROUPS)]
    summary["peng_rmse_pp"] = pd.read_csv(ROOT / "results/comparison.csv", index_col=0).peng_rmse_pp
    summary.loc["macro"] = summary.mean()
    cells.to_csv(output / "cells.csv", index=False)
    summary.to_csv(output / "comparison.csv")
    pd.DataFrame(slices).groupby(["charge", "rows", "cells", "model"]).mae_pp.median().unstack().to_csv(
        output / "charge_amount.csv")
    intervals = []
    for name, baseline in (("wang16", "stream"), ("trace", "stream"), ("trace", "trees"),
                           ("balance", "direct"), ("trace", "wang16"), ("shape", "trace"),
                           ("shape", "wang16"), ("shape", "trees")):
        data = cells[cells.model.isin([baseline, name])].copy()
        data["model"] = data.model.map({baseline: "blind", name: "blind_filtered"})
        intervals.append(paired_changes(data).assign(model=name, reference=baseline))
    pd.concat(intervals).to_csv(output / "intervals.csv", index=False)
    print("Charge traces available:", int(estimates.trace_available.sum()), "/", len(estimates))
    print(summary.filter(regex="^(wang16|stream|trace|shape|peng)_").round(5).to_string())


def replay(stage, output):
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        plan, trials = select(predictions(True))
    lock = output / "weights.json"
    shape_lock = output / "shape.json"
    shape = plan.pop("shape")
    if stage in ("all", "select"):
        locked(lock, plan)
        locked(shape_lock, shape)
        trials.to_csv(output / "validation_grid.csv", index=False)
        print(trials.loc[trials.groupby("scenario").criterion.idxmin()].to_string(index=False), flush=True)
    if stage in ("all", "score"):
        if json.loads(lock.read_bytes()) != plan or json.loads(shape_lock.read_bytes()) != shape:
            raise ValueError("The weights do not match validation")
        evaluate(output, {**plan, "shape": shape})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "select", "score"), required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    replay(options.stage, options.output)
