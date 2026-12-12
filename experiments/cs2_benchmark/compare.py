"""Choose on inner folds. Open each outer score only after its recipe is fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.online.selection import combine, metrics, select
from .design import (CELLS, COMPONENTS, PHYSICS, ROOT, SEEDS, SEQUENCE, digest,
                     inputs, outer, read_labels)
from .forecasts import CONTROLS, NEURAL, development, external, read, release_hashes, verify
from .diagnostics import gap_stats, pooled_gaps
from .prepare import verify_tables


FROZEN = {"balance_rmse": .52, "cyclic_rmse": .17, "zhang130": .31}
POOLS = {
    "recharge": COMPONENTS,
    "recharge_pairs": tuple("pair_" + n for n in COMPONENTS),
    "expanded": COMPONENTS + SEQUENCE,
    "expanded_with_pair_nets": COMPONENTS + SEQUENCE + PHYSICS,
}
METRICS = ["rmse_pp", "mape_pct"]
SINGLES = (*CONTROLS, *COMPONENTS[:2], "balance_selected", *NEURAL)
MODELS = (*SINGLES, "balance_240", "best_single", "xjtu_fixed", *POOLS)


def errors(prediction, y):
    if not prediction.index.equals(y.index):
        raise ValueError("Reference and prediction order differ")
    return metrics((prediction-y).to_numpy(), y.to_numpy(), y.index.get_level_values("cell"))


def choose(held, valid, y):
    if set(y.index.get_level_values("cell")) != set(outer(held)) or not valid.index.equals(y.index):
        raise ValueError("Wrong validation rows")
    weights = {"xjtu_fixed": FROZEN}
    for model, pool in POOLS.items():
        candidates = valid.loc[:, list(pool)]
        if model == "recharge_pairs":
            candidates = candidates.rename(columns=lambda c: c.removeprefix("pair_"))
        result = select(candidates, y.to_numpy())
        prefix = "pair_" if model == "recharge_pairs" else ""
        weights[model] = {prefix + k: v for k, v in result["weights"].items()}
        if model == "recharge":
            weights["balance_selected"] = {result["network"]: 1.}
    single = valid.assign(balance_selected=combine(valid, weights["balance_selected"]))
    best = min(SINGLES, key=lambda k: errors(single[k], y)["rmse_pp"])
    weights["best_single"] = weights["balance_selected"] if best == "balance_selected" else {best: 1.}
    return weights


def apply(frame, weights):
    preds = frame.assign(**{k: combine(frame, w) for k, w in weights.items()})
    return preds.loc[:, list(MODELS)]


def score(frame, y, **tags):
    return [dict(**tags, model=name, rows=len(y), **errors(frame[name], y)) for name in MODELS]


def lock(fits, data):
    plans, validation = {}, []
    for held in CELLS:
        y = read_labels(data / "calce_y.csv", outer(held))
        frame, epochs = development(fits, held, y)
        weights = choose(held, frame, y)
        plans[held] = dict(epochs=epochs, weights=weights)
        validation.extend(score(apply(frame, weights), y, held=held))
    return plans, pd.DataFrame(validation)


def test(fits, data, plans):
    records, tails, gaps = [], [], []
    labels = data / "calce_y.csv"
    for held in CELLS:
        forecasts = apply(external(fits, held), plans[held]["weights"])
        y = read_labels(labels, [held])
        for seed in SEEDS:
            pred = forecasts.xs(seed, level="seed").loc[y.index]
            records.extend(score(pred, y, held=held, seed=seed))
            gaps.append(dict(held=held, seed=seed, **gap_stats(pred.expanded, y)))
            err = 100*(pred.expanded - y)
            worst = err.abs().idxmax()
            tails.append(dict(held=held, seed=seed, rows=len(y), bias_pp=err.mean(),
                              mae_pp=err.abs().mean(), p95_abs_pp=err.abs().quantile(.95),
                              largest_abs_pp=abs(err.at[worst]), original_row=worst[1],
                              share_squared_error=err.at[worst]**2 / err.pow(2).sum()))
    return pd.DataFrame(records), pd.DataFrame(tails), pd.DataFrame(gaps)


def aggregate(validation, scores):
    for frame, keys, count in [(validation, ["held", "model"], 4),
                               (scores, ["held", "model", "seed"], 20)]:
        if (len(frame) != count*len(MODELS) or frame.duplicated(keys).any()
                or set(frame.held) != set(CELLS) or set(frame.model) != set(MODELS)
                or not np.isfinite(frame[METRICS]).all().all() or (frame[METRICS] < 0).any().any()):
            raise ValueError("Incomplete score table")
    if set(scores.seed) != set(SEEDS) or not scores.groupby(["model", "seed"]).rows.sum().eq(3911).all():
        raise ValueError("Incorrect test coverage")
    by_seed = scores.groupby(["model", "seed"])[METRICS].mean().reset_index()
    by_cell = scores.groupby(["model", "held"])[METRICS].median().reset_index()
    dev = validation.groupby("model")[METRICS].mean().add_prefix("validation_")
    result = by_seed.groupby("model")[METRICS].median().add_prefix("test_")
    summary = dev.join(result).loc[list(MODELS)].reset_index()
    return dict(by_seed=by_seed, by_cell=by_cell, summary=summary)


def compare(folder, tables, write):
    for name, table in tables.items():
        path = folder / (name + ".csv")
        if write:
            table.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
        pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False,
                                      check_exact=False, rtol=1e-9, atol=1e-10)


def run(fits, folder, data=None, write=False):
    if write and data is None:
        raise ValueError("Provide CALCE inputs to write results")
    signals, labels, features = verify(fits)
    if data is not None:
        verify_tables(data)
        if digest(data / "calce_x.csv.gz") != signals:
            print("Gzip bytes differ. Verified the full uncompressed CSV against the fixed digest.")
        if digest(data / "calce_y.csv") != labels or list(inputs(data / "calce_x.csv.gz")) != features:
            raise ValueError("Wrong CALCE inputs")
        plans, valid = lock(fits, data)
        path = folder / "choices.json"
        if write:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(plans, indent=2) + "\n", encoding="utf-8")
        if read(path) != plans:
            raise ValueError("Saved choices disagree with inner validation")
        scores, tails, gaps = test(fits, data, plans)
        compare(folder, dict(validation=valid, scores=scores, tails=tails, gaps=gaps), write)
        print("Replayed epochs, weights and errors from predictions and source labels.")
    else:
        valid = pd.read_csv(folder / "validation.csv")
        scores = pd.read_csv(folder / "scores.csv")
        print("Verified fit digests. Recalculating aggregates from saved cell scores only.")
    tables = aggregate(valid, scores)
    tables["gap_totals"] = pooled_gaps(pd.read_csv(folder / "gaps.csv"), scores)
    compare(folder, tables, write)
    manifest = folder / "manifest.json"
    hashes = release_hashes(fits, folder)
    if write:
        manifest.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    if read(manifest) != hashes:
        raise ValueError("Mismatch in model code, prediction files or result tables")
    print(tables["summary"].round(5).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fits", type=Path, default=ROOT / "fits")
    cli.add_argument("--out", type=Path, default=ROOT / "results")
    cli.add_argument("--data", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(2):
        run(args.fits, args.out, args.data, args.write)
