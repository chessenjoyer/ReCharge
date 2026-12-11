"""Transfer a regime-specific capacity curve across cells with causal CatBoost corrections."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol, flatten
from soh.metrics import pooled_scores
from soh.peng.data import early_reference_delta, targets
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
BASELINE = OUT.parents[1] / "xjtu_pooled/results/validation_predictions.csv.gz"
TREES = (100, 200, 350, 500)
PARAMS = dict(depth=5, learning_rate=.055, l2_leaf_reg=6, rsm=.45,
              thread_count=3, verbose=False, allow_writing_files=False)
FAMILIES = ("charge_boost", "profile_boost")
SEEDS = range(5)


def prefix_features(cell):
    """Current charge, shift from the early reference, level and robust change."""
    x = cell.X
    cc, tcc, cv, tcv = x[:, 4], x[:, 5], x[:, 12], x[:, 13]
    total = cc + cv
    current = 3600 * cc / np.maximum(tcc, 1e-6)
    derived = np.column_stack((total, cv / np.maximum(total, 1e-6), tcv / (tcc + tcv),
                               current, 3600 * cv / np.maximum(tcv, 1e-6),
                               tcc * x[:, 6], x[:, 8] * tcv / 3600 - cv))
    readings = np.column_stack((x, derived))
    delta = early_reference_delta(readings, k=7)
    signals = pd.DataFrame(readings[:, [0, 3, 4, 6, 8, 12, 13, 16, 17, 18, 19]])
    level = signals.rolling(7, min_periods=1).median().to_numpy()
    age = cell.rows + 1
    previous = np.maximum(0, np.arange(len(age)) - 20)
    rate = (level - level[previous]) / np.maximum(1, age - age[previous])[:, None]
    stress = np.column_stack((age, np.cumsum(total), np.cumsum(current**2 * tcc / 3600)))
    return np.column_stack((readings, delta, level, rate, signals.to_numpy() - level, stress))


def design(protocol, source, query):
    training = flatten(source)
    heldout = flatten(query)
    if {c.cell_id for c in training} & {c.cell_id for c in heldout}:
        raise ValueError("Cell overlap")
    labels = {c.cell_id: targets([c], NOMINAL_AH) for c in training}
    features = {c.cell_id: prefix_features(c) for c in training + heldout}

    def transform(cells):
        examples, references, weights = [], [], []
        for cell in cells:
            group = protocol.group_of[cell.cell_id]
            peers = [p for p in source[group] if p.cell_id != cell.cell_id]
            # Every reference excludes the current battery, including on the training set.
            curves = [np.interp(cell.rows, p.rows, labels[p.cell_id]) for p in peers]
            base = np.median(curves, axis=0)
            x = features[cell.cell_id]
            profile = np.median([features[p.cell_id][np.maximum(0, p.rows.searchsorted(
                cell.rows, side="right") - 1), :23] for p in peers], axis=0)
            tags = np.tile([group == label for label in GROUPS], (len(x), 1))
            examples.append(np.column_stack((x, tags, x[:, :23] - profile)))
            references.append(base)
            weights.append(np.full(len(x), 1 / len(x)))
        return np.vstack(examples), np.concatenate(references), np.concatenate(weights)

    x, anchor, w = transform(training)
    test, prior, _ = transform(heldout)
    y = np.concatenate(list(labels.values()))
    if not np.isfinite(x).all() or not np.isfinite(test).all():
        raise ValueError("Invalid features")
    return x, y, anchor, w / w.mean(), test, prior


def forecast(data, family, seed, trees):
    x, y, anchor, weight, query, prior = data
    residual = family == "profile_boost"
    model = CatBoostRegressor(**PARAMS, iterations=max(trees), random_seed=seed)
    model.fit(x, y - anchor if residual else y, sample_weight=weight)
    return {n: model.predict(query, ntree_end=n, thread_count=3) + (prior if residual else 0)
            for n in trees}


def write_predictions(frame, name):
    frame.sort_index().to_csv(OUT / name, compression={"method": "gzip", "mtime": 0})


def select(protocol):
    parts = []
    for fold in range(3):
        train, valid = protocol.split(fold)
        data = design(protocol, train, valid)
        frame = protocol.rows(flatten(valid)).set_index(KEY, verify_integrity=True)
        for family in FAMILIES:
            preds = forecast(data, family, 42, TREES)
            for trees, pred in preds.items():
                frame[f"{family}_{trees}"] = pred
            print(f"Finished {family}, fold {fold}", flush=True)
        parts.append(frame.assign(target=targets(flatten(valid), NOMINAL_AH), fold=fold))
    oof = pd.concat(parts, verify_integrity=True).sort_index()
    control = pd.read_csv(BASELINE).set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(oof.index, control.index)
    np.testing.assert_array_equal(oof.fold, control.fold)
    np.testing.assert_allclose(oof.target, control.target, atol=1e-9, rtol=0)
    oof["baseline"] = control.pooled_tagged__catboost
    rows = []
    for name in ["baseline"] + [f"{family}_{n}" for family in FAMILIES for n in TREES]:
        for group in GROUPS:
            part = oof.xs(group)
            rmse, mape = pooled_scores(part.target, part[name])
            rows.append(dict(group=group, model=name, rmse_pp=rmse, mape_pct=mape))
    scores = pd.DataFrame(rows)
    macro = scores.groupby("model")[["rmse_pp", "mape_pct"]].mean()
    cost = (macro / macro.loc["baseline"]).max(axis=1)
    best = {family: min(TREES, key=lambda n: cost[f"{family}_{n}"]) for family in FAMILIES}
    locked(OUT / "plan.json", dict(roster=protocol.manifest(), parameters=PARAMS, selected=best,
                                   validation_seed=42, test_seeds=list(SEEDS),
                                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(macro, flush=True)
    scores.to_csv(OUT / "oof_scores.csv", index=False)
    predictions = oof[["target", "fold"]].copy()
    for family, n in best.items():
        predictions[family] = oof[f"{family}_{n}"]
    write_predictions(predictions, "validation.csv.gz")


def refit(protocol):
    plan = json.loads((OUT / "plan.json").read_bytes())
    if plan["roster"] != protocol.manifest() or plan["parameters"] != PARAMS:
        raise ValueError("The protocol differs from the frozen selection")
    if plan["source_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("The script differs from the frozen selection")
    train, test = protocol.split(None)
    data = design(protocol, train, test)
    frame = protocol.rows(flatten(test)).set_index(KEY, verify_integrity=True)
    for family, trees in plan["selected"].items():
        for seed in plan["test_seeds"]:
            frame[f"{family}__s{seed}"] = forecast(data, family, seed, [trees])[trees]
            print(f"Refit {family}, seed {seed}", flush=True)
    if len(frame) != 5587 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Invalid held-out forecasts")
    frame.insert(0, "target", targets(flatten(test), NOMINAL_AH))
    write_predictions(frame, "test.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("../../artifacts"))
    parser.add_argument("--stage", choices=("select", "refit"), required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        (select if args.stage == "select" else refit)(Protocol(args.artifacts))
