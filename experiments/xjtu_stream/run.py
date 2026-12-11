"""Select a streaming ageing estimator and score each held-out observation in order."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, KEY, Protocol, flatten
from experiments.xjtu_stream.model import AgeingCurve, DEVICE, Stream, features, fit, predict, scale, transform
from soh.metrics import pooled_scores
from soh.peng.data import targets
from soh.peng.protocol import locked

RESULTS = Path(__file__).parent / "results"
VARIANTS = ("plain", "mask", "direction", "mask_direction")
EPOCHS = (80, 120, 180, 260)
WIDTH = 4
MODES = ("blind", "tagged")
COLUMNS = ["voltage mean", "voltage std", "voltage kurtosis", "voltage skewness",
           "CC Q", "CC charge time", "voltage slope", "voltage entropy",
           "current mean", "current std", "current kurtosis", "current skewness",
           "CV Q", "CV charge time", "current slope", "current entropy"]


def training(cells, arrays):
    x = np.concatenate([arrays[c.cell_id] for c in cells])
    weights = np.concatenate([np.full(len(c.X), 1 / len(c.X)) for c in cells])
    adjacent = np.concatenate([np.diff(c.rows, prepend=c.rows[0]) == 1 for c in cells])
    stats = scale(x)
    return (transform(x, stats), targets(cells, 2.), weights / weights.mean(), np.flatnonzero(adjacent)), stats


def select(protocol, output):
    trials, plans = [], {}
    for mode in MODES:
        arrays = {c.cell_id: features(c, g if mode == "tagged" else None)
                  for g, cells in protocol.development.items() for c in cells}
        parts = []
        for fold in range(3):
            source, validation = map(flatten, protocol.split(fold))
            if set(c.cell_id for c in source) & set(c.cell_id for c in validation):
                raise ValueError("Cell overlap")
            train, stats = training(source, arrays)
            query = transform(np.concatenate([arrays[c.cell_id] for c in validation]), stats)
            net = AgeingCurve(query.shape[1], .1).to(DEVICE)
            frame = protocol.rows(validation).assign(fold=fold)
            for variant in VARIANTS:
                members = [fit(*train, seed, variant, EPOCHS) for seed in range(42, 42 + WIDTH)]
                for epoch in EPOCHS:
                    frame[f"{variant}_{epoch}"] = np.mean(
                        [predict(net, states[epoch], query) for states in members], axis=0)
            parts.append(frame.assign(target=targets(validation, 2.)))
            print(mode, "fold", fold, flush=True)
        oof = pd.concat(parts).set_index(KEY, verify_integrity=True).sort_index()
        for variant in VARIANTS:
            for epoch in EPOCHS:
                name = f"{variant}_{epoch}"
                values = np.array([pooled_scores(group.target, group[name])
                                   for _, group in oof.groupby(level="group")])
                rmse, mape = values.mean(axis=0)
                trials.append(dict(mode=mode, variant=variant, epoch=epoch, rmse_pp=rmse, mape_pct=mape))
        trial = min((t for t in trials if t["mode"] == mode), key=lambda t: t["rmse_pp"] + t["mape_pct"])
        plans[mode] = dict(variant=trial["variant"], epoch=trial["epoch"])
        best = oof[f"{trial['variant']}_{trial['epoch']}"]
        oof[["target", "fold"]].assign(prediction=best).to_csv(
            output / f"{mode}_validation.csv.gz", compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(trials).to_csv(output / "trials.csv", index=False)
    locked(output / "selection.json", dict(roster=protocol.manifest(), plans=plans))
    print(plans)


def forward(x, layers):
    """Single-observation CPU inference, vectorized only across ensemble members."""
    for i, (w, bias) in enumerate(layers):
        x = (w @ x[..., None]).squeeze(-1) + bias
        if i < 2:
            x = x / (1. + np.exp(-x))
    return x.T


def networks(train, choice, seed):
    epoch = choice["epoch"]
    models = [fit(*train, 100 * seed + member, choice["variant"], [epoch])[epoch]
              for member in range(WIDTH)]
    return [(np.stack([m[f"encoder.{i}.weight"].cpu().numpy() for m in models]),
             np.stack([m[f"encoder.{i}.bias"].cpu().numpy() for m in models])) for i in (0, 2, 4)]


def infer(x, layers):
    root, linear, offset = forward(x, layers)
    age = x[-1]
    result = .96 - .065 * np.sqrt(age) * np.logaddexp(root, 0) - .20 * age * np.logaddexp(linear, 0)
    return np.mean(result + .1 * np.tanh(offset))


def score(protocol, output):
    lock = json.loads((output / "selection.json").read_bytes())
    if protocol.manifest() != lock["roster"]:
        raise ValueError("Updated battery lists")
    trials = pd.read_csv(output / "trials.csv")
    train_cells = flatten(protocol.development)
    estimators = {}
    for mode in MODES:
        part = trials[trials["mode"] == mode]
        winner = part.loc[(part.rmse_pp + part.mape_pct).idxmin()]
        choice = lock["plans"][mode]
        if choice != dict(variant=winner.variant, epoch=winner.epoch):
            raise ValueError("The chosen settings differ from validation")
        arrays = {c.cell_id: features(c, g if mode == "tagged" else None)
                  for g, cells in protocol.development.items() for c in cells}
        train, stats = training(train_cells, arrays)
        estimators[mode] = (stats, [networks(train, choice, seed) for seed in range(5)])
        print(mode, "models fitted", flush=True)

    # No held-out file was opened above. No target is read until all predictions exist.
    rows = []
    for group in GROUPS:
        for path in protocol.heldout[group]:
            states = {"tagged": Stream(group), "blind": Stream()}
            signals = pd.read_csv(path, usecols=COLUMNS)[COLUMNS].to_numpy(dtype=float)
            for row, x in enumerate(signals):
                if not np.isfinite(x).all():
                    continue
                record = dict(group=group, cell=path.stem, original_row=row)
                for mode, state in states.items():
                    stats, models = estimators[mode]
                    features_now = transform(state.observe(row, x), stats)
                    for seed, layers in enumerate(models):
                        record[f"{mode}__s{seed}"] = infer(features_now, layers)
                rows.append(record)
    table = pd.DataFrame(rows).set_index(KEY, verify_integrity=True).sort_index()
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Non-finite prediction")
    table.to_csv(output / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        protocol = Protocol(args.artifacts)
        if list(protocol.api.data.FEATURE_COLS) != COLUMNS:
            raise ValueError("Signal order changed")
        (select if args.stage == "select" else score)(protocol, args.output)
