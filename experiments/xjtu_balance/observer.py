"""Estimate the unfilled fraction from voltage and past charge variation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.xjtu_balance.experiment import GZIP, OUT, prepare, rank
from experiments.xjtu_balance.signals import COLUMNS, from_file
from experiments.xjtu_pooled.protocol import GROUPS, KEY, Protocol, flatten, targets
from soh.peng.protocol import locked

STEPS = (150, 300, 600)


def observer(data):
    q = pd.Series(data[:, 0])
    age = data[:, -1]
    voltage = data[:, 74:86]
    v0 = pd.Series(voltage[:, 0])
    # Locate voltage crossings in elapsed charge, not elapsed time.
    grid = np.linspace(0, 1, voltage.shape[1])
    v = np.maximum.accumulate(voltage, axis=1)
    fractions = np.stack([np.interp([3.65, 3.8, 3.95, 4.1], row, grid) for row in v])
    segment = (1 - fractions) * q.to_numpy()[:, None]
    observations = pd.DataFrame(np.column_stack((q, v0, segment, data[:, 8], data[:, 11])))
    summaries = []
    for span in (7, 31):
        win = observations.rolling(span, min_periods=1)
        summaries += [win.max() - observations, observations - win.min(), win.mean(), win.std(ddof=0)]
    changes = q.diff().abs().fillna(0.).ewm(span=13, adjust=False).mean()
    # If successive charges differ, a small top-up is only a lower bound on usable charge.
    weight = np.clip((changes - .003) / .012, 0, 1)
    envelope = (q + .14 * age).rolling(31, min_periods=1).max() - .14 * age
    anchor = q + weight * (envelope - q)
    cold = q.cummax() < .75
    anchor = anchor.where(~cold, .96 - .10 * age)
    return np.column_stack((anchor, q, age, v0, changes, weight, envelope - q, segment,
                            np.diff(segment), *summaries, data[:, 4:18], data[:, 86:102]))


def fit(train, arrays, query, seed, steps):
    x = np.concatenate([arrays[c.cell_id] for c in train])
    y = targets(train, 2.) - x[:, 0]
    weights = np.concatenate([np.full(len(c.X), 1 / len(c.X)) for c in train])
    model = CatBoostRegressor(depth=6, iterations=max(steps), learning_rate=.055, l2_leaf_reg=6,
                              rsm=.7, border_count=128, thread_count=3, allow_writing_files=False,
                              random_seed=seed, verbose=False)
    model.fit(x, y, sample_weight=weights / weights.mean())
    return {f"step_{n}": query[:, 0] + model.predict(query, ntree_end=n, thread_count=3) for n in steps}


def select(p, arrays):
    pieces = []
    for fold in range(3):
        train, valid = map(flatten, p.split(fold))
        q = np.concatenate([arrays[c.cell_id] for c in valid])
        scores = fit(train, arrays, q, 42, STEPS)
        pieces.append(p.rows(valid).assign(fold=fold, target=targets(valid, 2.), **scores))
    frame = pd.concat(pieces).set_index(KEY, verify_integrity=True).sort_index()
    trials = rank(frame)
    print(trials.to_string(index=False), flush=True)
    best = trials.name.iloc[0]
    locked(OUT / "observer_plan.json", {"choice": best, "roster": p.manifest()})
    trials.to_csv(OUT / "observer_trials.csv", index=False)
    frame[["target", "fold", best]].rename(columns={best: "prediction"}).to_csv(
        OUT / "observer_validation.csv.gz", compression=GZIP)


def score(p, arrays, cache):
    name = pd.read_csv(OUT / "observer_trials.csv").sort_values("objective").name.iloc[0]
    if json.loads((OUT / "observer_plan.json").read_bytes()) != {"choice": name, "roster": p.manifest()}:
        raise ValueError("Invalid observer settings")
    keys, designs = [], []
    for group in GROUPS:
        for path in p.heldout[group]:
            x, rows = from_file(path)
            keys.extend((group, path.stem, row) for row in rows)
            designs.append(observer(prepare(cache, path.stem, x, rows)))
    query = np.concatenate(designs)
    frame = pd.DataFrame(index=pd.MultiIndex.from_tuples(keys, names=KEY))
    steps = [int(name.split("_")[1])]
    for seed in range(5):
        frame[f"prediction__s{seed}"] = fit(flatten(p.development), arrays, query, seed, steps)[name]
    frame.sort_index().to_csv(OUT / "observer_test.csv.gz", compression=GZIP)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        protocol = Protocol(args.artifacts)
        if list(protocol.api.data.FEATURE_COLS) != COLUMNS:
            raise ValueError("Signal order changed")
        matrices = {c.cell_id: observer(prepare(args.cache, c.cell_id, c.X, c.rows))
                    for c in flatten(protocol.development)}
        if args.stage == "select":
            select(protocol, matrices)
        else:
            score(protocol, matrices, args.cache)
