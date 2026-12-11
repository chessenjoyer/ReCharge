"""Online KRR correction to an envelope of recent charged amounts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from experiments.xjtu_balance.experiment import GZIP, OUT, prepare, rank
from experiments.xjtu_balance.signals import COLUMNS, from_file
from experiments.xjtu_kernel.experiment import support
from experiments.xjtu_pooled.protocol import GROUPS, KEY, Protocol, flatten, targets
from soh.peng.protocol import locked


def history(data):
    q = pd.Series(data[:, 0])
    t = data[:, -1]
    short = q.rolling(5, min_periods=1)
    # Discount past maxima as the cell ages. A short charge can be far below SoH.
    envelope = (q + .14 * t).rolling(31, min_periods=1).max() - .14 * t
    amplitude = short.max() - short.min()
    variation = q.diff().abs().fillna(0.).ewm(span=21, adjust=False).mean()
    use = np.clip((variation - .003) / .012, 0, 1)
    anchor = q + use * (envelope - q)
    # Before the first substantial charge the integral cannot identify capacity.
    if q.iloc[0] < .75:
        anchor = anchor.where(q.cummax() >= .85, .96 - .10 * t)
    spread = np.column_stack((q, short.max(), short.mean(), short.min(), data[:, 2]))
    gaps = np.log1p(np.maximum(0, envelope.to_numpy()[:, None] - spread) / .005)
    return np.column_stack((anchor, envelope, data[:, -2:], gaps, np.log1p(100 * amplitude),
                            np.log1p(100 * variation), data[:, 5:18], data[:, 74:86]))


def estimate(train, y, query, widths, penalties):
    z = train[:, 1:]
    center = np.median(z, axis=0)
    lo, hi = np.percentile(z, [10, 90], axis=0)

    def inputs(a):
        return np.clip((a[:, 1:] - center) / np.maximum(hi - lo, 1e-8), -3, 3)

    x, valid = inputs(train), inputs(query)
    distances = cdist(x, x, "sqeuclidean") / x.shape[1]
    cross = cdist(valid, x, "sqeuclidean") / x.shape[1]
    for width in widths:
        kernel = np.exp(-distances / width)
        weights = [solve(kernel + penalty * np.eye(len(x)), y - train[:, 0], assume_a="pos")
                   for penalty in penalties]
        scores = query[:, :1] + np.exp(-cross / width) @ np.stack(weights, axis=1)
        for reg, prediction in zip(penalties, scores.T, strict=True):
            yield f"{width}_{reg}", prediction


def select(p, arrays):
    pieces = []
    for fold in range(3):
        train, valid = map(flatten, p.split(fold))
        q = np.concatenate([arrays[c.cell_id] for c in valid])
        scores = dict(estimate(*support(train, arrays), q, (.2, 1., 5.), (.001, .01, .1)))
        pieces.append(p.rows(valid).assign(fold=fold, target=targets(valid, 2.), **scores))
    frame = pd.concat(pieces).set_index(KEY, verify_integrity=True).sort_index()
    trials = rank(frame)
    print(trials.to_string(index=False))
    choice = trials.name.iloc[0]
    locked(OUT / "krr_plan.json", {"choice": choice, "roster": p.manifest()})
    trials.to_csv(OUT / "krr_trials.csv", index=False)
    frame[["fold", "target", choice]].rename(columns={choice: "prediction"}).to_csv(
        OUT / "krr_validation.csv.gz", compression=GZIP)


def score(p, arrays, cache):
    choice = pd.read_csv(OUT / "krr_trials.csv").sort_values("objective").name.iloc[0]
    if json.loads((OUT / "krr_plan.json").read_bytes()) != {"choice": choice, "roster": p.manifest()}:
        raise ValueError("Invalid kernel recipe")
    width, penalty = map(float, choice.split("_"))
    keys, designs = [], []
    for group in GROUPS:
        for path in p.heldout[group]:
            x, rows = from_file(path)
            keys.extend((group, path.stem, row) for row in rows)
            designs.append(history(prepare(cache, path.stem, x, rows)))
    query = np.concatenate(designs)
    train, y = support(flatten(p.development), arrays)
    _, pred = next(estimate(train, y, query, [width], [penalty]))
    frame = pd.DataFrame(keys, columns=KEY).set_index(KEY, verify_integrity=True)
    for seed in range(5):
        frame[f"prediction__s{seed}"] = pred
    frame.sort_index().to_csv(OUT / "krr_test.csv.gz", compression=GZIP)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=3):
        protocol = Protocol(args.artifacts)
        if list(protocol.api.data.FEATURE_COLS) != COLUMNS:
            raise ValueError("Signal order changed")
        matrices = {c.cell_id: history(prepare(args.cache, c.cell_id, c.X, c.rows))
                    for c in flatten(protocol.development)}
        if args.stage == "select":
            select(protocol, matrices)
        else:
            score(protocol, matrices, args.cache)
