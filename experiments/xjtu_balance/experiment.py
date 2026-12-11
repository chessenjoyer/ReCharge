"""Online SOH from Wang signals plus an independently integrated charge trace."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.xjtu_balance.signals import COLUMNS, design, from_file, measured
from experiments.xjtu_pooled.protocol import GROUPS, KEY, Protocol, flatten, targets
from experiments.xjtu_transfer_pinn.experiment import DEVICE, tensor
from soh.metrics import pooled_scores
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
EPOCHS = (80, 160, 240)
GZIP = {"method": "gzip", "mtime": 0}


class ChargeNet(torch.nn.Module):
    """Learn a reliability weight for coulomb counting, conditional on the observed trace."""
    def __init__(self, width, balance):
        super().__init__()
        self.balance = balance
        self.net = torch.nn.Sequential(torch.nn.Linear(width, 64), torch.nn.SiLU(),
                                       torch.nn.Linear(64, 32), torch.nn.SiLU(), torch.nn.Linear(32, 5))

    def forward(self, x, charge, age):
        a, b, d, g, offset = self.net(x).unbind(1)
        wear = .065 * age.sqrt() * torch.nn.functional.softplus(a) + .20 * age * torch.nn.functional.softplus(b)
        state = .96 - wear + .10 * torch.tanh(d)
        if not self.balance:
            return state
        # The charged amount is an imperfect proxy for stored capacity after shallow discharges.
        counted = charge + .05 * torch.tanh(offset)
        return torch.lerp(state, counted, torch.sigmoid(g))


def neural(x, y, w, query, seed, balance, epochs):
    center = np.median(x, axis=0)
    low, high = np.percentile(x, [10, 90], axis=0)
    scale = np.maximum(high - low, 1e-7)

    def inputs(a):
        return tensor(np.clip((a - center) / scale, -3, 3)), tensor(a[:, 0]), tensor(a[:, -1])

    train, design_query = inputs(x), inputs(query)
    y, w = tensor(y), tensor(w)
    torch.manual_seed(seed)
    net = ChargeNet(x.shape[1], balance).to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.02)
    result = {}
    for epoch in range(1, max(epochs) + 1):
        optim.zero_grad(set_to_none=True)
        error = 100 * (net(*train) - y)
        loss = (w * (torch.sqrt(1 + error.square()) - 1)).mean()
        loss.backward()
        optim.step()
        if epoch in epochs:
            with torch.no_grad():
                result[epoch] = net(*design_query).cpu().numpy()
    return result


def estimate(cells, arrays, query, seed, choices):
    x = np.concatenate([arrays[c.cell_id] for c in cells])
    y = targets(cells, 2.)
    w = np.concatenate([np.full(len(c.X), 1. / len(c.X)) for c in cells])
    w /= w.mean()
    scores = {"counted": query[:, 0]}
    if "trees" in choices:
        tree = CatBoostRegressor(depth=6, iterations=600, learning_rate=.055, l2_leaf_reg=6, rsm=.65,
                                 border_count=128, thread_count=3, allow_writing_files=False,
                                 random_seed=seed, verbose=False)
        tree.fit(x, y, sample_weight=w)
        for n in choices["trees"]:
            scores[f"trees_{n}"] = tree.predict(query, ntree_end=n)
    for name in ("balance", "direct"):
        if name not in choices:
            continue
        members = [neural(x, y, w, query, seed * 10 + k, name == "balance", choices[name]) for k in range(3)]
        for n in choices[name]:
            scores[f"{name}_{n}"] = np.mean([m[n] for m in members], axis=0)
    return scores


def rank(frame):
    trials = []
    for name in frame.columns.difference(["target", "fold"]):
        scores = [pooled_scores(part.target, part[name]) for _, part in frame.groupby(level="group")]
        rmse, mape = np.mean(scores, axis=0)
        trials.append({"name": name, "rmse_pp": rmse, "mape_pct": mape, "objective": rmse + mape})
    return pd.DataFrame(trials).sort_values("objective")


def choose(trials):
    return {name: int(trials.loc[trials.name.str.startswith(name + "_"), "name"].iloc[0].split("_")[1])
            for name in ("balance", "direct", "trees")}


def prepare(cache, name, x, rows):
    full, q, valid = measured(cache, name, x)
    return design(x, rows, full, q, valid)


def select(p, arrays):
    pieces = []
    for fold in range(3):
        train, valid = map(flatten, p.split(fold))
        q = np.concatenate([arrays[c.cell_id] for c in valid])
        scores = estimate(train, arrays, q, 42, {"balance": EPOCHS, "direct": EPOCHS, "trees": (200, 400, 600)})
        pieces.append(p.rows(valid).assign(fold=fold, target=targets(valid, 2.), **scores))
        print("Complete fold", fold, flush=True)
    table = pd.concat(pieces).set_index(KEY, verify_integrity=True).sort_index()
    trials = rank(table)
    print(trials.to_string(index=False))
    plan = choose(trials)
    locked(OUT / "plan.json", {"choice": plan, "roster": p.manifest()})
    trials.to_csv(OUT / "trials.csv", index=False)
    mapping = {f"{name}_{n}": name for name, n in plan.items()}
    table[["fold", "target", "counted", *mapping]].rename(columns=mapping).to_csv(
        OUT / "validation.csv.gz", compression=GZIP)


def score(p, arrays, cache):
    trials = pd.read_csv(OUT / "trials.csv").sort_values("objective")
    plan = choose(trials)
    if json.loads((OUT / "plan.json").read_bytes()) != {"choice": plan, "roster": p.manifest()}:
        raise ValueError("Invalid training recipe")
    keys, designs = [], []
    for group in GROUPS:
        for path in p.heldout[group]:
            x, rows = from_file(path)
            keys.extend((group, path.stem, row) for row in rows)
            designs.append(prepare(cache, path.stem, x, rows))
    query = np.concatenate(designs)
    frame = pd.DataFrame(index=pd.MultiIndex.from_tuples(keys, names=KEY))
    frame["trace_available"] = query[:, -3]
    for seed in range(5):
        forecasts = estimate(flatten(p.development), arrays, query, seed, {k: [v] for k, v in plan.items()})
        for name, n in plan.items():
            frame[f"{name}__s{seed}"] = forecasts[f"{name}_{n}"]
        frame[f"counted__s{seed}"] = forecasts["counted"]
    frame.sort_index().to_csv(OUT / "test.csv.gz", compression=GZIP)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        protocol = Protocol(args.artifacts)
        if list(protocol.api.data.FEATURE_COLS) != COLUMNS:
            raise ValueError("Signal order changed")
        matrices = {c.cell_id: prepare(args.cache, c.cell_id, c.X, c.rows) for c in flatten(protocol.development)}
        if args.stage == "select":
            select(protocol, matrices)
        else:
            score(protocol, matrices, args.cache)
