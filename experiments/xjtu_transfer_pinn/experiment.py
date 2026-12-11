"""Fit a charge-conditioned ageing curve on Peng's XJTU development folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol, flatten
from soh.metrics import pooled_scores
from soh.peng.data import targets
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
NAME = "transfer_pinn"
SETTINGS = {"control": None, "small": .025, "medium": .055, "wide": .10}
EPOCHS = (40, 80, 120, 180, 260, 360)


def features(protocol, cell, blind=False):
    sensors = pd.DataFrame(cell.X, columns=protocol.api.data.FEATURE_COLS)
    sensors["CV_fraction"] = sensors["CV Q"] / (sensors["CC Q"] + sensors["CV Q"]).clip(lower=1e-6)
    sensors["CC_current"] = 3600 * sensors["CC Q"] / sensors["CC charge time"].clip(lower=1.)
    smooth = sensors.ewm(span=7, adjust=False).mean()
    initial = sensors.iloc[:8].expanding().mean().to_numpy()[np.minimum(np.arange(len(sensors)), 7)]
    age = (cell.rows - cell.rows[0]) / 500.
    indicators = np.zeros(len(GROUPS)) if blind else np.array(GROUPS) == protocol.group_of[cell.cell_id]
    tag = np.broadcast_to(indicators, (len(sensors), len(GROUPS)))
    return np.column_stack([smooth, smooth - initial, sensors - smooth, tag, age])


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32, device=DEVICE)


def design(protocol, train, query, blind=False):
    if {cell.cell_id for cell in train} & {cell.cell_id for cell in query}:
        raise ValueError("Overlapping battery IDs")
    x = np.concatenate([features(protocol, c, blind) for c in train])
    q = np.concatenate([features(protocol, c, blind) for c in query])
    # Keep regime indicators and the physical time coordinate at fixed scales.
    n = x.shape[1] - len(GROUPS) - 1
    center, scale = x[:, :n].mean(0), x[:, :n].std(0).clip(min=1e-8)
    for data in (x, q):
        data[:, :n] = np.clip((data[:, :n] - center) / scale, -4., 4.)
        if not np.isfinite(data).all():
            raise ValueError("Non-finite signal")
    weights = np.concatenate([np.full(len(c.X), 1. / len(c.X)) for c in train])
    return tensor(x), tensor(targets(train, NOMINAL_AH)), tensor(weights / weights.mean()), tensor(q)


class AgeingCurve(nn.Module):
    def __init__(self, size, limit):
        super().__init__()
        self.limit = limit
        self.encoder = nn.Sequential(nn.Linear(size, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x):
        root, linear, offset = self.encoder(x).unbind(1)
        t = x[:, -1]
        if self.limit is None:
            return .90 + .05 * (root + linear + offset)
        wear = .065 * t.sqrt() * F.softplus(root) + .20 * t * F.softplus(linear)
        return .96 - wear + self.limit * torch.tanh(offset)


def fit(data, limit, seed, epochs):
    x, y, weights, query = data
    torch.manual_seed(seed)
    net = AgeingCurve(x.shape[1], limit).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.02)
    forecasts = {}
    for epoch in range(1, max(epochs) + 1):
        optimizer.zero_grad(set_to_none=True)
        errors = (net(x) - y) * 100
        loss = (weights * (torch.sqrt(1 + errors.square()) - 1)).mean()
        loss.backward()
        optimizer.step()
        if epoch in epochs:
            with torch.no_grad():
                forecasts[epoch] = net(query).cpu().numpy()
    return forecasts


def validation(protocol, blind):
    parts = []
    for fold in range(3):
        train, valid = map(flatten, protocol.split(fold))
        data = design(protocol, train, valid, blind)
        block = protocol.rows(valid).assign(fold=fold)
        for variant, limit in SETTINGS.items():
            for epoch, values in fit(data, limit, SEED, EPOCHS).items():
                block[f"{variant}_{epoch}"] = values
        block["target"] = targets(valid, NOMINAL_AH)
        parts.append(block)
        print(f"Finished validation fold {fold}", flush=True)
    return pd.concat(parts).set_index(KEY, verify_integrity=True).sort_index()


def selection_plan(protocol, table, blind):
    observed = set(zip(table.variant, table.epoch, strict=True))
    expected = {(variant, epoch) for variant in SETTINGS for epoch in EPOCHS}
    if observed != expected or len(table) != len(expected) or not np.isfinite(table[["rmse_pp", "mape_pct"]]).all().all():
        raise ValueError("Invalid validation grid")
    physical = table[table.variant != "control"]
    chosen = physical.sort_values(["rmse_pp", "mape_pct"]).iloc[0]
    plan = dict(variant=chosen.variant, limit=SETTINGS[chosen.variant], epochs=int(chosen.epoch),
                validation_seed=SEED, roster=protocol.manifest())
    if blind:
        plan["blind"] = True
    return plan


def select(protocol, output, blind=False):
    valid = validation(protocol, blind)
    trials = []
    for variant in SETTINGS:
        for epoch in EPOCHS:
            column = f"{variant}_{epoch}"
            scores = [pooled_scores(group.target, group[column]) for _, group in valid.groupby(level="group")]
            rmse, mape = np.mean(scores, axis=0)
            trials.append(dict(variant=variant, epoch=epoch, rmse_pp=rmse, mape_pct=mape))
    table = pd.DataFrame(trials)
    plan = selection_plan(protocol, table, blind)
    output.mkdir(exist_ok=True, parents=True)
    locked(output / "selection.json", plan)
    table.to_csv(output / "trials.csv", index=False)
    valid[NAME] = valid[f"{plan['variant']}_{plan['epochs']}"]
    valid[["target", "fold", NAME]].to_csv(output / "validation.csv.gz", compression={"method": "gzip", "mtime": 0})
    print(table.sort_values("rmse_pp").to_string(index=False), flush=True)


def refit(protocol, output, blind=False):
    plan = json.loads((output / "selection.json").read_bytes())
    if plan != selection_plan(protocol, pd.read_csv(output / "trials.csv"), blind):
        raise ValueError("Frozen experiment changed")
    train, query = map(flatten, protocol.split(None))
    data = design(protocol, train, query, blind)
    result = protocol.rows(query)
    for seed in range(5):
        epoch = plan["epochs"]
        result[f"{NAME}__s{seed}"] = fit(data, plan["limit"], seed, [epoch])[epoch]
        print(f"Finished refit {seed}", flush=True)
    result.insert(len(KEY), "target", targets(query, NOMINAL_AH))
    result = result.set_index(KEY, verify_integrity=True).sort_index()
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid forecasts")
    result.to_csv(output / "test.csv.gz", compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--blind", action="store_true", help="Hide the regime indicators during training and inference")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("select", "refit", "all"), default="all")
    args = parser.parse_args()
    output = args.output or (OUT.with_name("blind") if args.blind else OUT)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        protocol = Protocol(args.artifacts)
        if args.stage in ("select", "all"):
            select(protocol, output, args.blind)
        if args.stage in ("refit", "all"):
            refit(protocol, output, args.blind)
