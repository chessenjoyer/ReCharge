"""Fit the same ageing-curve network separately within each XJTU regime."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol
from experiments.xjtu_transfer_pinn.experiment import EPOCHS, SEED, SETTINGS, design, fit, tensor
from soh.metrics import pooled_scores
from soh.peng.data import cell_rows, targets, training_context
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
FULL, CAPPED = "separate_curve", "separate_curve_2048"
LIMIT = SETTINGS["wide"]


def context(protocol, train, data, seed, manifest, audit, group, fold):
    x, y, weights, query = data
    # The author's sampler uses only row count and seed.
    rows, record = training_context(protocol.api, np.zeros(len(y)), seed, manifest)
    audit.append(dict(group=group, fold=fold, seed=seed, **record))
    if len(rows) == len(y):
        return data
    ids = cell_rows(train)[0][rows]
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1. / counts[inverse]
    return x[rows], y[rows], tensor(weights / weights.mean()), query


def select(protocol, output, manifests, audit):
    parts, trials, plan = [], [], {}
    for group in GROUPS:
        roster = protocol.rosters[group]
        dev = protocol.development[group]
        expected = set(roster["rows_kept"]) - set(roster["per_cell"])
        if expected != {c.cell_id for c in dev} or len(dev) != roster["n_train_cells"]:
            raise ValueError(f"{group}: development batteries differ from Peng")
        records = json.loads((manifests / group / "selection.json").read_bytes())["folds"]
        blocks = []
        for fold in range(3):
            source, held = protocol.split(fold)
            train, valid = source[group], held[group]
            full = design(protocol, train, valid)
            limited = context(protocol, train, full, 0, records[fold], audit, group, fold)
            block = protocol.rows(valid).assign(fold=fold)
            estimates = fit(full, LIMIT, SEED, EPOCHS)
            capped = estimates if full is limited else fit(limited, LIMIT, SEED, EPOCHS)
            for name, result in [(FULL, estimates), (CAPPED, capped)]:
                for epoch, values in result.items():
                    block[f"{name}_{epoch}"] = values
            block["target"] = targets(valid, NOMINAL_AH)
            blocks.append(block)
        frame = pd.concat(blocks).set_index(KEY, verify_integrity=True).sort_index()
        recipe = dict(limit=LIMIT, validation_seed=SEED, train_rows=len(frame),
                      peng_rows=roster["n_train_rows"], folds={c.cell_id: protocol.fold_of[c.cell_id] for c in dev})
        for name in (FULL, CAPPED):
            errors = {e: pooled_scores(frame.target, frame[f"{name}_{e}"]) for e in EPOCHS}
            recipe[name] = min(errors, key=errors.get)
            frame[name] = frame[f"{name}_{recipe[name]}"]
            trials.extend(dict(group=group, model=name, epoch=e, rmse_pp=r, mape_pct=m) for e, (r, m) in errors.items())
            print(group, name, recipe[name], errors[recipe[name]], flush=True)
        plan[group] = recipe
        parts.append(frame[["target", "fold", FULL, CAPPED]])
    output.mkdir(parents=True, exist_ok=True)
    locked(output / "selection.json", plan)
    pd.DataFrame(trials).to_csv(output / "trials.csv", index=False)
    pd.concat(parts, verify_integrity=True).sort_index().to_csv(output / "validation.csv.gz", compression="gzip")


def refit(protocol, output, manifests, audit):
    plan = json.loads((output / "selection.json").read_bytes())
    source, held = protocol.split(None)
    parts, checks = [], []
    for group in GROUPS:
        train, query = source[group], held[group]
        records = json.loads((manifests / group / "contexts.json").read_bytes())
        full = design(protocol, train, query)
        cuts = [max(1, len(c.X) // 2) for c in query]
        prefix = [replace(c, X=c.X[:k], rows=c.rows[:k]) for c, k in zip(query, cuts)]
        shorter = design(protocol, train, prefix)
        keep = np.concatenate([np.arange(len(c.X)) < k for c, k in zip(query, cuts)])
        torch.testing.assert_close(full[-1][keep], shorter[-1], rtol=0, atol=0)
        block = protocol.rows(query)
        for seed in range(5):
            limited = context(protocol, train, full, seed, records[str(seed)], audit, group, "refit")
            for name, data in [(FULL, full), (CAPPED, limited)]:
                epoch = plan[group][name]
                pred = fit(data, LIMIT, seed, [epoch])[epoch]
                check = fit((*data[:3], shorter[-1]), LIMIT, seed, [epoch])[epoch]
                np.testing.assert_allclose(pred[keep], check, rtol=0, atol=1e-6)
                checks.append(dict(group=group, model=name, seed=seed, checked=len(check),
                                   max_delta=float(abs(pred[keep] - check).max())))
                block[f"{name}__s{seed}"] = pred
        parts.append(block)
        print(group, "refit and prefix check complete", flush=True)
    table = pd.concat(parts, ignore_index=True)
    if len(table) != 5587 or not np.isfinite(table.drop(columns=KEY)).all().all():
        raise ValueError("Invalid or incomplete XJTU predictions")
    table.insert(len(KEY), "target", targets([c for g in GROUPS for c in held[g]], NOMINAL_AH))
    pd.DataFrame(checks).to_csv(output / "prefix_checks.csv", index=False)
    pd.DataFrame(audit).to_csv(output / "contexts.csv", index=False)
    table.set_index(KEY, verify_integrity=True).sort_index().to_csv(output / "test.csv.gz", compression="gzip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        protocol = Protocol(args.artifacts)
        manifests = args.artifacts / "soh_peng_full_20261201"
        audit = []
        select(protocol, args.output, manifests, audit)
        refit(protocol, args.output, manifests, audit)
