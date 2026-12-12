"""Paired comparison on every original XJTU test row, with fixed OOF choices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_frontier import run_charge as trial
from soh.online.selection import combine, metrics, select
from soh.xjtu.evaluation import GROUPS, METRICS, paired_changes, regime_scores

HERE = Path(__file__).resolve().parent
PHYSICS = ("wang", "liu", "yohannes")


def aligned(path, expected):
    frame = trial.load_table(path)
    pd.testing.assert_index_equal(frame.index.sort_values(), expected.sort_values())
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Nonfinite prediction in {path.name}")
    return frame.loc[expected]


def check_common(folder, dev):
    plan = json.loads((folder/"common_plan.json").read_bytes())
    if (plan["seeds"] != list(trial.SEEDS) or plan["test"] != trial.TEST
            or plan["folds"] != trial.FOLDS or plan["weights"] != trial.check_plan(trial.RESULTS)["weights"]):
        raise ValueError("Unexpected shared protocol")
    code = (HERE/"common.py").read_bytes().replace(b"\r\n", b"\n")
    if plan["code"] != hashlib.sha256(code).hexdigest():
        raise ValueError("Control code differs from the frozen version")
    oof = aligned(folder/"controls_oof.csv.gz", dev.index)
    original = aligned(trial.RESULTS/"validation.csv.gz", dev.index)
    for name in plan["weights"]:
        oof[name] = original[name]
    oof["recharge"] = combine(oof, plan["weights"])
    ids = dev.index.get_level_values("cell")
    y = dev.target.to_numpy()
    scores = {name: metrics(oof[name].to_numpy()-y, y, ids) for name in oof}
    for model in scores:
        for metric in METRICS:
            np.testing.assert_allclose(scores[model][metric], plan["scores"][model][metric], atol=1e-10, rtol=0)
    if min((m for m in oof if m != "recharge"), key=lambda m: scores[m]["rmse_pp"]) != plan["comparator"]:
        raise ValueError("Single comparator was not selected on validation")
    return plan, scores


def check_paired(folder, dev):
    plan = json.loads((folder/"pair_plan.json").read_bytes())
    oof = aligned(folder/"pair_oof.csv.gz", dev.index)
    check = select(oof, dev.target.to_numpy())
    if plan["weights"] != check["weights"] or plan["code"] != trial.fingerprint():
        raise ValueError("Invalid pair-model selection")
    from .pairs import endpoints
    mapping = trial.load_table(trial.RESULTS/"alignment.csv.gz")
    index = trial.load_table(folder/"pair_oof.csv.gz")
    ids = endpoints(index, mapping)
    if plan["ids_sha256"] != hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest():
        raise ValueError("Pair order differs")
    return check


def check_neural(folder):
    from experiments.charge_pinn.score import verify

    plan = verify(folder)
    if plan["seeds"] != list(trial.SEEDS):
        raise ValueError(f"Invalid network plan at {folder}")
    return {key: plan["validation"][key] for key in METRICS}


def measure(table, labels, seed):
    if not table.index.equals(labels.index) or not np.isfinite(table.to_numpy()).all():
        raise ValueError("Evaluation predictions must exactly match all scored rows")
    records = []
    for cell, indices in table.groupby(level="cell").indices.items():
        group = labels.group.iloc[indices].unique().item()
        y = labels.target.to_numpy()[indices]
        for model in table:
            delta = table[model].to_numpy()[indices] - y
            records.append(dict(group=group, cell=cell, rows=len(y), seed=seed, model=model,
                                rmse_pp=100*np.sqrt(np.mean(delta**2)),
                                mape_pct=100*np.mean(np.abs(delta/y))))
    return pd.DataFrame(records)


def summarize(data, scores, comparator, out):
    by_group = regime_scores(data, include_peng=False)
    direct = by_group.loc[list(GROUPS[:3])].mean()
    records = []
    for name, dev in scores.items():
        rec = {"model":name}
        for m in METRICS:
            rec["validation_"+m] = dev[m]
            rec["test_"+m] = by_group.loc["macro", name+"_"+m]
            rec["measured_"+m] = direct[name+"_"+m]
        records.append(rec)
    board = pd.DataFrame(records)
    pairs = []
    for method in scores:
        if method == "recharge":
            continue
        reference = "recharge_pairs" if method in PHYSICS else "recharge"
        pairs.append(paired_changes(data, reference=method, model=reference)
                     .assign(candidate=reference, opponent=method, primary=method==comparator))
    out.mkdir(exist_ok=True, parents=True)
    data.to_csv(out/"by_cell.csv", index=False)
    by_group.to_csv(out/"by_group.csv")
    pd.concat(pairs).to_csv(out/"paired.csv", index=False)
    board.to_csv(out/"scoreboard.csv", index=False)
    print(board.round(5).to_string(index=False))


def compare(folder, networks, out, *, controls_only=False):
    dev = trial.load_table(trial.REFERENCE/"validation.csv.gz")
    plan, scores = check_common(folder, dev)
    if not controls_only:
        paired = check_paired(folder, dev)
        scores["recharge_pairs"] = paired["validation"]
        for name in PHYSICS:
            scores[name] = check_neural(networks/name)
    labels = trial.load_table(trial.TEST_LABELS)
    if (len(labels) != 5587 or set(labels.index.get_level_values("cell")) != set(trial.TEST)
            or not np.isfinite(labels.target).all() or not (labels.target > 0).all()):
        raise ValueError("Invalid XJTU holdout")
    results = []
    for seed in trial.SEEDS:
        table = aligned(folder/f"controls_{seed}.csv.gz", labels.index)
        original = aligned(trial.RESULTS/f"pred_{seed}.csv.gz", labels.index)
        for name in plan["weights"]:
            table[name] = original[name]
        table["recharge"] = combine(original, plan["weights"])
        if not controls_only:
            table["recharge_pairs"] = combine(aligned(folder/f"pair_{seed}.csv.gz", labels.index),
                                               paired["weights"])
            for name in PHYSICS:
                table[name] = aligned(networks/name/f"pred_{seed}.csv.gz", labels.index)["pred"]
        if set(table.columns) != set(scores):
            raise ValueError("The validation and evaluation arms differ")
        results.append(measure(table, labels, seed))
    summarize(pd.concat(results, ignore_index=True), scores, plan["comparator"], out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE/"predictions")
    parser.add_argument("--networks", type=Path, default=HERE.parent/"charge_pinn/results")
    parser.add_argument("--out", type=Path, default=Path("runs/paired_check"))
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    compare(args.folder, args.networks, args.out, controls_only=args.controls_only)
