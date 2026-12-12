"""Verify validation plans, then score independently paired discharges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.online.selection import combine, metrics, select

HERE = Path(__file__).resolve().parent
KEY = ["cell", "row"]
MODELS = ["q", "direct", "anchor_cb", "local_cb", "boosting", "network", "ensemble"]
EXPECTED = {"nasa": 633, "calce": 3911, "OCVdc_now": 518, "C1dc_100": 467, "kit": 767, "patrizi": 2400}


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def summarize(results):
    scores = []
    for task, df in results.groupby("task", sort=False):
        if not df.cell.is_unique or df.n.sum() != EXPECTED[task] or (df.n <= 0).any():
            raise ValueError(f"Incorrect test roster for {task}")
        row = dict(task=task, cells=len(df), rows=df.n.sum(), network_weight=df.network_weight.mean())
        for model in MODELS:
            row[model + "_rmse_pp"] = 100 * np.sqrt(df[model + "_sse"] / df.n).mean()
            row[model + "_mape_pct"] = 100 * (df[model + "_ape"] / df.n).mean()
        scores.append(row)
    return pd.DataFrame(scores)


def verify(plan, valid, predictions):
    roster = {}
    for test, rule in plan.items():
        training = set(rule["train"]) | set(rule.get("valid", []))
        if training & set(rule["test"]) or set(rule["train"]) & set(rule.get("valid", [])):
            raise ValueError("Overlapping folds")
        for cell in rule["test"]:
            if cell in roster:
                raise ValueError("Duplicate test cell")
            roster[cell] = rule
        block = valid.loc[valid.fold == test].drop(columns="fold").set_index(KEY, verify_integrity=True)
        if set(block.index.get_level_values("cell")) != set(rule.get("valid", rule["train"])):
            raise ValueError("Incorrect validation cells")
        target = block.pop("target").to_numpy()
        decision = select(block, target)
        boosting = min(("direct", "anchor_cb", "local_cb"), key=lambda name:
                       metrics(block[name].to_numpy() - target, target, block.index.get_level_values("cell"))["rmse_pp"])
        if boosting != rule["boosting"]:
            raise ValueError("Validation boosting choice differs")
        if decision["network"] != rule["network"] or decision["weights"] != rule["weights"]:
            raise ValueError("Validation decision differs")
        frame = predictions[predictions.cell.isin(rule["test"])]
        np.testing.assert_allclose(frame.network, frame[rule["network"]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(frame.boosting, frame[rule["boosting"]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(frame.ensemble, combine(frame, rule["weights"]), atol=1e-12, rtol=0)
    if set(roster) != set(predictions.cell):
        raise ValueError("Test roster differs")
    return roster


def score(folder, task, reference=None):
    out = folder / task
    plan = json.loads((out / "lock.json").read_text())
    path = out / "validation.csv.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != plan["validation_sha256"]:
        raise ValueError("Validation records changed")
    predictions = read(out / "predictions.csv.gz")
    roster = verify(plan["folds"], read(path), predictions)
    y = read(folder / f"{task}_y.csv")
    scored = predictions.merge(y, on=KEY, how="inner", validate="one_to_one").sort_values(KEY)
    if len(scored) != EXPECTED[task] or (scored.target <= 0).any() or set(scored.cell) != set(roster):
        raise ValueError("Missing or invalid target")
    if reference:
        previous = read(reference / task / "scored.csv").sort_values(KEY)
        pd.testing.assert_frame_equal(scored[KEY].reset_index(drop=True), previous[KEY].reset_index(drop=True))
        np.testing.assert_allclose(scored.target, previous.y, atol=1e-12, rtol=0)
    records = []
    for cell, group in scored.groupby("cell"):
        rule = roster[cell]
        row = dict(task=task, cell=cell, n=len(group), network_weight=rule["weights"].get(rule["network"], 0))
        for model in MODELS:
            error = (group[model] - group.target).to_numpy()
            if not np.isfinite(error).all():
                raise ValueError("Missing prediction")
            row[model + "_sse"] = error @ error
            row[model + "_ape"] = np.abs(error / group.target.to_numpy()).sum()
        records.append(row)
    return pd.DataFrame(records), plan["folds"]


def main(args):
    by_cell = args.results / "cell_errors.csv"
    if args.folder:
        data, plans = [], {}
        for task in args.tasks:
            df, plans[task] = score(args.folder, task, args.reference)
            data.append(df)
        args.results.mkdir(exist_ok=True, parents=True)
        pd.concat(data).to_csv(by_cell, index=False, lineterminator="\n")
        (args.results / "plans.json").write_text(json.dumps(plans, indent=2) + "\n", encoding="utf-8")
    summary = summarize(read(by_cell))
    if args.folder:
        summary.to_csv(args.results / "summary.csv", index=False, float_format="%.10f", lineterminator="\n")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, help="Local validation and prediction folder")
    cli.add_argument("--reference", type=Path, help="Optional earlier scoring keys and targets only")
    cli.add_argument("--tasks", nargs="*", default=list(EXPECTED))
    cli.add_argument("--results", type=Path, default=HERE / "results")
    with threadpool_limits(limits=1):
        main(cli.parse_args())
