"""Recompute Peng comparisons from frozen predictions and per-cell error sums."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LABELS = HERE.parent / "xjtu_transfer_boost/results/test.csv.gz"
KEYS = ["cell", "original_row"]


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def smooth(s, cells, kind):
    if kind == "identity":
        return s
    trend = kind.startswith("trend")
    span = int(kind.removeprefix("trend" if trend else "ema"))

    def ema(x):
        return x.groupby(cells, sort=False).ewm(span=span, adjust=False).mean().droplevel(0).reindex(x.index)

    level = ema(s)
    return 2 * level - ema(level) if trend else level


def mix(frame, plan, suffix=""):
    weights = plan["weights"]
    check(min(weights.values()) >= 0 and abs(sum(weights.values()) - 1) < 1e-10, "Invalid weights")
    return sum(w * smooth(frame[k + suffix], frame.cell, plan.get("filters", {}).get(k, "identity"))
               for k, w in weights.items())


def errors(cell, target, prediction):
    err = prediction - target
    check(np.isfinite(err).all() and (target > 0).all(), "Invalid score inputs")
    values = pd.DataFrame({"n": 1, "sse": err**2, "ape": abs(err / target)})
    return values.groupby(cell).sum()


def metrics(stats):
    check((stats.n > 0).all() and np.isfinite(stats.to_numpy()).all(), "Invalid cell totals")
    return 100 * np.array([np.sqrt(stats.sse / stats.n).mean(), (stats.ape / stats.n).mean()])


def load_test(unit, plan, labels, *, early=False):
    path = HERE / "predictions" / (("early-" if early else "") + unit + ".csv.gz")
    check(hashlib.sha256(path.read_bytes()).hexdigest() == plan["sha256"], f"Checksum mismatch: {path.name}")
    frame = pd.read_csv(path)
    check(set(frame.cell) == set(plan["test"]), f"Wrong test cells: {unit}")
    check(frame.groupby("cell").original_row.diff().dropna().gt(0).all(), f"Unordered cycles: {unit}")
    target = labels.loc[labels.group == unit, KEYS + ["target"]]
    if early:
        check(frame.retained.ge(100).all(), "Early test contains calibration rows")
    else:
        check(len(target) == len(frame), f"Missing cycles: {unit}")
    frame = frame.merge(target, on=KEYS, how="left", validate="one_to_one")
    check(frame.target.notna().all(), f"Missing labels: {unit}")
    return frame


def scores(name, result):
    r, m = np.median(result, axis=0)
    return {f"{name}_rmse_pp": r, f"{name}_mape_pct": m}


def aggregate_scores(unit, plan, labels, totals):
    row = dict(unit=unit, cells=len(plan["test"]), rows=plan["rows"], peng_rmse_pp=plan["peng_rmse_pp"])
    seeds = plan["seeds"]
    if "extended" in plan:
        df = load_test(unit, plan, labels)
        check(len(df) == plan["rows"], "Incorrect test size")
        for model in ["base", "filtered", "extended"]:
            runs = []
            for seed in seeds:
                pred = df[f"extended_{seed}"] if model == "extended" else mix(df, plan[model], f"_{seed}")
                runs.append(metrics(errors(df.cell, df.target, pred)))
            row.update(scores(model, runs))
    else:
        for model in ["base", "filtered"]:
            s = totals[(totals.unit == unit) & (totals.model == model)]
            check(set(s.seed) == set(seeds), "Wrong seeds")
            runs = []
            for _, block in s.groupby("seed"):
                check(set(block.cell) == set(plan["test"]) and block.cell.is_unique, "Wrong cell totals")
                check(block.n.sum() == plan["rows"], "Wrong sample size")
                runs.append(metrics(block[["n", "sse", "ape"]]))
            row.update(scores(model, runs))
    return row


def replay():
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf-8"))
    labels = pd.read_csv(LABELS, usecols=["group", *KEYS, "target"])
    totals = pd.read_csv(HERE / "other_cell_errors.csv", float_precision="round_trip")
    summary, early = [], []
    for unit, plan in lock["groups"].items():
        check(set(plan["train"]).isdisjoint(plan["test"]), f"Overlapping cells: {unit}")
        summary.append(aggregate_scores(unit, plan, labels, totals))
    for unit, plan in lock["early"].items():
        check(set(plan["development"]).isdisjoint(plan["test"]), f"Overlapping cells: {unit}")
        df = load_test(unit, plan, labels, early=True)
        row = dict(unit=unit, cells=df.cell.nunique(), rows=len(df), calibration=plan["train_rows"])
        for name, pred in [("eta_q", df.eta_q), ("corrected", mix(df, plan))]:
            row.update(scores(name, [metrics(errors(df.cell, df.target, pred))]))
        early.append(row)
    return pd.DataFrame(summary), pd.DataFrame(early)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh summary.csv and early.csv")
    args = parser.parse_args()
    summary, early = replay()
    for name, data in [("summary", summary), ("early", early)]:
        print(data.round(6).to_string(index=False))
        subset = data[data.unit.str.startswith("XJTU-")]
        print("XJTU mean", subset.filter(regex="_pp$|_pct$").mean().round(6).to_dict())
        if args.write:
            data.to_csv(HERE / f"{name}.csv", index=False, float_format="%.10f", lineterminator="\n")
