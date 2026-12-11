"""Lock online postprocessing from validation, then evaluate the precomputed stream."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_online.experiment import _check_roster, paired_changes, smooth
from experiments.xjtu_pooled.protocol import GROUPS, KEY
from soh.constants import PROCESSED_RESULTS
from soh.metrics import summarize
from soh.peng.protocol import locked

ROOT = Path(__file__).parent
BOOST = ROOT.parent / "xjtu_transfer_boost/results"
LOCAL = ROOT.parent / "xjtu_separate_curve/results"
MODES = ("blind", "tagged")
ERRORS = ["rmse_pp", "mape_pct"]


def load(path):
    frame = pd.read_csv(path).set_index(KEY, verify_integrity=True).sort_index()
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path}: invalid values")
    return frame


def select(output):
    """Use one EMA and one model weight across all regimes, chosen on OOF only."""
    boost = load(BOOST / "validation.csv.gz")
    _check_roster(boost, "development")
    trials, plans = [], {}
    for mode in MODES:
        curve = load(output / f"{mode}_validation.csv.gz")
        pd.testing.assert_index_equal(curve.index, boost.index)
        np.testing.assert_array_equal(curve.fold, boost.fold)
        np.testing.assert_allclose(curve.target, boost.target, rtol=0, atol=1e-9)
        groups = [part.index for _, part in curve.groupby(level="group")]
        weights = [0.] if mode == "blind" else np.arange(101) / 100
        for span in (1, 3, 7, 15):
            network = smooth(curve.prediction, span, 0)
            tree = smooth(boost.charge_boost, span, 0) if mode == "tagged" else network
            blocks = []
            for index in groups:
                y = curve.target.loc[index].to_numpy()[:, None]
                base = network.loc[index].to_numpy()[:, None]
                detail = tree.loc[index].to_numpy()[:, None] - base
                error = base + detail * weights - y
                blocks.append([100 * np.sqrt((error**2).mean(axis=0)), 100 * (abs(error) / y).mean(axis=0)])
            for weight, (rmse, mape) in zip(weights, np.mean(blocks, axis=0).T, strict=True):
                trials.append(dict(protocol=mode, span=span, tree_weight=float(weight),
                                   rmse_pp=rmse, mape_pct=mape, criterion=rmse + mape))
        best = min((t for t in trials if t["protocol"] == mode), key=lambda t: t["criterion"])
        plans[mode] = {key: best[key] for key in ["span", "tree_weight"]}
    return plans, pd.DataFrame(trials)


def forecasts(prediction, tree, local, plan, seed):
    suffix = f"__s{seed}"
    for mode in MODES:
        network = prediction[mode + suffix]
        yield mode + "_raw", network
        settings = plan[mode]
        weight = settings["tree_weight"]
        series = (1 - weight) * network + weight * tree["charge_boost" + suffix] if weight else network
        yield mode, smooth(series, settings["span"], 0)
    yield "charge_boost", tree["charge_boost" + suffix]
    for name in ("separate_curve", "separate_curve_2048"):
        yield name, local[name + suffix]


def evaluate(output, plan, source=None):
    prediction = load((source or output) / "predictions.csv.gz")
    if "target" in prediction or "fold" in prediction:
        raise ValueError("The stream must contain forecasts only")
    tree, local = load(BOOST / "test.csv.gz"), load(LOCAL / "test.csv.gz")
    _check_roster(tree, "test")
    for frame in (prediction, local):
        pd.testing.assert_index_equal(frame.index, tree.index)
    np.testing.assert_allclose(tree.target, local.target, atol=1e-9, rtol=0)
    target = tree.pop("target")
    local.pop("target")
    records = []
    for seed in range(5):
        for name, estimate in forecasts(prediction, tree, local, plan, seed):
            for group, part in estimate.groupby(level="group"):
                _, cells = summarize(part.index.get_level_values("cell"), target.loc[part.index], part)
                records.append(cells.assign(group=group, model=name, seed=seed))
    cells = pd.concat(records, ignore_index=True)
    by_seed = cells.groupby(["group", "model", "seed"])[ERRORS].mean()
    summary = by_seed.groupby(["group", "model"]).median().unstack()
    summary.columns = [f"{name}_{metric}" for metric, name in summary]
    summary = summary.loc[list(GROUPS)]
    peng = pd.read_csv(PROCESSED_RESULTS / "selections/published_peng.csv").set_index("group")
    summary["peng_rmse_pp"] = peng.loc[summary.index, "rmse_pp"]
    summary.loc["macro"] = summary.mean()
    summary.to_csv(output / "comparison.csv")
    cells.to_csv(output / "test_cells.csv", index=False)
    changes = []
    for current, base in (("tagged", "charge_boost"), ("tagged", "tagged_raw"),
                          ("blind", "blind_raw"), ("tagged", "separate_curve")):
        pair = cells[cells.model.isin([base, current])].copy()
        pair["model"] = pair.model.map({base: "blind", current: "blind_filtered"})
        changes.append(paired_changes(pair).assign(model=current, reference=base))
    pd.concat(changes, ignore_index=True).to_csv(output / "uncertainty.csv", index=False)
    print(summary.loc["macro"].round(6).to_string())


def replay(stage, output, source=ROOT / "results"):
    """Rebuild the plan using only validation before opening held-out predictions."""
    output.mkdir(parents=True, exist_ok=True)
    plan, grid = select(source)
    lock = output / "postprocessing.json"
    if stage == "select":
        locked(lock, plan)
        grid.to_csv(output / "validation.csv", index=False)
        print(plan)
        print(grid.loc[grid.groupby("protocol").criterion.idxmin()].to_string(index=False))
    elif json.loads(lock.read_bytes()) != plan:
        raise ValueError("The plan differs from validation")
    else:
        evaluate(output, plan, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    replay(args.stage, args.output, args.output)
