"""Online within-regime comparison using the same labelled training rows as Peng."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_online.experiment import _check_roster
from experiments.xjtu_stream.evaluate import ERRORS, GROUPS, LOCAL, ROOT, load
from soh.constants import PROCESSED_RESULTS
from soh.metrics import summarize
from soh.peng.protocol import locked

TREE = ROOT.parent / "xjtu_separate_boost/results"
NET = "separate_curve_2048"
BOOST = "separate_boost_2048"


def paired(split):
    keys = ["group", "fold", "seed"]
    a, b = [pd.read_csv(folder / "contexts.csv").set_index(keys, verify_integrity=True).sort_index()
            for folder in (LOCAL, TREE)]
    pd.testing.assert_frame_equal(a, b)
    if len(a) != len(GROUPS) * (3 + 5):
        raise ValueError("Incomplete train contexts")
    file = "validation.csv.gz" if split == "development" else "test.csv.gz"
    curve, tree = load(LOCAL / file), load(TREE / file)
    _check_roster(curve, split)
    _check_roster(tree, split)
    pd.testing.assert_index_equal(curve.index, tree.index)
    np.testing.assert_allclose(curve.target, tree.target, atol=1e-9, rtol=0)
    return curve.join(tree.filter(like=BOOST))


def choose(frame):
    weights = np.arange(101) / 100
    plan = {}
    for group, part in frame.groupby(level="group"):
        target = part.target.to_numpy()[:, None]
        base = part[NET].to_numpy()[:, None]
        error = base + (part[BOOST].to_numpy()[:, None] - base) * weights - target
        score = np.sqrt((error**2).mean(axis=0)) + (abs(error) / target).mean(axis=0)
        plan[group] = float(weights[score.argmin()])
    return plan


def compare(frame, plan):
    rows = []
    for group, part in frame.groupby(level="group"):
        w = plan[group]
        for seed in range(5):
            net, tree = (part[f"{name}__s{seed}"] for name in (NET, BOOST))
            for name, pred in (("curve", net), ("tree", tree), ("blend", (1 - w) * net + w * tree)):
                _, cells = summarize(part.index.get_level_values("cell"), part.target, pred)
                rows.append(dict(group=group, model=name, **cells[ERRORS].mean()))
    scores = pd.DataFrame(rows).groupby(["group", "model"])[ERRORS].median().unstack()
    scores.columns = [f"{name}_{metric}" for metric, name in scores]
    scores = scores.loc[list(GROUPS)]
    peng = pd.read_csv(PROCESSED_RESULTS / "selections/published_peng.csv").set_index("group")
    scores["peng_rmse_pp"] = peng.loc[scores.index, "rmse_pp"]
    scores.loc["macro"] = scores.mean()
    scores.insert(0, "tree_weight", pd.Series(plan))
    return scores


def main(stage, output):
    output.mkdir(parents=True, exist_ok=True)
    plan = choose(paired("development"))
    path = output / "matched_plan.json"
    if stage in ("all", "select"):
        locked(path, plan)
    if stage in ("all", "score"):
        if json.loads(path.read_bytes()) != plan:
            raise ValueError("Weights differ from validation")
        scores = compare(paired("test"), plan)
        scores.to_csv(output / "matched.csv")
        print(scores.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "select", "score"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    main(args.stage, args.output)
