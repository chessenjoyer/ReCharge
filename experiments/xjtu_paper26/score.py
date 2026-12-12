"""Recalculate the comparisons after all three training runs have ended."""
import argparse
from pathlib import Path

import pandas as pd

from experiments.charge_pinn.score import score
from experiments.online_challenge.compare import aligned, measure
from experiments.xjtu_frontier import run_charge as ref
from soh.online.selection import combine
from soh.xjtu.evaluation import METRICS, paired_intervals, regime_scores
from .models import MODELS
from .run import check

RESULTS = Path(__file__).parent / "results"


def compare(root, *, replay=False):
    plans = {name: check(name, root / name) for name in MODELS}
    plans["recharge"] = ref.check_plan(ref.RESULTS)
    for name in MODELS:
        if not all((root / name / f"pred_{s}.csv.gz").exists() for s in ref.SEEDS):
            raise FileNotFoundError(f"Incomplete refit for {name}")
    for name in MODELS:
        score(root / name, check=replay)
    labels = ref.load_table(ref.TEST_LABELS)
    if len(labels) != 5587 or set(labels.index.get_level_values("cell")) != set(ref.TEST):
        raise ValueError("Incomplete test rows")
    cells = []
    for seed in ref.SEEDS:
        file = f"pred_{seed}.csv.gz"
        frame = pd.DataFrame({name: aligned(root / name / file, labels.index).pred for name in MODELS})
        base = aligned(ref.RESULTS / file, labels.index)
        frame["recharge"] = combine(base, plans["recharge"]["weights"])
        cells.append(measure(frame, labels, seed))
    cells = pd.concat(cells, ignore_index=True)
    by_group = regime_scores(cells, include_peng=False)
    comparisons = [("liang", "plain")] + [("recharge", name) for name in MODELS]
    intervals = paired_intervals(cells, comparisons)
    summary = []
    for name, plan in plans.items():
        row = dict(model=name)
        for metric in METRICS:
            row["validation_" + metric] = plan["validation"][metric]
            row["test_" + metric] = by_group.loc["macro", name + "_" + metric]
        summary.append(row)
    summary = pd.DataFrame(summary)
    for file, result in [("by_group", by_group.reset_index()), ("paired", intervals), ("comparison", summary)]:
        path = root / f"{file}.csv"
        if replay:
            pd.testing.assert_frame_equal(pd.read_csv(path), result, rtol=0, atol=1e-10)
        else:
            result.to_csv(path, index=False)
    print(summary.round(6).to_string(index=False))
    print(intervals.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    compare(args.root, replay=args.check)
