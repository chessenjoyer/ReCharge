"""Compare paper-specific runs with the archived per-cell reference. No refit on evaluation data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_frontier import run_charge as trial
from .compare import aligned, measure


def score(tab, archive, out, *, seeds=(0,), prefix="isolated"):
    saved = [json.loads(x) for x in archive.read_text(encoding="utf-8").splitlines()]
    labels = trial.load_table(trial.TEST_LABELS)
    rows = []
    for group, view in (("XJTU-RW","raw"),("XJTU-3C","raw"),("XJTU-satellite","history")):
        data = labels[labels.group == group]
        for seed in seeds:
            ref, = (r for r in saved if r["unit"]==group and r["view"]==view and r["seed"]==seed)
            pred = aligned(tab/f"{group}_{seed}.csv.gz", data.index)
            scores = measure(pred, data, seed)
            if set(ref["per_cell"]) != set(scores.cell):
                raise ValueError("Reference cell mismatch")
            scores["archived_pp"] = 100*scores.cell.map(ref["per_cell"])
            scores["view"] = view
            rows.append(scores)
    detail = pd.concat(rows, ignore_index=True)
    runs = detail.groupby(["group","seed"])[["rmse_pp", "mape_pct", "archived_pp"]].mean()
    by_group = runs.groupby(level="group").median()
    out.mkdir(exist_ok=True, parents=True)
    detail.to_csv(out/f"{prefix}_cells.csv", index=False)
    by_group.to_csv(out/f"{prefix}_summary.csv")
    print(by_group.round(6))


def winners(folder, out):
    """Keep the original Table 10 winners even when the new run ranks another variant first."""
    root = Path(__file__).resolve().parents[1]/"online_comparisons"
    published = json.loads((root/"lock.json").read_bytes())["groups"]
    stats = pd.read_csv(root/"summary.csv", index_col="unit")
    trees = pd.read_csv(folder/"peng_summary.csv").set_index(["group","model"])
    tab = pd.read_csv(folder/"gpu_summary.csv",index_col="group")
    rows = []
    for group in trial.ROSTER:
        arm = published[group]["peng_best"]
        row = tab.loc[group] if group in tab.index else trees.loc[(group,arm)]
        if abs(row.archived_pp - stats.loc[group,"peng_rmse_pp"]) > .00051:
            raise ValueError("Reference differs from Table 10")
        rows.append(dict(group=group, arm=arm, archive_pp=row.archived_pp,
                         refit_pp=row.rmse_pp, refit_pct=row.mape_pct,
                         filtered_pp=stats.loc[group,"filtered_rmse_pp"],
                         filtered_pct=stats.loc[group,"filtered_mape_pct"]))
    frame = pd.DataFrame(rows)
    print(frame.round(5).to_string(index=False))
    print(frame.mean(numeric_only=True))
    frame.to_csv(out/"paper_winners.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--pred", type=Path, default=Path("runs/isolated_tabpfn"))
    parser.add_argument("--out", type=Path, default=Path("runs/online_challenge"))
    parser.add_argument("--five", action="store_true")
    args = parser.parse_args()
    archive = args.sources/"peng_srl_soh/results/battery/bexp60_strict_tabpfn_cpu.jsonl"
    if args.five:
        score(args.pred, archive, args.out, seeds=trial.SEEDS, prefix="gpu")
        winners(args.out, args.out)
    else:
        score(args.pred, archive, args.out)
