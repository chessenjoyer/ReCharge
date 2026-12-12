"""Evaluate all saved out-of-cell forecasts after rechecking the validation lock."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.online_challenge.compare import aligned, measure
from experiments.xjtu_frontier import run_charge as ref
from soh.online.selection import combine
from soh.xjtu.evaluation import GROUPS, METRICS, paired_intervals, regime_scores
from .protocol import digest, verify
from .selection import ROOT, SINGLE, PAIRED, PREVIOUS, locations, choose, verify_plan


def prediction_files(paths, seed):
    items = {name: path/f"pred_{seed}.csv.gz" for name,path in paths.items()}
    items["base"] = ref.RESULTS / f"pred_{seed}.csv.gz"
    items["paired"] = PREVIOUS / f"pair_{seed}.csv.gz"
    return items


def manifest(paths, plan_file):
    result = {"selection":digest(plan_file)}
    for seed in ref.SEEDS:
        for name,path in prediction_files(paths, seed).items():
            result[f"{name}/{path.name}"] = digest(path)
    for name, folder in paths.items():
        result[f"{name}/plan.json"] = digest(folder/"plan.json")
    return result


def predictions(paths, seed, index, weights):
    files = prediction_files(paths, seed)
    frame = aligned(files.pop("base"), index)
    pair = aligned(files.pop("paired"), index)
    for name, path in files.items():
        pred = aligned(path, index)
        if list(pred) != ["pred"]:
            raise ValueError(f"Unknown prediction format: {name}")
        frame[name] = pred.pred
    for name, coeff in weights.items():
        frame[name] = combine(pair if name=="recharge_pairs" else frame, coeff)
    return frame


def views(scores, late, plan):
    modes = regime_scores(scores, include_peng=False)
    warm = regime_scores(late, include_peng=False)
    result = []
    for model in ["recharge", "balance_rmse", "balance_240", "cyclic_rmse", *SINGLE,
                  "recharge_pairs", *PAIRED, "expanded"]:
        v = plan["validation"][model]
        data = "pairs" if model in (*PAIRED,"recharge_pairs") else "all"
        row = dict(model=model, training=data, epoch=v.get("epoch",240 if model=="balance_240" else ""))
        for metric in METRICS:
            key = model + "_" + metric
            row["validation_"+metric] = v[metric]
            row["test_"+metric] = modes.loc["macro",key]
            row["from_tenth_"+metric] = warm.loc["macro",key]
            row["measured_"+metric] = modes.loc[list(GROUPS[:3]),key].mean()
        result.append(row)
    comparisons = [("recharge", m) for m in (*SINGLE,"balance_rmse")]
    comparisons += [("recharge_pairs", m) for m in PAIRED]
    comparisons += [("expanded","recharge"),("expanded",plan["best_external"]),
                    ("liang","plain"),("sc_pinn","gru")]
    return {"summary":pd.DataFrame(result), "by_group":modes.reset_index(), "by_cell":scores,
            "from_tenth":warm.reset_index(), "paired":paired_intervals(scores,comparisons)}


def score(paths, out, *, check=False):
    lock = verify()
    plan = choose(paths)
    verify_plan(out/"selection.json", plan)
    hashes = manifest(paths, out/"selection.json")
    seal = out/"forecasts.json"
    if check or seal.exists():
        if json.loads(seal.read_bytes()) != hashes:
            raise ValueError("Prediction artifacts differ from their manifest")
    else:
        with seal.open("x", encoding="utf-8") as file:
            json.dump(hashes, file, indent=2)
    truth = ref.load_table(ref.TEST_LABELS)
    if (len(truth) != lock["test_rows"] or not np.isfinite(truth.target).all() or
        (truth.target<=0).any() or set(truth.index.get_level_values("cell")) != set(ref.TEST)):
        raise ValueError("Holdout changed")
    for group, part in truth.groupby("group"):
        if set(part.index.get_level_values("cell")) != set(ref.ROSTER[group]["test"]):
            raise ValueError("Mismatch in test groups")
    mask = truth.groupby(level="cell").cumcount() >= 9
    if mask.sum() != len(truth)-9*len(ref.TEST):
        raise ValueError("Missing complete windows")
    full, late = [], []
    for seed in ref.SEEDS:
        frame = predictions(paths,seed,truth.index,plan["weights"])
        full.append(measure(frame,truth,seed))
        late.append(measure(frame[mask],truth[mask],seed))
    tables = views(pd.concat(full, ignore_index=True),pd.concat(late, ignore_index=True),plan)
    for name, result in tables.items():
        path = out/f"{name}.csv"
        if check:
            saved = pd.read_csv(path, keep_default_na=False, dtype={"epoch":str})
            if "epoch" in result:
                result["epoch"] = result.epoch.astype(str)
            pd.testing.assert_frame_equal(saved, result, atol=1e-9, rtol=0)
        else:
            result.to_csv(path, index=False)
    print(tables["summary"].round(5).to_string(index=False))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cnn", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    score(locations(args.root,args.cnn),args.out,check=args.check)
