"""Repeat locked CS2 fits for seeds 5-9 and check seed 0 against stored predictions.

Use ReCharge commit 0baa3b1e9081daaa4741626c47b16d2bb805ec96 and its Python 3.12
environment. Obtain the two input tables with experiments.cs2_benchmark.prepare.
Example: python -B cs2_seeds.py --repo ReCharge --data ReCharge/runs/cs2_data --out cs2
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

TREES = {"balance_rmse": "anchor", "cyclic_rmse": "cyclic"}
MODELS = {"trees": "recharge", "expanded": "expanded"}


def fit_trees(train, y, query, seed):
    """Same two residual fits as cs2_benchmark.trees.fit, skipping unused models."""
    ids = train.index.get_level_values("cell")
    w = 1 / ids.value_counts().loc[ids].to_numpy()
    w /= w.mean()
    preds = {}
    for key, ref in TREES.items():
        model = catboost.CatBoostRegressor(
            iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
            random_seed=seed, thread_count=3, allow_writing_files=False,
            loss_function="RMSE", verbose=False,
        )
        model.fit(train, 100 * (y - train[ref].to_numpy()), sample_weight=w)
        preds[key] = query[ref].to_numpy() + model.predict(query, thread_count=3) / 100
    return pd.DataFrame(preds, index=query.index)


def recipe(plan):
    weights = {k: plan["weights"][v] for k, v in MODELS.items()}
    if set(weights["trees"]) != set(TREES):
        raise ValueError("The reference is no longer a two-tree ensemble")
    net, = set(weights["expanded"]) - set(TREES)
    if net not in ("zhang", "liang"):
        raise ValueError(net)
    return weights, net, plan["epochs"][net]


def refit(args, cells, plans, x):
    from experiments.cs2_benchmark.design import read_labels, outer, split
    from experiments.cs2_benchmark.train import predictions, save

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as cpu:
        for seed in args.seeds:
            for held in cells:
                path = args.out / "fits" / f"{held}_{seed}.csv.gz"
                if path.exists():
                    continue
                _, net, epoch = recipe(plans[held])
                dev = outer(held)
                labels = read_labels(args.data / "calce_y.csv", dev)
                train, target, query = split(x, labels, dev, [held])
                future = cpu.submit(fit_trees, train, target, query, seed)
                checkpoints = sorted({epoch, 130}) if net == "zhang" else [epoch]
                p = predictions(net, None, train, target, query, seed, checkpoints)
                frame = future.result()
                frame[net] = p[epoch]
                tmp = path.with_suffix(".tmp")
                save(frame, tmp)
                tmp.replace(path)
                print(f"{seed} {held} {net}@{epoch} elapsed={perf_counter()-start:.1f}s", flush=True)


def evaluate(args, cells, plans, root):
    from experiments.cs2_benchmark.design import KEY, SEEDS, read_labels
    from experiments.cs2_benchmark.compare import errors
    from experiments.cs2_benchmark.forecasts import load
    from soh.online.selection import combine

    records, checks, forecasts = [], [], []
    for held in cells:
        weights, net, epoch = recipe(plans[held])
        target = read_labels(args.data / "calce_y.csv", [held])
        archive = root / "fits"
        trees = load(archive / "base" / f"{held}.csv.gz", "base", [held], True)
        neural = load(archive / net / f"{held}.csv.gz", net, [held], True)
        original = trees[list(TREES)].join(neural[[net]])
        for seed in sorted(set(SEEDS) | set(args.seeds)):
            if seed in args.seeds:
                path = args.out / "fits" / f"{held}_{seed}.csv.gz"
                pred = pd.read_csv(path, float_precision="round_trip").set_index(KEY, verify_integrity=True)
                pd.testing.assert_index_equal(pred.index, original.xs(0, level="seed").index)
                if seed in SEEDS:
                    previous = original.xs(seed, level="seed")
                    for name in pred:
                        checks.append(dict(cell=held, seed=seed, component=name,
                                           max_abs_diff_pp=100 * (pred[name]-previous[name]).abs().max()))
            if seed in SEEDS:
                pred = original.xs(seed, level="seed").copy()
            if list(pred) != [*TREES, net] or not np.isfinite(pred.to_numpy()).all():
                raise ValueError("Input forecasts changed")
            for model, w in weights.items():
                pred[model] = combine(pred, w)
                records.append(dict(cell=held, seed=seed, model=model,
                                    **errors(pred.loc[target.index, model], target)))
            forecasts.append(pred.rename(columns={net: "neural"}).assign(seed=seed, network=net, epoch=epoch))
    scores = pd.DataFrame(records).sort_values(["cell", "seed", "model"])
    ref = pd.read_csv(root / "results" / "scores.csv").rename(columns={"held": "cell"})
    ref = ref[ref.model.isin(MODELS.values())].copy()
    ref.model = ref.model.replace({"recharge": "trees"})
    ref = ref.sort_values(["cell", "seed", "model"])
    delta = scores[scores.seed.isin(SEEDS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(delta, ref[list(scores)].reset_index(drop=True),
                                  check_exact=False, rtol=0, atol=1e-9)
    if checks:
        check = pd.DataFrame(checks)
        check.to_csv(args.out / "seed0_check.csv", index=False)
        print(check.to_string(index=False))
    scores.to_csv(args.out / "scores.csv", index=False)
    pd.concat(forecasts).to_csv(args.out / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    totals = scores.groupby(["model", "seed"])[["rmse_pp", "mape_pct"]].mean()
    totals.to_csv(args.out / "by_seed.csv")
    print(totals)
    print(totals.groupby("model").median())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 5, 6, 7, 8, 9])
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from experiments.cs2_benchmark.design import CELLS, ROOT, digest, inputs
    from experiments.cs2_benchmark.prepare import verify_tables

    verify_tables(args.data)
    choices = ROOT / "results" / "choices.json"
    plans = json.loads(choices.read_bytes())
    (args.out / "fits").mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    identity = dict(device=device, torch=torch.__version__, catboost=catboost.__version__,
                    choices=digest(choices), seeds=args.seeds, script=sha256(Path(__file__).read_bytes()).hexdigest())
    lock = args.out / "run.json"
    if lock.exists() and json.loads(lock.read_bytes()) != identity:
        raise ValueError("Use a new output directory")
    lock.write_text(json.dumps(identity, indent=2))
    print(identity, flush=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    with threadpool_limits(2):
        refit(args, CELLS, plans, inputs(args.data / "calce_x.csv.gz"))
        evaluate(args, CELLS, plans, ROOT)


if __name__ == "__main__":
    main()
