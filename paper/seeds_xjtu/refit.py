"""Reproduce seed 0, then evaluate five further XJTU initializations at fixed weights.

python -B refit.py --repo /path/to/ReCharge-SoH --charge-cache /path/to/cache --out ./run
The cache is the output of soh.online.charge.extract_archive. Use commit 0baa3b1e.
No test label is passed to the estimators. On-disk predictions precede test scoring.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import torch


def trees(x, y, query, seed):
    cells = x.index.get_level_values("cell")
    w = 1 / cells.value_counts().loc[cells].to_numpy()
    w /= w.mean()
    result = pd.DataFrame(index=query.index)
    for model, column in (("balance_rmse", "anchor"), ("cyclic_rmse", "cyclic")):
        tree = catboost.CatBoostRegressor(
            iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
            loss_function="RMSE", random_seed=seed, thread_count=3,
            allow_writing_files=False, verbose=False,
        )
        tree.fit(x, 100*(y-x[column].to_numpy()), sample_weight=w)
        result[model] = query[column].to_numpy() + tree.predict(query, thread_count=3)/100
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def combine(frame):
    a, c = frame.balance_rmse, frame.cyclic_rmse
    frame["trees"] = .72*a + .28*c
    frame["expanded"] = .52*a + .17*c + .31*frame.zhang
    return frame


def score(frame, labels, seed):
    pd.testing.assert_index_equal(frame.index.sort_values(), labels.index.sort_values())
    aligned = labels.loc[frame.index]
    for cell, pos in frame.groupby(level="cell").indices.items():
        target = aligned.target.to_numpy()[pos]
        assert np.isfinite(target).all() and (target>0).all()
        for model in ["trees", "expanded"]:
            pred = frame[model].to_numpy()[pos]
            err = pred-target
            yield dict(cell=cell, group=aligned.group.iloc[pos[0]], seed=seed, model=model,
                       rmse_pp=100*np.sqrt(np.mean(err**2)), mape_pct=100*np.mean(np.abs(err/target)))


def main(args):
    sys.path.insert(0,str(args.repo.resolve()))
    from experiments.xjtu_frontier import run_charge as ref
    from experiments.xjtu_paper26.run import fit

    root = args.repo/"experiments"
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("The fixed experiment requires CUDA.")
    env = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, catboost=catboost.__version__,
               numpy=np.__version__, pandas=pd.__version__, python=sys.version, seeds=args.seeds,
               alignment=digest(ref.RESULTS/"alignment.csv.gz"), cache={})
    print("Device", env["device"], "torch", env["torch"], "catboost", env["catboost"], flush=True)
    assert len(ref.FOLDS)==42 and len(ref.TEST)==13 and set(ref.TEST).isdisjoint(ref.FOLDS)
    env["cache"] = {c:digest(args.charge_cache/(c+".csv.gz")) for c in [*ref.FOLDS,*ref.TEST]}
    train = ref.features(args.charge_cache, ref.FOLDS)
    query = ref.features(args.charge_cache, ref.TEST)
    assert train.shape==(17559,92) and query.shape==(5587,92)
    labels = ref.load_table(ref.REFERENCE/"validation.csv.gz")
    pd.testing.assert_index_equal(train.index.sort_values(), labels.index.sort_values())
    target = labels.target.loc[train.index].to_numpy()
    assert np.isfinite(target).all()
    cols = [c for c in train if c!="age"]+["age"]
    nn_train, nn_query = train[cols], query[cols]
    print("Rows", len(train), len(query), "seeds", args.seeds, flush=True)
    original = {}
    for seed in args.seeds:
        start = perf_counter()
        pred = trees(train,target,query,seed)
        print("seed",seed,"trees ready",round(perf_counter()-start,1),"s",flush=True)
        net, n = fit("zhang",nn_train,target,nn_query,seed,[130])
        assert n==249729
        pred["zhang"] = net[130]
        pred = combine(pred)
        assert np.isfinite(pred.to_numpy()).all()
        path=out/f"pred_{seed}.csv.gz"
        pred.to_csv(path,compression={"method":"gzip","mtime":0})
        if seed==0:
            baseline = ref.load_table(ref.RESULTS/"pred_0.csv.gz").loc[pred.index,["balance_rmse","cyclic_rmse"]]
            baseline["zhang"] = ref.load_table(root/"xjtu_paper26/results/zhang/pred_0.csv.gz").pred
            original = (pred-combine(baseline)).abs().max().to_dict()
            print("Seed 0 maximum absolute forecast deviation by column:", original, flush=True)
        print("seed",seed,"total",round(perf_counter()-start,1),"s",flush=True)

    truth = ref.load_table(ref.TEST_LABELS)
    assert len(truth)==5587 and set(truth.index.get_level_values("cell"))==set(ref.TEST)
    rows = []
    for seed in args.seeds:
        rows.extend(score(ref.load_table(out/f"pred_{seed}.csv.gz"), truth, seed))
    scores = pd.DataFrame(rows)
    assert len(scores)==26*len(args.seeds) and not scores.duplicated(["seed","model","cell"]).any()
    scores.to_csv(out/"by_cell.csv",index=False)
    per_seed = scores.groupby(["model","seed","group"])[["rmse_pp","mape_pct"]].mean().groupby(["model","seed"]).mean()
    per_seed.to_csv(out/"by_seed.csv")
    print(per_seed.to_string(),flush=True)
    env.update(seed0_max_abs=original, script=digest(Path(__file__)),
               test_labels=digest(ref.TEST_LABELS), training_labels=digest(ref.REFERENCE/"validation.csv.gz"),
               forecasts={str(s):digest(out/f"pred_{s}.csv.gz") for s in args.seeds})
    (out/"run.json").write_text(json.dumps(env,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--charge-cache",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",nargs="+",type=int,default=[0,5,6,7,8,9])
    main(parser.parse_args())
