"""Source-only training on XJTU, then predict all charges of four CALCE CX2 cells."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.long_holdout.fit import read
from experiments.xjtu_frontier import run_charge as ref
from experiments.xjtu_paper26.run import fit
from soh.online.selection import combine
from .protocol import digest
from .selection import ROOT, choose, locations, verify_plan

SPLITS = {"long_holdout":["CX2_35","CX2_38"], "cx2_shift":["CX2_4","CX2_8"]}
OUT = ROOT / "transfer"


def source_model(x, y, query, seed, epoch):
    cells = x.index.get_level_values("cell")
    w = 1 / cells.value_counts().loc[cells].to_numpy()
    w /= w.mean()
    table = pd.DataFrame(index=query.index)
    for name, anchor in (("balance_rmse","anchor"),("cyclic_rmse","cyclic")):
        tree = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                                 random_seed=seed, thread_count=2, allow_writing_files=False,
                                 loss_function="RMSE",verbose=False)
        tree.fit(x,(y-x[anchor].to_numpy())*100, sample_weight=w)
        table[name] = query[anchor].to_numpy()+tree.predict(query,thread_count=2)/100
    net, _ = fit("zhang",x,y,query,seed,[epoch])
    table["zhang"] = net[epoch]
    return table


def predict(data, local, shift, out):
    frozen = choose(locations())
    verify_plan(ROOT/"selection.json", frozen)
    weights = frozen["weights"]["expanded"]
    epoch = frozen["validation"]["zhang"]["epoch"]
    raw = ref.features(data,ref.FOLDS)
    cols = [k for k in raw if not any(t in k for t in ("temp","heating","cooling"))]
    x = raw[cols]
    y = ref.load_table(ref.REFERENCE/"validation.csv.gz").loc[x.index, "target"].to_numpy()
    queries = []
    for group, directory in zip(SPLITS, (local,shift), strict=True):
        query = read(directory/"test.csv.gz").drop(columns="order")
        if set(query.index.get_level_values("cell")) != set(SPLITS[group]) or list(query) != cols:
            raise ValueError(f"Unexpected data in {directory}")
        queries.append(query)
    query = pd.concat(queries, verify_integrity=True).rename_axis(index=ref.KEY)
    if len(cols) != 72 or x.shape != (17559,72):
        raise ValueError("Check common input schema")
    cfg = dict(train=list(ref.FOLDS), tests=SPLITS, epoch=epoch, weights=weights,
               seeds=list(ref.SEEDS), features=cols, selection=digest(ROOT/"selection.json"),
               code=digest(__file__), n=len(query))
    out.mkdir(exist_ok=True,parents=True)
    with (out/"plan.json").open("x", encoding="utf-8") as file:
        json.dump(cfg,file,indent=2)
    hashes = {}
    for seed in ref.SEEDS:
        frame = source_model(x,y,query,seed,epoch)
        frame["expanded"] = combine(frame,weights)
        path = out/f"pred_{seed}.csv.gz"
        frame.rename_axis(index=["cell","row"]).to_csv(path)
        hashes[path.name] = digest(path)
        print("Saved",seed,len(frame),flush=True)
    (out/"seal.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")


def score(out):
    cfg = json.loads((out/"plan.json").read_bytes())
    selection = json.loads((ROOT/"selection.json").read_bytes())
    # The first export predates the float32 CSV readback fix. Its fitting code is identical.
    from hashlib import sha256
    before_score = Path(__file__).read_bytes().replace(b"\r\n", b"\n").split(b"def score(out)")[0]
    original = (cfg["code"] == "7c11b2f217c92be5bf53c555fb29ea6b23f8f8f4c37eaec5f5bcb2358a9f80cd"
                and sha256(before_score).hexdigest() == "b9306e3aa4b2454e3d90580982592dc5610b8ab7b6c7e486b2322a2047ece9be")
    if (cfg["weights"] != selection["weights"]["expanded"] or not (original or cfg["code"] == digest(__file__))
            or cfg["selection"] != digest(ROOT/"selection.json") or cfg["tests"] != SPLITS
            or cfg["train"] != list(ref.FOLDS) or cfg["seeds"] != list(ref.SEEDS)):
        raise ValueError("Unexpected transfer protocol")
    predictions = []
    hashes = json.loads((out/"seal.json").read_bytes())
    for seed in ref.SEEDS:
        path = out/f"pred_{seed}.csv.gz"
        if digest(path) != hashes[path.name]:
            raise ValueError("Changed predictions")
        frame = read(path)
        frame["zhang"] = frame.zhang.astype("float32")
        if len(frame) != cfg["n"] or not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Invalid transfer predictions")
        np.testing.assert_allclose(frame.expanded, combine(frame,cfg["weights"]),atol=1e-12,rtol=0)
        if predictions:
            pd.testing.assert_index_equal(predictions[0].index,frame.index)
        predictions.append(frame)
    rows = []
    for group, ids in SPLITS.items():
        labels = read(ROOT.parents[1]/group/"results/test_targets.csv.gz").target
        if set(labels.index.get_level_values("cell")) != set(ids) or not (labels>0).all():
            raise ValueError(f"Unknown test partition {group}")
        for seed, table in enumerate(predictions):
            for cell, target in labels.groupby(level="cell"):
                pred = table.loc[target.index]
                for name in pred:
                    error = pred[name] - target
                    rows.append(dict(group=group,cell=cell,model=name,seed=seed,rows=len(target),
                                     rmse_pp=100*np.sqrt((error**2).mean()),
                                     mape_pct=100*(error/target).abs().mean()))
    scores = pd.DataFrame(rows)
    macro = scores.groupby(["group","model","seed"],as_index=False).agg(
        rows=("rows","sum"), rmse_pp=("rmse_pp","mean"), mape_pct=("mape_pct","mean"))
    joint = pd.concat([scores, macro.assign(cell="macro")],ignore_index=True)
    return joint.groupby(["group","cell","model"],as_index=False)[["rows","rmse_pp","mape_pct"]].median()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["predict","score","check"])
    cli.add_argument("--data",type=Path,default=Path("Data/cache/frontier"))
    cli.add_argument("--local",type=Path,default=Path("runs/cx2_data"))
    cli.add_argument("--shift",type=Path,default=Path("runs/cx2_shift"))
    cli.add_argument("--out",type=Path,default=OUT)
    args = cli.parse_args()
    if args.stage=="predict":
        torch.backends.cudnn.deterministic = True
        torch.set_num_threads(2)
        with threadpool_limits(2):
            predict(args.data,args.local,args.shift,args.out)
    else:
        summary = score(args.out)
        if args.stage=="check":
            pd.testing.assert_frame_equal(pd.read_csv(args.out/"summary.csv"),summary,atol=1e-10,rtol=0)
        else:
            summary.to_csv(args.out/"summary.csv",index=False)
        print(summary.round(5).to_string(index=False))
