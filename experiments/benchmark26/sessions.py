"""Cross-file chronology is ambiguous on CX2_4. Reset both statistics and windows per log."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.cx2_shift.gap import capped
from experiments.cx2_shift.signals import raw_table
from experiments.long_holdout import source
from experiments.long_holdout.fit import development, read
from experiments.long_holdout.lock import locked
from experiments.long_holdout.signals import feature_rows, history
from soh.online.estimators import network_predictions
from soh.online.selection import combine
from .transfer import ROOT, digest, ref, source_model

OUT = ROOT / "sessions"
SHIFT = ROOT.parents[1] / "cx2_shift/results"


def isolated(raw):
    frames = []
    for sid, block in raw.groupby("session", sort=False):
        if not block.step.eq(2).any():
            continue
        direct = feature_rows(block)
        x = history(direct)
        x.index = pd.Index(direct.row, name="original_row")
        alternative, _ = capped(block)
        alternative.index.name = "original_row"
        pd.testing.assert_index_equal(x.index, alternative.index)
        for version, data in [("raw", x), ("capped", alternative)]:
            # One synthetic group per independent logger stream. IDs never enter the inputs.
            frame = data.assign(cell=f"{version}_{int(sid)}").set_index("cell", append=True)
            frames.append(frame.swaplevel())
    return pd.concat(frames, verify_integrity=True)


def local_predictions(train, query, seed):
    x, y = train
    ids = x.index.get_level_values("cell")
    w = 1 / ids.value_counts().loc[ids].to_numpy()
    w /= w.mean()
    tree = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                             random_seed=seed, thread_count=2, allow_writing_files=False,
                             loss_function="RMSE", verbose=False)
    tree.fit(x, y * 100, sample_weight=w)
    net = network_predictions(x, y, query, w, seed)
    return net["balance_240"], tree.predict(query, thread_count=2) / 100


def predict(data, local, shift, out):
    out.mkdir(exist_ok=True, parents=True)
    spec = json.loads((ROOT / "selection.json").read_bytes())
    controls = locked(source.ROOT / "results", local)
    if controls["weights"] != {"balance_240":1.0}:
        raise ValueError("Unexpected local method")
    query = isolated(raw_table(shift, "CX2_4"))
    local_train = development(local)
    original = read(shift / "test.csv.gz").loc["CX2_4"]
    for prefix in ("raw", "capped"):
        part = query.loc[query.index.get_level_values("cell").str.startswith(prefix)]
        pd.testing.assert_index_equal(part.index.get_level_values(1), original.index, check_names=False)
    x = ref.features(data, ref.FOLDS).loc[:,query.columns]
    y = ref.load_table(ref.REFERENCE/"validation.csv.gz").loc[x.index, "target"].to_numpy()
    if x.shape != (17559,72) or not query.columns.equals(local_train[0].columns):
        raise ValueError("Unexpected feature set")
    plan = dict(weights=spec["weights"]["expanded"], epoch=spec["validation"]["zhang"]["epoch"],
                selection=digest(ROOT/"selection.json"), code=digest(__file__),
                sessions=query.index.get_level_values(0).nunique()//2, inputs=controls["inputs"])
    with (out/"plan.json").open("x", encoding="utf-8") as file:
        json.dump(plan,file,indent=2)
    print(plan, flush=True)
    files = {}
    for seed in ref.SEEDS:
        frame = source_model(x,y,query,seed,plan["epoch"])
        frame["expanded"] = combine(frame,plan["weights"])
        net, tree = local_predictions(local_train,query,seed)
        frame["balance_240"], frame["direct_catboost"] = np.asarray(net), tree
        path = out / f"pred_{seed}.csv.gz"
        frame.reset_index().rename(columns={"cell":"stream","original_row":"row"}).to_csv(path,index=False)
        files[path.name] = digest(path)
        print(seed,len(frame),flush=True)
    (out/"seal.json").write_text(json.dumps(files,indent=2),encoding="utf-8")


def score(out):
    spec = json.loads((ROOT/"selection.json").read_bytes())
    plan = json.loads((out/"plan.json").read_bytes())
    if (plan["code"] != digest(__file__) or plan["selection"] != digest(ROOT/"selection.json")
            or plan["weights"] != spec["weights"]["expanded"]
            or plan["epoch"] != spec["validation"]["zhang"]["epoch"]):
        raise ValueError("Changed implementation or model choice")
    seal = json.loads((out/"seal.json").read_bytes())
    y = read(SHIFT/"test_targets.csv.gz").target
    records = []
    local = pd.read_csv(SHIFT/"predictions.csv.gz",float_precision="round_trip")
    for seed in ref.SEEDS:
        path = out / f"pred_{seed}.csv.gz"
        if digest(path) != seal[path.name]:
            raise ValueError("Forecast hash mismatch")
        frame = pd.read_csv(path,float_precision="round_trip")
        frame["zhang"] = frame.zhang.astype("float32")
        np.testing.assert_allclose(frame.expanded, combine(frame,plan["weights"]),atol=1e-12,rtol=0)
        fixed = ROOT/"transfer"/path.name
        if digest(fixed) != json.loads((ROOT/"transfer/seal.json").read_bytes())[path.name]:
            raise ValueError("Changed CX2_8 predictions")
        other = local[local.seed == seed].set_index(["cell","row"]).loc["CX2_8"].copy()
        other["expanded"] = read(fixed).loc["CX2_8"].expanded
        for mode, part in frame.groupby(frame.stream.str.split("_").str[0]):
            for cell, pred in [("CX2_4", part.set_index("row", verify_integrity=True)), ("CX2_8", other)]:
                target = y.loc[cell]
                for model in ["expanded","balance_240","direct_catboost"]:
                    err = pred.loc[target.index,model] - target
                    if not np.isfinite(err).all():
                        raise ValueError("Nonfinite error")
                    records.append(dict(mode=mode, seed=seed, cell=cell, model=model, n=len(err),
                                        rmse_pp=100*np.sqrt((err**2).mean()),
                                        mape_pct=100*(err/target).abs().mean()))
    scores = pd.DataFrame(records)
    macro = scores.groupby(["mode","seed","model"],as_index=False).agg(
        n=("n","sum"), rmse_pp=("rmse_pp","mean"), mape_pct=("mape_pct","mean"))
    joint = pd.concat([scores, macro.assign(cell="macro")],ignore_index=True)
    return joint.groupby(["mode","cell","model"],as_index=False)[["n","rmse_pp","mape_pct"]].median()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["predict","score","check"])
    cli.add_argument("--data",type=Path,default=Path("Data/cache/frontier"))
    cli.add_argument("--local",type=Path,default=Path("runs/cx2_data"))
    cli.add_argument("--shift",type=Path,default=Path("runs/cx2_raw_shift"))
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
