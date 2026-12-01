"""Refit online sequence models and old + new blends on each published Peng split."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from benchmarks.peng_capacity_plateau import FAMILIES, fold_data, run, sweep
from soh.architecture_search import summarize
from soh.blend_selection import cell_bagged_weights
from soh.peng_data import article_archive, cell_rows, nominal_capacity, read_cells, source_folds, split_paths, targets
from soh.soh_models import pinned_kan
from soh.xjtu.xjtu_peng2026_benchmark import author_api


KEY = ["cell", "original_row"]


def validation_score(ids, target, pred):
    metrics, _ = summarize(ids, target, np.asarray(pred))
    return np.sqrt(metrics["macro_rmse_pp"]*metrics["macro_mape_pct"])


def mix(frame, weights):
    return sum(frame[k].to_numpy()*w for k, w in weights.items())


def freeze_blend(frame, pool, old, neural, tabm):
    ids, y = frame.cell.to_numpy(), frame.target.to_numpy()
    weights = cell_bagged_weights(frame[pool], y, ids)
    mixed = {k: float(w) for k, w in zip(pool, weights, strict=True) if w > 0}
    options = {"incumbent":old, "neural":neural}
    if tabm in mixed and len(mixed) == 5:
        for drop in mixed:
            if drop != tabm:
                options["mixed_without_"+drop] = {k:w/(1-mixed[drop]) for k,w in mixed.items() if k != drop}
    else:
        options["mixed"] = mixed
    costs = {k:float(validation_score(ids, y, mix(frame, w))) for k,w in options.items()}
    winner = min(options, key=costs.get)
    return options[winner], winner, costs


def unit_run(unit, dataset, batch, args, record, author, kan, incumbent):
    folder = args.output/unit
    folder.mkdir(exist_ok=True, parents=True)
    refdir, tabdir = args.reference/unit, args.tabm/unit
    protocol = json.loads((refdir/"selection.json").read_bytes())
    paths, test_paths = split_paths(args.sources/"wang_pinn4soh_full/data",dataset,batch,record,author)
    nominal = nominal_capacity(dataset,batch,author)
    train = read_cells(paths,record,author)
    ids, rows = cell_rows(train)
    y = targets(train,nominal)
    old = pd.read_csv(refdir/"oof_predictions.csv.gz")
    t = pd.read_csv(tabdir/"oof.csv.gz")
    if not old[KEY].equals(t[KEY]) or json.loads((tabdir/"folds.json").read_bytes()) != protocol["folds"]:
        raise ValueError("OOF battery, cycle, or fold mismatch")
    np.testing.assert_array_equal(old.cell,ids)
    np.testing.assert_array_equal(old.original_row,rows)
    np.testing.assert_allclose(old.target,y,rtol=0,atol=1e-8)
    np.testing.assert_allclose(t.target,y,rtol=0,atol=1e-8)
    tm = incumbent["tabm"]
    old[tm] = t[tm]
    if unit == "XJTU-2C" and args.first_run:
        fit_folder = args.first_run
        neural = json.loads((fit_folder/"selection.json").read_bytes())
    else:
        fit_folder = folder
        folds = []
        for (source,valid),expected in zip(source_folds(train),protocol["folds"],strict=True):
            if [c.cell_id for c in source] != expected["source"] or [c.cell_id for c in valid] != expected["valid"]:
                raise ValueError("Fold roster mismatch")
            mask = np.isin(ids,expected["valid"])
            np.testing.assert_array_equal(ids[mask],cell_rows(valid)[0])
            folds.append((mask,fold_data(source,valid,author,0,expected,nominal)))
        neural = sweep(SimpleNamespace(device=args.device,output=fit_folder),folds,ids,y,kan)
        del folds
    for f in FAMILIES:
        old[f] = np.load(fit_folder/f"{f}_{neural['widths'][f]}_oof.npy",allow_pickle=False)
    pool = sorted(set(protocol["refit"]) | {tm,*FAMILIES})
    winner,strategy,costs = freeze_blend(old,pool,incumbent["cell_bagged"],neural["weights"],tm)
    plan = dict(unit=unit,widths=neural["widths"],weights=winner,selection=strategy,costs=costs,
                incumbent=incumbent["cell_bagged"],neural=neural["weights"],candidates=pool)
    lock = folder/"blend.json"
    if lock.exists() and json.loads(lock.read_bytes()) != plan:
        raise ValueError("Existing plan differs; choose a fresh output directory")
    lock.write_text(json.dumps(plan,indent=2)+"\n",encoding="utf8")
    test = read_cells(test_paths,record,author)
    test_ids,test_rows = cell_rows(test)
    truth = targets(test,nominal)
    contexts = json.loads((refdir/"contexts.json").read_bytes())
    base = pd.read_csv(refdir/"test_predictions.csv.gz")
    tab = pd.read_csv(tabdir/"test_predictions.csv.gz")
    if not base[["seed",*KEY]].equals(tab[["seed",*KEY]]):
        raise ValueError("Test key mismatch")
    np.testing.assert_allclose(base.target,tab.target,atol=1e-8,rtol=0)
    base[tm] = tab.tabm
    scores, traces = [],[]
    for seed in range(5):
        frame = base.loc[base.seed == seed].copy()
        np.testing.assert_array_equal(frame.cell,test_ids)
        np.testing.assert_array_equal(frame.original_row,test_rows)
        np.testing.assert_allclose(frame.target,truth,atol=1e-8,rtol=0)
        if unit == "XJTU-2C" and args.first_run:
            saved = pd.read_csv(fit_folder/f"test_predictions_{seed}.csv.gz")
            if not saved[KEY].reset_index(drop=True).equals(frame[KEY].reset_index(drop=True)):
                raise ValueError("Reused prediction keys differ")
            np.testing.assert_allclose(saved.target,truth,atol=1e-8,rtol=0)
            for f in FAMILIES:
                frame[f] = saved[f].to_numpy()
        else:
            fold = fold_data(train,test,author,seed,contexts[str(seed)],nominal)
            for f in FAMILIES:
                frame[f] = run(f,neural["widths"][f],fold,kan,args.device,seed)
        frame["incumbent"] = mix(frame,incumbent["cell_bagged"])
        np.testing.assert_allclose(frame.incumbent,tab.loc[tab.seed==seed,"new_cell_bagged"],atol=2e-8,rtol=0)
        frame["selected"] = mix(frame,winner)
        frame["equal_neural"] = frame[list(FAMILIES)].mean(axis=1)
        frame["weighted_neural"] = mix(frame,neural["weights"])
        names = [*FAMILIES,"incumbent","selected","equal_neural","weighted_neural"]
        for name in names:
            metrics,_ = summarize(test_ids,truth,frame[name].to_numpy())
            scores.append(dict(unit=unit,seed=seed,model=name,**metrics))
        traces.append(frame[["seed",*KEY,"target",*names]])
    pd.concat(traces).to_csv(folder/"test_predictions.csv.gz",index=False)
    pd.DataFrame(scores).to_csv(folder/"by_seed.csv",index=False)
    print(f"Completed {unit}: {strategy} {winner}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sources","reference","tabm","output"):
        parser.add_argument("--"+arg,required=True,type=Path)
    parser.add_argument("--first-run",type=Path)
    parser.add_argument("--units",nargs="+")
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = args.sources/"peng_srl_soh"
    author = author_api(folder.resolve())
    archive = article_archive(folder)[0]
    kan = pinned_kan(args.sources/"pikan")
    incumbent = {r["unit"]:r for r in json.loads((args.tabm/"selection.json").read_bytes())}
    for unit,dataset,batch in author.data.FIT_UNITS:
        if args.units and unit not in args.units:
            continue
        if (args.output/unit/"by_seed.csv").exists():
            continue
        print("Starting",unit,flush=True)
        unit_run(unit,dataset,batch,args,archive[unit],author,kan,incumbent[unit])


if __name__ == "__main__":
    main()
