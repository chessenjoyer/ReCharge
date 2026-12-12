"""Fit one exploratory three-component combination from validation forecasts only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.charge_pinn.score import verify as verify_epoch
from experiments.online_challenge.compare import aligned, check_paired
from experiments.xjtu_frontier import run_charge as ref
from experiments.xjtu_paper26.run import check as verify_cnn
from soh.online.selection import metrics, select
from .protocol import HERE, digest, verify
from .train import sources

ROOT = HERE / "results"
PREVIOUS = HERE.parent / "online_challenge/predictions"
CNN = ("liang", "plain", "zhang")
SINGLE = (*CNN, "sc_pinn", "gru")
PAIRED = ("pgkan", "liu", "yohannes", "wang")


def locations(root=ROOT, cnn=None):
    cnn = cnn or HERE.parent / "xjtu_paper26/results"
    return {**{k: cnn/k for k in CNN}, **{k: root/k for k in ("sc_pinn", "gru", "pgkan")},
            **{k: HERE.parent/"charge_pinn/results"/k for k in ("liu", "yohannes", "wang")}}


def net_plan(name, folder):
    if name in CNN:
        return verify_cnn(name, folder)
    plan = verify_epoch(folder)
    if name in ("pgkan", "sc_pinn", "gru"):
        if plan["method"] != name or plan["source"] != sources(name):
            raise ValueError(f"{name} source or model changed")
    if plan["seeds"] != list(ref.SEEDS) or plan["dev_seed"] != 42:
        raise ValueError(f"Unknown seeds for {name}")
    return plan


def choose(paths):
    protocol = verify()
    dev = ref.load_table(ref.REFERENCE/"validation.csv.gz")
    ids = dev.index.get_level_values("cell")
    if set(ids) != set(ref.FOLDS) or len(dev) != protocol["development_rows"]:
        raise ValueError("Wrong validation rows")
    np.testing.assert_array_equal(dev.fold, ids.map(ref.FOLDS))
    frozen = ref.check_plan(ref.RESULTS)
    if frozen["source"] != ref.fingerprint():
        raise ValueError("ReCharge source changed")
    pair = check_paired(PREVIOUS, dev)
    plans = {k:net_plan(k, folder) for k,folder in paths.items()}
    y = dev.target.to_numpy()
    oof = aligned(ref.RESULTS/"validation.csv.gz", dev.index)[list(frozen["weights"])].copy()
    for name in SINGLE:
        epoch = plans[name]["validation"]["epoch"]
        table = aligned(paths[name]/"validation.csv.gz", dev.index)
        oof[name] = table[str(epoch)].to_numpy().astype("float32").astype(float)
    pick = select(oof, y)
    val = {name: metrics(oof[name].to_numpy()-y, y, ids) for name in oof}
    val.update({k: p["validation"] for k, p in plans.items()})
    val.update(recharge=frozen["validation"], recharge_pairs=pair["validation"],
               expanded=pick["validation"])
    return dict(protocol=digest(HERE/"protocol.json"), candidates=list(oof),
                weights={"recharge":frozen["weights"], "recharge_pairs":pair["weights"],
                         "expanded":pick["weights"]}, validation=val,
                best_external=min(SINGLE, key=lambda k:val[k]["rmse_pp"]),
                best_pair=min(PAIRED, key=lambda k:val[k]["rmse_pp"]),
                validation_files={k:digest(f/"validation.csv.gz") for k,f in paths.items()})


def verify_plan(path, selection):
    fixed = json.loads(path.read_bytes())
    for k in ("weights","candidates","protocol","best_external","best_pair","validation_files"):
        if fixed[k] != selection[k]:
            raise ValueError(f"Modified validation plan: {k}")
    if fixed["validation"].keys() != selection["validation"].keys():
        raise ValueError("Changed validation models")
    for key, scores in selection["validation"].items():
        for metric, value in scores.items():
            np.testing.assert_allclose(fixed["validation"][key][metric], value, atol=1e-10,rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cnn", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark26"))
    args = parser.parse_args()
    plan = choose(locations(args.root, args.cnn))
    args.out.mkdir(exist_ok=True,parents=True)
    file = args.out / "selection.json"
    if file.exists():
        verify_plan(file, plan)
    else:
        with file.open("x", encoding="utf-8") as output:
            json.dump(plan, output, indent=2)
    print(plan["weights"], plan["validation"]["expanded"])
