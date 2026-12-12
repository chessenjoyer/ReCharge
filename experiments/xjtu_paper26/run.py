"""Cross-cell validation and refit without test capacities. Run score separately."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.charge_pinn.run import charge_table, CHECKPOINTS
from experiments.charge_pinn.score import verify
from experiments.xjtu_frontier import run_charge as ref
from soh.online.selection import metrics
from soh.peng import charge_attention
from . import models

WINDOW = 10
BATCH = 2048
DEV_SEED = 42


def digest(path):
    data = Path(path).read_bytes()
    if Path(path).suffix == ".py":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def sources():
    files = [__file__, models.__file__, charge_attention.__file__, ref.__file__,
             ref.RESULTS / "alignment.csv.gz", ref.REFERENCE / "validation.csv.gz"]
    return {Path(p).name: digest(p) for p in files}


def windows(table, mean, scale):
    x = ((table.to_numpy() - mean) / scale).clip(-6, 6).astype("float32")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    out = np.empty((len(x), WINDOW, x.shape[1]), dtype=x.dtype)
    for _, positions in table.groupby(level="cell", sort=False).indices.items():
        rows = table.index.get_level_values("original_row")[positions]
        if not rows.is_monotonic_increasing or rows.has_duplicates:
            raise ValueError("Expected strictly ordered observations per cell")
        lag = np.arange(WINDOW - 1, -1, -1)
        ix = np.maximum(0, np.arange(len(positions))[:, None] - lag)
        out[positions] = x[positions[ix]]
    return out


def arrays(train, query):
    cells = train.index.get_level_values("cell")
    if not set(cells).isdisjoint(query.index.get_level_values("cell")):
        raise ValueError("Cell overlap")
    if not train.columns.equals(query.columns):
        raise ValueError("Incompatible inputs")
    values = train.to_numpy()
    mean = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 1.e-6)
    return windows(train, mean, scale), windows(query, mean, scale)


def fit(name, train, target, query, seed, checkpoints):
    x, q = arrays(train, query)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    net = models.MODELS[name](x.shape[-1]).to(device)
    params = sum(p.numel() for p in net.parameters())
    cells = train.index.get_level_values("cell")
    weights = 1 / cells.value_counts().loc[cells].to_numpy()
    weights /= weights.mean()
    center, sd = target.mean(), target.std()
    x, y, w, q = [torch.as_tensor(data, dtype=torch.float32, device=device)
                  for data in [x, (target-center)/sd, weights, q]]
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001,
                                  fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CHECKPOINTS[-1], eta_min=.0001)
    predictions = {}
    for epoch in range(1, max(checkpoints) + 1):
        net.train()
        for ids in torch.randperm(len(x), device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            error = net(x[ids]) - y[ids]
            loss = (w[ids] * error.square()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        schedule.step()
        if epoch in checkpoints:
            net.eval()
            with torch.inference_mode():
                pred = torch.cat([net(batch) for batch in q.split(BATCH)])
                predictions[epoch] = (pred * sd + center).cpu().numpy()
    result = pd.DataFrame(predictions, index=query.index)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite prediction")
    return result, params


def validate(name, train, y, folder):
    folds = train.index.get_level_values("cell").map(ref.FOLDS)
    parts = []
    for fold in sorted(folds.unique()):
        valid = folds == fold
        start = perf_counter()
        pred, params = fit(name, train[~valid], y[~valid], train[valid], DEV_SEED, CHECKPOINTS)
        parts.append(pred)
        print(name, "fold", fold, len(pred), "seconds", round(perf_counter()-start, 1), flush=True)
    oof = pd.concat(parts, verify_integrity=True).loc[train.index]
    cells = train.index.get_level_values("cell")
    curve = [{"epoch": e, **metrics(oof[e].to_numpy()-y, y, cells)} for e in CHECKPOINTS]
    best = min(curve, key=lambda row: row["rmse_pp"])
    oof.to_csv(folder / "validation.csv.gz")
    pd.DataFrame(curve).to_csv(folder / "epochs.csv", index=False)
    plan = dict(model=name, validation=best, params=params, features=list(train), window=WINDOW,
                batch_size=BATCH, dev_seed=DEV_SEED, seeds=list(ref.SEEDS), folds=ref.FOLDS,
                test_cells=ref.TEST, source=sources(), oof_sha256=digest(folder / "validation.csv.gz"))
    with (folder / "plan.json").open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)
    print(name, "fixed", best, params, flush=True)


def check(name, folder):
    plan = verify(folder)
    if (plan["source"] != sources() or plan["test_cells"] != ref.TEST
            or plan["folds"] != ref.FOLDS or plan["model"] != name
            or plan["oof_sha256"] != digest(folder / "validation.csv.gz")
            or plan["seeds"] != list(ref.SEEDS)):
        raise ValueError("Protocol changed")
    return plan


def run(methods, data, out):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    train = charge_table(data, ref.FOLDS)
    labels = ref.load_table(ref.REFERENCE / "validation.csv.gz")
    pd.testing.assert_index_equal(train.index.sort_values(), labels.index.sort_values())
    y = labels.loc[train.index, "target"].to_numpy()
    print("development", train.shape, "cuda", torch.cuda.is_available(), flush=True)
    for name in methods:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "plan.json").exists():
            validate(name, train, y, folder)
        check(name, folder)
    query = charge_table(data, ref.TEST)
    for name in methods:
        folder = out / name
        plan = check(name, folder)
        epoch = plan["validation"]["epoch"]
        for seed in plan["seeds"]:
            path = folder / f"pred_{seed}.csv.gz"
            if path.exists():
                continue
            start = perf_counter()
            out_frame, _ = fit(name, train, y, query, seed, [epoch])
            out_frame.rename(columns={epoch: "pred"}).to_csv(path)
            print(name, "seed", seed, "seconds", round(perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=list(models.MODELS), default=list(models.MODELS))
    parser.add_argument("--data", type=Path, default=Path("Data/cache/frontier"))
    parser.add_argument("--out", type=Path, default=Path("runs/paper26"))
    args = parser.parse_args()
    run(args.methods, args.data, args.out)
