"""IAW-PI-EKAN in the same charge-only comparison, using the upstream trainer."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .run import CHECKPOINTS, DEV_SEED, charge_table, ref, training_arrays
from .authors import BATCH_SIZE, EPOCHS
from .score import metrics, verify


def backward(model, pairs, labels, mask):
    model.zero_grad(set_to_none=True)
    u, f = model.compute_pde_residual(pairs)
    u1, u2 = u.chunk(2)
    y1, y2 = labels.chunk(2)
    valid = torch.cat((mask, mask))
    data = ((u-labels).square() * valid).sum() / valid.sum()
    pde = (f.square() * valid).sum() / valid.sum()
    direction = (model.relu((u2-u1)*(y1-y2)) * mask).sum() / mask.sum()
    loss, *_ = model.compute_adaptive_loss(data, pde, direction)
    reg = model.solution_u.regularization_loss() + model.dynamical_F.regularization_loss()
    (loss + model.args.kan_regularization_weight*reg).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), model.args.gradient_clip_norm)


def fit(train, target, query, seed, epochs):
    from main_pi_ekan import Config
    from util.training import PIEKANTrainer

    x, left, q = training_arrays(train, query)
    cfg = Config()
    width = train.shape[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.update_from_main(input_dim=width, kan_hidden_layers=[width, 20, 1],
                         F_input_dim=2*width+1, batch_size=BATCH_SIZE, epochs=EPOCHS,
                         iter_per_epoch=(len(left)+BATCH_SIZE-1)//BATCH_SIZE, device=device)
    model = PIEKANTrainer(cfg, seed=seed)
    xt, y, test = [torch.as_tensor(a, dtype=torch.float32, device=device)
                   for a in (x, target[:, None], q)]
    start = torch.as_tensor(left, dtype=torch.long, device=device)
    pairs = torch.empty(2*BATCH_SIZE, width, device=device)
    labels = torch.empty(2*BATCH_SIZE, 1, device=device)
    mask = torch.empty(BATCH_SIZE, 1, device=device)
    pos = torch.arange(BATCH_SIZE, device=device)
    n = len(left)
    graph = None
    predictions = {}
    for epoch in range(1, max(epochs)+1):
        model.train()
        shuffled = start[torch.randperm(n, device=device)]
        shuffled = torch.cat((shuffled, shuffled[:(-n) % BATCH_SIZE]))
        for offset in range(0, n, BATCH_SIZE):
            ids = shuffled[offset:offset+BATCH_SIZE]
            ix = torch.cat((ids, ids+1))
            pairs.copy_(xt[ix])
            labels.copy_(y[ix])
            mask[:, 0] = pos < n-offset
            if device == "cuda" and epoch >= 2:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        backward(model, pairs, labels, mask)
                graph.replay()
            else:
                backward(model, pairs, labels, mask)
            model.optimizer_main.step()
            model.optimizer_aux.step()
            model.scheduler.step()
        if epoch in epochs:
            model.eval()
            with torch.no_grad():
                predictions[epoch] = model(test).flatten().cpu().numpy()
    result = pd.DataFrame(predictions, index=query.index)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite model output")
    return result, sum(p.numel() for p in model.parameters()), n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../output/online_frontier/check_data"))
    parser.add_argument("--source", type=Path, default=Path("../artifacts/article_sources/upstream_pi_ekan"))
    parser.add_argument("--out", type=Path, default=Path("../output/charge_pinn/yohannes"))
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(args.source.resolve()))
    torch.set_num_threads(2)
    train = charge_table(args.data, ref.FOLDS)
    reference = ref.load_table(ref.REFERENCE / "validation.csv.gz")
    pd.testing.assert_index_equal(reference.index.sort_values(), train.index.sort_values())
    target = reference.loc[train.index, "target"].to_numpy()
    cells = train.index.get_level_values("cell")
    folds = cells.map(ref.FOLDS)
    files = [args.source / p for p in ("main_pi_ekan.py", "model/pi_ekan.py", "util/util.py", "util/training.py")]
    files.extend([Path(__file__), Path(__file__).with_name("run.py"), ref.RESULTS / "alignment.csv.gz"])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    hashes.update(ref.fingerprint())
    if not (folder / "plan.json").exists():
        parts, details = [], []
        for f in sorted(set(folds)):
            clock = perf_counter()
            held = folds == f
            pred, params, n = fit(train[~held], target[~held], train[held], DEV_SEED, CHECKPOINTS)
            parts.append(pred)
            details.append(dict(fold=int(f), pairs=n, training_rows=int((~held).sum()), query_rows=int(held.sum())))
            print(details[-1], round(perf_counter()-clock, 2), "s", flush=True)
        oof = pd.concat(parts, verify_integrity=True).loc[train.index]
        curve = [{"epoch": e, **metrics(oof[e].to_numpy()-target, target, cells)} for e in CHECKPOINTS]
        best = min(curve, key=lambda a: a["rmse_pp"])
        plan = dict(validation=best, params=params, dev_seed=DEV_SEED, seeds=list(ref.SEEDS),
                    batch_size=BATCH_SIZE, folds=details, source=hashes, features=list(train))
        oof.to_csv(folder / "validation.csv.gz")
        pd.DataFrame(curve).to_csv(folder / "epochs.csv", index=False)
        with (folder / "plan.json").open("x", encoding="utf-8") as file:
            json.dump(plan, file, indent=2)
        print("Selected", best, flush=True)
    plan = verify(folder)
    if plan["source"] != hashes or plan["features"] != list(train):
        raise ValueError("Training source changed")
    query = charge_table(args.data, ref.TEST)
    epoch = plan["validation"]["epoch"]
    for seed in plan["seeds"]:
        path = folder / f"pred_{seed}.csv.gz"
        if path.exists():
            continue
        clock = perf_counter()
        pred, _, n = fit(train, target, query, seed, [epoch])
        pred.rename(columns={epoch: "pred"}).to_csv(path)
        print("Fitted", seed, n, "pairs", round(perf_counter()-clock, 2), "s", flush=True)


if __name__ == "__main__":
    main()
