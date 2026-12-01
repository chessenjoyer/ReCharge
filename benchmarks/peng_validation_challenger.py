"""Select on battery-held-out predictions, lock all five groups, then score the public test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from benchmarks.peng_online_challenge import segments_for, smoothed
from soh.architecture_search import summarize
from soh.constants import PROCESSED_RESULTS
from soh.peng_data import (article_archive, build_features, cell_rows, nominal_capacity,
                           read_cells, source_bounds, source_folds, split_paths, targets)
from soh.xjtu.xjtu_peng2026_benchmark import author_api


GROUPS = ("XJTU-2C", "XJTU-RW", "XJTU-3C", "TJU-1", "MIT")
KEY = ["cell", "original_row"]
NEW = ["gbdt_raw", "gbdt_srl", "gbdt_history", "extra_history", "local_pls4", "local_pls8"]


def local_pls(x, y, q, dim):
    # Learn a low-dimensional distance from training charges, then fit a local linear response.
    pls = PLSRegression(n_components=dim).fit(x, y)
    z, u = pls.transform(x), pls.transform(q)
    scale = np.maximum(z.std(axis=0), 1e-8)
    z, u = z / scale, u / scale
    nn = NearestNeighbors(n_neighbors=min(96, len(z))).fit(z)
    chunks = []
    for start in range(0, len(u), 256):
        rows = u[start:start+256]
        dist, idx = nn.kneighbors(rows)
        weight = np.exp(-2 * (dist / np.maximum(dist[:, -1:], 1e-8))**2)
        delta = z[idx] - rows[:, None, :]
        design = np.concatenate([np.ones((*idx.shape, 1)), delta], axis=2)
        trans = (design * weight[:, :, None]).transpose(0, 2, 1)
        ridge = np.diag([1e-8] + [.25] * dim)
        coef = np.linalg.solve(trans @ design + ridge, trans @ y[idx, None])
        chunks.append(coef[:, 0, 0])
    return np.concatenate(chunks)


def predict(source, query, author, seed, context, nominal, models):
    if not models:
        return {}
    if {c.cell_id for c in source} & {c.cell_id for c in query}:
        raise ValueError("Training and evaluation batteries overlap")
    y = targets(source, nominal)
    idx, _ = author.subsample(np.arange(len(y)), y, author.context_cap, seed)
    if hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest() != context["sample_sha256"]:
        raise ValueError("Context differs from published split")
    views = {k.split("_", 1)[1] if k.startswith("gbdt_") else "history" for k in models}
    bounds = source_bounds(source)
    a, b = [build_features(c, *bounds, views, author, age_last=False) for c in (source, query)]
    out = {}
    for name in models:
        if name.startswith("gbdt_"):
            view = name.split("_")[1]
            out[name] = author.models["gbdt"](a[view][idx], y[idx], b[view], seed)
        elif name == "extra_history":
            model = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=3, max_features=.8,
                                        n_jobs=2, random_state=seed)
            out[name] = model.fit(a["history"][idx], y[idx]).predict(b["history"])
        else:
            out[name] = local_pls(a["history"][idx], y[idx], b["history"], int(name[-1]))
    return out


def selection(frame, old):
    names = list(dict.fromkeys([*old, "tabpfn_raw", "tabpfn_history", *NEW]))
    spans = [1, 8, 24]
    seg = segments_for(frame.cell.to_numpy(), frame.original_row.to_numpy())
    target = frame.target.to_numpy()
    best, trials = None, []
    for span in spans:
        errors = np.column_stack([smoothed(frame[k].to_numpy(), seg, span)-target for k in names])
        gram = np.stack([errors[s].T @ errors[s] / len(errors[s]) for s in seg])
        def scores(weights):
            return 100*np.sqrt(np.maximum(np.einsum("wi,cij,wj->wc", weights, gram, weights), 0)).mean(axis=1)
        eye = np.eye(len(names))
        old_w = np.array([old.get(k, 0.) for k in names])
        def consider(w, label):
            nonlocal best
            cost = float(scores(w[None, :])[0])
            trials.append({"span": span, "strategy": label, "oof_rmse": cost})
            if best is None or cost < best["oof_rmse"] - 1e-10:
                best = dict(oof_rmse=cost, span=span, weights={k:float(v) for k,v in zip(names,w) if v>0})
        consider(old_w, "previous weights")
        w = eye[np.argmin(scores(eye))]
        consider(w, "best single")
        for _ in range(4):
            # Heads of TabM each count towards the five-component budget.
            active = sum((2 if k.startswith("tabm_") else 1) for k,v in zip(names,w) if v>0)
            options = []
            for j,k in enumerate(names):
                if w[j] or active + (2 if k.startswith("tabm_") else 1) > 5:
                    continue
                t = np.arange(1,100)[:,None]/100
                options.append((1-t)*w+t*eye[j])
            if not options:
                break
            opts = np.vstack(options)
            loss = scores(opts)
            j = np.argmin(loss)
            if loss[j] >= scores(w[None,:])[0] - 1e-10:
                break
            w = opts[j]
            consider(w, "forward blend")
    return best, trials


def write_comparison(output):
    release = pd.read_csv(PROCESSED_RESULTS / "online_neural_blends/comparisons.csv")
    reference = release.loc[release.protocol == "Peng · online"].set_index("group", verify_integrity=True)
    seeds = pd.read_csv(output / "test_by_seed.csv")
    if seeds.duplicated(["group", "seed", "method"]).any() or set(seeds.group) != set(GROUPS):
        raise ValueError("Unexpected test trace")
    summary = reference[["author_paper_rmse", "our_rmse", "our_mape"]].rename(
        columns={"our_rmse": "prior_rmse", "our_mape": "prior_mape"}).copy()
    summary["new_rmse"] = summary.prior_rmse
    summary["new_mape"] = summary.prior_mape
    for group in GROUPS:
        methods = seeds.loc[seeds.group == group]
        for method, names in (("previous", ["prior_rmse", "prior_mape"]),
                              ("validation_selected", ["new_rmse", "new_mape"])):
            data = methods.loc[methods.method == method]
            if set(data.seed) != set(range(5)) or (data.scored_rows != reference.at[group, "rows"]).any():
                raise ValueError(f"Test coverage mismatch for {group}")
            scores = data[["macro_rmse_pp", "macro_mape_pct"]].median().to_numpy()
            if method == "previous":
                np.testing.assert_allclose(summary.loc[group, names], scores, rtol=0, atol=1e-7)
            else:
                summary.loc[group, names] = scores
    summary["selection_run"] = summary.index.isin(GROUPS)
    summary.to_csv(output / "all_groups.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    root, output = args.artifacts, args.output
    output.mkdir(parents=True, exist_ok=True)
    source = root / "article_sources"
    author_dir = source / "peng_srl_soh"
    author = author_api(author_dir.resolve())
    roster, _ = article_archive(author_dir)
    runs, plans, log = {}, {}, []
    for unit in GROUPS:
        print("Validation", unit, flush=True)
        ds, batch = next((d,b) for u,d,b in author.data.FIT_UNITS if u==unit)
        tr, te = split_paths(source/"wang_pinn4soh_full/data",ds,batch,roster[unit],author)
        cells = read_cells(tr,roster[unit],author)
        nominal = nominal_capacity(ds,batch,author)
        ref, tab, nets = (root/k/unit for k in ("soh_peng_full_20261201","soh_peng_tabm_20261201","soh_peng_neural_blends_dec01"))
        old = json.loads((nets/"blend.json").read_bytes())
        folds = json.loads((ref/"selection.json").read_bytes())["folds"]
        if folds != json.loads((tab/"folds.json").read_bytes()):
            raise ValueError("TabM fold mismatch")
        oof = pd.read_csv(ref/"oof_predictions.csv.gz").set_index(KEY,verify_integrity=True)
        keys = pd.MultiIndex.from_arrays(cell_rows(cells),names=KEY)
        if not keys.equals(oof.index):
            raise ValueError("OOF key mismatch")
        np.testing.assert_allclose(oof.target,targets(cells,nominal),atol=1e-8,rtol=0)
        for k in old["weights"]:
            if k.startswith("tabm_"):
                tab_oof = pd.read_csv(tab/"oof.csv.gz").set_index(KEY,verify_integrity=True)
                if not tab_oof.index.equals(keys):
                    raise ValueError("TabM row mismatch")
                oof[k] = tab_oof[k]
            elif k not in oof:
                oof[k] = np.load(nets/f"{k}_{old['widths'][k]}_oof.npy")
        for (train,valid), fold in zip(source_folds(cells),folds,strict=True):
            if [c.cell_id for c in train]!=fold["source"] or [c.cell_id for c in valid]!=fold["valid"]:
                raise ValueError("OOF fold mismatch")
            valid_key = pd.MultiIndex.from_arrays(cell_rows(valid),names=KEY)
            for k,v in predict(train,valid,author,0,fold,nominal,NEW).items():
                oof.loc[valid_key,k] = v
        if not np.isfinite(oof[NEW]).all().all():
            raise ValueError("Incomplete OOF predictions")
        plan, trials = selection(oof.reset_index(),old["weights"])
        plans[unit] = plan
        log.extend(dict(group=unit,**row) for row in trials)
        runs[unit] = cells,te,nominal,ref,tab,nets,old
    lock = output/"validation_selection.json"
    if lock.exists() and json.loads(lock.read_bytes()) != plans:
        raise ValueError("Validation plans differ from existing lock")
    lock.write_text(json.dumps(plans,indent=2),encoding="utf8")
    pd.DataFrame(log).to_csv(output/"validation.csv",index=False)
    results = []
    for unit, plan in plans.items():
        print("Locked test",unit,flush=True)
        cells,te,nominal,ref,tab,nets,old = runs[unit]
        heldout = read_cells(te,roster[unit],author)
        ids,rows = cell_rows(heldout)
        key = pd.MultiIndex.from_arrays([ids,rows],names=KEY)
        seg = segments_for(ids,rows)
        truth = targets(heldout,nominal)
        contexts = json.loads((ref/"contexts.json").read_bytes())
        base, tabular, neural = [pd.read_csv(f/"test_predictions.csv.gz") for f in (ref,tab,nets)]
        for seed in range(5):
            a,b,c = [t.loc[t.seed==seed].set_index(KEY,verify_integrity=True) for t in (base,tabular,neural)]
            for t in (a,b,c):
                if not t.index.equals(key):
                    raise ValueError("Test key mismatch")
                np.testing.assert_allclose(truth,t.target,rtol=0,atol=1e-8)
            for k in old["weights"]:
                if k.startswith("tabm_"):
                    a[k] = b.tabm
                elif k not in a:
                    a[k] = c[k]
            prev = sum(w*a[k].to_numpy() for k,w in old["weights"].items())
            np.testing.assert_allclose(prev,c.selected,atol=2e-8,rtol=0)
            for k,v in predict(cells,heldout,author,seed,contexts[str(seed)],nominal,
                               [k for k in NEW if k in plan["weights"]]).items():
                a[k] = v
            pred = smoothed(sum(w*a[k].to_numpy() for k,w in plan["weights"].items()),seg,plan["span"])
            for method,values in (("previous",prev),("validation_selected",pred)):
                metrics,_ = summarize(ids,truth,values)
                results.append(dict(group=unit,seed=seed,method=method,**metrics))
    pd.DataFrame(results).to_csv(output/"test_by_seed.csv",index=False)
    write_comparison(output)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
