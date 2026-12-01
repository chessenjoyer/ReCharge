"""Train-only scaled regressors and causal filters on six prespecified Peng cohorts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.signal import lfilter
from scipy.spatial.distance import cdist, pdist
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from threadpoolctl import threadpool_limits

from soh.architecture_search import summarize
from soh.constants import XJTU_PENG2026_COMMIT
from soh.cycle_data import verify_commit
from soh.peng_data import (WANG_DATA_COMMIT, article_archive, cell_rows, nominal_capacity,
                           read_cells, source_folds, split_paths, targets)
from soh.xjtu.xjtu_peng2026_benchmark import author_api

UNITS = ("XJTU-2C", "XJTU-3C", "XJTU-RW", "TJU-1", "TJU-3", "MIT")
KEY = ["cell", "original_row"]
# View, kernel bandwidth multiplier, ridge penalty. All candidates use the same label budget.
KERNELS = {"krr_raw": ("raw", 1., .025), "krr_history": ("history", 1., .025),
           "krr_local": ("history", .35, .01), "krr_smooth": ("history", 2., .1)}
MODELS = (*KERNELS, "extra_history")
EXTENDED = ("gbdt_raw", "gbdt_srl", "gbdt_history", "quadratic_raw")
SPANS = (1, 5, 15, 45)
FRACTIONS = (0., .15, .35, .6, 1.)
MEASURES = ["macro_rmse_pp", "macro_mape_pct"]


def ema(x, span):
    alpha = 2 / (1 + span)
    return lfilter([alpha], [1., alpha - 1], x - x[0], axis=0) + x[0]


def features(cells, view):
    blocks = []
    for cell in cells:
        signal = cell.X
        cols = [signal, np.log1p(cell.rows)[:, None]]
        if view == "history":
            slow = ema(signal, 24)
            cols.extend([slow, signal - ema(signal, 5), slow - signal[:1]])
        blocks.append(np.column_stack(cols))
    return np.concatenate(blocks)


def forecasts(source, query, nominal, author, seed, names, expected):
    y = targets(source, nominal)
    ids, _ = author.subsample(np.arange(len(y)), y, author.context_cap, seed)
    digest = hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
    if (digest, len(ids)) != (expected["sample_sha256"], expected["rows"]):
        raise ValueError("Training context differs from the released run")
    output = {}
    paper_models = sorted(set(names) & set(EXTENDED))
    if paper_models:
        raw = np.concatenate([c.X for c in source])
        scaler = MinMaxScaler(feature_range=(-1, 1)).fit(raw[ids])
        for name in paper_models:
            view = name.split("_")[1]
            def matrix(cells):
                return np.concatenate([author.build_xy(scaler.transform(c.X), view, "scaled200") for c in cells])
            x, z = matrix(source)[ids], matrix(query)
            if name == "quadratic_raw":
                poly = PolynomialFeatures(2, include_bias=False)
                output[name] = Ridge(alpha=.5).fit(poly.fit_transform(x), y[ids]).predict(poly.transform(z))
            else:
                output[name] = author.models["gbdt"](x, y[ids], z, seed)
    for view in ("raw", "history"):
        selected = [n for n in names if n in MODELS and KERNELS.get(n, ("history",))[0] == view]
        if not selected:
            continue
        train = features(source, view)[ids]
        scaler = MinMaxScaler(feature_range=(-1, 1)).fit(train)
        x, z = scaler.transform(train), scaler.transform(features(query, view))
        if "extra_history" in selected:
            tree = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=2, max_features=.85,
                                       n_jobs=2, random_state=seed).fit(x, y[ids])
            output["extra_history"] = tree.predict(z)
        kernels = [n for n in selected if n in KERNELS]
        if not kernels:
            continue
        trend = Ridge(alpha=1.).fit(x, y[ids])
        residual = y[ids] - trend.predict(x)
        d = cdist(x, x, "sqeuclidean")
        bandwidth = max(np.median(pdist(x[::max(1, len(x)//320)], "sqeuclidean")), 1e-8)
        for name in kernels:
            _, width, penalty = KERNELS[name]
            kernel = np.exp(-d / (width * bandwidth))
            kernel.flat[::len(x)+1] += penalty
            weights = cho_solve(cho_factor(kernel), residual)
            output[name] = trend.predict(z)
            for i in range(0, len(z), 512):
                sl = slice(i, i+512)
                output[name][sl] += np.exp(-cdist(z[sl], x, "sqeuclidean") / (width * bandwidth)) @ weights
    return output


def align(frame, index, y):
    frame = frame.set_index(KEY, verify_integrity=True)
    if index.has_duplicates or len(frame) != len(index) or not index.isin(frame.index).all():
        raise ValueError("Different evaluation keys")
    frame = frame.loc[index]
    np.testing.assert_allclose(frame.target, y, atol=1e-8, rtol=0)
    return frame


def smoothed(values, segments, span):
    if span == 1:
        return values
    result = np.empty_like(values)
    for sl in segments:
        fast = ema(values[sl], span)
        # Half of the double-EMA correction reduces lag on a declining trajectory.
        result[sl] = fast + .5 * (fast - ema(fast, span))
    return result


def segments_for(cells, rows):
    starts = np.r_[0, np.flatnonzero(cells[1:] != cells[:-1]) + 1, len(cells)]
    slices = [slice(a,b) for a,b in zip(starts[:-1], starts[1:])]
    if len(slices) != len(np.unique(cells)) or any(np.any(np.diff(rows[s]) <= 0) for s in slices):
        raise ValueError("Expected ordered, contiguous observations per battery")
    return slices


def mixture(weights, candidate, fraction):
    if not fraction:
        return weights.copy()
    if fraction == 1:
        return {candidate: 1.}
    kept = weights.copy()
    while len(kept) + any(k.startswith("tabm_") for k in kept) + 1 > 5:
        del kept[min(kept, key=kept.get)]
    total = sum(kept.values())
    return {**{k: v * (1-fraction) / total for k,v in kept.items()}, candidate: fraction}


def select_unit(unit, source, nominal, author, base, tabm, weights, models):
    ids, rows = cell_rows(source)
    index = pd.MultiIndex.from_arrays([ids, rows], names=KEY)
    y = targets(source, nominal)
    table = align(pd.read_csv(base / "oof_predictions.csv.gz"), index, y)
    extra = align(pd.read_csv(tabm / "oof.csv.gz"), index, y)
    for name in weights:
        if name not in table:
            table[name] = extra[name]
    folds = json.loads((base / "selection.json").read_bytes())["folds"]
    for (training, valid), fold in zip(source_folds(source), folds, strict=True):
        if [c.cell_id for c in training] != fold["source"] or [c.cell_id for c in valid] != fold["valid"]:
            raise ValueError("OOF folds differ")
        subindex = pd.MultiIndex.from_arrays(cell_rows(valid), names=KEY)
        for name, pred in forecasts(training, valid, nominal, author, 0, models, fold).items():
            table.loc[subindex, name] = pred
    if table[list(models)].isna().any().any():
        raise ValueError("Missing OOF prediction")
    segments = segments_for(ids, rows)
    def loss(p):
        error = p - y
        return np.array([np.mean([np.sqrt(np.mean(error[s]**2)) for s in segments]),
                         np.mean([np.mean(np.abs(error[s])/y[s]) for s in segments])])
    baseline = sum(table[k].to_numpy()*v for k,v in weights.items())
    reference = loss(baseline)
    best = dict(unit=unit, weights=weights, span=1, source_objective=1.)
    trials = []
    for name in models:
        for fraction in FRACTIONS:
            if not fraction and name != MODELS[0]:
                continue
            w = mixture(weights, name, fraction)
            p = sum(table[k].to_numpy()*v for k,v in w.items())
            for span in SPANS:
                ratio = loss(smoothed(p, segments, span)) / reference
                cost = float(ratio.mean())
                trials.append(dict(unit=unit, model=name if fraction else "current", fraction=fraction,
                                   span=span, oof_rmse_ratio=ratio[0], oof_mape_ratio=ratio[1]))
                if np.all(ratio <= 1.) and cost < best["source_objective"] - 1e-8:
                    best = dict(unit=unit, weights=w, span=span, source_objective=cost)
    return best, trials


def evaluate(plan, source, test, nominal, author, base, tabm, oldplan):
    cells, rows = cell_rows(test)
    index = pd.MultiIndex.from_arrays([cells, rows], names=KEY)
    segments = segments_for(cells, rows)
    truth = targets(test, nominal)
    traces = pd.read_csv(base / "test_predictions.csv.gz")
    previous = pd.read_csv(tabm / "test_predictions.csv.gz")
    contexts = json.loads((base / "contexts.json").read_bytes())
    report = []
    for seed in range(5):
        table = align(traces[traces.seed == seed], index, truth)
        ref = align(previous[previous.seed == seed], index, truth)
        table[oldplan["tabm"]] = ref.tabm
        original = sum(table[k].to_numpy()*w for k,w in oldplan["cell_bagged"].items())
        np.testing.assert_allclose(original, ref.new_cell_bagged, atol=3e-8, rtol=0)
        w = plan["weights"]
        for k,v in forecasts(source, test, nominal, author, seed, set(w).intersection((*MODELS, *EXTENDED)),
                             contexts[str(seed)]).items():
            table[k] = v
        new = smoothed(sum(table[k].to_numpy()*v for k,v in w.items()), segments, plan["span"])
        for role, pred in (("current", ref.new_cell_bagged.to_numpy()), ("challenger", new)):
            metric, _ = summarize(cells, truth, pred)
            report.append(dict(unit=plan["unit"], seed=seed, model=role, test_cells=len(test), **metric))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("author", "data", "base", "tabm", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--grid", choices=("kernel", "extended"), default="extended")
    args = p.parse_args()
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    author = author_api(args.author.resolve())
    archive, paper = article_archive(args.author)
    units = {u:(d,b) for u,d,b in author.data.FIT_UNITS}
    previous = {x["unit"]:x for x in json.loads((args.tabm/"selection.json").read_bytes())}
    args.output.mkdir(parents=True, exist_ok=False)
    plans, trials, inputs = [], [], {}
    for unit in UNITS:
        dataset, batch = units[unit]
        train, test = split_paths(args.data, dataset, batch, archive[unit], author)
        source = read_cells(train, archive[unit], author)
        q = nominal_capacity(dataset, batch, author)
        models = MODELS if args.grid == "kernel" else (*MODELS, *EXTENDED)
        plan, scores = select_unit(unit, source, q, author, args.base/unit, args.tabm/unit,
                                   previous[unit]["cell_bagged"], models)
        plans.append(plan)
        trials.extend(scores)
        inputs[unit] = source, test, q
        print("OOF", plan, flush=True)
    (args.output/"selection.json").write_text(json.dumps(plans, indent=2)+"\n", encoding="utf8")
    pd.DataFrame(trials).to_csv(args.output/"validation.csv", index=False)
    scores = []
    for plan in plans:
        unit = plan["unit"]
        source, paths, q = inputs[unit]
        scores.extend(evaluate(plan, source, read_cells(paths, archive[unit], author), q, author,
                               args.base/unit, args.tabm/unit, previous[unit]))
        print("Evaluated", unit, flush=True)
    frame = pd.DataFrame(scores)
    frame.to_csv(args.output/"by_seed.csv", index=False)
    current, new = [frame[frame.model == role].groupby("unit")[MEASURES].median() for role in ("current", "challenger")]
    summary = current.add_prefix("current_").join(new.add_prefix("new_")).loc[list(UNITS)]
    for m in MEASURES:
        summary["gain_pct_"+m] = 100 * (1-new[m]/current[m])
    summary["peng_rmse_pp"] = [paper[u]["peng_best_rmse_pp"] for u in summary.index]
    summary.to_csv(args.output/"comparison.csv")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
