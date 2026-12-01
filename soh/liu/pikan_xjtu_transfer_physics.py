"""Transfer across observed XJTU batteries and tune Opt with battery-disjoint OOF predictions."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from types import SimpleNamespace

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import TensorDataset

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts
from soh.liu.pikan_author_honest_blends import adjacent_pairs, fused_epoch, offline_minmax, smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_group_ensembles import EnsembleSearch, is_pikan, write_json
from soh.liu.pikan_validation_upgrade import exact_recipe, stable_gain
from soh.liu.pikan_xjtu_batch_improvement import (
    available_folds,
    dataset,
    old_candidates,
    read_cache,
    scheduled_forecast,
    sensor_features,
    weighted_forecast,
)
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_cellwise_upgrade import poly_ridge
from soh.constants import (
    CAUSAL_BLEND_SEARCH_CHARGE as CHARGE,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    XJTU_BATCH_IMPROVEMENT_CYCLE_ADAPTIVE as CYCLE_ADAPTIVE,
    XJTU_BATCH_IMPROVEMENT_GROUPS as GROUPS,
    XJTU_BATCH_IMPROVEMENT_NEW_OPT as NEW_OPT,
    XJTU_BATCH_IMPROVEMENT_OUT as PREVIOUS,
    XJTU_BATCH_IMPROVEMENT_TRACKS as TRACKS,
    XJTU_TRANSFER_PHYSICS_CV_MODELS as CV_MODELS,
    XJTU_TRANSFER_PHYSICS_EPOCHS as EPOCHS,
    XJTU_TRANSFER_PHYSICS_LAST as LAST,
    XJTU_TRANSFER_PHYSICS_LOCAL as LOCAL,
    XJTU_TRANSFER_PHYSICS_LOSS_GRID as LOSS_GRID,
    XJTU_TRANSFER_PHYSICS_OPT as OPT,
    XJTU_TRANSFER_PHYSICS_OUT as OUT,
    XJTU_TRANSFER_PHYSICS_POOLED as POOLED,
    XJTU_TRANSFER_PHYSICS_PRIOR as PRIOR,
    XJTU_TRANSFER_PHYSICS_TEMPLATES as TEMPLATES,
)


@dataclass
class Cohort:
    frame: pd.DataFrame
    views: dict
    folds: dict
    test_paths: list


def data_for(labels):
    cohorts = {}
    for label in labels:
        frame, views, test_paths = dataset(label)
        cohorts[label] = Cohort(frame, views, available_folds(label, frame), test_paths)
    return cohorts


def opt_features(frame, views):
    return offline_minmax(frame, views["CatBoost_raw"][:, :17])


def fit_small_opt(model_class, frame, x, held, cfg, snapshot="mean", seed=42):
    left, right = adjacent_pairs(frame, scoreable(frame))
    assert len(left)
    y = frame.target.to_numpy(dtype=np.float32)[:, None]
    rows = TensorDataset(*(torch.as_tensor(a, device="cuda") for a in (x[left], x[right], y[left], y[right])))
    alpha, beta = LOSS_GRID[cfg]
    settings = SimpleNamespace(save_folder=None, log_dir=None, alpha=alpha, beta=beta,
                               warmup_epochs=18, warmup_lr=.0015, epochs=EPOCHS[-1],
                               lr=.01, final_lr=.0002, lr_F=.001)
    torch.manual_seed(seed)
    model = model_class(settings)
    rng = torch.Generator(device="cuda").manual_seed(10 * seed)
    z = torch.as_tensor(held, device="cuda", dtype=torch.float32)
    selected_epochs = EPOCHS if snapshot == "mean" else (int(snapshot),)
    estimates = {}
    try:
        for epoch in range(1, selected_epochs[-1] + 1):
            fused_epoch(model, rows, 256, rng)
            model.scheduler.step()
            if epoch in selected_epochs:
                model.eval()
                with torch.inference_mode():
                    estimates[f"{cfg}:{epoch}"] = torch.cat([model.predict(a).ravel() for a in z.split(4096)]).cpu().numpy()
    finally:
        model.clear_logger()
    if snapshot == "mean":
        estimates[f"{cfg}:mean"] = np.mean(list(estimates.values()), axis=0)
    assert all(np.isfinite(values).all() for values in estimates.values())
    return estimates


def save_oof(path, frame, fold, predictions):
    assert all(np.isfinite(p).all() for p in predictions.values())
    np.savez_compressed(path, cell=frame.cell.to_numpy(dtype=str), cycle=frame.cycle,
                        fold=frame.cell.map(fold).to_numpy(), **predictions)


def train_opt(label, cohort, model_class):
    folder = OUT / "retrospective" / label
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "opt_oof.npz"
    if cache.is_file():
        return
    frame = cohort.frame
    x = opt_features(frame, cohort.views)
    assignments = frame.cell.map(cohort.folds).to_numpy()
    combinations = [f"{cfg}:{epoch}" for cfg in LOSS_GRID for epoch in (*EPOCHS, "mean")]
    oof = {key: np.full(len(frame), np.nan) for key in combinations}
    for fold in (1, 2, 3):
        val = assignments == fold
        training = frame.loc[~val].reset_index(drop=True)
        assert set(training.cell).isdisjoint(frame.cell[val])
        for cfg in LOSS_GRID:
            for key, forecast in fit_small_opt(model_class, training, x[~val], x[val], cfg).items():
                oof[key][val] = forecast
        print(f"{label}: small-batch PIKAN fold {fold}/3", flush=True)
    save_oof(cache, frame, cohort.folds, oof)


def transfer_features(label, frame, views, track):
    base = sensor_features(frame, views, track)
    # Encode the shared charging family and the individual experimental protocol.
    protocol = np.eye(len(GROUPS))[GROUPS.index(label)]
    family = np.array([GROUPS.index(label) < 2, GROUPS.index(label) in {2, 3}], dtype=float)
    constants = np.broadcast_to(np.r_[protocol, family], (len(frame), len(protocol) + len(family)))
    if track == "causal":
        return np.column_stack([base, constants])
    relative_duration = frame.cycle.div(frame.groupby("cell").cycle.transform("max").clip(lower=1))
    return np.column_stack([base, relative_duration, constants])


def sampled_rows(frame):
    keep = scoreable(frame)
    rows = []
    for ids in frame.groupby("cell", sort=False).indices.values():
        ids = ids[keep[ids]]
        if len(ids) > 260:
            ids = ids[np.linspace(0, len(ids)-1, 260, dtype=int)]
        rows.extend(ids)
    return np.asarray(rows)


def fit_change_transfer(train, x, held, z, rows):
    first_train = train.groupby("cell", sort=False).head(1).index.to_numpy()
    first_held = held.groupby("cell", sort=False).head(1).index.to_numpy()
    starts = pd.Series(train.target.to_numpy()[first_train], index=train.cell.iloc[first_train])
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), Ridge(alpha=10))
    estimate = model.fit(x[first_train], starts.to_numpy()).predict(z[first_held])
    estimate = pd.Series(estimate, index=held.cell.iloc[first_held])
    residual = train.target.to_numpy() - train.cell.map(starts).to_numpy()
    ridge = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), poly_ridge(18))
    return held.cell.map(estimate).to_numpy() + ridge.fit(x[rows], residual[rows]).predict(z)


def fit_pooled(train, x, held, z):
    assert set(train.cell).isdisjoint(held.cell)
    rows = sampled_rows(train)
    y = train.target.to_numpy()[rows]
    count = train.iloc[rows].groupby("cell").cycle.transform("size").to_numpy()
    weight = 1 / count
    weight = weight / weight.mean()
    tree = CatBoostRegressor(iterations=560, depth=5, learning_rate=.045, l2_leaf_reg=4,
                             random_seed=137, verbose=False, allow_writing_files=False, thread_count=2)
    ridge = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), poly_ridge(22))
    extra = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          ExtraTreesRegressor(n_estimators=160, min_samples_leaf=4, random_state=137, n_jobs=2))
    return {
        "TransferCatBoost": tree.fit(x[rows], y, sample_weight=weight).predict(z),
        "TransferRidge": ridge.fit(x[rows], y).predict(z),
        "TransferExtraTrees": extra.fit(x[rows], y, extratreesregressor__sample_weight=weight).predict(z),
        "TransferChangeRidge": fit_change_transfer(train, x, held, z, rows),
    }


def combine_development(cohorts, track):
    frames = []
    matrices = []
    folds = []
    offsets = {}
    start = 0
    for label, cohort in cohorts.items():
        frames.append(cohort.frame)
        matrices.append(transfer_features(label, cohort.frame, cohort.views, track))
        folds.append(cohort.frame.cell.map(cohort.folds).to_numpy())
        offsets[label] = slice(start, start + len(cohort.frame))
        start += len(cohort.frame)
    panel = pd.concat(frames, ignore_index=True)
    held_cells = set(str(path.name) for c in cohorts.values() for path in c.test_paths)
    assert held_cells.isdisjoint(panel.cell.str.rsplit("/", n=1).str[-1])
    return panel, np.concatenate(matrices), np.concatenate(folds), offsets


def train_pooled(cohorts, track):
    root = OUT / track
    if all((root / label / "pooled_oof.npz").is_file() for label in cohorts):
        return
    panel, x, assignments, offsets = combine_development(cohorts, track)
    buffer = {name: np.full(len(panel), np.nan) for name in POOLED}
    for fold in (1, 2, 3):
        val = assignments == fold
        train = panel.loc[~val].reset_index(drop=True)
        held = panel.loc[val].drop(columns="target").reset_index(drop=True)
        for name, estimates in fit_pooled(train, x[~val], held, x[val]).items():
            buffer[name][val] = estimates
        print(f"{track}: transfer OOF fold {fold}/3 using {train.cell.nunique()} development cells", flush=True)
    for label, cohort in cohorts.items():
        dest = root / label
        dest.mkdir(parents=True, exist_ok=True)
        save_oof(dest / "pooled_oof.npz", cohort.frame, cohort.folds,
                 {name: estimates[offsets[label]] for name, estimates in buffer.items()})


def curve_signatures(frame, raw):
    """Represent a complete sensor profile at a fixed grid of relative cycle ages."""
    knots = (0., .15, .35, .55, .75, .9, 1.)
    for cell, rows in frame.groupby("cell", sort=False).indices.items():
        age = frame.cycle.to_numpy()[rows].astype(float)
        age_rel = age / max(1, age[-1])
        sensor = pd.DataFrame(raw[rows][:, [0, 1, 4, 5, 6, 8, 9, 12, 13]])
        values = sensor.rolling(9, center=True, min_periods=1).median().to_numpy()
        at_knots = np.array([np.interp(knots, age_rel, v) for v in values.T])
        first = at_knots[:, 0]
        signature = np.r_[np.log1p(age[-1]), first, (at_knots[:, 1:] - first[:, None]).ravel()]
        yield cell, rows, age_rel, signature


def aging_basis(age):
    return np.column_stack([
        np.ones_like(age),
        -np.expm1(-age / .10),
        -np.sqrt(age),
        -age,
        -np.square(np.maximum(0, age - .46)),
        -np.square(np.maximum(0, age - .7)),
    ])


def fit_curve(age, target):
    # Activation is bounded; degradation flows are nonnegative and add losses.
    design = aging_basis(age)
    regularizer = np.eye(design.shape[1]) * np.sqrt(max(.003, len(age) * .0001))
    regularizer[0, 0] = 0
    fit = lsq_linear(np.vstack([design, regularizer]), np.r_[target, np.zeros(design.shape[1])],
                     bounds=([.65, 0, 0, 0, 0, 0], [1.25, .14, .45, .45, 1.4, 2.6]))
    return fit.x


def find_templates(train, x, held, z):
    assert set(train.cell).isdisjoint(held.cell)
    examples = list(curve_signatures(train, x))
    sig = pd.DataFrame([signature for _, _, _, signature in examples])
    center = sig.median().fillna(0).to_numpy()
    spread = (sig.quantile(.9) - sig.quantile(.1)).to_numpy()
    spread = np.where(np.isfinite(spread) & (spread > 1e-8), spread, 1.)

    def scale(rows):
        return (np.where(np.isfinite(rows), rows, center) - center) / spread

    profile = scale(sig.to_numpy())
    known = scoreable(train)
    group = train.protocol.to_numpy()
    target = train.target.to_numpy()
    output = {name: np.full(len(held), np.nan) for name in TEMPLATES}
    families = np.array([group[ids[0]] for _, ids, _, _ in examples])
    coefficients = np.stack([fit_curve(rel[known[ids]], target[ids[known[ids]]]) for _, ids, rel, _ in examples])
    for _, rows, ages, signature in curve_signatures(held, z):
        distance = np.mean(np.square(profile - scale(signature)), axis=1)
        protocol = held.protocol.iloc[rows[0]]
        candidates = [np.interp(ages, rel[known[ids]], target[ids[known[ids]]])
                      for _, ids, rel, _ in examples]
        matrix = np.column_stack(candidates)
        for prefix, temp, penalty in (("Local", .12, np.inf), ("Shared", .24, .35)):
            penalties = np.where(families == protocol, 0., penalty)
            scores = (distance + penalties) / temp
            if not np.isfinite(scores).any():
                scores = distance / temp
            weights = np.exp(-(scores - scores.min()))
            weights /= weights.sum()
            output[prefix + "Curve"][rows] = matrix @ weights
            output[prefix + "ShapeCurve"][rows] = aging_basis(ages) @ (weights @ coefficients)
    return output


def combine_raw(cohorts):
    frame = pd.concat([c.frame.assign(protocol=label) for label, c in cohorts.items()], ignore_index=True)
    raw = np.concatenate([c.views["CatBoost_raw"][:, :16] for c in cohorts.values()])
    fold = np.concatenate([c.frame.cell.map(c.folds).to_numpy() for c in cohorts.values()])
    return frame, raw, fold


def train_templates(cohorts):
    root = OUT / "retrospective"
    if all((root / label / "template_oof.npz").is_file() for label in cohorts):
        with np.load(root / GROUPS[0] / "template_oof.npz", allow_pickle=False) as previous:
            if set(TEMPLATES).issubset(previous.files):
                return
    panel, raw, assignment = combine_raw(cohorts)
    results = {name: np.full(len(panel), np.nan) for name in TEMPLATES}
    for fold in (1, 2, 3):
        held = assignment == fold
        values = find_templates(panel.loc[~held].reset_index(drop=True), raw[~held],
                                panel.loc[held].drop(columns="target").reset_index(drop=True), raw[held])
        for name, prediction in values.items():
            results[name][held] = prediction
    for label, cohort in cohorts.items():
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        index = panel.protocol.eq(label)
        save_oof(folder / "template_oof.npz", cohort.frame, cohort.folds,
                 {name: values[index] for name, values in results.items()})
    print("Complete-profile neighbors: OOF predictions for six batches", flush=True)


def cache_pooled_test(cohorts, track):
    path = OUT / track / "pooled_test.npz"
    if path.is_file():
        return
    panel, input_x, _, _ = combine_development(cohorts, track)
    frames, inputs = [], []
    for label in cohorts:
        held, views, _ = dataset(label, test=True)
        frames.append(held)
        inputs.append(transfer_features(label, held, views, track))
    test = pd.concat(frames, ignore_index=True)
    assert set(panel.cell).isdisjoint(test.cell)
    test_input = np.concatenate(inputs)
    values = fit_pooled(panel, input_x, test, test_input)
    assert all(np.isfinite(p).all() for p in values.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, cell=test.cell.to_numpy(dtype=str), cycle=test.cycle.to_numpy(), **values)
    print(f"{track}: predicted all XJTU test batteries from pooled training", flush=True)


def cache_template_test(cohorts):
    path = OUT / "retrospective" / "templates_test.npz"
    if path.is_file():
        return
    panel, raw, _ = combine_raw(cohorts)
    frames, inputs = [], []
    for label in cohorts:
        held, views, _ = dataset(label, test=True)
        frames.append(held.assign(protocol=label))
        inputs.append(views["CatBoost_raw"][:, :16])
    held = pd.concat(frames, ignore_index=True)
    values = find_templates(panel, raw, held, np.concatenate(inputs))
    assert all(np.isfinite(p).all() for p in values.values())
    np.savez_compressed(path, cell=held.cell.to_numpy(dtype=str), cycle=held.cycle.to_numpy(), **values)


def read_test_cache(path, frame, models):
    with np.load(path, allow_pickle=False) as saved:
        keys = pd.MultiIndex.from_arrays((saved["cell"], saved["cycle"]))
        rows = keys.get_indexer(pd.MultiIndex.from_frame(frame[["cell", "cycle"]]))
        assert np.all(rows >= 0)
        return {name: saved[name][rows] for name in models}


def read_oof(path, cohort):
    frame = cohort.frame
    with np.load(path, allow_pickle=False) as source:
        np.testing.assert_array_equal(source["cell"], frame.cell.to_numpy(dtype=str))
        np.testing.assert_array_equal(source["cycle"], frame.cycle.to_numpy())
        np.testing.assert_array_equal(source["fold"], frame.cell.map(cohort.folds))
        return {name: source[name] for name in source.files if name not in {"cell", "cycle", "fold"}}


def old_recipes(lock):
    by_name = {row["recipe"]: row["weights_pct"] for row in lock["subsets"]}
    return {PRIOR: by_name["incumbent"], LAST: by_name["guarded_policy"], LOCAL: by_name["new_pikan_only"]}


def previous_oof(label, track, cohort, *, all_rows=False):
    frame, fold = cohort.frame, cohort.folds
    keep = np.ones(len(frame), dtype=bool) if all_rows else scoreable(frame)
    path = PREVIOUS / track / label
    payload = (path / "selection.json").read_bytes()
    prior_lock = json.loads(payload)
    bank, _, _, _ = old_candidates(label, track, frame, fold, keep)
    options = prior_lock["choices"]
    raw = {}
    for file in ("pikan_oof.npz", "tabular_oof.npz", "change_oof.npz"):
        raw.update(read_cache(path / file, frame, fold))
    for name, choice in options.items():
        key = choice["snapshot"] if name == NEW_OPT else name
        bank[name] = smooth(frame, raw[key], choice["policy"])[keep]
    schedule = prior_lock["age_schedule"]
    if schedule:
        bank[CYCLE_ADAPTIVE] = scheduled_forecast(
            frame.cycle.to_numpy(dtype=float)[keep], weighted_forecast(bank, schedule["early"]),
            weighted_forecast(bank, schedule["late"]), schedule["center"], schedule["width"],
        )
    prediction = {name: weighted_forecast(bank, weight) for name, weight in old_recipes(prior_lock).items()}
    # Assert each archived comparator is computed on exactly the same development rows.
    assert all(len(p) == int(keep.sum()) for p in prediction.values())
    return prediction, hashlib.sha256(payload).hexdigest()


def select(label, track, cohort, *, without_new_opt=False):
    cache = OUT / track / label
    root = OUT / "transfer_ablation" if without_new_opt else OUT / track
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "selection.json"
    if lock.is_file():
        return
    if (root / "frozen_selections.json").exists():
        raise ValueError("Validation choices are frozen.")
    frame = cohort.frame
    keep = scoreable(frame)
    dev = frame.loc[keep].reset_index(drop=True)
    bank, prior_digest = previous_oof(label, track, cohort)
    raw_pool = read_oof(cache / "pooled_oof.npz", cohort)
    if track == "retrospective":
        raw_pool.update(read_oof(cache / "template_oof.npz", cohort))
    policies = POLICIES if track == "causal" else (*POLICIES, "linear9", "center7", "center15", "center31")
    opt = read_oof(cache / "opt_oof.npz", cohort) if track == "retrospective" and not without_new_opt else {}
    variants = {(name, "", policy): smooth(frame, y, policy)[keep]
                for name, y in raw_pool.items() for policy in policies}
    variants.update({(OPT, key, policy): smooth(frame, y, policy)[keep]
                     for key, y in opt.items() for policy in policies})
    check = Validation(dev, cohort.folds, {**bank, **variants})
    cost, rmse, mape, _ = check.costs(np.eye(check.error.shape[1]), 1)
    ranking = [dict(name=name, key=key, policy=policy, validation_cost=float(cost[i]),
                    validation_rmse=float(rmse[i]), validation_mape=float(mape[i]))
               for i, (name, key, policy) in enumerate(variants, start=len(bank))]
    ranking.sort(key=lambda row: (row["validation_cost"], row["validation_rmse"], row["policy"]))
    pd.DataFrame(ranking).to_csv(folder / "candidate_validation.csv", index=False)
    chosen = {}
    for row in ranking:
        name = row["name"]
        if name not in chosen:
            chosen[name] = row
            bank[name] = variants[name, row["key"], row["policy"]]
    searcher = EnsembleSearch(Validation(dev, cohort.folds, bank), tuple(bank))
    old = exact_recipe(searcher, {PRIOR: 100})
    last = exact_recipe(searcher, {LAST: 100})
    solos = [exact_recipe(searcher, {name: 100}) for name in bank]

    def contains_physics(weights):
        return bool(set(weights) & {PRIOR, LAST, LOCAL, OPT}) or is_pikan(weights)

    rankings = searcher.run([], additional_requirements=(contains_physics,))
    feasible = [row for row in (*rankings, *solos) if contains_physics(row["weights_pct"])]
    best = min(feasible, key=searcher.rank)
    all_fits = sorted([old, last, *feasible], key=searcher.rank)
    guarded = old
    for candidate in all_fits[:15]:
        if (candidate["validation_rmse"] < old["validation_rmse"] and
                candidate["validation_mape"] < old["validation_mape"] and
                stable_gain(dev, bank, old, candidate) < 0):
            guarded = candidate
            break
    recipes = [(old, "incumbent"), (last, "previous_round"), (best, "best_validation"),
               (guarded, "guarded"), (min(solos, key=searcher.rank), "best_single")]
    if OPT in bank:
        recipes.append((exact_recipe(searcher, {OPT: 100}), "tuned_pikan"))
    write_json(lock, dict(label=label, track=track, development_cells=sorted(frame.cell.unique()),
                         previous_sha256=prior_digest, candidate_names=tuple(bank), choices=chosen,
                         considered_subsets=len(rankings),
                         subsets=[row | {"recipe": key} for row, key in recipes]))
    print(f"{track} {label}: best validated recipe {best['weights_pct']}", flush=True)


def seal(tracks=TRACKS):
    digests = {}
    for track in tracks:
        current = {f"{track}/{label}": hashlib.sha256((OUT / track / label / "selection.json").read_bytes()).hexdigest()
                   for label in GROUPS}
        path = OUT / track / "frozen_selections.json"
        if path.is_file():
            assert json.loads(path.read_text(encoding="utf-8")) == current
        else:
            write_json(path, current)
        digests.update(current)
    return digests


def test(label, track, cohort, cohorts, model_class, *, without_new_opt=False):
    folder = (OUT / "transfer_ablation" if without_new_opt else OUT / track) / label
    if (folder / "all_subset_metrics.csv").is_file():
        return
    payload = (folder / "selection.json").read_bytes()
    lock = json.loads(payload)
    assert lock["development_cells"] == sorted(cohort.frame.cell.unique())
    before = PREVIOUS / track / label
    previous_payload = (before / "selection.json").read_bytes()
    assert hashlib.sha256(previous_payload).hexdigest() == lock["previous_sha256"]
    held, views, test_paths = dataset(label, test=True)
    assert set(cohort.frame.cell).isdisjoint(held.cell)
    pd.testing.assert_frame_equal(held, pd.read_csv(before / "test_rows_without_labels.csv"), check_exact=True)
    with np.load(before / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        old_bank = dict(zip(cache["candidate_names"].tolist(), cache["base"].T, strict=True))
    predictions = {name: weighted_forecast(old_bank, weights)
                   for name, weights in old_recipes(json.loads(previous_payload)).items()}
    cache_pooled_test(cohorts, track)
    for name, y in read_test_cache(OUT / track / "pooled_test.npz", held, POOLED).items():
        predictions[name] = smooth(held, y, lock["choices"][name]["policy"])
    if OPT in lock["choices"]:
        cfg = lock["choices"][OPT]
        alpha_beta, snapshot = cfg["key"].split(":")
        trained = fit_small_opt(model_class, cohort.frame, opt_features(cohort.frame, cohort.views),
                                opt_features(held, views), alpha_beta, snapshot)
        predictions[OPT] = smooth(held, trained[cfg["key"]], cfg["policy"])
    if track == "retrospective":
        cache_template_test(cohorts)
        for name, y in read_test_cache(OUT / track / "templates_test.npz", held, TEMPLATES).items():
            predictions[name] = smooth(held, y, lock["choices"][name]["policy"])
    names = tuple(lock["candidate_names"])
    evaluate_forecasts(label, names, payload, held, {name: predictions[name] for name in names}, test_paths, folder)


def transfer_ablation(cohorts):
    root = OUT / "transfer_ablation"
    for label, data in cohorts.items():
        select(label, "retrospective", data, without_new_opt=True)
    manifest = {label: hashlib.sha256((root / label / "selection.json").read_bytes()).hexdigest() for label in GROUPS}
    lock = root / "frozen_selections.json"
    if lock.is_file():
        assert json.loads(lock.read_text(encoding="utf-8")) == manifest
    else:
        write_json(lock, manifest)
    for label, data in cohorts.items():
        test(label, "retrospective", data, cohorts, None, without_new_opt=True)
    parts = [pd.read_csv(root / label / "all_subset_metrics.csv") for label in GROUPS]
    for label, part in zip(GROUPS, parts, strict=True):
        assert part.locked_sha256.eq(manifest[label]).all()
    data = pd.concat(parts, ignore_index=True)
    data.to_csv(root / "comparison.csv", index=False)
    cols = ["label", "recipe", "author_rmse", "author_mape", "full_rmse", "full_mape", "both_below_workbook"]
    print(data[cols].round(5).to_string(index=False), flush=True)


def cv_phase_features(frame, views, track):
    raw = views["Ridge_charge"]
    columns = ("CV Q", "CV charge time", "charge_cv_share", "cv_charge_rate", "CC Q", "voltage std")
    values = pd.DataFrame(raw[:, [CHARGE.index(name) for name in columns]], columns=columns)
    by_cell = values.groupby(frame.cell, sort=False)
    short = by_cell.transform(lambda series: series.rolling(7, min_periods=1).median())
    first = by_cell.transform(lambda series: series.where(np.arange(len(series)) < 7).expanding().median())
    age = np.sqrt(frame.cycle.to_numpy(dtype=float))
    features = [age, *short.to_numpy().T, *(short - first).to_numpy().T, *first.to_numpy().T]
    signs = [-1, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, *([0] * len(columns))]
    if track == "retrospective":
        duration = frame.groupby("cell").cycle.transform("max").clip(lower=1)
        relative_phase = by_cell["CV Q"].transform(
            lambda series: (series - series.quantile(.10)) / max(series.quantile(.90) - series.quantile(.10), 1e-9)
        )
        features += [frame.cycle / duration, relative_phase]
        signs += [-1, -1]
    return np.column_stack(features), signs


def fit_cv_phase(train, x, held, signs):
    counts = train.groupby("cell").cycle.transform("size").to_numpy()
    weights = 1 / counts
    weights /= weights.mean()
    predictions = {}
    for name in CV_MODELS:
        model = HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=9, min_samples_leaf=14,
                                             learning_rate=.045, l2_regularization=.45,
                                             monotonic_cst=signs if name == "CVMonotone" else None,
                                             early_stopping=False, random_state=137)
        predictions[name] = model.fit(x, train.target, sample_weight=weights).predict(held)
    return predictions


def cv_phase_screen(cohorts, tracks):
    """Evaluate CV-phase priors and freeze decisions before loading test targets."""
    records = []
    out = OUT / "cv_phase"
    paths = [out / track / label / "selection.json" for track in tracks for label in GROUPS]
    seal_path = out / f"frozen_{'_'.join(tracks)}.json"
    if seal_path.is_file():
        verify_cv_phase(paths, seal_path, out)
        return
    for track in tracks:
        for label, cohort in cohorts.items():
            frame = cohort.frame
            keep = scoreable(frame)
            assignments = frame.cell.map(cohort.folds).to_numpy()
            cache = OUT / track / label / "cv_phase_development.npz"
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.is_file():
                estimates = read_oof(cache, cohort)
            else:
                design, signs = cv_phase_features(frame, cohort.views, track)
                estimates = {name: np.full(len(frame), np.nan) for name in CV_MODELS}
                for number in (1, 2, 3):
                    valid = assignments == number
                    fit = (~valid) & keep
                    for name, value in fit_cv_phase(frame.loc[fit], design[fit], design[valid], signs).items():
                        estimates[name][valid] = value
                save_oof(cache, frame, cohort.folds, estimates)
            baseline, source = previous_oof(label, track, cohort)
            bank = {**baseline, **{name: values[keep] for name, values in estimates.items()}}
            selection = EnsembleSearch(Validation(frame.loc[keep].reset_index(drop=True), cohort.folds, bank), tuple(bank))
            old = exact_recipe(selection, {PRIOR: 100})
            last = exact_recipe(selection, {LAST: 100})
            has_cv = lambda weights: bool(set(weights) & estimates.keys())
            ranked = selection.run([old, last], additional_requirements=(has_cv,))
            reference = next(row for row in ranked if not has_cv(row["weights_pct"]))
            trials = [row for row in ranked if has_cv(row["weights_pct"]) and
                      row["validation_rmse"] < reference["validation_rmse"] and
                      row["validation_mape"] < reference["validation_mape"]]
            winner = min(trials, key=selection.rank) if trials else reference
            rows = [("incumbent", old), ("previous_round", last), ("same_bank_without_cv", reference)]
            rows.extend((name, exact_recipe(selection, {name: 100})) for name in estimates)
            rows.append(("new_blend", winner))
            subsets = [row | {"recipe": name} for name, row in rows]
            lock = out / track / label / "selection.json"
            lock.parent.mkdir(parents=True, exist_ok=True)
            write_json(lock, dict(development_cells=sorted(frame.cell.unique()), previous_sha256=source,
                                  subsets=subsets))
            records.extend(recipe | {"label": label, "track": track} for recipe in subsets)
    verify_cv_phase(paths, seal_path, out)
    result = pd.DataFrame(records)
    result.to_csv(OUT / "cv_phase_validation.csv", index=False)
    print(result[["track", "label", "recipe", "validation_rmse", "validation_mape", "weights_pct"]]
          .round(5).to_string(index=False), flush=True)


def verify_cv_phase(paths, seal_path, out):
    manifest = {path.relative_to(out).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if seal_path.is_file():
        assert json.loads(seal_path.read_text(encoding="utf-8")) == manifest
    else:
        write_json(seal_path, manifest)
    return manifest


def cv_phase_test(cohorts, tracks):
    out = OUT / "cv_phase"
    paths = [out / track / label / "selection.json" for track in tracks for label in GROUPS]
    seal_path = out / f"frozen_{'_'.join(tracks)}.json"
    if not seal_path.is_file():
        raise ValueError("Select and freeze CV-phase choices before test.")
    manifest = verify_cv_phase(paths, seal_path, out)
    parts = []
    for track in tracks:
        for label, cohort in cohorts.items():
            folder = out / track / label
            payload = (folder / "selection.json").read_bytes()
            lock = json.loads(payload)
            before = PREVIOUS / track / label
            previous = (before / "selection.json").read_bytes()
            assert lock["previous_sha256"] == hashlib.sha256(previous).hexdigest()
            assert lock["development_cells"] == sorted(cohort.frame.cell.unique())
            held, views, paths = dataset(label, test=True)
            assert set(cohort.frame.cell).isdisjoint(held.cell)
            pd.testing.assert_frame_equal(held, pd.read_csv(before / "test_rows_without_labels.csv"), check_exact=True)
            with np.load(before / "base_predictions_without_labels.npz", allow_pickle=False) as saved:
                source = dict(zip(saved["candidate_names"].tolist(), saved["base"].T, strict=True))
            predictions = {name: weighted_forecast(source, weights)
                           for name, weights in old_recipes(json.loads(previous)).items()}
            keep = scoreable(cohort.frame)
            x, signs = cv_phase_features(cohort.frame, cohort.views, track)
            z, _ = cv_phase_features(held, views, track)
            predictions.update(fit_cv_phase(cohort.frame.loc[keep], x[keep], z, signs))
            evaluate_forecasts(label, tuple(predictions), payload, held, predictions, paths, folder)
            part = pd.read_csv(folder / "all_subset_metrics.csv")
            assert part.locked_sha256.eq(manifest[f"{track}/{label}/selection.json"]).all()
            parts.append(part.assign(track=track))
    pd.concat(parts, ignore_index=True).to_csv(out / "comparison.csv", index=False)


def plot_comparison(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12.4, 7.7), sharex=True, layout="constrained")
    positions = np.arange(len(GROUPS))
    series = (("incumbent", "Исходный ансамбль", "#728199"),
              ("best_validation", "Новый ансамбль", "#16747A"),
              ("tuned_pikan", "Настроенный PIKAN Opt", "#8B409B"))
    for row, (track, title) in enumerate(zip(TRACKS, ("Оценка в текущем цикле", "Полная история"), strict=True)):
        data = table.loc[table.track.eq(track)]
        for column, (metric, units) in enumerate((("rmse", "RMSE, п.п."), ("mape", "MAPE, %"))):
            axis = axes[row, column]
            metric_col = f"author_{metric}"
            for offset, (key, label, color) in enumerate(series, start=-1):
                values = data.loc[data.recipe.eq(key)].set_index("label")[metric_col].reindex(GROUPS)
                if values.notna().any():
                    axis.bar(positions + offset * .20, values, width=.18, label=label, color=color)
            ref = data.loc[data.recipe.eq("incumbent")].set_index("label")[f"table_{metric}"].reindex(GROUPS)
            axis.scatter(positions, ref, color="#353B45", marker="_", s=330, lw=2.2,
                         label="Минимум статьи", zorder=4)
            axis.set(ylabel=units, ylim=(0, None))
            axis.set_title(title, loc="left", color="#22262C", fontsize=11)
            axis.set_xticks(positions, [name.removeprefix("XJTU_") for name in GROUPS])
            axis.grid(axis="y", color="#DBE0E6", lw=.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle("SoH на XJTU · шесть батчей, расчёт метрик по статье", fontsize=15, weight="bold")
    figure.savefig(OUT / "xjtu_article_comparison.png", dpi=175, facecolor="white")
    plt.close(figure)


def benchmark_overview(table):
    groups = [(table, ("incumbent", "best_validation", "tuned_pikan"), "transfer")]
    supplements = {
        "transfer_ablation": ("best_validation",),
        "cv_phase": ("new_blend",),
        "shape_smoothing": ("smooth_pikan", "new_shape_blend"),
        "residual_calibration": tuple(f"{kind}_{name}" for kind in ("offset", "ridge")
                                      for name in ("incumbent", "previous_round", "best_validation", "tuned_pikan")),
        "profile_calibration": tuple(f"{kind}_{name}" for kind in ("age_profile", "sensor_profile")
                                     for name in ("incumbent", "previous_round", "best_validation", "tuned_pikan")),
        "shared_current_pikan": ("shared_pikan", "validated_blend"),
        "b1_seed_ensemble": ("mean_of_three",),
        "b1_mape_selection": ("mape_at_valid_rmse",),
        "b1_robust_loss": ("RelativeHuber", "SmoothedMAPE", "validated_robust_blend"),
    }
    for folder, recipes in supplements.items():
        path = OUT / folder / "comparison.csv"
        if path.exists():
            metrics = pd.read_csv(path)
            if "track" not in metrics:
                metrics["track"] = "retrospective"
            groups.append((metrics, recipes, folder))
    values = pd.concat([metrics.loc[metrics.recipe.isin(recipes)].assign(experiment=experiment)
                        for metrics, recipes, experiment in groups], ignore_index=True)
    required_r = values[["table_rmse", "workbook_rmse"]].min(axis=1)
    required_m = values[["table_mape", "workbook_mape"]].min(axis=1)
    values["worst_metric_ratio"] = np.maximum(values.author_rmse / required_r, values.author_mape / required_m)
    values["below_all_reference_minima"] = values.worst_metric_ratio.lt(1)
    ordered = values.sort_values(["label", "worst_metric_ratio", "author_rmse", "author_mape"])
    ordered.to_csv(OUT / "article_candidates.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    best = ordered.drop_duplicates("label")
    best.to_csv(OUT / "article_overview_by_batch.csv", index=False)
    return best


def plot_article_overview(overview):
    import matplotlib.pyplot as plt

    positions = np.arange(len(overview))
    figure, axis = plt.subplots(figsize=(10.5, 4.6), layout="constrained")
    for offset, metric, color in ((-.17, "rmse", "#176E77"), (.17, "mape", "#8D4EB1")):
        threshold = overview[[f"table_{metric}", f"workbook_{metric}"]].min(axis=1)
        ratio = overview[f"author_{metric}"] / threshold
        bars = axis.bar(positions + offset, ratio, width=.30, color=color, label=metric.upper())
        axis.bar_label(bars, labels=[f"{100 * value:.0f}%" for value in ratio], padding=-14,
                       fontsize=9, color="white", fontweight="bold")
    axis.axhline(1, color="#364257", ls="--", lw=1.3, zorder=0, label="Минимум авторов")
    axis.set_xticks(positions, overview.label.str.replace("XJTU_", "", regex=False))
    axis.set(ylabel="Ошибка / минимум авторов", ylim=(0, 1.19))
    axis.set_title("XJTU · сравнение лучших полученных результатов с авторами", loc="left", weight="bold")
    axis.grid(axis="y", color="#DBE0E6", lw=.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    figure.legend(loc="outside lower center", ncol=3, frameon=False)
    figure.savefig(OUT / "xjtu_article_overview.png", dpi=175, facecolor="white")
    plt.close(figure)


def report():
    manifest = seal()
    tables = []
    for key, digest in manifest.items():
        track, label = key.split("/")
        part = pd.read_csv(OUT / track / label / "all_subset_metrics.csv")
        assert part.locked_sha256.eq(digest).all()
        tables.append(part.assign(track=track))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT / "comparison.csv", index=False)
    overview = benchmark_overview(table)

    def text_pair(row, rmse, mape):
        return f"{row[rmse]:.4f} / {row[mape]:.4f}".replace(".", ",")

    lines = [
        "# Общая модель для шести батчей XJTU",
        "",
        "В таблицах первая метрика — RMSE в п.п. SoH, вторая — MAPE в процентах. "
        "Сравнение со статьёй использует сопоставленные циклы и расчёт авторов. "
        "В нём MAPE нормируется на прогноз, а при расчёте на всех циклах — на фактический SoH.",
        "Оценивается SoH текущего цикла по статистикам измерений во время заряда и доступной истории. "
        "Целевой SoH равен измеренной разрядной ёмкости, делённой на номинал 2 А·ч.",
        "",
        "## Проверка",
        "",
        "- Общие модели обучаются на батареях шести батчей. Для каждого фолда целиком "
        "исключены валидационные батареи всех батчей. Тестовые батареи исключены из всего обучения. "
        "У общих моделей шире обучающий набор, чем у моделей, обученных внутри одного батча.",
        "- Варианты PIKAN Opt обучались с мини-батчем 256. Два сочетания коэффициентов "
        "фиксированы до начала расчёта. Алгоритм выбирает сочетание, снимок и сглаживание по валидации.",
        "- В отдельном ретроспективном режиме доступны относительная длительность ряда и нормализация "
        "по всем измерениям датчиков батареи. Для оценки в текущем цикле эти признаки исключены.",
        "- В ретроспективном режиме также проверены кривые ближайших обучающих батарей "
        "и аппроксимации с первоначальным восстановлением ёмкости и неотрицательным вкладом деградации.",
        "- Для основного ансамбля сравнивались результаты протокола с учётом физических ограничений "
        "и прежние ансамбли. Каждый состав зафиксирован до вычисления тестовых метрик этого раунда. "
        "Те же тестовые батареи уже использовались в прошлых экспериментах. "
        "В каждом батче всего 2–3 тестовые батареи, поэтому ошибки чувствительны к отдельным батареям.",
        "",
        "![Сравнение с минимумами статьи](xjtu_article_comparison.png)",
    ]
    modes = {"causal": "До текущего цикла включительно", "retrospective": "Полная история"}
    lines.extend(["", "## Сравнение с минимумами статьи по батчам", "",
                  "Для каждой строки обе метрики принадлежат одной конфигурации. В обзор попал результат "
                  "с наименьшим из худших отношений RMSE и MAPE к минимумам статьи и файлов авторов. "
                  "Это сводка после нескольких проверок на одном публичном тесте. Для независимой проверки "
                  "итогового выбора нужна новая группа батарей.", "",
                  "| Батч | Вход по времени | Эксперимент | Получилось | Точный минимум авторов | Обе ниже |",
                  "|---|---|---|---:|---:|:---:|"])
    for _, row in overview.iterrows():
        mark = "Да" if row.below_all_reference_minima else "—"
        figures = text_pair(row, "author_rmse", "author_mape")
        reference = text_pair(row, "workbook_rmse", "workbook_mape")
        name = f"{row.experiment} / {row.recipe}"
        lines.append(f"| {row.label} | {modes[row.track]} | {name} | {figures} | {reference} | {mark} |")
    lines.extend(["", "![Ошибки по отношению к минимумам авторов](xjtu_article_overview.png)",
                  "", "Все конфигурации обзора доступны в `article_candidates.csv.gz`."])
    for track, title in zip(TRACKS, ("Только текущие и предыдущие циклы", "Ретроспективный режим"), strict=True):
        rows = table.loc[table.track.eq(track)].set_index(["label", "recipe"])
        lines.extend([
            "", f"## {title}", "",
            "| Батч | Исходный ансамбль | Предыдущий раунд | Новый по валидации | "
            "С проверкой устойчивости | Минимумы статьи |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for label in GROUPS:
            figures = [text_pair(rows.loc[label, name], "author_rmse", "author_mape")
                       for name in ("incumbent", "previous_round", "best_validation", "guarded")]
            limits = text_pair(rows.loc[label, "incumbent"], "table_rmse", "table_mape")
            lines.append(f"| {label} | " + " | ".join([*figures, limits]) + " |")
        lines.extend([
            "",
            "| Батч | Исходный ансамбль на всех циклах | Новый на всех циклах | С проверкой устойчивости |",
            "|---|---:|---:|---:|",
        ])
        for label in GROUPS:
            figures = [text_pair(rows.loc[label, name], "full_rmse", "full_mape")
                       for name in ("incumbent", "best_validation", "guarded")]
            lines.append(f"| {label} | " + " | ".join(figures) + " |")
        if track == "retrospective":
            lines.extend([
                "",
                "| Батч | Настроенный одиночный Opt | Ниже обоих минимумов из файлов авторов |",
                "|---|---:|:---:|",
            ])
            for label in GROUPS:
                row = rows.loc[label, "tuned_pikan"]
                mark = "Да" if row.both_below_workbook else "—"
                lines.append(f"| {label} | {text_pair(row, 'author_rmse', 'author_mape')} | {mark} |")
    ablation = OUT / "transfer_ablation" / "comparison.csv"
    if ablation.is_file():
        rows = pd.read_csv(ablation).set_index(["label", "recipe"])
        lines.extend(["", "## Полная история без нового PIKAN Opt", "",
                      "В ансамблях оставались ранее обученные физически информированные модели.", "",
                      "| Батч | Исходный ансамбль | Новый по валидации | Веса нового ансамбля |",
                      "|---|---:|---:|---|"])
        for label in GROUPS:
            old, new = (rows.loc[label, name] for name in ("incumbent", "best_validation"))
            weights = ", ".join(f"{name} {weight}%" for name, weight in json.loads(new.weights_pct).items())
            lines.append(f"| {label} | {text_pair(old, 'author_rmse', 'author_mape')} | "
                         f"{text_pair(new, 'author_rmse', 'author_mape')} | {weights} |")
    cv_phase = OUT / "cv_phase" / "comparison.csv"
    if cv_phase.is_file():
        rows = pd.read_csv(cv_phase).set_index(["track", "label", "recipe"])
        lines.extend(["", "## Модели участка постоянного напряжения", "",
                      "Сравнивались две модели градиентного бустинга на признаках участка CV. "
                      "В одной модели использовалось ограничение на снижение SoH при росте заряда и длительности CV. "
                      "В ансамбль модель включалась, если на валидации улучшались обе метрики.", "",
                      "| Режим | Батч | Ансамбль без CV-модели | Ансамбль с CV-моделью | Вес CV-модели |",
                      "|---|---|---:|---:|---:|"])
        for track, label in ((track, label) for track in TRACKS for label in GROUPS):
            old, new = (rows.loc[track, label, recipe] for recipe in ("same_bank_without_cv", "new_blend"))
            weight = sum(weight for name, weight in json.loads(new.weights_pct).items() if name in CV_MODELS)
            if weight:
                lines.append(f"| {track} | {label} | {text_pair(old, 'author_rmse', 'author_mape')} | "
                             f"{text_pair(new, 'author_rmse', 'author_mape')} | {weight}% |")
        lines.extend(["", "Для остальных батчей варианты с CV-моделью не прошли отбор по валидации. "
                      "Полные результаты сохранены в `cv_phase/comparison.csv`."])
    plot_comparison(table)
    plot_article_overview(overview)
    (OUT / "xjtu_transfer_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cols = ["label", "track", "recipe", "author_rmse", "author_mape", "full_rmse", "full_mape", "both_below_workbook"]
    print(table[cols].round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("opt", "pooled", "templates", "forecast_cache", "ablation", "cv_phase", "cv_phase_test", "select", "test", "report"), required=True)
    parser.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    parser.add_argument("--tracks", choices=TRACKS, nargs="+", default=TRACKS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage in {"opt", "test"}:
        module = author_module()
        module.device = "cuda"
    with threadpool_limits(limits=2):
        if args.stage == "report":
            report()
            return
        cohorts = data_for(args.groups if args.stage == "opt" else GROUPS)
        if args.stage == "pooled":
            for track in args.tracks:
                train_pooled(cohorts, track)
            return
        if args.stage == "templates":
            train_templates(cohorts)
            return
        if args.stage == "forecast_cache":
            for track in args.tracks:
                cache_pooled_test(cohorts, track)
                if track == "retrospective":
                    cache_template_test(cohorts)
            return
        if args.stage == "ablation":
            transfer_ablation(cohorts)
            return
        if args.stage == "cv_phase":
            cv_phase_screen(cohorts, args.tracks)
            return
        if args.stage == "cv_phase_test":
            cv_phase_test(cohorts, args.tracks)
            return
        if args.stage == "test":
            seal(args.tracks)
        for label in args.groups:
            if args.stage == "opt":
                train_opt(label, cohorts[label], module.PIKAN_opt)
            elif args.stage == "select":
                for track in args.tracks:
                    select(label, track, cohorts[label])
            else:
                for track in args.tracks:
                    test(label, track, cohorts[label], cohorts, module.PIKAN_opt)
