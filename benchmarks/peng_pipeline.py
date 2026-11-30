"""Fit the ReCharge blend on the strict-online splits and contexts of Peng Table 10."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from soh.architecture_search import sha256, summarize
from soh.blend_selection import select_blend
from soh.constants import (
    BENCHMARK_THREADS, LIU_SNAPSHOT, PROJECT_ROOT, SOH_ARCHITECTURES, SOH_SEARCH_FOLDS, SOH_TABPFN,
    XJTU_PENG2026_BENCHMARK_AUTHOR, XJTU_PENG2026_BENCHMARK_CSV_ROOT, XJTU_PENG2026_BENCHMARK_SEEDS,
    XJTU_PENG2026_COMMIT,
)
from soh.cycle_data import verify_commit
from soh.soh_models import battery_weights, fit_model, pinned_kan, predict_model, save_model
from soh.xjtu.xjtu_peng2026_benchmark import author_api

FEATURE_VIEWS = ("raw", "srl", "history")
WANG_DATA_COMMIT = "cc3cc5053caf38f04e0665f7f88cb109144d035e"
MEASURES = ("macro_rmse_pp", "macro_mape_pct")


@dataclass
class Cell:
    cell_id: str
    path: Path
    X: np.ndarray
    rows: np.ndarray


def article_archive(root):
    directory = root / "results/battery"
    rows = [json.loads(line) for line in (directory / "bexp60_strict_tabpfn_cpu.jsonl").read_text(encoding="utf-8").splitlines()]
    splits = {row["unit"]: row for row in rows if row["view"] == "raw" and row["seed"] == 0}
    tabpfn = json.loads((directory / "bexp60_strict_tabpfn_cpu_summary.json").read_bytes())["per_unit"]
    classical = json.loads((directory / "bexp56_strict_rerun_summary.json").read_bytes())["per_unit"]
    names = {"gbdt": "GBDT", "ridge": "Ridge"}
    output = {}
    for unit, items in tabpfn.items():
        scores = {f"TabPFN {view}": 100 * record["median"] for view, record in items.items()}
        for key, record in classical[unit].items():
            model, view = key.split("|")
            scores[f"{names[model]} {view}"] = 100 * record["median"]
        best = min(scores, key=scores.get)
        output[unit] = {"peng_best_model": best, "peng_best_rmse_pp": scores[best],
                        "peng_tabpfn_raw_rmse_pp": scores["TabPFN raw"]}
    return splits, output


def split_paths(root, dataset, batch, archived, author):
    folder = root / f"{dataset} data"
    if dataset == "TJU":
        folder /= author.data.TJU_BATCHES[int(batch)]
    paths = [path for path in sorted(folder.rglob("*.csv")) if path.stem in archived["rows_kept"]]
    if len(paths) != len(archived["rows_kept"]) or {p.stem for p in paths} != set(archived["rows_kept"]):
        raise ValueError(f"Published battery roster differs in {archived['unit']}")
    return ([p for p in paths if p.stem not in archived["per_cell"]],
            [p for p in paths if p.stem in archived["per_cell"]])


def read_cells(paths, archived, author):
    columns = author.data.FEATURE_COLS
    cells = []
    for path in paths:
        raw = pd.read_csv(path, usecols=columns).loc[:, columns].to_numpy(dtype=float)
        rows = np.flatnonzero(np.isfinite(raw).all(axis=1))
        if len(rows) != archived["rows_kept"][path.stem] or rows[0] != archived["first_record_index"][path.stem]:
            raise ValueError(f"Strict reader does not reproduce the retained row count in {path.name}")
        cells.append(Cell(path.stem, path, raw[rows], rows))
    return cells


def targets(cells, nominal):
    y = np.concatenate([pd.read_csv(c.path, usecols=["capacity"]).capacity.to_numpy()[c.rows] for c in cells]) / nominal
    if not (np.isfinite(y).all() and (y > 0).all()):
        raise ValueError("Invalid retained capacity")
    return y


def source_bounds(cells):
    pooled = np.concatenate([c.X for c in cells])
    lower = pooled.min(axis=0)
    span = pooled.max(axis=0) - lower
    return lower, np.where(span == 0, 1.0, span)


def build_features(cells, lower, span, views, author):
    normalized = [2 * (cell.X - lower) / span - 1 for cell in cells]
    age = len(author.data.FEATURE_COLS)
    matrices = {}
    for view in views:
        values = np.concatenate([author.build_xy(x, view, "scaled200") for x in normalized])
        # The same published columns are used. Move age last for the physics derivative.
        matrices[view] = np.column_stack((values[:, :age], values[:, age + 1:], values[:, age]))
    return matrices


def cell_rows(cells):
    return np.repeat([c.cell_id for c in cells], [len(c.rows) for c in cells]), np.concatenate([c.rows for c in cells])


def candidates(include_tabpfn):
    configs = {config.name: config for config in SOH_ARCHITECTURES}
    choices = {(family if view == "raw" else f"{family}_{view}"): (configs[family], view)
               for family in ("ridge", "histgb") for view in FEATURE_VIEWS}
    for model in ("wang_32x2", "wang_32x2_data", "kan_16x1", "kan_16x1_data"):
        choices[model] = configs[model], "history"
    for view in ("raw", "history"):
        choices[f"catboost_{view}"] = None, view
    if include_tabpfn:
        choices["tabpfn"] = SOH_TABPFN, "raw"
    return choices


def fit_candidate(config, x, y, cells, cycles, ids, seed, args, kan):
    if config is None:
        model = CatBoostRegressor(depth=4, iterations=450, learning_rate=0.045, random_seed=seed,
                                   thread_count=BENCHMARK_THREADS, verbose=False, allow_writing_files=False)
        return model.fit(x[ids], y[ids], sample_weight=battery_weights(cells[ids]))
    return fit_model(config, x[ids], y[ids], cells[ids], cycles=cycles[ids], epochs=args.epochs,
                     seed=seed, device=args.device, kan=kan, tabpfn_checkpoint=args.tabpfn_checkpoint)


def select_models(train, nominal, choices, args, author, kan):
    train_cells, train_cycles = cell_rows(train)
    y = targets(train, nominal)
    oof = {name: np.full(len(y), np.nan) for name in choices}
    splits = []
    for fit, val in GroupKFold(SOH_SEARCH_FOLDS).split(train, groups=[c.cell_id for c in train]):
        training, validation = [train[i] for i in fit], [train[i] for i in val]
        train_names, val_names = [c.cell_id for c in training], [c.cell_id for c in validation]
        assert set(train_names).isdisjoint(val_names)
        train_mask, val_mask = np.isin(train_cells, train_names), np.isin(train_cells, val_names)
        lower, span = source_bounds(training)
        x_fit = build_features(training, lower, span, FEATURE_VIEWS, author)
        x_val = build_features(validation, lower, span, FEATURE_VIEWS, author)
        ids, _ = author.subsample(np.arange(train_mask.sum()), y[train_mask], author.context_cap, args.selection_seed)
        for name, (config, view) in choices.items():
            model = fit_candidate(config, x_fit[view], y[train_mask], train_cells[train_mask], train_cycles[train_mask],
                                  ids, args.selection_seed, args, kan)
            oof[name][val_mask] = predict_model(model, x_val[view])
        splits.append(dict(train_cells=train_names, validation_cells=val_names, context_rows=len(ids)))
    validation = pd.DataFrame({name: summarize(train_cells, y, pred)[0] for name, pred in oof.items()}).T
    validation["objective"] = validation[list(MEASURES)].div(validation.loc["ridge", list(MEASURES)].clip(lower=1e-10)).mean(axis=1)
    best = validation.objective.idxmin()
    weights, objective = select_blend({name: pred[None, :] for name, pred in oof.items()}, y, train_cells, best)
    return best, weights, objective, validation.sort_values("objective"), splits, y


def run_unit(unit, dataset, batch, archived, paper, args, author, kan):
    train_paths, test_paths = split_paths(args.data, dataset, batch, archived, author)
    nominal = {"XJTU": 2.0, "TJU": author.data.TJU_NOMINAL.get(batch), "MIT": 1.1, "HUST": 1.1}[dataset]
    train = read_cells(train_paths, archived, author)
    train_cells, train_cycles = cell_rows(train)
    choices = candidates(args.tabpfn_checkpoint is not None)
    best, weights, objective, ranking, folds, train_y = select_models(train, nominal, choices, args, author, kan)
    folder = args.output / unit
    folder.mkdir()
    selection = dict(best_single=best, weights=weights, objective=objective, folds=folds,
                     test_cells=[p.stem for p in test_paths], model_views={name: choices[name][1] for name in weights})
    (folder / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    ranking.to_csv(folder / "validation_ranking.csv", index_label="model")
    lower, span = source_bounds(train)
    np.savez_compressed(folder / "source_scaler.npz", lower=lower, span=span)
    views = tuple(dict.fromkeys(choices[name][1] for name in weights))
    train_x = build_features(train, lower, span, views, author)
    print(f"{unit}: locked blend {weights} before reading test inputs", flush=True)
    test = read_cells(test_paths, archived, author)
    test_cells, test_cycles = cell_rows(test)
    if len(test_cycles) != archived["n_test_rows"]:
        raise ValueError(f"Incorrect held-out row count in {unit}")
    test_x = build_features(test, lower, span, views, author)
    records = []
    for seed in XJTU_PENG2026_BENCHMARK_SEEDS:
        ids, _ = author.subsample(np.arange(len(train_y)), train_y, author.context_cap, seed)
        if len(ids) != archived["n_train_rows"]:
            raise ValueError(f"Context size differs from Peng in {unit}")
        predictions = {}
        for name in weights:
            config, view = choices[name]
            model = fit_candidate(config, train_x[view], train_y, train_cells, train_cycles, ids, seed, args, kan)
            predictions[name] = predict_model(model, test_x[view]).astype(float)
            model_dir = folder / f"seed_{seed}" / name
            model_dir.mkdir(parents=True)
            save_model(model, model_dir)
        blend = sum(weights[name] * prediction for name, prediction in predictions.items())
        records.append((seed, ids, predictions[best], blend))
        print(f"{unit}: refit seed {seed}", flush=True)

    # Test capacity is first read after fixing all predictions, including all seed refits.
    truth = targets(test, nominal)
    traces, rows = [], []
    for seed, ids, single, blend in records:
        for role, estimate in (("single", single), ("blend", blend)):
            metrics, _ = summarize(test_cells, truth, estimate)
            rows.append(dict(unit=unit, seed=seed, role=role, train_rows=len(ids), test_cells=len(test), **metrics, **paper))
        traces.append(pd.DataFrame(dict(seed=seed, cell=test_cells, original_row=test_cycles, target=truth,
                                        single=single, blend=blend)))
    pd.concat(traces, ignore_index=True).to_csv(folder / "test_predictions.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "metrics_by_seed.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=XJTU_PENG2026_BENCHMARK_AUTHOR)
    parser.add_argument("--data", type=Path, default=XJTU_PENG2026_BENCHMARK_CSV_ROOT)
    parser.add_argument("--kan-source", type=Path, default=PROJECT_ROOT / "artifacts" / LIU_SNAPSHOT)
    parser.add_argument("--tabpfn-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--units", nargs="+")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.epochs < 1 or args.selection_seed < 0:
        parser.error("Use positive epochs and a non-negative selection seed")
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    author = author_api(args.author.resolve())
    splits, paper = article_archive(args.author)
    available = {unit: (dataset, batch) for unit, dataset, batch in author.data.FIT_UNITS}
    units = list(available) if args.units is None else list(dict.fromkeys(args.units))
    if set(units) - available.keys():
        parser.error(f"Unknown units: {set(units) - available.keys()}")
    kan = pinned_kan(args.kan_source)
    args.device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = dict(peng_commit=XJTU_PENG2026_COMMIT, wang_data_commit=WANG_DATA_COMMIT, units=units,
                      reader="strict_online", normalization="source", context_cap=author.context_cap,
                      selection_seed=args.selection_seed, refit_seeds=list(XJTU_PENG2026_BENCHMARK_SEEDS),
                      epochs=args.epochs, device=str(args.device), candidates=list(candidates(args.tabpfn_checkpoint is not None)),
                      tabpfn_sha256=sha256(args.tabpfn_checkpoint) if args.tabpfn_checkpoint else None)
    (args.output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    torch.set_num_threads(BENCHMARK_THREADS)
    with threadpool_limits(limits=BENCHMARK_THREADS):
        rows = [run_unit(unit, *available[unit], splits[unit], paper[unit], args, author, kan) for unit in units]
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(args.output / "metrics_by_seed.csv", index=False)
    keys = ["unit", "role", "train_rows", "test_cells", "scored_rows", "peng_best_model", "peng_best_rmse_pp",
            "peng_tabpfn_raw_rmse_pp"]
    summary = table.groupby(keys, sort=False, as_index=False)[list(MEASURES)].median()
    summary["rmse_gain_vs_peng_best_pct"] = 100 * (1 - summary.macro_rmse_pp / summary.peng_best_rmse_pp)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
