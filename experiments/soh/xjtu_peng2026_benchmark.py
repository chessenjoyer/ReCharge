"""Re-run Peng et al. (2026) Table 10 on XJTU and compare source-only tuning."""

import argparse
from functools import cache
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "artifacts/article_sources/peng_srl_soh"
CSV_ROOT = ROOT / "artifacts/article_sources/wang_pinn4soh_full/data"
OUT = ROOT / "artifacts/xjtu_peng2026_benchmark"
SEEDS = range(5)
ARCHIVES = AUTHOR / "results/battery"
XJTU_BATCHES = ("2C", "3C", "R2.5", "R3", "RW", "satellite")


@cache
def author_api():
    if not (AUTHOR / "battery_lab" / "data_adapters.py").is_file():
        raise FileNotFoundError(f"Missing Peng source in {AUTHOR}. See experiments/soh/README.md.")
    sys.path.insert(0, str(AUTHOR))
    try:
        from battery_lab import data_adapters
        from battery_lab.protocols import CONTEXT_CAP, subsample_context
        from experiments.bexp50_linear_baseline import MODELS, assemble, evaluate
    finally:
        sys.path.remove(str(AUTHOR))
    return SimpleNamespace(data=data_adapters, context_cap=CONTEXT_CAP, subsample=subsample_context,
                           models=MODELS, assemble=assemble, evaluate=evaluate)


def configs():
    for view in ("raw", "history"):
        for depth in (3, 5):
            yield f"CatBoost {view} d{depth}", view, lambda seed, depth=depth: CatBoostRegressor(
                depth=depth, iterations=550, learning_rate=0.045, random_seed=seed,
                thread_count=3, verbose=False, allow_writing_files=False)
        for leaves in (7, 15):
            yield f"HistGB {view} l{leaves}", view, lambda seed, leaves=leaves: HistGradientBoostingRegressor(
                max_leaf_nodes=leaves, max_iter=250, learning_rate=0.05, l2_regularization=0.2,
                random_state=seed, early_stopping=False)
    for alpha in (1, 25, 250):
        yield f"Quadratic Ridge raw a{alpha}", "raw", lambda seed, alpha=alpha: make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(), Ridge(alpha=alpha))


def matrices(train, evaluate_cells, view):
    author = author_api()
    normal = author.data.normalize_cells([*train, *evaluate_cells], "source", source_cells=train)
    return author.assemble(train, normal, view, "scaled200"), author.assemble(evaluate_cells, normal, view, "scaled200")


def candidate_predict(train, evaluate_cells, view, build, seed):
    author = author_api()
    (x, y, _), (u, z, ids) = matrices(train, evaluate_cells, view)
    x, y = author.subsample(x, y, author.context_cap, seed)
    model = build(seed).fit(x, y)
    return pd.DataFrame(dict(cell=ids, target=z, prediction=np.clip(model.predict(u), 0.0, 1.2)))


def score(frame):
    error = frame.prediction - frame.target
    values = frame.assign(se=error ** 2, ae=error.abs(), ape=error.abs() / frame.target)
    cells = values.groupby("cell")[["se", "ae", "ape"]].mean()
    return dict(rmse=float(np.sqrt(cells.se).mean() * 100), mae=float(cells.ae.mean() * 100),
                mape=float(cells.ape.mean() * 100), worst_rmse=float(np.sqrt(cells.se).max() * 100))


def run(batch, published):
    author = author_api()
    unit = author.data.load_fit_unit("XJTU", batch, reader="strict_online")
    source, test = unit.train_cells, unit.test_cells
    if len(source) < 3 or len(test) < 2:
        raise ValueError(f"Missing original train/test cells for {batch}")
    if not all(np.isfinite(c.y).all() and (c.y > 0).all() for c in unit.cells):
        raise ValueError(f"Invalid published label in {batch}")
    table, predictions = [], []
    for template, views in (("gbdt", ("raw", "srl", "history")), ("ridge", ("raw", "srl"))):
        for view in views:
            name = f"Peng {template} {view}"
            for seed in SEEDS:
                result = author.evaluate(unit, view, template, seed, "source", author.context_cap)
                (x, y, _), (u, z, ids) = matrices(source, test, view)
                x, y = author.subsample(x, y, author.context_cap, seed)
                pred = author.models[template](x, y, u, seed)
                frame = pd.DataFrame(dict(cell=ids, target=z, prediction=pred))
                scores = score(frame)
                if abs(scores["rmse"] / 100 - result["rmse_cell_macro"]) > 1e-10:
                    raise ValueError(f"Local scoring disagrees with the author function: {batch} {name}")
                table.append(dict(batch=batch, model=name, seed=seed, **scores))
                predictions.append(frame.assign(batch=batch, model=name, seed=seed))
            got = np.median([r["rmse"] for r in table if r["model"] == name])
            expected = 100 * published[unit.unit_id][f"{template}|{view}"]["median"]
            print(f"{batch} {name}: {got:.4f} vs published {expected:.4f}; delta {got - expected:+.5f} pp", flush=True)

    folds = list(GroupKFold(3).split(np.arange(len(source)), groups=[c.cell_id for c in source]))
    tuned = []
    for name, view, build in configs():
        dev = pd.concat([candidate_predict([source[i] for i in fit], [source[i] for i in val], view, build, 42)
                         for fit, val in folds], ignore_index=True)
        tuned.append((score(dev)["rmse"], name, view, build, dev))
    tuned.sort(key=lambda row: row[0])
    kept = []
    for candidate in tuned:
        family = candidate[1].split()[0]
        if family not in {row[1].split()[0] for row in kept}:
            kept.append(candidate)
    a, b = tuned[:2]
    if not a[-1][["cell", "target"]].equals(b[-1][["cell", "target"]]):
        raise ValueError("Candidate validation rows differ")
    weight = min(np.linspace(0, 1, 11), key=lambda w: score(
        a[-1].assign(prediction=w * a[-1].prediction + (1 - w) * b[-1].prediction))["rmse"])
    (OUT / f"selection_{batch}.json").write_text(json.dumps({
        "train": [c.cell_id for c in source], "test": [c.cell_id for c in test],
        "test_rows": {c.cell_id: len(c.y) for c in test},
        "validation": "GroupKFold(3) within source; select by mean per-cell RMSE",
        "validation_models": {row[1]: row[0] for row in tuned},
        "validation_winner": a[1], "blend": [a[1], b[1]], "weight_on_first": weight,
    }, indent=2), encoding="utf-8")
    for seed in SEEDS:
        fitted = {name: candidate_predict(source, test, view, build, seed)
                  for _, name, view, build, _ in kept + [b]}
        first, second = fitted[a[1]], fitted[b[1]]
        used = {row[1]: fitted[row[1]] for row in kept}
        used["Validation blend"] = first.assign(prediction=weight * first.prediction + (1 - weight) * second.prediction)
        for name, part in used.items():
            table.append(dict(batch=batch, model=name, seed=seed, **score(part)))
            predictions.append(part.assign(batch=batch, model=name, seed=seed))
    print(f"{batch} model selected by validation: {a[1]}", flush=True)
    return pd.DataFrame(table), pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CSV_ROOT)
    parser.add_argument("--batches", nargs="+", choices=XJTU_BATCHES, default=XJTU_BATCHES)
    args = parser.parse_args()
    author = author_api()
    author.data.DATA_ROOT = args.data.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    published = json.loads((ARCHIVES / "bexp56_strict_rerun_summary.json").read_text(encoding="utf-8"))["per_unit"]
    tabpfn = json.loads((ARCHIVES / "bexp60_strict_tabpfn_cpu_summary.json").read_text(encoding="utf-8"))
    batch_results = [run(batch, published) for batch in args.batches]
    per_seed = pd.concat([r[0] for r in batch_results], ignore_index=True)
    per_seed.to_csv(OUT / "metrics_per_seed.csv", index=False)
    pd.concat([r[1] for r in batch_results], ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    summary = per_seed.groupby(["batch", "model"], as_index=False)[["rmse", "mae", "mape", "worst_rmse"]].median()
    summary = summary.sort_values(["batch", "rmse"])
    summary.to_csv(OUT / "metrics.csv", index=False)
    input_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted((author.data.DATA_ROOT / "XJTU data").glob("*.csv"))}
    (OUT / "protocol.json").write_text(json.dumps({
        "author_code": "https://github.com/13927/srl-battery-soh/tree/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b",
        "target": "released capacity / 2.0 Ah",
        "reader": "strict_online", "cycle": "retained index / 200",
        "source_rows_per_seed": author.context_cap, "seeds": list(SEEDS),
        "test_metric": "median across seeds of the mean per-cell RMSE",
        "published_comparison": {k: v for k, v in published.items() if k.startswith("XJTU-")},
        "published_tabpfn": tabpfn,
        "csv_sha256": input_hashes,
    }, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
