"""Score fixed predictions per battery and aggregate Peng's five refits."""

import numpy as np
import pandas as pd

from soh.metrics import summarize
from soh.constants import DEFAULT_SEED
from soh.blend_selection import select_blend

MEASURES = ("macro_rmse_pp", "macro_mape_pct")
NEIGHBOR_TOLERANCE = 1e-5


def paired_risk(errors, baseline):
    """Worst relative change in the two errors, plus one paired standard error."""
    relative = (errors - baseline) / baseline.mean(axis=0)
    upper = relative.mean(axis=0) + relative.std(axis=0, ddof=1) / np.sqrt(len(relative))
    return float(upper.max())


def rank_source_predictions(cells, target, predictions):
    """Choose a single regressor and a sparse convex blend from source OOF only."""
    table = pd.DataFrame({name: summarize(cells, target, values)[0] for name, values in predictions.items()}).T
    errors = table[list(MEASURES)]
    table['objective'] = errors.div(errors.loc['ridge'].clip(lower=1e-10)).mean(axis=1)
    best = table.objective.idxmin()
    weights, objective = select_blend({k: v[None, :] for k, v in predictions.items()}, target, cells, best)
    return best, weights, objective, table


def predict_fixed_batches(model, x, filler, audit):
    """Probe each query block and isolate all queries if neighboring rows affect a probe."""
    if not len(x) or not len(filler):
        raise ValueError("Expected non-empty queries and training padding")

    def predict(batch):
        out = np.asarray(model.predict(batch))
        if out.shape != (len(batch),) or not np.isfinite(out).all():
            raise ValueError("Expected one finite SoH prediction per query row")
        return out

    def isolated(row, pos):
        batch = filler.copy()
        batch[pos] = row
        return predict(batch)[pos]

    predictions, delta = [], 0.0
    for start in range(0, len(x), len(filler)):
        values = x[start:start + len(filler)]
        batch = filler.copy()
        batch[:len(values)] = values
        pred = predict(batch)[:len(values)]
        if audit and len(values) > 1:
            for pos in sorted({0, len(values) // 2, len(values) - 1}):
                difference = float(isolated(values[pos], pos)) - float(pred[pos])
                delta = max(delta, abs(difference))
        predictions.append(pred)
    batched = np.concatenate(predictions)
    if delta > NEIGHBOR_TOLERANCE:
        safe = np.array([isolated(row, i % len(filler)) for i, row in enumerate(x)])
        return safe, max(delta, float(np.max(np.abs(safe - batched))))
    return batched, delta


def score_refits(folder, unit, records, test_cells, test_cycles, truth, paper):
    """Write aligned single and blend forecasts and one macro score per refit."""
    traces, rows = [], []
    cell_count = len(np.unique(test_cells))
    for seed, ids, single, blend in records:
        for role, estimate in (("single", single), ("blend", blend)):
            metrics, _ = summarize(test_cells, truth, estimate)
            rows.append(dict(unit=unit, seed=seed, role=role, train_rows=len(ids), test_cells=cell_count,
                             **metrics, **paper))
        traces.append(pd.DataFrame(dict(seed=seed, cell=test_cells, original_row=test_cycles, target=truth,
                                        single=single, blend=blend)))
    pd.concat(traces, ignore_index=True).to_csv(folder / "test_predictions.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "metrics_by_seed.csv", index=False)
    return table


def summarize_seeds(table):
    """Take the median of the per-seed battery-macro scores within each unit and role."""
    keys = ["unit", "role", "train_rows", "test_cells", "scored_rows", "peng_best_model", "peng_best_rmse_pp",
            "peng_tabpfn_raw_rmse_pp"]
    summary = table.groupby(keys, sort=False, as_index=False)[list(MEASURES)].median()
    summary["rmse_gain_vs_peng_best_pct"] = 100 * (1 - summary.macro_rmse_pp / summary.peng_best_rmse_pp)
    return summary


def paired_intervals(records, draws=2000, models=("heldout_blend", "cell_stack"), reference="heldout_single"):
    """Resample entire test batteries inside each fixed group, retaining matched seeds and strategies."""
    rng = np.random.default_rng(DEFAULT_SEED)
    comparisons = {(m, k): [] for m in models for k in ("rmse_pp", "mape_pct")}
    for _, group in records.groupby("unit", sort=True):
        batteries = sorted(group.cell.unique())
        ids = rng.integers(len(batteries), size=(draws, len(batteries)))
        # Row zero reproduces the score on the observed batteries.
        ids = np.vstack([np.arange(len(batteries)), ids])
        for (model, metric), values in comparisons.items():
            wide = group.pivot(index="cell", columns=["model", "seed"], values=metric).loc[batteries]
            if (not np.isfinite(wide.to_numpy()).all()
                    or not {model, reference}.issubset(wide.columns.get_level_values("model"))
                    or set(wide[model].columns) != set(wide[reference].columns)):
                raise ValueError("Unpaired test scores cannot be bootstrapped")
            fresh = wide[model].to_numpy()[ids].mean(axis=1)
            base = wide[reference].to_numpy()[ids].mean(axis=1)
            values.append(np.median(fresh, axis=1) - np.median(base, axis=1))
    rows = []
    for (model, metric), values in comparisons.items():
        delta = np.mean(values, axis=0)
        lower, upper = np.quantile(delta[1:], [.025, .975])
        rows.append(dict(model=model, reference=reference, metric=metric, change=delta[0],
                         lower_95=lower, upper_95=upper, bootstrap_draws=draws, seed=DEFAULT_SEED))
    return pd.DataFrame(rows)
