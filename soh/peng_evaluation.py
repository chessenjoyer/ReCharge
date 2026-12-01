"""Score fixed predictions per battery and aggregate Peng's five refits."""

import numpy as np
import pandas as pd

from soh.architecture_search import summarize

MEASURES = ("macro_rmse_pp", "macro_mape_pct")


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
