"""SoH errors pooled over cycles or averaged over batteries, in percentage units."""

import numpy as np
import pandas as pd


def pooled_scores(target, prediction):
    """RMSE in SoH percentage points and MAPE in percent over paired cycle forecasts."""
    truth = np.asarray(target, dtype=float)
    forecast = np.asarray(prediction, dtype=float)
    if truth.ndim != 1 or truth.shape != forecast.shape or not len(truth):
        raise ValueError("Expected a non-empty pair of aligned one-dimensional arrays")
    if not (np.isfinite(truth).all() and np.isfinite(forecast).all() and (truth > 0).all()):
        raise ValueError("Pooled scores require finite forecasts and finite positive SoH labels")
    error = forecast - truth
    return 100 * np.sqrt(np.mean(error**2)), 100 * np.mean(np.abs(error) / truth)


def pool_error_summaries(parts):
    """Pool disjoint sets of cycles using their counts, squared errors and relative errors."""
    counts = parts["rows"].to_numpy()
    if not len(counts) or not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Expected a positive cycle count in each part")
    return pd.Series(dict(rows=int(counts.sum()),
                          rmse_pp=np.sqrt(np.average(parts.rmse_pp**2, weights=counts)),
                          mape_pct=np.average(parts.mape_pct, weights=counts)))


def summarize(cells, y, prediction):
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite SoH predictions")
    keep = np.isfinite(y) & (y > 0)
    error = prediction[keep].astype(float) - y[keep]
    if not keep.any():
        raise ValueError("No finite positive SoH labels to score")
    per_cell = pd.DataFrame({
        "cell": cells[keep],
        "squared_error": error ** 2,
        "relative_error": np.abs(error) / y[keep],
    }).groupby("cell", sort=True).agg(rows=("squared_error", "size"),
                                    mse=("squared_error", "mean"),
                                    mape_pct=("relative_error", "mean"))
    per_cell["rmse_pp"] = 100 * np.sqrt(per_cell.pop("mse"))
    per_cell["mape_pct"] *= 100
    metrics = {
        "scored_rows": int(keep.sum()),
        "macro_rmse_pp": float(per_cell.rmse_pp.mean()),
        "macro_mape_pct": float(per_cell.mape_pct.mean()),
    }
    return metrics, per_cell.reset_index()
