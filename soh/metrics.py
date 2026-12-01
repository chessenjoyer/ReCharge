"""Cycle-level errors averaged with equal weight for every scored battery."""

import numpy as np
import pandas as pd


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
