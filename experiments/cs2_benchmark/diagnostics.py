"""Post-fit error breakdown. No diagnostics enter features, epoch selection or weights."""
import numpy as np
import pandas as pd


def gap_stats(pred, y):
    row = y.index.get_level_values("original_row").to_numpy()
    if (y.index.get_level_values("cell").nunique() != 1
            or not pred.index.equals(y.index) or np.any(np.diff(row) <= 0)):
        raise ValueError("Expected aligned, ordered predictions for one cell")
    after = np.r_[False, np.diff(row) > 1]
    absolute = 100 * (pred-y).abs().to_numpy()
    return dict(rows=len(y), after_gap=after.sum(),
                mae_gap_pp=absolute[after].mean(), mae_other_pp=absolute[~after].mean(),
                squared_error_pct=100*np.square(absolute[after]).sum()/np.square(absolute).sum(),
                peak_after_gap=bool(after[absolute.argmax()]))


def pooled_gaps(gaps, scores):
    """Pool errors over rows only for this post-hoc breakdown of squared errors."""
    data = scores[scores.model == "expanded"].merge(
        gaps, on=["held", "seed", "rows"], validate="one_to_one")
    if len(data) != 20:
        raise ValueError("Missing out-of-fold predictions")
    rows = []
    for seed, frame in data.groupby("seed"):
        counts = frame.after_gap
        other = frame.rows - counts
        if counts.sum() != 26 or other.sum() != 3885:
            raise ValueError("Unexpected gap counts")
        sums = frame.rows * frame.rmse_pp**2
        rows.append(dict(seed=seed, after_gap=counts.sum(), other=other.sum(),
                         mae_gap_pp=np.average(frame.mae_gap_pp, weights=counts),
                         mae_other_pp=np.average(frame.mae_other_pp, weights=other),
                         squared_error_pct=np.average(frame.squared_error_pct, weights=sums)))
    return pd.DataFrame(rows)
