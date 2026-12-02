"""Fit within-cell charge-to-capacity increments; anchor the integrated estimate locally."""

import numpy as np
from sklearn.linear_model import Ridge

from soh.peng.data import targets, training_context
from soh.peng.ensemble import component_count


PENALTIES = (.0001, .01)
HORIZONS = (8, 32, 96)
SHARES = (.25, .6, 1.)
GROUPS = {"XJTU-2C", "XJTU-3C", "XJTU-RW", "TJU-1"}


def reserve_slot(weights):
    """Reserve one fit for the increment model; preserve all remaining relative weights."""
    weights = dict(weights)
    if component_count(weights) > 4:
        del weights[min(weights, key=weights.get)]
    if not weights or component_count(weights) > 4:
        raise ValueError("No four-model anchor available")
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def _features(x, median, scale):
    z = np.clip((x - median) / scale, -8., 8.)
    return np.column_stack((z, np.arcsinh(z), z * np.minimum(2., np.abs(z))))


def fit_increments(source, y, indices, penalties=PENALTIES):
    """Only labelled pairs inside the sampled context may influence a slope."""
    x = np.concatenate([cell.X for cell in source])
    y = np.asarray(y, dtype=float)
    sample = np.zeros(len(x), bool)
    sample[indices] = True
    median = np.median(x[sample], axis=0)
    scale = np.subtract(*np.percentile(x[sample], [75, 25], axis=0))
    scale = np.where(scale > 1e-12, scale, 1.)
    matrix, target, weights = [], [], []
    offset = 0
    for cell in source:
        span = slice(offset, offset + len(cell.X))
        keep = np.flatnonzero(sample[span])
        values = _features(cell.X[keep], median, scale)
        age = cell.rows[keep]
        # Looking up a global target here is safe only through these allowed endpoints.
        labels = y[offset + keep]
        offset += len(cell.X)
        starts, ends = [], []
        for hop in (1, 2, 4, 8, 16, 32):
            right = np.arange(hop, len(keep))
            left = right - hop
            length = age[right] - age[left]
            use = (length <= 128) & (length == keep[right] - keep[left])
            starts.extend(left[use])
            ends.extend(right[use])
        if not starts:
            continue
        left, right = np.asarray(starts), np.asarray(ends)
        elapsed = age[right] - age[left]
        matrix.append(np.column_stack((values[right] - values[left], elapsed / 64.)))
        target.append(labels[right] - labels[left])
        precision = 1. / np.maximum(4, elapsed)
        weights.append(precision / precision.sum())
    if not target:
        raise ValueError("No eligible within-cell training pairs")
    dx, dy, w = np.concatenate(matrix), np.concatenate(target), np.concatenate(weights)
    # Each source battery has total weight one.
    fits = {alpha: Ridge(alpha=alpha * w.sum(), fit_intercept=False).fit(dx, dy, sample_weight=w)
            for alpha in penalties}
    return median, scale, fits


def potentials(source, query, group, seed, manifest, penalties=PENALTIES):
    if {cell.cell_id for cell in source} & {cell.cell_id for cell in query}:
        raise ValueError("Increment training and query batteries overlap")
    y = targets(source, group.nominal)
    indices, _ = training_context(group.api, y, seed, manifest)
    median, scale, fits = fit_increments(source, y, indices, penalties)
    design = np.concatenate([np.column_stack((_features(c.X, median, scale), c.rows / 64.))
                             for c in query])
    return {alpha: model.predict(design) for alpha, model in fits.items()}


def observe(anchor, potential, rows, horizon):
    """Transport past model estimates to the present by fitted charge increments."""
    anchor, potential, rows = map(np.asarray, (anchor, potential, rows))
    if anchor.ndim != 1 or anchor.shape != potential.shape or anchor.shape != rows.shape or not len(rows):
        raise ValueError("Expected one aligned nonempty trajectory")
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(rows) != 1), len(rows)]
    corrected = anchor.astype(float, copy=True)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        difference = anchor[lo:hi] - potential[lo:hi]
        sums = np.r_[0., np.cumsum(difference)]
        t = np.arange(hi - lo)
        start = np.maximum(0, t - horizon + 1)
        bias = (sums[t + 1] - sums[start]) / (t + 1 - start)
        updated = potential[lo:hi] + bias
        # Cap a full correction at two percentage points relative to the local anchor.
        corrected[lo:hi] += np.clip(updated - anchor[lo:hi], -.02, .02)
        corrected[lo] = anchor[lo]
    return corrected
