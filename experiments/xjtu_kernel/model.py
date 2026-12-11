"""Online additive kernel with a fitted ageing trend."""

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist


def features(rows, signals, span):
    """Use only the current row and earlier charge signals from this battery."""
    x = np.asarray(signals, dtype=float)
    if x.shape != (len(rows), 16) or not np.isfinite(x).all():
        raise ValueError("Expected 16 finite inputs per observation")
    if len(rows) == 0 or np.any(np.diff(rows) <= 0):
        raise ValueError("The charge rows must be strictly increasing")
    cc, cv = x[:, 4], x[:, 12]
    current = 3600 * cc / np.maximum(x[:, 5], 1)
    raw = np.column_stack((x, current, cc + cv, cv / np.maximum(cc + cv, 1e-6)))
    frame = pd.DataFrame(raw)
    level = frame.ewm(span=span, adjust=False).mean().to_numpy()
    initial = frame.expanding().mean().to_numpy()
    reference = initial[np.minimum(np.arange(len(rows)), 7)]
    variation = frame.diff().abs().fillna(0).ewm(span=31, adjust=False).mean().to_numpy()
    age = (np.asarray(rows) - rows[0]) / 500
    return np.column_stack((np.sqrt(age), age, level, level - reference, variation))


def blocks(train, query, view):
    # The first columns encode calendar-independent ageing in cycle units.
    if view not in ("median", "log"):
        raise ValueError("Unknown scale")
    reference = np.median(train[:, 40:], axis=0) + 1e-10

    def raw(a):
        x = a[:, 2:].copy()
        if view == "log":
            x[:, 38:] = np.log1p(x[:, 38:] / reference)
        return x

    x = raw(train)
    center = np.median(x, axis=0)
    low, high = np.percentile(x, [15, 85], axis=0)
    scale = np.maximum(high - low, 1e-10)

    def design(a):
        z = np.clip((raw(a) - center) / scale, -3, 3)
        return np.column_stack((a[:, :2], z / np.sqrt(z.shape[1])))

    support = design(train)
    for x in (support, design(query)):
        yield 1 + x[:, :2] @ support[:, :2].T, cdist(x, support, metric="sqeuclidean")


def predict(train, y, query, view, widths, penalties):
    (linear, dist), (cross, dist_cross) = blocks(train, query, view)
    for width in widths:
        gram = linear + np.exp(-dist / width)
        kernel = cross + np.exp(-dist_cross / width)
        weights = [solve(gram + penalty * np.eye(len(y)), y - .96, assume_a="pos")
                   for penalty in penalties]
        scores = .96 + kernel @ np.stack(weights, axis=1)
        for penalty, score in zip(penalties, scores.T, strict=True):
            yield width, penalty, score
