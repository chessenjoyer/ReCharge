"""Learn at most five causal experts, balancing regimes and then cells."""

import numpy as np
from scipy.optimize import minimize

from soh.constants import MAX_ENSEMBLE_MODELS


def fit_weights(frame, names, span):
    """Fit convex weights for the level and, if requested, the short-term deviation."""
    groups = frame.index.droplevel("original_row")
    codes, ids = groups.factorize(sort=True)
    regimes = ids.get_level_values(0)
    n_cells = regimes.value_counts()
    mass = 1. / (regimes.map(n_cells).to_numpy() * len(n_cells))
    counts = np.bincount(codes)
    y = frame.target.to_numpy() * 100.
    x = frame[names].to_numpy() * 100.
    branches = 1 if span == 1 else 2
    if branches == 2:
        slow = frame[names].groupby(level=["group", "cell"]).transform(
            lambda part: part.ewm(span=span, adjust=False).mean()
        ).to_numpy() * 100.
        x = np.column_stack((slow, x - slow))
    k = len(names)
    step = (mass / counts)[codes]

    def objective(w):
        e = x @ w - y
        rms = np.sqrt(np.bincount(codes, e * e) / counts + 1e-10)
        absolute = np.sqrt(e * e + 1e-6)
        score = mass @ rms + step @ (100 * absolute / y)
        gradient = x.T @ (step * e * (1 / rms[codes] + 100 / (y * absolute)))
        return score, gradient

    constraint = np.kron(np.eye(branches), np.ones((1, k)))

    def solve(active):
        available = np.tile(active, branches)
        start = available.astype(float) / active.sum()
        fit = minimize(objective, start, jac=True, method="SLSQP",
                       bounds=[(0, int(keep)) for keep in available],
                       constraints={"type": "eq", "fun": lambda w: constraint @ w - 1,
                                    "jac": lambda w: constraint},
                       options={"ftol": 1e-9, "maxiter": 400})
        if not fit.success:
            raise ValueError(f"Constrained stacking failed: {fit.message}")
        return fit.x.reshape(branches, k)

    weights = solve(np.ones(k, dtype=bool))
    # Keep experts contributing to either horizon, then refit with fixed support.
    keep = np.argsort(-weights.max(axis=0), kind="stable")[:MAX_ENSEMBLE_MODELS]
    if k > len(keep):
        weights = solve(np.isin(np.arange(k), keep))
    result = {"span": span}
    for key, block in zip(("level", "detail")[:branches], weights, strict=True):
        positive = np.where(block > 1e-7, block, 0)
        result[key] = {n: float(w) for n, w in zip(names, positive / positive.sum()) if w}
    return result


def estimate(frame, plan):
    """No battery label, measurement of capacity or future cycle enters the filter."""
    def weighted(weights):
        if min(weights.values()) < 0 or not np.isclose(sum(weights.values()), 1):
            raise ValueError("Invalid weight vector")
        return sum(frame[n] * w for n, w in weights.items())

    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Unsorted or duplicate cycle")
    current = weighted(plan["level"])
    if plan["span"] == 1:
        return current

    def level(series):
        return series.groupby(level=["group", "cell"]).transform(
            lambda part: part.ewm(span=plan["span"], adjust=False).mean()
        )

    detail = weighted(plan["detail"])
    return level(current) + (detail - level(detail))
