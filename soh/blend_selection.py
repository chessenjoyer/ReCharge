"""Fit a sparse convex blend using only out-of-fold predictions."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from soh.constants import MAX_ENSEMBLE_MODELS


def cell_bagged_weights(oof, target, cells):
    """Average convex stacking weights after leaving out each development battery.

    Columns are the predeclared refit shortlist. First rank the columns using
    the dense solutions, then refit on the common support of at most five.
    Each battery contributes one mean squared-error matrix regardless of life.
    """
    values = np.asarray(oof, dtype=float)
    target = np.asarray(target, dtype=float)
    cells = np.asarray(cells)
    if values.ndim != 2 or not values.shape[1] or len(values) != len(target) or len(target) != len(cells):
        raise ValueError("Expected one row per development target and one column per model")
    if not np.isfinite(values).all() or not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Invalid development forecast or target")
    batteries, ids = np.unique(cells, return_inverse=True)
    if len(batteries) < 3:
        raise ValueError("Leave-one-battery-out stacking requires at least three development batteries")
    errors = values - target[:, None]
    moments = []
    for idx in range(len(batteries)):
        e = errors[ids == idx]
        moments.append(e.T @ e / len(e))
    moments = np.stack(moments)
    # The optimum after excluding a battery uses statistics of the retained batteries only.
    jackknife = (moments.sum(axis=0) - moments) / (len(batteries) - 1)

    def aggregate(columns):
        n = len(columns)
        start = np.full(n, 1.0 / n)
        weights = []
        for cov in jackknife[:, columns][:, :, columns]:
            scale = max(float(cov.diagonal().min()), 1e-12)
            matrix = cov / scale + np.eye(n) / (len(batteries) - 1)
            matrix /= max(float(matrix.diagonal().max()), 1.0)
            result = minimize(lambda w: w @ matrix @ w, start, jac=lambda w: 2 * matrix @ w,
                              method="SLSQP", bounds=[(0, 1)] * n,
                              constraints=[dict(type="eq", fun=lambda w: w.sum() - 1,
                                                jac=lambda w: np.ones_like(w))],
                              options=dict(ftol=1e-10, maxiter=300))
            if not result.success:
                raise ValueError(f"Battery-weighted stack did not converge: {result.message}")
            weights.append(result.x)
        mean = np.maximum(np.mean(weights, axis=0), 0)
        return mean / mean.sum()

    names = np.arange(values.shape[1])
    weights = aggregate(names)
    if len(names) > MAX_ENSEMBLE_MODELS:
        keep = np.sort(np.argsort(-weights, kind="stable")[:MAX_ENSEMBLE_MODELS])
        sparse = np.zeros_like(weights)
        sparse[keep] = aggregate(keep)
        weights = sparse
    weights[weights < 1e-8] = 0
    return weights / weights.sum()


def select_blend(predictions, target, cells, best_model):
    valid = np.isfinite(target) & (target > 0)
    truth = target[valid]
    _, ids, counts = np.unique(cells[valid], return_inverse=True, return_counts=True)
    errors = {name: values[:, valid] - truth for name, values in predictions.items()}

    def metric(error):
        squared = np.stack([np.bincount(ids, weights=e**2) / counts for e in error])
        return np.array([np.sqrt(squared).mean(), (np.abs(error / truth) / counts[ids]).sum(axis=1).mean() / len(counts)])

    baseline = metric(errors["ridge"]).clip(min=1e-12)

    def objective(error):
        return float((metric(error) / baseline).mean())

    chosen = {best_model: 1.0}
    combined = errors[best_model]
    cost = objective(combined)
    for _ in range(MAX_ENSEMBLE_MODELS - 1):
        next_cost, candidate = cost, None
        for name, error in errors.items():
            if name in chosen:
                continue
            difference = error - combined
            optimum = minimize_scalar(lambda w: objective(combined + w * difference), bounds=(0, 1), method="bounded")
            # The objective is convex along the line. Check the grid points around its minimum.
            lower = min(99, max(0, int(np.floor(100 * optimum.x))))
            for w in (lower / 100, (lower + 1) / 100):
                if not 0 < w < 1:
                    continue
                candidate_cost = objective(combined + w * difference)
                if candidate_cost < next_cost - 1e-10:
                    next_cost, candidate = candidate_cost, (name, w)
        if candidate is None:
            break
        name, w = candidate
        chosen = {model: weight * (1 - w) for model, weight in chosen.items()}
        chosen[name] = w
        combined = (1 - w) * combined + w * errors[name]
        cost = next_cost
    return chosen, cost
