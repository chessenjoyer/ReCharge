"""Fit a sparse convex blend using only out-of-fold predictions."""

import numpy as np
from scipy.optimize import minimize_scalar

from soh.constants import MAX_ENSEMBLE_MODELS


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
