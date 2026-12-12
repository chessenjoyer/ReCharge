"""Weight selection on out-of-fold predictions, macro-averaged over cells."""
from itertools import combinations
import numpy as np


def combine(table, weights):
    if not weights or min(weights.values()) < 0 or abs(sum(weights.values())-1) > 1e-10:
        raise ValueError("Weights must form a probability vector")
    return sum(table[key].to_numpy() * w for key, w in weights.items())


def metrics(errors, target, cells):
    _, ix = np.unique(cells, return_inverse=True)
    count = np.bincount(ix)
    return {
        "rmse_pp": float(100*np.sqrt(np.bincount(ix, errors**2)/count).mean()),
        "mape_pct": float(100*(np.bincount(ix, abs(errors/target))/count).mean()),
    }


def select(oof, target):
    """Search the simplex in 1% steps, using at most one epoch of the network."""
    cells = oof.index.get_level_values("cell").to_numpy()
    err = oof.to_numpy() - target[:, None]
    if not np.isfinite(err).all() or np.any(target <= 0):
        raise ValueError("Invalid out-of-fold table")
    grams = []
    for cell in np.unique(cells):
        a = err[cells == cell]
        grams.append(a.T @ a / len(a))
    grams = np.asarray(grams)
    scores = np.sqrt(np.diagonal(grams, axis1=1, axis2=2)).mean(axis=0)
    net = [i for i, k in enumerate(oof) if k.startswith("balance_") and k[8:].isdigit()]
    best_epoch = min(net, key=scores.__getitem__)
    candidates = [i for i in range(len(oof.columns)) if i not in net or i == best_epoch]
    if len(candidates) < 3:
        raise ValueError("At least three candidates required")
    grid = np.array([(i, j, 100-i-j) for i in range(101) for j in range(101-i)]) / 100
    products = (grid[:, :, None] * grid[:, None, :]).reshape(-1, 9)
    optimum = np.inf
    for ids in combinations(candidates, 3):
        mse = products @ grams[:, ids, :][:, :, ids].reshape(-1, 9).T
        curve = np.sqrt(mse.clip(min=0)).mean(axis=1)
        j = curve.argmin()
        if curve[j] < optimum - 1e-12:
            optimum = curve[j]
            weights = {oof.columns[i]: float(v) for i, v in zip(ids, grid[j]) if v}
    validation = metrics(combine(oof, weights) - target, target, cells)
    return {"weights": weights, "network": oof.columns[best_epoch], "validation": validation}
