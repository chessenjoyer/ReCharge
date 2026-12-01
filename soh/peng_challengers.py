"""Regressors for the battery-held-out Peng follow-up experiments."""

import hashlib

from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
import numpy as np

from soh.peng_data import build_features, source_bounds, targets


FOLLOWUP_GROUPS = ("XJTU-2C", "XJTU-RW", "XJTU-3C", "TJU-1", "MIT")


def local_pls(x, y, q, dim):
    # Learn a low-dimensional distance from training charges, then fit a local linear response.
    pls = PLSRegression(n_components=dim).fit(x, y)
    z, u = pls.transform(x), pls.transform(q)
    scale = np.maximum(z.std(axis=0), 1e-8)
    z, u = z / scale, u / scale
    nn = NearestNeighbors(n_neighbors=min(96, len(z))).fit(z)
    chunks = []
    for start in range(0, len(u), 256):
        rows = u[start:start+256]
        dist, idx = nn.kneighbors(rows)
        weight = np.exp(-2 * (dist / np.maximum(dist[:, -1:], 1e-8))**2)
        delta = z[idx] - rows[:, None, :]
        design = np.concatenate([np.ones((*idx.shape, 1)), delta], axis=2)
        trans = (design * weight[:, :, None]).transpose(0, 2, 1)
        ridge = np.diag([1e-8] + [.25] * dim)
        coef = np.linalg.solve(trans @ design + ridge, trans @ y[idx, None])
        chunks.append(coef[:, 0, 0])
    return np.concatenate(chunks)


KERNEL_MODELS = ("kernel_raw", "kernel_history")
MODEL_VIEWS = {
    "gbdt_raw": "raw", "gbdt_srl": "srl", "gbdt_history": "history",
    "extra_history": "history", "local_pls4": "history", "local_pls8": "history",
    "kernel_raw": "raw", "kernel_history": "history",
}


def radial_pls(x, y, query):
    """Fit a linear trend and radial basis functions in training-only PLS coordinates."""
    pls = PLSRegression(n_components=6).fit(x, y)
    z = pls.transform(x)
    scale = np.maximum(z.std(axis=0), 1e-8)
    z = z / scale
    center_ids = np.random.default_rng(42).choice(len(y), min(len(y), 192), replace=False)
    centers = z[center_ids]

    def design(u):
        distance = cdist(u, centers, metric="sqeuclidean")
        return np.column_stack([u, np.exp(-distance / 3), np.exp(-distance / 12)])

    model = Ridge(alpha=.12).fit(design(z), y)
    return model.predict(design(pls.transform(query) / scale))


def new_predictions(source, query, api, seed, context, nominal, names):
    """Compute the requested new models; the remaining columns come from cached forecasts."""
    models = sorted(set(names).intersection(MODEL_VIEWS))
    if not models:
        return {}
    if {c.cell_id for c in source} & {c.cell_id for c in query}:
        raise ValueError("Training and evaluation batteries overlap")
    truth = targets(source, nominal)
    indices, _ = api.subsample(np.arange(len(truth)), truth, api.context_cap, seed)
    digest = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
    if digest != context["sample_sha256"]:
        raise ValueError("Training context differs from the published split")
    views = {MODEL_VIEWS[name] for name in models}
    bounds = source_bounds(source)
    train, heldout = [build_features(cells, *bounds, views, api, age_last=False) for cells in (source, query)]
    y = truth[indices]
    predictions = {}
    for name in models:
        view = MODEL_VIEWS[name]
        x, q = train[view][indices], heldout[view]
        if name.startswith("gbdt_"):
            values = api.models["gbdt"](x, y, q, seed)
        elif name == "extra_history":
            model = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=3, max_features=.8,
                                        n_jobs=2, random_state=seed)
            values = model.fit(x, y).predict(q)
        elif name in KERNEL_MODELS:
            values = radial_pls(x, y, q)
        else:
            values = local_pls(x, y, q, int(name[-1]))
        predictions[name] = values
    return predictions
