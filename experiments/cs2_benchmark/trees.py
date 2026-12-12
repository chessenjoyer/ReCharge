"""Online reference methods and the two charge-correction models used on XJTU."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from soh.online.estimators import network_predictions
from .design import pair_indices


def fit(method, train, y, query, seed):
    if method == "paired":
        rows = pair_indices(train.index)
        train, y = train.iloc[rows], y[rows]
    cells = train.index.get_level_values("cell")
    w = 1 / cells.value_counts().loc[cells].to_numpy()
    w /= w.mean()
    preds = network_predictions(train, y, query, w, seed)
    references = {"balance_rmse":"anchor", "cyclic_rmse":"cyclic"}
    if method == "base":
        positive = train.q.to_numpy() > 0
        eta = np.median(y[positive] / train.q.to_numpy()[positive])
        preds["q"] = query.q.to_numpy()
        preds["eta_q"] = eta * preds["q"]
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
        ridge.fit(train, y, ridge__sample_weight=w)
        preds["ridge"] = ridge.predict(query)
        references["direct"] = None
    for name, anchor in references.items():
        model = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                                  random_seed=seed, thread_count=3, allow_writing_files=False,
                                  loss_function="RMSE", verbose=False)
        offset = 0 if anchor is None else train[anchor].to_numpy()
        model.fit(train,100*(y-offset),sample_weight=w)
        base = 0 if anchor is None else query[anchor].to_numpy()
        preds[name] = base + model.predict(query,thread_count=3) / 100
    return pd.DataFrame(preds, index=query.index)
