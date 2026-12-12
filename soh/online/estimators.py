"""Fit one model per training split. Inputs are dimensionless fractions of nominal capacity."""
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from torch import nn


class BalanceNetwork(nn.Module):
    """Bounded correction of the measured charge with a learned fallback to a direct estimate."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3)
        )
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.tensor([0., 0., 4.]))

    def forward(self, z, anchor):
        residual, direct, logit = self.layers(z).unbind(1)
        physical = anchor + .03 * torch.tanh(residual)
        unconstrained = .90 + .10 * direct
        return torch.lerp(unconstrained, physical, logit.sigmoid()), physical


def _standardize(train, query):
    lo, mid, hi = np.percentile(train, [10, 50, 90], axis=0)
    scale = np.maximum(hi - lo, 1.e-6)
    return [torch.tensor(np.clip((a-mid)/scale, -5, 5), dtype=torch.float32)
            for a in (train, query)]


def network_predictions(x, y, query, weights, seed):
    torch.manual_seed(seed)
    z, z_new = _standardize(x.to_numpy(), query.to_numpy())
    target, w, anchor, a_new = [
        torch.tensor(a, dtype=torch.float32)
        for a in (y, weights, x.anchor.to_numpy(), query.anchor.to_numpy())
    ]
    model = BalanceNetwork(z.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=240, eta_min=.00025)
    result = {}
    for epoch in range(1, 241):
        opt.zero_grad(set_to_none=True)
        pred, physics = model(z, anchor)
        err = (pred - target) / .004
        aux = (physics - target) / .004
        loss = torch.sqrt(1 + err.square()) + .12 * torch.sqrt(1 + aux.square())
        (loss * w).mean().backward()
        opt.step()
        schedule.step()
        if epoch in (60, 120, 240):
            with torch.inference_mode():
                result[f"balance_{epoch}"] = model(z_new, a_new)[0].numpy().astype(float)
    return result


def estimate(x, y, query, seed):
    """No query labels. The cell identity is used only for training weights and a split check."""
    cells = x.index.get_level_values("cell")
    if not set(cells).isdisjoint(query.index.get_level_values("cell")):
        raise ValueError("Overlapping train and query cells")
    if list(x) != list(query) or not np.isfinite(y).all() or len(x) != len(y):
        raise ValueError("Invalid training labels or query features")
    weights = 1 / cells.value_counts().loc[cells].to_numpy()
    weights /= weights.mean()
    result = network_predictions(x, y, query, weights, seed)
    result["anchor"] = query.anchor.to_numpy()
    for name, reference, loss in (
        ("balance_mae", "anchor", "MAE"),
        ("balance_rmse", "anchor", "RMSE"),
        ("charge_mae", "q", "MAE"),
        ("cyclic_rmse", "cyclic", "RMSE"),
    ):
        model = CatBoostRegressor(
            iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
            loss_function=loss, random_seed=seed, thread_count=3,
            allow_writing_files=False, verbose=False,
        )
        model.fit(x, (y - x[reference].to_numpy())*100, sample_weight=weights)
        result[name] = query[reference].to_numpy() + model.predict(query, thread_count=3)/100
    return pd.DataFrame(result, index=query.index)
