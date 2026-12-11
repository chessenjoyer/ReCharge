"""One-cell streaming SoH model. No labels or total trajectory length at prediction."""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from experiments.xjtu_pooled.protocol import GROUPS
from experiments.xjtu_transfer_pinn.experiment import AgeingCurve, DEVICE, tensor


@dataclass
class Stream:
    """A stream belongs to one battery. The clock is the original source row."""
    regime: str | None = None
    first: int | None = None
    last: int | None = None
    history: int = 0
    reference: np.ndarray = field(default_factory=lambda: np.zeros(18))
    level: np.ndarray = field(default_factory=lambda: np.zeros(18))

    def observe(self, row, signals):
        if self.last is not None and row <= self.last:
            raise ValueError("A battery must be observed in chronological order")
        if self.regime is not None and self.regime not in GROUPS:
            raise ValueError("Unknown regime: choose the model without regime inputs")
        signals = np.asarray(signals, dtype=float)
        if signals.shape != (16,) or not np.isfinite(signals).all():
            raise ValueError("Expected 16 finite Wang charge features, without capacity")
        cc, seconds, cv = signals[4], signals[5], signals[12]
        x = np.concatenate((signals, [cv / max(cc + cv, 1e-6), 3600 * cc / max(seconds, 1.)]))
        if self.first is None:
            self.first = row
            self.level = x.copy()
        self.last = row
        self.history += 1
        self.level += 0.25 * (x - self.level)
        if self.history <= 8:
            self.reference += (x - self.reference) / self.history
        tag = np.asarray(GROUPS) == self.regime
        return np.concatenate((self.level, self.level - self.reference, x - self.level, tag,
                               [(row - self.first) / 500.]))


def features(cell, regime):
    stream = Stream(regime)
    return np.stack([stream.observe(row, x) for row, x in zip(cell.rows, cell.X, strict=True)])


def scale(train):
    """Fit on training batteries, keeping regime and age in their original units."""
    x = train[:, :54]
    return x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)


def transform(array, stats):
    center, stdev = stats
    result = array.copy()
    result[..., :54] = np.clip((result[..., :54] - center) / stdev, -4., 4.)
    return result


def fit(train, target, weights, adjacent, seed, variant, epochs):
    """Return frozen checkpoints. The query set is never an argument to fit."""
    torch.manual_seed(seed)
    net = AgeingCurve(train.shape[1], .1).to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.02)
    train, target, weights = map(tensor, (train, target, weights))
    j = torch.as_tensor(adjacent, dtype=torch.long, device=DEVICE)
    checkpoints = {}
    for epoch in range(1, max(epochs) + 1):
        inputs = train
        if variant in ("mask", "mask_direction"):
            # The same sensor is masked in its level, deviation and innovation.
            keep = (torch.rand((len(train), 18), device=DEVICE) >= .08).repeat(1, 3)
            inputs = torch.cat((train[:, :54] * keep, train[:, 54:]), dim=1)
        optim.zero_grad(set_to_none=True)
        forecast = net(inputs)
        error = 100 * (forecast - target)
        loss = (weights * (torch.sqrt(1 + error.square()) - 1)).mean()
        if variant in ("direction", "mask_direction"):
            delta_y = 100 * (target[j] - target[j - 1])
            delta_f = 100 * (forecast[j] - forecast[j - 1])
            loss = loss + .2 * F.relu(-delta_y * delta_f).mean()
        loss.backward()
        optim.step()
        if epoch in epochs:
            checkpoints[epoch] = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return checkpoints


@torch.inference_mode()
def predict(net, state, features):
    net.load_state_dict(state)
    net.eval()
    return net(tensor(features)).cpu().numpy()
