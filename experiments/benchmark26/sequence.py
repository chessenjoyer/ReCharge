"""Online adaptation of Wang et al. SC-PINN (2026), equations 9 to 19, and GRU control."""
import math

import numpy as np
import torch
from torch import nn

WINDOW = 10
BATCH = 256


def histories(train, query):
    """Fit winsorization and z scores only on training cells. Age has its own training scale."""
    if not train.columns.equals(query.columns) or train.columns[-1] != "age":
        raise ValueError("Age must be the last feature")
    if set(train.index.get_level_values("cell")) & set(query.index.get_level_values("cell")):
        raise ValueError("Cell overlap")
    values = train.iloc[:, :-1].to_numpy()
    lo, hi = np.percentile(values, [1, 99], axis=0)
    clipped = values.clip(lo, hi)
    mean, std = clipped.mean(0), np.maximum(clipped.std(0), 1.e-6)
    max_age = train.age.max()
    if not max_age > 0:
        raise ValueError("Expected multiple training cycles")

    def transform(frame):
        x = ((frame.iloc[:, :-1].to_numpy().clip(lo, hi)-mean)/std).astype("float32")
        time = (frame.age.to_numpy() / max_age).astype("float32")
        window = np.empty((len(x), WINDOW, x.shape[1]), dtype="float32")
        previous = np.empty(len(x), dtype="int64")
        for positions in frame.groupby(level="cell", sort=False).indices.values():
            if np.any(np.diff(frame.index.get_level_values("original_row")[positions]) <= 0):
                raise ValueError("Rows must increase within cells")
            offsets = np.arange(len(positions))[:, None] - np.arange(WINDOW-1, -1, -1)
            ids = positions[offsets.clip(min=0)]
            window[positions] = x[ids]
            previous[positions] = ids[:, -2]
        if not (np.isfinite(window).all() and np.isfinite(time).all()):
            raise ValueError("Invalid input")
        return window, time[:, None], previous
    return transform(train), transform(query)


class SequenceModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gru = nn.GRU(width, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(33, 32), nn.Tanh(), nn.Linear(32, 1))
        self.dynamics = nn.Sequential(nn.Linear(35, 60), nn.Tanh(), nn.Dropout(.2),
                                      nn.Linear(60, 60), nn.Tanh(), nn.Linear(60, 1))

    def forward(self, sequence, time, physical=False):
        encoded = self.gru(sequence)[1][0]
        u = self.head(torch.cat((encoded, time), 1))
        if not physical:
            return u, None
        derivative = torch.autograd.grad(u.sum(), time, create_graph=True)[0]
        rate = self.dynamics(torch.cat((encoded, time, u, derivative), 1))
        return u, derivative - rate


def direction_penalty(pred, y, valid):
    u0, u1 = pred.chunk(2)
    y0, y1 = y.chunk(2)
    return (torch.relu((u1-u0)*(y0-y1))*valid).sum()/valid.sum().clamp_min(1)


def step(model, seq, time, target, valid, mask, physical):
    time.grad = None
    model.zero_grad(set_to_none=True)
    u, r = model(seq, time, physical)
    per_row = (u[:len(mask)]-target[:len(mask)]).square()
    if physical:
        per_row = per_row + .7*r[:len(mask)].square()
    loss = (per_row*mask).sum()/mask.sum()
    if physical:
        loss = loss + .2*direction_penalty(u, target, valid)
    loss.backward()


def learning_rate(epoch):
    if epoch <= 30:
        return .002 + .008*(epoch-1)/29
    return .0002 + .0049*(1+math.cos(math.pi*(epoch-30)/170))


def fit(method, train, y, query, seed, checkpoints):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    physical = method == "sc_pinn"
    a, b = histories(train, query)
    x, t, prev = [torch.as_tensor(z, device=device) for z in a]
    q, qt = [torch.as_tensor(z, device=device) for z in b[:2]]
    labels = torch.as_tensor(y[:, None], dtype=torch.float32, device=device)
    model = SequenceModel(x.shape[-1]).to(device)
    params = [*model.gru.parameters(), *model.head.parameters()]
    opt = torch.optim.Adam([dict(params=params), dict(params=model.dynamics.parameters(), lr=.001)],
                           lr=.002, fused=device.type == "cuda")
    positions = torch.arange(BATCH, device=device)
    size = 2*BATCH if physical else BATCH
    seq = x.new_empty(size, *x.shape[1:])
    time = t.new_empty(size, 1, requires_grad=physical)
    target = labels.new_empty(size, 1)
    valid = labels.new_empty(BATCH, 1)
    mask = labels.new_empty(BATCH, 1)
    graph, outputs = None, {}
    for epoch in range(1, max(checkpoints)+1):
        model.train()
        opt.param_groups[0]["lr"] = learning_rate(epoch)
        order = torch.randperm(len(x), device=device)
        order = torch.cat((order, order[:(-len(x)) % BATCH]))
        for pos in range(0, len(x), BATCH):
            rows = order[pos:pos+BATCH]
            ids = torch.cat([rows, prev[rows]]) if physical else rows
            with torch.no_grad():
                seq.copy_(x[ids])
                time.copy_(t[ids])
                target.copy_(labels[ids])
                mask[:, 0] = positions < len(x)-pos
                valid[:, 0] = (prev[rows] != rows) * mask[:, 0]
            if epoch > 1 and device.type == "cuda":
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        step(model, seq, time, target, valid, mask, physical)
                graph.replay()
            else:
                step(model, seq, time, target, valid, mask, physical)
            opt.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                outputs[epoch] = model(q, qt)[0].flatten().cpu().numpy()
    count = sum(p.numel() for p in (model.parameters() if physical else params))
    return outputs, count
