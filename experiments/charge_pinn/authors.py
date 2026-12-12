"""Use the published PINN classes with the input widths adapted to the charge view."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


AUTHORS = {
    "wang": ("wang_pinn4soh_full", "Model.py", "PINN"),
    "liu": ("upstream_pikan", "PIKAN_opt.py", "PIKAN_opt"),
}
EPOCHS = 200
BATCH_SIZE = 1024


def load_author(root: Path, author: str, width: int):
    """Run each author in a separate process to avoid collisions between Model and utils."""
    folder, file, name = AUTHORS[author]
    source = root / folder
    script = source / "Model" / file
    paths = [script, source / "utils/util.py"]
    if author == "liu":
        paths.append(source / "Model/efficient_kan.py")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    code = script.read_text(encoding="utf-8-sig")
    if author == "wang":
        changes = {"MLP(input_dim=17,output_dim=32": f"MLP(input_dim={width},output_dim=32",
                   "MLP(input_dim=35,output_dim=1": f"MLP(input_dim={2*width+1},output_dim=1"}
    else:
        changes = {"KAN([17,60,60,32])": f"KAN([{width},60,60,32])",
                   "KAN([34,60,60,1])": f"KAN([{2*width},60,60,1])"}
    for old, new in changes.items():
        if code.count(old) != 1:
            raise ValueError(f"Unknown upstream source in {script}: {old}")
        code = code.replace(old, new)
    namespace = {"__name__": f"author_{author}", "__file__": str(script)}
    sys.path.insert(0, str(source.resolve()))
    try:
        exec(compile(code, str(script), "exec"), namespace)
    finally:
        sys.path.pop(0)
    return namespace[name], hashes


def create_model(cls, seed):
    torch.manual_seed(seed)
    args = SimpleNamespace(
        save_folder=None, log_dir=None, epochs=EPOCHS, warmup_epochs=30, warmup_lr=.002,
        lr=.01, final_lr=.0002, lr_F=.001, F_layers_num=3, F_hidden_dim=60, alpha=.7, beta=.2,
    )
    model = cls(args)
    model.clear_logger()
    return model


def backward(model, pairs, labels, mask):
    """Same three losses as train_one_epoch. The two sides share a forward pass."""
    model.zero_grad(set_to_none=True)
    pairs.grad = None
    u, f = model(pairs)
    u1, u2 = u.chunk(2)
    f1, f2 = f.chunk(2)
    y1, y2 = labels.chunk(2)
    count = mask.sum()
    data = (((u1-y1).square() + (u2-y2).square()) * mask).sum() / (2 * count)
    pde = ((f1.square() + f2.square()) * mask).sum() / (2 * count)
    sign = (model.relu((u2-u1) * (y1-y2)) * mask).sum()
    (data + model.alpha*pde + model.beta*sign).backward()


def fit(cls, x, y, left, query, seed, epochs, checkpoints):
    """Shuffle adjacent training pairs, masking only the padding of the final batch."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(cls, seed)
    train, target, test = [
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, y[:, None], query)
    ]
    idx = torch.as_tensor(left, dtype=torch.int64, device=device)
    pairs = torch.empty(2*BATCH_SIZE, train.shape[1], device=device)
    labels = torch.empty(2*BATCH_SIZE, 1, device=device)
    mask = torch.ones(BATCH_SIZE, 1, device=device)
    n = len(idx)
    batch_ids = torch.arange(BATCH_SIZE, device=device)
    pad = (-n) % BATCH_SIZE
    graph = None
    predictions = {}
    for epoch in range(1, epochs + 1):
        model.train()
        order = idx[torch.randperm(n, device=device)]
        if pad:
            order = torch.cat((order, order[:pad]))
        for start in range(0, n, BATCH_SIZE):
            ids = order[start:start+BATCH_SIZE]
            ix = torch.cat((ids, ids+1))
            with torch.no_grad():
                pairs.copy_(train[ix])
                labels.copy_(target[ix])
                mask[:, 0] = batch_ids < n-start
            if device.type == "cuda" and epoch >= 2:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        backward(model, pairs, labels, mask)
                graph.replay()
            else:
                backward(model, pairs, labels, mask)
            model.optimizer1.step()
            model.optimizer2.step()
        model.scheduler.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                predictions[epoch] = model.predict(test).flatten().cpu().numpy()
    return predictions, sum(p.numel() for p in model.parameters())
