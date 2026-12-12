"""Zhao et al. PGKAN, L1 branch. The caller supplies the pinned public checkout."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from .protocol import digest

PIN = "ab77ef14edc4b0c4cafa65771b834950a4292fb4"
FILES = {
    "Model/PGKAN.py": "79cf9510fbe9782f04f1a9a41cb0c085ee9e552cc2d2f18e7d9a416e5faa537a",
    "Model/efficient_KAN.py": "6f07189b52b3fc5ae40db70c9c2fafb961b57461ad359f63fabeea0d77fd9f7d",
    "utils/util.py": "178cb029be5232af753461fc849337a4f83b5cbe16d34d5fa0cdb21073764da6",
    "train_pgkan_pde.py": "ec9492c45c4213cb3397a32ea95aa53bf59200603cc73ab776eaa4c1709dc64e",
}


def library(self, u, u_x, x, t, PolyOrder):
    """Same order as PGKAN.build_library, grouping contiguous columns for the GPU."""
    if PolyOrder != 2:
        raise ValueError("Only quadratic discovery is supported")
    v, s = u.square(), t.square()
    return [torch.ones_like(u), u, v, t, s, x, u_x, u*u_x, v*u_x, u*t, u*s, v*t, v*s], []


def author_class(root, width, optimized=True):
    for name, expected in FILES.items():
        if digest(root/name) != expected:
            raise ValueError(f"Use PGKAN commit {PIN}. Unexpected file {name}")
    path = root / "Model/PGKAN.py"
    source = path.read_text(encoding="utf-8")
    source = source.replace("layers_hidden=[17, 60, 32]", f"layers_hidden=[{width}, 60, 32]")
    if optimized:
        source = source.replace("self.init_lambda_w(len(lib_terms))", "self.init_lambda_w(Phi.shape[1])")
    scope = dict(__file__=str(path), __name__="Model.PGKAN", __package__="Model")
    sys.path.insert(0, str(root.resolve()))
    try:
        exec(compile(source, str(path), "exec"), scope)
    finally:
        sys.path.pop(0)
    cls = scope["PINN_PDE_Discovery"]
    if optimized:
        cls.build_library = library
    return cls


def create(cls, seed, device):
    torch.manual_seed(seed)
    args = SimpleNamespace(device=str(device), log_dir=None, save_folder=None, epochs=200,
                           warmup_epochs=30, warmup_lr=.002, lr=.01, final_lr=.0002,
                           lr_F=.001, alpha=.7, beta=.2, reg_method="L1", l1_coef=1e-6,
                           ds_eta=.001, poly_order=2)
    model = cls(args)
    model.clear_logger()
    return model


def backward(model, inp, labels, mask, history):
    model.zero_grad(set_to_none=True)
    inp.grad = None
    u, f = model(inp)
    n = mask.sum()
    previous, current = u.chunk(2)
    y0, y1 = labels.chunk(2)
    data = ((previous-y0).square() + (current-y1).square()) * mask
    residual = f.reshape(2, -1, 1)
    with torch.no_grad():
        magnitude = residual.abs() * mask
        peak = magnitude.amax(dim=1, keepdim=True).clamp_min(1.e-30)
        history.mul_(model.ds_decay).add_(model.ds_eta * magnitude / peak)
    pde = ((history * residual).square() * mask).sum() / (2*n)
    direction = (torch.relu((current-previous)*(y0-y1))*mask).sum()
    penalty = model.L1_coef * model.lambda_w.abs().sum()
    (data.sum()/(2*n) + model.alpha*pde + model.beta*direction + penalty).backward()


def fit(root, train, y, query, seed, checkpoints):
    from experiments.charge_pinn.run import training_arrays

    x, left, q = training_arrays(train, query)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create(author_class(root, x.shape[1]), seed, device)
    source, target, test = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, y[:, None], q)]
    idx = torch.as_tensor(left, dtype=torch.long, device=device)
    batch = 1024
    if len(idx) < batch:
        raise ValueError("Not enough charge pairs")
    inputs = source.new_empty(2*batch, source.shape[1])
    labels = target.new_empty(2*batch, 1)
    history = target.new_zeros(2, batch, 1)
    mask = target.new_ones(batch, 1)
    positions = torch.arange(batch, device=device)
    graph, outputs = None, {}
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        order = idx[torch.randperm(len(idx), device=device)]
        padded = torch.cat((order, order[:(-len(order)) % batch]))
        for pos in range(0, len(order), batch):
            ids = padded[pos:pos+batch]
            ix = torch.cat((ids, ids+1))
            with torch.no_grad():
                inputs.copy_(source[ix])
                labels.copy_(target[ix])
                mask[:, 0] = positions < len(order)-pos
            if device.type == "cuda" and epoch > 1:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        backward(model, inputs, labels, mask, history)
                graph.replay()
            else:
                backward(model, inputs, labels, mask, history)
            model.optimizer1.step()
            model.optimizer2.step()
        model.scheduler.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                outputs[epoch] = model.predict(test).flatten().cpu().numpy()
    return outputs, sum(p.numel() for p in model.parameters())
