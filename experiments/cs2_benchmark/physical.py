"""Paired physical models for CS2. Run each author's imports in a separate process."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from experiments.benchmark26 import pgkan
from experiments.charge_pinn import authors, yohannes

BATCH = authors.BATCH_SIZE
FILES = {
    "wang": {
        "Model/Model.py": "c1589bf1232cc500f9e86f986ee8e063578983de0bddf5d978607c6601a04bba",
        "utils/util.py": "39190d3e8253b9de792ff474cfb7026daa0898855a62e37a3ada37cfcbfa887a",
    },
    "liu": {
        "Model/PIKAN_opt.py": "d43c0172927f2f558b5177a5f686227137f665201e47788572cfe23865171dcc",
        "Model/efficient_kan.py": "870d562780d50b7684c6ae3be72e5558e444d6da3bfbfcc977b6ab34daf6d3e0",
        "utils/util.py": "d43ec76a68017136ca0ece1b54ebdacad079b1d2f467b93a4d71afc231d96187",
    },
    "yohannes": {
        "main_pi_ekan.py": "8c009937b8207f048b61ecff5e2e03b7bc4ea30294821dde3e3f04c040a98827",
        "model/pi_ekan.py": "cfcd9f8bb480e604bda2d3e32d8ef93240f6c38724a0d06b8ea104d76f9ecaeb",
        "model/compare_models.py": "9e0560762e8be7e12d5f071534cddea5e6fcc31cf2d0b7b0a550191bae904ea1",
        "model/__init__.py": "a28e5e41c95c08a47599a7a42e37b1f21381a53617e7f65cd46a1a87dbf9028a",
        "util/__init__.py": "fd90e6c9c064620ae3da10fa38e13524e2fd8d0531761eef6fc2aa122ee510bd",
        "util/tracking.py": "e57500c082bbba6292c69ad9e4af78fe3b4a164712a378ad6b2fa7658e519f85",
        "util/util.py": "f3cfe1e76bf05c97a46872e92f9b08a09168a866c2387f6764b12f7653f5eaea",
        "util/training.py": "a56bfe21246ebe23a92edd71ef4ae865d0652dcdecef5b27d7d13eaf22528f52",
    },
    "pgkan": pgkan.FILES,
}


def source_root(sources, method):
    names = {key: values[0] for key, values in authors.AUTHORS.items()}
    names.update(yohannes="upstream_pi_ekan", pgkan="upstream_pgkan")
    root = (Path(sources) / names[method]).resolve()
    for path, digest in FILES[method].items():
        body = (root / path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError(f"Unrecognized upstream file: {root / path}")
        module = sys.modules.get(path[:-3].replace("/", "."))
        if module is not None and Path(module.__file__).resolve() != (root / path).resolve():
            raise RuntimeError(f"Use a separate process for {method}")
    return root


def training_arrays(train, query):
    if (len(train.columns) != 72 or train.columns[-1] != "age"
            or not train.columns.equals(query.columns) or train.columns.has_duplicates
            or set(train.columns) & {"capacity", "target", "cell", "original_row", "local"}):
        raise ValueError("Expected 72 charge features ending in age")
    for frame in (train, query):
        idx = frame.index
        if (idx.names != ["cell", "original_row"] or idx.has_duplicates or frame.empty
                or idx.to_frame(index=False).isna().any().any()
                or not pd.api.types.is_integer_dtype(idx.get_level_values("original_row"))
                or not np.isfinite(frame.to_numpy()).all()):
            raise ValueError("Invalid input or row keys")
        for positions in frame.groupby(level="cell", sort=False).indices.values():
            rows = idx.get_level_values("original_row")[positions]
            if not rows.is_monotonic_increasing or np.any(np.diff(positions) != 1):
                raise ValueError("Expected each cell in acquisition order")
    cells = train.index.get_level_values("cell")
    if set(cells).intersection(query.index.get_level_values("cell")):
        raise ValueError("Overlapping train and query cells")
    adjacent = np.diff(train.index.get_level_values("original_row")) == 1
    left = np.flatnonzero((cells[1:] == cells[:-1]) & adjacent)
    scaler = MinMaxScaler(feature_range=(-1, 1), clip=True)
    return scaler.fit_transform(train), left, scaler.transform(query)


def ekan_model(root, seed, width, n, device):
    sys.path.insert(0, str(root))
    try:
        from main_pi_ekan import Config
        from util.training import PIEKANTrainer
    finally:
        sys.path.pop(0)
    cfg = Config()
    cfg.update_from_main(input_dim=width, kan_hidden_layers=[width, 20, 1],
                         F_input_dim=2*width+1, batch_size=BATCH, epochs=authors.EPOCHS,
                         iter_per_epoch=(n+BATCH-1)//BATCH, device=str(device))
    return PIEKANTrainer(cfg, seed=seed)


def batches(order):
    """Padding has zero loss weight, including on both sides of each temporal pair."""
    n = len(order)
    if n < BATCH:
        raise ValueError("Expected at least one full pair batch")
    padded = torch.cat((order, order[:(-n) % BATCH]))
    pos = torch.arange(BATCH, device=order.device)
    for offset in range(0, n, BATCH):
        ids = padded[offset:offset+BATCH]
        yield torch.cat((ids, ids+1)), pos < n-offset


def fit_adaptive(method, root, x, left, target, q, seed, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xt, y, test = [torch.as_tensor(a, dtype=torch.float32, device=device)
                   for a in (x, target[:, None], q)]
    start = torch.as_tensor(left, dtype=torch.long, device=device)
    pairs = xt.new_empty(2*BATCH, x.shape[1])
    labels = xt.new_empty(2*BATCH, 1)
    mask = xt.new_empty(BATCH, 1)
    ekan = method == "yohannes"
    if ekan:
        model = ekan_model(root, seed, x.shape[1], len(left), device)
        backward = yohannes.backward
        extra = ()
    else:
        model = pgkan.create(pgkan.author_class(root, x.shape[1]), seed, device)
        backward = pgkan.backward
        extra = (xt.new_zeros(2, BATCH, 1),)
    graph, predictions = None, {}
    for epoch in range(1, max(epochs)+1):
        model.train()
        order = start[torch.randperm(len(start), device=device)]
        for ix, valid in batches(order):
            with torch.no_grad():
                pairs.copy_(xt[ix])
                labels.copy_(y[ix])
                mask[:, 0].copy_(valid)
            if device.type == "cuda" and epoch > 1:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        backward(model, pairs, labels, mask, *extra)
                graph.replay()
            else:
                backward(model, pairs, labels, mask, *extra)
            if ekan:
                model.optimizer_main.step()
                model.optimizer_aux.step()
                model.scheduler.step()
            else:
                # The PGKAN library creates optimizer2 during the first forward pass.
                model.optimizer1.step()
                model.optimizer2.step()
        if not ekan:
            model.scheduler.step()
        if epoch in epochs:
            model.eval()
            with torch.no_grad():
                pred = model(test) if ekan else model.predict(test)
                predictions[epoch] = pred.flatten().cpu().numpy()
    return predictions


def fit(method, sources, train, target, query, seed, epochs):
    epochs = tuple(epochs)
    if (method not in FILES or not epochs or any(type(e) not in (int, np.int64, np.int32) for e in epochs)
            or len(epochs) != len(set(epochs)) or min(epochs) < 1 or max(epochs) > authors.EPOCHS):
        raise ValueError("Invalid method or checkpoints")
    target = np.asarray(target)
    if target.shape != (len(train),) or not np.isfinite(target).all():
        raise ValueError("Invalid training labels")
    x, left, q = training_arrays(train, query)
    if len(left) < BATCH:
        raise ValueError("Expected at least one full pair batch")
    root = source_root(sources, method)
    if method in authors.AUTHORS:
        cls, _ = authors.load_author(Path(sources), method, x.shape[1])
        predictions, _ = authors.fit(cls, x, target, left, q, seed, max(epochs), epochs)
    else:
        predictions = fit_adaptive(method, root, x, left, target, q, seed, epochs)
    result = pd.DataFrame(predictions, index=query.index).loc[:, list(epochs)]
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite prediction")
    return result
