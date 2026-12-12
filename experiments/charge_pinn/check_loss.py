"""Check masked paired gradients against the original Liu or Wang training step."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch

from .authors import AUTHORS, backward, create_model, load_author


def compare(sources, author):
    cls, _ = load_author(sources, author, 92)
    original = create_model(cls, seed=42).double()
    # Disable stochastic masks only for this numerical equivalence check.
    for module in original.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.
    adapted = deepcopy(original)
    device = next(original.parameters()).device
    inputs = torch.rand(2, 19, 92, dtype=torch.float64, device=device) * 2 - 1
    targets = torch.rand(2, 19, 1, dtype=torch.float64, device=device) * .2 + .75
    left, right = inputs[:, :13].clone().unbind(0)
    original.train_one_epoch(1, [(left.clone(), right.clone(), targets[0, :13], targets[1, :13])])
    mask = (torch.arange(19, device=device) < 13).double()[:, None]
    backward(adapted, inputs.flatten(0, 1), targets.flatten(0, 1), mask)
    max_difference = 0.
    for a, b in zip(original.parameters(), adapted.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=1.e-8, atol=1.e-10)
        max_difference = max(max_difference, (a.grad - b.grad).abs().max().item())
    print(author, "max absolute gradient difference", max_difference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=AUTHORS)
    parser.add_argument("--sources", type=Path, default=Path("../artifacts/article_sources"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.sources, args.method)
