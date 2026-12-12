"""Check a full and a truncated mini-batch against the upstream XJTU training loop."""
import argparse
from pathlib import Path
import torch

from . import pgkan


def compare(root):
    torch.set_num_threads(2)
    raw = pgkan.create(pgkan.author_class(root, 92, optimized=False), 42, "cpu")
    fast = pgkan.create(pgkan.author_class(root, 92), 42, "cpu")
    fast.load_state_dict(raw.state_dict())
    for model in (raw, fast):
        model.init_lambda_w(373)
        model.double()
        model.NonZeroMask_w = model.NonZeroMask_w.double()
    fast.load_state_dict(raw.state_dict())
    history = torch.zeros(2, 19, 1, dtype=torch.float64)
    maximum = 0.
    for n in (19, 13):
        inputs = torch.rand(2, 19, 92, dtype=torch.float64)*2-1
        labels = torch.rand(2, 19, 1, dtype=torch.float64)*.2 + .75
        batch = tuple(t[:, :n].clone().unbind(0) for t in (inputs, labels))
        raw.train_one_epoch(1, [(*batch[0], *batch[1])])
        mask = (torch.arange(19) < n).double()[:, None]
        pgkan.backward(fast, inputs.flatten(0, 1), labels.flatten(0, 1), mask, history)
        for a,b in zip(raw.parameters(), fast.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-8, atol=1e-10)
            maximum = max(maximum, (a.grad-b.grad).abs().max().item())
        fast.optimizer1.step()
        fast.optimizer2.step()
        torch.testing.assert_close(history[0], raw.ds_weights1, rtol=1e-8, atol=1e-10)
    print("Maximum absolute gradient difference", maximum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("../artifacts/article_sources/upstream_pgkan"))
    compare(parser.parse_args().sources)
