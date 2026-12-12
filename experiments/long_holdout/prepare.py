"""Cache charge inputs and development labels. Keep holdout labels for scoring."""
import argparse
from pathlib import Path

from .signals import inputs, targets
from .source import FOLDS, TEST

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    data = cli.parse_args().data
    for role, cells in (("dev", FOLDS), ("test", TEST)):
        x, order = inputs(data, cells)
        x.assign(order=order).to_csv(data / f"{role}.csv.gz")
        if role == "dev":
            y = targets(data, cells)
            y.to_csv(data / "training.csv")
        print(role, x.shape, flush=True)
