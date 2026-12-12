"""Input-only checks on the two CX2 holdouts."""
import argparse
from pathlib import Path

import pandas as pd

from experiments.long_holdout.fit import read

KEYS = ["q", "seconds", "initial_I", "initial_V", "average_V",
        "v2", "v10", "v60", "v180", "v600", "above4.19"]


def review(train, data):
    previous = pd.concat([read(train / "dev.csv.gz"), read(train / "test.csv.gz")])
    current = read(data / "test.csv.gz")
    alternate = read(data / "test_capped.csv.gz")
    pd.testing.assert_index_equal(current.index, alternate.index)
    if len(previous[KEYS].merge(current[KEYS], on=KEYS, how="inner")):
        raise ValueError("An input signature was seen on the first CX2 collection")
    if current.duplicated(KEYS).any():
        raise ValueError("Repeated input signature on the two new cells")
    changed = (current - alternate).abs() > 1e-10
    if changed.seconds.any():
        raise ValueError("Raw time must stay unchanged")
    table = pd.DataFrame(dict(max_charge=current.q, max_capped=alternate.q,
                              different=changed.any(axis=1), updated_q=changed.q))
    return table.groupby(level="cell").agg(
        rows=("different", "size"), max_charge=("max_charge", "max"),
        max_capped=("max_capped", "max"), changed_features=("different", "sum"),
        changed_integrals=("updated_q", "sum"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("runs/cx2_shift"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = review(args.train, args.data)
    table.to_csv(args.out / "review.csv")
    print(table.to_string())
