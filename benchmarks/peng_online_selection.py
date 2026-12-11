"""Choose one tested ensemble rule per Peng group using development scores only."""

import argparse
from pathlib import Path

from soh.constants import PROCESSED_RESULTS
from soh.peng.online_selection import CURRENT, KEY, METHODS, METRICS, SELECTED, load_test_baseline, score, select

__all__ = ["CURRENT", "KEY", "METHODS", "METRICS", "SELECTED", "load_test_baseline", "score", "select"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROCESSED_RESULTS)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "peng_online_selection")
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("select", "all"):
        select(args.root, args.output)
    if args.stage in ("score", "all"):
        score(args.root, args.output)


if __name__ == "__main__":
    main()
