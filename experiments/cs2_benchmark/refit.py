"""Run a clean CALCE experiment, keeping the published predictions unchanged."""
import argparse
from pathlib import Path
import subprocess
import sys

from .design import METHODS, ROOT
from .prepare import verify_tables


def run(data, sources, output):
    verify_tables(data)
    if ROOT.resolve() in (output.resolve(), *output.resolve().parents):
        raise ValueError("Keep new fits outside the published experiment")
    if output.exists():
        raise FileExistsError(f"Choose a new directory instead of reusing {output}")
    output.mkdir(parents=True)
    for name in METHODS:
        subprocess.run([sys.executable, "-m", "experiments.cs2_benchmark.train", name,
                        "--data", data, "--sources", sources, "--out", output / "fits"], check=True)
    subprocess.run([sys.executable, "-m", "experiments.cs2_benchmark.compare",
                    "--data", data, "--fits", output / "fits", "--out", output / "results",
                    "--write"], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("runs/cs2_data"))
    cli.add_argument("--sources", type=Path, default=Path("../artifacts/article_sources"))
    cli.add_argument("--out", type=Path, default=Path("runs/cs2_refit"))
    args = cli.parse_args()
    run(args.data, args.sources, args.out)
