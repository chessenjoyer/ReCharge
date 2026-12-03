"""Prepare pinned paper sources for Liu or the three-component XJTU refit."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from soh.constants import (
    LIU_COMMIT as COMMIT,
    PREPARE_SOURCES_SOURCE_PATHS as SOURCE_PATHS,
    PREPARE_SOURCES_UPSTREAM_URL as UPSTREAM_URL,
    WANG_DATA_COMMIT,
    XJTU_PENG2026_COMMIT,
)


def prepare_liu():
    from recharge_baseline.pikan_sources import save_sources

    checkout = Path("artifacts/article_sources/upstream_pikan")
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="pikan-", dir=checkout.parent, ignore_cleanup_errors=True) as stage:
            prepared = Path(stage) / "checkout"
            subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM_URL, str(prepared)], check=True)
            git = ["git", "-C", str(prepared)]
            subprocess.run([*git, "sparse-checkout", "set", *SOURCE_PATHS], check=True)
            subprocess.run([*git, "checkout", "--detach", COMMIT], check=True)
            prepared.rename(checkout)
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"Expected {COMMIT}, found {actual} in {checkout}")

    def read_blob(name, _url):
        return subprocess.check_output(["git", "-C", str(checkout), "show", f"{COMMIT}:{name}"])

    save_sources(read_blob)


def sparse_source(destination, url, commit, paths):
    """Fetch only the pinned tree and requested blobs; reuse an intact checkout."""
    def validate(directory):
        git = ["git", "--no-optional-locks", "-C", str(directory)]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if head != commit:
            raise ValueError(f"{directory}: expected {commit}, found {head}")
        files = subprocess.check_output([*git, "ls-tree", "-r", "--name-only", commit, "--", *paths],
                                        text=True).splitlines()
        if (any(not (directory / path).exists() for path in paths)
                or not files or any(not (directory / name).is_file() for name in files)):
            raise ValueError(f"{directory}: required files are missing")
        if subprocess.run([*git, "diff", "--quiet", commit, "--", *paths]).returncode != 0:
            raise ValueError(f"{directory}: required files differ from {commit}")

    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="xjtu-", dir=destination.parent, ignore_cleanup_errors=True) as stage:
            checkout = Path(stage) / "checkout"
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
            git = ["git", "-C", str(checkout)]
            for arguments in [
                ["remote", "add", "origin", url],
                ["config", "remote.origin.promisor", "true"],
                ["config", "remote.origin.partialclonefilter", "blob:none"],
                ["fetch", "--quiet", "--depth=1", "--no-tags", "--filter=blob:none", "origin", commit],
                ["sparse-checkout", "set", "--no-cone", "--", *["/" + path for path in paths]],
                ["checkout", "--quiet", "--detach", commit],
            ]:
                subprocess.run([*git, *arguments], check=True)
            validate(checkout)
            try:
                checkout.rename(destination)
                return
            except OSError:
                if not destination.exists():
                    raise
    validate(destination)


def prepare_xjtu(artifacts):
    sources = artifacts / "article_sources"
    sparse_source(sources / "wang_pinn4soh_full", "https://github.com/wang-fujin/PINN4SOH.git",
                  WANG_DATA_COMMIT, ["data/XJTU data"])
    sparse_source(sources / "peng_srl_soh", "https://github.com/13927/srl-battery-soh.git",
                  XJTU_PENG2026_COMMIT,
                  ["battery_lab/__init__.py", "battery_lab/data_adapters.py", "battery_lab/protocols.py",
                   "battery_lab/temporal_features.py", "experiments/bexp50_linear_baseline.py",
                   "results/battery/bexp60_strict_tabpfn_cpu.jsonl",
                   "results/battery/bexp60_strict_tabpfn_cpu_summary.json",
                   "results/battery/bexp56_strict_rerun_summary.json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xjtu-refit", type=Path, metavar="ARTIFACTS",
                        help="Prepare Wang XJTU data and Peng's code and split files for refit_selected")
    args = parser.parse_args()
    if args.xjtu_refit is None:
        prepare_liu()
    else:
        prepare_xjtu(args.xjtu_refit)


if __name__ == "__main__":
    main()
