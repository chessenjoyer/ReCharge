from pathlib import Path
import subprocess

from recharge_baseline.pikan_sources import COMMIT, main as download_author_module


def main():
    checkout = Path("artifacts/article_sources/upstream_pikan")
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout",
             "https://github.com/USTC-AI4EEE/PIKAN.git", str(checkout)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(checkout), "sparse-checkout", "set", "Data", "Model", "dataloader",
             "utils", "pretrained_models", "processed_results", "results_analysis_code"],
            check=True,
        )
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", COMMIT], check=True)
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"Expected {COMMIT}, found {actual} in {checkout}")
    download_author_module()


if __name__ == "__main__":
    main()
