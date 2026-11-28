from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from recharge_baseline.pikan_sources import COMMIT, save_sources


UPSTREAM_URL = "https://github.com/USTC-AI4EEE/PIKAN.git"
SOURCE_PATHS = ("Data", "Model", "dataloader", "utils", "pretrained_models", "processed_results", "results_analysis_code")


def main():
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


if __name__ == "__main__":
    main()
