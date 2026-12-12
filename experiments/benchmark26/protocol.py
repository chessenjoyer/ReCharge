"""Protocol for the XJTU comparison after the current charge, without discharge labels at inference."""
import hashlib
import json
from pathlib import Path

from experiments.xjtu_frontier import run_charge as ref

HERE = Path(__file__).resolve().parent
LOCK = HERE / "protocol.json"


def digest(path):
    payload = Path(path).read_bytes()
    if Path(path).suffix in {".json", ".py", ".csv"}:
        payload = payload.replace(b"\r\n", b"\n")
    return hashlib.sha256(payload).hexdigest()


def specification():
    return dict(
        version=1, task="current SOH after charge", target="Wang capacity_Ah / 2",
        dataset="10.5281/zenodo.10963339", prior_exposure="XJTU holdout used in earlier research",
        dev=ref.FOLDS, test=ref.TEST, validation_seed=42, test_seeds=list(ref.SEEDS),
        development_rows=17559, test_rows=5587, dimensions=92,
        signals="current charge plus its causal history; no discharge, cell id or regime input",
        filter="fixed published charge row keys; no additional filtering by target",
        selection="validation mean of 42 cell RMSE values; epochs 10..200 step 10 for paper adaptations",
        weight_step=0.01, max_components=3,
        metrics=["RMSE in percentage points", "MAPE in percent"],
        aggregation="cell -> mean within mode -> median over seeds -> mean over six modes",
        measured_modes=["XJTU-2C", "XJTU-3C", "XJTU-R2.5"],
        comparisons={
            "all_rows":["ReCharge", "CatBoost anchor", "SC-PINN", "GRU", "CCT-Net", "CNN-Transformer", "SE-CNN-LSTM"],
            "adjacent_pairs":["ReCharge pairs", "PGKAN", "PIKAN_opt", "IAW-PI-EKAN", "PINN4SOH"]},
        sensitivity="also score all-row models from tenth observation and on measured modes",
        inputs={p.name:digest(p) for p in (ref.RESULTS/"alignment.csv.gz", ref.REFERENCE/"validation.csv.gz",
                                         ref.TEST_LABELS, ref.RESULTS/"plan.json",
                                         HERE.parent/"online_challenge/predictions/pair_plan.json")},
        feature_code={p.name:digest(p) for p in sorted((HERE.parents[1]/"soh/online").glob("*.py"))},
        external="CALCE CX2, separate validation by cell and fixed test cells, independent local fit")


def verify():
    protocol = json.loads(LOCK.read_bytes())
    if specification() != protocol or set(ref.TEST) & set(ref.FOLDS):
        raise ValueError("Frozen experiment or input changed")
    return protocol


if __name__ == "__main__":
    if not LOCK.exists():
        with LOCK.open("x", encoding="utf-8") as file:
            json.dump(specification(), file, indent=2)
    verify()
    print("Protocol verified", digest(LOCK))
