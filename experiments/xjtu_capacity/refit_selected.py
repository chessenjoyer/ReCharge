"""Fit the three changed members of the frozen validation recipe for the XJTU test."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_capacity.heldout import RESULTS, locked_recipe
from experiments.xjtu_capacity.sequence import tagged_context
from experiments.xjtu_pooled import network
from experiments.xjtu_pooled.protocol import KEY, Protocol, flatten
from experiments.xjtu_pooled_physics import filters
from experiments.xjtu_pooled_physics.blend import SEEDS
from soh.causal_capacity import CANDIDATES, charge_views, fit_candidate
from soh.peng.data import cell_rows, source_bounds


def forecasts(protocol, source, query, seed):
    train, external = flatten(source), flatten(query)
    design = protocol.design(train, external, tagged=True)
    mlp = network.predict(*design, seed, width=64)
    catboost = filters.anchor(protocol, train, external, seed, depth=9)

    tagged_train, tagged_external, ids, y, selected = tagged_context(protocol, source, query, seed)
    if len(selected) != 2048:
        raise ValueError("The published RBF context contains 2048 labeled training rows")
    _, rows = cell_rows(tagged_train)
    bounds = source_bounds(tagged_train)
    rbf = next(model for model in CANDIDATES if model.name == "rbf_trend")
    x = charge_views(tagged_train, *bounds)[rbf.view]
    q = charge_views(tagged_external, *bounds)[rbf.view]
    fitted = fit_candidate(replace(rbf, rbf_centres=960), x[selected], y[selected], ids[selected], rows[selected], seed)

    table = protocol.rows(external).set_index(KEY, verify_integrity=True)
    result = table.assign(mlp=mlp, filter_catboost=catboost, rbf_trend=fitted.predict(q))
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError(f"Nonfinite test prediction for seed {seed}")
    return result.sort_index()


def refit(artifacts, output):
    recipe = locked_recipe()
    required = {"filter_catboost": "d9", "mlp": "width64", "rbf_trend": "960centres"}
    if required != {name: variant for name, variant in recipe["variants"].items() if variant != "baseline"}:
        raise ValueError("The refit implementations do not match the validation-selected components")
    protocol = Protocol(artifacts)
    manifest = json.loads((filters.OUT / "filter_stopping_protocol.json").read_bytes())
    if manifest["batteries"] != protocol.manifest() or manifest["seeds"] != list(SEEDS):
        raise ValueError("The test battery roster or seeds differ from the original common ensemble")
    train, test = protocol.split(None)
    estimates = []
    with threadpool_limits(limits=2):
        for seed in SEEDS:
            frame = forecasts(protocol, train, test, seed)
            estimates.append(frame.add_suffix(f"__s{seed}"))
            print(f"Finished held-out predictions for seed {seed}", flush=True)
    table = pd.concat(estimates, axis=1, verify_integrity=True)
    if table.shape != (5587, 15) or table.index.get_level_values("cell").nunique() != 13 or table.isna().any().any():
        raise ValueError("Expected 5587 cycles from 13 cells, for three models and five seeds")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "selected_components_test.csv.gz"
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, compression={"method": "gzip", "mtime": 0})
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS, help="Directory for the test component predictions")
    args = parser.parse_args()
    refit(args.artifacts, args.output)
