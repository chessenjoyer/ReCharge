"""Re-score the XJTU charge experiment after dropping the neural component.

Run python ablation.py /path/to/ReCharge-SoH. Requires numpy and pandas.
The source checkout must contain the saved predictions from 0baa3b1e.
No fitting other than the two-tree weight search. This is a post-hoc contrast.
Pass --charge-cache DIR for an additional charge-only baseline and prefix checks.
DIR contains the per-cell .csv.gz files from soh.online.charge.extract_archive.
"""
import argparse
import hashlib
import itertools
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["cell", "original_row"]
TREES = ["balance_rmse", "cyclic_rmse"]
METRICS = ["rmse_pp", "mape_pct"]
MODES = ["XJTU-2C", "XJTU-3C", "XJTU-R2.5", "XJTU-R3", "XJTU-RW", "XJTU-satellite"]


def read(path, digest, ref=None):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Hash mismatch for {path}")
    frame = pd.read_csv(path, float_precision="round_trip").set_index(KEY)
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate observation in {path}")
    if ref is not None:
        pd.testing.assert_index_equal(frame.index.sort_values(), ref.index.sort_values())
        frame = frame.loc[ref.index]
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Invalid prediction in {path}")
    return frame


def errors(y, p):
    return np.array([100*np.sqrt(np.mean((p-y)**2)), 100*np.mean(np.abs((p-y)/y))])


def choose(y, forecast):
    """Direct grid search. Independently validate the objective with cell Gram matrices."""
    truth = y.target.to_numpy()
    x = forecast[TREES].to_numpy()
    grid = np.column_stack((np.arange(101), np.arange(100, -1, -1))) / 100
    folds = []
    grams = []
    for pos in y.groupby(level="cell").indices.values():
        residual = x[pos] - truth[pos, None]
        grams.append(residual.T @ residual / len(pos))
        p = x[pos] @ grid.T
        err = p - truth[pos, None]
        folds.append(np.column_stack((np.sqrt(np.mean(err**2, axis=0)),
                                      np.mean(np.abs(err/truth[pos, None]), axis=0))))
    scores = 100*np.mean(folds, axis=0)
    quad = np.einsum("ij,njk,ik->in", grid, grams, grid)
    np.testing.assert_allclose(scores[:,0], 100*np.sqrt(quad).mean(axis=1), atol=1e-12, rtol=0)
    i = np.argmin(scores[:, 0])
    return grid[i], scores[i]


def contrasts(frame, modes):
    """Enumerate all ordered stratified bootstrap samples, paired across models and seeds."""
    blocks, obs = [], []
    for mode in modes:
        by_cell = frame[frame.group == mode].sort_values(["cell", "seed"])
        x = by_cell[["trees_rmse_pp", "trees_mape_pct", "expanded_rmse_pp",
                     "expanded_mape_pct"]].to_numpy().reshape(-1, 5, 2, 2)
        n = len(x)
        choices = np.array(list(itertools.product(range(n), repeat=n)))
        draws = np.median(x[choices].mean(axis=1), axis=1)
        blocks.append(draws[:, 1] - draws[:, 0])
        obs.append(np.median(x.mean(axis=0), axis=0))
    sample = np.asarray(list(itertools.product(*blocks))).mean(axis=1)
    v = np.mean(obs, axis=0)
    lo, hi = np.quantile(sample, [0.025, 0.975], axis=0)
    return [dict(metric=metric, trees=v[0,i], expanded=v[1,i],
                 expanded_minus_trees=v[1,i]-v[0,i], lo=lo[i], hi=hi[i], draws=len(sample))
            for i, metric in enumerate(METRICS)]


def charge_only(repo, cache, mapping, dev, test):
    features = runpy.run_path(str(repo / "soh/online/features.py"))["charge_history"]
    pd.testing.assert_index_equal(mapping.index.sort_values(), dev.index.union(test.index))
    blocks, raw_n, checks = [], 0, 0
    for cell, part in mapping.groupby(level="cell"):
        raw = pd.read_csv(cache / f"{cell}.csv.gz")
        raw["available"] = raw.q.notna().astype(float)
        raw = raw.ffill().fillna(0.)
        raw_n += len(raw)
        assert np.all(np.diff(part.raw)>0) and part.raw.min() >= 0
        x = features(raw)
        for n in (1, 4, 19, len(raw)//2, len(raw)-1):
            pd.testing.assert_frame_equal(x.iloc[:n], features(raw.iloc[:n]), check_exact=True)
            checks += 1
        assert x.shape==(len(raw),92)
        obs = x.iloc[part.raw.to_numpy()][["q","available"]].copy()
        obs.index = part.index
        blocks.append(obs)
    obs = pd.concat(blocks)
    assert raw_n==27642 and obs.available.sum()==23143 and obs.loc[test.index].available.sum()==5585
    print("Charge-only reference and history checked on", checks, "prefixes.")
    return obs.q.loc[dev.index].to_numpy(), obs.q.loc[test.index].to_numpy()


def run(repo, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    exp = repo / "experiments"
    base = exp / "xjtu_frontier/charge_results"
    bench = exp / "benchmark26/results"
    hashes = json.loads((base/"sha256.json").read_bytes())
    net_hashes = json.loads((bench/"forecasts.json").read_bytes())
    roster = json.loads((exp/"xjtu_balance/results/plan.json").read_bytes())["roster"]
    folds = {c: f for r in roster.values() for c, f in r["development"].items()}
    dev_path = "../../xjtu_balance/results/validation.csv.gz"
    dev = read(base/dev_path, hashes[dev_path])
    assert len(dev)==17559 and len(folds)==42 and set(dev.index.get_level_values("cell"))==set(folds)
    np.testing.assert_array_equal(dev.fold, dev.index.get_level_values("cell").map(folds))
    oof = read(base/"validation.csv.gz", hashes["validation.csv.gz"], dev)
    w, valid = choose(dev, oof)
    print("Selected from OOF:", w, "validation", valid, flush=True)

    test_path = "../../xjtu_transfer_boost/results/test.csv.gz"
    test = read(base/test_path, hashes[test_path])
    assert len(test)==5587 and test.index.get_level_values("cell").nunique()==13
    assert set(folds).isdisjoint(test.index.get_level_values("cell"))
    assert set(test.group)==set(MODES) and (test.target>0).all()
    for mode, g in test.groupby("group"):
        assert set(g.index.get_level_values("cell"))==set(roster[mode]["test"])
    if cache:
        mapping = read(base/"alignment.csv.gz", hashes["alignment.csv.gz"])
        q_dev, q_test = charge_only(repo, cache, mapping, dev, test)
        q_valid = np.mean([errors(dev.target.to_numpy()[pos], q_dev[pos])
                           for pos in dev.groupby(level="cell").indices.values()], axis=0)
    rows = []
    for seed in range(5):
        name = f"pred_{seed}.csv.gz"
        x = read(base/name, hashes[name], test)
        neural = read(exp/"xjtu_paper26/results/zhang"/name, net_hashes["zhang/"+name], test)
        preds = {"trees": x[TREES].to_numpy() @ w,
                 "expanded": (.52*x.balance_rmse + .17*x.cyclic_rmse + .31*neural.pred).to_numpy(),
                 "recharge": (.58*x.balance_rmse + .25*x.cyclic_rmse + .17*x.balance_240).to_numpy()}
        if cache:
            preds["q"] = q_test
        for cell, pos in test.groupby(level="cell", sort=False).indices.items():
            r = dict(cell=cell, group=test.group.iloc[pos[0]], rows=len(pos), seed=seed)
            for model, p in preds.items():
                vals = errors(test.target.to_numpy()[pos], p[pos])
                r.update(zip([model+"_"+m for m in METRICS], vals))
            rows.append(r)
    cells = pd.DataFrame(rows)
    long = []
    for name in ("trees","expanded"):
        r = cells[["cell","group","seed"]].copy()
        r["model"] = name
        for m in METRICS:
            r[m] = cells[name+"_"+m]
        long.append(r)
    pd.concat(long).to_csv(out / "xjtu_first5.csv",index=False)
    saved = pd.read_csv(bench/"by_cell.csv").set_index(["cell","seed","model"])
    for model in ["recharge", "expanded"]:
        check = saved.xs(model,level="model").loc[cells.set_index(["cell","seed"]).index]
        np.testing.assert_array_equal(cells.rows, check.rows)
        np.testing.assert_allclose(cells[[model+"_"+m for m in METRICS]],check[METRICS],atol=1e-11,rtol=0)
    summaries = []
    for key, modes in [("macro",MODES),("direct",MODES[:3]),("retrospective",MODES[3:])]:
        for row in contrasts(cells, modes):
            summaries.append(dict(scope=key, **row))
    for mode in MODES:
        for row in contrasts(cells, [mode]):
            summaries.append(dict(scope=mode, **row))
    table = pd.DataFrame(summaries)
    official = pd.read_csv(bench/"summary.csv").set_index("model").loc["expanded"]
    np.testing.assert_allclose(table.expanded[:2],official[["test_rmse_pp","test_mape_pct"]].astype(float),
                               atol=1e-11,rtol=0)
    table["weight_history"], table["weight_cyclic"] = w
    table["trees_oof"] = table.metric.map(dict(zip(METRICS,valid)))
    if cache:
        q_cols = ["q_"+m for m in METRICS]
        q = cells.loc[cells.seed==0].groupby("group")[q_cols].mean().loc[MODES]
        q.loc["macro"] = q.loc[MODES].mean()
        q.loc["direct"] = q.loc[MODES[:3]].mean()
        q.loc["retrospective"] = q.loc[MODES[3:]].mean()
        table["q_only"] = [q.at[row.scope,"q_"+row.metric] for row in table.itertuples()]
        table["q_only_dev"] = table.metric.map(dict(zip(METRICS,q_valid)))
    output = out / "ablation.csv"
    table.to_csv(output,index=False,float_format="%.13g")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--charge-cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/paper"))
    args = parser.parse_args()
    run(args.repo, args.charge_cache, args.out)
