"""Compare regenerated tables without hiding a change in the selected model."""

import json

import pandas as pd

from soh.constants import PROJECT_ROOT


def verify_outputs(actual, published, filenames):
    for name in filenames:
        if name.endswith(".json"):
            if json.loads((actual / name).read_bytes()) != json.loads((published / name).read_bytes()):
                raise ValueError(f"{name}: reproduced validation plan differs from the release")
        else:
            pd.testing.assert_frame_equal(pd.read_csv(actual / name), pd.read_csv(published / name),
                                          check_exact=False, rtol=0, atol=1e-8, obj=name)


def check_online_table(root=PROJECT_ROOT):
    """Rebuild the four published metric pairs from cell scores and the validation grid."""
    data = root / "experiments/xjtu_online/results"
    plan = json.loads((data / "plan.json").read_bytes())
    grid = pd.read_csv(data / "validation.csv").query("model == 'blind'")
    best = grid.loc[grid.cost.idxmin()]
    if plan["blind"] != {"span": best.span, "lag": best.lag}:
        raise ValueError("The published filter differs from the validation winner")
    key = ["group", "model", "seed", "cell"]
    cells = pd.read_csv(data / "test_cells.csv").set_index(key, verify_integrity=True)
    metrics = ["rmse_pp", "mape_pct"]
    seeds = cells[metrics].groupby(level=key[:3]).mean()
    groups = seeds.groupby(level=key[:2]).median()
    summary = groups.groupby(level="model").mean()
    lines = (root / "README.md").read_text(encoding="utf-8").splitlines()
    heading = "## When the operating regime is unknown"
    if lines.count(heading) != 1:
        raise ValueError(f"README: expected one heading for {heading}")
    section = "\n".join(lines[lines.index(heading):]).split("\n## ", 1)[0].replace("**", "")

    def pair(values):
        return f"{values.rmse_pp:.4f} / {values.mape_pct:.4f}"

    for row, name in [(grid.loc[grid.span == 1].iloc[0], "blind"), (best, "blind_filtered")]:
        if f"| {pair(row)} | {pair(summary.loc[name])} |" not in section:
            raise ValueError(f"README: {name} differs from the published XJTU scores")


def check_release():
    from benchmarks.update_blend_readme import update
    from recharge.frontier import replay
    from soh.release.check_release import main as check_archives

    check_archives()
    check_online_table()
    replay()
    update(check=True)
