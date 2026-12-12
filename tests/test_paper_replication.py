from pathlib import Path

import pandas as pd
import pytest

from paper.intervals import ROOT, read_scores, recompute, verify


def test_paired_results_and_readme():
    table = recompute()
    verify(table)
    readme = (Path(ROOT).parent / "README.md").read_text(encoding="utf-8")
    for scope, rows in table.groupby("scope"):
        pairs = rows.set_index(["model", "metric"]).estimate
        for model in ["trees", "expanded"]:
            pair = f"{pairs[model, 'rmse_pp']:.4f} / {pairs[model, 'mape_pct']:.4f}"
            assert pair in readme.replace("**", ""), (scope, pair)
        delta = rows.loc[(rows.model == "H-B") & (rows.metric == "rmse_pp")].iloc[0]
        interval = f"{delta.estimate:+.4f} [{delta.low:+.4f}, {delta.high:+.4f}]"
        assert interval.replace("-", "−") in readme


def test_duplicate_cell_seed_rejected(tmp_path):
    scores = pd.read_csv(ROOT / "seeds_cs2/scores.csv")
    scores.iloc[0] = scores.iloc[1]
    path = tmp_path / "duplicate.csv"
    scores.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique pairs"):
        read_scores(path, 4)
