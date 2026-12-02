import pandas as pd

from benchmarks.update_blend_readme import article_cells
from results_analysis_code.published_table import summary, wins


def test_missing_published_mape_is_not_replaced_by_local_repeat():
    row = pd.Series(dict(paper_rmse_pp=.830, paper_rmse_digits=3, paper_mape_pct=None,
        comparable_rmse=True, comparable_mape=False, author_val_rmse=.3, author_val_mape=.4,
        our_rmse=.8304, our_mape=.56, single_rmse=.9315, single_mape=.62))
    paper, ensemble, _ = article_cells(row, "our", "single")
    assert paper == "В —<br>Т **0,830** / —"
    assert "**0,8304**" in ensemble
    assert wins(pd.DataFrame([row]), "our") == "0/1 · RMSE"


def test_incompatible_publication_is_context_only():
    row = dict(paper_rmse_pp=4., paper_mape_pct=3., paper_rmse_digits=2, paper_mape_digits=2,
               comparable_rmse=False, comparable_mape=False, our_rmse=1., our_mape=1.)
    data = pd.DataFrame([row])
    assert article_cells(data.iloc[0], "our")[0] == "В —<br>Т 4,00 / 3,00 (справочно)"
    assert wins(data, "our") == "—"
    assert pd.isna(summary(data, pd.Series(dtype=float)).paper_rmse_pp)
