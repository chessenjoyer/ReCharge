"""Read the frozen online calibration experiment for the thesis and README."""

import pandas as pd


TEST_HEADER = ["Тест", "Циклы", "ReCharge", "GBDT Peng"]
VALID_HEADER = ["Вариант на валидации", "RMSE, п.п.", "MAPE, %"]


def result_rows(folder):
    def number(x):
        return f"{x:.3f}".replace(".", ",")

    phases = pd.read_csv(folder / "phase_by_seed.csv")
    scores = phases.query("window == 'all' and model in ['ensemble', 'peng_gbdt']")
    cols = ["rmse_pp", "mape_pct"]
    cell_scores = scores.groupby(["cell", "model"])[cols].median()
    totals = scores.groupby(["seed", "model"])[cols].mean().groupby("model").median()
    counts = scores.groupby("cell").n.first()
    test_rows = []
    blocks = [(f"№ {cell.split('-')[-1]}", n, cell_scores.loc[cell]) for cell, n in counts.items()]
    blocks.append(("XJTU-2C", counts.sum(), totals))
    for label, n, block in blocks:
        test_rows.append([label, str(n), *[" / ".join(map(number, block.loc[k, cols]))
                                             for k in ("ensemble", "peng_gbdt")]])
    grid = pd.read_csv(folder / "validation_grid.csv").sort_values("score")
    candidates = [
        ("Исходный ансамбль", grid.query("offset_pp == 0")),
        ("Лучшая возрастная поправка", grid.query("kind == 'offset' and offset_pp != 0")),
        ("Лучшая замена компонента на GBDT", grid.query("kind == 'replace'")),
        ("Один GBDT с историей", grid.query("kind == 'gbdt'")),
    ]
    valid_rows = [[name, *map(number, data.iloc[0][cols])] for name, data in candidates]
    return test_rows, valid_rows
