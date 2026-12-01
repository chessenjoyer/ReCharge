"""Read the frozen online calibration experiment for the thesis and README."""

import pandas as pd


TEST_HEADER = ["Тест", "Циклы", "ReCharge", "GBDT Peng"]
VALID_HEADER = ["Вариант на валидации", "RMSE, п.п.", "MAPE, %"]
SELECTION = [
    ("Peng", "В таблице 10 выделен минимум тестовой RMSE среди восьми сочетаний модели и признаков для каждой группы. GBDT обучен со стандартными параметрами.",
     "https://www.mdpi.com/1996-1073/19/20/4805#table_body_display_energies-19-04805-t010"),
    ("Liu · PIKAN", "В скрипте XJTU эпоху выбирают по валидации, затем среди пар коэффициентов α и β сохраняют пару с минимальной тестовой MAPE. В проверенной версии активен один батч.",
     "https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_XJTU.py#L104-L151"),
    ("Wang · PINN4SOH", "При снижении валидационной MSE тренер обновляет лучшую эпоху и вычисляет тестовую ошибку.",
     "https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/Model/Model.py#L277-L314"),
    ("Zhao · PGKAN", "Обновление эпохи также запускает снижение валидационной MSE. Затем тренер вычисляет результат на тесте.",
     "https://github.com/USTC-AI4EEE/PGKAN/blob/ab77ef14edc4b0c4cafa65771b834950a4292fb4/Model/PGKAN.py#L657-L711"),
    ("Yohannes · IAW-PI-EKAN", "В опубликованной процедуре случайного поиска конфигурацию выбирают по валидационной MSE.",
     "https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/util/training.py#L2050-L2090"),
]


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
