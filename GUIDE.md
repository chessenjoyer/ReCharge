# Как работать с ReCharge

Начните с [установки и подготовки данных](README.md#воспроизведение). Все команды ниже выполняются из корня репозитория.

| Задача | Команда | Что получите |
|---|---|---|
| Посмотреть результаты без обучения | `python -m benchmarks.summary --table final` | Сравнение с таблицей 7.1 Liu по 11 группам. Для Peng откройте [готовые таблицы](README.md#recharge-и-результаты-статей). |
| Проверить сохранённые результаты | `python -m benchmarks.check_release` | Сверка разбиений, таблиц и снимка ноутбука. |
| Посмотреть этапы полного запуска | `python -m benchmarks.full_run --workspace . --output artifacts/full_run --list` | Последовательность команд и фактические пути к данным. |
| Запустить основной пайплайн | `python -m benchmarks.full_run --workspace . --output artifacts/full_run --device cuda` | Обучение, оценка, таблицы и логи отдельных этапов. Требуются локальные данные и веса авторов. |
| Переобучить зафиксированные модели Liu и Yohannes | `python -m benchmarks.refit --output artifacts/full_refit` | Повторный расчёт для выбранных рецептов. [Требования к артефактам](benchmarks/README.md#полное-переобучение) |

## Структура репозитория

| Каталог | Назначение |
|---|---|
| `benchmarks/` | Команды обучения, оценки и проверки. Главная точка входа — `full_run.py`. |
| `soh/` | Переиспользуемые загрузчики, признаки, модели и метрики. Подкаталоги `liu`, `peng`, `xjtu`, `yohannes` содержат реализации исследовательских методов, `release` — воспроизведение опубликованных результатов. |
| `Model/recharge_baseline/`, `dataloader/` | Исходные бейзлайны и подготовка авторских источников. |
| `results_analysis_code/` | Генераторы таблиц, графиков и отчёта. |
| `tests/` | Проверки разбиений, преобразований и воспроизводимости. |
| `processed_results/`, `Notebooks/` | Сохранённые результаты и ноутбуки для обучения и сравнения. |

[Указатель всех Python-файлов по каталогам](PYTHON_FILES.md)

## В каком порядке читать код

Возьмите один пример — оценку SoH на батареях Peng. В [ноутбуке с Ridge и бустингом](Notebooks/Peng_Ridge_boosting.ipynb) можно посмотреть исходные строки и пройти эксперимент по шагам.

| Шаг | Файл и функция | Что искать |
|---|---|---|
| 1. Из CSV в признаки | [soh/peng/data.py](soh/peng/data.py) · `read_cells`, `source_bounds`, `build_features` | Какие циклы попадают в выборку, на каких батареях обучается скейлер и где отдельно читается целевая ёмкость. |
| 2. Обучить кандидата | [soh/peng/tuned_models.py](soh/peng/tuned_models.py) · `predict_trial` | Как табличная модель получает признаки обучающих батарей и выдаёт прогноз для отложенных. |
| 3. Обучить модель по окну | [soh/sequence_models.py](soh/sequence_models.py) · `trailing_windows`, `fit_window_model`, `search_widths` | Как формируются последние десять циклов и как валидация выбирает размер сети. Этот же код используют сравнения с Liu, Zhao и Yohannes. |
| 4. Выбрать ансамбль | [soh/blend_selection.py](soh/blend_selection.py) · `freeze_blend` | Как подбираются веса на отложенных обучающих батареях. [Порядок обучения и оценки для Peng](benchmarks/peng_online_neural_blends.py) |
| 5. Посчитать ошибку | [soh/metrics.py](soh/metrics.py) · `summarize` | Сначала RMSE и MAPE каждой батареи, затем среднее по батареям. [Результаты по группам](BENCHMARKS.md#результаты-по-группам) |

Для полного запуска нужны [full_run.py](benchmarks/full_run.py) и [список этапов](benchmarks/stages.py). Для подготовки отчёта используются [сводные таблицы статей](results_analysis_code/article_tables.py) и [генератор Word](results_analysis_code/supervisor_report.py).

## Отдельные эксперименты

Основной запуск обходится без 44 прежних файлов-переадресаций из `experiments/soh`. Код исследований остаётся в пакетах `soh.liu`, `soh.xjtu` и `soh.yohannes`. Для воспроизведения конкретной работы откройте [каталог с командами и порядком стадий](experiments/soh/README.md).

Для проверки гипотезы Ridge с поправкой бустинга на пяти группах Peng выполните `python -m benchmarks.peng_ridge_residual --artifacts artifacts --output artifacts/ridge_residual`. Нужны [данные и кэш предыдущих прогонов Peng](processed_results/peng_validation_challenger/README.md). В `weights.json` сохраняется вес поправки с валидации, в `summary.csv` — медианные тестовые ошибки пяти запусков.
На пяти проверенных группах поправка снизила RMSE и MAPE относительно чистого Ridge. На XJTU-3C и TJU-1 она также опередила самостоятельный бустинг. Основной ансамбль ReCharge сохранил преимущество перед Ridge с поправкой во всех пяти группах. [Тестовые метрики](processed_results/peng_ridge_residual/summary.csv) · [Веса поправки](processed_results/peng_ridge_residual/weights.json)
