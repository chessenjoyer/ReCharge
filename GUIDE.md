# Как работать с ReCharge

Начните с [установки и подготовки данных](README.md#воспроизведение). Все команды ниже выполняются из корня репозитория.

| Задача | Команда | Что получите |
|---|---|---|
| Посмотреть результаты без обучения | `python -m benchmarks.summary --table final` | Сравнение с таблицей 7.1 Liu по 11 группам. Для Peng откройте [готовые таблицы](README.md#recharge-и-результаты-статей). |
| Повторить итоговый эксперимент Peng | `python -m benchmarks.peng_refinement --physics --artifacts artifacts --output artifacts/peng_physics_replay` | Подбор вариантов на 11 группах, 5 тестовых запусков для каждой группы. [Входные данные и результаты](benchmarks/README.md#итоговый-прогон-peng) |
| Проверить сохранённые результаты | `python -m benchmarks.check_release` | Сверка разбиений, таблиц и снимка ноутбука. |
| Обучить обе CNN и повторить блендинг на 11 группах Peng | `python -m benchmarks.peng_cnn_blend --artifacts artifacts --train-cnn` | Обучение сетей, фиксация весов по валидации, оценка пяти тестовых запусков. [Алгоритм, исходные файлы и варианты запуска](processed_results/peng_cnn_blend/README.md) |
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

Начните с [итогового отчёта Peng](processed_results/peng_physics_final/README.md). Столбцы `selected_rmse` и `selected_mape` в [сводной таблице](processed_results/peng_physics_final/comparison.csv) относятся к варианту, выбранному на валидации. Столбцы с `_alone` показывают, как каждый регрессор работает самостоятельно.

| Шаг | Файл | Что смотреть |
|---|---|---|
| 1. Прочитать батареи | [data.py](soh/peng/data.py) | `read_cells` сохраняет строки с конечными зарядными признаками. `targets` отдельно читает ёмкость и делит её на номинальную. `training_context` сверяет выбранные обучающие строки с протоколом Peng. |
| 2. Получить признаки и базовый прогноз | [exposure.py](soh/peng/exposure.py) | `fit_regimes` находит восемь режимов заряда на обучающей выборке. `design` для каждого цикла накапливает экспозицию и вычисляет отклонение от медленного уровня. `fit_coefficients` ограничивает скорости необратимой потери снизу нулём. |
| 3. Сравнить физические модели | [neural_exposure.py](soh/peng/neural_exposure.py) · [physical_gp.py](soh/peng/physical_gp.py) | `DamageNet` корректирует скорости деградации по признакам первого заряда и добавляет знакопеременную поправку. `exposure_prior` задаёт средний прогноз для гауссовского процесса. |
| 4. Выбрать вариант | [peng_refinement.py](benchmarks/peng_refinement.py) | `select` сравнивает модели, смеси, поправки и наблюдатель на валидационных батареях. `run` сохраняет выбор сразу для всех групп в `plans.json`, затем передаёт его в `score_group`. |
| Применить итоговый фильтр | [damage_filter.py](soh/peng/damage_filter.py) · [peng_damage_filter.py](benchmarks/peng_damage_filter.py) | `states` разделяет прогноз на убывающий уровень и временное отклонение. Решение о применении фильтра принимается отдельно для каждой группы. [Две команды для повторения](benchmarks/README.md#итоговый-прогон-peng) |
| 5. Проверить результат | [metrics.py](soh/metrics.py) · [сохранённые ошибки каждого запуска](processed_results/peng_physics_final/by_seed.csv) | `summarize` вычисляет RMSE и MAPE отдельно по каждой батарее, затем усредняет. Для группы в отчёт идёт медиана пяти запусков. |

Работу с исходными строками в интерактивном режиме показывает [ноутбук Peng с Ridge и бустингом](Notebooks/Peng_Ridge_boosting.ipynb). Для эксперимента с физическими моделями используйте команду с `--physics` из таблицы выше.

Для полного запуска нужны [full_run.py](benchmarks/full_run.py) и [список этапов](benchmarks/stages.py). Для подготовки отчёта используются [сводные таблицы статей](results_analysis_code/article_tables.py) и [генератор Word](results_analysis_code/supervisor_report.py).

## Отдельные эксперименты

Основной запуск обходится без 44 прежних файлов-переадресаций из `experiments/soh`. Код исследований остаётся в пакетах `soh.liu`, `soh.xjtu` и `soh.yohannes`. Для воспроизведения конкретной работы откройте [каталог с командами и порядком стадий](experiments/soh/README.md).

Для проверки гипотезы Ridge с поправкой бустинга на пяти группах Peng выполните `python -m benchmarks.peng_ridge_residual --artifacts artifacts --output artifacts/ridge_residual`. Нужны [данные и кэш предыдущих прогонов Peng](processed_results/peng_validation_challenger/README.md). В `weights.json` сохраняется вес поправки с валидации, в `summary.csv` — медианные тестовые ошибки пяти запусков.
На пяти проверенных группах поправка снизила RMSE и MAPE относительно чистого Ridge. На XJTU-3C и TJU-1 она также опередила самостоятельный бустинг. Основной ансамбль ReCharge сохранил преимущество перед Ridge с поправкой во всех пяти группах. [Тестовые метрики](processed_results/peng_ridge_residual/summary.csv) · [Веса поправки](processed_results/peng_ridge_residual/weights.json)
