# Как работать с ReCharge

Начните с [установки и подготовки данных](README.md#воспроизведение). Все команды ниже выполняются из корня репозитория.

| Задача | Команда | Что получите |
|---|---|---|
| Посмотреть результаты без обучения | `python -m benchmarks.summary --table final` | Сравнение с таблицей 7.1 Liu по 11 группам. Для Peng откройте [готовые таблицы](README.md#recharge-и-результаты-статей). |
| Повторить итоговый эксперимент Peng | `python -m benchmarks.peng_refinement --physics --artifacts artifacts --output artifacts/peng_physics_replay` | Подбор вариантов на 11 группах, 5 тестовых запусков для каждой группы. [Входные данные и результаты](benchmarks/README.md#итоговый-прогон-peng) |
| Проверить сохранённые результаты | `python -m benchmarks.check_release` | Сверка разбиений, таблиц и снимка ноутбука. |
| Обновить таблицы в README и BENCHMARKS из сохранённых результатов | `python -m benchmarks.update_blend_readme` | Валидация по всем циклам, тест по протоколу статьи, лучший одиночный кандидат и ансамбль. Добавьте `--check` для проверки без записи. |
| Обучить обе CNN и повторить блендинг на 11 группах Peng | `python -m benchmarks.peng_cnn_blend --artifacts artifacts --train-cnn` | Обучение сетей, фиксация весов по валидации, оценка пяти тестовых запусков. [Алгоритм, исходные файлы и варианты запуска](processed_results/peng_cnn_blend/README.md) |
| Сравнить валидацию и тест | [Метрики по группам](README.md#метрики-и-ансамбли-по-датасетам) | В каждой паре сначала RMSE, затем MAPE. В таблице указана одиночная модель, выбранная на валидации. |
| Разобрать ошибки CNN на 3C и satellite | [Пять команд от обучения до оценки](processed_results/peng_cnn_stability/README.md#как-воспроизвести) | Ошибки по отдельным батареям, внутренний выбор эпох и проверка устойчивости весов. |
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

### Как пересчитать валидационные таблицы

Числа из журнала и приложения хранятся в [реестре опубликованных метрик](processed_results/selections/published_article_metrics.csv). Для каждой строки указаны работа, таблица, единицы после перевода и допустимость прямого сравнения. Чтобы проверить, например, XJTU-2C у Peng, откройте [таблицу 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010): G-Hist даёт 0,00830 в долях SoH, то есть 0,830 п.п. Точность повтора кода на тех же батареях можно проверить по [отдельным результатам](processed_results/full_suite/peng_article_refit.csv).

Для просмотра готовых чисел достаточно `python -m benchmarks.update_blend_readme --check`. Команды ниже восстанавливают их из подготовленных данных, прогнозов и весов авторов. В столбец В попадает одна пара ошибок по всем валидационным циклам каждой группы.

```bash
python -m benchmarks.peng_cnn_blend --stage validation-metrics --artifacts artifacts --forecasts artifacts/peng_charge_articles_det/curves --output processed_results/peng_cnn_blend
python -m results_analysis_code.peng_author_validation --artifacts artifacts
python -m results_analysis_code.protocol_validation --artifacts artifacts
python -m results_analysis_code.matched_single_validation --artifacts artifacts
python -m results_analysis_code.article_singles --artifacts artifacts
python -m results_analysis_code.b5_profile_validation --artifacts artifacts
python -m results_analysis_code.offline_single_models --archive artifacts/pikan_table71 --refit artifacts/full_20261201_liu_offline_refit_final
python -m results_analysis_code.wang_paper_scoring --artifacts artifacts --source artifacts/article_sources/wang_pinn4soh_full --refit artifacts/full_20261201_liu_offline_refit_final
python -m benchmarks.update_blend_readme
```

Для повтора авторского TabPFN нужны зафиксированные веса и окружение из [инструкции обучения](benchmarks/README.md). Список кандидатов, выбранная одиночная модель и число циклов сохранены [отдельно по протоколам](processed_results/selections/article_singles.csv).

Для разбиений Zhao и архивного Liu скрипт повторно обучает 15 одиночных кандидатов на трёх валидационных фолдах и выбирает модель по общей RMSE всех циклов. В столбце `archive_macro_max_delta` сохранено наибольшее абсолютное расхождение по двум метрикам при повторении прежнего расчёта с равным весом батарей. Максимум составил 0,1672 у Wang 32×2 на XJTU B5. [Метрики повторного прогона](processed_results/selections/matched_single_validation.csv)

### Другие гипотезы

Основной запуск обходится без 44 прежних файлов-переадресаций из `experiments/soh`. Код исследований остаётся в пакетах `soh.liu`, `soh.xjtu` и `soh.yohannes`. Для воспроизведения конкретной работы откройте [каталог с командами и порядком стадий](experiments/soh/README.md).

Для проверки гипотезы Ridge с поправкой бустинга на пяти группах Peng выполните `python -m benchmarks.peng_ridge_residual --artifacts artifacts --output artifacts/ridge_residual`. Нужны [данные и кэш предыдущих прогонов Peng](processed_results/peng_validation_challenger/README.md). В `weights.json` сохраняется вес поправки с валидации, в `summary.csv` — медианные тестовые ошибки пяти запусков.
На пяти проверенных группах поправка снизила RMSE и MAPE относительно чистого Ridge. На XJTU-3C и TJU-1 она также опередила самостоятельный бустинг. Основной ансамбль ReCharge сохранил преимущество перед Ridge с поправкой во всех пяти группах. [Тестовые метрики](processed_results/peng_ridge_residual/summary.csv) · [Веса поправки](processed_results/peng_ridge_residual/weights.json)
