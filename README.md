# ReCharge — оценка SoH литий-ионных батарей

Сравнение PIKAN, табличных моделей и ансамблей на XJTU, TJU, MIT и HUST.
Оценивается SoH текущего цикла. В основной проверке валидационные и тестовые батареи
целиком исключаются из обучения соответствующей модели.

## Структура

| Каталог | Содержание |
|---|---|
| [Data](Data/) | Описание наборов и ссылки на источники |
| [dataloader](dataloader/) | Подготовка данных и исходного кода авторов |
| [Model](Model/) | Подключение PIKAN, метрики и базовые модели |
| [experiments/soh](experiments/soh/) | Обучение, подбор весов и тестирование |
| [results_analysis_code](results_analysis_code/) | Просмотр сохранённых результатов |
| [Figures](Figures/) | Сравнение со статьёй, изменения ошибок и кривые SoH |
| [processed_results](processed_results/) | Итоговые метрики, конфигурации по группам и отчёт |

## Результаты

- [Полный отчёт Word по XJTU, TJU, MIT и HUST](processed_results/neural_benchmark/ReCharge_SoH_Full_Report.docx)
- [Подробный отчёт по XJTU, TJU, MIT и HUST](processed_results/neural_benchmark/neural_benchmark_report.md)
- [11 групп на признаках статьи](processed_results/neural_benchmark/same_features.csv)
- [11 групп с отдельным экспериментом на полной кривой заряда B1](processed_results/neural_benchmark/extended_inputs.csv)
- [График по всем четырём наборам](Figures/benchmark_all_datasets.png)
- [Новые эксперименты на всех шести батчах XJTU](processed_results/xjtu/xjtu_transfer_report.md)
- [Сводка по каждому батчу и минимумам статьи](processed_results/xjtu/article_overview_by_batch.csv)
- [График ошибок относительно минимумов статьи](Figures/xjtu_article_overview.png)
- [Метрики по батчам XJTU](processed_results/xjtu/comparison.csv)
- [График сравнения XJTU со статьёй](Figures/xjtu_article_comparison.png)
- [Диагностика расхождения с авторским PIKAN](processed_results/xjtu/batch_improvement/xjtu_batch_report.md)
- [Сравнение с таблицей 7.1 и графики](processed_results/benchmark_table71.md)
- [Сводная таблица RMSE и MAPE по 11 группам](processed_results/benchmark_table71.csv)
- [Метрики ансамблей и сравнение протоколов валидации](processed_results/validation_upgrade_report.md)
- [Все сравнения по группам](processed_results/comparison.csv)
- [Результаты валидации внутри батарей](processed_results/validation_protocols.csv)
- [Предыдущие ансамбли](processed_results/previous_group_ensembles.csv)

```bash
python -m pip install -e ".[test]"
python results_analysis_code/summarize.py
python -m pytest
```

Графики по сохранённым прогнозам и метрикам можно построить локально.

```bash
python -m pip install -e ".[plots]"
python results_analysis_code/plot_benchmark.py
```

## Воспроизведение

Для обучения нужна сборка PyTorch с CUDA. Внешние данные и исходники готовятся командой
`python dataloader/prepare_sources.py`. Строки авторской таблицы и прогнозы чекпойнтов
восстанавливаются командой `python experiments/soh/pikan_table71.py`.

Стадии запускаются из корня репозитория. Выходы этапов, включая прогнозы по
валидационным батареям, сохраняются в `artifacts/pikan_table71/`.

| Скрипт в experiments/soh | Стадии через `--stage` |
|---|---|
| `pikan_causal_blend_search.py` | `select`, `freeze`, `evaluate` |
| `xjtu_rw_filter_blend_audit.py` | `freeze`, `test` |
| `pikan_all_blend_subsets.py` | `lock`, `seal`, `test` |
| `pikan_wide_blends.py` | `select`, `seal`, `test`, `report` |
| `pikan_author_honest_blends.py` | `select`, `tune`, `seal`, `test`, `report` |
| `pikan_group_ensembles.py` | `train`, `select`, `test`, `report` |
| `pikan_validation_upgrade.py` | `train`, `diagnostic`, `select`, `test`, `report` |
| `pikan_xjtu_batch_improvement.py` | `train`, `tabular`, `change`, `select`, `test`, `report` |
| `pikan_xjtu_transfer_physics.py` | `pooled`, `templates`, `opt`, `select`, `test`, `ablation`, `cv_phase`, `cv_phase_test`, `report` |

Для опубликованного контроля `diagnostic` выполнялся с
`--groups XJTU_B1 XJTU_B5 XJTU_B6`. Этап `select` выполняется после `diagnostic`.
Результаты исследования третьих работ, на отдельные утилиты которых опирается код, здесь не воспроизводятся.

Для новых экспериментов XJTU сначала завершите базовый расчёт для шести батчей
через `pikan_xjtu_batch_improvement.py`. Затем выполните `pooled`, `templates` и `opt`
в `pikan_xjtu_transfer_physics.py`, после чего `select` и `test`.
Для проверки вклада отдельных методов используйте `ablation` и пару стадий
`cv_phase`, `cv_phase_test`. После этого отдельные проверки запускаются так:

```bash
python experiments/soh/pikan_xjtu_shape_smoothing.py
python experiments/soh/pikan_xjtu_shape_smoothing.py --calibrate
python experiments/soh/pikan_xjtu_shape_smoothing.py --profile-calibration
python experiments/soh/pikan_xjtu_shared_current.py
python experiments/soh/pikan_xjtu_shape_smoothing.py --seed-ensemble
python experiments/soh/pikan_xjtu_shape_smoothing.py --mape-choice
python experiments/soh/pikan_xjtu_transfer_physics.py --stage report
```

Стадия `report` собирает метрики всех завершённых экспериментов и строит график.
Выборы на валидации сохранены в [протоколе XJTU](processed_results/xjtu/protocol/).

## Нейросетевые эксперименты

Для B1 на признаках статьи проверены устойчивые функции потерь внутри PIKAN Opt.
Для отдельного эксперимента на полной кривой заряда нужен исходный архив XJTU
`Battery Dataset.zip` с файлами `Batch-1/2C_battery-*.mat`.

```bash
python experiments/soh/pikan_xjtu_b1_robust_loss.py --stage train
python experiments/soh/pikan_xjtu_b1_robust_loss.py --stage test
python experiments/soh/pikan_xjtu_b1_charge_curves.py --stage prepare --archive "Battery Dataset.zip"
python experiments/soh/pikan_xjtu_b1_charge_curves.py --stage audit --archive "Battery Dataset.zip"
python experiments/soh/pikan_xjtu_b1_charge_curves.py --stage train
python experiments/soh/pikan_xjtu_b1_charge_curves.py --stage test
python experiments/soh/pikan_cross_dataset_calibration.py
python experiments/soh/pikan_final_benchmark_report.py
```

Для последней команды нужна зависимость `.[plots]`. Настройки, метрики и проверка
совпадения циклов доступны в [результатах нейросетевых экспериментов](processed_results/neural_benchmark/).

## Источники

Lei Liu et al. *Physics-informed and interpretable state of health estimation framework for
lithium-ion batteries*. Journal of Energy Storage, 2026.
[Статья](https://www.sciencedirect.com/science/article/pii/S2352152X26005244) ·
[Код и данные авторов](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee)
