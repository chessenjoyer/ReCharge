# Воспроизведение экспериментов SoH

[Основной README](../../README.md) · [Готовые метрики и отчёты](../../processed_results/README.md) · [Источники данных](../../Data/README.md)

## Подготовка среды

Запускайте команды из корня репозитория под Python 3.11 или новее. Скрипты обучения PIKAN и нейросетей для B1 требуют PyTorch с CUDA. Для CPU-проверки кода и просмотра сохранённых результатов GPU не требуется.

```bash
python -m pip install -e ".[test,plots]"
python -m pytest
python -c "import torch; print(torch.cuda.is_available())"
```

Подготовьте архивный код авторов и таблицу их экспериментов. Выходы сохраняются в `artifacts/pikan_table71/`.

```bash
python dataloader/prepare_sources.py
python experiments/soh/pikan_table71.py
```

## Базовые прогнозы и ансамбли

В таблице скрипты расположены в порядке зависимостей. Запускайте каждую стадию отдельной командой, например `python experiments/soh/pikan_causal_blend_search.py --stage select`. Стадии `seal` и `freeze` фиксируют выбор на батареях разработки до оценки на тесте.

| Скрипт | Порядок стадий |
|---|---|
| [`pikan_causal_blend_search.py`](pikan_causal_blend_search.py) | `select`, `freeze`, `evaluate` |
| [`xjtu_rw_filter_blend_audit.py`](xjtu_rw_filter_blend_audit.py) | `freeze`, `test`. Для общего эксперимента на обеих стадиях укажите `--groups XJTU_B1 XJTU_B2 XJTU_B3 XJTU_B4 XJTU_B5 XJTU_B6 TJU_B1 TJU_B2 TJU_B3 MIT HUST`. |
| [`pikan_all_blend_subsets.py`](pikan_all_blend_subsets.py) | `lock`, `seal`, `test` |
| [`pikan_wide_blends.py`](pikan_wide_blends.py) | `select`, `seal`, `test`. Для сводки этого этапа добавьте `report`. |
| [`pikan_author_honest_blends.py`](pikan_author_honest_blends.py) | `select`, `tune` для групп ниже, `seal`, `test`. Для сводки добавьте `report`. |
| [`pikan_group_ensembles.py`](pikan_group_ensembles.py) | `train`, `select`, `test`. Для сводки добавьте `report`. |
| [`pikan_validation_upgrade.py`](pikan_validation_upgrade.py) | `train`, `diagnostic` для B1, B5 и B6, `select`, `test`, `report`. |

Настройка оригинальной архитектуры и диагностическое сравнение повторяют опубликованные наборы групп:

```bash
python experiments/soh/pikan_author_honest_blends.py --stage tune --tracks causal --groups XJTU_B1 XJTU_B2 XJTU_B5 TJU_B3 HUST
python experiments/soh/pikan_author_honest_blends.py --stage tune --tracks offline --groups XJTU_B1 XJTU_B3 XJTU_B4 XJTU_B6 TJU_B3 HUST
python experiments/soh/pikan_validation_upgrade.py --stage diagnostic --groups XJTU_B1 XJTU_B5 XJTU_B6
```

## Эксперименты XJTU и итоговый отчёт

1. [`pikan_xjtu_batch_improvement.py`](pikan_xjtu_batch_improvement.py): стадии `train`, `tabular`, `change`, `select`, `test`, `report`.
2. [`pikan_xjtu_transfer_physics.py`](pikan_xjtu_transfer_physics.py): стадии `pooled`, `templates`, `opt`, `select`, `test`, `ablation`, `cv_phase`, `cv_phase_test`.
3. Выполните проверки сглаживания и переносимого PIKAN. Для последних двух экспериментов B1 сравниваются разные инициализации и отдельный вариант подбора по MAPE.

```bash
python experiments/soh/pikan_xjtu_shape_smoothing.py
python experiments/soh/pikan_xjtu_shape_smoothing.py --calibrate
python experiments/soh/pikan_xjtu_shape_smoothing.py --profile-calibration
python experiments/soh/pikan_xjtu_shared_current.py
python experiments/soh/pikan_xjtu_shape_smoothing.py --seed-ensemble
python experiments/soh/pikan_xjtu_shape_smoothing.py --mape-choice
python experiments/soh/pikan_xjtu_b1_robust_loss.py --stage train
python experiments/soh/pikan_xjtu_b1_robust_loss.py --stage test
python experiments/soh/pikan_xjtu_transfer_physics.py --stage report
```

Для модели B1 на сырых кривых заряда скачайте [`Battery Dataset.zip`](https://zenodo.org/records/10963339). В архиве используются `Batch-1/2C_battery-*.mat`. Укажите локальный путь к архиву в стадиях подготовки и аудита.

```bash
python experiments/soh/pikan_xjtu_b1_charge_curves.py --stage prepare --archive "Battery Dataset.zip"
python experiments/soh/pikan_xjtu_b1_charge_curves.py --stage audit --archive "Battery Dataset.zip"
python experiments/soh/pikan_xjtu_b1_charge_curves.py --stage train
python experiments/soh/pikan_xjtu_b1_charge_curves.py --stage test
python experiments/soh/pikan_cross_dataset_calibration.py
python experiments/soh/pikan_final_benchmark_report.py
```

Для просмотра готовых результатов из текущего коммита достаточно `python results_analysis_code/summarize.py --table article`. [`plot_benchmark.py`](../../results_analysis_code/plot_benchmark.py) строит графики базового прогона по опубликованным таблицам. Итоговый график по четырём наборам входит в выходы `pikan_final_benchmark_report.py`.

## Эксперименты с полной историей

После подготовки исходников и запуска `pikan_table71.py` можно обучить модели по полному записанному профилю каждой батареи. Веса выбираются по трём фолдам разработки, собранным по батареям. Тестовые батареи совпадают с таблицей 7.1.

```bash
python experiments/soh/pikan_full_history_profiles.py
python experiments/soh/pikan_full_history.py --stage all
```

Профильные модели обучаются на CPU. Полный набор по умолчанию использует CUDA. Компактный прогон на CPU имеет фиксированный бюджет.

Для моделей используется seed 42, для перестановки пар PIKAN — 420. Фильтры используют seed 642 для строк и 842 для пар. В файлах selection.json сохраняются батареи каждого фолда и настройки прогона. При воспроизведении используйте те же версии пакетов и тот же тип вычислительного устройства.

```bash
python experiments/soh/pikan_full_history.py --stage all --device cpu --pikan-epochs 12 --neural-epochs 12 --filter-epochs 12 --filter-batches 2 --pair-limit 384 --tree-iterations 140 --output artifacts/pikan_table71/full_history_compact
```

Если готов компактный прогон и профильный эксперимент по одной группе, можно сравнить их ансамбль с отдельным PIKAN.

```bash
python experiments/soh/pikan_full_history_hybrid.py --groups HUST
```

Для XJTU B2 и TJU B1 поставлена отдельная проверка сглаживания полной траектории. Она читает сохранённые прогнозы предыдущих ансамблей и профильного эксперимента. Выбор внутри каждого набора вариантов выполняется по валидации.

```bash
python experiments/soh/pikan_history_guard.py
```
