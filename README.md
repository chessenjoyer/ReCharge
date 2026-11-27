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
| [processed_results](processed_results/) | Итоговые метрики, конфигурации по группам и отчёт |

## Результаты

- [Метрики ансамблей и сравнение протоколов валидации](processed_results/validation_upgrade_report.md)
- [Все сравнения по группам](processed_results/comparison.csv)
- [Результаты валидации внутри батарей](processed_results/validation_protocols.csv)
- [Предыдущие ансамбли](processed_results/previous_group_ensembles.csv)

```bash
python -m pip install -e ".[test]"
python results_analysis_code/summarize.py
python -m pytest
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

Для опубликованного контроля `diagnostic` выполнялся с
`--groups XJTU_B1 XJTU_B5 XJTU_B6`. Этап `select` выполняется после `diagnostic`.
Результаты исследования третьих работ, на отдельные утилиты которых опирается код, здесь не воспроизводятся.

## Источники

Lei Liu et al. *Physics-informed and interpretable state of health estimation framework for
lithium-ion batteries*. Journal of Energy Storage, 2026.
[Статья](https://www.sciencedirect.com/science/article/pii/S2352152X26005244) ·
[Код и данные авторов](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee)
