# Итоговые бенчмарки SoH

Все команды запускаются из корня ReCharge.

| Задача | Команда | Что читает и выдаёт |
|---|---|---|
| Подобрать архитектуру | `python -m benchmarks.search --mode both --output artifacts/architecture_search` | Сравнивает модели на батареях разработки, переобучает победителей и оценивает отдельно онлайн и офлайн. [Протокол и аудит](ARCHITECTURE_SEARCH.md) |
| Сравнить ансамбли | `python -m benchmarks.search --mode all --blend --features history --output artifacts/blend_modes` | Подбирает модели и веса на валидационных батареях. Оценивает три режима на одинаковых тестовых циклах. [Настройки прогона](ARCHITECTURE_SEARCH.md#запуск) |
| Сравнить online и offline | `python -m benchmarks.compare_modes --output artifacts/mode_ablation` | Фиксирует HistGB, сравнивает четыре комбинации признаков на одних тестовых циклах. [Итоги](COMPARISONS.md) |
| Сопоставить Liu и Peng | `python -m benchmarks.compare_articles --liu artifacts/final_replay/liu_test_predictions.csv --peng artifacts/peng_matched_xjtu --output artifacts/liu_peng_common_rows` | Пересчитывает ошибки по совпавшим батареям и циклам. [Условия](COMPARISONS.md#liu-pikan-и-peng-tabpfn-на-общих-циклах-xjtu) |
| Переобучить ансамбль по протоколу Peng | `python -m benchmarks.peng_pipeline --output artifacts/peng_pipeline_online` | Выбирает состав смеси по обучающим батареям Peng, переобучает её на пяти контекстах и сравнивает RMSE с таблицей 10. [Данные и параметры](ARCHITECTURE_SEARCH.md#пайплайн-recharge-в-строгом-online-peng) |
| Переобучить итоговые модели | `python benchmarks/refit.py --output artifacts/full_refit --verify-refit` | Обучает модели ReCharge по обоим протоколам и сохраняет прогнозы, RMSE и MAPE. |
| Посмотреть таблицу сравнения | `python -m benchmarks.summary --table final` | Читает опубликованные CSV и выводит сравнение Liu и Yohannes в терминал. |
| Проверить результаты в репозитории | `python -m benchmarks.check_release` | Сверяет таблицы, разбиения, составы ансамблей и данные ноутбука. |
| Повторить итоговую оценку | `python -m benchmarks.replay --output artifacts/final_replay` | Проверяет зафиксированные авторские источники, повторно считает ошибки и пишет прогнозы и таблицы в новый каталог. |

Команды `summary` и `check_release` используют стандартную библиотеку Python и данные из Git. [Метрики Liu](../processed_results/full_refit/liu.csv) · [Метрики Yohannes](../processed_results/full_refit/yohannes.csv)

## Полное переобучение

```bash
python -m pip install -e .
python dataloader/prepare_sources.py
git clone https://github.com/zackjohan/IAW-PI-EKAN-for-SOH.git artifacts/article_sources/yohannes_pi_ekan
git -C artifacts/article_sources/yohannes_pi_ekan checkout --detach 40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa
python benchmarks/refit.py --output artifacts/full_refit --verify-refit
```

Скрипт переобучает конфигурации ReCharge для всех 11 групп Liu, в том числе PIKAN, физические модели и стеки с обучаемой поправкой. Для Yohannes он заново обучает три Transformer, табличные модели и Ridge для 3C. Код использует зафиксированные рецепты Liu, включая веса ансамблей. Подбор для NCM выполняется по валидационным батареям. Для сравнения с авторами скрипт использует веса Liu и архив прогнозов Yohannes.

Результаты пишутся в новый каталог. `liu.csv` содержит метрики ансамблей и сравнение с Liu. `liu_members.csv` содержит метрики их базовых моделей. В `yohannes_recharge/` лежит оценка моделей, ансамблей и каждой батареи, а в `yohannes_members.csv` — параметры прогонов трёх Transformer.

CUDA используется по умолчанию. `--verify-refit` сравнивает RMSE и MAPE с контрольным GPU-прогоном с допуском `1e-6`. Для запуска на CPU используйте `--device cpu`. Для одного протокола передайте `--benchmark liu` или `--benchmark yohannes`, для отдельных групп Liu — `--liu-groups XJTU_B1 TJU_B2`. `--workspace` задаёт папку, в которой находится `artifacts/`.

[Скрипт запуска](refit.py) · [Код переобучения](../soh/release/refit.py) · [Рецепты Liu](../processed_results/final_replay/refit_protocol.json) · [Метрики полного прогона](../processed_results/full_refit/README.md)

## Как повторить итоговый прогон

```bash
python -m pip install -e .
python -m benchmarks.replay --output artifacts/final_replay --refit-liu --refit-yohannes
```

Добавьте `--benchmark liu` или `--benchmark yohannes`, чтобы прогнать один протокол. Каталог вывода должен быть новым. `--workspace` указывает корень рабочей папки с `artifacts/`, если данные находятся вне копии ReCharge.

| Протокол | Какие артефакты нужны | Что делает повторная оценка |
|---|---|---|
| Liu PIKAN | Checkout `artifacts/article_sources/upstream_pikan`, снимок кода `artifacts/article_sources/pikan` и банки прогнозов из `artifacts/pikan_table71/`. Оба источника готовит `dataloader/prepare_sources.py`. Компактный банк по умолчанию лежит в `artifacts/pikan_table71/compact_five/`. Другой путь передаётся через `--liu-compact-dir`. | Повторяет инференс 11 авторских чекпойнтов и считает ошибки опубликованных конфигураций ReCharge. `--refit-liu` переобучает пять классических конфигураций XJTU B3, TJU B2, TJU B3, MIT и HUST. Для остальных шести используются сохранённые прогнозы. |
| Yohannes IAW-PI-EKAN | Зафиксированный checkout `artifacts/article_sources/yohannes_pi_ekan`, файл `artifacts/xjtu_physics_matched/protocol.json` и три файла `checkpoints/Transformer_{43,44,52}.pth` в той же папке. | Пересчитывает авторский архив и переобучает табличную часть, включая Ridge для 3C. `--refit-yohannes` повторяет обучение трёх Transformer на устройстве из протокола. Для опубликованных прогонов это CUDA. |

Инструкции подготовки источников, обучения и получения банков приведены в [каталоге экспериментов](../experiments/soh/README.md). Результаты готовых прогонов и версии авторских источников перечислены в [итоговом ревью](../REPOSITORY_REVIEW.md#финальный-прогон-30-ноября-2026).

## Где читать код

| Файл | Роль |
|---|---|
| [replay.py](../soh/release/replay.py) | Запускает протоколы Liu и Yohannes, сверяет тестовые строки и записывает результаты. |
| [summary.py](../soh/release/summary.py) | Собирает сравнение из опубликованных CSV. Из него же формируются таблицы README и ноутбука. |
| [check_release.py](../soh/release/check_release.py) | Проверяет согласованность артефактов релиза. |
| [pikan_full_history_profiles.py](../soh/liu/pikan_full_history_profiles.py) | Профильные признаки, Ridge со сплайнами, KNN и другие модели итоговых конфигураций Liu. |
| [xjtu_ncm_regimes.py](../soh/yohannes/xjtu_ncm_regimes.py) | Состав ансамбля Yohannes по режимам и поправка Ridge для 3C. |

Старые команды `experiments/soh/replay_final.py`, `results_analysis_code/summarize.py` и `results_analysis_code/check_release.py` перенаправляют вызовы сюда.
