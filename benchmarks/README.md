# Итоговые бенчмарки SoH

Все команды запускаются из корня ReCharge.

| Задача | Команда | Что читает и выдаёт |
|---|---|---|
| Посмотреть таблицу сравнения | `python -m benchmarks.summary --table final` | Читает опубликованные CSV и выводит сравнение Liu и Yohannes в терминал. |
| Проверить результаты в репозитории | `python -m benchmarks.check_release` | Сверяет таблицы, разбиения, составы ансамблей и данные ноутбука. |
| Повторить итоговую оценку | `python -m benchmarks.replay --output artifacts/final_replay` | Проверяет зафиксированные авторские источники, повторно считает ошибки и пишет прогнозы и таблицы в новый каталог. |

Первые две команды используют стандартную библиотеку Python и данные из Git. Для итоговой оценки нужны зависимости и локальные артефакты. [Таблица Liu](../processed_results/final_replay/liu.csv) · [Таблица Yohannes](../processed_results/final_replay/yohannes.csv)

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
| [replay.py](replay.py) | Запускает протоколы Liu и Yohannes, сверяет тестовые строки и записывает результаты. |
| [summary.py](summary.py) | Собирает сравнение из опубликованных CSV. Из него же формируются таблицы README и ноутбука. |
| [check_release.py](check_release.py) | Проверяет согласованность артефактов релиза. |
| [pikan_full_history_profiles.py](../experiments/soh/pikan_full_history_profiles.py) | Профильные признаки, Ridge со сплайнами, KNN и другие модели итоговых конфигураций Liu. |
| [xjtu_ncm_regimes.py](../experiments/soh/xjtu_ncm_regimes.py) | Состав ансамбля Yohannes по режимам и поправка Ridge для 3C. |

Старые команды `experiments/soh/replay_final.py`, `results_analysis_code/summarize.py` и `results_analysis_code/check_release.py` перенаправляют вызовы сюда.
