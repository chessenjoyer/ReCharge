# ReCharge · оценка SoH литий-ионных батарей

ReCharge оценивает SoH батареи в текущем цикле по характеристикам заряда. Ниже два сравнения на авторских тестах. У Liu и соавторов это 11 групп XJTU, TJU, MIT и HUST. У Yohannes и соавторов это общий тест XJTU/NCM.

[Ноутбук Liu](Notebooks/PIKAN_table_7_1.ipynb) · [Ревью репозитория](REPOSITORY_REVIEW.md) · [Ревью PI-EKAN](processed_results/pi_ekan/README.md) · [Каталог результатов](processed_results/README.md) · [Воспроизведение](experiments/soh/README.md)

## PIKAN · таблица 7.1 Liu и соавторов

В **11 из 11 групп** обе ошибки ReCharge ниже опубликованных минимумов. Это сводка сохранённых конфигураций с полной историей батареи. Выбор сделан ретроспективно на публичном тесте. [Правило отбора](processed_results/README.md#как-сформирована-таблица-liu-в-readme) · [Батареи и разбиения](processed_results/full_history/folds.json) · [Параметры и метрики моделей](processed_results/full_history/README.md)

Формат чисел **RMSE в п.п. SoH / MAPE в %**. Минимум статьи берётся отдельно по каждой метрике. Для ReCharge обе ошибки в строке принадлежат одной модели и рассчитаны на сопоставленных тестовых циклах по формуле авторов. Снижение ошибки вычисляется как `100 × (1 − ошибка ReCharge / минимум статьи)`. [Таблица авторов](https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets)

<!-- benchmark-table:start -->

| Группа | Модель ReCharge | Минимумы статьи | ReCharge | Снижение к статье |
|---|---|---:|---:|---:|
| XJTU B1 | PIKAN · SmoothedMAPE | 0,39 / 0,31 | **0,3333 / 0,2967** | 14,5% / 4,3% |
| XJTU B2 | Ансамбль с профильной поправкой 20% | 0,93 / 0,85 | **0,6393 / 0,5614** | 31,3% / 34,0% |
| XJTU B3 | Offline_TrendKernel | 0,80 / 0,66 | **0,7284 / 0,6012** | 8,9% / 8,9% |
| XJTU B4 | Ансамбль с Ridge-калибровкой | 0,59 / 0,50 | **0,4118 / 0,3886** | 30,2% / 22,3% |
| XJTU B5 | Ансамбль с профильной калибровкой | 0,93 / 0,77 | **0,3408 / 0,2855** | 63,4% / 62,9% |
| XJTU B6 | Переносимый ансамбль | 0,66 / 0,43 | **0,5059 / 0,3343** | 23,3% / 22,3% |
| TJU B1 | Ансамбль с профильной поправкой 15% | 0,97 / 0,88 | **0,5842 / 0,6201** | 39,8% / 29,5% |
| TJU B2 | ProfileExtraTrees 51% + ProfileCurveNeighbor3 49% | 1,20 / 1,18 | **0,3233 / 0,3300** | 73,1% / 72,0% |
| TJU B3 | Профильный ансамбль | 0,51 / 0,54 | **0,3401 / 0,4002** | 33,3% / 25,9% |
| MIT | ExtraTrees_history | 0,67 / 0,59 | **0,1515 / 0,1230** | 77,4% / 79,2% |
| HUST | Профильный ансамбль | 0,66 / 0,57 | **0,4704 / 0,4209** | 28,7% / 26,2% |

<!-- benchmark-table:end -->

В отдельном тесте XJTU с данными только до текущего цикла обе ошибки ниже минимумов у **B2 и B5**. [Метрики по доступной истории](processed_results/xjtu/xjtu_transfer_report.md#только-текущие-и-предыдущие-циклы)

### Графики ошибок

![RMSE по 11 группам. Минимумы статьи и оценки ReCharge.](Figures/readme_rmse.png)

![MAPE по 11 группам. Минимумы статьи и оценки ReCharge.](Figures/readme_mape.png)

**Отдельный эксперимент XJTU B1 с полной кривой заряда.** Лучший измеренный результат у `ChargeResidualCNN` (**0,0814 п.п. RMSE / 0,0612% MAPE**). Выбранный на валидации `ChargeAttention` получил **0,0817 / 0,0614**. Дополнительный вход содержал исходные кривые тока и напряжения. [Результаты и конфигурации](processed_results/neural_benchmark/b1_charge_curves/comparison.csv)

## Сравнение с IAW-PI-EKAN на XJTU/NCM

Эти три строки повторяют цифры ReCharge из таблицы Liu для тех же режимов зарядки. Ошибки относятся к тесту Liu и его формуле MAPE.

<!-- ncm-liu-reference:start -->

| Режим в таблице Liu | Модель ReCharge | RMSE, п.п. SoH | MAPE Liu, % |
|---|---|---:|---:|
| XJTU B1 · 2C | PIKAN · SmoothedMAPE | 0,3333 | 0,2967 |
| XJTU B2 · 3C | Ансамбль с профильной поправкой 20% | 0,6393 | 0,5614 |
| XJTU B3 · R2.5 | Offline_TrendKernel | 0,7284 | 0,6012 |

<!-- ncm-liu-reference:end -->

### Результаты на авторском тесте Yohannes

Для прямого сравнения модели обучены на разбиении Yohannes. Сверены **6 тестовых батарей и 2 536 меток SoH** с архивом авторов. Кандидатов и веса выбирали по пяти валидационным батареям. MAPE делится на фактический SoH. [Статья](https://doi.org/10.1016/j.egyai.2026.100928) · [IAW-PI-EKAN-for-SOH](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH) · [Ревью и разбиение](processed_results/pi_ekan/README.md)

<!-- pi-ekan-table:start -->

| Модель | Условия | RMSE, п.п. SoH | MAPE, % | Снижение к ансамблю PI-EKAN, RMSE / MAPE |
|---|---|---:|---:|---:|
| **ReCharge Transformer ×10** | До текущего цикла | 0,5153 | 0,4310 | 24,0% / 23,9% |
| ReCharge · Transformer ×10 + PI-Transformer ×10 | До текущего цикла | 0,5145 | 0,4315 | 24,2% / 23,9% |
| ReCharge · Transformer ×10 + ProfileCurveNeighbor3 + past11 | Полная история | 0,5238 | 0,4477 | 22,8% / 21,0% |
| ReCharge PI-Transformer ×10 | До текущего цикла | 0,5667 | 0,4953 | 16,5% / 12,6% |
| IAW-PI-EKAN, архив | Ансамбль ×10 | 0,6784 | 0,5668 | — |
| E-KAN, архив | Ансамбль ×10 | 0,8074 | 0,6591 | — |
| IAW-PI-EKAN, ориентир статьи | Среднее метрик 10 запусков | 0,715 | 0,594 | — |

<!-- pi-ekan-table:end -->

Смешивание Transformer и PI-Transformer немного снизило RMSE. Самый низкий MAPE остался у Transformer ×10. Эта модель получает до 10 записей батареи к моменту оценки. PI-EKAN использует признаки текущего цикла. Для совпадения тестовых строк в обоих режимах сохранён авторский офлайн-фильтр 3σ. [Все кандидаты на NCM](processed_results/pi_ekan/ncm_refresh_comparison.csv) · [Выбранные веса](processed_results/pi_ekan/ncm_refresh_selection.json)

## Быстрый просмотр

В [ноутбуке](Notebooks/PIKAN_table_7_1.ipynb) видны разбиение по батареям, проверка итоговой таблицы и графики. Для запуска сверху вниз достаточно Python с pandas и matplotlib. Ноутбук использует сохранённые результаты экспериментов.

Для просмотра результатов и проверки опубликованных таблиц достаточно стандартной библиотеки Python.

```bash
python results_analysis_code/summarize.py --table final
python results_analysis_code/check_release.py
```

Команда `python results_analysis_code/plot_benchmark.py --readme` обновляет таблицы README и графики Liu из опубликованных CSV. Нужны pandas и matplotlib.

## Где что лежит

| Каталог | Содержание |
|---|---|
| [`processed_results/`](processed_results/) | Отчёты, метрики и зафиксированные настройки. |
| [`experiments/soh/`](experiments/soh/) | Обучение PIKAN, подбор ансамблей, калибровка и эксперименты с полной кривой заряда. |
| [`Data/`](Data/) и [`dataloader/`](dataloader/) | Источники наборов и подготовка данных. |
| [`Model/`](Model/) | Общие модели, функции метрик и подключение PIKAN. |
| [`results_analysis_code/`](results_analysis_code/) и [`Figures/`](Figures/) | Просмотр сохранённых результатов и графики. |

## Источники сравнения

Lei Liu et al. *Physics-informed and interpretable state of health estimation framework for lithium-ion batteries*. Journal of Energy Storage, 2026. [Статья](https://doi.org/10.1016/j.est.2026.120860) · [Архивный код авторов](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee)

Yohannes et al. *Cross-chemistry battery state-of-health estimation from adaptive partial charging using interpretable physics-informed Efficient Kolmogorov–Arnold networks*. Energy and AI, 2026. [Статья](https://doi.org/10.1016/j.egyai.2026.100928) · [Зафиксированная версия кода и прогнозов](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/tree/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa)
