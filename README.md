# ReCharge · оценка SoH литий-ионных батарей

ReCharge оценивает SoH каждого цикла по полной записанной истории заряда батареи. На один прогноз приходится **не более пяти моделей**. Ниже два офлайн-сравнения на авторских тестах. У Liu и соавторов это 11 групп XJTU, TJU, MIT и HUST. У Yohannes и соавторов это общий тест XJTU/NCM.

[Ноутбук Liu](Notebooks/PIKAN_table_7_1.ipynb) · [Ревью репозитория](REPOSITORY_REVIEW.md) · [Ревью PI-EKAN](processed_results/pi_ekan/README.md) · [Каталог результатов](processed_results/README.md) · [Воспроизведение](experiments/soh/README.md)

## PIKAN · таблица 7.1 Liu и соавторов

В **11 из 11 групп** обе ошибки компактного ReCharge ниже минимумов раздела 7.1 репозитория авторов. В четырёх группах пересчитали веса по прогнозам на валидационных батареях для сокращения числа моделей. В остальных группах сохранены конфигурации, уже укладывающиеся в бюджет. [Правило отбора](processed_results/README.md#как-сформирована-таблица-liu-в-readme) · [Батареи и разбиения](processed_results/full_history/folds.json) · [Фиксация компактных составов](processed_results/full_history/compact_five/comparison.csv)

Таблица Liu относится к оценке на открытом тесте после серии экспериментов. Для сопоставления сохранены авторский отбор циклов и формула оценки. Отбор циклов у Liu учитывает измеренную ёмкость, а ReCharge использует зарядные наблюдения по всей записи батареи. [Проверка протокола](REPOSITORY_REVIEW.md#сверка-статей-и-опубликованных-результатов)

Формат чисел **RMSE в п.п. SoH / MAPE в %**. Минимум статьи берётся отдельно по каждой метрике. Для ReCharge обе ошибки в строке принадлежат одной конфигурации. Состав раскрыт до базовых моделей. Обученный профильный корректор учитывается отдельной моделью. [Таблица авторов](https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets) · [Происхождение весов](processed_results/full_history/README.md#состав-моделей-в-readme)

<!-- benchmark-table:start -->

| Группа | Состав моделей ReCharge | Моделей | Минимумы статьи | ReCharge | Снижение к статье |
|---|---|---:|---:|---:|---:|
| XJTU B1 | PIKAN · SmoothedMAPE | 1 | 0,39 / 0,31 | **0,3333 / 0,2967** | 14,5% / 4,3% |
| XJTU B2 | PhysicsKAN 50% + Профильный KNN-3 18% + NeuralFilter 12% + PIKAN Opt soft-age 14% + PIKAN Medium 6% | 5 | 0,93 / 0,85 | **0,6321 / 0,5487** | 32,0% / 35,5% |
| XJTU B3 | TrendKernel по полной записи | 1 | 0,80 / 0,66 | **0,7284 / 0,6012** | 8,9% / 8,9% |
| XJTU B4 | MLP по истории 46% + Профильный Ridge со сплайнами 19% + PIKAN Medium (авторы) 7% + ProfileExtraTrees 19% + TransferRidge 9% | 5 | 0,59 / 0,50 | **0,4027 / 0,3945** | 31,7% / 21,1% |
| XJTU B5 | TrendKernel по полной записи 45% + HistGB с физ. признаками 23% + NeuralFilter 16% + ExtraTrees по истории 16% + профильный корректор | 5 | 0,93 / 0,77 | **0,3215 / 0,2655** | 65,4% / 65,5% |
| XJTU B6 | PhysicsKAN 23% + PIKAN Medium (авторы) 52% + HistGB по профилю 25% | 3 | 0,66 / 0,43 | **0,5059 / 0,3343** | 23,3% / 22,3% |
| TJU B1 | PhysicsKAN 55% + Профильный Ridge со сплайнами 15% + CatBoost по циклу 12% + CatBoost по истории 10% + HistGB с физ. признаками 8% | 5 | 0,97 / 0,88 | **0,5614 / 0,5886** | 42,1% / 33,1% |
| TJU B2 | ProfileExtraTrees 51% + Профильный KNN-3 49% | 2 | 1,20 / 1,18 | **0,3233 / 0,3300** | 73,1% / 72,0% |
| TJU B3 | Профильный Ridge со сплайнами 53% + Сплайн по возрасту 4% + Профильный KNN-1 43% | 3 | 0,51 / 0,54 | **0,3401 / 0,4002** | 33,3% / 25,9% |
| MIT | ExtraTrees по истории | 1 | 0,67 / 0,59 | **0,1515 / 0,1230** | 77,4% / 79,2% |
| HUST | ProfileCatBoost 29% + ProfileExtraTrees 14% + Профильный KNN-3 21% + Профильный KNN-1 15% + Профильный Ridge со сплайнами 21% | 5 | 0,66 / 0,57 | **0,4704 / 0,4209** | 28,7% / 26,2% |

<!-- benchmark-table:end -->

### Графики ошибок

![Две панели RMSE и MAPE по 11 группам. Минимумы Liu и результаты ReCharge.](Figures/readme_liu.png)

## Сравнение с IAW-PI-EKAN на XJTU/NCM

### Сравнение по режимам на тесте Yohannes

Тест содержит **6 батарей и 2 536 циклов**, сверенных с архивом авторов. PI-EKAN оценивает SoH по признакам текущего цикла, рассчитанным на участке 53–97% SoC. ReCharge использует признаки этих участков по всей записи батареи. В каждой паре указаны RMSE в п.п. SoH и MAPE в процентах от фактического SoH. Метрики PI-EKAN и E-KAN пересчитаны по среднему прогнозу десяти авторских запусков на тех же метках. Строка NCM объединяет все тестовые циклы. [Статья](https://doi.org/10.1016/j.egyai.2026.100928) · [Репозиторий авторов](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH) · [Ревью и разбиение](processed_results/pi_ekan/README.md)

<!-- ncm-regime-table:start -->

| Режим | Батарей / циклов | IAW-PI-EKAN | E-KAN | ReCharge, общая модель | ReCharge с 3C-адаптацией | Снижение к PI-EKAN |
|---|---:|---:|---:|---:|---:|---:|
| 2C | 2 / 809 | 0,6911 / 0,5219 | 0,7552 / 0,5562 | 0,5705 / 0,4801 | 0,5705 / 0,4801 | 17,4% / 8,0% |
| 3C | 2 / 572 | 0,5600 / 0,4907 | 0,6960 / 0,6041 | 0,6964 / 0,6408 | 0,4718 / 0,4035 | 15,7% / 17,8% |
| R2.5 | 2 / 1155 | 0,7215 / 0,6359 | 0,8899 / 0,7584 | 0,4450 / 0,3773 | 0,4450 / 0,3773 | 38,3% / 40,7% |
| NCM, весь тест | 6 / 2536 | 0,6784 / 0,5668 | 0,8074 / 0,6591 | 0,5508 / 0,4695 | 0,4942 / 0,4160 | 27,1% / 26,6% |

<!-- ncm-regime-table:end -->

![RMSE и MAPE моделей по режимам на тесте Yohannes.](Figures/readme_ncm_regimes.png)

Общая смесь уступила PI-EKAN на 3C. Для этого режима обучили Ridge на остатках двух Transformer с физически мотивированным сглаживанием. Штраф Ridge выбрали на двух отдельных батареях 3C. Для 2C и R2.5 оставили общую смесь. Каждый прогноз использует три модели, а всего для трёх режимов нужны пять уникальных компонентов. Решение выделить 3C приняли после просмотра открытого теста, поэтому результат относится к ретроспективному сравнению. [Состав и валидация](processed_results/pi_ekan/README.md#адаптация-3c)

По отдельным батареям ReCharge снижает обе ошибки у **5 из 6**. На `2C_battery-4` точнее PI-EKAN. [Метрики каждой батареи](processed_results/pi_ekan/ncm_regime_per_cell.csv)

### Общие модели на авторском тесте Yohannes

Все конфигурации ReCharge используют полную запись батареи. Каждый checkpoint с отдельным seed считается моделью. Кандидатов и веса общих моделей выбирали по пяти валидационным батареям. Ориентир статьи 0,715 / 0,594 получен усреднением ошибок отдельных запусков.

<!-- pi-ekan-table:start -->

| Модель | Состав моделей | Моделей | RMSE, п.п. SoH | MAPE, % | Снижение RMSE / MAPE |
|---|---|---:|---:|---:|---:|
| ReCharge · смесь с профилем | Профильный KNN-3 (сглаживание 11) 26,07% + Transformer seed 44 40,37% + Transformer seed 52 33,55% | 3 | **0,5508** | **0,4695** | 18,8% / 17,2% |
| ReCharge · сглаживание всей кривой | Transformer seed 43 56,74% + Transformer seed 52 43,26% | 2 | 0,6041 | 0,5308 | 10,9% / 6,3% |
| ReCharge · PI-Transformer с профилем | FullHistoryPITransformer seed 52 | 1 | 0,7797 | 0,6636 | -14,9% / -17,1% |
| ReCharge · Transformer с профилем | FullHistoryTransformer seed 52 | 1 | 0,7939 | 0,6731 | -17,0% / -18,8% |
| IAW-PI-EKAN, архив | IAW-PI-EKAN ×10 | 10 | 0,6784 | 0,5668 | — |
| E-KAN, архив | E-KAN ×10 | 10 | 0,8074 | 0,6591 | — |
| IAW-PI-EKAN, ориентир статьи | Среднее метрик 10 запусков | — | 0,715 | 0,594 | — |

<!-- pi-ekan-table:end -->

![RMSE и MAPE на общем тесте Yohannes, меньше — лучше.](Figures/readme_ncm.png)

Из единых моделей для всех режимов лучшие метрики у смеси двух Transformer и профильного KNN-3. Полная запись учитывается через профильную ветку. У варианта со сглаживанием весь прогнозный ряд обрабатывается совместно. У двух моделей с явным профилем статистики полной записи подаются на вход. [Метрики и веса](processed_results/pi_ekan/README.md#компактные-модели-с-полной-записью)

### Те же режимы в таблице Liu

Эти три строки повторяют цифры ReCharge из таблицы Liu для тех же режимов зарядки. Ошибки относятся к тесту Liu и его формуле MAPE.

<!-- ncm-liu-reference:start -->

| Режим в таблице Liu | Модель ReCharge | RMSE, п.п. SoH | MAPE Liu, % |
|---|---|---:|---:|
| XJTU B1 · 2C | PIKAN · SmoothedMAPE | 0,3333 | 0,2967 |
| XJTU B2 · 3C | Компактный ансамбль | 0,6321 | 0,5487 |
| XJTU B3 · R2.5 | Offline_TrendKernel | 0,7284 | 0,6012 |

<!-- ncm-liu-reference:end -->

## Быстрый просмотр

В [ноутбуке](Notebooks/PIKAN_table_7_1.ipynb) видны разбиение по батареям, проверка итоговой таблицы и графики. Для запуска сверху вниз достаточно Python с pandas и matplotlib. Ноутбук использует сохранённые результаты экспериментов.

Для просмотра результатов и проверки опубликованных таблиц достаточно стандартной библиотеки Python.

```bash
python results_analysis_code/summarize.py --table final
python results_analysis_code/check_release.py
```

Команда `python results_analysis_code/plot_benchmark.py --readme` обновляет таблицы и графики по обоим тестам из опубликованных CSV. Нужны pandas и matplotlib.

Чтобы обновить снимок таблицы Liu в автономном ноутбуке и заново выполнить все ячейки, установите дополнительные зависимости и запустите команду из корня репозитория.

```bash
python -m pip install -e ".[plots,notebook]"
python results_analysis_code/refresh_notebook.py
python results_analysis_code/check_release.py
```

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
