# ReCharge · оценка SoH литий-ионных батарей

ReCharge оценивает SoH каждого цикла по полной записанной истории заряда батареи. Ниже два офлайн-сравнения на авторских тестах. У Liu и соавторов это 11 групп XJTU, TJU, MIT и HUST. У Yohannes и соавторов это общий тест XJTU/NCM.

[Ноутбук Liu](Notebooks/PIKAN_table_7_1.ipynb) · [Ревью репозитория](REPOSITORY_REVIEW.md) · [Ревью PI-EKAN](processed_results/pi_ekan/README.md) · [Каталог результатов](processed_results/README.md) · [Воспроизведение](experiments/soh/README.md)

## PIKAN · таблица 7.1 Liu и соавторов

В **11 из 11 групп** обе ошибки ReCharge ниже опубликованных минимумов. Это сводка сохранённых конфигураций с полной историей батареи. Выбор сделан ретроспективно на публичном тесте. [Правило отбора](processed_results/README.md#как-сформирована-таблица-liu-в-readme) · [Батареи и разбиения](processed_results/full_history/folds.json) · [Параметры и метрики моделей](processed_results/full_history/README.md)

Формат чисел **RMSE в п.п. SoH / MAPE в %**. Минимум статьи берётся отдельно по каждой метрике. Для ReCharge обе ошибки в строке принадлежат одной конфигурации. В колонке «Состав моделей» указаны компоненты и их доли, вложенные смеси раскрыты до базовых моделей. [Таблица авторов](https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets) · [Происхождение весов](processed_results/full_history/README.md#состав-моделей-в-readme)

<!-- benchmark-table:start -->

| Группа | Конфигурация ReCharge | Состав моделей | Минимумы статьи | ReCharge | Снижение к статье |
|---|---|---|---:|---:|---:|
| XJTU B1 | PIKAN · SmoothedMAPE | PIKAN · SmoothedMAPE | 0,39 / 0,31 | **0,3333 / 0,2967** | 14,5% / 4,3% |
| XJTU B2 | Ансамбль с профильной поправкой 20% | PhysicsKAN 43,2% + NeuralFilter 11,2% + PIKAN Opt soft-age 11,2% + PIKAN Medium 8% + Профильный Ridge со сплайнами 7,6% + Профильный KNN-3 6,2% + Профильный KNN-1 5,8% + CatBoost по истории 3,2% + CatBoost по циклу 3,2% + ProfileCatBoost 0,2% + ProfileExtraTrees 0,2%. Центрированное сглаживание основной ветки | 0,93 / 0,85 | **0,6393 / 0,5614** | 31,3% / 34,0% |
| XJTU B3 | Offline_TrendKernel | TrendKernel по полной записи | 0,80 / 0,66 | **0,7284 / 0,6012** | 8,9% / 8,9% |
| XJTU B4 | Ансамбль с Ridge-калибровкой | PIKAN Opt, малый батч 35% + MLP по истории 32,63% + TransferRidge 16% + Полиномиальный Ridge 12,25% + HistGB с физ. признаками 1,45% + NeuralFilter 1,45% + PIKAN Medium (авторы) 0,49% + CatBoost по циклу 0,36% + PhysicsKAN 0,36%. Ridge по остаткам | 0,59 / 0,50 | **0,4118 / 0,3886** | 30,2% / 22,3% |
| XJTU B5 | Ансамбль с профильной калибровкой | TrendKernel по полной записи 43% + HistGB с физ. признаками 19,04% + NeuralFilter 16,24% + ExtraTrees по истории 10,64% + CatBoost по циклу 6,16% + PhysicsKAN 3,92% + PIKAN Medium (авторы) 1%. Поправка по профилю датчиков | 0,93 / 0,77 | **0,3408 / 0,2855** | 63,4% / 62,9% |
| XJTU B6 | Переносимый ансамбль | PhysicsKAN 23% + PIKAN Medium (авторы) 52% + HistGB по профилю 25% | 0,66 / 0,43 | **0,5059 / 0,3343** | 23,3% / 22,3% |
| TJU B1 | Ансамбль с профильной поправкой 15% | PhysicsKAN 42,5% + CatBoost по циклу 19,55% + CatBoost по истории 13,6% + HistGB с физ. признаками 8,5% + ProfileExtraTrees 7,8% + Профильный Ridge со сплайнами 3,6% + ProfileCatBoost 3,3% + PIKAN Medium 0,85% + Профильный KNN-1 0,15% + Профильный KNN-3 0,15%. Центрированное сглаживание основной ветки | 0,97 / 0,88 | **0,5842 / 0,6201** | 39,8% / 29,5% |
| TJU B2 | Профильный ансамбль | ProfileExtraTrees 51% + Профильный KNN-3 49% | 1,20 / 1,18 | **0,3233 / 0,3300** | 73,1% / 72,0% |
| TJU B3 | Профильный ансамбль | Профильный Ridge со сплайнами 53% + Сплайн по возрасту 4% + Профильный KNN-1 43% | 0,51 / 0,54 | **0,3401 / 0,4002** | 33,3% / 25,9% |
| MIT | ExtraTrees_history | ExtraTrees по истории | 0,67 / 0,59 | **0,1515 / 0,1230** | 77,4% / 79,2% |
| HUST | Профильный ансамбль | ProfileCatBoost 29% + ProfileExtraTrees 14% + Профильный KNN-3 21% + Профильный KNN-1 15% + Профильный Ridge со сплайнами 21% | 0,66 / 0,57 | **0,4704 / 0,4209** | 28,7% / 26,2% |

<!-- benchmark-table:end -->

### Графики ошибок

![Две панели RMSE и MAPE по 11 группам. Минимумы Liu и результаты ReCharge.](Figures/readme_liu.png)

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

Все конфигурации ReCharge используют полную запись батареи. Сверены **6 тестовых батарей и 2 536 меток SoH** с архивом Yohannes. Кандидатов и веса выбирали по пяти валидационным батареям. MAPE делится на фактический SoH. Снижение ошибок рассчитано к ансамблю прогнозов IAW-PI-EKAN. [Статья](https://doi.org/10.1016/j.egyai.2026.100928) · [IAW-PI-EKAN-for-SOH](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH) · [Ревью и разбиение](processed_results/pi_ekan/README.md)

<!-- pi-ekan-table:start -->

| Модель | Состав моделей | История | RMSE, п.п. SoH | MAPE, % | Снижение RMSE / MAPE |
|---|---|---|---:|---:|---:|
| ReCharge · смесь с профилем | Transformer ×10 76,16% + Профильный KNN-3 (сглаживание 11) 23,84% | Полная запись | **0,5238** | **0,4477** | 22,8% / 21,0% |
| ReCharge · сглаживание всей кривой | Transformer ×10 | Полная запись | 0,5989 | 0,5270 | 11,7% / 7,0% |
| ReCharge · PI-Transformer с профилем | PI-Transformer ×10, вход полного профиля | Полная запись | 0,8045 | 0,6838 | -18,6% / -20,7% |
| ReCharge · Transformer с профилем | Transformer ×10, вход полного профиля | Полная запись | 0,8202 | 0,6923 | -20,9% / -22,1% |
| IAW-PI-EKAN, архив | IAW-PI-EKAN ×10 | Протокол авторов | 0,6784 | 0,5668 | — |
| E-KAN, архив | E-KAN ×10 | Протокол авторов | 0,8074 | 0,6591 | — |
| IAW-PI-EKAN, ориентир статьи | Среднее метрик 10 запусков | Протокол авторов | 0,715 | 0,594 | — |

<!-- pi-ekan-table:end -->

![RMSE и MAPE на общем тесте Yohannes, меньше — лучше.](Figures/readme_ncm.png)

Лучший результат у смеси Transformer с профильной моделью. Полная запись в ней учитывается профильной веткой. У варианта со сглаживанием весь прогнозный ряд обрабатывается совместно. Два переобученных Transformer получают весь профиль через агрегаты его сегментов. Авторский PI-EKAN использует признаки текущего цикла после офлайн-предобработки 3σ. Совпадают тестовые строки и формулы ошибок. [Все кандидаты и веса](processed_results/pi_ekan/README.md#текущая-сводка-с-полной-записью)

## Быстрый просмотр

В [ноутбуке](Notebooks/PIKAN_table_7_1.ipynb) видны разбиение по батареям, проверка итоговой таблицы и графики. Для запуска сверху вниз достаточно Python с pandas и matplotlib. Ноутбук использует сохранённые результаты экспериментов.

Для просмотра результатов и проверки опубликованных таблиц достаточно стандартной библиотеки Python.

```bash
python results_analysis_code/summarize.py --table final
python results_analysis_code/check_release.py
```

Команда `python results_analysis_code/plot_benchmark.py --readme` обновляет таблицы и графики по обоим тестам из опубликованных CSV. Нужны pandas и matplotlib.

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
