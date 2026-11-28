# ReCharge · оценка SoH литий-ионных батарей

ReCharge оценивает состояние батареи в текущем цикле по характеристикам заряда. Здесь собраны модели PIKAN, ансамбли и сравнение с таблицей 7.1 статьи Liu и соавторов на **11 группах XJTU, TJU, MIT и HUST**.

[Ноутбук сравнения](Notebooks/PIKAN_table_7_1.ipynb) · [Отчёт Word](processed_results/neural_benchmark/ReCharge_SoH_Full_Report.docx) · [Ревью методологии](processed_results/neural_benchmark/ReCharge_PIKAN_Methodology_Review.docx) · [Каталог результатов](processed_results/README.md) · [Воспроизведение](experiments/soh/README.md)

## Оценка SoH по данным, доступным на момент расчёта

В отдельном прогоне XJTU использовались данные только до текущего цикла включительно. Обе ошибки ниже минимумов статьи в **2 из 6 батчей, B2 и B5**. Эти тестовые батареи уже использовались в предыдущих экспериментах. [Метрики по каждому батчу](processed_results/xjtu/xjtu_transfer_report.md#только-текущие-и-предыдущие-циклы)

## Сравнение с таблицей 7.1

Ошибки ReCharge рассчитаны на сопоставленных тестовых циклах по методике авторов. Формат чисел в таблице — **RMSE в п.п. SoH / MAPE в %**. Минимумы таблицы 7.1 взяты по каждой метрике отдельно и могут принадлежать разным моделям. [Таблица авторов](https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets)

<!-- benchmark-table:start -->

| Группа | ReCharge | PIKAN из статьи | Минимумы статьи | Обе ошибки ниже минимумов |
|---|---:|---:|---:|:---:|
| XJTU B1 | 0,3333 / 0,2967 | 0,40 / 0,31 | 0,39 / 0,31 | Да |
| XJTU B2 | 0,6850 / 0,5910 | 0,96 / 0,89 | 0,93 / 0,85 | Да |
| XJTU B3 | 0,7554 / 0,6420 | 0,82 / 0,67 | 0,80 / 0,66 | Да |
| XJTU B4 | 0,4118 / 0,3886 | 0,70 / 0,57 | 0,59 / 0,50 | Да |
| XJTU B5 | 0,3408 / 0,2855 | 1,02 / 0,85 | 0,93 / 0,77 | Да |
| XJTU B6 | 0,5059 / 0,3343 | 0,68 / 0,45 | 0,66 / 0,43 | Да |
| TJU B1 | 0,6161 / 0,6340 | 0,97 / 0,88 | 0,97 / 0,88 | Да |
| TJU B2 | 0,3667 / 0,4117 | 1,20 / 1,18 | 1,20 / 1,18 | Да |
| TJU B3 | 0,8216 / 0,9449 | 0,51 / 0,54 | 0,51 / 0,54 | Нет |
| MIT | 0,1576 / 0,1263 | 0,69 / 0,60 | 0,67 / 0,59 | Да |
| HUST | 1,5060 / 1,1498 | 0,66 / 0,57 | 0,66 / 0,57 | Нет |

<!-- benchmark-table:end -->

В сводке обе ошибки ниже минимумов в **9 из 11 групп**. В TJU B3 и HUST обе ошибки выше. Конфигурации для этой таблицы отобраны по результатам на повторно использовавшемся публичном тесте.

Авторы PIKAN нормируют признаки по полной записи каждой батареи. В сводке ReCharge полная история используется в XJTU B1, B3, B4, B5 и B6. Доступная история и конфигурация для каждой группы указаны в ревью. [Загрузчик PIKAN](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/dataloader/dataloader.py#L44-L65) · [Состав моделей и разбиения](processed_results/neural_benchmark/methodology_review.md)

### Графики ошибок

![RMSE по 11 группам. ReCharge показывает меньшую ошибку в девяти группах. В TJU B3 и HUST минимум статьи ниже.](Figures/readme_rmse.png)

![MAPE по 11 группам. ReCharge показывает меньшую ошибку в девяти группах. В TJU B3 и HUST минимум статьи ниже.](Figures/readme_mape.png)

В отдельном эксперименте XJTU B1 модель `ChargeAttention` получила **0,0817 п.п. RMSE и 0,0614% MAPE** при доступе к полной кривой тока и напряжения. [Результаты на полной кривой заряда](processed_results/neural_benchmark/b1_charge_curves/comparison.csv)

## Быстрый просмотр

В [ноутбуке](Notebooks/PIKAN_table_7_1.ipynb) видны разбиение по батареям, расчёт итоговой таблицы и графики. Для запуска сверху вниз достаточно Python с pandas и matplotlib. Ноутбук использует сохранённые результаты экспериментов.

Таблица читается из опубликованных CSV. Обучение, скачивание датасетов и установка PyTorch для этой команды не нужны.

```bash
python results_analysis_code/summarize.py --table article
```

Для стандартных метрик по всем доступным тестовым циклам используйте `--table all-cycles`. [Сопоставленные строки статьи](processed_results/neural_benchmark/same_features.csv) · [Описание метрик](processed_results/README.md#как-читать-метрики)

Команда `python results_analysis_code/plot_benchmark.py --readme` обновляет таблицу и графики из опубликованных CSV. Нужны pandas и matplotlib.

## Где что лежит

| Каталог | Содержание |
|---|---|
| [`processed_results/`](processed_results/) | Отчёты, метрики и зафиксированные настройки. |
| [`experiments/soh/`](experiments/soh/) | Обучение PIKAN, подбор ансамблей, калибровка и эксперименты с полной кривой заряда. |
| [`Data/`](Data/) и [`dataloader/`](dataloader/) | Источники наборов и подготовка данных. |
| [`Model/`](Model/) | Общие модели, функции метрик и подключение PIKAN. |
| [`results_analysis_code/`](results_analysis_code/) и [`Figures/`](Figures/) | Просмотр сохранённых результатов и графики. |

## Источник сравнения

Lei Liu et al. *Physics-informed and interpretable state of health estimation framework for lithium-ion batteries*. Journal of Energy Storage, 2026. [Статья](https://doi.org/10.1016/j.est.2026.120860) · [Архивный код авторов](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee)
