# ReCharge · оценка SoH литий-ионных батарей

ReCharge оценивает состояние батареи в текущем цикле по характеристикам заряда. Здесь собраны модели PIKAN, ансамбли и сравнение с таблицей 7.1 статьи Liu и соавторов на **11 группах XJTU, TJU, MIT и HUST**.

[Отчёт Word](processed_results/neural_benchmark/ReCharge_SoH_Full_Report.docx) · [Ревью методологии](processed_results/neural_benchmark/ReCharge_PIKAN_Methodology_Review.docx) · [Каталог результатов](processed_results/README.md) · [Воспроизведение](experiments/soh/README.md)

## Итог сравнения

| Набор | Группы с обеими ошибками ниже авторских минимумов | Что получилось |
|---|---:|---|
| XJTU | **6 из 6** | В B1 PIKAN со сглаженной относительной потерей дал 0,3333 п.п. RMSE и 0,2967% MAPE. |
| TJU | **2 из 3** | Ниже порогов группы NCA и NCM. У смешанной группы B3 обе ошибки выше. |
| MIT | **1 из 1** | Ансамбль дал 0,1576 п.п. RMSE и 0,1263% MAPE. |
| HUST | **0 из 1** | Калибровка снизила обе ошибки ансамбля. Авторские минимумы остались ниже. |

Сводка **9 из 11** показывает лучшие полученные строки на повторно использовавшемся публичном тесте. Пять строк используют полную историю сигналов. В отдельном прогоне XJTU с данными до текущего цикла включительно обе ошибки ниже порогов у B2 и B5. [Модели, веса и разбиения](processed_results/neural_benchmark/methodology_review.md)

![RMSE и MAPE в долях от минимальных ошибок авторов по 11 группам. Ромб показывает отдельный эксперимент B1 на полной кривой заряда.](Figures/benchmark_all_datasets.png)

Полная кривая заряда — отдельный эксперимент на тех же тестовых циклах B1. `ChargeAttention` дал **0,0817 п.п. RMSE и 0,0614% MAPE** при доступе к кривой тока и напряжения. [Результаты B1](processed_results/neural_benchmark/b1_charge_curves/comparison.csv)

## Быстрый просмотр

Таблица читается из опубликованных CSV. Обучение, скачивание датасетов и установка PyTorch для этой команды не нужны.

```bash
python results_analysis_code/summarize.py --table article
```

Для стандартных метрик по всем доступным тестовым циклам используйте `--table all-cycles`. [Сопоставленные строки статьи](processed_results/neural_benchmark/same_features.csv) · [Описание метрик](processed_results/README.md#как-читать-метрики)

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
