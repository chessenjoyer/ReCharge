# Результаты ReCharge

[Ноутбук для чтения этих таблиц](../Notebooks/Compare_SoH.ipynb) позволяет выбрать протокол и группу, сравнить RMSE и MAPE и посмотреть веса моделей.

## Итоговые результаты

| Материал | Что внутри |
|---|---|
| [Полное обучение и сравнение смесей](full_suite/README.md) | Результаты на общих циклах, эффект подбора весов, различия online и offline. |
| [Восемь наборов Yohannes](yohannes_chemistries/README.md) | Три момента оценки, 80 исходных чекпойнтов и 8 новых обучений PI-EKAN. |
| [TabM и лучшие семейства](peng_tabm/README.md) | Проверка дополнительной нейросети в ансамбле на разбиениях Peng. |
| [Первый отчёт по online в Word](../benchmarks/reports/SoH_online_supervisor_2026-12-01.docx) | Предыдущий эксперимент с фиксированными моделями. |
| [Ансамбль ReCharge по Peng](architecture_search/peng_pipeline_online.csv) | 11 групп строгого online, лучшая одиночная модель, ансамбль и минимум таблицы 10. [Веса](architecture_search/peng_pipeline_online_weights.csv) |
| [Liu по 11 группам](full_refit/liu.csv) | RMSE и MAPE после полного переобучения и сравнение с минимумами статьи. |
| [Yohannes по режимам](full_refit/yohannes.csv) | Сравнение по 2C, 3C, R2.5 и всему тесту XJTU/NCM. |
| [Переобучение Transformer](full_refit/yohannes_training.csv) | Seed, лучшая эпоха и метрики трёх моделей. |

[Команды итогового прогона](../benchmarks/README.md)

## Отчёты и результаты экспериментов

| Материал | Что внутри |
|---|---|
| [Сравнение режимов и статей](../benchmarks/COMPARISONS.md) | 11 групп для фиксированного HistGB, Liu и Peng на общих циклах, сопоставление с Yohannes, Wang и PGKAN. |
| [Поиск архитектуры на XJTU B1–B6](../benchmarks/ARCHITECTURE_SEARCH.md#результаты-xjtu-b1b6) | Сравнение online и offline, аудит доступности признаков, PINN и TabPFN. |
| [Технический отчёт Word](neural_benchmark/ReCharge_SoH_Full_Report.docx) и [версия для GitHub](neural_benchmark/neural_benchmark_report.md) | Четыре датасета, формулы, таблицы, графики и эксперименты B1. |
| [Ревью методологии Word](neural_benchmark/ReCharge_PIKAN_Methodology_Review.docx) и [краткое ревью](neural_benchmark/methodology_review.md) | Тестовые батареи, схема валидации, доступная история, модели и веса ансамблей. |
| [Сводка исследования по 11 группам](neural_benchmark/same_features.csv) | Одна строка на группу для набора признаков статьи. Столбец `track` указывает доступную историю. |
| [Все кандидаты сводки](neural_benchmark/all_candidates.csv) | Конфигурации, из которых сформирована сводка. |
| [Переобучение с полной историей](full_history/README.md) | Три эксперимента на 11 группах, процентное изменение ошибок, seed и списки батарей по фолдам. |
| [Итоговая сводка с двумя порогами](history_guard/README.md) | Сравнение с минимумами статьи и предыдущими метриками ReCharge по всем группам. |
| [Ревью IAW-PI-EKAN и E-KAN](pi_ekan/README.md) | Сопоставление с архивом Yohannes на XJTU/NCM, метрики по каждому режиму, разбиение и физическая абляция. |
| [Сравнение с полной кривой B1](neural_benchmark/extended_inputs.csv) | Сводка с дополнительным вариантом, использующим исходные кривые заряда B1. |
| [График по 11 группам](../Figures/benchmark_all_datasets.png) | Ошибки относительно порогов авторов. |

## Как сформирована таблица Liu в README

В сводке допускается до пяти моделей на прогноз. Семь групп уже укладывались в этот бюджет. Для XJTU B2 и B5 компактные смеси приближают прогнозы крупного ансамбля на валидационных батареях. Для XJTU B4 и TJU B1 веса подобраны по ошибкам на этих батареях. Сохранены исходные тестовые строки и формула Liu. Проценты в README рассчитаны от опубликованных минимумов. [Компактные результаты](full_history/compact_five/comparison.csv) · [Правило подсчёта моделей](full_history/README.md#компактные-ансамбли)

## Эксперименты и настройки

| Эксперимент | Метрики | Настройки и пояснения |
|---|---|---|
| PIKAN с устойчивой функцией потерь на B1 | [Тест](neural_benchmark/b1_robust_loss/comparison.csv) · [валидация](neural_benchmark/b1_robust_loss/validation.csv) | [Выбранные параметры и веса](neural_benchmark/b1_robust_loss/selection.json) |
| Нейросети на полной кривой заряда B1 | [Тест](neural_benchmark/b1_charge_curves/comparison.csv) · [валидация](neural_benchmark/b1_charge_curves/validation.csv) | [Конфигурации](neural_benchmark/b1_charge_curves/selection.json) · [сопоставление циклов](neural_benchmark/b1_charge_curves/charge_alignment.csv.gz) |
| Калибровка на TJU, MIT и HUST | [Тест](neural_benchmark/other_datasets/comparison.csv) | [Зафиксированные конфигурации по группам](neural_benchmark/other_datasets/) |
| Перенос обучения и поправки на XJTU | [Метрики](xjtu/comparison.csv) · [сводка по батчам](xjtu/article_overview_by_batch.csv) | [Отчёт](xjtu/xjtu_transfer_report.md) · [конфигурации](xjtu/protocol/) · [график](../Figures/xjtu_article_overview.png) |
| Предыдущий раунд и проверка валидации | [Тест](comparison.csv) · [валидационные протоколы](validation_protocols.csv) | [Отчёт по разбиениям](validation_upgrade_report.md) · [отчёт по таблице 7.1](benchmark_table71.md) |

## Как читать метрики

- `author_rmse` и `author_mape` рассчитаны на сопоставленных циклах по авторскому коду. Его MAPE делится на прогноз. RMSE выражена в процентных пунктах SoH, MAPE — в процентах.
- `full_rmse` и `full_mape` рассчитаны на всех наблюдаемых тестовых циклах с положительной меткой. Ошибки усредняются по батареям, MAPE делится на фактический SoH.
- `both_below` проверяет строгий выигрыш обеих ошибок по сравнению с опубликованными порогами. В сводку попадает вариант с наименьшим худшим отношением двух ошибок к порогам по результатам уже выполненных тестов.
- `locked_sha256` связывает измеренные метрики с `selection.json`. При сравнении содержимого используйте хеш файла, сохранённого в репозитории.
