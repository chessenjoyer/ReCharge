# Как работать с ReCharge

Начните с [установки и подготовки данных](README.md#воспроизведение). Все команды ниже выполняются из корня репозитория.

| Задача | Команда | Что получите |
|---|---|---|
| Посмотреть результаты без обучения | `python -m benchmarks.summary --table final` | Сравнение с таблицей 7.1 Liu по 11 группам. Для Peng откройте [готовые таблицы](README.md#recharge-и-результаты-статей). |
| Проверить сохранённые результаты | `python -m benchmarks.check_release` | Сверка разбиений, таблиц и снимка ноутбука. |
| Посмотреть этапы полного запуска | `python -m benchmarks.full_run --workspace . --output artifacts/full_run --list` | Последовательность команд и фактические пути к данным. |
| Запустить основной пайплайн | `python -m benchmarks.full_run --workspace . --output artifacts/full_run --device cuda` | Обучение, оценка, таблицы и логи отдельных этапов. Требуются локальные данные и веса авторов. |
| Переобучить зафиксированные модели Liu и Yohannes | `python -m benchmarks.refit --output artifacts/full_refit` | Повторный расчёт для выбранных рецептов. [Требования к артефактам](benchmarks/README.md#полное-переобучение) |

## Откуда начать читать

1. В [Notebooks](Notebooks/README.md) выберите статью или откройте общий ноутбук сравнения.
2. Посмотрите, какие батареи и циклы попадают в выборку. Источники описаны в [Data](Data/README.md), код Peng — в [soh/peng/data.py](soh/peng/data.py).
3. Перейдите из каталога ноутбуков к обучению выбранной модели. Для общего запуска [stages.py](benchmarks/stages.py) задаёт порядок команд, [full_run.py](benchmarks/full_run.py) запускает их и записывает журналы.
4. Сверьте тестовую метрику с [таблицей сравнения](README.md#recharge-и-результаты-статей). Для каждой строки указаны режим и модель автора.

## Структура репозитория

| Каталог | Назначение |
|---|---|
| `benchmarks/` | Команды обучения, оценки и проверки. Главная точка входа — `full_run.py`. |
| `soh/` | Переиспользуемые загрузчики, признаки, модели и метрики. Подкаталоги `liu`, `peng`, `xjtu`, `yohannes` содержат реализации исследовательских методов, `release` — воспроизведение опубликованных результатов. |
| `Model/recharge_baseline/`, `dataloader/` | Исходные бейзлайны и подготовка авторских источников. |
| `results_analysis_code/` | Генераторы таблиц, графиков и отчёта. |
| `tests/` | Проверки разбиений, преобразований и воспроизводимости. |
| `processed_results/`, `Notebooks/` | Сохранённые результаты и ноутбуки для обучения и сравнения. |

[Указатель всех Python-файлов по каталогам](PYTHON_FILES.md)

## В каком порядке читать код

| Файл | Что делает |
|---|---|
| [benchmarks/full_run.py](benchmarks/full_run.py) | Выбирает этапы из [stages.py](benchmarks/stages.py), запускает команды и сохраняет журналы. |
| [soh/peng/data.py](soh/peng/data.py) | Читает батареи Peng, разделяет их по протоколу статьи, строит признаки с нормировкой по обучающим ячейкам. |
| [benchmarks/peng_online_neural_blends.py](benchmarks/peng_online_neural_blends.py) | На прогнозах отложенных ячеек выбирает ансамбль, фиксирует веса и оценивает на тесте. |
| [soh/architecture_search.py](soh/architecture_search.py) | В функции `summarize` считает RMSE и MAPE сначала для каждой батареи, затем усредняет по батареям. |
| [results_analysis_code/article_tables.py](results_analysis_code/article_tables.py) | Собирает сопоставимые строки ReCharge и авторских моделей для README и отчёта. |
| [results_analysis_code/supervisor_report.py](results_analysis_code/supervisor_report.py) | Формирует Word-отчёт из сохранённых результатов. |

## Отдельные эксперименты

Основной запуск обходится без 44 прежних файлов-переадресаций из `experiments/soh`. Код исследований остаётся в пакетах `soh.liu`, `soh.xjtu` и `soh.yohannes`. Для воспроизведения конкретной работы откройте [каталог с командами и порядком стадий](experiments/soh/README.md).

Для проверки гипотезы Ridge с поправкой бустинга на пяти группах Peng выполните `python -m benchmarks.peng_ridge_residual --artifacts artifacts --output artifacts/ridge_residual`. Нужны [данные и кэш предыдущих прогонов Peng](processed_results/peng_validation_challenger/README.md). В `weights.json` сохраняется вес поправки с валидации, в `summary.csv` — медианные тестовые ошибки пяти запусков.
На пяти проверенных группах поправка снизила RMSE и MAPE относительно чистого Ridge. На XJTU-3C и TJU-1 она также опередила самостоятельный бустинг. Основной ансамбль ReCharge сохранил преимущество перед Ridge с поправкой во всех пяти группах. [Тестовые метрики](processed_results/peng_ridge_residual/summary.csv) · [Веса поправки](processed_results/peng_ridge_residual/weights.json)
