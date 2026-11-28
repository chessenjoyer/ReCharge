# Подготовка данных

Запустите команду из корня после установки проекта.

```bash
python dataloader/prepare_sources.py
python experiments/soh/pikan_table71.py
```

Первая команда сохраняет данные и исходники из зафиксированного коммита репозитория Liu et al. в `artifacts/article_sources/`. Вторая строит таблицу соответствия батарей и циклов в `artifacts/pikan_table71/` на CPU. Если в рабочей копии есть архивные прогнозы XJTU B1, команда дополнительно сверяет их с восстановленными строками.

[Разбиение батарей](../processed_results/full_history/folds.json) · [Режимы подготовки признаков](../experiments/soh/README.md).
