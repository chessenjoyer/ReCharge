# Подготовка данных

Запустите `python dataloader/prepare_sources.py` из корня после установки проекта.
Загрузчик фиксирует коммит репозитория Liu et al., сохраняет данные и авторские
файлы в `artifacts/article_sources/`. У трёх семейств базовых моделей
загрузчик использует общую функцию `profiles()` в
[experiments/soh/pikan_causal_blend_search.py](../experiments/soh/pikan_causal_blend_search.py).
