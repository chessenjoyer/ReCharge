# Код моделей SoH

| Папка или файл | С чего начать |
|---|---|
| [constants.py](constants.py) | Пути, разбиения, seed и настройки экспериментов. |
| [peng/data.py](peng/data.py) | Чтение батарей по протоколу Peng, целевая ёмкость и online-признаки. |
| [peng/selection.py](peng/selection.py) | Подбор кандидатов на валидационных батареях. |
| [release/refit.py](release/refit.py) | Полное переобучение итоговых моделей и проверка метрик. |
| [release/refit_liu.py](release/refit_liu.py) | Конфигурации 11 групп Liu, признаки, ансамбли и оценка. |
| [liu/pikan_full_history_profiles.py](liu/pikan_full_history_profiles.py) | Профильные признаки, Ridge со сплайнами, KNN и деревья. |
| [xjtu/xjtu_rw_filter_blend_audit.py](xjtu/xjtu_rw_filter_blend_audit.py) | Нейросетевой фильтр на основе прогнозов CatBoost. |
| [yohannes/xjtu_ncm_regimes.py](yohannes/xjtu_ncm_regimes.py) | Обучение табличных моделей и выбор весов по режимам зарядки. |
| [yohannes/xjtu_physics_matched.py](yohannes/xjtu_physics_matched.py) | Окна Transformer, функция потерь и обучение. |

Команды [benchmarks](../benchmarks/README.md) вызывают библиотечный код. [Отдельные исследовательские прогоны](../experiments/soh/README.md) запускаются напрямую как модули. Зафиксированные рецепты итоговых моделей хранятся вместе с результатами. [Liu](../processed_results/final_replay/refit_protocol.json) · [Yohannes](../processed_results/pi_ekan/ncm_compact_selection.json)
