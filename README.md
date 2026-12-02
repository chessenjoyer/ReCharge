# ReCharge · оценка состояния аккумулятора по зарядке

ReCharge оценивает SoH по признакам заряда аккумуляторной ячейки. Для большинства наборов эталон — разрядная ёмкость, делённая на номинальную. В наборе Stanford используется опубликованная авторами нормированная кривая, построенная по диагностическим измерениям.

## Гайд по репозиторию

| Что хочется сделать | С чего начать |
|---|---|
| Посмотреть, где ReCharge точнее авторов | Откройте [RMSE, MAPE и составы ансамблей](#метрики-и-ансамбли-по-датасетам). Ниже указано, [какие измерения доступны до и после заряда](#когда-можно-оценить-soh-в-режиме-online). |
| Подготовиться к обсуждению с научным руководителем | В [Word-отчёте по Peng](benchmarks/reports/Peng_online_physics.docx) собраны результаты по 11 группам. В [разборе эксперимента](processed_results/peng_physics_final/README.md) есть уравнения, график и проверка вклада каждого физического ограничения. |
| Разобрать пример в ноутбуке | [Peng на XJTU-2C](Notebooks/Peng_Ridge_boosting.ipynb) показывает исходные строки, обучение Ridge и проверку поправки бустингом. [Каталог ноутбуков](Notebooks/README.md) описывает, какие из них читают готовые прогнозы, а какие обучают модели. |
| Проверить цифры или повторить обучение | Начните с [команд проверки](#воспроизведение). Для переобучения используйте [перечень данных и команды запуска](benchmarks/README.md). Папка `processed_results/` хранит опубликованные результаты, `artifacts/` используется для локальных данных, прогнозов и новых запусков. |

**Как читать код на примере протокола Bo Peng (GBDT и TabPFN)**

1. Начните с `read_cells` и `targets`. Первая функция читает зарядные признаки и сохраняет номера пригодных строк. Вторая отдельно читает разрядную ёмкость и рассчитывает эталонный SoH. [Загрузчик данных](soh/peng/data.py)
2. Откройте `select` и `score_group`. Здесь видно, как выбирают модель и веса по отложенным обучающим ячейкам и затем применяют их к тестовым батареям. [Выбор и оценка моделей](benchmarks/peng_refinement.py) · [Нейросеть с накоплением износа](soh/peng/neural_exposure.py)
3. Проследите, как итоговый прогноз меняется после фильтра и как он попадает в отчёт. `states` обновляет два состояния батареи, `summarize` считает ошибки по ячейкам. В итоговом CSV строки `base` и `selected` показывают результат до и после решения о фильтрации. [Фильтр](soh/peng/damage_filter.py) · [Метрики](soh/metrics.py) · [Итоговый CSV](processed_results/peng_damage_filter/by_group.csv)

[Путеводитель по каталогам и экспериментам](GUIDE.md) · [Назначение каждого Python-файла](PYTHON_FILES.md) · [Условия сравнения со статьями](BENCHMARKS.md)

## ReCharge и результаты статей

В таблицах приведены тестовые ошибки итоговых моделей. Каждая группа батарей имеет одинаковый вес в среднем. RMSE измеряется в процентных пунктах SoH, MAPE — в процентах. **Жирным** выделена меньшая ошибка в паре. Последний столбец показывает, в скольких группах ReCharge улучшил обе метрики одновременно.

Фамилия в строке обозначает исследование, по которому выбраны тестовые батареи и модель сравнения. Wang в таблицах метрик — **Fujin Wang, PINN4SOH (2024)**. Идею штрафа для GRU предложили **Pengxiang Wang и соавторы, SC-PINN (2026)**. [Полные названия работ и DOI](#публикации)

<!-- article-comparison:start -->

### Online

Скейлер использует статистику обучающих батарей. Для каждого прогноза доступна история ячейки к моменту оценки. Состав и веса ансамбля выбирались на валидации.

| Исследование и модель авторов | Ориентир RMSE / MAPE | ReCharge RMSE / MAPE | Обе ошибки ниже |
|---|---:|---:|---:|
| Peng · GBDT / TabPFN | 0,866 / 0,753 | **0,823** / **0,735** | 6/11 |
| Liu · PIKAN | 0,895 / 0,788 | **0,809** / **0,731** | 6/11 |
| Wang · PINN4SOH | 1,119 / 0,981 | **0,809** / **0,731** | 7/11 |
| Zhao · PGKAN | 0,976 / 0,841 | **0,951** / **0,819** | 2/4 |
| Yohannes · IAW-PI-EKAN, до заряда | 1,266 / 0,840 | **0,910** / **0,660** | 5/8 |
| Yohannes · IAW-PI-EKAN, после заряда | 1,258 / 0,817 | **0,855** / **0,611** | 5/8 |

В таблице 10 Peng опубликована RMSE (в среднем 0,867 п.п.). Пара RMSE / MAPE в строке Peng получена при повторе авторских моделей. Тест Peng охватывает 68 119 циклов. Число общих циклов в парных сравнениях с Liu и Wang — 66 751. Публичный тест изучался в ходе разработки.

У Yohannes обе строки оценивают SoH текущего цикла. **До заряда** доступны семь признаков последней завершённой зарядки и история до неё. **После заряда** доступны также признаки текущей зарядки. В семи наборах авторы определили границы участка по количеству А·ч, накопленных к концу этой зарядной сессии. [Как построены входы и метки](processed_results/yohannes_chemistries/README.md#когда-можно-дать-прогноз)

### Offline

Ретроспективная оценка допускает использование полной записи тестовой батареи. Для Liu ориентиром служит лучший опубликованный результат отдельно по группе и метрике.

| Исследование и модель авторов | Ориентир RMSE / MAPE | ReCharge RMSE / MAPE | Обе ошибки ниже |
|---|---:|---:|---:|
| Lei Liu · PIKAN, минимумы таблицы 7.1 | 0,755 / 0,662 | **0,433** / **0,391** | 11/11 |
| Wang · PINN4SOH | 1,111 / 0,958 | **0,448** / **0,401** | 11/11 |
| Yohannes · ансамбль из 10 IAW-PI-EKAN | **0,477** / **0,422** | 0,541 / 0,491 | 3/8 |

## Метрики и ансамбли по датасетам

### Bo Peng · Deployable Self-Referenced Features · online

Ошибки посчитаны на одних и тех же тестовых ячейках для каждой пары. RMSE указана в п.п. SoH, MAPE — в процентах. Для Peng сначала усредняем ошибки батарей внутри группы, затем берём медиану пяти запусков. Последняя строка даёт всем группам равный вес.

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU-2C | GBDT history | **0,8345** | 0,9971 | **0,6437** | 0,8466 | `tabpfn_history` 49,34% + `tabpfn_raw` 21,45% + `pi_rbf_trend` 15,27% + `catboost_d6` 11,66% + `histgb_l31` 2,28%<br>поправка `age`, вес 0.1; фильтр износа и восстановления (kD / kR / ρ = 0.05 / 0.9 / 0.9) |
| XJTU-3C | TabPFN raw | **0,7793** | 0,8527 | **0,6589** | 0,6646 | `tabpfn_history` 39,88% + `wang_60x3_data` 21,61% + `histgb_l7` 20,39% + `tabpfn_raw` 13,84% + `rbf_trend` 4,28% |
| XJTU-R2.5 | GBDT raw | 0,8470 | **0,8052** | 0,6899 | **0,6591** | `transformer` 46,15% + `tabm_history` 24,55% + `spline_trend` 15,63% + `tabpfn_history` 13,67% |
| XJTU-R3 | GBDT srl | 1,1586 | **1,0410** | 1,0276 | **0,9489** | `tabpfn_history` 41,28% + `tabm_history` 28,26% + `rbf_raw` 18,96% + `tabpfn_raw` 11,51%<br>Холт, span 3 |
| XJTU-RW | TabPFN raw | **0,6016** | 0,7165 | **0,5277** | 0,6643 | `tabm_raw` 32,63% + `ridge_0.1` 25,6% + `tabpfn_history` 21,44% + `rbf_raw` 20,33%<br>EMA с поправкой на запаздывание, span 4 |
| XJTU-satellite | TabPFN history | 0,9255 | **0,7257** | 0,7887 | **0,6100** | `additive_charge_gp` 50% + `tabpfn_raw` 17,93% + `tabm_raw` 16,7% + `histgb_l7` 15,37%<br>Холт, span 8 |
| TJU-1 | TabPFN raw | **0,6465** | 0,6781 | **0,6191** | 0,6791 | `tabpfn_raw` 33,25% + `histgb_l31` 24,21% + `spline_trend` 15,42% + `catboost_d6` 14,88% + `tabpfn_history` 12,24% |
| TJU-2 | TabPFN srl | 0,3601 | **0,3270** | 0,3894 | **0,3451** | `pi_rbf_trend` 35,77% + `histgb_l7` 30,14% + `tabpfn_history` 19,17% + `tabm_history` 14,93%<br>Холт, span 3 |
| TJU-3 | GBDT raw | 1,1101 | **1,0982** | **1,2841** | 1,2901 | `gru` 31,73% + `tabpfn_history` 26,55% + `tabpfn_raw` 15,97% + `kan` 13,62% + `transformer` 12,13%<br>EMA с поправкой на запаздывание, span 12 |
| HUST | GBDT history | 2,0878 | **1,6433** | 1,5381 | **1,2624** | `tabm_history` 53,49% + `tabpfn_raw` 16,25% + `spline_trend` 15,54% + `tabpfn_history` 14,73%<br>Холт, span 8; фильтр износа и восстановления (kD / kR / ρ = 0.05 / 0.9 / 0.9) |
| MIT | TabPFN history | 0,1776 | **0,1714** | 0,1147 | **0,1114** | `tabpfn_raw` 58,87% + `tabpfn_history` 32,65% + `spline_trend` 6,17% + `gru` 2,26% + `histgb_trend` 0,05%<br>EMA с поправкой на запаздывание, span 4, только нисходящий дрейф |
| **Среднее по группам** | — | 0,8662 | **0,8233** | 0,7529 | **0,7347** | — |

В последнем столбце указаны веса базовых моделей до обработки прогноза. У TabM показан общий вес двух голов. Возрастная поправка подмешивает медианную кривую обучающих батарей того же возраста. [Веса моделей](processed_results/peng_physics_final/plans.json) · [Итоговые метрики](processed_results/peng_damage_filter/by_group.csv)

### Когда можно оценить SoH в режиме online

| Протокол ReCharge | Датасеты | До начала зарядки текущего цикла | С данными зарядки текущего цикла |
|---|---|---|---|
| Bo Peng · Deployable Self-Referenced Features | XJTU (6 режимов), TJU (3), HUST, MIT | Не оценивали | 16 признаков зарядного участка текущего цикла и доступная история. |
| Lei Liu · PIKAN и Fujin Wang · PINN4SOH | XJTU B1–B6, TJU B1–B3, HUST, MIT | Не оценивали | Признаки по текущий цикл включительно. Сравнение на пересечении с тестовыми строками каждого автора. В отдельной сверке с архивом Liu доступен тот же момент оценки. |
| Hongwei Zhao · PGKAN | XJTU, TJU, MIT, HUST | Не оценивали | Текущие зарядные признаки и история той же батареи на разбиении Zhao. |
| Zekariyas Yohannes · IAW-PI-EKAN | 8 наборов в таблице ниже | Признаки предыдущей завершённой зарядки и доступная история. Первая оценка относится ко второй записи. | Признаки текущей завершённой зарядки. Оцениваются все записи, включая первую. |

**Yohannes на восьми наборах.** В каждой ячейке указаны RMSE в п.п. SoH / MAPE в процентах. Ориентир — прогон авторской сети с фиксированными весами для каждого набора. Списки тестовых батарей совпадают. В режиме «после» добавляется первая запись каждой батареи, поэтому разница средних также зависит от состава тестовых строк.

| Датасет | IAW-PI-EKAN до заряда | ReCharge до заряда | IAW-PI-EKAN после заряда | ReCharge после заряда |
|---|---:|---:|---:|---:|
| XJTU (NCM) | **1,5170** / **1,1858** | 1,6030 / 1,3479 | 1,5255 / **1,1623** | **1,4745** / 1,2650 |
| TJU (NCA) | **0,7159** / 0,5721 | 1,9640 / **0,3653** | **0,7088** / 0,5655 | 1,9081 / **0,3594** |
| TJU (NCM_NCA) | 0,8211 / 0,8228 | **0,3967** / **0,3881** | 0,8254 / 0,8224 | **0,3669** / **0,3594** |
| CALCE (LCO) | 0,7931 / 0,6616 | **0,6471** / **0,5751** | 0,7129 / 0,5889 | **0,5425** / **0,4485** |
| HNEI (NCM_LCO) | 3,1649 / 1,6655 | **0,7397** / **0,8126** | 3,1440 / 1,5974 | **0,6130** / **0,6678** |
| SNL (LFP) | **0,7677** / **0,6412** | 1,2003 / 1,1795 | **0,7638** / **0,6403** | 1,2012 / 1,1813 |
| NA-ion | 0,3767 / 0,2643 | **0,1545** / **0,1452** | 0,4055 / 0,2589 | **0,1571** / **0,1429** |
| Stanford (NCA) | 1,9732 / 0,9061 | **0,5757** / **0,4654** | 1,9767 / 0,9031 | **0,5749** / **0,4631** |
| Среднее по группам | 1,2662 / 0,8399 | **0,9101** / **0,6599** | 1,2578 / 0,8173 | **0,8548** / **0,6109** |

### Другие исследования

Раскройте нужный протокол, чтобы увидеть сравнение на его тестовых строках и состав ансамбля для каждого набора. [Разбиения и особенности сопоставления](BENCHMARKS.md#что-совпадает-с-протоколами-статей)

<details>
<summary>Online · Liu · PIKAN</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU_B1 | PIKAN (opt) | **0,4044** | 1,0220 | **0,3169** | 0,8836 | `tabpfn_history` 49,34% + `tabpfn_raw` 21,45% + `pi_rbf_trend` 15,27% + `catboost_d6` 11,66% + `histgb_l31` 2,28% |
| XJTU_B2 | PIKAN (opt) | 1,2466 | **0,6746** | 1,2376 | **0,5827** | `tabpfn_history` 39,88% + `wang_60x3_data` 21,61% + `histgb_l7` 20,39% + `tabpfn_raw` 13,84% + `rbf_trend` 4,28% |
| XJTU_B3 | PIKAN (opt) | 0,8576 | **0,7916** | 0,7241 | **0,6455** | `Transformer (ширина 140)` 46,15% + `tabm_history` 24,55% + `spline_trend` 15,63% + `tabpfn_history` 13,67% |
| XJTU_B4 | PIKAN (opt) | **0,8318** | 1,0363 | **0,6296** | 0,9454 | `tabpfn_history` 41,28% + `tabm_history` 28,26% + `rbf_raw` 18,96% + `tabpfn_raw` 11,51% |
| XJTU_B5 | PIKAN (opt) | 1,1063 | **0,6870** | 0,9052 | **0,6449** | `tabm_raw` 32,63% + `ridge_0.1` 25,6% + `tabpfn_history` 21,44% + `rbf_raw` 20,33% |
| XJTU_B6 | PIKAN (opt) | **0,7240** | 0,7776 | **0,5501** | 0,6416 | `tabpfn_raw` 28,87% + `tabm_raw` 26,89% + `histgb_l7` 24,76% + `LSTM (ширина 132)` 19,48% |
| TJU_B1 | PIKAN (opt) | 1,6308 | **0,6631** | 1,4831 | **0,6705** | `tabpfn_raw` 33,25% + `histgb_l31` 24,21% + `spline_trend` 15,42% + `catboost_d6` 14,88% + `tabpfn_history` 12,24% |
| TJU_B2 | PIKAN (opt) | 1,0446 | **0,3293** | 0,9205 | **0,3487** | `pi_rbf_trend` 35,77% + `histgb_l7` 30,14% + `tabpfn_history` 19,17% + `tabm_history` 14,93% |
| TJU_B3 | PIKAN (opt) | **0,5470** | 1,1066 | **0,6378** | 1,3061 | `GRU (ширина 73)` 31,73% + `tabpfn_history` 26,55% + `tabpfn_raw` 15,97% + `KAN (ширина 11)` 13,62% + `Transformer (ширина 96)` 12,13% |
| HUST | PIKAN (opt) | **0,7332** | 1,6472 | **0,6336** | 1,2640 | `tabm_history` 53,49% + `tabpfn_raw` 16,25% + `spline_trend` 15,54% + `tabpfn_history` 14,73% |
| MIT | PIKAN (opt) | 0,7222 | **0,1591** | 0,6343 | **0,1066** | `tabpfn_raw` 58,87% + `tabpfn_history` 32,65% + `spline_trend` 6,17% + `GRU (ширина 106)` 2,26% + `histgb_trend` 0,05% |
| **Среднее по группам** | — | 0,8953 | **0,8086** | 0,7884 | **0,7309** | — |

</details>

<details>
<summary>Online · Wang · PINN4SOH</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU_B1 | PINN4SOH | **0,8146** | 1,0220 | **0,6722** | 0,8836 | `tabpfn_history` 49,34% + `tabpfn_raw` 21,45% + `pi_rbf_trend` 15,27% + `catboost_d6` 11,66% + `histgb_l31` 2,28% |
| XJTU_B2 | PINN4SOH | 1,1746 | **0,6746** | 1,1101 | **0,5827** | `tabpfn_history` 39,88% + `wang_60x3_data` 21,61% + `histgb_l7` 20,39% + `tabpfn_raw` 13,84% + `rbf_trend` 4,28% |
| XJTU_B3 | PINN4SOH | 1,0261 | **0,7916** | 0,8836 | **0,6455** | `Transformer (ширина 140)` 46,15% + `tabm_history` 24,55% + `spline_trend` 15,63% + `tabpfn_history` 13,67% |
| XJTU_B4 | PINN4SOH | **1,0001** | 1,0363 | **0,7188** | 0,9454 | `tabpfn_history` 41,28% + `tabm_history` 28,26% + `rbf_raw` 18,96% + `tabpfn_raw` 11,51% |
| XJTU_B5 | PINN4SOH | 1,1577 | **0,6870** | 0,9921 | **0,6449** | `tabm_raw` 32,63% + `ridge_0.1` 25,6% + `tabpfn_history` 21,44% + `rbf_raw` 20,33% |
| XJTU_B6 | PINN4SOH | 1,2354 | **0,7776** | 0,7397 | **0,6416** | `tabpfn_raw` 28,87% + `tabm_raw` 26,89% + `histgb_l7` 24,76% + `LSTM (ширина 132)` 19,48% |
| TJU_B1 | PINN4SOH | 1,8355 | **0,6631** | 1,9185 | **0,6705** | `tabpfn_raw` 33,25% + `histgb_l31` 24,21% + `spline_trend` 15,42% + `catboost_d6` 14,88% + `tabpfn_history` 12,24% |
| TJU_B2 | PINN4SOH | 1,3464 | **0,3293** | 1,2043 | **0,3487** | `pi_rbf_trend` 35,77% + `histgb_l7` 30,14% + `tabpfn_history` 19,17% + `tabm_history` 14,93% |
| TJU_B3 | PINN4SOH | **0,9597** | 1,1066 | **1,0025** | 1,3061 | `GRU (ширина 73)` 31,73% + `tabpfn_history` 26,55% + `tabpfn_raw` 15,97% + `KAN (ширина 11)` 13,62% + `Transformer (ширина 96)` 12,13% |
| HUST | PINN4SOH | **0,9811** | 1,6472 | **0,8676** | 1,2640 | `tabm_history` 53,49% + `tabpfn_raw` 16,25% + `spline_trend` 15,54% + `tabpfn_history` 14,73% |
| MIT | PINN4SOH | 0,7745 | **0,1591** | 0,6854 | **0,1066** | `tabpfn_raw` 58,87% + `tabpfn_history` 32,65% + `spline_trend` 6,17% + `GRU (ширина 106)` 2,26% + `histgb_trend` 0,05% |
| **Среднее по группам** | — | 1,1187 | **0,8086** | 0,9814 | **0,7309** | — |

</details>

<details>
<summary>Online · Zhao · PGKAN</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU | PGKAN | **1,0467** | 1,0524 | **0,8648** | 0,9120 | `histgb` 54,6% + `PI-KAN (ширина 8)` 36,4% + `KAN (ширина 21)` 9% |
| TJU | PGKAN | 1,4191 | **0,8624** | 1,2774 | **0,8980** | `histgb` 86,24% + `ridge` 11,76% + `kan_24x2_data` 2% |
| MIT | PGKAN | 0,7229 | **0,2573** | 0,6325 | **0,2154** | `histgb` 58,56% + `LSTM (ширина 91)` 37,44% + `KAN (ширина 11)` 4% |
| HUST | PGKAN | **0,7162** | 1,6340 | **0,5890** | 1,2518 | `histgb` 45,57% + `LSTM (ширина 91)` 38,82% + `ridge` 12,61% + `KAN (ширина 21)` 3% |
| **Среднее по группам** | — | 0,9762 | **0,9515** | 0,8409 | **0,8193** | — |

</details>

<details>
<summary>Online · Yohannes · IAW-PI-EKAN, до заряда</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU (NCM) | IAW-PI-EKAN (повтор) | **1,5170** | 1,6030 | **1,1858** | 1,3479 | `spline` 96% + `ridge` 4% |
| TJU (NCA) | IAW-PI-EKAN (повтор) | **0,7159** | 1,9640 | 0,5721 | **0,3653** | `GRU (ширина 226)` 30,41% + `rbf` 28,07% + `spline` 18,47% + `MLP` 18,05% + `ridge` 5% |
| TJU (NCM_NCA) | IAW-PI-EKAN (повтор) | 0,8211 | **0,3967** | 0,8228 | **0,3881** | `spline` 44,47% + `Transformer (ширина 68)` 24,36% + `IAW-PI-EKAN` 18,17% + `rbf` 13% |
| CALCE (LCO) | IAW-PI-EKAN (повтор) | 0,7931 | **0,6471** | 0,6616 | **0,5751** | `MLP` 40,7% + `CatBoost` 36,1% + `ridge` 19,2% + `PI-KAN (ширина 29)` 4% |
| HNEI (NCM_LCO) | IAW-PI-EKAN (повтор) | 3,1649 | **0,7397** | 1,6655 | **0,8126** | `rbf` 56,42% + `CatBoost` 26,55% + `MLP` 8,21% + `ridge` 5,82% + `Transformer (ширина 68)` 3% |
| SNL (LFP) | IAW-PI-EKAN (повтор) | **0,7677** | 1,2003 | **0,6412** | 1,1795 | `spline` 100% |
| NA-ion | IAW-PI-EKAN (повтор) | 0,3767 | **0,1545** | 0,2643 | **0,1452** | `PI-MLP` 88,5% + `Transformer (ширина 48)` 4,75% + `MLP` 3% + `spline` 1,94% + `IAW-PI-EKAN` 1,81% |
| Stanford (NCA) | IAW-PI-EKAN (повтор) | 1,9732 | **0,5757** | 0,9061 | **0,4654** | `rbf` 73% + `LSTM (ширина 278)` 27% |
| **Среднее по группам** | — | 1,2662 | **0,9101** | 0,8399 | **0,6599** | — |

</details>

<details>
<summary>Online · Yohannes · IAW-PI-EKAN, после заряда</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU (NCM) | IAW-PI-EKAN (повтор) | 1,5255 | **1,4745** | **1,1623** | 1,2650 | `spline` 97% + `ridge` 3% |
| TJU (NCA) | IAW-PI-EKAN (повтор) | **0,7088** | 1,9081 | 0,5655 | **0,3594** | `GRU (ширина 226)` 32,18% + `rbf` 29,7% + `spline` 18,48% + `MLP` 17,64% + `Transformer (ширина 48)` 2% |
| TJU (NCM_NCA) | IAW-PI-EKAN (повтор) | 0,8254 | **0,3669** | 0,8224 | **0,3594** | `spline` 54,91% + `IAW-PI-EKAN` 21,35% + `Transformer (ширина 68)` 16,74% + `PI-KAN (ширина 257)` 7% |
| CALCE (LCO) | IAW-PI-EKAN (повтор) | 0,7129 | **0,5425** | 0,5889 | **0,4485** | `MLP` 39,96% + `CatBoost` 34,04% + `ridge` 26% |
| HNEI (NCM_LCO) | IAW-PI-EKAN (повтор) | 3,1440 | **0,6130** | 1,5974 | **0,6678** | `rbf` 54,7% + `CatBoost` 28,18% + `PI-MLP` 8,2% + `ridge` 7,92% + `MLP` 1% |
| SNL (LFP) | IAW-PI-EKAN (повтор) | **0,7638** | 1,2012 | **0,6403** | 1,1813 | `spline` 100% |
| NA-ion | IAW-PI-EKAN (повтор) | 0,4055 | **0,1571** | 0,2589 | **0,1429** | `MLP` 85,26% + `spline` 13% + `IAW-PI-EKAN` 1,74% |
| Stanford (NCA) | IAW-PI-EKAN (повтор) | 1,9767 | **0,5749** | 0,9031 | **0,4631** | `rbf` 73,72% + `LSTM (ширина 278)` 23,28% + `ridge` 3% |
| **Среднее по группам** | — | 1,2578 | **0,8548** | 0,8173 | **0,6109** | — |

</details>

<details>
<summary>Offline · Lei Liu · PIKAN, минимумы таблицы 7.1</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU_B1 | RMSE — PIKAN (medium)<br>MAPE — PIKAN (ours) | 0,3900 | **0,3312** | 0,3100 | **0,2950** | PIKAN · SmoothedMAPE |
| XJTU_B2 | PIKAN (medium) | 0,9300 | **0,6321** | 0,8500 | **0,5487** | PhysicsKAN 50% + Профильный KNN-3 18% + NeuralFilter 12% + PIKAN Opt soft-age 14% + PIKAN Medium 6% |
| XJTU_B3 | PIKAN (medium), PINN | 0,8000 | **0,7284** | 0,6600 | **0,6012** | TrendKernel по полной записи |
| XJTU_B4 | PIKAN (medium) | 0,5900 | **0,4027** | 0,5000 | **0,3945** | MLP по истории 46% + Профильный Ridge со сплайнами 19% + PIKAN Medium (авторы) 7% + ProfileExtraTrees 19% + TransferRidge 9% |
| XJTU_B5 | PIKAN (medium) | 0,9300 | **0,3215** | 0,7700 | **0,2655** | TrendKernel по полной записи 45% + HistGB с физ. признаками 23% + NeuralFilter 16% + ExtraTrees по истории 16% + профильный корректор |
| XJTU_B6 | PIKAN (medium) | 0,6600 | **0,5059** | 0,4300 | **0,3343** | PhysicsKAN 23% + PIKAN Medium (авторы) 52% + HistGB по профилю 25% |
| TJU_B1 | PIKAN (ours) | 0,9700 | **0,5614** | 0,8800 | **0,5886** | PhysicsKAN 55% + Профильный Ridge со сплайнами 15% + CatBoost по циклу 12% + CatBoost по истории 10% + HistGB с физ. признаками 8% |
| TJU_B2 | PIKAN (ours) | 1,2000 | **0,3233** | 1,1800 | **0,3300** | ProfileExtraTrees 51% + Профильный KNN-3 49% |
| TJU_B3 | PIKAN (ours) | 0,5100 | **0,3401** | 0,5400 | **0,4002** | Профильный Ridge со сплайнами 53% + Сплайн по возрасту 4% + Профильный KNN-1 43% |
| MIT | PIKAN (medium) | 0,6700 | **0,1515** | 0,5900 | **0,1230** | ExtraTrees по истории |
| HUST | PIKAN (ours) | 0,6600 | **0,4704** | 0,5700 | **0,4209** | ProfileCatBoost 29% + ProfileExtraTrees 14% + Профильный KNN-3 21% + Профильный KNN-1 15% + Профильный Ridge со сплайнами 21% |
| **Среднее по группам** | — | 0,7555 | **0,4335** | 0,6618 | **0,3911** | — |

</details>

<details>
<summary>Offline · Wang · PINN4SOH</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU_B1 | PINN4SOH | 0,9500 | **0,3310** | 0,7197 | **0,2955** | PIKAN · SmoothedMAPE |
| XJTU_B2 | PINN4SOH | 1,2258 | **0,6361** | 1,1423 | **0,5532** | PhysicsKAN 50% + Профильный KNN-3 18% + NeuralFilter 12% + PIKAN Opt soft-age 14% + PIKAN Medium 6% |
| XJTU_B3 | PINN4SOH | 0,9997 | **0,7295** | 0,8524 | **0,6007** | TrendKernel по полной записи |
| XJTU_B4 | PINN4SOH | 1,0602 | **0,4025** | 0,7289 | **0,3924** | MLP по истории 46% + Профильный Ridge со сплайнами 19% + PIKAN Medium (авторы) 7% + ProfileExtraTrees 19% + TransferRidge 9% |
| XJTU_B5 | PINN4SOH | 1,3528 | **0,3291** | 1,0565 | **0,2688** | TrendKernel по полной записи 45% + HistGB с физ. признаками 23% + NeuralFilter 16% + ExtraTrees по истории 16% + профильный корректор |
| XJTU_B6 | PINN4SOH | 0,9731 | **0,5105** | 0,6470 | **0,3368** | PhysicsKAN 23% + PIKAN Medium (авторы) 52% + HistGB по профилю 25% |
| TJU_B1 | PINN4SOH | 1,8807 | **0,6849** | 1,9264 | **0,6850** | PhysicsKAN 55% + Профильный Ridge со сплайнами 15% + CatBoost по циклу 12% + CatBoost по истории 10% + HistGB с физ. признаками 8% |
| TJU_B2 | PINN4SOH | 1,3333 | **0,3246** | 1,1823 | **0,3328** | ProfileExtraTrees 51% + Профильный KNN-3 49% |
| TJU_B3 | PINN4SOH | 0,7895 | **0,3400** | 0,8020 | **0,4014** | Профильный Ridge со сплайнами 53% + Сплайн по возрасту 4% + Профильный KNN-1 43% |
| MIT | PINN4SOH | 0,7911 | **0,1692** | 0,7010 | **0,1262** | ExtraTrees по истории |
| HUST | PINN4SOH | 0,8688 | **0,4704** | 0,7778 | **0,4224** | ProfileCatBoost 29% + ProfileExtraTrees 14% + Профильный KNN-3 21% + Профильный KNN-1 15% + Профильный Ridge со сплайнами 21% |
| **Среднее по группам** | — | 1,1114 | **0,4480** | 0,9578 | **0,4014** | — |

</details>

<details>
<summary>Offline · Yohannes · ансамбль из 10 IAW-PI-EKAN</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU (NCM) | IAW-PI-EKAN × 10 | **0,6784** | 1,4880 | **0,5668** | 1,2593 | `PLS + сплайны` 92% + `квадратичный Ridge` 8% |
| TJU (NCA) | IAW-PI-EKAN × 10 | 0,3164 | **0,2013** | 0,2604 | **0,1926** | `PLS + сплайны` 38,58% + `MLP` 37,07% + `квадратичный Ridge` 13,35% + `PLS + RBF` 11% |
| TJU (NCM_NCA) | IAW-PI-EKAN × 10 | **0,3693** | 0,3706 | **0,3721** | 0,3788 | `PLS + сплайны` 42,33% + `MLP` 40,67% + `IAW-PI-EKAN` 17% |
| CALCE (LCO) | IAW-PI-EKAN × 10 | 0,5720 | **0,4435** | 0,5128 | **0,4012** | `MLP` 44,66% + `квадратичный Ridge` 32,34% + `CatBoost` 23% |
| HNEI (NCM_LCO) | IAW-PI-EKAN × 10 | 0,4733 | **0,4385** | **0,4224** | 0,4678 | `квадратичный Ridge` 49,76% + `CatBoost` 26,8% + `PLS + сплайны` 12% + `PLS + RBF` 11,44% |
| SNL (LFP) | IAW-PI-EKAN × 10 | **0,6668** | 0,7150 | **0,6125** | 0,6230 | `IAW-PI-EKAN` 100% |
| NA-ion | IAW-PI-EKAN × 10 | **0,1204** | 0,2495 | **0,1100** | 0,2394 | `PLS + сплайны` 62,87% + `MLP` 19,85% + `PLS + RBF` 11,28% + `PI-MLP` 6% |
| Stanford (NCA) | IAW-PI-EKAN × 10 | 0,6205 | **0,4195** | 0,5171 | **0,3689** | `MLP` 58,34% + `CatBoost` 26,21% + `PI-MLP` 11% + `квадратичный Ridge` 4,45% |
| **Среднее по группам** | — | **0,4771** | 0,5407 | **0,4218** | 0,4914 | — |

</details>

<details>
<summary>Online · Lei Liu · PIKAN, сравнение с архивными прогнозами</summary>

| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |
|---|---|---:|---:|---:|---:|---|
| XJTU_B1 | PIKAN (чекпойнт) | **0,4014** | 0,8280 | **0,3126** | 0,6675 | `histgb` 86,13% + `ridge` 12,87% + `Transformer (ширина 68)` 1% |
| XJTU_B2 | PIKAN (чекпойнт) | 0,9942 | **0,7044** | 0,9208 | **0,5773** | `Transformer (ширина 48)` 39% + `PI-KAN (ширина 4)` 36% + `KAN (ширина 21)` 25% |
| XJTU_B3 | PIKAN (чекпойнт) | 0,8195 | **0,7715** | 0,6751 | **0,5935** | `Transformer (ширина 96)` 62,4% + `PI-KAN (ширина 8)` 13,11% + `kan_16x1_data` 11,89% + `wang_32x2_data` 7,6% + `ridge` 5% |
| XJTU_B4 | PIKAN (чекпойнт) | **0,6973** | 1,1770 | **0,5763** | 1,1647 | `LSTM (ширина 132)` 54,6% + `ridge` 36,4% + `histgb` 9% |
| XJTU_B5 | PIKAN (чекпойнт) | 0,9996 | **0,6124** | 0,8436 | **0,5620** | `LSTM (ширина 62)` 49,43% + `histgb` 22,21% + `KAN (ширина 38)` 15,72% + `ridge` 8,64% + `PI-KAN (ширина 15)` 4% |
| XJTU_B6 | PIKAN (чекпойнт) | **0,6798** | 1,0444 | **0,4527** | 0,8385 | `PI-KAN (ширина 15)` 53,22% + `LSTM (ширина 132)` 19,68% + `KAN (ширина 38)` 19% + `histgb` 8,1% |
| TJU_B1 | PIKAN (чекпойнт) | 4,6278 | **0,8432** | 4,6489 | **0,8493** | `histgb` 58,46% + `Transformer (ширина 68)` 21% + `ridge` 20,54% |
| TJU_B2 | PIKAN (чекпойнт) | 2,9041 | **0,3488** | 2,9137 | **0,3550** | `histgb` 63,71% + `ridge` 16,93% + `GRU (ширина 317)` 15,36% + `kan_24x2_data` 4% |
| TJU_B3 | PIKAN (чекпойнт) | **0,5200** | 1,0134 | **0,5360** | 1,1780 | `PI-KAN (ширина 311)` 51% + `GRU (ширина 73)` 49% |
| MIT | PIKAN (чекпойнт) | 0,7448 | **0,2573** | 0,6294 | **0,2154** | `histgb` 58,56% + `LSTM (ширина 91)` 37,44% + `KAN (ширина 11)` 4% |
| HUST | PIKAN (чекпойнт) | **0,6788** | 1,6340 | **0,5638** | 1,2518 | `histgb` 45,57% + `LSTM (ширина 91)` 38,82% + `ridge` 12,61% + `KAN (ширина 21)` 3% |
| **Среднее по группам** | — | 1,2788 | **0,8395** | 1,1885 | **0,7503** | — |

</details>

<!-- article-comparison:end -->

![RMSE и MAPE ReCharge и моделей Peng по группам батарей](processed_results/peng_damage_filter/peng_selected.png)

### Физическая модель ReCharge в online-протоколе Bo Peng

| Метод на одних и тех же 82 тестовых батареях | RMSE, п.п. SoH | MAPE, % |
|---|---:|---:|
| Peng, повтор лучшей модели каждой группы из таблицы 10 | 0,8662 | 0,7529 |
| PIKAN_opt Liu, переобученный в online-протоколе Peng | 1,0724 | 0,9026 |
| ReCharge, нейросеть с накоплением износа и обратимой поправкой | 2,1574 | 2,0778 |
| ReCharge, ансамбль до применения двухкомпонентного фильтра | 0,8241 | 0,7357 |
| ReCharge, итоговый ансамбль с фильтром там, где его выбрала валидация | **0,8233** | **0,7347** |

У фильтра два состояния. Первое описывает доступную ёмкость, которая может только убывать внутри непрерывной серии. Второе отслеживает временное отклонение и допускает восстановление. На XJTU-2C фильтр снизил RMSE с 1,0055 до 0,9971 п.п., MAPE с 0,8581% до 0,8466%. На HUST слегка снизилась RMSE и выросла MAPE. На остальных девяти группах валидация сохранила исходный прогноз. Самостоятельная нейросеть получила нулевой вес во всех группах.

Контроль с теми же коэффициентами помог отделить вклад ограничения на износ. Обычная EMA дала 0,82392 / 0,73543, двухкомпонентная схема со свободным знаком изменения уровня — 0,82317 / 0,73446. Условие монотонности делает скрытый уровень интерпретируемым. Дополнительного выигрыша в точности от этого условия на тесте не обнаружено.

[Отчёт для научного руководителя в Word](benchmarks/reports/Peng_online_physics.docx) · [Эксперимент, абляции и статьи](processed_results/peng_physics_final/README.md) · [Параметры фильтра по группам](processed_results/peng_damage_filter/README.md) · [Восемь моделей Liu на Peng](processed_results/peng_liu_online_early_stopping/README.md)

[Метрики, модели и веса по каждой группе](BENCHMARKS.md#результаты-по-группам) · [Проверка нормировки и отбора циклов](BENCHMARKS.md#какие-циклы-попадают-в-online-оценку) · [Датасеты и режимы испытаний](Data/README.md#какие-батареи-входят-в-группы)

### Три эксперимента на XJTU по новым статьям

| Публикация и модель | Что измеряли авторы | Что проверили в ReCharge |
|---|---|---|
| Fuyuan Liang и др., CCT-Net · [State-of-health estimation of lithium-ion batteries using end-of-charge features with cross-domain validation](https://doi.org/10.1016/j.est.2026.124183) | В таблице 7 средняя MAPE по шести режимам XJTU составила 0,492% с CBAM и 0,815% без него на авторских признаках конца заряда. | Один CNN–Transformer с модулем CBAM и без него на 10 последних записях и 16 признаках Peng. |
| Pengxiang Wang и др., SC-PINN · [Sequence-Conditioned Physics-Informed Neural Network for Lithium-Ion Battery State of Health Estimation Using Charging Segments at High State of Charge](https://doi.org/10.3390/batteries12100414) | Вход модели — 10 зарядок, по 18 признаков. Знаменатель SoH — медиана ёмкости первых трёх циклов ячейки. | Один GRU со штрафом за ошибку направления изменения SoH (формула 18) и без него. Для сопоставления с Peng используем номинальную ёмкость. |
| Yu Li и др., QDSNet · [Rapid lithium-ion battery health estimation from short initial charging data](https://doi.org/10.1016/j.est.2026.124250) | Оценка по первым 0,1 А·ч зарядки. Опубликованная RMSE составила 1,62% на XJTU и 1,24% на MIT. | На XJTU-2C выделили ранний участок из исходных MAT-файлов. На одних кривых сравнили обычное внимание с вариантом, где локальные изменения сигнала меняют веса внимания. |

**Результаты ReCharge.** В среднем по шести режимам XJTU добавление CBAM увеличило тестовую RMSE с 1,103 до 1,178 п.п., а штраф направления у GRU изменил её с 1,484 до 1,487 п.п. Обычный CNN–Transformer на R2.5 и R3 дал меньшие RMSE и MAPE, чем текущий ансамбль и лучшая конфигурация Peng. На XJTU-2C выбранная по валидации модель ранней оценки дала RMSE 0,9013 п.п. и MAPE 0,7295% примерно через 90 с зарядки. Ориентир Peng после завершения зарядки — 0,8345 п.п. и 0,6437%. [Все шесть режимов, график и команды запуска](processed_results/peng_charge_articles/README.md) · [Результаты после первых 0,1 А·ч](processed_results/peng_initial_charge/README.md)

**Какие батареи совпадают.** На XJTU-2C у Pengxiang Wang и Bo Peng тестовые ячейки совпадают (№ 4 и № 8). На XJTU-3C у Wang это № 5, 10 и 15, у Peng — № 4, 8 и 14. Работа Wang пропускает режим RW. Во всех наших парных экспериментах обе версии сети получают одни и те же входы, обучающие метки и тестовые строки. [Разбиения Wang](https://www.mdpi.com/article/10.3390/batteries12100414/s1) · [Протокол Peng](https://doi.org/10.3390/en19204805)

## Публикации

| Первый автор и год | Метод или протокол | Полное название публикации, ссылка по DOI |
|---|---|---|
| Bo Peng, 2026 | GBDT и TabPFN, таблица 10 | [Deployable Self-Referenced Features for Cross-Cell Battery State-of-Health Estimation: Randomized Pairing Controls and Benchmarking](https://doi.org/10.3390/en19204805) |
| Lei Liu, 2026 | PIKAN | [Physics-informed and interpretable state of health estimation framework for lithium-ion batteries](https://doi.org/10.1016/j.est.2026.120860) |
| Fujin Wang, 2024 | PINN4SOH | [Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis](https://doi.org/10.1038/s41467-024-48779-z) |
| Hongwei Zhao, 2026 | PGKAN | [Interpretable physics-guided neural networks for state of health estimation of lithium-ion battery](https://doi.org/10.1016/j.est.2026.124768) |
| Zekariyas Yohannes, 2026 | IAW-PI-EKAN | [Cross-chemistry battery state-of-health estimation from adaptive partial charging using interpretable physics-informed Efficient Kolmogorov–Arnold networks](https://doi.org/10.1016/j.egyai.2026.100928) |
| Fuyuan Liang, 2026 | CCT-Net | [State-of-health estimation of lithium-ion batteries using end-of-charge features with cross-domain validation](https://doi.org/10.1016/j.est.2026.124183) |
| Pengxiang Wang, 2026 | SC-PINN | [Sequence-Conditioned Physics-Informed Neural Network for Lithium-Ion Battery State of Health Estimation Using Charging Segments at High State of Charge](https://doi.org/10.3390/batteries12100414) |
| Yu Li, 2026 | QDSNet | [Rapid lithium-ion battery health estimation from short initial charging data](https://doi.org/10.1016/j.est.2026.124250) |

## Воспроизведение

Для проверки опубликованных результатов выполните команды из корня репозитория в окружении Python 3.11 или новее.

```powershell
python -m pip install -e .
python -m benchmarks.check_release
python -m benchmarks.update_blend_readme --check
```

Для обучения с исходных данных подготовьте открытые данные и зависимости по [инструкции запуска](benchmarks/README.md). Полный запуск из корня — `python -m benchmarks.full_run --workspace . --output artifacts/full_run --device cuda`. Если уже рассчитаны базовые прогнозы Peng, два коротких шага повторяют физический эксперимент и итоговый фильтр. [Команды для Peng](benchmarks/README.md#итоговый-прогон-peng)

[Как читать код от CSV до метрик](GUIDE.md#в-каком-порядке-читать-код) · [Описание моделей и подбор весов](soh/README.md#описание-моделей) · [Ноутбук сравнения](Notebooks/Compare_SoH.ipynb) · [Отчёт в Word](benchmarks/reports/SoH_ensembles_supervisor.docx)
