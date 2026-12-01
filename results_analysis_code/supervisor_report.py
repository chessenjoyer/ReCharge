"""Generate the supervisor's Word report from the published benchmark tables."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Inches, Pt, RGBColor

from results_analysis_code.article_tables import article_blends, article_tables, summary_rows
from results_analysis_code.xjtu_2c_report import SELECTION, TEST_HEADER, VALID_HEADER, result_rows


def fmt(v):
    return f"{v:.3f}".replace(".", ",")


def pair(r, name):
    return f"{fmt(r[name + '_rmse_pp'])} / {fmt(r[name + '_mape_pct'])}"


def table(doc, headers, records, widths, *, size=10):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.autofit = False
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, width in zip(tbl.columns, widths, strict=True):
        col.width = Inches(width)
    for i, row in enumerate([headers, *records]):
        cells = tbl.rows[0].cells if i == 0 else tbl.add_row().cells
        for j, (cell, value, width) in enumerate(zip(cells, row, widths, strict=True)):
            cell.width = Inches(width)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(3)
            if j and i:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if width < 1.8 else WD_ALIGN_PARAGRAPH.LEFT
            for fragment in re.split(r"(\*\*.*?\*\*)", str(value)):
                if fragment:
                    run = p.add_run(fragment.strip("*"))
                    run.font.size = Pt(size)
                    run.bold = i == 0 or fragment.startswith("**")
            if i == 0 or i % 2 == 0:
                fill = OxmlElement("w:shd")
                fill.set(qn("w:fill"), "D6E3E8" if i == 0 else "F1F5F6")
                cell._tc.get_or_add_tcPr().append(fill)
        if i == 0:
            tbl.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        tbl.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def page(doc, title):
    heading = doc.add_heading(title, level=1)
    heading.paragraph_format.page_break_before = True


def source_link(paragraph, url):
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "185571")
    properties.append(color)
    run.append(properties)
    label = OxmlElement("w:t")
    label.text = "Источник"
    run.append(label)
    link.append(run)
    paragraph.add_run(" ")
    paragraph._p.append(link)


def article_overview(doc, files):
    page(doc, "Сравнение ReCharge с исследованиями SoH")
    doc.add_paragraph("В таблицах приведены средние по группам. Формат пары — RMSE в п.п. SoH и MAPE в процентах. Последний столбец показывает число групп, где ReCharge точнее по обеим метрикам.")
    comparisons = article_tables(files)
    for mode in ("online", "offline"):
        heading = "Online по доступной истории" if mode == "online" else "Offline по полной записи"
        doc.add_heading(heading, level=2)
        text = ("Для новой ячейки используем текущий и предшествующие заряды. Границы скейлера получены на обучающих батареях. У Peng показан полный прогон по 11 группам и локальный повтор авторских моделей. У Liu и Wang сети переобучены с seed 42, у Zhao использовано авторское разбиение по четырём наборам."
                if mode == "online" else "При ретроспективной обработке доступны будущие циклы ячейки. Для Liu ориентиром служат опубликованные минимумы таблицы 7.1 по каждой метрике. Для Wang взято среднее ошибок десяти архивных сетей. У Yohannes сравниваем как среднее ошибок, так и ошибку усреднённого прогноза.")
        doc.add_paragraph(text)
        rows = [[name.replace(" · " + mode, ""), f"{fmt(m.author_rmse)} / {fmt(m.author_mape)}",
                 f"{fmt(m.our_rmse)} / {fmt(m.our_mape)}", count]
                for name, m, count in summary_rows(comparisons) if " · " + mode in name]
        table(doc, ["Исследование", "Автор", "ReCharge", "Обе ниже"], rows, [2.55,1.45,1.45,1.25])
    doc.add_paragraph("Сравнение режимов при фиксированных батареях и циклах приведено в разделе о нормировке на разбиениях Liu. У разных статей различаются выборки и правила усреднения ошибок.")


def online_followups(doc, folder, suite):
    page(doc, "Online оценка по похожим батареям")
    data = pd.read_csv(folder / "similarity_comparison.csv").set_index("unit")
    refit = pd.read_csv(suite / "peng_article_refit.csv").set_index("unit")
    def metric(row, prefix):
        return f"{fmt(row[prefix + '_macro_rmse_pp'])} / {fmt(row[prefix + '_macro_mape_pct'])}"
    doc.add_paragraph("На шести группах с отставанием в первом опыте изучили, помогает ли новой ячейке история похожих тренировочных батарей. Вес ячейки при обучении Ridge зависит от сходства зарядных признаков за первые восемь доступных циклов. До восьмого цикла используем только уже полученные измерения.")
    rows = [[u, fmt(r.peng_rmse_pp), metric(r, "current"), metric(r, "new")] for u,r in data.iterrows()]
    rows.append(["Среднее", fmt(data.peng_rmse_pp.mean()), metric(data.mean(), "current"), metric(data.mean(), "new")])
    table(doc, ["Группа", "Peng RMSE", "Прежний ансамбль", "С учётом сходства"], rows, [1.25,1.15,2.12,2.15])
    doc.add_paragraph("Формат пары — RMSE / MAPE. Порог сходства и состав ансамбля выбирали по прогнозам для отложенных батарей разработки. Контроль — расширенный ансамбль предыдущего опыта на тех же 45 тестовых батареях и 23 034 циклах.")
    for unit in ("XJTU-RW", "TJU-1"):
        r = refit.loc[unit]
        weights = next(p["weights"] for p in json.loads((folder / "similarity_selection.json").read_bytes()) if p["unit"] == unit)
        share = round(100 * weights["donor_local_ridge"])
        doc.add_paragraph(f"{unit}. Вес Ridge по похожим ячейкам — {share}%. Локальный повтор лучшей модели Peng дал {fmt(r.refit_rmse_pp)} / {fmt(r.refit_mape_pct)}. " +
                          ("ReCharge точнее по обеим метрикам. В тесте две ячейки." if unit == "XJTU-RW" else "Опубликованная RMSE чуть выше нашей, а локальный повтор Peng чуть точнее по обеим метрикам. В тесте 13 ячеек."))
    doc.add_paragraph("Эти группы выбрали после просмотра прежнего публичного теста. Для оценки переноса на парк ReCharge нужна проверка на новых батареях.")

    page(doc, "Физическое ограничение на медленный тренд")
    seeds = pd.read_csv(folder / "trend_by_seed.csv")
    scores = seeds.groupby(["model", "unit"])[["macro_rmse_pp", "macro_mape_pct"]].median()
    doc.add_paragraph("Одна ветвь сети оценивает медленную составляющую SoH, другая даёт поправку по текущей зарядке до ±1,5 п.п. При одинаковой архитектуре и инициализации проверили три варианта обучения. Штраф возрастает пропорционально квадрату положительного приращения либо всей оценки, либо только её медленной части.")
    rows = []
    for k, label in [("trend_free", "Без штрафа"), ("trend_total", "Штраф на весь прогноз"),
                     ("trend_slow", "Штраф на медленный тренд"), ("current", "Действующий ансамбль")]:
        rows.append([label] + [f"{fmt(r.macro_rmse_pp)} / {fmt(r.macro_mape_pct)}"
                              for r in (scores.loc[k, u] for u in ("XJTU-2C", "XJTU-3C"))])
    table(doc, ["Модель", "XJTU-2C", "XJTU-3C"], rows, [3.1,1.8,1.8])
    doc.add_paragraph("Ограничение на медленный тренд снизило обе ошибки относительно сети без штрафа в каждом из пяти прогонов каждой группы. В тесте 2C две ячейки, в 3C три. Пять прогонов меняют обучающий контекст, батареи остаются теми же. По валидации добавление сети в ансамбль не дало одновременного выигрыша.")
    doc.add_heading("Что происходит при расхождении прогнозов", level=2)
    robust = pd.read_csv(folder / "robust_comparison.csv").set_index("unit").loc["XJTU-2C"]
    doc.add_paragraph(f"В отдельном опыте снижали вес компонентов, сильно расходившихся с медианой прогнозов в текущем цикле. На XJTU-2C валидация выбрала порог 1,5 п.п. На тесте ошибки выросли с {metric(robust, 'current')} до {metric(robust, 'new')}. На XJTU-3C, TJU-3 и MIT сохранились исходные веса.")
    source_link(doc.add_paragraph("Таблицы по батареям, пяти прогонам и вариантам на валидации."), "https://github.com/chessenjoyer/ReCharge/tree/main/processed_results/peng_online_challenge")


def cycle_comparison(doc, folder):
    test_rows, valid_rows = result_rows(folder)
    page(doc, "Где возникает ошибка на XJTU 2C")
    doc.add_paragraph("На 750 зарядных записях сравнили online-ансамбль ReCharge и авторский GBDT с историей заряда. Метка — измеренная разрядная ёмкость в долях номинала. В каждой паре сначала указана RMSE в п.п. SoH, затем MAPE в процентах.")
    table(doc, TEST_HEADER, test_rows, [1.45, .85, 2.15, 2.15])
    for row in doc.tables[-1].rows:
        row.cells[1].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Для ячейки приведена медиана по пяти обучающим контекстам. Для группы сначала усреднили ошибки двух ячеек внутри каждого прогона, затем взяли медиану. В таблице использован локальный повтор GBDT. Опубликованная RMSE Peng для этой группы — 0,830 п.п.")
    doc.add_picture(str(folder / "cycle_errors.png"), width=Inches(6.45))
    doc.add_paragraph("Слева ячейка № 4, справа № 8. Вверху — измеренный SoH и медианные прогнозы, внизу — прогноз минус измерение. По горизонтали указан номер исходной записи заряда.", style="Caption")
    doc.add_paragraph("На первых 30 зарядах ячейки № 8 RMSE у ReCharge ниже — 0,349 против 0,589 п.п. В средней трети истории ансамбль уже занижает SoH в среднем на 1,19 п.п., в последней — на 2,48 п.п. У GBDT занижение составляет 0,06 и 1,33 п.п. соответственно. На поздних циклах все пять компонентов ансамбля ошибаются в одну сторону.")

    page(doc, "Проверка поправки и выбор модели")
    doc.add_paragraph("На шести батареях разработки проверили 29 вариантов, включая исходный ансамбль. На каждом из трёх фолдов откладывали две ячейки целиком. Для принятия поправки обе ошибки должны были снизиться в среднем по ячейкам и минимум в двух фолдах.")
    table(doc, VALID_HEADER, valid_rows, [3.9, 1.35, 1.35])
    doc.add_paragraph("Лучшая ненулевая поправка постепенно повышала оценку SoH с пределом +0,25 п.п. и характерным временем 150 зарядов. На поздних циклах ансамбль занижал SoH у двух валидационных ячеек и завышал у четырёх. Валидация сохранила исходный ансамбль. Причину различия между батареями предстоит проверить на новых ячейках.")
    doc.add_heading("Как выбирали модели в статьях", level=2)
    for author, explanation, url in SELECTION:
        paragraph = doc.add_paragraph()
        paragraph.add_run(author + ". ").bold = True
        paragraph.add_run(explanation)
        source_link(paragraph, url)
    doc.add_paragraph("Для диплома опубликованный минимум Peng служит ориентиром, выбранным после сравнения на тесте. В ReCharge поправку выбирали на валидационных батареях. Гипотеза возникла при разборе уже известного теста XJTU-2C.")


def metric_pairs(row):
    """Keep the README precision and highlight each smaller displayed error."""
    result = [[], []]
    for metric in ("rmse", "mape"):
        a, b = [fmt(row[prefix + "_" + metric]) for prefix in ("author", "our")]
        for i, (value, other) in enumerate(((a, b), (b, a))):
            result[i].append(f"**{value}**" if float(value.replace(",", ".")) < float(other.replace(",", ".")) else value)
    return [" / ".join(parts) for parts in result]


def current_report(files, out):
    tables = article_tables(files)
    compositions = article_blends(tables, files)
    peng = tables["Peng · online"].set_index("group")
    studies = [
        ("Peng", "Energies, 2026. Признаки, доступные на момент оценки, и сравнение GBDT и TabPFN, таблица 10.", "https://www.mdpi.com/1996-1073/19/20/4805"),
        ("Liu", "Journal of Energy Storage, 2026. Физически информированная сеть PIKAN, таблица 7.1.", "https://doi.org/10.1016/j.est.2026.120860"),
        ("Wang", "Nature Communications, 2024. PINN4SOH и признаки зарядной кривой.", "https://doi.org/10.1038/s41467-024-48779-z"),
        ("Zhao", "Journal of Energy Storage, 2026. PGKAN на четырёх коллекциях ячеек.", "https://doi.org/10.1016/j.est.2026.124768"),
        ("Yohannes", "Energy and AI, 2026. IAW-PI-EKAN для нескольких химических составов.", "https://doi.org/10.1016/j.egyai.2026.100928"),
    ]
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Inches(11.69), Inches(8.27)
    sec.left_margin = sec.right_margin = Inches(.76)
    sec.top_margin, sec.bottom_margin = Inches(.75), Inches(.72)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11.5)
    normal.paragraph_format.space_after = Pt(6)
    title = doc.styles["Title"]
    title.font.color.rgb = RGBColor.from_string("161616")
    for border in title.element.xpath("w:pPr/w:pBdr"):
        border.getparent().remove(border)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("ReCharge   ·   1 декабря 2026   |   ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = "Оценка остаточной ёмкости аккумулятора по данным заряда"
    doc.core_properties.author = "ReCharge"
    doc.add_paragraph("ReCharge   /   Исследование для дипломной работы   /   1 декабря 2026")
    doc.add_paragraph(doc.core_properties.title, style="Title")
    doc.add_heading("Аннотация", level=2)
    mean = peng.mean(numeric_only=True)
    doc.add_paragraph(f"Мы исследовали, насколько точно по зарядной кривой можно оценить остаточную ёмкость новой для модели ячейки. На 82 тестовых батареях из четырёх коллекций средняя по группам RMSE ансамблей ReCharge составила {fmt(mean.our_rmse)} п.п. SoH, у воспроизведённых моделей Peng — {fmt(mean.author_rmse)} п.п. Обе ошибки снизились в пяти группах из одиннадцати. Отдельно проверены сравнения с четырьмя работами по физически информированным сетям.")
    doc.add_heading("1  Постановка задачи", level=1)
    doc.add_paragraph("Для цикла t модель оценивает SoH — отношение измеренной разрядной ёмкости к номинальной ёмкости ячейки. Например, при 1,8 А·ч у ячейки номиналом 2,0 А·ч эталонный SoH равен 90%. Измеренная ёмкость служит меткой для проверки. При выдаче оценки модель получает признаки заряда.")
    doc.add_paragraph("Исследовательский вопрос — улучшает ли подбор ансамбля по отложенным батареям оценку SoH на новых ячейках по сравнению с моделью из статьи для того же режима испытаний? Для диплома отдельно интересен вклад физического ограничения в точность нейросетей.")
    doc.add_heading("Данные", level=2)
    table(doc, ["Коллекция", "Какие ячейки и режимы представлены", "Группы Peng"], [
        ["XJTU", "NCM, 2 А·ч. Шесть программ с разными токами, включая случайный разряд.", "6"],
        ["TJU", "Три партии с катодами NCA, NCM и смешанного состава.", "3"],
        ["MIT и HUST", "Ячейки LFP, 1,1 А·ч. В MIT меняли программу заряда, в HUST — разряда.", "1 + 1"],
    ], [1.16, 4.42, 1.15])

    page(doc, "2  Методика исследования")
    doc.add_heading("Доступные измерения", level=2)
    doc.add_paragraph("В основном протоколе Peng вход содержит 16 характеристик тока и напряжения на завершённом участке заряда и порядковый номер сохранённой записи, делённый на 200. Текущее наблюдение даёт 17 признаков. Добавление отклонений от первого наблюдения даёт 33, добавление характеристик истории в варианте history — 81.")
    table(doc, ["Режим ReCharge", "Что известно при оценке цикла t", "Интерпретация"], [
        ["Online", "Измерения до момента оценки. Границы масштабирования получены на обучающих батареях.", "Оценка во время эксплуатации."],
        ["Offline", "Доступна полная запись ячейки. Нормировка может учитывать будущие экстремумы, оценка возраста — полную длину записи.", "Ретроспективный анализ."],
    ], [1.15, 3.70, 1.88])
    doc.add_heading("Обучение и выбор ансамбля", level=2)
    doc.add_paragraph("В протоколе Peng данные разработки делили по батареям на три фолда. Для каждой отложенной ячейки получали прогнозы моделей, обученных на остальных. По этим прогнозам выбирали состав ансамбля и неотрицательные веса с суммой 1. Затем фиксировали веса и применяли их на тесте. В сравнениях с Zhao, архивной моделью Liu и Yohannes проверяли добавление новых компонентов с шагом веса 0,01.")
    doc.add_paragraph("Последовательные сети LSTM, GRU и Transformer, а также KAN и PI-KAN получали окно из десяти доступных наблюдений одной батареи. При короткой истории первое наблюдение повторяли. Поиск начинался примерно с 20 тыс. параметров. Для семейства сеть увеличивали до двух последовательных удвоений без улучшения критерия на 2%. Критерием служило геометрическое среднее валидационных RMSE и MAPE.")
    doc.add_heading("Метрики и сравнимость", level=2)
    doc.add_paragraph("RMSE — корень из средней квадратической ошибки, выраженный в процентных пунктах SoH. MAPE — средняя абсолютная ошибка относительно истинного SoH, в процентах. Например, прогноз 78% при истинных 80% даёт отклонение 2 п.п. и относительную ошибку 2,5%. Меньшее значение лучше у обеих метрик.")
    doc.add_paragraph("В тесте Peng 68 119 циклов. Ошибку считали по каждой батарее, затем усредняли по ячейкам внутри группы и брали медиану пяти запусков. У Yohannes равный вес имеют циклы. В сводных таблицах ниже равный вес имеет каждая группа внутри одного сравнения.")

    page(doc, "3  Результаты сравнения со статьями")
    doc.add_paragraph("В таблицах 1 и 2 каждая пара чисел показывает RMSE в п.п. SoH и MAPE в %. Полужирным выделена меньшая ошибка при точности до тысячных. Последний столбец показывает, в скольких группах ReCharge улучшил сразу обе метрики.")
    for mode, caption in (("online", "Таблица 1. Оценка по доступной истории"), ("offline", "Таблица 2. Оценка по полной записи")):
        rows = []
        for name, avg, wins in summary_rows(tables):
            if f" · {mode}" in name:
                rows.append([name.replace(" · " + mode, ""), *metric_pairs(avg), wins])
        doc.add_heading(caption, level=2)
        table(doc, ["Исследование", "Ориентир авторов", "ReCharge", "Обе ниже"], rows, [2.52, 1.66, 1.50, 1.05])
        if mode == "online":
            doc.add_paragraph("У Peng показан наш повтор модели с лучшей опубликованной RMSE в каждой группе. Для Liu и Wang оценки ReCharge совпадают: один ансамбль проверен на общих строках против двух разных сетей. Для архивного Liu использованы сохранённые авторские веса. У Yohannes сравниваются оценки до и после текущего заряда.")
        else:
            doc.add_paragraph("Для Liu ориентиром служит минимум таблицы 7.1 отдельно для каждой метрики и группы, для Wang — среднее ошибок десяти архивных сетей. У Yohannes усреднение ошибок сетей и усреднение самих прогнозов дают разные ориентиры. Полные таблицы с моделями авторов и составом ReCharge приведены в приложении.")

    page(doc, "4  Различия между группами батарей")
    doc.add_paragraph("На основном тесте Peng средняя разница невелика. По отдельным группам меняются и её величина, и направление. На рисунке каждая пара точек относится к одним тестовым батареям. Чем левее точка, тем ниже ошибка.")
    doc.add_picture(str(files / "online_neural_blends/peng_current.png"), width=Inches(6.55))
    doc.add_paragraph("Рисунок 1. Ошибки ReCharge и локального повтора моделей Peng по 11 группам.", style="Caption")
    doc.add_heading("Три характерных результата", level=2)
    for unit, meaning in [
        ("XJTU-2C", "На двух ячейках при заряде током 2C авторский GBDT с признаками истории точнее по обеим метрикам."),
        ("XJTU-R2.5", "При переменном токе разряда ансамбль с Transformer точнее по обеим метрикам."),
        ("TJU-3", "На ячейках со смешанным катодом ReCharge немного снизил RMSE, но MAPE выросла."),
    ]:
        row = peng.loc[unit]
        p = doc.add_paragraph()
        p.add_run(unit + ". ").bold = True
        p.add_run(meaning + f" ReCharge — {fmt(row.our_rmse)} / {fmt(row.our_mape)}, повтор Peng — {fmt(row.author_rmse)} / {fmt(row.author_mape)}.")
    doc.add_paragraph("Peng публикует RMSE. Значения MAPE в этом сравнении получены при воспроизведении авторского метода. Опубликованная RMSE по каждой группе отдельно приведена в приложении.")

    page(doc, "5  Обсуждение и выводы")
    doc.add_heading("Что показал эксперимент", level=2)
    doc.add_paragraph("Подбор ансамбля по валидационным ячейкам снизил обе средние ошибки в основном online-сравнении. На отдельных режимах сильным ориентиром остаётся обычный градиентный бустинг. Для эксплуатации важны результаты на батареях с близким режимом работы, особенно когда в тестовой группе всего две ячейки.")
    doc.add_paragraph("В PI-KAN функция потерь связывает производную оценки SoH по возрасту с обучаемой скоростью изменения. На TJU B3 в сравнении с архивным Liu в смесь вошли PI-KAN (51%) и GRU (49%). RMSE смеси составила 1,013 п.п., у архивной сети — 0,520 п.п. По весу PI-KAN в ансамбле нельзя измерить пользу физического штрафа. Для этого требуется парный опыт с включённым и выключенным штрафом при одинаковой архитектуре.")
    doc.add_heading("Границы сравнения", level=2)
    doc.add_paragraph("У Liu и Wang совпали списки батарей разработки и теста в 11 группах. После сопоставления осталось по 66 751 общему циклу с проверенным SoH. На XJTU-2C в тесте Peng 750 строк, в пересечении с Liu — 732. Один и тот же ансамбль дал RMSE 1,029 и 1,022 п.п. соответственно. Авторская обработка у Liu и Wang использует полную запись, поэтому разницу определяют как архитектура, так и доступ к истории.")
    doc.add_paragraph("У Zhao батчи XJTU объединены в одну группу, как и батчи TJU. У Yohannes свои разбиения для восьми наборов. Публичные тесты уже изучались при разработке. Для вывода о переносе на новые батареи нужна независимая партия с заранее зафиксированными признаками и весами. Для неё следует показать ошибки отдельных ячеек и разброс между запусками.")
    doc.add_heading("Источники сравнения", level=2)
    for name, description, url in studies:
        source_link(doc.add_paragraph(f"{name} и соавт. {description}"), url)

    landscape = doc.add_section(WD_SECTION.NEW_PAGE)
    landscape.orientation = WD_ORIENT.LANDSCAPE
    landscape.page_width, landscape.page_height = Inches(11.69), Inches(8.27)
    landscape.left_margin = landscape.right_margin = Inches(.62)
    landscape.top_margin, landscape.bottom_margin = Inches(.54), Inches(.55)
    landscape.footer_distance = Inches(.23)
    ordered = [name for mode in ("online", "offline") for name in tables if f" · {mode}" in name]
    for index, name in enumerate(ordered, start=1):
        heading = doc.add_heading(f"Приложение А{index}   {name.replace(' · ', ' / ')}", level=1)
        heading.paragraph_format.page_break_before = index > 1
        data = tables[name]
        published = "paper_rmse" in data
        headers = ["Группа", "Модель авторов"] + (["RMSE статьи"] if published else []) + ["Автор\nRMSE / MAPE", "ReCharge\nRMSE / MAPE", "Модель или состав ансамбля ReCharge"]
        widths = [.98, 1.52] + ([.78] if published else []) + [1.22, 1.22, 4.7 if published else 5.48]
        doc.add_paragraph("RMSE указана в п.п. SoH, MAPE — в %. В каждой паре сравниваются авторский ориентир и ReCharge. Доля после названия компонента — его вес в прогнозе ансамбля.")
        rows = []
        for _, r in data.iterrows():
            composition = compositions[name][r.group].replace("`", "").replace("<br>", "\n")
            rows.append([r.group, r.author_model.replace("<br>", "\n"), *([fmt(r.paper_rmse)] if published else []), *metric_pairs(r), composition])
        table(doc, headers, rows, widths, size=9.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)


def create(files, figures, physics, out):
    if (files / "online_neural_blends/comparisons.csv").exists():
        current_report(files, out)
        return
    suite = files / "full_suite"
    tuned = pd.read_csv(files / "architecture_search/peng_tuned_comparison.csv").set_index("unit")
    cell_stack = pd.read_csv(suite / "peng_cell_medians.csv").query("model == 'cell_stack'").set_index("unit")
    tuned = tuned.join(cell_stack[["macro_rmse_pp", "macro_mape_pct"]].rename(columns={
        "macro_rmse_pp": "stack_rmse_pp", "macro_mape_pct": "stack_mape_pct"}))
    tabm = pd.read_csv(files / "peng_tabm/summary.csv").set_index(["model", "unit"])
    proposed = tabm.loc["new_cell_bagged"]
    tuned = tuned.join(proposed[["macro_rmse_pp", "macro_mape_pct"]].rename(columns={
        "macro_rmse_pp": "expanded_rmse_pp", "macro_mape_pct": "expanded_mape_pct"}))
    yoh = pd.read_csv(files / "yohannes_chemistries/summary.csv")
    hybrid = pd.read_csv(files / "yohannes_chemistries/refit_blend.csv")
    author = pd.read_csv(suite / "online_authors.csv")
    pooled = pd.read_csv(files / "author_refit/pgkan_online.csv")
    if (author.groupby("author").group.nunique().to_dict() != {"liu": 11, "pgkan": 11, "wang": 11}
            or len(author) != 33 or len(pooled) != 4 or set(pooled.group) != {"HUST", "MIT", "TJU", "XJTU"}):
        raise ValueError("The report requires 33 author comparisons and four pooled PGKAN datasets")
    matched = pd.read_csv(suite / "matched_modes.csv").query("role == 'blend'")
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin, section.right_margin = Inches(.88), Inches(.88)
    section.top_margin, section.bottom_margin = Inches(.78), Inches(.72)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11.5)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.1
    for name, size in (("Title", 25), ("Heading 1", 20), ("Heading 2", 14)):
        style = doc.styles[name]
        style.font.name, style.font.size = "Calibri", Pt(size)
        style.font.color.rgb = RGBColor.from_string("191F22")
    title = doc.styles["Title"]
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.font.underline = False
    border = title.element.find(qn("w:pPr")).find(qn("w:pBdr"))
    if border is not None:
        border.getparent().remove(border)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("ReCharge  ·  исследование SoH  ·  ").font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = "Оценка SoH по истории зарядки"
    doc.core_properties.author = "ReCharge"
    doc.add_heading("Оценка SoH по истории зарядки", level=0)
    doc.add_paragraph("Отчёт научному руководителю  ·  1 декабря 2026 года")
    followups = files / "peng_online_challenge"
    both = (tuned.expanded_rmse_pp.lt(tuned.single_rmse_pp) & tuned.expanded_mape_pct.lt(tuned.single_mape_pct)).sum()
    beats = tuned.expanded_rmse_pp.lt(tuned.peng_rmse_pp).sum()
    doc.add_paragraph(f"У смеси с TabM среди кандидатов средняя ошибка {fmt(tuned.expanded_rmse_pp.mean())} п.п. RMSE и {fmt(tuned.expanded_mape_pct.mean())}% MAPE. Обе метрики ниже одиночной модели из основной сетки на {both} из 11 групп. На {beats} группах RMSE ниже минимальной опубликованной ошибки Peng. Веса определены по батареям разработки.")
    if (followups / "trend_by_seed.csv").exists():
        doc.add_paragraph("В повторных опытах учёт похожих батарей снизил обе ошибки ансамбля на XJTU-RW и TJU-1. На XJTU-2C и XJTU-3C физический штраф на медленный тренд улучшил отдельную сеть. На этих группах действующий ансамбль остался точнее.")
    doc.add_heading("Задача и момент оценки", level=2)
    doc.add_paragraph("К концу зарядного участка оцениваем отношение измеренной разрядной ёмкости к номинальной ёмкости ячейки. Разрядная ёмкость нужна как метка для обучения и проверки. При выдаче оценки доступны характеристики заряда и история до этого цикла. Уровень заряда SoC и срок службы RUL в этом эксперименте не оцениваются.")
    doc.add_paragraph("Для Peng использованы 305 батарей разработки, 82 тестовые батареи и 68 119 тестовых циклов. На трёх фолдах целиком исключали батареи, подбирали архитектуру, гиперпараметры и коэффициенты ансамбля. Каждый финалист оценён на пяти зафиксированных обучающих контекстах размером до 2 048 строк. В пять запусков входят seed от 0 до 4.")
    doc.add_heading("Что добавляет смешивание моделей", level=2)
    rows = []
    for k, name in (("causal","Контроль с трендами"), ("single","Одиночная по валидации"),
                    ("blend","Последовательный подбор весов"), ("stack","Веса с исключением батарей"), ("expanded","Тот же подбор, в пуле есть TabM")):
        rows.append([name, fmt(tuned[k+"_rmse_pp"].mean()), fmt(tuned[k+"_mape_pct"].mean()),
                     str(int((tuned[k+"_rmse_pp"] < tuned.peng_rmse_pp).sum())) + " / 11"])
    table(doc, ["Метод", "RMSE, п.п.", "MAPE, %", "Ниже Peng"], rows, [3.25,1.15,1.1,1.15])
    doc.add_paragraph("У 11 групп одинаковый вес. Внутри группы сначала рассчитаны ошибки тестовых батарей, затем их среднее для каждого seed и медиана пяти запусков. RMSE измеряет среднеквадратическое отклонение в процентных пунктах SoH. MAPE показывает среднее абсолютное отклонение относительно измеренного SoH в процентах.")
    ci = pd.read_csv(suite / "tabm_paired_intervals.csv").query("model == 'new_cell_bagged' and reference == 'prior_causal' and metric == 'rmse_pp'").iloc[0]
    doc.add_paragraph(f"По сравнению с прежней смесью с трендами средняя RMSE изменилась на {fmt(ci.change)} п.п. При 2 000 повторных выборках целых тестовых батарей внутри каждой группы 95%-й интервал составил от {fmt(ci.lower_95)} до {fmt(ci.upper_95)} п.п. Нулевая разница входит в интервал.")

    if (files / "full_refit/liu.csv").exists():
        article_overview(doc, files)
    page(doc, "Online на разбиениях Peng")
    doc.add_paragraph("Для каждой строки приведены RMSE и MAPE. В статье Peng опубликована только RMSE. Авторский ориентир — наименьшая ошибка среди восьми конфигураций в группе. Он зависит от группы и может соответствовать разным моделям.")
    rows = [[g, fmt(r.peng_rmse_pp), pair(r,"single"), pair(r,"causal"), pair(r,"expanded")] for g,r in tuned.iterrows()]
    table(doc, ["Группа","Peng RMSE","Одиночная","С трендами","С кандидатом TabM"], rows, [1.40,1.05,1.35,1.40,1.50])
    doc.add_heading("Как читать разницу", level=2)
    g = tuned.gain_vs_peng_pct.idxmax()
    r = tuned.loc[g]
    doc.add_paragraph(f"Наибольшее относительное снижение RMSE последовательной смеси к статье получено на {g}. На {int(r.test_cells)} тестовых батареях смесь дала {fmt(r.blend_rmse_pp)} п.п., ориентир Peng — {fmt(r.peng_rmse_pp)} п.п. ({r.gain_vs_peng_pct:.1f}%). Для некоторых режимов XJTU в тесте только две батареи. Пять обучающих контекстов не увеличивают число независимых тестовых батарей.")
    batteries = pd.read_csv(suite / "peng_battery_effect.csv")
    count = (batteries.blend_rmse_pp.lt(batteries.single_rmse_pp) & batteries.blend_mape_pct.lt(batteries.single_mape_pct)).sum()
    doc.add_paragraph(f"Если рассматривать батареи по отдельности, смесь улучшила обе медианные ошибки у {count} из {len(batteries)} батарей относительно одиночной модели. Публичные тесты уже использовались командой. Проверка на новых ячейках нужна, чтобы оценить перенос.")
    authors = pd.read_csv(suite / "peng_article_refit.csv")
    fixed_wins = authors.tabm_stack_rmse_gain_pct.gt(0) & authors.tabm_stack_mape_gain_pct.gt(0)
    doc.add_paragraph(f"Для MAPE повторили 275 обучений GBDT/Ridge исходным кодом Peng и 165 оценок TabPFN. Если брать победителя таблицы 10 в каждой группе, смесь по батареям с кандидатом TabM точнее по обеим метрикам в {fixed_wins.sum()} группах. Это сравнение с пересчётом авторской модели. У статьи сохранено её исходное значение RMSE.")

    page(doc, "Что входит в ансамбли")
    doc.add_paragraph("Для каждой группы взяли прогнозы на отложенных батареях разработки. Повторяли подбор весов, каждый раз исключая одну батарею. Веса усреднили, оставили до пяти компонентов и оценили их доли повторно. В таблице указаны веса смеси, результаты которой приведены на предыдущей странице.")
    names = {"histgb_trend":"HistGB Trend", "histgb_l7":"HistGB 7 листьев", "histgb_l31":"HistGB 31 лист",
             "rbf_trend":"RBF Trend", "pi_rbf_trend":"PI-RBF Trend", "rbf_raw":"RBF Raw",
             "tabpfn_raw":"TabPFN Raw", "tabpfn_history":"TabPFN History", "tabm_history":"TabM History",
             "tabm_raw":"TabM Raw", "catboost_d4":"CatBoost d4", "catboost_d6":"CatBoost d6",
             "spline_raw":"Сплайн Raw", "spline_trend":"Сплайн Trend", "ridge_0.1":"Ridge α=0,1",
             "ridge_10":"Ridge α=10", "kan_16x1_data":"KAN 16×1", "wang_60x3_data":"MLP Wang 60×3"}
    plans = json.loads((files / "peng_tabm/weights.json").read_bytes())
    compositions = {p["unit"]: p["cell_bagged"] for p in plans}
    rows = []
    for group in tuned.index:
        weights = sorted(compositions[group].items(), key=lambda item: -item[1])
        rows.append([group, " · ".join(f"{names[k]} {v:.1%}".replace(".", ",") for k, v in weights)])
    table(doc, ["Группа","Компоненты и вес в итоговой смеси"], rows, [1.30,5.40])
    pi_groups = [r["unit"] for r in plans if "pi_rbf_trend" in r["cell_bagged"]]
    doc.add_paragraph(f"TabPFN вошёл в {sum(any(k.startswith('tabpfn_') for k in w) for w in compositions.values())} смесей, TabM — в {sum(r['tabm'] in r['cell_bagged'] for r in plans)}. Модель PI-RBF с физическим штрафом получила положительный вес в группах {', '.join(pi_groups)}.")
    penalty = pd.read_csv(physics).pivot(
        index="unit", columns="model", values=["macro_rmse_pp","macro_mape_pct"])
    helped = (penalty["macro_rmse_pp","pi_rbf_trend"] < penalty["macro_rmse_pp","rbf_trend"]) & (
        penalty["macro_mape_pct","pi_rbf_trend"] < penalty["macro_mape_pct","rbf_trend"])
    doc.add_paragraph(f"При одинаковых RBF-признаках и контекстах мягкий штраф за рост оценки между обучающими циклами снизил обе ошибки в {int(helped.sum())} из {len(helped)} групп. Исключения — {', '.join(helped.index[~helped])}. Наблюдаемая ёмкость иногда восстанавливается, поэтому штраф допускает локальный рост.")
    p = tuned.adjacent_training_pairs_median
    doc.add_paragraph(f"Ограничение Peng в 2 048 строк меняет число пар, доступных для физической регуляризации сети. В медианном контексте XJTU-2C остаются {int(p['XJTU-2C'])} соседних пар, в HUST — {int(p['HUST'])}, в MIT — {int(p['MIT'])}. На большой когорте разреженная выборка реже включает два соседних цикла одной ячейки.")

    if (followups / "trend_by_seed.csv").exists():
        online_followups(doc, followups, suite)
    if (followups / "xjtu_2c/phase_by_seed.csv").exists():
        cycle_comparison(doc, followups / "xjtu_2c")
    page(doc, "Цена доступа к будущей истории")
    doc.add_paragraph("На разбиениях Liu повторили подбор для десяти конфигураций в каждом из трёх режимов. Фолды, 81 входной признак, 18 эпох нейросетей, seed 42 и 68 158 тестовых циклов общие. Веса и гиперпараметры выбирались заново для каждого режима.")
    modes = ("online","offline_scaling","offline")
    def get_pair(r):
        return fmt(r.macro_rmse_pp) + " / " + fmt(r.macro_mape_pct)
    rows = []
    for g,frame in matched.groupby("group", sort=False):
        modescores = frame.set_index("mode")
        rows.append([g.replace("_"," "), *(get_pair(modescores.loc[m]) for m in modes)])
    table(doc, ["Группа","Online","Полный скейлер","Скейлер и возраст"], rows, [1.25,1.6,1.9,1.95])
    doc.add_paragraph("В online параметры масштаба получены на тренировочных батареях, возраст равен номеру цикла, делённому на 200. В среднем столбце границы масштаба и заполнение пропусков зависят от полной записи тестовой батареи. В последнем добавлен возраст, нормированный на длину этой записи. Для применения в эксплуатации эти две операции раскрывают будущую информацию.")
    incidence = matched.pivot(index="group", columns="mode", values=["macro_rmse_pp", "macro_mape_pct"])
    wins = ((incidence["macro_rmse_pp","offline"] < incidence["macro_rmse_pp","online"]) &
            (incidence["macro_mape_pct","offline"] < incidence["macro_mape_pct","online"])).sum()
    doc.add_paragraph(f"Полная история снизила обе тестовые ошибки в {wins} из 11 групп. Различия отражают также смену выбранного ансамбля. В отдельном контрольном опыте модель HistGB зафиксирована для всех вариантов нормировки.")

    page(doc, "Ошибки на тестовых батареях")
    doc.add_paragraph("Верхний график показывает ошибку нескольких правил выбора модели в строгом протоколе Peng. Нижний — эффект доступности истории при одинаковой процедуре подбора на разбиениях Liu. Чем левее точка, тем ниже ошибка.")
    for filename, caption in (("online_blend_refit.png", "Разбиения Peng. У статьи доступна только RMSE."),
                              ("matched_modes_refit.png", "Разбиения Liu. Каждая строка сравнивает одни и те же циклы.")):
        doc.add_picture(str(figures / filename), width=Inches(5.85))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph(caption, style="Caption")

    page(doc, "Помогает ли добавить TabM")
    doc.add_paragraph("TabM — нейросеть для табличных данных. Две внутренние ветви делят основные матрицы весов и обучаются одновременно. Мы усредняем их прогноз и включаем его в общий подбор весов. При включении TabM оставляем максимум три другие модели.")
    doc.add_paragraph("Обучили две конфигурации на одинаковых трёх фолдах по исходным батареям и повторно обучили победителя для каждого из пяти контекстов. Первая получает 17 признаков одного заряда, вторая — 81 признак с учётом истории. Архитектура и веса смеси выбраны до оценки на тесте.")
    rows = []
    for method, label in (("tabm","TabM отдельно"), ("old_greedy","Последовательная смесь"), ("new_greedy","Та же смесь с кандидатом TabM"),
                          ("old_cell_bagged","Веса по батареям"), ("new_cell_bagged","Веса по батареям с кандидатом TabM")):
        result = tabm.loc[method]
        rows.append([label, fmt(result.macro_rmse_pp.mean()), fmt(result.macro_mape_pct.mean())])
    table(doc, ["Метод", "RMSE, п.п.", "MAPE, %"], rows, [4.10,1.30,1.30])
    for newer, older, title in (("new_greedy", "old_greedy", "последовательного подбора"),
                                ("new_cell_bagged", "old_cell_bagged", "подбора с исключением батарей")):
        change = tabm.loc[newer][["macro_rmse_pp", "macro_mape_pct"]] - tabm.loc[older][["macro_rmse_pp", "macro_mape_pct"]]
        better = change.lt(-1e-7).all(axis=1)
        unchanged = change.abs().le(1e-7).all(axis=1)
        doc.add_paragraph(f"Для {title} добавление TabM в пул уменьшило обе ошибки в {better.sum()} группах из 11. В {unchanged.sum()} результаты совпали в пределах точности расчёта.")
    example = compositions["XJTU-R2.5"]
    description = ", ".join(f"{name} {weight:.1%}" for name, weight in sorted(example.items(), key=lambda item:-item[1]))
    doc.add_paragraph(f"На XJTU-R2.5 в смесь вошли {description}. RMSE после добавления TabM снизилась "
                      f"с {fmt(tabm.loc[('old_cell_bagged','XJTU-R2.5'),'macro_rmse_pp'])} до "
                      f"{fmt(tabm.loc[('new_cell_bagged','XJTU-R2.5'),'macro_rmse_pp'])} п.п. На HUST тот же алгоритм дал рост ошибки.")
    source_link(doc.add_paragraph("Gorishniy и др. TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling. ICLR, 2025."), "https://github.com/yandex-research/tabm")
    locks = {r["unit"]: r for r in json.loads((suite / "peng_cell_weights.json").read_bytes())}
    pair_err = locks["TJU-2"]["oof_top_pair"]
    doc.add_paragraph(f"Пример дополняющих моделей на TJU-2: ошибки {pair_err['models'][0]} и {pair_err['models'][1]} "
                      f"имели разный знак в {pair_err['opposite_sign_fraction']:.0%} наблюдений валидации, корреляция ошибок равна "
                      f"{fmt(pair_err['correlation'])}. В расчёте каждой батарее дали одинаковый вес. Это объясняет, почему у смешивания есть запас для снижения ошибки.")

    page(doc, "Восемь наборов Yohannes")
    doc.add_paragraph("На каждом авторском разбиении проверены три момента оценки. Для строки t доступны зарядки до t−1, либо весь завершённый заряд t. В авторском ретроспективном варианте дополнительно используется фильтрация по всей жизни батареи. Границы участка внутри текущего заряда для семи наборов зависят от полной зарядки.")
    rows = []
    for dataset, df in yoh.groupby("dataset", sort=False):
        df = df.set_index("mode")
        r = df.loc["offline"]
        rows.append([dataset, str(int(r.common_rows)), fmt(r.checkpoint_common_rmse_pp),
                     *(fmt(df.loc[m,"common_rmse_pp"]) for m in ("online","after_charge","offline"))])
    table(doc, ["Набор","Циклы","PI-EKAN ×10","До заряда","После","Offline"], rows, [1.28,.82,1.32,1.22,1.02,1.04])
    doc.add_paragraph("Показана RMSE на пересечении строк по идентификатору батареи и цикла. Для PI-EKAN усреднены прогнозы десяти авторских сетей. В статье усреднены ошибки отдельных сетей. Пересчёт архива воспроизвёл опубликованные средние по восьми химиям — 0,529 п.п. RMSE и 0,466% MAPE.")
    r = hybrid.query("dataset == 'LFP' and mode == 'offline'").iloc[0]
    if json.loads(r.weights) != {"IAW-PI-EKAN": 1.0}:
        raise ValueError("The SNL/LFP illustration must match validation selection")
    doc.add_paragraph(f"Дополнительно обучили авторскую PI-EKAN с seed 43 и разрешили включить её в ансамбль. На SNL/LFP в offline валидация выбрала одну PI-EKAN. RMSE составила {fmt(r.rmse_pp)} п.п. против {fmt(r.base_rmse_pp)} у табличной смеси.")
    hnei = pd.read_csv(files / "yohannes_chemistries/hnei_matched.csv").set_index("mode").loc["offline"]
    doc.add_paragraph(f"У HNEI конфигурация PS-BO даёт 1 199 меток. На фиксированном окне 30–70% воспроизвелись все 1 202 архивные метки и прогнозы десяти сетей. На этих циклах у смеси в offline {pair(hnei, 'shared')}, у среднего прогноза десяти авторских сетей {pair(hnei, 'shared_author_ensemble')}. RMSE снизилась, MAPE выросла.")
    doc.add_paragraph("На XJTU/NCM воспроизвелась и прежняя специализированная модель ReCharge, 0,494 п.п. RMSE и 0,416% MAPE на 2 536 циклах. Отдельную поправку для режима 3C команда ввела после просмотра ошибок открытого теста. На следующей странице приведена общая процедура для всех восьми наборов.")

    page(doc, "Смеси на восьми архивных тестах")
    matched_y = pd.read_csv(files / "yohannes_chemistries/matched_offline.csv")
    rows = []
    for _, record in matched_y.iterrows():
        rows.append([record.dataset, str(int(record.rows)), pair(record, "mean10_metrics"),
                     pair(record, "mean10_forecasts"), f"{fmt(record.rmse_pp)} / {fmt(record.mape_pct)}"])
    table(doc, ["Набор", "Циклы", "Среднее ошибок статьи", "Ансамбль авторов", "ReCharge"], rows,
          [1.20,.78,1.54,1.54,1.64])
    doc.add_picture(str(figures / "yohannes_matched_gain.png"), width=Inches(6.45))
    doc.paragraphs[-1].paragraph_format.space_before = Pt(6)
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Справа от нуля ошибка ReCharge ниже авторского ориентира.", style="Caption")
    wins = matched_y.rmse_pp.lt(matched_y.mean10_metrics_rmse_pp) & matched_y.mape_pct.lt(matched_y.mean10_metrics_mape_pct)
    doc.add_paragraph(f"Обе ошибки смеси ниже опубликованного среднего по десяти сетям для {wins.sum()} из восьми наборов. Для каждого прогноза здесь используется тот же тест, что в архиве авторов. Исходные веса Yohannes доступны по десяти seed, новый PI-EKAN обучен с seed 43.")
    doc.add_heading("Как выбраны компоненты", level=2)
    doc.add_paragraph("На валидационных ячейках сначала выбрали конфигурацию каждого семейства, затем проверили смесь и добавление заново обученного PI-EKAN. Эксперимент ограничивал размер ансамбля пятью моделями. Каждая химия имеет свой состав. Слабая прибавка на одной валидационной ячейке может исчезнуть на тестовых батареях.")

    page(doc, "Что можно сравнить со статьями")
    doc.add_paragraph("Заново обучены Wang PINN4SOH, Liu PIKAN и Zhao PGKAN с seed 42. Эти запуски дают сравнение конкретных реализаций. Средний результат статьи за десять запусков и ошибка отдельного обученного экземпляра отвечают на разные вопросы.")
    rows = []
    for name, stats in author.groupby("author"):
        rated = stats[stats.scored]
        won = rated.online_rmse_pp.lt(rated.author_rmse_pp) & rated.online_mape_pct.lt(rated.author_mape_pct)
        rows.append([name, str(len(rated))+" / "+str(len(stats)), str(int(won.sum())), str(int(stats.same_development_cells.sum()))])
    table(doc, ["Метод","Группы со сверкой меток","Online лучше по двум","Тот же состав разработки"], rows,[1.35,1.7,1.6,2.05])
    doc.add_paragraph("Ошибку считали при совпадении состава тестовых батарей, на общих циклах с одинаковой меткой. Допуск округления — 0,000025 п.п. Состав и объём обучения проверяются отдельно. В объединённом TJU одинаковые имена встречаются у разных ячеек. Полный идентификатор включает каталог химии и имя файла. Для PGKAN сводное сравнение по четырём наборам приведено на следующей странице.")
    mit = author[(author.author == "liu") & (author.group == "MIT")].iloc[0]
    cycle_count = f"{int(mit.shared_rows):,}".replace(",", " ")
    doc.add_paragraph(f"Пример MIT. На {cycle_count} общих циклах у итоговой смеси ReCharge в протоколе Peng {pair(mit, 'online')}, у PIKAN с seed 42 — {pair(mit, 'author')} (RMSE / MAPE). На следующей странице для PGKAN приведён отдельный опыт на его обучающем разбиении.")
    wang = pd.read_csv(files / "author_refit/wang_archive.csv")
    common_wins = wang.recharge_rmse_pp.lt(wang.wang_rmse_pp) & wang.recharge_mape_pct.lt(wang.wang_mape_pct)
    doc.add_paragraph(f"Отдельно сверили 110 архивных запусков Wang. Во всех совпали батареи и целевые значения. Ретроспективный ансамбль ReCharge улучшил обе ошибки относительно среднего по десяти сетям Wang в {common_wins.sum()} из {len(wang)} групп. В этом опыте известна полная история тестовой батареи.")
    doc.add_heading("Источники и воспроизведение", level=2)
    for line, url in (
        ("Peng. Deployable Self-Referenced Features for Cross-Cell Battery State-of-Health Estimation. Energies, 2026, таблица 10.", "https://doi.org/10.3390/en19204805"),
        ("Wang и др. Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis. Nature Communications, 2024.", "https://doi.org/10.1038/s41467-024-48779-z"),
        ("Liu и др. PIKAN, пакет USTC-AI4EEE/PIKAN, таблица 7.1.", "https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets"),
        ("Zhao и др. Interpretable physics-guided neural networks for state of health estimation of lithium-ion battery. Journal of Energy Storage, 2026.", "https://doi.org/10.1016/j.est.2026.124768"),
        ("Yohannes и др. Cross-chemistry battery state-of-health estimation from adaptive partial charging. Energy and AI, 2026.", "https://doi.org/10.1016/j.egyai.2026.100928"),
        ("ReCharge. Команда benchmarks.full_run воспроизводит обучение. В processed_results находятся таблицы с весами по группам.", "https://github.com/chessenjoyer/ReCharge")):
        source_link(doc.add_paragraph(line), url)

    page(doc, "Wang и PGKAN на сопоставимых разбиениях")
    rows = [[r.group, f"{int(r.dev_cells)} / {int(r.test_cells)}", int(r.matched_cycles), pair(r, "author"), pair(r, "online")]
            for _, r in pooled.iterrows()]
    table(doc, ["Набор","Разработка / тест","Общие циклы","PGKAN","Online ReCharge"], rows, [.87,1.36,1.2,1.57,1.70])
    doc.add_paragraph("Для TJU воспроизведён общий номинал PGKAN 3,5 А·ч и отдельный список тестовых батарей. На XJTU и TJU заново подбирали одну общую модель на датасет. Метрики рассчитаны по измеренному SoH для обоих методов.")
    doc.add_picture(str(figures / "wang_pgkan_comparison.png"), width=Inches(5.45))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("У Wang показаны среднее и стандартное отклонение десяти исходных запусков. Нижние панели сравнивают PGKAN и online ReCharge при общем разбиении.", style="Caption")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    p.add_argument("--results", type=Path, default=repo / "processed_results")
    p.add_argument("--figures", type=Path, default=repo / "Figures")
    p.add_argument("--physics", type=Path, help="Summary of the fixed RBF ablation")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    physics = args.physics or args.results / "architecture_search/peng_causal_physics.csv"
    create(args.results, args.figures, physics, args.output)
