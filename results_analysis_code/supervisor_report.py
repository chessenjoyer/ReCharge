"""Generate the supervisor report from the released comparison tables."""

from pathlib import Path
import argparse

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from results_analysis_code.article_tables import article_blends, article_tables, summary_rows
from results_analysis_code.word_tables import fmt, page, source_link, table


def metric_pairs(row):
    """Keep the README precision and highlight each smaller displayed error."""
    result = [[], []]
    for metric in ("rmse", "mape"):
        a, b = [fmt(row[prefix + "_" + metric]) for prefix in ("author", "our")]
        for i, (value, other) in enumerate(((a, b), (b, a))):
            result[i].append(f"**{value}**" if float(value.replace(",", ".")) < float(other.replace(",", ".")) else value)
    return [" / ".join(parts) for parts in result]


def new_document():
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
    return doc


def introduction(doc, peng):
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


def methods(doc):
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


def summary_tables(doc, tables):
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


def peng_results(doc, files, peng):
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


def discussion(doc):
    studies = [
        ("Peng", "Energies, 2026. Признаки, доступные на момент оценки, и сравнение GBDT и TabPFN, таблица 10.", "https://www.mdpi.com/1996-1073/19/20/4805"),
        ("Liu", "Journal of Energy Storage, 2026. Физически информированная сеть PIKAN, таблица 7.1.", "https://doi.org/10.1016/j.est.2026.120860"),
        ("Wang", "Nature Communications, 2024. PINN4SOH и признаки зарядной кривой.", "https://doi.org/10.1038/s41467-024-48779-z"),
        ("Zhao", "Journal of Energy Storage, 2026. PGKAN на четырёх коллекциях ячеек.", "https://doi.org/10.1016/j.est.2026.124768"),
        ("Yohannes", "Energy and AI, 2026. IAW-PI-EKAN для нескольких химических составов.", "https://doi.org/10.1016/j.egyai.2026.100928"),
    ]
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


def appendix(doc, tables, compositions):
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


def current_report(files, out):
    tables = article_tables(files)
    peng = tables["Peng · online"].set_index("group")
    doc = new_document()
    introduction(doc, peng)
    methods(doc)
    summary_tables(doc, tables)
    peng_results(doc, files, peng)
    discussion(doc)
    appendix(doc, tables, article_blends(tables, files))
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)


def create(files, figures, physics, out):
    if (files / "online_neural_blends/comparisons.csv").exists():
        current_report(files, out)
    else:
        from results_analysis_code.legacy_supervisor_report import create_legacy_report

        create_legacy_report(files, figures, physics, out)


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
