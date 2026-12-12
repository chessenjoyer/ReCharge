"""Display published measurements at their printed precision and count eligible comparisons."""
import numpy as np
import pandas as pd


METRICS = {"rmse": "paper_rmse_pp", "mape": "paper_mape_pct"}


def attach(tables, file):
    source = pd.read_csv(file)
    if source.duplicated(["protocol", "group"]).any():
        raise ValueError("Duplicate published comparison")
    for protocol, frame in tables.items():
        rows = source[source.protocol.eq(protocol)].drop(columns="protocol")
        # A published aggregate may have a different scope than a batch-level result.
        overall = rows[rows.group.eq("__overall__")]
        groups = rows[~rows.group.eq("__overall__")]
        if set(groups.group) - set(frame.group):
            raise ValueError(f"{protocol}: unexpected group in article source")
        out = frame.merge(groups, on="group", how="left", validate="one_to_one")
        if len(overall):
            out.attrs["paper_overall"] = overall.iloc[0].to_dict()
        tables[protocol] = out


def wang_test_scores(groups, file):
    """Keep local ID-based scores and use the authors' scorer for journal comparisons."""
    data = groups.set_index("group", verify_integrity=True).copy()
    scored = pd.read_csv(file).set_index("group", verify_integrity=True)
    if set(scored.index) != set(data.index):
        raise ValueError("Missing or unexpected Wang test groups")
    scored = scored.loc[data.index]
    if not data.single_model.equals(scored.single_model):
        raise ValueError("Wang's scorer used a different validation-selected single model")
    for metric in METRICS:
        np.testing.assert_array_equal(scored.matched, data.apply(lambda row: eligible(row, metric), axis=1))
        np.testing.assert_allclose(scored["paper_" + metric], data[METRICS[metric]], atol=1e-8, rtol=0)
        key = f"our_{metric}"
        data[f"local_{key}"] = data[key]
        for key in (key, f"single_{metric}"):
            np.testing.assert_allclose(scored["id_" + key], data[key], atol=1e-8, rtol=0)
            if not np.isfinite(scored[key]).all():
                raise ValueError(f"Wang's scorer did not produce all {key} values")
            data[key] = scored[key]
    return data.reset_index()


def eligible(row, metric):
    flag = row.get("comparable_" + metric)
    return pd.notna(flag) and flag in (True, "True", "true", 1) and pd.notna(row.get(METRICS[metric]))


def precision(row, metric):
    value = row.get("paper_" + metric + "_digits")
    return int(value) if pd.notna(value) else 4


def decimal(value, digits):
    return f"{value:.{digits}f}"


def tests(row, methods):
    result = [[] for _ in range(1 + len(methods))]
    for metric, column in METRICS.items():
        published = row.get(column, np.nan)
        digits = precision(row, metric)
        displays = [decimal(published, digits) if pd.notna(published) else "—"]
        scores = [row[f"{name}_{metric}"] for name in methods]
        displays.extend(decimal(v, 4) if pd.notna(v) else "—" for v in scores)
        # Compare at source precision when the paper is eligible; keep the two local
        # models at their own precision when the published task or split differs.
        comparable = eligible(row, metric)
        places = digits if comparable else 4
        ranked = {i + 1: round(float(v), places) for i, v in enumerate(scores) if pd.notna(v)}
        if comparable:
            ranked[0] = round(float(published), places)
        if len(set(ranked.values())) > 1:
            for i, value in ranked.items():
                if value == min(ranked.values()):
                    displays[i] = f"**{displays[i]}**"
        for i, text in enumerate(displays):
            result[i].append(text)
    pairs = [" / ".join(values) if any(v != "—" for v in values) else "—" for values in result]
    if all(pd.isna(row.get(column)) for column in METRICS.values()):
        pairs[0] = "—"
    elif not any(eligible(row, metric) for metric in METRICS):
        pairs[0] += " (reference only)"
    return pairs


def summary(groups, total):
    """Show an article aggregate, or the mean of fully matched published groups."""
    total = total.astype(object)
    total["paper_val_rmse_pp"] = total["paper_val_mape_pct"] = np.nan
    for metric, key in METRICS.items():
        total[key] = np.nan
        total[f"comparable_{metric}"] = False
        if groups.apply(lambda row: eligible(row, metric), axis=1).all():
            total[key] = groups[key].mean()
            total[f"comparable_{metric}"] = True
            total[f"paper_{metric}_digits"] = 4
    for name, value in groups.attrs.get("paper_overall", {}).items():
        if name.startswith(("paper_", "comparable_")):
            total[name] = value
    return total


def wins(groups, method):
    masks, better = {}, {}
    for metric, column in METRICS.items():
        masks[metric] = groups.apply(lambda r: eligible(r, metric) and pd.notna(r[f"{method}_{metric}"]), axis=1)
        better[metric] = groups.apply(lambda r: eligible(r, metric) and pd.notna(r[f"{method}_{metric}"]) and
            round(float(r[f"{method}_{metric}"]), precision(r, metric)) <
            round(float(r[column]), precision(r, metric)), axis=1)
    if masks["rmse"].equals(masks["mape"]) and masks["rmse"].any():
        return f"{int((better['rmse'] & better['mape']).sum())}/{int(masks['rmse'].sum())} · both"
    details = [f"{int(better[k].sum())}/{int(masks[k].sum())} · {k.upper()}" for k in METRICS if masks[k].any()]
    return "<br>".join(details) or "—"


# Archived CSV metadata stays unchanged for reproducibility.
_SOURCE_LABELS = {
    "Таблица 10": "Table 10",
    "Таблица 2": "Table 2",
    "Страница статьи": "Article",
    "Рис. 5": "Figure 5",
    "Приложение, табл. S4": "Supplementary Table S4",
    "Аннотация": "Abstract",
}
_SCOPE_NOTES = {
    "В каждой группе берём наименьшую": (
        "Each group uses the lowest reported test RMSE in Table 10, multiplied by 100 to give SoH "
        "percentage points. ReCharge calculates the mean across groups. The paper omits validation scores "
        "and MAPE here."
    ),
    "Для десяти групп архивные прогнозы": (
        "The original Wang predictions reproduce ten groups to the reported precision with the original "
        "segmentation and MAPE denominator."
    ),
    "Опубликован режим offline. В этой": (
        "The paper reports offline scores. This online comparison uses matched cycles and standard MAPE."
    ),
    "MIT: в таблице 2 напечатано": (
        "For MIT, Table 2 reports 0.74 / 0.65. The 23 rows of Table S6 yield 0.751 / 0.667, which the "
        "archived predictions support. The Table 2 result is for reference only."
    ),
    "Точные абсолютные значения для четырёх": (
        "Figures 5 and S1 do not give exact absolute scores for these four groups. The abstract reports a "
        "relative MAPE reduction."
    ),
    "В S4 признаки получены из": (
        "Table S4 uses the current charge. Estimates before charging use the preceding record and omit "
        "the first cycle."
    ),
    "Таблица S4 относится к исходному": (
        "Online normalization and feature selection differ from the original protocol in Table S4."
    ),
    "В S4 усреднены ошибки десяти": (
        "Table S4 averages ten runs' errors. This comparison scores the mean prediction of ten networks."
    ),
    "В таблице S4 приведено среднее": (
        "Table S4 averages ten runs' errors for the test cells in Table S1."
    ),
    "Общий результат, напечатанный в S4:": (
        "Table S4 reports the mean across eight datasets."
    ),
    "В доступной журнальной версии абсолютные": (
        "We could not verify absolute RMSE and MAPE for these groups in the journal article. The archival "
        "analysis covers Table 7.1 of the authors' repository."
    ),
    "MAPE 0,87% опубликована как общий": (
        "The abstract reports 0.87% MAPE across test cells and no overall RMSE. The ReCharge summary "
        "gives each of eleven groups equal weight."
    ),
}


def sources(data):
    notes = []
    references = data[["table", "source", "scope"]]
    if "paper_overall" in data.attrs:
        overall = data.attrs["paper_overall"]
        references = pd.concat([references, pd.DataFrame([{k: overall.get(k) for k in references}])])
    for row in references.drop_duplicates().itertuples(index=False):
        title, url, scope = row
        note = str(scope) if pd.notna(scope) else ""
        note = _SCOPE_NOTES.get(" ".join(note.split()[:5]), note)
        title = _SOURCE_LABELS.get(title, title)
        if pd.notna(url):
            note += f" [{title if pd.notna(title) else 'Source'}]({url})"
        if note.strip():
            notes.append(note.strip())
    return " ".join(notes) or "No published score could be verified for this split."
