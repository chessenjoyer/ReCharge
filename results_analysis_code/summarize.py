import argparse
import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1] / "processed_results"
METRICS = ("rmse", "mape")
DISPLAY_COMPONENTS = {
    "Author_PIKAN_medium": "PIKAN Medium (авторы)",
    "CatBoost_history": "CatBoost по истории",
    "CatBoost_raw": "CatBoost по циклу",
    "ExtraTrees_history": "ExtraTrees по истории",
    "HistGB_physical": "HistGB с физ. признаками",
    "MLP_history": "MLP по истории",
    "Offline_HistGB_shallow": "HistGB по профилю",
    "Offline_PolyRidge": "Полиномиальный Ridge",
    "Offline_TrendKernel": "TrendKernel по полной записи",
    "PIKAN_Medium_retrained": "PIKAN Medium",
    "PIKAN_Opt_small_minibatch": "PIKAN Opt, малый батч",
    "PIKAN_Opt_soft_age": "PIKAN Opt soft-age",
    "ProfileCurveNeighbor1": "Профильный KNN-1",
    "ProfileCurveNeighbor3": "Профильный KNN-3",
    "ProfileCurveNeighbor3 + past11": "Профильный KNN-3 (сглаживание 11)",
    "ProfileSplineRidge": "Профильный Ridge со сплайнами",
    "RelativeAgeSpline": "Сплайн по возрасту",
}


def read_csv(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_final():
    return read_csv("history_guard/comparison.csv")


def read_best_observed():
    """Compare saved full-history runs on the matched test of Table 7.1."""
    configurations = {
        "XJTU_B1": "PIKAN · SmoothedMAPE",
        "XJTU_B2": "Ансамбль со сглаживанием",
        "XJTU_B3": "Ансамбль с поправкой смещения",
        "XJTU_B4": "Ансамбль с Ridge-калибровкой",
        "XJTU_B5": "Ансамбль с профильной калибровкой",
        "XJTU_B6": "Переносимый ансамбль",
        "TJU_B1": "Ансамбль со сглаживанием",
        "TJU_B2": "Гибрид профильного ансамбля и компактных моделей",
        "TJU_B3": "Профильный ансамбль",
        "MIT": "HistGB + ExtraTrees",
        "HUST": "Профильный ансамбль",
    }
    sources = {
        "full_history/all_model_metrics.csv": read_csv("full_history/all_model_metrics.csv"),
        "history_guard/smoothing_candidates.csv": read_csv("history_guard/smoothing_candidates.csv"),
    }
    nested = json.loads((ROOT / "full_history/displayed_recipe_components.json").read_text(encoding="utf-8"))
    results = []
    for row in read_final():
        label = row["label"]
        limits = [min(float(row[f"paper_{m}"]), float(row[f"exact_paper_{m}"])) for m in METRICS]
        reference = [float(row[f"new_{m}"]) for m in METRICS]
        candidates = [(reference, configurations[label], "history_guard/comparison.csv", row["source"],
                       row["reference_recipe"])]
        for source, records in sources.items():
            for record in records:
                if record["label"] != label:
                    continue
                for key in ("test_cells", "matched_rows"):
                    if record[key] != row[key]:
                        raise ValueError(f"{source}: {label} has different {key}")
                scores = [float(record[f"author_{m}"]) for m in METRICS]
                if not all(0 < score <= prev + 1e-12 for score, prev in zip(scores, reference)):
                    continue
                recipe = record["recipe"]
                run = record.get("run", "history_guard")
                model = recipe
                if recipe.startswith("profile_"):
                    share = 100 * float(recipe.removeprefix("profile_"))
                    model = f"Ансамбль с профильной поправкой {share:g}%"
                elif run == "full_history_profiles" and recipe.startswith("blend_top_"):
                    model = "Профильный ансамбль"
                candidates.append((scores, model, source, run, recipe))
        scores, model, source, run, recipe = min(
            candidates, key=lambda item: round(max(score / limit for score, limit in zip(item[0], limits)), 12)
        )
        adjustment = None
        if run.startswith("full_history_"):
            record = next(r for r in sources["full_history/all_model_metrics.csv"]
                          if (r["label"], r["run"], r["recipe"]) == (label, run, recipe)
                          and [float(r[f"author_{m}"]) for m in METRICS] == scores)
            weights = json.loads(record["weights_pct"])
        else:
            detail = nested[label]
            if (detail["run"], detail["recipe"]) != (run, recipe):
                raise ValueError(f"Component provenance differs from the selected recipe for {label}")
            weights = detail["weights_pct"]
            adjustment = detail["adjustment"]
        components = weights_text(weights)
        if adjustment:
            components += f". {adjustment}"
        paper = [float(row[f"paper_{m}"]) for m in METRICS]
        results.append(dict(
            label=label, model=model, components=components, source=source, run=run, recipe=recipe,
            paper_rmse=paper[0], paper_mape=paper[1], rmse=scores[0], mape=scores[1],
            gain_rmse=100 * (1 - scores[0] / paper[0]), gain_mape=100 * (1 - scores[1] / paper[1]),
            test_cells=int(row["test_cells"]), matched_rows=int(row["matched_rows"]),
        ))
    return results


def ru(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def weights_text(weights):
    entries = [(DISPLAY_COMPONENTS.get(name, name), float(weight)) for name, weight in weights.items() if weight]
    if not entries or abs(sum(weight for _, weight in entries) - 100.) > 1e-7:
        raise ValueError("Component weights must sum to 100%")
    if len(entries) == 1:
        return entries[0][0]
    return " + ".join(f"{name} {ru(weight, 2).rstrip('0').rstrip(',')}%" for name, weight in entries)


def table71_lines():
    lines = [
        "| Группа | Конфигурация ReCharge | Состав моделей | Минимумы статьи | ReCharge | Снижение к статье |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in read_best_observed():
        paper = " / ".join(ru(row[f"paper_{m}"], 2) for m in METRICS)
        ours = " / ".join(ru(row[m], 4) for m in METRICS)
        gains = " / ".join(f"{ru(row[f'gain_{m}'], 1)}%" for m in METRICS)
        label = row["label"].replace("_", " ")
        lines.append(f"| {label} | {row['model']} | {row['components']} | {paper} | **{ours}** | {gains} |")
    return lines


def ncm_comparison():
    results = {(row["selection"], row["model"]): row for row in read_csv("pi_ekan/ncm_full_history_comparison.csv")}
    selection = json.loads((ROOT / "pi_ekan/ncm_full_history_selection.json").read_text(encoding="utf-8"))
    reference = results["author_archive", "PI-EKAN (author archive)"]
    runs = len(selection["seeds"])
    mixed = next(row for row in read_csv("pi_ekan/ncm_refresh_comparison.csv")
                 if row["track"] == "full_profile" and row["selection"] == "validation_blend")
    mixed_lock = json.loads((ROOT / "pi_ekan/ncm_refresh_selection.json").read_text(encoding="utf-8"))
    mixed_weights = mixed_lock["tracks"]["full_profile"]["weights"]
    smooth = next(row for row in read_csv("pi_ekan/ncm_record_smoothing_comparison.csv") if row["model"] == "Blend")
    smooth_lock = json.loads((ROOT / "pi_ekan/ncm_record_smoothing_selection.json").read_text(encoding="utf-8"))
    smooth_weights = smooth_lock["weights"]
    rows = [
        ("ReCharge · смесь с профилем", weights_text({name: 100 * weight for name, weight in mixed_weights.items()
                                                     if weight > 0}), mixed, True),
        ("ReCharge · сглаживание всей кривой", weights_text({name: 100 * weight for name, weight in smooth_weights.items()
                                                            if weight > 0}), smooth, True),
    ]
    for name, label in (("FullHistoryPITransformer", "PI-Transformer"), ("FullHistoryTransformer", "Transformer")):
        rows.append((f"ReCharge · {label} с профилем", f"{label} ×{runs}, вход полного профиля",
                     results["neural", name], True))
    rows.extend([
        ("IAW-PI-EKAN, архив", "IAW-PI-EKAN ×10", reference, False),
        ("E-KAN, архив", "E-KAN ×10", results["author_archive", "EKAN (author archive)"], False),
    ])
    return rows


def pi_ekan_lines():
    rows = ncm_comparison()
    reference = next(row for name, _, row, _ in rows if name == "IAW-PI-EKAN, архив")
    lines = [
        "| Модель | Состав моделей | История | RMSE, п.п. SoH | MAPE, % | Снижение RMSE / MAPE |",
        "|---|---|---|---:|---:|---:|",
    ]
    best_rmse = min(float(row["rmse"]) for _, _, row, _ in rows)
    best_mape = min(float(row["mape"]) for _, _, row, _ in rows)
    for name, members, row, ours in rows:
        scope = "Полная запись" if ours else "Протокол авторов"
        rmse, mape = (float(row[m]) for m in METRICS)
        gains = "—"
        if ours:
            gains = " / ".join(f"{ru(100 * (1 - float(row[m]) / float(reference[m])), 1)}%" for m in METRICS)
        rmse_text = f"**{ru(rmse, 4)}**" if rmse == best_rmse else ru(rmse, 4)
        mape_text = f"**{ru(mape, 4)}**" if mape == best_mape else ru(mape, 4)
        lines.append(f"| {name} | {members} | {scope} | {rmse_text} | {mape_text} | {gains} |")
    archived = [row for row in read_csv("pi_ekan/article_runs.csv") if row["model"] == "PI-EKAN"]
    rmse, mape = (mean(float(row[m]) for row in archived) for m in METRICS)
    lines.append(f"| IAW-PI-EKAN, ориентир статьи | Среднее метрик {len(archived)} запусков | Протокол авторов | {ru(rmse)} | {ru(mape)} | — |")
    return lines


def ncm_liu_reference_lines():
    lines = [
        "| Режим в таблице Liu | Модель ReCharge | RMSE, п.п. SoH | MAPE Liu, % |",
        "|---|---|---:|---:|",
    ]
    names = {"XJTU_B1": "XJTU B1 · 2C", "XJTU_B2": "XJTU B2 · 3C", "XJTU_B3": "XJTU B3 · R2.5"}
    for row in read_best_observed():
        if row["label"] in names:
            lines.append(f"| {names[row['label']]} | {row['model']} | {ru(row['rmse'], 4)} | {ru(row['mape'], 4)} |")
    return lines


def print_final():
    rows = read_best_observed()
    print("Matched article cycles | RMSE (SoH pp) / MAPE (%)")
    print(f"{'Group':<10} {'Article minima':>17} {'ReCharge':>17}  Source and recipe")
    for row in rows:
        paper = f"{row['paper_rmse']:.4f} / {row['paper_mape']:.4f}"
        ours = f"{row['rmse']:.4f} / {row['mape']:.4f}"
        print(f"{row['label']:<10} {paper:>17} {ours:>17}  {row['run']} / {row['recipe']}")


def print_legacy():
    import pandas as pd

    data = pd.read_csv(ROOT / "comparison.csv")
    metrics = ["full_rmse", "full_mape"]
    print("RMSE (SoH percentage points), MAPE (%)")
    for name in ("incumbent", "best_grouped", "guarded", "previous_opt", "soft_opt"):
        selected = data.loc[data.recipe.eq(name), ["label", *metrics, "both_below_table"]]
        print(f"\n{name}")
        print(selected.round(5).to_string(index=False))


def print_published(scope):
    with (ROOT / "neural_benchmark" / "same_features.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    if scope == "article":
        print("Matched article rows · RMSE (SoH pp), MAPE (%)")
        print(f"{'Group':<10} {'RMSE':>9} {'MAPE':>9} {'RMSE limit':>12} {'MAPE limit':>12} {'Both below':>11}  Input history")
        for row in rows:
            passed = row["both_below"].lower() == "true"
            print(f"{row['label']:<10} {float(row['author_rmse']):>9.4f} {float(row['author_mape']):>9.4f} "
                  f"{float(row['rmse_limit']):>12.4f} {float(row['mape_limit']):>12.4f} "
                  f"{'yes' if passed else 'no':>11}  {row['track']}")
        print(f"Both errors below the published limits in {sum(r['both_below'].lower() == 'true' for r in rows)} of {len(rows)} groups.")
    else:
        print("All observable test cycles · RMSE (SoH pp), standard MAPE (%)")
        print(f"{'Group':<10} {'Cycles':>9} {'RMSE':>9} {'MAPE':>9}  Input history")
        for row in rows:
            print(f"{row['label']:<10} {int(row['full_rows']):>9} {float(row['full_rmse']):>9.4f} "
                  f"{float(row['full_mape']):>9.4f}  {row['track']}")


def main():
    parser = argparse.ArgumentParser(description="Read the saved ReCharge benchmark tables.")
    parser.add_argument("--table", choices=("final", "article", "all-cycles", "legacy"), default="legacy",
                        help="Choose the current comparison, previous article comparison, all-cycle results, or earlier ensembles.")
    args = parser.parse_args()
    if args.table == "legacy":
        print_legacy()
    elif args.table == "final":
        print_final()
    else:
        print_published(args.table)


if __name__ == "__main__":
    main()
