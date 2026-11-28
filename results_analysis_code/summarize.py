import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "processed_results"


def read_final():
    with (ROOT / "history_guard" / "comparison.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def print_final():
    rows = read_final()
    print("Matched article cycles | RMSE (SoH pp) / MAPE (%)")
    print(f"{'Group':<10} {'Article minima':>17} {'Previous ReCharge':>19} {'Final ReCharge':>17}  Both thresholds")
    for row in rows:
        values = [f"{float(row[f'{prefix}_rmse']):.4f} / {float(row[f'{prefix}_mape']):.4f}"
                  for prefix in ("paper", "previous", "new")]
        status = "yes" if row["meets_proposed_criterion"] == "True" else "no"
        print(f"{row['label']:<10} {values[0]:>17} {values[1]:>19} {values[2]:>17}  {status}")
    passed = sum(row["meets_proposed_criterion"] == "True" for row in rows)
    improved = sum(row["both_better_previous"] == "True" for row in rows)
    print(f"{passed}/{len(rows)} meet both thresholds; {improved}/{len(rows)} improved both previous errors.")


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
