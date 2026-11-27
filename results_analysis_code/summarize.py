from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "processed_results" / "comparison.csv")
    metrics = ["full_rmse", "full_mape"]
    print("RMSE (SoH percentage points), MAPE (%)")
    for name in ("incumbent", "best_grouped", "guarded", "previous_opt", "soft_opt"):
        selected = data.loc[data.recipe.eq(name), ["label", *metrics, "both_below_table"]]
        print(f"\n{name}")
        print(selected.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
