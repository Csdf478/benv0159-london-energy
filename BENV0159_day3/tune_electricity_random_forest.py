"""Tune the electricity random forest on the original five validation folds."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, cross_val_score

from compare_electricity_linear_regression import FEATURES, TARGET, prepare_electricity_cv


def run_forest_grid(train, folds, target, output):
    # 1. Use the same four inputs, target and validation folds as before.
    x = train[FEATURES["Four housing features"]]
    y = train[target]
    scoring = "neg_mean_absolute_error"
    linear_mae = -cross_val_score(
        LinearRegression(), x, y, cv=folds, scoring=scoring, error_score="raise"
    )

    # 2. Evaluate all settings, including the original 100-tree forest.
    grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [8, 16, None],
        "min_samples_leaf": [1, 5, 15],
    }
    search = GridSearchCV(
        RandomForestRegressor(random_state=42),
        grid, cv=folds, scoring=scoring, n_jobs=4, error_score="raise",
    )
    print(f"Training LSOAs: {len(train):,}")
    print("Evaluating 27 settings across five folds.", flush=True)
    search.fit(x, y)

    # 3. Export positive MAE in kWh for every setting and every fold.
    cv = search.cv_results_
    results = pd.DataFrame(cv["params"]).astype({"max_depth": "Int64"})
    results["mean_validation_mae_kwh"] = -cv["mean_test_score"]
    for fold in range(len(folds)):
        results[f"fold_{fold + 1}_mae_kwh"] = -cv[f"split{fold}_test_score"]
    ranked = results.sort_values("mean_validation_mae_kwh", kind="stable")
    ranked.to_csv(output, index=False, float_format="%.6f", na_rep="Unlimited")

    # 4. Compare the selected settings with both baselines on the same folds.
    default_mask = (
        results["n_estimators"].eq(100)
        & results["max_depth"].isna()
        & results["min_samples_leaf"].eq(1)
    )
    fold_columns = [f"fold_{fold + 1}_mae_kwh" for fold in range(len(folds))]
    default_mae = results.loc[default_mask, fold_columns].iloc[0].to_numpy(dtype=float)
    tuned_mae = ranked[fold_columns].iloc[0].to_numpy(dtype=float)
    comparison = pd.DataFrame(
        {"Linear regression": linear_mae, "Default forest": default_mae, "Tuned forest": tuned_mae},
        index=pd.RangeIndex(1, len(folds) + 1, name="Fold"),
    )
    means = comparison.mean()
    print(f"Best settings: {search.best_params_}")
    print(comparison.round(1).to_string())
    print("Mean validation MAE (kWh):")
    print(means.round(1).to_string())
    for baseline in ("Default forest", "Linear regression"):
        reduction = means[baseline] - means["Tuned forest"]
        wins = (comparison["Tuned forest"] < comparison[baseline]).sum()
        print(f"Reduction vs {baseline}: {reduction:,.1f} kWh "
              f"({reduction / means[baseline]:.2%}); better in {wins}/{len(folds)} folds")
    print("Top five settings:")
    print(ranked.iloc[:5, :4].round(1).to_string(index=False))


def main():
    train, folds, held_out_count = prepare_electricity_cv()
    print(f"Held-out LSOAs: {held_out_count:,}")
    output = Path(__file__).resolve().with_name("electricity_forest_grid_mae.csv")
    run_forest_grid(train, folds, TARGET, output)


if __name__ == "__main__":
    main()
