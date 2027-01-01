"""Tune the electricity tree on the same five folds as the linear baseline."""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeRegressor

from compare_electricity_linear_regression import FEATURES, TARGET, prepare_electricity_cv


def run_tree_grid(train, folds, target, output):
    # 1. Use the same training rows, four features and validation folds.
    x = train[FEATURES["Four housing features"]]
    y = train[target]
    scoring = "neg_mean_absolute_error"
    linear_mae = -cross_val_score(
        LinearRegression(), x, y, cv=folds, scoring=scoring, error_score="raise"
    )

    # 2. Try every combination of the two tree settings.
    grid = {
        "max_depth": [3, 5, 8, 12, None],
        "min_samples_leaf": [1, 5, 10, 20, 40],
    }
    search = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        grid,
        scoring=scoring,
        cv=folds,
        error_score="raise",
    )
    search.fit(x, y)

    # 3. Convert negative scores back to MAE and save all 25 comparisons.
    cv = search.cv_results_
    results = pd.DataFrame({
        "max_depth": [p["max_depth"] if p["max_depth"] is not None else "Unlimited" for p in cv["params"]],
        "min_samples_leaf": [p["min_samples_leaf"] for p in cv["params"]],
        "mean_validation_mae_kwh": -cv["mean_test_score"],
    })
    for fold_index in range(len(folds)):
        results[f"fold_{fold_index + 1}_mae_kwh"] = -cv[f"split{fold_index}_test_score"]
    results["difference_from_linear_kwh"] = results["mean_validation_mae_kwh"] - linear_mae.mean()
    ranked = results.sort_values("mean_validation_mae_kwh", kind="stable")
    ranked.to_csv(output, index=False, float_format="%.6f")

    # 4. Compare the selected tree with the default tree and the linear model.
    default = results.loc[
        results["max_depth"].eq("Unlimited") & results["min_samples_leaf"].eq(1),
        "mean_validation_mae_kwh",
    ].iat[0]
    tuned = -search.best_score_
    print(f"Training LSOAs: {len(train):,}")
    print(f"Best settings: {search.best_params_}")
    print(f"Default tree MAE: {default:,.1f} kWh")
    print(f"Tuned tree MAE: {tuned:,.1f} kWh")
    print(f"Linear regression MAE: {linear_mae.mean():,.1f} kWh")
    print(f"Change from default tree: {(tuned - default) / default:+.2%}")
    print(f"Change from linear regression: {(tuned - linear_mae.mean()) / linear_mae.mean():+.2%}")
    print("Top six settings:")
    print(ranked.iloc[:6, :3].round(1).to_string(index=False))
    print("Mean validation MAE for every combination (kWh):")
    print(results.pivot(index="max_depth", columns="min_samples_leaf",
                        values="mean_validation_mae_kwh").round(0).to_string())
    print("Selected tree and linear regression by fold (kWh):")
    print(pd.DataFrame({
        "Linear": linear_mae,
        "Tuned tree": ranked.iloc[0, 3:3 + len(folds)].to_numpy(dtype=float),
    }, index=range(1, len(folds) + 1)).round(1).to_string())


def main():
    train, folds, held_out_count = prepare_electricity_cv()
    print(f"Held-out LSOAs: {held_out_count:,}")
    output = Path(__file__).resolve().with_name("electricity_tree_grid_mae.csv")
    run_tree_grid(train, folds, TARGET, output)


if __name__ == "__main__":
    main()
