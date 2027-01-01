"""Compare the electricity random forest with the two earlier baselines."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeRegressor

from compare_electricity_linear_regression import FEATURES, TARGET, prepare_electricity_cv


def compare_forest(train, folds, target, tree_max_depth, tree_min_samples_leaf):
    # 1. Reuse the same four features and the original five validation folds.
    x = train[FEATURES["Four housing features"]]
    y = train[target]
    models = {
        "Linear regression": LinearRegression(),
        "Tuned decision tree": DecisionTreeRegressor(
            max_depth=tree_max_depth, min_samples_leaf=tree_min_samples_leaf, random_state=42,
        ),
        "Random forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    # 2. Fit on four folds and measure MAE on the fifth, in turn.
    scores = {}
    for name, model in models.items():
        scores[name] = -cross_val_score(
            model, x, y, cv=folds, scoring="neg_mean_absolute_error", error_score="raise",
        )

    # 3. Compare the random forest with each benchmark in kWh and percent.
    table = pd.DataFrame(scores, index=pd.RangeIndex(1, len(folds) + 1, name="Fold"))
    means = table.mean()
    forest_mae = means["Random forest"]
    print(f"Training LSOAs: {len(train):,}")
    print(table.round(1).to_string())
    print("Mean validation MAE (kWh):")
    print(means.sort_values().round(1).to_string())
    for baseline in ("Linear regression", "Tuned decision tree"):
        difference = forest_mae - means[baseline]
        fold_wins = (table["Random forest"] < table[baseline]).sum()
        print(f"Forest vs {baseline}: {difference:+,.1f} kWh "
              f"({difference / means[baseline]:+.2%}); better in {fold_wins}/{len(folds)} folds")


def main():
    train, folds, held_out_count = prepare_electricity_cv()
    print(f"Held-out LSOAs: {held_out_count:,}")
    compare_forest(train, folds, TARGET, tree_max_depth=12, tree_min_samples_leaf=20)


if __name__ == "__main__":
    main()
