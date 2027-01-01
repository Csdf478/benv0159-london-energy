"""Compare a default regression tree with the four-feature linear baseline."""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeRegressor

from compare_electricity_linear_regression import FEATURES, TARGET, prepare_electricity_cv


def main():
    # 1. Reuse the original training rows, feature order and fold assignments.
    train, folds, held_out_count = prepare_electricity_cv()
    features = FEATURES["Four housing features"]
    x = train[features]
    y = train[TARGET]
    models = {
        "Linear regression": LinearRegression(),
        "Decision tree": DecisionTreeRegressor(random_state=42),
    }

    # 2. Fit both models on four folds at a time and score the fifth.
    fold_mae = {}
    for name, model in models.items():
        scores = cross_validate(
            model, x, y, cv=folds, scoring="neg_mean_absolute_error",
            return_train_score=True, return_estimator=True, error_score="raise",
        )
        fold_mae[name] = -scores["test_score"]
        print(f"{name} mean training MAE: {-scores['train_score'].mean():,.1f} kWh")
        if name == "Decision tree":
            tree = scores["estimator"][0]
            root_feature = features[tree.tree_.feature[0]]
            print(f"Fold 1 tree: first split {root_feature} <= {tree.tree_.threshold[0]:.4f}; "
                  f"depth {tree.get_depth()}, {tree.get_n_leaves():,} leaves")

    # 3. Positive differences mean the tree's average error is larger.
    table = pd.DataFrame(fold_mae, index=pd.RangeIndex(1, len(folds) + 1, name="Fold"))
    table["Tree minus linear"] = table["Decision tree"] - table["Linear regression"]
    means = table.mean()
    print(f"Training LSOAs: {len(train):,}; held-out LSOAs: {held_out_count:,}")
    print(table.round(1).to_string())
    print("Mean validation MAE (kWh):")
    print(means.round(1).to_string())
    print(f"Relative change: {means['Tree minus linear'] / means['Linear regression']:+.2%}")


if __name__ == "__main__":
    main()
