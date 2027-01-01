"""Compare a default gas regression tree with the four-feature linear baseline."""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeRegressor

from compare_gas_linear_regression import FEATURES, TARGET, prepare_gas_cv


def main():
    # 1. Reuse the four inputs and exactly the same five gas validation folds.
    train, folds = prepare_gas_cv()
    features = FEATURES["Four housing features"]
    x = train[features]
    y = train[TARGET]
    models = {
        "Linear regression": LinearRegression(),
        "Default decision tree": DecisionTreeRegressor(random_state=42),
    }

    # 2. Fit each model on four folds and measure MAE on the remaining fold.
    validation_mae = {}
    for name, model in models.items():
        scores = cross_validate(
            model, x, y, cv=folds, scoring="neg_mean_absolute_error",
            return_estimator=True, return_train_score=True, error_score="raise",
        )
        validation_mae[name] = -scores["test_score"]
        print(f"{name} mean training MAE: {-scores['train_score'].mean():,.1f} kWh")
        if name == "Default decision tree":
            tree = scores["estimator"][0]
            root_feature = features[tree.tree_.feature[0]]
            first_fold_train_count = len(folds[0][0])
            print(f"Fold 1 tree: first split {root_feature} <= {tree.tree_.threshold[0]:.4f}; "
                  f"depth {tree.get_depth()}, {tree.get_n_leaves():,} leaves "
                  f"for {first_fold_train_count:,} training LSOAs")

    # 3. Compare positive MAEs. A positive difference means the tree did worse.
    table = pd.DataFrame(validation_mae, index=pd.RangeIndex(1, len(folds) + 1, name="Fold"))
    table["Tree minus linear"] = table["Default decision tree"] - table["Linear regression"]
    means = table.mean()
    tree_wins = table["Tree minus linear"].lt(0).sum()
    print(f"Gas training LSOAs with a target: {len(train):,}")
    print(table.round(1).to_string())
    print("Mean validation MAE (kWh):")
    print(means.round(1).to_string())
    print(f"Relative change: {means['Tree minus linear'] / means['Linear regression']:+.2%}; "
          f"tree better in {tree_wins}/{len(folds)} folds")


if __name__ == "__main__":
    main()
