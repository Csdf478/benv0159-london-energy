"""Evaluate the three fixed electricity models on the held-out London LSOAs."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

from compare_electricity_linear_regression import FEATURES, TARGET, load_electricity_split


ELECTRICITY_FOREST_SETTINGS = {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 5}


def evaluate_test_models(data, target, output, tree_settings, forest_settings):
    # 1. Take the original training and test rows with the same four housing inputs.
    train = data.loc[data["split"].eq("train")]
    test = data.loc[data["split"].eq("test")]
    if not set(train["lsoa_code"]).isdisjoint(test["lsoa_code"]):
        raise ValueError("An LSOA appears in both training and testing.")
    features = FEATURES["Four housing features"]
    x_train, y_train = train[features], train[target]
    x_test, y_test = test[features], test[target]
    for values in (x_train, y_train, x_test, y_test):
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError("Missing or invalid values in an evaluation input.")

    # 2. Freeze the settings chosen in cross-validation, then train on all training rows.
    models = {
        "Linear regression": LinearRegression(),
        "Tuned decision tree": DecisionTreeRegressor(random_state=42, **tree_settings),
        "Tuned random forest": RandomForestRegressor(random_state=42, **forest_settings),
    }

    # 3. Predict the same held-out LSOAs, then compare with their actual totals.
    results = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        errors = y_test.to_numpy() - predictions
        mae = mean_absolute_error(y_test, predictions)
        rmse = root_mean_squared_error(y_test, predictions)
        np.testing.assert_allclose([mae, rmse], [np.abs(errors).mean(), np.sqrt(np.square(errors).mean())])
        results.append({"model": name, "test_mae_kwh": mae, "test_rmse_kwh": rmse})

    table = pd.DataFrame(results).set_index("model")
    table.to_csv(output, float_format="%.6f")
    print(f"Training LSOAs: {len(train):,}; test LSOAs: {len(test):,}")
    print(table.round(1).to_string())
    forest = table.loc["Tuned random forest"]
    for baseline in ("Linear regression", "Tuned decision tree"):
        baseline_metrics = table.loc[baseline]
        reduction = baseline_metrics - forest
        print(f"Forest vs {baseline} reduction: "
              f"MAE {reduction['test_mae_kwh']:+,.1f} kWh "
              f"({reduction['test_mae_kwh'] / baseline_metrics['test_mae_kwh']:+.2%}); "
              f"RMSE {reduction['test_rmse_kwh']:+,.1f} kWh "
              f"({reduction['test_rmse_kwh'] / baseline_metrics['test_rmse_kwh']:+.2%})")


def main():
    output = Path(__file__).resolve().with_name("electricity_test_metrics.csv")
    evaluate_test_models(
        load_electricity_split(), TARGET, output,
        tree_settings={"max_depth": 12, "min_samples_leaf": 20},
        forest_settings=ELECTRICITY_FOREST_SETTINGS,
    )


if __name__ == "__main__":
    main()
