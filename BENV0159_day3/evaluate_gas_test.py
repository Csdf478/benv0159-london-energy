"""Evaluate the three fixed gas models on the held-out London LSOAs."""

from pathlib import Path

from compare_gas_linear_regression import TARGET, load_gas_split
from evaluate_electricity_test import evaluate_test_models


GAS_FOREST_SETTINGS = {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5}


def main():
    output = Path(__file__).resolve().with_name("gas_test_metrics.csv")
    evaluate_test_models(
        load_gas_split(), TARGET, output,
        tree_settings={"max_depth": 12, "min_samples_leaf": 20},
        forest_settings=GAS_FOREST_SETTINGS,
    )


if __name__ == "__main__":
    main()
