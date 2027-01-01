"""Tune the gas random forest on the original five gas validation folds."""

from pathlib import Path

from compare_gas_linear_regression import TARGET, prepare_gas_cv
from tune_electricity_random_forest import run_forest_grid


def main():
    train, folds = prepare_gas_cv()
    output = Path(__file__).resolve().with_name("gas_forest_grid_mae.csv")
    run_forest_grid(train, folds, TARGET, output)


if __name__ == "__main__":
    main()
