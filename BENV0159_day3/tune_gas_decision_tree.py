"""Tune the gas decision tree on the original five gas validation folds."""

from pathlib import Path

from compare_gas_linear_regression import TARGET, prepare_gas_cv
from tune_electricity_decision_tree import run_tree_grid


def main():
    # Use the fixed gas training rows and reuse the same grid as the electricity tree.
    train, folds = prepare_gas_cv()
    output = Path(__file__).resolve().with_name("gas_tree_grid_mae.csv")
    run_tree_grid(train, folds, TARGET, output)


if __name__ == "__main__":
    main()
