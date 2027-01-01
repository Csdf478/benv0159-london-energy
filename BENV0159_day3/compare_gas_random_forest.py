"""Compare a 100-tree gas random forest on the original validation folds."""

from compare_electricity_random_forest import compare_forest
from compare_gas_linear_regression import TARGET, prepare_gas_cv


def main():
    train, folds = prepare_gas_cv()
    compare_forest(train, folds, TARGET, tree_max_depth=12, tree_min_samples_leaf=20)


if __name__ == "__main__":
    main()
