"""Compare two linear regression feature sets for domestic gas consumption."""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from compare_electricity_linear_regression import FEATURES, ROOT, SPLIT


GAS_DATA = ROOT / "BENV0159_day1" / "london_2011_gas_with_housing_and_spaces.csv"
TARGET = "total_gas_kwh"


def load_gas_split():
    # Retain the existing assignments and keep rows with an observed gas target.
    gas = pd.read_csv(GAS_DATA, dtype={"lsoa_code": "string"})
    split = pd.read_csv(SPLIT, dtype={"lsoa_code": "string"})
    data = gas.merge(split, on="lsoa_code", how="left", validate="one_to_one")
    if not data["split"].isin(["train", "test"]).all():
        raise ValueError("Some gas rows have no valid train/test assignment.")
    valid = data.loc[data[TARGET].notna()].copy()
    valid["no_usual_resident_share"] = (
        valid["household_spaces_without_usual_residents"] / valid["household_spaces_total"]
    )
    return valid


def prepare_gas_cv():
    data = load_gas_split()
    train = data.loc[data["split"].eq("train")]
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(train))
    return train, folds


def main():
    # 2. Compare both feature sets on the same five gas validation folds.
    train, folds = prepare_gas_cv()
    scores = {}
    for label, columns in FEATURES.items():
        scores[label] = -cross_val_score(
            LinearRegression(), train[columns], train[TARGET], cv=folds,
            scoring="neg_mean_absolute_error", error_score="raise",
        )

    # 3. Read the error in kWh and compare the mean across folds.
    table = pd.DataFrame(scores, index=pd.RangeIndex(1, len(folds) + 1, name="Fold"))
    means = table.mean()
    improvement = means["Households only"] - means["Four housing features"]
    fold_wins = (table["Four housing features"] < table["Households only"]).sum()
    print(f"Gas training LSOAs with a target: {len(train):,}")
    print(table.round(1).to_string())
    print("Mean validation MAE (kWh):")
    print(means.round(1).to_string())
    print(f"Reduction: {improvement:,.1f} kWh ({improvement / means['Households only']:.2%}); "
          f"better in {fold_wins}/{len(folds)} folds")


if __name__ == "__main__":
    main()
