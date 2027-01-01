"""Compare two linear regression feature sets on the same electricity folds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "BENV0159_day1" / "london_2011_electricity_with_housing_and_spaces.csv"
SPLIT = ROOT / "BENV0159_day2" / "lsoa_train_test_split.csv"
TARGET = "total_electricity_kwh"
FEATURES = {
    "Households only": ["households"],
    "Four housing features": [
        "households",
        "central_heating_share",
        "average_bedrooms_per_household",
        "no_usual_resident_share",
    ],
}


def load_electricity_split():
    # Attach the fixed assignment and calculate the row-level housing ratio.
    energy = pd.read_csv(DATA, dtype={"lsoa_code": "string"})
    split = pd.read_csv(SPLIT, dtype={"lsoa_code": "string"})
    data = energy.merge(split, on="lsoa_code", how="left", validate="one_to_one")
    if not data["split"].isin(["train", "test"]).all():
        raise ValueError("Some electricity rows have no valid train/test assignment.")
    data["no_usual_resident_share"] = (
        data["household_spaces_without_usual_residents"] / data["household_spaces_total"]
    )
    return data


def prepare_electricity_cv():
    data = load_electricity_split()
    train = data.loc[data["split"].eq("train")].reset_index(drop=True)
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(train))
    return train, folds, data["split"].eq("test").sum()


def main():
    train, folds, held_out_count = prepare_electricity_cv()
    y = train[TARGET]

    # 2. Reuse exactly the same five train/validation pairs for both models.
    fold_mae = {}
    estimators = {}
    for name, columns in FEATURES.items():
        x = train[columns]
        if not np.isfinite(x.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
            raise ValueError(f"Missing or invalid training values for {name}.")
        scores = cross_validate(
            LinearRegression(), x, y, cv=folds, scoring="neg_mean_absolute_error",
            return_estimator=True,
        )
        # scikit-learn reports scoring losses as negatives; MAE is positive.
        fold_mae[name] = -scores["test_score"]
        estimators[name] = scores["estimator"]

    # 3. Compare the five scores and their averages in the original unit, kWh.
    table = pd.DataFrame(fold_mae, index=pd.RangeIndex(1, 6, name="Fold"))
    table["MAE reduction"] = table.iloc[:, 0] - table.iloc[:, 1]
    means = table.mean()
    print(f"Electricity training LSOAs: {len(train):,}")
    print(f"Held-out LSOAs: {held_out_count:,}")
    print(table.round(1).to_string())
    print("Mean MAE (kWh):")
    print(means.round(1).to_string())
    print(f"Relative MAE reduction: {means.iloc[2] / means.iloc[0]:.2%}")

    # One real example from the first validation fold.
    _, validation = folds[0]
    row = train.iloc[[validation[0]]]
    actual = row[TARGET].iat[0]
    print(f"Example: {row['lsoa_name'].iat[0]} ({row['lsoa_code'].iat[0]}), actual {actual:,.1f} kWh")
    for name, columns in FEATURES.items():
        prediction = estimators[name][0].predict(row[columns])[0]
        print(f"{name}: predicted {prediction:,.1f}; absolute error {abs(actual - prediction):,.1f} kWh")


if __name__ == "__main__":
    main()

