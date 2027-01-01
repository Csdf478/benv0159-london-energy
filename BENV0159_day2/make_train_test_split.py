"""Recreate the fixed 80/20 London LSOA split from sorted codes."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    folder = Path(__file__).resolve().parent
    data = folder.parent / "BENV0159_day1"
    electricity = pd.read_csv(data / "london_2011_electricity_with_housing_and_spaces.csv",
                              usecols=["lsoa_code"], dtype="string")
    gas = pd.read_csv(data / "london_2011_gas_with_housing_and_spaces.csv",
                      usecols=["lsoa_code"], dtype="string")
    codes = sorted(electricity["lsoa_code"])
    if not electricity.lsoa_code.is_unique or not gas.lsoa_code.is_unique or set(codes) != set(gas.lsoa_code):
        raise ValueError("Expected the same unique LSOA codes in both inputs.")
    _, test_codes = train_test_split(codes, test_size=0.20, random_state=42)
    split = pd.DataFrame({"lsoa_code": codes})
    split["split"] = split.lsoa_code.isin(test_codes).map({True: "test", False: "train"})
    split.to_csv(folder / "lsoa_train_test_split.csv", index=False)
    print(split["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
