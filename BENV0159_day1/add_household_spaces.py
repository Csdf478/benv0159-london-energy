"""Add the 2011 Nomis household-spaces data to both Day 1 energy tables."""

from pathlib import Path

import pandas as pd
from merge_london_lsoa import INPUTS


FOLDER = Path(__file__).resolve().parent
NOMIS_CSV = INPUTS / "qs417ew_lsoa_2011.csv"
KEY = "lsoa_code"
SPACE_COLUMNS = {
    "geography code": KEY,
    "Household Spaces: All categories: Household spaces; measures: Value": "household_spaces_total",
    "Household Spaces: Household spaces with at least one usual resident; measures: Value": "household_spaces_with_usual_residents",
    "Household Spaces: Household spaces with no usual residents; measures: Value": "household_spaces_without_usual_residents",
}


def main():
    # 1. Keep the 2011 whole-area figures and rename the columns used in the join.
    raw = pd.read_csv(NOMIS_CSV)
    spaces = raw.loc[
        raw["date"].eq(2011) & raw["Rural Urban"].eq("Total"), list(SPACE_COLUMNS)
    ].rename(columns=SPACE_COLUMNS)
    spaces[KEY] = spaces[KEY].astype("string").str.strip()
    if spaces[KEY].isna().any() or spaces[KEY].duplicated().any():
        raise ValueError("Expected one nonblank LSOA code per row in the housing data.")
    print(f"Nomis export: {len(raw):,} rows, {len(raw.columns)} columns.")

    # 2. Read the existing London-only tables and use their codes as the London list.
    energy_tables = {
        fuel: pd.read_csv(FOLDER / f"london_2011_{fuel}_with_housing.csv", dtype={KEY: "string"})
        for fuel in ("electricity", "gas")
    }
    london_codes = set(energy_tables["electricity"][KEY]) | set(energy_tables["gas"][KEY])
    spaces_london = spaces.loc[spaces[KEY].isin(london_codes)]
    print(f"London household spaces: {len(spaces_london):,} rows.")

    # 3. Append the three counts to each existing table and check the join.
    for fuel, energy in energy_tables.items():
        merged = energy.merge(
            spaces_london, on=KEY, how="left", validate="one_to_one",
            indicator="household_spaces_match",
        )
        matches = merged["household_spaces_match"].eq("both")
        if len(merged) != len(energy) or not matches.all():
            raise ValueError(f"{fuel}: unexpected row count or unmatched LSOA codes.")
        numeric_columns = list(SPACE_COLUMNS.values())[1:]
        if merged[numeric_columns].isna().any().any():
            raise ValueError(f"{fuel}: missing household-spaces counts.")
        total, with_residents, without_residents = numeric_columns
        if not merged[total].eq(merged[with_residents] + merged[without_residents]).all():
            raise ValueError(f"{fuel}: household-spaces counts do not add up.")
        print(f"{fuel}: {int(matches.sum()):,}/{len(energy):,} matched; "
              f"occupied spaces equal existing households for "
              f"{int(merged[with_residents].eq(merged['households']).sum()):,} rows.")
        print(merged.loc[merged[KEY].eq("E01000907"), [KEY, "lsoa_name", *numeric_columns]].to_string(index=False))
        output = FOLDER / f"london_2011_{fuel}_with_housing_and_spaces.csv"
        merged.to_csv(output, index=False, encoding="utf-8-sig")
        print(f"Saved: {output.name}")


if __name__ == "__main__":
    main()

