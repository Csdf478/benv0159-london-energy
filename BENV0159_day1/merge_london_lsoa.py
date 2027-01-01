"""Day 1: match the Nomis housing census to 2011 domestic energy by LSOA."""

import os
from pathlib import Path

import pandas as pd


OUTPUT = Path(__file__).resolve().parent
INPUTS = Path(os.environ.get("BENV0159_DATA_DIR", OUTPUT.parent / "data"))
LSOA = "lsoa_code"

HOUSING_COLUMNS = {
    "geography code": LSOA,
    "geography": "census_area_name",
    "Central Heating: All categories: Type of central heating in household; measures: Value": "households",
    "Central Heating: Does not have central heating; measures: Value": "households_without_central_heating",
    "Central Heating: Does have central heating; measures: Value": "households_with_central_heating",
    "Central Heating: Occupancy rating (rooms) of -1 or less; measures: Value": "households_with_room_shortage",
    "Central Heating: Occupancy rating (bedrooms) of -1 or less; measures: Value": "households_with_bedroom_shortage",
    "Central Heating: Average household size; measures: Value": "average_household_size",
    "Central Heating: Average number of rooms per household; measures: Value": "average_rooms_per_household",
    "Central Heating: Average number of bedrooms per household; measures: Value": "average_bedrooms_per_household",
}


def load_london_energy(workbook, energy):
    # Excel row 5 contains headers, so pandas uses the zero-based index 4.
    data = pd.read_excel(INPUTS / workbook, sheet_name="2011", header=4)
    data.columns = [" ".join(name.split()) for name in data.columns]
    data = data.rename(columns={
        "Local authority code": "local_authority_code",
        "Local authority": "local_authority",
        "MSOA code": "msoa_code",
        "LSOA code": LSOA,
        "Lower layer super output area": "lsoa_name",
        "Number of meters": f"{energy}_meters",
        "Total consumption (kWh)": f"total_{energy}_kwh",
    })
    data[LSOA] = data[LSOA].astype("string").str.strip()
    london = data["local_authority_code"].astype("string").str.fullmatch(r"E09[0-9]{6}", na=False)
    valid_lsoa = data[LSOA].str.fullmatch(r"E010[0-9]{5}", na=False)
    columns = [
        LSOA, "lsoa_name", "local_authority_code", "local_authority", "msoa_code",
        f"{energy}_meters", f"total_{energy}_kwh",
    ]
    result = data.loc[london & valid_lsoa, columns].copy()
    print(f"{energy}: {len(result):,} rows, "
          f"{result['local_authority_code'].nunique()} London local authorities, "
          f"{result[LSOA].duplicated().sum()} duplicate LSOA codes, "
          f"{result[f'total_{energy}_kwh'].isna().sum()} missing totals")
    return result


def main():
    # 1. Read the national census CSV and keep the whole-area count for each LSOA.
    raw = pd.read_csv(INPUTS / "ks403ew_lsoa_2011.csv")
    print(f"Nomis CSV: {len(raw):,} rows, {len(raw.columns)} columns")
    census = raw.loc[
        raw["date"].eq(2011) & raw["Rural Urban"].eq("Total"), list(HOUSING_COLUMNS)
    ].rename(columns=HOUSING_COLUMNS)
    census[LSOA] = census[LSOA].astype("string").str.strip()
    census["central_heating_share"] = census["households_with_central_heating"].div(
        census["households"].where(census["households"].gt(0))
    )

    # 2. Identify London from the local-authority codes in the energy workbooks.
    electricity = load_london_energy("LSOA_domestic_elec_2010-2025.xlsx", "electricity")
    gas = load_london_energy("LSOA_domestic_gas_2010-2025.xlsx", "gas")
    london_codes = set(electricity[LSOA]) | set(gas[LSOA])
    housing_london = census.loc[census[LSOA].isin(london_codes)].copy()
    print(f"London housing: {len(housing_london):,} rows, "
          f"{housing_london[LSOA].duplicated().sum()} duplicate LSOA codes")

    # 3. For each fuel, keep its rows and append the housing columns by LSOA code.
    exports = []
    for fuel, energy_data in (("electricity", electricity), ("gas", gas)):
        joined = energy_data.merge(
            housing_london, on=LSOA, how="left", validate="one_to_one", indicator=True
        )
        matched = joined["_merge"].eq("both").sum()
        assert len(joined) == len(energy_data)
        print(f"{fuel}: {matched:,}/{len(joined):,} rows match the census")
        sample = joined.loc[joined[LSOA].eq("E01000907"), [
            LSOA, "lsoa_name", f"total_{fuel}_kwh", "households",
            "households_with_central_heating", "central_heating_share",
        ]]
        print(sample.to_string(index=False))
        exports.append((fuel, joined))

    # Keep the merge audit column and the original target units (kWh).
    for fuel, joined in exports:
        target_file = OUTPUT / f"london_2011_{fuel}_with_housing.csv"
        joined.to_csv(target_file, index=False, encoding="utf-8-sig")
        print(f"Saved: {target_file.name}")


if __name__ == "__main__":
    main()

