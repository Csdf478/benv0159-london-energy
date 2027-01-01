# Domestic electricity and gas consumption in London, 2011

Reproducibility code for a BENV0159 coursework analysis of 2011 domestic consumption across Greater London’s Lower Layer Super Output Areas (LSOAs). The pipeline joins the original data, recreates the held-out split, produces the figures, compares and tunes the models, and evaluates both fuels.

## Inputs

Create a `data/` folder beside `run_analysis.py` and place the following five files in it. The working copies are excluded from version control. To use another data directory, set the `BENV0159_DATA_DIR` environment variable to its absolute path before running the pipeline.

| Required filename | Source and selection |
| --- | --- |
| `LSOA_domestic_elec_2010-2025.xlsx` | [DESNZ electricity statistics](https://www.gov.uk/government/statistics/lower-and-middle-super-output-areas-electricity-consumption). Choose **LSOA domestic electricity 2010 to 2025** in Excel format. The code reads the 2011 sheet. |
| `LSOA_domestic_gas_2010-2025.xlsx` | [DESNZ gas statistics](https://www.gov.uk/government/statistics/lower-and-middle-super-output-areas-gas-consumption). Choose **LSOA domestic gas 2010 to 2025** in Excel format. The code reads the 2011 sheet. |
| `ks403ew_lsoa_2011.csv` | [Nomis KS403EW](https://www.nomisweb.co.uk/census/2011/ks403ew). Under **Download (.csv)**, select **super output areas - lower layer 2011**. Save the resulting CSV under this filename. |
| `qs417ew_lsoa_2011.csv` | [Nomis QS417EW](https://www.nomisweb.co.uk/census/2011/qs417ew). Under **Download (.csv)**, select **super output areas - lower layer 2011**. Save the resulting CSV under this filename. |
| `LSOA.geojson` | Use the ONS December 2011 LSOA boundary GeoJSON supplied with the BENV0159 Week 7 practical, named `LSOA.geojson`. It includes the polygon geometry and the `LSOA11CD` field. The boundary file is needed for the maps and histograms stage. See the [ONS digital boundary documentation](https://www.ons.gov.uk/methodology/geography/geographicalproducts/digitalboundaries) for the geographic products. |

Use the specified workbook editions and Census export geography to reproduce the reported results. The raw energy inputs use the 2011 worksheets, and the Census exports include the whole-area `Total` rows.

## Set up and run

Use Python 3.9 or 3.11. From the repository root, create and activate a virtual environment:

```sh
python -m venv .venv
```

On Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, run `source .venv/bin/activate`. Then run:

```sh
python -m pip install -r requirements.txt
python run_analysis.py
```

For a staged run, use these commands in order. Parameter searches take longer than the other stages.

```sh
python run_analysis.py prepare
python run_analysis.py maps
python run_analysis.py validation
python run_analysis.py test
```

The `maps` stage can be omitted when reproducing the model metrics without the boundary file. The `test` stage uses the settings selected in the report’s five-fold validation and includes the permutation importance figure.

## Outputs and checks

- `BENV0159_day1/`: joined electricity and gas tables, each with 4,835 London LSOAs before missing targets are excluded.
- `BENV0159_day2/`: the fixed LSOA split, the map panels and the histograms.
- `BENV0159_day3/`: the four grid-search result tables, the two final test-metric files, and the feature importance figure and data.

The original split contains 3,868 training and 967 test LSOAs. With unobserved gas totals excluded, the gas sample contains 3,862 training and 965 test LSOAs. With the original inputs, the tuned electricity and gas forests have test MAEs of approximately **327,211 kWh** and **1,074,561 kWh**, respectively. The corresponding RMSEs are approximately **528,960 kWh** and **1,441,805 kWh**. Small numerical differences may occur across platforms.
