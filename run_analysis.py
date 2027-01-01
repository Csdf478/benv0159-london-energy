"""Run the reproducibility scripts in dependency order."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
STAGES = {
    "prepare": (
        "BENV0159_day1/merge_london_lsoa.py",
        "BENV0159_day1/add_household_spaces.py",
        "BENV0159_day2/make_train_test_split.py",
    ),
    "maps": ("BENV0159_day2/plot_london_energy.py",),
    "validation": (
        "BENV0159_day3/compare_electricity_linear_regression.py",
        "BENV0159_day3/compare_electricity_decision_tree.py",
        "BENV0159_day3/tune_electricity_decision_tree.py",
        "BENV0159_day3/compare_electricity_random_forest.py",
        "BENV0159_day3/tune_electricity_random_forest.py",
        "BENV0159_day3/compare_gas_linear_regression.py",
        "BENV0159_day3/compare_gas_decision_tree.py",
        "BENV0159_day3/tune_gas_decision_tree.py",
        "BENV0159_day3/compare_gas_random_forest.py",
        "BENV0159_day3/tune_gas_random_forest.py",
    ),
    "test": (
        "BENV0159_day3/evaluate_electricity_test.py",
        "BENV0159_day3/evaluate_gas_test.py",
        "BENV0159_day3/plot_energy_feature_importance.py",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *STAGES), nargs="?", default="all")
    choice = parser.parse_args().stage
    for stage in STAGES if choice == "all" else (choice,):
        for script in STAGES[stage]:
            print(f"Running {script}", flush=True)
            subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
