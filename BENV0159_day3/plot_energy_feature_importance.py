"""Measure held-out MAE increases when each housing feature is shuffled."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

from compare_electricity_linear_regression import FEATURES, load_electricity_split
from compare_gas_linear_regression import load_gas_split
from evaluate_electricity_test import ELECTRICITY_FOREST_SETTINGS
from evaluate_gas_test import GAS_FOREST_SETTINGS


FOLDER = Path(__file__).resolve().parent
N_REPEATS = 30
LABELS = {
    "households": "Household count",
    "central_heating_share": "Central heating share",
    "average_bedrooms_per_household": "Mean bedrooms per household",
    "no_usual_resident_share": "Share with no usual resident",
}


def measure_importance(fuel, data, settings):
    # 1. Refit the fixed forest on the original training set only.
    features = FEATURES["Four housing features"]
    target = f"total_{fuel}_kwh"
    train = data.loc[data["split"].eq("train")]
    test = data.loc[data["split"].eq("test")]
    x_test, y_test = test[features], test[target]
    model = RandomForestRegressor(random_state=42, n_jobs=4, **settings)
    model.fit(train[features], train[target])
    baseline = mean_absolute_error(y_test, model.predict(x_test))
    saved = pd.read_csv(FOLDER / f"{fuel}_test_metrics.csv").set_index("model")
    np.testing.assert_allclose(baseline, saved.loc["Tuned random forest", "test_mae_kwh"])

    # 2. Shuffle one test feature at a time and measure the increase in MAE.
    result = permutation_importance(
        model, x_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=N_REPEATS, random_state=42,
    )
    table = pd.DataFrame({
        "fuel": fuel,
        "feature": features,
        "test_lsoas": len(test),
        "baseline_mae_kwh": baseline,
        "mean_mae_increase_kwh": result.importances_mean,
        "std_mae_increase_kwh": result.importances_std,
    })
    table["mean_mae_increase_pct"] = 100 * table["mean_mae_increase_kwh"] / baseline
    table["std_mae_increase_pct"] = 100 * table["std_mae_increase_kwh"] / baseline
    return table.sort_values("mean_mae_increase_kwh", ascending=False)


def plot_importance(results):
    # 3. Compare the relative size of the error increases on a shared scale.
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.7), sharex=True)
    fig.subplots_adjust(left=0.32, right=0.94, top=0.77, bottom=0.185, hspace=0.51)
    ink, muted = "#203044", "#526173"
    fig.text(0.07, 0.931, "Housing features used by the energy models",
             fontsize=20, weight="bold", color=ink)
    fig.text(0.07, 0.886, "Permutation importance on held-out London LSOAs, 2011",
             fontsize=11, color=muted)
    maximum = (results["mean_mae_increase_pct"] + results["std_mae_increase_pct"]).max()
    minimum = min(0, (results["mean_mae_increase_pct"] - results["std_mae_increase_pct"]).min())
    for ax, (fuel, color) in zip(axes, (("electricity", "#367eb6"), ("gas", "#cb652d"))):
        rows = results.loc[results["fuel"].eq(fuel)]
        y = np.arange(len(rows))
        mean = rows["mean_mae_increase_pct"].to_numpy()
        std = rows["std_mae_increase_pct"].to_numpy()
        ax.barh(y, mean, color=color, height=0.59, zorder=3)
        ax.errorbar(mean, y, xerr=std, fmt="none", ecolor=ink, capsize=3, lw=1.1, zorder=4)
        for position, value, spread in zip(y, mean, std):
            ax.text(max(0, value + spread) + maximum * 0.014, position, f"{value:+.1f}%",
                    fontsize=9, color=ink, va="center")
        ax.set_yticks(y, rows["feature"].map(LABELS))
        ax.invert_yaxis()
        ax.set_title(f"{fuel.capitalize()}  |  {rows['test_lsoas'].iat[0]:,} test LSOAs",
                     loc="left", color=ink, weight="bold", fontsize=12, pad=8)
        ax.set_xlim(minimum - maximum * 0.01, maximum * 1.19)
        ax.axvline(0, color="#8392a4", lw=0.9)
        ax.grid(axis="x", color="#e1e6eb", linewidth=0.8, zorder=0)
        ax.tick_params(colors=ink, length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel("Change in test MAE after shuffling (% of baseline MAE)",
                        color=ink, labelpad=10)
    fig.text(0.07, 0.080, "Bar: mean of 30 shuffles. Whisker: ±1 standard deviation across shuffles.",
             fontsize=9, color=muted)
    fig.text(0.07, 0.050, "Each fuel is scaled to its own unshuffled test MAE.",
             fontsize=9, color=muted)
    fig.savefig(FOLDER / "energy_housing_feature_importance.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    results = pd.concat([
        measure_importance("electricity", load_electricity_split(), ELECTRICITY_FOREST_SETTINGS),
        measure_importance("gas", load_gas_split(), GAS_FOREST_SETTINGS),
    ], ignore_index=True)
    results.to_csv(FOLDER / "energy_housing_feature_importance.csv", index=False, float_format="%.6f")
    plot_importance(results)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
