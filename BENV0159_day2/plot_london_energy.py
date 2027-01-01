"""Day 2: map and plot 2011 London domestic energy totals."""

import json
import os
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from shapely.geometry import shape


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "BENV0159_day1"
INPUTS = Path(os.environ.get("BENV0159_DATA_DIR", ROOT.parent / "data"))
BOUNDARIES = INPUTS / "LSOA.geojson"
KEY = "lsoa_code"
STYLES = {
    "electricity": ("Electricity", ["#e1edf7", "#b7d6ec", "#76acd4", "#367eb6", "#154e81"]),
    "gas": ("Gas", ["#fbead7", "#f5c995", "#eea15d", "#cb652d", "#883915"]),
}
INK = "#203044"
MUTED = "#4e5c6b"
MISSING = "#9ca3af"


# 1. Read the two existing energy tables. Keep kWh in the source and plot in GWh.
def load_energy():
    datasets = {}
    for fuel in STYLES:
        path = DATA / f"london_2011_{fuel}_with_housing_and_spaces.csv"
        table = pd.read_csv(path, dtype={KEY: "string"})
        table["gwh"] = table[f"total_{fuel}_kwh"] / 1_000_000
        if not table[KEY].is_unique or table[KEY].isna().any():
            raise ValueError(f"Invalid LSOA key in {path.name}")
        datasets[fuel] = table[[KEY, "local_authority", "gwh"]]
    return datasets


# 2. Keep the matching 2011 boundaries, then project to British National Grid (metres).
def load_boundaries(codes):
    document = json.loads(BOUNDARIES.read_text(encoding="utf-8-sig"))
    features = [feature for feature in document["features"] if feature["properties"]["LSOA11CD"] in codes]
    frame = gpd.GeoDataFrame(
        {KEY: [feature["properties"]["LSOA11CD"] for feature in features]},
        geometry=[shape(feature["geometry"]) for feature in features],
        crs="EPSG:4326",
    )
    if not frame[KEY].is_unique or set(frame[KEY]) != codes:
        raise ValueError("The boundary and energy LSOA code sets differ.")
    return frame.to_crs("EPSG:27700")


def write_header(fig, title, subtitle):
    fig.text(0.06, 0.943, title, color=INK, fontsize=23, weight="bold")
    fig.text(0.06, 0.899, subtitle, color=MUTED, fontsize=11)


def save(fig, filename):
    fig.savefig(ROOT / filename, dpi=220, facecolor="white")
    plt.close(fig)


def map_decorations(ax, boroughs):
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    bar_x = xmin + (xmax - xmin) * 0.043
    bar_y = ymin + (ymax - ymin) * 0.055
    ax.plot([bar_x, bar_x + 10_000], [bar_y, bar_y], color=INK, linewidth=1.4)
    for distance in (0, 5_000, 10_000):
        x = bar_x + distance
        ax.plot([x, x], [bar_y - 340, bar_y + 340], color=INK, linewidth=1.2)
        ax.text(x, bar_y - 740, f"{distance // 1000}" + (" km" if distance == 10_000 else ""),
                ha="center", va="top", color=INK, fontsize=8)
    ax.annotate("N", xy=(0.065, 0.947), xytext=(0.065, 0.856), xycoords="axes fraction",
                ha="center", va="center", fontsize=10, color=INK, weight="bold",
                arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 1.25})
    for borough, label in {
        "Barnet": "Barnet",
        "Bromley": "Bromley",
        "Harrow": "Harrow",
        "Richmond upon Thames": "Richmond upon Thames",
        "Tower Hamlets": "Tower Hamlets",
        "Westminster": "Westminster",
    }.items():
        point = boroughs.geometry.loc[borough].representative_point()
        ax.text(point.x, point.y, label, ha="center", va="center", fontsize=7.5, color=INK,
                path_effects=[effects.withStroke(linewidth=2.4, foreground="white")])


# 3. Map each LSOA using five equal-frequency groups for each fuel separately.
def plot_maps(boundaries, datasets, boroughs):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.7))
    fig.subplots_adjust(left=0.045, right=0.96, top=0.824, bottom=0.235, wspace=0.10)
    write_header(
        fig, "Domestic energy use across London",
        "2011 total consumption by Lower Layer Super Output Area (LSOA)",
    )

    for ax, (fuel, (title, palette)) in zip(axes, STYLES.items()):
        joined = boundaries.merge(datasets[fuel], on=KEY, how="left", validate="one_to_one")
        values = joined["gwh"].dropna()
        classes, edges = pd.qcut(values, 5, labels=False, retbins=True)
        colours = pd.Series(MISSING, index=joined.index, dtype="object")
        colours.loc[classes.index] = classes.map(dict(enumerate(palette)))
        joined.plot(ax=ax, color=colours, edgecolor="#f8f8fa", linewidth=0.13)
        boroughs.boundary.plot(ax=ax, color="#46576a", linewidth=0.46, alpha=0.8)
        ax.set_title(f"{title}  |  {len(values):,} LSOAs with data", loc="left",
                     color=INK, fontsize=14, weight="bold", pad=14)
        map_decorations(ax, boroughs)
        ax.set_axis_off()
        handles = [
            Patch(facecolor=colour, edgecolor="none", label=f"{low:.2f}–{high:.2f}")
            for colour, low, high in zip(palette, edges[:-1], edges[1:])
        ]
        missing_count = int(joined["gwh"].isna().sum())
        if missing_count:
            handles.append(Patch(facecolor=MISSING, edgecolor="none", label=f"No data ({missing_count})"))
        ax.legend(handles=handles, title="Total consumption (GWh)", ncol=3, loc="upper left",
                  bbox_to_anchor=(0, -0.043), frameon=False, fontsize=9, title_fontsize=9,
                  borderaxespad=0, columnspacing=1.25, handlelength=1.35)
        print(title, "quintile edges (GWh):", np.round(edges, 4), "missing:", missing_count)

    fig.text(0.06, 0.100, "Each map has its own quintile thresholds. Legend limits are rounded.",
             color=MUTED, fontsize=9)
    fig.text(0.06, 0.072, "Thin lines: LSOAs. Darker outlines: local authorities. 1 GWh = 1 million kWh.",
             color=MUTED, fontsize=9)
    fig.text(0.06, 0.044, "Sources: DESNZ domestic energy statistics (2011); ONS 2011 LSOA boundaries.",
             color=MUTED, fontsize=9)
    save(fig, "01_london_lsoa_energy_maps.png")


# 4. Count LSOAs in equal-width bins. Share the x-axis so both fuels use the same unit and scale.
def plot_histograms(datasets):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharex=True)
    fig.subplots_adjust(left=0.095, right=0.96, top=0.745, bottom=0.24, wspace=0.26)
    write_header(fig, "Distribution of domestic energy use", "London LSOAs, 2011")
    bins = np.arange(0, 21.5, 0.5)
    for ax, (fuel, (title, palette)) in zip(axes, STYLES.items()):
        values = datasets[fuel]["gwh"].dropna()
        if values.min() < bins[0] or values.max() > bins[-1]:
            raise ValueError(f"The histogram bins do not cover {fuel}.")
        counts, _, _ = ax.hist(values, bins=bins, color=palette[3], edgecolor="white",
                               linewidth=0.45, zorder=3)
        if int(counts.sum()) != len(values):
            raise ValueError(f"Histogram count differs from valid {fuel} observations.")
        median = values.median()
        ax.axvline(median, color=INK, linestyle=(0, (4, 3)), linewidth=1.45,
                   label=f"Median {median:.2f} GWh", zorder=4)
        ax.legend(loc="upper right", frameon=False, fontsize=9)
        ax.set_title(f"{title}  |  n = {len(values):,}", loc="left", fontsize=14,
                     color=INK, weight="bold", pad=10)
        ax.set_xlim(0, 21)
        ax.set_xticks(np.arange(0, 21, 4))
        ax.set_xlabel("Total consumption per LSOA (GWh)", color=INK, labelpad=9)
        ax.set_ylabel("Number of LSOAs", color=INK)
        ax.grid(axis="y", color="#dfe5ed", linewidth=0.7, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#a0acba")
        ax.tick_params(colors=INK)
        print(title, "median (GWh):", round(median, 4), "highest bin count:", int(counts.max()))

    fig.text(0.075, 0.109, "The bins are 0.5 GWh wide in both panels. The vertical scales differ.",
             color=MUTED, fontsize=9)
    fig.text(0.075, 0.077, "The gas histogram excludes eight LSOAs with missing values.",
             color=MUTED, fontsize=9)
    fig.text(0.075, 0.045, "Source: DESNZ domestic energy statistics (2011).",
             color=MUTED, fontsize=9)
    save(fig, "02_london_lsoa_energy_histograms.png")


def main():
    datasets = load_energy()
    codes = set(datasets["electricity"][KEY])
    if set(datasets["gas"][KEY]) != codes:
        raise ValueError("Electricity and gas tables have different LSOA coverage.")
    boundaries = load_boundaries(codes)
    boroughs = boundaries.merge(datasets["electricity"][[KEY, "local_authority"]], on=KEY,
                                validate="one_to_one").dissolve(by="local_authority")
    plot_maps(boundaries, datasets, boroughs)
    plot_histograms(datasets)


if __name__ == "__main__":
    main()

