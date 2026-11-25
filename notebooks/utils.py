"""Helper functions shared by the notebooks of the project.

Only what is used by more than one notebook lives here: paths and constants, the
readers of the ISTAT files, the definition of the socioeconomic indicators, the
exclusion log, the green-space geometry, a few statistics and the plotting functions
(same colours and legends in every figure).
"""

import textwrap
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
import shapely
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, RegularPolygon

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"
for folder in (INTERIM, PROCESSED, FIGURES, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)

CENSUS_ZIP = RAW / "istat" / "Comuni_2023.zip"
BASES_ZIP = RAW / "istat" / "R12_21.zip"
IDISE_ZIP = RAW / "istat" / "Roma_IDISE_2021.zip"

# ---------------------------------------------------------------- constants
CRS = "EPSG:32632"  # WGS 84 / UTM 32N, the reference system of the ISTAT bases
ROME = 58091  # PRO_COM of Rome
MIN_RESIDENTS = 50  # minimum residents of a section (main analysis)
MIN_RESIDENTS_SENSITIVITY = [20, 100]
SEED = 42

PUBLIC_GREEN, PRIVATE_GREEN, UNKNOWN_GREEN = "14110", "14120", "14130"
GREEN_LABELS = {PUBLIC_GREEN: "public", PRIVATE_GREEN: "private", UNKNOWN_GREEN: "unknown access"}
# other Urban Atlas classes used only in the scenarios of notebook 07
VACANT_LAND, FORESTS, GRASSLAND = "13400", "31000", "32000"


# ---------------------------------------------------------------- ISTAT readers
def read_census():
    """Permanent census 2023 by census section, Rome (data and record layout)."""
    with zipfile.ZipFile(CENSUS_ZIP) as z:
        sheets = pd.read_excel(z.open("Comuni_2023/Roma_2023_sezioni.xlsx"), sheet_name=None)
    data = sheets["Roma_2023_sezioni"]
    return data, sheets["Tracciato"]


def read_sections():
    """Polygons of the 2021 census sections of Rome (territorial bases 2021)."""
    return pyogrio.read_dataframe(f"/vsizip/{BASES_ZIP}/SHP/R12_21_WGS84.shp", where=f"PRO_COM = {ROME}")


def read_area_names(level):
    """Names of the sub-municipal areas: level 1 = municipi, level 3 = zone urbanistiche."""
    with zipfile.ZipFile(BASES_ZIP) as z:
        table = pd.read_csv(z.open(f"TAB/ASC{level}_R12_21.csv"), sep="\t", encoding="utf-16")
    return table[table["PRO_COM"] == ROME]


def read_idise():
    """IDISE 2021 of Rome by zona urbanistica (ASC) and by ADU, and the list of ADU sections."""
    with zipfile.ZipFile(IDISE_ZIP) as z:
        asc = pd.read_excel(z.open("Roma_IDISE_2021_ASC.xlsx"))
        adu = pd.read_excel(z.open("Roma_IDISE_2021_ADU.xlsx"))
        sections_adu = pd.read_excel(z.open("Roma_2021_SEZ_ADU.xlsx"))
    return asc, adu, sections_adu


# ---------------------------------------------------------------- socioeconomic indicators
AGE_15_64 = [f"P{i}" for i in range(17, 27)]

# code: (label, numerator columns, denominator columns, multiplier)
S_INDICATORS = {
    "S1": ("% aged 9+ with at most lower secondary education", ["P86", "P87", "P88"], ["P83"], 100),
    "S2": ("% aged 9+ with a tertiary degree", ["P90"], ["P83"], 100),
    "S3": ("Employment rate 15-64 (%)", ["P101"], AGE_15_64, 100),
    "S4": ("% aged 65+", ["P27", "P28", "P29"], ["P1"], 100),
    "S5": ("% aged 0-14", ["P14", "P15", "P16"], ["P1"], 100),
    "S6": ("% foreign residents", ["ST1"], ["P1"], 100),
    "S7": ("Mean household size", ["PF3", "PF4", "PF5", "PF6", "PF7", "PF8"], ["PF1"], 1),
    "S8": ("% one-person households", ["PF3"], ["PF1"], 100),
    "S9": ("Cars per household", ["NA1"], ["PF1"], 1),
    "S10": ("% dwellings empty or used only by non-residents", ["A3"], ["A8"], 100),
}
# S7: members of households by size (households of 6+ counted as 6); P1 would also count people in institutions
S_WEIGHTS = {"S7": {"PF3": 1, "PF4": 2, "PF5": 3, "PF6": 4, "PF7": 5, "PF8": 6}}
S_COLUMNS = list(S_INDICATORS)
S_COUNTS = sorted({c for _, num, den, _ in S_INDICATORS.values() for c in num + den})  # census columns used
S_SHORT = {"S1": "low education", "S2": "graduates", "S3": "employment", "S4": "aged 65+", "S5": "aged 0-14",
           "S6": "foreigners", "S7": "household size", "S8": "one-person households", "S9": "cars",
           "S10": "vacant dwellings"}


def compute_s_indicators(counts):
    """S1-S10 from census counts (works for sections and for counts summed by area)."""
    out = pd.DataFrame(index=counts.index)
    for code, (label, numerator, denominator, multiplier) in S_INDICATORS.items():
        weights = S_WEIGHTS.get(code, {})
        num = sum(counts[c] * weights.get(c, 1) for c in numerator)
        den = counts[denominator].sum(axis=1)
        out[code] = multiplier * num / den.where(den > 0)
    return out


# ---------------------------------------------------------------- green-space geometry
def green_patches(polygons):
    """Merge touching polygons into patches, so a park split into several polygons counts once."""
    parts = shapely.get_parts(polygons.geometry.union_all())
    patches = gpd.GeoDataFrame(geometry=list(parts), crs=CRS)
    patches["ha"] = patches.area / 10_000
    return patches


def distance_to_nearest(points, geoms):
    """Straight-line distance from each point to the edge of the nearest geometry (0 if inside)."""
    _, distance = shapely.STRtree(geoms).query_nearest(points, return_distance=True, all_matches=False)
    return distance


# ---------------------------------------------------------------- exclusion log
def save_exclusion_log(rows, notebook):
    """Write the exclusions of a notebook to reports/exclusion_log.csv (replacing its old rows)."""
    path = REPORTS / "exclusion_log.csv"
    new = pd.DataFrame(rows).assign(notebook=notebook)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["notebook"] != notebook], new], ignore_index=True)
    new = new.sort_values("notebook", kind="stable", ignore_index=True)  # rows in the order of the notebooks
    new.to_csv(path, index=False)
    return new


# ---------------------------------------------------------------- statistics
def weighted_share(df, flag, weight="P1", by=None):
    """Share of residents (not of sections) living in sections where `flag` is 1."""
    def share(g):
        return pd.Series({"sections": len(g), "residents": g[weight].sum(),
                          "% residents": 100 * (g[flag] * g[weight]).sum() / g[weight].sum(),
                          "% sections": 100 * g[flag].mean()})
    if by is None:
        return share(df)
    return df.groupby(by).apply(share, include_groups=False)


# ---------------------------------------------------------------- plotting
SURFACE, INK, INK_2, MUTED, GRID, BASELINE, NEUTRAL = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQUENTIAL = LinearSegmentedColormap.from_list("sequential", BLUE_RAMP)
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#1c5cab", NEUTRAL, "#e34948"])
ACCESS = {1: ("Public green ≥ 0.5 ha within 300 m", BLUE), 0: ("No public green ≥ 0.5 ha within 300 m", ORANGE)}


def set_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": BASELINE,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "legend.frameon": False, "legend.fontsize": 9, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def save_fig(fig, name):
    fig.savefig(FIGURES / f"{name}.png")


def source_note(fig, text):
    """Source line in the bottom left corner of a figure."""
    fig.text(0.01, 0.0, f"Source: {text}", fontsize=8, color=MUTED, ha="left", va="top")


def scale_bar(ax, boundary, km=5):
    """Scale bar in the bottom left corner of a map in metres (EPSG:32632)."""
    minx, miny, maxx, maxy = boundary.total_bounds
    x0, y0 = minx + 0.02 * (maxx - minx), miny + 0.02 * (maxy - miny)
    ax.plot([x0, x0 + km * 1000], [y0, y0], color=INK_2, linewidth=2, solid_capstyle="butt")
    ax.text(x0 + km * 500, y0 + 0.01 * (maxy - miny), f"{km} km", ha="center", va="bottom", fontsize=8, color=INK_2)


def map_background(ax, boundary, municipi=None):
    boundary.plot(ax=ax, color=NEUTRAL, linewidth=0)
    if municipi is not None:
        municipi.boundary.plot(ax=ax, color=BASELINE, linewidth=0.5)
    scale_bar(ax, boundary)
    ax.set_axis_off()


def category_map(ax, gdf, column, categories, boundary, municipi=None, title="", legend_title=""):
    """Map of a categorical column; `categories` = {value: (label, colour)}."""
    map_background(ax, boundary, municipi)
    handles = []
    for value, (label, colour) in categories.items():
        part = gdf[gdf[column] == value]
        if len(part):
            part.plot(ax=ax, color=colour, linewidth=0)
        handles.append(Patch(color=colour, label=f"{label} ({len(part):,} sections)"))
    ax.legend(handles=handles, title=legend_title, loc="upper right", alignment="left", fontsize=14)
    ax.set_title(title)


def choropleth(ax, gdf, column, boundary, municipi=None, title="", k=5, fmt="{:.0f}"):
    """Quantile classes of a continuous column, one blue ramp.

    The legend sits outside the map, on its right, so it never covers the eastern edge of Rome:
    leave room for it between the panels (fig.subplots_adjust(wspace=0.45)). Long titles wrap."""
    values = gdf[column]
    edges = np.unique(np.nanquantile(values, np.linspace(0, 1, k + 1)))
    colours = [BLUE_RAMP[i] for i in np.linspace(1, 11, len(edges) - 1).round().astype(int)]
    map_background(ax, boundary, municipi)
    gdf.plot(ax=ax, column=column, cmap=ListedColormap(colours), norm=BoundaryNorm(edges, len(colours)), linewidth=0)
    use_fmt = "{:.1f}" if any(fmt.format(lo) == fmt.format(hi) for lo, hi in zip(edges[:-1], edges[1:])) else fmt
    handles = [Patch(color=c, label=f"{use_fmt.format(lo)} – {use_fmt.format(hi)}")
               for c, lo, hi in zip(colours, edges[:-1], edges[1:])]
    legend_title = "quantiles" if len(edges) - 1 == k else "classes (ties)"
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), title=legend_title, alignment="left",
              fontsize=12.5, title_fontsize=12.5)
    ax.set_title(textwrap.fill(title, 47, break_on_hyphens=False), fontsize=13)


def _format_no_neg_zero(v, fmt):
    s = fmt.format(0.0 if abs(v) < 1e-12 else v)
    if s.startswith("-") and set(s[1:].rstrip("%")) <= {"0", "."}:
        return s[1:]
    return s


def hbar(ax, labels, values, fmt="{:.1f}", xlabel="", colour=BLUE, xerr=None, label_bbox=False):
    """Horizontal bar chart with the value written at the end of each bar."""
    y = np.arange(len(values))
    err_kw = dict(ecolor=INK_2, elinewidth=0.9, capsize=2.5) if xerr is not None else {}
    ax.barh(y, values, xerr=xerr, color=colour, height=0.7, error_kw=err_kw)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    bbox = dict(facecolor=SURFACE, edgecolor="none", pad=0.6) if label_bbox else None
    errs = np.zeros(len(values)) if xerr is None else np.asarray(xerr)
    for yi, v, e in zip(y, values, errs):
        x_pos = max(v + e, 0) if xerr is not None else max(v, 0)
        ax.text(x_pos, yi, " " + _format_no_neg_zero(v, fmt), va="center", fontsize=9, color=INK_2, bbox=bbox)


def hex_map(ax, som, values, title="", diverging=False, label="", limit=None, colorbar=True):
    """Colour the neurons of a hexagonal MiniSom by `values` (one value per neuron).

    With `limit`, all diverging planes share the same colour range."""
    xx, yy = som.get_euclidean_coordinates()
    centres = np.column_stack([xx.ravel(), yy.ravel()])
    hexagons = [RegularPolygon(c, numVertices=6, radius=1 / np.sqrt(3)) for c in centres]
    if diverging:
        limit = limit or np.nanmax(np.abs(values))
        cmap, norm = DIVERGING, TwoSlopeNorm(0, -limit, limit)
    else:
        cmap, norm = SEQUENTIAL, None
    collection = PatchCollection(hexagons, cmap=cmap, norm=norm, edgecolor=SURFACE, linewidth=0.5)
    collection.set_array(np.ma.masked_invalid(np.asarray(values, dtype=float)))
    ax.add_collection(collection)
    ax.set_xlim(centres[:, 0].min() - 1, centres[:, 0].max() + 1)
    ax.set_ylim(centres[:, 1].min() - 1, centres[:, 1].max() + 1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title, fontsize=9)
    if colorbar:
        bar = plt.colorbar(collection, ax=ax, fraction=0.046, pad=0.02)
        bar.outline.set_visible(False)
        bar.set_label(label, fontsize=8)


def hex_borders(ax, som, neuron_profile, fontsize=9):
    """Draw the borders between neurons of different profiles and write the profile numbers."""
    xx, yy = som.get_euclidean_coordinates()
    centres = np.column_stack([xx.ravel(), yy.ravel()])
    segments = []
    for i in range(len(centres)):
        dist = np.linalg.norm(centres - centres[i], axis=1)
        for j in np.where((dist > 0.1) & (dist < 1.1))[0]:
            if j > i and neuron_profile[i] != neuron_profile[j]:
                middle = (centres[i] + centres[j]) / 2
                direction = (centres[j] - centres[i]) / dist[j]
                normal = np.array([-direction[1], direction[0]]) / (2 * np.sqrt(3))
                segments.append([middle - normal, middle + normal])
    ax.add_collection(LineCollection(segments, colors=INK, linewidths=1.5))
    for p in np.unique(neuron_profile):
        points = centres[neuron_profile == p]
        anchor = points[np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1))]
        ax.text(*anchor, f"P{p}", ha="center", va="center", fontsize=fontsize, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none", alpha=0.85))
