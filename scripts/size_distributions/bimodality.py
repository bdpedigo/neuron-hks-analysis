"""Is the bimodal mean spine volume of the 4P-IT cells real, and why does the
mean size of the synapses onto their spines not show it? The S-figure for reviewer
comment R2.11 shows, per cell type, the per-cell mean synapse size and mean spine
volume. The mean spine volume of 4P has two modes there.

In that figure the two rows count different things:

- The mean synapse size (`post_mean_spine_size`) is over every spine-tagged synapse:
  the multi-input spines and the structures that the unitary-spine model does not call
  one spine count too, and a spine counts once per synapse.
- The mean spine volume is over the unitary spines with a synapse, once per spine.

This script puts both measures on the same spines. The cells are 23P, 4P, 5P-IT and
6P-IT with `MIN_SYNAPSES` or more synapses (2000 in the S-figure) and with a soma depth
in the 1st to 99th percentile of their type. Two flags change the cells:

- `USE_MESO_TYPE`: the types are the IT meso types (L2 IT to L6 IT), and the figures go
  to a `meso_type` subfolder, not `cell_type`. The figures of 4P use L4 IT.
- `USE_LDA_FILTER`: only the cells that the LDA of the S-figure calls excitatory.

A single-input unitary spine is a structure that the unitary-spine model calls one
spine, with one presynaptic root. The per-cell means on the unitary and the
single-input unitary spines come from `post_spine_aggregation`. The other per-cell
rollups and the synapses on the single-input unitary spines are stashed, so a new
filter only sums the stash again:

- `synapse_rollup`: per cell and per (`tag`, `unitary`, `n_inputs_class`,
  `is_multi`), the count and the sums of synapse size and spine volume (each plain
  and log). `n_inputs_class` is the number of presynaptic roots of the spine, with 3
  for 3 or more.
- `single_input_spines`: every synapse on a single-input unitary spine, with its
  size and spine volume. The counts per cell and bin of log10 spine volume
  (`volume_counts`) come from it.

Unless a label says otherwise, the spines are the single-input unitary spines.

Figures, in `figures/size_distributions/bimodality/`:

4. `cell_means`: per cell, the mean spine volume and mean synapse size, with each
   filter.
5. `cell_single_volume_vs_size`: per cell, mean spine volume vs mean synapse size on
   the same spines (unitary, single input).
6. `4P_depth_area`: 4P mean spine volume against depth and visual area.
7. Printed only: the within-cell and between-cell spread, and the two 4P groups.
   `cell_means_null`: for the focus type, the mean spine volume per cell (unitary,
   single input) against the shared-pool null, simulated. The null of every type is
   printed.
8. `gmm_pairs_{type}`: per type, a 2-component Gaussian mixture on the log of mean
    spine volume, mean synapse size (both on the single-input unitary spines) and
    the share of multi-input spines, as a pair plot colored by cluster.
    `mixture_test`: per type, one or two groups of cells in the log of mean spine
    volume. A 2-component Gaussian mixture against one Gaussian and one skew-normal,
    each tested by a parametric bootstrap. The bootstrap is stashed.
    `weights_by_type`, `weights_cell_fits_{type}`, `weights_predicted_moments`: per
    cell, the weight of the large of two fixed Gaussians of log spine volume, fit on
    counts per bin that are stashed, and how well that one weight describes the cell.
    `pooled_fit_{type}`: all the spines of the focus type, with the two shared
    Gaussians at the pooled weight.
    `weights_fit_explainer_{type}`: the two shared Gaussians, and three cells with
    their own w.
    `weights_sd_example_{type}`: one cell with w near 0.5, and its fitted mixture.
    The models past one weight per cell are in `mixture_models.py`.

The figures 1 to 3 (per synapse) are in `spine_synapse_joints.py`, and 9 to 20 (the
two spine classes) are in `spine_classes.py`. Both read the cell table of 8d and the
stash `single_input_spines`, so run this script first.

    uv run python scripts/size_distributions/bimodality.py
"""

# %%

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from joblib import Parallel, delayed, parallel_config
from scipy.stats import norm, pearsonr, skewnorm
from sklearn.mixture import GaussianMixture

from analysis import (
    DATA_PATH,
    FIG_PATH,
    SYNAPSE_SIZE_LABEL,
    Stash,
    Tables,
    save_matplotlib_figure,
    set_matplotlib_theme,
    synapse_size_nm3,
)
from analysis.census_inputs import lda_broad_type, post_cells, spine_flags
from analysis.plots import (
    hide_marginal_labels,
    histogram,
    joint_axes,
    log_edges,
    log_r,
    remapper,
)
from analysis.products.census import census_synapses
from analysis.sources import VERSION

set_matplotlib_theme()
out_path = FIG_PATH / "size_distributions" / "bimodality"
USE_MESO_TYPE = True
USE_LDA_FILTER = False
if USE_MESO_TYPE:
    TYPE_NAMES = {f"L{n}IT": f"L{n} IT" for n in range(2, 7)}
    FOCUS_TYPE = "L4IT"
    out_path = out_path / "meso_type"
else:
    TYPE_NAMES = {t: remapper(t) for t in ["23P", "4P", "5P-IT", "6P-IT"]}
    FOCUS_TYPE = "4P"
    out_path = out_path / "cell_type"
CELL_TYPES = list(TYPE_NAMES)
FOCUS = TYPE_NAMES[FOCUS_TYPE]
MIN_SYNAPSES = 1000
VOLUME_LABEL = "Spine volume (nm³)"

# %% CELLS, WITH THE OPTIONAL LDA FILTER OF THE S-FIGURE
cells = post_cells(False).to_pandas().set_index("pt_root_id")
if USE_MESO_TYPE:
    cells["cell_type"] = cells["meso_type"]
cells["cell_type"] = cells["cell_type"].astype(str)
if USE_LDA_FILTER:
    cells["broad_type_lda_prediction"] = lda_broad_type(cells)
# The rollups hold every cell of `CELL_TYPES` with enough synapses, so the LDA filter
# can change without a new rollup.
rollup_ids = cells.query(
    "cell_type in @CELL_TYPES and post_total_synapses >= @MIN_SYNAPSES"
).index.to_numpy()
cells = cells.loc[rollup_ids]
if USE_LDA_FILTER:
    cells = cells.query("broad_type_lda_prediction == 'excitatory'")
# Per type, only the cells with a soma depth in the 1st to 99th percentile.
depth = cells.groupby("cell_type")["pt_position_um_y"]
cells = cells[
    cells["pt_position_um_y"].between(
        depth.transform("quantile", 0.01), depth.transform("quantile", 0.99)
    )
].copy()
cells["post_mean_spine_size"] = synapse_size_nm3(cells["post_mean_spine_size"])
print(cells["cell_type"].value_counts())

# %% STASHED ROLLUPS
stash_inputs = [
    Tables[name]
    for name in (
        "microns_synapses",
        "synapse_census_features",
        "spine_census_features",
        "post_aggregation",
        "cell_info",
    )
]
stash_params = dict(cell_types=CELL_TYPES, min_synapses=MIN_SYNAPSES)
synapse_stash = Stash(
    "size_distributions/bimodality/synapse_rollup", stash_inputs, **stash_params
)
singles_stash = Stash(
    "size_distributions/bimodality/single_input_spines", stash_inputs, **stash_params
)
SPINE_KEYS = ["unitary", "n_inputs_class", "is_multi"]


def sums(value: str, name: str) -> list[pl.Expr]:
    return [
        pl.col(value).sum().alias(f"{name}_sum"),
        pl.col(value).log().sum().alias(f"log_{name}_sum"),
    ]


def roll_synapses(part: pl.LazyFrame) -> pl.LazyFrame:
    return (
        part.with_columns(spine_flags("spine_"))
        .group_by("post_pt_root_id", "tag", *SPINE_KEYS)
        .agg(pl.len().alias("n"), *sums("size", "size"), *sums("spine_size_nm3", "volume"))
    )


def single_input_spines(part: pl.LazyFrame) -> pl.LazyFrame:
    return (
        part.with_columns(spine_flags("spine_"))
        .filter(
            pl.col("tag") == "spine",
            pl.col("unitary").fill_null(False),
            pl.col("n_inputs_class") == 1,
            pl.col("spine_size_nm3") > 0,
        )
        .select(
            "post_pt_root_id",
            pl.col("size").cast(pl.Float32),
            pl.col("spine_size_nm3").cast(pl.Float32).alias("volume"),
        )
    )


where = pl.col("post_pt_root_id").is_in(pl.Series(rollup_ids).implode())
if not synapse_stash.exists():
    synapse_stash.save(census_synapses(where, then=roll_synapses))
if not singles_stash.exists():
    singles_stash.save(census_synapses(where, then=single_input_spines))
synapse_rollup = synapse_stash.load().with_columns(
    pl.col("size_sum") * synapse_size_nm3(1),
    pl.col("log_size_sum") + pl.col("n") * np.log(synapse_size_nm3(1)),
)
cell_types = pl.DataFrame(
    {"post_pt_root_id": cells.index.to_numpy(), "cell_type": cells["cell_type"].values}
)
# Every synapse on a single-input unitary spine, about 7 × 10^7 of them. The cell
# type is an Enum, so it costs 4 bytes per synapse.
cell_type_enum = cell_types.with_columns(pl.col("cell_type").cast(pl.Enum(CELL_TYPES)))
singles_frame = (
    singles_stash.load()
    .with_columns(size=synapse_size_nm3(pl.col("size")).cast(pl.Float32))
    .join(cell_type_enum, on="post_pt_root_id", how="inner")
)
# Per cell, the counts of the synapses per bin of log10 spine volume. The end bins are
# open, so they hold the spines past the range.
VOLUME_RANGE = (6.0, 9.5)
N_VOLUME_BINS = 100
volume_edges = np.linspace(*VOLUME_RANGE, N_VOLUME_BINS + 1)
volume_counts = (
    singles_frame.group_by(
        "post_pt_root_id",
        (
            (pl.col("volume").cast(pl.Float64).log10() - VOLUME_RANGE[0])
            / (volume_edges[1] - volume_edges[0])
        )
        .floor()
        .clip(0, N_VOLUME_BINS - 1)
        .cast(pl.Int32)
        .alias("bin"),
    )
    .len()
    .to_pandas()
    .pivot_table(index="post_pt_root_id", columns="bin", values="len", fill_value=0)
    .reindex(columns=range(N_VOLUME_BINS), fill_value=0)
    .astype(np.int64)
)


# %% PER-CELL MEANS UNDER EACH FILTER
def cell_mean(rollup: pl.DataFrame, keep: pl.Expr, value: str) -> pd.Series:
    """Per cell, the mean of `value` over the rows of `rollup` that `keep` holds."""
    means = (
        rollup.filter(keep)
        .group_by("post_pt_root_id")
        .agg((pl.col(f"{value}_sum").sum() / pl.col("n").sum()).alias("mean"))
    )
    return means.to_pandas().set_index("post_pt_root_id")["mean"]


on_spine = pl.col("tag") == "spine"
unitary = pl.col("unitary").fill_null(False)
is_multi = pl.col("is_multi").fill_null(False)
# The means on the unitary and the single-input unitary spines, from the shared table.
# On a unitary spine, not multi-input is the same as single input.
size_scale = synapse_size_nm3(1)
spine_means = (
    Tables["post_spine_aggregation"]
    .lazy()
    .filter(where)
    .collect()
    .to_pandas()
    .set_index("post_pt_root_id")
)
cells["volume_unitary"] = spine_means["post_mean_unitary_spine_volume"]
cells["volume_single_input"] = spine_means["post_mean_single_input_spine_volume"]
cells["size_single_input"] = (
    spine_means["post_mean_single_input_spine_synapse_size"] * size_scale
)
cells["mean_log_volume"] = spine_means["post_mean_log_single_input_spine_volume"]
cells["mean_log_size"] = spine_means[
    "post_mean_log_single_input_spine_synapse_size"
] + np.log(size_scale)
cells["multi_rate"] = spine_means["post_p_unitary_spine_is_multi"]
for name, column in [
    ("n_single_input", "post_single_input_spine_synapses"),
    ("n_single_input_spines", "post_single_input_spines"),
]:
    cells[name] = spine_means[column].reindex(cells.index, fill_value=0)
# The other means, from the rollup: name: filter.
ROLLUP_MEASURES = {
    "size_spine": on_spine,
    "size_unitary": on_spine & unitary,
    "size_multi": on_spine & unitary & is_multi,
}
for name, keep in ROLLUP_MEASURES.items():
    cells[name] = cell_mean(synapse_rollup, keep, "size")
# name: (label, value)
MEASURES = {
    "volume_unitary": ("Spine volume:\nunitary spines with a synapse", "volume"),
    "volume_single_input": ("Spine volume:\nunitary, single input", "volume"),
    "size_spine": ("Synapse size:\nall spine synapses", "size"),
    "size_unitary": ("Synapse size:\nunitary spines", "size"),
    "size_single_input": ("Synapse size:\nunitary, single input", "size"),
    "size_multi": ("Synapse size:\nunitary, multi-input", "size"),
}
cells["p_single_input"] = cells["n_single_input"] / cells["post_total_known_synapses"]
# Sanity check: the rollup gives the mean of the top row.
ratio = cells["size_spine"] / cells["post_mean_spine_size"]
print(f"size_spine / post_mean_spine_size: {ratio.min():.4f} to {ratio.max():.4f}")
print(cells.groupby("cell_type")[list(MEASURES)].median().T)


# %% 4: PER-CELL MEANS UNDER EACH FILTER
fig, axs = plt.subplots(
    len(CELL_TYPES), len(MEASURES), figsize=(2.6 * len(MEASURES), 2.2 * len(CELL_TYPES)),
    layout="constrained",
)
# The volume columns share one x axis, and the size columns another.
kind_edges, kind_axes = {}, {}
for name, (_, value) in MEASURES.items():
    kind_edges.setdefault(value, []).append(cells[name].dropna())
kind_edges = {value: log_edges(pd.concat(v), n=50) for value, v in kind_edges.items()}
for j, (name, (label, value)) in enumerate(MEASURES.items()):
    for i, cell_type in enumerate(CELL_TYPES):
        ax = axs[i, j]
        if value in kind_axes:
            ax.sharex(kind_axes[value])
        else:
            kind_axes[value] = ax
        histogram(
            ax, cells.query("cell_type == @cell_type")[name].dropna(), kind_edges[value],
            log=True, stat="count", color="black",
        )
        ax.tick_params(which="both", labelsize="x-small")
        if i < len(CELL_TYPES) - 1:
            ax.tick_params(which="both", labelbottom=False)
        if i == 0:
            ax.set_title(label, fontsize="small")
        if j == 0:
            ax.text(
                -0.08, 0.5, TYPE_NAMES[cell_type], transform=ax.transAxes, rotation=90,
                ha="right", va="center",
            )
# Set after the scales, because a new scale resets the tickers.
size_axis = kind_axes["size"].xaxis
size_axis.set_major_locator(ticker.LogLocator(subs=(2, 4, 6)))
size_axis.set_major_formatter(ticker.LogFormatterSciNotation(labelOnlyBase=False))
size_axis.set_minor_formatter(ticker.NullFormatter())
fig.supxlabel("Mean per cell (nm³)")
save_matplotlib_figure(fig, "cell_means", out_path, formats=["png"])

# %% 5: PER CELL, MEAN SPINE VOLUME VS MEAN SYNAPSE SIZE ON THE SAME SPINES
fig, joints = joint_axes(len(CELL_TYPES))
x_edges_cell = log_edges(cells["volume_single_input"], n=50)
y_edges_cell = log_edges(cells["size_single_input"], n=50)
for (ax, top, right), cell_type in zip(joints, CELL_TYPES):
    data = cells.query("cell_type == @cell_type")
    ax.scatter(
        data["volume_single_input"], data["size_single_input"], s=2, color="black",
        alpha=0.3, linewidth=0, rasterized=True,
    )
    histogram(top, data["volume_single_input"], x_edges_cell, log=True, color="black")
    histogram(
        right, data["size_single_input"], y_edges_cell, log=True, vertical=True, color="black"
    )
    r = log_r(data["volume_single_input"], data["size_single_input"])
    ax.text(0.05, 0.95, f"r={r:.2f}", transform=ax.transAxes, va="top")
    ax.set(xscale="log", yscale="log")
    top.set_title(TYPE_NAMES[cell_type], pad=4)
hide_marginal_labels(joints)
joints[0][0].set_ylabel("Mean " + SYNAPSE_SIZE_LABEL)
fig.supxlabel("Mean spine volume (nm³)", y=-0.09)
fig.suptitle("Single-input unitary spines", y=1.32)
save_matplotlib_figure(fig, "cell_single_volume_vs_size", out_path, formats=["png"])


# %% 6: 4P, MEAN SPINE VOLUME VS DEPTH AND VISUAL AREA
def ridges(subfig, data, by, order, value, edges, labels=None, share=None):
    """One density histogram of `value` per group of `by`, stacked, on shared x and
    y, with the label and count of each group if `labels` is given. The x axis is
    also shared with the axes `share`, if given."""
    axs = subfig.subplots(len(order), 1)
    for k, (ax, group) in enumerate(zip(axs, order)):
        ax.sharex(share if share is not None else axs[0])
        if ax is not axs[0]:
            ax.sharey(axs[0])
        values = data.loc[data[by] == group, value]
        histogram(ax, values, edges, log=True, color="black")
        if labels is not None:
            ax.text(
                1.02, 0.5, f"{labels[k]}\nn={len(values)}", transform=ax.transAxes,
                va="center",
            )
    for ax in axs[:-1]:
        ax.tick_params(which="both", labelbottom=False)
    axs[-1].set_xscale("log")
    return axs


four = cells.query("cell_type == @FOCUS_TYPE").copy()
value = "volume_single_input"
edges = log_edges(four[value], n=50)
four["depth_bin"] = pd.qcut(four["pt_position_um_y"], 6)
four["visual_area"] = four["visual_area"].fillna("None")
areas = four["visual_area"].value_counts()
areas = areas[areas >= 50].index.tolist()

fig = plt.figure(figsize=(14, 5), layout="constrained")
left, middle, right = fig.subfigures(1, 3, width_ratios=[1.2, 1, 1])
ax = left.subplots()
ax.scatter(
    four[value], four["pt_position_um_y"], s=3, color="black", alpha=0.3, linewidth=0,
    rasterized=True,
)
ax.set(xscale="log", ylabel="Soma depth (µm)")
ax.invert_yaxis()
depth_order = four["depth_bin"].cat.categories
for depth_bin in depth_order[:-1]:
    ax.axhline(depth_bin.right, color="grey", linestyle="--", linewidth=1)
print(
    f"6 4P depth vs log {value}: r={pearsonr(four['pt_position_um_y'], np.log(four[value]))[0]:.2f}"
)
left.suptitle(FOCUS)
ridges(middle, four, "depth_bin", depth_order, value, edges, share=ax)
middle.suptitle("By depth (sixths)")
ridges(right, four, "visual_area", areas, value, edges, areas, share=ax)
right.suptitle("By visual area")
fig.supxlabel("Mean spine volume (nm³), single-input unitary spines")
save_matplotlib_figure(fig, f"{FOCUS_TYPE}_depth_area", out_path, formats=["png"])

# %% 7: WITHIN-CELL VS BETWEEN-CELL SPREAD, AND THE TWO 4P GROUPS
# On the single-input unitary spines, in natural log. The within-cell SD is the
# median over cells of the SD over all the spines of the cell. The between-cell SD is the SD of
# the cell means from `post_spine_aggregation`.
cells["mean_log_ratio"] = cells["mean_log_volume"] - cells["mean_log_size"]
within = (
    singles_frame.group_by("cell_type", "post_pt_root_id")
    .agg(log_size=pl.col("size").log().std(), log_volume=pl.col("volume").log().std())
    .group_by(pl.col("cell_type").cast(pl.String))
    .agg(pl.col("log_size", "log_volume").median())
    .to_pandas()
    .set_index("cell_type")
    .reindex(CELL_TYPES)
)
between = cells.groupby("cell_type")[["mean_log_size", "mean_log_volume"]].std()
spread = pd.concat(
    {
        "within-cell SD": within.rename(columns=lambda c: c.replace("log_", "")),
        "between-cell SD": between.rename(columns=lambda c: c.replace("mean_log_", "")),
    },
    axis=1,
)
print("7 SD of log values, single-input unitary spines:")
print(spread.round(3))

# The 4P cells split at the valley of the histogram of the log volume / size ratio,
# between its quartiles. The split only describes the two groups.
four = four.join(cells[["mean_log_ratio"]])
counts, ratio_bins = np.histogram(four["mean_log_ratio"], bins=60)
centers = (ratio_bins[1:] + ratio_bins[:-1]) / 2
middle = (centers > four["mean_log_ratio"].quantile(0.25)) & (
    centers < four["mean_log_ratio"].quantile(0.75)
)
valley = centers[middle][np.argmin(counts[middle])]
four["ratio_group"] = np.where(four["mean_log_ratio"] < valley, "low", "high")
print(f"7 4P split at log ratio {valley:.2f} (ratio {np.exp(valley):.1f}):")
print(
    four.groupby("ratio_group")[["mean_log_size", "mean_log_volume", "mean_log_ratio"]]
    .agg(["count", "mean", "std"])
    .round(3)
    .T
)

# %% 7b: CELL MEANS AGAINST THE SHARED-POOL NULL
# The null: each cell draws its `n_single_input_spines` spines independently from one pool per
# type, all the spines of its cells. Simulated: per cell, the mean of that many
# draws from the pool. Theory: by the central limit theorem, the mean of a cell is about
# Normal(pool mean, pool variance / n), so the cell means are a mixture of normals with
# one center. The overdispersion is the variance of the observed cell means over the
# mean of pool variance / n.
rng = np.random.default_rng(0)
null_edges = log_edges(cells["volume_single_input"].dropna(), n=120)
null_draws = {}
for cell_type in CELL_TYPES:
    data = cells.query("cell_type == @cell_type and n_single_input_spines > 0")
    observed = data["volume_single_input"].to_numpy()
    n = data["n_single_input_spines"].to_numpy()
    pool = (
        singles_frame.filter(pl.col("cell_type") == cell_type)["volume"].drop_nulls().to_numpy()
    )
    simulated = np.array([rng.choice(pool, k).mean() for k in n])
    null_draws[cell_type] = (observed, simulated)
    sd = np.sqrt(pool.var() / n)
    print(
        f"7b {cell_type}: n={len(data):,} cells, median {np.median(n):.0f} spines, "
        f"pool of {len(pool):,}; SD of log10 cell means: observed "
        f"{np.log10(observed).std():.3f}, simulated {np.log10(simulated).std():.3f}; "
        f"overdispersion {observed.var() / np.mean(sd**2):.0f}"
    )

# The figure is for the focus type only: the observed cell means and the simulated
# null, as two histograms of cell counts on the same bins.
observed, simulated = null_draws[FOCUS_TYPE]
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.set_xlabel("Mean spine volume per cell (nm³)")
histogram(ax, observed, null_edges, log=True, stat="count", color="grey", label="Observed")
histogram(
    ax, simulated, null_edges, log=True, stat="count", fill=False, color="black",
    label="Random sampling from\nthe pooled spines",
)
ax.set(title=FOCUS)
ax.legend(fontsize="small", loc="upper left", frameon=False)
save_matplotlib_figure(fig, "cell_means_null", out_path, formats=["png"])
# The synapses are not needed past 7b.
del singles_frame

# %% 8: GAUSSIAN MIXTURE PER TYPE ON SPINE VOLUME, SYNAPSE SIZE AND MULTI-INPUT RATE
# The fit is on log10 values, with full covariances. The clusters are numbered by
# their mean spine volume. The BIC of 1 to 4 components is printed for reference.
N_COMPONENTS = 2
GMM_VARS = {
    "volume_single_input": "Mean spine\nvolume (nm³)",
    "size_single_input": "Mean synaptic junction\nsize (nm³)",
    "multi_rate": "Proportion of spines\nwith multiple inputs",
}
# Set2 colors 0 and 1 are I and E.
CLUSTER_PALETTE = dict(enumerate(sns.color_palette("Set2")[2:4]))
CLASS_NAMES = {0: "Small spine", 1: "Large spine"}


def sci_label(x: float, _=None) -> str:
    """`x` as m×10^e, or 10^e when m is 1."""
    exponent = int(np.floor(np.log10(x)))
    mantissa = round(x / 10**exponent, 2)
    power = f"10$^{{{exponent}}}$"
    return power if mantissa == 1 else f"{mantissa:g}×{power}"


# Fixed ticks, because the ranges are under a decade, where the log locator gives
# too few ticks.
GMM_TICKS = {
    "volume_single_input": ([6e7, 1e8, 1.5e8, 2e8], ticker.FuncFormatter(sci_label)),
    "size_single_input": ([3e6, 4e6, 6e6, 1e7], ticker.FuncFormatter(sci_label)),
    "multi_rate": ([0.02, 0.05, 0.1, 0.2], ticker.FormatStrFormatter("%g")),
}


def fit_gmm(X: np.ndarray, n_components: int) -> GaussianMixture:
    return GaussianMixture(
        n_components, covariance_type="full", n_init=10, random_state=0
    ).fit(X)


def ellipse(mean: np.ndarray, cov: np.ndarray, n_sd: float = 2) -> np.ndarray:
    """The points of the `n_sd` contour of a 2D Gaussian."""
    values, vectors = np.linalg.eigh(cov)
    angles = np.linspace(0, 2 * np.pi, 100)
    circle = np.stack([np.cos(angles), np.sin(angles)])
    return mean[:, None] + vectors @ (n_sd * np.sqrt(values)[:, None] * circle)


gmm_labels = {}
for cell_type in CELL_TYPES:
    data = cells.query("cell_type == @cell_type")[list(GMM_VARS)].dropna()
    dropped = (data <= 0).any(axis=1)
    data = data[~dropped].copy()
    X = np.log10(data.to_numpy())
    bic = {k: round(fit_gmm(X, k).bic(X)) for k in range(1, 5)}
    gmm = fit_gmm(X, N_COMPONENTS)
    order = np.argsort(gmm.means_[:, 0])
    rank = np.empty_like(order)
    rank[order] = np.arange(N_COMPONENTS)
    data["cluster"] = rank[gmm.predict(X)]
    # The columns of `proba` are in the order of the clusters.
    proba = gmm.predict_proba(X)[:, order]
    data["posterior"] = proba.max(axis=1)
    data["p_small"], data["p_large"] = proba[:, 0], proba[:, 1]
    gmm_labels[cell_type] = data[["cluster", "posterior", "p_small", "p_large"]]
    print(f"8 {cell_type}: n={len(data)} ({dropped.sum()} dropped at 0), BIC {bic}")
    for component in order:
        means = ", ".join(
            f"{name} {value:.3g}" for name, value in zip(GMM_VARS, 10 ** gmm.means_[component])
        )
        print(
            f"   cluster {rank[component]}: weight {gmm.weights_[component]:.2f}, "
            f"n={(data['cluster'] == rank[component]).sum()}, means {means}"
        )

    data = data.rename(columns=GMM_VARS)
    labels = list(GMM_VARS.values())
    g = sns.PairGrid(
        data, vars=labels, hue="cluster", palette=CLUSTER_PALETTE, corner=True,
        height=3.2, diag_sharey=False,
    )
    g.map_lower(sns.scatterplot, s=3, alpha=0.3, linewidth=0, rasterized=True)
    # The diagonal: all cells, and each cluster scaled by its share of the cells. A
    # weight of 1 / (n * bin width) per cell makes the cluster counts a density.
    # `map_diag` makes the diagonal axes, here with nothing drawn on them.
    g.map_diag(lambda *args, **kwargs: None)
    for label, ax in zip(labels, g.diag_axes):
        edges = log_edges(data[label], n=40)
        histogram(ax, data[label], edges, log=True, color="grey", zorder=0)
        for cluster, group in data.groupby("cluster"):
            histogram(
                ax, group[label], edges, log=True, fill=False, stat="count",
                weights=np.full(len(group), 1 / (len(data) * np.log10(edges[1] / edges[0]))),
                color=CLUSTER_PALETTE[cluster],
            )
    for i, j in zip(*np.tril_indices(len(labels), k=-1)):
        ax = g.axes[i, j]
        for component in range(N_COMPONENTS):
            index = [j, i]
            points = ellipse(
                gmm.means_[component][index], gmm.covariances_[component][np.ix_(index, index)]
            )
            ax.plot(
                10 ** points[0], 10 ** points[1], color=CLUSTER_PALETTE[rank[component]],
                linewidth=1.5,
            )
        ax.set(xscale="log", yscale="log")
    # Set after the scales. The axes of a column share x, and of a row share y.
    for k, name in enumerate(GMM_VARS):
        axes = [g.axes[-1, k].xaxis] + ([g.axes[k, 0].yaxis] if k > 0 else [])
        for axis in axes:
            ticks, formatter = GMM_TICKS[name]
            axis.set_major_locator(ticker.FixedLocator(ticks))
            axis.set_major_formatter(formatter)
            axis.set_minor_formatter(ticker.NullFormatter())
    g.add_legend(title="Cluster", markerscale=4)
    g.figure.suptitle(
        f"{TYPE_NAMES[cell_type]}: Gaussian mixture, {N_COMPONENTS} components "
        f"(2 SD ellipses), n={len(data):,}",
        y=1.02,
    )
    save_matplotlib_figure(g.figure, f"gmm_pairs_{cell_type}", out_path, formats=["png"])

# %% 8b: ONE OR TWO GROUPS OF CELLS, A BOOTSTRAP TEST PER TYPE
# On the log10 mean spine volume per cell (unitary, single input). The alternative is a
# 2-component Gaussian mixture. The nulls are one Gaussian, and one skew-normal, which
# has one mode but can skew. The statistic is 2 × (the log-likelihood of the mixture -
# that of the null). The chi-square test does not hold for a mixture, so each null is
# a parametric bootstrap (McLachlan 1987): `N_BOOT` sets of cells drawn from the
# fitted null, with both models fit again to each. The p-value is (1 + the replicates
# at or above the observed value) / (1 + `N_BOOT`). The skew-normal is not nested in
# the mixture, so its statistic can be negative, and the bootstrap still calibrates
# it. Ashman's D is the distance between the two means of the mixture over their
# pooled SD, and D > 2 is a clean split. The modes are those of the fitted mixture
# curve.
N_BOOT = 500
BOOT_CHUNK = 50
NULL_STYLES = {
    "gaussian": ("1 Gaussian", "tab:blue"),
    "skewnorm": ("Skew-normal", "tab:orange"),
}


def fit_null(x: np.ndarray, null: str):
    """The fitted null of `x`, as a frozen scipy distribution."""
    if null == "gaussian":
        return norm(x.mean(), x.std())
    return skewnorm(*skewnorm.fit(x))


def fit_mixture(x: np.ndarray) -> GaussianMixture:
    return GaussianMixture(2, n_init=5, random_state=0).fit(x[:, None])


def lr_statistic(x: np.ndarray, null: str) -> float:
    # One Gaussian is a mixture with two equal components, so it bounds the mixture
    # from below.
    mixture_ll = max(
        fit_mixture(x).score(x[:, None]) * len(x), fit_null(x, "gaussian").logpdf(x).sum()
    )
    return 2 * (mixture_ll - fit_null(x, null).logpdf(x).sum())


def bootstrap_chunk(x: np.ndarray, null: str, seed) -> list[float]:
    rng = np.random.default_rng(seed)
    fitted = fit_null(x, null)
    return [lr_statistic(fitted.rvs(len(x), random_state=rng), null) for _ in range(BOOT_CHUNK)]


mixture_x = {
    cell_type: np.log10(
        cells.query("cell_type == @cell_type and volume_single_input > 0")[
            "volume_single_input"
        ].to_numpy()
    )
    for cell_type in CELL_TYPES
}
boot_stash = Stash(
    "size_distributions/bimodality/mixture_bootstrap",
    stash_inputs,
    root_ids=sorted(cells.index.tolist()),
    cell_types=CELL_TYPES,
    value="volume_single_input",
    n_boot=N_BOOT,
)
if not boot_stash.exists():
    tasks = [
        (cell_type, null, chunk)
        for cell_type in CELL_TYPES
        for null in NULL_STYLES
        for chunk in range(N_BOOT // BOOT_CHUNK)
    ]
    seeds = np.random.SeedSequence(0).spawn(len(tasks))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=4, verbose=5)(
            delayed(bootstrap_chunk)(mixture_x[cell_type], null, seed)
            for (cell_type, null, _), seed in zip(tasks, seeds)
        )
    boot_stash.save(
        pl.DataFrame(
            [
                {"cell_type": cell_type, "null": null, "statistic": value}
                for (cell_type, null, _), values in zip(tasks, results)
                for value in values
            ]
        )
    )
boot = boot_stash.load().to_pandas()

fig, axs = plt.subplots(
    2, len(CELL_TYPES), figsize=(3.4 * len(CELL_TYPES), 6), layout="constrained",
    sharex="row", sharey="row", height_ratios=[2, 1],
)
jitter = np.random.default_rng(0)
grid = np.linspace(*np.quantile(np.concatenate(list(mixture_x.values())), [0.001, 0.999]), 400)
mixture_rows = []
for j, cell_type in enumerate(CELL_TYPES):
    x = mixture_x[cell_type]
    mixture = fit_mixture(x)
    means = mixture.means_.ravel()
    sds = np.sqrt(mixture.covariances_.ravel())
    ashman_d = np.sqrt(2) * abs(means[0] - means[1]) / np.sqrt((sds**2).sum())
    mixture_pdf = np.exp(mixture.score_samples(grid[:, None]))
    n_modes = int(((mixture_pdf[1:-1] > mixture_pdf[:-2]) & (mixture_pdf[1:-1] > mixture_pdf[2:])).sum())
    row = {
        "cell_type": cell_type, "n": len(x), "ashman_d": ashman_d, "modes": n_modes,
        "weights": np.round(np.sort(mixture.weights_), 2),
    }

    # Top: the cell means and the fits. The densities are per unit of log10 volume.
    ax = axs[0, j]
    histogram(ax, 10**x, 60, log=True, color="grey")
    for null, (label, color) in NULL_STYLES.items():
        ax.plot(10**grid, fit_null(x, null).pdf(grid), color=color, linewidth=1.5, label=label)
    ax.plot(10**grid, mixture_pdf, color="black", linestyle="--", linewidth=1.5, label="2-Gaussian mixture")
    for weight, mean, sd in zip(mixture.weights_, means, sds):
        ax.plot(
            10**grid, weight * norm.pdf(grid, mean, sd), color="black", linestyle=":",
            linewidth=0.8,
        )
    ax.set_title(
        f"{TYPE_NAMES[cell_type]}, n={len(x):,}\nD={ashman_d:.2f}, {n_modes} "
        f"mode{'s' * (n_modes > 1)}",
        fontsize="medium",
    )
    ax.set(xlabel="", ylabel="Density" if j == 0 else "")

    # Bottom: per null, the bootstrap replicates as a jittered strip, and the observed
    # statistic as a diamond with its p-value.
    ax = axs[1, j]
    for k, (null, (label, color)) in enumerate(NULL_STYLES.items()):
        values = boot.query("cell_type == @cell_type and null == @null")["statistic"].to_numpy()
        observed = lr_statistic(x, null)
        p = (1 + (values >= observed).sum()) / (1 + len(values))
        p_text = f"p<{1 / (1 + len(values)):.3f}" if p == 1 / (1 + len(values)) else f"p={p:.3f}"
        ax.scatter(
            values, k + jitter.uniform(-0.2, 0.2, len(values)), s=4, color=color, alpha=0.3,
            linewidth=0, rasterized=True, label="Bootstrap replicate" if k == 0 else None,
        )
        ax.scatter(
            observed, k, marker="D", s=30, color=color, edgecolor="black", zorder=3,
            label="Observed" if k == 0 else None,
        )
        ax.text(observed, k + 0.3, p_text, ha="center", va="bottom", fontsize="x-small")
        row |= {f"lr_{null}": observed, f"p_{null}": p, f"boot_max_{null}": values.max()}
    mixture_rows.append(row)
axs[1, 0].set(
    yticks=range(len(NULL_STYLES)), yticklabels=[label for label, _ in NULL_STYLES.values()],
    ylim=(-0.5, len(NULL_STYLES) - 0.1),
)
axs[1, 0].set_xscale("symlog", linthresh=10)
axs[1, 0].set_xlim(-200, 5000)
axs[1, 0].xaxis.set_major_locator(ticker.FixedLocator([-100, 0, 1000]))
axs[1, 0].xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
axs[1, 0].xaxis.set_minor_locator(ticker.FixedLocator([-10, 10, 100]))
axs[0, 0].xaxis.set_major_locator(ticker.FixedLocator([7e7, 1e8, 1.5e8]))
axs[0, 0].xaxis.set_major_formatter(ticker.FixedFormatter(["0.7", "1", "1.5"]))
axs[0, 0].xaxis.set_minor_formatter(ticker.NullFormatter())
axs[0, -1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize="small")
axs[1, -1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize="small", markerscale=2)
axs[0, len(CELL_TYPES) // 2].set_xlabel(
    "Mean spine volume per cell (10⁸ nm³), single-input unitary spines"
)
axs[1, len(CELL_TYPES) // 2].set_xlabel(
    "Likelihood ratio, 2 × (log-likelihood of the mixture - of the null)"
)
print(f"8b mixture tests, {N_BOOT} bootstrap replicates per null:")
print(pd.DataFrame(mixture_rows).set_index("cell_type").round(3).to_string())
save_matplotlib_figure(fig, "mixture_test", out_path, formats=["png"])

# %% 8c: PER CELL, THE WEIGHT OF THE LARGE MODE OF SPINE VOLUME
# The model: in a cell, the log10 volume of a single-input unitary spine is a
# mixture of a small and a large Gaussian. The two Gaussians are shared by the cells of
# a type, and the one parameter of a cell is w, the weight of the large Gaussian. The
# Gaussians and the weights are fit together, by EM over all the cells of the type on
# the bin centers of `volume_counts`, the counts of each cell per bin of log10 volume:
# the E-step splits the spines of a bin between the Gaussians by the w of their cell,
# and the M-step fits each w to its cell and the Gaussians to all the cells. EM starts
# from two points, the fit to the pooled spines of the type and two Gaussians at their
# quartiles, and the start with the higher likelihood is kept. EM stops when the total
# log-likelihood gains less than `JOINT_TOL`. The fits are stashed. With the Gaussians
# fixed, w of each cell is then fit again by maximum likelihood on the exact bin
# probabilities. The end bins are open, so they hold the spines past the range. The
# log-likelihood is concave in w, so EM on w alone reaches its one maximum. The SE of
# w is from the Fisher information. The overdispersion is the variance of w over the
# mean of SE². The pooled weight is the one w that fits the pooled spines best.
# Model B of `mixture_models.py` uses it.
SD_FLOOR = 0.05
centers = (volume_edges[1:] + volume_edges[:-1]) / 2


def fit_free(counts, components, w_start, free_sd: bool, n_iter=500):
    """Per row of `counts`, EM for a mixture of two Gaussians on the bin centers,
    from `components`. With `free_sd`, the SDs are fit too, each at least `SD_FLOOR`.
    Returns w and the (mean, SD) of the small and the large Gaussian, per row."""
    n_cells = len(counts)
    w = np.full(n_cells, w_start, dtype=float)
    (mean_s, sd_s), (mean_l, sd_l) = [
        (np.full(n_cells, mean, dtype=float), np.full(n_cells, sd, dtype=float))
        for mean, sd in components
    ]
    for _ in range(n_iter):
        dense_s = norm.pdf(centers, mean_s[:, None], sd_s[:, None])
        dense_l = norm.pdf(centers, mean_l[:, None], sd_l[:, None])
        p = np.maximum((1 - w)[:, None] * dense_s + w[:, None] * dense_l, 1e-300)
        large = counts * w[:, None] * dense_l / p
        small = counts - large
        n_large = large.sum(axis=1) + 1e-9
        n_small = small.sum(axis=1) + 1e-9
        w = n_large / counts.sum(axis=1)
        mean_l = (large * centers).sum(axis=1) / n_large
        mean_s = (small * centers).sum(axis=1) / n_small
        if free_sd:
            sd_l = np.sqrt((large * (centers - mean_l[:, None]) ** 2).sum(axis=1) / n_large)
            sd_s = np.sqrt((small * (centers - mean_s[:, None]) ** 2).sum(axis=1) / n_small)
            sd_l, sd_s = np.maximum(sd_l, SD_FLOOR), np.maximum(sd_s, SD_FLOOR)
    return w, (mean_s, sd_s), (mean_l, sd_l)


def bin_probabilities(mean: float, sd: float) -> np.ndarray:
    """The probability of each bin under a Gaussian, with open end bins."""
    cdf = norm.cdf(volume_edges, mean, sd)
    cdf[0], cdf[-1] = 0, 1
    return np.diff(cdf)


def fit_weights(counts: np.ndarray, p_small: np.ndarray, p_large: np.ndarray, n_iter=1000):
    """Per row of `counts`, the weight of the large Gaussian and its SE."""
    n = counts.sum(axis=1)
    w = np.full(len(counts), 0.5)
    for _ in range(n_iter):
        p = (1 - w)[:, None] * p_small + w[:, None] * p_large
        w_next = (counts * w[:, None] * p_large / p).sum(axis=1) / n
        change, w = np.abs(w_next - w).max(), w_next
    p = (1 - w)[:, None] * p_small + w[:, None] * p_large
    information = (counts * ((p_large - p_small) / p) ** 2).sum(axis=1)
    return w, 1 / np.sqrt(information), change


def mixture_moments(w, components):
    """Per weight `w`, the mean volume and the SD of log10 volume of the mixture."""
    ln10 = np.log(10)
    weights = [1 - w, w]
    # Per component, the mean and the second moment of volume (lognormal), and of
    # log10 volume.
    volume_mean = sum(
        k * 10**mean * np.exp((sd * ln10) ** 2 / 2) for k, (mean, sd) in zip(weights, components)
    )
    volume_square = sum(
        k * 10 ** (2 * mean) * np.exp(2 * (sd * ln10) ** 2)
        for k, (mean, sd) in zip(weights, components)
    )
    log_mean = sum(k * mean for k, (mean, _) in zip(weights, components))
    log_square = sum(k * (sd**2 + mean**2) for k, (mean, sd) in zip(weights, components))
    return volume_mean, volume_square - volume_mean**2, np.sqrt(log_square - log_mean**2)


JOINT_TOL = 1e-4
JOINT_MAX_ITER = 20_000


def fit_joint(counts: np.ndarray, components) -> dict:
    """EM for two Gaussians shared by the rows of `counts` and a weight per row, on
    the bin centers, from `components`."""
    counts = counts.astype(float)
    n = counts.sum(axis=1)
    per_bin = counts.sum(axis=0)
    (mean_s, sd_s), (mean_l, sd_l) = components
    w = np.full(len(counts), 0.5)
    previous = -np.inf
    for n_iter in range(JOINT_MAX_ITER):
        dense_s = norm.pdf(centers, mean_s, sd_s)
        dense_l = norm.pdf(centers, mean_l, sd_l)
        p = np.maximum((1 - w)[:, None] * dense_s + w[:, None] * dense_l, 1e-300)
        loglik = (counts * np.log(p)).sum()
        if loglik - previous < JOINT_TOL:
            break
        previous = loglik
        large = counts * w[:, None] * dense_l / p
        w = large.sum(axis=1) / n
        large = large.sum(axis=0)
        small = per_bin - large
        mean_l = (large * centers).sum() / large.sum()
        mean_s = (small * centers).sum() / small.sum()
        sd_l = np.sqrt((large * (centers - mean_l) ** 2).sum() / large.sum())
        sd_s = np.sqrt((small * (centers - mean_s) ** 2).sum() / small.sum())
    if mean_s > mean_l:
        (mean_s, sd_s), (mean_l, sd_l) = (mean_l, sd_l), (mean_s, sd_s)
    return dict(
        mean_s=mean_s, sd_s=sd_s, mean_l=mean_l, sd_l=sd_l, loglik=loglik, n_iter=n_iter
    )


def joint_fits(cell_type: str) -> list[dict]:
    """The joint fit of `cell_type` from each start."""
    ids = cells.index[(cells["cell_type"] == cell_type)].intersection(volume_counts.index)
    counts = volume_counts.loc[ids].to_numpy()
    pooled = counts.sum(axis=0, keepdims=True)
    quartiles = np.interp([0.25, 0.75], np.cumsum(pooled[0]) / pooled.sum(), centers)
    at_quartiles = [(quartiles[0], 0.2), (quartiles[1], 0.2)]
    _, *pooled_fit = fit_free(pooled, at_quartiles, 0.5, free_sd=True, n_iter=5000)
    starts = {
        "pooled": [(mean[0], sd[0]) for mean, sd in pooled_fit],
        "quartiles": at_quartiles,
    }
    return [
        {"cell_type": cell_type, "start": start}
        | {f"start_{k}": v for k, v in zip(["mean_s", "sd_s", "mean_l", "sd_l"], np.ravel(components))}
        | fit_joint(counts, components)
        for start, components in starts.items()
    ]


def per_cell_loglik(counts: np.ndarray, components) -> float:
    """The total log-likelihood of `counts` on the exact bin probabilities, with
    `components` fixed and w fit per row."""
    p_small, p_large = (bin_probabilities(*c) for c in components)
    w = fit_weights(counts, p_small, p_large)[0]
    p = (1 - w)[:, None] * p_small + w[:, None] * p_large
    return (counts * np.log(np.maximum(p, 1e-300))).sum()


joint_stash = Stash(
    "size_distributions/bimodality/joint_components",
    [singles_stash],
    root_ids=sorted(volume_counts.index.tolist()),
    cell_types=CELL_TYPES,
    volume_range=VOLUME_RANGE,
    n_bins=N_VOLUME_BINS,
    tol=JOINT_TOL,
    max_iter=JOINT_MAX_ITER,
)
if not joint_stash.exists():
    joint_stash.save(pd.DataFrame([fit for t in CELL_TYPES for fit in joint_fits(t)]))
joint = joint_stash.load().to_pandas()
print("8c joint fits, per start (log10 means and SDs):")
print(joint.round(4).to_string(index=False))

weights = []
type_components = {}
type_pooled_w = {}
for cell_type in CELL_TYPES:
    ids = cells.index[(cells["cell_type"] == cell_type)].intersection(volume_counts.index)
    counts = volume_counts.loc[ids].to_numpy()
    best = joint.query("cell_type == @cell_type").sort_values("loglik").iloc[-1]
    components = [(best["mean_s"], best["sd_s"]), (best["mean_l"], best["sd_l"])]
    type_components[cell_type] = components
    p_small, p_large = (bin_probabilities(*c) for c in components)
    pooled_w = fit_weights(counts.sum(axis=0, keepdims=True), p_small, p_large)[0]
    type_pooled_w[cell_type] = pooled_w[0]
    start = joint.query("cell_type == @cell_type and start == 'pooled'").iloc[0]
    pooled_components = [
        (start["start_mean_s"], start["start_sd_s"]), (start["start_mean_l"], start["start_sd_l"])
    ]
    gain = per_cell_loglik(counts, components) - per_cell_loglik(counts, pooled_components)
    print(
        f"8c {cell_type}: joint fit from the {best['start']} start; with w per cell, the "
        f"joint Gaussians beat the pooled ones by {gain:.0f} log-likelihood "
        f"({1000 * gain / counts.sum():.2f} per spine × 1000)"
    )
    w, se, change = fit_weights(counts, p_small, p_large)
    n = counts.sum(axis=1)
    volume_mean, volume_var, log_sd = mixture_moments(w, components)
    observed_log_mean = (counts * centers).sum(axis=1) / n
    observed_log_sd = np.sqrt((counts * (centers - observed_log_mean[:, None]) ** 2).sum(axis=1) / n)
    frame = pd.DataFrame(
        {
            "cell_type": cell_type, "w": w, "se": se, "n": n,
            "observed_mean": cells.loc[ids, "volume_single_input"].to_numpy(),
            "predicted_mean": volume_mean,
            "mean_z": (cells.loc[ids, "volume_single_input"].to_numpy() - volume_mean)
            / np.sqrt(volume_var / n),
            "observed_log_sd": observed_log_sd,
            "predicted_log_sd": log_sd,
        },
        index=ids,
    )
    weights.append(frame)
    print(
        f"8c {cell_type}: small {10 ** components[0][0]:.3g} nm³ (SD {components[0][1]:.3f} "
        f"log10), large {10 ** components[1][0]:.3g} nm³ (SD {components[1][1]:.3f}), "
        f"pooled weight {pooled_w[0]:.2f}; {len(ids):,} cells, EM change "
        f"{change:.1e}; w median {np.median(w):.2f}, SD {w.std():.3f}, median SE "
        f"{np.median(se):.3f}, overdispersion {w.var() / np.mean(se**2):.0f}; SD of mean z "
        f"{frame['mean_z'].std():.1f}; bins / rollup n "
        f"{np.median(n / cells.loc[ids, 'n_single_input'].to_numpy()):.4f}"
    )
weights = pd.concat(weights)

# %% 8d: THE CELLS WITH THEIR SPINE CLASS, SAVED
# One row per cell of `CELL_TYPES`: the ids at `VERSION`, the cluster of 8 and its
# posteriors, the per-cell means that 4 to 8 plot, and w of 8c. The cluster columns are
# null for a cell that 8 drops (a mean of 0 or null). The file is overwritten on a rerun.
FEATURES = [
    "volume_single_input",
    "size_single_input",
    "multi_rate",
    "volume_unitary",
    "size_spine",
    "size_unitary",
    "size_multi",
    "mean_log_volume",
    "mean_log_size",
    "p_single_input",
    "n_single_input",
    "n_single_input_spines",
    "post_total_synapses",
    "post_total_known_synapses",
]
CELL_COLUMNS = [
    "nucleus_id", "cell_type", "meso_type", "visual_area", "is_column", "nuc_volume",
    "pt_position_um_x", "pt_position_um_y", "pt_position_um_z",
]
spine_classes = (
    cells[CELL_COLUMNS + FEATURES]
    .join(pd.concat(gmm_labels.values()))
    .join(weights[["w", "se"]].rename(columns={"se": "w_se"}))
)
spine_classes["cluster"] = spine_classes["cluster"].astype("Int64")
spine_classes.insert(
    spine_classes.columns.get_loc("cluster") + 1,
    "spine_class",
    spine_classes["cluster"].map(CLASS_NAMES),
)
spine_classes = (
    spine_classes.rename_axis("pt_root_id").reset_index().assign(version=VERSION)
)
spine_classes_path = (
    DATA_PATH
    / "size_distributions"
    / f"spine_classes_{'meso_type' if USE_MESO_TYPE else 'cell_type'}"
    f"{'_lda' if USE_LDA_FILTER else ''}.parquet"
)
spine_classes_path.parent.mkdir(parents=True, exist_ok=True)
spine_classes.to_parquet(spine_classes_path, index=False)
print(
    f"8d {len(spine_classes):,} cells to {spine_classes_path}:\n"
    f"{spine_classes.groupby(['cell_type', 'spine_class'], dropna=False).size()}"
)

# All the spines of the focus type, pooled over cells, with the two shared Gaussians at
# the pooled weight. The Gaussians are those of the joint fit, which the per-cell fits
# below keep fixed.
SMALL_COLOR, LARGE_COLOR = CLUSTER_PALETTE[0], CLUSTER_PALETTE[1]
volume_centers = 10 ** ((volume_edges[1:] + volume_edges[:-1]) / 2)
grid = np.linspace(6.5, 9, 300)
components = type_components[FOCUS_TYPE]


def draw_mixture(ax, counts, w, components):
    """The density histogram of `counts` per bin of log10 volume, the two Gaussians
    of `components` at weights 1 - w and w, and their sum."""
    histogram(ax, volume_centers, 10**volume_edges, weights=counts, log=True, color="grey")
    parts = [k * norm.pdf(grid, mean, sd) for k, (mean, sd) in zip([1 - w, w], components)]
    for part, color in zip(parts, (SMALL_COLOR, LARGE_COLOR)):
        ax.plot(10**grid, part, color=color, linewidth=1.5)
    ax.plot(10**grid, parts[0] + parts[1], color="black", linewidth=1.2)
    ax.set(xscale="log", xlim=(10**6.5, 10**9))


focus_ids = cells.index[cells["cell_type"] == FOCUS_TYPE].intersection(volume_counts.index)
pooled_counts = volume_counts.loc[focus_ids].to_numpy().sum(axis=0)
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
draw_mixture(ax, pooled_counts, type_pooled_w[FOCUS_TYPE], components)
for (mean, _), label, color in zip(components, ("Small", "Large"), (SMALL_COLOR, LARGE_COLOR)):
    ax.text(10**mean, ax.get_ylim()[1], label, color=color, ha="center", va="top")
ax.set(xlabel=VOLUME_LABEL, title=f"{FOCUS}: all spines, {len(focus_ids):,} cells")
save_matplotlib_figure(fig, f"pooled_fit_{FOCUS_TYPE}", out_path, formats=["png"])

# How w is fit per cell: the two Gaussians are fixed for all the cells of the type,
# and only their weights change per cell. The example cells have 1000 or more spines,
# at the 10th, 50th and 90th percentile of w.
focus = weights.query("cell_type == @FOCUS_TYPE").sort_values("w")
large_cells = focus.query("n >= 1000")
explainer = large_cells.iloc[
    (np.array([0.1, 0.5, 0.9]) * (len(large_cells) - 1)).round().astype(int)
]
fig, axs = plt.subplots(
    1, 1 + len(explainer), figsize=(3.2 * (1 + len(explainer)), 3), layout="constrained",
    sharex=True,
)
for (mean, sd), label, color in zip(components, ("Small", "Large"), (SMALL_COLOR, LARGE_COLOR)):
    axs[0].plot(10**grid, norm.pdf(grid, mean, sd), color=color, linewidth=1.5, label=label)
axs[0].set(xscale="log", xlim=(10**6.5, 10**9), title="Shared by all cells", yticks=[])
axs[0].legend(frameon=False, fontsize="small", loc="upper left")
for ax, (root_id, row) in zip(axs[1:], explainer.iterrows()):
    draw_mixture(ax, volume_counts.loc[root_id].to_numpy(), row["w"], components)
    ax.set(title=f"One cell: w = {row['w']:.2f}", yticks=[])
top = max(ax.get_ylim()[1] for ax in axs[1:])
for ax in axs[1:]:
    ax.set_ylim(0, top)
fig.supxlabel(VOLUME_LABEL)
save_matplotlib_figure(fig, f"weights_fit_explainer_{FOCUS_TYPE}", out_path, formats=["png"])

# The weights per type.
fig, axs = plt.subplots(
    1, len(CELL_TYPES), figsize=(3.2 * len(CELL_TYPES), 3), layout="constrained",
    sharex=True, sharey=True,
)
for ax, cell_type in zip(axs, CELL_TYPES):
    data = weights.query("cell_type == @cell_type")
    histogram(ax, data["w"], np.linspace(0, 1, 61), stat="count", color="grey")
    ax.set_title(
        f"{TYPE_NAMES[cell_type]}, n={len(data):,}\nmedian SE {data['se'].median():.3f}",
        fontsize="medium",
    )
axs[len(CELL_TYPES) // 2].set_xlabel("Weight of the large Gaussian, w")
save_matplotlib_figure(fig, "weights_by_type", out_path, formats=["png"])

# Example cells of the focus type, at even quantiles of w: the histogram of the cell and
# its fitted mixture, as densities per unit of log10 volume.
N_EXAMPLE_ROWS, N_EXAMPLE_COLUMNS = 4, 6
quantiles = np.linspace(0.02, 0.98, N_EXAMPLE_ROWS * N_EXAMPLE_COLUMNS)
examples = focus.iloc[(quantiles * (len(focus) - 1)).round().astype(int)]
fig, axs = plt.subplots(
    N_EXAMPLE_ROWS, N_EXAMPLE_COLUMNS, figsize=(2.4 * N_EXAMPLE_COLUMNS, 1.9 * N_EXAMPLE_ROWS),
    layout="constrained", sharex=True, sharey=True,
)
for ax, (root_id, row) in zip(axs.flat, examples.iterrows()):
    counts = volume_counts.loc[root_id].to_numpy()
    histogram(ax, volume_centers, 10**volume_edges, weights=counts, log=True, color="grey")
    parts = [
        k * norm.pdf(grid, mean, sd) for k, (mean, sd) in zip([1 - row["w"], row["w"]], components)
    ]
    ax.plot(10**grid, parts[0] + parts[1], color="black", linewidth=1.2)
    ax.text(
        0.03, 0.95, f"w={row['w']:.2f}\nn={row['n']:.0f}", transform=ax.transAxes, va="top",
        fontsize="x-small",
    )
    ax.set(xscale="log", xlim=(10**6.5, 10**9))
fig.supxlabel(VOLUME_LABEL + ", single-input unitary spines")
fig.suptitle(
    f"{FOCUS}: cells at even quantiles of w, with the fitted mixture (fixed Gaussians)"
)
save_matplotlib_figure(fig, f"weights_cell_fits_{FOCUS_TYPE}", out_path, formats=["png"])

# Per cell, the observed mean volume against the mean predicted from w.
fig, axs = plt.subplots(
    1, len(CELL_TYPES), figsize=(3.2 * len(CELL_TYPES), 3.4), layout="constrained",
)
for ax, cell_type in zip(axs, CELL_TYPES):
    data = weights.query("cell_type == @cell_type")
    ax.scatter(
        data["predicted_mean"], data["observed_mean"], s=2, color="black", alpha=0.2,
        linewidth=0, rasterized=True,
    )
    limits = np.quantile(
        np.concatenate([data["predicted_mean"], data["observed_mean"]]), [0.001, 0.999]
    )
    ax.plot(limits, limits, color="tab:red", linewidth=1)
    r = pearsonr(data["predicted_mean"], data["observed_mean"])[0]
    ax.text(0.03, 0.97, f"r={r:.2f}", transform=ax.transAxes, va="top", fontsize="small")
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits, title=TYPE_NAMES[cell_type])
axs[0].set_ylabel("Observed mean\nspine volume (nm³)")
axs[len(CELL_TYPES) // 2].set_xlabel("Predicted from w (nm³)")
save_matplotlib_figure(fig, "weights_predicted_moments", out_path, formats=["png"])

# One cell of the focus type, with its fitted mixture and the two weighted Gaussians.
# The cell has w near 0.5 and at least 1000 spines, at the 90th percentile of observed -
# predicted SD of log10 volume among those cells.
candidates = focus.query("w.between(0.45, 0.55) and n >= 1000")
gap = candidates["observed_log_sd"] - candidates["predicted_log_sd"]
root_id = (gap - gap.quantile(0.9)).abs().idxmin()
row = focus.loc[root_id]
counts = volume_counts.loc[root_id].to_numpy()
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
histogram(ax, np.log10(volume_centers), volume_edges, weights=counts, color="grey")
parts = [k * norm.pdf(grid, mean, sd) for k, (mean, sd) in zip([1 - row["w"], row["w"]], components)]
ax.plot(grid, parts[0] + parts[1], color="tab:red", linewidth=1.5)
for part in parts:
    ax.plot(grid, part, color="tab:red", linestyle=":", linewidth=1)
ax.set(xlim=(6.6, 9.2), xlabel="log10 spine volume (nm³)")
print(
    f"8c SD example {root_id}: w={row['w']:.3f}, observed SD {row['observed_log_sd']:.3f}, "
    f"predicted {row['predicted_log_sd']:.3f}, highest predicted SD for any w "
    f"{weights.query('cell_type == @FOCUS_TYPE')['predicted_log_sd'].max():.3f}"
)
save_matplotlib_figure(fig, f"weights_sd_example_{FOCUS_TYPE}", out_path, formats=["png"])
