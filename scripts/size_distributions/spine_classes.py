"""How the cells of the two spine classes differ. The classes are the clusters of the
Gaussian mixture of `bimodality.py` (8), from the cell table that it saves (8d). The
focus type is L4 IT (4P with `USE_MESO_TYPE` off), and 18 and 19 add L3 IT (23P). The
synapses on the single-input unitary spines are the stash `single_input_spines` of
`bimodality.py`, so run that first. The flags `USE_MESO_TYPE` and `USE_LDA_FILTER`
are those of `bimodality.py`, and the section numbers continue its numbers.

Figures, in `figures/size_distributions/bimodality/`, next to those of
`bimodality.py`:

9. `4P_matched_thalamic`: 4P cells of the two clusters, matched 1:1 by soma
    distance, and their input from the proofread thalamic axons, compared within
    pairs with the Wilcoxon signed-rank test.
10. `4P_matched_soma_shaft`: the same pairs, and their soma and shaft synapses.
11. `4P_class_thalamic`, `4P_class_soma_shaft`: the outcomes of 9 and 10 per
    cluster, over all the 4P cells with a cluster posterior of 0.9 or more.
    `4P_class_thalamic_column`: the outcomes of 9 for the column cells only.
    `4P_class_thalamic_all_spines`, `4P_class_thalamic_all_spines_column`: the same
    two, over all the spine synapses.
    `4P_class_cell_volume_hists_column`: per cell, the histogram of spine volume on
    the single-input unitary spines, for 30 random column cells per cluster.
    `4P_class_cell_joints_column`: for the same cells, spine volume vs synapse size
    per synapse, with marginals.
12. `4P_class_cell_features`: the same, for depth, synapse counts and shares, and
    nucleus volume.
13. `4P_class_top_down`: the soma positions of the 4P cells in the x-z plane, by
    cluster.
14. `4P_class_single_spine_joint`: spine volume vs synapse size per synapse, on the
    single-input unitary spines, for the cells of each cluster.
    `4P_class_single_spine_joint_cell_fits`: the same, with a least-squares line per
    cell and the pooled line per cluster.
15. `4P_class_mugshots`, `4P_class_mugshots_column`: the dendrite skeletons of 30
    cells per cluster, from all the cells and from the column cells, as in
    `scripts/spine_density/mugshots.py`. The 2D points are stashed.
16. `4P_class_spine_density`: spines per µm of dendrite against the path
    distance to the soma, one line per cell, by cluster. The cells are those with a
    local skeleton file: the column cells and the mugshot cells. The same per µm for
    the shaft synapses (`4P_class_shaft_density`), the spine volume
    (`4P_class_spine_volume_density`), the spine surface area
    (`4P_class_spine_area_density`), and the summed synapse size on the spines
    (`4P_class_spine_size_density`) and on the shafts (`4P_class_shaft_size_density`).
17. `4P_class_putative_thalamic_column`: per cluster, the synapses from putative
    thalamic axons (the predicted pre types of `scratch/per_cell_counts.parquet`),
    for the column cells.
18. Printed only: a Neuroglancer link with segment properties for the L3 and L4 cells
    (23P and 4P, or L3 IT and L4 IT).
19. `class_column_output_share`: per proofread column or thalamic cell, the share
    of its synapses onto the clusters of L3 and L4 together (23P and 4P, or L3 IT and
    L4 IT) that land on the small-spine cells, one row per cell type.
20. `4P_class_known_inputs_column`: per column cell of 11 and per cell type of the
    proofread pre cells, the share of the known inputs of the cell (the synapses from
    proofread cells with a type), with the mean per cluster.
    `4P_class_known_input_counts_column`: the same, as the number of synapses.
21. `class_{source}_{post type}`: the synaptic junction size and the spine volume of
    the synapses from the proofread thalamic axons (`thalamic`) and
    from the proofread L3 and L4 cells (`L3IT`, `L4IT`) onto the single-input unitary
    spines of the L3 and L4 cells, per cluster, side by side.
    `class_{source}_pooled`: the same with the L3 and L4 cells pooled.
22. `class_pair_distances_emd`, `class_pair_distances_ks`: per pre type (rows) and L3
    or L4 post type (columns), the earth mover's distance on log10 values and the KS
    statistic between the input distributions of the two clusters, for synaptic
    junction size and spine volume. The pre cells are excitatory or thalamic.
23. `4P_known_vs_all_cells_{metric}`, `4P_known_vs_all_{metric}`: per cell of the
    focus type, the EMD (`emd`) or the KS statistic (`ks`) between the spine volume of
    its known inputs (from proofread cells) and of all its spines, on 30 cells across
    the range, and its distribution over the cells.

    uv run python scripts/size_distributions/spine_classes.py
"""

# %%
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from caveclient import CAVEclient
from nglui.statebuilder import ViewerState
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, wasserstein_distance, wilcoxon
from sklearn.decomposition import PCA

from analysis import (
    CELL_TYPE_PALETTE,
    DATA_PATH,
    FIG_PATH,
    SYNAPSE_SIZE_LABEL,
    Stash,
    Tables,
    save_matplotlib_figure,
    set_matplotlib_theme,
    synapse_size_nm3,
)
from analysis.census_inputs import post_cells, spine_flags
from analysis.dendrites import dendrite_skeleton, vertex_geometry
from analysis.plots import (
    add_skeleton,
    hide_marginal_labels,
    histogram,
    joint_axes,
    log_edges,
    log_r,
    remapper,
)
from analysis.products.census import census_synapses
from analysis.products.skeleton import (
    L4IT_SKELETON_CACHE,
    SKELETON_CACHE,
    cached_skeleton,
    dendrite_mask,
)
from analysis.sources import DATASTACK, VERSION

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
SIZE_LABEL = SYNAPSE_SIZE_LABEL[0].upper() + SYNAPSE_SIZE_LABEL[1:]
# As in 8 of `bimodality.py`. Set2 colors 0 and 1 are I and E.
CLUSTER_PALETTE = dict(enumerate(sns.color_palette("Set2")[2:4]))
CLASS_NAMES = {0: "Small spine", 1: "Large spine"}

# %% THE CELLS AND THEIR SPINE CLASS, FROM `bimodality.py`
# The cells are the rows of the cell table of 8d, with the soma, shaft and spine
# counts of `post_cells`. `gmm_labels` holds, per type, the cluster of 8 of each cell
# that has one. `where` selects the cells of the stashes of `bimodality.py`: every
# cell of `CELL_TYPES` with `MIN_SYNAPSES` or more synapses, before the depth filter.
spine_classes_path = (
    DATA_PATH
    / "size_distributions"
    / f"spine_classes_{'meso_type' if USE_MESO_TYPE else 'cell_type'}"
    f"{'_lda' if USE_LDA_FILTER else ''}.parquet"
)
cells = pd.read_parquet(spine_classes_path).set_index("pt_root_id")
assert (cells["version"] == VERSION).all(), "run bimodality.py again"
post = post_cells(False).to_pandas().set_index("pt_root_id")
if USE_MESO_TYPE:
    post["cell_type"] = post["meso_type"]
post["cell_type"] = post["cell_type"].astype(str)
rollup_ids = post.query(
    "cell_type in @CELL_TYPES and post_total_synapses >= @MIN_SYNAPSES"
).index.to_numpy()
where = pl.col("post_pt_root_id").is_in(pl.Series(rollup_ids).implode())
POST_COLUMNS = [
    "post_soma_synapses",
    "post_shaft_synapses",
    "post_spine_synapses",
    "post_p_soma_synapse",
    "post_p_shaft_synapse",
]
cells = cells.join(post[POST_COLUMNS])
del post
labeled = cells.dropna(subset=["cluster"]).astype({"cluster": int})
gmm_labels = {
    cell_type: labeled.loc[
        labeled["cell_type"] == cell_type, ["cluster", "posterior", "p_small", "p_large"]
    ]
    for cell_type in CELL_TYPES
}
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
singles_stash = Stash(
    "size_distributions/bimodality/single_input_spines", stash_inputs, **stash_params
)
assert singles_stash.exists(), "run bimodality.py first"

# %% 9: 4P, MATCHED PAIRS ACROSS THE TWO CLUSTERS, AND PROOFREAD THALAMIC INPUT
# The cells with a cluster posterior of 0.9 or more. A pair is one small-spine
# (cluster 0) and one large-spine (cluster 1) cell. The pairs are the 1:1 assignment
# that minimizes the total soma distance, and pairs more than 50 µm apart drop. The
# outcomes per cell are the synapses from the proofread thalamic axons on the single-input
# unitary spines, as a count and as a share of all the synapses on those
# spines. The test is the Wilcoxon signed-rank
# test on the paired differences, which drops the pairs with no difference.
MIN_POSTERIOR = 0.9
CALIPER_UM = 50
POSITION = ["pt_position_um_x", "pt_position_um_y", "pt_position_um_z"]
labels = gmm_labels[FOCUS_TYPE].query("posterior >= @MIN_POSTERIOR")
print(f"9 4P cells with posterior >= {MIN_POSTERIOR}: {labels['cluster'].value_counts().to_dict()}")
small = cells.loc[labels.index[labels["cluster"] == 0], POSITION]
large = cells.loc[labels.index[labels["cluster"] == 1], POSITION]
distance = cdist(small.to_numpy(), large.to_numpy())
# A distance past the caliper costs more than any set of allowed pairs, so the
# assignment avoids it where it can.
rows, columns = linear_sum_assignment(np.where(distance <= CALIPER_UM, distance, 1e9))
matched = distance[rows, columns] <= CALIPER_UM
pairs = pd.DataFrame(
    {
        "small": small.index[rows[matched]],
        "large": large.index[columns[matched]],
        "distance_um": distance[rows, columns][matched],
    }
)
print(
    f"9 {len(pairs)} pairs within {CALIPER_UM} µm, "
    f"median distance {pairs['distance_um'].median():.1f} µm"
)
for name, column in [("small", "small"), ("large", "large")]:
    means = cells.loc[pairs[column], POSITION].mean().round(1).to_dict()
    print(f"   mean soma position, {name}-spine cells in pairs: {means}")

thalamic = (
    Tables["proofread_pre_synapses"]
    .lazy()
    .filter(where, pl.col("pre_broad_type") == "thalamic", pl.col("tag") == "spine")
    .with_columns(spine_flags("spine_"))
    .group_by("post_pt_root_id")
    # A signed type, so that the paired differences can be negative.
    .agg(
        n_thalamic=(pl.col("unitary").fill_null(False) & (pl.col("n_inputs_class") == 1))
        .sum()
        .cast(pl.Int64),
        n_thalamic_all_spines=pl.len().cast(pl.Int64),
    )
    .collect()
    .to_pandas()
    .set_index("post_pt_root_id")
)
cells[thalamic.columns] = thalamic.reindex(cells.index, fill_value=0)
cells["p_thalamic"] = cells["n_thalamic"] / cells["n_single_input"]
cells["p_thalamic_all_spines"] = cells["n_thalamic_all_spines"] / cells["post_spine_synapses"]
OUTCOMES = {
    "n_thalamic": "Synapses from proofread\nthalamic axons\n(unitary, single input)",
    "p_thalamic": "Share of synapses from\nproofread thalamic axons\n(unitary, single input)",
}
# The same over all the spine synapses, with no unitary or synapse-count filter.
ALL_SPINE_OUTCOMES = {
    "n_thalamic_all_spines": "Synapses from proofread\nthalamic axons\n(all spine synapses)",
    "p_thalamic_all_spines": "Share of synapses from\nproofread thalamic axons\n(all spine synapses)",
}


def compare_pairs(pairs: pd.DataFrame, outcomes: dict, filename: str) -> pd.DataFrame:
    """Per outcome (a column of `cells`), the values of both cells of each pair,
    the summary of the paired differences and the Wilcoxon signed-rank test, and a
    figure of the pair distances and the paired differences."""
    pairs = pairs.copy()
    fig, axs = plt.subplots(
        1, len(outcomes) + 1, figsize=(4.3 * (len(outcomes) + 1), 3.8),
        layout="constrained",
    )
    axs[0].set_xlabel("Soma distance in pair (µm)")
    histogram(axs[0], pairs["distance_um"], 40, stat="count", color="black")
    for ax, (outcome, label) in zip(axs[1:], outcomes.items()):
        small_values = cells.loc[pairs["small"], outcome].to_numpy(dtype=float)
        large_values = cells.loc[pairs["large"], outcome].to_numpy(dtype=float)
        pairs[f"{outcome}_small"], pairs[f"{outcome}_large"] = small_values, large_values
        difference = large_values - small_values
        result = wilcoxon(large_values, small_values)
        print(
            f"{filename} {outcome}: mean small {small_values.mean():.4g}, "
            f"mean large {large_values.mean():.4g}, "
            f"median difference (large - small) {np.median(difference):.4g}, "
            f"large > small in {(difference > 0).mean():.2f}, "
            f"large < small in {(difference < 0).mean():.2f}, "
            f"no difference in {(difference == 0).sum()} pairs, "
            f"Wilcoxon statistic {result.statistic:.4g}, p={result.pvalue:.3g}"
        )
        is_count = np.all(np.mod(difference, 1) == 0)
        bins = np.arange(difference.min(), difference.max() + 2) - 0.5 if is_count else 60
        ax.set_xlabel(label)
        histogram(ax, difference, bins, stat="count", color="black")
        ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    fig.suptitle(
        f"{FOCUS}: {len(pairs)} matched pairs, large-spine minus small-spine cell"
    )
    save_matplotlib_figure(fig, filename, out_path, formats=["png"])
    return pairs


pairs = compare_pairs(pairs, OUTCOMES, f"{FOCUS_TYPE}_matched_thalamic")

# %% 10: 4P, THE SAME PAIRS, AND THE SOMA AND SHAFT SYNAPSES
# Most inhibitory input onto these cells lands on the soma and the dendritic shafts.
# The shares are of the known synapses (spine, shaft and soma), as in `post_p_*`.
cells["post_soma_shaft_synapses"] = cells["post_soma_synapses"] + cells["post_shaft_synapses"]
cells["post_p_soma_shaft_synapse"] = (
    cells["post_soma_shaft_synapses"] / cells["post_total_known_synapses"]
)
SOMA_SHAFT_OUTCOMES = {
    "post_soma_synapses": "Soma synapses",
    "post_shaft_synapses": "Shaft synapses",
    "post_soma_shaft_synapses": "Soma + shaft synapses",
    "post_p_soma_synapse": "Share of known synapses\non the soma",
    "post_p_shaft_synapse": "Share of known synapses\non shafts",
    "post_p_soma_shaft_synapse": "Share of known synapses\non soma + shafts",
}
pairs = compare_pairs(pairs, SOMA_SHAFT_OUTCOMES, f"{FOCUS_TYPE}_matched_soma_shaft")

# %% 11: 4P, THE OUTCOMES PER CLUSTER, BEFORE ANY MATCHING
# All the 4P cells with a cluster posterior of 0.9 or more.
classes = cells.loc[labels.index].assign(
    group=labels["cluster"].map(CLASS_NAMES)
)

# %% 11a: 4P, SPINE VOLUME HISTOGRAMS OF 30 COLUMN CELLS PER CLUSTER
# Per cell, the volumes of its single-input unitary spines, from
# `spine_census_features`. The cells are random column cells of each cluster, sorted
# by their mean spine volume. The dashed line is the mean of the cell.
N_HIST_CELLS = 30
# 10 columns and 3 rows per cluster, so that the figure fills a 3:2 slide.
HIST_COLUMNS = 10
column_pool = classes[classes["is_column"]]
hist_ids = {}
for name in CLASS_NAMES.values():
    group = column_pool.query("group == @name")
    print(f"11a: {len(group)} {name} column cells to sample from")
    hist_ids[name] = (
        group.sample(min(N_HIST_CELLS, len(group)), random_state=0)
        .sort_values("volume_single_input")
        .index.tolist()
    )
hist_spines = (
    Tables["spine_census_features"]
    .lazy()
    .filter(pl.col("post_pt_root_id").is_in(pl.Series(sum(hist_ids.values(), [])).implode()))
    .with_columns(spine_flags(""))
    .filter(pl.col("unitary").fill_null(False), pl.col("n_inputs_class") == 1)
    .select("post_pt_root_id", pl.col("size_nm3").alias("volume"))
    .collect()
    .to_pandas()
)
volumes = dict(tuple(hist_spines.groupby("post_pt_root_id")["volume"]))
# Sanity check: the spine table gives the cell means of the synapse rollup.
ratio = pd.Series({r: v.mean() for r, v in volumes.items()}) / cells["volume_single_input"]
print(f"11a mean volume / volume_single_input: {ratio.min():.4f} to {ratio.max():.4f}")
hist_edges = log_edges(hist_spines["volume"], n=40)
rows_per_class = int(np.ceil(N_HIST_CELLS / HIST_COLUMNS))
fig = plt.figure(figsize=(2.0 * HIST_COLUMNS, 2.1 * rows_per_class * 2), layout="constrained")
hist_axes = []
for subfig, (cluster, name) in zip(fig.subfigures(2, 1), CLASS_NAMES.items()):
    axs = subfig.subplots(rows_per_class, HIST_COLUMNS, sharex=True, sharey=True)
    for ax in axs.flat:
        ax.axis("off")
    for ax, root_id in zip(axs.flat, hist_ids[name]):
        ax.axis("on")
        values = volumes[root_id]
        histogram(ax, values, hist_edges, log=True, color=CLUSTER_PALETTE[cluster])
        ax.axvline(values.mean(), color="black", linestyle="--", linewidth=1)
        ax.text(
            0.97, 0.95, f"n={len(values)}", transform=ax.transAxes, ha="right", va="top",
            fontsize="x-small",
        )
        ax.set(xlabel="", xlim=hist_edges[[0, -1]])
        ax.tick_params(which="both", labelsize="x-small")
        hist_axes.append(ax)
    for ax in axs[:-1].flat:
        ax.tick_params(which="both", labelbottom=False)
    subfig.suptitle(f"{name} cells", color=CLUSTER_PALETTE[cluster])
# One y scale for both clusters.
top = max(ax.get_ylim()[1] for ax in hist_axes)
for ax in hist_axes:
    ax.set_ylim(0, top)
fig.supxlabel(f"{VOLUME_LABEL}, single-input unitary spines")
fig.suptitle(f"{FOCUS}: {N_HIST_CELLS} random column cells per cluster, by mean volume")
save_matplotlib_figure(fig, f"{FOCUS_TYPE}_class_cell_volume_hists_column", out_path, formats=["png"])

# %% 11b: 4P, SPINE VOLUME VS SYNAPSE SIZE OF THE SAME CELLS
# Per synapse on the single-input unitary spines, for the cells of 11a, in the
# same order. The marginals are density histograms, and r is the log-log Pearson r.
hist_where = pl.col("post_pt_root_id").is_in(pl.Series(sum(hist_ids.values(), [])).implode())
hist_synapses = (
    census_synapses(hist_where)
    .with_columns(spine_flags("spine_"))
    .filter(
        pl.col("tag") == "spine",
        pl.col("unitary").fill_null(False),
        pl.col("n_inputs_class") == 1,
    )
    .select(
        "post_pt_root_id",
        pl.col("spine_size_nm3").alias("volume"),
        size=synapse_size_nm3(pl.col("size")),
    )
    .to_pandas()
)
cell_synapses = dict(tuple(hist_synapses.groupby("post_pt_root_id")))
size_edges = log_edges(hist_synapses["size"], n=40)
fig = plt.figure(figsize=(1.9 * HIST_COLUMNS, 2 * 1.9 * rows_per_class + 1))
joints = []
for subfig, (cluster, name) in zip(fig.subfigures(2, 1), CLASS_NAMES.items()):
    color = CLUSTER_PALETTE[cluster]
    axs = subfig.subplots(
        rows_per_class, HIST_COLUMNS, sharex=True, sharey=True,
        gridspec_kw=dict(left=0.08, right=0.94, bottom=0.04, top=0.92, wspace=0.4, hspace=0.4),
    )
    for ax in axs.flat:
        ax.axis("off")
    for ax, root_id in zip(axs.flat, hist_ids[name]):
        ax.axis("on")
        data = cell_synapses[root_id]
        top = ax.inset_axes([0, 1.04, 1, 0.25], sharex=ax)
        right = ax.inset_axes([1.04, 0, 0.25, 1], sharey=ax)
        for marginal in (top, right):
            marginal.spines[["top", "right"]].set_visible(False)
        ax.scatter(
            data["volume"], data["size"], s=1, alpha=0.3, color=color, linewidth=0,
            rasterized=True,
        )
        histogram(top, data["volume"], hist_edges, log=True, color=color)
        histogram(right, data["size"], size_edges, log=True, vertical=True, color=color)
        ax.text(
            0.04, 0.96, f"r={log_r(data['volume'], data['size']):.2f}",
            transform=ax.transAxes, va="top", fontsize="xx-small",
        )
        ax.set(
            xscale="log", yscale="log", xlim=hist_edges[[0, -1]], ylim=size_edges[[0, -1]],
            xlabel="", ylabel="",
        )
        ax.tick_params(
            which="both", direction="in", labelsize="xx-small", width=0.8, color="0.4",
            labelcolor="0.4",
        )
        ax.tick_params(which="major", length=4)
        ax.tick_params(which="minor", length=2)
        joints.append((ax, top, right))
    for ax in axs[:-1].flat:
        ax.tick_params(which="both", labelbottom=False)
    for ax in axs[:, 1:].flat:
        ax.tick_params(which="both", labelleft=False)
    subfig.suptitle(f"{name} cells", color=color, y=0.995)
hide_marginal_labels(joints)
for _, top, right in joints:
    for marginal in (top, right):
        marginal.tick_params(which="both", length=0)
fig.supxlabel(f"{VOLUME_LABEL}, single-input unitary spines", y=-0.01)
fig.supylabel(SIZE_LABEL, x=0.01)
fig.suptitle(
    f"{FOCUS}: {N_HIST_CELLS} random column cells per cluster, by mean volume", y=1.02
)
save_matplotlib_figure(fig, f"{FOCUS_TYPE}_class_cell_joints_column", out_path, formats=["png"])


# %%
def class_marginals(
    outcomes: dict,
    filename: str,
    pool: pd.DataFrame | None = None,
    cells_label: str = "cells",
    n_bins: int | None = None,
    n_rows: int = 1,
) -> None:
    """Per outcome, the density of each cluster, and the per-cluster summary, over the
    rows of `pool` (all of `classes` by default). With `n_bins`, every outcome has
    that many bins, also a count. The panels fill `n_rows` rows."""
    pool = classes if pool is None else pool
    n_columns = -(-len(outcomes) // n_rows)
    fig, axs = plt.subplots(
        n_rows, n_columns, figsize=(4 * n_columns, 3.5 * n_rows), layout="constrained",
        squeeze=False,
    )
    axs = axs.flatten()
    for ax in axs[len(outcomes):]:
        ax.set_visible(False)
    axs = axs[: len(outcomes)]
    for ax, (outcome, label) in zip(axs, outcomes.items()):
        values = pool[outcome]
        # One bin per value only for a count with a small range.
        is_count = np.all(np.mod(values, 1) == 0) and values.max() <= 100 and n_bins is None
        # Shared edges, so that the two clusters have the same bins.
        bins = None if is_count else np.histogram_bin_edges(values.dropna(), n_bins or 50)
        ax.set_xlabel(label)
        for cluster, name in CLASS_NAMES.items():
            histogram(
                ax, pool.loc[pool["group"] == name, outcome], bins, fill=False,
                discrete=is_count, color=CLUSTER_PALETTE[cluster], label=name,
            )
        if ax is axs[-1]:
            ax.legend()
        summary = pool.groupby("group")[outcome].agg(["count", "mean", "median"])
        print(f"{filename} {outcome}:\n{summary.round(4)}")
    fig.suptitle(f"{FOCUS}: {cells_label} with cluster posterior >= {MIN_POSTERIOR}")
    save_matplotlib_figure(fig, filename, out_path, formats=["png"])


class_marginals(OUTCOMES, f"{FOCUS_TYPE}_class_thalamic")
class_marginals(
    OUTCOMES, f"{FOCUS_TYPE}_class_thalamic_column", classes[classes["is_column"]],
    "column cells", n_bins=15,
)
class_marginals(ALL_SPINE_OUTCOMES, f"{FOCUS_TYPE}_class_thalamic_all_spines")
class_marginals(
    ALL_SPINE_OUTCOMES, f"{FOCUS_TYPE}_class_thalamic_all_spines_column",
    classes[classes["is_column"]], "column cells", n_bins=15,
)
class_marginals(SOMA_SHAFT_OUTCOMES, f"{FOCUS_TYPE}_class_soma_shaft")

# %% 12: 4P, CELL FEATURES PER CLUSTER
# `nuc_volume` is from `cell_info`, in µm³. The shares are of the known synapses.
class_marginals(
    {
        "pt_position_um_y": "Soma depth (µm)",
        "post_total_synapses": "Input synapses",
        "n_single_input": "Synapses on single-input\nunitary spines",
        "post_soma_synapses": "Soma synapses",
        "p_single_input": "Share of known synapses on\nsingle-input unitary spines",
        "post_p_soma_synapse": "Share of known synapses\non the soma",
        "nuc_volume": "Nucleus volume (µm³)",
    },
    f"{FOCUS_TYPE}_class_cell_features",
    n_rows=2,
)

# %% 13: 4P, SOMA POSITIONS FROM ABOVE (X-Z PLANE), BY CLUSTER
# The cells under the posterior cutoff are grey.
uncertain = gmm_labels[FOCUS_TYPE].query("posterior < @MIN_POSTERIOR").index
fig, ax = plt.subplots(1, 1, figsize=(8, 5), layout="constrained")
ax.scatter(
    cells.loc[uncertain, "pt_position_um_x"], cells.loc[uncertain, "pt_position_um_z"],
    s=4, color="lightgrey", linewidth=0, label=f"Posterior < {MIN_POSTERIOR}",
    rasterized=True,
)
for cluster, name in CLASS_NAMES.items():
    group = classes.query("group == @name")
    ax.scatter(
        group["pt_position_um_x"], group["pt_position_um_z"], s=4, alpha=0.6,
        color=CLUSTER_PALETTE[cluster], linewidth=0, label=name, rasterized=True,
    )
ax.set(xlabel="Soma x (µm)", ylabel="Soma z (µm)", aspect="equal", title=FOCUS)
ax.legend(markerscale=3)
save_matplotlib_figure(fig, f"{FOCUS_TYPE}_class_top_down", out_path, formats=["png"])

# %% 14: 4P, SPINE VOLUME VS SYNAPSE SIZE PER SYNAPSE, BY THE CLUSTER OF THE CELL
# All the synapses on the single-input unitary spines. The scatter shows 20,000
# synapses per cluster, and the marginals all of them. The trend line per cluster is
# the least-squares line of log10 size on log10 volume, over all its synapses.
N_SHOWN = 20_000
# The synapses of `singles_stash` on the cells of `cells`. The edges are those of
# `log_edges` over all of them, as in 1 (`spine_synapse_joints.py`).
singles_scan = (
    pl.scan_parquet(singles_stash.path)
    .filter(pl.col("post_pt_root_id").is_in(pl.Series(cells.index.to_numpy()).implode()))
    .with_columns(size=synapse_size_nm3(pl.col("size")).cast(pl.Float32))
)
bounds = (
    singles_scan.select(
        pl.col(column).quantile(q, interpolation="linear").alias(f"{column}_{q}")
        for column in ("volume", "size")
        for q in (0.001, 0.999)
    )
    .collect()
    .row(0)
)
x_edges = np.geomspace(bounds[0], bounds[1], 61)
y_edges = np.geomspace(bounds[2], bounds[3], 61)
class_groups = pl.DataFrame(
    {"post_pt_root_id": classes.index.to_numpy(), "group": classes["group"].to_numpy()}
)
class_singles = (
    singles_scan.join(class_groups.lazy(), on="post_pt_root_id", how="inner")
    .collect()
    .to_pandas()
)
fig, joints = joint_axes(1, width=5)
ax, top, right = joints[0]
for cluster, name in CLASS_NAMES.items():
    data = class_singles.query("group == @name")
    shown = data.sample(min(N_SHOWN, len(data)), random_state=0)
    color = CLUSTER_PALETTE[cluster]
    ax.scatter(
        shown["volume"], shown["size"], s=1, alpha=0.2, color=color, linewidth=0,
        rasterized=True,
    )
    histogram(top, data["volume"], x_edges, log=True, fill=False, color=color)
    histogram(
        right, data["size"], y_edges, log=True, vertical=True, fill=False, color=color,
        label=f"{name} cells",
    )
    # In float64: `volume` is float32, and a float32 fit is wrong at this n.
    slope, intercept = np.polyfit(
        np.log10(data["volume"].to_numpy(dtype=float)),
        np.log10(data["size"].to_numpy(dtype=float)),
        1,
    )
    line_x = np.geomspace(*data["volume"].quantile([0.01, 0.99]), 50)
    ax.plot(line_x, 10**intercept * line_x**slope, color=color, linewidth=2)
    print(f"14 {name}: log10 size = {slope:.3f} log10 volume + {intercept:.3f}")
    ratio = np.log(data["volume"]) - np.log(data["size"])
    print(
        f"14 {name}: {len(data):,} synapses on {data['post_pt_root_id'].nunique():,} "
        f"cells, log-log r={log_r(data['volume'], data['size']):.2f}, "
        f"median volume / size {np.exp(ratio.median()):.1f}"
    )
ax.set(
    xscale="log", yscale="log", xlim=x_edges[[0, -1]], ylim=y_edges[[0, -1]],
    xlabel=VOLUME_LABEL, ylabel=SIZE_LABEL,
)
hide_marginal_labels(joints)
top.set_title(f"{FOCUS}: single-input unitary spines", pad=4)
ax.legend(*right.get_legend_handles_labels(), loc="lower right", markerscale=3)
save_matplotlib_figure(fig, f"{FOCUS_TYPE}_class_single_spine_joint", out_path, formats=["png"])

# %% 14b: THE SAME, WITH A LEAST-SQUARES LINE PER CELL
# Per cell, the line of log10 size on log10 volume over all its synapses on the
# single-input unitary spines, from the sums stashed per cell. A cell line spans
# the 5th to 95th percentile of the log volume of the cell. The thick, darker line per
# cluster is the fit over all the synapses of its cells, pooled, and spans the median
# of those percentiles. The scatter and the marginals are those of 14.
fit_stash = Stash("size_distributions/bimodality/cell_fit_sums", stash_inputs, **stash_params)


def fit_sums(part: pl.LazyFrame) -> pl.LazyFrame:
    x = pl.col("spine_size_nm3").cast(pl.Float64).log10()
    y = synapse_size_nm3(pl.col("size").cast(pl.Float64)).log10()
    return (
        part.with_columns(spine_flags("spine_"))
        .filter(
            pl.col("tag") == "spine",
            pl.col("unitary").fill_null(False),
            pl.col("n_inputs_class") == 1,
        )
        .group_by("post_pt_root_id")
        .agg(
            n=pl.len(),
            x_sum=x.sum(),
            y_sum=y.sum(),
            xx_sum=(x * x).sum(),
            xy_sum=(x * y).sum(),
            x_low=x.quantile(0.05),
            x_high=x.quantile(0.95),
        )
    )


def fit_line(sums) -> tuple[float, float]:
    """The slope and intercept of the least-squares line, from the sums of a fit."""
    n, x, y, xx, xy = (sums[k] for k in ("n", "x_sum", "y_sum", "xx_sum", "xy_sum"))
    slope = (n * xy - x * y) / (n * xx - x * x)
    return slope, (y - slope * x) / n


if not fit_stash.exists():
    fit_stash.save(census_synapses(where, then=fit_sums))
cell_fits = (
    fit_stash.load()
    .to_pandas()
    .set_index("post_pt_root_id")
    .join(classes[["group"]], how="inner")
)
cell_fits["slope"], cell_fits["intercept"] = fit_line(cell_fits)
fig, joints = joint_axes(1, width=5)
ax, top, right = joints[0]
for cluster, name in CLASS_NAMES.items():
    color = CLUSTER_PALETTE[cluster]
    data = class_singles.query("group == @name")
    shown = data.sample(min(N_SHOWN, len(data)), random_state=0)
    ax.scatter(
        shown["volume"], shown["size"], s=1, alpha=0.1, color=color, linewidth=0,
        rasterized=True,
    )
    histogram(top, data["volume"], x_edges, log=True, fill=False, color=color)
    histogram(
        right, data["size"], y_edges, log=True, vertical=True, fill=False, color=color,
        label=f"{name} cells",
    )
    fits = cell_fits.query("group == @name")
    for fit in fits.itertuples():
        line_x = np.array([fit.x_low, fit.x_high])
        ax.plot(
            10**line_x, 10 ** (fit.intercept + fit.slope * line_x), color=color,
            linewidth=0.3, alpha=0.03,
        )
    slope, intercept = fit_line(fits[["n", "x_sum", "y_sum", "xx_sum", "xy_sum"]].sum())
    line_x = np.array([fits["x_low"].median(), fits["x_high"].median()])
    ax.plot(
        10**line_x, 10 ** (intercept + slope * line_x), color=np.array(color) * 0.6,
        linewidth=2.5,
    )
    print(
        f"14b {name}: {len(fits)} cells, pooled log10 size = {slope:.3f} log10 volume "
        f"+ {intercept:.3f}, cell slopes median {fits['slope'].median():.3f} "
        f"(IQR {fits['slope'].quantile(0.25):.3f} to {fits['slope'].quantile(0.75):.3f})"
    )
ax.set(
    xscale="log", yscale="log", xlim=x_edges[[0, -1]], ylim=y_edges[[0, -1]],
    xlabel=VOLUME_LABEL, ylabel=SIZE_LABEL,
)
hide_marginal_labels(joints)
top.set_title(f"{FOCUS}: single-input unitary spines, a line per cell", pad=4)
ax.legend(*right.get_legend_handles_labels(), loc="lower right", markerscale=3)
save_matplotlib_figure(
    fig, f"{FOCUS_TYPE}_class_single_spine_joint_cell_fits", out_path, formats=["png"]
)

# %% 15: 4P, DENDRITE MUGSHOTS OF 30 CELLS PER CLUSTER
# As in `scripts/spine_density/mugshots.py`: the dendrite and soma skeleton in the
# streamline frame. The horizontal axis is the first principal axis in x and z, and
# the vertical axis is the height above the soma. All panels share one scale. The
# skeleton files are cached by `cached_skeleton`, and the 2D points are stashed.
N_MUGSHOTS = 30
MUGSHOT_COLUMNS = 10


def mugshot_points(root_id: int) -> pl.DataFrame:
    """Per positional vertex of the dendrite skeleton of `root_id`: its parent, its
    2D position in µm with the soma at (0, 0), and the soma depth."""
    skel = dendrite_skeleton(root_id)
    geometry = vertex_geometry(skel, "streamline")
    xyz = geometry.select("x_um", "y_um", "z_um").to_numpy()
    root = skel.root_positional
    horizontal = PCA(n_components=1).fit_transform(xyz[:, [0, 2]] - xyz[root, [0, 2]])[:, 0]
    # The PCA sign is arbitrary. Put the bigger half of the arbor on the right.
    if np.median(horizontal) < 0:
        horizontal = -horizontal
    return pl.DataFrame(
        {
            "root_id": root_id,
            "vertex": np.arange(len(xyz)),
            "parent": np.asarray(skel.parent_node_array),
            "x_um": horizontal - horizontal[root],
            # Down is deeper, as the frame y.
            "y_um": -geometry["height_above_soma_um"].to_numpy(),
            "soma_depth_um": xyz[root, 1],
        }
    )


def mugshot_gallery(pool: pd.DataFrame, filename: str, title: str) -> None:
    """The mugshots of `N_MUGSHOTS` random cells per cluster from `pool` (rows of
    `classes`), one class after the other, each sorted by soma depth."""
    mugshot_ids = {}
    for name in CLASS_NAMES.values():
        group = pool.query("group == @name")
        print(f"15 {filename}: {len(group)} {name} cells to sample from")
        mugshot_ids[name] = group.sample(min(N_MUGSHOTS, len(group)), random_state=0).index.tolist()
    stash = Stash(
        "size_distributions/bimodality/mugshots",
        root_ids=sorted(sum(mugshot_ids.values(), [])),
        frame="streamline",
    )
    if not stash.exists():
        with ThreadPoolExecutor(max_workers=8) as executor:
            stash.save(pl.concat(executor.map(mugshot_points, stash.params["root_ids"])))
    shots = {
        root_id: frame.to_pandas()
        for (root_id,), frame in stash.load().partition_by("root_id", as_dict=True).items()
    }
    # The panel fits the 95th percentile of the cell extents. Larger cells draw past it.
    half_width = np.quantile([shot["x_um"].abs().max() for shot in shots.values()], 0.95)
    up = np.quantile([-shot["y_um"].min() for shot in shots.values()], 0.95)
    down = np.quantile([shot["y_um"].max() for shot in shots.values()], 0.95)
    rows_per_class = int(np.ceil(N_MUGSHOTS / MUGSHOT_COLUMNS))
    n_rows = 2 * rows_per_class
    panel_width = 16 / MUGSHOT_COLUMNS
    panel_height = panel_width * (up + down) / (2 * half_width)
    fig, axs = plt.subplots(
        n_rows, MUGSHOT_COLUMNS, figsize=(16, n_rows * panel_height), squeeze=False
    )
    fig.subplots_adjust(left=0.03, right=1, bottom=0, top=0.95, wspace=0, hspace=0)
    for ax in axs.flat:
        ax.axis("off")
    for k, (cluster, name) in enumerate(CLASS_NAMES.items()):
        ids = sorted(mugshot_ids[name], key=lambda r: shots[r]["soma_depth_um"].iloc[0])
        class_axes = axs[k * rows_per_class : (k + 1) * rows_per_class].flat
        for ax, root_id in zip(class_axes, ids):
            shot = shots[root_id]
            has_parent = shot["parent"].to_numpy() >= 0
            edges = np.column_stack(
                [shot["vertex"].to_numpy()[has_parent], shot["parent"].to_numpy()[has_parent]]
            )
            add_skeleton(
                ax, edges, shot[["x_um", "y_um"]].to_numpy(),
                color=CLUSTER_PALETTE[cluster], linewidths=1.5, clip_on=False,
            )
            ax.set(xlim=(-half_width, half_width), ylim=(down, -up), aspect="equal")
            ax.text(
                0, min(shot["y_um"].max(), down), str(root_id)[-6:], ha="center",
                va="top", fontsize=5, color="0.5", clip_on=False,
            )
        middle = axs[k * rows_per_class + rows_per_class // 2, 0]
        middle.text(
            -0.05, 0.5, f"{name} cells", transform=middle.transAxes, rotation=90,
            ha="right", va="center", color=CLUSTER_PALETTE[cluster],
        )
    fig.suptitle(title)
    save_matplotlib_figure(fig, filename, out_path, formats=["png"], dpi=300)


mugshot_gallery(
    classes,
    f"{FOCUS_TYPE}_class_mugshots",
    f"{FOCUS}: dendrites of {N_MUGSHOTS} random cells per cluster "
    "(posterior >= 0.9), sorted by soma depth",
)
mugshot_gallery(
    classes[classes["is_column"]],
    f"{FOCUS_TYPE}_class_mugshots_column",
    f"{FOCUS}: dendrites of {N_MUGSHOTS} random column cells per cluster "
    "(posterior >= 0.9), sorted by soma depth",
)

# %% 16: 4P, SPINE DENSITY AGAINST PATH DISTANCE, BY CLUSTER
# The cells of `classes` with a local skeleton file: the column cells, and the other
# cells that a mugshot gallery (here or in an earlier run) downloaded. The spines are
# the single-input unitary spines, and a spine sits on the vertex of its synapse,
# as in `scripts/spine_density/spine_density.py`. A shaft synapse sits on its vertex
# too. Only the synapses on the dendrite (`dendrite_mask`) count, and the soma vertex
# drops. Per cell, the density of a bin is its count (or sum of spine volume or synapse
# size) over its cable, over the whole dendrite. Bins with less than half a bin of
# cable drop. The thick lines are the cable-weighted means of the cells per cluster, for
# bins with `MIN_BIN_CELLS` cells. Path lengths are native.
DENSITY_BIN_UM = 20
MIN_BIN_CELLS = 3
local_ids = {
    int(path.stem)
    for cache in (SKELETON_CACHE, L4IT_SKELETON_CACHE)
    for path in cache.glob("*.osy")
}
density_cells = classes[classes.index.isin(local_ids)]
print(
    f"16 cells with a local skeleton: "
    f"{density_cells.groupby(['group', 'is_column']).size().to_dict()}"
)
density_where = pl.col("post_pt_root_id").is_in(
    pl.Series(density_cells.index.to_numpy()).implode()
)
# The synapses on the single-input unitary spines, and the shaft synapses.
density_synapses = (
    census_synapses(density_where)
    .with_columns(spine_flags("spine_"))
    .with_columns(
        kind=pl.when(pl.col("unitary").fill_null(False) & (pl.col("n_inputs_class") == 1))
        .then(pl.lit("spine"))
        .when(pl.col("tag") == "shaft")
        .then(pl.lit("shaft")),
        size=synapse_size_nm3(pl.col("size")),
    )
    .drop_nulls("kind")
    .select(
        "post_pt_root_id", "synapse_id", "kind", "size",
        pl.col("spine_size_nm3").alias("volume"),
        pl.col("spine_area_nm2").alias("area"),
    )
    .partition_by("post_pt_root_id", as_dict=True)
)
# column: (kind of synapse, weight or None for a count, y label, figure suffix). A
# synapse size per µm is the sum of the synaptic junction sizes.
DENSITY_MEASURES = {
    "n_spines": ("spine", None, "Spines per µm\n(unitary, single input)", "spine_density"),
    "n_shaft": ("shaft", None, "Shaft synapses per µm", "shaft_density"),
    "spine_volume": (
        "spine", "volume", "Spine volume per µm\n(nm³/µm, unitary, single input)",
        "spine_volume_density",
    ),
    "spine_area": (
        "spine", "area", "Spine surface area per µm\n(nm²/µm, unitary, single input)",
        "spine_area_density",
    ),
    "spine_size": (
        "spine", "size",
        "Spine synapse size per µm\n(nm³/µm, unitary, single input)",
        "spine_size_density",
    ),
    "shaft_size": (
        "shaft", "size", "Shaft synapse size per µm\n(nm³/µm)", "shaft_size_density",
    ),
}


def binned_dendrite_density(root_id: int) -> pl.DataFrame:
    """Per `DENSITY_BIN_UM` bin of path distance to the soma, the dendrite cable of
    `root_id` and the sums of `DENSITY_MEASURES` on it."""
    cell = cached_skeleton(root_id)
    skel = cell.skeleton
    post = cell.annotations["post_syn"]
    synapses = density_synapses[(root_id,)].join(
        pl.DataFrame(
            {
                "synapse_id": np.asarray(post.vertex_df.index, dtype=np.int64),
                "vertex": post.map_index_to_layer("skeleton", as_positional=True).astype(
                    np.int64
                ),
            }
        ),
        on="synapse_id",
        how="inner",
    )
    mask = dendrite_mask(skel)
    synapses = synapses.filter(mask[synapses["vertex"].to_numpy()])
    # The masked skeleton keeps the vertex ids of `skel`, and its half-edge lengths
    # count only dendrite edges.
    dendrite = cell.apply_mask("skeleton", mask).skeleton
    ids = np.asarray(dendrite.vertex_index)
    not_soma = ids != skel.root_positional
    sums = {}
    for column, (kind, weight, _, _) in DENSITY_MEASURES.items():
        part = synapses.filter(pl.col("kind") == kind)
        weights = None if weight is None else part[weight].to_numpy().astype(float)
        sums[column] = np.bincount(
            part["vertex"].to_numpy(), weights=weights, minlength=skel.n_vertices
        )[ids[not_soma]]
    return (
        pl.DataFrame(
            {
                "distance_um": dendrite.distance_to_root(as_positional=True)[not_soma] / 1000,
                "cable_um": np.asarray(dendrite.half_edge_length)[not_soma] / 1000,
                **sums,
            }
        )
        .with_columns(
            bin_um=pl.col("distance_um") // DENSITY_BIN_UM * DENSITY_BIN_UM + DENSITY_BIN_UM / 2
        )
        .group_by("bin_um")
        .agg(pl.col("cable_um", *DENSITY_MEASURES).sum())
        .with_columns(root_id=pl.lit(root_id, pl.Int64))
    )


density_stash = Stash(
    "size_distributions/bimodality/dendrite_density",
    [
        Tables["microns_synapses"],
        Tables["synapse_census_features"],
        Tables["spine_census_features"],
    ],
    root_ids=sorted(density_cells.index.tolist()),
    bin_um=DENSITY_BIN_UM,
    spines="single_input_unitary",
    measures=list(DENSITY_MEASURES),
)
if not density_stash.exists():
    with ThreadPoolExecutor(max_workers=8) as executor:
        density_stash.save(
            pl.concat(executor.map(binned_dendrite_density, density_stash.params["root_ids"]))
        )
cell_groups = pl.DataFrame(
    {"root_id": density_cells.index.to_numpy(), "group": density_cells["group"].values}
)
density = density_stash.load().join(cell_groups, on="root_id").sort("root_id", "bin_um")
cell_density = (
    density.group_by("root_id", "group")
    .agg(pl.col(column).sum() / pl.col("cable_um").sum() for column in DENSITY_MEASURES)
    .group_by("group")
    .agg(pl.len().alias("n"), pl.col(*DENSITY_MEASURES).median())
)
print(f"16 per µm of dendrite, median over cells:\n{cell_density}")
# The thin lines are smoothed. Per cell, the values and the cable of the bins are
# summed with Gaussian weights of SD `SMOOTH_SD_UM` in path distance, and then
# divided. A bin with no dendrite adds 0 to both sums. The thick lines are not
# smoothed.
SMOOTH_SD_UM = 30
kept = density.filter(pl.col("cable_um") >= DENSITY_BIN_UM / 2)
offset = pl.col("bin_um") - pl.col("center_um")
smoothed = (
    kept.select("root_id", "group", center_um="bin_um")
    .join(density.drop("group"), on="root_id")
    .filter(offset.abs() <= 3 * SMOOTH_SD_UM)
    .with_columns(weight=(-(offset**2) / (2 * SMOOTH_SD_UM**2)).exp())
    .group_by("root_id", "group", "center_um")
    .agg((pl.col("cable_um", *DENSITY_MEASURES) * pl.col("weight")).sum())
    .rename({"center_um": "bin_um"})
    .sort("root_id", "bin_um")
)
for column, (_, _, ylabel, suffix) in DENSITY_MEASURES.items():
    lines = smoothed.with_columns(per_um=pl.col(column) / pl.col("cable_um"))
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5), layout="constrained")
    for cluster, name in CLASS_NAMES.items():
        color = CLUSTER_PALETTE[cluster]
        group = kept.filter(pl.col("group") == name)
        cell_lines = lines.filter(pl.col("group") == name)
        for (_,), line in cell_lines.partition_by("root_id", as_dict=True).items():
            ax.plot(line["bin_um"], line["per_um"], color=color, lw=0.5, alpha=0.3)
        mean = (
            group.group_by("bin_um")
            .agg((pl.col(column).sum() / pl.col("cable_um").sum()).alias("per_um"), n=pl.len())
            .filter(pl.col("n") >= MIN_BIN_CELLS)
            .sort("bin_um")
        )
        ax.plot(
            mean["bin_um"], mean["per_um"], color=color, lw=2.5,
            label=f"{name} (n = {group['root_id'].n_unique()})",
        )
    ax.set(
        xlabel="Path distance to soma (µm)", ylabel=ylabel, xlim=(0, None),
        ylim=(0, lines["per_um"].quantile(0.995)),
        title=f"{FOCUS}: cells with a local skeleton, {DENSITY_BIN_UM} µm bins,\n"
        f"cell lines smoothed (SD {SMOOTH_SD_UM} µm)",
    )
    ax.legend()
    save_matplotlib_figure(fig, f"{FOCUS_TYPE}_class_{suffix}", out_path, formats=["png"])

# %% 17: 4P, PUTATIVE THALAMIC INPUT OF THE COLUMN CELLS, BY CLUSTER
# `per_cell_counts.parquet` holds, per cell (root ids at v1718) and per predicted type
# of the pre cell, the synapse count and its share of all the input synapses of the
# cell. The types are nested in levels. "thalamocortical" has the same counts in levels
# 2 to 4, and every cell has rows in level 2, so level 2 is used. A cell with no
# thalamocortical row has 0. The cells match by nucleus id.
input_pred_path = "/Users/ben.pedigo/code/meshrep/neuron-hks-analysis/scratch/per_cell_counts.parquet"
input_pred = pl.read_parquet(input_pred_path)
root_ids_1718 = input_pred["cell_root_id"].unique().to_list()

client_1718 = CAVEclient(DATASTACK, version=1718)
cell_lookup = client_1718.materialize.views.nucleus_detection_lookup_v1(
    pt_root_id=root_ids_1718
).query()
root_to_nuc_lookup = cell_lookup.set_index("pt_root_id")["id"].to_dict()

is_thalamic = pl.col("pre_type") == "thalamocortical"
thalamic_input_props = (
    input_pred.filter(pl.col("level") == 2)
    .group_by("cell_root_id")
    .agg(
        n_putative_thalamic=pl.col("subtype_synapse_count").filter(is_thalamic).sum(),
        p_putative_thalamic=pl.col("ratio").filter(is_thalamic).sum(),
    )
    .with_columns(
        nucleus_id=pl.col("cell_root_id").replace_strict(
            root_to_nuc_lookup, default=None, return_dtype=pl.Int64
        )
    )
    .drop_nulls("nucleus_id")
    .to_pandas()
)
print(
    f"17 {len(thalamic_input_props)} of {len(root_ids_1718)} cells of the file with a "
    f"nucleus id, {thalamic_input_props['nucleus_id'].duplicated().sum()} duplicate ids"
)
column_classes = classes[classes["is_column"]].merge(
    thalamic_input_props.drop(columns="cell_root_id"), on="nucleus_id", how="left"
)
print(
    f"17 column cells with no putative input counts: "
    f"{column_classes['n_putative_thalamic'].isna().sum()} of {len(column_classes)}"
)
class_marginals(
    {
        "n_putative_thalamic": "Synapses from putative\nthalamic axons",
        "p_putative_thalamic": "Share of input synapses from\nputative thalamic axons",
    },
    f"{FOCUS_TYPE}_class_putative_thalamic_column",
    column_classes.dropna(subset=["n_putative_thalamic"]),
    "column cells",
    n_bins=15,
)

# %% 18: L3 AND L4, A NEUROGLANCER LINK WITH SEGMENT PROPERTIES
# Per cell of the Gaussian mixture of 8: the type and the cluster as tags, and the two
# means that the mixture uses (single-input unitary spines) as numbers. The random
# columns hold integers from 0 to 2^RANDOM_BITS - 1, to select random cells in the
# viewer. They are int16, because nglui 4.9.0 fails to cast its int64 list to uint16,
# so 15 bits is the most.
# No segments are selected: a query on the properties selects them.
LINK_TYPES = ["L3IT", "L4IT"] if USE_MESO_TYPE else ["23P", "4P"]
N_RANDOM = 4
RANDOM_BITS = 15
RANDOM_COLUMNS = [f"random_{i}" for i in range(N_RANDOM)]
rng = np.random.default_rng(0)
link_cells = pd.concat([gmm_labels[cell_type] for cell_type in LINK_TYPES]).join(
    cells[["cell_type", "volume_single_input", "size_single_input"]]
)
link_cells = (
    link_cells.assign(
        cell_type=link_cells["cell_type"].map(TYPE_NAMES),
        spine_class=link_cells["cluster"].map(CLASS_NAMES),
        **{
            column: rng.integers(0, 2**RANDOM_BITS, len(link_cells), dtype=np.int16)
            for column in RANDOM_COLUMNS
        },
    )
    .rename_axis("pt_root_id")
    .reset_index()
)
print(link_cells.groupby(["cell_type", "spine_class"]).size())
client = CAVEclient(DATASTACK, version=VERSION)
vs = ViewerState(client=client, capabilities="main").add_layers_from_client()
vs = vs.add_segment_properties(
    link_cells,
    id_column="pt_root_id",
    label_column="cell_type",
    tag_value_columns=["cell_type", "spine_class"],
    number_columns=["volume_single_input", "size_single_input", *RANDOM_COLUMNS],
)
print(f"16 {len(link_cells)} cells: {vs.to_url(shorten=True)}")

# %% 19: L3 AND L4, OUTPUT OF THE PROOFREAD COLUMN AND THALAMIC CELLS ONTO THE CLUSTERS
# Per proofread column or thalamic cell, its synapses onto the small-spine and onto the
# large-spine cells of L3 and L4 together, on any compartment, and the share onto the
# small-spine cells. The clusters are those of 8, with a posterior of `MIN_POSTERIOR`
# or more, as in 11. The two lines are the share of an axon that picks its targets at
# random: dashed, the share of the small-spine cells among all the cells of the
# clusters, and dotted, the share of their input synapses (`post_total_synapses`).
# The cell types are from `cell_info`, and the cells with no cell type drop.
OUTPUT_POST_TYPES = ["L3IT", "L4IT"] if USE_MESO_TYPE else ["23P", "4P"]
column_roots = (
    Tables["cell_selection"]
    .lazy()
    .filter(pl.col("is_column") | pl.col("is_thalamic"))
    .select("pt_root_id")
)
post_classes = pd.concat(
    [gmm_labels[t].query("posterior >= @MIN_POSTERIOR") for t in OUTPUT_POST_TYPES]
)
post_groups = post_classes["cluster"].map(CLASS_NAMES)
class_frame = pl.DataFrame(
    {"post_pt_root_id": post_classes.index.to_numpy(), "group": post_groups.to_numpy()}
)
pre_types = Tables["cell_info"].lazy().select(
    pl.col("pt_root_id").alias("pre_pt_root_id"), pl.col("cell_type").cast(pl.String)
)
column_outputs = (
    Tables["proofread_pre_synapses"]
    .lazy()
    .join(column_roots, left_on="pre_pt_root_id", right_on="pt_root_id")
    .join(class_frame.lazy(), on="post_pt_root_id")
    .group_by("pre_pt_root_id", "group")
    .len()
    .collect()
    .pivot(on="group", index="pre_pt_root_id", values="len")
    .fill_null(0)
    .join(pre_types.collect(), on="pre_pt_root_id", how="left")
    .to_pandas()
)
column_outputs["p_small"] = column_outputs["Small spine"] / (
    column_outputs["Small spine"] + column_outputs["Large spine"]
)
shown = column_outputs[column_outputs["cell_type"].notna()]
pre_order = [
    t
    for t in Tables["cell_info"].lazy().collect_schema()["cell_type"].categories
    if t in set(shown["cell_type"])
]
is_small = post_groups == CLASS_NAMES[0]
expected = is_small.mean()
post_synapses = cells.loc[post_classes.index, "post_total_synapses"]
expected_synapses = post_synapses[is_small].sum() / post_synapses.sum()
print(
    f"19 {len(column_outputs)} pre cells with output onto the clusters of "
    f"{[TYPE_NAMES[t] for t in OUTPUT_POST_TYPES]} ({post_groups.value_counts().to_dict()} "
    f"cells), {len(shown)} shown, expected share {expected:.3f} by cells, "
    f"{expected_synapses:.3f} by input synapses"
)
print(
    shown.groupby("cell_type")["p_small"]
    .agg(["count", "median", "mean"])
    .reindex(pre_order)
    .round(3)
)
# A scatter with its own jitter, because `sns.stripplot` takes one size for all the
# dots. The area of a dot goes with the square root of its number of synapses onto
# the clusters, which run from 1 to about 10^4.
shown = shown.assign(n_onto=shown["Small spine"] + shown["Large spine"])
print(f"19 synapses onto the clusters per pre cell: {shown['n_onto'].describe().round(1).to_dict()}")


def dot_size(n):
    return 2 * np.sqrt(n)


fig, ax = plt.subplots(figsize=(6, 0.4 * len(pre_order) + 1), layout="constrained")
jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(shown))
ax.scatter(
    shown["p_small"], shown["cell_type"].map(pre_order.index) + jitter,
    s=dot_size(shown["n_onto"]), c=shown["cell_type"].map(CELL_TYPE_PALETTE),
    alpha=0.6, linewidth=0,
)
ax.invert_yaxis()
ax.axvline(expected, color="grey", linestyle="--", linewidth=1, label="Random, by cells")
ax.axvline(
    expected_synapses, color="grey", linestyle=":", linewidth=1.5,
    label="Random, by input synapses",
)
for n in [10, 100, 1000]:
    ax.scatter([], [], s=dot_size(n), color="grey", linewidth=0, label=f"{n} synapses")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize="small")
ax.set_yticks(range(len(pre_order)), [remapper(t) for t in pre_order])
ax.set(
    xlim=(0, 1),
    xlabel="Share of synapses onto\nsmall-spine cells",
    ylabel="",
    title=f"Output of the proofread column and thalamic cells\nonto "
    f"{' and '.join(TYPE_NAMES[t] for t in OUTPUT_POST_TYPES)}",
)
save_matplotlib_figure(fig, "class_column_output_share", out_path, formats=["png"])

# %% 20: L4, SHARE OF KNOWN INPUTS PER PRE CELL TYPE, COLUMN CELLS, BY CLUSTER
# Per column cell of 11, the synapses from the proofread cells onto it, on any
# compartment, by the cell type of the pre cell. A known input is a synapse from a
# proofread cell with a type, so the synapses with no type or "Unk" drop. The share of a
# type is over the known inputs of the cell, and a type with no synapse onto the cell
# has a share of 0. A dot is one cell and one pre type, and a line is the mean of a
# cluster.
known_cells = classes[classes["is_column"]]
KNOWN_PRE_TYPES = [
    t
    for t in Tables["cell_info"].lazy().collect_schema()["cell_type"].categories
    if t != "Unk"
]
known_counts = (
    Tables["proofread_pre_synapses"]
    .lazy()
    .filter(
        pl.col("post_pt_root_id").is_in(pl.Series(known_cells.index.to_numpy()).implode()),
        pl.col("pre_cell_type").cast(pl.String).is_in(KNOWN_PRE_TYPES),
    )
    .group_by("post_pt_root_id", pl.col("pre_cell_type").cast(pl.String))
    .len()
    .collect()
    .to_pandas()
    .pivot(index="post_pt_root_id", columns="pre_cell_type", values="len")
    .reindex(index=known_cells.index, columns=KNOWN_PRE_TYPES)
    .fillna(0)
)
n_known = known_counts.sum(axis=1)
known_shares = known_counts[n_known > 0].div(n_known[n_known > 0], axis=0)
known_groups = known_cells.loc[known_shares.index, "group"]
print(
    f"20 {len(known_shares)} column cells {known_groups.value_counts().to_dict()}, "
    f"{(n_known == 0).sum()} with no known input, known inputs per cell "
    f"{n_known.describe().round(1).to_dict()}"
)
print(known_shares.groupby(known_groups).mean().T.round(3))

print(known_counts.loc[known_shares.index].groupby(known_groups).mean().T.round(1))

# The small-spine cells sit above the large-spine cells in each row.
OFFSET, JITTER, MEAN_HALF_WIDTH = 0.2, 0.12, 0.18


def known_input_strips(values: pd.DataFrame, xlabel: str, filename: str) -> None:
    """One row per pre type: a dot per cell at its value in `values` (cells by pre
    types), the two clusters offset in the row, and a line at the mean of each."""
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(
        figsize=(6, 0.45 * len(KNOWN_PRE_TYPES) + 1), layout="constrained"
    )
    for offset, (cluster, name) in zip((-OFFSET, OFFSET), CLASS_NAMES.items()):
        group = values[known_groups == name]
        color = CLUSTER_PALETTE[cluster]
        for i, pre_type in enumerate(KNOWN_PRE_TYPES):
            y = i + offset
            ax.scatter(
                group[pre_type], y + rng.uniform(-JITTER, JITTER, len(group)), s=8,
                color=color, alpha=0.5, linewidth=0, rasterized=True,
                label=f"{name} (n={len(group)})" if i == 0 else None,
            )
            ax.plot(
                [group[pre_type].mean()] * 2, [y - MEAN_HALF_WIDTH, y + MEAN_HALF_WIDTH],
                color="black", linewidth=2, zorder=3,
            )
    ax.set_yticks(range(len(KNOWN_PRE_TYPES)), [remapper(t) for t in KNOWN_PRE_TYPES])
    ax.invert_yaxis()
    ax.set(
        xlim=(0, None),
        xlabel=xlabel,
        ylabel="Pre cell type",
        title=f"{FOCUS} column cells: input from proofread cells",
    )
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize="small",
        markerscale=2,
    )
    save_matplotlib_figure(fig, filename, out_path, formats=["png"])


known_input_strips(
    known_shares, "Share of known inputs", f"{FOCUS_TYPE}_class_known_inputs_column"
)
# The same, as the number of synapses, not the share.
known_input_strips(
    known_counts.loc[known_shares.index],
    "Synapses from proofread cells",
    f"{FOCUS_TYPE}_class_known_input_counts_column",
)

# %% 21: L3 AND L4, SIZES OF THE SYNAPSES FROM PROOFREAD CELLS, BY CLUSTER
# Every synapse from a proofread cell of a source onto a single-input unitary spine of
# a cell of the clusters of 19 (L3 and L4, with a posterior of `MIN_POSTERIOR` or
# more). The sources are the thalamic axons, and the proofread cells of each type of
# `OUTPUT_POST_TYPES`, by the type of `cell_info` (`meso_type` with `USE_MESO_TYPE`).
# Per source and post type, one figure with the synaptic junction size (left) and the
# spine volume (right) of the same synapses. The histograms are densities, so
# the two clusters compare in shape, not in count.
pre_class_types = Tables["cell_info"].lazy().select(
    pl.col("pt_root_id").alias("pre_pt_root_id"),
    pl.col("meso_type" if USE_MESO_TYPE else "cell_type").cast(pl.String).alias("pre_type"),
)
class_input_synapses = (
    Tables["proofread_pre_synapses"]
    .lazy()
    .filter(pl.col("tag") == "spine")
    .with_columns(spine_flags("spine_"))
    .filter(
        pl.col("unitary").fill_null(False),
        pl.col("n_inputs_class") == 1,
        pl.col("spine_size_nm3") > 0,
    )
    .join(class_frame.lazy(), on="post_pt_root_id")
    .join(pre_class_types, on="pre_pt_root_id", how="left")
    .filter(
        (pl.col("pre_broad_type") == "thalamic")
        | pl.col("pre_type").is_in(OUTPUT_POST_TYPES)
    )
    .select(
        "pre_pt_root_id",
        "post_pt_root_id",
        "group",
        pl.when(pl.col("pre_broad_type") == "thalamic")
        .then(pl.lit("thalamic"))
        .otherwise(pl.col("pre_type"))
        .alias("source"),
        pl.col("spine_size_nm3").alias("volume"),
        size=synapse_size_nm3(pl.col("size")),
    )
    .collect()
    .to_pandas()
)
class_input_synapses["cell_type"] = cells.loc[
    class_input_synapses["post_pt_root_id"], "cell_type"
].to_numpy()
INPUT_SOURCES = ["thalamic", *OUTPUT_POST_TYPES]
MEASURE_LABELS = {"size": SIZE_LABEL, "volume": VOLUME_LABEL}


def size_volume_figure(synapses, edges, filename, prefix):
    """Per cluster, the density of the synaptic junction size (left) and of the spine
    volume (right) of `synapses`, on the bins of `edges` (per measure)."""
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, (column, label) in zip(axs, MEASURE_LABELS.items()):
        for cluster, name in CLASS_NAMES.items():
            group = synapses[synapses["group"] == name]
            histogram(
                ax, group[column], edges[column], log=True, fill=False,
                color=CLUSTER_PALETTE[cluster], label=f"{name} cells",
            )
            print(
                f"{prefix} {name}: {len(group):,} synapses onto "
                f"{group['post_pt_root_id'].nunique():,} cells, median {column} "
                f"{group[column].median():.3g}"
            )
        ax.set_xlabel(label)
    axs[-1].legend(fontsize="small")
    save_matplotlib_figure(fig, filename, out_path, formats=["png"])


# Per source, one figure per post type. The bins of a source are shared by its figures.
source_edges = {}
for source in INPUT_SOURCES:
    source_synapses = class_input_synapses.query("source == @source")
    print(
        f"21 from {source}: {len(source_synapses):,} synapses from "
        f"{source_synapses['pre_pt_root_id'].nunique()} pre cells"
    )
    source_edges[source] = {
        column: log_edges(source_synapses[column], n=50) for column in MEASURE_LABELS
    }
    for post_type in OUTPUT_POST_TYPES:
        size_volume_figure(
            source_synapses.query("cell_type == @post_type"),
            source_edges[source],
            f"class_{source}_{post_type}",
            f"21 {source} -> {post_type}",
        )

# %% 21b: THE SAME, WITH THE L3 AND L4 POST CELLS POOLED
# Per source, the synapses of 21 onto the cells of both post types together.
for source in INPUT_SOURCES:
    size_volume_figure(
        class_input_synapses.query("source == @source"),
        source_edges[source],
        f"class_{source}_pooled",
        f"21b {source} -> pooled",
    )

# %% 22: EVERY PRE TYPE ONTO L3 AND L4, THE DISTANCE BETWEEN THE TWO CLUSTERS
# Per pre type and post type of 19 (L3 and L4), the synapses from the proofread cells
# of the pre type onto the single-input unitary spines of the post cells of each
# cluster (a posterior of `MIN_POSTERIOR` or more), as in 21. The pre type is that of 21, and the thalamic axons
# are "TH". Only the excitatory and thalamic pre cells count. Per pair and measure, the distance between the distributions of the two
# clusters: the earth mover's distance (Wasserstein-1) on log10 values, in decades, and
# the two-sample Kolmogorov-Smirnov statistic D, the largest gap between the two
# cumulative distributions. No p-values. A pair with fewer than `MIN_GROUP_SYNAPSES` in
# either cluster has no value, grey in the figures.
MIN_GROUP_SYNAPSES = 50
if USE_MESO_TYPE:
    PRE_ORDER = ["TH", "L2IT", "L3IT", "L4IT", "L5IT", "L5ET", "L5NP", "L6IT", "L6CT"]
else:
    PRE_ORDER = ["TH", "23P", "4P", "5P-IT", "5P-ET", "5P-NP", "6P-IT", "6P-CT"]
all_classes = pd.concat(
    [gmm_labels[t].query("posterior >= @MIN_POSTERIOR") for t in OUTPUT_POST_TYPES]
)
all_class_frame = pl.DataFrame(
    {
        "post_pt_root_id": all_classes.index.to_numpy(),
        "group": all_classes["cluster"].map(CLASS_NAMES).to_numpy(),
        "post_type": cells.loc[all_classes.index, "cell_type"].to_numpy(),
    }
)
pair_synapses = (
    Tables["proofread_pre_synapses"]
    .lazy()
    .filter(pl.col("tag") == "spine")
    .with_columns(spine_flags("spine_"))
    .filter(
        pl.col("unitary").fill_null(False),
        pl.col("n_inputs_class") == 1,
        pl.col("spine_size_nm3") > 0,
    )
    .join(all_class_frame.lazy(), on="post_pt_root_id")
    .join(pre_class_types, on="pre_pt_root_id", how="left")
    .filter(pl.col("pre_broad_type").is_in(["thalamic", "excitatory"]))
    .select(
        pl.when(pl.col("pre_broad_type") == "thalamic")
        .then(pl.lit("TH"))
        .otherwise(pl.col("pre_type"))
        .alias("pre_type"),
        "post_type",
        "group",
        pl.col("spine_size_nm3").log10().alias("volume"),
        synapse_size_nm3(pl.col("size")).log10().alias("size"),
    )
    .filter(pl.col("pre_type").is_in(PRE_ORDER))
    .collect()
    .to_pandas()
)
print(
    f"22 {len(pair_synapses):,} synapses; per pre type and cluster:\n"
    f"{pair_synapses.groupby(['pre_type', 'group']).size().unstack().reindex(PRE_ORDER)}"
)
MEASURES_22 = {"size": SIZE_LABEL, "volume": VOLUME_LABEL}
METRICS_22 = {
    "emd": ("EMD (decades)", lambda a, b: wasserstein_distance(a, b)),
    "ks": ("KS statistic D", lambda a, b: ks_2samp(a, b).statistic),
}
small_name, large_name = CLASS_NAMES[0], CLASS_NAMES[1]
distances = []
for (pre_type, post_type), pair in pair_synapses.groupby(["pre_type", "post_type"]):
    small = pair[pair["group"] == small_name]
    large = pair[pair["group"] == large_name]
    row = {
        "pre_type": pre_type, "post_type": post_type,
        "n_small": len(small), "n_large": len(large),
    }
    enough = min(len(small), len(large)) >= MIN_GROUP_SYNAPSES
    for measure in MEASURES_22:
        for metric, (_, distance) in METRICS_22.items():
            row[f"{metric}_{measure}"] = (
                distance(small[measure].to_numpy(), large[measure].to_numpy())
                if enough else np.nan
            )
    distances.append(row)
distances = pd.DataFrame(distances)
print(distances.round(3).to_string(index=False))
# The pre types with a value in at least one pair. The others drop from the figure.
value_columns = [f"{metric}_{m}" for metric in METRICS_22 for m in MEASURES_22]
shown_pre = [
    t for t in PRE_ORDER
    if distances.loc[distances["pre_type"] == t, value_columns].notna().any(axis=None)
]
print(f"22 pre types with no pair of {MIN_GROUP_SYNAPSES}+ synapses per cluster: "
      f"{[t for t in PRE_ORDER if t not in shown_pre]}")

# One figure per metric, with a color scale per measure.
for metric, (metric_label, _) in METRICS_22.items():
    fig, axs = plt.subplots(
        1, len(MEASURES_22),
        figsize=(4 * len(MEASURES_22), 0.32 * len(shown_pre) + 1.5),
        layout="constrained",
    )
    for j, (ax, (measure, measure_label)) in enumerate(zip(axs, MEASURES_22.items())):
        matrix = distances.pivot(
            index="pre_type", columns="post_type", values=f"{metric}_{measure}"
        ).reindex(index=shown_pre, columns=OUTPUT_POST_TYPES)
        sns.heatmap(
            matrix, ax=ax, cmap="Greys", vmin=0, annot=True, fmt=".2f",
            annot_kws={"fontsize": "x-small"}, linewidths=0.5, linecolor="white",
            cbar_kws={"label": metric_label if j == len(MEASURES_22) - 1 else ""},
            xticklabels=[TYPE_NAMES[t] for t in OUTPUT_POST_TYPES],
            yticklabels=shown_pre,
        )
        ax.set_facecolor("0.9")
        ax.set(
            xlabel="Post type",
            ylabel="Pre type" if j == 0 else "",
            title=measure_label.split(" (")[0],
        )
        ax.tick_params(length=0, labelsize="small", labelrotation=0)
        # A quiet color bar: three ticks, small labels, short thin marks.
        colorbar = ax.collections[0].colorbar
        colorbar.locator = ticker.MaxNLocator(3)
        colorbar.update_ticks()
        colorbar.ax.tick_params(labelsize="x-small", length=2, width=0.5)
        colorbar.ax.yaxis.label.set_size("small")
        colorbar.outline.set_visible(False)
    save_matplotlib_figure(fig, f"class_pair_distances_{metric}", out_path, formats=["png"])

# %% 23: L4, HOW WELL THE KNOWN INPUTS OF A CELL DESCRIBE ALL ITS SPINES
# Per cell of the focus type, the log10 volumes of all its single-input unitary
# spines (`singles_stash`), and of the known ones among them: the spines with a
# synapse from a proofread cell. Per cell, the distance between the known and the
# overall distribution: the earth mover's distance on log10 volume, in decades, and the
# KS statistic D. The cells need `MIN_KNOWN` or more known spines. The small multiples
# are `N_GAMUT` cells at even quantiles of the distance.
MIN_KNOWN = 30
N_GAMUT = 30
focus_cell_ids = cells.index[cells["cell_type"] == FOCUS_TYPE].to_numpy()
focus_filter = pl.col("post_pt_root_id").is_in(pl.Series(focus_cell_ids).implode())
log_volume = pl.col("spine_size_nm3").cast(pl.Float64).log10().alias("log_volume")
all_spines = (
    pl.scan_parquet(singles_stash.path)
    .filter(focus_filter)
    .select("post_pt_root_id", pl.col("volume").cast(pl.Float64).log10().alias("log_volume"))
    .collect()
)
known_spines = (
    Tables["proofread_pre_synapses"]
    .lazy()
    .filter(focus_filter, pl.col("tag") == "spine")
    .with_columns(spine_flags("spine_"))
    .filter(
        pl.col("unitary").fill_null(False),
        pl.col("n_inputs_class") == 1,
        pl.col("spine_size_nm3") > 0,
    )
    .select("post_pt_root_id", log_volume)
    .collect()
)


def volumes_by_cell(frame: pl.DataFrame) -> dict:
    return {
        root_id: part["log_volume"].to_numpy()
        for (root_id,), part in frame.partition_by("post_pt_root_id", as_dict=True).items()
    }


all_by_cell = volumes_by_cell(all_spines)
known_by_cell = volumes_by_cell(known_spines)
known_fit = pd.DataFrame(
    [
        {
            "root_id": root_id,
            "n_known": len(known),
            "n_all": len(all_by_cell[root_id]),
            "emd": wasserstein_distance(known, all_by_cell[root_id]),
            "ks": ks_2samp(known, all_by_cell[root_id]).statistic,
        }
        for root_id, known in known_by_cell.items()
        if len(known) >= MIN_KNOWN and root_id in all_by_cell
    ]
).set_index("root_id")
known_fit["p_known"] = known_fit["n_known"] / known_fit["n_all"]
print(
    f"23 {len(focus_cell_ids):,} {FOCUS} cells, {len(known_by_cell):,} with a known "
    f"spine, {len(known_fit):,} with {MIN_KNOWN} or more; of those, known spines per "
    f"cell {known_fit['n_known'].describe().round(0).to_dict()}, share known "
    f"{known_fit['p_known'].describe().round(3).to_dict()}"
)
print(known_fit[["emd", "ks"]].describe().round(3))

METRICS_23 = {
    "emd": "EMD, known vs all spines\n(decades of spine volume)",
    "ks": "KS statistic D, known vs all spines",
}
# 20 bins, few enough for the 30 to 90 known spines of a cell.
volume_edges_23 = 10 ** np.linspace(*np.quantile(all_spines["log_volume"], [0.001, 0.999]), 21)
GAMUT_COLUMNS = 6
for metric, metric_label in METRICS_23.items():
    ordered = known_fit.sort_values(metric)
    gamut = ordered.iloc[np.linspace(0, len(ordered) - 1, N_GAMUT).round().astype(int)]
    n_rows = int(np.ceil(N_GAMUT / GAMUT_COLUMNS))
    fig, axs = plt.subplots(
        n_rows, GAMUT_COLUMNS, figsize=(2.2 * GAMUT_COLUMNS, 1.7 * n_rows),
        layout="constrained", sharex=True,
    )
    for ax, (root_id, row) in zip(axs.flat, gamut.iterrows()):
        histogram(
            ax, 10 ** all_by_cell[root_id], volume_edges_23, log=True, color="grey",
            label="All spines",
        )
        histogram(
            ax, 10 ** known_by_cell[root_id], volume_edges_23, log=True, fill=False,
            color="black", label="Known inputs",
        )
        ax.text(
            0.03, 0.97,
            f"{metric.upper()}={row[metric]:.2f}\n{row['n_known']:.0f}/{row['n_all']:.0f}",
            transform=ax.transAxes, va="top", fontsize="xx-small",
        )
        ax.set(xlabel="", ylabel="")
        ax.tick_params(which="both", labelsize="x-small")
    for ax in axs.flat[len(gamut):]:
        ax.set_visible(False)
    fig.supxlabel(f"{VOLUME_LABEL}, single-input unitary spines")
    fig.legend(
        *axs.flat[0].get_legend_handles_labels(), loc="lower center",
        bbox_to_anchor=(0.5, 1.0), ncol=2,
        fontsize="small",
    )
    save_matplotlib_figure(
        fig, f"{FOCUS_TYPE}_known_vs_all_cells_{metric}", out_path, formats=["png"]
    )

    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    histogram(ax, known_fit[metric], 50, stat="count", color="black")
    ax.axvline(known_fit[metric].median(), color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel(metric_label)
    ax.text(
        0.97, 0.95, f"{len(known_fit):,} {FOCUS} cells\nmedian {known_fit[metric].median():.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize="small",
    )
    save_matplotlib_figure(fig, f"{FOCUS_TYPE}_known_vs_all_{metric}", out_path, formats=["png"])
