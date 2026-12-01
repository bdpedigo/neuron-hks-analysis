"""Models of the log10 volume of the single-input unitary spines, past the one weight
per cell of `bimodality.py` (8c). There, the log10 volume of a spine is a mixture of
a small and a large Gaussian that the cells of a type share, and the one parameter of
a cell is w, the weight of the large Gaussian. Here the models free more per cell, or
give a w to each branch of a cell.

The cells, the flags, the counts per bin of log10 volume (`volume_counts`), the
Gaussians of each type and w per cell are those of `bimodality.py`. This script reads
the stashes `single_input_spines` and `joint_components` of `bimodality.py`, so run
that first.

Figures, in `figures/size_distributions/bimodality/`, next to those of
`bimodality.py`:

1. `model_ladder`: per type, five per-cell models of log spine volume, from the
   weight alone to a free mixture per cell, scored by held-out likelihood within each
   cell. The scores are stashed.
2. `model_fits_cells_{type}`: the five models on example cells of the focus type.
3. The branches of the cells of the focus type with a local skeleton file. A stem is
   a subtree that leaves the soma, and a segment is a span from a tip or a branch
   point to the next branch point toward the soma (ossify `segments`). A spine sits
   on the skeleton vertex of its synapse. Only the spines on the dendrite
   (`dendrite_mask`) count, and the soma vertex drops. The spines are stashed.
   `branch_kappa_{type}`: the fit of κ, the concentration of the w of the branches
   around the w of their cell, for stems and segments.
   `branch_heldout_{type}`: the held-out gain of w per branch over w per cell, by
   maximum likelihood and with the Beta model.
   `branch_weights_{type}`: w per branch against w of its cell.
   `branch_model_{type}`: the model on one cell, with its largest stems.
   `branch_skeletons_{type}`: example cells, with their spines and their segments
   colored by w.
   `branch_weights_cells_{type}`: the data version of `schematic_branch_weights`:
   three cells, the w of their segments against the spread of noise alone, and their
   dendrites colored by segment w.
4. The column cells of the types: is the spread of spine volume between the segments
   of a cell more than its spines give, when they are shuffled across the cell or
   drawn from the mixture at the w of the cell? The spines and the tests are stashed.
   `segment_spread_examples_{type}`: the test on example cells of the focus type.
   `segment_spread_test`: per type, the outcome over all the column cells.

    uv run python scripts/size_distributions/mixture_models.py
"""

# %%
from concurrent.futures import ThreadPoolExecutor

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse
from scipy.special import logsumexp
from scipy.stats import beta as beta_dist
from scipy.stats import f_oneway, norm, permutation_test
from sklearn.decomposition import PCA

from analysis import FIG_PATH, Stash, Tables, save_matplotlib_figure, set_matplotlib_theme
from analysis.census_inputs import lda_broad_type, post_cells
from analysis.dendrites import frame_points
from analysis.plots import add_skeleton, histogram, remapper
from analysis.products.census import census_synapses
from analysis.products.skeleton import (
    L4IT_SKELETON_CACHE,
    SKELETON_CACHE,
    cached_skeleton,
    dendrite_mask,
)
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

# %% CELLS, AS IN `bimodality.py`
cells = post_cells(False).to_pandas().set_index("pt_root_id")
if USE_MESO_TYPE:
    cells["cell_type"] = cells["meso_type"]
cells["cell_type"] = cells["cell_type"].astype(str)
if USE_LDA_FILTER:
    cells["broad_type_lda_prediction"] = lda_broad_type(cells)
rollup_ids = cells.query(
    "cell_type in @CELL_TYPES and post_total_synapses >= @MIN_SYNAPSES"
).index.to_numpy()
cells = cells.loc[rollup_ids]
if USE_LDA_FILTER:
    cells = cells.query("broad_type_lda_prediction == 'excitatory'")
depth = cells.groupby("cell_type")["pt_position_um_y"]
cells = cells[
    cells["pt_position_um_y"].between(
        depth.transform("quantile", 0.01), depth.transform("quantile", 0.99)
    )
].copy()
cell_types = pl.DataFrame(
    {"post_pt_root_id": cells.index.to_numpy(), "cell_type": cells["cell_type"].values}
)

# %% THE STASHES OF `bimodality.py`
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
singles_stash = Stash(
    "size_distributions/bimodality/single_input_spines",
    stash_inputs,
    cell_types=CELL_TYPES,
    min_synapses=MIN_SYNAPSES,
)
assert singles_stash.exists(), "run bimodality.py first"
# Per cell, the counts of the synapses per bin of log10 spine volume. The end bins are
# open, so they hold the spines past the range.
VOLUME_RANGE = (6.0, 9.5)
N_VOLUME_BINS = 100
volume_edges = np.linspace(*VOLUME_RANGE, N_VOLUME_BINS + 1)
centers = (volume_edges[1:] + volume_edges[:-1]) / 2
step = volume_edges[1] - volume_edges[0]


def volume_bin(volume: pl.Expr) -> pl.Expr:
    return (
        ((volume.cast(pl.Float64).log10() - VOLUME_RANGE[0]) / step)
        .floor()
        .clip(0, N_VOLUME_BINS - 1)
        .cast(pl.Int32)
        .alias("bin")
    )


volume_counts = (
    pl.scan_parquet(singles_stash.path)
    .select("post_pt_root_id", "volume")
    .join(cell_types.lazy(), on="post_pt_root_id", how="inner")
    .group_by("post_pt_root_id", volume_bin(pl.col("volume")))
    .len()
    .collect()
    .to_pandas()
    .pivot_table(index="post_pt_root_id", columns="bin", values="len", fill_value=0)
    .reindex(columns=range(N_VOLUME_BINS), fill_value=0)
    .astype(np.int64)
)
JOINT_TOL = 1e-4
JOINT_MAX_ITER = 20_000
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
assert joint_stash.exists(), "run bimodality.py first"
joint = joint_stash.load().to_pandas()

# %% W PER CELL, AS IN 8c OF `bimodality.py`
SD_FLOOR = 0.05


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


weights = []
type_components, type_pooled_weight = {}, {}
for cell_type in CELL_TYPES:
    ids = cells.index[(cells["cell_type"] == cell_type)].intersection(volume_counts.index)
    counts = volume_counts.loc[ids].to_numpy()
    best = joint.query("cell_type == @cell_type").sort_values("loglik").iloc[-1]
    components = [(best["mean_s"], best["sd_s"]), (best["mean_l"], best["sd_l"])]
    type_components[cell_type] = components
    p_small, p_large = (bin_probabilities(*c) for c in components)
    type_pooled_weight[cell_type] = fit_weights(
        counts.sum(axis=0, keepdims=True), p_small, p_large
    )[0][0]
    w, se, _ = fit_weights(counts, p_small, p_large)
    weights.append(
        pd.DataFrame(
            {"cell_type": cell_type, "w": w, "se": se, "n": counts.sum(axis=1)}, index=ids
        )
    )
weights = pd.concat(weights)

# %% 1: A LADDER OF PER-CELL MODELS, SCORED BY HELD-OUT LIKELIHOOD WITHIN THE CELL
# Each model is a mixture of a small and a large Gaussian of log10 volume, fit to the
# counts per bin of one cell. They differ in what is free per cell; the rest is the
# fit of 8c of `bimodality.py` for the type:
# - A, weight: w.
# - B, offset: c, a shift of both Gaussians, with the pooled weight of the type.
# - C, weight + offset: w and c.
# - D, free means: w and the two means. The SDs are those of the type.
# - E, full: w, the two means and the two SDs, each SD at least `SD_FLOOR`.
# A, B and C are fit by a grid search over w and c, D and E by EM on the bin centers.
# The score is held out within the cell: binomial thinning splits the spines of each
# cell into two halves, each model is fit to one half and scored on the other with the
# exact bin probabilities, and then the halves swap. A cell's score of a model is the
# sum over the two halves, so each spine counts once. The scores are stashed.
W_GRID = np.linspace(0, 1, 201)
C_GRID = np.linspace(-0.4, 0.4, 201)
MODELS = {
    "A": "A: weight",
    "B": "B: offset",
    "C": "C: weight + offset",
    "D": "D: free means",
    "E": "E: full",
}


def grid_best(counts: np.ndarray, log_p: np.ndarray) -> np.ndarray:
    """Per row of `counts`, the column of `log_p` (bins × parameters) that fits it
    best."""
    return np.concatenate(
        [
            (counts[start : start + 500] @ log_p).argmax(axis=1)
            for start in range(0, len(counts), 500)
        ]
    )


def cell_bin_probabilities(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Per row, the probability of each bin under a Gaussian, with open end bins."""
    cdf = norm.cdf(volume_edges[None, :], mean[:, None], sd[:, None])
    cdf[:, 0], cdf[:, -1] = 0, 1
    return np.diff(cdf, axis=1)


def free_log_p(counts, components, w_start, free_sd: bool) -> np.ndarray:
    """Per row of `counts`, the log probability of each bin under the mixture that
    `fit_free` fits to the row."""
    w, (mean_s, sd_s), (mean_l, sd_l) = fit_free(counts, components, w_start, free_sd)
    p = (1 - w)[:, None] * cell_bin_probabilities(mean_s, sd_s) + w[
        :, None
    ] * cell_bin_probabilities(mean_l, sd_l)
    return np.log(np.maximum(p, 1e-300))


def grid_log_p(cell_type: str) -> dict[str, np.ndarray]:
    """The log probabilities of the bins (bins × parameters) over the grids of A, B
    and C, for the Gaussians of `cell_type`."""
    components = type_components[cell_type]
    pooled_w = type_pooled_weight[cell_type]
    # Bins × c, per Gaussian.
    shifted = [
        np.stack([bin_probabilities(mean + c, sd) for c in C_GRID], axis=1)
        for mean, sd in components
    ]
    zero = np.argmin(np.abs(C_GRID))
    p_grid = (1 - W_GRID)[None, :, None] * shifted[0][:, None, :] + W_GRID[
        None, :, None
    ] * shifted[1][:, None, :]
    # Far in a tail, a bin of a shifted Gaussian can underflow to 0, and 0 spines ×
    # log 0 is NaN, so the probabilities have a floor.
    log_p = {
        "A": p_grid[:, :, zero],
        "B": (1 - pooled_w) * shifted[0] + pooled_w * shifted[1],
        "C": p_grid.reshape(N_VOLUME_BINS, -1),
    }
    return {model: np.log(np.maximum(p, 1e-300)) for model, p in log_p.items()}


def fitted_log_p(counts: np.ndarray, cell_type: str, grids: dict) -> tuple[dict, int]:
    """Per model, the log probabilities of the bins (rows × bins) of the model fit to
    each row of `counts`, and the number of C fits at the edge of the c grid."""
    fitted = {}
    for model, log_p in grids.items():
        best = grid_best(counts, log_p)
        fitted[model] = log_p[:, best].T
        if model == "C":
            edge_hits = np.isin(best % len(C_GRID), [0, len(C_GRID) - 1]).sum()
    for model, free_sd in [("D", False), ("E", True)]:
        fitted[model] = free_log_p(
            counts, type_components[cell_type], type_pooled_weight[cell_type], free_sd
        )
    return fitted, edge_hits


def ladder_scores(cell_type: str) -> pd.DataFrame:
    """Per cell of `cell_type`, the held-out log-likelihood of each model."""
    ids = weights.query("cell_type == @cell_type").index
    counts = volume_counts.loc[ids].to_numpy().astype(np.int64)
    grids = grid_log_p(cell_type)
    half = np.random.default_rng(0).binomial(counts, 0.5)
    scores = {model: np.zeros(len(ids)) for model in MODELS}
    edge_hits = 0
    for train, test in [(half, counts - half), (counts - half, half)]:
        fitted, hits = fitted_log_p(train, cell_type, grids)
        edge_hits += hits
        for model in MODELS:
            scores[model] += (test * fitted[model]).sum(axis=1)
    print(f"1 {cell_type}: {edge_hits} C fits at the edge of the c grid, over both halves")
    return pd.DataFrame(scores, index=ids).assign(cell_type=cell_type, n=counts.sum(axis=1))


ladder_stash = Stash(
    "size_distributions/bimodality/model_ladder",
    [singles_stash],
    root_ids=sorted(weights.index.tolist()),
    cell_types=CELL_TYPES,
    w_grid=len(W_GRID),
    c_grid=(C_GRID[0], C_GRID[-1], len(C_GRID)),
    sd_floor=SD_FLOOR,
    seed=0,
    components="joint",
)
if not ladder_stash.exists():
    ladder_stash.save(
        pd.concat([ladder_scores(t) for t in CELL_TYPES]).rename_axis("root_id").reset_index()
    )
ladder = ladder_stash.load().to_pandas().set_index("root_id")
ladder["w"] = weights.loc[ladder.index, "w"]

# Per type, the held-out gain of each model over A, in log-likelihood per spine, and
# the share of cells where the model beats A.
gains = {
    model: (ladder[model] - ladder["A"]) for model in MODELS if model != "A"
}
summary = pd.DataFrame(
    {
        f"{model} per spine (x1000)": 1000
        * gain.groupby(ladder["cell_type"]).sum()
        / ladder.groupby("cell_type")["n"].sum()
        for model, gain in gains.items()
    }
    | {
        f"{model} share of cells better": (gain > 0).groupby(ladder["cell_type"]).mean()
        for model, gain in gains.items()
    }
).loc[CELL_TYPES]
print("1 held-out gain over A:")
print(summary.round(3).to_string())

# Top: the summed gain per spine of each model over A. Bottom: per cell, the gain of
# B, C and D over A against w, as the median and quartiles in bins of w.
LADDER_COLORS = {"B": "tab:blue", "C": "tab:purple", "D": "tab:green", "E": "tab:orange"}
fig, axs = plt.subplots(
    2, len(CELL_TYPES), figsize=(3.2 * len(CELL_TYPES), 6), layout="constrained",
    sharey="row",
)
w_bins = np.linspace(0, 1, 26)
for j, cell_type in enumerate(CELL_TYPES):
    ax = axs[0, j]
    values = [summary.loc[cell_type, f"{model} per spine (x1000)"] for model in LADDER_COLORS]
    ax.bar(range(len(values)), values, color=list(LADDER_COLORS.values()))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(
        xticks=range(len(values)), xticklabels=list(LADDER_COLORS),
        title=TYPE_NAMES[cell_type],
    )
    ax = axs[1, j]
    data = ladder.query("cell_type == @cell_type")
    which = np.clip(np.digitize(data["w"], w_bins), 1, len(w_bins) - 1)
    w_centers = (w_bins[1:] + w_bins[:-1]) / 2
    for model in ["B", "C", "D"]:
        gain = (data[model] - data["A"]).groupby(which)
        enough = gain.size() >= 30
        quartiles = gain.quantile([0.25, 0.5, 0.75]).unstack()[enough]
        x = w_centers[quartiles.index - 1]
        ax.plot(x, quartiles[0.5], color=LADDER_COLORS[model], label=MODELS[model])
        ax.fill_between(x, quartiles[0.25], quartiles[0.75], color=LADDER_COLORS[model], alpha=0.2, linewidth=0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(xlim=(0, 1))
axs[0, 0].set_ylabel("Held-out gain over A\nper spine (×1000)")
axs[1, 0].set_ylabel("Held-out gain over A\nper cell (log-likelihood)")
axs[1, len(CELL_TYPES) // 2].set_xlabel("w of the cell (model A, all spines)")
axs[1, -1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize="small")
save_matplotlib_figure(fig, "model_ladder", out_path, formats=["png"])

# %% 2: THE MODELS OF 1 ON EXAMPLE CELLS
# Cells of the focus type at even quantiles of w, one per row, and the models, one per
# column. Each panel is the histogram of the cell and the model fit to all its spines,
# both as densities per log10 unit at the resolution of the bins, with A dashed for
# reference. The number is the held-out gain of the model over A from 1.
EXAMPLE_QUANTILES = np.linspace(0.05, 0.95, 6)
MODEL_COLORS = {"A": "black"} | LADDER_COLORS
focus = weights.query("cell_type == @FOCUS_TYPE").sort_values("w")
example_ids = focus.index[(EXAMPLE_QUANTILES * (len(focus) - 1)).round().astype(int)]
example_counts = volume_counts.loc[example_ids].to_numpy()
example_fits, _ = fitted_log_p(example_counts, FOCUS_TYPE, grid_log_p(FOCUS_TYPE))
fig, axs = plt.subplots(
    len(example_ids), len(MODELS), figsize=(2.6 * len(MODELS), 1.9 * len(example_ids)),
    layout="constrained", sharex=True, sharey="row",
)
for i, root_id in enumerate(example_ids):
    counts = example_counts[i]
    for j, model in enumerate(MODELS):
        ax = axs[i, j]
        histogram(ax, 10**centers, 10**volume_edges, weights=counts, log=True, color="grey")
        if model != "A":
            histogram(
                ax, 10**centers, 10**volume_edges, weights=np.exp(example_fits["A"][i]),
                log=True, fill=False, color="black", linestyle="--", linewidth=0.8,
            )
        histogram(
            ax, 10**centers, 10**volume_edges, weights=np.exp(example_fits[model][i]),
            log=True, fill=False, color=MODEL_COLORS[model],
        )
        gain = ladder.loc[root_id, model] - ladder.loc[root_id, "A"]
        label = f"w={focus.loc[root_id, 'w']:.2f}\nn={counts.sum()}" if model == "A" else f"{gain:+.0f}"
        ax.text(0.03, 0.95, label, transform=ax.transAxes, va="top", fontsize="x-small")
        ax.set(xscale="log", xlim=(10**6.7, 10**9))
        if i == 0:
            ax.set_title(MODELS[model], fontsize="medium", color=MODEL_COLORS[model])
fig.supxlabel(VOLUME_LABEL + ", single-input unitary spines")
fig.suptitle(
    f"{FOCUS}: example cells at even quantiles of w. Number: held-out gain over A "
    "(log-likelihood, both halves)"
)
save_matplotlib_figure(fig, f"model_fits_cells_{FOCUS_TYPE}", out_path, formats=["png"])


# %% 3: THE SPINES OF THE FOCUS TYPE ON THEIR STEMS AND SEGMENTS
# The cells of the focus type in `weights` with a local skeleton file, or a random
# `N_BRANCH_CELLS` of them (all of them if None). The spines are the single-input
# unitary spines of `single_input_spines`, with their bin of log10 volume.
N_BRANCH_CELLS = 300
local_ids = {
    int(path.stem)
    for cache in (SKELETON_CACHE, L4IT_SKELETON_CACHE)
    for path in cache.glob("*.osy")
}
branch_ids = sorted(set(weights.query("cell_type == @FOCUS_TYPE").index) & local_ids)
if N_BRANCH_CELLS is not None:
    branch_ids = sorted(
        np.random.default_rng(0).choice(branch_ids, N_BRANCH_CELLS, replace=False).tolist()
    )
print(f"3 {FOCUS} cells with a local skeleton: {len(branch_ids):,}")


def stems(skel) -> np.ndarray:
    """Per positional vertex, its ancestor that is a child of the root (itself, if it
    is one). The root keeps its own index."""
    parent = skel.parent_node_array
    stem = np.arange(skel.n_vertices)
    while True:
        up = parent[stem]
        move = (up >= 0) & (up != skel.root_positional)
        if not move.any():
            return stem
        stem[move] = up[move]


def spine_branches(root_id: int, spines: pl.DataFrame) -> pl.DataFrame:
    """The `spines` of `root_id` on the dendrite, with their stem and segment."""
    cell = cached_skeleton(root_id)
    skel = cell.skeleton
    post = cell.annotations["post_syn"]
    spines = spines.join(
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
    vertex = spines["vertex"].to_numpy()
    keep = dendrite_mask(skel)[vertex] & (vertex != skel.root_positional)
    vertex = vertex[keep]
    return pl.DataFrame(
        {
            "root_id": np.full(len(vertex), root_id, dtype=np.int64),
            "vertex": vertex.astype(np.int32),
            "stem": stems(skel)[vertex].astype(np.int32),
            "segment": np.asarray(skel.segment_map)[vertex].astype(np.int32),
            "bin": spines["bin"].to_numpy()[keep],
        }
    )


def load_branch_spines(name: str, root_ids: list[int]) -> pl.DataFrame:
    """The spines of `root_ids` on their stems and segments, from the stash `name`,
    which is made if it does not exist."""
    stash = Stash(
        f"size_distributions/mixture_models/{name}",
        stash_inputs,
        root_ids=root_ids,
        volume_range=VOLUME_RANGE,
        n_bins=N_VOLUME_BINS,
        version=VERSION,
    )
    if not stash.exists():
        where = pl.col("post_pt_root_id").is_in(pl.Series(root_ids).implode())
        synapses = census_synapses(
            where,
            then=lambda part: part.filter(
                pl.col("tag") == "spine",
                (pl.col("spine_unitary_pred_label") == "unitary").fill_null(False),
                pl.col("spine_n_pre_root_ids") == 1,
                pl.col("spine_size_nm3") > 0,
            ).select(
                "post_pt_root_id", "synapse_id",
                volume_bin(pl.col("spine_size_nm3").cast(pl.Float32)),
            ),
        ).partition_by("post_pt_root_id", as_dict=True, include_key=False)
        with ThreadPoolExecutor(max_workers=8) as executor:
            parts = executor.map(
                lambda root_id: spine_branches(root_id, synapses[(root_id,)]), root_ids
            )
            stash.save(pl.concat(list(parts)))
    return stash.load().sort("root_id")


branch_spines = load_branch_spines("branch_spines", branch_ids)
n_mapped = branch_spines.group_by("root_id").len().to_pandas().set_index("root_id")["len"]
print(
    f"3 {len(branch_spines):,} spines on the dendrite, median share of the spines of a "
    f"cell {np.median(n_mapped / weights.loc[n_mapped.index, 'n']):.3f}"
)
for level in ["stem", "segment"]:
    sizes = branch_spines.group_by("root_id", level).len()["len"]
    print(
        f"3 {level}s with a spine: {len(sizes):,}, spines per {level}: median "
        f"{sizes.median():.0f}, share of {level}s with 20 or more "
        f"{(sizes >= 20).mean():.2f}"
    )

# %% 3a: W PER BRANCH, DRAWN AROUND W OF THE CELL
# The model: the w of a branch has a Beta distribution with mean m, the weight of its
# cell, and concentration κ, which the branches of the type share. The spines of the
# branch are the mixture of 8c with that w, on the Gaussians of the type. A large κ
# puts every branch at m, so w is a cell-level effect, and κ = ∞ is the model of one w
# per cell. A small κ lets the branches of a cell differ. The fit maximizes the
# marginal likelihood, where the w of each branch is integrated out, so a small κ does
# not win by default. The integral is a sum over `N_W` bins of w, with the likelihood
# of the branch at the bin center and the Beta mass of the bin. m is a bin center
# too, fit per cell for each κ of `KAPPA_GRID`, and κ is the one with the best total.
# With m and κ, the variance of w over the branches of a cell is m(1 - m) / (κ + 1).
# The cells go in chunks of `CHUNK_CELLS`, because a chunk holds the likelihood of
# each of its branches at each w.
N_W = 200
W_EDGES = np.linspace(0, 1, N_W + 1)
W_MID = (W_EDGES[1:] + W_EDGES[:-1]) / 2
KAPPA_GRID = np.logspace(0, 4, 33)
KAPPAS = np.append(KAPPA_GRID, np.inf)
CHUNK_CELLS = 500
LEVELS = {"stem": "Stems", "segment": "Segments"}
p_small, p_large = (bin_probabilities(*c) for c in type_components[FOCUS_TYPE])
# Bins × w.
log_p = np.log(np.maximum((1 - W_MID) * p_small[:, None] + W_MID * p_large[:, None], 1e-300))
# Per κ, the Beta mass of each bin of w (m × w), with m at each w of `W_MID`.
priors = [
    np.diff(beta_dist.cdf(W_EDGES, W_MID[:, None] * k, (1 - W_MID[:, None]) * k), axis=1)
    for k in KAPPA_GRID
]
log_priors = [np.log(np.maximum(prior, 1e-300)) for prior in priors]
cell_order = branch_spines["root_id"].unique(maintain_order=True).to_numpy()
starts = np.searchsorted(branch_spines["root_id"].to_numpy(), cell_order)
chunk_bounds = np.append(starts[::CHUNK_CELLS], len(branch_spines))
# Each spine goes to one of two halves, for the held-out scores of 3b.
half = np.random.default_rng(0).integers(0, 2, len(branch_spines))
branch_spines = branch_spines.with_columns(half=pl.Series(half, dtype=pl.Int64))


def chunks(level: str):
    """Per chunk of cells: the counts per bin of each branch of `level` in each half
    (halves × branches × bins), the index of the cell of each branch within the chunk,
    the id of each branch within its cell, and the index of the first cell of the chunk
    in `cell_order`."""
    for k, (start, stop) in enumerate(zip(chunk_bounds[:-1], chunk_bounds[1:])):
        part = branch_spines[start:stop]
        keys = part.select("root_id", level).unique().sort("root_id", level)
        keys = keys.with_columns(
            branch=pl.int_range(pl.len(), dtype=pl.Int64),
            cell=pl.col("root_id").rank("dense").cast(pl.Int64) - 1,
        )
        data = part.join(keys, on=["root_id", level])
        flat = (data["half"] * len(keys) + data["branch"]) * N_VOLUME_BINS + data["bin"]
        counts = np.bincount(flat.to_numpy(), minlength=2 * len(keys) * N_VOLUME_BINS)
        yield (
            counts.reshape(2, len(keys), N_VOLUME_BINS), keys["cell"].to_numpy(),
            keys[level].to_numpy(), k * CHUNK_CELLS,
        )


def cell_sum(cell: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Per cell, the sum of the rows of `values` (one row per branch)."""
    to_cell = sparse.csr_array(
        (np.ones(len(cell)), (cell, np.arange(len(cell)))), shape=(cell.max() + 1, len(cell))
    )
    return to_cell @ values


def profile(counts: np.ndarray, cell: np.ndarray):
    """Per κ of `KAPPAS` and per cell, the best marginal log-likelihood over m, and
    the index of that m in `W_MID` (κ × cells, each)."""
    loglik = counts @ log_p
    top = loglik.max(axis=1, keepdims=True)
    scaled = np.exp(loglik - top)
    totals = [
        cell_sum(cell, top + np.log(np.maximum(scaled @ prior.T, 1e-300)))
        for prior in priors
    ]
    totals.append(cell_sum(cell, loglik))
    totals = np.stack(totals)
    return totals.max(axis=2), totals.argmax(axis=2)


SPLITS = ["all", 0, 1]
fits = {}
for level in LEVELS:
    parts = {split: [] for split in SPLITS}
    for counts, cell, _, _ in chunks(level):
        for split, split_counts in zip(SPLITS, [counts.sum(axis=0), counts[0], counts[1]]):
            parts[split].append(profile(split_counts, cell))
    fits[level] = {
        split: tuple(np.concatenate([p[i] for p in parts[split]], axis=1) for i in range(2))
        for split in SPLITS
    }
    totals = fits[level]["all"][0].sum(axis=1)
    print(
        f"3a {level}: κ = {KAPPAS[totals.argmax()]:.3g}, 2 × log-likelihood gain over "
        f"κ = ∞ {2 * (totals.max() - totals[-1]):.0f}"
    )

# %% 3b: HELD-OUT SCORES, AND W PER BRANCH
# Each model is fit to one half of the spines and scored on the other, and then the
# halves swap, so each spine counts once. The models:
# - cell: w per cell (κ = ∞).
# - branch: w per branch, by maximum likelihood on the grid of w. A branch with no
#   spine in the train half takes w of its cell.
# - beta: the model of 3a, with κ and m fit to the train half. The score of a branch is
#   the log-likelihood of its test spines averaged over the posterior of its w given
#   its train spines.
# Per branch, w is also fit to all its spines: by maximum likelihood, and as the
# posterior mean under the model of 3a.
HELDOUT_MODELS = {"branch": "Maximum likelihood", "beta": "Beta model"}


def heldout(train, test, m_cell, m_beta, kappa_index) -> dict:
    """Per branch, the test log-likelihood of each model fit to `train`. `m_cell` and
    `m_beta` are the indices in `W_MID` of the m of the cell of each branch, at κ = ∞
    and at the κ of `kappa_index`."""
    loglik, test_loglik = train @ log_p, test @ log_p
    rows = np.arange(len(train))
    w_branch = np.where(train.sum(axis=1) > 0, loglik.argmax(axis=1), m_cell)
    if kappa_index == len(KAPPA_GRID):
        beta_score = test_loglik[rows, m_beta]
    else:
        log_post = loglik + log_priors[kappa_index][m_beta]
        log_post -= logsumexp(log_post, axis=1, keepdims=True)
        beta_score = logsumexp(log_post + test_loglik, axis=1)
    return {
        "cell": test_loglik[rows, m_cell],
        "branch": test_loglik[rows, w_branch],
        "beta": beta_score,
    }


scores, branch_weights, summary = {}, [], []
for level in LEVELS:
    kappa_index = {split: fits[level][split][0].sum(axis=1).argmax() for split in SPLITS}
    level_scores = {model: np.zeros(len(cell_order)) for model in ["cell", *HELDOUT_MODELS]}
    for counts, cell, branch, offset in chunks(level):
        index = offset + cell
        for train_half in [0, 1]:
            _, m = fits[level][train_half]
            branch_scores = heldout(
                counts[train_half], counts[1 - train_half], m[-1, index],
                m[kappa_index[train_half], index], kappa_index[train_half],
            )
            for model, values in branch_scores.items():
                level_scores[model][offset : offset + cell.max() + 1] += cell_sum(cell, values)
        all_counts = counts.sum(axis=0)
        loglik = all_counts @ log_p
        _, m = fits[level]["all"]
        k = kappa_index["all"]
        if k < len(KAPPA_GRID):
            log_post = loglik + log_priors[k][m[k, index]]
            post_mean = np.exp(log_post - logsumexp(log_post, axis=1, keepdims=True)) @ W_MID
        else:
            post_mean = W_MID[m[k, index]]
        branch_weights.append(
            pd.DataFrame(
                {
                    "level": level, "root_id": cell_order[index], "branch": branch,
                    "n": all_counts.sum(axis=1),
                    "w_branch": W_MID[loglik.argmax(axis=1)], "w_posterior": post_mean,
                    "w_cell": W_MID[m[-1, index]],
                }
            )
        )
    scores[level] = level_scores
    totals = fits[level]["all"][0].sum(axis=1)
    kappa = KAPPAS[kappa_index["all"]]
    m = W_MID[fits[level]["all"][1][kappa_index["all"]]]
    within = np.mean(m * (1 - m) / (kappa + 1))
    between = m.var()
    n_spines = len(branch_spines)
    summary.append(
        {
            "level": level, "kappa": kappa,
            "lr_vs_cell": 2 * (totals.max() - totals[-1]),
            "kappa_halves": [KAPPAS[kappa_index[0]], KAPPAS[kappa_index[1]]],
            "sd_w_between_cells": np.sqrt(between), "sd_w_within_cell": np.sqrt(within),
            "share_within": within / (within + between),
        }
        | {
            f"heldout_{model} (x1000 per spine)": 1000
            * (level_scores[model] - level_scores["cell"]).sum()
            / n_spines
            for model in HELDOUT_MODELS
        }
        | {
            f"{model} share of cells better": (level_scores[model] > level_scores["cell"]).mean()
            for model in HELDOUT_MODELS
        }
    )
branch_weights = pd.concat(branch_weights)
summary = pd.DataFrame(summary).set_index("level")
print(f"3b {FOCUS}, {len(cell_order):,} cells:")
print(summary.T.to_string())

# %% 3c: FIGURES OF THE BRANCH MODELS
# The fit of κ: the total marginal log-likelihood of all the spines against κ, over
# that of κ = ∞, per spine.
LEVEL_COLORS = {"stem": "tab:blue", "segment": "tab:orange"}
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
peaks = []
for level, label in LEVELS.items():
    totals = fits[level]["all"][0].sum(axis=1)
    gain = 1000 * (totals[:-1] - totals[-1]) / len(branch_spines)
    ax.plot(KAPPA_GRID, gain, color=LEVEL_COLORS[level], label=label)
    best = gain.argmax()
    ax.scatter(KAPPA_GRID[best], gain[best], color=LEVEL_COLORS[level], zorder=3)
    peaks.append(gain[best])
ax.axhline(0, color="black", linewidth=0.8)
# The gain falls far below 0 at small κ, so the y axis is cut to show the peaks.
ax.set(
    xscale="log", xlabel="κ (concentration of branch w)", ylim=(-2, 2 * max(peaks) + 0.2),
    ylabel="Gain over κ = ∞\nper spine (×1000)", title=f"{FOCUS}, all spines",
)
ax.legend()
save_matplotlib_figure(fig, f"branch_kappa_{FOCUS_TYPE}", out_path, formats=["png"])

# The held-out gains over w per cell.
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
labels, values, colors = [], [], []
for level, level_label in LEVELS.items():
    for model, model_label in HELDOUT_MODELS.items():
        labels.append(f"{level_label}:\n{model_label.lower()}")
        values.append(summary.loc[level, f"heldout_{model} (x1000 per spine)"])
        colors.append(LEVEL_COLORS[level])
ax.bar(range(len(values)), values, color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.set(
    xticks=range(len(values)), xticklabels=labels,
    ylabel="Held-out gain over w per cell\nper spine (×1000)", title=FOCUS,
)
ax.tick_params(axis="x", labelsize="small")
save_matplotlib_figure(fig, f"branch_heldout_{FOCUS_TYPE}", out_path, formats=["png"])

# w per branch against w of its cell, for the branches with `MIN_PLOT_SPINES` or more
# spines. The maximum likelihood w holds the noise of a branch estimate. The lines are
# m ± 2 SD of the Beta model of 3a, the spread of w with the noise removed.
MIN_PLOT_SPINES = 50
fig, axs = plt.subplots(
    2, len(LEVELS), figsize=(6 * len(LEVELS), 11), layout="constrained", sharex=True,
    sharey=True,
)
grid = np.linspace(0, 1, 101)
for j, (level, label) in enumerate(LEVELS.items()):
    data = branch_weights.query("level == @level and n >= @MIN_PLOT_SPINES")
    kappa = summary.loc[level, "kappa"]
    sd = np.sqrt(grid * (1 - grid) / (kappa + 1))
    for i, (column, name) in enumerate(
        [("w_branch", "maximum\nlikelihood"), ("w_posterior", "posterior mean")]
    ):
        ax = axs[i, j]
        ax.hist2d(
            data["w_cell"], data[column], bins=np.linspace(0, 1, 61), cmap="Greys",
            cmin=1, rasterized=True,
        )
        ax.plot(grid, grid, color="tab:red", linewidth=1)
        for sign in [-2, 2]:
            ax.plot(grid, grid + sign * sd, color="tab:red", linestyle="--", linewidth=1)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        if j == 0:
            ax.set_ylabel(f"Branch w, {name}")
        if i == 0:
            ax.set_title(f"{label}, {MIN_PLOT_SPINES}+ spines\nn={len(data):,}, κ={kappa:.3g}")
for ax in axs[-1]:
    ax.set_xlabel("Cell w")
save_matplotlib_figure(fig, f"branch_weights_{FOCUS_TYPE}", out_path, formats=["png"])

# %% 3d: THE BRANCH MODELS ON EXAMPLE CELLS
# The dendrites are drawn as in the mugshots of `bimodality.py`: in the streamline
# frame, with the first principal axis of the dendrite in x and z across, and depth
# down. A spine is a dot at the skeleton vertex of its synapse.
stem_weights = branch_weights.query("level == 'stem'")
segment_weights = branch_weights.query("level == 'segment'")
cell_w = stem_weights.drop_duplicates("root_id").set_index("root_id")["w_cell"]
fine = np.linspace(*VOLUME_RANGE, 400)
components = type_components[FOCUS_TYPE]
part_densities = [norm.pdf(fine, mean, sd) for mean, sd in components]


def mixture_density(w: float) -> np.ndarray:
    """The density per log10 unit on `fine` of the mixture of the focus type at `w`."""
    return (1 - w) * part_densities[0] + w * part_densities[1]


def dendrite_xy(skel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The dendrite edges of `skel` (positional vertex pairs), the 2D position (µm) of
    each vertex with the soma at (0, 0), and the dendrite mask."""
    xyz = frame_points(
        np.asarray(skel.vertices, dtype=float), np.asarray(skel.root_location, dtype=float)
    )
    xyz = xyz - xyz[skel.root_positional]
    mask = dendrite_mask(skel)
    horizontal = PCA(n_components=1).fit(xyz[mask][:, [0, 2]]).transform(xyz[:, [0, 2]])[:, 0]
    horizontal -= horizontal[skel.root_positional]
    # The PCA sign is arbitrary. Put the bigger half of the arbor on the right.
    if np.median(horizontal[mask]) < 0:
        horizontal = -horizontal
    parent = skel.parent_node_array
    child = np.flatnonzero(mask & (parent >= 0))
    child = child[mask[parent[child]]]
    return np.column_stack([child, parent[child]]), np.column_stack([horizontal, xyz[:, 1]]), mask


def branch_values(skel, mask, level: str, weights_of: pd.DataFrame, column: str) -> np.ndarray:
    """Per positional vertex of `skel`, the `column` of the branch of `level` that holds
    it, from `weights_of` (rows of one cell). NaN off the dendrite or for a branch with
    no row."""
    branch = stems(skel) if level == "stem" else np.asarray(skel.segment_map)
    lookup = np.full(branch.max() + 1, np.nan)
    lookup[weights_of["branch"].to_numpy()] = weights_of[column].to_numpy()
    return np.where(mask, lookup[branch], np.nan)


# The model on one cell: the cell of 0.2 or more w with 4 or more stems of 100 or
# more spines that is nearest the median w of such cells. Top: the two Gaussians of
# the type, the Beta distribution of the w of a branch around the w of the cell, and
# the dendrite with its largest stems in color. Bottom: per stem, the histogram of
# its spines, the mixture at its own w (maximum likelihood) and at the w of the cell.
N_EXAMPLE_STEMS = 5
STEM_COLORS = list(plt.get_cmap("tab10").colors[:N_EXAMPLE_STEMS])
large_stems = stem_weights.query("n >= 100").groupby("root_id").size()
candidates = cell_w.loc[large_stems.index[large_stems >= 4]].loc[lambda w: w >= 0.2]
example_id = (candidates - candidates.median()).abs().idxmin()
m = cell_w[example_id]
example_stems = (
    stem_weights.query("root_id == @example_id").sort_values("n", ascending=False)
)
skel = cached_skeleton(example_id).skeleton
edges, xy, mask = dendrite_xy(skel)

fig = plt.figure(figsize=(17, 9), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.8])
ax_parts, ax_beta, ax_skel = top.subplots(1, 3, width_ratios=[1, 1, 1.3])
counts = volume_counts.loc[example_id].to_numpy()
histogram(ax_parts, centers, volume_edges, weights=counts, color="0.6", label="All spines of the cell")
ax_parts.plot(fine, (1 - m) * part_densities[0], color="tab:blue", label="Small Gaussian × (1 - w)")
ax_parts.plot(fine, m * part_densities[1], color="tab:red", label="Large Gaussian × w")
ax_parts.plot(fine, mixture_density(m), color="black", label=f"Mixture, cell w={m:.2f}")
ax_parts.set(
    xlim=(6.5, 9.2), xlabel="log10 spine volume (nm³)",
    title="1. The Gaussians of the type, mixed by w",
)
ax_parts.legend(fontsize="x-small", loc="upper left")
w_line = np.linspace(0.001, 0.999, 999)
for level, label in LEVELS.items():
    kappa = summary.loc[level, "kappa"]
    ax_beta.plot(
        w_line, beta_dist.pdf(w_line, m * kappa, (1 - m) * kappa), color=LEVEL_COLORS[level],
        label=f"{label}, fitted κ={kappa:.3g}",
    )
ax_beta.plot(
    w_line, beta_dist.pdf(w_line, m * 10, (1 - m) * 10), color="0.5", linestyle=":",
    label="For contrast, κ=10",
)
ax_beta.axvline(m, color="black", linestyle="--", linewidth=1)
ax_beta.set(
    xlim=(0, 1), xlabel="w of a branch", ylabel="Density",
    title="2. Branch w drawn around the cell w",
)
ax_beta.legend(fontsize="x-small")
stem_rank = np.full(skel.n_vertices, np.nan)
for k, stem in enumerate(example_stems["branch"].head(N_EXAMPLE_STEMS)):
    stem_rank[stems(skel) == stem] = k
add_skeleton(
    ax_skel, edges, xy, values=np.where(mask, stem_rank, np.nan),
    cmap=mpl.colors.ListedColormap(STEM_COLORS), clim=(-0.5, N_EXAMPLE_STEMS - 0.5),
    nan_color="0.75", linewidths=1.2,
)
ax_skel.scatter(0, 0, color="black", s=30, zorder=3)
ax_skel.set(aspect="equal", title=f"3. The dendrite of {example_id}, by stem")
ax_skel.autoscale()
ax_skel.invert_yaxis()
ax_skel.axis("off")
axs = bottom.subplots(1, N_EXAMPLE_STEMS, sharex=True, sharey=True)
cell_spines = branch_spines.filter(pl.col("root_id") == example_id)
for ax, color, (_, row) in zip(axs, STEM_COLORS, example_stems.head(N_EXAMPLE_STEMS).iterrows()):
    bins = cell_spines.filter(pl.col("stem") == row["branch"])["bin"].to_numpy()
    stem_counts = np.bincount(bins, minlength=N_VOLUME_BINS)
    histogram(ax, centers, volume_edges, weights=stem_counts, color=color)
    ax.plot(fine, mixture_density(row["w_branch"]), color=color, linewidth=2, label="Stem w")
    ax.plot(fine, mixture_density(m), color="black", linestyle="--", linewidth=1.2, label="Cell w")
    ax.text(
        0.03, 0.97, f"n={row['n']:.0f}\nw={row['w_branch']:.2f} (ML)\n"
        f"w={row['w_posterior']:.2f} (posterior)", transform=ax.transAxes, va="top",
        fontsize="x-small",
    )
    ax.set(xlim=(6.5, 9.2), xlabel="log10 spine volume (nm³)")
axs[-1].legend(fontsize="x-small", loc="upper right")
bottom.suptitle(f"4. The {N_EXAMPLE_STEMS} largest stems: their spines, with the mixture at the stem w and at the cell w")
save_matplotlib_figure(fig, f"branch_model_{FOCUS_TYPE}", out_path, formats=["png"])

# Example cells at even quantiles of w of the cell, one per column. Row 1: the spines,
# colored by log10 volume. Rows 2 and 3: each segment colored by its w, by maximum
# likelihood (segments with `MIN_COLOR_SPINES` or more spines) and as the posterior
# mean under the Beta model. Grey segments have no estimate.
N_GALLERY = 6
MIN_COLOR_SPINES = 20
W_CLIM = (0, 0.7)
volume_clim = (components[0][0] - components[0][1], components[1][0] + components[1][1])
ordered = cell_w.sort_values()
gallery_ids = ordered.index[(np.linspace(0.05, 0.95, N_GALLERY) * (len(ordered) - 1)).round().astype(int)]
fig, axs = plt.subplots(3, N_GALLERY, figsize=(3.2 * N_GALLERY, 12), layout="constrained")
for j, root_id in enumerate(gallery_ids):
    skel = cached_skeleton(root_id).skeleton
    edges, xy, mask = dendrite_xy(skel)
    spines = branch_spines.filter(pl.col("root_id") == root_id)
    own = segment_weights.query("root_id == @root_id")
    ax = axs[0, j]
    add_skeleton(ax, edges, xy, color="0.8", linewidths=0.8)
    dots = ax.scatter(
        *xy[spines["vertex"].to_numpy()].T, c=centers[spines["bin"].to_numpy()], s=2,
        cmap="coolwarm", vmin=volume_clim[0], vmax=volume_clim[1], linewidth=0,
        rasterized=True,
    )
    ax.set_title(f"{root_id}\ncell w={cell_w[root_id]:.2f}, {len(spines):,} spines", fontsize="small")
    for i, (column, rows) in enumerate(
        [("w_branch", own.query("n >= @MIN_COLOR_SPINES")), ("w_posterior", own)], start=1
    ):
        lines = add_skeleton(
            axs[i, j], edges, xy, values=branch_values(skel, mask, "segment", rows, column),
            cmap="viridis", clim=W_CLIM, nan_color="0.85", linewidths=1.2,
        )
    for ax in axs[:, j]:
        ax.scatter(0, 0, color="black", s=15, zorder=3)
        ax.set(aspect="equal")
        ax.autoscale()
        ax.invert_yaxis()
        ax.axis("off")
fig.colorbar(dots, ax=axs[0], label="log10 spine\nvolume (nm³)", shrink=0.7)
for i, name in [(1, f"Segment w, maximum\nlikelihood ({MIN_COLOR_SPINES}+ spines)"), (2, "Segment w,\nposterior mean")]:
    fig.colorbar(lines, ax=axs[i], label=name, shrink=0.7)
fig.suptitle(f"{FOCUS}: example cells at even quantiles of the cell w")
save_matplotlib_figure(fig, f"branch_skeletons_{FOCUS_TYPE}", out_path, formats=["png"])

# The data version of `schematic_branch_weights` of `mixture_schematics.py`, for
# example cells at the 10th, 50th and 90th percentile of the cell w, among the cells
# with `MIN_GOOD_SEGMENTS` or more segments of `MIN_COLOR_SPINES` or more spines. Per
# cell: the w of its segments (maximum likelihood, segments with `MIN_COLOR_SPINES` or
# more spines), and the dendrite colored by w, by maximum likelihood and as the
# posterior mean. A segment of few spines has a noisy w, so the histogram has two
# references, each simulated `N_SIMULATIONS` times with the spine counts of the
# segments: every segment at the cell w ("noise only"), and the w of each segment drawn
# from the fitted Beta model. The colors and the math font are those of the schematic.
MIN_GOOD_SEGMENTS = 15
N_SIMULATIONS = 50
SCHEMATIC_W_CLIM = (0, 0.8)
kappa = summary.loc["segment", "kappa"]
good = segment_weights.query("n >= @MIN_COLOR_SPINES")
n_good = good.groupby("root_id").size()
pool = cell_w.loc[n_good.index[n_good >= MIN_GOOD_SEGMENTS]].sort_values()
cell_examples = pool.index[(np.array([0.1, 0.5, 0.9]) * (len(pool) - 1)).round().astype(int)]
simulation_rng = np.random.default_rng(0)


def simulated_weights(n: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The maximum likelihood w of segments of `n` spines, each drawn from the mixture
    at its row of `w` (segments × simulations)."""
    p = (1 - w)[..., None] * p_small + w[..., None] * p_large
    counts = simulation_rng.multinomial(np.broadcast_to(n[:, None], w.shape), p)
    return W_MID[(counts @ log_p).argmax(axis=-1)]


w_bins = np.linspace(0, 1, 51)
with plt.rc_context({"mathtext.fontset": "cm"}):
    fig, axs = plt.subplots(
        len(cell_examples), 3, figsize=(14, 4.4 * len(cell_examples)), layout="constrained",
        width_ratios=[1.3, 1, 1],
    )
    for i, root_id in enumerate(cell_examples):
        m = cell_w[root_id]
        rows = good.query("root_id == @root_id")
        n = rows["n"].to_numpy()
        noise_only = simulated_weights(n, np.full((len(n), N_SIMULATIONS), m))
        beta_model = simulated_weights(
            n, beta_dist.rvs(m * kappa, (1 - m) * kappa, size=(len(n), N_SIMULATIONS),
                             random_state=simulation_rng)
        )
        ax = axs[i, 0]
        histogram(ax, rows["w_branch"], w_bins, color="0.6", label="Observed")
        for values, color, label in [
            (noise_only, "black", "Noise only: one $w$ per cell"),
            (beta_model, "tab:orange", f"Fitted Beta model, $\\kappa = {kappa:.3g}$"),
        ]:
            histogram(ax, values.ravel(), w_bins, fill=False, color=color, label=label)
        ax.axvline(m, color="black", linestyle="--", linewidth=1)
        ax.set(
            xlim=(0, 1), xlabel="$w$ of a segment (maximum likelihood)",
            title=f"{root_id}: cell $w$: $m = {m:.2f}$\n{len(rows)} segments with "
            f"{MIN_COLOR_SPINES}+ spines, median {np.median(n):.0f} spines",
        )
        ax.spines[["left", "top", "right"]].set_visible(False)
        if i == 0:
            ax.legend(frameon=False, fontsize="x-small", loc="upper right")
        skel = cached_skeleton(root_id).skeleton
        edges, xy, mask = dendrite_xy(skel)
        own = segment_weights.query("root_id == @root_id")
        for ax, column, rows_of, title in [
            (axs[i, 1], "w_branch", good.query("root_id == @root_id"), "Maximum likelihood"),
            (axs[i, 2], "w_posterior", own, "Posterior mean"),
        ]:
            lines = add_skeleton(
                ax, edges, xy, values=branch_values(skel, mask, "segment", rows_of, column),
                cmap="viridis", clim=SCHEMATIC_W_CLIM, nan_color="0.85", linewidths=1.5,
            )
            ax.scatter(0, 0, s=40, color="black", zorder=3)
            ax.set(aspect="equal", title=title if i == 0 else "")
            ax.autoscale()
            ax.invert_yaxis()
            ax.axis("off")
    fig.colorbar(lines, ax=axs[:, 1:], label="$w$ of the segment", shrink=0.5)
    fig.suptitle(
        f"{FOCUS}: the $w$ of the segments of cells at the 10th, 50th and 90th percentile "
        "of the cell $w$. Grey: no estimate."
    )
    save_matplotlib_figure(fig, f"branch_weights_cells_{FOCUS_TYPE}", out_path, formats=["png"])

# %% 4: IS THE SPREAD BETWEEN THE SEGMENTS OF A CELL MORE THAN ITS SPINES GIVE?
# The column cells of `CELL_TYPES` in `weights` with a local skeleton file. Per cell,
# the statistic is the one-way ANOVA F of log10 spine volume (at the bin centers)
# across its segments with `MIN_TEST_SPINES` or more spines. The spines of smaller
# segments drop. A large F means that the segment means differ by more than the spread
# within the segments gives. F is compared with two nulls, `N_NULL` draws each:
# - shuffle: the volumes of the spines of the cell permuted across its spines
#   (`scipy.stats.permutation_test`). This keeps the volumes of the cell, and drops
#   where they sit.
# - sampled: each spine drawn from the mixture at the w of the cell, on the Gaussians
#   of its type.
# Per cell and null: the ratio of F to the mean null F, and the p-value, (1 + the
# null draws at or above F) / (1 + `N_NULL`). With no segment effect, the p-values are
# uniform over the cells. The excess share is η², the share of the variance of log
# volume in the cell that is between segments, minus its mean under the shuffle.
MIN_TEST_SPINES = 5
N_NULL = 1000
is_column = cells["is_column"].fillna(False).astype(bool)
column_ids = sorted(set(cells.index[is_column]) & set(weights.index) & local_ids)
column_spines = load_branch_spines("column_branch_spines", column_ids)
type_bin_probabilities = {
    cell_type: [bin_probabilities(*c) for c in components]
    for cell_type, components in type_components.items()
}


def f_statistic(*samples, axis=-1):
    return f_oneway(*samples, axis=axis).statistic


def eta_squared(f, n_groups: int, n: int):
    """The share of the variance between groups, from the F of `n` values in
    `n_groups` groups."""
    between, within = n_groups - 1, n - n_groups
    return f * between / (f * between + within)


def segment_test(spines: pl.DataFrame, cell_type: str, w: float, seed) -> dict:
    """F of the segments of one cell, from its `spines`, and its two nulls."""
    rng = np.random.default_rng(seed)
    large_enough = spines.group_by("segment").len().filter(pl.col("len") >= MIN_TEST_SPINES)
    kept = spines.join(large_enough.select("segment"), on="segment").sort("segment")
    values = centers[kept["bin"].to_numpy()]
    segment = kept["segment"].to_numpy()
    groups = np.split(np.arange(len(values)), np.flatnonzero(np.diff(segment)) + 1)
    samples = [values[g] for g in groups]
    f = f_statistic(*samples)
    shuffle = permutation_test(
        samples, f_statistic, permutation_type="independent", vectorized=True,
        n_resamples=N_NULL, alternative="greater", random_state=rng,
    ).null_distribution
    p_small_type, p_large_type = type_bin_probabilities[cell_type]
    p = (1 - w) * p_small_type + w * p_large_type
    drawn = centers[rng.choice(N_VOLUME_BINS, size=(N_NULL, len(values)), p=p / p.sum())]
    sampled = f_statistic(*[drawn[:, g] for g in groups], axis=1)
    n_groups, n = len(groups), len(values)
    return {
        "n_spines": n, "n_segments": n_groups, "f": f,
        "ratio_shuffle": f / shuffle.mean(), "p_shuffle": (1 + (shuffle >= f).sum()) / (1 + N_NULL),
        "ratio_sampled": f / sampled.mean(), "p_sampled": (1 + (sampled >= f).sum()) / (1 + N_NULL),
        "excess_eta_squared": eta_squared(f, n_groups, n)
        - eta_squared(shuffle, n_groups, n).mean(),
        "null_shuffle": shuffle, "null_sampled": sampled,
    }


column_by_cell = column_spines.partition_by("root_id", as_dict=True)
seeds = dict(zip(column_ids, np.random.SeedSequence(0).spawn(len(column_ids))))


def column_test(root_id: int) -> dict:
    result = segment_test(
        column_by_cell[(root_id,)], weights.loc[root_id, "cell_type"],
        weights.loc[root_id, "w"], seeds[root_id],
    )
    return {"root_id": root_id, "cell_type": weights.loc[root_id, "cell_type"]} | {
        k: v for k, v in result.items() if not k.startswith("null_")
    }


spread_stash = Stash(
    "size_distributions/mixture_models/segment_spread_test",
    [*stash_inputs, joint_stash],
    root_ids=column_ids,
    min_spines=MIN_TEST_SPINES,
    n_null=N_NULL,
    seed=0,
)
if not spread_stash.exists():
    with ThreadPoolExecutor(max_workers=4) as executor:
        spread_stash.save(pd.DataFrame(list(executor.map(column_test, column_ids))))
spread = spread_stash.load().to_pandas().set_index("root_id")
spread_summary = spread.groupby("cell_type").agg(
    cells=("f", "size"),
    median_segments=("n_segments", "median"),
    median_ratio_shuffle=("ratio_shuffle", "median"),
    median_ratio_sampled=("ratio_sampled", "median"),
    share_p_shuffle_below_05=("p_shuffle", lambda p: (p < 0.05).mean()),
    share_p_sampled_below_05=("p_sampled", lambda p: (p < 0.05).mean()),
    median_excess_eta_squared=("excess_eta_squared", "median"),
).loc[CELL_TYPES]
print("4 the spread between segments, column cells:")
print(spread_summary.round(3).to_string())

# Example L4 IT column cells, at the 10th, 50th and 90th percentile of the F ratio
# under the shuffle, one per row. Left: the dendrite with each segment of
# `MIN_TEST_SPINES` or more spines colored by its mean log10 volume. Middle: the same
# after one shuffle of the volumes over the spines of the cell. Right: the F of the
# cell against its two nulls. The color scale is centered on the mean of the cell.
MEAN_HALF_RANGE = 0.2
focus_spread = spread.query("cell_type == @FOCUS_TYPE").sort_values("ratio_shuffle")
spread_examples = focus_spread.index[
    (np.array([0.1, 0.5, 0.9]) * (len(focus_spread) - 1)).round().astype(int)
]
example_rng = np.random.default_rng(1)
fig, axs = plt.subplots(
    len(spread_examples), 3, figsize=(14, 4.6 * len(spread_examples)), layout="constrained",
    width_ratios=[1, 1, 1.3],
)
for i, root_id in enumerate(spread_examples):
    spines = column_by_cell[(root_id,)]
    large_enough = spines.group_by("segment").len().filter(pl.col("len") >= MIN_TEST_SPINES)
    kept = spines.join(large_enough.select("segment"), on="segment")
    values = centers[kept["bin"].to_numpy()]
    skel = cached_skeleton(root_id).skeleton
    edges, xy, mask = dendrite_xy(skel)
    for ax, shown, title in [
        (axs[i, 0], values, "Observed"),
        (axs[i, 1], example_rng.permutation(values), "One shuffle"),
    ]:
        means = (
            pd.DataFrame({"branch": kept["segment"].to_numpy(), "mean": shown})
            .groupby("branch", as_index=False)["mean"].mean()
        )
        lines = add_skeleton(
            ax, edges, xy, values=branch_values(skel, mask, "segment", means, "mean"),
            cmap="coolwarm", clim=(values.mean() - MEAN_HALF_RANGE, values.mean() + MEAN_HALF_RANGE),
            nan_color="0.85", linewidths=1.5,
        )
        ax.scatter(0, 0, s=40, color="black", zorder=3)
        ax.set(aspect="equal", title=title if i == 0 else "")
        ax.autoscale()
        ax.invert_yaxis()
        ax.axis("off")
    fig.colorbar(lines, ax=axs[i, :2], label="Segment mean log10\nvolume (nm³)", shrink=0.7)
    row = spread.loc[root_id]
    result = segment_test(spines, row["cell_type"], weights.loc[root_id, "w"], seeds[root_id])
    ax = axs[i, 2]
    bins = np.linspace(0, max(result["f"], result["null_shuffle"].max()) * 1.1, 60)
    histogram(
        ax, result["null_shuffle"], bins, stat="count", color="0.6",
        label="Shuffled across the cell",
    )
    histogram(
        ax, result["null_sampled"], bins, stat="count", fill=False, color="black",
        label="Drawn from the cell w",
    )
    ax.axvline(result["f"], color="tab:red", linewidth=2, label="Observed")
    ax.set(
        xlabel="F of the segments",
        title=f"{root_id}: {row['n_segments']} segments, {row['n_spines']} spines\n"
        f"F / null = {row['ratio_shuffle']:.2f}, p = {row['p_shuffle']:.3f}",
    )
    ax.spines[["left", "top", "right"]].set_visible(False)
    if i == 0:
        ax.legend(frameon=False, fontsize="x-small")
fig.suptitle(
    f"{FOCUS} column cells at the 10th, 50th and 90th percentile of F / null. "
    f"Grey: segments with fewer than {MIN_TEST_SPINES} spines."
)
save_matplotlib_figure(fig, f"segment_spread_examples_{FOCUS_TYPE}", out_path, formats=["png"])

# Per type, over the column cells: F over the mean of its null, and the p-values. With
# no segment effect, the ratios sit at 1 and the p-values are uniform (red line).
fig, axs = plt.subplots(
    2, len(CELL_TYPES), figsize=(3.4 * len(CELL_TYPES), 6.5), layout="constrained",
    sharex="row",
)
ratio_bins = np.geomspace(0.5, 8, 41)
p_bins = np.linspace(0, 1, 21)
for j, cell_type in enumerate(CELL_TYPES):
    data = spread.query("cell_type == @cell_type")
    ax = axs[0, j]
    histogram(
        ax, data["ratio_shuffle"], ratio_bins, log=True, stat="count", color="0.6",
        label="Shuffled",
    )
    histogram(
        ax, data["ratio_sampled"], ratio_bins, log=True, stat="count", fill=False,
        color="black", label="Drawn from the cell w",
    )
    ax.axvline(1, color="tab:red", linewidth=1)
    ax.set(
        title=f"{TYPE_NAMES[cell_type]}, n={len(data)}\nmedian "
        f"{data['ratio_shuffle'].median():.2f}",
    )
    ax = axs[1, j]
    histogram(ax, data["p_shuffle"], p_bins, color="0.6")
    histogram(ax, data["p_sampled"], p_bins, fill=False, color="black")
    ax.axhline(1, color="tab:red", linewidth=1)
    ax.set(
        title=f"p < 0.05: {(data['p_shuffle'] < 0.05).mean():.2f}", xlim=(0, 1),
    )
axs[0, len(CELL_TYPES) // 2].set_xlabel("F of the segments / mean null F")
axs[1, len(CELL_TYPES) // 2].set_xlabel("p-value")
axs[0, -1].legend(frameon=False, fontsize="x-small", loc="upper right")
fig.suptitle("Column cells: is the spread between segments more than the cell's spines give?")
save_matplotlib_figure(fig, "segment_spread_test", out_path, formats=["png"])
