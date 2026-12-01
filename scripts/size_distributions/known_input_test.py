"""Are the known inputs of a cell a random sample of its spines? A known input is a
synapse from a proofread cell. The spines are the single-input unitary spines, and
the measure is the log10 spine volume.

The cells are those of the focus type (L4 IT, or 4P with `USE_MESO_TYPE` off) in the
cell table of `bimodality.py` (8d) with `MIN_KNOWN` or more known spines, as in 23 of
`spine_classes.py`. The spines are the stash `single_input_spines` of `bimodality.py`,
so run that first. The flags `USE_MESO_TYPE` and `USE_LDA_FILTER` are those of
`bimodality.py`.

Under the null, the known spines of a cell are a random subset of all its spines. The
null comes from resampling: in each of `N_RESAMPLES` replicates, every cell draws as
many of its spines as it has known spines, at random and without replacement. The
draws of the cells are independent, so a replicate is one draw of the whole data set
under the null. A p-value is (1 + the replicates at or above the observed value) /
(1 + `N_RESAMPLES`). The null is stashed.

Figures, in `figures/size_distributions/bimodality/`:

1. `4P_known_global_test`: the mean over the cells of the distance between the known
   and all spines of a cell, the earth mover's distance on log10 volume (left) and
   the KS statistic D (right), against its null.
2. `4P_known_quantiles`: per known spine, its quantile among all the spines of its
   cell (the mid-rank over the count), pooled over the cells. Under the null the
   quantiles are uniform. The band is the 2.5th to 97.5th percentile of each bin over
   the replicates, and the statistic is the KS distance of the pooled quantiles from
   the uniform distribution.

    uv run python scripts/size_distributions/known_input_test.py
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from joblib import Parallel, delayed
from scipy.stats import ks_2samp, kstest, wasserstein_distance

from analysis import (
    DATA_PATH,
    FIG_PATH,
    Stash,
    Tables,
    save_matplotlib_figure,
    set_matplotlib_theme,
)
from analysis.census_inputs import spine_flags
from analysis.plots import histogram, remapper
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
MIN_KNOWN = 30
N_RESAMPLES = 1000
RESAMPLE_CHUNK = 50
N_QUANTILE_BINS = 20

# %% THE CELLS AND THEIR SPINES, FROM `bimodality.py`
spine_classes_path = (
    DATA_PATH
    / "size_distributions"
    / f"spine_classes_{'meso_type' if USE_MESO_TYPE else 'cell_type'}"
    f"{'_lda' if USE_LDA_FILTER else ''}.parquet"
)
cells = pd.read_parquet(spine_classes_path, columns=["pt_root_id", "cell_type", "version"])
assert (cells["version"] == VERSION).all(), "run bimodality.py again"
focus_ids = cells.loc[cells["cell_type"] == FOCUS_TYPE, "pt_root_id"].to_numpy()
focus_filter = pl.col("post_pt_root_id").is_in(pl.Series(focus_ids).implode())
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
    .select(
        "post_pt_root_id",
        pl.col("spine_size_nm3").cast(pl.Float64).log10().alias("log_volume"),
    )
    .collect()
)


def volumes_by_cell(frame: pl.DataFrame) -> dict:
    """Per cell, its log10 volumes, sorted."""
    return {
        root_id: np.sort(part["log_volume"].to_numpy())
        for (root_id,), part in frame.partition_by("post_pt_root_id", as_dict=True).items()
    }


all_by_cell = volumes_by_cell(all_spines)
known_by_cell = volumes_by_cell(known_spines)
root_ids = sorted(
    root_id
    for root_id, known in known_by_cell.items()
    if len(known) >= MIN_KNOWN and root_id in all_by_cell
)
n_known = np.array([len(known_by_cell[r]) for r in root_ids])
n_all = np.array([len(all_by_cell[r]) for r in root_ids])
print(
    f"{len(root_ids)} {FOCUS} cells with {MIN_KNOWN} or more known spines, "
    f"{n_known.sum():,} known of {n_all.sum():,} spines"
)


# %% THE OBSERVED STATISTICS
def distances(sample: np.ndarray, overall: np.ndarray) -> tuple[float, float]:
    """The EMD and the KS statistic between `sample` and `overall`. The asymptotic
    method skips the exact p-value, which is not used."""
    return (
        wasserstein_distance(sample, overall),
        ks_2samp(sample, overall, method="asymp").statistic,
    )


quantile_edges = np.linspace(0, 1, N_QUANTILE_BINS + 1)
observed = np.array([distances(known_by_cell[r], all_by_cell[r]) for r in root_ids])
observed_mean = dict(zip(["emd", "ks"], observed.mean(axis=0)))
# The mid-rank of a known spine among the spines of its cell, over their count. A known
# spine is one of the spines of its cell, so with no ties this is (rank + 0.5) / n, the
# same as the quantile of a random draw below.
observed_quantiles = np.concatenate(
    [
        (
            np.searchsorted(all_by_cell[r], known_by_cell[r], side="left")
            + np.searchsorted(all_by_cell[r], known_by_cell[r], side="right")
        )
        / 2
        / len(all_by_cell[r])
        for r in root_ids
    ]
)
observed_quantile_ks = kstest(observed_quantiles, "uniform").statistic
observed_counts = np.histogram(observed_quantiles, quantile_edges)[0]


# %% THE NULL, BY RESAMPLING
def resample_chunk(cell_spines, cell_n_known, n, seed) -> pd.DataFrame:
    """`n` replicates of the null. Per replicate: the mean over the cells of the EMD
    and of the KS statistic, the KS distance of the pooled quantiles from the uniform,
    and the count of the pooled quantiles per bin."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        cell_distances, quantiles = [], []
        for overall, k in zip(cell_spines, cell_n_known):
            index = rng.choice(len(overall), k, replace=False)
            cell_distances.append(distances(overall[index], overall))
            quantiles.append((index + 0.5) / len(overall))
        mean_emd, mean_ks = np.mean(cell_distances, axis=0)
        pooled = np.concatenate(quantiles)
        rows.append(
            {
                "mean_emd": mean_emd,
                "mean_ks": mean_ks,
                "quantile_ks": kstest(pooled, "uniform").statistic,
                **{
                    f"count_{i}": c
                    for i, c in enumerate(np.histogram(pooled, quantile_edges)[0])
                },
            }
        )
    return pd.DataFrame(rows)


null_stash = Stash(
    "size_distributions/known_input_test/null",
    [singles_stash, Tables["proofread_pre_synapses"]],
    root_ids=root_ids,
    n_resamples=N_RESAMPLES,
    n_quantile_bins=N_QUANTILE_BINS,
    seed=0,
)
if not null_stash.exists():
    cell_spines = [all_by_cell[r] for r in root_ids]
    seeds = np.random.SeedSequence(0).spawn(N_RESAMPLES // RESAMPLE_CHUNK)
    chunks = Parallel(n_jobs=4, verbose=5)(
        delayed(resample_chunk)(cell_spines, n_known, RESAMPLE_CHUNK, seed)
        for seed in seeds
    )
    null_stash.save(pd.concat(chunks, ignore_index=True))
null = null_stash.load().to_pandas()


def p_value(observed_value: float, null_values: pd.Series) -> float:
    return (1 + (null_values >= observed_value).sum()) / (1 + len(null_values))


# %% 1: THE MEAN DISTANCE OVER THE CELLS AGAINST ITS NULL
METRICS = {
    "emd": "Mean EMD over cells\n(decades of spine volume)",
    "ks": "Mean KS statistic D over cells",
}
fig, axs = plt.subplots(1, len(METRICS), figsize=(9, 3.5), layout="constrained")
for ax, (metric, label) in zip(axs, METRICS.items()):
    null_values = null[f"mean_{metric}"]
    p = p_value(observed_mean[metric], null_values)
    print(
        f"1 {metric}: observed {observed_mean[metric]:.4f}, null mean "
        f"{null_values.mean():.4f} (2.5-97.5%: {null_values.quantile(0.025):.4f} to "
        f"{null_values.quantile(0.975):.4f}), p = {p:.3g}"
    )
    histogram(ax, null_values, 40, stat="count", color="grey", label="Random subsets")
    ax.axvline(observed_mean[metric], color="black", linewidth=2, label="Known inputs")
    ax.text(
        0.03, 0.95, f"p = {p:.3g}", transform=ax.transAxes, ha="left", va="top",
        fontsize="small",
    )
    ax.set_xlabel(label)
fig.legend(
    *axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2,
    fontsize="small",
)
save_matplotlib_figure(fig, f"{FOCUS_TYPE}_known_global_test", out_path, formats=["png"])

# %% 2: THE QUANTILE OF EACH KNOWN SPINE IN ITS CELL, POOLED
null_counts = null[[f"count_{i}" for i in range(N_QUANTILE_BINS)]].to_numpy()
width = 1 / N_QUANTILE_BINS
to_density = 1 / (n_known.sum() * width)
low, high = np.percentile(null_counts * to_density, [2.5, 97.5], axis=0)
p = p_value(observed_quantile_ks, null["quantile_ks"])
print(
    f"2 KS distance of the pooled quantiles from uniform: observed "
    f"{observed_quantile_ks:.4f}, null 97.5% {null['quantile_ks'].quantile(0.975):.4f}, "
    f"p = {p:.3g}; observed density per bin {np.round(observed_counts * to_density, 2)}"
)
fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
ax.fill_between(
    quantile_edges, np.r_[low, low[-1]], np.r_[high, high[-1]], step="post",
    color="0.85", linewidth=0, label="Random subsets, 95%",
)
ax.stairs(observed_counts * to_density, quantile_edges, color="black", linewidth=1.5,
          label="Known inputs")
ax.axhline(1, color="grey", linestyle="--", linewidth=1)
ax.text(
    0.03, 0.95, f"KS from uniform = {observed_quantile_ks:.3f}, p = {p:.3g}",
    transform=ax.transAxes, va="top", fontsize="small",
)
ax.set(
    xlim=(0, 1), ylim=(0, None),
    xlabel="Quantile of a known spine\namong the spines of its cell",
    ylabel="Density",
)
ax.legend(fontsize="small", loc="lower center")
save_matplotlib_figure(fig, f"{FOCUS_TYPE}_known_quantiles", out_path, formats=["png"])
