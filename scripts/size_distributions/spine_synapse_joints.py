"""Spine volume and synapse size per synapse, on the single-input unitary spines of
the cells of `bimodality.py`. The cells are those of the cell table that
`bimodality.py` saves (8d), and the synapses are its stash `single_input_spines`, so
run that first. The flags `USE_MESO_TYPE` and `USE_LDA_FILTER` are those of
`bimodality.py`. The section numbers are those of `bimodality.py`, which holds 4 to 8d.

Figures, in `figures/size_distributions/bimodality/`, next to those of
`bimodality.py`:

1. `single_spine_joint`: spine volume vs synapse size, per synapse, on single-input
   unitary spines, with marginals.
2. `single_spine_joint_pre`: the same for the synapses from proofread excitatory and
   inhibitory axons, with their marginals next to the marginal of all synapses.
3. `multi_input_pre_sizes`: synapse size from proofread excitatory and inhibitory
   axons, on single-input and on multi-input spines.
3b. `thalamic_axon_joints`: per proofread thalamic axon, spine volume vs synapse size
    of its synapses onto the single-input unitary spines of any target, with
    marginals, on the axes of 1.

    uv run python scripts/size_distributions/spine_synapse_joints.py
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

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
from analysis.census_inputs import spine_flags
from analysis.plots import (
    hide_marginal_labels,
    histogram,
    joint_axes,
    log_edges,
    log_r,
    remapper,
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
SIZE_LABEL = SYNAPSE_SIZE_LABEL[0].upper() + SYNAPSE_SIZE_LABEL[1:]
EI_PALETTE = {
    "excitatory": CELL_TYPE_PALETTE["excitatory"],
    "inhibitory": CELL_TYPE_PALETTE["inhibitory"],
}

# %% THE CELLS AND THE SYNAPSES OF `bimodality.py`
spine_classes_path = (
    DATA_PATH
    / "size_distributions"
    / f"spine_classes_{'meso_type' if USE_MESO_TYPE else 'cell_type'}"
    f"{'_lda' if USE_LDA_FILTER else ''}.parquet"
)
cells = pd.read_parquet(
    spine_classes_path, columns=["pt_root_id", "cell_type", "version"]
)
assert (cells["version"] == VERSION).all(), "run bimodality.py again"
cell_types = pl.DataFrame(
    {
        "post_pt_root_id": cells["pt_root_id"].to_numpy(),
        "cell_type": cells["cell_type"].to_numpy(),
    }
)
where = pl.col("post_pt_root_id").is_in(cell_types["post_pt_root_id"].implode())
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
# Every synapse on a single-input unitary spine, about 7 × 10^7 of them. The cell
# type is an Enum, so it costs 4 bytes per synapse.
cell_type_enum = cell_types.with_columns(pl.col("cell_type").cast(pl.Enum(CELL_TYPES)))
singles = (
    singles_stash.load()
    .with_columns(size=synapse_size_nm3(pl.col("size")).cast(pl.Float32))
    .join(cell_type_enum, on="post_pt_root_id", how="inner")
    .to_pandas()
)

# %% PROOFREAD INPUTS ONTO THE SPINES OF THESE CELLS
# The thalamic axons count as excitatory.
proofread = (
    Tables["proofread_pre_synapses"]
    .lazy()
    .filter(where, pl.col("tag") == "spine")
    .select(
        "post_pt_root_id",
        "size",
        pl.col("spine_size_nm3").alias("volume"),
        *spine_flags("spine_"),
        pl.col("pre_broad_type")
        .cast(pl.String)
        .replace({"thalamic": "excitatory"})
        .alias("pre_type"),
    )
    .filter(pl.col("pre_type").is_in(["excitatory", "inhibitory"]))
    .collect()
    .with_columns(size=synapse_size_nm3(pl.col("size")))
    .join(cell_types, on="post_pt_root_id", how="inner")
)
print(
    proofread.group_by("cell_type", "pre_type", "n_inputs_class", "is_multi")
    .len()
    .sort("cell_type", "pre_type", "n_inputs_class", "is_multi")
)


# %% 1: SPINE VOLUME VS SYNAPSE SIZE, ONE SYNAPSE PER SPINE
x_edges = log_edges(singles["volume"])
y_edges = log_edges(singles["size"])
fig, joints = joint_axes(len(CELL_TYPES))
for (ax, top, right), cell_type in zip(joints, CELL_TYPES):
    data = singles.query("cell_type == @cell_type")
    ax.hist2d(
        data["volume"], data["size"], bins=[x_edges, y_edges], cmap="Greys", rasterized=True
    )
    histogram(top, data["volume"], x_edges, log=True, color="black")
    histogram(right, data["size"], y_edges, log=True, vertical=True, color="black")
    r = log_r(data["volume"], data["size"])
    print(f"1 {cell_type}: n={len(data):,} synapses, log-log r={r:.2f}")
    ax.text(0.05, 0.95, f"r={r:.2f}", transform=ax.transAxes, va="top")
    ax.set(xscale="log", yscale="log")
    top.set_title(TYPE_NAMES[cell_type], pad=4)
hide_marginal_labels(joints)
joints[0][0].set_ylabel(SIZE_LABEL)
fig.supxlabel(VOLUME_LABEL, y=-0.09)
save_matplotlib_figure(fig, "single_spine_joint", out_path, formats=["png"])

# %% 2: THE SAME, BY THE TYPE OF THE PROOFREAD PRE CELL
proofread_singles = proofread.filter(
    pl.col("unitary").fill_null(False), pl.col("n_inputs_class") == 1
).to_pandas()
fig, joints = joint_axes(len(CELL_TYPES))
for (ax, top, right), cell_type in zip(joints, CELL_TYPES):
    data = singles.query("cell_type == @cell_type")
    for marginal, column, vertical in ((top, "volume", False), (right, "size", True)):
        edges = x_edges if column == "volume" else y_edges
        histogram(
            marginal, data[column], edges, log=True, vertical=vertical, fill=False,
            color="grey", label="All",
        )
    for pre_type in ["excitatory", "inhibitory"]:
        pre = proofread_singles.query("cell_type == @cell_type and pre_type == @pre_type")
        ax.scatter(
            pre["volume"], pre["size"], s=1.5, color=EI_PALETTE[pre_type], alpha=0.4,
            linewidth=0, rasterized=True,
        )
        histogram(top, pre["volume"], x_edges, log=True, fill=False, color=EI_PALETTE[pre_type])
        histogram(
            right, pre["size"], y_edges, log=True, vertical=True, fill=False,
            color=EI_PALETTE[pre_type], label=f"{pre_type.capitalize()} pre (proofread)",
        )
        print(f"2 {cell_type} {pre_type}: n={len(pre):,}")
    ax.set(xscale="log", yscale="log", xlim=x_edges[[0, -1]], ylim=y_edges[[0, -1]])
    top.set_title(TYPE_NAMES[cell_type], pad=4)
hide_marginal_labels(joints)
joints[0][0].set_ylabel(SIZE_LABEL)
fig.supxlabel(VOLUME_LABEL, y=-0.09)
fig.legend(
    *right.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.17),
    ncol=3,
)
save_matplotlib_figure(fig, "single_spine_joint_pre", out_path, formats=["png"])

# %% 3: SYNAPSE SIZE BY PRE TYPE, ON ONE-SYNAPSE AND ON MULTI-INPUT SPINES
spine_kind = (
    pl.when(pl.col("is_multi").fill_null(False))
    .then(pl.lit("multi-input"))
    .when(pl.col("unitary").fill_null(False) & (pl.col("n_inputs_class") == 1))
    .then(pl.lit("single input"))
)
kinds = proofread.with_columns(kind=spine_kind).drop_nulls("kind").to_pandas()
fig, axs = plt.subplots(
    1, len(CELL_TYPES), figsize=(4 * len(CELL_TYPES), 3.5), layout="constrained",
    sharex=True, sharey=True,
)
for ax, cell_type in zip(axs, CELL_TYPES):
    histogram(
        ax, singles.query("cell_type == @cell_type")["size"], y_edges, log=True,
        fill=False, color="grey", label="All, single input",
    )
    for (pre_type, kind), linestyle in zip(
        [("excitatory", "single input"), ("inhibitory", "single input"),
         ("excitatory", "multi-input"), ("inhibitory", "multi-input")],
        ["-", "-", "--", "--"],
    ):
        data = kinds.query(
            "cell_type == @cell_type and pre_type == @pre_type and kind == @kind"
        )
        histogram(
            ax, data["size"], y_edges, log=True, fill=False, color=EI_PALETTE[pre_type],
            linestyle=linestyle, label=f"{pre_type.capitalize()} pre, {kind} spine",
        )
        print(
            f"3 {cell_type} {pre_type} {kind}: n={len(data):,}, "
            f"median size {data['size'].median():.3g}"
        )
    ax.set(title=TYPE_NAMES[cell_type])
fig.supxlabel(SIZE_LABEL)
fig.legend(*ax.get_legend_handles_labels(), loc="outside right center")
save_matplotlib_figure(fig, "multi_input_pre_sizes", out_path, formats=["png"])

# %% 3b: PER PROOFREAD THALAMIC AXON, SPINE VOLUME VS SYNAPSE SIZE OF ITS OUTPUT
# Per thalamic axon (`pre_broad_type` "thalamic"), its synapses onto the single-input
# unitary spines of any target, not only the cells of 1. The axes and the bins are
# those of 1, so each panel compares with the input of all the spines there. The
# marginals are density histograms, r is the log-log Pearson r, and the panels are
# sorted by the number of synapses.
thalamic_outputs = (
    Tables["proofread_pre_synapses"]
    .lazy()
    .filter(pl.col("pre_broad_type") == "thalamic", pl.col("tag") == "spine")
    .with_columns(spine_flags("spine_"))
    .filter(
        pl.col("unitary").fill_null(False),
        pl.col("n_inputs_class") == 1,
        pl.col("spine_size_nm3") > 0,
    )
    .select(
        "pre_pt_root_id",
        pl.col("spine_size_nm3").alias("volume"),
        size=synapse_size_nm3(pl.col("size")),
    )
    .collect()
    .to_pandas()
)
axon_synapses = dict(tuple(thalamic_outputs.groupby("pre_pt_root_id")))
axon_ids = sorted(axon_synapses, key=lambda r: len(axon_synapses[r]), reverse=True)
axon_n = pd.Series({r: len(axon_synapses[r]) for r in axon_ids})
print(
    f"3b {len(axon_ids)} thalamic axons, {len(thalamic_outputs):,} synapses, per axon "
    f"{axon_n.describe().round(0).to_dict()}"
)
AXON_COLUMNS = 7
axon_rows = int(np.ceil(len(axon_ids) / AXON_COLUMNS))
color = CELL_TYPE_PALETTE["TH"]
fig = plt.figure(figsize=(1.9 * AXON_COLUMNS, 1.9 * axon_rows + 1))
axs = fig.subplots(
    axon_rows, AXON_COLUMNS, sharex=True, sharey=True, squeeze=False,
    gridspec_kw=dict(left=0.08, right=0.94, bottom=0.06, top=0.9, wspace=0.4, hspace=0.4),
)
for ax in axs.flat:
    ax.axis("off")
joints = []
for ax, root_id in zip(axs.flat, axon_ids):
    ax.axis("on")
    data = axon_synapses[root_id]
    top = ax.inset_axes([0, 1.04, 1, 0.25], sharex=ax)
    right = ax.inset_axes([1.04, 0, 0.25, 1], sharey=ax)
    for marginal in (top, right):
        marginal.spines[["top", "right"]].set_visible(False)
    ax.scatter(
        data["volume"], data["size"], s=2.5, alpha=0.6, color=color, linewidth=0,
        rasterized=True,
    )
    histogram(top, data["volume"], x_edges, log=True, color=color)
    histogram(right, data["size"], y_edges, log=True, vertical=True, color=color)
    ax.text(
        0.04, 0.96, f"r={log_r(data['volume'], data['size']):.2f}",
        transform=ax.transAxes, va="top", fontsize="xx-small",
    )
    ax.set(
        xscale="log", yscale="log", xlim=x_edges[[0, -1]], ylim=y_edges[[0, -1]],
        xlabel="", ylabel="",
    )
    ax.tick_params(
        which="both", direction="in", labelsize="xx-small", width=0.8, color="0.4",
        labelcolor="0.4",
    )
    ax.tick_params(which="major", length=4)
    ax.tick_params(which="minor", length=2)
    joints.append((ax, top, right))
hide_marginal_labels(joints)
for _, top, right in joints:
    for marginal in (top, right):
        marginal.tick_params(which="both", length=0)
fig.supxlabel(f"{VOLUME_LABEL}, single-input unitary spines", y=0.0)
fig.supylabel(SIZE_LABEL, x=0.01)
fig.suptitle(
    r"Proofread thalamic axons $\rightarrow$ any cell", y=0.99
)
save_matplotlib_figure(fig, "thalamic_axon_joints", out_path, formats=["png"])
