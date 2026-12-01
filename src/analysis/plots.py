"""Matplotlib helpers for the census figures in `scripts/census/` and the skeleton
figures in `scripts/spine_density/`. Only plot code lives here: the scripts make the
tables that these functions draw."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection
from scipy.stats import pearsonr

from .colors import CELL_TYPE_PALETTE, COMPARTMENT_PALETTE_MUTED_HEX
from .io import CELL_TYPE_CATEGORIES

# The cell types on the y axis of the stripplots. Inputs leave out TH, because the
# thalamic cells have no dendrites in the volume.
OUTPUT_CELL_TYPE_CATEGORIES = [c for c in CELL_TYPE_CATEGORIES if c != "Unk"]
INPUT_CELL_TYPE_CATEGORIES = [c for c in OUTPUT_CELL_TYPE_CATEGORIES if c != "TH"]

TAG_CATEGORIES = ["spine", "shaft", "soma"]

# The line between the excitatory and the inhibitory rows of the stripplots.
EI_BORDER = 7.5
JITTER = 0.35

_SCATTER_KWS = dict(
    linewidth=0.2,
    alpha=0.8,
    sizes=(10, 70),
    palette=CELL_TYPE_PALETTE,
    hue="broad_type",
)


def remapper(cat: str) -> str:
    """The paper names of the IT cell types."""
    match cat:
        case "23P":
            return "2/3P-IT"
        case "4P":
            return "4P-IT"
        case _:
            return cat


def add_cell_type_y(cells: pd.DataFrame, depth: str = "pt_position_y") -> pd.DataFrame:
    """Add `cell_type_y`: the row of the cell type, jittered by the soma depth rank
    within the type, so that a row reads from superficial to deep."""
    cells = cells.copy()
    groups = cells.groupby("cell_type", observed=True)[depth]
    rank = groups.rank() / groups.transform("count")
    cells["cell_type_y"] = cells["cell_type"].cat.codes.astype(float)
    cells["cell_type_y"] += JITTER * (2 * rank - 1)
    return cells


def draw_bracket(
    ax,
    start,
    end,
    shift=0,
    axis="x",
    color="black",
    label=None,
    text_kws=None,
    normalize_limits=False,
    axis_off=True,
):
    """A curly bracket from `start` to `end` along `axis`, with a label."""
    if text_kws is None:
        text_kws = {}
    lx = np.linspace(-np.pi / 2.0 + 0.05, np.pi / 2.0 - 0.05, 500)
    tan = np.tan(lx)
    curve = (np.hstack((tan[::-1], tan)) / 20 + 1) / 2
    x = np.linspace(start, end, 1000)
    labelpad = 0.02
    if axis == "x":
        ax.plot(x, curve + shift, color=color, clip_on=False)
        if label is not None:
            ax.text(
                (start + end) / 2,
                shift - labelpad,
                label,
                ha="center",
                va="bottom",
                color=color,
                **text_kws,
            )
        if normalize_limits:
            ax.set(xlim=(0, 1), ylim=(1, 0))
    elif axis == "y":
        ax.plot(curve + shift, x, color=color, clip_on=False)
        if label is not None:
            ax.text(
                shift - labelpad,
                (start + end) / 2,
                label,
                ha="center",
                va="bottom",
                color=color,
                rotation=90,
                rotation_mode="anchor",
                **text_kws,
            )
        if normalize_limits:
            ax.set(xlim=(0, 1), ylim=(0, 1))
    if axis_off:
        ax.spines[["left", "right", "top", "bottom"]].set_visible(False)
        ax.set(xticks=[], yticks=[])


def _marker_size(value, size_norm, sizes):
    min_size, max_size = sizes
    min_norm, max_norm = size_norm
    scale = np.clip((value - min_norm) / (max_norm - min_norm), 0, 1)
    return min_size + scale * (max_size - min_size)


def _size_legend(ax, title, loc, bbox_to_anchor, legend_sizes, size_norm):
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            color="w",
            markerfacecolor="gray",
            markersize=np.sqrt(_marker_size(s, size_norm, _SCATTER_KWS["sizes"])),
            label=f"{s:,}" if s != size_norm[-1] else f"{s:,}+",
        )
        for s in legend_sizes
    ]
    ax.legend(
        handles=handles,
        title=title,
        loc=loc,
        frameon=True,
        bbox_to_anchor=bbox_to_anchor,
    )


def weighted_means(data: pd.DataFrame, by: str, x: str, weight: str) -> pd.Series:
    """The mean of `x` per group of `by`, weighted by `weight`."""
    values = data[x].fillna(0)
    weights = data[weight].fillna(0)
    groups = data[by]
    sums = (values * weights).groupby(groups, observed=True).sum()
    return (sums / weights.groupby(groups, observed=True).sum()).rename(x)


def _format_cell_type_axis(ax, categories, start):
    ax.set_yticks(np.arange(len(categories)) + start)
    ax.set_yticklabels([remapper(c) for c in categories])
    ax.invert_yaxis()
    ax.set(ylabel="")
    ax.spines["left"].set_bounds(-0.5 + start, len(categories) + start - 0.5)


def _label_ei_border(axs, start, side):
    ax = axs[0]
    ax.set(xticks=[], yticks=[], xlabel="")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    draw_bracket(ax, -0.5 + start, EI_BORDER, axis="y", label="Excitatory")
    draw_bracket(ax, EI_BORDER, 11.5, axis="y", label="Inhibitory")
    ax.set(ylim=axs[1].get_ylim())
    label = "Output cell" if side == "pre" else "Input cell"
    ax.set_ylabel(label, labelpad=35, fontsize="large")


def cell_type_dotplot(
    data: pd.DataFrame,
    x: str,
    hue: str,
    palette: dict,
    side: str,
    xlabel: str = "",
    legend: bool = False,
    xlim=(0, 1),
    figsize=(3.9, 6.5),
):
    """One row per cell type and one dot per level of `hue` at `x`, joined by a
    line, with the E and I brackets of `sorted_stripplot_with_means`. `data` needs
    `cell_type`, `hue` and `x`, one row per cell type and level. `side` is "pre" for
    the output cells (with TH) or "post" for the input cells.

    The rows of both sides sit at the same heights, so that panels side by side line
    up: an input plot leaves the TH row empty."""
    if side == "pre":
        categories, start = OUTPUT_CELL_TYPE_CATEGORIES, 0
    else:
        categories, start = INPUT_CELL_TYPE_CATEGORIES, 1
    rows = {c: i + start for i, c in enumerate(categories)}
    data = data[data["cell_type"].astype(str).isin(categories)].copy()
    data["row"] = data["cell_type"].astype(str).map(rows)

    # The third column is an empty margin: constrained layout does not make room
    # for the end of the x label or the last tick label, which stick out to the
    # right of the axes.
    fig, axs = plt.subplots(
        1,
        3,
        figsize=figsize,
        dpi=300,
        layout="constrained",
        gridspec_kw=dict(width_ratios=[1.2, 10, 1.0]),
    )
    axs[2].axis("off")
    axs = axs[:2]
    ax = axs[1]
    for _, group in data.groupby("row"):
        ax.plot(group[x], group["row"], color="0.6", linewidth=1.5, zorder=1)
    for level, color in palette.items():
        sub = data[data[hue] == level]
        ax.scatter(
            sub[x],
            sub["row"],
            s=70,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            zorder=2,
            label=level,
            clip_on=False,
        )
    ax.axhline(EI_BORDER, color="black", linewidth=2, linestyle="--", zorder=0)
    _format_cell_type_axis(ax, categories, start)
    ax.set_ylim(len(OUTPUT_CELL_TYPE_CATEGORIES) - 0.5, -0.5)
    ax.set(xlim=xlim, xlabel=xlabel, xticks=np.linspace(xlim[0], xlim[1], 3))
    if legend:
        # Inside the axes, so that the panels with and without a legend have the
        # same size. It sits in the top row, which is empty in an input plot.
        legend_artist = ax.legend(
            loc="upper center",
            ncols=len(palette),
            frameon=False,
            handletextpad=0.1,
            columnspacing=0.8,
            fontsize="small",
            borderaxespad=0.1,
        )
        # Out of the layout, so that it does not shrink the axes.
        legend_artist.set_in_layout(False)
    _label_ei_border(axs, start, side)
    return fig, axs


def sorted_stripplot_with_means(
    data: pd.DataFrame,
    x: str,
    weight_x: str,
    size: str,
    size_title: str,
    y: str = "cell_type_y",
    size_norm=(200, 1000),
    loc="upper left",
    bbox_to_anchor=(0.02, 0.985),
    xlabel="",
    title="",
    legend_sizes=(200, 500, 1000),
    xlim=(0, 1),
    **kws,
):
    """One dot per cell at `x`, one row per cell type, and a bar at the weighted
    mean of each type. `data` needs `cell_type`, `broad_type` and `cell_type_y`
    (`add_cell_type_y`). Returns the figure, the axes and the weighted means."""
    if x.startswith("pre_"):
        categories, start, side = OUTPUT_CELL_TYPE_CATEGORIES, 0, "pre"
    else:
        categories, start, side = INPUT_CELL_TYPE_CATEGORIES, 1, "post"
        data = data.query("cell_type != 'TH'")

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(8.29, 7.17),
        dpi=300,
        layout="constrained",
        gridspec_kw=dict(width_ratios=[0.8, 10]),
    )
    ax = axs[1]
    sns.scatterplot(
        data=data,
        x=x,
        y=y,
        ax=ax,
        size=size,
        size_norm=size_norm,
        **{**_SCATTER_KWS, **kws},
    )
    _size_legend(ax, size_title, loc, bbox_to_anchor, legend_sizes, size_norm)

    means = weighted_means(data, "cell_type", x, weight_x)
    mean_y = data.groupby("cell_type", observed=True)[y].mean()
    height = JITTER * 3.0
    width = 0.005 * (xlim[1] - xlim[0])
    for cell_type, mean_x in means.items():
        ax.add_patch(
            plt.Rectangle(
                (mean_x - width / 2, mean_y[cell_type] - height / 2),
                width,
                height,
                facecolor="black",
                edgecolor="black",
                zorder=1,
            )
        )
    ax.axhline(EI_BORDER, color="black", linewidth=2, linestyle="--", zorder=3)

    _format_cell_type_axis(ax, categories, start)
    if "_p_" in x:
        if xlim == (0, 1):
            ax.set(xticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlim(left=xlim[0])
        ax.spines["bottom"].set_bounds(*xlim)
    _label_ei_border(axs, start, side)
    ax.set(xlabel=xlabel, title=title)
    return fig, axs, means


def filter_and_bin(data, y, use_quantiles=True, trim_quantiles=(0.01, 0.99), n_bins=25):
    """Drop the rows outside the `trim_quantiles` of `y`, and add `{y}_bin` and
    `{y}_bin_mid`. Returns the frame and the bin edges."""
    if trim_quantiles is None:
        trim_quantiles = (0.0, 1.0)
    low, high = data[y].quantile(trim_quantiles)
    data = data[(data[y] >= low) & (data[y] <= high)].copy()
    if use_quantiles:
        data[f"{y}_bin"], bins = pd.qcut(data[y], q=n_bins, retbins=True)
    else:
        bins = np.linspace(low, high, n_bins)
        data[f"{y}_bin"] = pd.cut(data[y], bins=bins)
    data[f"{y}_bin_mid"] = data[f"{y}_bin"].apply(lambda b: b.mid).astype(float)
    return data, bins


def hide_count_axis(ax, vertical: bool = False) -> None:
    """Drop the spine, ticks and label of the count axis of a histogram on `ax`."""
    ax.spines["bottom" if vertical else "left"].set_visible(False)
    if vertical:
        ax.set(xticks=[], xlabel="")
    else:
        ax.set(yticks=[], ylabel="")


def histogram(
    ax,
    values,
    bins=None,
    *,
    weights=None,
    fill: bool = True,
    log: bool = False,
    vertical: bool = False,
    stat: str = "density",
    show_count_axis: bool = False,
    **kwargs,
) -> None:
    """The one histogram style of the size-distribution figures: seaborn's poly
    element, a line through the bin centers.

    The rule for `fill`: fill a histogram that is alone on its axes. With more than
    one histogram on the axes, fill the raw data and draw the fitted or simulated
    histograms as lines (`fill=False`). Raw histograms that share axes with no fit are
    lines.

    With `log`, the value axis is log scale and array `bins` are edges in data units.
    For counts that are already binned, pass the bin centers as `values` and the counts
    as `weights`. The count axis has no spine, ticks or label unless
    `show_count_axis`. The label of the value axis of `ax` stays."""
    label = ax.get_ylabel() if vertical else ax.get_xlabel()
    if fill:
        kwargs.setdefault("alpha", 0.4)
        kwargs.setdefault("linewidth", 1)
    else:
        kwargs.setdefault("linewidth", 1.5)
    if bins is None:
        bins = "auto"
    elif not isinstance(bins, (int, str)):
        # A list: seaborn 0.13.2 with weights compares `bins` to "auto", which fails
        # for an array.
        bins = list(np.log10(bins) if log else np.asarray(bins))
    # Seaborn takes the weights only as a column of `data`.
    frame = pd.DataFrame({"value": np.asarray(values)})
    if weights is not None:
        frame["weight"] = np.asarray(weights)
    sns.histplot(
        frame,
        **({"y": "value"} if vertical else {"x": "value"}),
        weights=None if weights is None else "weight",
        bins=bins,
        log_scale=log,
        stat=stat,
        element="poly",
        fill=fill,
        ax=ax,
        **kwargs,
    )
    (ax.set_ylabel if vertical else ax.set_xlabel)(label)
    if not show_count_axis:
        hide_count_axis(ax, vertical)


def multi_density_histplot(data, y, bins, ax):
    """The density of single- and multi-input spines along `y`."""
    sns.histplot(
        data=data,
        y=y,
        hue="tag_detailed",
        ax=ax,
        stat="density",
        bins=bins,
        fill=True,
        hue_order=["single_spine", "multi_spine"],
        element="poly",
        kde=False,
        common_norm=False,
        palette=COMPARTMENT_PALETTE_MUTED_HEX,
        legend=False,
    )
    ax.spines["bottom"].set_visible(False)
    ax.set(xticks=[], xlabel="Normalized\ndensity\n(spines)")


def multi_proportion_lineplot(data, y, ax):
    """The proportion of multi-input spines per bin of `y` (`{y}_bin_mid`)."""
    sns.lineplot(
        data=data, y=y + "_bin_mid", x="is_multi", ax=ax, orient="y", color="black"
    )
    ax.set_xlabel("Proportion of \nspines with\nmultiple inputs")
    ax.set_xlim(0, ax.get_xlim()[1])


def add_skeleton(
    ax,
    edges: np.ndarray,
    xy: np.ndarray,
    values: np.ndarray | None = None,
    cmap="viridis",
    clim: tuple[float, float] | None = None,
    color="0.5",
    nan_color="0.85",
    linewidths=0.5,
    **kwargs,
) -> LineCollection:
    """Draw a skeleton on `ax`, one segment per edge.

    `edges` holds positional vertex pairs and `xy` the 2D position of each vertex.
    With `values` (one per vertex), each edge has the mean of its two vertices in
    `cmap`, and an edge with a NaN value is `nan_color`. Without `values`, all edges are
    `color`.
    """
    lines = LineCollection(xy[edges], linewidths=linewidths, **kwargs)
    if values is None:
        lines.set_color(color)
    else:
        if isinstance(cmap, str):
            cmap = mpl.colormaps[cmap]
        lines.set_cmap(cmap.with_extremes(bad=nan_color))
        # The mean of two NaN values is NaN, without the warning of np.nanmean.
        pair = values[edges]
        n = np.isfinite(pair).sum(axis=1)
        lines.set_array(np.where(n > 0, np.nansum(pair, axis=1) / np.maximum(n, 1), np.nan))
        if clim is not None:
            lines.set_clim(*clim)
    ax.add_collection(lines)
    return lines


def joint_axes(n: int, width: float = 4):
    """`n` joint axes in a row on shared x and y, each with a top and a right
    marginal axes."""
    fig, axs = plt.subplots(
        1, n, figsize=(width * n, width), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(wspace=0.5)
    joints = []
    for ax in axs[0]:
        top = ax.inset_axes([0, 1.04, 1, 0.25], sharex=ax)
        right = ax.inset_axes([1.04, 0, 0.25, 1], sharey=ax)
        for marginal in (top, right):
            marginal.tick_params(labelbottom=False, labelleft=False)
            marginal.spines[["top", "right"]].set_visible(False)
        joints.append((ax, top, right))
    return fig, joints


def hide_marginal_labels(joints):
    """Hide the tick labels of the marginals. Call it after the scales are set,
    because a new scale makes new tick labels."""
    for _, top, right in joints:
        for marginal in (top, right):
            marginal.tick_params(which="both", labelbottom=False, labelleft=False)


def log_edges(values, n: int = 60) -> np.ndarray:
    """`n` bins, even in log, from the 0.1st to the 99.9th percentile of `values`."""
    low, high = np.quantile(values, [0.001, 0.999])
    return np.geomspace(low, high, n + 1)


def log_r(x, y) -> float:
    """The Pearson r of log x and log y."""
    return pearsonr(np.log(x), np.log(y))[0]
