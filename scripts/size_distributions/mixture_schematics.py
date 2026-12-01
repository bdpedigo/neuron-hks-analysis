"""Schematics of the mixture models of `bimodality.py` (8c) and `mixture_models.py`
(3), for the slides. They use no data. The means and SDs are illustrative values
near the L4 IT fit, and the colors of the small and the large Gaussian are those of
`bimodality.py`.

Figures, in `figures/size_distributions/bimodality/meso_type/`:

1. `schematic_mixture`: one mixture of a small and a large Gaussian of log10 spine
   volume, with its means, SDs and weights.
2. `schematic_cell_weights`: the two Gaussians shared by the cells of a type, and
   three cells with their own w.
3. `schematic_branch_weights`: the w of the branches of a cell drawn from a Beta
   distribution around the w of the cell, at a small and a large κ, on a cartoon
   dendrite.

    uv run python scripts/size_distributions/mixture_schematics.py
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.collections import LineCollection
from scipy.stats import beta as beta_dist
from scipy.stats import norm

from analysis import FIG_PATH, save_matplotlib_figure, set_matplotlib_theme

set_matplotlib_theme()
# The math is in Computer Modern, to match the TeX font of the math on the slides.
plt.rcParams["mathtext.fontset"] = "cm"
out_path = FIG_PATH / "size_distributions" / "bimodality" / "meso_type"
# Set2 colors 0 and 1 are I and E.
SMALL_COLOR, LARGE_COLOR = sns.color_palette("Set2")[2:4]
# (mean, SD) of log10 spine volume, of the small and the large Gaussian.
SMALL, LARGE = (7.75, 0.28), (8.22, 0.13)
grid = np.linspace(6.6, 9.0, 400)


def parts(w: float) -> tuple[np.ndarray, np.ndarray]:
    """The small and the large Gaussian on `grid`, at weights 1 - w and w."""
    return (1 - w) * norm.pdf(grid, *SMALL), w * norm.pdf(grid, *LARGE)


def draw_parts(ax, w: float) -> None:
    """The two weighted Gaussians, filled, and their sum."""
    small, large = parts(w)
    ax.fill_between(grid, small, color=SMALL_COLOR, alpha=0.5, linewidth=0)
    ax.fill_between(grid, large, color=LARGE_COLOR, alpha=0.5, linewidth=0)
    ax.plot(grid, small, color=SMALL_COLOR, linewidth=1.5)
    ax.plot(grid, large, color=LARGE_COLOR, linewidth=1.5)
    ax.plot(grid, small + large, color="black", linewidth=2)


def schematic_axes(ax) -> None:
    ax.set(yticks=[], xticks=[], xlim=grid[[0, -1]], ylim=(0, None))
    ax.spines[["left", "top", "right"]].set_visible(False)


# %% 1: ONE MIXTURE
# The areas are the weights. The double arrows are ± 1 SD, at the height where a
# Gaussian falls to exp(-1/2) of its peak.
W = 0.35
fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
draw_parts(ax, W)
for (mean, sd), weight, color, name in [
    (SMALL, 1 - W, SMALL_COLOR, "s"),
    (LARGE, W, LARGE_COLOR, "l"),
]:
    peak = weight * norm.pdf(mean, mean, sd)
    ax.plot([mean, mean], [0, peak], color=color, linestyle="--", linewidth=1.2)
    ax.text(mean, -0.04, f"$\\mu_{name}$", color=color, ha="center", va="top", fontsize="large",
            transform=ax.get_xaxis_transform())
    height = peak * np.exp(-0.5)
    ax.annotate(
        "", xy=(mean - sd, height), xytext=(mean + sd, height),
        arrowprops=dict(arrowstyle="<->", color=color, linewidth=1.5),
    )
    # The label of the small SD goes on its left, away from the large Gaussian.
    side = -1 if name == "s" else 1
    ax.text(
        mean + side * (sd + 0.03), height, f"$\\pm\\sigma_{name}$", color=color, va="center",
        ha="right" if side < 0 else "left",
    )
small, large = parts(W)
ax.text(7.55, 0.25 * small.max(), "area\n$1 - w$", color="black", ha="center", va="center")
ax.text(8.22, 0.35 * large.max(), "area\n$w$", color="black", ha="center", va="center")
ax.text(8.55, 0.95 * (small + large).max(), "sum: $p(x)$", ha="left", va="center")
schematic_axes(ax)
ax.set_xlabel("$x$ = log10 spine volume", labelpad=40)
save_matplotlib_figure(fig, "schematic_mixture", out_path, formats=["png"])

# %% 2: SHARED GAUSSIANS, ONE W PER CELL
CELL_WEIGHTS = [0.1, 0.35, 0.6]
fig, axs = plt.subplots(
    1, 1 + len(CELL_WEIGHTS), figsize=(3.4 * (1 + len(CELL_WEIGHTS)), 3.2),
    layout="constrained",
)
for (mean, sd), color, label in [(SMALL, SMALL_COLOR, "Small"), (LARGE, LARGE_COLOR, "Large")]:
    axs[0].plot(grid, norm.pdf(grid, mean, sd), color=color, linewidth=2, label=label)
axs[0].set_title("Cell type: $\\mu$, $\\sigma$")
axs[0].legend(frameon=False, loc="upper left", fontsize="small")
for k, (ax, w) in enumerate(zip(axs[1:], CELL_WEIGHTS), start=1):
    draw_parts(ax, w)
    ax.set_title(f"Cell {k}: $w_{k} = {w:g}$")
top = max(ax.get_ylim()[1] for ax in axs[1:])
for ax in axs:
    schematic_axes(ax)
for ax in axs[1:]:
    ax.set_ylim(0, top)
fig.supxlabel("log10 spine volume")
save_matplotlib_figure(fig, "schematic_cell_weights", out_path, formats=["png"])


# %% 3: BRANCH W AROUND THE CELL W, ON A CARTOON DENDRITE
# The cartoon: 5 dendrites leave the soma, and each branches twice into two. A segment
# runs from one branch point to the next. Each segment draws its w from
# Beta(mκ, (1 - m)κ), at the same random quantiles for both κ.
M = 0.35
KAPPAS = {
    "Small $\\kappa = 10$:\nbranches differ": 10,
    "Large $\\kappa = 300$:\nbranches match the cell": 300,
}
W_CLIM = (0, 0.8)


def cartoon_segments(rng) -> list[np.ndarray]:
    """The segments of the cartoon dendrite, each as a (2, 2) array of its ends."""
    segments = []

    def grow(start, angle, length, depth):
        end = start + length * np.array([np.cos(angle), np.sin(angle)])
        segments.append(np.stack([start, end]))
        if depth < 2:
            for turn in (-0.45, 0.45):
                grow(end, angle + turn + rng.normal(0, 0.1), 0.75 * length, depth + 1)

    for angle in np.linspace(0, 2 * np.pi, 5, endpoint=False) + np.pi / 2:
        grow(np.zeros(2), angle + rng.normal(0, 0.15), 1.0, 0)
    return segments


rng = np.random.default_rng(0)
segments = cartoon_segments(rng)
quantiles = rng.uniform(size=len(segments))
fig, axs = plt.subplots(
    1, 1 + len(KAPPAS), figsize=(4.4 * (1 + len(KAPPAS)), 4.2), layout="constrained",
    width_ratios=[1.3] + [1] * len(KAPPAS),
)
w_line = np.linspace(0.001, 0.999, 999)
# Each curve is labeled next to it: κ = 300 right of its peak, κ = 10 on its right tail.
for kappa, color, at in [(10, "0.5", 0.62), (300, "black", M + 0.04)]:
    density = beta_dist.pdf(w_line, M * kappa, (1 - M) * kappa)
    axs[0].plot(w_line, density, color=color, linewidth=2)
    height = beta_dist.pdf(at, M * kappa, (1 - M) * kappa)
    axs[0].text(at + 0.02, max(height, 0.6 * density.max()) if kappa > 100 else height + 0.3, f"$\\kappa = {kappa}$", color=color)
axs[0].axvline(M, color="black", linestyle="--", linewidth=1)
axs[0].set(
    xlim=(0, 1), yticks=[], xlabel="$w$ of a branch",
    title=f"The $w$ of a branch,\naround the cell $w$: $m = {M:g}$",
)
axs[0].spines[["left", "top", "right"]].set_visible(False)
for ax, (label, kappa) in zip(axs[1:], KAPPAS.items()):
    w = beta_dist.ppf(quantiles, M * kappa, (1 - M) * kappa)
    lines = LineCollection(segments, array=w, cmap="viridis", linewidths=3)
    lines.set_clim(*W_CLIM)
    ax.add_collection(lines)
    ax.scatter(0, 0, s=120, color="black", zorder=3)
    ax.set(aspect="equal", title=label)
    ax.autoscale()
    ax.axis("off")
fig.colorbar(lines, ax=axs[1:], label="$w$ of the branch", shrink=0.8)
save_matplotlib_figure(fig, "schematic_branch_weights", out_path, formats=["png"])
