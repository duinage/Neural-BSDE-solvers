"""Print styling for interquartile ranges."""

from matplotlib.colors import to_rgba


def plot_iqr(ax, x, lower, upper, *, color, linestyle="-", label=None):
    """Keep the quartile edges visible under thin fills and overlapping medians."""
    ax.fill_between(
        x, lower, upper,
        facecolor=to_rgba(color, 0.22),
        edgecolor="#626262",
        linewidth=0.65,
        linestyle=linestyle,
        zorder=1,
        label=label,
    )
