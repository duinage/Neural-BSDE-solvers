"""Figures for the computational efficiency study."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dnn.experiments.plots.bands import plot_iqr

COLORS = {"backward": "#000000", "forward": "#FF4800"}


def plot_results(summary, runs, targets, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for method, color in COLORS.items():
        group = [s for s in summary if s["method"] == method and s["completed"]]
        if not group:
            continue
        for ax, field in zip(axes, ("iterations", "median_total_seconds")):
            ax.plot(
                [s[field] for s in group],
                [s["relative_rmse_pct"] for s in group],
                "o-",
                color=color,
                label=f"{method.capitalize()} DNN",
            )
            if field == "median_total_seconds":
                for s in group:
                    ax.annotate(
                        str(s["iterations"]),
                        (s[field], s["relative_rmse_pct"]),
                        xytext=(4, 6),
                        textcoords="offset points",
                        fontsize=8,
                        color=color,
                    )
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_ylabel("Relative RMSE (%)")
        ax.grid(alpha=0.25)
        for target in targets:
            ax.axhline(target, color="0.5", linestyle="--", linewidth=0.8)
        ax.legend()
    axes[0].set_xlabel("Training updates")
    axes[1].set_xlabel("Median training + one pricing request (seconds)")
    fig.suptitle(
        "Computational efficiency: independent final-model pricing\nCompleted runs only; consult failure counts in summary.csv"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"accuracy_cost.{suffix}", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for method, color in COLORS.items():
        for ax, field in zip(
            axes, ("training_seconds", "median_pricing_seconds", "median_total_seconds")
        ):
            budgets = sorted(
                {
                    r["iterations"]
                    for r in runs
                    if r["status"] == "completed" and r["method"] == method
                }
            )
            if not budgets:
                continue
            values = [
                [
                    r[field]
                    for r in runs
                    if r["status"] == "completed"
                    and r["method"] == method
                    and r["iterations"] == b
                ]
                for b in budgets
            ]
            low, med, high = np.array(
                [np.quantile(v, [0.25, 0.5, 0.75]) for v in values]
            ).T
            ax.plot(budgets, med, "o-", color=color, label=method.capitalize())
            plot_iqr(ax, budgets, low, high, color=color)
    for ax, title in zip(
        axes,
        (
            "Training, including validation",
            "One pricing request",
            "Training + one pricing request",
        ),
    ):
        ax.set_title(title)
        ax.set_xlabel("Training updates")
        ax.set_ylabel("Seconds (log scale)")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Median and interquartile range across training seeds")
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"timing_breakdown.{suffix}", dpi=200)
    plt.close(fig)
