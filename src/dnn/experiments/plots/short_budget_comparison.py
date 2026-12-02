"""Figures for the short budget comparison study."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dnn.experiments.plots.bands import plot_iqr

STYLES = {
    "backward": ("#000000", "-", "o", "Backward DNN"),
    "forward": ("#FF4800", "-", "s", "Forward DNN"),
    "mc_euler": ("#000000", "--", "^", "Plain MC (Euler)"),
    "mc_exact": ("#FF4800", ":", "D", "Plain MC (exact GBM)"),
}


def plot_results(summary, diagnostics, args, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    for method, (color, line, marker, label) in STYLES.items():
        group = [s for s in summary if s["method"] == method]
        completed = [s for s in group if s["completed"]]
        for ax, field in (
            (axes[0], "relative_rmse_pct"),
            (axes[1], "p90_relative_error_pct"),
        ):
            ax.plot(
                [s["budget_seconds"] for s in completed],
                [s[field] for s in completed],
                color=color,
                linestyle=line,
                marker=marker,
                label=label,
            )
        axes[2].plot(
            [s["budget_seconds"] for s in group],
            [100 * s[f"success_rate_{args.targets_pct[0]:g}pct"] for s in group],
            color=color,
            linestyle=line,
            marker=marker,
            label=label,
        )
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Total time cap (s)")
        ax.grid(alpha=0.25)
    for ax in axes[:2]:
        ax.set_yscale("log")
        ax.set_ylabel("Relative error (%)")
    axes[0].set_title("RMSE: all finite prices, including late ones")
    axes[1].set_title("90th percentile absolute relative error")
    axes[2].set_title(f"On-time price within {args.targets_pct[0]:g}% of reference")
    axes[2].set_ylabel("Successful requests (%)")
    axes[2].set_ylim(-2, 102)
    axes[0].legend(fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"accuracy_reliability.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for method, (color, line, marker, label) in STYLES.items():
        group = [s for s in summary if s["method"] == method and s["completed"]]
        axes[0].plot(
            [s["budget_seconds"] for s in group],
            [s["median_total_seconds"] for s in group],
            color=color,
            linestyle=line,
            marker=marker,
            label=label,
        )
    axes[0].plot(
        args.budgets_seconds,
        args.budgets_seconds,
        color=".5",
        linestyle=":",
        label="Time cap",
    )
    axes[0].set_ylabel("Median measured total time (s)")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    for key, color, line, label in (
        ("variance_reduction_vs_plain", "#000000", "-", "Plain / trained variance"),
        (
            "variance_reduction_vs_initial",
            "#FF4800",
            "--",
            "Initial / trained variance",
        ),
    ):
        x, med, low, high = [], [], [], []
        for budget in args.budgets_seconds:
            values = [
                r[key]
                for r in diagnostics
                if r["method"] == "backward"
                and r["budget_seconds"] == budget
                and r.get(key) is not None
            ]
            if values:
                q = np.quantile(values, [0.25, 0.5, 0.75])
                x.append(budget)
                low.append(q[0])
                med.append(q[1])
                high.append(q[2])
        axes[1].plot(x, med, color=color, linestyle=line, marker="o", label=label)
        plot_iqr(axes[1], x, low, high, color=color, linestyle=line)
    axes[1].axhline(1.0, color=".5", linestyle=":")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Path variance ratio (median and IQR)")
    axes[1].legend(fontsize=8)
    axes[1].set_title("Separate paired diagnostic paths; not request prices")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Total time cap (s)")
        ax.grid(alpha=0.25)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"timing_variance_reduction.{ext}", dpi=180)
    plt.close(fig)
