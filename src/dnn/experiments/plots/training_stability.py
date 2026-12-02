"""Figures for the training stability study."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dnn.experiments.plots.bands import plot_iqr


def plot_histories(runs, histories, rates, output_dir, target_pct):
    """Separate objective panels by solver; rates have their own columns."""
    for kind in ("loss", "price_error"):
        fig, axes = plt.subplots(
            2,
            len(rates),
            figsize=(4 * len(rates), 7),
            squeeze=False,
            sharex=True,
            sharey="row",
            layout="constrained",
        )
        for col, rate in enumerate(rates):
            for row, (method, color) in enumerate(
                (("backward", "#000000"), ("forward", "#FF4800"))
            ):
                ax = axes[row, col]
                group = [
                    r
                    for r in runs
                    if r["method"] == method and r["learning_rate"] == rate
                ]
                traces = [histories[r["run_id"]] for r in group]
                steps = sorted({h["step"] for trace in traces for h in trace})
                fields = (
                    (
                        ("validation_loss", "Validation", "-"),
                        ("training_loss", "Training", ":"),
                    )
                    if kind == "loss"
                    else (
                        ("relative_error_pct", "Price error", "-"),
                        ("uncertainty_adjusted_error_pct", "Error + 1.96 MC SE", ":"),
                    )
                )
                for field, label, style in fields:
                    if (
                        method == "forward"
                        and field == "uncertainty_adjusted_error_pct"
                    ):
                        continue
                    values = [
                        [
                            h[field]
                            for trace in traces
                            for h in trace
                            if h["step"] == step
                        ]
                        for step in steps
                    ]
                    if values:
                        low, median, high = np.array(
                            [np.quantile(v, [0.25, 0.5, 0.75]) for v in values]
                        ).T
                        ax.plot(
                            steps,
                            median,
                            color=color,
                            linestyle=style,
                            label=f"{label} median",
                        )
                        if style == "-":
                            plot_iqr(
                                ax, steps,
                                low,
                                high,
                                color=color,
                                label="25-75% across seeds",
                            )
                if kind == "loss":
                    ax.set_yscale("symlog", linthresh=1e-6)
                    ax.set_ylabel("Objective (symlog)")
                else:
                    ax.set_yscale("symlog", linthresh=0.1)
                    ax.set_ylabel("Relative error (%)")
                    ax.axhline(
                        target_pct,
                        color="0.45",
                        linestyle="--",
                        label=f"{target_pct:g}% target",
                    )
                completed = sum(r["status"] == "completed" for r in group)
                ax.set_title(
                    f"{method.capitalize()} · lr={rate:g}\n{completed}/{len(group)} runs completed"
                )
                ax.set_xlabel("Training iteration")
                ax.grid(alpha=0.25)
                if steps:
                    ax.legend(fontsize=8)
        fig.suptitle(
            "Training stability: "
            + (
                "solver-specific objectives"
                if kind == "loss"
                else "fixed-validation price diagnostics"
            )
            + "\nBands use available finite runs at each step; failures remain in summary counts"
        )
        fig.savefig(output_dir / f"{kind}_convergence.png", dpi=200)
        fig.savefig(output_dir / f"{kind}_convergence.pdf")
        plt.close(fig)
