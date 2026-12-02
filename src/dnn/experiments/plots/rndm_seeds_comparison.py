"""Seed-study plots, using the original data and presentation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(backward_results, forward_results, ref_value, experiment_dir):
    runs = list(range(1, len(backward_results) + 1))
    fig, (price_ax, error_ax) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, layout="constrained"
    )
    for label, results, marker, color in [
        ("Backward DNN", backward_results, "o", "#000000"),
        ("Forward DNN", forward_results, "s", "#FF4800"),
    ]:
        price_ax.plot(
            runs,
            [result.price for result in results],
            marker=marker,
            label=label,
            color=color,
        )

        errors = [
            100 * result.relative_error
            if result.relative_error is not None
            else float("nan")
            for result in results
        ]
        error_ax.plot(runs, errors, marker=marker, label=label, color=color)

    price_ax.axhline(
        ref_value, color="red", linestyle="--", label=f"Black-Scholes ({ref_value:.4f})"
    )
    price_ax.set_ylabel("Reported option price")
    price_ax.legend()
    error_ax.set_ylabel("Absolute relative error (%)")
    error_ax.set_xlabel("Run (same seed for both solvers within each run)")
    error_ax.set_xticks(runs)
    error_ax.legend()
    for ax in (price_ax, error_ax):
        ax.grid(True)
    fig.suptitle("European call: comparison across random seeds")

    fig.savefig(experiment_dir / "seed_comparison.png", dpi=300)
    plt.close(fig)
