"""Figures for fixed-model Monte Carlo uncertainty."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(rows, summary, repeats, reference, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    sizes = [s["n_paths"] for s in summary]
    for size in sizes:
        axes[0].scatter(
            [size] * repeats,
            [r["price"] for r in rows if r["n_paths"] == size],
            color="black",
            alpha=0.5,
        )
    axes[0].plot(
        sizes,
        [s["mean_price"] for s in summary],
        "o-",
        color="#FF4800",
        label="Mean over evaluations",
    )
    axes[0].axhline(reference, color="black", linestyle="--", label="Black–Scholes")
    axes[0].set(
        xscale="log",
        xlabel="Evaluation paths",
        ylabel="Estimated price",
        title="One fixed final model; fresh paths each evaluation",
    )
    axes[1].loglog(
        sizes,
        [s["price_std_across_evaluations"] for s in summary],
        "o-",
        color="black",
        label="Observed price SD",
    )
    axes[1].loglog(
        sizes,
        [s["mean_estimated_standard_error"] for s in summary],
        "s--",
        color="#FF4800",
        label="Mean estimated MC SE",
    )
    axes[1].set(
        xlabel="Evaluation paths",
        ylabel="Price uncertainty",
        title="Sampling uncertainty conditional on this model",
    )
    for ax in axes:
        ax.legend(fontsize="small")
        ax.grid(True, color="black", alpha=0.15)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"evaluation_noise.{extension}", dpi=300)
    plt.close(fig)
