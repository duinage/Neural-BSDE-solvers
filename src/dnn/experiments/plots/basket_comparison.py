"""Price, seed variability and runtime for the European basket comparison."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_basket_comparison(rows, output):
    stocks = [row["stocks"] for row in rows]
    fig, (price, error, runtime) = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    price.errorbar(stocks, [r["mc_price"] for r in rows],
                   yerr=[1.96 * r["mc_se"] for r in rows], fmt="^:", color="0.4",
                   capsize=3, label="Exact-terminal MC")
    runtime.plot(stocks, [r["mc_seconds"] for r in rows], "^:", color="0.4")
    for method, color, style in (("backward", "black", "o-"), ("forward", "#e34800", "s--")):
        price.errorbar(stocks, [r[f"{method}_price"] for r in rows],
                       yerr=[r[f"{method}_price_sd"] for r in rows],
                       fmt=style, color=color, capsize=3, label=f"{method.title()} DNN")
        error.plot(stocks, [r[f"{method}_median_are_pct"] for r in rows], style, color=color)
        runtime.plot(stocks, [r[f"{method}_seconds"] for r in rows], style, color=color)
    price.set_ylabel("Option price")
    error.set_ylabel("Median absolute relative error (%)")
    runtime.set_ylabel("Elapsed time (seconds)")
    runtime.set_yscale("log")
    for ax in (price, error, runtime):
        ax.set_xticks(stocks)
        ax.set_xlabel("Number of stocks")
        ax.grid(alpha=.2)
    price.legend(fontsize=8)
    fig.savefig(output / "basket_comparison.pdf")
    plt.close(fig)
