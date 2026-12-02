"""Compare forward DNN, backward DNN and Monte Carlo prices for European basket calls."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from statistics import median, stdev

import torch

from dnn.config import Config
from dnn.experiments.common import SOLVERS, create_output_dir, save_csv
from dnn.experiments.plots.basket_comparison import plot_basket_comparison
from dnn.monte_carlo import evaluate_plain_mc
from dnn.payoffs import basket_call_payoff


# Published MC and backward DNN price estimates, respectively.
PUBLISHED = {5: (8.1033, 8.1146), 10: (7.2546, 7.2318),
             20: (6.8038, 6.7856), 50: (6.5121, 6.4975)}


def basket_config(d: int) -> Config:
    if d not in PUBLISHED:
        raise ValueError("Choose a basket of 5, 10, 20 or 50 stocks.")
    repeats = d // 5
    spots = (100., 150., 200., 175., 125.) * repeats
    return Config(
        d=d, x0=spots, q=(.03, .02, .05, .00, .04) * repeats,
        sigma=(.20, .30, .25, .24, .15) * repeats, correlation=.30,
        r=.01, strike=sum(spots) / d, time_to_maturity=1., n_time_steps=100,
        payoff_function=basket_call_payoff, batch_size=5000, n_iterations=500,
        validation_interval=10, n_best_checkpoints=10,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stocks", nargs="+", type=int, choices=PUBLISHED, default=list(PUBLISHED))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = create_output_dir("basket_comparison_", args.output_dir, smoke=args.smoke)
    torch.set_num_threads(1)
    summary = []
    runs = []
    for d in args.stocks:
        cfg = basket_config(d)
        if args.smoke:
            cfg = replace(cfg, n_time_steps=4, batch_size=32, n_iterations=4,
                          validation_interval=1, n_best_checkpoints=2)

        started = perf_counter()
        mc = evaluate_plain_mc(cfg, n_paths=512 if args.smoke else 1_000_000,
                               seed=100_000, exact=True)
        published_mc, published_backward = PUBLISHED[d]
        row = dict(stocks=d, mc_price=mc.price, mc_se=mc.standard_error,
                   mc_paths=mc.n_paths, mc_seconds=perf_counter() - started,
                   published_mc=published_mc, published_backward=published_backward)
        for replicate in range(5):
            # Each training run consumes consecutive seeds for its batches and validation.
            seed = cfg.random_seed + replicate * (cfg.n_iterations + 2)
            paired_config = replace(cfg, random_seed=seed)
            methods = list(SOLVERS) if replicate % 2 == 0 else list(reversed(SOLVERS))
            for method in methods:
                result = SOLVERS[method](paired_config).solve(reference_price=mc.price)
                result.save(output / f"{method}_{d}_seed_{seed}.json")
                runs.append(dict(stocks=d, seed=seed, method=method, price=result.price,
                                 absolute_relative_error_pct=100 * abs(result.price - mc.price) / mc.price,
                                 seconds=result.elapsed_seconds))
                save_csv(output / "runs.csv", runs)
                print(f"{d} stocks, seed {seed}, {method}: {result.price:.4f}", flush=True)

        for method in SOLVERS:
            group = [run for run in runs if run["stocks"] == d and run["method"] == method]
            prices = [run["price"] for run in group]
            row[f"{method}_price"] = median(prices)
            row[f"{method}_price_sd"] = stdev(prices)
            row[f"{method}_median_are_pct"] = median(run["absolute_relative_error_pct"] for run in group)
            row[f"{method}_seconds"] = median(run["seconds"] for run in group)
        summary.append(row)
        save_csv(output / "prices.csv", summary)
    plot_basket_comparison(summary, output)
    print(output)


if __name__ == "__main__":
    main()
