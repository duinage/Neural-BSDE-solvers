"""Price the European stock baskets in Liang, Xu and Li, Table 8."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from dnn.config import Config
from dnn.experiments.common import create_output_dir, save_csv
from dnn.monte_carlo import evaluate_plain_mc
from dnn.payoffs import basket_call_payoff
from dnn.solver import BackwardDeepNeuralNetworkSolver


# Published MC and backward DNN price estimates, respectively.
PUBLISHED = {5: (8.1033, 8.1146), 10: (7.2546, 7.2318),
             20: (6.8038, 6.7856), 50: (6.5121, 6.4975)}


def table8_config(d: int) -> Config:
    if d not in PUBLISHED:
        raise ValueError("Table 8 uses 5, 10, 20 or 50 stocks.")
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
    output = create_output_dir("table8_", args.output_dir, smoke=args.smoke)
    rows = []
    for d in args.stocks:
        cfg = table8_config(d)
        if args.smoke:
            cfg = replace(cfg, n_time_steps=4, batch_size=32, n_iterations=4,
                          validation_interval=1, n_best_checkpoints=2)
        started = perf_counter()
        mc = evaluate_plain_mc(cfg, n_paths=512 if args.smoke else 1_000_000,
                               seed=100_000, exact=True)
        mc_seconds = perf_counter() - started
        result = BackwardDeepNeuralNetworkSolver(cfg).solve()
        result.save(output / f"backward_{d}.json")
        rows.append(dict(stocks=d, mc_price=mc.price, mc_se=mc.standard_error,
                         mc_paths=mc.n_paths, mc_seconds=mc_seconds,
                         backward_price=result.price, backward_seconds=result.elapsed_seconds,
                         published_mc=PUBLISHED[d][0], published_backward=PUBLISHED[d][1]))
        save_csv(output / "prices.csv", rows)
        print(f"{d} stocks: MC {mc.price:.4f}, backward DNN {result.price:.4f}", flush=True)
    print(output)


if __name__ == "__main__":
    main()
