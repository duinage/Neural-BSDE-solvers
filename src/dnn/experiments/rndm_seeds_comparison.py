"""Section 4.2.1: compare selected-checkpoint prices across paired seeds."""

import argparse
from dataclasses import replace
from pathlib import Path

from dnn.experiments.common import (
    compare_solvers,
    comparison_config,
    create_output_dir,
    print_comparison,
    reference_price,
)
from dnn.experiments.plots.rndm_seeds_comparison import plot_results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Two tiny runs; not thesis results."
    )
    parser.add_argument("--output-dir", type=Path, help="New directory for this study.")
    return parser.parse_args(argv)


def run(args) -> Path:
    """Reuse the original seed spacing and train backward before forward."""
    config = comparison_config(smoke=args.smoke)
    reference = reference_price(config)
    output_dir = create_output_dir(
        "random_seeds_comparison_", args.output_dir, smoke=args.smoke
    )
    results = {"backward": [], "forward": []}
    for replicate in range(2 if args.smoke else 20):
        # Reserve one seed for each update and one for the validation sample.
        seed = 2026 + replicate * (config.n_iterations + 2)
        run_dir = output_dir / f"seed_{seed}"
        pair = compare_solvers(replace(config, random_seed=seed), reference, run_dir)
        for method, result in pair.items():
            results[method].append(result)
        print_comparison(pair, reference, run_dir)

    plot_results(results["backward"], results["forward"], reference, output_dir)
    print(f"Comparison plot saved to {output_dir}")
    return output_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
