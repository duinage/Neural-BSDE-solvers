"""Compare both solvers for one European call (a quick starting example)."""

import argparse
from pathlib import Path

from dnn.experiments.common import (
    compare_solvers,
    comparison_config,
    create_output_dir,
    print_comparison,
    reference_price,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Use a tiny test configuration."
    )
    parser.add_argument("--output-dir", type=Path, help="New directory for this run.")
    return parser.parse_args(argv)


def run(args) -> Path:
    """Compare selected-checkpoint prices using the original demo settings."""
    config = comparison_config(smoke=args.smoke, display_log=True)
    reference = reference_price(config)
    output_dir = create_output_dir("", args.output_dir, smoke=args.smoke)
    results = compare_solvers(config, reference, output_dir)
    print_comparison(results, reference, output_dir)
    return output_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
