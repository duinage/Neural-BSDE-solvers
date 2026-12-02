"""Train once, then isolate backward-price Monte Carlo evaluation noise."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dnn.black_scholes import black_scholes_call
from dnn.config import Config
from dnn.evaluation import evaluate_backward_model
from dnn.experiments.common import create_output_dir, save_csv, save_json
from dnn.experiments.plots.frozen_model_evaluation import plot_results
from dnn.nn import BackwardNeuralNetwork
from dnn.payoffs import euro_call_payoff
from dnn.solver import BackwardDeepNeuralNetworkSolver


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Short pipeline check only"
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--sample-sizes", type=int, nargs="+", default=[5_000, 50_000, 200_000]
    )
    parser.add_argument("--evaluation-batch-size", type=int, default=5_000)
    parser.add_argument(
        "--result", type=Path, help="Saved training Result JSON, used with --weights"
    )
    parser.add_argument(
        "--weights", type=Path, help="Matching final backward model state_dict"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if bool(args.result) != bool(args.weights):
        parser.error("Supply both --result and --weights to reuse a trained model.")
    if args.smoke and args.result:
        parser.error("Use --smoke without saved model inputs.")
    if args.smoke:
        args.repeats, args.sample_sizes = 3, [64, 256, 1_024]
        args.evaluation_batch_size = 128
    if args.repeats < 2 or min(args.sample_sizes) < 2 or args.evaluation_batch_size < 1:
        parser.error(
            "Use at least two repetitions and paths; batch size must be positive."
        )
    if len(set(args.sample_sizes)) != len(args.sample_sizes):
        parser.error("Sample sizes must be distinct.")
    return args


def prepare_config(args):
    """Use the original benchmark settings or read a matching saved configuration."""
    saved = None
    if args.result:
        saved = json.loads(args.result.read_text())
        if saved["solver_name"] != "BackwardDeepNeuralNetworkSolver":
            raise ValueError(
                "This experiment loads only the original local backward solver."
            )
        settings = saved["config"].copy()
        if settings["payoff_function"] != "dnn.payoffs.euro_call_payoff":
            raise ValueError("This experiment supports the European call payoff.")
        settings["payoff_function"] = euro_call_payoff
        config = Config(**settings)
    else:
        config = Config(
            d=1,
            x0=100.0,
            strike=100.0,
            time_to_maturity=1.0,
            r=0.01,
            q=0.03,
            sigma=0.2,
            payoff_function=euro_call_payoff,
            n_time_steps=10 if args.smoke else 100,
            batch_size=64 if args.smoke else 5_000,
            n_iterations=20 if args.smoke else 5_000,
            validation_interval=5 if args.smoke else 100,
            n_best_checkpoints=2 if args.smoke else 10,
            learning_rate=0.1,
            random_seed=2026,
        )
    return config, saved


def prepare_model(config, saved, args, output_dir, reference):
    """Train once or load final weights; never use a checkpoint-average price."""
    if saved is None:
        print("Training backward solver once...", flush=True)
        solver = BackwardDeepNeuralNetworkSolver(config)
        result = solver.solve(reference_price=reference)
        result.save(output_dir / "training_result.json")
        model = solver.model
    else:
        model = BackwardNeuralNetwork(config)
        model.load_state_dict(
            torch.load(args.weights, map_location="cpu", weights_only=True)
        )
        (output_dir / "training_result.json").write_text(
            json.dumps(saved, indent=2) + "\n"
        )

    # All subsequent changes concern evaluation samples, never model weights.
    model.eval()
    model.requires_grad_(False)
    before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    torch.save(model.state_dict(), output_dir / "backward_final.pt")
    return model, before


def evaluate_samples(model, args, first_seed, output_dir, reference):
    """Use disjoint seed ranges for every sample size and repetition."""
    next_seed = first_seed
    rows, summary = [], []

    for n_paths in sorted(args.sample_sizes):
        estimates = []
        for repeat in range(args.repeats):
            estimate = evaluate_backward_model(
                model,
                n_paths=n_paths,
                seed=next_seed,
                batch_size=args.evaluation_batch_size,
            )
            next_seed = estimate.last_seed + 1
            estimates.append(estimate)
            rows.append({"repeat": repeat + 1, **asdict(estimate)})
            print(
                f"M={n_paths}, repeat {repeat + 1}/{args.repeats}: "
                f"price={estimate.price:.6f}, MC SE={estimate.standard_error:.6f}",
                flush=True,
            )
        prices = np.array([e.price for e in estimates])
        summary.append(
            {
                "n_paths": n_paths,
                "mean_price": float(prices.mean()),
                "price_std_across_evaluations": float(prices.std(ddof=1)),
                "mean_estimated_standard_error": float(
                    np.mean([e.standard_error for e in estimates])
                ),
                "mean_error_to_black_scholes": float(prices.mean() - reference),
            }
        )
        save_csv(output_dir / "evaluations.csv", rows)
    save_json(output_dir / "summary.json", summary)
    return rows, summary


def run(args) -> Path:
    """Train/load once, freeze weights, then vary only evaluation samples."""
    torch.set_num_threads(1)
    config, saved = prepare_config(args)
    reference = black_scholes_call(
        x0=config.x0,
        strike=config.strike,
        r=config.r,
        q=config.q,
        sigma=config.sigma,
        maturity=config.time_to_maturity,
    )
    output_dir = create_output_dir(
        "frozen_evaluation_", args.output_dir, smoke=args.smoke
    )
    model, before = prepare_model(config, saved, args, output_dir, reference)
    protocol = {
        "smoke_test_only": args.smoke,
        "estimator": "Final backward model; not the selected-checkpoint average",
        "reference_price": reference,
        "sample_sizes": sorted(args.sample_sizes),
        "repeats": args.repeats,
        "evaluation_batch_size": args.evaluation_batch_size,
        "loaded_weights": str(args.weights.resolve()) if args.weights else None,
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "first_evaluation_seed": config.random_seed + config.n_iterations + 2,
    }
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows, summary = evaluate_samples(
        model, args, protocol["first_evaluation_seed"], output_dir, reference
    )
    if not all(
        torch.equal(value, before[name]) for name, value in model.state_dict().items()
    ):
        raise RuntimeError("Model weights changed during evaluation.")
    plot_results(rows, summary, args.repeats, reference, output_dir)
    print(f"Weights verified unchanged. Results saved to {output_dir}")
    return output_dir


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
