"""Compare end-to-end pricing cost at prespecified DNN training budgets."""

import argparse
import math
import platform
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dnn.black_scholes import black_scholes_call
from dnn.config import Config
from dnn.evaluation import evaluate_backward_model
from dnn.experiments.common import create_output_dir, save_json, source_hashes
from dnn.experiments.plots.computational_efficiency import plot_results
from dnn.experiments.reports.computational_efficiency import save_tables
from dnn.nn import NeuralNetwork
from dnn.payoffs import euro_call_payoff
from dnn.simulation import sample_paths
from dnn.solver import (
    BackwardDeepNeuralNetworkSolver,
    DeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
)


class TimedValidation(DeepNeuralNetworkSolver):
    """Time validation and fix its seed across training budgets."""

    def __init__(self, config: Config, *, validation_seed: int) -> None:
        super().__init__(config)
        self.validation_seed = validation_seed
        self.validation_seconds = 0.0

    def _set_valid_tensors(self) -> None:
        started = perf_counter()
        cfg = self.cfg
        self._X_valid, self._dW_valid = sample_paths(
            d=cfg.d,
            x0=cfg.x0,
            r=cfg.r,
            q=cfg.q,
            sigma=cfg.sigma,
            t2maturity=cfg.time_to_maturity,
            n_tsteps=cfg.n_time_steps,
            batch_size=cfg.batch_size,
            random_seed=self.validation_seed,
        )
        self.validation_seconds = perf_counter() - started

    def _validate(
        self, model: NeuralNetwork, X: torch.Tensor, dW: torch.Tensor
    ) -> tuple[float, float]:
        started = perf_counter()
        try:
            loss, price = super()._validate(model, X, dW)
            if not math.isfinite(loss) or not math.isfinite(price):
                raise FloatingPointError("Non-finite validation loss or price")
            return loss, price
        finally:
            self.validation_seconds += perf_counter() - started


class TimedBackwardSolver(TimedValidation, BackwardDeepNeuralNetworkSolver):
    pass


class TimedForwardSolver(TimedValidation, ForwardDeepNeuralNetworkSolver):
    pass


SOLVERS = {"backward": TimedBackwardSolver, "forward": TimedForwardSolver}
COLORS = {"backward": "#000000", "forward": "#FF4800"}


def seed_layout(
    base_seed,
    replicate,
    max_iterations,
    evaluation_paths,
    evaluation_batch_size,
    pricing_repeats,
):
    """Reserve train/validation/test ranges; reuse test draws across budgets."""
    batches = math.ceil(evaluation_paths / evaluation_batch_size)
    stride = max_iterations + 2 + batches * pricing_repeats
    seed = base_seed + replicate * stride
    return (
        seed,
        seed + max_iterations + 1,
        [seed + max_iterations + 2 + i * batches for i in range(pricing_repeats)],
    )


def price_once(model, method, *, paths, seed, batch_size, forward_reads):
    """Return one estimate and pricing time, excluding loading trained weights.

    Backward time includes generation, network evaluation and uncertainty
    calculation. Forward time is an amortised scalar-read time over many
    reads, to reduce timer-resolution effects; no MC paths are needed.
    """
    started = perf_counter()
    if method == "backward":
        estimate = evaluate_backward_model(
            model, n_paths=paths, seed=seed, batch_size=batch_size
        )
        result = asdict(estimate)
        elapsed = perf_counter() - started
    else:
        with torch.no_grad():
            price = model.y0.item()
            for _ in range(1, forward_reads):
                price = model.y0.item()
        elapsed = (perf_counter() - started) / forward_reads
        result = {
            "price": price,
            "n_paths": 0,
            "path_std": None,
            "standard_error": None,
            "first_seed": None,
            "last_seed": None,
        }
    if not math.isfinite(result["price"]):
        raise FloatingPointError("Non-finite final price")
    return {**result, "pricing_seconds": elapsed}


def pricing_errors(price, standard_error, reference):
    error = abs(price - reference)
    return {
        "signed_error": price - reference,
        "relative_error_pct": 100 * error / abs(reference),
        "uncertainty_adjusted_error_pct": 100
        * (error + 1.96 * (standard_error or 0.0))
        / abs(reference),
    }


def parse_args(argv=None) -> argparse.Namespace:
    """Read and validate the study settings before creating any output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=[500, 1000, 2500, 5000]
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=1_000_000)
    parser.add_argument("--backward-learning-rate", type=float, default=0.003)
    parser.add_argument("--forward-learning-rate", type=float, default=0.003)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--time-steps", type=int, default=100)
    parser.add_argument("--validation-interval", type=int, default=100)
    parser.add_argument("--evaluation-paths", type=int, default=200000)
    parser.add_argument("--evaluation-batch-size", type=int, default=5000)
    parser.add_argument("--pricing-repeats", type=int, default=3)
    parser.add_argument("--forward-timing-reads", type=int, default=1000)
    parser.add_argument("--targets-pct", type=float, nargs="+", default=[1.0, 0.5])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.budgets, args.seeds, args.time_steps = [5, 10], 2, 5
        args.batch_size, args.validation_interval = 32, 5
        args.evaluation_paths, args.evaluation_batch_size = 128, 50
    positive = (
        args.seeds,
        args.batch_size,
        args.time_steps,
        args.validation_interval,
        args.evaluation_paths,
        args.evaluation_batch_size,
        args.pricing_repeats,
        args.forward_timing_reads,
        args.threads,
        *args.budgets,
    )
    if min(positive) < 1 or min(args.batch_size, args.evaluation_paths) < 2:
        parser.error(
            "Counts must be positive; training/evaluation require at least two paths"
        )
    if len(set(args.budgets)) != len(args.budgets) or any(
        b % args.validation_interval for b in args.budgets
    ):
        parser.error("Budgets must be distinct multiples of validation interval")
    if any(
        not math.isfinite(v) or v <= 0
        for v in (
            args.backward_learning_rate,
            args.forward_learning_rate,
            *args.targets_pct,
        )
    ):
        parser.error("Learning rates and targets must be finite and positive")
    if len(set(args.targets_pct)) != len(args.targets_pct):
        parser.error("Targets must be distinct")
    args.budgets.sort()
    end_seed, _, _ = seed_layout(
        args.base_seed,
        args.seeds,
        max(args.budgets),
        args.evaluation_paths,
        args.evaluation_batch_size,
        args.pricing_repeats,
    )
    if args.base_seed < 0 or end_seed >= 2**63:
        parser.error("Seed ranges must fit nonnegative signed 64-bit integers")
    return args


def warm_up(config, args):
    """Initialise kernels before timing research runs."""
    cfg = config
    print("Warming up both solvers (excluded from measurements)...", flush=True)
    for method, cls in SOLVERS.items():
        rate = getattr(args, f"{method}_learning_rate")
        warm = cls(
            replace(
                cfg,
                n_iterations=3,
                validation_interval=3,
                learning_rate=min(rate, 0.003),
            ),
            validation_seed=args.base_seed,
        )
        warm.solve()
        warm.model.eval()
        price_once(
            warm.model,
            method,
            paths=max(2, min(args.evaluation_paths, args.evaluation_batch_size)),
            seed=args.base_seed,
            batch_size=args.evaluation_batch_size,
            forward_reads=args.forward_timing_reads,
        )
        del warm


def run_one(
    cfg, args, method, budget, seed, validation_seed, test_seeds, run_dir, reference
):
    """Time training and independent pricing for one seed and update budget."""
    run_id = run_dir.name
    run_cfg = replace(
        cfg,
        n_iterations=budget,
        random_seed=seed,
        learning_rate=getattr(args, f"{method}_learning_rate"),
    )
    solver = SOLVERS[method](run_cfg, validation_seed=validation_seed)
    row = {
        "run_id": run_id,
        "method": method,
        "seed": seed,
        "validation_seed": validation_seed,
        "iterations": budget,
        "learning_rate": run_cfg.learning_rate,
        "status": "completed",
        "failure": None,
        "training_seconds": None,
        "validation_seconds": None,
        "training_excluding_validation_seconds": None,
        "median_pricing_seconds": None,
        "median_total_seconds": None,
        "parameter_count": None,
        "parameter_bytes": None,
        "pricing": [],
    }
    started = perf_counter()
    result = None
    try:
        result = solver.solve(reference_price=reference)
        row["training_seconds"] = result.elapsed_seconds
    except FloatingPointError as error:
        row.update(
            status="numerical_failure",
            failure=str(error),
            training_seconds=perf_counter() - started,
        )
    row["validation_seconds"] = solver.validation_seconds
    row["training_excluding_validation_seconds"] = (
        row["training_seconds"] - solver.validation_seconds
    )
    if result is not None:
        model = solver.model
        model.eval()
        row["parameter_count"] = sum(p.numel() for p in model.parameters())
        row["parameter_bytes"] = sum(
            p.numel() * p.element_size() for p in model.parameters()
        )
        try:
            for test_seed in test_seeds:
                price = price_once(
                    model,
                    method,
                    paths=args.evaluation_paths,
                    seed=test_seed,
                    batch_size=args.evaluation_batch_size,
                    forward_reads=args.forward_timing_reads,
                )
                price.update(
                    pricing_errors(price["price"], price["standard_error"], reference)
                )
                price["total_seconds"] = (
                    row["training_seconds"] + price["pricing_seconds"]
                )
                row["pricing"].append(price)
            row["median_pricing_seconds"] = float(
                np.median([p["pricing_seconds"] for p in row["pricing"]])
            )
            row["median_total_seconds"] = (
                row["training_seconds"] + row["median_pricing_seconds"]
            )
        except FloatingPointError as error:
            row.update(status="numerical_failure", failure=str(error))
        # Preserve conventional result names for other experiment loaders.
        original = (
            BackwardDeepNeuralNetworkSolver
            if method == "backward"
            else ForwardDeepNeuralNetworkSolver
        )
        replace(result, solver_name=original.__name__).save(
            run_dir / "training_result.json"
        )
        torch.save(model.state_dict(), run_dir / "final_weights.pt")
        del model
    save_json(run_dir / "benchmark.json", row)
    return row


def build_config(args) -> Config:
    """Construct the original market and training configuration."""
    cfg = Config(
        d=1,
        x0=100.0,
        strike=100.0,
        time_to_maturity=1.0,
        r=0.01,
        q=0.03,
        sigma=0.2,
        n_time_steps=args.time_steps,
        batch_size=args.batch_size,
        payoff_function=euro_call_payoff,
        n_iterations=max(args.budgets),
        validation_interval=args.validation_interval,
        n_best_checkpoints=1,
    )
    return cfg


def save_protocol(args, cfg, reference, output_dir, jobs) -> None:
    """Record settings, execution order and interpretation beside the results."""
    settings = asdict(cfg)
    settings["payoff_function"] = "dnn.payoffs.euro_call_payoff"
    save_json(
        output_dir / "protocol.json",
        {
            "arguments": {**vars(args), "output_dir": str(output_dir)},
            "config_template": settings,
            "reference_price": reference,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "device": "cpu",
            "deterministic_algorithms": True,
            "source_sha256": source_hashes(),
            "paired_job_order": jobs,
            "estimator": "Final trained model. Each backward price uses evaluation_paths paths; repeats are not pooled into a cheaper price.",
            "timing": "Warmed CPU. Training includes setup, sampling, updates and validation. Pricing excludes loading weights. Total is training plus one request. Saving/plotting and warmup excluded.",
            "pairing": "Same initial seed, train prefixes, fixed validation sample and test batches across budgets; fresh disjoint seed ranges across replicates.",
            "targets": "All pricing repetitions must satisfy abs(error)+1.96*MC_SE <= tolerance. MC_SE is absent for forward y0. Descriptive, not a simultaneous confidence guarantee.",
        },
    )


def run(args) -> Path:
    """Run the study with validated settings and return its output directory."""
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    output_dir = create_output_dir(
        "computational_efficiency_", args.output_dir, smoke=args.smoke
    )
    cfg = build_config(args)
    reference = black_scholes_call(
        x0=cfg.x0,
        strike=cfg.strike,
        r=cfg.r,
        q=cfg.q,
        sigma=cfg.sigma,
        maturity=cfg.time_to_maturity,
    )
    # Randomise paired blocks; keep solver ordering counterbalanced within them.
    jobs = [(rep, budget) for rep in range(args.seeds) for budget in args.budgets]
    np.random.default_rng(args.base_seed).shuffle(jobs)
    save_protocol(args, cfg, reference, output_dir, jobs)
    warm_up(cfg, args)
    runs, summary = [], []
    for block, (replicate, budget) in enumerate(jobs):
        seed, validation_seed, test_seeds = seed_layout(
            args.base_seed,
            replicate,
            max(args.budgets),
            args.evaluation_paths,
            args.evaluation_batch_size,
            args.pricing_repeats,
        )
        methods = list(SOLVERS) if block % 2 == 0 else list(reversed(SOLVERS))
        for method in methods:
            run_id = f"{method}_seed_{seed}_updates_{budget}"
            print(f"[{len(runs) + 1}/{2 * len(jobs)}] {run_id}", flush=True)
            run_dir = output_dir / run_id
            run_dir.mkdir()
            row = run_one(
                cfg,
                args,
                method,
                budget,
                seed,
                validation_seed,
                test_seeds,
                run_dir,
                reference,
            )
            runs.append(row)
            summary = save_tables(output_dir, runs, args.budgets, args.targets_pct)
            print(
                f"  {row['status']}; training={row['training_seconds']:.3f}s",
                flush=True,
            )
    plot_results(summary, runs, args.targets_pct, output_dir)
    print(f"Saved experiment to {output_dir}", flush=True)
    return output_dir


def main(argv=None) -> None:
    """Parse command-line settings, then run the experiment."""
    run(parse_args(argv))


if __name__ == "__main__":
    main()
