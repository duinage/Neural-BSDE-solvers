"""Paired learning-rate pilot for forward and backward DNN training stability."""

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
from dnn.experiments.common import create_output_dir, save_csv, save_json
from dnn.experiments.plots.training_stability import plot_histories
from dnn.experiments.reports.training_stability import summarise
from dnn.nn import NeuralNetwork
from dnn.payoffs import euro_call_payoff
from dnn.simulation import sample_paths
from dnn.solver import (
    BackwardDeepNeuralNetworkSolver,
    DeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
)


class StabilityMonitoring(DeepNeuralNetworkSolver):
    """Add finite-value checks and a configurable validation sample to a solver."""

    def __init__(self, config: Config, *, validation_paths: int) -> None:
        super().__init__(config)
        self.validation_paths = validation_paths

    @staticmethod
    def _check_loss(loss: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training or validation objective")
        return loss

    def _set_valid_tensors(self) -> None:
        cfg = self.cfg
        self._X_valid, self._dW_valid = sample_paths(
            d=cfg.d,
            x0=cfg.x0,
            r=cfg.r,
            q=cfg.q,
            sigma=cfg.sigma,
            t2maturity=cfg.time_to_maturity,
            n_tsteps=cfg.n_time_steps,
            batch_size=self.validation_paths,
            random_seed=cfg.random_seed + cfg.n_iterations + 1,
        )

    def _validate(
        self, model: NeuralNetwork, X: torch.Tensor, dW: torch.Tensor
    ) -> tuple[float, float]:
        loss, price = super()._validate(model, X, dW)
        if not math.isfinite(price):
            raise FloatingPointError("Non-finite validation price")
        return loss, price


class MonitoredBackwardSolver(StabilityMonitoring, BackwardDeepNeuralNetworkSolver):
    def loss_fn(self, y: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        return self._check_loss(super().loss_fn(y, X))


class MonitoredForwardSolver(StabilityMonitoring, ForwardDeepNeuralNetworkSolver):
    def loss_fn(self, y: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        return self._check_loss(super().loss_fn(y, X))


def checkpoint_metrics(record, *, method, reference, validation_paths):
    """Add pricing diagnostics; backward loss uses population variance."""
    row = asdict(record)
    # Sample variance = M/(M-1) * population variance, then SE = s/sqrt(M).
    se = (
        math.sqrt(record.validation_loss / (validation_paths - 1))
        if method == "backward"
        else None
    )
    error = abs(record.price - reference)
    row.update(
        signed_error=record.price - reference,
        relative_error_pct=100 * error / abs(reference),
        mc_standard_error=se,
        uncertainty_adjusted_error_pct=100
        * (error + 1.96 * (se or 0))
        / abs(reference),
    )
    return row


def sustained_target(history, *, target_pct, checkpoints):
    """Return the checkpoint confirming consecutive passes, or None.

    This is a validation diagnostic, not a sequential confidence guarantee.
    A backward pass requires its approximate pointwise 95% MC interval to
    fit inside the reference-price tolerance band.
    """
    streak = 0
    for row in history:
        streak = (
            streak + 1 if row["uncertainty_adjusted_error_pct"] <= target_pct else 0
        )
        if streak >= checkpoints:
            return row["step"]
    return None


def parse_args(argv=None) -> argparse.Namespace:
    """Read and validate the study settings before creating any output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--learning-rates", nargs="+", type=float, default=[0.1, 0.03, 0.01, 0.003]
    )
    parser.add_argument(
        "--seeds", type=int, default=5, help="Number of paired training seeds"
    )
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--time-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--validation-paths", type=int, default=5000)
    parser.add_argument("--validation-interval", type=int, default=100)
    parser.add_argument("--target-pct", type=float, default=1.0)
    parser.add_argument("--sustained-checkpoints", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="Short pipeline check, not thesis results"
    )
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds, args.iterations, args.time_steps = 2, 20, 5
        args.batch_size, args.validation_paths, args.validation_interval = 32, 64, 5
    for name in (
        "seeds",
        "iterations",
        "time_steps",
        "batch_size",
        "validation_paths",
        "validation_interval",
        "sustained_checkpoints",
        "threads",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.batch_size < 2 or args.validation_paths < 2:
        parser.error("Training and validation samples must contain at least two paths")
    if (
        args.base_seed < 0
        or args.base_seed + args.seeds * (args.iterations + 2) >= 2**63
    ):
        parser.error("Seed range must fit in nonnegative signed 64-bit integers")
    if (
        args.iterations % args.validation_interval
        or args.iterations // args.validation_interval < args.sustained_checkpoints
    ):
        parser.error(
            "Iterations must be divisible by validation interval and allow enough sustained checkpoints"
        )
    if not math.isfinite(args.target_pct) or args.target_pct <= 0:
        parser.error("--target-pct must be finite and positive")
    if any(not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates) or len(
        set(args.learning_rates)
    ) != len(args.learning_rates):
        parser.error("Learning rates must be distinct, finite and positive")
    return args


def run_one(config, args, method, solver_type, rate, seed, run_dir, reference):
    """Train one seed/rate pair and report its final validation checkpoint."""
    cfg = config
    run_id = run_dir.name
    solver = solver_type(
        replace(cfg, random_seed=seed, learning_rate=rate),
        validation_paths=args.validation_paths,
    )
    started = perf_counter()
    status, failure = "completed", None
    try:
        result = solver.solve(reference_price=reference)
        elapsed = result.elapsed_seconds
        original_solver = (
            BackwardDeepNeuralNetworkSolver
            if method == "backward"
            else ForwardDeepNeuralNetworkSolver
        )
        result = replace(result, solver_name=original_solver.__name__)
        result.save(run_dir / "result.json")
        torch.save(solver.model.state_dict(), run_dir / "final_weights.pt")
    except FloatingPointError as error:
        status, failure = "numerical_failure", str(error)
        elapsed = perf_counter() - started
    history = [
        checkpoint_metrics(
            h,
            method=method,
            reference=reference,
            validation_paths=args.validation_paths,
        )
        for h in solver.validation_history
    ]
    save_json(run_dir / "checkpoints.json", history)
    last = history[-1] if status == "completed" else None
    row = {
        "run_id": run_id,
        "method": method,
        "learning_rate": rate,
        "seed": seed,
        "status": status,
        "failure": failure,
        "elapsed_seconds": elapsed,
        "last_valid_checkpoint_step": history[-1]["step"] if history else None,
        "final_price": last["price"] if last else None,
        "final_relative_error_pct": last["relative_error_pct"] if last else None,
        "final_mc_standard_error": last["mc_standard_error"] if last else None,
        "final_validation_loss": last["validation_loss"] if last else None,
        "target_confirmation_step": sustained_target(
            history, target_pct=args.target_pct, checkpoints=args.sustained_checkpoints
        )
        if last
        else None,
    }
    return row, history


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
        n_iterations=args.iterations,
        validation_interval=args.validation_interval,
        n_best_checkpoints=min(10, args.iterations // args.validation_interval),
    )
    return cfg


def save_protocol(args, cfg, reference, output_dir, seeds) -> None:
    """Record settings, execution order and interpretation beside the results."""
    settings = asdict(cfg)
    settings["payoff_function"] = "dnn.payoffs.euro_call_payoff"
    save_json(
        output_dir / "protocol.json",
        {
            "arguments": {**vars(args), "output_dir": str(output_dir)},
            "config_template": settings,
            "seeds": seeds,
            "reference_price": reference,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "device": "cpu",
            "deterministic_algorithms": True,
            "pricing": "Final and checkpoint validation prices; not selected-checkpoint averages or held-out test prices",
            "pairing": "Same seed, training paths and validation paths across solvers and rates; disjoint seed ranges between replicates",
            "target_rule": "abs(price-reference) + 1.96*MC_SE <= target_pct/100*abs(reference) at consecutive checkpoints; forward MC_SE absent",
            "interpretation": "Pilot only. Fixed validation is reused, so MC intervals are descriptive pointwise intervals, not simultaneous guarantees. Loss scales differ between solvers.",
        },
    )


def run(args) -> Path:
    """Run the study with validated settings and return its output directory."""
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    output_dir = create_output_dir(
        "training_stability_", args.output_dir, smoke=args.smoke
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
    seeds = [args.base_seed + i * (args.iterations + 2) for i in range(args.seeds)]
    save_protocol(args, cfg, reference, output_dir, seeds)
    runs, histories, all_checkpoints = [], {}, []
    total = 2 * args.seeds * len(args.learning_rates)
    for index, seed in enumerate(seeds):
        # Rotate learning-rate order and alternate solver order to reduce order effects.
        offset = index % len(args.learning_rates)
        rates = args.learning_rates[offset:] + args.learning_rates[:offset]
        for rate_index, rate in enumerate(rates):
            methods = [
                ("backward", MonitoredBackwardSolver),
                ("forward", MonitoredForwardSolver),
            ]
            if (index + rate_index) % 2:
                methods.reverse()
            for method, solver_type in methods:
                run_id = f"lr_{rate}_seed_{seed}_{method}"
                run_dir = output_dir / run_id
                run_dir.mkdir()
                print(f"[{len(runs) + 1}/{total}] {run_id}", flush=True)
                row, history = run_one(
                    cfg, args, method, solver_type, rate, seed, run_dir, reference
                )
                histories[run_id] = history
                all_checkpoints.extend(
                    dict(
                        run_id=run_id, method=method, learning_rate=rate, seed=seed, **h
                    )
                    for h in history
                )
                runs.append(row)
                save_json(run_dir / "status.json", row)
                save_csv(output_dir / "runs.csv", runs)
                save_csv(output_dir / "checkpoints.csv", all_checkpoints)
                summary = summarise(runs, args.learning_rates)
                save_json(output_dir / "summary.json", summary)
                save_csv(output_dir / "summary.csv", summary)
                print(
                    f"  {row['status']}; last valid checkpoint={row['last_valid_checkpoint_step']}",
                    flush=True,
                )
    plot_histories(runs, histories, args.learning_rates, output_dir, args.target_pct)
    print(f"Saved experiment to {output_dir}", flush=True)
    return output_dir


def main(argv=None) -> None:
    """Parse command-line settings, then run the experiment."""
    run(parse_args(argv))


if __name__ == "__main__":
    main()
