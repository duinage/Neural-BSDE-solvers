"""Paired learning-rate pilot for forward and backward DNN training stability."""

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dnn.black_scholes import black_scholes_call
from dnn.config import Config
from dnn.payoffs import euro_call_payoff
from dnn.simulation import sample_paths
from dnn.solver import BackwardDeepNeuralNetworkSolver, ForwardDeepNeuralNetworkSolver


class StabilityMonitoring:
    """Add finite-value checks and a configurable validation sample to a solver."""

    def __init__(self, config, *, validation_paths):
        super().__init__(config)
        self.validation_paths = validation_paths

    def loss_fn(self, y, X):
        loss = super().loss_fn(y, X)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training or validation objective")
        return loss

    def _set_valid_tensors(self):
        cfg = self.cfg
        self._X_valid, self._dW_valid = sample_paths(
            x0=cfg.x0, r=cfg.r, q=cfg.q, sigma=cfg.sigma,
            t2maturity=cfg.time_to_maturity, n_tsteps=cfg.n_time_steps,
            batch_size=self.validation_paths,
            random_seed=cfg.random_seed + cfg.n_iterations + 1,
        )

    def _validate(self, model, X, dW):
        loss, price = super()._validate(model, X, dW)
        if not math.isfinite(price):
            raise FloatingPointError("Non-finite validation price")
        return loss, price


class MonitoredBackwardSolver(StabilityMonitoring, BackwardDeepNeuralNetworkSolver):
    pass


class MonitoredForwardSolver(StabilityMonitoring, ForwardDeepNeuralNetworkSolver):
    pass


def checkpoint_metrics(record, *, method, reference, validation_paths):
    """Add pricing diagnostics; backward loss uses population variance."""
    row = asdict(record)
    # Sample variance = M/(M-1) * population variance, then SE = s/sqrt(M).
    se = math.sqrt(record.validation_loss / (validation_paths - 1)) if method == "backward" else None
    error = abs(record.price - reference)
    row.update(
        signed_error=record.price - reference,
        relative_error_pct=100 * error / abs(reference),
        mc_standard_error=se,
        uncertainty_adjusted_error_pct=100 * (error + 1.96 * (se or 0)) / abs(reference),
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
        streak = streak + 1 if row["uncertainty_adjusted_error_pct"] <= target_pct else 0
        if streak >= checkpoints:
            return row["step"]
    return None


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarise(runs, rates):
    """Keep failed runs in denominators; numerical summaries use completed runs."""
    rows = []
    for rate in rates:
        for method in ("backward", "forward"):
            group = [r for r in runs if r["method"] == method and r["learning_rate"] == rate]
            complete = [r for r in group if r["status"] == "completed"]
            errors = [r["final_relative_error_pct"] for r in complete]
            prices = [r["final_price"] for r in complete]
            reached = [r for r in complete if r["target_confirmation_step"] is not None]
            rows.append(dict(
                method=method, learning_rate=rate, attempted=len(group),
                completed=len(complete), numerical_failures=len(group) - len(complete),
                reached_target=len(reached), not_reached_or_failed=len(group) - len(reached),
                median_final_relative_error_pct=float(np.median(errors)) if errors else None,
                q25_final_relative_error_pct=float(np.quantile(errors, .25)) if errors else None,
                q75_final_relative_error_pct=float(np.quantile(errors, .75)) if errors else None,
                final_price_sd=float(np.std(prices, ddof=1)) if len(prices) > 1 else None,
                median_final_validation_loss=float(np.median([r["final_validation_loss"] for r in complete])) if complete else None,
                median_elapsed_seconds=float(np.median([r["elapsed_seconds"] for r in complete])) if complete else None,
            ))
    return rows


def plot_histories(runs, histories, rates, output_dir, target_pct):
    """Separate objective panels by solver; rates have their own columns."""
    for kind in ("loss", "price_error"):
        fig, axes = plt.subplots(2, len(rates), figsize=(4 * len(rates), 7),
                                 squeeze=False, sharex=True, sharey="row", layout="constrained")
        for col, rate in enumerate(rates):
            for row, (method, color) in enumerate((("backward", "#000000"), ("forward", "#FF4800"))):
                ax = axes[row, col]
                group = [r for r in runs if r["method"] == method and r["learning_rate"] == rate]
                traces = [histories[r["run_id"]] for r in group]
                steps = sorted({h["step"] for trace in traces for h in trace})
                fields = (("validation_loss", "Validation", "-"), ("training_loss", "Training", ":")) if kind == "loss" else (
                    ("relative_error_pct", "Price error", "-"),
                    ("uncertainty_adjusted_error_pct", "Error + 1.96 MC SE", ":"),
                )
                for field, label, style in fields:
                    if method == "forward" and field == "uncertainty_adjusted_error_pct":
                        continue
                    values = [[h[field] for trace in traces for h in trace if h["step"] == step] for step in steps]
                    if values:
                        low, median, high = np.array([np.quantile(v, [.25, .5, .75]) for v in values]).T
                        ax.plot(steps, median, color=color, linestyle=style, label=f"{label} median")
                        if style == "-":
                            ax.fill_between(steps, low, high, color=color, alpha=.15, label="25–75% across seeds")
                if kind == "loss":
                    ax.set_yscale("symlog", linthresh=1e-6)
                    ax.set_ylabel("Objective (symlog)")
                else:
                    ax.set_yscale("symlog", linthresh=.1)
                    ax.set_ylabel("Relative error (%)")
                    ax.axhline(target_pct, color="0.45", linestyle="--", label=f"{target_pct:g}% target")
                completed = sum(r["status"] == "completed" for r in group)
                ax.set_title(f"{method.capitalize()} · lr={rate:g}\n{completed}/{len(group)} runs completed")
                ax.set_xlabel("Training iteration")
                ax.grid(alpha=.25)
                if steps:
                    ax.legend(fontsize=8)
        fig.suptitle("Training stability: " + ("solver-specific objectives" if kind == "loss" else "fixed-validation price diagnostics")
                     + "\nBands use available finite runs at each step; failures remain in summary counts")
        fig.savefig(output_dir / f"{kind}_convergence.png", dpi=200)
        fig.savefig(output_dir / f"{kind}_convergence.pdf")
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[.1, .03, .01, .003])
    parser.add_argument("--seeds", type=int, default=5, help="Number of paired training seeds")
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
    parser.add_argument("--smoke", action="store_true", help="Short pipeline check, not thesis results")
    args = parser.parse_args()
    if args.smoke:
        args.seeds, args.iterations, args.time_steps = 2, 20, 5
        args.batch_size, args.validation_paths, args.validation_interval = 32, 64, 5
    for name in ("seeds", "iterations", "time_steps", "batch_size", "validation_paths", "validation_interval", "sustained_checkpoints", "threads"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.batch_size < 2 or args.validation_paths < 2:
        parser.error("Training and validation samples must contain at least two paths")
    if args.base_seed < 0 or args.base_seed + args.seeds * (args.iterations + 2) >= 2**63:
        parser.error("Seed range must fit in nonnegative signed 64-bit integers")
    if args.iterations % args.validation_interval or args.iterations // args.validation_interval < args.sustained_checkpoints:
        parser.error("Iterations must be divisible by validation interval and allow enough sustained checkpoints")
    if not math.isfinite(args.target_pct) or args.target_pct <= 0:
        parser.error("--target-pct must be finite and positive")
    if any(not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates) or len(set(args.learning_rates)) != len(args.learning_rates):
        parser.error("Learning rates must be distinct, finite and positive")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or Path(__file__).resolve().parents[1] / "results" / f"{'smoke_' if args.smoke else ''}training_stability_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    cfg = Config(
        d=1, x0=100., strike=100., time_to_maturity=1., r=.01, q=.03, sigma=.2,
        n_time_steps=args.time_steps, batch_size=args.batch_size, payoff_function=euro_call_payoff,
        n_iterations=args.iterations, validation_interval=args.validation_interval,
        n_best_checkpoints=min(10, args.iterations // args.validation_interval),
    )
    reference = black_scholes_call(x0=cfg.x0, strike=cfg.strike, r=cfg.r, q=cfg.q, sigma=cfg.sigma, maturity=cfg.time_to_maturity)
    seeds = [args.base_seed + i * (args.iterations + 2) for i in range(args.seeds)]
    settings = asdict(cfg)
    settings["payoff_function"] = "dnn.payoffs.euro_call_payoff"
    save_json(output_dir / "protocol.json", dict(
        arguments={**vars(args), "output_dir": str(output_dir)}, config_template=settings,
        seeds=seeds, reference_price=reference, torch_version=torch.__version__,
        numpy_version=np.__version__, python_version=platform.python_version(), platform=platform.platform(),
        device="cpu", deterministic_algorithms=True,
        pricing="Final and checkpoint validation prices; not selected-checkpoint averages or held-out test prices",
        pairing="Same seed, training paths and validation paths across solvers and rates; disjoint seed ranges between replicates",
        target_rule="abs(price-reference) + 1.96*MC_SE <= target_pct/100*abs(reference) at consecutive checkpoints; forward MC_SE absent",
        interpretation="Pilot only. Fixed validation is reused, so MC intervals are descriptive pointwise intervals, not simultaneous guarantees. Loss scales differ between solvers.",
    ))
    runs, histories, all_checkpoints = [], {}, []
    total = 2 * args.seeds * len(args.learning_rates)
    for index, seed in enumerate(seeds):
        # Rotate learning-rate order and alternate solver order to reduce order effects.
        offset = index % len(args.learning_rates)
        rates = args.learning_rates[offset:] + args.learning_rates[:offset]
        for rate_index, rate in enumerate(rates):
            methods = [("backward", MonitoredBackwardSolver), ("forward", MonitoredForwardSolver)]
            if (index + rate_index) % 2:
                methods.reverse()
            for method, solver_type in methods:
                run_id = f"lr_{rate}_seed_{seed}_{method}"
                run_dir = output_dir / run_id
                run_dir.mkdir()
                print(f"[{len(runs)+1}/{total}] {run_id}", flush=True)
                solver = solver_type(replace(cfg, random_seed=seed, learning_rate=rate), validation_paths=args.validation_paths)
                started = perf_counter()
                status, failure = "completed", None
                try:
                    result = solver.solve(reference_price=reference)
                    elapsed = result.elapsed_seconds
                    original_solver = BackwardDeepNeuralNetworkSolver if method == "backward" else ForwardDeepNeuralNetworkSolver
                    result = replace(result, solver_name=original_solver.__name__)
                    result.save(run_dir / "result.json")
                    torch.save(solver.model.state_dict(), run_dir / "final_weights.pt")
                except FloatingPointError as error:
                    status, failure = "numerical_failure", str(error)
                    elapsed = perf_counter() - started
                history = [checkpoint_metrics(h, method=method, reference=reference, validation_paths=args.validation_paths) for h in solver.validation_history]
                histories[run_id] = history
                save_json(run_dir / "checkpoints.json", history)
                all_checkpoints.extend(dict(run_id=run_id, method=method, learning_rate=rate, seed=seed, **h) for h in history)
                last = history[-1] if status == "completed" else None
                row = dict(
                    run_id=run_id, method=method, learning_rate=rate, seed=seed,
                    status=status, failure=failure, elapsed_seconds=elapsed,
                    last_valid_checkpoint_step=history[-1]["step"] if history else None,
                    final_price=last["price"] if last else None,
                    final_relative_error_pct=last["relative_error_pct"] if last else None,
                    final_mc_standard_error=last["mc_standard_error"] if last else None,
                    final_validation_loss=last["validation_loss"] if last else None,
                    target_confirmation_step=sustained_target(history, target_pct=args.target_pct, checkpoints=args.sustained_checkpoints) if last else None,
                )
                runs.append(row)
                save_json(run_dir / "status.json", row)
                save_csv(output_dir / "runs.csv", runs)
                save_csv(output_dir / "checkpoints.csv", all_checkpoints)
                summary = summarise(runs, args.learning_rates)
                save_json(output_dir / "summary.json", summary)
                save_csv(output_dir / "summary.csv", summary)
                print(f"  {status}; last valid checkpoint={row['last_valid_checkpoint_step']}", flush=True)
    plot_histories(runs, histories, args.learning_rates, output_dir, args.target_pct)
    print(f"Saved experiment to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
