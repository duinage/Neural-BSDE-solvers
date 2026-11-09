"""Compare DNN and plain MC pricing under calibrated total-time caps.

A timing-only pilot fixes all workloads before the main experiment. No
price-dependent stopping or checkpoint selection is used. Actual deadline
misses remain failures in reliability denominators. See the companion .md.
"""

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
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
from dnn.evaluation import evaluate_backward_model
from dnn.monte_carlo import Moments, evaluate_plain_mc
from dnn.payoffs import euro_call_payoff
from dnn.simulation import sample_paths
from dnn.solver import BackwardDeepNeuralNetworkSolver, ForwardDeepNeuralNetworkSolver

SOLVERS = {"backward": BackwardDeepNeuralNetworkSolver, "forward": ForwardDeepNeuralNetworkSolver}
METHODS = ("backward", "forward", "mc_euler", "mc_exact")
STYLES = {
    "backward": ("#000000", "-", "o", "Backward DNN"),
    "forward": ("#FF4800", "-", "s", "Forward DNN"),
    "mc_euler": ("#000000", "--", "^", "Plain MC (Euler)"),
    "mc_exact": ("#FF4800", ":", "D", "Plain MC (exact GBM)"),
}
SEED_STRIDE = 1_000_000_000


def stream_seed(base, replicate, stream):
    """Disjoint integer ranges for initialisation/training, pricing and diagnostics."""
    if base < 0 or replicate < 0 or not 0 <= stream < 6:
        raise ValueError("Invalid seed namespace")
    seed = base + (6 * replicate + stream) * SEED_STRIDE
    if seed + SEED_STRIDE >= 2**63:
        raise ValueError("Seed namespaces exceed signed 64-bit range")
    return seed


def paths(config, size, seed):
    return sample_paths(
        x0=config.x0, r=config.r, q=config.q, sigma=config.sigma,
        t2maturity=config.time_to_maturity, n_tsteps=config.n_time_steps,
        batch_size=size, random_seed=seed,
    )


def train_model(config, method, iterations, seed):
    """Use existing models/losses and Adam; omit checkpoint validation/selection.

    Zero updates is allowed. Timing includes setup, simulation and loss logging.
    Final independent diagnostics are separate and never select a model.
    """
    if iterations < 0 or iterations >= SEED_STRIDE - 1:
        raise ValueError("Invalid update count")
    started = perf_counter()
    cfg = replace(config, random_seed=seed, n_iterations=max(1, iterations),
                  validation_interval=1, n_best_checkpoints=1)
    torch.manual_seed(seed)
    solver = SOLVERS[method](cfg)
    model = solver.nn_model_class(cfg)
    initial_y0 = model.y0.item() if method == "forward" else None
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    model.train()
    setup_seconds = perf_counter() - started
    history = []
    updates_started = perf_counter()
    for step in range(1, iterations + 1):
        X, dW = paths(cfg, cfg.batch_size, seed + step)
        optimizer.zero_grad()
        loss = solver.loss_fn(model(X, dW), X)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == iterations:
            history.append(dict(step=step, elapsed_seconds=perf_counter() - started,
                                training_loss=loss.item()))
    update_seconds = perf_counter() - updates_started
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError("Non-finite trained parameter")
    model.eval()
    return model, dict(setup_seconds=setup_seconds, update_seconds=update_seconds,
                       training_seconds=perf_counter() - started, initial_y0=initial_y0,
                       history=history)


def price_model(model, method, n_paths, batch_size, seed):
    started = perf_counter()
    if method == "backward":
        estimate = asdict(evaluate_backward_model(model, n_paths=n_paths, batch_size=batch_size, seed=seed))
    else:
        with torch.no_grad():
            value = model.y0.item()
        estimate = dict(price=value, n_paths=0, path_std=None, standard_error=None,
                        first_seed=None, last_seed=None)
    if not math.isfinite(estimate["price"]):
        raise FloatingPointError("Non-finite price")
    estimate["pricing_seconds"] = perf_counter() - started
    return estimate


def calibrate(config, args):
    """Timing-only pilot; warmup and pilot prices are not research observations."""
    seed = stream_seed(args.base_seed, args.seeds, 0)
    for method in SOLVERS:
        model, _ = train_model(config, method, 3, seed)
        price_model(model, method, args.evaluation_batch_size, args.evaluation_batch_size,
                    stream_seed(args.base_seed, args.seeds, 1))
    for exact in (False, True):
        evaluate_plain_mc(config, n_paths=args.mc_batch_size, batch_size=args.mc_batch_size,
                          seed=stream_seed(args.base_seed, args.seeds, 2), exact=exact)
    pilot = {}
    for method in METHODS:
        observations = []
        for repeat in range(args.calibration_repeats):
            if method in SOLVERS:
                model, timing = train_model(config, method, args.pilot_updates, seed + repeat * 10000)
                price = price_model(model, method, args.evaluation_paths, args.evaluation_batch_size,
                                    stream_seed(args.base_seed, args.seeds, 1) + repeat * 10000)
                observations.append(dict(setup_seconds=timing["setup_seconds"],
                                         per_update_seconds=timing["update_seconds"] / args.pilot_updates,
                                         pricing_seconds=price["pricing_seconds"]))
            else:
                # A few very fast batches can overestimate sustained throughput.
                # Only this discarded timing pilot adapts its sample count.
                batches = 3
                while True:
                    started = perf_counter()
                    evaluate_plain_mc(config, n_paths=batches * args.mc_batch_size, batch_size=args.mc_batch_size,
                                      seed=stream_seed(args.base_seed, args.seeds, 2 if method == "mc_euler" else 3),
                                      exact=method == "mc_exact")
                    elapsed = perf_counter() - started
                    if elapsed >= args.pilot_min_seconds:
                        break
                    batches *= 2
                    if batches >= SEED_STRIDE:
                        raise ValueError("Timing pilot exhausts seed namespace")
                observations.append(dict(per_batch_seconds=elapsed / batches,
                                         sample_seconds=elapsed, batches=batches))
        pilot[method] = dict(observations=observations,
                            conservative={key: max(row[key] for row in observations) for key in observations[0]})
    return pilot


def workload(method, budget, calibration, args):
    """Fix work using only pilot timings; never inspect main-run errors."""
    timing = calibration[method]["conservative"]
    capacity = budget / args.safety_factor
    if method in SOLVERS:
        available = capacity - timing["setup_seconds"] - timing["pricing_seconds"]
        feasible = available >= 0
        updates = max(0, math.floor(available / timing["per_update_seconds"]))
        n_paths = args.evaluation_paths if method == "backward" else 0
        batches = math.ceil(n_paths / args.evaluation_batch_size)
    else:
        batches = max(0, math.floor(capacity / timing["per_batch_seconds"]))
        feasible = batches > 0
        updates, n_paths = 0, batches * args.mc_batch_size
    if updates >= SEED_STRIDE - 1 or batches >= SEED_STRIDE:
        raise ValueError("Workload exhausts its reserved random-seed namespace")
    return dict(method=method, budget_seconds=budget, feasible=feasible,
                iterations=updates, n_paths=n_paths)


def model_diagnostics(model, method, *, n_paths, batch_size, seed, initial_seed):
    """Untimed independent losses and paired path variances; never tune on these."""
    cfg = model.cfg
    final, plain, initial = Moments(), Moments(), Moments()
    initial_model = None
    if method == "backward":
        with torch.random.fork_rng():
            torch.manual_seed(initial_seed)
            initial_model = SOLVERS[method].nn_model_class(cfg).eval()
    count, batch = 0, 0
    with torch.no_grad():
        while count < n_paths:
            size = min(batch_size, n_paths - count)
            X, dW = paths(cfg, size, seed + batch)
            values = model(X, dW)
            payoff = cfg.payoff_function(X[:, -1, :], cfg.strike)
            if method == "backward":
                final.update(values.numpy())
                initial.update(initial_model(X, dW).numpy())
                plain.update((payoff.double() * (1. + cfg.r * cfg.dt) ** (-cfg.n_time_steps)).numpy())
            else:
                final.update(((values.double() - payoff.double()) ** 2).numpy())
            count += size
            batch += 1
    result = dict(diagnostic_paths=n_paths, diagnostic_loss=(final.m2 / final.count if method == "backward" else final.mean))
    if method == "backward":
        variance = final.variance
        result.update(trained_path_variance=variance, initial_path_variance=initial.variance,
                      plain_path_variance=plain.variance,
                      variance_reduction_vs_plain=plain.variance / variance if variance > 0 else None,
                      variance_reduction_vs_initial=initial.variance / variance if variance > 0 else None)
    return result


def annotate(row, reference):
    """Deadline compliance is separate from the numerical quality of a late price."""
    row["within_budget"] = row["status"] == "completed" and row["total_seconds"] <= row["budget_seconds"]
    if row["status"] == "completed":
        error = row["price"] - reference
        row.update(signed_error=error, relative_error_pct=100 * abs(error) / abs(reference),
                   uncertainty_adjusted_error_pct=100 * (abs(error) + 1.96 * (row["standard_error"] or 0.)) / abs(reference))
    else:
        row.update(signed_error=None, relative_error_pct=None, uncertainty_adjusted_error_pct=None)
    return row


def run_request(config, plan, args, replicate, reference):
    method = plan["method"]
    init_seed = stream_seed(args.base_seed, replicate, 0)
    eval_seed = stream_seed(args.base_seed, replicate, {"backward": 1, "forward": 1, "mc_euler": 2, "mc_exact": 3}[method])
    row = dict(**plan, replicate=replicate, training_seed=init_seed, evaluation_seed=eval_seed,
               status="infeasible" if not plan["feasible"] else "completed", failure=None,
               training_seconds=0., setup_seconds=0., pricing_seconds=None, total_seconds=None,
               price=None, standard_error=None, path_std=None, initial_y0=None)
    model, history = None, []
    if not plan["feasible"]:
        return annotate(row, reference), model, history
    started = perf_counter()
    try:
        if method in SOLVERS:
            model, timing = train_model(config, method, plan["iterations"], init_seed)
            history = timing.pop("history")
            row.update(timing)
            row.update(price_model(model, method, args.evaluation_paths, args.evaluation_batch_size, eval_seed))
        else:
            pricing_started = perf_counter()
            row.update(asdict(evaluate_plain_mc(config, n_paths=plan["n_paths"], seed=eval_seed,
                                               batch_size=args.mc_batch_size, exact=method == "mc_exact")))
            row["pricing_seconds"] = perf_counter() - pricing_started
    except FloatingPointError as error:
        row.update(status="numerical_failure", failure=str(error))
    row["total_seconds"] = perf_counter() - started
    return annotate(row, reference), model, history


def summarise(rows, budgets, targets):
    summary = []
    for method in METHODS:
        for budget in budgets:
            group = [r for r in rows if r["method"] == method and r["budget_seconds"] == budget]
            if not group:
                continue
            complete = [r for r in group if r["status"] == "completed"]
            on_time = [r for r in complete if r["within_budget"]]
            errors = np.array([r["relative_error_pct"] for r in complete])
            prices = [r["price"] for r in complete]
            result = dict(method=method, budget_seconds=budget, attempted=len(group), completed=len(complete),
                          within_budget=len(on_time), deadline_misses=len(complete) - len(on_time),
                          numerical_failures=sum(r["status"] == "numerical_failure" for r in group),
                          infeasible=sum(r["status"] == "infeasible" for r in group),
                          mean_price=float(np.mean(prices)) if complete else None,
                          bias=float(np.mean([r["signed_error"] for r in complete])) if complete else None,
                          price_sd=float(np.std(prices, ddof=1)) if len(complete) > 1 else None,
                          relative_rmse_pct=float(np.sqrt(np.mean(errors**2))) if complete else None,
                          median_relative_error_pct=float(np.median(errors)) if complete else None,
                          p90_relative_error_pct=float(np.quantile(errors, .9)) if complete else None,
                          on_time_relative_rmse_pct=float(np.sqrt(np.mean([r["relative_error_pct"]**2 for r in on_time]))) if on_time else None)
            for field in ("total_seconds", "training_seconds", "pricing_seconds", "standard_error", "iterations", "n_paths"):
                values = [r[field] for r in complete if r.get(field) is not None]
                result[f"median_{field}"] = float(np.median(values)) if values else None
            for target in targets:
                # Missed deadlines and failures stay in the denominator.
                count = sum(r["relative_error_pct"] <= target for r in on_time)
                adjusted = sum(r["uncertainty_adjusted_error_pct"] <= target for r in on_time)
                result[f"success_{target:g}pct"] = count
                result[f"success_rate_{target:g}pct"] = count / len(group)
                result[f"uncertainty_adjusted_success_{target:g}pct"] = adjusted
            summary.append(result)
    return summary


def paired_comparisons(rows, budgets, targets):
    """Descriptive paired differences; no inference from five-point smoke data."""
    results = []
    for budget in budgets:
        back = {r["replicate"]: r for r in rows if r["method"] == "backward" and r["budget_seconds"] == budget}
        for other in METHODS[1:]:
            comparator = {r["replicate"]: r for r in rows if r["method"] == other and r["budget_seconds"] == budget}
            pairs = [(b, comparator[s]) for s, b in back.items() if s in comparator]
            on_time = [(b, c) for b, c in pairs if b["within_budget"] and c["within_budget"]]
            diffs = [b["relative_error_pct"] - c["relative_error_pct"] for b, c in on_time]
            result = dict(budget_seconds=budget, comparator=other, paired_attempts=len(pairs), both_on_time=len(on_time),
                          mean_paired_absolute_error_difference_pct=float(np.mean(diffs)) if diffs else None,
                          backward_lower_error_count=sum(d < 0 for d in diffs))
            for target in targets:
                def success(r):
                    return r["within_budget"] and r["relative_error_pct"] <= target
                result[f"backward_only_success_{target:g}pct"] = sum(success(b) and not success(c) for b, c in pairs)
                result[f"comparator_only_success_{target:g}pct"] = sum(success(c) and not success(b) for b, c in pairs)
            results.append(result)
    return results


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_tables(output, rows, diagnostics, args):
    summary = summarise(rows, args.budgets_seconds, args.targets_pct)
    save_csv(output / "runs.csv", rows)
    save_csv(output / "diagnostics.csv", diagnostics)
    save_csv(output / "summary.csv", summary)
    save_json(output / "summary.json", summary)
    save_csv(output / "paired_comparisons.csv", paired_comparisons(rows, args.budgets_seconds, args.targets_pct))
    return summary


def plot_results(summary, diagnostics, args, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    for method, (color, line, marker, label) in STYLES.items():
        group = [s for s in summary if s["method"] == method]
        completed = [s for s in group if s["completed"]]
        for ax, field in ((axes[0], "relative_rmse_pct"), (axes[1], "p90_relative_error_pct")):
            ax.plot([s["budget_seconds"] for s in completed], [s[field] for s in completed],
                    color=color, linestyle=line, marker=marker, label=label)
        axes[2].plot([s["budget_seconds"] for s in group],
                     [100 * s[f"success_rate_{args.targets_pct[0]:g}pct"] for s in group],
                     color=color, linestyle=line, marker=marker, label=label)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("Total time cap (s)"); ax.grid(alpha=.25)
    for ax in axes[:2]:
        ax.set_yscale("log"); ax.set_ylabel("Relative error (%)")
    axes[0].set_title("RMSE: all finite prices, including late ones")
    axes[1].set_title("90th percentile absolute relative error")
    axes[2].set_title(f"On-time price within {args.targets_pct[0]:g}% of reference")
    axes[2].set_ylabel("Successful requests (%)"); axes[2].set_ylim(-2, 102)
    axes[0].legend(fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"accuracy_reliability.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for method, (color, line, marker, label) in STYLES.items():
        group = [s for s in summary if s["method"] == method and s["completed"]]
        axes[0].plot([s["budget_seconds"] for s in group], [s["median_total_seconds"] for s in group],
                     color=color, linestyle=line, marker=marker, label=label)
    axes[0].plot(args.budgets_seconds, args.budgets_seconds, color=".5", linestyle=":", label="Time cap")
    axes[0].set_ylabel("Median measured total time (s)"); axes[0].set_yscale("log"); axes[0].legend(fontsize=8)
    for key, color, line, label in (("variance_reduction_vs_plain", "#000000", "-", "Plain / trained variance"),
                                  ("variance_reduction_vs_initial", "#FF4800", "--", "Initial / trained variance")):
        x, med, low, high = [], [], [], []
        for budget in args.budgets_seconds:
            values = [r[key] for r in diagnostics if r["method"] == "backward" and r["budget_seconds"] == budget and r.get(key) is not None]
            if values:
                q = np.quantile(values, [.25, .5, .75]); x.append(budget); low.append(q[0]); med.append(q[1]); high.append(q[2])
        axes[1].plot(x, med, color=color, linestyle=line, marker="o", label=label)
        axes[1].fill_between(x, low, high, color=color, alpha=.15)
    axes[1].axhline(1., color=".5", linestyle=":"); axes[1].set_yscale("log")
    axes[1].set_ylabel("Path variance ratio (median and IQR)"); axes[1].legend(fontsize=8)
    axes[1].set_title("Separate paired diagnostic paths; not request prices")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("Total time cap (s)"); ax.grid(alpha=.25)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"timing_variance_reduction.{ext}", dpi=180)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets-seconds", type=float, nargs="+", default=[2., 5., 10., 20., 30., 60.])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=3_000_000)
    parser.add_argument("--learning-rate", type=float, default=.003)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--time-steps", type=int, default=100)
    parser.add_argument("--evaluation-paths", type=int, default=200000)
    parser.add_argument("--evaluation-batch-size", type=int, default=5000)
    parser.add_argument("--mc-batch-size", type=int, default=10000)
    parser.add_argument("--diagnostic-paths", type=int, default=20000)
    parser.add_argument("--pilot-updates", type=int, default=20)
    parser.add_argument("--pilot-min-seconds", type=float, default=.25)
    parser.add_argument("--calibration-repeats", type=int, default=3)
    parser.add_argument("--safety-factor", type=float, default=1.3)
    parser.add_argument("--targets-pct", type=float, nargs="+", default=[1., .5])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.budgets_seconds, args.seeds = [.08, .2], 2
        args.time_steps, args.batch_size = 5, 32
        args.evaluation_paths, args.evaluation_batch_size = 128, 64
        args.mc_batch_size, args.diagnostic_paths, args.pilot_updates = 256, 128, 3
        args.calibration_repeats = 2
        args.pilot_min_seconds = .01
    counts = (args.seeds, args.time_steps, args.evaluation_batch_size, args.pilot_updates, args.calibration_repeats, args.threads)
    if min(counts) < 1 or min(args.batch_size, args.evaluation_paths, args.mc_batch_size, args.diagnostic_paths) < 2:
        parser.error("Counts must be positive; sample sizes must be at least two")
    if any(not math.isfinite(x) or x <= 0 for x in (*args.budgets_seconds, *args.targets_pct, args.learning_rate, args.pilot_min_seconds)):
        parser.error("Budgets, targets and learning rate must be finite and positive")
    if not math.isfinite(args.safety_factor) or args.safety_factor < 1:
        parser.error("Safety factor must be finite and at least one")
    if len(set(args.budgets_seconds)) != len(args.budgets_seconds) or len(set(args.targets_pct)) != len(args.targets_pct):
        parser.error("Budgets and targets must be distinct")
    if args.pilot_updates >= 10000 or math.ceil(args.evaluation_paths / args.evaluation_batch_size) >= 10000:
        parser.error("Pilot update/evaluation ranges must fit the reserved 10,000-seed blocks")
    if args.calibration_repeats * 10000 >= SEED_STRIDE or math.ceil(args.diagnostic_paths / args.evaluation_batch_size) >= SEED_STRIDE:
        parser.error("Pilot/diagnostic seeds exhaust their namespace")
    try:
        stream_seed(args.base_seed, args.seeds, 5)
    except ValueError as error:
        parser.error(str(error))
    args.budgets_seconds.sort()
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or Path(__file__).resolve().parents[1] / "results" / f"{'smoke_' if args.smoke else ''}short_budget_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    cfg = Config(d=1, x0=100., strike=100., time_to_maturity=1., r=.01, q=.03, sigma=.2,
                 n_time_steps=args.time_steps, batch_size=args.batch_size, payoff_function=euro_call_payoff,
                 n_iterations=1, validation_interval=1, n_best_checkpoints=1, learning_rate=args.learning_rate)
    reference = black_scholes_call(x0=cfg.x0, strike=cfg.strike, r=cfg.r, q=cfg.q, sigma=cfg.sigma, maturity=cfg.time_to_maturity)
    print("Warming up and calibrating fixed workloads (excluded from request times)...", flush=True)
    calibration = calibrate(cfg, args)
    plans = [workload(method, budget, calibration, args) for budget in args.budgets_seconds for method in METHODS]
    save_json(output / "calibration.json", calibration)
    save_csv(output / "workloads.csv", plans)
    jobs = [(replicate, budget) for replicate in range(args.seeds) for budget in args.budgets_seconds]
    np.random.default_rng(args.base_seed).shuffle(jobs)
    config_json = asdict(cfg); config_json["payoff_function"] = "dnn.payoffs.euro_call_payoff"
    sources = [Path(__file__), *Path(__file__).resolve().parents[1].joinpath("src/dnn").glob("*.py")]
    save_json(output / "protocol.json", dict(
        arguments={**vars(args), "output_dir": str(output)}, config=config_json, reference_price=reference,
        platform=platform.platform(), machine=platform.machine(), python_version=platform.python_version(),
        torch_version=torch.__version__, numpy_version=np.__version__, device="cpu", deterministic_algorithms=True,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        paired_job_order=jobs, method_order="Cyclic rotation of backward,forward,mc_euler,mc_exact per paired block",
        timing="Warmed process. Actual request time includes model/optimizer setup, simulation, updates and one price. No validation/selection. Pilot, diagnostics, saving, plotting excluded.",
        allocation="Work fixed before main runs from maximum pilot timing components divided into budget/safety_factor. Overruns are deadline misses; no price-dependent stopping.",
        seeds="Six disjoint 1e9-seed namespaces per replicate. 0=train, 1=backward pricing, 2=Euler MC, 3=exact MC, 4=diagnostics. Same prefixes across budgets; pilot uses replicate=seeds. Baseline pricing streams differ from DNN pricing.",
        diagnostics="Independent fixed-size samples after the timed request. Same paths for trained backward, initial backward, and plain Euler payoffs. Never used to select workloads or prices.",
        estimands="DNN and Euler MC use the Euler asset law and (1+r*dt)^(-N). Exact MC samples terminal GBM and uses exp(-r*T). All errors use continuous Black-Scholes; only exact MC has no time-discretisation bias.",
        reliability="Primary: on-time absolute relative error <= target. Failures/infeasible/late prices remain in denominators. MC uncertainty-adjusted counts are supplementary; forward has training uncertainty despite no MC SE.",
    ))
    print(f"{len(jobs)*len(METHODS)} requests; sum of nominal caps {args.seeds*len(METHODS)*sum(args.budgets_seconds)/3600:.2f} hours, plus calibration/diagnostics/I/O.", flush=True)
    rows, diagnostics = [], []
    for block, (replicate, budget) in enumerate(jobs):
        rotation = block % len(METHODS)
        methods = METHODS[rotation:] + METHODS[:rotation]
        for method in methods:
            plan = next(p for p in plans if p["method"] == method and p["budget_seconds"] == budget)
            run_id = f"{method}_rep_{replicate}_budget_{budget:g}s"
            print(f"[{len(rows)+1}/{len(jobs)*len(METHODS)}] {run_id}: {plan['iterations']} updates, {plan['n_paths']} pricing paths", flush=True)
            row, model, history = run_request(cfg, plan, args, replicate, reference)
            row["run_id"] = run_id
            rows.append(row)
            run_dir = output / run_id; run_dir.mkdir()
            save_json(run_dir / "request.json", row)
            if model is not None:
                save_json(run_dir / "training_history.json", history)
                torch.save(model.state_dict(), run_dir / "final_weights.pt")
            # Persist completed request even if optional diagnostics are interrupted.
            save_tables(output, rows, diagnostics, args)
            if model is not None and row["status"] == "completed":
                diagnostic = dict(run_id=run_id, method=method, replicate=replicate, budget_seconds=budget,
                                  iterations=plan["iterations"], diagnostic_seed=stream_seed(args.base_seed, replicate, 4), status="completed")
                try:
                    diagnostic.update(model_diagnostics(model, method, n_paths=args.diagnostic_paths,
                                                        batch_size=args.evaluation_batch_size,
                                                        seed=diagnostic["diagnostic_seed"], initial_seed=row["training_seed"]))
                except FloatingPointError as error:
                    diagnostic.update(status="numerical_failure", failure=str(error))
                diagnostics.append(diagnostic)
                save_json(run_dir / "diagnostics.json", diagnostic)
            summary = save_tables(output, rows, diagnostics, args)
            print(f"  {row['status']}; total={row['total_seconds']}; within cap={row['within_budget']}", flush=True)
            del model
    plot_results(summary, diagnostics, args, output)
    print(f"Saved experiment to {output}", flush=True)


if __name__ == "__main__":
    main()
