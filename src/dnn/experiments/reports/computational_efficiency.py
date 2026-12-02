"""Summary definitions for computational efficiency."""

import numpy as np

from dnn.experiments.common import save_csv, save_json

SOLVERS = ("backward", "forward")
METHODS = (*SOLVERS, "mc_euler", "mc_exact")


def target_attained(run, target):
    return (
        run["status"] == "completed"
        and max(p["uncertainty_adjusted_error_pct"] for p in run["pricing"]) <= target
    )


def median_field(runs, field):
    """Return the median recorded field, or None when no run completed."""
    return float(np.median([run[field] for run in runs])) if runs else None


def summarise(runs, budgets, targets):
    """Average within each seed first; pricing repeats are not training seeds."""
    summary = []
    for method in SOLVERS:
        for budget in budgets:
            group = [
                r for r in runs if r["method"] == method and r["iterations"] == budget
            ]
            complete = [r for r in group if r["status"] == "completed"]

            errors = [
                np.mean([p["relative_error_pct"] for p in r["pricing"]])
                for r in complete
            ]
            mses = [
                np.mean([p["relative_error_pct"] ** 2 for p in r["pricing"]])
                for r in complete
            ]
            row = {
                "method": method,
                "iterations": budget,
                "attempted": len(group),
                "completed": len(complete),
                "numerical_failures": len(group) - len(complete),
                "median_training_seconds": median_field(complete, "training_seconds"),
                "median_validation_seconds": median_field(
                    complete, "validation_seconds"
                ),
                "median_pricing_seconds": median_field(
                    complete, "median_pricing_seconds"
                ),
                "median_total_seconds": median_field(complete, "median_total_seconds"),
                "median_mean_relative_error_pct": float(np.median(errors))
                if errors
                else None,
                "q25_mean_relative_error_pct": float(np.quantile(errors, 0.25))
                if errors
                else None,
                "q75_mean_relative_error_pct": float(np.quantile(errors, 0.75))
                if errors
                else None,
                "relative_rmse_pct": float(np.sqrt(np.mean(mses))) if mses else None,
            }
            row.update(
                {
                    f"passed_{target:g}pct": sum(
                        target_attained(r, target) for r in group
                    )
                    for target in targets
                }
            )
            summary.append(row)
    return summary


def first_target_budgets(runs, targets):
    """First tested successful budget, not exact hitting time or stopping rule."""
    rows = []
    for method in SOLVERS:
        for seed in sorted({r["seed"] for r in runs}):
            group = sorted(
                (r for r in runs if r["method"] == method and r["seed"] == seed),
                key=lambda r: r["iterations"],
            )
            for target in targets:
                passed = next((r for r in group if target_attained(r, target)), None)
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "target_pct": target,
                        "first_passing_budget": passed["iterations"]
                        if passed
                        else None,
                        "total_seconds_at_budget": passed["median_total_seconds"]
                        if passed
                        else None,
                        "reached": passed is not None,
                    }
                )
    return rows


def save_tables(output_dir, runs, budgets, targets):
    rows = [{k: v for k, v in r.items() if k != "pricing"} for r in runs]
    save_csv(output_dir / "runs.csv", rows)
    save_csv(
        output_dir / "pricing.csv",
        [
            dict(
                run_id=r["run_id"],
                method=r["method"],
                iterations=r["iterations"],
                seed=r["seed"],
                repeat=i + 1,
                **p,
            )
            for r in runs
            for i, p in enumerate(r["pricing"])
        ],
    )
    summary = summarise(runs, budgets, targets)
    save_json(output_dir / "summary.json", summary)
    save_csv(output_dir / "summary.csv", summary)
    save_csv(output_dir / "target_budgets.csv", first_target_budgets(runs, targets))
    return summary
