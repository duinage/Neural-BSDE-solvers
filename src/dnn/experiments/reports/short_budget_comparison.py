"""Summary definitions for short budget comparison."""

import numpy as np

from dnn.experiments.common import save_csv, save_json

SOLVERS = ("backward", "forward")
METHODS = (*SOLVERS, "mc_euler", "mc_exact")


def summarise(rows, budgets, targets):
    summary = []
    for method in METHODS:
        for budget in budgets:
            group = [
                r
                for r in rows
                if r["method"] == method and r["budget_seconds"] == budget
            ]
            if not group:
                continue
            complete = [r for r in group if r["status"] == "completed"]
            on_time = [r for r in complete if r["within_budget"]]
            errors = np.array([r["relative_error_pct"] for r in complete])
            prices = [r["price"] for r in complete]
            result = {
                "method": method,
                "budget_seconds": budget,
                "attempted": len(group),
                "completed": len(complete),
                "within_budget": len(on_time),
                "deadline_misses": len(complete) - len(on_time),
                "numerical_failures": sum(
                    r["status"] == "numerical_failure" for r in group
                ),
                "infeasible": sum(r["status"] == "infeasible" for r in group),
                "mean_price": float(np.mean(prices)) if complete else None,
                "bias": float(np.mean([r["signed_error"] for r in complete]))
                if complete
                else None,
                "price_sd": float(np.std(prices, ddof=1))
                if len(complete) > 1
                else None,
                "relative_rmse_pct": float(np.sqrt(np.mean(errors**2)))
                if complete
                else None,
                "median_relative_error_pct": float(np.median(errors))
                if complete
                else None,
                "p90_relative_error_pct": float(np.quantile(errors, 0.9))
                if complete
                else None,
                "on_time_relative_rmse_pct": float(
                    np.sqrt(np.mean([r["relative_error_pct"] ** 2 for r in on_time]))
                )
                if on_time
                else None,
            }
            for field in (
                "total_seconds",
                "training_seconds",
                "pricing_seconds",
                "standard_error",
                "iterations",
                "n_paths",
            ):
                values = [r[field] for r in complete if r.get(field) is not None]
                result[f"median_{field}"] = float(np.median(values)) if values else None
            for target in targets:
                # Missed deadlines and failures stay in the denominator.
                count = sum(r["relative_error_pct"] <= target for r in on_time)
                adjusted = sum(
                    r["uncertainty_adjusted_error_pct"] <= target for r in on_time
                )
                result[f"success_{target:g}pct"] = count
                result[f"success_rate_{target:g}pct"] = count / len(group)
                result[f"uncertainty_adjusted_success_{target:g}pct"] = adjusted
            summary.append(result)
    return summary


def paired_comparisons(rows, budgets, targets):
    """Descriptive paired differences; no inference from five-point smoke data."""
    results = []
    for budget in budgets:
        back = {
            r["replicate"]: r
            for r in rows
            if r["method"] == "backward" and r["budget_seconds"] == budget
        }
        for other in METHODS[1:]:
            comparator = {
                r["replicate"]: r
                for r in rows
                if r["method"] == other and r["budget_seconds"] == budget
            }
            pairs = [(b, comparator[s]) for s, b in back.items() if s in comparator]
            on_time = [
                (b, c) for b, c in pairs if b["within_budget"] and c["within_budget"]
            ]
            diffs = [
                b["relative_error_pct"] - c["relative_error_pct"] for b, c in on_time
            ]
            result = {
                "budget_seconds": budget,
                "comparator": other,
                "paired_attempts": len(pairs),
                "both_on_time": len(on_time),
                "mean_paired_absolute_error_difference_pct": float(np.mean(diffs))
                if diffs
                else None,
                "backward_lower_error_count": sum(d < 0 for d in diffs),
            }
            for target in targets:

                def success(r, target=target):
                    return r["within_budget"] and r["relative_error_pct"] <= target

                result[f"backward_only_success_{target:g}pct"] = sum(
                    success(b) and not success(c) for b, c in pairs
                )
                result[f"comparator_only_success_{target:g}pct"] = sum(
                    success(c) and not success(b) for b, c in pairs
                )
            results.append(result)
    return results


def save_tables(output, rows, diagnostics, args):
    summary = summarise(rows, args.budgets_seconds, args.targets_pct)
    save_csv(output / "runs.csv", rows)
    save_csv(output / "diagnostics.csv", diagnostics)
    save_csv(output / "summary.csv", summary)
    save_json(output / "summary.json", summary)
    save_csv(
        output / "paired_comparisons.csv",
        paired_comparisons(rows, args.budgets_seconds, args.targets_pct),
    )
    return summary
