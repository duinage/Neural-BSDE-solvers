"""Summary definitions for training stability."""

import numpy as np

SOLVERS = ("backward", "forward")
METHODS = (*SOLVERS, "mc_euler", "mc_exact")


def summarise(runs, rates):
    """Keep failed runs in denominators; numerical summaries use completed runs."""
    rows = []
    for rate in rates:
        for method in ("backward", "forward"):
            group = [
                r for r in runs if r["method"] == method and r["learning_rate"] == rate
            ]
            complete = [r for r in group if r["status"] == "completed"]
            errors = [r["final_relative_error_pct"] for r in complete]
            prices = [r["final_price"] for r in complete]
            reached = [r for r in complete if r["target_confirmation_step"] is not None]
            rows.append(
                {
                    "method": method,
                    "learning_rate": rate,
                    "attempted": len(group),
                    "completed": len(complete),
                    "numerical_failures": len(group) - len(complete),
                    "reached_target": len(reached),
                    "not_reached_or_failed": len(group) - len(reached),
                    "median_final_relative_error_pct": float(np.median(errors))
                    if errors
                    else None,
                    "q25_final_relative_error_pct": float(np.quantile(errors, 0.25))
                    if errors
                    else None,
                    "q75_final_relative_error_pct": float(np.quantile(errors, 0.75))
                    if errors
                    else None,
                    "final_price_sd": float(np.std(prices, ddof=1))
                    if len(prices) > 1
                    else None,
                    "median_final_validation_loss": float(
                        np.median([r["final_validation_loss"] for r in complete])
                    )
                    if complete
                    else None,
                    "median_elapsed_seconds": float(
                        np.median([r["elapsed_seconds"] for r in complete])
                    )
                    if complete
                    else None,
                }
            )
    return rows
