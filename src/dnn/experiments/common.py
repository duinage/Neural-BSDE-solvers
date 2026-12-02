"""Shared file handling and the European-call benchmark configuration."""

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from dnn.black_scholes import black_scholes_call
from dnn.config import Config
from dnn.payoffs import euro_call_payoff
from dnn.solver import BackwardDeepNeuralNetworkSolver, ForwardDeepNeuralNetworkSolver

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOLVERS = {
    "backward": BackwardDeepNeuralNetworkSolver,
    "forward": ForwardDeepNeuralNetworkSolver,
}


def create_output_dir(
    name: str, requested: Path | None, *, smoke: bool = False
) -> Path:
    """Create a new run directory; refuse to overwrite previous results."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = f"{'smoke_' if smoke else ''}{name}"
    directory = requested or PROJECT_ROOT / "results" / f"{prefix}{timestamp}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def save_json(path: Path, data) -> None:
    """Write strict JSON, retaining the existing experiment schema."""
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_csv(path: Path, rows: list[dict]) -> None:
    """Write records in order, including fields present only in failed runs."""
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_hashes() -> dict[str, str]:
    """Record all solver and experiment sources, including shared helpers."""
    source_dir = Path(__file__).resolve().parents[1]
    return {
        str(path.relative_to(source_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source_dir.rglob("*.py"))
    }


def comparison_config(*, smoke: bool = False, display_log: bool = False) -> Config:
    """Original single-run/seed-study settings; smoke settings are for checks only."""
    return Config(
        d=1,
        x0=100.0,
        strike=100.0,
        r=0.01,
        q=0.03,
        sigma=0.2,
        time_to_maturity=1.0,
        n_time_steps=5 if smoke else 100,
        batch_size=32 if smoke else 5_000,
        payoff_function=euro_call_payoff,
        n_iterations=10 if smoke else 5_000,
        validation_interval=5 if smoke else 100,
        n_best_checkpoints=2 if smoke else 10,
        learning_rate=0.1,
        random_seed=2026,
        display_log=display_log,
    )


def reference_price(config: Config) -> float:
    """Continuous-time Black--Scholes benchmark for this configuration."""
    if config.d != 1:
        raise ValueError("The Black-Scholes call reference requires a single stock.")
    def scalar(value):
        return value[0] if isinstance(value, (tuple, list)) else value

    return black_scholes_call(
        x0=scalar(config.x0),
        strike=config.strike,
        r=config.r,
        q=scalar(config.q),
        sigma=scalar(config.sigma),
        maturity=config.time_to_maturity,
    )


def compare_solvers(config: Config, reference: float, output_dir: Path) -> dict:
    """Train backward then forward and save their selected-checkpoint estimates."""
    results = {}
    for method, solver_type in SOLVERS.items():
        result = solver_type(config).solve(reference_price=reference)
        result.save(output_dir / f"{method}.json")
        results[method] = result
    return results


def print_comparison(results: dict, reference: float, output_dir: Path) -> None:
    """Print the same price/error summary for single-run and seed studies."""
    print(f"reference: {reference:.4f}")
    for method, result in results.items():
        error = result.relative_error
        error_text = "undefined" if error is None else f"{error:.2%}"
        print(
            f"{method} DNN value: {result.price:.4f}, rel.error: {error_text}, "
            f"elapsed: {result.elapsed_seconds:.2f}s"
        )
    difference = abs(results["backward"].price - results["forward"].price)
    print(f"price difference: {difference:.4f}")
    print(f"Results saved to {output_dir}")
