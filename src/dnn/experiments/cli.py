"""Choose one experiment or run the five thesis studies in report order."""

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Experiment:
    name: str
    module: str
    description: str


EXPERIMENTS = (
    Experiment("demo", "european_comparison", "Single-configuration introduction"),
    Experiment(
        "seeds", "rndm_seeds_comparison", "4.2.1: variation across training seeds"
    ),
    Experiment(
        "frozen", "frozen_model_evaluation", "4.2.2: evaluation noise for fixed weights"
    ),
    Experiment("stability", "training_stability", "4.2.3: learning-rate sensitivity"),
    Experiment(
        "efficiency", "computational_efficiency", "4.2.4: accuracy versus update budget"
    ),
    Experiment(
        "short-budget",
        "short_budget_comparison",
        "4.2.5: DNNs versus MC under time caps",
    ),
)
THESIS_EXPERIMENTS = EXPERIMENTS[1:]
EXPERIMENTS += (Experiment("basket-comparison", "basket_comparison", "Compare forward DNN, backward DNN and MC on European baskets"),)
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def experiment_command(experiment: Experiment, arguments: list[str]) -> list[str]:
    """Use a fresh process so one study cannot change another's Torch settings."""
    return [sys.executable, "-m", f"dnn.experiments.{experiment.module}", *arguments]


def run_all(arguments: list[str]) -> int:
    """Run each thesis study once, retaining a manifest even if a study fails."""
    parser = argparse.ArgumentParser(
        prog="main.py all",
        description="Run the five thesis studies sequentially in separate processes.",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Check all pipelines with tiny workloads."
    )
    parser.add_argument(
        "--output-dir", type=Path, help="New parent directory for all five studies."
    )
    args = parser.parse_args(arguments)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"{'smoke_' if args.smoke else ''}all_experiments_{timestamp}"
    output_dir = (args.output_dir or PROJECT_ROOT / "results" / name).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"smoke_test_only": args.smoke, "experiments": []}
    manifest_path = output_dir / "manifest.json"

    for experiment in THESIS_EXPERIMENTS:
        destination = output_dir / experiment.name
        options = ["--output-dir", str(destination)]
        if args.smoke:
            options.append("--smoke")
        command = experiment_command(experiment, options)
        record = {
            "experiment": experiment.name,
            "description": experiment.description,
            "command": command,
            "output_dir": str(destination),
            "status": "running",
        }
        manifest["experiments"].append(record)
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nRunning {experiment.name}: {experiment.description}", flush=True)
        try:
            return_code = subprocess.run(command, check=False).returncode
        except KeyboardInterrupt:
            return_code = 130
        record.update(
            return_code=return_code,
            status="completed" if return_code == 0 else "failed",
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if return_code:
            print(
                f"Stopped after {experiment.name}. See {manifest_path}", file=sys.stderr
            )
            return return_code

    print(f"\nAll thesis experiments completed. Results: {output_dir}")
    return 0


def main(argv=None) -> int:
    """Show help by default; only run full studies after an explicit selection."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    descriptions = "\n".join(
        f"  {item.name:<14} {item.description}" for item in EXPERIMENTS
    )
    parser = argparse.ArgumentParser(
        description="Neural BSDE experiments. Full studies can take hours; start with --smoke.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            descriptions
            + "\n  all            Run the five thesis studies (excludes demo)\n\n"
            "Examples:\n"
            "  poetry run python src/main.py demo --smoke\n"
            "  poetry run python src/main.py all --smoke\n"
            "  poetry run python src/main.py efficiency --help\n"
            "  poetry run python src/main.py all --output-dir results/thesis_run"
        ),
    )
    parser.add_argument(
        "experiment", nargs="?", choices=[e.name for e in EXPERIMENTS] + ["all"]
    )
    # Delegate study-specific arguments, including --help, to that study.
    if not arguments or arguments[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    choice = parser.parse_args(arguments[:1]).experiment
    if choice == "all":
        return run_all(arguments[1:])
    experiment = next(item for item in EXPERIMENTS if item.name == choice)
    return subprocess.run(
        experiment_command(experiment, arguments[1:]), check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
