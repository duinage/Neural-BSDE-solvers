"""Numerical regression tests captured before the experiment refactor.

The fixture uses the original smoke configurations and one fixed short-budget
workload per method. Timings are excluded because they depend on the machine.
"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dnn.config import Config
from dnn.experiments import (
    cli,
    computational_efficiency,
    frozen_model_evaluation,
    short_budget_comparison,
    training_stability,
)
from dnn.experiments.common import comparison_config, create_output_dir, reference_price
from dnn.payoffs import euro_call_payoff

BASELINE = json.loads(
    (Path(__file__).parent / "fixtures/experiment_baseline.json").read_text()
)


def without_timings(value):
    if isinstance(value, dict):
        return {
            key: without_timings(item)
            for key, item in value.items()
            if "seconds" not in key
        }
    if isinstance(value, list):
        return [without_timings(item) for item in value]
    return value


def assert_numerically_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_numerically_equal(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for result, baseline in zip(actual, expected):
            assert_numerically_equal(result, baseline)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-7)
    else:
        assert actual == expected


@pytest.fixture
def isolated_torch():
    """Prevent experiment runtime settings leaking into other tests."""
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    with torch.random.fork_rng():
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


@pytest.mark.parametrize(
    "name,module,plot_function",
    [
        ("stability", training_stability, "plot_histories"),
        ("efficiency", computational_efficiency, "plot_results"),
        ("frozen", frozen_model_evaluation, "plot_results"),
    ],
)
def test_smoke_numerical_results_match_original(
    name, module, plot_function, tmp_path, monkeypatch, isolated_torch
):
    monkeypatch.setattr(module, plot_function, lambda *args: None)
    output = tmp_path / name
    module.main(["--smoke", "--output-dir", str(output)])
    actual = without_timings(json.loads((output / "summary.json").read_text()))
    assert_numerically_equal(actual, BASELINE[name])
    if name == "frozen":
        with (output / "evaluations.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        # Check all independent seed ranges and every reported price/SE.
        for actual_row, expected_row in zip(
            rows, BASELINE["frozen_evaluations"], strict=True
        ):
            assert actual_row.keys() == expected_row.keys()
            for key, value in actual_row.items():
                assert float(value) == pytest.approx(float(expected_row[key]), rel=1e-6)


@pytest.mark.parametrize(
    "index,method", list(enumerate(short_budget_comparison.METHODS))
)
def test_short_budget_fixed_work_matches_original(index, method, isolated_torch):
    study = short_budget_comparison
    args = study.parse_args(["--smoke"])
    config = Config(
        d=1,
        x0=100.0,
        strike=100.0,
        time_to_maturity=1.0,
        r=0.01,
        q=0.03,
        sigma=0.2,
        n_time_steps=5,
        batch_size=32,
        payoff_function=euro_call_payoff,
        n_iterations=1,
        validation_interval=1,
        n_best_checkpoints=1,
        learning_rate=0.003,
    )
    plan = {
        "method": method,
        "budget_seconds": 60.0,
        "feasible": True,
        "iterations": 3 if method in study.SOLVERS else 0,
        "n_paths": 0 if method == "forward" else 128,
    }
    row, model, history = study.run_request(
        config, plan, args, 0, reference_price(config)
    )
    actual = {"request": without_timings(row), "history": without_timings(history)}
    if model is not None:
        actual["diagnostics"] = study.model_diagnostics(
            model,
            method,
            n_paths=128,
            batch_size=64,
            seed=study.stream_seed(args.base_seed, 0, 4),
            initial_seed=row["training_seed"],
        )
    assert_numerically_equal(actual, BASELINE["short_budget_fixed_work"][index])


def test_thesis_defaults_are_preserved():
    config = comparison_config()
    assert (config.n_iterations, config.n_best_checkpoints, config.learning_rate) == (
        5000,
        10,
        0.1,
    )
    frozen = frozen_model_evaluation.parse_args([])
    assert frozen.repeats == 20
    assert frozen.sample_sizes == [5000, 50000, 200000]
    stability = training_stability.parse_args([])
    assert stability.learning_rates == [0.1, 0.03, 0.01, 0.003]
    assert stability.seeds == 5
    efficiency = computational_efficiency.parse_args([])
    assert efficiency.budgets == [500, 1000, 2500, 5000]
    assert (
        efficiency.seeds,
        efficiency.pricing_repeats,
        efficiency.evaluation_paths,
    ) == (5, 3, 200000)
    short = short_budget_comparison.parse_args([])
    assert short.budgets_seconds == [2.0, 5.0, 10.0, 20.0, 30.0, 60.0]
    assert (short.seeds, short.safety_factor, short.diagnostic_paths) == (
        20,
        1.3,
        20000,
    )


def test_launcher_runs_each_thesis_study_in_its_own_process(tmp_path, monkeypatch):
    calls = []

    def run(command, check):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", run)
    output = tmp_path / "suite"
    assert cli.main(["all", "--smoke", "--output-dir", str(output)]) == 0
    assert len(calls) == 5
    for experiment, command in zip(cli.THESIS_EXPERIMENTS, calls):
        assert command[1:3] == ["-m", f"dnn.experiments.{experiment.module}"]
        assert "--smoke" in command
        assert command[command.index("--output-dir") + 1] == str(
            output / experiment.name
        )
    manifest = json.loads((output / "manifest.json").read_text())
    assert all(record["status"] == "completed" for record in manifest["experiments"])


def test_launcher_stops_and_records_failure(tmp_path, monkeypatch):
    calls = []

    def run(command, check):
        calls.append(command)
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(cli.subprocess, "run", run)
    output = tmp_path / "suite"
    assert cli.main(["all", "--smoke", "--output-dir", str(output)]) == 2
    assert len(calls) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["experiments"][0]["status"] == "failed"


def test_existing_results_cannot_be_overwritten(tmp_path):
    with pytest.raises(FileExistsError):
        create_output_dir("study_", tmp_path)


def test_frozen_model_can_be_reloaded_without_training(
    tmp_path, monkeypatch, isolated_torch
):
    module = frozen_model_evaluation
    monkeypatch.setattr(module, "plot_results", lambda *args: None)
    original = tmp_path / "trained"
    module.main(["--smoke", "--output-dir", str(original)])

    def forbid_training(*args, **kwargs):
        pytest.fail("Loading saved final weights must not train again.")

    monkeypatch.setattr(
        module.BackwardDeepNeuralNetworkSolver, "solve", forbid_training
    )
    reloaded = tmp_path / "reloaded"
    module.main(
        [
            "--result",
            str(original / "training_result.json"),
            "--weights",
            str(original / "backward_final.pt"),
            "--repeats",
            "3",
            "--sample-sizes",
            "64",
            "256",
            "1024",
            "--evaluation-batch-size",
            "128",
            "--output-dir",
            str(reloaded),
        ]
    )
    assert (original / "evaluations.csv").read_bytes() == (
        reloaded / "evaluations.csv"
    ).read_bytes()


def test_launcher_without_selection_only_shows_help(monkeypatch, capsys):
    def forbid_launch(*args, **kwargs):
        pytest.fail("Help must not start any experiment.")

    monkeypatch.setattr(cli.subprocess, "run", forbid_launch)
    assert cli.main([]) == 0
    assert "all --smoke" in capsys.readouterr().out


def test_short_budget_failure_and_deadline_denominators():
    from dnn.experiments.reports.short_budget_comparison import summarise

    accurate = {
        "method": "backward",
        "budget_seconds": 2.0,
        "status": "completed",
        "within_budget": True,
        "price": 7.0,
        "signed_error": 0.01,
        "relative_error_pct": 0.1,
        "uncertainty_adjusted_error_pct": 0.2,
    }
    late = {**accurate, "within_budget": False}
    failed = {**accurate, "status": "numerical_failure", "within_budget": False}
    summary = summarise([accurate, late, failed], [2.0], [1.0])[0]
    assert summary["relative_rmse_pct"] == pytest.approx(0.1)
    assert summary["success_1pct"] == 1
    assert summary["success_rate_1pct"] == pytest.approx(1 / 3)
    assert summary["deadline_misses"] == 1
    assert summary["numerical_failures"] == 1
