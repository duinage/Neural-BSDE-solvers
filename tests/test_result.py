from dataclasses import FrozenInstanceError, replace
import json

import pytest

from dnn.config import Config
from dnn.payoffs import euro_call_payoff
from dnn.result import Result, ValidationRecord


@pytest.fixture
def result():
    config = Config(
        d=1, x0=100.0, strike=100.0, time_to_maturity=1.0,
        r=0.03, q=0.02, sigma=0.2, n_time_steps=4,
        batch_size=32, payoff_function=euro_call_payoff,
        n_iterations=2, validation_interval=1, n_best_checkpoints=1,
    )
    return Result(
        solver_name="ForwardDeepNeuralNetworkSolver",
        config=config,
        price=8.0,
        elapsed_seconds=0.5,
        history=(
            ValidationRecord(1, 0.2, 5.0, 4.0, 7.0),
            ValidationRecord(2, 0.4, 3.0, 2.0, 8.0),
        ),
        selected_steps=(2,),
        reference_price=10.0,
    )


@pytest.mark.parametrize("reference, absolute, relative", [
    (10.0, 2.0, 0.2),
    (8.0, 0.0, 0.0),
    (0.0, 8.0, None),
    (-10.0, 18.0, 1.8),
    (None, None, None),
])
def test_errors_handle_missing_and_zero_references(result, reference, absolute, relative):
    result = replace(result, reference_price=reference)

    assert result.absolute_error == absolute
    assert result.relative_error == relative


def test_save_preserves_config_metrics_and_checkpoint_history(result, tmp_path):
    path = tmp_path / "run" / "forward.json"

    result.save(path)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved["solver_name"] == result.solver_name
    assert saved["price"] == 8.0
    assert saved["elapsed_seconds"] == 0.5
    assert saved["reference_price"] == 10.0
    assert saved["absolute_error"] == 2.0
    assert saved["relative_error"] == 0.2
    assert saved["config"]["random_seed"] == result.config.random_seed
    assert saved["config"]["payoff_function"] == "dnn.payoffs.euro_call_payoff"
    assert saved["config"]["y0_init_range"] == [0.0, 10.0]
    assert saved["selected_steps"] == [2]
    assert saved["history"] == [
        {"step": 1, "elapsed_seconds": 0.2, "training_loss": 5.0,
         "validation_loss": 4.0, "price": 7.0},
        {"step": 2, "elapsed_seconds": 0.4, "training_loss": 3.0,
         "validation_loss": 2.0, "price": 8.0},
    ]
    assert result.config.payoff_function is euro_call_payoff


def test_checkpoint_records_cannot_be_modified(result):
    with pytest.raises(FrozenInstanceError):
        result.history[0].price = 100.0


def test_nonfinite_metrics_do_not_overwrite_saved_result(result, tmp_path):
    path = tmp_path / "result.json"
    result.save(path)
    original = path.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        replace(result, price=float("nan")).save(path)

    assert path.read_text(encoding="utf-8") == original
