from dataclasses import replace
import math

import pytest
import torch
from torch import nn

import dnn.solver as solver_module
from dnn.config import Config
from dnn.nn import BackwardNeuralNetwork, ForwardNeuralNetwork
from dnn.payoffs import euro_call_payoff
from dnn.result import Result
from dnn.simulation import sample_paths
from dnn.solver import (
    BackwardDeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
)


@pytest.fixture(autouse=True)
def preserve_torch_rng():
    with torch.random.fork_rng(devices=[]):
        yield


@pytest.fixture
def config():
    return Config(
        d=1, x0=100.0, strike=100.0, time_to_maturity=1.0,
        r=0.03, q=0.02, sigma=0.2, n_time_steps=4,
        batch_size=32, payoff_function=euro_call_payoff,
        n_iterations=3, validation_interval=1, n_best_checkpoints=2,
        random_seed=2026,
    )


def sample(config):
    return sample_paths(
        d=config.d, x0=config.x0, r=config.r, q=config.q, sigma=config.sigma,
        t2maturity=config.time_to_maturity, n_tsteps=config.n_time_steps,
        batch_size=config.batch_size, random_seed=config.random_seed,
    )


@pytest.mark.parametrize("n_steps", [1, 4])
def test_backward_network_matches_deterministic_discounted_payoff(config, n_steps):
    config = replace(config, sigma=0.0, r=0.1, q=0.0, n_time_steps=n_steps)
    paths, increments = sample(config)
    model = BackwardNeuralNetwork(config)

    actual = model(paths, increments)

    # Closed-form solution of the discrete, zero-volatility problem.
    terminal_price = config.x0 * (1 + config.r * config.dt) ** n_steps
    expected_price = (terminal_price - config.strike) / (
        (1 + config.r * config.dt) ** n_steps
    )
    assert actual.shape == (config.batch_size, 1)
    torch.testing.assert_close(actual, torch.full_like(actual, expected_price))


def test_backward_network_uses_initial_and_intermediate_hedges(config):
    config = replace(config, n_time_steps=2, r=0.1, batch_size=2)
    model = BackwardNeuralNetwork(config)
    # Prescribe known deltas to test the recursion independently of learning.
    constant_delta = nn.Linear(1, 1)
    with torch.no_grad():
        constant_delta.weight.zero_()
        constant_delta.bias.fill_(0.5)
        model._z0.fill_(0.25)
    model._sub_nets = nn.ModuleList([constant_delta])
    paths = torch.tensor([[[100.0], [110.0], [120.0]],
                          [[100.0], [90.0], [80.0]]])
    increments = torch.tensor([[[0.1], [0.2]], [[-0.1], [-0.2]]])

    actual = model(paths, increments)

    # Path 1: payoff 20, last hedge 2.2, initial hedge 0.5.
    # Path 2: payoff 0, last hedge -1.8, initial hedge -0.5.
    expected = torch.tensor([[(17.8 / 1.05 - 0.5) / 1.05],
                             [(1.8 / 1.05 + 0.5) / 1.05]])
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("solver_class", [
    BackwardDeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
])
def test_loss_reaches_all_subnetworks_and_initial_parameters(config, solver_class):
    solver = solver_class(config)
    model = solver.nn_model_class(config)
    # Keep hidden ReLUs active so this checks connectivity, not random activation.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.01)
    paths, increments = sample(config)

    values = model(paths, increments)
    loss = solver.loss_fn(values, paths)
    loss.backward()

    assert torch.isfinite(loss) and loss.item() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    z0_grad = model._z0.grad
    assert z0_grad is not None and z0_grad.abs().sum().item() > 0
    if isinstance(model, ForwardNeuralNetwork):
        y0_grad = model.y0.grad
        assert y0_grad is not None and y0_grad.abs().sum().item() > 0
    for subnet in model._sub_nets:
        gradient_magnitude = 0.0
        for parameter in subnet.parameters():
            gradient = parameter.grad
            assert gradient is not None
            gradient_magnitude += gradient.abs().sum().item()
        assert gradient_magnitude > 0


@pytest.mark.parametrize("solver_class", [
    BackwardDeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
])
def test_training_updates_subnetworks_and_initial_parameters(config, solver_class):
    solver = solver_class(config)
    torch.manual_seed(config.random_seed)
    initial = solver.nn_model_class(config)

    trained = solver._train_model()

    assert not torch.equal(initial._z0, trained._z0)
    if isinstance(initial, ForwardNeuralNetwork):
        assert not torch.equal(initial.y0, trained.y0)
    for before, after in zip(initial._sub_nets, trained._sub_nets):
        assert any(
            not torch.equal(a, b)
            for a, b in zip(before.parameters(), after.parameters())
        )
    assert all(torch.isfinite(p).all() for p in trained.parameters())


@pytest.mark.parametrize("solver_class", [
    BackwardDeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
])
def test_validation_uses_independent_samples_without_updates(
    config, monkeypatch, solver_class
):
    sampled_increments = []
    evaluation_calls = []

    def record_sample(**kwargs):
        paths, increments = sample_paths(**kwargs)
        sampled_increments.append(increments.clone())
        return paths, increments

    monkeypatch.setattr(solver_module, "sample_paths", record_sample)
    solver = solver_class(config)
    model = solver._train_model()
    before = {name: value.clone() for name, value in model.state_dict().items()}

    def record_evaluation(module, inputs, output):
        evaluation_calls.append((module.training, torch.is_grad_enabled(), output))

    handle = model.register_forward_hook(record_evaluation)
    try:
        validation_loss, price = solver._validate(
            model, solver._X_valid, solver._dW_valid
        )
    finally:
        handle.remove()

    assert len(sampled_increments) == config.n_iterations + 1
    # Validation is sampled once, before all training batches.
    torch.testing.assert_close(solver._dW_valid, sampled_increments[0])
    for i, increments in enumerate(sampled_increments):
        assert all(not torch.equal(increments, earlier)
                   for earlier in sampled_increments[:i])
    assert len(evaluation_calls) == 1
    training, grad_enabled, values = evaluation_calls[0]
    assert not training and not grad_enabled and not values.requires_grad
    assert isinstance(price, float) and math.isfinite(price)
    expected_price = (
        model.y0.item()
        if isinstance(model, ForwardNeuralNetwork)
        else values.mean().item()
    )
    assert price == expected_price
    assert validation_loss == pytest.approx(
        solver.loss_fn(values, solver._X_valid).item()
    )
    assert model.training  # Training resumes after validation.
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("solver_class", [
    BackwardDeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
])
def test_solve_is_reproducible_for_same_seed(config, solver_class):
    first = solver_class(config).solve()
    second = solver_class(config).solve()

    assert isinstance(first, Result) and math.isfinite(first.price)
    assert first.price == second.price
    assert first.selected_steps == second.selected_steps
    # Wall-clock times differ even when the numerical experiment is identical.
    assert [replace(record, elapsed_seconds=0) for record in first.history] == [
        replace(record, elapsed_seconds=0) for record in second.history
    ]


@pytest.mark.parametrize("n_steps", [1, 4])
def test_forward_network_accumulates_interest_without_volatility(config, n_steps):
    config = replace(config, sigma=0.0, r=0.1, n_time_steps=n_steps)
    model = ForwardNeuralNetwork(config)
    with torch.no_grad():
        model.y0.fill_(7.0)
    paths, increments = sample(config)

    actual = model(paths, increments)

    expected_terminal_value = 7.0 * (1 + config.r * config.dt) ** n_steps
    assert actual.shape == (config.batch_size, 1)
    torch.testing.assert_close(
        actual, torch.full_like(actual, expected_terminal_value)
    )


def test_forward_network_uses_initial_and_intermediate_hedges(config):
    config = replace(config, n_time_steps=2, r=0.1, batch_size=2)
    model = ForwardNeuralNetwork(config)
    constant_delta = nn.Linear(1, 1)
    with torch.no_grad():
        model.y0.fill_(10.0)
        model._z0.fill_(0.25)
        constant_delta.weight.zero_()
        constant_delta.bias.fill_(0.5)
    model._sub_nets = nn.ModuleList([constant_delta])
    paths = torch.tensor([[[100.0], [110.0], [120.0]],
                          [[100.0], [90.0], [80.0]]])
    increments = torch.tensor([[[0.1], [0.2]], [[-0.1], [-0.2]]])

    actual = model(paths, increments)

    # First step: 11 and 10; second step: 11*1.05+2.2 and 10*1.05-1.8.
    torch.testing.assert_close(actual, torch.tensor([[13.75], [8.7]]))


def test_forward_loss_uses_terminal_payoff_and_configured_strike(config):
    solver = ForwardDeepNeuralNetworkSolver(replace(config, strike=80.0))
    paths = torch.tensor([[[100.0], [70.0]], [[100.0], [100.0]]])
    terminal_values = torch.tensor([[3.0], [16.0]])

    loss = solver.loss_fn(terminal_values, paths)

    # Payoffs are 0 and 20, so the squared residuals are 9 and 16.
    assert loss.ndim == 0
    assert loss.item() == pytest.approx(12.5)


def test_backward_loss_is_population_variance_and_shift_invariant(config):
    solver = BackwardDeepNeuralNetworkSolver(config)
    paths, _ = sample(config)
    initial_values = torch.tensor([[1.0], [3.0]])

    assert solver.loss_fn(initial_values, paths).item() == pytest.approx(1.0)
    assert solver.loss_fn(initial_values + 10.0, paths).item() == pytest.approx(1.0)


def test_forward_validation_returns_trained_initial_price(config):
    solver = ForwardDeepNeuralNetworkSolver(config)
    model = ForwardNeuralNetwork(config)
    with torch.no_grad():
        model.y0.fill_(7.25)
    before = {name: value.clone() for name, value in model.state_dict().items()}

    paths, increments = sample(config)
    validation_loss, price = solver._validate(model, paths, increments)

    assert isinstance(price, float)
    assert price == 7.25
    assert math.isfinite(validation_loss)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("solver_class", [
    BackwardDeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
])
def test_solve_averages_best_periodic_checkpoint_prices(
    config, solver_class, monkeypatch
):
    config = replace(
        config, n_iterations=7, validation_interval=2, n_best_checkpoints=2
    )
    solver = solver_class(config)
    observed_batches = []
    # Lowest losses select prices 5 and 11, not the last price or all prices.
    results = iter([(9.0, 900.0), (1.0, 5.0), (4.0, 11.0)])

    def controlled_validation(model, paths, increments):
        observed_batches.append((paths.clone(), increments.clone()))
        return next(results)

    monkeypatch.setattr(solver, "_validate", controlled_validation)

    result = solver.solve(reference_price=10.0)

    assert result.price == 8.0
    assert result.absolute_error == 2.0
    assert result.relative_error == 0.2
    assert result.selected_steps == (4, 6)
    assert result.solver_name == solver_class.__name__
    assert result.config == config
    assert result.config is not config
    assert result.history == tuple(solver.validation_history)
    elapsed = [record.elapsed_seconds for record in result.history]
    assert 0 <= elapsed[0] <= elapsed[1] <= elapsed[2] <= result.elapsed_seconds
    assert all(math.isfinite(record.training_loss) for record in result.history)
    assert isinstance(solver.model, solver.nn_model_class)
    assert [record.step for record in solver.validation_history] == [2, 4, 6]
    assert [record.validation_loss for record in solver.validation_history] == [
        9.0, 1.0, 4.0
    ]
    for paths, increments in observed_batches:
        torch.testing.assert_close(paths, solver._X_valid, rtol=0, atol=0)
        torch.testing.assert_close(increments, solver._dW_valid, rtol=0, atol=0)


@pytest.mark.parametrize("solver_class", [
    BackwardDeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
])
def test_repeated_solve_resets_validation_history(config, solver_class):
    solver = solver_class(config)
    first = solver.solve()
    first_history = first.history

    second = solver.solve()

    assert second.price == first.price
    assert first.history == first_history
    assert first.history is not second.history
    assert [replace(record, elapsed_seconds=0) for record in second.history] == [
        replace(record, elapsed_seconds=0) for record in first_history
    ]
    assert len(solver.validation_history) == 3
    solver.validation_history.clear()
    config.strike = 90.0
    assert len(first.history) == len(second.history) == 3
    assert first.config.strike == second.config.strike == 100.0


@pytest.mark.parametrize("changes, message", [
    ({"validation_interval": 0}, "validation_interval must be positive"),
    ({"validation_interval": -1}, "validation_interval must be positive"),
    ({"n_best_checkpoints": 0}, "Requested 0 checkpoints"),
    ({"n_best_checkpoints": -1}, "Requested -1 checkpoints"),
    ({"n_best_checkpoints": 4}, "configuration produces 3"),
    ({"validation_interval": 100}, "configuration produces 0"),
])
def test_config_rejects_invalid_checkpoint_settings(config, changes, message):
    with pytest.raises(ValueError, match=message):
        replace(config, **changes)


@pytest.mark.parametrize("solver_class", [
    BackwardDeepNeuralNetworkSolver,
    ForwardDeepNeuralNetworkSolver,
])
def test_solver_rejects_invalid_config_type(solver_class):
    with pytest.raises(TypeError, match="config type"):
        solver_class(None)


@pytest.mark.parametrize("solver_class", [
    BackwardDeepNeuralNetworkSolver, ForwardDeepNeuralNetworkSolver,
])
def test_basket_solver(config, solver_class):
    from dnn.evaluation import evaluate_backward_model
    from dnn.payoffs import basket_call_payoff

    cfg = replace(config, d=10, payoff_function=basket_call_payoff)
    solver = solver_class(cfg)
    result = solver.solve()
    assert math.isfinite(result.price)
    assert solver._X_valid.shape == (cfg.batch_size, cfg.n_time_steps + 1, 10)
    assert solver._dW_valid.shape == (cfg.batch_size, cfg.n_time_steps, 10)
    assert solver.model(solver._X_valid, solver._dW_valid).shape == (cfg.batch_size, 1)
    if isinstance(solver.model, BackwardNeuralNetwork):
        estimate = evaluate_backward_model(solver.model, n_paths=9, seed=7, batch_size=4)
        assert math.isfinite(estimate.price)


def test_two_asset_hedge_and_payoff(config):
    from dnn.payoffs import basket_call_payoff

    cfg = replace(config, d=2, n_time_steps=1, r=0., payoff_function=basket_call_payoff)
    paths = torch.tensor([[[100., 100.], [120., 90.]]])
    dw = torch.tensor([[[1., -0.5]]])
    for model in (BackwardNeuralNetwork(cfg), ForwardNeuralNetwork(cfg)):
        with torch.no_grad():
            model._z0.copy_(torch.tensor([[0.25, 0.1]]))
        # Basket payoff = 5. Hedge gain = 0.2 * 100 * (0.25 - 0.05) = 4.
        expected = model.y0 + 4 if isinstance(model, ForwardNeuralNetwork) else torch.tensor([[1.]])
        torch.testing.assert_close(model(paths, dw), expected)
    with pytest.raises(ValueError, match="payoff_function"):
        replace(cfg, payoff_function=euro_call_payoff).terminal_payoff(paths[:, -1, :])


def test_basket_monte_carlo_matches_simulated_discounted_payoffs(config):
    from dnn.monte_carlo import discounted_call_samples
    from dnn.payoffs import basket_call_payoff

    cfg = replace(config, d=3, payoff_function=basket_call_payoff)
    paths, increments = sample(cfg)
    assert not torch.equal(increments[:, :, 0], increments[:, :, 1])
    expected = basket_call_payoff(paths[:, -1, :], cfg.strike)[:, 0]
    expected /= (1 + cfg.r * cfg.dt) ** cfg.n_time_steps
    samples = discounted_call_samples(cfg, n_paths=cfg.batch_size, seed=cfg.random_seed)
    torch.testing.assert_close(torch.from_numpy(samples).float(), expected, atol=2e-5, rtol=1e-5)
