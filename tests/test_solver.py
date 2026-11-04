from dataclasses import replace
import math

import pytest
import torch
from torch import nn

import dnn.solver as solver_module
from dnn.payoffs import euro_call_payoff
from dnn.simulation import sample_paths
from dnn.solver import Config, BackwardNeuralNetwork, BackwardDeepNeuralNetworkSolver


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
        n_iterations=3, random_seed=2026,
    )


def sample(config):
    return sample_paths(
        x0=config.x0, r=config.r, q=config.q, sigma=config.sigma,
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


def test_backward_variance_loss_reaches_all_subnetworks_and_initial_delta(config):
    model = BackwardNeuralNetwork(config)
    # Keep hidden ReLUs active so this checks connectivity, not random activation.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.01)
    paths, increments = sample(config)

    initial_values = model(paths, increments)
    loss = ((initial_values - initial_values.mean()) ** 2).mean()
    loss.backward()

    assert torch.isfinite(loss) and loss.item() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert model._z0.grad.abs().sum().item() > 0
    for subnet in model._sub_nets:
        assert sum(p.grad.abs().sum().item() for p in subnet.parameters()) > 0


def test_backward_training_updates_registered_subnetworks_and_initial_delta(config):
    torch.manual_seed(config.random_seed)
    initial = BackwardNeuralNetwork(config)

    trained = BackwardDeepNeuralNetworkSolver(config)._train_model()

    assert not torch.equal(initial._z0, trained._z0)
    for before, after in zip(initial._sub_nets, trained._sub_nets):
        assert any(
            not torch.equal(a, b)
            for a, b in zip(before.parameters(), after.parameters())
        )
    assert all(torch.isfinite(p).all() for p in trained.parameters())


def test_backward_evaluation_uses_new_samples_and_disables_gradients(config, monkeypatch):
    sampled_increments = []
    evaluation_calls = []

    def record_sample(**kwargs):
        paths, increments = sample_paths(**kwargs)
        sampled_increments.append(increments.clone())
        return paths, increments

    monkeypatch.setattr(solver_module, "sample_paths", record_sample)
    solver = BackwardDeepNeuralNetworkSolver(config)
    model = solver._train_model()
    before = {name: value.clone() for name, value in model.state_dict().items()}

    def record_evaluation(module, inputs, output):
        evaluation_calls.append((module.training, torch.is_grad_enabled(), output))

    handle = model.register_forward_hook(record_evaluation)
    try:
        price = solver._eval_model(model)
    finally:
        handle.remove()

    assert len(sampled_increments) == config.n_iterations + 1
    for i, increments in enumerate(sampled_increments):
        assert all(not torch.equal(increments, earlier)
                   for earlier in sampled_increments[:i])
    assert len(evaluation_calls) == 1
    training, grad_enabled, values = evaluation_calls[0]
    assert not training and not grad_enabled and not values.requires_grad
    assert isinstance(price, float) and math.isfinite(price)
    assert price == values.mean().item()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_backward_solve_is_reproducible_for_same_seed(config):
    first = BackwardDeepNeuralNetworkSolver(config).solve()
    second = BackwardDeepNeuralNetworkSolver(config).solve()

    assert isinstance(first, float) and math.isfinite(first)
    assert first == second
