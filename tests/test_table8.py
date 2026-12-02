from dataclasses import replace

import numpy as np
import pytest
import torch

from dnn.experiments.table8 import table8_config
from dnn.monte_carlo import discounted_call_samples
from dnn.simulation import sample_paths
from dnn.solver import ForwardDeepNeuralNetworkSolver


def test_separate_assets_share_correlated_shocks_with_mc():
    cfg = table8_config(5)
    X, dw = sample_paths(cfg.x0, cfg.r, cfg.q, cfg.sigma, 1., 2, 10000, 13,
                         d=5, correlation=cfg.correlation)
    rho = np.corrcoef(dw[:, 0].numpy().T)
    np.testing.assert_allclose(rho[np.triu_indices(5, 1)], .3, atol=.035)
    expected = X[:, 0] * (1 + (cfg.r - torch.tensor(cfg.q)) / 2 + torch.tensor(cfg.sigma) * dw[:, 0])
    torch.testing.assert_close(X[:, 1], expected)
    payoff = cfg.terminal_payoff(X[:, -1])[:, 0] / (1 + cfg.r / 2)**2
    mc = discounted_call_samples(replace(cfg, n_time_steps=2), n_paths=10000, seed=13)
    np.testing.assert_allclose(mc, payoff.numpy(), atol=4e-5)


def test_forward_runs_on_table8_market():
    cfg = replace(table8_config(50), n_time_steps=2, n_iterations=2, batch_size=8,
                  n_best_checkpoints=1, validation_interval=1)
    assert cfg.strike == 150
    assert np.isfinite(ForwardDeepNeuralNetworkSolver(cfg).solve().price)


def test_invalid_market_settings():
    cfg = table8_config(10)
    with pytest.raises(ValueError, match="length 10"):
        replace(cfg, sigma=[.2, .3])
    with pytest.raises(ValueError, match="correlation"):
        replace(cfg, correlation=-.5)
