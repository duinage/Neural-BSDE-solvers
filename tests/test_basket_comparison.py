from dataclasses import replace

import numpy as np
import pytest
import torch

from dnn.experiments.basket_comparison import basket_config
from dnn.monte_carlo import discounted_call_samples
from dnn.simulation import sample_paths
from dnn.solver import ForwardDeepNeuralNetworkSolver


def test_separate_assets_share_correlated_shocks_with_mc():
    cfg = basket_config(5)
    X, dw = sample_paths(cfg.x0, cfg.r, cfg.q, cfg.sigma, 1., 2, 10000, 13,
                         d=5, correlation=cfg.correlation)
    rho = np.corrcoef(dw[:, 0].numpy().T)
    np.testing.assert_allclose(rho[np.triu_indices(5, 1)], .3, atol=.035)
    expected = X[:, 0] * (1 + (cfg.r - torch.tensor(cfg.q)) / 2 + torch.tensor(cfg.sigma) * dw[:, 0])
    torch.testing.assert_close(X[:, 1], expected)
    payoff = cfg.terminal_payoff(X[:, -1])[:, 0] / (1 + cfg.r / 2)**2
    mc = discounted_call_samples(replace(cfg, n_time_steps=2), n_paths=10000, seed=13)
    np.testing.assert_allclose(mc, payoff.numpy(), atol=4e-5)


def test_forward_runs_on_basket_market():
    cfg = replace(basket_config(50), n_time_steps=2, n_iterations=2, batch_size=8,
                  n_best_checkpoints=1, validation_interval=1)
    assert cfg.strike == 150
    assert np.isfinite(ForwardDeepNeuralNetworkSolver(cfg).solve().price)


def test_invalid_market_settings():
    cfg = basket_config(10)
    with pytest.raises(ValueError, match="length 10"):
        replace(cfg, sigma=[.2, .3])
    with pytest.raises(ValueError, match="correlation"):
        replace(cfg, correlation=-.5)


def test_basket_report_compares_the_same_five_seeds(tmp_path, monkeypatch):
    import csv
    from statistics import median, stdev
    import sys

    from dnn.experiments import basket_comparison

    output = tmp_path / "basket"
    monkeypatch.setattr(sys, "argv", ["basket-comparison", "--stocks", "5", "--smoke", "--output-dir", str(output)])
    threads = torch.get_num_threads()
    try:
        basket_comparison.main()
    finally:
        torch.set_num_threads(threads)
    with (output / "prices.csv").open() as stream:
        summary, = csv.DictReader(stream)
    with (output / "runs.csv").open() as stream:
        runs = list(csv.DictReader(stream))

    assert len(runs) == 10
    seeds = {row["seed"] for row in runs}
    assert len(seeds) == 5
    mc = float(summary["mc_price"])
    for method in ("forward", "backward"):
        group = [row for row in runs if row["method"] == method]
        assert {row["seed"] for row in group} == seeds
        prices = [float(row["price"]) for row in group]
        errors = [100 * abs(price - mc) / mc for price in prices]
        assert float(summary[f"{method}_price"]) == median(prices)
        assert float(summary[f"{method}_price_sd"]) == pytest.approx(stdev(prices))
        assert float(summary[f"{method}_median_are_pct"]) == pytest.approx(median(errors))
    assert (output / "basket_comparison.pdf").is_file()
