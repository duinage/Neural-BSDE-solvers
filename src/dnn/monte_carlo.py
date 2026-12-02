"""Memory-bounded plain Monte Carlo benchmarks for a European call."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from dnn.payoffs import euro_call_payoff

from dnn.market import correlated_normals
from dnn.config import Config
from dnn.evaluation import PriceEstimate


@dataclass
class Moments:
    """Merge sample moments without storing all observations."""

    count: int = 0
    mean: float = 0.
    m2: float = 0.

    def update(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if not values.size or not np.isfinite(values).all():
            raise FloatingPointError("Empty or non-finite Monte Carlo batch")
        size = values.size
        batch_mean = float(values.mean())
        delta = batch_mean - self.mean
        total = self.count + size
        self.m2 += float(np.sum((values - batch_mean) ** 2)) + delta**2 * self.count * size / total
        self.mean += delta * size / total
        self.count = total

    @property
    def variance(self):
        if self.count < 2:
            raise ValueError("Sample variance needs at least two observations")
        return max(0., self.m2 / (self.count - 1))

    @property
    def standard_error(self):
        return math.sqrt(self.variance / self.count)


def discounted_call_samples(config: Config, *, n_paths, seed, exact=False):
    """Generate terminal payoffs only; neither baseline uses neural controls.

    Euler uses the solvers' discrete discount (1+r*dt)^(-N). Exact GBM
    uses exp(-r*T). Both use float64; Euler has the same discrete law as
    sample_paths, without storing intermediate asset values or torch tensors.
    """
    if n_paths < 1 or seed < 0:
        raise ValueError("Need positive path count and nonnegative seed")
    rng = np.random.default_rng(seed)
    spot, yields, vol = map(np.asarray, (config.x0, config.q, config.sigma))
    if exact:
        normal = correlated_normals(rng, (n_paths, config.d), config.correlation)
        terminal = spot * np.exp(
            (config.r - yields - .5 * vol**2) * config.time_to_maturity
            + vol * math.sqrt(config.time_to_maturity) * normal
        )
        discount = math.exp(-config.r * config.time_to_maturity)
    else:
        increments = correlated_normals(rng, (n_paths, config.n_time_steps, config.d), config.correlation)
        factors = 1. + (config.r - yields) * config.dt + vol * math.sqrt(config.dt) * increments
        terminal = spot * np.prod(factors, axis=1)
        discount = (1. + config.r * config.dt) ** (-config.n_time_steps)
    if config.d == 1 and config.payoff_function is euro_call_payoff:
        return discount * np.maximum(terminal[:, 0] - config.strike, 0.)
    with torch.no_grad():
        payoff = config.terminal_payoff(torch.from_numpy(terminal))
    return discount * payoff[:, 0].numpy()


def evaluate_plain_mc(config, *, n_paths, seed, batch_size=10000, exact=False):
    """Use a fixed path count, chosen independently of the generated prices."""
    if n_paths < 2 or batch_size < 1 or seed < 0:
        raise ValueError("Need at least two paths, positive batch size and nonnegative seed")
    moments = Moments()
    next_seed = seed
    while moments.count < n_paths:
        size = min(batch_size, n_paths - moments.count)
        moments.update(discounted_call_samples(config, n_paths=size, seed=next_seed, exact=exact))
        next_seed += 1
    return PriceEstimate(
        moments.mean, moments.count, math.sqrt(moments.variance),
        moments.standard_error, seed, next_seed - 1,
    )
