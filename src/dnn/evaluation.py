"""Independent, memory-bounded pricing of a trained backward network."""

from dataclasses import dataclass
import math

import torch

from dnn.nn import BackwardNeuralNetwork
from dnn.simulation import sample_paths


@dataclass(frozen=True)
class PriceEstimate:
    """One Monte Carlo price, conditional on fixed network parameters."""

    price: float
    n_paths: int
    path_std: float
    standard_error: float
    first_seed: int
    last_seed: int


def evaluate_backward_model(model, *, n_paths, seed, batch_size=5000):
    """Price independent paths, combining batch moments in float64.

    Consecutive seeds identify batches. Reserve the entire returned seed
    range when constructing other independent samples. Model mode is restored.
    """
    if not isinstance(model, BackwardNeuralNetwork):
        raise TypeError("Expected a backward network")
    if n_paths < 2 or batch_size < 1 or seed < 0:
        raise ValueError("Need at least two paths, a positive batch size and a nonnegative seed")
    cfg = model.cfg
    was_training = model.training
    count, mean, m2, next_seed = 0, 0., 0., seed
    model.eval()
    try:
        with torch.no_grad():
            while count < n_paths:
                size = min(batch_size, n_paths - count)
                X, dW = sample_paths(
                    correlation=cfg.correlation,
                    d=cfg.d, x0=cfg.x0, r=cfg.r, q=cfg.q, sigma=cfg.sigma,
                    t2maturity=cfg.time_to_maturity, n_tsteps=cfg.n_time_steps,
                    batch_size=size, random_seed=next_seed,
                )
                values = model(X, dW).reshape(-1).double()
                if values.numel() != size or not torch.isfinite(values).all().item():
                    raise FloatingPointError("Invalid pathwise backward prices")
                batch_mean = values.mean().item()
                batch_m2 = ((values - batch_mean) ** 2).sum().item()
                delta = batch_mean - mean
                total = count + size
                m2 += batch_m2 + delta ** 2 * count * size / total
                mean += delta * size / total
                count = total
                next_seed += 1
    finally:
        model.train(was_training)
    std = math.sqrt(m2 / (count - 1))
    return PriceEstimate(mean, count, std, std / math.sqrt(count), seed, next_seed - 1)
