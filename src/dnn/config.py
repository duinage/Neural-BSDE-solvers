from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

from torch import Tensor


@dataclass
class Config:
    d: int
    x0: float
    strike: float
    time_to_maturity: float
    r: float
    q: float
    sigma: float
    n_time_steps: int
    batch_size: int
    payoff_function: Callable[[Tensor, float], Tensor]
    n_iterations: int = 500 # number of epochs for the NN
    learning_rate: float = 0.01 # learning rate for optimizer
    random_seed: int = 2026
    display_log: bool = False

    y0_init_range: tuple[float, float] = (0.0, 10.0)
    z0_init_range: tuple[float, float] = (0.0, 1.0)

    validation_interval: int = 100
    validation_batch_size: int = 5_000
    n_best_checkpoints: int = 10

    def __post_init__(self) -> None:
        if self.d != 1:
            raise ValueError(
                f"Only d=1 is currently supported; received d={self.d}."
            )

    @property
    def dt(self) -> float:
        return self.time_to_maturity / self.n_time_steps