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
    n_iterations: int = 1_000 # number of epochs for the NN
    validation_interval: int = 100
    n_best_checkpoints: int = 5
    learning_rate: float = 0.01 # learning rate for optimizer
    random_seed: int = 2026
    display_log: bool = False

    y0_init_range: tuple[float, float] = (0.0, 10.0)
    z0_init_range: tuple[float, float] = (0.0, 1.0)


    def __post_init__(self) -> None:
        if self.d != 1:
            raise ValueError(
                f"Only d=1 is currently supported; received d={self.d}."
            )

        if self.validation_interval <= 0:
            raise ValueError("validation_interval must be positive.")

        available = self.n_iterations // self.validation_interval
        if not 1 <= self.n_best_checkpoints <= available:
            raise ValueError(
                f"Requested {self.n_best_checkpoints} checkpoints, "
                f"but the configuration produces {available}."
            )

    @property
    def dt(self) -> float:
        return self.time_to_maturity / self.n_time_steps