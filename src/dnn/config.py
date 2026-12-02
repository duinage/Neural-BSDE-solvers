from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

from torch import Tensor

from dnn.market import AssetParameter, asset_parameter, validate_correlation


@dataclass
class Config:
    d: int
    x0: AssetParameter
    strike: float
    time_to_maturity: float
    r: float
    q: AssetParameter
    sigma: AssetParameter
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


    correlation: float = 0.0

    def __post_init__(self) -> None:
        validate_correlation(self.d, self.correlation)
        self.x0 = asset_parameter(self.x0, self.d, "x0")
        self.q = asset_parameter(self.q, self.d, "q")
        self.sigma = asset_parameter(self.sigma, self.d, "sigma")

        if self.validation_interval <= 0:
            raise ValueError("validation_interval must be positive.")

        available = self.n_iterations // self.validation_interval
        if not 1 <= self.n_best_checkpoints <= available:
            raise ValueError(
                f"Requested {self.n_best_checkpoints} checkpoints, "
                f"but the configuration produces {available}."
            )

    def terminal_payoff(self, terminal_assets: Tensor) -> Tensor:
        """Evaluate one scalar claim per simulated path."""
        payoff = self.payoff_function(terminal_assets, self.strike)
        if payoff.shape != (terminal_assets.shape[0], 1):
            raise ValueError("payoff_function must return shape (batch_size, 1).")
        return payoff

    @property
    def dt(self) -> float:
        return self.time_to_maturity / self.n_time_steps