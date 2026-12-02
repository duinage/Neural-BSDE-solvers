from __future__ import annotations

import torch
import torch.nn as nn

from dnn.config import Config


class NeuralNetwork(nn.Module):
    """
    Neural Network out of N-1 MLP sub-networks.
    """
    def __init__(self, config: Config, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.cfg = config
        self.volatility: torch.Tensor
        self.register_buffer("volatility", torch.tensor(config.sigma, dtype=torch.float32), persistent=False)
        self._sub_nets = nn.ModuleList(
            [MLP(config.d) for _ in range(config.n_time_steps - 1)]
        )
        # all paths start at the same fixed x0, so they should use the same z0
        self._z0 = nn.Parameter(
            torch.empty(1, config.d).uniform_(*config.z0_init_range)
        )


    def __getitem__(self, key: int) -> nn.Module:
        return self._sub_nets[key]

    def _hedge_increment(self, i: int, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        delta = self._z0.expand_as(x) if i == 0 else self._sub_nets[i - 1](x)
        return (self.volatility * x * delta * dw).sum(dim=-1, keepdim=True)

    def forward(self, X: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class BackwardNeuralNetwork(NeuralNetwork):
    def forward(self, X: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
        # terminal condition
        y = self.cfg.terminal_payoff(X[:, -1, :])

        denominator = 1 + self.cfg.r * self.cfg.dt
        for i in range(self.cfg.n_time_steps - 1, -1, -1):
            hedge = self._hedge_increment(i, X[:, i, :], dW[:, i, :])
            y = (y - hedge) / denominator

        return y


class ForwardNeuralNetwork(NeuralNetwork):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        # it is worth to mention that y0 as trainable parameter at low n_iterations output high error results
        self.y0 = nn.Parameter(
            torch.empty(1, 1).uniform_(*config.y0_init_range)
        )

    def forward(self, X: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
        y = self.y0

        coef = 1 + self.cfg.r * self.cfg.dt
        for i in range(self.cfg.n_time_steps):
            hedge = self._hedge_increment(i, X[:, i, :], dW[:, i, :])
            y = coef * y + hedge

        return y


class MLP(nn.Module):
    """
    The Multi-Layer Perceptron (MLP).

    Model architecture:
        - d-dim input layer
        - d+10-dim hidden layer
        - d+10-dim hidden layer
        - d-dim output layer
    """
    def __init__(self, d: int) -> None:
        """
        Parameters:
            d: the number of underlying entities (assets).
        """
        super().__init__()
        self._seq = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d, d+10),
            nn.ReLU(),
            nn.Linear(d+10, d+10),
            nn.ReLU(),
            nn.Linear(d+10, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._seq(x)
