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
        self._sub_nets = nn.ModuleList(
            [MLP(config.d) for _ in range(config.n_time_steps - 1)]
        )
        # all paths start at the same fixed x0, so they should use the same z0
        self._z0 = nn.Parameter(
            torch.empty(1, config.d).uniform_(*config.z0_init_range)
        )


    def __getitem__(self, key: int) -> nn.Module:
        return self._sub_nets[key]

    def forward(self, X: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class BackwardNeuralNetwork(NeuralNetwork):
    def forward(self, X: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
        # terminal condition
        g = self.cfg.payoff_function
        y: torch.Tensor = g(X[:,-1,:], self.cfg.strike)

        denominator = 1 + self.cfg.r * self.cfg.dt
        for i in range(self.cfg.n_time_steps - 1, -1, -1):
            x_i = X[:,i,:]
            z_i = self._z0.expand_as(x_i) if i == 0 else self._sub_nets[i - 1](x_i)
            Z_i = self.cfg.sigma * x_i * z_i
            y = (y - Z_i * dW[:,i,:]) / denominator

        return y


class ForwardNeuralNetwork(NeuralNetwork):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        # it is worth to mention that y0 as trainable parameter at low n_iterations output high error results
        self.y0 = nn.Parameter(
            torch.empty(1, config.d).uniform_(*config.y0_init_range)
        )

    def forward(self, X: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
        y = self.y0

        coef = 1 + self.cfg.r * self.cfg.dt
        for i in range(self.cfg.n_time_steps):
            x_i = X[:,i,:]
            z_i = self._z0.expand_as(x_i) if i == 0 else self._sub_nets[i - 1](x_i)
            Z_i = self.cfg.sigma * x_i * z_i
            y =  coef * y + Z_i * dW[:,i,:]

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
