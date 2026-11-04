"""
The solver for BSDE via 'backward DNN' method.

Author: Vadym Tunik
Reference: https://doi.org/10.1080/14697688.2021.1881149
"""
from dataclasses import dataclass
from collections.abc import Callable

import torch
import torch.nn as nn

from bdnn import sample_paths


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
    payoff_function: Callable[[],torch.Tensor]
    n_iterations: int = 500 # number of epochs for the NN
    random_seed: int = 2026

    @property
    def dt(self) -> float:
        return self.time_to_maturity / self.n_time_steps


class BackwardDeepNeuralNetworkSolver(object):
    """
    BDNN method approximate for each time step separete Neural Network
    """

    def __init__(
            self, config: Config, *args, **kwargs
        ) -> None:
        super().__init__(*args, **kwargs)

        if not isinstance(config, Config):
            raise ValueError("Incorrect config type.")
        self.cfg: Config = config

        # self.device = (
        #     torch.accelerator.current_accelerator().type if 
        #     torch.accelerator.is_available() else "cpu"
        # )
        # print(f"Using {self.device} device")

    def solve(self) -> float:
        """
        Solve BSDE backward in time direction, estimating M initial values
        using N-1 neural networks for delta approximation.
        """
        model = self._train_model()
        return self._eval_model(model)

    def _train_model(self):
        torch.manual_seed(self.cfg.random_seed)

        model = NeuralNetwork(self.cfg)
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = lambda y: ((y - y.mean())**2).mean()
        model.train()

        for epoch in range(self.cfg.n_iterations):
            X, dW = sample_paths(
                x0=self.cfg.x0, r=self.cfg.r, q=self.cfg.q, sigma=self.cfg.sigma,
                t2maturity=self.cfg.time_to_maturity, n_tsteps=self.cfg.n_time_steps,
                batch_size=self.cfg.batch_size, random_seed=self.cfg.random_seed + epoch
            )

            optimizer.zero_grad()
            y0: torch.Tensor = model(X, dW)
            loss: torch.Tensor = loss_fn(y0)
            loss.backward()
            optimizer.step()

            print(f"[{epoch+1}/{self.cfg.n_iterations}], loss: {loss:.4f}")
        return model

    def _eval_model(self, model: NeuralNetwork) -> float:
        model.eval()
        X_valid, dW_valid = sample_paths(
            x0=self.cfg.x0, r=self.cfg.r, q=self.cfg.q, sigma=self.cfg.sigma,
            t2maturity=self.cfg.time_to_maturity, n_tsteps=self.cfg.n_time_steps,
            batch_size=self.cfg.batch_size, random_seed=self.cfg.random_seed + self.cfg.n_iterations
        )
        with torch.no_grad():
            y0 = model(X_valid, dW_valid)
            price = y0.mean().item()
        return price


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
        self._z0 = nn.Parameter(torch.zeros(1, config.d))


    def __getitem__(self, key: int) -> MLP:
        return self._sub_nets[key]

    def forward(self, X: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
        # terminal condition
        g = self.cfg.payoff_function
        y: torch.Tensor = g(X[:,-1,:], self.cfg.strike)

        theta = self
        denominator = 1 + self.cfg.r * self.cfg.dt
        for i in range(self.cfg.n_time_steps - 1, -1, -1):
            x_i = X[:,i,:]
            z_i = self._z0.expand_as(x_i) if i == 0 else theta[i - 1](x_i)
            Z_i = self.cfg.sigma * x_i * z_i
            y = (y - Z_i * dW[:,i,:]) / denominator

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


if __name__ == "__main__":
    from bdnn import euro_call_payoff

    cfg = Config(
        d = 1, x0 = 100., strike = 100., r = 0.01, q = 0.03, sigma = 0.2, 
        time_to_maturity = 1., n_time_steps = 100, batch_size = 100_000, 
        payoff_function = euro_call_payoff, n_iterations=500, random_seed=2026
    )

    solver = BackwardDeepNeuralNetworkSolver(cfg)
    result = solver.solve()

    print(result)