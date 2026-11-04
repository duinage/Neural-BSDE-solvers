"""
The solver for BSDE via 'backward DNN' method.

Author: Vadym Tunik
Reference: https://doi.org/10.1080/14697688.2021.1881149
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Callable

import torch
import torch.nn as nn

from dnn import sample_paths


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
    display_log: bool = False

    @property
    def dt(self) -> float:
        return self.time_to_maturity / self.n_time_steps


class DeepNeuralNetworkSolver(ABC):

    def __init__(self, config: Config, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        if not isinstance(config, Config):
            raise ValueError("Incorrect config type.")
        self.cfg: Config = config

    def solve(self) -> float:
        model = self._train_model()
        return self._eval_model(model)
    
    @abstractmethod
    def _train_model(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def _eval_model(self) -> float:
        raise NotImplementedError


class BackwardDeepNeuralNetworkSolver(DeepNeuralNetworkSolver):
    """
    Backward DNN method:
    Solve BSDE backward in time direction, estimating M initial values
    using N-1 neural networks for delta approximation.
    """

    def _train_model(self):
        torch.manual_seed(self.cfg.random_seed)

        model = BackwardNeuralNetwork(self.cfg)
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

            if self.cfg.display_log:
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


class ForwardDeepNeuralNetworkSolver(DeepNeuralNetworkSolver):
    """
    Forward DNN method:
    Solve BSDE forward in time direction, estimating M initial values
    using N-1 neural networks for delta approximation.
    """

    def _train_model(self):
        torch.manual_seed(self.cfg.random_seed)

        model = ForwardNeuralNetwork(self.cfg)
        optimizer = torch.optim.Adam(model.parameters())
        g = self.cfg.payoff_function
        model.train()

        for epoch in range(self.cfg.n_iterations):
            X, dW = sample_paths(
                x0=self.cfg.x0, r=self.cfg.r, q=self.cfg.q, sigma=self.cfg.sigma,
                t2maturity=self.cfg.time_to_maturity, n_tsteps=self.cfg.n_time_steps,
                batch_size=self.cfg.batch_size, random_seed=self.cfg.random_seed + epoch
            )

            payoff = g(X[:,-1,:], self.cfg.strike)
            loss_fn = lambda y: ((y - payoff)**2).mean()

            optimizer.zero_grad()
            yN: torch.Tensor = model(X, dW)
            loss: torch.Tensor = loss_fn(yN)
            loss.backward()
            optimizer.step()

            if self.cfg.display_log:
                print(f"[{epoch+1}/{self.cfg.n_iterations}], loss: {loss:.4f}")
        return model

    def _eval_model(self, model: NeuralNetwork) -> float:
        with torch.no_grad():
            y0 = model.y0.item()
            price = y0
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
        raise NotImplementedError


class BackwardNeuralNetwork(NeuralNetwork):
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


class ForwardNeuralNetwork(NeuralNetwork):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.y0 = nn.Parameter(torch.zeros(1, config.d))

    def forward(self, X: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
        y = self.y0

        theta = self
        coef = 1 + self.cfg.r * self.cfg.dt
        for i in range(self.cfg.n_time_steps):
            x_i = X[:,i,:]
            z_i = self._z0.expand_as(x_i) if i == 0 else theta[i - 1](x_i)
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


if __name__ == "__main__":
    from dnn import euro_call_payoff

    cfg = Config(
        d = 1, x0 = 100., strike = 100., r = 0.01, q = 0.03, sigma = 0.2, 
        time_to_maturity = 1., n_time_steps = 100, batch_size = 1_000, 
        payoff_function = euro_call_payoff, n_iterations=50, random_seed=2026
    )

    solver = BackwardDeepNeuralNetworkSolver(cfg)
    result = solver.solve()
    print("backward DNN: ", result)

    solver = ForwardDeepNeuralNetworkSolver(cfg)
    result = solver.solve()
    print("forward DNN: ", result)