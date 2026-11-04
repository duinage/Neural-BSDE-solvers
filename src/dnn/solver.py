"""
BSDE solvers via 'backward' and 'forward' Deep Neural Network methods.

Author: Vadym Tunik
Reference: https://doi.org/10.1080/14697688.2021.1881149
"""
from __future__ import annotations
from typing import ClassVar

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from dnn.config import Config
from dnn.simulation import sample_paths
from dnn.nn import NeuralNetwork, BackwardNeuralNetwork, ForwardNeuralNetwork


class DeepNeuralNetworkSolver(ABC):

    nn_model_class: ClassVar[type[NeuralNetwork]]

    def __init__(self, config: Config, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        if not isinstance(config, Config):
            raise TypeError("Incorrect config type.")
        self.cfg: Config = config

    def solve(self) -> float:
        model = self._train_model()
        return self._eval_model(model)
    
    @abstractmethod
    def loss_fn(self, y: Tensor, X: Tensor) -> Tensor:
        """Computes the training objective for the sampled paths."""
        raise NotImplementedError
    
    def _train_model(self) -> NeuralNetwork:
        torch.manual_seed(self.cfg.random_seed)

        model = self.nn_model_class(self.cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.cfg.learning_rate)
        model.train()

        for step in range(self.cfg.n_iterations):
            X, dW = sample_paths(
                x0=self.cfg.x0, r=self.cfg.r, q=self.cfg.q, sigma=self.cfg.sigma,
                t2maturity=self.cfg.time_to_maturity, n_tsteps=self.cfg.n_time_steps,
                batch_size=self.cfg.batch_size, random_seed=self.cfg.random_seed + step
            )

            optimizer.zero_grad()
            y: Tensor = model(X, dW)
            loss: Tensor = self.loss_fn(y, X)
            loss.backward()
            optimizer.step()

            if self.cfg.display_log:
                print(f"[{step+1}/{self.cfg.n_iterations}], loss: {loss:.4f}")
        return model

    @abstractmethod
    def _eval_model(self, model: NeuralNetwork) -> float:
        raise NotImplementedError



class BackwardDeepNeuralNetworkSolver(DeepNeuralNetworkSolver):
    """
    Backward DNN method:
    Solve BSDE backward in time direction, estimating M initial values
    using N-1 neural networks for delta approximation.
    """

    nn_model_class = BackwardNeuralNetwork

    def loss_fn(self, y: Tensor, X: Tensor) -> Tensor:
        del X # backward DNN objective function doesnt need X
        return ((y - y.mean())**2).mean()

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

    nn_model_class = ForwardNeuralNetwork

    def loss_fn(self, y: Tensor, X: Tensor) -> Tensor:
        g = self.cfg.payoff_function
        payoff = g(X[:,-1,:], self.cfg.strike)
        return ((y - payoff)**2).mean()

    def _eval_model(self, model: NeuralNetwork) -> float:
        if not isinstance(model, ForwardNeuralNetwork):
            raise TypeError("Expected a ForwardNeuralNetwork")

        # no need for 'no_grad'
        # also y0 independent on sampled X, dW
        y0 = model.y0.item()
        return float(y0)
