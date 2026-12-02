"""
BSDE solvers via 'backward' and 'forward' Deep Neural Network methods.

Author: Vadym Tunik
Reference: https://doi.org/10.1080/14697688.2021.1881149
"""
from __future__ import annotations
from typing import ClassVar

from time import perf_counter
from abc import ABC, abstractmethod

import torch
from torch import Tensor

from dnn.config import Config
from dnn.result import Result, ValidationRecord
from dnn.simulation import sample_paths
from dnn.nn import NeuralNetwork, BackwardNeuralNetwork, ForwardNeuralNetwork


class DeepNeuralNetworkSolver(ABC):

    nn_model_class: ClassVar[type[NeuralNetwork]]

    def __init__(self, config: Config, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        if not isinstance(config, Config):
            raise TypeError("Incorrect config type.")
        self.cfg: Config = config

        self.validation_history: list[ValidationRecord] = []
        self._X_valid: Tensor = torch.empty(0)
        self._dW_valid: Tensor = torch.empty(0)

    def solve(self, *, reference_price: float | None = None) -> Result:
        """Train and report the mean price at the best validation checkpoints.

        The optional reference is used only to report pricing errors; it does
        not affect training or checkpoint selection.
        """
        started = perf_counter()
        self.model = self._train_model()

        count = self.cfg.n_best_checkpoints
        if len(self.validation_history) < count:
            raise ValueError("Not enough validation checkpoints.")

        best = sorted(
            self.validation_history,
            key=lambda record: record.validation_loss,
        )[:count]

        return Result(
            solver_name=type(self).__name__,
            config=self.cfg,
            price=sum(record.price for record in best) / count,
            elapsed_seconds=perf_counter() - started,
            history=tuple(self.validation_history),
            selected_steps=tuple(record.step for record in best),
            reference_price=reference_price,
        )
    
    @abstractmethod
    def loss_fn(self, y: Tensor, X: Tensor) -> Tensor:
        """Computes the training objective for the sampled paths."""
        raise NotImplementedError
    
    def _train_model(self) -> NeuralNetwork:
        started = perf_counter()
        torch.manual_seed(self.cfg.random_seed)

        model = self.nn_model_class(self.cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.cfg.learning_rate)
        model.train()

        self.validation_history = []
        self._set_valid_tensors()
        for step in range(1, self.cfg.n_iterations+1):
            X, dW = sample_paths(
                correlation=self.cfg.correlation,
                d=self.cfg.d, x0=self.cfg.x0, r=self.cfg.r, q=self.cfg.q, sigma=self.cfg.sigma,
                t2maturity=self.cfg.time_to_maturity, n_tsteps=self.cfg.n_time_steps,
                batch_size=self.cfg.batch_size, random_seed=self.cfg.random_seed + step
            )

            optimizer.zero_grad()
            y: Tensor = model(X, dW)
            loss: Tensor = self.loss_fn(y, X)
            loss.backward()
            optimizer.step()

            if step % self.cfg.validation_interval == 0:
                validation_loss, price = self._validate(
                    model, self._X_valid, self._dW_valid
                )

                self.validation_history.append(ValidationRecord(
                    step=step,
                    elapsed_seconds=perf_counter() - started,
                    training_loss=loss.item(),
                    validation_loss=validation_loss,
                    price=price,
                ))

            if self.cfg.display_log:
                print(f"[{step}/{self.cfg.n_iterations}], loss: {loss:.4f}")
        return model

    def _validate(
        self,
        model: NeuralNetwork,
        X: Tensor,
        dW: Tensor,
    ) -> tuple[float, float]:
        model.eval()

        with torch.no_grad():
            prediction = model(X, dW)
            validation_loss = self.loss_fn(prediction, X).item()

            if isinstance(model, ForwardNeuralNetwork):
                price = model.y0.item()
            else:
                price = prediction.mean().item()

        model.train()
        return validation_loss, float(price)

    def _set_valid_tensors(self) -> None:
        self._X_valid, self._dW_valid = sample_paths(
            correlation=self.cfg.correlation,
            d=self.cfg.d, x0=self.cfg.x0, r=self.cfg.r, q=self.cfg.q, sigma=self.cfg.sigma,
            t2maturity=self.cfg.time_to_maturity, n_tsteps=self.cfg.n_time_steps,
            batch_size=self.cfg.batch_size, 
            random_seed=self.cfg.random_seed + self.cfg.n_iterations + 1
        )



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


class ForwardDeepNeuralNetworkSolver(DeepNeuralNetworkSolver):
    """
    Forward DNN method:
    Solve BSDE forward in time direction, estimating M initial values
    using N-1 neural networks for delta approximation.
    """

    nn_model_class = ForwardNeuralNetwork

    def loss_fn(self, y: Tensor, X: Tensor) -> Tensor:
        payoff = self.cfg.terminal_payoff(X[:, -1, :])
        return ((y - payoff)**2).mean()
