from __future__ import annotations
from typing import Any

import json
from pathlib import Path
from dataclasses import asdict, dataclass, replace

from dnn.config import Config


@dataclass(frozen=True)
class ValidationRecord:
    """Metrics at one checkpoint.

    Training loss is measured on the current batch before the optimizer update;
    validation loss and price are measured after that update. Elapsed time is
    wall time since training setup began, including sampling and validation.
    """

    step: int
    elapsed_seconds: float
    training_loss: float
    validation_loss: float
    price: float


@dataclass(frozen=True)
class Result:
    """One solver run, with a detached configuration and checkpoint history.

    Price is the mean of the prices at the selected validation checkpoints,
    rather than necessarily the price of the final trained model. Relative
    error is a fraction (not a percentage), undefined for a zero reference.
    Elapsed time includes model setup, sampling, training and validation.
    """

    solver_name: str
    config: Config
    price: float
    elapsed_seconds: float
    history: tuple[ValidationRecord, ...]
    selected_steps: tuple[int, ...]
    reference_price: float | None = None

    def __post_init__(self) -> None:
        # A later edit to the solver's configuration must not alter this run.
        object.__setattr__(self, "config", replace(self.config))
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "selected_steps", tuple(self.selected_steps))

    @property
    def absolute_error(self) -> float | None:
        if self.reference_price is None:
            return None
        return abs(self.price - self.reference_price)

    @property
    def relative_error(self) -> float | None:
        if self.reference_price is None or self.reference_price == 0:
            return None
        return abs(self.price - self.reference_price) / abs(self.reference_price)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        payoff = self.config.payoff_function
        name = getattr(payoff, "__qualname__", type(payoff).__qualname__)
        module = getattr(payoff, "__module__", type(payoff).__module__)
        data["config"]["payoff_function"] = f"{module}.{name}"
        data["absolute_error"] = self.absolute_error
        data["relative_error"] = self.relative_error
        return data

    def save(self, path: str | Path) -> None:
        content = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + "\n", encoding="utf-8")
