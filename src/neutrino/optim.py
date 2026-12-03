from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from .nn import Parameter
from .tensor import Array


class Optimizer:
    def __init__(self, parameters: Iterable[Parameter], lr: float) -> None:
        self.parameters = tuple(dict.fromkeys(parameters))
        if not self.parameters or any(not isinstance(parameter, Parameter) for parameter in self.parameters):
            raise ValueError("An optimizer requires at least one Parameter")
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate must be positive and finite")
        self.lr = lr
        self._state: list[dict[str, Any]] = [{} for _ in self.parameters]

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.zero_grad()

    def _configuration(self) -> dict[str, float]:
        return {"lr": self.lr}

    def _state_fields(self) -> tuple[set[str], set[str]]:
        return set(), set()

    def _update(self, values: Array, gradient: Array, state: dict[str, Any]) -> tuple[Array, dict[str, Any]]:
        raise NotImplementedError

    def step(self) -> None:
        updates = []
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for parameter, state in zip(self.parameters, self._state, strict=True):
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.shape != parameter.shape or not np.isfinite(gradient).all():
                    raise FloatingPointError("Optimizer received a nonfinite gradient or invalid gradient shape")
                dtype = np.result_type(parameter.dtype, np.float32)
                next_values, next_state = self._update(
                    parameter.data.astype(dtype, copy=False),
                    gradient.astype(dtype, copy=False),
                    state,
                )
                cast_values = np.asarray(next_values, dtype=parameter.dtype)
                if not np.isfinite(cast_values).all():
                    raise FloatingPointError("Optimizer update produced nonfinite parameter values")
                updates.append((parameter, state, cast_values, next_state))
        for parameter, state, values, next_state in updates:
            parameter.assign(values)
            state.update(next_state)

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "config": self._configuration(),
            "state": [
                {key: val.copy() if isinstance(val, np.ndarray) else val for key, val in entry.items()}
                for entry in self._state
            ],
        }

    def load_state_dict(self, saved: Mapping[str, Any]) -> None:
        if saved["type"] != type(self).__name__ or len(saved["state"]) != len(self.parameters):
            raise ValueError("Optimizer type or parameter count does not match checkpoint")
        replacement = type(self)(self.parameters, **saved["config"])
        array_fields, counter_fields = self._state_fields()
        for destination, source, parameter in zip(
            replacement._state, saved["state"], self.parameters, strict=True
        ):
            if source and source.keys() != array_fields | counter_fields:
                raise ValueError("Invalid optimizer state fields")
            for key, value in source.items():
                if key in array_fields:
                    if (
                        not isinstance(value, np.ndarray)
                        or value.shape != parameter.shape
                        or value.dtype != np.result_type(parameter.dtype, np.float32)
                        or not np.isfinite(value).all()
                    ):
                        raise ValueError("Invalid optimizer state shape, dtype, or values")
                    destination[key] = value.copy()
                else:
                    if type(value) is not int or value < 1:
                        raise ValueError("Optimizer step counter must be a positive integer")
                    destination[key] = value
        self.__dict__.update(replacement.__dict__)


class SGD(Optimizer):
    def __init__(self, parameters: Iterable[Parameter], lr: float = 0.01, *, weight_decay: float = 0) -> None:
        super().__init__(parameters, lr)
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")
        self.weight_decay = weight_decay

    def _configuration(self) -> dict[str, float]:
        return {**super()._configuration(), "weight_decay": self.weight_decay}

    def _update(self, values: Array, gradient: Array, state: dict[str, Any]) -> tuple[Array, dict[str, Any]]:
        return values - self.lr * (gradient + self.weight_decay * values), {}


class Momentum(SGD):
    def __init__(
        self, parameters: Iterable[Parameter], lr: float = 0.01, *, momentum: float = 0.9, weight_decay: float = 0
    ) -> None:
        super().__init__(parameters, lr, weight_decay=weight_decay)
        if not 0 <= momentum < 1:
            raise ValueError("Momentum must be in [0, 1)")
        self.momentum = momentum

    def _configuration(self) -> dict[str, float]:
        return {**super()._configuration(), "momentum": self.momentum}

    def _state_fields(self) -> tuple[set[str], set[str]]:
        return {"velocity"}, set()

    def _update(self, values: Array, gradient: Array, state: dict[str, Any]) -> tuple[Array, dict[str, Any]]:
        velocity = self.momentum * state.get("velocity", 0) + gradient + self.weight_decay * values
        return values - self.lr * velocity, {"velocity": np.asarray(velocity)}


class Adam(Optimizer):
    def __init__(
        self,
        parameters: Iterable[Parameter],
        lr: float = 0.001,
        *,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0,
    ) -> None:
        super().__init__(parameters, lr)
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("Adam beta values must be in [0, 1)")
        if not math.isfinite(eps) or eps <= 0 or not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Invalid Adam epsilon or weight decay")
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self._decoupled = False

    def _configuration(self) -> dict[str, float]:
        return {
            **super()._configuration(),
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
        }

    def _state_fields(self) -> tuple[set[str], set[str]]:
        return {"first", "second"}, {"step"}

    def _update(self, values: Array, gradient: Array, state: dict[str, Any]) -> tuple[Array, dict[str, Any]]:
        if self._decoupled:
            values = values * (1 - self.lr * self.weight_decay)
        else:
            gradient = gradient + self.weight_decay * values
        step = state.get("step", 0) + 1
        first = self.beta1 * state.get("first", 0) + (1 - self.beta1) * gradient
        second = self.beta2 * state.get("second", 0) + (1 - self.beta2) * gradient**2
        numerator = first / (1 - self.beta1**step)
        denominator = np.sqrt(second / (1 - self.beta2**step)) + self.eps
        return values - self.lr * numerator / denominator, {
            "first": np.asarray(first),
            "second": np.asarray(second),
            "step": step,
        }


class AdamW(Adam):
    def __init__(
        self,
        parameters: Iterable[Parameter],
        lr: float = 0.001,
        *,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(parameters, lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay)
        self._decoupled = True
