from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .tensor import Tensor, no_grad


@dataclass(frozen=True)
class GradientCheck:
    passed: bool
    checked: int
    max_absolute_error: float
    max_relative_error: float


def gradcheck(
    function: Callable[..., Tensor],
    *inputs: ArrayLike | Tensor,
    epsilon: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-4,
    max_elements: int | None = None,
    seed: int = 0,
) -> GradientCheck:
    if (
        not inputs
        or not all(math.isfinite(value) for value in (epsilon, atol, rtol))
        or epsilon <= 0
        or min(atol, rtol) < 0
        or (max_elements is not None and max_elements < 1)
    ):
        raise ValueError("Invalid gradient check inputs or tolerances")
    values = [
        np.array(item.data if isinstance(item, Tensor) else item, dtype=np.float64, copy=True) for item in inputs
    ]
    leaves = [Tensor(value, requires_grad=True) for value in values]
    result = function(*leaves)
    if result.size != 1:
        raise ValueError("Gradient checking requires a scalar-valued function")
    if result.requires_grad:
        result.backward(inputs=leaves)
    absolute_error = relative_error = 0.0
    checked = 0
    passed = True
    generator = np.random.default_rng(seed)
    with no_grad():
        for value, leaf in zip(values, leaves, strict=True):
            analytic = np.zeros_like(value) if leaf.grad is None else leaf.grad
            indices = np.arange(value.size)
            if max_elements is not None and value.size > max_elements:
                indices = generator.choice(indices, size=max_elements, replace=False)
            for position in indices:
                index = np.unravel_index(position, value.shape)
                original = value[index]
                value[index] = original + epsilon
                upper = float(function(*(Tensor(item) for item in values)).item())
                value[index] = original - epsilon
                lower = float(function(*(Tensor(item) for item in values)).item())
                value[index] = original
                numerical = (upper - lower) / (2 * epsilon)
                exact = float(analytic[index])
                error = abs(numerical - exact) if math.isfinite(numerical) and math.isfinite(exact) else math.inf
                scale = max(abs(exact), abs(numerical), 1e-12)
                absolute_error = max(absolute_error, error)
                relative_error = max(relative_error, error / scale if math.isfinite(error) else math.inf)
                passed = passed and math.isfinite(error) and error <= atol + rtol * abs(numerical)
                checked += 1
    if not checked:
        raise ValueError("Gradient checking requires at least one nonempty input")
    return GradientCheck(passed, checked, absolute_error, relative_error)
