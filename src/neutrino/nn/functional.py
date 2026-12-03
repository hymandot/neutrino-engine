from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ..tensor import Array, Tensor, _axes, as_tensor

Reduction = Literal["none", "mean", "sum"]


def relu(value: Tensor) -> Tensor:
    array = value.data
    return Tensor._operation(np.maximum(array, 0), (value, lambda grad: grad * (array > 0)))


def gelu(value: Tensor) -> Tensor:
    return 0.5 * value * (1 + (np.sqrt(2 / np.pi).item() * (value + 0.044715 * value**3)).tanh())


def sigmoid(value: Tensor) -> Tensor:
    array = value.data.astype(np.result_type(value.dtype, np.float32), copy=False)
    result = np.exp(-np.logaddexp(0, -array))
    return Tensor._operation(result, (value, lambda grad: grad * result * (1 - result)))


def tanh(value: Tensor) -> Tensor:
    return value.tanh()


def _probabilities(value: Tensor, axis: int, mask: ArrayLike | None) -> tuple[Array, Array, Array]:
    array = value.data
    allowed = np.ones((), dtype=bool) if mask is None else np.asarray(mask)
    if allowed.dtype.kind != "b":
        raise TypeError("Softmax mask must be boolean")
    allowed = np.broadcast_to(allowed, array.shape)
    negative_infinity = np.array(-np.inf, dtype=array.dtype) if array.dtype.kind == "f" else -np.inf
    masked = np.where(allowed, array, negative_infinity)
    max_value = masked.max(axis=axis, keepdims=True, initial=-np.inf)
    shifted = masked - np.where(np.any(allowed, axis=axis, keepdims=True), max_value, 0)
    exponentials = np.exp(shifted)
    total = exponentials.sum(axis=axis, keepdims=True)
    divisor = np.where(total == 0, 1, total)
    return exponentials / divisor, shifted, divisor


def softmax(value: Tensor, axis: int = -1, mask: ArrayLike | None = None) -> Tensor:
    axis = _axes(axis, value.ndim)[0]
    probabilities, _, _ = _probabilities(value, axis, mask)

    def pullback(grad: Array) -> Array:
        return probabilities * (grad - (grad * probabilities).sum(axis=axis, keepdims=True))

    return Tensor._operation(probabilities, (value, pullback))


def log_softmax(value: Tensor, axis: int = -1) -> Tensor:
    axis = _axes(axis, value.ndim)[0]
    probabilities, shifted, divisor = _probabilities(value, axis, None)
    return Tensor._operation(
        shifted - np.log(divisor),
        (value, lambda grad: grad - probabilities * grad.sum(axis=axis, keepdims=True)),
    )


def _reduce(value: Tensor, reduction: Reduction) -> Tensor:
    if reduction == "none":
        return value
    if reduction == "sum":
        return value.sum()
    if reduction == "mean":
        if not value.size:
            raise ValueError("Cannot average an empty loss")
        return value.mean()
    raise ValueError(f"Unknown reduction {reduction!r}")


def mse_loss(prediction: Tensor, target: ArrayLike | Tensor, reduction: Reduction = "mean") -> Tensor:
    return _reduce((prediction - as_tensor(target)) ** 2, reduction)


def binary_cross_entropy(
    prediction: Tensor,
    target: ArrayLike | Tensor,
    reduction: Reduction = "mean",
    *,
    from_logits: bool = False,
) -> Tensor:
    if prediction.dtype.kind != "f":
        raise TypeError("Binary cross-entropy requires floating-point predictions")
    labels = as_tensor(target)
    if labels.shape != prediction.shape or not np.all((labels.data >= 0) & (labels.data <= 1)):
        raise ValueError("Binary targets must match predictions and lie in [0, 1]")
    if from_logits:
        logits = prediction.data
        targets = labels.data.astype(prediction.dtype, copy=False)
        positive_cost = np.logaddexp(0, -logits)
        negative_cost = np.logaddexp(0, logits)
        error = np.zeros_like(logits)
        np.multiply(targets, positive_cost, out=error, where=targets != 0)
        negative_error = np.zeros_like(logits)
        np.multiply(1 - targets, negative_cost, out=negative_error, where=targets != 1)
        values = Tensor._operation(
            error + negative_error,
            (prediction, lambda grad: grad * (np.exp(-positive_cost) - targets)),
            (labels, lambda grad: -grad * logits),
        )
        return _reduce(values, reduction)
    if not np.all((prediction.data >= 0) & (prediction.data <= 1)):
        raise ValueError("Predicted probabilities must lie in [0, 1]")
    epsilon = np.finfo(prediction.dtype).eps
    probabilities = prediction.clip(epsilon, 1 - epsilon)
    return _reduce(-(labels * probabilities.log() + (1 - labels) * (1 - probabilities).log()), reduction)


def cross_entropy(logits: Tensor, target: ArrayLike | Tensor, reduction: Reduction = "mean") -> Tensor:
    if not logits.ndim or logits.shape[-1] == 0 or logits.dtype.kind != "f":
        raise ValueError("Expected floating-point logits with a nonempty final class axis")
    labels = as_tensor(target).data
    classes = logits.shape[-1]
    if labels.shape != logits.shape[:-1] or labels.dtype.kind not in "iu":
        raise ValueError("Targets must be integer class indices with shape logits.shape[:-1]")
    if np.any((labels < 0) | (labels >= classes)):
        raise ValueError("Target class index out of range")
    flattened = log_softmax(logits).reshape(-1, classes)
    values = -flattened[np.arange(labels.size), labels.reshape(-1).astype(np.intp)]
    return _reduce(values.reshape(labels.shape), reduction)
