from __future__ import annotations

import math

import numpy as np
from numpy.typing import DTypeLike

from ..random import rng
from ..tensor import Tensor
from . import functional
from .module import Module, Parameter


class Linear(Module):
    def __init__(
        self, in_features: int, out_features: int, *, bias: bool = True, dtype: DTypeLike = np.float32
    ) -> None:
        super().__init__()
        if min(in_features, out_features) < 1:
            raise ValueError("Linear feature counts must be positive")
        limit = 1 / math.sqrt(in_features)
        self.weight = Parameter(rng().uniform(-limit, limit, (out_features, in_features)), dtype=dtype)
        self.bias = Parameter(rng().uniform(-limit, limit, out_features), dtype=dtype) if bias else None

    def forward(self, value: Tensor) -> Tensor:
        if not value.ndim or value.shape[-1] != self.weight.shape[1]:
            raise ValueError(f"Expected final dimension {self.weight.shape[1]}")
        output = value @ self.weight.T
        return output if self.bias is None else output + self.bias


class Embedding(Module):
    def __init__(self, vocabulary_size: int, dimensions: int, *, dtype: DTypeLike = np.float32) -> None:
        super().__init__()
        if min(vocabulary_size, dimensions) < 1:
            raise ValueError("Embedding dimensions must be positive")
        self.weight = Parameter(rng().normal(0, 0.02, (vocabulary_size, dimensions)), dtype=dtype)

    def forward(self, indices: Tensor) -> Tensor:
        values = indices.data
        if values.dtype.kind not in "iu":
            raise TypeError("Embedding indices must be integers")
        if np.any((values < 0) | (values >= self.weight.shape[0])):
            raise ValueError("Embedding index out of range")
        return self.weight[values.astype(np.intp)]


class Flatten(Module):
    def forward(self, value: Tensor) -> Tensor:
        if value.ndim < 2:
            raise ValueError("Flatten requires a batch axis and at least one feature axis")
        return value.reshape(value.shape[0], math.prod(value.shape[1:]))


class Dropout(Module):
    def __init__(self, rate: float = 0.5) -> None:
        super().__init__()
        if not 0 <= rate < 1:
            raise ValueError("Dropout rate must be in [0, 1)")
        self.rate = rate

    def forward(self, value: Tensor) -> Tensor:
        if not self.training or self.rate == 0:
            return value
        mask = (rng().random(value.shape) >= self.rate).astype(value.dtype)
        return value * Tensor(mask / (1 - self.rate))


class LayerNorm(Module):
    def __init__(
        self, normalized_shape: int | tuple[int, ...], *, eps: float = 1e-5, dtype: DTypeLike = np.float32
    ) -> None:
        super().__init__()
        shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        if not shape or min(shape) < 1 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("LayerNorm requires a positive normalized shape and epsilon")
        self.normalized_shape = shape
        self.eps = eps
        self.weight = Parameter(np.ones(shape, dtype=dtype))
        self.bias = Parameter(np.zeros(shape, dtype=dtype))

    def forward(self, value: Tensor) -> Tensor:
        if value.shape[-len(self.normalized_shape) :] != self.normalized_shape:
            raise ValueError(f"Expected trailing shape {self.normalized_shape}")
        axes = tuple(range(-len(self.normalized_shape), 0))
        centered = value - value.mean(axes, keepdims=True)
        variance = (centered**2).mean(axes, keepdims=True)
        return centered / (variance + self.eps).sqrt() * self.weight + self.bias


class _BatchNorm(Module):
    running_mean: Tensor
    running_var: Tensor

    def __init__(
        self, features: int, *, eps: float = 1e-5, momentum: float = 0.1, dtype: DTypeLike = np.float32
    ) -> None:
        super().__init__()
        if features < 1 or not math.isfinite(eps) or eps <= 0 or not 0 <= momentum <= 1:
            raise ValueError("Invalid BatchNorm features, epsilon, or momentum")
        self.features = features
        self.eps = eps
        self.momentum = momentum
        self.weight = Parameter(np.ones(features, dtype=dtype))
        self.bias = Parameter(np.zeros(features, dtype=dtype))
        self.register_buffer("running_mean", Tensor(np.zeros(features, dtype=dtype)))
        self.register_buffer("running_var", Tensor(np.ones(features, dtype=dtype)))

    def _normalize(self, value: Tensor, ranks: tuple[int, ...]) -> Tensor:
        if value.ndim not in ranks or value.shape[1] != self.features:
            raise ValueError(f"Expected rank in {ranks} and {self.features} features in axis 1")
        shape = (1, self.features, *((1,) * (value.ndim - 2)))
        if self.training:
            axes = (0, *range(2, value.ndim))
            count = math.prod(value.shape[axis] for axis in axes)
            if count < 2:
                raise ValueError("Training BatchNorm requires at least two values per channel")
            mean = value.mean(axes, keepdims=True)
            centered = value - mean
            variance = (centered**2).mean(axes, keepdims=True)
            decay = 1 - self.momentum
            self.running_mean.assign(decay * self.running_mean.data + self.momentum * mean.data.reshape(-1))
            unbiased = variance.data.reshape(-1) * (count / (count - 1))
            self.running_var.assign(decay * self.running_var.data + self.momentum * unbiased)
        else:
            centered = value - self.running_mean.reshape(shape)
            variance = self.running_var.reshape(shape)
        return centered / (variance + self.eps).sqrt() * self.weight.reshape(shape) + self.bias.reshape(shape)


class BatchNorm1d(_BatchNorm):
    def forward(self, value: Tensor) -> Tensor:
        return self._normalize(value, (2, 3))


class BatchNorm2d(_BatchNorm):
    def forward(self, value: Tensor) -> Tensor:
        return self._normalize(value, (4,))


class ReLU(Module):
    def forward(self, value: Tensor) -> Tensor:
        return functional.relu(value)


class GELU(Module):
    def forward(self, value: Tensor) -> Tensor:
        return functional.gelu(value)


class Sigmoid(Module):
    def forward(self, value: Tensor) -> Tensor:
        return functional.sigmoid(value)


class Tanh(Module):
    def forward(self, value: Tensor) -> Tensor:
        return functional.tanh(value)


class Softmax(Module):
    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, value: Tensor) -> Tensor:
        return functional.softmax(value, self.axis)
