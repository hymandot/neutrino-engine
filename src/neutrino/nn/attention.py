from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from ..tensor import Tensor
from .functional import softmax
from .layers import Dropout, Linear
from .module import Module


class MultiHeadAttention(Module):
    def __init__(
        self, dimensions: int, heads: int, *, dropout: float = 0.0, dtype: DTypeLike = np.float32
    ) -> None:
        super().__init__()
        if min(dimensions, heads) < 1 or dimensions % heads:
            raise ValueError("Attention dimensions must be a positive multiple of head count")
        self.dimensions = dimensions
        self.heads = heads
        self.head_dimensions = dimensions // heads
        self.query = Linear(dimensions, dimensions, dtype=dtype)
        self.key = Linear(dimensions, dimensions, dtype=dtype)
        self.value = Linear(dimensions, dimensions, dtype=dtype)
        self.output = Linear(dimensions, dimensions, dtype=dtype)
        self.dropout = Dropout(dropout)

    def _split_heads(self, value: Tensor) -> Tensor:
        batch, length, _ = value.shape
        return value.reshape(batch, length, self.heads, self.head_dimensions).swapaxes(1, 2)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        *,
        mask: ArrayLike | None = None,
        causal: bool = False,
    ) -> Tensor:
        if (key is None) != (value is None):
            raise ValueError("Provide both key and value for cross-attention")
        key = query if key is None else key
        value = query if value is None else value
        if any(
            item.ndim != 3 or item.shape[-1] != self.dimensions or item.shape[1] == 0
            for item in (query, key, value)
        ):
            raise ValueError("Attention requires nonempty (batch, sequence, dimensions) inputs")
        if key.shape != value.shape or key.shape[0] != query.shape[0]:
            raise ValueError("Attention input batch sizes and key/value shapes must match")
        if mask is not None:
            mask = np.asarray(mask)
            if mask.dtype.kind != "b":
                raise TypeError("Attention mask must contain booleans")
            if mask.ndim == 3:
                mask = mask[:, None, :, :]
        if causal:
            if query.shape[1] != key.shape[1]:
                raise ValueError("Causal attention requires equal query and key lengths")
            triangle = np.tril(np.ones((query.shape[1], key.shape[1]), dtype=bool))
            mask = triangle if mask is None else np.logical_and(mask, triangle)
        queries = self._split_heads(self.query(query))
        keys = self._split_heads(self.key(key))
        values = self._split_heads(self.value(value))
        scores = queries @ keys.swapaxes(-1, -2) / math.sqrt(self.head_dimensions)
        probabilities = self.dropout(softmax(scores, mask=mask))
        combined = (probabilities @ values).swapaxes(1, 2).reshape(query.shape)
        projected = self.output(combined)
        if mask is not None:
            active = np.broadcast_to(mask, scores.shape).any(axis=(1, 3))
            projected = projected * Tensor(active[..., None].astype(projected.dtype))
        return projected
