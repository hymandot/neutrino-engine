from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .tensor import Tensor, as_tensor


def accuracy(logits: Tensor, target: ArrayLike | Tensor, *, top_k: int = 1) -> float:
    labels = as_tensor(target).data
    if not logits.ndim or logits.shape[:-1] != labels.shape or labels.dtype.kind not in "iu" or not labels.size:
        raise ValueError("Accuracy requires nonempty integer targets shaped like logits without the class axis")
    if not 1 <= top_k <= logits.shape[-1] or np.any((labels < 0) | (labels >= logits.shape[-1])):
        raise ValueError("Top-k or targets are outside the class range")
    if top_k == 1:
        return float(np.mean(logits.data.argmax(axis=-1) == labels))
    choices = np.argsort(-logits.data.astype(np.float64), axis=-1, kind="stable")[..., :top_k]
    return float(np.mean(np.any(choices == labels[..., None], axis=-1)))


def perplexity(mean_cross_entropy: float) -> float:
    return math.exp(mean_cross_entropy) if mean_cross_entropy < math.log(np.finfo(float).max) else math.inf
