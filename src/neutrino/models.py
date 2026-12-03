from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .nn import (
    GELU,
    AvgPool2d,
    Conv2d,
    Dropout,
    Embedding,
    Flatten,
    LayerNorm,
    Linear,
    MaxPool2d,
    Module,
    MultiHeadAttention,
    ReLU,
    Sequential,
    functional,
)
from .tensor import Array, Tensor, no_grad


class ImageCNN(Module):
    def __init__(
        self, channels: int = 1, image_size: int = 28, width: int = 16, classes: int = 10, dropout: float = 0.1
    ) -> None:
        super().__init__()
        if min(channels, width, classes) < 1 or image_size < 4:
            raise ValueError("CNN dimensions must be positive and image size at least four")
        self.input_shape = (channels, image_size, image_size)
        self.features = Sequential(
            Conv2d(channels, width, 3, padding=1),
            ReLU(),
            MaxPool2d(2),
            Conv2d(width, 2 * width, 3, padding=1),
            ReLU(),
            AvgPool2d(2),
        )
        self.classifier = Sequential(
            Flatten(), Dropout(dropout), Linear(2 * width * (image_size // 4) ** 2, classes)
        )

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim != 4 or value.shape[1:] != self.input_shape:
            raise ValueError(f"Expected images with shape (batch, {', '.join(map(str, self.input_shape))})")
        return self.classifier(self.features(value))


class DecoderBlock(Module):
    def __init__(self, dimensions: int, heads: int, expansion: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = LayerNorm(dimensions)
        self.attention = MultiHeadAttention(dimensions, heads, dropout=dropout)
        self.feedforward_norm = LayerNorm(dimensions)
        self.feedforward = Sequential(
            Linear(dimensions, expansion * dimensions), GELU(), Linear(expansion * dimensions, dimensions)
        )
        self.dropout = Dropout(dropout)

    def forward(self, value: Tensor) -> Tensor:
        value = value + self.dropout(self.attention(self.attention_norm(value), causal=True))
        return value + self.dropout(self.feedforward(self.feedforward_norm(value)))


class DecoderTransformer(Module):
    def __init__(
        self,
        vocabulary_size: int,
        context: int = 64,
        dimensions: int = 64,
        heads: int = 4,
        layers: int = 2,
        expansion: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(vocabulary_size, context, dimensions, heads, layers, expansion) < 1 or dimensions % heads:
            raise ValueError("Transformer dimensions must be positive and divisible by the number of heads")
        self.context = context
        self.vocabulary_size = vocabulary_size
        self.tokens = Embedding(vocabulary_size, dimensions)
        self.positions = Embedding(context, dimensions)
        self.dropout = Dropout(dropout)
        self.blocks = Sequential(*(DecoderBlock(dimensions, heads, expansion, dropout) for _ in range(layers)))
        self.final_norm = LayerNorm(dimensions)
        self.output = Linear(dimensions, vocabulary_size, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or not 0 < tokens.shape[1] <= self.context:
            raise ValueError(f"Expected (batch, sequence) tokens with sequence length in [1, {self.context}]")
        positions = Tensor(np.arange(tokens.shape[1]))
        hidden = self.dropout(self.tokens(tokens) + self.positions(positions))
        return self.output(self.final_norm(self.blocks(hidden)))

    def generate(
        self,
        prompt: ArrayLike,
        count: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        seed: int | None = None,
    ) -> Array:
        tokens = np.asarray(prompt)
        if tokens.ndim != 1 or tokens.size == 0 or tokens.dtype.kind not in "iu":
            raise ValueError("Generation requires a nonempty one-dimensional integer prompt")
        if np.any((tokens < 0) | (tokens >= self.vocabulary_size)):
            raise ValueError("Prompt token outside the vocabulary")
        if count < 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid generation count or temperature")
        if top_k is not None and not 1 <= top_k <= self.vocabulary_size:
            raise ValueError("top_k must be within vocabulary size")
        generated = np.empty(tokens.size + count, dtype=np.int64)
        generated[: tokens.size] = tokens
        generator = np.random.default_rng(seed)
        modes = [(module, module.training) for module in self._walk_modules()]
        try:
            self.eval()
            with no_grad():
                for index in range(tokens.size, generated.size):
                    window = generated[max(0, index - self.context) : index]
                    logits = self(Tensor(window[None]))[0, -1].data.astype(np.float64)
                    if temperature == 0:
                        generated[index] = logits.argmax()
                        continue
                    candidates = np.arange(logits.size)
                    if top_k is not None and top_k < logits.size:
                        candidates = np.argpartition(logits, -top_k)[-top_k:]
                    selected = logits[candidates]
                    with np.errstate(over="ignore"):
                        scaled = (selected - selected.max()) / temperature
                    probabilities = functional.softmax(Tensor(scaled)).data
                    generated[index] = generator.choice(candidates, p=probabilities)
        finally:
            for module, training in modes:
                module.training = training
        return generated
