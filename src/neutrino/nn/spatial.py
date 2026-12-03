from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import DTypeLike

from ..random import rng
from ..tensor import Array, Tensor
from .module import Module, Parameter

Size = int | tuple[int, int]


def _pair(value: Size, name: str, minimum: int = 1) -> tuple[int, int]:
    pair = (value, value) if isinstance(value, Integral) else value
    if len(pair) != 2 or any(not isinstance(item, Integral) or item < minimum for item in pair):
        raise ValueError(f"{name} requires two integers greater than or equal to {minimum}")
    return int(pair[0]), int(pair[1])


def _windows(
    value: Array, kernel: tuple[int, int], stride: tuple[int, int], padding: tuple[int, int], fill: float = 0
) -> tuple[Array, tuple[int, ...]]:
    if value.ndim != 4:
        raise ValueError("Spatial layers require NCHW input")
    pad_h, pad_w = padding
    padded = np.pad(value, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)), constant_values=fill)
    if padded.shape[2] < kernel[0] or padded.shape[3] < kernel[1]:
        raise ValueError("Kernel exceeds padded input")
    windows = sliding_window_view(padded, kernel, axis=(2, 3))[:, :, :: stride[0], :: stride[1]]
    return windows, padded.shape


def _fold(
    windows: Array,
    input_shape: tuple[int, ...],
    padded_shape: tuple[int, ...],
    stride: tuple[int, int],
    padding: tuple[int, int],
) -> Array:
    result = np.zeros(padded_shape, dtype=windows.dtype)
    output_h, output_w, kernel_h, kernel_w = windows.shape[2:]
    hop_h, hop_w = stride
    for row in range(kernel_h):
        for column in range(kernel_w):
            result[:, :, row : row + output_h * hop_h : hop_h, column : column + output_w * hop_w : hop_w] += (
                windows[..., row, column]
            )
    pad_h, pad_w = padding
    return result[:, :, pad_h : pad_h + input_shape[2], pad_w : pad_w + input_shape[3]]


def conv2d(
    value: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    stride: Size = 1,
    padding: Size = 0,
) -> Tensor:
    if weight.ndim != 4 or min(weight.shape) < 1:
        raise ValueError("Convolution weights must have shape (out_channels, in_channels, kernel_h, kernel_w)")
    out_channels, in_channels, kernel_h, kernel_w = weight.shape
    if value.ndim != 4 or value.shape[1] != in_channels:
        raise ValueError(f"Expected NCHW input with {in_channels} channels")
    if bias is not None and bias.shape != (out_channels,):
        raise ValueError(f"Convolution bias must have shape ({out_channels},)")
    kernel = (kernel_h, kernel_w)
    hops = _pair(stride, "stride")
    pads = _pair(padding, "padding", 0)
    windows, padded_shape = _windows(value.data, kernel, hops, pads)
    count, _, output_h, output_w, _, _ = windows.shape
    patch_count = count * output_h * output_w
    features = in_channels * kernel_h * kernel_w
    columns = windows.transpose(0, 2, 3, 1, 4, 5).reshape(patch_count, features)
    weights = weight.data.reshape(out_channels, features)
    output = columns @ weights.T

    def input_pullback(grad: Array) -> Array:
        expanded = (grad @ weights).reshape(count, output_h, output_w, in_channels, *kernel)
        return _fold(expanded.transpose(0, 3, 1, 2, 4, 5), value.shape, padded_shape, hops, pads)

    result = Tensor._operation(
        output,
        (value, input_pullback),
        (weight, lambda grad: (grad.T @ columns).reshape(weight.shape)),
    )
    if bias is not None:
        result = result + bias
    return result.reshape(count, output_h, output_w, out_channels).transpose(0, 3, 1, 2)


class Conv2d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Size,
        *,
        stride: Size = 1,
        padding: Size = 0,
        bias: bool = True,
        dtype: DTypeLike = np.float32,
    ) -> None:
        super().__init__()
        if min(in_channels, out_channels) < 1:
            raise ValueError("Convolution channel counts must be positive")
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding", 0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        features = in_channels * self.kernel_size[0] * self.kernel_size[1]
        limit = 1 / np.sqrt(features)
        self.weight = Parameter(
            rng().uniform(-limit, limit, (out_channels, in_channels, *self.kernel_size)), dtype=dtype
        )
        self.bias = Parameter(rng().uniform(-limit, limit, out_channels), dtype=dtype) if bias else None

    def forward(self, value: Tensor) -> Tensor:
        return conv2d(value, self.weight, self.bias, stride=self.stride, padding=self.padding)


class _Pool2d(Module):
    def __init__(self, kernel_size: Size, *, stride: Size | None = None, padding: Size = 0) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = self.kernel_size if stride is None else _pair(stride, "stride")
        self.padding = _pair(padding, "padding", 0)

    def _output(self, value: Tensor, kind: str) -> Tensor:
        data = value.data
        if kind == "max" and data.dtype.kind != "f" and any(self.padding):
            data = data.astype(np.float64)
        fill = -np.inf if kind == "max" and data.dtype.kind == "f" else 0
        windows, padded_shape = _windows(data, self.kernel_size, self.stride, self.padding, fill)
        if kind == "max":
            output = windows.max(axis=(-2, -1))

            def distribute(grad: Array) -> Array:
                mask = windows == output[..., None, None]
                return grad[..., None, None] * mask / mask.sum(axis=(-2, -1), keepdims=True)
        else:
            output = windows.mean(axis=(-2, -1))

            def distribute(grad: Array) -> Array:
                return np.broadcast_to(grad[..., None, None] / np.prod(self.kernel_size), windows.shape)

        return Tensor._operation(
            output,
            (value, lambda grad: _fold(distribute(grad), value.shape, padded_shape, self.stride, self.padding)),
        )


class MaxPool2d(_Pool2d):
    def forward(self, value: Tensor) -> Tensor:
        return self._output(value, "max")


class AvgPool2d(_Pool2d):
    def forward(self, value: Tensor) -> Tensor:
        return self._output(value, "avg")
