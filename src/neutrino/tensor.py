from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

Array = NDArray[Any]
Axis = int | tuple[int, ...] | None
Pullback = Callable[[Array], Array]
_GRAD_ENABLED: ContextVar[bool] = ContextVar("grad_enabled", default=True)


@contextmanager
def no_grad() -> Iterator[None]:
    token = _GRAD_ENABLED.set(False)
    try:
        yield
    finally:
        _GRAD_ENABLED.reset(token)


def _axes(axis: Axis, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, Integral) else axis
    if any(not isinstance(item, Integral) or item < -ndim or item >= ndim for item in axes):
        raise ValueError(f"Invalid axes {axis} for {ndim} dimensions")
    normalized = tuple(item % ndim for item in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate reduction axes")
    return normalized


def _unbroadcast(gradient: Array, shape: tuple[int, ...]) -> Array:
    if gradient.ndim > len(shape):
        gradient = gradient.sum(axis=tuple(range(gradient.ndim - len(shape))))
    axes = tuple(
        axis
        for axis, (size, target) in enumerate(zip(gradient.shape, shape, strict=True))
        if target == 1 and size != 1
    )
    if axes:
        gradient = gradient.sum(axis=axes, keepdims=True)
    return gradient.reshape(shape)


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data: ArrayLike | Tensor, *, requires_grad: bool = False, dtype: DTypeLike = None) -> None:
        source = data.data if isinstance(data, Tensor) else data
        self._initialize(np.array(source, dtype=dtype, copy=True), requires_grad)

    def _initialize(self, array: Array, requires_grad: bool) -> None:
        if array.dtype.kind not in "bifu":
            raise TypeError(f"Unsupported tensor dtype {array.dtype}")
        if requires_grad and array.dtype.kind != "f":
            raise TypeError("Gradients require floating-point tensors")
        array.flags.writeable = False
        self._data = array
        self._requires_grad = requires_grad
        self._parents: tuple[tuple[Tensor, Pullback, int], ...] = ()
        self._version = 0
        self._retain_grad = False
        self.grad: Array | None = None

    @staticmethod
    def _operation(data: ArrayLike, *edges: tuple[Tensor, Pullback]) -> Tensor:
        parents = (
            tuple((tensor, pullback, tensor._version) for tensor, pullback in edges if tensor.requires_grad)
            if _GRAD_ENABLED.get()
            else ()
        )
        result = Tensor.__new__(Tensor)
        result._initialize(np.asarray(data), bool(parents))
        result._parents = parents
        return result

    @property
    def data(self) -> Array:
        return self._data.view()

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def size(self) -> int:
        return self._data.size

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._data.dtype

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Tensor({self._data!r}, requires_grad={self.requires_grad})"

    def item(self) -> bool | int | float:
        return self._data.item()

    def numpy(self) -> Array:
        return self._data.copy()

    def detach(self) -> Tensor:
        return Tensor._operation(self._data)

    def assign(self, value: ArrayLike) -> None:
        if self._parents:
            raise ValueError("Only leaf tensors can be assigned")
        array = np.array(value, dtype=self.dtype, copy=True)
        if array.shape != self.shape:
            raise ValueError(f"Expected shape {self.shape}, got {array.shape}")
        array.flags.writeable = False
        self._data = array
        self._version += 1

    def zero_grad(self) -> None:
        self.grad = None

    def retain_grad(self) -> None:
        if not self.requires_grad:
            raise ValueError("Cannot retain gradients on a tensor that does not require them")
        self._retain_grad = True

    def backward(
        self, gradient: ArrayLike | Tensor | None = None, *, inputs: Sequence[Tensor] | None = None
    ) -> None:
        if not self.requires_grad:
            raise ValueError("Cannot differentiate a tensor that does not require gradients")
        if gradient is None:
            if self.size != 1:
                raise ValueError("Provide an upstream gradient for a tensor with multiple elements")
            initial = np.ones(self.shape, dtype=self.dtype)
        else:
            initial = np.asarray(gradient.data if isinstance(gradient, Tensor) else gradient, dtype=self.dtype)
            if initial.shape != self.shape:
                raise ValueError(f"Expected gradient shape {self.shape}, got {initial.shape}")

        ordered: list[Tensor] = []
        seen: set[Tensor] = set()
        stack = [(self, False)]
        while stack:
            tensor, expanded = stack.pop()
            if expanded:
                ordered.append(tensor)
            elif tensor not in seen:
                seen.add(tensor)
                stack.append((tensor, True))
                for parent, _, version in tensor._parents:
                    if parent._version != version:
                        raise RuntimeError("A tensor was assigned after the forward pass")
                    stack.append((parent, False))

        selected = None if inputs is None else set(inputs)
        pending = {self: initial}
        for tensor in reversed(ordered):
            outgoing = pending.pop(tensor)
            retain = (not tensor._parents or tensor._retain_grad) if selected is None else tensor in selected
            if retain:
                tensor.grad = outgoing.copy() if tensor.grad is None else tensor.grad + outgoing
            for parent, pullback, _ in tensor._parents:
                contribution = np.asarray(pullback(outgoing), dtype=parent.dtype)
                if parent in pending:
                    pending[parent] = pending[parent] + contribution
                else:
                    pending[parent] = contribution

    def __add__(self, other: ArrayLike | Tensor) -> Tensor:
        right = _operand(other, self)
        return Tensor._operation(
            self._data + right._data,
            (self, lambda grad: _unbroadcast(grad, self.shape)),
            (right, lambda grad: _unbroadcast(grad, right.shape)),
        )

    __radd__ = __add__

    def __neg__(self) -> Tensor:
        return Tensor._operation(-self._data, (self, np.negative))

    def __sub__(self, other: ArrayLike | Tensor) -> Tensor:
        return self + -_operand(other, self)

    def __rsub__(self, other: ArrayLike | Tensor) -> Tensor:
        return _operand(other, self) + -self

    def __mul__(self, other: ArrayLike | Tensor) -> Tensor:
        right = _operand(other, self)
        left_data, right_data = self._data, right._data
        return Tensor._operation(
            left_data * right_data,
            (self, lambda grad: _unbroadcast(grad * right_data, self.shape)),
            (right, lambda grad: _unbroadcast(grad * left_data, right.shape)),
        )

    __rmul__ = __mul__

    def __truediv__(self, other: ArrayLike | Tensor) -> Tensor:
        right = _operand(other, self)
        left_data, right_data = self._data, right._data
        result = left_data / right_data
        return Tensor._operation(
            result,
            (self, lambda grad: _unbroadcast(grad / right_data, self.shape)),
            (right, lambda grad: _unbroadcast(-grad * result / right_data, right.shape)),
        )

    def __rtruediv__(self, other: ArrayLike | Tensor) -> Tensor:
        return _operand(other, self) / self

    def __pow__(self, exponent: ArrayLike | Tensor) -> Tensor:
        right = _operand(exponent, self)
        left_data, right_data = self._data, right._data
        result = np.power(left_data, right_data)

        def base_pullback(grad: Array) -> Array:
            safe_base = np.where(right_data == 0, 1, left_data)
            derivative = right_data * np.power(safe_base, right_data - 1)
            return _unbroadcast(grad * derivative, self.shape)

        def exponent_pullback(grad: Array) -> Array:
            safe_base = np.where((left_data == 0) & (right_data > 0), 1, left_data)
            derivative = result * np.log(safe_base)
            return _unbroadcast(grad * derivative, right.shape)

        return Tensor._operation(result, (self, base_pullback), (right, exponent_pullback))

    def __rpow__(self, base: ArrayLike | Tensor) -> Tensor:
        return _operand(base, self) ** self

    def __matmul__(self, other: ArrayLike | Tensor) -> Tensor:
        right = _operand(other, self)
        left_data, right_data = self._data, right._data
        result = left_data @ right_data
        a = left_data[None, :] if self.ndim == 1 else left_data
        b = right_data[:, None] if right.ndim == 1 else right_data

        def expanded(grad: Array) -> Array:
            if right.ndim == 1:
                grad = np.expand_dims(grad, -1)
            if self.ndim == 1:
                grad = np.expand_dims(grad, -2)
            return grad

        def left_pullback(grad: Array) -> Array:
            return _unbroadcast(expanded(grad) @ b.swapaxes(-1, -2), a.shape).reshape(self.shape)

        def right_pullback(grad: Array) -> Array:
            return _unbroadcast(a.swapaxes(-1, -2) @ expanded(grad), b.shape).reshape(right.shape)

        return Tensor._operation(result, (self, left_pullback), (right, right_pullback))

    def __rmatmul__(self, other: ArrayLike | Tensor) -> Tensor:
        return _operand(other, self) @ self

    def __getitem__(self, key: Any) -> Tensor:
        if isinstance(key, Tensor):
            key = key.data
        if isinstance(key, tuple):
            key = tuple(item.data if isinstance(item, Tensor) else item for item in key)
        if isinstance(key, np.ndarray | list):
            key = np.array(key, copy=True)
        if isinstance(key, tuple):
            key = tuple(np.array(item, copy=True) if isinstance(item, list | np.ndarray) else item for item in key)

        def pullback(grad: Array) -> Array:
            result = np.zeros(self.shape, dtype=grad.dtype)
            np.add.at(result, key, grad)
            return result

        return Tensor._operation(self._data[key], (self, pullback))

    def reshape(self, *shape: int | tuple[int, ...]) -> Tensor:
        target = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        return Tensor._operation(self._data.reshape(target), (self, lambda grad: grad.reshape(self.shape)))

    def transpose(self, *axes: int | tuple[int, ...]) -> Tensor:
        order = axes[0] if len(axes) == 1 and isinstance(axes[0], tuple) else axes
        order = order or tuple(reversed(range(self.ndim)))
        value = self._data.transpose(order)
        inverse = tuple(np.argsort(tuple(axis % self.ndim for axis in order)))
        return Tensor._operation(value, (self, lambda grad: grad.transpose(inverse)))

    def swapaxes(self, first: int, second: int) -> Tensor:
        return Tensor._operation(
            self._data.swapaxes(first, second), (self, lambda grad: grad.swapaxes(first, second))
        )

    def sum(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        axes = _axes(axis, self.ndim)
        result = self._data.sum(axis=axes, keepdims=keepdims)

        def pullback(grad: Array) -> Array:
            return np.broadcast_to(grad if keepdims else np.expand_dims(grad, axes), self.shape)

        return Tensor._operation(result, (self, pullback))

    def mean(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        axes = _axes(axis, self.ndim)
        result = self._data.mean(axis=axes, keepdims=keepdims)
        count = np.prod([self.shape[index] for index in axes], dtype=np.intp)

        def pullback(grad: Array) -> Array:
            return np.broadcast_to(grad if keepdims else np.expand_dims(grad, axes), self.shape) / count

        return Tensor._operation(result, (self, pullback))

    def max(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        axes = _axes(axis, self.ndim)
        values = self._data
        maxima = values.max(axis=axes, keepdims=True)
        result = maxima if keepdims else np.squeeze(maxima, axes)

        def pullback(grad: Array) -> Array:
            mask = values == maxima
            expanded = grad if keepdims else np.expand_dims(grad, axes)
            return expanded * mask / mask.sum(axis=axes, keepdims=True)

        return Tensor._operation(result, (self, pullback))

    def astype(self, dtype: DTypeLike) -> Tensor:
        value = self._data.astype(dtype)
        if value.dtype.kind != "f":
            return Tensor._operation(value)
        return Tensor._operation(value, (self, lambda grad: grad.astype(self.dtype)))

    def exp(self) -> Tensor:
        result = np.exp(self._data)
        return Tensor._operation(result, (self, lambda grad: grad * result))

    def log(self) -> Tensor:
        values = self._data
        return Tensor._operation(np.log(values), (self, lambda grad: grad / values))

    def sqrt(self) -> Tensor:
        result = np.sqrt(self._data)
        return Tensor._operation(result, (self, lambda grad: grad / (2 * result)))

    def tanh(self) -> Tensor:
        result = np.tanh(self._data)
        return Tensor._operation(result, (self, lambda grad: grad * (1 - result**2)))

    def abs(self) -> Tensor:
        values = self._data
        return Tensor._operation(np.abs(values), (self, lambda grad: grad * np.sign(values)))

    __abs__ = abs

    def clip(self, minimum: float, maximum: float) -> Tensor:
        if minimum > maximum:
            raise ValueError("Minimum must not exceed maximum")
        values = self._data
        return Tensor._operation(
            np.clip(values, minimum, maximum),
            (self, lambda grad: grad * (values >= minimum) * (values <= maximum)),
        )


def as_tensor(data: ArrayLike | Tensor) -> Tensor:
    return data if isinstance(data, Tensor) else Tensor(data)


def _operand(data: ArrayLike | Tensor, reference: Tensor) -> Tensor:
    if type(data) in (int, float, bool) and reference.dtype.kind == "f":
        return Tensor(data, dtype=reference.dtype)
    return as_tensor(data)


def where(condition: ArrayLike, first: ArrayLike | Tensor, second: ArrayLike | Tensor) -> Tensor:
    mask = np.array(condition, dtype=bool, copy=True)
    left, right = as_tensor(first), as_tensor(second)
    return Tensor._operation(
        np.where(mask, left.data, right.data),
        (left, lambda grad: _unbroadcast(np.where(mask, grad, 0), left.shape)),
        (right, lambda grad: _unbroadcast(np.where(mask, 0, grad), right.shape)),
    )


def concatenate(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    if not tensors:
        raise ValueError("Concatenation requires at least one tensor")
    values = np.concatenate([tensor.data for tensor in tensors], axis=axis)
    boundaries = np.cumsum([0, *(tensor.shape[axis] for tensor in tensors)])

    def edge(index: int, tensor: Tensor) -> tuple[Tensor, Pullback]:
        key = [slice(None)] * values.ndim
        key[axis] = slice(boundaries[index], boundaries[index + 1])
        slices = tuple(key)
        return tensor, lambda grad: grad[slices]

    return Tensor._operation(values, *(edge(index, tensor) for index, tensor in enumerate(tensors)))
