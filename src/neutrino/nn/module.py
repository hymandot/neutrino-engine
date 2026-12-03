from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from numpy.typing import ArrayLike, DTypeLike

from ..tensor import Array, Tensor


class Parameter(Tensor):
    def __init__(self, data: ArrayLike | Tensor, *, dtype: DTypeLike = None) -> None:
        super().__init__(data, dtype=dtype, requires_grad=True)


class Module:
    def __init__(self) -> None:
        self.training = True
        self._buffers: dict[str, Tensor] = {}

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        return self.forward(*args, **kwargs)

    def children(self) -> Iterator[Module]:
        return (item for item in vars(self).values() if isinstance(item, Module))

    def _walk_modules(self) -> Iterator[Module]:
        seen: set[Module] = set()
        stack = [self]
        while stack:
            module = stack.pop()
            if module not in seen:
                seen.add(module)
                yield module
                stack.extend(module.children())

    def train(self, mode: bool = True) -> Module:
        for module in self._walk_modules():
            module.training = mode
        return self

    def eval(self) -> Module:
        return self.train(False)

    def register_buffer(self, name: str, value: Tensor) -> None:
        if not name.isidentifier() or hasattr(self, name) or value.requires_grad:
            raise ValueError(f"Invalid buffer registration: {name}")
        setattr(self, name, value)
        self._buffers[name] = value

    def _named_tensors(self, include_buffers: bool) -> Iterator[tuple[str, Tensor]]:
        seen_modules: set[Module] = set()
        seen_tensors: set[Tensor] = set()

        def visit(module: Module, prefix: str) -> Iterator[tuple[str, Tensor]]:
            if module in seen_modules:
                return
            seen_modules.add(module)
            for name, value in vars(module).items():
                if isinstance(value, Parameter) or (include_buffers and name in module._buffers):
                    if value not in seen_tensors:
                        seen_tensors.add(value)
                        yield prefix + name, value
                elif isinstance(value, Module):
                    yield from visit(value, f"{prefix}{name}.")

        return visit(self, "")

    def named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        return ((name, value) for name, value in self._named_tensors(False) if isinstance(value, Parameter))

    def parameters(self) -> Iterator[Parameter]:
        return (parameter for _, parameter in self.named_parameters())

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.zero_grad()

    def state_dict(self) -> dict[str, Array]:
        return {name: value.numpy() for name, value in self._named_tensors(True)}

    def load_state_dict(self, state: Mapping[str, Array]) -> None:
        registered = dict(self._named_tensors(True))
        if registered.keys() != state.keys():
            missing = sorted(registered.keys() - state.keys())
            unexpected = sorted(state.keys() - registered.keys())
            raise ValueError(f"State has missing keys {missing} and unexpected keys {unexpected}")
        for name, tensor in registered.items():
            if state[name].shape != tensor.shape or state[name].dtype != tensor.dtype:
                raise ValueError(f"State shape or dtype mismatch for {name}")
        for name, tensor in registered.items():
            tensor.assign(state[name])
            tensor.zero_grad()


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        super().__init__()
        for index, layer in enumerate(layers):
            setattr(self, str(index), layer)

    def forward(self, value: Tensor) -> Tensor:
        for layer in self.children():
            value = layer(value)
        return value
