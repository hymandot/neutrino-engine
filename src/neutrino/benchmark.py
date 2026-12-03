from __future__ import annotations

import os
import platform
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns
from typing import Any

import numpy as np

from .nn import functional
from .nn.spatial import conv2d
from .tensor import Array, Tensor


@dataclass(frozen=True)
class Workload:
    name: str
    inputs: tuple[Array, ...]
    neutrino: Callable[..., Tensor]
    torch: Callable[..., Any]


def _workloads(seed: int, torch: Any) -> list[Workload]:
    rng = np.random.default_rng(seed)
    convolution_input = rng.normal(size=(8, 3, 20, 20))
    convolution_weights = rng.normal(scale=0.1, size=(8, 3, 3, 3))
    convolution_bias = rng.normal(scale=0.1, size=8)
    queries, keys, values = (rng.normal(size=(4, 4, 32, 16)) for _ in range(3))
    causal = np.tril(np.ones((32, 32), dtype=bool))
    torch_mask = torch.from_numpy(causal)

    def neutrino_mlp(features: Tensor, first: Tensor, second: Tensor) -> Tensor:
        return ((functional.gelu(features @ first) @ second) ** 2).mean()

    def torch_mlp(features: Any, first: Any, second: Any) -> Any:
        return (torch.nn.functional.gelu(features @ first, approximate="tanh") @ second).square().mean()

    def neutrino_convolution(features: Tensor, weights: Tensor, bias: Tensor) -> Tensor:
        return (functional.relu(conv2d(features, weights, bias, padding=1)) ** 2).mean()

    def torch_convolution(features: Any, weights: Any, bias: Any) -> Any:
        return torch.nn.functional.conv2d(features, weights, bias, padding=1).relu().square().mean()

    def neutrino_attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        scores = query @ key.swapaxes(-1, -2) / 4
        return ((functional.softmax(scores, mask=causal) @ value) ** 2).mean()

    def torch_attention(query: Any, key: Any, value: Any) -> Any:
        scores = (query @ key.transpose(-1, -2) / 4).masked_fill(~torch_mask, -torch.inf)
        return (scores.softmax(-1) @ value).square().mean()

    return [
        Workload(
            "dense_gelu",
            (
                rng.normal(size=(96, 128)),
                rng.normal(scale=0.1, size=(128, 128)),
                rng.normal(scale=0.1, size=(128, 32)),
            ),
            neutrino_mlp,
            torch_mlp,
        ),
        Workload(
            "conv2d_relu",
            (convolution_input, convolution_weights, convolution_bias),
            neutrino_convolution,
            torch_convolution,
        ),
        Workload("causal_attention", (queries, keys, values), neutrino_attention, torch_attention),
    ]


def _measure(function: Callable[[], Any], warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        function()
    durations = []
    for _ in range(repeats):
        started = perf_counter_ns()
        function()
        durations.append((perf_counter_ns() - started) / 1e6)
    return {"median_ms": median(durations), "min_ms": min(durations), "max_ms": max(durations)}


def run_benchmarks(seed: int = 42, warmup: int = 3, repeats: int = 10, threads: int = 1) -> dict[str, Any]:
    if min(seed, warmup) < 0 or min(repeats, threads) < 1:
        raise ValueError("Invalid benchmark seed, warmup, repeats, or thread count")
    try:
        import torch
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError as error:
        raise RuntimeError("Install the optional benchmark requirements to compare against CPU PyTorch") from error

    workloads = _workloads(seed, torch)
    results = []
    previous_threads = torch.get_num_threads()
    try:
        with threadpool_limits(limits=threads), torch.backends.nnpack.flags(enabled=False):
            torch.set_num_threads(threads)
            pools = [
                {key: pool[key] for key in ("user_api", "internal_api", "num_threads", "version")}
                for pool in threadpool_info()
            ]
            for workload in workloads:

                def neutrino_step(case: Workload = workload) -> tuple[Tensor, tuple[Array, ...]]:
                    tensors = tuple(Tensor(data, requires_grad=True) for data in case.inputs)
                    result = case.neutrino(*tensors)
                    result.backward()
                    return result, tuple(tensor.grad for tensor in tensors)

                def torch_step(case: Workload = workload) -> tuple[Any, tuple[Any, ...]]:
                    tensors = tuple(
                        torch.tensor(data, dtype=torch.float64, requires_grad=True) for data in case.inputs
                    )
                    result = case.torch(*tensors)
                    result.backward()
                    return result, tuple(tensor.grad for tensor in tensors)

                neutrino_value, gradients = neutrino_step()
                torch_value, torch_gradients = torch_step()
                expected = [gradient.detach().numpy() for gradient in torch_gradients]
                np.testing.assert_allclose(neutrino_value.item(), torch_value.item(), rtol=1e-8, atol=1e-10)
                for actual, reference in zip(gradients, expected, strict=True):
                    np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-10)
                results.append(
                    {
                        "workload": workload.name,
                        "input_shapes": [array.shape for array in workload.inputs],
                        "absolute_loss_error": abs(neutrino_value.item() - torch_value.item()),
                        "max_absolute_gradient_error": max(
                            float(np.max(np.abs(actual - reference)))
                            for actual, reference in zip(gradients, expected, strict=True)
                        ),
                        "neutrino": _measure(neutrino_step, warmup, repeats),
                        "pytorch": _measure(torch_step, warmup, repeats),
                    }
                )
    finally:
        torch.set_num_threads(previous_threads)
    return {
        "seed": seed,
        "warmup": warmup,
        "repeats": repeats,
        "threads": threads,
        "dtype": "float64",
        "device": "cpu",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "torch_nnpack": False,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus_visible": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "thread_pools": pools,
        "results": results,
    }
