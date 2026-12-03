import numpy as np
import pytest

from neutrino import Tensor, nn, optim
from neutrino.benchmark import run_benchmarks


@pytest.mark.torch
def test_benchmark_checks_three_workloads_against_torch() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("threadpoolctl")
    report = run_benchmarks(seed=12, warmup=1, repeats=2, threads=1)
    assert {item["workload"] for item in report["results"]} == {"dense_gelu", "conv2d_relu", "causal_attention"}
    for item in report["results"]:
        assert item["max_absolute_gradient_error"] < 1e-9
        assert item["absolute_loss_error"] < 1e-9
        assert item["pytorch"]["median_ms"] > 0
        assert item["neutrino"]["median_ms"] > 0


@pytest.mark.torch
def test_cross_entropy_and_batch_norm_forward_and_backward_match_torch() -> None:
    torch = pytest.importorskip("torch")
    inputs = np.random.default_rng(3).normal(size=(4, 3, 2))
    expected_input = torch.tensor(inputs, dtype=torch.float64, requires_grad=True)
    expected_norm = torch.nn.BatchNorm1d(3, dtype=torch.float64)
    expected = expected_norm(expected_input)
    value = Tensor(inputs, requires_grad=True)
    actual_norm = nn.BatchNorm1d(3, dtype=np.float64)
    output = actual_norm(value)
    np.testing.assert_allclose(output.data, expected.detach().numpy(), atol=1e-12)
    labels = np.array([[0, 1], [2, 1], [1, 2], [2, 0]])
    loss = nn.functional.cross_entropy(output.swapaxes(1, 2), labels)
    expected_loss = torch.nn.functional.cross_entropy(expected, torch.tensor(labels))
    loss.backward()
    expected_loss.backward()
    assert loss.item() == pytest.approx(expected_loss.item(), abs=1e-12)
    np.testing.assert_allclose(value.grad, expected_input.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(actual_norm.running_var.data, expected_norm.running_var.numpy(), atol=1e-12)


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["sgd", "momentum", "adam", "adamw"])
def test_optimizer_updates_match_torch(kind: str) -> None:
    torch = pytest.importorskip("torch")
    values = np.array([1.0, -2.0, 0.04])
    parameter = nn.Parameter(values)
    reference = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    if kind in ("sgd", "momentum"):
        optimizer = (optim.SGD if kind == "sgd" else optim.Momentum)([parameter], lr=0.02, weight_decay=0.1)
        expected = torch.optim.SGD(
            [reference], lr=0.02, weight_decay=0.1, momentum=0.9 if kind == "momentum" else 0
        )
    else:
        optimizer = (optim.Adam if kind == "adam" else optim.AdamW)([parameter], lr=0.02, weight_decay=0.1)
        expected = (torch.optim.Adam if kind == "adam" else torch.optim.AdamW)(
            [reference], lr=0.02, weight_decay=0.1
        )
    for gradient in ([2.0, 3.0, -1.0], [1.0, -1.0, 3.0], [-2.0, 1.0, 0.0]):
        parameter.grad = np.array(gradient, dtype=np.float64)
        reference.grad = torch.tensor(gradient, dtype=torch.float64)
        optimizer.step()
        expected.step()
        np.testing.assert_allclose(parameter.data, reference.detach().numpy(), rtol=1e-12, atol=1e-12)
