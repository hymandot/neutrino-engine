import numpy as np
import pytest

from neutrino import Tensor, concatenate, no_grad, where
from neutrino.gradcheck import gradcheck


def test_diamond_graph_repeated_backward_and_new_graph() -> None:
    value = Tensor([2.0, -3.0], requires_grad=True)
    square = value * value
    square.retain_grad()
    result = (square * value + square).sum()
    result.backward()
    np.testing.assert_array_equal(value.grad, [16, 21])
    np.testing.assert_array_equal(square.grad, [3, -2])
    result.backward()
    np.testing.assert_array_equal(value.grad, [32, 42])
    value.zero_grad()
    value.mean().backward()
    np.testing.assert_array_equal(value.grad, [0.5, 0.5])


def test_non_scalar_upstream_and_long_graph() -> None:
    value = Tensor([4.0, 5.0], requires_grad=True)
    result = value
    for _ in range(1500):
        result = result + 1
    with pytest.raises(ValueError, match="upstream"):
        result.backward()
    with pytest.raises(ValueError, match="gradient shape"):
        result.backward(1.0)
    result.backward(Tensor([2.0, -1.0]))
    np.testing.assert_array_equal(value.grad, [2.0, -1.0])


def test_modes_assignment_and_array_ownership() -> None:
    source = np.asarray([1.0, 2.0], dtype=np.float32)
    leaf = Tensor(source, requires_grad=True)
    source[:] = 3
    np.testing.assert_array_equal(leaf.data, [1.0, 2.0])
    with pytest.raises(ValueError):
        leaf.data[0] = 7
    with no_grad():
        assert not (leaf * 2).requires_grad
        with no_grad():
            assert not leaf.sum().requires_grad
        assert not leaf.mean().requires_grad
    assert not leaf.detach().requires_grad
    assert (leaf * 2).dtype == np.float32
    result = (leaf * leaf).sum()
    with pytest.raises(ValueError, match="leaf"):
        result.assign(2.0)
    leaf.assign([3.0, 4.0])
    with pytest.raises(RuntimeError, match="after the forward"):
        result.backward()
    assert leaf.grad is None
    leaf.sum().backward()
    np.testing.assert_array_equal(leaf.grad, [1.0, 1.0])


@pytest.mark.parametrize(
    ("left_shape", "right_shape"),
    [((3,), (3,)), ((3,), (2, 3, 2)), ((2, 4, 3), (3,)), ((2, 1, 4, 3), (3, 3, 2))],
)
def test_numpy_matmul_broadcasting_gradients(left_shape: tuple[int, ...], right_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(4)
    left = rng.normal(size=left_shape)
    right = rng.normal(size=right_shape)
    np.testing.assert_allclose((Tensor(left) @ Tensor(right)).data, left @ right)
    check = gradcheck(lambda x, y: ((x @ y) ** 2).sum(), left, right)
    assert check.passed, check


def test_broadcast_division_power_and_shape_gradient() -> None:
    rng = np.random.default_rng(2)
    report = gradcheck(
        lambda x, y: (((2 / x + x / y + y**x).transpose(2, 0, 1) + 0.4).log()).mean((2, 0)).sum(),
        rng.uniform(0.5, 2.0, (2, 1, 3)),
        rng.uniform(0.5, 2.0, (1, 4, 1)),
    )
    assert report.passed, report
    scalar = Tensor(0.0, requires_grad=True)
    (scalar**0).backward()
    assert scalar.grad.item() == 0
    exponent = Tensor(2.0, requires_grad=True)
    (Tensor([0.0, 2.0]) ** exponent).sum().backward()
    np.testing.assert_allclose(exponent.grad, 4 * np.log(2))


def test_advanced_index_scatter_and_boolean_selection() -> None:
    value = Tensor(np.arange(12, dtype=np.float64).reshape(3, 4), requires_grad=True)
    indices = np.array([0, 0, 2])
    selected = value[indices, [1, 1, 3]]
    indices[:] = 1
    first = selected.sum()
    mask = np.array([True, False, True])
    second = value[mask, :2].sum()
    (first + second).backward()
    np.testing.assert_array_equal(value.grad, [[1, 3, 0, 0], [0, 0, 0, 0], [1, 1, 0, 1]])


def test_concat_where_maximum_ties_and_empty_axes() -> None:
    left = Tensor([[2.0, 2.0], [1.0, 3.0]], requires_grad=True)
    right = Tensor([[0.0], [4.0]], requires_grad=True)
    merged = concatenate([left, where([[True], [False]], right, right * 2)], axis=-1)
    assert merged.max(axis=1).data.tolist() == [2, 8]
    merged.max(axis=1).sum(axis=()).backward([1, 1])
    np.testing.assert_array_equal(left.grad, [[0.5, 0.5], [0, 0]])
    np.testing.assert_array_equal(right.grad, [[0], [2]])


def test_dtype_and_invalid_reduction_input_contracts() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        Tensor([1, 2], requires_grad=True)
    with pytest.raises(TypeError, match="Unsupported"):
        Tensor(["x"])
    with pytest.raises(ValueError, match="Duplicate"):
        Tensor(np.ones((2, 3))).sum((0, -2))
    with pytest.raises(ValueError, match="does not require"):
        Tensor(1.0).backward()
