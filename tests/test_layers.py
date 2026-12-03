import numpy as np
import pytest

from neutrino import Tensor, manual_seed, nn
from neutrino.gradcheck import gradcheck
from neutrino.nn import functional as F


def test_convolution_strides_padding_forward_and_gradients() -> None:
    layer = nn.Conv2d(1, 1, (2, 3), stride=(1, 2), padding=(1, 0), dtype=np.float64)
    layer.weight.assign(np.arange(1.0, 7.0).reshape(1, 1, 2, 3))
    layer.bias.assign([0.5])
    array = np.arange(15.0).reshape(1, 1, 3, 5)
    value = Tensor(array, requires_grad=True)
    padded = np.pad(array, ((0, 0), (0, 0), (1, 1), (0, 0)))
    expected = np.array(
        [
            [np.sum(padded[0, 0, y : y + 2, x : x + 3] * layer.weight.data[0, 0]) + 0.5 for x in (0, 2)]
            for y in range(4)
        ]
    )
    output = layer(value)
    np.testing.assert_allclose(output.data[0, 0], expected)
    output.mean().backward()
    np.testing.assert_allclose(layer.bias.grad, [1])
    check = gradcheck(lambda inputs: (layer(inputs) ** 2).mean(), array)
    assert check.passed, check

    initial = layer.weight.numpy()
    weights = initial.copy()
    epsilon = 1e-6
    weights[0, 0, 0, 0] += epsilon
    layer.weight.assign(weights)
    higher = layer(Tensor(array)).mean().item()
    weights[0, 0, 0, 0] -= 2 * epsilon
    layer.weight.assign(weights)
    lower = layer(Tensor(array)).mean().item()
    assert layer.weight.grad[0, 0, 0, 0] == pytest.approx((higher - lower) / (2 * epsilon), abs=1e-7)


def test_pooling_overlapping_gradients_and_padding() -> None:
    data = Tensor([[[[1.0, 2.0, 3.0], [4.0, 9.0, 3.0], [2.0, 3.0, 5.0]]]], requires_grad=True)
    peak = nn.MaxPool2d(2, stride=1)(data)
    np.testing.assert_array_equal(peak.data, np.full((1, 1, 2, 2), 9))
    peak.sum().backward()
    expected = np.zeros((1, 1, 3, 3))
    expected[0, 0, 1, 1] = 4
    np.testing.assert_array_equal(data.grad, expected)
    report = gradcheck(lambda value: nn.AvgPool2d((2, 3), stride=1, padding=1)(value).sum(), data)
    assert report.passed
    negative = nn.MaxPool2d(2, stride=1, padding=1)(Tensor([[[[-2.0]]]]))
    np.testing.assert_array_equal(negative.data, np.full((1, 1, 2, 2), -2.0))


def test_embeddings_scatter_repeated_ids() -> None:
    embedding = nn.Embedding(4, 3)
    embedding(Tensor([[0, 0, 2], [3, 2, 0]])).sum().backward()
    np.testing.assert_array_equal(embedding.weight.grad, [[3] * 3, [0] * 3, [2] * 3, [1] * 3])
    with pytest.raises(ValueError, match="out of range"):
        embedding(Tensor([-1]))
    with pytest.raises(TypeError, match="integers"):
        embedding(Tensor([1.0]))


def test_normalization_gradients_and_running_statistics() -> None:
    generator = np.random.default_rng(0)
    inputs = generator.normal(size=(3, 2, 2, 2))
    layer = nn.BatchNorm2d(2, momentum=1.0, dtype=np.float64)
    result = layer(Tensor(inputs))
    axes = (0, 2, 3)
    np.testing.assert_allclose(result.data.mean(axes), 0, atol=1e-12)
    np.testing.assert_allclose(layer.running_mean.data, inputs.mean(axes))
    np.testing.assert_allclose(layer.running_var.data, inputs.var(axes, ddof=1))
    assert set(layer.state_dict()) == {"weight", "bias", "running_var", "running_mean"}
    report = gradcheck(lambda value: (layer(value) ** 3).mean(), inputs)
    assert report.passed, report
    layer(Tensor(inputs))
    layer.eval()
    expected = (inputs - inputs.mean(axes, keepdims=True)) / np.sqrt(
        inputs.var(axes, ddof=1, keepdims=True) + 1e-5
    )
    np.testing.assert_allclose(layer(Tensor(inputs)).data, expected)
    norm = nn.LayerNorm((2, 2), dtype=np.float64)
    report = gradcheck(lambda value: (norm(value) ** 3).mean(), inputs)
    assert report.passed, report
    with pytest.raises(ValueError, match="at least two"):
        nn.BatchNorm1d(2)(Tensor([[1.0, 2.0]]))


def test_dropout_eval_and_reproducible_training_gradient() -> None:
    layer = nn.Dropout(0.5)
    data = Tensor(np.ones((4, 10)), requires_grad=True)
    manual_seed(173)
    training = layer(data)
    assert set(np.unique(training.data)) == {0, 2}
    manual_seed(173)
    np.testing.assert_array_equal(layer(data).data, training.data)
    training.sum().backward()
    np.testing.assert_array_equal(data.grad, training.data)
    layer.eval()
    assert layer(data) is data


def test_causal_and_cross_attention_gradient_with_mask() -> None:
    manual_seed(2)
    layer = nn.MultiHeadAttention(4, 2, dtype=np.float64).eval()
    generator = np.random.default_rng(20)
    inputs = generator.normal(size=(1, 4, 4))
    changed = inputs.copy()
    changed[0, 3, :] += 50
    original = layer(Tensor(inputs), causal=True).data
    np.testing.assert_allclose(original[:, :3], layer(Tensor(changed), causal=True).data[:, :3])
    keys = generator.normal(size=(1, 2, 4))
    values = generator.normal(size=(1, 2, 4))
    mask = np.array([[[True, True], [True, False], [False, False], [False, True]]])
    result = layer(Tensor(inputs), Tensor(keys), Tensor(values), mask=mask)
    np.testing.assert_array_equal(result.data[0, 2], np.zeros(4))
    check = gradcheck(lambda x, k, v: (layer(x, k, v, mask=mask) ** 2).mean(), inputs, keys, values)
    assert check.passed, check


@pytest.mark.parametrize("activation", [nn.ReLU, nn.GELU, nn.Sigmoid, nn.Tanh, nn.Softmax])
def test_activation_numerical_gradient(activation: type[nn.Module]) -> None:
    value = np.array([[-7.0, -0.2, 0.1, 0.8], [0.4, 1.0, 2.0, 3.0]])
    report = gradcheck(lambda x: (activation()(x) ** 2).mean(), value)
    assert report.passed, report


def test_masked_softmax_extreme_logits() -> None:
    logits = Tensor([[10000.0, 9999.0, 9000.0], [1000.0, 2000.0, 3000.0]], requires_grad=True)
    probabilities = F.softmax(logits, mask=[[True, True, False], [False, False, False]])
    np.testing.assert_allclose(probabilities.data.sum(-1), [1.0, 0.0])
    probabilities.sum().backward()
    np.testing.assert_allclose(logits.grad, 0, atol=1e-15)


def test_losses_reductions_and_gradient() -> None:
    labels = np.array([[1, 0], [1, 2]])
    logits = np.arange(12.0).reshape(2, 2, 3)
    report = gradcheck(lambda value: F.cross_entropy(value, labels), logits)
    assert report.passed, report
    reduction = F.cross_entropy(Tensor(logits), labels, "none")
    assert reduction.shape == labels.shape
    assert reduction.sum().item() == pytest.approx(F.cross_entropy(Tensor(logits), labels, "sum").item())
    loss = F.cross_entropy(Tensor([[10000.0, -10000.0]]), [0])
    assert loss.item() == pytest.approx(0)
    with pytest.raises(ValueError, match="out of range"):
        F.cross_entropy(Tensor(logits), [[3, 0], [1, 2]])
    report = gradcheck(lambda x: F.binary_cross_entropy(x, [1, 0], from_logits=True), [100.0, -100.0])
    assert report.passed, report
    report = gradcheck(lambda x: F.binary_cross_entropy(x, [1.0, 0.0]), [0.3, 0.8])
    assert report.passed, report
    assert F.mse_loss(Tensor([1.0, 3.0]), [0.0, 1.0]).item() == pytest.approx(2.5)


def test_module_tracks_shared_parameters_once_and_checks_state() -> None:
    layer = nn.Linear(2, 3)
    model = nn.Sequential(layer, layer)
    assert [name for name, _ in model.named_parameters()] == ["0.weight", "0.bias"]
    model.eval()
    assert not layer.training
    snapshot = model.state_dict()
    modified = model.state_dict()
    modified["0.weight"] = modified["0.weight"].astype(np.float64)
    with pytest.raises(ValueError, match="dtype"):
        model.load_state_dict(modified)
    np.testing.assert_array_equal(snapshot["0.weight"], model.state_dict()["0.weight"])
