import json
from pathlib import Path

import numpy as np
import pytest

from neutrino import Tensor, manual_seed, nn, optim
from neutrino.data import ArrayDataset, DataLoader
from neutrino.metrics import accuracy, perplexity
from neutrino.serialization import load_checkpoint, save_checkpoint
from neutrino.training import JSONLLogger, Trainer, evaluate


@pytest.mark.parametrize("kind", [optim.SGD, optim.Momentum, optim.Adam, optim.AdamW])
def test_optimizer_equations_and_state_roundtrip(kind: type[optim.Optimizer]) -> None:
    parameter = nn.Parameter(np.array([2.0, -1.0]))
    optimizer = kind([parameter], lr=0.1, weight_decay=0.2)
    gradient = np.array([3.0, 4.0])
    parameter.grad = gradient.copy()
    optimizer.step()
    coupled = gradient + np.array([0.4, -0.2])
    if kind is optim.AdamW:
        expected = np.array([2.0, -1.0]) * 0.98 - 0.1 * gradient / (np.abs(gradient) + 1e-8)
    elif kind is optim.Adam:
        expected = np.array([2.0, -1.0]) - 0.1 * coupled / (np.abs(coupled) + 1e-8)
    else:
        expected = np.array([2.0, -1.0]) - 0.1 * coupled
    np.testing.assert_allclose(parameter.data, expected)
    clone = nn.Parameter(parameter.data)
    restored = kind([clone])
    restored.load_state_dict(optimizer.state_dict())
    for update in (np.array([5.0, -0.5]), np.array([0.5, -1.0])):
        clone.grad = update.copy()
        parameter.grad = update.copy()
        restored.step()
        optimizer.step()
        np.testing.assert_array_equal(parameter.data, clone.data)
    restored.zero_grad()
    assert clone.grad is None


def test_invalid_gradient_rejected_before_any_parameter_is_updated() -> None:
    first = nn.Parameter([1.0])
    second = nn.Parameter([2.0])
    first.grad = np.array([1.0])
    second.grad = np.array([np.nan])
    with pytest.raises(FloatingPointError):
        optim.Adam([first, second]).step()
    np.testing.assert_array_equal(first.data, [1.0])


def test_accumulated_batches_match_full_uneven_batch() -> None:
    manual_seed(23)
    arrays = ArrayDataset(np.arange(15, dtype=np.float32).reshape(5, 3) / 10, [0, 1, 1, 0, 1])
    full = nn.Linear(3, 2)
    split = nn.Linear(3, 2)
    split.load_state_dict(full.state_dict())
    Trainer(full, optim.SGD(full.parameters(), lr=0.1)).fit(DataLoader(arrays, 5))
    logs = []
    Trainer(split, optim.SGD(split.parameters(), lr=0.1), accumulate_steps=3, log=logs.append).fit(
        DataLoader(arrays, 2)
    )
    for left, right in zip(split.parameters(), full.parameters(), strict=True):
        np.testing.assert_allclose(left.data, right.data, rtol=1e-6, atol=1e-7)
    assert [record["step"] for record in logs] == [1, 1]


def test_training_checkpoint_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    data = ArrayDataset(np.arange(40, dtype=np.float32).reshape(20, 2) / 20, np.tile([0, 1], 10))
    loader = DataLoader(data, batch_size=3, shuffle=True, seed=15)
    manual_seed(14)
    model = nn.Sequential(nn.Linear(2, 7), nn.Dropout(0.4), nn.Linear(7, 2))
    optimizer = optim.AdamW(model.parameters(), lr=0.02)
    path = tmp_path / "state.npz"
    log_path = tmp_path / "history.jsonl"
    trainer = Trainer(model, optimizer, log=JSONLLogger(log_path), clip_gradient=0.5)
    trainer.fit(loader, loader, epochs=1, checkpoint=path, metadata={"labels": [0, 1]})
    saved = load_checkpoint(path)
    expected = trainer.fit(loader, loader, epochs=1)[0]
    restored_model = nn.Sequential(nn.Linear(2, 7), nn.Dropout(0.4), nn.Linear(7, 2))
    restored_optimizer = optim.AdamW(restored_model.parameters())
    saved.restore(restored_model, restored_optimizer, restore_random=True)
    restarted = Trainer(restored_model, restored_optimizer, epoch=saved.epoch, step=saved.step, clip_gradient=0.5)
    assert restarted.fit(loader, loader, epochs=1)[0] == expected
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(restored_model.state_dict()[name], value)
    assert saved.metadata == {"labels": [0, 1]}
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert events[-1]["train"]["items"] == 20
    assert all(event["gradient_norm"] >= 0 for event in events if event["kind"] == "step")


def test_evaluation_preserves_mixed_modes_and_logs_batch_weights() -> None:
    model = nn.Sequential(nn.Linear(1, 2), nn.Dropout(0.2))
    model.train()
    tuple(model.children())[1].eval()
    data = ArrayDataset(np.ones((5, 1), dtype=np.float32), [0, 0, 0, 0, 1])
    result = evaluate(model, DataLoader(data, 2))
    assert result.items == 5
    assert model.training and not tuple(model.children())[1].training
    assert result.accuracy in (0.2, 0.8)
    assert accuracy(Tensor([[2.0, 1.0], [2.0, 0.0]]), [1, 1], top_k=2) == 1.0
    assert perplexity(0) == 1.0


def test_checkpoint_rejects_invalid_files_and_optimizer_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "broken.npz"
    path.write_text("garbage")
    with pytest.raises(ValueError, match="Invalid Neutrino checkpoint"):
        load_checkpoint(path)
    model = nn.Linear(2, 2)
    optimizer = optim.SGD(model.parameters())
    state = model.state_dict()
    save_checkpoint(path, model, optimizer)
    wrong_optimizer = optim.Adam(model.parameters())
    with pytest.raises(ValueError, match="Optimizer type"):
        load_checkpoint(path).restore(model, wrong_optimizer)
    for key, value in state.items():
        np.testing.assert_array_equal(value, model.state_dict()[key])


def test_optimizer_update_overflow_leaves_parameters_and_moments_intact() -> None:
    first = nn.Parameter([1.0])
    second = nn.Parameter([2.0])
    first.grad = np.array([1.0])
    second.grad = np.array([1e300])
    optimizer = optim.Adam([first, second])
    with pytest.raises(FloatingPointError):
        optimizer.step()
    np.testing.assert_array_equal(first.data, [1.0])
    np.testing.assert_array_equal(second.data, [2.0])
    assert optimizer.state_dict()["state"] == [{}, {}]


def test_low_precision_adam_moments_and_zero_gradient() -> None:
    parameter = nn.Parameter([1.0], dtype=np.float16)
    parameter.grad = np.zeros(1, dtype=np.float16)
    optimizer = optim.Adam([parameter])
    optimizer.step()
    np.testing.assert_array_equal(parameter.data, [1.0])
    state = optimizer.state_dict()
    assert state["state"][0]["second"].dtype == np.float32
    optim.Adam([parameter]).load_state_dict(state)


def test_scalar_parameter_optimizer_checkpoint(tmp_path: Path) -> None:
    class Scalar(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(np.asarray(2.0, dtype=np.float32))

    model = Scalar()
    optimizer = optim.Adam(model.parameters())
    (model.scale**2).backward()
    optimizer.step()
    state_path = tmp_path / "scalar.npz"
    save_checkpoint(state_path, model, optimizer)
    restored = Scalar()
    load_checkpoint(state_path).restore(restored, optim.Adam(restored.parameters()))
    assert restored.scale.item() == model.scale.item()
