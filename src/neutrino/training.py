from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data import DataLoader
from .metrics import accuracy
from .nn import Module
from .nn.functional import cross_entropy
from .optim import Optimizer
from .serialization import save_checkpoint
from .tensor import Tensor, no_grad

Loss = Callable[[Tensor, Tensor], Tensor]
Metric = Callable[[Tensor, Tensor], float]
BatchLoader = DataLoader[Any, tuple[Tensor, Tensor]]


@dataclass(frozen=True)
class Evaluation:
    loss: float
    accuracy: float | None
    items: int


class JSONLLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: Mapping[str, Any]) -> None:
        line = json.dumps(dict(event), allow_nan=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def _loss_value(loss: Tensor) -> float:
    if loss.ndim != 0:
        raise ValueError("Training and evaluation require a scalar mean loss")
    value = float(loss.item())
    if not math.isfinite(value):
        raise FloatingPointError("Loss became nonfinite")
    return value


def evaluate(
    model: Module, loader: BatchLoader, *, loss: Loss = cross_entropy, metric: Metric | None = accuracy
) -> Evaluation:
    modes = [(module, module.training) for module in model._walk_modules()]
    total_loss, total_metric, items = 0.0, 0.0, 0
    try:
        model.eval()
        with no_grad():
            for inputs, targets in loader:
                predictions = model(inputs)
                count = targets.size
                total_loss += _loss_value(loss(predictions, targets)) * count
                if metric is not None:
                    total_metric += metric(predictions, targets) * count
                items += count
    finally:
        for module, training in modes:
            module.training = training
    if not items:
        raise ValueError("Evaluation loader is empty")
    return Evaluation(total_loss / items, total_metric / items if metric is not None else None, items)


class Trainer:
    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        *,
        loss: Loss = cross_entropy,
        metric: Metric | None = accuracy,
        clip_gradient: float | None = None,
        accumulate_steps: int = 1,
        log: Callable[[Mapping[str, Any]], None] | None = None,
        epoch: int = 0,
        step: int = 0,
    ) -> None:
        if min(accumulate_steps, epoch + 1, step + 1) < 1:
            raise ValueError("Invalid accumulation count, epoch, or step")
        if clip_gradient is not None and (not math.isfinite(clip_gradient) or clip_gradient <= 0):
            raise ValueError("Gradient clipping threshold must be finite and positive")
        self.model = model
        self.optimizer = optimizer
        self.loss = loss
        self.metric = metric
        self.clip_gradient = clip_gradient
        self.accumulate_steps = accumulate_steps
        self.log = log
        self.epoch = epoch
        self.step = step

    def _apply_gradients(self, weight: int) -> float:
        gradients = []
        for parameter in self.optimizer.parameters:
            if parameter.grad is not None:
                parameter.grad /= weight
                gradients.append(parameter.grad)
        norm = math.hypot(*(float(np.linalg.norm(gradient.astype(np.float64))) for gradient in gradients))
        if not math.isfinite(norm):
            raise FloatingPointError("Gradient norm became nonfinite")
        if self.clip_gradient is not None and norm > self.clip_gradient:
            scale = self.clip_gradient / norm
            for gradient in gradients:
                gradient *= scale
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.step += 1
        return norm

    def _train_epoch(self, loader: BatchLoader) -> Evaluation:
        self.model.train()
        self.optimizer.zero_grad()
        items, window_items = 0, 0
        total_loss = total_metric = window_loss = window_metric = 0.0
        for batch, (inputs, targets) in enumerate(loader.batches(self.epoch), start=1):
            predictions = self.model(inputs)
            loss = self.loss(predictions, targets)
            count = targets.size
            if not count:
                raise ValueError("Training targets are empty")
            weighted_loss = _loss_value(loss) * count
            weighted_metric = self.metric(predictions, targets) * count if self.metric is not None else 0.0
            loss.backward(np.asarray(count, dtype=loss.dtype))
            items += count
            window_items += count
            window_loss += weighted_loss
            window_metric += weighted_metric
            total_loss += weighted_loss
            total_metric += weighted_metric
            if batch % self.accumulate_steps == 0 or batch == len(loader):
                gradient_norm = self._apply_gradients(window_items)
                if self.log is not None:
                    self.log(
                        {
                            "kind": "step",
                            "epoch": self.epoch + 1,
                            "step": self.step,
                            "batch": batch,
                            "batches": len(loader),
                            "loss": window_loss / window_items,
                            "accuracy": window_metric / window_items if self.metric is not None else None,
                            "gradient_norm": gradient_norm,
                            "learning_rate": self.optimizer.lr,
                        }
                    )
                window_items = 0
                window_loss = window_metric = 0.0
        if not items:
            raise ValueError("Training loader is empty")
        return Evaluation(total_loss / items, total_metric / items if self.metric is not None else None, items)

    def fit(
        self,
        training: BatchLoader,
        validation: BatchLoader | None = None,
        *,
        epochs: int = 1,
        checkpoint: str | Path | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if epochs < 1:
            raise ValueError("Epoch count must be positive")
        history = []
        for _ in range(epochs):
            trained = self._train_epoch(training)
            validated = (
                evaluate(self.model, validation, loss=self.loss, metric=self.metric)
                if validation is not None
                else None
            )
            self.epoch += 1
            record = {
                "kind": "epoch",
                "epoch": self.epoch,
                "step": self.step,
                "train": asdict(trained),
                "validation": asdict(validated) if validated is not None else None,
            }
            if checkpoint is not None:
                save_checkpoint(
                    checkpoint, self.model, self.optimizer, metadata=metadata, epoch=self.epoch, step=self.step
                )
            if self.log is not None:
                self.log(record)
            history.append(record)
        return history
