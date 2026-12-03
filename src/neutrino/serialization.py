from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zipfile import BadZipFile

import numpy as np

from .nn import Module
from .optim import Optimizer
from .random import rng_state, set_rng_state
from .tensor import Array


@dataclass(frozen=True)
class Checkpoint:
    model: dict[str, Array]
    optimizer: dict[str, Any] | None
    metadata: dict[str, Any]
    epoch: int
    step: int
    random_state: dict[str, Any] | None

    def restore(self, model: Module, optimizer: Optimizer | None = None, *, restore_random: bool = False) -> None:
        if optimizer is not None and self.optimizer is None:
            raise ValueError("Checkpoint has no optimizer state")
        optimizer_before = optimizer.state_dict() if optimizer is not None else None
        random_before = rng_state() if restore_random and self.random_state is not None else None
        try:
            if random_before is not None and self.random_state is not None:
                set_rng_state(self.random_state)
            if optimizer is not None and self.optimizer is not None:
                optimizer.load_state_dict(self.optimizer)
            model.load_state_dict(self.model)
        except (KeyError, TypeError, ValueError, OverflowError):
            if optimizer is not None and optimizer_before is not None:
                optimizer.load_state_dict(optimizer_before)
            if random_before is not None:
                set_rng_state(random_before)
            raise


def save_checkpoint(
    path: str | Path,
    model: Module,
    optimizer: Optimizer | None = None,
    *,
    metadata: Mapping[str, Any] | None = None,
    epoch: int = 0,
    step: int = 0,
) -> None:
    destination = Path(path)
    if type(epoch) is not int or type(step) is not int or min(epoch, step) < 0:
        raise ValueError("Checkpoint counters must be nonnegative integers")
    arrays: dict[str, Array] = {}

    def pack(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            key = f"array_{len(arrays)}"
            arrays[key] = value
            return {"array": key}
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) for key in value):
                raise TypeError("Checkpoint mappings require string keys")
            return {"mapping": {key: pack(item) for key, item in value.items()}}
        if isinstance(value, list | tuple):
            return {"sequence": [pack(item) for item in value]}
        return value

    manifest = {
        "format": 1,
        "model": pack(model.state_dict()),
        "optimizer": pack(optimizer.state_dict()) if optimizer is not None else None,
        "metadata": pack(dict(metadata or {})),
        "epoch": epoch,
        "step": step,
        "random_state": rng_state(),
    }
    arrays["manifest"] = np.frombuffer(json.dumps(manifest, allow_nan=False).encode("utf-8"), dtype=np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: str | Path) -> Checkpoint:
    try:
        with np.load(path, allow_pickle=False) as archive:
            manifest = json.loads(archive["manifest"].tobytes())
            if type(manifest["format"]) is not int or manifest["format"] != 1:
                raise ValueError("Unsupported checkpoint format")

            def unpack(value: Any) -> Any:
                if not isinstance(value, dict):
                    return value
                if value.keys() == {"array"}:
                    return archive[value["array"]]
                if value.keys() == {"mapping"}:
                    return {key: unpack(item) for key, item in value["mapping"].items()}
                if value.keys() == {"sequence"}:
                    return [unpack(item) for item in value["sequence"]]
                raise ValueError("Invalid checkpoint entry")

            model = unpack(manifest["model"])
            optimizer = unpack(manifest["optimizer"])
            metadata = unpack(manifest["metadata"])
            epoch, step = manifest["epoch"], manifest["step"]
            random_state = manifest["random_state"]
            if (
                not isinstance(model, dict)
                or any(not isinstance(value, np.ndarray) for value in model.values())
                or not isinstance(metadata, dict)
                or (optimizer is not None and not isinstance(optimizer, dict))
                or (random_state is not None and not isinstance(random_state, dict))
                or type(epoch) is not int
                or type(step) is not int
                or min(epoch, step) < 0
            ):
                raise ValueError("Invalid checkpoint manifest")
            return Checkpoint(model, optimizer, metadata, epoch, step, random_state)
    except (BadZipFile, AttributeError, EOFError, KeyError, TypeError, UnicodeError, ValueError) as error:
        raise ValueError(f"Invalid Neutrino checkpoint {path}: {error}") from error
