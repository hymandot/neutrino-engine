from copy import deepcopy
from typing import Any

import numpy as np

_generator = np.random.default_rng()


def manual_seed(seed: int) -> None:
    global _generator
    _generator = np.random.default_rng(seed)


def rng() -> np.random.Generator:
    return _generator


def rng_state() -> dict[str, Any]:
    return deepcopy(_generator.bit_generator.state)


def set_rng_state(state: dict[str, Any]) -> None:
    _generator.bit_generator.state = state
