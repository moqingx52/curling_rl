"""Stable-Baselines3 policy wrapper for ``FlattenGameObservation`` (64 + 7) game env."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Dict, Optional

import numpy as np

from curling_rl.robot.base import Policy


class SB3GamePolicy(Policy):
    """Concatenate flat stones ``(64,)`` + ``info['context']`` ``(7,)`` then ``model.predict``."""

    def __init__(self, model: Any, *, obs_transform: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        self._model = model
        self._obs_transform = obs_transform

    def reset(self, *, seed: Optional[int] = None) -> None:
        del seed

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        context = np.asarray(info.get("context", []), dtype=np.float32).reshape(-1)
        if context.size > 0:
            x = np.concatenate([x, context], axis=0).astype(np.float32)
        if self._obs_transform is not None:
            x = np.asarray(self._obs_transform(x), dtype=np.float32).reshape(-1)
        a, _ = self._model.predict(x, deterministic=True)
        return np.asarray(a, dtype=np.float32).reshape(-1)
