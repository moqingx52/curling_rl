"""Observation wrappers for game env compatibility."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FlattenGameObservation(gym.ObservationWrapper):
    """Flatten {'stones': (16,4), 'context': (7,)} into one vector."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        size = 16 * 4 + 7
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(size,), dtype=np.float32)

    def observation(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        stones = np.asarray(observation["stones"], dtype=np.float32).reshape(-1)
        context = np.asarray(observation["context"], dtype=np.float32).reshape(-1)
        return np.concatenate([stones, context], axis=0).astype(np.float32)

