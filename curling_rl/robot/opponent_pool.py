"""Weighted sampling over multiple opponent policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from curling_rl.robot.base import Policy


@dataclass
class NamedPolicy:
    name: str
    policy: Policy
    weight: float


class OpponentPool:
    """Sample one opponent policy according to configured weights."""

    def __init__(self, policies: list[NamedPolicy], *, seed: int | None = None) -> None:
        if not policies:
            raise ValueError("policies cannot be empty.")
        w = np.array([max(0.0, float(p.weight)) for p in policies], dtype=np.float64)
        if float(np.sum(w)) <= 0.0:
            raise ValueError("At least one policy weight must be > 0.")
        self._policies = policies
        self._weights = w / np.sum(w)
        self._rng = np.random.default_rng(seed)

    def sample(self) -> NamedPolicy:
        idx = int(self._rng.choice(len(self._policies), p=self._weights))
        return self._policies[idx]

    def reset_all(self, *, seed: int | None = None) -> None:
        for i, p in enumerate(self._policies):
            p.policy.reset(seed=None if seed is None else seed + i)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        return self.sample().policy.act(obs, info)

