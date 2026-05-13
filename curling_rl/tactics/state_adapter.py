"""Convert curling_rl observations to API tactic state layout."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np


def observation_to_xy16(obs: np.ndarray) -> List[List[float]]:
    """Flattened obs(64,) -> [[x, y], ...] length 16."""
    a = np.asarray(obs, dtype=np.float32).reshape(-1)
    if a.shape[0] != 64:
        raise ValueError(f"Expected obs shape (64,), got ({a.shape[0]},).")
    stones = a.reshape(16, 4)
    return [[float(stones[i, 0]), float(stones[i, 1])] for i in range(16)]


def reorder_state_list(
    state_list: Sequence[Sequence[float]],
    permutation: Iterable[int] | None = None,
) -> List[List[float]]:
    """Reorder 16-stone state list with a permutation for team-order alignment."""
    if len(state_list) != 16:
        raise ValueError("state_list must contain exactly 16 stones.")
    if permutation is None:
        return [[float(x), float(y)] for x, y in state_list]
    perm = [int(i) for i in permutation]
    if len(perm) != 16:
        raise ValueError("permutation must contain 16 indices.")
    if sorted(perm) != list(range(16)):
        raise ValueError("permutation must be a bijection over range(16).")
    return [[float(state_list[i][0]), float(state_list[i][1])] for i in perm]


def state_list_from_obs(
    obs: np.ndarray,
    *,
    permutation: Iterable[int] | None = None,
) -> List[List[float]]:
    """One-shot helper: obs -> API-compatible state_list."""
    return reorder_state_list(observation_to_xy16(obs), permutation=permutation)

