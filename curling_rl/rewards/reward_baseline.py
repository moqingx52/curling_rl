"""Dense baseline rewards (human-style shaping) for CurlingMiniEnv."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from curling_rl.bindings.dc_loader import StoneCoordinate, StoneSlot


def _stone_to_vec(stone: StoneSlot) -> np.ndarray:
    return np.array(
        [
            stone.position.x,
            stone.position.y,
            stone.translational_velocity.x,
            stone.translational_velocity.y,
        ],
        dtype=np.float32,
    )


def stones_to_observation(stones: StoneCoordinate) -> np.ndarray:
    """Flatten 16 stones x (px, py, vx, vy) -> shape (64,)."""
    parts = [_stone_to_vec(stones.stones[i]) for i in range(16)]
    return np.concatenate(parts, axis=0)


def distance_to_tee(stone: StoneSlot, tee: Tuple[float, float]) -> float:
    dx = stone.position.x - tee[0]
    dy = stone.position.y - tee[1]
    return float(math.hypot(dx, dy))


def baseline_reward(
    *,
    stones_after: StoneCoordinate,
    shot_velocity: float,
    tee: Tuple[float, float],
    tee_weight: float = 1.0,
    velocity_penalty: float = 0.01,
    house_radii: Tuple[float, float, float, float] = (0.15, 0.61, 1.22, 1.83),
    outside_house_penalty: float = 0.5,
    moving_stone_index: int = 0,
) -> Tuple[float, Dict[str, Any]]:
    """Return (total_reward, component_dict).

    Primary signal: negative distance of the moving stone to tee after physics
    (only meaningful if the stone is in the house).
    Secondary: small penalty on shot speed to prefer gentler shots when distances tie.
    """
    stone = stones_after.stones[moving_stone_index]
    dist = distance_to_tee(stone, tee)
    button_r, two_ft_r, four_ft_r, six_ft_r = house_radii
    in_house = dist <= six_ft_r
    # Dense shaping inside house, explicit penalty outside house.
    dense = -tee_weight * dist if in_house else -outside_house_penalty
    # Ring bonus makes the reward align with real scoring area granularity.
    if in_house:
        if dist <= button_r:
            ring_bonus = 1.00
        elif dist <= two_ft_r:
            ring_bonus = 0.60
        elif dist <= four_ft_r:
            ring_bonus = 0.30
        else:
            ring_bonus = 0.10
    else:
        ring_bonus = 0.0
    vpen = -velocity_penalty * abs(shot_velocity)
    total = dense + ring_bonus + vpen
    return total, {
        "dense_to_tee": dense,
        "distance_to_tee": dist,
        "in_house": in_house,
        "ring_bonus": ring_bonus,
        "velocity_penalty": vpen,
    }


def off_sheet_penalty(stones: StoneCoordinate, sheet_half_width: float) -> float:
    """Light penalty if any stone is far outside sheet width (|x| > width)."""
    pen = 0.0
    for i in range(16):
        if abs(stones.stones[i].position.x) > sheet_half_width + 2.0:
            pen += 0.05
    return pen
