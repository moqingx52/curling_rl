"""Map API BESTSHOT semantics to CurlingMiniEnv actions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

MappingMode = Literal["delivery_offset", "centerline_offset", "target_x"]


@dataclass(frozen=True)
class BestShot:
    """API-level tactical output."""

    v0: float
    h0: float
    w0: float


def bestshot_target_x(
    h0: float,
    *,
    delivery_x: float,
    tee_x: float,
    mode: MappingMode = "centerline_offset",
    explicit_target_x: float | None = None,
) -> float:
    """Return world-space x that BESTSHOT is trying to hit."""
    if mode == "delivery_offset":
        return delivery_x + float(h0)
    if mode == "centerline_offset":
        return tee_x + float(h0)
    if mode == "target_x":
        if explicit_target_x is None:
            raise ValueError("explicit_target_x is required when mode='target_x'.")
        return float(explicit_target_x)
    raise ValueError(f"Unknown mapping mode: {mode}")


def bestshot_to_action(
    shot: BestShot,
    *,
    delivery: Sequence[float],
    tee: Sequence[float],
    angle_low: float,
    angle_high: float,
    mode: MappingMode = "centerline_offset",
    target_y: float | None = None,
    explicit_target_x: float | None = None,
) -> np.ndarray:
    """Convert (v0, h0, w0) to env action: (translational_velocity, angular_velocity, release_angle)."""
    delivery_x, delivery_y = float(delivery[0]), float(delivery[1])
    tee_x, tee_y = float(tee[0]), float(tee[1])
    aim_x = bestshot_target_x(
        shot.h0,
        delivery_x=delivery_x,
        tee_x=tee_x,
        mode=mode,
        explicit_target_x=explicit_target_x,
    )
    aim_y = tee_y if target_y is None else float(target_y)
    angle = math.atan2(aim_y - delivery_y, aim_x - delivery_x)
    angle = float(np.clip(angle, angle_low, angle_high))
    return np.array([float(shot.v0), float(shot.w0), angle], dtype=np.float32)

