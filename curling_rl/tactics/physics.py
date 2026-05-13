"""Utilities for checking API lookup-table physics against FCV1 behavior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class PhysicsGapStats:
    speeds: np.ndarray
    predicted_y: np.ndarray
    simulated_y: np.ndarray

    @property
    def mae(self) -> float:
        return float(np.mean(np.abs(self.predicted_y - self.simulated_y)))

    @property
    def max_abs(self) -> float:
        return float(np.max(np.abs(self.predicted_y - self.simulated_y)))


def summarize_gap(stats: PhysicsGapStats) -> str:
    """Compact note for logs or experiment reports."""
    return (
        "API lookup vs FCV1: "
        f"n={stats.speeds.shape[0]} mae_y={stats.mae:.4f}m max_abs_y={stats.max_abs:.4f}m. "
        "If gap is large, consider re-fitting API lookup tables on FCV1 rollouts."
    )


def make_centerline_action_batch(
    speeds: Sequence[float],
    *,
    angle: float,
    angular_velocity: float = 0.0,
) -> np.ndarray:
    """Batch helper for FCV1 probing scripts."""
    out = np.zeros((len(speeds), 3), dtype=np.float32)
    out[:, 0] = np.asarray(list(speeds), dtype=np.float32)
    out[:, 1] = float(angular_velocity)
    out[:, 2] = float(angle)
    return out

