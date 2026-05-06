"""Rule-based policy: aim from delivery toward tee (zero training)."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from curling_rl.robot.base import Policy


class TeeGreedyPolicy(Policy):
    """Always shoot toward ``tee_position`` from ``delivery_position``.

    Action layout matches ``CurlingMiniEnv``: ``(translational_velocity, angular_velocity, release_angle)``.
    Release angle is ``atan2(tee_y - del_y, tee_x - del_x)``, clipped to env action bounds.
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        env = cfg["env"]
        self._delivery = (float(env["delivery_position"][0]), float(env["delivery_position"][1]))
        self._tee = (float(env["tee_position"][0]), float(env["tee_position"][1]))
        self._v_low = float(env["action_velocity_low"])
        self._v_high = float(env["action_velocity_high"])
        self._omega_low = float(env["action_angular_velocity_low"])
        self._omega_high = float(env["action_angular_velocity_high"])
        self._angle_low = float(env["action_angle_low"])
        self._angle_high = float(env["action_angle_high"])

        robot = cfg.get("robot", {}).get("tee_greedy", {})
        fixed = robot.get("fixed_speed")
        self._fixed_speed = float(fixed) if fixed is not None else None
        self._omega = float(robot.get("angular_velocity", 0.0))
        self._angle_jitter_std = float(robot.get("angle_jitter_std", 0.0))
        self._rng = np.random.default_rng()

    def reset(self, *, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        del obs, info  # open-loop aim; does not use observation
        dx = self._tee[0] - self._delivery[0]
        dy = self._tee[1] - self._delivery[1]
        theta = math.atan2(dy, dx)
        if self._angle_jitter_std > 0.0:
            theta = float(self._rng.normal(theta, self._angle_jitter_std))
        theta = max(self._angle_low, min(self._angle_high, theta))

        if self._fixed_speed is not None:
            v = max(self._v_low, min(self._v_high, self._fixed_speed))
        else:
            v = 0.5 * (self._v_low + self._v_high)

        omega = max(self._omega_low, min(self._omega_high, self._omega))
        return np.array([v, omega, theta], dtype=np.float32)
