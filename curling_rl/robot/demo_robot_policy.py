"""Port of ``demo_robot/main.py`` BESTSHOT logic for Gym / CurlingGameEnv (no TCP server).

The original ``AIRobot.get_bestshot`` uses socket protocol POSITION (32 floats).
Here we use flattened stone obs ``(64,)`` = 16 × (px, py, vx, vy) with **even index =
team 0, odd index = team 1**, matching ``curling_rl.game.stone_order``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from curling_rl.robot.base import Policy
from curling_rl.tactics.mapping import BestShot, bestshot_to_action

# Same geometry as demo_robot/main.py get_dist / is_in_house
_DEMO_HOUSE_R = 1.830
_DEMO_STONE_R = 0.145


class DemoRobotPolicy(Policy):
    """Simple rule policy from ``curling_rl/demo_robot/main.py`` (get_bestshot)."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        env = cfg["env"]
        self._tee = (float(env["tee_position"][0]), float(env["tee_position"][1]))
        self._delivery = (float(env["delivery_position"][0]), float(env["delivery_position"][1]))
        self._angle_low = float(env["action_angle_low"])
        self._angle_high = float(env["action_angle_high"])

    def reset(self, *, seed: Optional[int] = None) -> None:
        del seed

    @staticmethod
    def _dist_tee(x: float, y: float, tee: tuple[float, float]) -> float:
        return float(math.hypot(x - tee[0], y - tee[1]))

    def _in_house_demo(self, dist: float) -> bool:
        return dist < (_DEMO_HOUSE_R + _DEMO_STONE_R)

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        """Return ``Box(3,)`` env action from 64-d stone obs + ``current_team`` in info."""
        team = int(info.get("current_team", 0))
        flat = np.asarray(obs, dtype=np.float64).reshape(-1)
        if flat.size != 64:
            raise ValueError(f"DemoRobotPolicy expects obs shape (64,), got size {flat.size}.")
        stones = flat.reshape(16, 4)
        stone_in_house: list[tuple[float, float, float, int]] = []
        for i in range(16):
            x, y = float(stones[i, 0]), float(stones[i, 1])
            d = self._dist_tee(x, y, self._tee)
            if self._in_house_demo(d):
                stone_team = i % 2
                stone_in_house.append((d, x, y, stone_team))

        if len(stone_in_house) == 0:
            shot = BestShot(v0=3.0, h0=0.0, w0=0.0)
        else:
            stone_in_house.sort(key=lambda t: t[0])
            _, x, y, closest_team = stone_in_house[0]
            if closest_team == team:
                v0 = 3.613 - 0.12234 * y - 0.3
            else:
                v0 = 3.613 - 0.12234 * y + 1.0
            h0 = x - self._tee[0]
            shot = BestShot(v0=float(v0), h0=float(h0), w0=0.0)

        return bestshot_to_action(
            shot,
            delivery=self._delivery,
            tee=self._tee,
            angle_low=self._angle_low,
            angle_high=self._angle_high,
            mode="centerline_offset",
        )
