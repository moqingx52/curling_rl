"""Priority-based rule policy driven by API tactical library."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from curling_rl.robot.base import Policy
from curling_rl.tactics.api_adapter import APITacticAdapter, AdapterConfig
from curling_rl.tactics.mapping import BestShot


def _stone_distance(x: float, y: float, tee: tuple[float, float]) -> float:
    return float(math.hypot(x - tee[0], y - tee[1]))


class APIRulePolicy(Policy):
    """Rule policy that tries multiple API tactics in priority order."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        api_root: str | Path | None = None,
        strategy_fallback: str = "middle_in_center",
        permutation: list[int] | None = None,
    ) -> None:
        env = cfg["env"]
        self._delivery = (float(env["delivery_position"][0]), float(env["delivery_position"][1]))
        self._tee = (float(env["tee_position"][0]), float(env["tee_position"][1]))
        self._house_radius = float(env.get("house_radii", [0.15, 0.61, 1.22, 1.83])[-1])
        self._v_low = float(env["action_velocity_low"])
        self._v_high = float(env["action_velocity_high"])
        self._velocity_scale = float(env.get("api_velocity_scale", 1.0))
        self._fallback_name = strategy_fallback
        self._rng = np.random.default_rng()

        self._adapter = APITacticAdapter(
            api_root=api_root,
            config=AdapterConfig(
                delivery=self._delivery,
                tee=self._tee,
                angle_low=float(env["action_angle_low"]),
                angle_high=float(env["action_angle_high"]),
                mapping_mode="centerline_offset",
                permutation=permutation,
            ),
        )
        self._strategy_module = self._adapter._strategy_module

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def _strategy_exists(self, name: str) -> bool:
        return callable(getattr(self._strategy_module, name, None))

    def _closest_team(self, state_list: list[list[float]]) -> int | None:
        team0: list[float] = []
        team1: list[float] = []
        for idx, xy in enumerate(state_list):
            d = _stone_distance(float(xy[0]), float(xy[1]), self._tee)
            if d <= self._house_radius:
                if idx % 2 == 0:
                    team0.append(d)
                else:
                    team1.append(d)
        if not team0 and not team1:
            return None
        if not team0:
            return 1
        if not team1:
            return 0
        return 0 if min(team0) <= min(team1) else 1

    def _strategy_priority(self, *, shot_num: int, my_team: int, state_list: list[list[float]]) -> list[str]:
        closest = self._closest_team(state_list)
        early = shot_num <= 5
        late = shot_num >= 14
        opp_has_shot = closest is not None and closest != my_team
        we_are_scoring = closest is not None and closest == my_team

        names: list[str] = []
        if late:
            names.extend(["double_hit_last", "double_hit_gote", "double_hit_init"])
        if opp_has_shot:
            names.extend(["take_out", "hit_roll", "push_in"])
        if we_are_scoring:
            names.extend(["defense", "freeze"])
        if early:
            names.extend(["occupy", "middle_in_center"])
        names.extend(
            [
                "freeze",
                "middle_in_center",
                self._fallback_name,
            ]
        )

        out: list[str] = []
        seen: set[str] = set()
        for n in names:
            if n in seen:
                continue
            seen.add(n)
            out.append(n)
        return out

    def _fallback_bestshot(self) -> BestShot:
        return BestShot(v0=2.7, h0=0.0, w0=0.0)

    def _to_scaled_action(self, shot: BestShot) -> np.ndarray:
        action = self._adapter.bestshot_to_env_action(shot)
        action[0] = float(np.clip(float(action[0]) * self._velocity_scale, self._v_low, self._v_high))
        return action

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        shot_num = int(info.get("shot_num", 0))
        is_init = int(info.get("is_init", int(shot_num == 0)))
        my_team = int(info.get("current_team", shot_num % 2))
        state_list = self._adapter.state_list_from_obs(obs)
        for name in self._strategy_priority(shot_num=shot_num, my_team=my_team, state_list=state_list):
            if not self._strategy_exists(name):
                continue
            try:
                shot = self._adapter.run_strategy(name, state_list, is_init=is_init, shot_num=shot_num)
            except Exception:
                continue
            if shot is None:
                continue
            return self._to_scaled_action(shot)
        return self._to_scaled_action(self._fallback_bestshot())

