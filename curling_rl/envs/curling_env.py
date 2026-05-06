"""Minimal Gymnasium environment: single-shot FCV1 physics + optional player noise."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from curling_rl.bindings.dc_loader import DCLoaderSession, Shot, StoneCoordinate, StoneSlot
from curling_rl.rewards.reward_baseline import baseline_reward, off_sheet_penalty, stones_to_observation


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "env_default.yaml"


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class CurlingMiniEnv(gym.Env):
    """Single moving stone (index 0): apply shot, simulate until rest, dense reward toward tee.

    Observation: 64 floats (16 stones x px, py, vx, vy).
    Action: Box(3,) — translational speed, angular velocity, release angle (radians).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        *,
        _session: Optional[DCLoaderSession] = None,
    ) -> None:
        super().__init__()
        path = Path(config_path) if config_path else _default_config_path()
        cfg = _load_yaml(path)

        self._cfg = cfg
        loader_cfg = cfg.get("loader", {})
        lib = loader_cfg.get("library_path") or None
        self._owns_session = _session is None
        self._session = _session or DCLoaderSession(library_path=lib)

        sim = cfg["simulator"]
        player = cfg["player"]
        self._sim_plugin = sim["plugin_name"]
        self._sim_json = sim.get("json")
        self._sheet_width = float(sim["sheet_width"])
        self._player_plugin = player["plugin_name"]
        self._player_json = player.get("json")

        env = cfg["env"]
        self._delivery = (float(env["delivery_position"][0]), float(env["delivery_position"][1]))
        self._tee = (float(env["tee_position"][0]), float(env["tee_position"][1]))
        self._house_radii = tuple(float(x) for x in env.get("house_radii", [0.15, 0.61, 1.22, 1.83]))
        self._max_episode_steps = int(env["max_episode_steps"])

        low = np.array(
            [
                env["action_velocity_low"],
                env["action_angular_velocity_low"],
                env["action_angle_low"],
            ],
            dtype=np.float32,
        )
        high = np.array(
            [
                env["action_velocity_high"],
                env["action_angular_velocity_high"],
                env["action_angle_high"],
            ],
            dtype=np.float32,
        )
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(64,), dtype=np.float32)

        rew = cfg.get("reward", {})
        self._tee_weight = float(rew.get("tee_weight", 1.0))
        self._velocity_penalty = float(rew.get("velocity_penalty", 0.01))
        self._outside_house_penalty = float(rew.get("outside_house_penalty", 0.5))

        self._step_count = 0
        self._last_stones: Optional[StoneCoordinate] = None

    def _ensure_backend(self) -> None:
        self._session.setup_simulator(self._sim_plugin, self._sim_json)
        self._session.setup_player(self._player_plugin, self._player_json)

    def _to_sim_pos(self, x: float, y: float) -> tuple[float, float]:
        # Keep external config in real-sheet coordinates while simulator runs in tee-centered frame.
        return x - self._tee[0], y - self._tee[1]

    def _to_world_stones(self, stones: StoneCoordinate) -> StoneCoordinate:
        out = StoneCoordinate()
        for i in range(16):
            src = stones.stones[i]
            dst = StoneSlot()
            dst.position.x = src.position.x + self._tee[0]
            dst.position.y = src.position.y + self._tee[1]
            dst.angle = src.angle
            dst.translational_velocity.x = src.translational_velocity.x
            dst.translational_velocity.y = src.translational_velocity.y
            dst.angular_velocity = src.angular_velocity
            out.stones[i] = dst
        return out

    def _initial_stones(self) -> StoneCoordinate:
        stones = StoneCoordinate()
        # Active stone at hack / delivery line, at rest until shot applied in step().
        stones.stones[0] = StoneSlot()
        dx, dy = self._to_sim_pos(self._delivery[0], self._delivery[1])
        stones.stones[0].position.x = dx
        stones.stones[0].position.y = dy
        stones.stones[0].angle = 0.0
        stones.stones[0].translational_velocity.x = 0.0
        stones.stones[0].translational_velocity.y = 0.0
        stones.stones[0].angular_velocity = 0.0
        # Inactive stones parked off-sheet (downsheet) with zero velocity.
        for i in range(1, 16):
            s = StoneSlot()
            s.position.x = 0.0
            s.position.y = -25.0 - 0.05 * float(i)
            s.angle = 0.0
            s.translational_velocity.x = 0.0
            s.translational_velocity.y = 0.0
            s.angular_velocity = 0.0
            stones.stones[i] = s
        return stones

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._step_count = 0
        self._ensure_backend()
        stones = self._initial_stones()
        self._session.simulator_set_stones(self._session.simulator_id, stones)
        sim_stones = self._session.simulator_get_stones(self._session.simulator_id)
        self._last_stones = self._to_world_stones(sim_stones)
        obs = stones_to_observation(self._last_stones).astype(np.float32)
        return obs, {"raw_shot": None}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step_count += 1
        a = np.clip(
            np.asarray(action, dtype=np.float32),
            self.action_space.low,
            self.action_space.high,
        )
        v, omega, angle = float(a[0]), float(a[1]), float(a[2])
        ideal = Shot(v, omega, angle)
        played = self._session.player_play(self._session.player_id, ideal)

        vx = played.translational_velocity * math.cos(played.release_angle)
        vy = played.translational_velocity * math.sin(played.release_angle)

        stones = self._initial_stones()
        dx, dy = self._to_sim_pos(self._delivery[0], self._delivery[1])
        stones.stones[0].position.x = dx
        stones.stones[0].position.y = dy
        stones.stones[0].angle = 0.0
        stones.stones[0].translational_velocity.x = float(vx)
        stones.stones[0].translational_velocity.y = float(vy)
        stones.stones[0].angular_velocity = float(played.angular_velocity)

        self._session.simulator_set_stones(self._session.simulator_id, stones)
        self._session.simulator_simulate_full(self._session.simulator_id, self._sheet_width)
        after = self._to_world_stones(self._session.simulator_get_stones(self._session.simulator_id))
        self._last_stones = after

        r_main, comp = baseline_reward(
            stones_after=after,
            shot_velocity=played.translational_velocity,
            tee=self._tee,
            tee_weight=self._tee_weight,
            velocity_penalty=self._velocity_penalty,
            house_radii=self._house_radii,
            outside_house_penalty=self._outside_house_penalty,
            moving_stone_index=0,
        )
        off_pen = off_sheet_penalty(after, sheet_half_width=self._sheet_width)
        reward = float(r_main + off_pen)
        comp = dict(comp)
        comp["off_sheet_penalty"] = off_pen

        obs = stones_to_observation(after).astype(np.float32)
        terminated = self._step_count >= self._max_episode_steps
        truncated = False
        info: Dict[str, Any] = {
            "ideal_shot": (v, omega, angle),
            "played_shot": (
                played.translational_velocity,
                played.angular_velocity,
                played.release_angle,
            ),
            "reward_components": comp,
        }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        if self._owns_session:
            self._session.close()
