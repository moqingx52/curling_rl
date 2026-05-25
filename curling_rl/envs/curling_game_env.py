"""Gymnasium environment for one-end 16-shot curling game."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from curling_rl.bindings.dc_loader import DCLoaderSession, Shot, StoneCoordinate, StoneSlot
from curling_rl.game.match_context import build_context_vector
from curling_rl.game.scoring import end_scoring_debug, score_end
from curling_rl.game.stone_order import current_team_for_shot, stone_index_for_shot, throw_index_for_shot
from curling_rl.rewards.reward_baseline import stones_to_observation
from curling_rl.rewards.reward_game_baseline import compute_game_baseline_reward
from curling_rl.rewards.reward_registry import resolve_reward
from curling_rl.robot.base import Policy
from curling_rl.simulation.collisions import summarize_shot_collisions


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "game_default.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class CurlingGameEnv(gym.Env):
    """One-end environment with 16 alternating shots and optional built-in opponent."""

    metadata = {"render_modes": []}
    _DC_TEE_Y = 38.405
    _DC_HACK_Y = 42.063

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        opponent_policy: Policy | None = None,
        learner_team: int = 0,
        _session: DCLoaderSession | None = None,
    ) -> None:
        super().__init__()
        path = Path(config_path) if config_path else _default_config_path()
        cfg = _load_yaml(path)
        self._cfg = cfg
        self._config_path = path

        loader_cfg = cfg.get("loader", {})
        lib = loader_cfg.get("library_path") or None
        self._owns_session = _session is None
        self._session = _session or DCLoaderSession(library_path=lib)

        sim = cfg["simulator"]
        self._sim_plugin = sim["plugin_name"]
        self._sim_json = sim.get("json")
        self._sheet_width = float(sim["sheet_width"])

        player = cfg["player"]
        self._player_plugin = player["plugin_name"]
        self._player_json = player.get("json")

        env = cfg["env"]
        self._delivery = (float(env["delivery_position"][0]), float(env["delivery_position"][1]))
        self._tee = (float(env["tee_position"][0]), float(env["tee_position"][1]))
        self._sim_tee_y = float(env.get("sim_tee_y", self._DC_TEE_Y))
        self._sim_delivery_y = float(env.get("sim_delivery_y", self._DC_HACK_Y))
        world_y_span = self._delivery[1] - self._tee[1]
        if abs(world_y_span) < 1e-9:
            raise ValueError("env.delivery_position.y and env.tee_position.y must differ.")
        self._sim_y_scale = (self._sim_delivery_y - self._sim_tee_y) / world_y_span
        self._sim_y_bias = self._sim_tee_y - self._sim_y_scale * self._tee[1]
        self._house_radii = tuple(float(x) for x in env.get("house_radii", [0.15, 0.61, 1.22, 1.83]))
        self._max_episode_steps = int(env.get("max_episode_steps", 16))
        self._hammer_team = int(env.get("hammer_team", 1))
        if self._hammer_team not in (0, 1):
            raise ValueError("env.hammer_team must be 0 or 1.")
        if learner_team not in (0, 1):
            raise ValueError("learner_team must be 0 or 1.")
        self._learner_team = int(learner_team)

        low = np.array(
            [
                float(env["action_velocity_low"]),
                float(env["action_angular_velocity_low"]),
                float(env["action_angle_low"]),
            ],
            dtype=np.float32,
        )
        high = np.array(
            [
                float(env["action_velocity_high"]),
                float(env["action_angular_velocity_high"]),
                float(env["action_angle_high"]),
            ],
            dtype=np.float32,
        )
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "stones": spaces.Box(low=-np.inf, high=np.inf, shape=(16, 4), dtype=np.float32),
                "context": spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32),
            }
        )

        rew = cfg.get("reward", {})
        self._tee_weight = float(rew.get("tee_weight", 1.0))
        self._velocity_penalty = float(rew.get("velocity_penalty", 0.01))
        self._terminal_outcome_weight = float(rew.get("terminal_outcome_weight", 1.0))
        reward_name = str(rew.get("name", "game_baseline"))
        self._reward_fn = resolve_reward(reward_name, default=compute_game_baseline_reward)

        self._opponent_policy = opponent_policy
        self._shot_num = 0
        self._score_team0 = 0
        self._score_team1 = 0
        self._stones_world: StoneCoordinate | None = None

    def _ensure_backend(self) -> None:
        self._session.setup_simulator(self._sim_plugin, self._sim_json)
        self._session.setup_player(self._player_plugin, self._player_json)

    def _to_sim_pos(self, x: float, y: float) -> tuple[float, float]:
        # Map world y to simulator y with tee/delivery anchor alignment.
        return x - self._tee[0], self._sim_y_scale * y + self._sim_y_bias

    def _to_world_stones(self, stones: StoneCoordinate) -> StoneCoordinate:
        out = StoneCoordinate()
        for i in range(16):
            src = stones.stones[i]
            dst = StoneSlot()
            if self._is_empty_slot(src):
                # Preserve empty slots as all-zero in world coordinates.
                out.stones[i] = dst
                continue
            dst.position.x = src.position.x + self._tee[0]
            dst.position.y = (src.position.y - self._sim_y_bias) / self._sim_y_scale
            dst.angle = src.angle
            dst.translational_velocity.x = src.translational_velocity.x
            dst.translational_velocity.y = src.translational_velocity.y / self._sim_y_scale
            dst.angular_velocity = src.angular_velocity
            out.stones[i] = dst
        return out

    def _to_sim_stones(self, stones_world: StoneCoordinate) -> StoneCoordinate:
        out = StoneCoordinate()
        for i in range(16):
            src = stones_world.stones[i]
            dst = StoneSlot()
            if self._is_empty_slot(src):
                out.stones[i] = dst
                continue
            dx, dy = self._to_sim_pos(src.position.x, src.position.y)
            dst.position.x = dx
            dst.position.y = dy
            dst.angle = src.angle
            dst.translational_velocity.x = src.translational_velocity.x
            dst.translational_velocity.y = src.translational_velocity.y * self._sim_y_scale
            dst.angular_velocity = src.angular_velocity
            out.stones[i] = dst
        return out

    @staticmethod
    def _clone_stones(stones: StoneCoordinate) -> StoneCoordinate:
        return copy.deepcopy(stones)

    @staticmethod
    def _is_empty_slot(slot: StoneSlot) -> bool:
        return (
            float(slot.position.x) == 0.0
            and float(slot.position.y) == 0.0
            and float(slot.angle) == 0.0
            and float(slot.translational_velocity.x) == 0.0
            and float(slot.translational_velocity.y) == 0.0
            and float(slot.angular_velocity) == 0.0
        )

    @staticmethod
    def _parked_stone(slot: int) -> StoneSlot:
        s = StoneSlot()
        s.position.x = 0.0
        s.position.y = -25.0 - 0.05 * float(slot)
        s.angle = 0.0
        s.translational_velocity.x = 0.0
        s.translational_velocity.y = 0.0
        s.angular_velocity = 0.0
        return s

    def _initial_stones(self) -> StoneCoordinate:
        stones = StoneCoordinate()
        for i in range(16):  # all-zero slot => null stone in C-ABI bridge
            stones.stones[i] = StoneSlot()
        return stones

    def _current_team(self) -> int:
        return current_team_for_shot(self._shot_num, self._hammer_team)

    def _context(self) -> np.ndarray:
        if self._stones_world is None:
            stones = self._initial_stones()
        else:
            stones = self._stones_world
        return build_context_vector(
            stones=stones,
            shot_num=self._shot_num,
            max_shots=self._max_episode_steps,
            current_team=self._current_team() if self._shot_num < self._max_episode_steps else self._learner_team,
            hammer_team=self._hammer_team,
            score_diff_team0=self._score_team0 - self._score_team1,
            tee=self._tee,
            house_radius=self._house_radii[-1],
        )

    def _obs(self) -> dict[str, np.ndarray]:
        assert self._stones_world is not None
        flat = stones_to_observation(self._stones_world).astype(np.float32)
        return {
            "stones": flat.reshape(16, 4),
            "context": self._context(),
        }

    def _flat_obs(self) -> np.ndarray:
        assert self._stones_world is not None
        return stones_to_observation(self._stones_world).astype(np.float32)

    def _policy_info(self, acting_team: int, stone_idx: int) -> dict[str, Any]:
        return {
            "shot_num": self._shot_num,
            "is_init": int(throw_index_for_shot(self._shot_num) == 0),
            "current_team": acting_team,
            "hammer_team": self._hammer_team,
            "active_stone_index": stone_idx,
            "learner_team": self._learner_team,
            # Matches ``FlattenGameObservation`` so SB3 / PPO can act as opponent too.
            "context": self._context().astype(np.float32).copy(),
        }

    def _execute_one_shot(self, action: np.ndarray, *, acting_team: int) -> tuple[float, bool, dict[str, Any]]:
        assert self._stones_world is not None
        if self._shot_num >= self._max_episode_steps:
            raise RuntimeError("Episode already terminated.")
        idx = stone_index_for_shot(self._shot_num, self._hammer_team)
        prev_stones = self._clone_stones(self._stones_world)

        a = np.clip(np.asarray(action, dtype=np.float32), self.action_space.low, self.action_space.high)
        v, omega, angle = float(a[0]), float(a[1]), float(a[2])
        ideal = Shot(v, omega, angle)
        played = self._session.player_play(self._session.player_id, ideal)

        vx = played.translational_velocity * math.cos(played.release_angle)
        vy = played.translational_velocity * math.sin(played.release_angle)
        stones_world = self._clone_stones(self._stones_world)
        stones_world.stones[idx].position.x = self._delivery[0]
        stones_world.stones[idx].position.y = self._delivery[1]
        stones_world.stones[idx].angle = 0.0
        stones_world.stones[idx].translational_velocity.x = float(vx)
        stones_world.stones[idx].translational_velocity.y = float(vy)
        stones_world.stones[idx].angular_velocity = float(played.angular_velocity)
        self._session.simulator_set_stones(self._session.simulator_id, self._to_sim_stones(stones_world))
        collision_events = self._session.simulator_simulate_full(
            self._session.simulator_id,
            self._sheet_width,
        )
        self._stones_world = self._to_world_stones(self._session.simulator_get_stones(self._session.simulator_id))
        collision_info = summarize_shot_collisions(collision_events, moving_stone_index=idx)

        self._shot_num += 1
        terminated = self._shot_num >= self._max_episode_steps
        reward, comp = self._reward_fn(
            prev_stones=prev_stones,
            next_stones=self._stones_world,
            shot_num=self._shot_num - 1,
            acting_team=acting_team,
            learner_team=self._learner_team,
            moving_stone_index=idx,
            tee=self._tee,
            house_radii=self._house_radii,
            shot_velocity=played.translational_velocity,
            velocity_penalty=self._velocity_penalty,
            tee_weight=self._tee_weight,
            terminal_outcome_weight=self._terminal_outcome_weight,
            terminated=terminated,
        )

        score_info: dict[str, Any] = {}
        if terminated:
            end_score = score_end(self._stones_world, tee=self._tee, house_radius=self._house_radii[-1])
            self._score_team0 += end_score.team0
            self._score_team1 += end_score.team1
            scoring_debug = end_scoring_debug(self._stones_world, tee=self._tee, house_radius=self._house_radii[-1])
            score_info = {
                "end_score_team0": end_score.team0,
                "end_score_team1": end_score.team1,
                "end_scoring_team": end_score.scoring_team,
                "end_points": end_score.points,
                "score_team0": self._score_team0,
                "score_team1": self._score_team1,
                "score_diff_team0": self._score_team0 - self._score_team1,
                "scoring_debug": scoring_debug,
            }

        info = {
            "ideal_shot": (v, omega, angle),
            "played_shot": (
                played.translational_velocity,
                played.angular_velocity,
                played.release_angle,
            ),
            "shot_num": self._shot_num - 1,
            "active_stone_index": idx,
            "current_team": acting_team,
            "reward_components": comp,
            **collision_info,
            **score_info,
        }
        return float(reward), terminated, info

    def _auto_play_until_learner_turn(self) -> tuple[float, bool, list[dict[str, Any]]]:
        total = 0.0
        auto_infos: list[dict[str, Any]] = []
        while self._shot_num < self._max_episode_steps and self._current_team() != self._learner_team:
            if self._opponent_policy is None:
                break
            idx = stone_index_for_shot(self._shot_num, self._hammer_team)
            info_for_policy = self._policy_info(self._current_team(), idx)
            a = self._opponent_policy.act(self._flat_obs(), info_for_policy)
            r, terminated, info = self._execute_one_shot(a, acting_team=self._current_team())
            total += r
            auto_infos.append(info)
            if terminated:
                return total, True, auto_infos
        return total, False, auto_infos

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        del options
        super().reset(seed=seed)
        self._ensure_backend()
        self._shot_num = 0
        self._score_team0 = 0
        self._score_team1 = 0
        self._stones_world = self._initial_stones()
        self._session.simulator_set_stones(self._session.simulator_id, self._to_sim_stones(self._stones_world))
        self._stones_world = self._to_world_stones(self._session.simulator_get_stones(self._session.simulator_id))
        auto_reward, terminated, auto_infos = self._auto_play_until_learner_turn()
        if terminated:
            obs = self._obs()
            out: dict[str, Any] = {"auto_reward": auto_reward, "auto_shots": auto_infos, "reset_terminal": True}
            if auto_infos:
                last = auto_infos[-1]
                for k in (
                    "score_team0",
                    "score_team1",
                    "score_diff_team0",
                    "end_score_team0",
                    "end_score_team1",
                    "end_scoring_team",
                    "end_points",
                    "scoring_debug",
                ):
                    if k in last:
                        out[k] = last[k]
            return obs, out
        obs = self._obs()
        return obs, {"auto_reward": auto_reward, "auto_shots": auto_infos, "reset_terminal": False}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self._stones_world is None:
            raise RuntimeError("Call reset() before step().")
        if self._shot_num >= self._max_episode_steps:
            raise RuntimeError("Episode already terminated.")

        if self._current_team() != self._learner_team:
            if self._opponent_policy is None:
                raise RuntimeError("Current shot belongs to opponent and no opponent_policy is configured.")
            auto_reward, terminated, auto_infos = self._auto_play_until_learner_turn()
            obs = self._obs()
            return obs, auto_reward, terminated, False, {"auto_shots": auto_infos, "learner_turn_executed": False}

        reward, terminated, info = self._execute_one_shot(action, acting_team=self._learner_team)
        total_reward = reward
        auto_infos: list[dict[str, Any]] = []
        if not terminated:
            auto_reward, terminated, auto_infos = self._auto_play_until_learner_turn()
            total_reward += auto_reward

        obs = self._obs()
        out_info = {
            **info,
            "auto_shots": auto_infos,
            "learner_turn_executed": True,
            "next_team": (self._current_team() if not terminated else None),
            "shot_num_next": self._shot_num,
        }
        if terminated and auto_infos:
            last = auto_infos[-1]
            for k in (
                "score_team0",
                "score_team1",
                "score_diff_team0",
                "end_score_team0",
                "end_score_team1",
                "end_scoring_team",
                "end_points",
                "scoring_debug",
            ):
                if k in last:
                    out_info[k] = last[k]
        return obs, float(total_reward), terminated, False, out_info

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

