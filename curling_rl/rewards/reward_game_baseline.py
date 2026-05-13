"""Baseline shaping reward for multi-shot game environment."""

from __future__ import annotations

import math
from typing import Any

from curling_rl.bindings.dc_loader import StoneCoordinate
from curling_rl.game.scoring import score_end


def _shot_distance(stones: StoneCoordinate, stone_index: int, tee: tuple[float, float]) -> float:
    s = stones.stones[stone_index]
    return float(math.hypot(s.position.x - tee[0], s.position.y - tee[1]))


def _ring_bonus(dist: float, radii: tuple[float, float, float, float]) -> float:
    button_r, two_ft_r, four_ft_r, six_ft_r = radii
    if dist <= button_r:
        return 1.0
    if dist <= two_ft_r:
        return 0.7
    if dist <= four_ft_r:
        return 0.4
    if dist <= six_ft_r:
        return 0.15
    return -0.2


def compute_game_baseline_reward(
    *,
    prev_stones: StoneCoordinate,
    next_stones: StoneCoordinate,
    shot_num: int,
    acting_team: int,
    learner_team: int,
    moving_stone_index: int,
    tee: tuple[float, float],
    house_radii: tuple[float, float, float, float],
    shot_velocity: float,
    velocity_penalty: float = 0.01,
    tee_weight: float = 1.0,
    terminal_outcome_weight: float = 1.0,
    terminated: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Return learner-perspective reward and rich components."""
    del prev_stones, shot_num
    dist = _shot_distance(next_stones, moving_stone_index, tee)
    six_ft = house_radii[-1]
    in_house = dist <= six_ft
    dense = (-tee_weight * dist) if in_house else -0.4
    ring = _ring_bonus(dist, house_radii)
    vel_pen = -velocity_penalty * float(shot_velocity)
    shot_reward = dense + ring + vel_pen

    sign = 1.0 if acting_team == learner_team else -1.0
    reward = sign * shot_reward
    outcome_term = 0.0
    if terminated:
        end_score = score_end(next_stones, tee=tee, house_radius=six_ft)
        score_diff = end_score.score_diff_team0
        if learner_team == 1:
            score_diff = -score_diff
        outcome_term = terminal_outcome_weight * float(score_diff)
        reward += outcome_term

    return float(reward), {
        "distance_to_tee": dist,
        "in_house": bool(in_house),
        "ring_bonus": float(ring),
        "dense_to_tee": float(dense),
        "velocity_penalty": float(vel_pen),
        "acting_team": int(acting_team),
        "signed_shot_reward": float(sign * shot_reward),
        "terminal_outcome": float(outcome_term),
    }

