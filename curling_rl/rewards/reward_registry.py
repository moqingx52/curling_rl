"""Reward registry for mini and game environments."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from curling_rl.rewards.reward_baseline import baseline_reward, off_sheet_penalty
from curling_rl.rewards.reward_game_baseline import compute_game_baseline_reward
from curling_rl.rewards.reward_game_win import compute_game_win_reward

RewardFn = Callable[..., tuple[float, dict[str, Any]]]


def compute_mini_baseline_reward(
    *,
    stones_after,
    shot_velocity: float,
    tee: tuple[float, float],
    tee_weight: float,
    velocity_penalty: float,
    house_radii: tuple[float, float, float, float],
    outside_house_penalty: float,
    moving_stone_index: int,
    sheet_half_width: float,
    **_: Any,
) -> tuple[float, dict[str, Any]]:
    reward_main, comp = baseline_reward(
        stones_after=stones_after,
        shot_velocity=shot_velocity,
        tee=tee,
        tee_weight=tee_weight,
        velocity_penalty=velocity_penalty,
        house_radii=house_radii,
        outside_house_penalty=outside_house_penalty,
        moving_stone_index=moving_stone_index,
    )
    off_pen = off_sheet_penalty(stones_after, sheet_half_width=sheet_half_width)
    comp = dict(comp)
    comp["off_sheet_penalty"] = off_pen
    return float(reward_main + off_pen), comp


_REGISTRY: dict[str, RewardFn] = {
    "mini_baseline": compute_mini_baseline_reward,
    "game_baseline": compute_game_baseline_reward,
    "game_win": compute_game_win_reward,
}


def register_reward(name: str, fn: RewardFn) -> None:
    if not name:
        raise ValueError("Reward name cannot be empty.")
    _REGISTRY[name] = fn


def resolve_reward(name: str, *, default: RewardFn | None = None) -> RewardFn:
    fn = _REGISTRY.get(name)
    if fn is not None:
        return fn
    if default is not None:
        return default
    available = ", ".join(sorted(_REGISTRY.keys()))
    raise KeyError(f"Unknown reward '{name}'. Available: {available}")


def available_rewards() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY.keys()))

