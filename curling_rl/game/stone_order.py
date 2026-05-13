"""Shot ordering helpers for two-team, one-end curling."""

from __future__ import annotations


def lead_team(hammer_team: int) -> int:
    """Return the team that throws first in the end."""
    if hammer_team not in (0, 1):
        raise ValueError("hammer_team must be 0 or 1.")
    return 1 - hammer_team


def current_team_for_shot(shot_num: int, hammer_team: int) -> int:
    """Return acting team id for a global shot index [0, 15]."""
    if shot_num < 0 or shot_num > 15:
        raise ValueError("shot_num must be in [0, 15].")
    first = lead_team(hammer_team)
    if shot_num % 2 == 0:
        return first
    return hammer_team


def throw_index_for_shot(shot_num: int) -> int:
    """Return throw count within one team [0, 7] for global shot index."""
    if shot_num < 0 or shot_num > 15:
        raise ValueError("shot_num must be in [0, 15].")
    return shot_num // 2


def stone_index_for_shot(shot_num: int, hammer_team: int) -> int:
    """Map global shot index to deterministic stone slot [0, 15]."""
    team = current_team_for_shot(shot_num, hammer_team)
    throw_idx = throw_index_for_shot(shot_num)
    return 2 * throw_idx + team


def stone_indices_for_team(team: int) -> list[int]:
    """Return all stone slots owned by one team."""
    if team not in (0, 1):
        raise ValueError("team must be 0 or 1.")
    return [2 * i + team for i in range(8)]

