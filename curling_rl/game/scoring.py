"""End scoring helpers for a single curling end."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from curling_rl.bindings.dc_loader import StoneCoordinate
from curling_rl.game.stone_order import stone_indices_for_team


@dataclass(frozen=True)
class EndScore:
    """Score summary for one end."""

    team0: int
    team1: int
    scoring_team: int | None
    points: int

    @property
    def score_diff_team0(self) -> int:
        return int(self.team0 - self.team1)


def _distance(x: float, y: float, tee: tuple[float, float]) -> float:
    return float(math.hypot(x - tee[0], y - tee[1]))


def _in_house_with_meta(
    stones: StoneCoordinate,
    *,
    team: int,
    tee: tuple[float, float],
    house_radius: float,
) -> list[tuple[float, int, float, float]]:
    out: list[tuple[float, int, float, float]] = []
    for idx in stone_indices_for_team(team):
        s = stones.stones[idx]
        x = float(s.position.x)
        y = float(s.position.y)
        d = _distance(x, y, tee)
        if d <= house_radius:
            out.append((d, idx, x, y))
    out.sort(key=lambda t: t[0])
    return out


def sorted_in_house_distances(
    stones: StoneCoordinate,
    *,
    team: int,
    tee: tuple[float, float],
    house_radius: float,
) -> list[float]:
    """Return sorted distances for team stones that are in the house."""
    return [x[0] for x in _in_house_with_meta(stones, team=team, tee=tee, house_radius=house_radius)]


def count_in_house(
    stones: StoneCoordinate,
    *,
    team: int,
    tee: tuple[float, float],
    house_radius: float,
) -> int:
    return len(sorted_in_house_distances(stones, team=team, tee=tee, house_radius=house_radius))


def nearest_team(
    stones: StoneCoordinate,
    *,
    tee: tuple[float, float],
    house_radius: float,
) -> int | None:
    """Return team id (0/1) that owns current shot stone, else None if house empty."""
    d0 = sorted_in_house_distances(stones, team=0, tee=tee, house_radius=house_radius)
    d1 = sorted_in_house_distances(stones, team=1, tee=tee, house_radius=house_radius)
    if not d0 and not d1:
        return None
    if not d0:
        return 1
    if not d1:
        return 0
    return 0 if d0[0] <= d1[0] else 1


def score_end(
    stones: StoneCoordinate,
    *,
    tee: tuple[float, float],
    house_radius: float,
    eps: float = 1e-6,
) -> EndScore:
    """Compute official-style one-end score from final stones."""
    d0 = sorted_in_house_distances(stones, team=0, tee=tee, house_radius=house_radius)
    d1 = sorted_in_house_distances(stones, team=1, tee=tee, house_radius=house_radius)
    if not d0 and not d1:
        return EndScore(team0=0, team1=0, scoring_team=None, points=0)
    if not d0:
        return EndScore(team0=0, team1=len(d1), scoring_team=1, points=len(d1))
    if not d1:
        return EndScore(team0=len(d0), team1=0, scoring_team=0, points=len(d0))

    if d0[0] < d1[0] - eps:
        threshold = d1[0]
        points = sum(1 for x in d0 if x < threshold - eps)
        return EndScore(team0=points, team1=0, scoring_team=0, points=points)
    if d1[0] < d0[0] - eps:
        threshold = d0[0]
        points = sum(1 for x in d1 if x < threshold - eps)
        return EndScore(team0=0, team1=points, scoring_team=1, points=points)
    return EndScore(team0=0, team1=0, scoring_team=None, points=0)


def end_scoring_debug(
    stones: StoneCoordinate,
    *,
    tee: tuple[float, float],
    house_radius: float,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Diagnostics for why ``score_end`` returned a given result (blank / tie / one-sided)."""
    d0_meta = _in_house_with_meta(stones, team=0, tee=tee, house_radius=house_radius)
    d1_meta = _in_house_with_meta(stones, team=1, tee=tee, house_radius=house_radius)
    d0 = [x[0] for x in d0_meta]
    d1 = [x[0] for x in d1_meta]
    c0 = float(d0[0]) if d0 else None
    c1 = float(d1[0]) if d1 else None
    out: dict[str, Any] = {
        "house_radius_m": float(house_radius),
        "in_house_count_team0": len(d0),
        "in_house_count_team1": len(d1),
        "closest_dist_team0_m": c0,
        "closest_dist_team1_m": c1,
    }
    if d0_meta:
        out["closest_team0_stone_index"] = int(d0_meta[0][1])
        out["closest_team0_pos"] = [float(d0_meta[0][2]), float(d0_meta[0][3])]
    if d1_meta:
        out["closest_team1_stone_index"] = int(d1_meta[0][1])
        out["closest_team1_pos"] = [float(d1_meta[0][2]), float(d1_meta[0][3])]
    if not d0 and not d1:
        out["reason"] = "no_stones_in_house"
        return out
    if not d0:
        out["reason"] = "only_team1_in_house"
        return out
    if not d1:
        out["reason"] = "only_team0_in_house"
        return out
    assert c0 is not None and c1 is not None
    out["closest_dist_diff_m"] = float(c0 - c1)
    if c0 < c1 - eps:
        out["reason"] = "team0_nearest_wins"
        return out
    if c1 < c0 - eps:
        out["reason"] = "team1_nearest_wins"
        return out
    if d0_meta and d1_meta:
        out["closest_pair_distance_m"] = _distance(
            float(d0_meta[0][2]),
            float(d0_meta[0][3]),
            (float(d1_meta[0][2]), float(d1_meta[0][3])),
        )
    out["reason"] = "tie_nearest_stone"
    out["tie_eps_m"] = float(eps)
    return out

