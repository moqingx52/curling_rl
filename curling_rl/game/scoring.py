"""End scoring helpers for a single curling end."""

from __future__ import annotations

import math
from dataclasses import dataclass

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


def sorted_in_house_distances(
    stones: StoneCoordinate,
    *,
    team: int,
    tee: tuple[float, float],
    house_radius: float,
) -> list[float]:
    """Return sorted distances for team stones that are in the house."""
    out: list[float] = []
    for idx in stone_indices_for_team(team):
        s = stones.stones[idx]
        d = _distance(s.position.x, s.position.y, tee)
        if d <= house_radius:
            out.append(d)
    out.sort()
    return out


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

