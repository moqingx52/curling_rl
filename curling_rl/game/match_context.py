"""Match context features shared by env and evaluation."""

from __future__ import annotations

import numpy as np

from curling_rl.bindings.dc_loader import StoneCoordinate
from curling_rl.game.scoring import count_in_house


def build_context_vector(
    *,
    stones: StoneCoordinate,
    shot_num: int,
    max_shots: int,
    current_team: int,
    hammer_team: int,
    score_diff_team0: int,
    tee: tuple[float, float],
    house_radius: float,
) -> np.ndarray:
    """Build compact match context as float32 vector."""
    in0 = count_in_house(stones, team=0, tee=tee, house_radius=house_radius)
    in1 = count_in_house(stones, team=1, tee=tee, house_radius=house_radius)
    denom = float(max(1, max_shots))
    return np.array(
        [
            float(shot_num) / denom,
            float(current_team),
            float(hammer_team),
            float(score_diff_team0),
            float(in0),
            float(in1),
            float(max_shots - shot_num) / denom,
        ],
        dtype=np.float32,
    )

