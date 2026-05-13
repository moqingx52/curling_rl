from __future__ import annotations

import unittest

from curling_rl.bindings.dc_loader import StoneCoordinate, StoneSlot
from curling_rl.game.scoring import end_scoring_debug, score_end


def _stone_xy(x: float, y: float) -> StoneSlot:
    s = StoneSlot()
    s.position.x = x
    s.position.y = y
    s.angle = 0.0
    s.translational_velocity.x = 0.0
    s.translational_velocity.y = 0.0
    s.angular_velocity = 0.0
    return s


class TestEndScoringDebug(unittest.TestCase):
    def test_empty_house(self) -> None:
        stones = StoneCoordinate()
        for i in range(16):
            stones.stones[i] = _stone_xy(0.0, -30.0 - 0.01 * i)
        tee = (2.375, 4.88)
        dbg = end_scoring_debug(stones, tee=tee, house_radius=1.83)
        self.assertEqual(dbg["reason"], "no_stones_in_house")
        end = score_end(stones, tee=tee, house_radius=1.83)
        self.assertEqual((end.team0, end.team1), (0, 0))

    def test_tie_nearest(self) -> None:
        stones = StoneCoordinate()
        for i in range(16):
            stones.stones[i] = _stone_xy(0.0, -30.0)
        tee = (2.375, 4.88)
        stones.stones[0] = _stone_xy(tee[0] + 0.5, tee[1] + 0.0)
        stones.stones[1] = _stone_xy(tee[0] + 0.5, tee[1] + 0.0)
        dbg = end_scoring_debug(stones, tee=tee, house_radius=1.83)
        self.assertEqual(dbg["reason"], "tie_nearest_stone")
        end = score_end(stones, tee=tee, house_radius=1.83)
        self.assertEqual((end.team0, end.team1), (0, 0))

    def test_team0_closer(self) -> None:
        stones = StoneCoordinate()
        for i in range(16):
            stones.stones[i] = _stone_xy(0.0, -30.0)
        tee = (2.375, 4.88)
        stones.stones[0] = _stone_xy(tee[0] + 0.1, tee[1])
        stones.stones[1] = _stone_xy(tee[0] + 0.5, tee[1])
        dbg = end_scoring_debug(stones, tee=tee, house_radius=1.83)
        self.assertEqual(dbg["reason"], "team0_nearest_wins")
        end = score_end(stones, tee=tee, house_radius=1.83)
        self.assertGreater(end.team0, 0)


if __name__ == "__main__":
    unittest.main()
