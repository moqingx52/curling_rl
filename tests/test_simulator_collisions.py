from __future__ import annotations

import unittest

from curling_rl.bindings.dc_loader import DCLoaderSession, StoneCoordinate, StoneSlot
from curling_rl.simulation.collisions import (
    collision_event_to_log,
    summarize_end_collisions,
    summarize_shot_collisions,
)


class TestCollisionSummaries(unittest.TestCase):
    def test_summarize_shot_collisions(self) -> None:
        events = [
            {
                "a": {"id": 0, "stone": {"position": {"x": 0.0, "y": 1.0}}},
                "b": {"id": 2, "stone": {"position": {"x": 0.1, "y": 0.9}}},
                "normal_impulse": 1.5,
                "tangent_impulse": 0.2,
            }
        ]
        summary = summarize_shot_collisions(events, moving_stone_index=0)
        self.assertTrue(summary["had_collision"])
        self.assertEqual(summary["collision_event_count"], 1)
        self.assertEqual(summary["collision_other_stone_ids"], [2])
        self.assertEqual(len(summary["collision_events"]), 1)
        self.assertEqual(summary["collision_events"][0]["normal_impulse"], 1.5)

    def test_summarize_end_collisions(self) -> None:
        shots = [
            {"had_collision": True, "collision_event_count": 2},
            {"had_collision": False, "collision_event_count": 0},
        ]
        end = summarize_end_collisions(shots)
        self.assertEqual(end["shots_total"], 2)
        self.assertEqual(end["shots_with_collision"], 1)
        self.assertEqual(end["collision_event_count"], 2)

    def test_collision_event_to_log(self) -> None:
        log = collision_event_to_log(
            {
                "a": {"id": 1, "stone": {"position": {"x": 1.0, "y": 2.0}}},
                "b": {"id": 3, "stone": {"position": {"x": 3.0, "y": 4.0}}},
                "normal_impulse": 0.5,
                "tangent_impulse": 0.0,
            }
        )
        self.assertEqual(log["a_id"], 1)
        self.assertEqual(log["b_id"], 3)
        self.assertEqual(log["a_position"], [1.0, 2.0])


def _loader_available() -> bool:
    try:
        DCLoaderSession()
        return True
    except FileNotFoundError:
        return False


@unittest.skipUnless(_loader_available(), "DigitalCurling plugin_loader not built")
class TestDCLoaderCollisions(unittest.TestCase):
    def test_two_stone_collision_events(self) -> None:
        with DCLoaderSession() as session:
            session.setup_simulator("fcv1", None)
            sim_id = session.simulator_id
            stones = StoneCoordinate()
            s0 = StoneSlot()
            s0.position.x, s0.position.y = 0.0, 10.0
            s0.translational_velocity.x, s0.translational_velocity.y = 0.0, -1.0
            stones.stones[0] = s0
            s1 = StoneSlot()
            s1.position.x, s1.position.y = 0.0, 5.0
            stones.stones[1] = s1
            session.simulator_set_stones(sim_id, stones)
            events = session.simulator_simulate_full(sim_id, sheet_width=0.0)
            self.assertGreater(len(events), 0)
            summary = summarize_shot_collisions(events, moving_stone_index=0)
            self.assertTrue(summary["had_collision"])
            self.assertIn(1, summary["collision_other_stone_ids"])


if __name__ == "__main__":
    unittest.main()
