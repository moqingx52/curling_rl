from __future__ import annotations

import unittest

import numpy as np

from curling_rl.tactics.mapping import BestShot, bestshot_to_action, bestshot_target_x
from curling_rl.tactics.state_adapter import observation_to_xy16, reorder_state_list, state_list_from_obs


class TestStateAdapter(unittest.TestCase):
    def test_observation_to_xy16(self) -> None:
        obs = np.zeros((64,), dtype=np.float32)
        for i in range(16):
            obs[i * 4 + 0] = i + 0.1
            obs[i * 4 + 1] = i + 0.2
        xy = observation_to_xy16(obs)
        self.assertEqual(len(xy), 16)
        self.assertAlmostEqual(xy[3][0], 3.1, places=6)
        self.assertAlmostEqual(xy[3][1], 3.2, places=6)

    def test_reorder_state_list(self) -> None:
        state = [[float(i), float(i) + 10.0] for i in range(16)]
        perm = list(range(15, -1, -1))
        out = reorder_state_list(state, permutation=perm)
        self.assertEqual(out[0], [15.0, 25.0])
        self.assertEqual(out[-1], [0.0, 10.0])

    def test_state_list_from_obs_with_permutation(self) -> None:
        obs = np.zeros((64,), dtype=np.float32)
        obs[0] = 1.0
        obs[1] = 2.0
        obs[4] = 3.0
        obs[5] = 4.0
        out = state_list_from_obs(obs, permutation=[1, 0] + list(range(2, 16)))
        self.assertEqual(out[0], [3.0, 4.0])
        self.assertEqual(out[1], [1.0, 2.0])


class TestMapping(unittest.TestCase):
    def test_bestshot_target_x_modes(self) -> None:
        self.assertAlmostEqual(bestshot_target_x(0.2, delivery_x=2.0, tee_x=3.0, mode="delivery_offset"), 2.2)
        self.assertAlmostEqual(bestshot_target_x(0.2, delivery_x=2.0, tee_x=3.0, mode="centerline_offset"), 3.2)

    def test_bestshot_to_action(self) -> None:
        action = bestshot_to_action(
            BestShot(v0=2.7, h0=0.0, w0=0.0),
            delivery=(2.375, 10.61),
            tee=(2.375, 4.88),
            angle_low=-1.58,
            angle_high=1.58,
            mode="centerline_offset",
        )
        self.assertAlmostEqual(float(action[0]), 2.7, places=6)
        self.assertAlmostEqual(float(action[1]), 0.0, places=6)
        # Straight down from delivery to tee, clipped around -pi/2.
        self.assertTrue(-1.58 <= float(action[2]) <= -1.55)


if __name__ == "__main__":
    unittest.main()

