from __future__ import annotations

import unittest
from pathlib import Path

from curling_rl.envs import CurlingGameEnv, CurlingMiniEnv


class TestCoordinateTransform(unittest.TestCase):
    def test_game_env_y_affine_hits_sim_anchors(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "game_default.yaml"
        env = CurlingGameEnv(config_path=cfg_path, opponent_policy=None, learner_team=0)
        try:
            tee_sim = env._to_sim_pos(*env._tee)
            delivery_sim = env._to_sim_pos(*env._delivery)
            self.assertAlmostEqual(float(tee_sim[0]), 0.0, places=6)
            self.assertAlmostEqual(float(tee_sim[1]), env._sim_tee_y, places=6)
            self.assertAlmostEqual(float(delivery_sim[1]), env._sim_delivery_y, places=6)
        finally:
            env.close()

    def test_mini_env_y_affine_hits_sim_anchors(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "env_default.yaml"
        env = CurlingMiniEnv(config_path=cfg_path)
        try:
            tee_sim = env._to_sim_pos(*env._tee)
            delivery_sim = env._to_sim_pos(*env._delivery)
            self.assertAlmostEqual(float(tee_sim[0]), 0.0, places=6)
            self.assertAlmostEqual(float(tee_sim[1]), env._sim_tee_y, places=6)
            self.assertAlmostEqual(float(delivery_sim[1]), env._sim_delivery_y, places=6)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
