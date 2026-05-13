from __future__ import annotations

import unittest

from pathlib import Path

import numpy as np
import yaml

from curling_rl.robot.demo_robot_policy import DemoRobotPolicy


class TestDemoRobotPolicy(unittest.TestCase):
    def test_empty_house_returns_action_shape(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "game_default.yaml"
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        pol = DemoRobotPolicy(cfg)
        obs = np.zeros(64, dtype=np.float32)
        a = pol.act(obs, {"current_team": 0})
        self.assertEqual(a.shape, (3,))
        self.assertTrue(np.all(np.isfinite(a)))


if __name__ == "__main__":
    unittest.main()
