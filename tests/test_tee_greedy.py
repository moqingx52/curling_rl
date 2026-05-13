from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import yaml

from curling_rl.robot.tee_greedy import TeeGreedyPolicy


class TestTeeGreedyPolicy(unittest.TestCase):
    def test_default_geometry_aims_negative_pi_over_two(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "game_default.yaml"
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        pol = TeeGreedyPolicy(cfg)
        a = pol.act(np.zeros(64, dtype=np.float32), {})
        self.assertEqual(a.shape, (3,))
        # For default delivery/tee in config, release angle should be ~ -pi/2.
        self.assertTrue(-1.58 <= float(a[2]) <= -1.55)


if __name__ == "__main__":
    unittest.main()
