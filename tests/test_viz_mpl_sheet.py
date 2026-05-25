"""Unit tests for matplotlib sheet renderer (Agg backend)."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

os.environ.setdefault("MPLBACKEND", "Agg")

_REPO = Path(__file__).resolve().parents[1]
_GAME_CFG = _REPO / "configs" / "game_default.yaml"


def _matplotlib_available() -> bool:
    try:
        import matplotlib  # noqa: F401

        return True
    except ImportError:
        return False


@unittest.skipUnless(_matplotlib_available(), "install optional viz deps: pip install -e '.[viz]'")
class TestMplSheet(unittest.TestCase):
    def setUp(self) -> None:
        import matplotlib.pyplot as plt

        self.plt = plt

    def test_render_sheet_counts(self) -> None:
        from curling_rl.viz import geometry_from_config, render_sheet

        with _GAME_CFG.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        geometry = geometry_from_config(cfg)
        n_rings = len(geometry.house_radii)

        stones = np.zeros((16, 4), dtype=np.float32)
        tee_x, tee_y = geometry.tee
        stones[0, 0] = tee_x
        stones[0, 1] = tee_y
        stones[1, 0] = tee_x + 0.5
        stones[1, 1] = tee_y + 0.3

        fig, ax = self.plt.subplots()
        try:
            render_sheet(ax, stones=stones, geometry=geometry)
            rings = [p for p in ax.patches if isinstance(p, Circle) and not p.get_fill()]
            stones_drawn = [p for p in ax.patches if isinstance(p, Circle) and p.get_fill()]
            lines = [l for l in ax.get_lines() if isinstance(l, Line2D)]

            self.assertEqual(len(rings), n_rings)
            self.assertGreaterEqual(len(stones_drawn), 1)
            self.assertGreaterEqual(len(lines), 3)
        finally:
            self.plt.close(fig)

    def test_save_sheet_frame(self) -> None:
        from curling_rl.viz import geometry_from_config, save_sheet_frame

        with _GAME_CFG.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        geometry = geometry_from_config(cfg)
        stones = np.zeros((16, 4), dtype=np.float32)
        out = _REPO / "artifacts" / "test_viz_mpl_sheet.png"
        path = save_sheet_frame(
            stones=stones,
            geometry=geometry,
            path=out,
            title="test",
        )
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 500)


if __name__ == "__main__":
    unittest.main()
