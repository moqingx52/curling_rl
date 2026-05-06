#!/usr/bin/env python3
"""Random policy rollout smoke test for CurlingMiniEnv."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow running without pip install -e .
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault(
    "DIGITALCURLING_PLUGIN_LOADER",
    str(
        _ROOT.parent
        / "DigitalCurling"
        / "build"
        / "linux-bundle"
        / "src"
        / "plugin-loader"
        / "libdigitalcurling_plugin_loader.so"
    ),
)

import numpy as np

from curling_rl.envs.curling_env import CurlingMiniEnv


def main() -> None:
    env = CurlingMiniEnv()
    try:
        ep_returns = []
        for ep in range(5):
            obs, _ = env.reset(seed=ep)
            done = False
            total = 0.0
            while not done:
                act = env.action_space.sample()
                obs, r, term, trunc, info = env.step(act)
                total += r
                done = term or trunc
            ep_returns.append(total)
            print(f"episode {ep}: return={total:.4f} info_keys={list(info)}")
        print(f"mean_return={float(np.mean(ep_returns)):.4f} std={float(np.std(ep_returns)):.4f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
