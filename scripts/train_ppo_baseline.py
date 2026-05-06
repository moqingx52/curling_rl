#!/usr/bin/env python3
"""Short PPO run on CurlingMiniEnv (requires pip install -e '.[train]')."""

from __future__ import annotations

import os
import sys
from pathlib import Path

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


def main() -> None:
    try:
        from stable_baselines3 import PPO  # noqa: WPS433 — runtime optional dep
        from stable_baselines3.common.env_util import make_vec_env
    except ImportError as e:
        print("Install training deps: pip install -e '.[train]'", file=sys.stderr)
        raise SystemExit(1) from e

    from curling_rl.envs.curling_env import CurlingMiniEnv

    def _make():
        return CurlingMiniEnv()

    venv = make_vec_env(_make, n_envs=1)
    model = PPO("MlpPolicy", venv, verbose=1, learning_rate=3e-4, n_steps=64, batch_size=32)
    model.learn(total_timesteps=512, progress_bar=False)
    obs = venv.reset()
    for _ in range(3):
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, _, _ = venv.step(action)
        print(f"eval_step reward={float(rewards[0]):.4f}")
    venv.close()


if __name__ == "__main__":
    main()
