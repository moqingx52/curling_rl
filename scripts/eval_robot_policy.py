#!/usr/bin/env python3
"""Evaluate a rule-based robot policy on CurlingMiniEnv (mean / p90 distance to tee, returns)."""

from __future__ import annotations

import argparse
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

import numpy as np
import yaml

from curling_rl.envs.curling_env import CurlingMiniEnv
from curling_rl.robot.tee_greedy import TeeGreedyPolicy


def _load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "env_default.yaml",
        help="Same YAML as CurlingMiniEnv (must include env + optional robot.tee_greedy).",
    )
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = _load_cfg(args.config)
    env = CurlingMiniEnv(config_path=args.config)
    policy = TeeGreedyPolicy(cfg)

    distances: list[float] = []
    returns: list[float] = []

    try:
        for ep in range(args.episodes):
            policy.reset(seed=args.seed + ep)
            obs, _ = env.reset(seed=args.seed + ep)
            done = False
            ep_ret = 0.0
            while not done:
                act = policy.act(obs, {})
                obs, r, term, trunc, info = env.step(act)
                ep_ret += r
                done = term or trunc
            dist = float(info["reward_components"]["distance_to_tee"])
            distances.append(dist)
            returns.append(ep_ret)
    finally:
        env.close()

    d = np.asarray(distances, dtype=np.float64)
    r = np.asarray(returns, dtype=np.float64)
    print(f"episodes={args.episodes}")
    print(f"distance_to_tee: mean={d.mean():.4f} std={d.std():.4f} p90={np.percentile(d, 90):.4f} min={d.min():.4f} max={d.max():.4f}")
    print(f"episode_return: mean={r.mean():.4f} std={r.std():.4f}")


if __name__ == "__main__":
    main()
