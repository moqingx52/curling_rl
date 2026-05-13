#!/usr/bin/env python3
"""Smoke test for one-end CurlingGameEnv with fixed API opponent."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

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

from curling_rl.envs import CurlingGameEnv
from curling_rl.robot import APIRulePolicy, TeeGreedyPolicy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "game_default.yaml")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    opponent = APIRulePolicy(cfg)
    learner = TeeGreedyPolicy(cfg)
    env = CurlingGameEnv(config_path=args.config, opponent_policy=opponent, learner_team=0)
    try:
        opponent.reset(seed=args.seed + 1)
        learner.reset(seed=args.seed)
        obs, info = env.reset(seed=args.seed)
        total = float(info.get("auto_reward", 0.0))
        done = False
        steps = 0
        step_info: dict = {}
        while not done:
            action = learner.act(np.asarray(obs["stones"], dtype=np.float32).reshape(-1), {})
            obs, rew, term, trunc, step_info = env.step(action)
            total += float(rew)
            done = term or trunc
            steps += 1
        print(f"rollout_steps={steps}")
        print(f"episode_return={total:.4f}")
        print(f"score_team0={step_info.get('score_team0', 0)} score_team1={step_info.get('score_team1', 0)}")
        print(f"score_diff_team0={step_info.get('score_diff_team0', 0)}")
        if step_info.get("scoring_debug") is not None:
            print(f"scoring_debug={step_info.get('scoring_debug')}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

