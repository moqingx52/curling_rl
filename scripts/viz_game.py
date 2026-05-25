#!/usr/bin/env python3
"""Matplotlib visualization rollout for one-end CurlingGameEnv."""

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
from curling_rl.viz import geometry_from_config, show_sheet_frame


def _build_learner(name: str, cfg: dict) -> TeeGreedyPolicy | None:
    if name == "tee_greedy":
        return TeeGreedyPolicy(cfg)
    if name == "random":
        return None
    raise ValueError(f"Unsupported learner: {name}")


def _show_frame(
    *,
    title: str,
    stones: np.ndarray,
    cfg: dict,
    pause_sec: float,
) -> None:
    geometry = geometry_from_config(cfg)
    print()
    print(title)
    show_sheet_frame(
        stones=stones,
        geometry=geometry,
        title=title,
        pause_sec=pause_sec,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=_ROOT / "configs" / "game_default.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learner", choices=["tee_greedy", "random"], default="tee_greedy")
    parser.add_argument("--only-final", action="store_true")
    parser.add_argument("--pause", type=float, default=0.5, help="Seconds between frames.")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    learner_policy = _build_learner(args.learner, cfg)
    opponent = APIRulePolicy(cfg)
    env = CurlingGameEnv(config_path=args.config, opponent_policy=opponent, learner_team=0)

    try:
        opponent.reset(seed=args.seed + 1)
        if learner_policy is not None:
            learner_policy.reset(seed=args.seed)

        obs, info = env.reset(seed=args.seed)
        total_reward = float(info.get("auto_reward", 0.0))
        done = bool(info.get("reset_terminal", False))
        step_info: dict[str, object] = {}

        if not args.only_final:
            _show_frame(
                title="after reset",
                stones=obs["stones"],
                cfg=cfg,
                pause_sec=args.pause,
            )

        while not done:
            if learner_policy is None:
                action = env.action_space.sample()
            else:
                action = learner_policy.act(np.asarray(obs["stones"], dtype=np.float32).reshape(-1), {})

            obs, reward, terminated, truncated, step_info = env.step(action)
            total_reward += float(reward)
            done = bool(terminated or truncated)

            if not args.only_final:
                shot_num = int(step_info.get("shot_num", -1))
                auto_count = len(step_info.get("auto_shots", []))
                _show_frame(
                    title=(
                        f"after learner shot={shot_num} auto_shots={auto_count} "
                        f"reward={float(reward):.3f}"
                    ),
                    stones=obs["stones"],
                    cfg=cfg,
                    pause_sec=args.pause,
                )

        if args.only_final:
            _show_frame(
                title="final frame",
                stones=obs["stones"],
                cfg=cfg,
                pause_sec=args.pause,
            )

        print()
        print(f"episode_return={total_reward:.4f}")
        if step_info:
            print(f"score_team0={step_info.get('score_team0', 0)} score_team1={step_info.get('score_team1', 0)}")
            print(f"score_diff_team0={step_info.get('score_diff_team0', 0)}")
            print(f"scoring_debug={step_info.get('scoring_debug', None)}")
    finally:
        env.close()
        try:
            import matplotlib.pyplot as plt

            plt.close("all")
        except ImportError:
            pass


if __name__ == "__main__":
    main()
