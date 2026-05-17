#!/usr/bin/env python3
"""Evaluate DemoRobotPolicy vs Phase-1 PPO with optional ASCII sheet visualization."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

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

from curling_rl.evaluation.match_viz import add_viz_cli_args, print_summary, run_match_evaluation
from curling_rl.robot import DemoRobotPolicy, SB3GamePolicy


def main() -> None:
    p = argparse.ArgumentParser(
        description="Demo simple policy vs Phase-1 PPO zip on CurlingGameEnv.",
    )
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "game_default.yaml")
    p.add_argument(
        "--ppo-model",
        type=Path,
        default=_ROOT / "artifacts" / "phase1_ppo_api.zip",
        help="Path to PPO zip saved by train_phase1_vs_api.py",
    )
    p.add_argument(
        "--learner",
        choices=("demo", "ppo"),
        default="demo",
        help="learner_team=0: 'demo' (default) or 'ppo'.",
    )
    add_viz_cli_args(p)
    p.set_defaults(episodes=30)
    args = p.parse_args()

    try:
        from stable_baselines3 import PPO
    except ImportError as e:
        print("Install: pip install -e '.[train]'", file=sys.stderr)
        raise SystemExit(1) from e

    if args.episodes < 1:
        print("--episodes must be >= 1", file=sys.stderr)
        raise SystemExit(2)

    if not args.ppo_model.is_file():
        print(f"Missing PPO checkpoint: {args.ppo_model}", file=sys.stderr)
        print("Train first: python scripts/train_phase1_vs_api.py", file=sys.stderr)
        raise SystemExit(2)

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = PPO.load(str(args.ppo_model))
    ppo_policy = SB3GamePolicy(model)
    demo_policy = DemoRobotPolicy(cfg)

    if args.learner == "demo":
        learner, opponent = demo_policy, ppo_policy
        label = "demo (learner) vs PPO (opponent)"
    else:
        learner, opponent = ppo_policy, demo_policy
        label = "PPO (learner) vs demo (opponent)"

    grid_size = (args.grid_width, args.grid_height)
    try:
        summary = run_match_evaluation(
            config_path=args.config,
            cfg=cfg,
            learner_policy=learner,
            opponent_policy=opponent,
            label=label,
            episodes=args.episodes,
            seed=args.seed,
            learner_team=0,
            viz=args.viz,
            only_final=args.only_final,
            viz_episode=args.viz_episode,
            grid_size=grid_size,
        )
    except ValueError as e:
        print(str(e), file=sys.stderr)
        raise SystemExit(2) from e

    print_summary(label, summary)


if __name__ == "__main__":
    main()
