#!/usr/bin/env python3
"""Evaluate DemoRobotPolicy vs a trained Phase-1 PPO checkpoint (CurlingGameEnv)."""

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

from curling_rl.evaluation.evaluate_match import evaluate_matches
from curling_rl.robot import DemoRobotPolicy, SB3GamePolicy


def main() -> None:
    try:
        from stable_baselines3 import PPO
    except ImportError as e:
        print("Install: pip install -e '.[train]'", file=sys.stderr)
        raise SystemExit(1) from e

    p = argparse.ArgumentParser(description="Demo simple policy vs Phase-1 PPO zip on CurlingGameEnv.")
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
        help="Who is learner_team=0: 'demo' (simple robot) or 'ppo' (checkpoint).",
    )
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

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

    s = evaluate_matches(
        env_config_path=args.config,
        learner_policy=learner,
        opponent_policy=opponent,
        episodes=args.episodes,
        seed=args.seed,
        learner_team=0,
    )
    print(f"[{label}] episodes={s.episodes} "
          f"learner W/L/T={s.learner_wins}/{s.learner_losses}/{s.learner_ties} "
          f"win_rate={s.win_rate:.3f} mean_score_diff={s.mean_score_diff:.3f} "
          f"mean_return={s.mean_return:.3f} scoring_reason_counts={s.scoring_reason_counts}")
    if s.scoring_debug_last:
        print(f"scoring_debug_last={s.scoring_debug_last}")


if __name__ == "__main__":
    main()
