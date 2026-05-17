#!/usr/bin/env python3
"""Evaluate APIRulePolicy vs PPO with optional ASCII sheet visualization."""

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

from curling_rl.evaluation.match_viz import add_viz_cli_args, print_summary, run_match_evaluation
from curling_rl.envs import CurlingGameEnv, FlattenGameObservation
from curling_rl.robot import APIRulePolicy, SB3GamePolicy


def main() -> None:
    p = argparse.ArgumentParser(
        description="API tactical robot vs PPO checkpoint on CurlingGameEnv.",
    )
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "game_default.yaml")
    p.add_argument(
        "--ppo-model",
        type=Path,
        default=_ROOT / "artifacts" / "phase2_ppo_api_best.zip",
        help="PPO zip from train_phase2_vs_api.py",
    )
    p.add_argument(
        "--vecnorm-model",
        type=Path,
        default=_ROOT / "artifacts" / "phase2_vecnormalize_best.pkl",
        help="Optional VecNormalize stats pkl for phase-2 PPO (used if file exists).",
    )
    p.add_argument(
        "--learner",
        choices=("api", "ppo"),
        default="ppo",
        help="learner_team=0: 'ppo' (default) or 'api'.",
    )
    add_viz_cli_args(p)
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
        print("Train first: python scripts/train_phase2_vs_api.py", file=sys.stderr)
        raise SystemExit(2)

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = PPO.load(str(args.ppo_model))
    obs_transform = None
    vecnorm_dummy = None
    if args.vecnorm_model.is_file():
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        def _make_dummy():
            opp = APIRulePolicy(cfg)
            env = CurlingGameEnv(config_path=args.config, opponent_policy=opp, learner_team=0)
            return FlattenGameObservation(env)

        vecnorm_dummy = DummyVecEnv([_make_dummy])
        vecnorm = VecNormalize.load(str(args.vecnorm_model), vecnorm_dummy)
        vecnorm.training = False
        vecnorm.norm_reward = False
        obs_transform = lambda x: vecnorm.normalize_obs(np.asarray(x, dtype=np.float32).reshape(1, -1)).reshape(-1)

    ppo_policy = SB3GamePolicy(model, obs_transform=obs_transform)
    api_policy = APIRulePolicy(cfg)

    if args.learner == "ppo":
        learner, opponent = ppo_policy, api_policy
        label = "PPO (learner) vs API (opponent)"
    else:
        learner, opponent = api_policy, ppo_policy
        label = "API (learner) vs PPO (opponent)"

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
    if vecnorm_dummy is not None:
        vecnorm_dummy.close()


if __name__ == "__main__":
    main()
