#!/usr/bin/env python3
"""Run CurlingGameEnv matches: demo_robot strategy vs API rule (or swap roles)."""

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
from curling_rl.robot import APIRulePolicy, DemoRobotPolicy


def main() -> None:
    p = argparse.ArgumentParser(description="Verify demo_robot policy vs API in CurlingGameEnv.")
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "game_default.yaml")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--learner",
        choices=("demo", "api"),
        default="demo",
        help="Which policy controls learner_team (opponent is the other).",
    )
    args = p.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.learner == "demo":
        learner = DemoRobotPolicy(cfg)
        opponent = APIRulePolicy(cfg)
    else:
        learner = APIRulePolicy(cfg)
        opponent = DemoRobotPolicy(cfg)

    s = evaluate_matches(
        env_config_path=args.config,
        learner_policy=learner,
        opponent_policy=opponent,
        episodes=args.episodes,
        seed=args.seed,
        learner_team=0,
    )
    print(
        f"[{args.learner} as learner vs other] episodes={s.episodes} "
        f"win_rate={s.win_rate:.3f} mean_score_diff={s.mean_score_diff:.3f} "
        f"mean_return={s.mean_return:.3f} scoring_reason_counts={s.scoring_reason_counts}"
    )
    if s.scoring_debug_last:
        print(f"scoring_debug_last={s.scoring_debug_last}")


if __name__ == "__main__":
    main()
