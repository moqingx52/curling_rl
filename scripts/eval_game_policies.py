#!/usr/bin/env python3
"""Evaluate learner policies against fixed API rule opponent."""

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

from curling_rl.evaluation.evaluate_match import evaluate_matches
from curling_rl.robot import APIRulePolicy, Policy, TeeGreedyPolicy


class RandomPolicy(Policy):
    def __init__(self, cfg: dict) -> None:
        env = cfg["env"]
        self._low = np.array(
            [
                env["action_velocity_low"],
                env["action_angular_velocity_low"],
                env["action_angle_low"],
            ],
            dtype=np.float32,
        )
        self._high = np.array(
            [
                env["action_velocity_high"],
                env["action_angular_velocity_high"],
                env["action_angle_high"],
            ],
            dtype=np.float32,
        )
        self._rng = np.random.default_rng()

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        del obs, info
        return self._rng.uniform(self._low, self._high).astype(np.float32)


def _print(name: str, summary) -> None:
    print(
        f"[{name}] episodes={summary.episodes} "
        f"learner W/L/T={summary.learner_wins}/{summary.learner_losses}/{summary.learner_ties} "
        f"win_rate={summary.win_rate:.3f} "
        f"mean_score_diff={summary.mean_score_diff:.3f} "
        f"mean_return={summary.mean_return:.3f} "
        f"terminal_rate={summary.terminal_rate:.3f} "
        f"scoring_reason_counts={summary.scoring_reason_counts}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "game_default.yaml")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    api_opp = APIRulePolicy(cfg)
    random_policy = RandomPolicy(cfg)
    greedy_policy = TeeGreedyPolicy(cfg)
    api_as_learner = APIRulePolicy(cfg)

    s_random = evaluate_matches(
        env_config_path=args.config,
        learner_policy=random_policy,
        opponent_policy=api_opp,
        episodes=args.episodes,
        seed=args.seed,
    )
    _print("Random vs API", s_random)

    api_opp = APIRulePolicy(cfg)
    s_greedy = evaluate_matches(
        env_config_path=args.config,
        learner_policy=greedy_policy,
        opponent_policy=api_opp,
        episodes=args.episodes,
        seed=args.seed + 1000,
    )
    _print("TeeGreedy vs API", s_greedy)

    api_opp = APIRulePolicy(cfg)
    s_api = evaluate_matches(
        env_config_path=args.config,
        learner_policy=api_as_learner,
        opponent_policy=api_opp,
        episodes=args.episodes,
        seed=args.seed + 2000,
    )
    _print("API vs API", s_api)


if __name__ == "__main__":
    main()

