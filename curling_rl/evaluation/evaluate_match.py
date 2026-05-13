"""Helpers to evaluate learner-vs-opponent matches on CurlingGameEnv."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from curling_rl.envs.curling_game_env import CurlingGameEnv
from curling_rl.evaluation.rollout_logger import RolloutLogger
from curling_rl.robot.base import Policy


def _flatten_stones(obs: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(obs["stones"], dtype=np.float32).reshape(-1)


@dataclass
class MatchEvalSummary:
    episodes: int
    win_rate: float
    mean_score_diff: float
    mean_return: float
    terminal_rate: float
    scoring_reason_counts: dict[str, int] = field(default_factory=dict)
    scoring_debug_last: dict[str, Any] | None = None
    learner_wins: int = 0
    learner_losses: int = 0
    learner_ties: int = 0


def evaluate_matches(
    *,
    env_config_path: str | Path,
    learner_policy: Policy,
    opponent_policy: Policy,
    episodes: int,
    seed: int = 0,
    learner_team: int = 0,
    logger: RolloutLogger | None = None,
) -> MatchEvalSummary:
    returns: list[float] = []
    diffs: list[float] = []
    wins = 0
    losses = 0
    ties = 0
    terminals = 0
    reason_counter: Counter[str] = Counter()
    last_debug: dict[str, Any] | None = None

    for ep in range(episodes):
        learner_policy.reset(seed=seed + ep)
        opponent_policy.reset(seed=seed + ep + 10000)
        env = CurlingGameEnv(
            config_path=env_config_path,
            opponent_policy=opponent_policy,
            learner_team=learner_team,
        )
        try:
            obs, reset_info = env.reset(seed=seed + ep)
            done = False
            ep_ret = float(reset_info.get("auto_reward", 0.0))
            step_info: dict[str, Any] = {}
            while not done:
                flat = _flatten_stones(obs)
                learner_info: dict[str, Any] = {
                    "shot_num": int(obs["context"][0] * 16.0),
                    "current_team": learner_team,
                    "is_init": int(obs["context"][0] <= 1e-6),
                    "context": np.asarray(obs["context"], dtype=np.float32).reshape(-1),
                    "obs_dict": obs,
                }
                act = learner_policy.act(flat, learner_info)
                obs, rew, term, trunc, step_info = env.step(act)
                done = term or trunc
                ep_ret += float(rew)
                if logger is not None and "shot_num" in step_info:
                    logger.log_shot(
                        episode_id=ep,
                        shot_num=int(step_info["shot_num"]),
                        acting_team=int(step_info.get("current_team", learner_team)),
                        selected_tactic=None,
                        residual=None,
                        reward=float(rew),
                        info=step_info,
                    )
            returns.append(ep_ret)
            if done:
                terminals += 1
            if not step_info and reset_info.get("reset_terminal"):
                step_info = {k: v for k, v in reset_info.items() if k != "auto_shots"}
            score_diff = float(step_info.get("score_diff_team0", 0.0))
            if learner_team == 1:
                score_diff = -score_diff
            diffs.append(score_diff)
            if score_diff > 0:
                wins += 1
            elif score_diff < 0:
                losses += 1
            else:
                ties += 1
            dbg = step_info.get("scoring_debug")
            if isinstance(dbg, dict):
                last_debug = dbg
                reason = str(dbg.get("reason", "unknown"))
                reason_counter[reason] += 1
        finally:
            env.close()

    arr_r = np.asarray(returns, dtype=np.float64) if returns else np.asarray([0.0])
    arr_d = np.asarray(diffs, dtype=np.float64) if diffs else np.asarray([0.0])
    return MatchEvalSummary(
        episodes=episodes,
        win_rate=float(wins / max(1, episodes)),
        mean_score_diff=float(arr_d.mean()),
        mean_return=float(arr_r.mean()),
        terminal_rate=float(terminals / max(1, episodes)),
        scoring_reason_counts=dict(reason_counter),
        scoring_debug_last=last_debug,
        learner_wins=wins,
        learner_losses=losses,
        learner_ties=ties,
    )

