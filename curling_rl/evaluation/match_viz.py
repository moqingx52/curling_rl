"""Graphical visualization and multi-episode rollout for learner-vs-opponent matches."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from curling_rl.envs import CurlingGameEnv
from curling_rl.evaluation.evaluate_match import MatchEvalSummary, evaluate_matches
from curling_rl.robot.base import Policy
from curling_rl.simulation.collisions import summarize_end_collisions
from curling_rl.viz import geometry_from_config, show_sheet_frame


def add_viz_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--episodes", type=int, default=1, help="Number of ends to play.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--viz",
        action="store_true",
        help="Show matplotlib sheet after each learner shot (and opponent auto-shots).",
    )
    parser.add_argument(
        "--only-final",
        action="store_true",
        help="With --viz: show only the final frame per episode.",
    )
    parser.add_argument(
        "--viz-episode",
        type=int,
        default=-1,
        metavar="N",
        help="With --viz and episodes>1: visualize only episode N (0-based). -1 = last episode.",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.5,
        help="Seconds to pause between frames when --viz is set.",
    )


def show_frame(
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


def _append_shot_infos(out: list[dict[str, Any]], info: dict[str, Any]) -> None:
    if info.get("learner_turn_executed") and "collision_event_count" in info:
        out.append(info)
    for auto in info.get("auto_shots") or []:
        if isinstance(auto, dict) and "collision_event_count" in auto:
            out.append(auto)


def _collision_suffix(info: dict[str, Any]) -> str:
    if not info.get("had_collision"):
        return " collisions=0"
    others = info.get("collision_other_stone_ids") or []
    return (
        f" collisions={int(info.get('collision_event_count', 0))}"
        f" other_stones={list(others)}"
    )


def learner_info(obs: dict[str, np.ndarray], learner_team: int) -> dict[str, Any]:
    return {
        "shot_num": int(obs["context"][0] * 16.0),
        "current_team": learner_team,
        "is_init": int(obs["context"][0] <= 1e-6),
        "context": np.asarray(obs["context"], dtype=np.float32).reshape(-1),
        "obs_dict": obs,
    }


def run_visual_episode(
    *,
    config_path: Path,
    cfg: dict,
    learner_policy: Policy,
    opponent_policy: Policy,
    learner_team: int,
    seed: int,
    episode_id: int,
    pause_sec: float,
    only_final: bool,
) -> tuple[float, float, dict[str, Any]]:
    opponent_policy.reset(seed=seed + 10000)
    learner_policy.reset(seed=seed)
    env = CurlingGameEnv(
        config_path=config_path,
        opponent_policy=opponent_policy,
        learner_team=learner_team,
    )
    try:
        obs, info = env.reset(seed=seed)
        total_reward = float(info.get("auto_reward", 0.0))
        done = bool(info.get("reset_terminal", False))
        step_info: dict[str, Any] = {}
        shot_infos: list[dict[str, Any]] = []
        _append_shot_infos(shot_infos, info)

        if not only_final:
            show_frame(
                title=f"[ep {episode_id}] after reset",
                stones=obs["stones"],
                cfg=cfg,
                pause_sec=pause_sec,
            )

        while not done:
            flat = np.asarray(obs["stones"], dtype=np.float32).reshape(-1)
            action = learner_policy.act(flat, learner_info(obs, learner_team))
            obs, reward, terminated, truncated, step_info = env.step(action)
            total_reward += float(reward)
            done = bool(terminated or truncated)
            _append_shot_infos(shot_infos, step_info)

            if not only_final:
                shot_num = int(step_info.get("shot_num", -1))
                auto_shots = step_info.get("auto_shots", [])
                auto_count = len(auto_shots) if auto_shots is not None else 0
                show_frame(
                    title=(
                        f"[ep {episode_id}] after learner shot={shot_num} "
                        f"auto_shots={auto_count} reward={float(reward):.3f}"
                        f"{_collision_suffix(step_info)}"
                    ),
                    stones=obs["stones"],
                    cfg=cfg,
                    pause_sec=pause_sec,
                )

        if only_final:
            show_frame(
                title=f"[ep {episode_id}] final frame",
                stones=obs["stones"],
                cfg=cfg,
                pause_sec=pause_sec,
            )

        score_diff = float(step_info.get("score_diff_team0", 0.0))
        if learner_team == 1:
            score_diff = -score_diff

        print()
        print(f"[ep {episode_id}] episode_return={total_reward:.4f}")
        print(
            f"[ep {episode_id}] score_team0={step_info.get('score_team0', 0)} "
            f"score_team1={step_info.get('score_team1', 0)} "
            f"score_diff_learner={score_diff:.1f}"
        )
        if step_info.get("scoring_debug") is not None:
            print(f"[ep {episode_id}] scoring_debug={step_info.get('scoring_debug')}")

        collision_summary = summarize_end_collisions(shot_infos)
        print(
            f"[ep {episode_id}] engine_collision_summary={collision_summary} "
            f"(fcv1 GetCollisions per frame, not stone-displacement inference)"
        )
        step_info = {**step_info, "engine_collision_summary": collision_summary}

        return total_reward, score_diff, step_info
    finally:
        env.close()
        try:
            import matplotlib.pyplot as plt

            plt.close("all")
        except ImportError:
            pass


def _run_silent_episode(
    *,
    config_path: Path,
    learner_policy: Policy,
    opponent_policy: Policy,
    learner_team: int,
    seed: int,
) -> tuple[float, float, dict[str, Any]]:
    opponent_policy.reset(seed=seed + 10000)
    learner_policy.reset(seed=seed)
    env = CurlingGameEnv(
        config_path=config_path,
        opponent_policy=opponent_policy,
        learner_team=learner_team,
    )
    try:
        obs, reset_info = env.reset(seed=seed)
        done = False
        ep_ret = float(reset_info.get("auto_reward", 0.0))
        step_info: dict[str, Any] = {}
        while not done:
            flat = np.asarray(obs["stones"], dtype=np.float32).reshape(-1)
            act = learner_policy.act(flat, learner_info(obs, learner_team))
            obs, rew, term, trunc, step_info = env.step(act)
            done = term or trunc
            ep_ret += float(rew)
    finally:
        env.close()

    score_diff = float(step_info.get("score_diff_team0", 0.0))
    if learner_team == 1:
        score_diff = -score_diff
    return ep_ret, score_diff, step_info


def _summary_from_episodes(
    *,
    episodes: int,
    returns: list[float],
    diffs: list[float],
    wins: int,
    losses: int,
    ties: int,
    reason_counter: dict[str, int],
    last_debug: dict[str, Any] | None,
) -> MatchEvalSummary:
    arr_r = np.asarray(returns, dtype=np.float64) if returns else np.asarray([0.0])
    arr_d = np.asarray(diffs, dtype=np.float64) if diffs else np.asarray([0.0])
    terminals = sum(1 for _ in returns)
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


def print_summary(label: str, summary: MatchEvalSummary) -> None:
    print(
        f"\n[{label}] episodes={summary.episodes} "
        f"learner W/L/T={summary.learner_wins}/{summary.learner_losses}/{summary.learner_ties} "
        f"win_rate={summary.win_rate:.3f} mean_score_diff={summary.mean_score_diff:.3f} "
        f"mean_return={summary.mean_return:.3f} "
        f"scoring_reason_counts={summary.scoring_reason_counts}"
    )
    if summary.scoring_debug_last:
        print(f"scoring_debug_last={summary.scoring_debug_last}")


def run_match_evaluation(
    *,
    config_path: Path,
    cfg: dict,
    learner_policy: Policy,
    opponent_policy: Policy,
    label: str,
    episodes: int,
    seed: int,
    learner_team: int,
    viz: bool,
    only_final: bool,
    viz_episode: int,
    pause_sec: float,
) -> MatchEvalSummary:
    if viz:
        print(f"Match visualization: {label}")

        viz_index = episodes - 1 if viz_episode < 0 else viz_episode
        if viz_index < 0 or viz_index >= episodes:
            raise ValueError(
                f"--viz-episode {viz_episode} out of range for {episodes} episodes"
            )

        returns: list[float] = []
        diffs: list[float] = []
        wins = losses = ties = 0
        reason_counter: dict[str, int] = {}
        last_debug: dict[str, Any] | None = None

        for ep in range(episodes):
            ep_seed = seed + ep
            if ep == viz_index:
                ep_ret, score_diff, step_info = run_visual_episode(
                    config_path=config_path,
                    cfg=cfg,
                    learner_policy=learner_policy,
                    opponent_policy=opponent_policy,
                    learner_team=learner_team,
                    seed=ep_seed,
                    episode_id=ep,
                    pause_sec=pause_sec,
                    only_final=only_final,
                )
            else:
                ep_ret, score_diff, step_info = _run_silent_episode(
                    config_path=config_path,
                    learner_policy=learner_policy,
                    opponent_policy=opponent_policy,
                    learner_team=learner_team,
                    seed=ep_seed,
                )

            returns.append(ep_ret)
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
                reason_counter[reason] = reason_counter.get(reason, 0) + 1

        return _summary_from_episodes(
            episodes=episodes,
            returns=returns,
            diffs=diffs,
            wins=wins,
            losses=losses,
            ties=ties,
            reason_counter=reason_counter,
            last_debug=last_debug,
        )

    return evaluate_matches(
        env_config_path=config_path,
        learner_policy=learner_policy,
        opponent_policy=opponent_policy,
        episodes=episodes,
        seed=seed,
        learner_team=learner_team,
    )
