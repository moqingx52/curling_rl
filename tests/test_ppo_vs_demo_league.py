"""100-game league: Phase-1 PPO checkpoint vs DemoRobotPolicy (demo_robot/main.py logic).

Requires a trained ``artifacts/phase1_ppo_api.zip`` and DigitalCurling ``plugin_loader``;
skipped in CI or fresh clones without those artifacts.

Override paths with env:

- ``PPO_VS_DEMO_MODEL``: path to PPO zip (default ``artifacts/phase1_ppo_api.zip`` under ``curling_rl``)
- ``PPO_VS_DEMO_EPISODES``: default ``100``
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
_GAME_CFG = _REPO / "configs" / "game_default.yaml"
_DEFAULT_PPO = _REPO / "artifacts" / "phase1_ppo_api.zip"
_DEFAULT_LOADER = Path(
    os.environ.get(
        "DIGITALCURLING_PLUGIN_LOADER",
        str(
            _REPO.parent
            / "DigitalCurling"
            / "build"
            / "linux-bundle"
            / "src"
            / "plugin-loader"
            / "libdigitalcurling_plugin_loader.so"
        ),
    )
)


def _sb3_available() -> bool:
    try:
        import stable_baselines3  # noqa: F401

        return True
    except ImportError:
        return False


def _ppo_path() -> Path:
    return Path(os.environ.get("PPO_VS_DEMO_MODEL", str(_DEFAULT_PPO))).resolve()


def _episodes() -> int:
    return int(os.environ.get("PPO_VS_DEMO_EPISODES", "100"))


def _print_final_ascii_enabled() -> bool:
    raw = os.environ.get("PPO_VS_DEMO_PRINT_FINAL", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _print_one_final_ascii(*, cfg: dict, learner, opponent, seed: int) -> None:
    from curling_rl.envs import CurlingGameEnv
    from curling_rl.viz import render_ascii_sheet

    learner.reset(seed=seed)
    opponent.reset(seed=seed + 10000)
    env = CurlingGameEnv(config_path=_GAME_CFG, opponent_policy=opponent, learner_team=0)
    try:
        obs, info = env.reset(seed=seed)
        done = bool(info.get("reset_terminal", False))
        total_reward = float(info.get("auto_reward", 0.0))
        step_info: dict = {}
        while not done:
            action = learner.act(
                np.asarray(obs["stones"], dtype=np.float32).reshape(-1),
                {"context": np.asarray(obs["context"], dtype=np.float32).reshape(-1)},
            )
            obs, rew, term, trunc, step_info = env.step(action)
            total_reward += float(rew)
            done = bool(term or trunc)

        env_cfg = cfg["env"]
        sim_cfg = cfg["simulator"]
        print(
            "\n[final_ascii] PPO learner vs Demo opponent\n"
            + render_ascii_sheet(
                stones=obs["stones"],
                tee=(float(env_cfg["tee_position"][0]), float(env_cfg["tee_position"][1])),
                delivery=(float(env_cfg["delivery_position"][0]), float(env_cfg["delivery_position"][1])),
                sheet_width=float(sim_cfg["sheet_width"]),
                house_radii=tuple(float(x) for x in env_cfg.get("house_radii", [0.15, 0.61, 1.22, 1.83])),
            )
        )
        print(
            f"final_score_team0={step_info.get('score_team0', 0)} "
            f"final_score_team1={step_info.get('score_team1', 0)} "
            f"episode_return={total_reward:.4f}"
        )
        print(f"final_scoring_debug={step_info.get('scoring_debug', None)}\n")
    finally:
        env.close()


@unittest.skipUnless(_DEFAULT_LOADER.is_file(), f"missing plugin loader: {_DEFAULT_LOADER}")
@unittest.skipUnless(_sb3_available(), "install optional train deps: pip install -e '.[train]'")
@unittest.skipUnless(_ppo_path().is_file(), f"missing PPO checkpoint: {_ppo_path()} (train with scripts/train_phase1_vs_api.py)")
class TestPPOvsDemoLeague(unittest.TestCase):
    def test_ppo_learner_vs_demo_opponent_hundred_games(self) -> None:
        """PPO as learner_team=0 vs DemoRobotPolicy as opponent; report W/L/T over 100 ends."""
        from stable_baselines3 import PPO

        from curling_rl.evaluation.evaluate_match import evaluate_matches
        from curling_rl.robot import DemoRobotPolicy, SB3GamePolicy

        n = _episodes()
        with _GAME_CFG.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        model = PPO.load(str(_ppo_path()))
        ppo = SB3GamePolicy(model)
        demo = DemoRobotPolicy(cfg)

        s = evaluate_matches(
            env_config_path=_GAME_CFG,
            learner_policy=ppo,
            opponent_policy=demo,
            episodes=n,
            seed=123,
            learner_team=0,
        )
        self.assertEqual(s.episodes, n)
        self.assertEqual(s.learner_wins + s.learner_losses + s.learner_ties, n)
        print(
            f"\n[PPO learner vs Demo opponent] n={n} "
            f"W/L/T={s.learner_wins}/{s.learner_losses}/{s.learner_ties} "
            f"win_rate={s.win_rate:.4f} mean_return={s.mean_return:.4f}\n"
            f"scoring_reason_counts={s.scoring_reason_counts}\n"
        )
        if _print_final_ascii_enabled():
            _print_one_final_ascii(cfg=cfg, learner=ppo, opponent=demo, seed=123)


if __name__ == "__main__":
    unittest.main()
