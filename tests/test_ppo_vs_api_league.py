"""100-game league: Phase-2 PPO checkpoint vs APIRulePolicy."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
_GAME_CFG = _REPO / "configs" / "game_default.yaml"
_DEFAULT_PPO = _REPO / "artifacts" / "phase2_ppo_api_best.zip"
_DEFAULT_VECNORM = _REPO / "artifacts" / "phase2_vecnormalize_best.pkl"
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
    return Path(os.environ.get("PPO_VS_API_MODEL", str(_DEFAULT_PPO))).resolve()


def _vecnorm_path() -> Path:
    return Path(os.environ.get("PPO_VS_API_VECNORM", str(_DEFAULT_VECNORM))).resolve()


def _episodes() -> int:
    return int(os.environ.get("PPO_VS_API_EPISODES", "100"))


def _min_win_rate() -> float:
    return float(os.environ.get("PPO_VS_API_MIN_WIN_RATE", "0.60"))


def _print_final_ascii_enabled() -> bool:
    raw = os.environ.get("PPO_VS_API_PRINT_FINAL", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _load_obs_transform(cfg: dict[str, Any]) -> tuple[Callable[[np.ndarray], np.ndarray] | None, Any | None]:
    vecnorm_path = _vecnorm_path()
    if not vecnorm_path.is_file():
        return None, None

    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from curling_rl.envs import CurlingGameEnv, FlattenGameObservation
    from curling_rl.robot import APIRulePolicy

    def _make():
        env = CurlingGameEnv(config_path=_GAME_CFG, opponent_policy=APIRulePolicy(cfg), learner_team=0)
        return FlattenGameObservation(env)

    dummy = DummyVecEnv([_make])
    vecnorm = VecNormalize.load(str(vecnorm_path), dummy)
    vecnorm.training = False
    vecnorm.norm_reward = False

    def _transform(obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        out = vecnorm.normalize_obs(arr)
        return np.asarray(out, dtype=np.float32).reshape(-1)

    return _transform, dummy


def _print_one_final_ascii(*, cfg: dict[str, Any], learner, opponent, seed: int) -> None:
    from curling_rl.envs import CurlingGameEnv
    from curling_rl.viz import render_ascii_sheet

    learner.reset(seed=seed)
    opponent.reset(seed=seed + 10000)
    env = CurlingGameEnv(config_path=_GAME_CFG, opponent_policy=opponent, learner_team=0)
    try:
        obs, info = env.reset(seed=seed)
        done = bool(info.get("reset_terminal", False))
        total_reward = float(info.get("auto_reward", 0.0))
        step_info: dict[str, Any] = {}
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
            "\n[final_ascii] PPO learner vs API opponent\n"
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
@unittest.skipUnless(_ppo_path().is_file(), f"missing PPO checkpoint: {_ppo_path()} (train with scripts/train_phase2_vs_api.py)")
class TestPPOvsAPILeague(unittest.TestCase):
    def test_ppo_learner_vs_api_opponent_hundred_games(self) -> None:
        """PPO as learner_team=0 vs APIRulePolicy as opponent."""
        from stable_baselines3 import PPO

        from curling_rl.evaluation.evaluate_match import evaluate_matches
        from curling_rl.robot import APIRulePolicy, SB3GamePolicy

        n = _episodes()
        min_wr = _min_win_rate()
        with _GAME_CFG.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        model = PPO.load(str(_ppo_path()))
        obs_transform, cleanup = _load_obs_transform(cfg)
        ppo = SB3GamePolicy(model, obs_transform=obs_transform)
        api = APIRulePolicy(cfg)
        try:
            s = evaluate_matches(
                env_config_path=_GAME_CFG,
                learner_policy=ppo,
                opponent_policy=api,
                episodes=n,
                seed=123,
                learner_team=0,
            )
        finally:
            if cleanup is not None:
                cleanup.close()

        self.assertEqual(s.episodes, n)
        self.assertEqual(s.learner_wins + s.learner_losses + s.learner_ties, n)
        self.assertGreaterEqual(
            s.win_rate,
            min_wr,
            f"PPO win rate {s.win_rate:.3f} < required {min_wr:.3f}.",
        )
        print(
            f"\n[PPO learner vs API opponent] n={n} "
            f"W/L/T={s.learner_wins}/{s.learner_losses}/{s.learner_ties} "
            f"win_rate={s.win_rate:.4f} mean_return={s.mean_return:.4f}\n"
            f"scoring_reason_counts={s.scoring_reason_counts}\n"
        )
        if _print_final_ascii_enabled():
            _print_one_final_ascii(cfg=cfg, learner=ppo, opponent=api, seed=123)


if __name__ == "__main__":
    unittest.main()
