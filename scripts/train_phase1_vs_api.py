#!/usr/bin/env python3
"""Train PPO learner against fixed APIRulePolicy opponent (Phase 1)."""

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

from curling_rl.envs import CurlingGameEnv, FlattenGameObservation
from curling_rl.evaluation.evaluate_match import evaluate_matches
from curling_rl.evaluation.rollout_logger import RolloutLogger
from curling_rl.robot import APIRulePolicy, Policy


class SB3PolicyAdapter(Policy):
    def __init__(self, model) -> None:
        self._model = model

    def reset(self, *, seed: int | None = None) -> None:
        del seed

    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        context = np.asarray(info.get("context", []), dtype=np.float32).reshape(-1)
        if context.size > 0:
            x = np.concatenate([x, context], axis=0).astype(np.float32)
        a, _ = self._model.predict(x, deterministic=True)
        return np.asarray(a, dtype=np.float32).reshape(-1)


def main() -> None:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
    except ImportError as e:
        print("Install training extras first: pip install -e '.[train]'", file=sys.stderr)
        raise SystemExit(1) from e

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "train_phase1_vs_api.yaml")
    p.add_argument("--save", type=Path, default=_ROOT / "artifacts" / "phase1_ppo_api.zip")
    args = p.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env_rel = cfg.get("env_config_path", "configs/game_default.yaml")
    env_path = (_ROOT / env_rel).resolve() if not Path(env_rel).is_absolute() else Path(env_rel).resolve()
    with env_path.open("r", encoding="utf-8") as f:
        env_yaml = yaml.safe_load(f)

    ppo_cfg = cfg.get("ppo", {})
    eval_cfg = cfg.get("eval", {})

    def _make():
        opp = APIRulePolicy(env_yaml)
        env = CurlingGameEnv(config_path=env_path, opponent_policy=opp, learner_team=0)
        return FlattenGameObservation(env)

    venv = make_vec_env(_make, n_envs=1)
    model = PPO(
        "MlpPolicy",
        venv,
        verbose=int(ppo_cfg.get("verbose", 1)),
        learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
        n_steps=int(ppo_cfg.get("n_steps", 256)),
        batch_size=int(ppo_cfg.get("batch_size", 64)),
        n_epochs=int(ppo_cfg.get("n_epochs", 4)),
        gamma=float(ppo_cfg.get("gamma", 0.99)),
    )
    model.learn(total_timesteps=int(ppo_cfg.get("total_timesteps", 30000)), progress_bar=False)
    venv.close()

    args.save.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.save))
    print(f"saved_model={args.save}")

    learner = SB3PolicyAdapter(model)
    opponent = APIRulePolicy(env_yaml)
    log_path = eval_cfg.get("rollout_log_path")
    logger = RolloutLogger(_ROOT / log_path) if log_path else None
    summary = evaluate_matches(
        env_config_path=env_path,
        learner_policy=learner,
        opponent_policy=opponent,
        episodes=int(eval_cfg.get("episodes", 30)),
        seed=int(eval_cfg.get("seed", 42)),
        learner_team=0,
        logger=logger,
    )
    print(
        f"eval episodes={summary.episodes} win_rate={summary.win_rate:.3f} "
        f"mean_score_diff={summary.mean_score_diff:.3f} mean_return={summary.mean_return:.3f}"
    )


if __name__ == "__main__":
    main()

