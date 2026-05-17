#!/usr/bin/env python3
"""Train PPO with curriculum opponents to beat API policy (Phase 2)."""

from __future__ import annotations

import argparse
import copy
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from curling_rl.evaluation.evaluate_match import MatchEvalSummary, evaluate_matches
from curling_rl.robot import APIRulePolicy, DemoRobotPolicy, NamedPolicy, OpponentPool, Policy, SB3GamePolicy, TeeGreedyPolicy


class RandomPolicy(Policy):
    def __init__(self, cfg: dict[str, Any]) -> None:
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

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        del obs, info
        return self._rng.uniform(self._low, self._high).astype(np.float32)


class EpisodeSampleOpponent(Policy):
    """Sample one weighted opponent at episode reset and keep it fixed for the episode."""

    def __init__(self, pool: OpponentPool) -> None:
        self._pool = pool
        self._active: Policy | None = None

    def reset(self, *, seed: int | None = None) -> None:
        self._pool.reset_all(seed=seed)
        self._active = self._pool.sample().policy

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        if self._active is None:
            self._active = self._pool.sample().policy
        return self._active.act(obs, info)


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    timesteps: int
    opponents: dict[str, float]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _normalize_obs_with_vecnorm(vecnorm, obs: np.ndarray) -> np.ndarray:
    arr = np.asarray(obs, dtype=np.float32).reshape(1, -1)
    out = vecnorm.normalize_obs(arr)
    return np.asarray(out, dtype=np.float32).reshape(-1)


def _policy_by_name(name: str, env_yaml: dict[str, Any]) -> Policy:
    key = name.strip().lower()
    if key == "api":
        return APIRulePolicy(env_yaml)
    if key == "demo":
        return DemoRobotPolicy(env_yaml)
    if key == "tee_greedy":
        return TeeGreedyPolicy(env_yaml)
    raise ValueError(f"Unknown opponent name '{name}'. Expected one of: api, demo, tee_greedy")


def _build_opponent_pool(env_yaml: dict[str, Any], weights: dict[str, float], *, seed: int) -> OpponentPool:
    named: list[NamedPolicy] = []
    for name, weight in weights.items():
        w = float(weight)
        if w <= 0.0:
            continue
        named.append(NamedPolicy(name=name, policy=_policy_by_name(name, env_yaml), weight=w))
    return OpponentPool(named, seed=seed)


def _parse_curriculum(cfg: dict[str, Any], *, total_timesteps: int) -> list[CurriculumStage]:
    raw = cfg.get("curriculum", [])
    if not raw:
        return [CurriculumStage(name="api_only", timesteps=total_timesteps, opponents={"api": 1.0})]

    stages: list[CurriculumStage] = []
    used = 0
    for i, item in enumerate(raw):
        name = str(item.get("name", f"stage_{i}"))
        t = int(item.get("timesteps", 0))
        if t <= 0:
            continue
        rem = total_timesteps - used
        if rem <= 0:
            break
        stage_timesteps = min(t, rem)
        opponents = {str(k): float(v) for k, v in dict(item.get("opponents", {"api": 1.0})).items()}
        stages.append(CurriculumStage(name=name, timesteps=stage_timesteps, opponents=opponents))
        used += stage_timesteps
    if used < total_timesteps:
        stages.append(
            CurriculumStage(
                name="api_final",
                timesteps=total_timesteps - used,
                opponents={"api": 1.0},
            )
        )
    if not stages:
        raise ValueError("Curriculum produced no valid stage. Check curriculum.timesteps.")
    return stages


def _build_vec_env(
    *,
    env_path: Path,
    env_yaml: dict[str, Any],
    learner_team: int,
    n_envs: int,
    base_seed: int,
    stage: CurriculumStage,
    use_vecnormalize: bool,
    gamma: float,
):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    def _make_env(rank: int):
        seed_i = base_seed + rank * 7919

        def _init():
            pool = _build_opponent_pool(env_yaml, stage.opponents, seed=seed_i)
            opponent = EpisodeSampleOpponent(pool)
            env = CurlingGameEnv(config_path=env_path, opponent_policy=opponent, learner_team=learner_team)
            return FlattenGameObservation(env)

        return _init

    env_fns = [_make_env(i) for i in range(n_envs)]
    vec = DummyVecEnv(env_fns) if n_envs == 1 else SubprocVecEnv(env_fns)
    if use_vecnormalize:
        vec = VecNormalize(vec, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=gamma)
    return vec


def _copy_vecnormalize_stats(src, dst) -> None:
    dst.obs_rms = copy.deepcopy(src.obs_rms)
    dst.ret_rms = copy.deepcopy(src.ret_rms)


class MatchEvalCallback:  # created dynamically to avoid importing SB3 when unavailable
    def __new__(
        cls,
        *,
        eval_freq: int,
        eval_episodes: int,
        eval_seed: int,
        env_config_path: Path,
        env_yaml: dict[str, Any],
        learner_team: int,
        best_model_path: Path,
        best_vecnorm_path: Path | None,
        verbose: int = 1,
    ):
        from stable_baselines3.common.callbacks import BaseCallback

        class _Impl(BaseCallback):
            def __init__(self) -> None:
                super().__init__(verbose=verbose)
                self._next_eval = max(1, int(eval_freq))
                self.best_win_rate = float("-inf")

            def _on_step(self) -> bool:
                if self.num_timesteps < self._next_eval:
                    return True
                summary = self._run_eval()
                if summary.win_rate > self.best_win_rate:
                    self.best_win_rate = summary.win_rate
                    best_model_path.parent.mkdir(parents=True, exist_ok=True)
                    self.model.save(str(best_model_path))
                    vecnorm = self.model.get_vec_normalize_env()
                    if best_vecnorm_path is not None and vecnorm is not None:
                        best_vecnorm_path.parent.mkdir(parents=True, exist_ok=True)
                        vecnorm.save(str(best_vecnorm_path))
                self._next_eval += max(1, int(eval_freq))
                return True

            def _run_eval(self) -> MatchEvalSummary:
                vecnorm = self.model.get_vec_normalize_env()
                transform = None
                if vecnorm is not None:
                    transform = lambda x: _normalize_obs_with_vecnorm(vecnorm, x)
                learner = SB3GamePolicy(self.model, obs_transform=transform)
                opponent = APIRulePolicy(env_yaml)
                summary = evaluate_matches(
                    env_config_path=env_config_path,
                    learner_policy=learner,
                    opponent_policy=opponent,
                    episodes=int(eval_episodes),
                    seed=int(eval_seed + self.num_timesteps),
                    learner_team=learner_team,
                )
                print(
                    f"[eval@{self.num_timesteps}] episodes={summary.episodes} "
                    f"W/L/T={summary.learner_wins}/{summary.learner_losses}/{summary.learner_ties} "
                    f"win_rate={summary.win_rate:.3f} mean_score_diff={summary.mean_score_diff:.3f} "
                    f"mean_return={summary.mean_return:.3f} reasons={summary.scoring_reason_counts}"
                )
                return summary

        return _Impl()


def _run_preflight(*, env_path: Path, env_yaml: dict[str, Any], episodes: int, seed: int) -> None:
    if episodes <= 0:
        return
    api = APIRulePolicy(env_yaml)
    tee = TeeGreedyPolicy(env_yaml)
    rnd = RandomPolicy(env_yaml)
    checks = [("random", rnd), ("tee_greedy", tee)]
    print(f"[preflight] episodes={episodes} seed={seed}")
    for name, learner in checks:
        summary = evaluate_matches(
            env_config_path=env_path,
            learner_policy=learner,
            opponent_policy=api,
            episodes=episodes,
            seed=seed,
            learner_team=0,
        )
        print(
            f"[preflight:{name}] W/L/T={summary.learner_wins}/{summary.learner_losses}/{summary.learner_ties} "
            f"win_rate={summary.win_rate:.3f} mean_score_diff={summary.mean_score_diff:.3f} "
            f"reasons={summary.scoring_reason_counts}"
        )


def _evaluate_model(
    *,
    model,
    env_path: Path,
    env_yaml: dict[str, Any],
    learner_team: int,
    episodes: int,
    seed: int,
):
    vecnorm = model.get_vec_normalize_env()
    transform = None
    if vecnorm is not None:
        transform = lambda x: _normalize_obs_with_vecnorm(vecnorm, x)
    learner = SB3GamePolicy(model, obs_transform=transform)
    opponent = APIRulePolicy(env_yaml)
    return evaluate_matches(
        env_config_path=env_path,
        learner_policy=learner,
        opponent_policy=opponent,
        episodes=episodes,
        seed=seed,
        learner_team=learner_team,
    )


def _load_saved_vecnorm_transform(
    *,
    vecnorm_path: Path,
    env_path: Path,
    env_yaml: dict[str, Any],
    learner_team: int,
):
    if not vecnorm_path.is_file():
        return None, None
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    def _make_dummy():
        env = CurlingGameEnv(config_path=env_path, opponent_policy=APIRulePolicy(env_yaml), learner_team=learner_team)
        return FlattenGameObservation(env)

    dummy = DummyVecEnv([_make_dummy])
    vecnorm = VecNormalize.load(str(vecnorm_path), dummy)
    vecnorm.training = False
    vecnorm.norm_reward = False
    transform = lambda x: vecnorm.normalize_obs(np.asarray(x, dtype=np.float32).reshape(1, -1)).reshape(-1)
    return transform, dummy


def main() -> None:
    try:
        from stable_baselines3 import PPO
    except ImportError as e:
        print("Install training extras first: pip install -e '.[train]'", file=sys.stderr)
        raise SystemExit(1) from e

    parser = argparse.ArgumentParser(description="Train Phase-2 PPO policy vs API tactical opponent.")
    parser.add_argument("--config", type=Path, default=_ROOT / "configs" / "train_phase2_vs_api.yaml")
    parser.add_argument("--save-best", type=Path, default=None)
    parser.add_argument("--save-last", type=Path, default=None)
    parser.add_argument("--best-vecnorm", type=Path, default=None)
    parser.add_argument("--last-vecnorm", type=Path, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    cfg = _load_yaml(args.config)

    env_rel = cfg.get("env_config_path", "configs/game_train_vs_api.yaml")
    env_path = (_ROOT / env_rel).resolve() if not Path(env_rel).is_absolute() else Path(env_rel).resolve()
    env_yaml = _load_yaml(env_path)

    train_cfg = dict(cfg.get("training", {}))
    ppo_cfg = dict(cfg.get("ppo", {}))
    eval_cfg = dict(cfg.get("eval", {}))
    artifact_cfg = dict(cfg.get("artifacts", {}))
    preflight_cfg = dict(cfg.get("preflight", {}))

    device = args.device or str(train_cfg.get("device", "auto"))
    n_envs = int(train_cfg.get("n_envs", 16))
    learner_team = int(train_cfg.get("learner_team", 0))
    seed = int(train_cfg.get("seed", 42))
    use_vecnormalize = bool(train_cfg.get("use_vecnormalize", True))
    net_arch = list(train_cfg.get("net_arch", [256, 256]))

    total_timesteps = int(args.total_timesteps or ppo_cfg.get("total_timesteps", 3_000_000))
    gamma = float(ppo_cfg.get("gamma", 0.995))
    n_steps = int(ppo_cfg.get("n_steps", 512))
    batch_size = int(ppo_cfg.get("batch_size", 4096))
    n_epochs = int(ppo_cfg.get("n_epochs", 10))
    learning_rate = float(ppo_cfg.get("learning_rate", 3e-4))
    ent_coef = float(ppo_cfg.get("ent_coef", 0.02))
    clip_range = float(ppo_cfg.get("clip_range", 0.2))
    gae_lambda = float(ppo_cfg.get("gae_lambda", 0.95))
    vf_coef = float(ppo_cfg.get("vf_coef", 0.5))
    max_grad_norm = float(ppo_cfg.get("max_grad_norm", 0.5))
    verbose = int(ppo_cfg.get("verbose", 1))

    eval_freq = int(eval_cfg.get("eval_freq", 100_000))
    eval_episodes = int(eval_cfg.get("episodes", 30))
    final_eval_episodes = int(eval_cfg.get("final_episodes", 100))
    eval_seed = int(eval_cfg.get("seed", 123))

    save_best = (args.save_best or (artifact_cfg.get("best_model_path") and (_ROOT / artifact_cfg["best_model_path"])) or (_ROOT / "artifacts" / "phase2_ppo_api_best.zip")).resolve()
    save_last = (args.save_last or (artifact_cfg.get("last_model_path") and (_ROOT / artifact_cfg["last_model_path"])) or (_ROOT / "artifacts" / "phase2_ppo_api_last.zip")).resolve()
    best_vecnorm = args.best_vecnorm
    if best_vecnorm is None:
        raw = artifact_cfg.get("best_vecnorm_path")
        best_vecnorm = (_ROOT / raw).resolve() if raw else None
    last_vecnorm = args.last_vecnorm
    if last_vecnorm is None:
        raw = artifact_cfg.get("last_vecnorm_path")
        last_vecnorm = (_ROOT / raw).resolve() if raw else None
    if not use_vecnormalize:
        best_vecnorm = None
        last_vecnorm = None

    if not args.skip_preflight:
        _run_preflight(
            env_path=env_path,
            env_yaml=env_yaml,
            episodes=int(preflight_cfg.get("episodes", 20)),
            seed=int(preflight_cfg.get("seed", seed)),
        )

    stages = _parse_curriculum(cfg, total_timesteps=total_timesteps)
    print(
        "[curriculum] "
        + " | ".join(
            f"{s.name}:timesteps={s.timesteps},opponents={s.opponents}"
            for s in stages
        )
    )

    model = None
    current_env = None
    eval_callback = MatchEvalCallback(
        eval_freq=eval_freq,
        eval_episodes=eval_episodes,
        eval_seed=eval_seed,
        env_config_path=env_path,
        env_yaml=env_yaml,
        learner_team=learner_team,
        best_model_path=save_best,
        best_vecnorm_path=best_vecnorm,
        verbose=1,
    )

    timesteps_done = 0
    for stage_idx, stage in enumerate(stages):
        print(f"[stage:{stage_idx}] name={stage.name} timesteps={stage.timesteps} opponents={stage.opponents}")
        next_env = _build_vec_env(
            env_path=env_path,
            env_yaml=env_yaml,
            learner_team=learner_team,
            n_envs=n_envs,
            base_seed=seed + stage_idx * 100_000,
            stage=stage,
            use_vecnormalize=use_vecnormalize,
            gamma=gamma,
        )

        if model is None:
            model = PPO(
                "MlpPolicy",
                next_env,
                verbose=verbose,
                learning_rate=learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=n_epochs,
                gamma=gamma,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
                max_grad_norm=max_grad_norm,
                device=device,
                seed=seed,
                policy_kwargs={"net_arch": net_arch},
            )
        else:
            old_env = current_env
            if use_vecnormalize and old_env is not None:
                _copy_vecnormalize_stats(old_env, next_env)
            model.set_env(next_env)
            if old_env is not None:
                old_env.close()

        current_env = next_env
        model.learn(total_timesteps=stage.timesteps, reset_num_timesteps=False, callback=eval_callback, progress_bar=False)
        timesteps_done += stage.timesteps
        print(f"[stage:{stage_idx}] finished cumulative_timesteps={timesteps_done}")

    assert model is not None
    assert current_env is not None

    save_last.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_last))
    print(f"saved_last_model={save_last}")
    vecnorm = model.get_vec_normalize_env()
    if vecnorm is not None and last_vecnorm is not None:
        last_vecnorm.parent.mkdir(parents=True, exist_ok=True)
        vecnorm.save(str(last_vecnorm))
        print(f"saved_last_vecnorm={last_vecnorm}")

    final_summary = _evaluate_model(
        model=model,
        env_path=env_path,
        env_yaml=env_yaml,
        learner_team=learner_team,
        episodes=final_eval_episodes,
        seed=eval_seed,
    )
    print(
        f"[final_eval_last] episodes={final_summary.episodes} "
        f"W/L/T={final_summary.learner_wins}/{final_summary.learner_losses}/{final_summary.learner_ties} "
        f"win_rate={final_summary.win_rate:.3f} mean_score_diff={final_summary.mean_score_diff:.3f} "
        f"mean_return={final_summary.mean_return:.3f} reasons={final_summary.scoring_reason_counts}"
    )

    if save_best.is_file():
        best_model = PPO.load(str(save_best), device=device)
        obs_transform = None
        cleanup = None
        if best_vecnorm is not None:
            obs_transform, cleanup = _load_saved_vecnorm_transform(
                vecnorm_path=best_vecnorm,
                env_path=env_path,
                env_yaml=env_yaml,
                learner_team=learner_team,
            )
        learner = SB3GamePolicy(best_model, obs_transform=obs_transform)
        opponent = APIRulePolicy(env_yaml)
        best_summary = evaluate_matches(
            env_config_path=env_path,
            learner_policy=learner,
            opponent_policy=opponent,
            episodes=final_eval_episodes,
            seed=eval_seed + 7_777,
            learner_team=learner_team,
        )
        if cleanup is not None:
            cleanup.close()
        print(
            f"[final_eval_best] episodes={best_summary.episodes} "
            f"W/L/T={best_summary.learner_wins}/{best_summary.learner_losses}/{best_summary.learner_ties} "
            f"win_rate={best_summary.win_rate:.3f} mean_score_diff={best_summary.mean_score_diff:.3f} "
            f"mean_return={best_summary.mean_return:.3f} reasons={best_summary.scoring_reason_counts}"
        )

    current_env.close()


if __name__ == "__main__":
    main()
