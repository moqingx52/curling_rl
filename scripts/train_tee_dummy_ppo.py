#!/usr/bin/env python3
"""Short PPO training on CurlingMiniEnv; optional comparison stats vs TeeGreedy (requires .[train])."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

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


def _eval_distances(
    env_factory,
    predict_fn,
    episodes: int,
    seed: int,
    *,
    reset_policy=None,
) -> tuple[float, float, float]:
    import numpy as np

    dists: list[float] = []
    rets: list[float] = []
    for ep in range(episodes):
        if reset_policy is not None:
            reset_policy.reset(seed=seed + ep)
        e = env_factory()
        try:
            obs, _ = e.reset(seed=seed + ep)
            done = False
            total = 0.0
            while not done:
                action = predict_fn(obs, e)
                obs, r, term, trunc, info = e.step(action)
                total += r
                done = term or trunc
            dists.append(float(info["reward_components"]["distance_to_tee"]))
            rets.append(total)
        finally:
            e.close()
    d = np.asarray(dists, dtype=np.float64)
    r = np.asarray(rets, dtype=np.float64)
    return float(d.mean()), float(np.percentile(d, 90)), float(r.mean())


def main() -> None:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
    except ImportError as e:
        print("Install: pip install -e '.[train]'", file=sys.stderr)
        raise SystemExit(1) from e

    import numpy as np
    import yaml

    from curling_rl.envs.curling_env import CurlingMiniEnv
    from curling_rl.robot.tee_greedy import TeeGreedyPolicy

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=_ROOT / "configs" / "train_tee_dummy.yaml")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    env_rel = train_cfg.get("env_config_path", "configs/env_default.yaml")
    env_path = (_ROOT / env_rel).resolve() if not Path(env_rel).is_absolute() else Path(env_rel)

    with env_path.open("r", encoding="utf-8") as f:
        env_yaml = yaml.safe_load(f)

    eval_cfg = train_cfg.get("eval", {})
    eval_eps = int(eval_cfg.get("episodes", 80))
    eval_seed = int(eval_cfg.get("seed", 42))

    greedy = TeeGreedyPolicy(env_yaml)
    greedy_mean, greedy_p90, greedy_ret = _eval_distances(
        lambda: CurlingMiniEnv(config_path=env_path),
        lambda obs, e: greedy.act(obs, {}),
        eval_eps,
        eval_seed,
        reset_policy=greedy,
    )
    print(f"[TeeGreedy baseline] n={eval_eps} mean_dist={greedy_mean:.4f} p90_dist={greedy_p90:.4f} mean_return={greedy_ret:.4f}")

    ppo_cfg = train_cfg.get("ppo", {})

    def _make():
        return CurlingMiniEnv(config_path=env_path)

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
    model.learn(total_timesteps=int(ppo_cfg.get("total_timesteps", 12000)), progress_bar=False)
    venv.close()

    def _ppo_predict(obs, e):
        del e
        a, _ = model.predict(obs, deterministic=True)
        return np.asarray(a, dtype=np.float32).reshape(-1)

    ppo_mean, ppo_p90, ppo_ret = _eval_distances(
        lambda: CurlingMiniEnv(config_path=env_path),
        _ppo_predict,
        eval_eps,
        eval_seed + 1000,
    )
    print(f"[PPO after train] n={eval_eps} mean_dist={ppo_mean:.4f} p90_dist={ppo_p90:.4f} mean_return={ppo_ret:.4f}")


if __name__ == "__main__":
    main()
