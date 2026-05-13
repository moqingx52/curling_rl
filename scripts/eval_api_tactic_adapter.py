#!/usr/bin/env python3
"""Run one API tactic through adapter on CurlingMiniEnv."""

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

from curling_rl.envs.curling_env import CurlingMiniEnv
from curling_rl.tactics import APITacticAdapter, AdapterConfig


def _load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "env_default.yaml")
    p.add_argument("--api-root", type=Path, default=_ROOT.parent / "API")
    p.add_argument("--strategy", type=str, default="middle_in_center")
    p.add_argument("--is-init", type=int, default=0)
    p.add_argument("--shot-num", type=int, default=0)
    p.add_argument("--mapping-mode", type=str, default="centerline_offset")
    args = p.parse_args()

    cfg = _load_cfg(args.config)
    env_cfg = cfg["env"]
    adapter = APITacticAdapter(
        api_root=args.api_root,
        config=AdapterConfig(
            delivery=(float(env_cfg["delivery_position"][0]), float(env_cfg["delivery_position"][1])),
            tee=(float(env_cfg["tee_position"][0]), float(env_cfg["tee_position"][1])),
            angle_low=float(env_cfg["action_angle_low"]),
            angle_high=float(env_cfg["action_angle_high"]),
            mapping_mode=args.mapping_mode,  # type: ignore[arg-type]
        ),
    )
    env = CurlingMiniEnv(config_path=args.config)
    try:
        obs, _ = env.reset(seed=0)
        action = adapter.strategy_to_env_action(
            obs=obs,
            strategy_name=args.strategy,
            is_init=args.is_init,
            shot_num=args.shot_num,
        )
        if action is None:
            print(f"strategy '{args.strategy}' returned None (infeasible).")
            return
        _, reward, _, _, info = env.step(action)
        print(f"strategy={args.strategy} action={action.tolist()}")
        print(f"reward={reward:.4f} played_shot={info['played_shot']}")
        print(f"distance_to_tee={info['reward_components']['distance_to_tee']:.4f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

