#!/usr/bin/env python3
"""Probe BESTSHOT mapping modes against FCV1 rollout behavior."""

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

from curling_rl.envs.curling_env import CurlingMiniEnv
from curling_rl.tactics.mapping import BestShot, bestshot_to_action, bestshot_target_x


def _load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "env_default.yaml")
    p.add_argument("--v0", type=float, default=2.7)
    p.add_argument("--w0", type=float, default=0.0)
    p.add_argument("--hs", type=float, nargs="+", default=[-0.6, -0.3, 0.0, 0.3, 0.6])
    p.add_argument("--modes", nargs="+", default=["delivery_offset", "centerline_offset"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = _load_cfg(args.config)
    env_cfg = cfg["env"]
    delivery = tuple(float(x) for x in env_cfg["delivery_position"])
    tee = tuple(float(x) for x in env_cfg["tee_position"])
    angle_low = float(env_cfg["action_angle_low"])
    angle_high = float(env_cfg["action_angle_high"])

    env = CurlingMiniEnv(config_path=args.config)
    try:
        for mode in args.modes:
            errs = []
            print(f"\nmode={mode}")
            print("h0\ttarget_x\tfinal_x\tx_error\tdistance_to_tee")
            for i, h0 in enumerate(args.hs):
                shot = BestShot(v0=args.v0, h0=float(h0), w0=args.w0)
                action = bestshot_to_action(
                    shot,
                    delivery=delivery,
                    tee=tee,
                    angle_low=angle_low,
                    angle_high=angle_high,
                    mode=mode,
                )
                target_x = bestshot_target_x(h0, delivery_x=delivery[0], tee_x=tee[0], mode=mode)
                obs, _ = env.reset(seed=args.seed + i)
                obs, _, _, _, info = env.step(action)
                final_x = float(obs[0])
                x_err = final_x - target_x
                dist = float(info["reward_components"]["distance_to_tee"])
                errs.append(abs(x_err))
                print(f"{h0:+.3f}\t{target_x:.3f}\t{final_x:.3f}\t{x_err:+.3f}\t{dist:.3f}")
            print(f"mean_abs_x_error={float(np.mean(errs)):.4f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

