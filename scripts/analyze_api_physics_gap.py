#!/usr/bin/env python3
"""Estimate drift between API lookup (y2v) and FCV1 rollout distance."""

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

from curling_rl.bindings.dc_loader import DCLoaderSession
from curling_rl.envs.curling_env import CurlingMiniEnv
from curling_rl.tactics.physics import PhysicsGapStats, summarize_gap


def _load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_api_base(api_root: Path):
    if str(api_root) not in sys.path:
        sys.path.insert(0, str(api_root))
    import core.base_library_copy as bl  # type: ignore

    return bl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "env_default.yaml")
    p.add_argument("--api-root", type=Path, default=_ROOT.parent / "API")
    p.add_argument("--y-start", type=float, default=5.0)
    p.add_argument("--y-end", type=float, default=8.5)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = _load_cfg(args.config)
    env_cfg = cfg["env"]
    delivery = np.asarray(env_cfg["delivery_position"], dtype=np.float64)
    tee = np.asarray(env_cfg["tee_position"], dtype=np.float64)
    center_angle = float(np.arctan2(tee[1] - delivery[1], tee[0] - delivery[0]))

    bl = _load_api_base(args.api_root.resolve())
    targets = np.linspace(args.y_start, args.y_end, args.n, dtype=np.float64)
    predicted_speed = np.asarray([float(bl.y2v(float(y))) for y in targets], dtype=np.float64)

    env = CurlingMiniEnv(config_path=args.config)
    simulated_y = []
    try:
        for i in range(args.n):
            env.reset(seed=args.seed + i)
            action = np.array([predicted_speed[i], 0.0, center_angle], dtype=np.float32)
            obs, _, _, _, _ = env.step(action)
            simulated_y.append(float(obs[1]))
    finally:
        env.close()

    stats = PhysicsGapStats(
        speeds=predicted_speed,
        predicted_y=targets,
        simulated_y=np.asarray(simulated_y, dtype=np.float64),
    )
    print("target_y\tpred_speed\tfinal_y\ty_error")
    for y_t, v, y_f in zip(stats.predicted_y, stats.speeds, stats.simulated_y):
        print(f"{y_t:.3f}\t{v:.3f}\t{y_f:.3f}\t{(y_f - y_t):+.3f}")
    print(summarize_gap(stats))
    has_calc = hasattr(DCLoaderSession, "simulator_calculate_shot")
    print(f"loader_has_simulator_calculate_shot={has_calc}")
    if not has_calc:
        print("Suggestion: expose simulator_calculate_shot in dc_loader bindings to reduce API lookup dependence.")
    print("Note: large drift indicates API data.json lookup should be re-fit on FCV1 rollout samples.")


if __name__ == "__main__":
    main()

