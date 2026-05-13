"""Adapter between API tactical library and curling_rl action semantics."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from curling_rl.tactics.mapping import BestShot, MappingMode, bestshot_to_action
from curling_rl.tactics.state_adapter import state_list_from_obs


@dataclass(frozen=True)
class AdapterConfig:
    delivery: tuple[float, float]
    tee: tuple[float, float]
    angle_low: float
    angle_high: float
    mapping_mode: MappingMode = "centerline_offset"
    target_y: float | None = None
    permutation: Iterable[int] | None = None


class APITacticAdapter:
    """Thin wrapper for calling API tactical strategies from RL observations."""

    def __init__(
        self,
        *,
        api_root: str | Path | None = None,
        config: AdapterConfig,
    ) -> None:
        self._cfg = config
        self._strategy_module = self._load_strategy_module(api_root=api_root)

    @staticmethod
    def _default_api_root() -> Path:
        return Path(__file__).resolve().parents[3] / "API"

    def _load_strategy_module(self, *, api_root: str | Path | None) -> object:
        root = Path(api_root) if api_root else self._default_api_root()
        if not root.is_dir():
            raise FileNotFoundError(f"API root not found: {root}")
        root_s = str(root.resolve())
        if root_s not in sys.path:
            sys.path.insert(0, root_s)
        return importlib.import_module("core.strategy_library_copy")

    def state_list_from_obs(self, obs: np.ndarray) -> List[List[float]]:
        return state_list_from_obs(obs, permutation=self._cfg.permutation)

    def run_strategy(
        self,
        strategy_name: str,
        state_list: Sequence[Sequence[float]],
        *,
        is_init: int,
        shot_num: int,
    ) -> Optional[BestShot]:
        fn = getattr(self._strategy_module, strategy_name, None)
        if fn is None:
            raise AttributeError(f"Strategy '{strategy_name}' not found in API library.")
        out = fn(state_list, is_init, shot_num)
        if out is None:
            return None
        if not isinstance(out, (list, tuple)) or len(out) != 3:
            raise ValueError(f"Strategy '{strategy_name}' must return [v0, h0, w0] or None.")
        return BestShot(v0=float(out[0]), h0=float(out[1]), w0=float(out[2]))

    def bestshot_to_env_action(self, shot: BestShot) -> np.ndarray:
        return bestshot_to_action(
            shot,
            delivery=self._cfg.delivery,
            tee=self._cfg.tee,
            angle_low=self._cfg.angle_low,
            angle_high=self._cfg.angle_high,
            mode=self._cfg.mapping_mode,
            target_y=self._cfg.target_y,
        )

    def strategy_to_env_action(
        self,
        *,
        obs: np.ndarray,
        strategy_name: str,
        is_init: int,
        shot_num: int,
    ) -> Optional[np.ndarray]:
        state_list = self.state_list_from_obs(obs)
        shot = self.run_strategy(strategy_name, state_list, is_init=is_init, shot_num=shot_num)
        if shot is None:
            return None
        return self.bestshot_to_env_action(shot)


class HybridActionProjector:
    """Project a tactic id + residual BESTSHOT deltas into env action (3D)."""

    def __init__(
        self,
        *,
        adapter: APITacticAdapter,
        tactic_names: Sequence[str],
        residual_scales: Sequence[float] = (0.4, 0.2, 0.4),
    ) -> None:
        if len(tactic_names) == 0:
            raise ValueError("tactic_names cannot be empty.")
        if len(residual_scales) != 3:
            raise ValueError("residual_scales must contain 3 values for dv/dh/dw.")
        self._adapter = adapter
        self._tactic_names = [str(x) for x in tactic_names]
        self._res_scale = np.asarray(residual_scales, dtype=np.float32)
        # [tactic_selector, residual_v, residual_h, residual_w]
        self.action_low = np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32)
        self.action_high = np.array([float(len(self._tactic_names) - 1), 1.0, 1.0, 1.0], dtype=np.float32)

    def _select_tactic(self, selector: float) -> str:
        idx = int(round(selector))
        idx = max(0, min(idx, len(self._tactic_names) - 1))
        return self._tactic_names[idx]

    def project(
        self,
        raw_action: np.ndarray,
        *,
        obs: np.ndarray,
        is_init: int,
        shot_num: int,
        fallback: Callable[[], BestShot] | None = None,
    ) -> np.ndarray:
        a = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if a.shape[0] != 4:
            raise ValueError("Hybrid action must have shape (4,): [tactic_id, dv, dh, dw].")
        a = np.clip(a, self.action_low, self.action_high)
        tactic_name = self._select_tactic(float(a[0]))
        state_list = self._adapter.state_list_from_obs(obs)
        base = self._adapter.run_strategy(tactic_name, state_list, is_init=is_init, shot_num=shot_num)
        if base is None:
            if fallback is None:
                raise RuntimeError(f"Tactic '{tactic_name}' returned None and no fallback was provided.")
            base = fallback()
        residual = a[1:] * self._res_scale
        shot = BestShot(v0=base.v0 + float(residual[0]), h0=base.h0 + float(residual[1]), w0=base.w0 + float(residual[2]))
        return self._adapter.bestshot_to_env_action(shot)

