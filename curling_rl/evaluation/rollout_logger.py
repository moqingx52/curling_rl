"""JSONL rollout logger for shot-level analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _to_builtin(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return str(value)


class RolloutLogger:
    """Append one JSON object per shot."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def log_shot(
        self,
        *,
        episode_id: int,
        shot_num: int,
        acting_team: int,
        selected_tactic: str | None,
        residual: list[float] | None,
        reward: float,
        info: dict[str, Any],
    ) -> None:
        rec = {
            "episode_id": int(episode_id),
            "shot_num": int(shot_num),
            "acting_team": int(acting_team),
            "selected_tactic": selected_tactic,
            "residual": residual,
            "reward": float(reward),
            "reward_components": _to_builtin(info.get("reward_components", {})),
            "active_stone_index": _to_builtin(info.get("active_stone_index")),
            "played_shot": _to_builtin(info.get("played_shot")),
            "score_team0": _to_builtin(info.get("score_team0")),
            "score_team1": _to_builtin(info.get("score_team1")),
            "score_diff_team0": _to_builtin(info.get("score_diff_team0")),
            "scoring_debug": _to_builtin(info.get("scoring_debug")),
            "had_collision": _to_builtin(info.get("had_collision")),
            "collision_event_count": _to_builtin(info.get("collision_event_count")),
            "collision_other_stone_ids": _to_builtin(info.get("collision_other_stone_ids")),
            "collision_pairs": _to_builtin(info.get("collision_pairs")),
            "collision_events": _to_builtin(info.get("collision_events")),
        }
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

