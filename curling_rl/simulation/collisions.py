"""Normalize and summarize DigitalCurling simulator collision events."""

from __future__ import annotations

from typing import Any


def collision_event_to_log(event: dict[str, Any]) -> dict[str, Any]:
    """Compact one engine collision record for JSONL / terminal logs."""
    a = event.get("a") or {}
    b = event.get("b") or {}
    a_stone = a.get("stone") or {}
    b_stone = b.get("stone") or {}
    a_pos = a_stone.get("position") or {}
    b_pos = b_stone.get("position") or {}
    return {
        "a_id": int(a.get("id", 0)),
        "b_id": int(b.get("id", 0)),
        "normal_impulse": float(event.get("normal_impulse", 0.0)),
        "tangent_impulse": float(event.get("tangent_impulse", 0.0)),
        "a_position": [float(a_pos.get("x", 0.0)), float(a_pos.get("y", 0.0))],
        "b_position": [float(b_pos.get("x", 0.0)), float(b_pos.get("y", 0.0))],
    }


def summarize_shot_collisions(
    events: list[dict[str, Any]],
    *,
    moving_stone_index: int,
) -> dict[str, Any]:
    """Per-shot summary from raw simulator collision JSON array."""
    pairs: list[tuple[int, int]] = []
    involved: set[int] = set()
    for ev in events:
        a_id = int((ev.get("a") or {}).get("id", 0))
        b_id = int((ev.get("b") or {}).get("id", 0))
        involved.add(a_id)
        involved.add(b_id)
        pairs.append((a_id, b_id))

    other_ids = sorted(i for i in involved if i != moving_stone_index)
    log_events = [collision_event_to_log(ev) for ev in events]
    return {
        "collision_event_count": len(events),
        "had_collision": len(events) > 0,
        "collision_other_stone_ids": other_ids,
        "collision_pairs": pairs,
        "collision_events": log_events,
    }


def summarize_end_collisions(shot_infos: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate engine collision stats over one end (16 shots)."""
    total_events = 0
    shots_with_collision = 0
    total_shots = len(shot_infos)
    for info in shot_infos:
        n = int(info.get("collision_event_count", 0))
        total_events += n
        if info.get("had_collision"):
            shots_with_collision += 1
    return {
        "shots_total": total_shots,
        "shots_with_collision": shots_with_collision,
        "collision_event_count": total_events,
    }
