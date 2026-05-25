"""Simulator-side helpers (collisions, etc.)."""

from curling_rl.simulation.collisions import (
    collision_event_to_log,
    summarize_shot_collisions,
)

__all__ = ["collision_event_to_log", "summarize_shot_collisions"]
