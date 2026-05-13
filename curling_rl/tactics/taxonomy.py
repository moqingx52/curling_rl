"""Map strategy names to coarse tactical labels."""

from __future__ import annotations

TACTIC_LABELS: dict[str, str] = {
    "middle_in_center": "Draw",
    "occupy": "Draw",
    "freeze": "Freeze",
    "defense": "Guard",
    "take_out": "Takeout",
    "hit_roll": "Takeout",
    "push_in": "Takeout",
    "double_hit_init": "DoubleTakeout",
    "double_hit_gote": "DoubleTakeout",
    "double_hit_last": "DoubleTakeout",
}


def tactic_label(strategy_name: str) -> str:
    return TACTIC_LABELS.get(strategy_name, "Unknown")

