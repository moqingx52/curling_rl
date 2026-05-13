"""API tactic integration utilities for curling_rl."""

from curling_rl.tactics.api_adapter import APITacticAdapter, AdapterConfig, HybridActionProjector
from curling_rl.tactics.mapping import BestShot, bestshot_to_action, bestshot_target_x
from curling_rl.tactics.state_adapter import observation_to_xy16, reorder_state_list, state_list_from_obs
from curling_rl.tactics.taxonomy import TACTIC_LABELS, tactic_label

__all__ = [
    "APITacticAdapter",
    "AdapterConfig",
    "BestShot",
    "HybridActionProjector",
    "bestshot_to_action",
    "bestshot_target_x",
    "observation_to_xy16",
    "reorder_state_list",
    "state_list_from_obs",
    "TACTIC_LABELS",
    "tactic_label",
]

