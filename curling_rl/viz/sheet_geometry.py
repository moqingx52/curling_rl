"""Shared sheet geometry for curling visualization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STONE_RADIUS_M = 0.145


def normalize_stones(stones: np.ndarray) -> np.ndarray:
    arr = np.asarray(stones, dtype=np.float32)
    if arr.shape == (64,):
        arr = arr.reshape(16, 4)
    if arr.shape != (16, 4):
        raise ValueError("stones must have shape (16, 4) or (64,).")
    return arr


@dataclass(frozen=True)
class SheetGeometry:
    tee: tuple[float, float]
    delivery: tuple[float, float]
    sheet_width: float
    house_radii: tuple[float, ...]
    margin_top: float = 0.5
    margin_bottom: float = 0.5

    @property
    def outer_house_radius(self) -> float:
        if len(self.house_radii) == 0:
            raise ValueError("house_radii must not be empty.")
        return float(self.house_radii[-1])


@dataclass(frozen=True)
class SheetViewport:
    x_min: float
    x_max: float
    y_min: float
    y_max: float


def viewport_from_geometry(geometry: SheetGeometry) -> SheetViewport:
    house_r = geometry.outer_house_radius
    x_min = 0.0
    x_max = float(geometry.sheet_width)
    y_min = float(geometry.tee[1]) - 2.0 * house_r - geometry.margin_bottom
    y_max = float(geometry.delivery[1]) + geometry.margin_top
    if y_max <= y_min:
        y_max = y_min + 1.0
    return SheetViewport(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)


def geometry_from_config(cfg: dict) -> SheetGeometry:
    env_cfg = cfg["env"]
    sim_cfg = cfg["simulator"]
    return SheetGeometry(
        tee=(
            float(env_cfg["tee_position"][0]),
            float(env_cfg["tee_position"][1]),
        ),
        delivery=(
            float(env_cfg["delivery_position"][0]),
            float(env_cfg["delivery_position"][1]),
        ),
        sheet_width=float(sim_cfg["sheet_width"]),
        house_radii=tuple(float(x) for x in env_cfg.get("house_radii", [0.15, 0.61, 1.22, 1.83])),
    )


def stone_in_viewport(
    x: float,
    y: float,
    viewport: SheetViewport,
) -> bool:
    return (
        viewport.x_min <= x <= viewport.x_max
        and viewport.y_min <= y <= viewport.y_max
    )


def iter_visible_stones(
    stones: np.ndarray,
    viewport: SheetViewport,
) -> list[tuple[int, float, float]]:
    arr = normalize_stones(stones)
    visible: list[tuple[int, float, float]] = []
    for idx in range(16):
        x = float(arr[idx, 0])
        y = float(arr[idx, 1])
        if stone_in_viewport(x, y, viewport):
            visible.append((idx, x, y))
    return visible
