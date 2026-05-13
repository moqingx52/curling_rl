"""ASCII renderer for a simplified curling sheet snapshot."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _normalize_stones(stones: np.ndarray) -> np.ndarray:
    arr = np.asarray(stones, dtype=np.float32)
    if arr.shape == (64,):
        arr = arr.reshape(16, 4)
    if arr.shape != (16, 4):
        raise ValueError("stones must have shape (16, 4) or (64,).")
    return arr


def _to_grid(
    x: float,
    y: float,
    *,
    width: int,
    height: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[int, int]:
    eps = 1e-9
    nx = (x - x_min) / max(eps, x_max - x_min)
    ny = (y - y_min) / max(eps, y_max - y_min)
    col = int(round(np.clip(nx, 0.0, 1.0) * (width - 1)))
    # y grows upward in world coordinates; row grows downward on screen.
    row = int(round((1.0 - np.clip(ny, 0.0, 1.0)) * (height - 1)))
    return row, col


def render_ascii_sheet(
    *,
    stones: np.ndarray,
    tee: tuple[float, float],
    delivery: tuple[float, float],
    sheet_width: float,
    house_radii: Sequence[float],
    grid_size: tuple[int, int] = (61, 18),
    margin_top: float = 0.5,
    margin_bottom: float = 0.5,
    draw_house_ring: bool = True,
) -> str:
    """Render one state as a text frame.

    Symbol convention:
    - team0: +
    - team1: ×
    - tee:   O
    - ring:  :
    - overlap in same cell: *
    """
    arr = _normalize_stones(stones)
    grid_w, grid_h = grid_size
    if grid_w < 5 or grid_h < 5:
        raise ValueError("grid_size is too small.")
    if len(house_radii) == 0:
        raise ValueError("house_radii must not be empty.")
    house_r = float(house_radii[-1])

    x_min = 0.0
    x_max = float(sheet_width)
    y_min = float(tee[1]) - 2.0 * house_r - margin_bottom
    y_max = float(delivery[1]) + margin_top
    if y_max <= y_min:
        y_max = y_min + 1.0

    canvas = [[" " for _ in range(grid_w)] for _ in range(grid_h)]

    if draw_house_ring:
        for k in range(72):
            theta = 2.0 * math.pi * (k / 72.0)
            x = float(tee[0]) + house_r * math.cos(theta)
            y = float(tee[1]) + house_r * math.sin(theta)
            if x_min <= x <= x_max and y_min <= y <= y_max:
                r, c = _to_grid(
                    x,
                    y,
                    width=grid_w,
                    height=grid_h,
                    x_min=x_min,
                    x_max=x_max,
                    y_min=y_min,
                    y_max=y_max,
                )
                if canvas[r][c] == " ":
                    canvas[r][c] = ":"

    for idx in range(16):
        x = float(arr[idx, 0])
        y = float(arr[idx, 1])
        # Filter parked/off-sheet stones so the view focuses on active play area.
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            continue
        r, c = _to_grid(
            x,
            y,
            width=grid_w,
            height=grid_h,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
        )
        stone_char = "+" if idx % 2 == 0 else "×"
        if canvas[r][c] in (" ", ":", "O"):
            canvas[r][c] = stone_char
        elif canvas[r][c] != stone_char:
            canvas[r][c] = "*"

    tee_r, tee_c = _to_grid(
        float(tee[0]),
        float(tee[1]),
        width=grid_w,
        height=grid_h,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )
    # Keep tee center visible even when stones overlap this cell.
    canvas[tee_r][tee_c] = "O"

    top_bottom = "#" + ("-" * grid_w) + "#"
    lines = [top_bottom]
    for row in canvas:
        lines.append("|" + "".join(row) + "|")
    lines.append(top_bottom)
    lines.append("legend: team0=+ team1=× tee=O house=: overlap=*")
    lines.append(
        f"window: x=[{x_min:.2f},{x_max:.2f}] y=[{y_min:.2f},{y_max:.2f}]"
    )
    return "\n".join(lines)
