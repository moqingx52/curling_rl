"""Matplotlib renderer for curling sheet snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from curling_rl.viz.sheet_geometry import (
    STONE_RADIUS_M,
    SheetGeometry,
    SheetViewport,
    iter_visible_stones,
    normalize_stones,
    viewport_from_geometry,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

TEAM0_COLOR = "#d62728"
TEAM1_COLOR = "#1f77b4"


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for visualization. Install with: "
            'pip install -e ".[viz]"'
        ) from exc
    return plt


def render_sheet(
    ax: Axes,
    *,
    stones: np.ndarray,
    geometry: SheetGeometry,
    viewport: SheetViewport | None = None,
) -> None:
    """Draw sheet lines, house rings, and stones on the given axes."""
    from matplotlib.patches import Circle

    viewport = viewport or viewport_from_geometry(geometry)
    tee_x, tee_y = geometry.tee
    delivery_y = float(geometry.delivery[1])
    sheet_w = float(geometry.sheet_width)
    back_y = float(geometry.tee[1]) - 2.0 * geometry.outer_house_radius

    ax.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(viewport.x_min, viewport.x_max)
    ax.set_ylim(viewport.y_min, viewport.y_max)

    # Sheet boundaries and key lines (black).
    ax.plot(
        [0.0, 0.0],
        [viewport.y_min, viewport.y_max],
        color="black",
        linewidth=1.2,
        zorder=1,
    )
    ax.plot(
        [sheet_w, sheet_w],
        [viewport.y_min, viewport.y_max],
        color="black",
        linewidth=1.2,
        zorder=1,
    )
    ax.plot(
        [viewport.x_min, viewport.x_max],
        [delivery_y, delivery_y],
        color="black",
        linewidth=1.0,
        linestyle="--",
        zorder=1,
    )
    ax.plot(
        [viewport.x_min, viewport.x_max],
        [back_y, back_y],
        color="black",
        linewidth=0.9,
        linestyle=":",
        zorder=1,
    )

    for radius in geometry.house_radii:
        ring = Circle(
            (tee_x, tee_y),
            float(radius),
            fill=False,
            edgecolor="black",
            linewidth=1.0,
            zorder=2,
        )
        ax.add_patch(ring)

    normalize_stones(stones)
    for idx, x, y in iter_visible_stones(stones, viewport):
        color = TEAM0_COLOR if idx % 2 == 0 else TEAM1_COLOR
        stone = Circle(
            (x, y),
            STONE_RADIUS_M,
            facecolor=color,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.92,
            zorder=4,
        )
        ax.add_patch(stone)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def show_sheet_frame(
    *,
    stones: np.ndarray,
    geometry: SheetGeometry,
    title: str,
    pause_sec: float = 0.5,
    figsize: tuple[float, float] = (5.0, 10.0),
) -> None:
    """Open or update a matplotlib window for one frame."""
    plt = _require_matplotlib()
    fig, ax = plt.subplots(figsize=figsize)
    render_sheet(ax, stones=stones, geometry=geometry)
    ax.set_title(title)
    fig.tight_layout()
    plt.show(block=False)
    plt.pause(pause_sec)
    plt.close(fig)


def save_sheet_frame(
    *,
    stones: np.ndarray,
    geometry: SheetGeometry,
    path: Path | str,
    title: str = "",
    figsize: tuple[float, float] = (5.0, 10.0),
    dpi: int = 120,
) -> Path:
    """Render one frame to a PNG file (headless-safe with Agg backend)."""
    plt = _require_matplotlib()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=figsize)
    render_sheet(ax, stones=stones, geometry=geometry)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out
