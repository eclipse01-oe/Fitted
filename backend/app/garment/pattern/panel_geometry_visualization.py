"""Render reconstructed 2D pattern-piece outlines for visual inspection."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .panel_geometry_reconstruction import PatternPieceGeometry


def save_panel_geometry_visualization(
    geometries: Sequence[PatternPieceGeometry],
    output_path: str | Path,
) -> Path:
    """Save one panel per pattern piece, highlighting inferred sewing curves."""
    if not geometries:
        raise ValueError("At least one pattern piece is required for visualization.")

    columns = 2
    rows = ceil(len(geometries) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(14, 6 * rows),
        squeeze=False,
    )
    flat_axes = axes.ravel()

    try:
        for axis, geometry in zip(flat_axes, geometries):
            outline = np.asarray(geometry.outline, dtype=np.float64)
            closed_outline = np.vstack((outline, outline[0]))

            axis.fill(
                outline[:, 0],
                outline[:, 1],
                color="#9ecae1",
                alpha=0.28,
                zorder=1,
            )
            axis.plot(
                closed_outline[:, 0],
                closed_outline[:, 1],
                color="#263238",
                linewidth=1.6,
                zorder=2,
            )

            edge_map = geometry.edge_map
            inferred_names = []
            for edge_name in geometry.inferred_edges:
                edge_points = np.asarray(edge_map[edge_name], dtype=np.float64)
                color = "#9467bd" if "back" in edge_name else "#d95f02"
                axis.plot(
                    edge_points[:, 0],
                    edge_points[:, 1],
                    color=color,
                    linewidth=2.4,
                    linestyle="--",
                    zorder=3,
                )
                inferred_names.append(edge_name)

            min_x, min_y = outline.min(axis=0)
            max_x, max_y = outline.max(axis=0)
            padding = max(max_x - min_x, max_y - min_y) * 0.08
            padding = max(padding, 4.0)

            axis.set_xlim(min_x - padding, max_x + padding)
            axis.set_ylim(max_y + padding, min_y - padding)
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(
                f"{geometry.piece_name}\n"
                f"Inferred edges: {', '.join(inferred_names) or 'none'}",
                fontsize=10,
            )
            axis.set_xlabel("Image x (pixels)")
            axis.set_ylabel("Image y (pixels)")
            axis.grid(True, alpha=0.2, linewidth=0.6)
            axis.tick_params(labelsize=8)

        for axis in flat_axes[len(geometries):]:
            axis.set_visible(False)

        figure.suptitle(
            "Reconstructed 2D Pattern Pieces\n"
            "Image-pixel geometry only — physical scale and mannequin fitting "
            "have not been applied",
            fontsize=13,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.92))

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        return destination
    finally:
        plt.close(figure)


__all__ = ["save_panel_geometry_visualization"]
