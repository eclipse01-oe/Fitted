"""Visualize generated 2D garment patterns for inspection."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from .pattern_types import GarmentPattern, PatternEdge, PatternPiece


def _sample_edge(edge: PatternEdge, samples: int) -> np.ndarray:
    """Return ordered points approximating a line, Bézier curve or polyline."""
    t = np.linspace(0.0, 1.0, samples)
    p0 = np.asarray(edge.start, dtype=float)
    p1 = np.asarray(edge.end, dtype=float)

    if edge.curve_type == "line":
        return (1.0 - t[:, None]) * p0 + t[:, None] * p1

    if edge.curve_type == "polyline":
        return np.asarray(
            (edge.start, *edge.control_points, edge.end),
            dtype=float,
        )

    if edge.curve_type == "quadratic_bezier":
        control = np.asarray(edge.control_points[0], dtype=float)
        one_minus_t = 1.0 - t
        return (
            one_minus_t[:, None] ** 2 * p0
            + 2.0 * one_minus_t[:, None] * t[:, None] * control
            + t[:, None] ** 2 * p1
        )

    if edge.curve_type == "cubic_bezier":
        control_1, control_2 = (
            np.asarray(point, dtype=float)
            for point in edge.control_points
        )
        one_minus_t = 1.0 - t
        return (
            one_minus_t[:, None] ** 3 * p0
            + 3.0 * one_minus_t[:, None] ** 2 * t[:, None] * control_1
            + 3.0 * one_minus_t[:, None] * t[:, None] ** 2 * control_2
            + t[:, None] ** 3 * p1
        )

    raise ValueError(f"Unsupported curve type: {edge.curve_type}")


def _piece_geometry(
    piece: PatternPiece,
    samples_per_curve: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    edge_points = [
        _sample_edge(edge, samples_per_curve)
        for edge in piece.boundary
    ]
    # Exclude each edge's final point to avoid duplicate vertices at joins.
    outline = np.vstack([points[:-1] for points in edge_points])
    return outline, edge_points


def visualize_pattern(
    pattern: GarmentPattern,
    save_path: str | Path,
    *,
    samples_per_curve: int = 40,
    piece_gap: float | None = None,
    label_edges: bool = True,
    label_landmarks: bool = True,
    label_seams: bool = True,
    show: bool = False,
    dpi: int = 160,
) -> Path:
    """Draw pattern pieces separately, with edge, seam and landmark labels.

    Coordinates retain the pattern's physical unit. Pieces are translated only
    for display so that they do not overlap; their stored geometry is unchanged.
    """
    if samples_per_curve < 2:
        raise ValueError("samples_per_curve must be at least 2.")
    if dpi < 1:
        raise ValueError("dpi must be positive.")

    geometries: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {
        piece.name: _piece_geometry(piece, samples_per_curve)
        for piece in pattern.pieces
    }

    display_bounds: dict[str, np.ndarray] = {}
    for piece in pattern.pieces:
        outline, _ = geometries[piece.name]
        display_points = [outline]
        if piece.cut_boundary:
            display_points.append(np.asarray(piece.cut_boundary, dtype=float))
        display_bounds[piece.name] = np.vstack(display_points)

    max_dimension = max(
        float(np.ptp(points[:, 0]))
        for points in display_bounds.values()
    )
    max_height = max(
        float(np.ptp(points[:, 1]))
        for points in display_bounds.values()
    )
    gap = piece_gap if piece_gap is not None else max(5.0, max(max_dimension, max_height) * 0.15)
    if gap < 0:
        raise ValueError("piece_gap cannot be negative.")

    # Pattern pieces are shown side by side. This offset is display-only.
    placements: dict[str, tuple[float, float]] = {}
    cursor_x = 0.0
    for piece in pattern.pieces:
        display_points = display_bounds[piece.name]
        min_x, min_y = np.min(display_points, axis=0)
        max_x, _ = np.max(display_points, axis=0)
        offset = (cursor_x - float(min_x), -float(min_y))
        placements[piece.name] = offset
        cursor_x += float(max_x - min_x) + gap

    figure_width = max(9.0, min(22.0, cursor_x * 0.12))
    figure, axis = plt.subplots(figsize=(figure_width, 8.0), constrained_layout=True)

    seam_labels: dict[tuple[str, str], list[str]] = {}
    for index, seam in enumerate(pattern.seams, start=1):
        seam_label = f"S{index}"
        for edge_ref in (seam.edge_a, seam.edge_b):
            seam_labels.setdefault(
                (edge_ref.piece_name, edge_ref.edge_name), []
            ).append(seam_label)

    for piece in pattern.pieces:
        outline, edge_points = geometries[piece.name]
        offset_x, offset_y = placements[piece.name]
        placed_outline = outline + np.array([offset_x, offset_y])

        patch = axis.fill(
            placed_outline[:, 0],
            placed_outline[:, 1],
            alpha=0.18,
            label=piece.name,
            closed=True,
        )[0]
        piece_color = patch.get_facecolor()

        axis.plot(
            np.r_[placed_outline[:, 0], placed_outline[0, 0]],
            np.r_[placed_outline[:, 1], placed_outline[0, 1]],
            linewidth=1.5,
            color=piece_color,
        )

        if piece.cut_boundary:
            cut_boundary = np.asarray(piece.cut_boundary, dtype=float)
            cut_boundary += np.array([offset_x, offset_y])
            axis.plot(
                cut_boundary[:, 0],
                cut_boundary[:, 1],
                linewidth=1.2,
                linestyle="--",
                color=piece_color,
                alpha=0.9,
            )

        for edge, points in zip(piece.boundary, edge_points):
            placed = points + np.array([offset_x, offset_y])
            axis.plot(placed[:, 0], placed[:, 1], linewidth=2.0, color=piece_color)

            midpoint = placed[len(placed) // 2]
            if label_edges:
                axis.annotate(
                    edge.name,
                    midpoint,
                    xytext=(3, 4),
                    textcoords="offset points",
                    fontsize=7,
                )

            if label_seams:
                labels = seam_labels.get((piece.name, edge.name), ())
                if labels:
                    axis.annotate(
                        "/".join(labels),
                        midpoint,
                        xytext=(3, -9),
                        textcoords="offset points",
                        fontsize=7,
                        fontweight="bold",
                    )

        if piece.landmarks:
            landmark_points = np.asarray(list(piece.landmarks.values()), dtype=float)
            landmark_points += np.array([offset_x, offset_y])
            axis.scatter(
                landmark_points[:, 0],
                landmark_points[:, 1],
                s=16,
                color="black",
                zorder=4,
            )
            if label_landmarks:
                for name, point in piece.landmarks.items():
                    axis.annotate(
                        name,
                        (point[0] + offset_x, point[1] + offset_y),
                        xytext=(3, 3),
                        textcoords="offset points",
                        fontsize=6,
                    )

        placed_display_points = display_bounds[piece.name] + np.array(
            [offset_x, offset_y]
        )
        piece_top = float(np.min(placed_display_points[:, 1]))
        piece_center = float(
            (np.min(placed_display_points[:, 0]) + np.max(placed_display_points[:, 0])) / 2
        )
        axis.annotate(
            piece.name,
            (piece_center, piece_top),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    opening_text = ", ".join(opening.name for opening in pattern.openings)
    axis.set_title(
        f"{pattern.profile_name} pattern  |  unit: {pattern.unit}\n"
        f"Seams: {len(pattern.seams)}  |  Openings: {len(pattern.openings)}"
    )
    axis.set_xlabel(f"Width ({pattern.unit})")
    axis.set_ylabel(f"Height ({pattern.unit})")
    axis.set_aspect("equal", adjustable="datalim")
    axis.invert_yaxis()
    axis.grid(True, linewidth=0.4, alpha=0.35)
    axis.legend(loc="upper right", fontsize=8)

    if opening_text:
        figure.text(
            0.01,
            0.01,
            f"Unsewn openings: {opening_text}",
            fontsize=7,
            wrap=True,
        )

    if any(piece.cut_boundary for piece in pattern.pieces):
        figure.text(
            0.99,
            0.01,
            "Solid: stitch line  |  Dashed: cutting line",
            fontsize=7,
            ha="right",
        )

    destination = Path(save_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(figure)
    return destination


__all__ = ["visualize_pattern"]
