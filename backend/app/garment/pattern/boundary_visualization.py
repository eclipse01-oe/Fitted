"""Render image-space garment boundary reconstruction diagnostics."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..garment_config.garment_types import GarmentView, ImageInput
from .reconstruction_types import GarmentReconstruction, GarmentViewReconstruction, Point2D


def _load_image(image: ImageInput) -> np.ndarray:
    """Load an input image as a writable BGR array."""
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("Visualization input arrays must be BGR or BGRA images.")
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image.copy()

    if isinstance(image, bytes):
        encoded = np.frombuffer(image, dtype=np.uint8)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    else:
        decoded = cv2.imread(str(image), cv2.IMREAD_COLOR)

    if decoded is None:
        raise ValueError(f"Could not read garment image for visualization: {image!r}")
    return decoded


def _original_point(point: Point2D, scale: tuple[float, float]) -> tuple[int, int]:
    scale_x, scale_y = scale
    return (
        int(round(point[0] * scale_x)),
        int(round(point[1] * scale_y)),
    )


def _draw_dashed_line(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    *,
    dash_length: int = 7,
    gap_length: int = 5,
) -> None:
    """Draw a dashed diagnostic connector without obscuring the source image."""
    vector = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length <= 1e-9:
        return
    direction = vector / length
    offset = 0.0
    while offset < length:
        finish = min(offset + dash_length, length)
        first = tuple(np.round(np.asarray(start) + direction * offset).astype(int))
        last = tuple(np.round(np.asarray(start) + direction * finish).astype(int))
        cv2.line(image, first, last, color, 1, cv2.LINE_AA)
        offset += dash_length + gap_length


def render_boundary_view(
    image: ImageInput,
    geometry: GarmentViewReconstruction,
) -> np.ndarray:
    """Overlay contours, reconstructed segments, projections and landmarks."""
    preview = _load_image(image)
    scale = geometry.coordinate_scale

    for contour in geometry.silhouette_contours:
        points = np.asarray(
            [_original_point(point, scale) for point in contour],
            dtype=np.int32,
        ).reshape(-1, 1, 2)
        cv2.polylines(preview, [points], True, (40, 180, 40), 2, cv2.LINE_AA)

    for contour in geometry.silhouette_hole_contours:
        points = np.asarray(
            [_original_point(point, scale) for point in contour],
            dtype=np.int32,
        ).reshape(-1, 1, 2)
        cv2.polylines(preview, [points], True, (220, 80, 30), 2, cv2.LINE_AA)

    boundary_names = {
        name
        for segment in geometry.outer_boundary_segments
        for name in (segment.start_landmark, segment.end_landmark)
    }

    for name in boundary_names:
        projection = geometry.landmark_contour_projections.get(name)
        landmark = geometry.landmarks.get(name)
        if projection is None or landmark is None:
            continue
        source_point = _original_point(landmark, scale)
        projected_point = _original_point(projection.point, scale)
        _draw_dashed_line(preview, source_point, projected_point, (180, 80, 180))
        cv2.putText(
            preview,
            f"{projection.distance_px:.1f}px",
            (source_point[0] + 5, source_point[1] + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (180, 80, 180),
            1,
            cv2.LINE_AA,
        )

    for segment in geometry.outer_boundary_segments:
        points = [
            _original_point(point, scale)
            for point in segment.points
        ]
        if segment.geometry_source == "landmark_bridge":
            _draw_dashed_line(
                preview,
                points[0],
                points[-1],
                (255, 0, 255),
                dash_length=8,
                gap_length=5,
            )
            continue

        color = (255, 120, 0) if segment.connection == "line" else (0, 140, 255)
        contour_points = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(preview, [contour_points], False, color, 3, cv2.LINE_AA)

    for name, correction in geometry.landmark_corrections.items():
        if not correction.accepted:
            continue
        original_pixel = _original_point(correction.original_point, scale)
        candidate_pixel = _original_point(correction.candidate_point, scale)
        cv2.line(
            preview,
            original_pixel,
            candidate_pixel,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.drawMarker(
            preview,
            candidate_pixel,
            (255, 255, 0),
            cv2.MARKER_DIAMOND,
            13,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            f"{name} corrected",
            (candidate_pixel[0] + 7, candidate_pixel[1] + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

    for name, point in geometry.landmarks.items():
        pixel = _original_point(point, scale)
        is_boundary = name in boundary_names
        is_junction = name in geometry.construction_junctions
        color = (0, 0, 255) if is_boundary else ((0, 215, 255) if is_junction else (150, 150, 150))
        if is_junction:
            cv2.drawMarker(preview, pixel, color, cv2.MARKER_DIAMOND, 11, 2, cv2.LINE_AA)
        else:
            cv2.circle(preview, pixel, 5 if is_boundary else 3, color, -1, cv2.LINE_AA)
        if is_boundary or is_junction:
            label_position = (pixel[0] + 7, pixel[1] - 7)
            cv2.putText(
                preview,
                name,
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (20, 20, 20),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                preview,
                name,
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    legend = (
        ("Green: detected outer silhouette", (40, 180, 40)),
        ("Blue: enclosed contour", (220, 80, 30)),
        ("Blue: line segment", (255, 120, 0)),
        ("Orange: curved segment", (0, 140, 255)),
        ("Red: outer-boundary landmark", (0, 0, 255)),
        ("Yellow diamond: construction junction", (0, 215, 255)),
        ("Purple dashed: boundary projection offset", (180, 80, 180)),
        ("Magenta dashed: landmark bridge", (255, 0, 255)),
        ("Cyan diamond: accepted geometry correction", (255, 255, 0)),
    )
    missing_lines = (
        [f"Missing: {', '.join(geometry.outer_boundary_missing_landmarks)}"]
        if geometry.outer_boundary_missing_landmarks
        else []
    )
    overlay_height = 22 * (len(legend) + len(missing_lines)) + 12
    overlay = preview.copy()
    cv2.rectangle(
        overlay,
        (8, 8),
        (430, overlay_height),
        (25, 25, 25),
        -1,
    )
    cv2.addWeighted(overlay, 0.72, preview, 0.28, 0, preview)
    for index, (label, color) in enumerate(legend):
        y = 27 + index * 22
        cv2.putText(
            preview,
            label,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    for index, label in enumerate(missing_lines, start=len(legend)):
        y = 27 + index * 22
        cv2.putText(
            preview,
            label,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (80, 80, 255),
            1,
            cv2.LINE_AA,
        )

    landmark_bridge_count = sum(
        segment.geometry_source == "landmark_bridge"
        for segment in geometry.outer_boundary_segments
    )
    accepted_correction_count = sum(
        correction.accepted
        for correction in geometry.landmark_corrections.values()
    )
    status = (
        f"{geometry.view.upper()} | "
        f"{len(geometry.outer_boundary_segments)} boundary segments | "
        f"{landmark_bridge_count} landmark bridges | "
        f"{accepted_correction_count} accepted corrections | "
        f"{len(geometry.outer_boundary_missing_landmarks)} missing anchors"
    )
    cv2.putText(
        preview,
        status,
        (12, preview.shape[0] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        status,
        (12, preview.shape[0] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return preview


def save_boundary_visualizations(
    reconstruction: GarmentReconstruction,
    output_dir: str | Path,
) -> dict[GarmentView, Path]:
    """Save front and back boundary overlays and return their exact paths."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    saved: dict[GarmentView, Path] = {}

    for view in ("front", "back"):
        geometry = reconstruction.views[view]
        source_image = getattr(reconstruction.source_images, view)
        preview = render_boundary_view(source_image, geometry)
        output_path = destination / f"{view}_boundary_reconstruction.png"
        if not cv2.imwrite(str(output_path), preview):
            raise OSError(f"Could not save boundary visualization: {output_path}")
        saved[view] = output_path

    return saved


__all__ = ["render_boundary_view", "save_boundary_visualizations"]
