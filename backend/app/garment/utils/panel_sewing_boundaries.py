"""Trace sewing boundaries from the already-normalized two garment views.

The input is the output of PreprocessGarmentImage. This module does not run
landmark detection, segmentation, normalization, or 3D stitching.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import cv2
import numpy as np


class PanelBoundaryError(ValueError):
    """Raised when a sewing boundary cannot be traced reliably."""


# Each path is one continuous segment of the panel perimeter. Adjacent segments
# share endpoints; neckline, cuff openings, and hem are intentionally not seams.
_SEWING_PATHS = {
    "left_shoulder": ("collar_l", "shoulder_l"),
    "right_shoulder": ("collar_r", "shoulder_r"),
    "left_sleeve_top": ("shoulder_l", "sleeve_l_outer_edge_mid", "cuff_l"),
    "right_sleeve_top": ("shoulder_r", "sleeve_r_outer_edge_mid", "cuff_r"),
    "left_sleeve_underarm": ("cuff_l_inner", "sleeve_l_inner_edge", "armpit_l"),
    "right_sleeve_underarm": ("cuff_r_inner", "sleeve_r_inner_edge", "armpit_r"),
    "left_side": ("armpit_l", "side_seam_l_upper", "side_seam_l_mid", "hem_l_corner"),
    "right_side": ("armpit_r", "side_seam_r_upper", "side_seam_r_mid", "hem_r_corner"),
}


@dataclass(frozen=True)
class TracedBoundary:
    name: str
    view: str
    landmark_names: tuple[str, ...]
    points: tuple[tuple[float, float], ...]
    length_px: float
    anchor_projection_px: Mapping[str, float]


@dataclass(frozen=True)
class SewingBoundaryPair:
    name: str
    front: TracedBoundary
    back: TracedBoundary
    relative_length_difference: float
    normalized_shape_difference: float
    status: str


@dataclass(frozen=True)
class PanelGeometry:
    view: str
    silhouette: tuple[tuple[float, float], ...]
    boundaries: tuple[TracedBoundary, ...]
    open_edges: tuple[str, ...]


@dataclass(frozen=True)
class TwoPanelGeometry:
    front: PanelGeometry
    back: PanelGeometry
    sewing_pairs: tuple[SewingBoundaryPair, ...]
    length_tolerance: float
    shape_tolerance: float
    status: str


def _polyline_length(points: Sequence[Sequence[float]]) -> float:
    return float(sum(math.dist(a, b) for a, b in zip(points, points[1:])))


def _project_to_contour(point: np.ndarray, contour: np.ndarray) -> tuple[int, float, np.ndarray]:
    delta = contour.astype(np.float64) - point.reshape(1, 2)
    distances = np.einsum("ij,ij->i", delta, delta)
    index = int(np.argmin(distances))
    return index, float(math.sqrt(distances[index])), contour[index].astype(np.float64)


def _forward_arc(contour: np.ndarray, start: int, end: int) -> list[np.ndarray]:
    count = len(contour)
    indices = []
    index = start
    while True:
        indices.append(contour[index].astype(np.float64))
        if index == end:
            break
        index = (index + 1) % count
        if len(indices) > count + 1:
            raise PanelBoundaryError("Contour traversal did not terminate.")
    return indices


def _shortest_contour_arc(contour: np.ndarray, start: int, end: int) -> list[np.ndarray]:
    forward = _forward_arc(contour, start, end)
    backward = list(reversed(_forward_arc(contour, end, start)))
    return forward if _polyline_length(forward) <= _polyline_length(backward) else backward


def _normalized_shape(points: Sequence[Sequence[float]], samples: int = 21) -> np.ndarray:
    """Resample a path and express it in a unit-length endpoint-aligned frame."""
    values = np.asarray(points, dtype=np.float64)
    segment_lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(cumulative[-1])
    if total <= 1e-9:
        raise PanelBoundaryError("Cannot compare a zero-length sewing boundary.")
    targets = np.linspace(0.0, total, samples)
    sampled = np.column_stack((
        np.interp(targets, cumulative, values[:, 0]),
        np.interp(targets, cumulative, values[:, 1]),
    ))
    axis = sampled[-1] - sampled[0]
    axis_length = float(np.linalg.norm(axis))
    if axis_length <= 1e-9:
        raise PanelBoundaryError("Sewing boundary endpoints coincide.")
    angle = math.atan2(axis[1], axis[0])
    rotation = np.array([
        [math.cos(angle), math.sin(angle)],
        [-math.sin(angle), math.cos(angle)],
    ])
    return ((sampled - sampled[0]) @ rotation.T) / total


def _shape_difference(a: TracedBoundary, b: TracedBoundary) -> float:
    first = _normalized_shape(a.points)
    second = _normalized_shape(b.points)
    if first.shape != second.shape:
        raise PanelBoundaryError("Cannot compare sewing paths with different sample counts.")
    return float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))


def _trace_view(view_data, view_name: str, max_projection_px: float) -> PanelGeometry:
    rgba = np.asarray(view_data.image_rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise PanelBoundaryError(f"{view_name} image_rgba must be an HxWx4 uint8 image.")
    mask = np.where(rgba[:, :, 3] > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise PanelBoundaryError(f"{view_name} has no external garment contour.")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 12:
        raise PanelBoundaryError(f"{view_name} garment contour is too small to trace.")

    landmarks = view_data.landmarks
    boundaries = []
    for boundary_name, landmark_names in _SEWING_PATHS.items():
        missing = [name for name in landmark_names if name not in landmarks]
        if missing:
            raise PanelBoundaryError(
                f"{view_name}.{boundary_name} is missing landmarks: {', '.join(missing)}"
            )
        projected = []
        distances = {}
        for name in landmark_names:
            point = np.asarray(landmarks[name], dtype=np.float64)
            if point.shape != (2,) or not np.all(np.isfinite(point)):
                raise PanelBoundaryError(f"{view_name}.{name} is not a finite 2D point.")
            index, distance, contour_point = _project_to_contour(point, contour)
            if distance > max_projection_px:
                raise PanelBoundaryError(
                    f"{view_name}.{name} is {distance:.1f}px from the silhouette; "
                    f"limit is {max_projection_px:.1f}px."
                )
            projected.append((index, contour_point))
            distances[name] = distance

        path = []
        for (start_index, start_point), (end_index, _end_point) in zip(projected, projected[1:]):
            arc = _shortest_contour_arc(contour, start_index, end_index)
            if path and np.linalg.norm(path[-1] - arc[0]) <= 1e-6:
                path.extend(arc[1:])
            else:
                path.extend(arc)
        points = tuple((float(p[0]), float(p[1])) for p in path)
        length = _polyline_length(points)
        if len(points) < 2 or length <= 1e-6:
            raise PanelBoundaryError(f"{view_name}.{boundary_name} produced a degenerate path.")
        boundaries.append(TracedBoundary(
            name=boundary_name,
            view=view_name,
            landmark_names=tuple(landmark_names),
            points=points,
            length_px=length,
            anchor_projection_px=distances,
        ))

    silhouette = tuple((float(x), float(y)) for x, y in contour)
    return PanelGeometry(
        view=view_name,
        silhouette=silhouette,
        boundaries=tuple(boundaries),
        open_edges=("neckline", "left_cuff", "right_cuff", "hem"),
    )


def build_two_panel_geometry(
    preprocessed_garment,
    *,
    length_tolerance: float = 0.03,
    max_projection_px: float | None = None,
    shape_tolerance: float = 0.08,
) -> TwoPanelGeometry:
    """Trace and pair the front/back sewing boundaries from preprocessed views.

    Landmark names are treated as garment-semantic names, not screen-left/right
    labels. The preprocessor's synthetic-back path already mirrors coordinates
    while retaining those semantic names.
    """
    if not 0 <= length_tolerance < 1:
        raise ValueError("length_tolerance must be in [0, 1).")
    if not 0 <= shape_tolerance < 1:
        raise ValueError("shape_tolerance must be in [0, 1).")
    if max_projection_px is None:
        width = max(
            preprocessed_garment.front.image_rgba.shape[1],
            preprocessed_garment.back.image_rgba.shape[1],
        )
        height = max(
            preprocessed_garment.front.image_rgba.shape[0],
            preprocessed_garment.back.image_rgba.shape[0],
        )
        max_projection_px = max(8.0, 0.04 * math.hypot(width, height))
    if not math.isfinite(max_projection_px) or max_projection_px <= 0:
        raise ValueError("max_projection_px must be positive and finite.")

    front = _trace_view(preprocessed_garment.front, "front", max_projection_px)
    back = _trace_view(preprocessed_garment.back, "back", max_projection_px)
    front_by_name = {item.name: item for item in front.boundaries}
    back_by_name = {item.name: item for item in back.boundaries}
    pairs = []
    for name in _SEWING_PATHS:
        a, b = front_by_name[name], back_by_name[name]
        relative = abs(a.length_px - b.length_px) / max((a.length_px + b.length_px) / 2.0, 1e-9)
        shape_difference = _shape_difference(a, b)
        pairs.append(SewingBoundaryPair(
            name=name,
            front=a,
            back=b,
            relative_length_difference=relative,
            normalized_shape_difference=shape_difference,
            status=(
                "pass" if relative <= length_tolerance and shape_difference <= shape_tolerance
                else "review"
            ),
        ))
    status = "pass" if all(pair.status == "pass" for pair in pairs) else "review"
    return TwoPanelGeometry(
        front=front,
        back=back,
        sewing_pairs=tuple(pairs),
        length_tolerance=float(length_tolerance),
        shape_tolerance=float(shape_tolerance),
        status=status,
    )


__all__ = [
    "PanelBoundaryError",
    "TracedBoundary",
    "SewingBoundaryPair",
    "PanelGeometry",
    "TwoPanelGeometry",
    "build_two_panel_geometry",
]
