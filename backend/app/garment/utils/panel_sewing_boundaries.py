"""Trace panel boundaries from the selected garment profile and normalized views.

The garment profile is the sole source of panel topology, sewing-edge paths,
and open-edge definitions. This module only resolves those definitions against
the measured image contours.
"""
from __future__ import annotations

from dataclasses import dataclass, is_dataclass, replace
from copy import copy
import math
from typing import Mapping, Sequence

import cv2
import numpy as np

from app.garment.garment_config.garment_profiles import get_garment_profile


class PanelBoundaryError(ValueError):
    """Raised when a profile-defined boundary cannot be traced reliably."""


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
    forward_length = _polyline_length(forward)
    backward_length = _polyline_length(backward)
    if forward_length < backward_length - 1e-9:
        return forward
    if backward_length < forward_length - 1e-9:
        return backward
    # Resolve equal-length arcs antisymmetrically so tracing the same edge
    # in reverse produces the exact reverse point sequence.
    return forward if start <= end else backward


def _normalized_shape(points: Sequence[Sequence[float]], samples: int = 21) -> np.ndarray:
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
    direct = float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))
    # Reversing a path also reverses its endpoint-aligned frame. Convert
    # that representation back into the first path's frame before comparing.
    reverse_aligned = np.column_stack((
        second[-1, 0] - second[::-1, 0],
        -second[::-1, 1],
    ))
    reverse = float(np.sqrt(np.mean(np.sum((first - reverse_aligned) ** 2, axis=1))))
    # A photographed back view is normally mirrored relative to the front
    # garment coordinate frame. Compare both handedness conventions.
    mirrored_direct = np.column_stack((second[:, 0], -second[:, 1]))
    mirrored = float(np.sqrt(np.mean(np.sum((first - mirrored_direct) ** 2, axis=1))))
    mirrored_reverse_aligned = np.column_stack((
        second[-1, 0] - second[::-1, 0],
        second[::-1, 1],
    ))
    mirrored_reverse = float(np.sqrt(
        np.mean(np.sum((first - mirrored_reverse_aligned) ** 2, axis=1))
    ))
    return min(direct, reverse, mirrored, mirrored_reverse)


def _open_edge_names(profile, view_name: str) -> tuple[str, ...]:
    edges = profile.front_openings if view_name == "front" else profile.back_openings
    names = set()
    for edge in edges:
        landmarks = {edge.landmark_a, edge.landmark_b}
        if any("collar" in name for name in landmarks):
            names.add("neckline")
        elif any("hem" in name for name in landmarks):
            names.add("hem")
        elif any("cuff_l" in name for name in landmarks):
            names.add("left_cuff")
        elif any("cuff_r" in name for name in landmarks):
            names.add("right_cuff")
        else:
            names.add(f"{edge.landmark_a}:{edge.landmark_b}")
    return tuple(name for name in ("neckline", "left_cuff", "right_cuff", "hem") if name in names) + tuple(
        sorted(name for name in names if name not in {"neckline", "left_cuff", "right_cuff", "hem"})
    )


def _trace_edge(
    view_data,
    view_name: str,
    edge,
    contour: np.ndarray,
    max_projection_px: float,
    internal_landmarks: frozenset[str] = frozenset(),
) -> TracedBoundary:
    landmarks = view_data.landmarks
    missing = [name for name in edge.landmark_path if name not in landmarks]
    if missing:
        raise PanelBoundaryError(
            f"{view_name}.{edge.name} is missing profile landmarks: {', '.join(missing)}"
        )
    projected = []
    distances = {}
    for name in edge.landmark_path:
        # Construction junctions and internal seam guides may sit well inside
        # the filled garment mask. They remain required profile landmarks, but
        # must not be projected onto the external silhouette. The surrounding
        # true contour anchors define the corresponding outer-boundary arc.
        if name in internal_landmarks:
            continue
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
        raise PanelBoundaryError(f"{view_name}.{edge.name} produced a degenerate path.")
    return TracedBoundary(
        name=edge.name,
        view=view_name,
        landmark_names=tuple(edge.landmark_path),
        points=points,
        length_px=length,
        anchor_projection_px=distances,
    )


def _trace_view(view_data, view_name: str, panel_definition, profile, max_projection_px: float) -> PanelGeometry:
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

    # The hem centre is a geometric construction anchor, not a detector
    # landmark. Re-derive it from the normalized silhouette when it is absent
    # from the normalized landmark map (for example after a mesh warp).
    landmarks = dict(view_data.landmarks)
    if "hem_center" not in landmarks and {"hem_l_corner", "hem_r_corner"} <= set(landmarks):
        left = np.asarray(landmarks["hem_l_corner"], dtype=np.float64)
        right = np.asarray(landmarks["hem_r_corner"], dtype=np.float64)
        if left.shape == (2,) and right.shape == (2,) and right[0] > left[0]:
            centre_x = float((left[0] + right[0]) / 2.0)
            lower_band = contour[contour[:, 1] >= np.percentile(contour[:, 1], 70)]
            if len(lower_band):
                candidate = lower_band[int(np.argmin(np.abs(lower_band[:, 0] - centre_x)))]
                if candidate[1] >= max(left[1], right[1]) - max(4.0, rgba.shape[0] * 0.03):
                    landmarks["hem_center"] = (float(candidate[0]), float(candidate[1]))

    for segment in panel_definition.boundary_segments:
        for name in (segment.start_landmark, segment.end_landmark, *segment.control_landmarks):
            if name not in landmarks:
                raise PanelBoundaryError(
                    f"{view_name} panel outline is missing profile landmark '{name}'."
                )

    construction = profile.construction
    edges = [
        edge for edge in construction.edges
        if edge.source_view == view_name and edge.role == "panel_seam"
    ]
    # Trace using the complete, validated landmark set including any
    # silhouette-derived construction anchors above.
    if is_dataclass(view_data):
        trace_view = replace(view_data, landmarks=landmarks)
    else:
        trace_view = copy(view_data)
        trace_view.landmarks = landmarks
    internal_landmarks = frozenset((
        *panel_definition.internal_landmarks,
        *panel_definition.construction_junction_landmarks,
    ))
    boundaries = tuple(
        _trace_edge(
            trace_view, view_name, edge, contour, max_projection_px,
            internal_landmarks,
        )
        for edge in edges
    )
    return PanelGeometry(
        view=view_name,
        silhouette=tuple((float(x), float(y)) for x, y in contour),
        boundaries=boundaries,
        open_edges=_open_edge_names(profile, view_name),
    )


def build_two_panel_geometry(
    preprocessed_garment,
    *,
    length_tolerance: float = 0.03,
    max_projection_px: float | None = None,
    shape_tolerance: float = 0.08,
) -> TwoPanelGeometry:
    """Trace profile-defined panel boundaries and pair the profile's sewing seams."""
    if not 0 <= length_tolerance < 1:
        raise ValueError("length_tolerance must be in [0, 1).")
    if not 0 <= shape_tolerance < 1:
        raise ValueError("shape_tolerance must be in [0, 1).")
    profile = get_garment_profile(preprocessed_garment.profile_name)
    construction = profile.construction
    if construction is None:
        raise PanelBoundaryError(f"Profile '{profile.name}' has no garment construction.")
    panel_by_view = {panel.view: panel for panel in profile.panels}
    if set(panel_by_view) != {"front", "back"}:
        raise PanelBoundaryError("Two-panel tracing requires front and back panel definitions.")
    if len(construction.pieces) != 2 or any(piece.kind != "panel" for piece in construction.pieces):
        raise PanelBoundaryError(
            f"Profile '{profile.name}' must define exactly two continuous panel pieces."
        )
    if {piece.source_views[0] for piece in construction.pieces} != {"front", "back"}:
        raise PanelBoundaryError(
            f"Profile '{profile.name}' must assign one continuous panel to each view."
        )
    if any(not panel.boundary_segments for panel in panel_by_view.values()):
        raise PanelBoundaryError(
            f"Profile '{profile.name}' must define an ordered outer boundary for each panel."
        )

    if max_projection_px is None:
        width = max(preprocessed_garment.front.image_rgba.shape[1], preprocessed_garment.back.image_rgba.shape[1])
        height = max(preprocessed_garment.front.image_rgba.shape[0], preprocessed_garment.back.image_rgba.shape[0])
        max_projection_px = max(8.0, 0.04 * math.hypot(width, height))
    if not math.isfinite(max_projection_px) or max_projection_px <= 0:
        raise ValueError("max_projection_px must be positive and finite.")

    front = _trace_view(preprocessed_garment.front, "front", panel_by_view["front"], profile, max_projection_px)
    back = _trace_view(preprocessed_garment.back, "back", panel_by_view["back"], profile, max_projection_px)
    front_by_name = {item.name: item for item in front.boundaries}
    back_by_name = {item.name: item for item in back.boundaries}

    pairs = []
    edge_by_name = {edge.name: edge for edge in construction.edges}
    for seam in construction.seams:
        edge_a, edge_b = edge_by_name[seam.edge_a], edge_by_name[seam.edge_b]
        if {edge_a.source_view, edge_b.source_view} != {"front", "back"}:
            continue
        front_name = edge_a.name if edge_a.source_view == "front" else edge_b.name
        back_name = edge_a.name if edge_a.source_view == "back" else edge_b.name
        a, b = front_by_name[front_name], back_by_name[back_name]
        relative = abs(a.length_px - b.length_px) / max((a.length_px + b.length_px) / 2.0, 1e-9)
        shape_difference = _shape_difference(a, b)
        pairs.append(SewingBoundaryPair(
            name=seam.name,
            front=a,
            back=b,
            relative_length_difference=relative,
            normalized_shape_difference=shape_difference,
            status="pass" if relative <= length_tolerance and shape_difference <= shape_tolerance else "review",
        ))
    if not pairs:
        raise PanelBoundaryError(f"Profile '{profile.name}' defines no front/back sewing seams.")
    status = "pass" if len(pairs) == len(construction.seams) and all(pair.status == "pass" for pair in pairs) else "review"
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
