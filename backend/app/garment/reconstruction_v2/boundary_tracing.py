"""Trace sewing boundaries directly from normalized segmentation contours."""
from __future__ import annotations

from math import hypot
from typing import Sequence

import cv2
import numpy as np


def normalized_pixel_to_pattern_cm(
    point: Sequence[float],
    *,
    shoulder_origin_px: Sequence[float],
    shoulder_slope_cm: float,
    pixels_per_mm: float,
    horizontal_sign: float = 1.0,
) -> tuple[float, float]:
    """Map normalized 1px/mm image coordinates into the panel's local cm frame."""
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive.")
    scale = 1.0 / (pixels_per_mm * 10.0)
    return (
        (float(point[0]) - float(shoulder_origin_px[0])) * scale * float(horizontal_sign),
        float(shoulder_slope_cm)
        + (float(point[1]) - float(shoulder_origin_px[1])) * scale,
    )


def _point_segment_distances(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    vector = end - start
    denominator = float(np.dot(vector, vector))
    if denominator <= 1e-12:
        return np.linalg.norm(points - start, axis=1)
    t = np.clip(((points - start) @ vector) / denominator, 0.0, 1.0)
    projection = start + t[:, None] * vector
    return np.linalg.norm(points - projection, axis=1)


def _arc(contour: np.ndarray, start_index: int, end_index: int, direction: int) -> np.ndarray:
    count = len(contour)
    indices = [start_index]
    index = start_index
    while index != end_index:
        index = (index + direction) % count
        indices.append(index)
        if len(indices) > count + 1:
            raise RuntimeError("Contour arc traversal did not terminate.")
    return contour[np.asarray(indices, dtype=np.int32)]


def _polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def select_nearest_contour_landmark(
    mask: np.ndarray,
    landmarks: dict[str, Sequence[float]],
    candidate_names: Sequence[str],
    *,
    maximum_distance_px: float = 30.0,
) -> tuple[str, dict[str, float]]:
    """Choose the named construction landmark closest to the actual silhouette."""
    binary = np.where(mask > 127, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("The segmentation mask contains no usable contour.")
    points = [contour.reshape(-1, 2).astype(np.float64) for contour in contours if len(contour) >= 2]
    if not points:
        raise ValueError("The segmentation mask contains no usable contour.")
    distances: dict[str, float] = {}
    for name in candidate_names:
        if name not in landmarks:
            continue
        anchor = np.asarray(landmarks[name], dtype=np.float64)
        distances[name] = min(
            float(np.linalg.norm(contour - anchor, axis=1).min())
            for contour in points
        )
    if not distances:
        raise ValueError("None of the candidate junction landmarks were detected.")
    selected = min(distances, key=distances.get)
    if distances[selected] > maximum_distance_px:
        raise ValueError(
            f"No candidate junction is close enough to the garment contour: {distances}"
        )
    return selected, distances


def trace_contour_path(
    mask: np.ndarray,
    anchor_points: Sequence[Sequence[float]],
    anchor_names: Sequence[str],
    *,
    simplify_epsilon_px: float = 1.0,
    maximum_anchor_projection_px: float = 30.0,
    internal_at_start: bool = False,
) -> tuple[list[tuple[float, float]], dict]:
    """Trace the actual mask contour through ordered semantic landmark anchors.

    Anchors may be construction points slightly inside the silhouette. Each is
    projected to the nearest point on one shared contour. The same traversal
    direction is used for every segment so the resulting path remains ordered.
    No edge is stretched or geometrically invented to match another panel.
    """
    if len(anchor_points) < 2 or len(anchor_points) != len(anchor_names):
        raise ValueError("A contour path requires matching names and at least two anchors.")
    if mask.ndim != 2:
        raise ValueError("The garment mask must be a single-channel image.")

    binary = np.where(mask > 127, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contours = [
        contour.reshape(-1, 2).astype(np.float64)
        for contour in contours
        if len(contour) >= 2
    ]
    if not contours:
        raise ValueError("The segmentation mask contains no usable contour.")

    anchors = [np.asarray(point, dtype=np.float64) for point in anchor_points]
    best_contour = None
    best_projections = None
    best_projection_score = float("inf")
    best_contour_index = -1

    for contour_index, contour in enumerate(contours):
        projections = []
        for point in anchors:
            distances = np.linalg.norm(contour - point, axis=1)
            index = int(np.argmin(distances))
            projections.append((index, float(distances[index]), contour[index]))
        score = sum(item[1] for item in projections) / len(projections)
        if score < best_projection_score:
            best_contour = contour
            best_projections = projections
            best_projection_score = score
            best_contour_index = contour_index

    assert best_contour is not None and best_projections is not None
    maximum_projection = max(item[1] for item in best_projections)
    if maximum_projection > maximum_anchor_projection_px:
        details = {
            name: round(projection[1], 2)
            for name, projection in zip(anchor_names, best_projections)
        }
        raise ValueError(
            "A semantic anchor is too far from every segmentation contour "
            f"({maximum_projection:.1f}px): {details}"
        )

    best_direction = None
    best_direction_score = float("inf")
    best_direction_alignment = -float("inf")
    best_segments = None
    first_to_second = best_projections[1][2] - best_projections[0][2]
    first_to_second_length = float(np.linalg.norm(first_to_second))
    for direction in (1, -1):
        segments = []
        scores = []
        first_alignment = 0.0
        for index, (start_name, end_name) in enumerate(zip(anchor_names, anchor_names[1:])):
            start_projection = best_projections[index]
            end_projection = best_projections[index + 1]
            points = _arc(
                best_contour,
                start_projection[0],
                end_projection[0],
                direction,
            )
            distances = _point_segment_distances(
                points, anchors[index], anchors[index + 1]
            )
            length = _polyline_length(points)
            # The first term keeps the arc near its semantic landmark chord;
            # the small length term rejects the long way around a closed mask.
            score = float(distances.mean()) + 0.005 * length
            scores.append(score)
            if index == 0 and len(points) > 1 and first_to_second_length > 1e-9:
                first_step = points[1] - points[0]
                first_step_length = float(np.linalg.norm(first_step))
                if first_step_length > 1e-9:
                    first_alignment = float(
                        np.dot(first_step / first_step_length, first_to_second / first_to_second_length)
                    )
            segments.append({
                "start_landmark": start_name,
                "end_landmark": end_name,
                "points": points,
                "length_px": length,
                "mean_distance_to_landmark_chord_px": float(distances.mean()),
            })
        direction_score = sum(scores) / max(1, len(scores))
        if internal_at_start:
            is_better = (
                first_alignment > best_direction_alignment + 1e-9
                or (
                    abs(first_alignment - best_direction_alignment) <= 1e-9
                    and direction_score < best_direction_score
                )
            )
        else:
            is_better = direction_score < best_direction_score
        if is_better:
            best_direction_score = direction_score
            best_direction_alignment = first_alignment
            best_direction = direction
            best_segments = segments

    assert best_segments is not None
    traced: list[np.ndarray] = []
    for segment in best_segments:
        points = segment["points"]
        if traced and np.linalg.norm(traced[-1] - points[0]) < 1e-6:
            traced.extend(points[1:])
        else:
            traced.extend(points)
    raw = np.asarray(traced, dtype=np.float32)
    simplified = cv2.approxPolyDP(
        raw.reshape(-1, 1, 2),
        float(simplify_epsilon_px),
        False,
    ).reshape(-1, 2)
    if len(simplified) < 2:
        simplified = raw

    result = [(float(point[0]), float(point[1])) for point in simplified]
    report = {
        "contour_index": best_contour_index,
        "contour_count": len(contours),
        "traversal_direction": best_direction,
        "internal_at_start": internal_at_start,
        "initial_direction_alignment": best_direction_alignment if internal_at_start else None,
        "raw_point_count": len(raw),
        "simplified_point_count": len(result),
        "trace_length_px": _polyline_length(raw),
        "mean_anchor_projection_distance_px": best_projection_score,
        "max_anchor_projection_distance_px": maximum_projection,
        "anchor_projections": [
            {
                "landmark": name,
                "image_point": [float(anchor[0]), float(anchor[1])],
                "contour_point": [float(projection[2][0]), float(projection[2][1])],
                "distance_px": projection[1],
            }
            for name, anchor, projection in zip(anchor_names, anchors, best_projections)
        ],
        "segments": [
            {
                "start_landmark": segment["start_landmark"],
                "end_landmark": segment["end_landmark"],
                "length_px": segment["length_px"],
                "mean_distance_to_landmark_chord_px": segment[
                    "mean_distance_to_landmark_chord_px"
                ],
            }
            for segment in best_segments
        ],
    }
    return result, report


__all__ = ["normalized_pixel_to_pattern_cm", "select_nearest_contour_landmark", "trace_contour_path"]
