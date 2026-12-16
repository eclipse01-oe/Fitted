"""Generate cutting outlines while preserving stitch-line geometry."""

from __future__ import annotations

from dataclasses import replace
from math import hypot, isfinite
from typing import Mapping

from .pattern_types import PatternEdge, PatternPiece, Point2D


def _cross(vector_a: Point2D, vector_b: Point2D) -> float:
    return vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0]


def _sample_edge(edge: PatternEdge, curve_samples: int) -> list[Point2D]:
    """Sample a pattern edge in its original direction."""
    if edge.curve_type == "line":
        return [edge.start, edge.end]

    if edge.curve_type == "polyline":
        return [edge.start, *edge.control_points, edge.end]

    points: list[Point2D] = []
    for index in range(curve_samples + 1):
        t = index / curve_samples
        one_minus_t = 1.0 - t

        if edge.curve_type == "quadratic_bezier":
            control = edge.control_points[0]
            point = (
                one_minus_t**2 * edge.start[0]
                + 2.0 * one_minus_t * t * control[0]
                + t**2 * edge.end[0],
                one_minus_t**2 * edge.start[1]
                + 2.0 * one_minus_t * t * control[1]
                + t**2 * edge.end[1],
            )
        elif edge.curve_type == "cubic_bezier":
            control_1, control_2 = edge.control_points
            point = (
                one_minus_t**3 * edge.start[0]
                + 3.0 * one_minus_t**2 * t * control_1[0]
                + 3.0 * one_minus_t * t**2 * control_2[0]
                + t**3 * edge.end[0],
                one_minus_t**3 * edge.start[1]
                + 3.0 * one_minus_t**2 * t * control_1[1]
                + 3.0 * one_minus_t * t**2 * control_2[1]
                + t**3 * edge.end[1],
            )
        else:
            raise ValueError(f"Unsupported curve type: {edge.curve_type}")

        points.append(point)

    return points


def _unit_vector(start: Point2D, end: Point2D) -> Point2D:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = hypot(dx, dy)
    if length <= 1e-12:
        raise ValueError("Cannot offset a zero-length pattern boundary segment.")
    return dx / length, dy / length


def _offset_corner(
    point: Point2D,
    previous_direction: Point2D,
    next_direction: Point2D,
    previous_allowance: float,
    next_allowance: float,
    orientation: float,
    miter_limit: float,
) -> list[Point2D]:
    """Intersect adjacent offset segments, using a bevel for extreme miters."""
    previous_normal = (
        orientation * previous_direction[1],
        -orientation * previous_direction[0],
    )
    next_normal = (
        orientation * next_direction[1],
        -orientation * next_direction[0],
    )
    previous_offset = (
        point[0] + previous_normal[0] * previous_allowance,
        point[1] + previous_normal[1] * previous_allowance,
    )
    next_offset = (
        point[0] + next_normal[0] * next_allowance,
        point[1] + next_normal[1] * next_allowance,
    )

    denominator = _cross(previous_direction, next_direction)
    if abs(denominator) <= 1e-9:
        if hypot(
            previous_offset[0] - next_offset[0],
            previous_offset[1] - next_offset[1],
        ) <= 1e-9:
            return [previous_offset]
        return [previous_offset, next_offset]

    difference = (
        next_offset[0] - previous_offset[0],
        next_offset[1] - previous_offset[1],
    )
    distance = _cross(difference, next_direction) / denominator
    intersection = (
        previous_offset[0] + previous_direction[0] * distance,
        previous_offset[1] + previous_direction[1] * distance,
    )

    maximum_allowance = max(previous_allowance, next_allowance)
    miter_length = hypot(
        intersection[0] - point[0],
        intersection[1] - point[1],
    )
    if maximum_allowance > 0 and miter_length > maximum_allowance * miter_limit:
        return [previous_offset, next_offset]

    return [intersection]


def apply_seam_allowances(
    piece: PatternPiece,
    seam_allowances: Mapping[str, float],
    *,
    curve_samples: int = 64,
    miter_limit: float = 8.0,
) -> PatternPiece:
    """Return a copy with a separate closed cutting outline.

    The original boundary is kept unchanged as the stitch line. The generated
    cut boundary is a sampled polyline offset outward from that stitch line.
    Allowances use the same unit as the pattern coordinates and are keyed by
    the original boundary edge names.
    """
    if curve_samples < 2:
        raise ValueError("curve_samples must be at least 2.")
    if not isfinite(miter_limit) or miter_limit < 1:
        raise ValueError("miter_limit must be a finite value of at least 1.")

    edge_names = {edge.name for edge in piece.boundary}
    supplied_names = set(seam_allowances)
    missing = edge_names - supplied_names
    unknown = supplied_names - edge_names
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing allowances for {sorted(missing)}")
        if unknown:
            details.append(f"unknown edges {sorted(unknown)}")
        raise ValueError(
            f"Seam allowances for '{piece.name}' are invalid: " + "; ".join(details)
        )

    normalized_allowances: dict[str, float] = {}
    for edge_name, raw_allowance in seam_allowances.items():
        try:
            allowance = float(raw_allowance)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Seam allowance for '{edge_name}' must be numeric."
            ) from exc
        if not isfinite(allowance) or allowance < 0:
            raise ValueError(
                f"Seam allowance for '{edge_name}' must be finite and non-negative."
            )
        normalized_allowances[edge_name] = allowance

    points: list[Point2D] = []
    segment_allowances: list[float] = []
    for edge in piece.boundary:
        sampled = _sample_edge(edge, curve_samples)
        points.extend(sampled[:-1])
        segment_allowances.extend(
            [normalized_allowances[edge.name]] * (len(sampled) - 1)
        )

    if len(points) < 3 or len(points) != len(segment_allowances):
        raise ValueError(f"Pattern piece '{piece.name}' has an invalid sampled boundary.")

    doubled_area = sum(
        _cross(points[index], points[(index + 1) % len(points)])
        for index in range(len(points))
    )
    if abs(doubled_area) <= 1e-9:
        raise ValueError(f"Pattern piece '{piece.name}' has zero boundary area.")
    orientation = 1.0 if doubled_area > 0 else -1.0

    offset_points: list[Point2D] = []
    point_count = len(points)
    for index, point in enumerate(points):
        previous_index = (index - 1) % point_count
        next_index = (index + 1) % point_count
        previous_direction = _unit_vector(points[previous_index], point)
        next_direction = _unit_vector(point, points[next_index])

        corner_points = _offset_corner(
            point,
            previous_direction,
            next_direction,
            segment_allowances[previous_index],
            segment_allowances[index],
            orientation,
            miter_limit,
        )
        for offset_point in corner_points:
            if not offset_points or hypot(
                offset_point[0] - offset_points[-1][0],
                offset_point[1] - offset_points[-1][1],
            ) > 1e-9:
                offset_points.append(offset_point)

    if len(offset_points) < 3:
        raise ValueError(f"Cut boundary for '{piece.name}' is degenerate.")

    if hypot(
        offset_points[0][0] - offset_points[-1][0],
        offset_points[0][1] - offset_points[-1][1],
    ) > 1e-9:
        offset_points.append(offset_points[0])
    else:
        offset_points[-1] = offset_points[0]

    return replace(
        piece,
        cut_boundary=tuple(offset_points),
        seam_allowances=normalized_allowances,
    )


__all__ = ["apply_seam_allowances"]
