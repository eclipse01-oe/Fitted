"""Project named sewing/opening paths onto an ordered panel perimeter.

A pattern document has two different structures:
- outline is the authoritative closed panel perimeter used to create mesh faces;
- edges are separately named paths, intentionally directed for sewing.

This module inserts projected edge samples into the outline without assuming
that the edge list itself is a perimeter loop. It also reports the geometric
distance required to reconcile each guide with its panel boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Mapping, Sequence

Point2D = tuple[float, float]


class EdgeBoundaryProjectionError(ValueError):
    """A sewing or opening path cannot be represented on its owning outline."""


@dataclass(frozen=True)
class EdgeProjectionDiagnostic:
    edge_name: str
    max_distance_mm: float
    mean_distance_mm: float
    backtrack_fraction: float
    direction: str
    projected_length_mm: float


@dataclass(frozen=True)
class ProjectedPanelBoundary:
    outline: tuple[Point2D, ...]
    edge_points: dict[str, tuple[Point2D, ...]]
    diagnostics: dict[str, EdgeProjectionDiagnostic]


@dataclass(frozen=True)
class _Projection:
    segment_index: int
    segment_t: float
    point: Point2D
    distance: float
    arc_position: float


def _point(value: Sequence[float], label: str) -> Point2D:
    if len(value) < 2:
        raise ValueError(f"{label} must contain an x and y coordinate.")
    x, y = float(value[0]), float(value[1])
    if not isfinite(x) or not isfinite(y):
        raise ValueError(f"{label} contains a non-finite coordinate.")
    return x, y


def _clean_outline(values: Sequence[Sequence[float]]) -> list[Point2D]:
    points: list[Point2D] = []
    for index, value in enumerate(values):
        candidate = _point(value, f"outline point {index}")
        if not points or hypot(
            candidate[0] - points[-1][0],
            candidate[1] - points[-1][1],
        ) > 1e-7:
            points.append(candidate)
    if len(points) > 2 and hypot(
        points[0][0] - points[-1][0],
        points[0][1] - points[-1][1],
    ) <= 1e-7:
        points.pop()
    if len(points) < 3:
        raise ValueError("A panel outline requires at least three distinct points.")
    return points


def _outline_lengths(
    outline: Sequence[Point2D],
) -> tuple[list[float], float]:
    cumulative = [0.0]
    for index, start in enumerate(outline):
        end = outline[(index + 1) % len(outline)]
        segment_length = hypot(end[0] - start[0], end[1] - start[1])
        if segment_length <= 1e-9:
            raise ValueError("Panel outline contains a zero-length segment.")
        cumulative.append(cumulative[-1] + segment_length)
    return cumulative, cumulative[-1]


def _project_to_outline(
    point: Point2D,
    outline: Sequence[Point2D],
    cumulative: Sequence[float],
) -> _Projection:
    best: _Projection | None = None
    for index, start in enumerate(outline):
        end = outline[(index + 1) % len(outline)]
        dx, dy = end[0] - start[0], end[1] - start[1]
        length_squared = dx * dx + dy * dy
        factor = (
            0.0
            if length_squared <= 1e-12
            else max(0.0, min(1.0, (
                (point[0] - start[0]) * dx
                + (point[1] - start[1]) * dy
            ) / length_squared))
        )
        projected = (start[0] + factor * dx, start[1] + factor * dy)
        distance = hypot(point[0] - projected[0], point[1] - projected[1])
        segment_length = cumulative[index + 1] - cumulative[index]
        candidate = _Projection(
            segment_index=index,
            segment_t=factor,
            point=projected,
            distance=distance,
            arc_position=cumulative[index] + factor * segment_length,
        )
        if best is None or candidate.distance < best.distance:
            best = candidate
    if best is None:
        raise ValueError("Could not project a point onto the panel outline.")
    return best


def snap_edge_endpoints_to_outline(
    outline_values: Sequence[Sequence[float]],
    edge_values: Mapping[str, Sequence[Sequence[float]]],
    *,
    edge_names: Sequence[str],
    max_endpoint_distance_mm: float = 12.0,
) -> tuple[dict[str, tuple[Point2D, ...]], dict[str, list[dict[str, object]]]]:
    """Align named seam endpoints to the authoritative outline.

    Only explicitly selected edge endpoints are adjusted. Interior samples are
    untouched and remain subject to the normal, stricter projection tolerance.
    The small endpoint allowance handles junction localization differences
    between independent HRNet/trace and panel-outline construction.
    """
    if not isfinite(max_endpoint_distance_mm) or max_endpoint_distance_mm <= 0:
        raise ValueError("max_endpoint_distance_mm must be a positive finite number.")
    outline = _clean_outline(outline_values)
    cumulative, _ = _outline_lengths(outline)
    adjusted = {
        name: tuple(_point(point, f"edge '{name}' point {index}") for index, point in enumerate(path))
        for name, path in edge_values.items()
    }
    diagnostics: dict[str, list[dict[str, object]]] = {}
    for name in edge_names:
        if name not in adjusted:
            raise EdgeBoundaryProjectionError(f"Cannot snap missing edge '{name}'.")
        points = list(adjusted[name])
        if len(points) < 2:
            raise EdgeBoundaryProjectionError(f"Edge '{name}' requires at least two samples.")
        snaps: list[dict[str, object]] = []
        for endpoint_name, endpoint_index in (("start", 0), ("end", -1)):
            source = points[endpoint_index]
            projection = _project_to_outline(source, outline, cumulative)
            if projection.distance > max_endpoint_distance_mm:
                raise EdgeBoundaryProjectionError(
                    f"Edge '{name}' {endpoint_name} endpoint is "
                    f"{projection.distance:.2f} mm from its panel outline "
                    f"(endpoint snap limit {max_endpoint_distance_mm:.2f} mm)."
                )
            if projection.distance > 1e-7:
                points[endpoint_index] = projection.point
                snaps.append({
                    "endpoint": endpoint_name,
                    "distance_mm": projection.distance,
                    "source_point_mm": list(source),
                    "snapped_point_mm": list(projection.point),
                })
        adjusted[name] = tuple(points)
        if snaps:
            diagnostics[name] = snaps
    return adjusted, diagnostics


def _signed_arc_delta(previous: float, current: float, perimeter: float) -> float:
    return (current - previous + perimeter / 2.0) % perimeter - perimeter / 2.0


def _append_unique(
    points: list[Point2D],
    point: Point2D,
    tolerance: float = 0.01,
) -> None:
    if not points or hypot(
        points[-1][0] - point[0],
        points[-1][1] - point[1],
    ) > tolerance:
        points.append(point)


def project_edges_to_outline(
    outline_values: Sequence[Sequence[float]],
    edge_values: Mapping[str, Sequence[Sequence[float]]],
    *,
    max_distance_mm: float = 10.0,
    monotonic_tolerance_mm: float = 2.0,
    max_backtrack_fraction: float = 0.15,
) -> ProjectedPanelBoundary:
    """Insert all named edge samples into a closed outline and snap guides to it.

    The source outline determines mesh perimeter order. Sewing-edge order and
    direction are preserved independently, so matching paths can run in
    opposite directions without corrupting polygon closure.
    """
    if not isfinite(max_distance_mm) or max_distance_mm <= 0:
        raise ValueError("max_distance_mm must be a positive finite number.")
    if not isfinite(monotonic_tolerance_mm) or monotonic_tolerance_mm < 0:
        raise ValueError("monotonic_tolerance_mm must be finite and non-negative.")
    if not 0.0 <= max_backtrack_fraction < 0.5:
        raise ValueError("max_backtrack_fraction must be in [0, 0.5).")

    outline = _clean_outline(outline_values)
    cumulative, perimeter = _outline_lengths(outline)
    projected_edges: dict[str, tuple[Point2D, ...]] = {}
    diagnostics: dict[str, EdgeProjectionDiagnostic] = {}
    insertions: dict[int, list[tuple[float, Point2D]]] = {
        index: [] for index in range(len(outline))
    }

    for edge_name, raw_path in edge_values.items():
        if not edge_name:
            raise ValueError("Every edge path requires a non-empty name.")
        if len(raw_path) < 2:
            raise EdgeBoundaryProjectionError(
                f"Edge '{edge_name}' requires at least two samples."
            )
        source = [
            _point(value, f"edge '{edge_name}' point {index}")
            for index, value in enumerate(raw_path)
        ]
        projections = [
            _project_to_outline(point, outline, cumulative)
            for point in source
        ]
        distances = [item.distance for item in projections]
        maximum = max(distances)
        if maximum > max_distance_mm:
            raise EdgeBoundaryProjectionError(
                f"Edge '{edge_name}' is {maximum:.2f} mm away from its panel "
                f"outline (limit {max_distance_mm:.2f} mm)."
            )

        deltas = [
            _signed_arc_delta(
                projections[index - 1].arc_position,
                projections[index].arc_position,
                perimeter,
            )
            for index in range(1, len(projections))
        ]
        positive = sum(delta for delta in deltas if delta > monotonic_tolerance_mm)
        negative = -sum(delta for delta in deltas if delta < -monotonic_tolerance_mm)
        total_progress = positive + negative
        backtrack_fraction = (
            min(positive, negative) / total_progress
            if total_progress > 1e-9
            else 0.0
        )
        if backtrack_fraction > max_backtrack_fraction:
            raise EdgeBoundaryProjectionError(
                f"Edge '{edge_name}' doubles back along the panel perimeter "
                f"({backtrack_fraction:.1%} backtracking)."
            )
        direction = "forward" if positive >= negative else "reverse"
        projected = tuple(item.point for item in projections)
        projected_edges[edge_name] = projected
        diagnostics[edge_name] = EdgeProjectionDiagnostic(
            edge_name=edge_name,
            max_distance_mm=maximum,
            mean_distance_mm=sum(distances) / len(distances),
            backtrack_fraction=backtrack_fraction,
            direction=direction,
            projected_length_mm=sum(abs(delta) for delta in deltas),
        )

        for item in projections:
            insertions[item.segment_index].append((item.segment_t, item.point))

    expanded: list[Point2D] = []
    for segment_index, start in enumerate(outline):
        _append_unique(expanded, start)
        for factor, point in sorted(
            insertions[segment_index],
            key=lambda item: item[0],
        ):
            if 1e-7 < factor < 1.0 - 1e-7:
                _append_unique(expanded, point)

    if len(expanded) < 3:
        raise ValueError("Projected panel boundary is degenerate.")

    return ProjectedPanelBoundary(
        outline=tuple(expanded),
        edge_points=projected_edges,
        diagnostics=diagnostics,
    )


__all__ = [
    "EdgeBoundaryProjectionError",
    "EdgeProjectionDiagnostic",
    "ProjectedPanelBoundary",
    "project_edges_to_outline",
    "snap_edge_endpoints_to_outline",
]
