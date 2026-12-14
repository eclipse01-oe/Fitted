"""Resolve pattern construction edges against available image geometry.

The resolver separates measured image geometry, provisional landmark polylines,
and hidden construction curves that cannot yet be recovered from the evidence.
It never invents a curve from two endpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Literal

from ..garment_config.garment_types import (
    GarmentConstruction,
    PatternEdgeDefinition,
    SewingSeamDefinition,
)
from .armhole_annotations import ManualArmholeAnnotation
from .coordinate_calibration import CoordinateCalibrationReport
from .reconstruction_types import (
    GarmentReconstruction,
    GarmentViewReconstruction,
    Point2D,
    ReconstructedBoundarySegment,
)

EdgeResolutionStatus = Literal["resolved", "provisional", "unresolved"]
SeamComparisonStatus = Literal[
    "within_tolerance",
    "mismatch",
    "provisional",
    "scale_unverified",
    "unresolved",
]


@dataclass(frozen=True)
class ResolvedPatternEdge:
    """Image-space resolution result for one construction edge."""

    name: str
    piece_name: str
    source_view: str
    role: str
    geometry: str
    geometry_source: str
    status: EdgeResolutionStatus
    points: tuple[Point2D, ...] = ()
    anchor_points: tuple[Point2D, ...] = ()
    length_px: float | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.piece_name:
            raise ValueError("A resolved edge requires a name and owning piece.")
        if self.status == "resolved" and len(self.points) < 2:
            raise ValueError("A resolved edge requires at least two geometry points.")
        if self.status == "provisional" and len(self.points) < 2:
            raise ValueError("A provisional edge requires at least two anchor-path points.")
        if self.status == "unresolved" and self.points:
            raise ValueError("An unresolved edge cannot expose provisional points as geometry.")
        for point in (*self.points, *self.anchor_points):
            if len(point) != 2 or not all(isfinite(value) for value in point):
                raise ValueError(f"Edge '{self.name}' contains an invalid point.")
        if self.length_px is not None and (
            not isfinite(self.length_px) or self.length_px < 0
        ):
            raise ValueError("Edge length must be finite and non-negative.")
        if self.status == "unresolved" and self.length_px is not None:
            raise ValueError("An unresolved edge cannot have a geometry length.")


@dataclass(frozen=True)
class SewingSeamLengthCheck:
    """Length-compatibility assessment for a pair of sewing edges."""

    name: str
    seam_type: str
    edge_a: str
    edge_b: str
    length_a_px: float | None
    length_b_px: float | None
    difference_px: float | None
    relative_difference: float | None
    status: SeamComparisonStatus
    reason: str
    length_a_mm: float | None = None
    length_b_mm: float | None = None
    difference_mm: float | None = None


@dataclass(frozen=True)
class PatternEdgeGeometryReport:
    """Resolved pattern edges and sewing-edge compatibility checks."""

    edges: tuple[ResolvedPatternEdge, ...]
    seams: tuple[SewingSeamLengthCheck, ...]

    @property
    def edge_map(self) -> dict[str, ResolvedPatternEdge]:
        return {edge.name: edge for edge in self.edges}

    @property
    def unresolved_edge_names(self) -> tuple[str, ...]:
        return tuple(edge.name for edge in self.edges if edge.status == "unresolved")

    @property
    def provisional_edge_names(self) -> tuple[str, ...]:
        return tuple(edge.name for edge in self.edges if edge.status == "provisional")


class PatternEdgeGeometryReconstructor:
    """Resolve visible edges and report which construction curves remain unknown.

    Silhouette edges are assembled from validated outer-boundary segments.
    Landmark-path edges use ordered effective geometry anchors and are marked provisional
    when the profile requests a curve. Hidden construction curves remain
    unresolved until additional geometric evidence or an inference model
    supplies their shape.
    """

    def __init__(self, seam_length_tolerance: float = 0.05) -> None:
        if not isfinite(seam_length_tolerance) or not 0 <= seam_length_tolerance < 1:
            raise ValueError("Seam length tolerance must be between 0 and 1.")
        self.seam_length_tolerance = seam_length_tolerance

    def reconstruct(
        self,
        reconstruction: GarmentReconstruction,
        construction: GarmentConstruction,
        coordinate_calibration: CoordinateCalibrationReport | None = None,
        armhole_annotations: dict[str, ManualArmholeAnnotation] | None = None,
    ) -> PatternEdgeGeometryReport:
        """Resolve construction edges, using traced paths for annotated armholes."""
        annotations = armhole_annotations or {}
        armhole_seams = {
            seam.name: seam
            for seam in construction.seams
            if seam.seam_type == "armhole"
        }
        unknown_annotations = set(annotations) - set(armhole_seams)
        if unknown_annotations:
            raise ValueError(
                f"Annotations reference unknown armhole seams: {sorted(unknown_annotations)}."
            )

        annotated_edge_points: dict[str, tuple[Point2D, ...]] = {}
        edge_definitions = {edge.name: edge for edge in construction.edges}
        for seam_name, annotation in annotations.items():
            seam = armhole_seams[seam_name]
            edge_a = edge_definitions[seam.edge_a]
            edge_b = edge_definitions[seam.edge_b]
            if annotation.seam_name != seam_name:
                raise ValueError(
                    f"Armhole annotation key '{seam_name}' does not match "
                    f"its annotation seam name '{annotation.seam_name}'."
                )
            if annotation.view != edge_a.source_view or edge_a.source_view != edge_b.source_view:
                raise ValueError(
                    f"Armhole annotation '{seam_name}' does not match its edge view."
                )
            if (
                len(edge_a.landmark_path) != 2
                or edge_b.landmark_path != tuple(reversed(edge_a.landmark_path))
                or (annotation.start_landmark, annotation.end_landmark) != edge_a.landmark_path
            ):
                raise ValueError(
                    f"Armhole annotation '{seam_name}' does not match its ordered edge endpoints."
                )
            annotated_edge_points[edge_a.name] = annotation.points
            annotated_edge_points[edge_b.name] = tuple(reversed(annotation.points))

        resolved_edges = tuple(
            self.resolve_edge(
                edge,
                reconstruction.views[edge.source_view],
                manual_points=annotated_edge_points.get(edge.name),
            )
            for edge in construction.edges
        )
        edge_map = {edge.name: edge for edge in resolved_edges}
        seam_checks = tuple(
            self._compare_seam(seam, edge_map, coordinate_calibration)
            for seam in construction.seams
        )
        return PatternEdgeGeometryReport(edges=resolved_edges, seams=seam_checks)

    @classmethod
    def resolve_edge(
        cls,
        edge: PatternEdgeDefinition,
        geometry: GarmentViewReconstruction,
        *,
        manual_points: tuple[Point2D, ...] | None = None,
    ) -> ResolvedPatternEdge:
        """Resolve one edge without fabricating missing curves."""

        missing = tuple(
            name for name in edge.landmark_path
            if name not in geometry.landmarks
        )
        geometry_landmarks = geometry.geometry_landmarks
        anchors = tuple(
            geometry_landmarks[name]
            for name in edge.landmark_path
            if name in geometry_landmarks
        )
        if missing:
            return cls._unresolved(
                edge,
                anchors,
                f"Missing landmark(s): {', '.join(missing)}.",
            )

        if manual_points is not None:
            if edge.role not in {"armhole", "sleeve_cap"}:
                return cls._unresolved(
                    edge,
                    anchors,
                    "A manual armhole path was supplied for a non-armhole edge.",
                )
            if len(anchors) != 2:
                return cls._unresolved(
                    edge,
                    anchors,
                    "A manual armhole path requires both detected endpoint landmarks.",
                )
            start_distance = hypot(
                manual_points[0][0] - anchors[0][0],
                manual_points[0][1] - anchors[0][1],
            )
            end_distance = hypot(
                manual_points[-1][0] - anchors[-1][0],
                manual_points[-1][1] - anchors[-1][1],
            )
            if start_distance > 12.0 or end_distance > 12.0:
                return cls._unresolved(
                    edge,
                    anchors,
                    "The manual armhole path endpoints do not match the edge landmarks.",
                )
            points = (anchors[0], *manual_points[1:-1], anchors[-1])
            if len(points) < 3:
                return cls._unresolved(
                    edge,
                    anchors,
                    "The manual armhole path requires at least one intermediate point.",
                )
            return ResolvedPatternEdge(
                name=edge.name,
                piece_name=edge.piece_name,
                source_view=edge.source_view,
                role=edge.role,
                geometry=edge.geometry,
                geometry_source="manual_annotation",
                status="resolved",
                points=tuple(points),
                anchor_points=anchors,
                length_px=cls._polyline_length(tuple(points)),
                reason="Manually traced armhole path; the same path is reused for its mating sleeve-cap edge.",
            )

        if edge.geometry_source == "construction_inference":
            return cls._unresolved(
                edge,
                anchors,
                "The edge is hidden or internal. Its endpoints are known, "
                "but its curve requires additional construction evidence.",
            )

        if edge.geometry_source == "silhouette":
            points, reason = cls._trace_silhouette_path(
                edge.landmark_path,
                geometry.outer_boundary_segments,
            )
            if points is None:
                return cls._unresolved(edge, anchors, reason)
            return ResolvedPatternEdge(
                name=edge.name,
                piece_name=edge.piece_name,
                source_view=edge.source_view,
                role=edge.role,
                geometry=edge.geometry,
                geometry_source=edge.geometry_source,
                status="resolved",
                points=points,
                anchor_points=anchors,
                length_px=cls._polyline_length(points),
            )

        # A landmark path is a polyline through observed anchors. It is not
        # promoted to a smooth curve just because the profile labels it curve.
        status: EdgeResolutionStatus = (
            "provisional" if edge.geometry == "curve" else "resolved"
        )
        return ResolvedPatternEdge(
            name=edge.name,
            piece_name=edge.piece_name,
            source_view=edge.source_view,
            role=edge.role,
            geometry=edge.geometry,
            geometry_source=edge.geometry_source,
            status=status,
            points=anchors,
            anchor_points=anchors,
            length_px=cls._polyline_length(anchors),
            reason=(
                "Polyline through detected landmarks; curve fitting has not "
                "been performed."
                if status == "provisional"
                else None
            ),
        )

    @staticmethod
    def _unresolved(
        edge: PatternEdgeDefinition,
        anchor_points: tuple[Point2D, ...],
        reason: str,
    ) -> ResolvedPatternEdge:
        return ResolvedPatternEdge(
            name=edge.name,
            piece_name=edge.piece_name,
            source_view=edge.source_view,
            role=edge.role,
            geometry=edge.geometry,
            geometry_source=edge.geometry_source,
            status="unresolved",
            anchor_points=anchor_points,
            reason=reason,
        )

    @staticmethod
    def _trace_silhouette_path(
        landmark_path: tuple[str, ...],
        segments: tuple[ReconstructedBoundarySegment, ...],
    ) -> tuple[tuple[Point2D, ...] | None, str]:
        """Join matching outer-boundary segments in the requested edge direction."""
        points: list[Point2D] = []
        for start_name, end_name in zip(landmark_path, landmark_path[1:]):
            match: ReconstructedBoundarySegment | None = None
            reverse = False
            for segment in segments:
                if segment.geometry_source != "silhouette":
                    continue
                if (
                    segment.start_landmark == start_name
                    and segment.end_landmark == end_name
                ):
                    match = segment
                    break
                if (
                    segment.start_landmark == end_name
                    and segment.end_landmark == start_name
                ):
                    match = segment
                    reverse = True
                    break

            if match is None:
                return None, (
                    f"No validated outer-silhouette segment connects "
                    f"'{start_name}' to '{end_name}'."
                )

            segment_points = match.points[::-1] if reverse else match.points
            if points:
                if not _points_close(points[-1], segment_points[0]):
                    return None, (
                        f"Adjacent silhouette segments do not meet at "
                        f"landmark '{start_name}'."
                    )
                points.extend(segment_points[1:])
            else:
                points.extend(segment_points)

        if len(points) < 2:
            return None, "The silhouette path contains fewer than two points."
        return tuple(points), ""

    @staticmethod
    def _polyline_length(points: tuple[Point2D, ...]) -> float:
        return sum(
            hypot(end[0] - start[0], end[1] - start[1])
            for start, end in zip(points, points[1:])
        )

    def _compare_seam(
        self,
        seam: SewingSeamDefinition,
        edges: dict[str, ResolvedPatternEdge],
        coordinate_calibration: CoordinateCalibrationReport | None = None,
    ) -> SewingSeamLengthCheck:
        edge_a = edges[seam.edge_a]
        edge_b = edges[seam.edge_b]
        length_a = edge_a.length_px
        length_b = edge_b.length_px
        base = {
            "name": seam.name,
            "seam_type": seam.seam_type,
            "edge_a": seam.edge_a,
            "edge_b": seam.edge_b,
            "length_a_px": length_a,
            "length_b_px": length_b,
        }

        if length_a is None or length_b is None:
            return SewingSeamLengthCheck(
                **base,
                difference_px=None,
                relative_difference=None,
                status="unresolved",
                reason="At least one sewing edge has no reconstructed geometry.",
            )

        if edge_a.status == "provisional" or edge_b.status == "provisional":
            reason = "At least one edge is only a landmark polyline, not a fitted curve."
            if edge_a.source_view != edge_b.source_view:
                reason += (
                    " The edges also come from different photographs, so their "
                    "pixel scales are not calibrated."
                )
            return SewingSeamLengthCheck(
                **base,
                difference_px=None,
                relative_difference=None,
                status="provisional",
                reason=reason,
            )

        if edge_a.source_view != edge_b.source_view:
            if coordinate_calibration is None or not coordinate_calibration.is_calibrated:
                return SewingSeamLengthCheck(
                    **base,
                    difference_px=None,
                    relative_difference=None,
                    status="scale_unverified",
                    reason=(
                        "The edges come from different photographs. Both views "
                        "need validated physical scale references before their "
                        "lengths can be compared."
                    ),
                )
            length_a_mm = coordinate_calibration.length_to_mm(
                edge_a.source_view, length_a
            )
            length_b_mm = coordinate_calibration.length_to_mm(
                edge_b.source_view, length_b
            )
            difference_mm = abs(length_a_mm - length_b_mm)
            denominator = max(length_a_mm, length_b_mm, 1e-9)
            relative_difference = difference_mm / denominator
            return SewingSeamLengthCheck(
                **base,
                difference_px=None,
                relative_difference=relative_difference,
                status=(
                    "within_tolerance"
                    if relative_difference <= self.seam_length_tolerance
                    else "mismatch"
                ),
                reason=(
                    "Front/back edge lengths converted to millimetres using "
                    f"validated per-view scales; tolerance "
                    f"{self.seam_length_tolerance:.1%}."
                ),
                length_a_mm=length_a_mm,
                length_b_mm=length_b_mm,
                difference_mm=difference_mm,
            )

        if coordinate_calibration is not None:
            estimate = coordinate_calibration.views[edge_a.source_view]
            if estimate.status == "calibrated":
                length_a_mm = coordinate_calibration.length_to_mm(
                    edge_a.source_view, length_a
                )
                length_b_mm = coordinate_calibration.length_to_mm(
                    edge_b.source_view, length_b
                )
                difference_mm = abs(length_a_mm - length_b_mm)
                denominator = max(length_a_mm, length_b_mm, 1e-9)
                relative_difference = difference_mm / denominator
                return SewingSeamLengthCheck(
                    **base,
                    difference_px=None,
                    relative_difference=relative_difference,
                    status=(
                        "within_tolerance"
                        if relative_difference <= self.seam_length_tolerance
                        else "mismatch"
                    ),
                    reason=(
                        f"Edge lengths converted to millimetres using the "
                        f"validated {edge_a.source_view} view scale; tolerance "
                        f"{self.seam_length_tolerance:.1%}."
                    ),
                    length_a_mm=length_a_mm,
                    length_b_mm=length_b_mm,
                    difference_mm=difference_mm,
                )

        difference = abs(length_a - length_b)
        denominator = max(length_a, length_b, 1e-9)
        relative_difference = difference / denominator
        within_tolerance = relative_difference <= self.seam_length_tolerance
        return SewingSeamLengthCheck(
            **base,
            difference_px=difference,
            relative_difference=relative_difference,
            status="within_tolerance" if within_tolerance else "mismatch",
            reason=(
                f"Same-view pixel lengths compared with "
                f"{self.seam_length_tolerance:.1%} tolerance."
            ),
        )


def _points_close(
    first: Point2D,
    second: Point2D,
    tolerance: float = 1e-6,
) -> bool:
    return hypot(first[0] - second[0], first[1] - second[1]) <= tolerance


__all__ = [
    "ResolvedPatternEdge",
    "SewingSeamLengthCheck",
    "PatternEdgeGeometryReport",
    "PatternEdgeGeometryReconstructor",
]
