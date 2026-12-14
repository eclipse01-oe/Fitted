"""Quality diagnostics for detector landmarks against garment silhouettes.

The assessor reports suspicious points but never moves or overwrites a detector
landmark. A nearest-contour point is a review candidate, not an automatic fix.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import cv2
import numpy as np

from .reconstruction_types import (
    GarmentViewReconstruction,
    Point2D,
)

LandmarkIssue = Literal[
    "low_confidence",
    "boundary_offset",
    "outside_silhouette",
    "missing_boundary_projection",
]


@dataclass(frozen=True)
class LandmarkQualityAssessment:
    """Detector landmark quality and optional silhouette correction candidate."""

    name: str
    point: Point2D
    confidence: float | None
    is_outer_boundary: bool
    is_construction_junction: bool
    nearest_boundary_point: Point2D | None
    boundary_distance_px: float | None
    signed_contour_distance_px: float | None
    issues: tuple[LandmarkIssue, ...]
    is_internal_landmark: bool = False

    @property
    def status(self) -> Literal["ok", "review"]:
        return "review" if self.issues else "ok"


@dataclass(frozen=True)
class LandmarkQualityReport:
    """Quality report for one photographed garment view."""

    view: str
    boundary_tolerance_px: float
    assessments: tuple[LandmarkQualityAssessment, ...]

    @property
    def review_assessments(self) -> tuple[LandmarkQualityAssessment, ...]:
        return tuple(item for item in self.assessments if item.status == "review")

    @property
    def review_count(self) -> int:
        return len(self.review_assessments)

    @property
    def issue_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for assessment in self.assessments:
            for issue in assessment.issues:
                counts[issue] = counts.get(issue, 0) + 1
        return counts


class LandmarkQualityAssessor:
    """Flag low-confidence detections and boundary landmarks far from the mask.

    Boundary tolerance scales with the garment bounding-box diagonal, but is
    clamped to a conservative pixel range. This prevents a large garment image
    from receiving an excessively permissive projection threshold.
    """

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.50,
        boundary_tolerance_ratio: float = 0.015,
        minimum_boundary_tolerance_px: float = 6.0,
        maximum_boundary_tolerance_px: float = 16.0,
        outside_tolerance_px: float = 2.0,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1.")
        if not isfinite(boundary_tolerance_ratio) or boundary_tolerance_ratio <= 0:
            raise ValueError("Boundary tolerance ratio must be positive and finite.")
        if (
            not isfinite(minimum_boundary_tolerance_px)
            or not isfinite(maximum_boundary_tolerance_px)
            or minimum_boundary_tolerance_px <= 0
            or maximum_boundary_tolerance_px < minimum_boundary_tolerance_px
        ):
            raise ValueError("Boundary tolerance pixel limits are invalid.")
        if not isfinite(outside_tolerance_px) or outside_tolerance_px < 0:
            raise ValueError("Outside tolerance must be finite and non-negative.")

        self.confidence_threshold = confidence_threshold
        self.boundary_tolerance_ratio = boundary_tolerance_ratio
        self.minimum_boundary_tolerance_px = minimum_boundary_tolerance_px
        self.maximum_boundary_tolerance_px = maximum_boundary_tolerance_px
        self.outside_tolerance_px = outside_tolerance_px

    def assess(
        self,
        geometry: GarmentViewReconstruction,
        *,
        outer_boundary_landmarks: tuple[str, ...],
        construction_junction_landmarks: tuple[str, ...] = (),
        internal_landmarks: tuple[str, ...] = (),
    ) -> LandmarkQualityReport:
        """Assess all mapped points without modifying any input coordinates."""
        boundary_names = set(outer_boundary_landmarks)
        junction_names = set(construction_junction_landmarks)
        internal_names = set(internal_landmarks)
        unknown_names = (boundary_names | junction_names | internal_names) - set(geometry.landmarks)
        if unknown_names:
            raise ValueError(
                f"Cannot assess landmarks absent from {geometry.view} view: "
                f"{sorted(unknown_names)}."
            )

        if boundary_names & junction_names:
            raise ValueError(
                "A landmark cannot be both an outer-boundary point and a "
                "construction junction."
            )
        if boundary_names & internal_names:
            raise ValueError(
                "A landmark cannot be both an outer-boundary point and an internal landmark."
            )
        if junction_names & internal_names:
            raise ValueError(
                "A construction junction cannot also be classified as an internal landmark."
            )

        tolerance = self._boundary_tolerance(geometry)
        assessments = tuple(
            self._assess_landmark(
                name=name,
                point=point,
                geometry=geometry,
                is_outer_boundary=name in boundary_names,
                is_construction_junction=name in junction_names,
                is_internal_landmark=name in internal_names,
                boundary_tolerance_px=tolerance,
            )
            for name, point in geometry.landmarks.items()
        )
        return LandmarkQualityReport(
            view=geometry.view,
            boundary_tolerance_px=tolerance,
            assessments=assessments,
        )

    def _boundary_tolerance(self, geometry: GarmentViewReconstruction) -> float:
        all_points = np.asarray(
            [point for contour in geometry.silhouette_contours for point in contour],
            dtype=np.float64,
        )
        dimensions = np.ptp(all_points, axis=0)
        diagonal = float(np.linalg.norm(dimensions))
        candidate = diagonal * self.boundary_tolerance_ratio
        return min(
            self.maximum_boundary_tolerance_px,
            max(self.minimum_boundary_tolerance_px, candidate),
        )

    def _assess_landmark(
        self,
        *,
        name: str,
        point: Point2D,
        geometry: GarmentViewReconstruction,
        is_outer_boundary: bool,
        is_construction_junction: bool,
        is_internal_landmark: bool,
        boundary_tolerance_px: float,
    ) -> LandmarkQualityAssessment:
        confidence = geometry.landmark_confidences.get(name)
        issues: list[LandmarkIssue] = []
        if confidence is not None and confidence < self.confidence_threshold:
            issues.append("low_confidence")

        projection = geometry.landmark_contour_projections.get(name)
        nearest_point: Point2D | None = None
        boundary_distance: float | None = None
        signed_distance: float | None = None

        if is_outer_boundary:
            if projection is None:
                issues.append("missing_boundary_projection")
            else:
                nearest_point = projection.point
                boundary_distance = projection.distance_px
                contour = np.asarray(
                    geometry.silhouette_contours[projection.contour_index],
                    dtype=np.float32,
                ).reshape(-1, 1, 2)
                signed_distance = float(
                    cv2.pointPolygonTest(
                        contour,
                        (float(point[0]), float(point[1])),
                        True,
                    )
                )
                if boundary_distance > boundary_tolerance_px:
                    issues.append("boundary_offset")
                if signed_distance < -self.outside_tolerance_px:
                    issues.append("outside_silhouette")

        return LandmarkQualityAssessment(
            name=name,
            point=point,
            confidence=confidence,
            is_outer_boundary=is_outer_boundary,
            is_construction_junction=is_construction_junction,
            nearest_boundary_point=nearest_point,
            boundary_distance_px=boundary_distance,
            signed_contour_distance_px=signed_distance,
            issues=tuple(dict.fromkeys(issues)),
            is_internal_landmark=is_internal_landmark,
        )


__all__ = [
    "LandmarkQualityAssessment",
    "LandmarkQualityReport",
    "LandmarkQualityAssessor",
]
