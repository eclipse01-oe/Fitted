"""Image-space data structures for unified garment reconstruction.

These objects retain the original front/back inputs and describe geometry in
processed-image pixel coordinates. Region tracks are landmark annotations;
they are not cropped images or reconstructed panel polygons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Literal, TypeAlias

from ..garment_config.garment_types import GarmentView

if TYPE_CHECKING:
    from ..garment_panel.garment_instance import GarmentImages

Point2D: TypeAlias = tuple[float, float]
GarmentRegionName: TypeAlias = Literal["body", "left_sleeve", "right_sleeve"]
BoundaryConnection: TypeAlias = Literal["line", "curve"]
BoundaryGeometrySource: TypeAlias = Literal["silhouette", "landmark_bridge"]
LandmarkCorrectionStatus: TypeAlias = Literal["accepted", "rejected"]


@dataclass(frozen=True)
class GarmentRegionTrack:
    """Landmark anchors associated with a region of the original garment view.

    A track deliberately does not claim to contain a closed region boundary.
    That boundary is reconstructed later from image evidence and construction
    rules, without splitting the source image into separate files.
    """

    name: GarmentRegionName
    anchor_names: tuple[str, ...]
    anchors: dict[str, Point2D]
    missing_anchors: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("A garment region track requires a name.")
        if len(self.anchor_names) != len(set(self.anchor_names)):
            raise ValueError(f"Region '{self.name}' contains duplicate anchor names.")
        if set(self.anchors) - set(self.anchor_names):
            raise ValueError(
                f"Region '{self.name}' contains anchors not declared in anchor_names."
            )
        if set(self.missing_anchors) - set(self.anchor_names):
            raise ValueError(
                f"Region '{self.name}' contains unknown missing anchor names."
            )
        if set(self.anchors) & set(self.missing_anchors):
            raise ValueError(
                f"Region '{self.name}' marks an anchor as both present and missing."
            )

        for point in self.anchors.values():
            _validate_point(point, f"Region '{self.name}'")


@dataclass(frozen=True)
class ContourProjection:
    """Nearest point on an outer silhouette contour to one image landmark.

    The distance is retained rather than hidden behind a forced snap: a large
    distance can indicate an interior landmark, a bad detection, or a mismatch
    between the landmark and the extracted silhouette.
    """

    contour_index: int
    segment_index: int
    point: Point2D
    distance_px: float

    def __post_init__(self) -> None:
        if self.contour_index < 0 or self.segment_index < 0:
            raise ValueError("Contour and segment indices cannot be negative.")
        _validate_point(self.point, "Contour projection")
        if not isfinite(self.distance_px) or self.distance_px < 0:
            raise ValueError("Contour projection distance must be finite and non-negative.")


@dataclass(frozen=True)
class ReconstructedBoundarySegment:
    """One ordered section of the external outline.

    Silhouette segments follow the extracted contour. Landmark bridges connect
    effective geometry landmark coordinates directly when the contour does
    not provide a trustworthy local path, for example around an occluded underarm.
    """

    start_landmark: str
    end_landmark: str
    connection: BoundaryConnection
    contour_index: int
    points: tuple[Point2D, ...]
    max_deviation_px: float
    geometry_source: BoundaryGeometrySource = "silhouette"

    def __post_init__(self) -> None:
        if (
            not self.start_landmark
            or not self.end_landmark
            or self.start_landmark == self.end_landmark
        ):
            raise ValueError("A boundary segment requires distinct endpoint landmarks.")
        if self.contour_index < 0 or len(self.points) < 2:
            raise ValueError("A boundary segment requires a valid contour and at least two points.")
        if self.geometry_source not in ("silhouette", "landmark_bridge"):
            raise ValueError(f"Unsupported boundary geometry source: {self.geometry_source!r}.")
        for point in self.points:
            _validate_point(point, "Reconstructed boundary segment")
        if not isfinite(self.max_deviation_px) or self.max_deviation_px < 0:
            raise ValueError("Boundary deviation must be finite and non-negative.")


FeaturePathSource = Literal["image_trace", "manual_trace", "synthetic_ground_truth", "synthetic_estimate"]


@dataclass(frozen=True)
class ObservedFeaturePath:
    """An explicitly traced internal garment feature in one source view.

    Points remain in processed-image pixel coordinates, matching the containing
    GarmentViewReconstruction. Synthetic ground-truth paths exist only for
    deterministic validation fixtures, not as photo evidence.
    """

    name: str
    points: tuple[Point2D, ...]
    source: FeaturePathSource
    confidence: float | None = None
    assumption: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("An observed feature path requires a name.")
        if len(self.points) < 2:
            raise ValueError(
                f"Observed feature path '{self.name}' requires at least two points."
            )
        if self.source not in (
            "image_trace", "manual_trace", "synthetic_ground_truth", "synthetic_estimate"
        ):
            raise ValueError(
                f"Unsupported observed feature path source: {self.source!r}."
            )
        if self.assumption is not None and (
            not isinstance(self.assumption, str) or not self.assumption.strip()
        ):
            raise ValueError(
                f"Assumption for feature path '{self.name}' must be a non-empty string."
            )
        if self.confidence is not None and (
            not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError(
                f"Confidence for feature path '{self.name}' must be between 0 and 1."
            )
        for point in self.points:
            _validate_point(point, f"Observed feature path '{self.name}'")


@dataclass(frozen=True)
class LandmarkCorrection:
    """A bounded contour candidate, separate from the original detector point.

    Accepted candidates may be used by downstream geometry. Rejected candidates
    remain diagnostic only. The original detector coordinate is never replaced.
    """

    original_point: Point2D
    candidate_point: Point2D
    distance_px: float
    maximum_distance_px: float
    status: LandmarkCorrectionStatus

    def __post_init__(self) -> None:
        _validate_point(self.original_point, "Landmark correction original point")
        _validate_point(self.candidate_point, "Landmark correction candidate point")
        if not isfinite(self.distance_px) or self.distance_px < 0:
            raise ValueError("Landmark correction distance must be finite and non-negative.")
        if not isfinite(self.maximum_distance_px) or self.maximum_distance_px <= 0:
            raise ValueError("Landmark correction limit must be positive and finite.")
        if self.status not in ("accepted", "rejected"):
            raise ValueError(f"Unsupported landmark correction status: {self.status!r}.")
        if self.status == "accepted" and self.distance_px > self.maximum_distance_px:
            raise ValueError("An accepted landmark correction must be within its distance limit.")
        if self.status == "rejected" and self.distance_px <= self.maximum_distance_px:
            raise ValueError("A rejected landmark correction must exceed its distance limit.")

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


@dataclass(frozen=True)
class GarmentViewReconstruction:
    """Silhouette and semantic landmark tracks for one original image view."""

    view: GarmentView
    silhouette_contours: tuple[tuple[Point2D, ...], ...]
    silhouette_hole_contours: tuple[tuple[Point2D, ...], ...]
    landmarks: dict[str, Point2D]
    regions: tuple[GarmentRegionTrack, ...]
    construction_junctions: dict[str, Point2D]
    landmark_contour_projections: dict[str, ContourProjection]
    original_shape: tuple[int, int]
    processed_shape: tuple[int, int]
    coordinate_scale: tuple[float, float]
    outer_boundary_segments: tuple[ReconstructedBoundarySegment, ...] = ()
    observed_feature_paths: tuple[ObservedFeaturePath, ...] = ()
    outer_boundary_missing_landmarks: tuple[str, ...] = ()
    landmark_confidences: dict[str, float] = field(default_factory=dict)
    landmark_corrections: dict[str, LandmarkCorrection] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.silhouette_contours:
            raise ValueError(f"The {self.view} view has no silhouette contours.")
        if any(len(contour) < 3 for contour in self.silhouette_contours):
            raise ValueError("Every silhouette contour must contain at least 3 points.")
        for contour in self.silhouette_contours:
            for point in contour:
                _validate_point(point, f"{self.view} silhouette")
        for contour in self.silhouette_hole_contours:
            if len(contour) < 3:
                raise ValueError("Every silhouette hole contour must contain at least 3 points.")
            for point in contour:
                _validate_point(point, f"{self.view} silhouette hole")
        for point in self.landmarks.values():
            _validate_point(point, f"{self.view} landmark")
        confidences = self.landmark_confidences
        if set(confidences) - set(self.landmarks):
            raise ValueError("Landmark confidences reference unknown landmarks.")
        for name, confidence in confidences.items():
            if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError(
                    f"Landmark confidence for '{name}' must be between 0 and 1."
                )
        object.__setattr__(self, "landmark_confidences", confidences)
        if set(self.construction_junctions) - set(self.landmarks):
            raise ValueError("Construction junctions reference unknown landmarks.")
        for point in self.construction_junctions.values():
            _validate_point(point, f"{self.view} construction junction")
        if set(self.landmark_contour_projections) - set(self.landmarks):
            raise ValueError("Contour projections reference unknown landmarks.")
        if set(self.landmark_corrections) - set(self.landmarks):
            raise ValueError("Landmark corrections reference unknown landmarks.")
        for name, correction in self.landmark_corrections.items():
            if correction.original_point != self.landmarks[name]:
                raise ValueError(
                    f"Landmark correction for '{name}' does not preserve its detector point."
                )
            projection = self.landmark_contour_projections.get(name)
            if projection is None or correction.candidate_point != projection.point:
                raise ValueError(
                    f"Landmark correction for '{name}' must use its retained contour candidate."
                )
        if len(self.outer_boundary_missing_landmarks) != len(set(self.outer_boundary_missing_landmarks)):
            raise ValueError("Missing outer-boundary landmarks must be unique.")
        feature_names = [path.name for path in self.observed_feature_paths]
        if len(feature_names) != len(set(feature_names)):
            raise ValueError("Observed feature path names must be unique per view.")

        for segment in self.outer_boundary_segments:
            if segment.start_landmark not in self.landmarks or segment.end_landmark not in self.landmarks:
                raise ValueError("Outer boundary segments must reference detected landmarks.")
            if segment.contour_index >= len(self.silhouette_contours):
                raise ValueError("Outer boundary segment references an unknown contour.")

        if len(self.original_shape) != 2 or len(self.processed_shape) != 2:
            raise ValueError("Image shapes must be (height, width) pairs.")
        if any(value <= 0 for value in (*self.original_shape, *self.processed_shape)):
            raise ValueError("Image dimensions must be positive.")
        if len(self.coordinate_scale) != 2 or any(
            not isfinite(value) or value <= 0 for value in self.coordinate_scale
        ):
            raise ValueError("Coordinate scale must contain two positive finite values.")


    @property
    def observed_feature_path_map(self) -> dict[str, ObservedFeaturePath]:
        return {path.name: path for path in self.observed_feature_paths}

    @property
    def geometry_landmarks(self) -> dict[str, Point2D]:
        """Return corrected anchors plus stable construction landmarks.

        GarmentIQ detects the two neckline/shoulder junctions. Their midpoint
        is the high-point-shoulder centre used by garment-length measurements;
        it is derived geometry, not another detector prediction.
        """
        points = dict(self.landmarks)
        points.update({
            name: correction.candidate_point
            for name, correction in self.landmark_corrections.items()
            if correction.accepted
        })
        if "collar_l" in points and "collar_r" in points:
            left = points["collar_l"]
            right = points["collar_r"]
            points["high_point_shoulder_center"] = (
                (left[0] + right[0]) / 2.0,
                (left[1] + right[1]) / 2.0,
            )
        return points


@dataclass(frozen=True)
class GarmentReconstruction:
    """Unified image-space reconstruction of one garment from its two views."""

    garment_id: str
    profile_name: str
    source_images: GarmentImages
    views: dict[GarmentView, GarmentViewReconstruction]
    coordinate_space: Literal["processed_image_pixels"] = "processed_image_pixels"

    def __post_init__(self) -> None:
        if not self.garment_id or not self.profile_name:
            raise ValueError("Garment reconstruction requires an ID and profile name.")
        if set(self.views) != {"front", "back"}:
            raise ValueError("A garment reconstruction requires front and back views.")
        for view, geometry in self.views.items():
            if geometry.view != view:
                raise ValueError(
                    f"View key '{view}' does not match geometry view '{geometry.view}'."
                )


def _validate_point(point: Point2D, label: str) -> None:
    if len(point) != 2 or not all(isfinite(value) for value in point):
        raise ValueError(f"{label} contains an invalid 2D point: {point}.")


def to_processed_feature_paths(
    feature_paths: tuple[ObservedFeaturePath, ...],
    coordinate_scale: tuple[float, float],
) -> tuple[ObservedFeaturePath, ...]:
    """Convert original-image feature traces into processed-image pixels."""
    scale_x, scale_y = coordinate_scale
    if (
        not isfinite(scale_x) or not isfinite(scale_y)
        or scale_x <= 0 or scale_y <= 0
    ):
        raise ValueError("Feature-path coordinate scales must be positive and finite.")

    return tuple(
        ObservedFeaturePath(
            name=feature.name,
            points=tuple(
                (point[0] / scale_x, point[1] / scale_y)
                for point in feature.points
            ),
            source=feature.source,
            confidence=feature.confidence,
            assumption=feature.assumption,
        )
        for feature in feature_paths
    )


__all__ = [
    "Point2D",
    "GarmentRegionName",
    "GarmentRegionTrack",
    "ContourProjection",
    "BoundaryConnection",
    "BoundaryGeometrySource",
    "ReconstructedBoundarySegment",
    "ObservedFeaturePath",
    "to_processed_feature_paths",
    "LandmarkCorrectionStatus",
    "LandmarkCorrection",
    "GarmentViewReconstruction",
    "GarmentReconstruction",
]
