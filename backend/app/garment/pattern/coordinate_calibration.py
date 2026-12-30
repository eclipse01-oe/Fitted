"""Two-axis affine calibration from known garment measurements.

Worn product images can be foreshortened differently across width and length,
so one uniform pixels-per-millimetre value is not appropriate for every view.
This module fits a 2D image-to-pattern affine transform from horizontal and
vertical physical references.

Two references define an affine transform; they do not independently validate
it. Repeated references on each axis are required for that stronger claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from typing import Literal

from ..garment_config.garment_types import GarmentView
from .reconstruction_types import GarmentReconstruction

LengthUnit = Literal["mm", "cm", "m", "in"]
PhysicalAxis = Literal["horizontal", "vertical"]
CalibrationStatus = Literal[
    "uncalibrated", "provisional", "affine_estimated", "calibrated", "measurement_normalized"
]
Matrix2x2 = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class ViewScaleReference:
    """Known physical distance between two detected landmarks in one view."""

    view: GarmentView
    start_landmark: str
    end_landmark: str
    physical_length: float
    unit: LengthUnit
    label: str
    physical_axis: PhysicalAxis | None = None
    physical_direction: int = 1

    def __post_init__(self) -> None:
        if self.view not in ("front", "back"):
            raise ValueError("Scale reference view must be front or back.")
        if (
            not self.start_landmark
            or not self.end_landmark
            or self.start_landmark == self.end_landmark
        ):
            raise ValueError("Scale reference requires two distinct landmarks.")
        if not isfinite(self.physical_length) or self.physical_length <= 0:
            raise ValueError("Reference physical length must be positive and finite.")
        if self.unit not in ("mm", "cm", "m", "in"):
            raise ValueError(f"Unsupported scale reference unit: {self.unit!r}.")
        if not self.label:
            raise ValueError("Scale reference requires a descriptive label.")
        if self.physical_axis not in (None, "horizontal", "vertical"):
            raise ValueError(
                "physical_axis must be 'horizontal', 'vertical', or omitted."
            )
        if self.physical_direction not in (-1, 1):
            raise ValueError("physical_direction must be either -1 or 1.")


@dataclass(frozen=True)
class ViewScaleEstimate:
    """An image-to-pattern transform and its validation status for one view."""

    view: GarmentView
    status: CalibrationStatus
    pixels_per_mm: float | None
    reference_count: int
    relative_spread: float | None
    reference_scales_px_per_mm: tuple[float, ...]
    issues: tuple[str, ...]
    pixel_to_mm_matrix: Matrix2x2 | None = None
    horizontal_pixels_per_mm: float | None = None
    vertical_pixels_per_mm: float | None = None
    horizontal_reference_count: int = 0
    vertical_reference_count: int = 0

    @property
    def has_transform(self) -> bool:
        return self.pixel_to_mm_matrix is not None


@dataclass(frozen=True)
class CoordinateCalibrationReport:
    """Independent image-to-pattern transforms for front and back views."""

    views: dict[GarmentView, ViewScaleEstimate]
    consistency_tolerance: float

    @property
    def has_transform(self) -> bool:
        return all(self.views[view].has_transform for view in ("front", "back"))

    @property
    def is_calibrated(self) -> bool:
        """True only when repeated references independently validate both axes."""
        return all(
            self.views[view].status == "calibrated"
            for view in ("front", "back")
        )

    def vector_to_mm(
        self,
        view: GarmentView,
        vector_px: tuple[float, float],
    ) -> tuple[float, float]:
        """Transform an image-space vector into pattern-space millimetres."""
        matrix = self.views[view].pixel_to_mm_matrix
        if matrix is None:
            estimate = self.views[view]
            raise ValueError(
                f"The {view} view has no usable two-axis transform: "
                f"{'; '.join(estimate.issues) or 'missing horizontal/vertical references'}"
            )
        dx, dy = vector_px
        if not isfinite(dx) or not isfinite(dy):
            raise ValueError("Image vector coordinates must be finite.")
        return (
            matrix[0][0] * dx + matrix[0][1] * dy,
            matrix[1][0] * dx + matrix[1][1] * dy,
        )

    def point_to_mm(
        self,
        view: GarmentView,
        point_px: tuple[float, float],
        origin_px: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float]:
        """Transform a point relative to an image-space origin into millimetres."""
        return self.vector_to_mm(
            view,
            (point_px[0] - origin_px[0], point_px[1] - origin_px[1]),
        )

    def length_to_mm(self, view: GarmentView, length_px: float) -> float:
        """Legacy isotropic approximation; use vector_to_mm for directional spans."""
        estimate = self.views[view]
        if estimate.pixels_per_mm is None:
            raise ValueError(
                f"The {view} view has no usable physical scale: "
                f"{'; '.join(estimate.issues) or 'insufficient references'}"
            )
        if not isfinite(length_px) or length_px < 0:
            raise ValueError("Pixel length must be finite and non-negative.")
        return length_px / estimate.pixels_per_mm


class FrontBackCoordinateCalibrator:
    """Fit an affine pixel-to-millimetre transform independently per view.

    At least one horizontal and one vertical reference are required. Repeated
    references on the same axis are compared using the configured tolerance.
    One reference per axis produces affine_estimated, not independently
    validated physical calibration.
    """

    _UNIT_TO_MM: dict[LengthUnit, float] = {
        "mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4
    }
    _MIN_AXIS_CROSS_PRODUCT = 0.25

    def __init__(self, consistency_tolerance: float = 0.05) -> None:
        if (
            not isfinite(consistency_tolerance)
            or not 0 < consistency_tolerance < 1
        ):
            raise ValueError("Consistency tolerance must be between 0 and 1.")
        self.consistency_tolerance = consistency_tolerance

    def calibrate(
        self,
        reconstruction: GarmentReconstruction,
        references: tuple[ViewScaleReference, ...],
    ) -> CoordinateCalibrationReport:
        estimates = {
            view: self._estimate_view(reconstruction, view, references)
            for view in ("front", "back")
        }
        return CoordinateCalibrationReport(estimates, self.consistency_tolerance)

    def _estimate_view(
        self,
        reconstruction: GarmentReconstruction,
        view: GarmentView,
        references: tuple[ViewScaleReference, ...],
    ) -> ViewScaleEstimate:
        landmarks = reconstruction.views[view].geometry_landmarks
        grouped: dict[str, list[tuple[float, float, float]]] = {
            "horizontal": [], "vertical": []
        }
        issues: list[str] = []
        scales: list[float] = []
        valid_count = 0

        for reference in (item for item in references if item.view == view):
            start = landmarks.get(reference.start_landmark)
            end = landmarks.get(reference.end_landmark)
            if start is None or end is None:
                missing = [
                    name for name, point in (
                        (reference.start_landmark, start),
                        (reference.end_landmark, end),
                    ) if point is None
                ]
                issues.append(
                    f"{reference.label}: missing landmark(s) {', '.join(missing)}."
                )
                continue

            dx, dy = end[0] - start[0], end[1] - start[1]
            if hypot(dx, dy) <= 1e-9:
                issues.append(f"{reference.label}: detected landmark distance is zero.")
                continue

            axis = reference.physical_axis or (
                "horizontal" if abs(dx) >= abs(dy) else "vertical"
            )
            physical_mm = (
                reference.physical_length * self._UNIT_TO_MM[reference.unit]
            )
            direction = float(reference.physical_direction)
            basis_x = direction * dx / physical_mm
            basis_y = direction * dy / physical_mm
            axis_scale = hypot(basis_x, basis_y)
            grouped[axis].append((basis_x, basis_y, axis_scale))
            scales.append(axis_scale)
            valid_count += 1

        horizontal, vertical = grouped["horizontal"], grouped["vertical"]
        if not horizontal or not vertical:
            missing = [axis for axis, items in grouped.items() if not items]
            issues.append(
                "A two-axis affine transform requires at least one horizontal "
                "and one vertical physical reference; missing " + " and ".join(missing) + "."
            )
            return ViewScaleEstimate(
                view=view,
                status="provisional" if valid_count else "uncalibrated",
                pixels_per_mm=scales[0] if scales else None,
                reference_count=valid_count,
                relative_spread=None,
                reference_scales_px_per_mm=tuple(scales),
                issues=tuple(issues),
                horizontal_reference_count=len(horizontal),
                vertical_reference_count=len(vertical),
            )

        h_basis, h_spread, h_issue = self._representative_axis_basis(
            horizontal, "horizontal"
        )
        v_basis, v_spread, v_issue = self._representative_axis_basis(
            vertical, "vertical"
        )
        for issue in (h_issue, v_issue):
            if issue:
                issues.append(issue)
        spreads = [item for item in (h_spread, v_spread) if item is not None]
        spread = max(spreads) if spreads else None
        h_scale, v_scale = hypot(*h_basis), hypot(*v_basis)

        if h_issue or v_issue:
            return ViewScaleEstimate(
                view, "provisional", None, valid_count, spread,
                tuple(scales), tuple(issues),
                horizontal_pixels_per_mm=h_scale or None,
                vertical_pixels_per_mm=v_scale or None,
                horizontal_reference_count=len(horizontal),
                vertical_reference_count=len(vertical),
            )

        determinant = h_basis[0] * v_basis[1] - v_basis[0] * h_basis[1]
        cross = (
            abs(determinant) / (h_scale * v_scale)
            if h_scale > 0 and v_scale > 0 else 0.0
        )
        if cross < self._MIN_AXIS_CROSS_PRODUCT:
            issues.append(
                "Horizontal and vertical reference directions are too close "
                "to parallel to define a stable affine transform."
            )
            return ViewScaleEstimate(
                view, "provisional", None, valid_count, spread,
                tuple(scales), tuple(issues),
                horizontal_pixels_per_mm=h_scale or None,
                vertical_pixels_per_mm=v_scale or None,
                horizontal_reference_count=len(horizontal),
                vertical_reference_count=len(vertical),
            )

        if any(
            item is not None and item > self.consistency_tolerance
            for item in (h_spread, v_spread)
        ):
            issues.append(
                "Repeated references on the same physical axis disagree by "
                f"more than the allowed {self.consistency_tolerance:.1%}."
            )
            return ViewScaleEstimate(
                view, "provisional", None, valid_count, spread,
                tuple(scales), tuple(issues),
                horizontal_pixels_per_mm=h_scale,
                vertical_pixels_per_mm=v_scale,
                horizontal_reference_count=len(horizontal),
                vertical_reference_count=len(vertical),
            )

        matrix: Matrix2x2 = (
            (v_basis[1] / determinant, -v_basis[0] / determinant),
            (-h_basis[1] / determinant, h_basis[0] / determinant),
        )
        validated = len(horizontal) >= 2 and len(vertical) >= 2
        status: CalibrationStatus = "calibrated" if validated else "affine_estimated"
        if not validated:
            issues.append(
                "The two-axis affine transform fits the supplied references but "
                "is not independently validated. Provide at least two consistent "
                "measurements per physical axis to verify both scales."
            )

        return ViewScaleEstimate(
            view=view,
            status=status,
            pixels_per_mm=sqrt(h_scale * v_scale),
            reference_count=valid_count,
            relative_spread=spread,
            reference_scales_px_per_mm=tuple(scales),
            issues=tuple(issues),
            pixel_to_mm_matrix=matrix,
            horizontal_pixels_per_mm=h_scale,
            vertical_pixels_per_mm=v_scale,
            horizontal_reference_count=len(horizontal),
            vertical_reference_count=len(vertical),
        )

    def _representative_axis_basis(
        self,
        references: list[tuple[float, float, float]],
        axis: PhysicalAxis,
    ) -> tuple[tuple[float, float], float | None, str | None]:
        """Average repeated same-axis pixel/mm vectors and check agreement."""
        values = [item[2] for item in references]
        ordered = sorted(values)
        middle = len(ordered) // 2
        median_scale = (
            ordered[middle] if len(ordered) % 2
            else (ordered[middle - 1] + ordered[middle]) / 2.0
        )
        spread = (
            (max(values) - min(values)) / median_scale
            if median_scale > 0 else float("inf")
        )
        first = references[0]
        first_direction = (first[0] / first[2], first[1] / first[2])
        for item in references[1:]:
            direction = (item[0] / item[2], item[1] / item[2])
            dot = first_direction[0] * direction[0] + first_direction[1] * direction[1]
            cross = abs(
                first_direction[0] * direction[1]
                - first_direction[1] * direction[0]
            )
            if dot <= 0 or cross >= self._MIN_AXIS_CROSS_PRODUCT:
                return (
                    (0.0, 0.0), spread,
                    f"Repeated {axis} reference vectors do not share a consistent direction.",
                )
        mean_x = sum(item[0] for item in references) / len(references)
        mean_y = sum(item[1] for item in references) / len(references)
        return (mean_x, mean_y), spread if len(values) > 1 else None, None


__all__ = [
    "ViewScaleReference",
    "ViewScaleEstimate",
    "CoordinateCalibrationReport",
    "FrontBackCoordinateCalibrator",
]
