"""Explicit front/back image scale calibration from known garment measurements.

Canvas dimensions and image resizing are not physical scale references. Each
view must have known physical landmark-to-landmark distances before its pixel
geometry can be converted to a shared physical unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Literal

from ..garment_config.garment_types import GarmentView
from .reconstruction_types import GarmentReconstruction

LengthUnit = Literal["mm", "cm", "m", "in"]
CalibrationStatus = Literal["uncalibrated", "provisional", "calibrated"]


@dataclass(frozen=True)
class ViewScaleReference:
    """Known physical length between two detected landmarks in one view."""

    view: GarmentView
    start_landmark: str
    end_landmark: str
    physical_length: float
    unit: LengthUnit
    label: str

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


@dataclass(frozen=True)
class ViewScaleEstimate:
    """Pixels-per-millimetre estimate for one photograph."""

    view: GarmentView
    status: CalibrationStatus
    pixels_per_mm: float | None
    reference_count: int
    relative_spread: float | None
    reference_scales_px_per_mm: tuple[float, ...]
    issues: tuple[str, ...]


@dataclass(frozen=True)
class CoordinateCalibrationReport:
    """Independent physical-scale estimates for front and back views."""

    views: dict[GarmentView, ViewScaleEstimate]
    consistency_tolerance: float

    @property
    def is_calibrated(self) -> bool:
        return all(
            self.views[view].status == "calibrated"
            for view in ("front", "back")
        )

    def length_to_mm(self, view: GarmentView, length_px: float) -> float:
        """Convert a length only when that view has a validated scale estimate."""
        estimate = self.views[view]
        if estimate.status != "calibrated" or estimate.pixels_per_mm is None:
            raise ValueError(
                f"The {view} view is not calibrated: "
                f"{'; '.join(estimate.issues) or 'insufficient references'}"
            )
        if not isfinite(length_px) or length_px < 0:
            raise ValueError("Pixel length must be finite and non-negative.")
        return length_px / estimate.pixels_per_mm


class FrontBackCoordinateCalibrator:
    """Calibrate each photo independently using at least two physical references.

    A single known distance provides only a provisional scale. Two or more
    independent reference spans must agree within the configured tolerance
    before a view can be treated as physically calibrated.
    """

    _UNIT_TO_MM: dict[LengthUnit, float] = {
        "mm": 1.0,
        "cm": 10.0,
        "m": 1000.0,
        "in": 25.4,
    }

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
        """Estimate pixels/mm independently for front and back photographs."""
        estimates = {
            view: self._estimate_view(reconstruction, view, references)
            for view in ("front", "back")
        }
        return CoordinateCalibrationReport(
            views=estimates,
            consistency_tolerance=self.consistency_tolerance,
        )

    def _estimate_view(
        self,
        reconstruction: GarmentReconstruction,
        view: GarmentView,
        references: tuple[ViewScaleReference, ...],
    ) -> ViewScaleEstimate:
        geometry = reconstruction.views[view]
        view_references = tuple(ref for ref in references if ref.view == view)
        scales: list[float] = []
        issues: list[str] = []

        for reference in view_references:
            geometry_landmarks = geometry.geometry_landmarks
            start = geometry_landmarks.get(reference.start_landmark)
            end = geometry_landmarks.get(reference.end_landmark)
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

            pixel_distance = hypot(end[0] - start[0], end[1] - start[1])
            physical_mm = (
                reference.physical_length * self._UNIT_TO_MM[reference.unit]
            )
            if pixel_distance <= 1e-9:
                issues.append(
                    f"{reference.label}: detected landmark distance is zero."
                )
                continue
            scales.append(pixel_distance / physical_mm)

        if not scales:
            issues.append(
                f"No usable physical scale references were supplied for the {view} view."
            )
            return ViewScaleEstimate(
                view=view,
                status="uncalibrated",
                pixels_per_mm=None,
                reference_count=0,
                relative_spread=None,
                reference_scales_px_per_mm=(),
                issues=tuple(issues),
            )

        ordered_scales = sorted(scales)
        middle = len(ordered_scales) // 2
        if len(ordered_scales) % 2:
            median_scale = ordered_scales[middle]
        else:
            median_scale = (
                ordered_scales[middle - 1] + ordered_scales[middle]
            ) / 2

        spread = (
            (max(scales) - min(scales)) / median_scale
            if median_scale > 0
            else float("inf")
        )

        if len(scales) < 2:
            status: CalibrationStatus = "provisional"
            issues.append(
                "At least two independent known physical measurements are "
                "required to check scale consistency."
            )
        elif spread > self.consistency_tolerance:
            status = "provisional"
            issues.append(
                f"Reference scales disagree by {spread:.1%}; "
                f"the allowed spread is {self.consistency_tolerance:.1%}. "
                "Check landmark placement, garment measurements, and perspective."
            )
        else:
            status = "calibrated"

        return ViewScaleEstimate(
            view=view,
            status=status,
            pixels_per_mm=median_scale,
            reference_count=len(scales),
            relative_spread=spread,
            reference_scales_px_per_mm=tuple(scales),
            issues=tuple(issues),
        )


__all__ = [
    "ViewScaleReference",
    "ViewScaleEstimate",
    "CoordinateCalibrationReport",
    "FrontBackCoordinateCalibrator",
]
