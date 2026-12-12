from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from typing import Any, Literal
from uuid import uuid4

from ..garment_config.garment_types import (
    GarmentProfile,
    GarmentView,
    ImageInput,
)
from .boundary_seg import GarmentBoundaryResult

MeasurementUnit = Literal["mm", "cm", "m", "in"]


@dataclass(frozen=True)
class GarmentImages:
    """The original front and back image inputs for one garment."""

    front: ImageInput
    back: ImageInput


@dataclass(frozen=True)
class GarmentInput:
    """User-provided data required to prepare a garment instance.

    `profile` is the reusable construction definition. `garmentiq_class`
    selects the GarmentIQ detector class used for both supplied views.
    """

    images: GarmentImages
    profile: GarmentProfile
    garmentiq_class: str
    measurements: dict[str, float] = field(default_factory=dict)
    measurement_unit: MeasurementUnit = "cm"

    def __post_init__(self) -> None:
        if self.garmentiq_class not in self.profile.garmentiq_classes:
            raise ValueError(
                f"GarmentIQ class '{self.garmentiq_class}' is not supported "
                f"by profile '{self.profile.name}'. Supported classes: "
                f"{self.profile.garmentiq_classes}."
            )

        if self.profile.mapping_status == "unsupported":
            raise ValueError(
                f"Profile '{self.profile.name}' is currently marked unsupported."
            )

        if self.measurement_unit not in ("mm", "cm", "m", "in"):
            raise ValueError(
                f"Unsupported measurement unit: {self.measurement_unit}"
            )

        for name, value in self.measurements.items():
            if not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(
                    f"Measurement '{name}' must be a finite number."
                )
            if value <= 0:
                raise ValueError(
                    f"Measurement '{name}' must be greater than zero."
                )


@dataclass
class GarmentPanelInstance:
    """Image-specific data extracted for one garment view."""

    view: GarmentView
    boundary: GarmentBoundaryResult
    landmark_detection: dict[str, Any]
    landmarks_in_boundary_space: tuple[dict[str, Any], ...]
    mapped_landmarks: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_panel_result(
        cls,
        result: dict[str, Any],
        expected_view: GarmentView,
    ) -> GarmentPanelInstance:
        """Convert the dictionary returned by `create_panel()` to a typed object."""

        result_view = result.get("view")
        if result_view != expected_view:
            raise ValueError(
                f"Expected a {expected_view} panel result, got {result_view!r}."
            )

        boundary = result.get("boundary")
        if not isinstance(boundary, GarmentBoundaryResult):
            raise TypeError(
                "The panel result does not contain a GarmentBoundaryResult."
            )

        detection = result.get("landmark_detection")
        if not isinstance(detection, dict):
            raise TypeError(
                "The panel result does not contain landmark detection data."
            )

        landmarks = result.get("landmarks_in_boundary_space")
        if not isinstance(landmarks, (tuple, list)):
            raise TypeError(
                "landmarks_in_boundary_space must be a tuple or list."
            )

        return cls(
            view=expected_view,
            boundary=boundary,
            landmark_detection=detection,
            landmarks_in_boundary_space=tuple(landmarks),
        )


@dataclass
class GarmentInstance:
    """A specific garment prepared using a reusable `GarmentProfile`.

    This is an in-memory application object. For persistence, serialize the
    profile by name and save image/array data as files in Storage rather than
    trying to insert NumPy arrays or the complete profile object into a row.
    """

    id: str
    profile: GarmentProfile
    garmentiq_class: str
    panels: dict[GarmentView, GarmentPanelInstance]
    measurements: dict[str, float] = field(default_factory=dict)
    measurement_unit: MeasurementUnit = "cm"
    local_image_paths: dict[GarmentView, str] = field(default_factory=dict)
    storage_image_paths: dict[GarmentView, str] = field(default_factory=dict)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    status: str = "prepared"

    def __post_init__(self) -> None:
        if self.garmentiq_class not in self.profile.garmentiq_classes:
            raise ValueError(
                f"GarmentIQ class '{self.garmentiq_class}' is not supported "
                f"by profile '{self.profile.name}'."
            )

        required_views = {"front", "back"}
        if set(self.panels) != required_views:
            raise ValueError(
                "A garment instance requires exactly one front and one back panel."
            )

        for view, panel in self.panels.items():
            if panel.view != view:
                raise ValueError(
                    f"Panel dictionary key '{view}' does not match "
                    f"panel.view '{panel.view}'."
                )

        if self.measurement_unit not in ("mm", "cm", "m", "in"):
            raise ValueError(
                f"Unsupported measurement unit: {self.measurement_unit}"
            )

    @classmethod
    def new_id(cls) -> str:
        """Generate a UUID for a newly prepared garment."""

        return str(uuid4())


__all__ = [
    "GarmentImages",
    "GarmentInput",
    "GarmentPanelInstance",
    "GarmentInstance",
]
