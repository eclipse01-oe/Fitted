from __future__ import annotations

from collections.abc import Mapping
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
class GarmentFaceInput:
    """One source image with its explicit garment face identity."""

    garment_face: GarmentView
    image: ImageInput

    def __post_init__(self) -> None:
        if self.garment_face not in ("front", "back"):
            raise ValueError("garment_face must be either 'front' or 'back'.")


@dataclass(frozen=True)
class GarmentImages:
    """The separately identified front and back source images."""

    front: GarmentFaceInput
    back: GarmentFaceInput

    def __post_init__(self) -> None:
        if self.front.garment_face != "front":
            raise ValueError("The front image input must have garment_face='front'.")
        if self.back.garment_face != "back":
            raise ValueError("The back image input must have garment_face='back'.")


@dataclass(frozen=True)
class GarmentInput:
    """User-provided data required to prepare a garment instance.

    `profile` is the reusable construction definition and contains
    the GarmentIQ detector class selected for both supplied views.
    """

    images: GarmentImages
    profile: GarmentProfile
    measurements: dict[str, float] = field(default_factory=dict)
    measurement_unit: MeasurementUnit = "cm"

    def __post_init__(self) -> None:
        if self.profile.garmentiq_class is None:
            raise ValueError(
                f"Profile '{self.profile.name}' has no supported GarmentIQ class."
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
        result: Mapping[str, Any],
        expected_view: GarmentView,
    ) -> GarmentPanelInstance:
        """Convert the dictionary returned by `create_panel()` to a typed object."""

        if not isinstance(result, Mapping):
            raise TypeError("Panel result must be a mapping.")

        result_face = result.get("garment_face")
        if result_face != expected_view:
            raise ValueError(
                f"Expected garment_face={expected_view!r}, got {result_face!r}."
            )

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
        if not isinstance(detection, Mapping):
            raise TypeError(
                "The panel result does not contain valid landmark detection data."
            )

        landmarks = result.get("landmarks_in_boundary_space")
        if not isinstance(landmarks, (tuple, list)):
            raise TypeError(
                "landmarks_in_boundary_space must be a tuple or list."
            )

        if not all(isinstance(landmark, Mapping) for landmark in landmarks):
            raise TypeError(
                "Each item in landmarks_in_boundary_space must be a mapping."
            )

        return cls(
            view=expected_view,
            boundary=boundary,
            landmark_detection=dict(detection),
            landmarks_in_boundary_space=tuple(
                dict(landmark) for landmark in landmarks
            ),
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
    panels: dict[GarmentView, GarmentPanelInstance]
    measurements: dict[str, float] = field(default_factory=dict)
    measurement_unit: MeasurementUnit = "cm"
    local_image_paths: dict[GarmentView, str] = field(default_factory=dict)
    storage_image_paths: dict[GarmentView, str] = field(default_factory=dict)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    status: str = "prepared"
    source_images: GarmentImages | None = None

    def __post_init__(self) -> None:
        if self.profile.garmentiq_class is None:
            raise ValueError(
                f"Profile '{self.profile.name}' has no supported GarmentIQ class."
            )

        if self.profile.mapping_status == "unsupported":
            raise ValueError(
                f"Profile '{self.profile.name}' is currently marked unsupported."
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

    @property
    def garmentiq_class(self) -> str:
        """Return the detector class configured by this garment's profile."""

        garmentiq_class = self.profile.garmentiq_class
        if garmentiq_class is None:
            raise ValueError(
                f"Profile '{self.profile.name}' has no supported GarmentIQ class."
            )
        return garmentiq_class

    @classmethod
    def new_id(cls) -> str:
        """Generate a UUID for a newly prepared garment."""

        return str(uuid4())


__all__ = [
    "GarmentImages",
    "GarmentFaceInput",
    "GarmentInput",
    "GarmentPanelInstance",
    "GarmentInstance",
]
