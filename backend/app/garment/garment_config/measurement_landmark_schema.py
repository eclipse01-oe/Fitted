"""Measurement-to-landmark relationships used by garment normalization.

This module is the bridge between user-supplied measurement groups and the
FITTED semantic landmark vocabulary. It contains declarative mappings only;
constraint construction and mesh deformation belong in garment.utils.

Mappings are profile-specific. A measurement is never silently treated as a
constraint when its required semantic landmarks are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .garment_types import GarmentProfile, GarmentView


MeasurementGroup = Literal["body", "finished_garment", "pattern", "back_view"]
MeasurementGeometry = Literal["straight_line", "polyline"]
MappingStatus = Literal["mapped", "derived", "reference_only", "unsupported"]
AnchorKind = Literal["landmark", "midpoint"]


@dataclass(frozen=True)
class MeasurementAnchor:
    """A measurement endpoint represented by one landmark or a midpoint."""

    kind: AnchorKind
    landmarks: tuple[str, ...]

    def __post_init__(self) -> None:
        expected = 1 if self.kind == "landmark" else 2
        if len(self.landmarks) != expected:
            raise ValueError(
                f"{self.kind} anchor requires {expected} landmark(s); "
                f"received {len(self.landmarks)}."
            )
        if any(not name for name in self.landmarks):
            raise ValueError("Measurement anchor landmark names must not be empty.")
        if len(set(self.landmarks)) != len(self.landmarks):
            raise ValueError("Measurement anchor landmarks must be unique.")


@dataclass(frozen=True)
class MeasurementLandmarkMapping:
    """Maps one supplied measurement to a geometric constraint on one view.

    A mapping may be:
    - mapped: creates a direct geometric constraint.
    - derived: its value is calculated from another supplied measurement.
    - reference_only: retained as context but does not constrain a flat view.
    - unsupported: deliberately blocked until the required geometry exists.
    """

    measurement_name: str
    measurement_group: MeasurementGroup
    view: GarmentView | None
    status: MappingStatus
    geometry: MeasurementGeometry | None = None
    start: MeasurementAnchor | None = None
    end: MeasurementAnchor | None = None
    path_landmarks: tuple[str, ...] = ()
    derived_from: str | None = None
    multiplier: float | None = None
    required: bool = False
    weight: float = 1.0
    tolerance_mm: float = 3.0
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.measurement_name:
            raise ValueError("A measurement mapping requires a measurement name.")
        if self.weight <= 0:
            raise ValueError("Constraint weight must be greater than zero.")
        if self.tolerance_mm < 0:
            raise ValueError("Measurement tolerance cannot be negative.")

        if self.status == "mapped":
            if self.view is None or self.geometry is None:
                raise ValueError("Mapped constraints require a view and geometry.")
            if self.start is None or self.end is None:
                raise ValueError("Mapped constraints require start and end anchors.")
            if self.derived_from is not None or self.multiplier is not None:
                raise ValueError("Direct mappings cannot define derived values.")
            if self.geometry == "polyline" and len(self.path_landmarks) < 2:
                raise ValueError("Polyline constraints require at least two path landmarks.")
            if self.geometry == "straight_line" and self.path_landmarks:
                raise ValueError("Straight-line constraints cannot define a path.")
        elif self.status == "derived":
            if not self.derived_from or self.multiplier is None:
                raise ValueError("Derived measurements require a source and multiplier.")
            if self.view is not None or self.start is not None or self.end is not None:
                raise ValueError("Derived measurements do not define image geometry.")
        else:
            if self.geometry is not None or self.start is not None or self.end is not None:
                raise ValueError(
                    "Reference-only and unsupported measurements cannot define constraints."
                )
            if not self.reason:
                raise ValueError(
                    f"{self.status} measurement mappings require an explanatory reason."
                )


@dataclass(frozen=True)
class MeasurementLandmarkSchema:
    """All supplied-measurement relationships for one garment profile."""

    profile_name: str
    mappings: tuple[MeasurementLandmarkMapping, ...]

    def __post_init__(self) -> None:
        if not self.profile_name:
            raise ValueError("Measurement schema requires a profile name.")
        # A supplied measurement may intentionally generate multiple
        # geometric constraints on the same view (e.g. left and right sleeves).
        # Treat the landmark relationship as part of the mapping identity.
        keys = [
            (
                mapping.measurement_group,
                mapping.measurement_name,
                mapping.view,
                mapping.geometry,
                mapping.start,
                mapping.end,
                mapping.path_landmarks,
                mapping.status,
            )
            for mapping in self.mappings
        ]
        if len(keys) != len(set(keys)):
            raise ValueError(
                f"Measurement schema '{self.profile_name}' contains duplicate mappings."
            )

    def validate_against_profile(self, profile: GarmentProfile) -> tuple[str, ...]:
        """Return configuration errors without silently dropping bad mappings."""
        errors: list[str] = []
        if profile.name != self.profile_name:
            errors.append(
                f"Schema profile '{self.profile_name}' does not match "
                f"garment profile '{profile.name}'."
            )

        panel_landmarks = {
            panel.view: set(panel.landmark_names)
            for panel in profile.panels
        }
        for mapping in self.mappings:
            if mapping.status != "mapped":
                continue
            available = panel_landmarks.get(mapping.view, set())
            anchors = (*mapping.start.landmarks, *mapping.end.landmarks)
            missing = sorted(set(anchors) - available)
            if missing:
                errors.append(
                    f"{mapping.measurement_group}.{mapping.measurement_name} "
                    f"({mapping.view}) references landmarks absent from profile: "
                    f"{missing}."
                )
            if mapping.geometry == "polyline":
                missing_path = sorted(set(mapping.path_landmarks) - available)
                if missing_path:
                    errors.append(
                        f"{mapping.measurement_group}.{mapping.measurement_name} "
                        f"({mapping.view}) path references landmarks absent from "
                        f"profile: {missing_path}."
                    )
        return tuple(errors)

    def for_measurement(
        self,
        measurement_name: str,
        *,
        group: MeasurementGroup | None = None,
    ) -> tuple[MeasurementLandmarkMapping, ...]:
        return tuple(
            mapping
            for mapping in self.mappings
            if mapping.measurement_name == measurement_name
            and (group is None or mapping.measurement_group == group)
        )


def _point(name: str) -> MeasurementAnchor:
    return MeasurementAnchor("landmark", (name,))


def _midpoint(left: str, right: str) -> MeasurementAnchor:
    return MeasurementAnchor("midpoint", (left, right))



SHORT_SLEEVE_SHIRT_MEASUREMENT_SCHEMA = MeasurementLandmarkSchema(
    profile_name="short_sleeve_shirt",
    mappings=(
        # Flat chest width: independent front/back observations of the same
        # finished-garment dimension. A synthetic back is mirrored only after
        # front normalization and must not be treated as a second observation.
        MeasurementLandmarkMapping(
            "flat_chest_width", "finished_garment", "front", "mapped",
            "straight_line", _point("armpit_l"), _point("armpit_r"),
            required=True, weight=3.0,
        ),
        MeasurementLandmarkMapping(
            "flat_chest_width", "finished_garment", "back", "mapped",
            "straight_line", _point("armpit_l"), _point("armpit_r"),
            required=False, weight=2.0,
            reason="Apply only when a real back image is supplied.",
        ),
        # Shoulder width is a geometric constraint, not an independent
        # horizontal image-resize factor.
        MeasurementLandmarkMapping(
            "shoulder_width", "finished_garment", "front", "mapped",
            "straight_line", _point("shoulder_l"), _point("shoulder_r"),
            required=True, weight=2.0,
        ),
        MeasurementLandmarkMapping(
            "shoulder_width", "finished_garment", "back", "mapped",
            "straight_line", _point("shoulder_l"), _point("shoulder_r"),
            required=False, weight=2.0,
            reason="Apply only when a real back image is supplied.",
        ),
        # Optional measured upper-chest width. Its reference line is explicitly
        # defined halfway along each shoulder-to-underarm transition. When the
        # user has not supplied it, measurement_constraints.py creates a clearly
        # reported geometric interpolation between shoulder and chest widths.
        # A synthetic back is never treated as an independent observation.
        MeasurementLandmarkMapping(
            "upper_chest_width", "finished_garment", "front", "mapped",
            "straight_line",
            _midpoint("shoulder_l", "armpit_l"),
            _midpoint("shoulder_r", "armpit_r"),
            required=False, weight=1.5, tolerance_mm=4.0,
            reason="Optional flat width between the shoulder/underarm midpoints.",
        ),
        MeasurementLandmarkMapping(
            "upper_chest_width", "finished_garment", "back", "mapped",
            "straight_line",
            _midpoint("shoulder_l", "armpit_l"),
            _midpoint("shoulder_r", "armpit_r"),
            required=False, weight=1.5, tolerance_mm=4.0,
            reason="Apply only when a real back image is supplied.",
        ),
        # Sleeve length is the straight shoulder-to-cuff-centre chord.
        # Cuff centres are derived from the detected inner/outer cuff corners.
        MeasurementLandmarkMapping(
            "sleeve_length", "finished_garment", "front", "mapped",
            "straight_line", _point("shoulder_l"), _point("cuff_l_center"),
            required=True, weight=1.5, tolerance_mm=3.0,
        ),
        MeasurementLandmarkMapping(
            "sleeve_length", "finished_garment", "front", "mapped",
            "straight_line", _point("shoulder_r"), _point("cuff_r_center"),
            required=True, weight=1.5, tolerance_mm=3.0,
        ),
        MeasurementLandmarkMapping(
            "sleeve_length", "finished_garment", "back", "mapped",
            "straight_line", _point("shoulder_l"), _point("cuff_l_center"),
            required=False, weight=1.5, tolerance_mm=3.0,
            reason="Apply to a real back image; synthetic backs are excluded.",
        ),
        MeasurementLandmarkMapping(
            "sleeve_length", "finished_garment", "back", "mapped",
            "straight_line", _point("shoulder_r"), _point("cuff_r_center"),
            required=False, weight=1.5, tolerance_mm=3.0,
            reason="Apply to a real back image; synthetic backs are excluded.",
        ),
        # Body length follows the declared high-point shoulder centre to hem-centre path.
        MeasurementLandmarkMapping(
            "body_length", "finished_garment", "front", "mapped",
            "straight_line", _point("high_point_shoulder_center"), _point("hem_center"),
            required=True, weight=2.5, tolerance_mm=4.0,
        ),
        MeasurementLandmarkMapping(
            "body_length", "finished_garment", "back", "mapped",
            "straight_line", _point("high_point_shoulder_center"), _point("hem_center"),
            required=False, weight=2.5, tolerance_mm=4.0,
            reason="Apply independently when a real back image is supplied.",
        ),
        # Sleeve widths are independent regional constraints. They remain
        # optional so an image-derived silhouette is retained when the user
        # has not supplied a physical measurement.
        MeasurementLandmarkMapping(
            "upper_sleeve_width", "finished_garment", "front", "mapped",
            "straight_line", _point("sleeve_l_outer_edge_mid"), _point("sleeve_l_inner_edge"),
            required=False, weight=1.25, tolerance_mm=4.0,
        ),
        MeasurementLandmarkMapping(
            "upper_sleeve_width", "finished_garment", "front", "mapped",
            "straight_line", _point("sleeve_r_inner_edge"), _point("sleeve_r_outer_edge_mid"),
            required=False, weight=1.25, tolerance_mm=4.0,
        ),
        MeasurementLandmarkMapping(
            "sleeve_opening_width", "finished_garment", "front", "mapped",
            "straight_line", _point("cuff_l"), _point("cuff_l_inner"),
            required=False, weight=1.5, tolerance_mm=3.0,
        ),
        MeasurementLandmarkMapping(
            "sleeve_opening_width", "finished_garment", "front", "mapped",
            "straight_line", _point("cuff_r_inner"), _point("cuff_r"),
            required=False, weight=1.5, tolerance_mm=3.0,
        ),
        # The neckline is its own construction region. Width and front/back
        # depth are measured against the corresponding face's actual opening.
        MeasurementLandmarkMapping(
            "neckline_width", "finished_garment", "front", "mapped",
            "straight_line", _point("collar_l"), _point("collar_r"),
            required=False, weight=1.25, tolerance_mm=3.0,
        ),
        MeasurementLandmarkMapping(
            "front_neck_depth", "finished_garment", "front", "mapped",
            "straight_line", _midpoint("collar_l", "collar_r"), _point("collar_center_inner"),
            required=False, weight=1.25, tolerance_mm=3.0,
        ),
        MeasurementLandmarkMapping(
            "back_neck_depth", "finished_garment", "back", "mapped",
            "straight_line", _midpoint("collar_l", "collar_r"), _point("collar_center_inner"),
            required=False, weight=1.25, tolerance_mm=3.0,
            reason="Apply only when a real back image is supplied; synthetic backs are excluded.",
        ),
        MeasurementLandmarkMapping(
            "neck_circumference", "body", None, "reference_only",
            reason="Wearer neck circumference is context, not the finished garment neckline seamline.",
        ),
        MeasurementLandmarkMapping(
            "neckline_circumference", "finished_garment", None, "reference_only",
            reason="Retained as a construction measurement; do not confuse with wearer neck circumference.",
        ),
        # Circumference is not a second independent flat-image width constraint.
        MeasurementLandmarkMapping(
            "chest_circumference", "finished_garment", None, "derived",
            derived_from="flat_chest_width", multiplier=2.0,
            reason="Finished flat-garment circumference is twice its flat width.",
        ),
        # Body circumferences describe the wearer, not the laid-flat garment.
        MeasurementLandmarkMapping(
            "chest_circumference", "body", None, "reference_only",
            reason="Wearer body circumference is not a direct flat-garment constraint.",
        ),
        MeasurementLandmarkMapping(
            "waist_circumference", "body", None, "reference_only",
            reason="Wearer waist circumference is not a direct flat-garment constraint.",
        ),
    ),
)


MEASUREMENT_LANDMARK_SCHEMAS: dict[str, MeasurementLandmarkSchema] = {
    SHORT_SLEEVE_SHIRT_MEASUREMENT_SCHEMA.profile_name:
        SHORT_SLEEVE_SHIRT_MEASUREMENT_SCHEMA,
}


def get_measurement_landmark_schema(
    profile_name: str,
) -> MeasurementLandmarkSchema:
    """Return the registered measurement-to-landmark schema for a profile."""
    try:
        return MEASUREMENT_LANDMARK_SCHEMAS[profile_name]
    except KeyError as exc:
        raise ValueError(
            f"No measurement-landmark schema registered for profile "
            f"'{profile_name}'. Available schemas: "
            f"{tuple(MEASUREMENT_LANDMARK_SCHEMAS)}"
        ) from exc


__all__ = [
    "MeasurementAnchor",
    "MeasurementLandmarkMapping",
    "MeasurementLandmarkSchema",
    "SHORT_SLEEVE_SHIRT_MEASUREMENT_SCHEMA",
    "MEASUREMENT_LANDMARK_SCHEMAS",
    "get_measurement_landmark_schema",
]
