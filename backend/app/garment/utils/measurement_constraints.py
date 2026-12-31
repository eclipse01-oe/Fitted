"""Build geometric normalization constraints from garment measurements.

The builder is deliberately independent of image segmentation and mesh
deformation. It translates declarative profile mappings into measured
coordinate constraints and reports anything it cannot safely apply.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Mapping, Sequence

from app.garment.garment_config.measurement_landmark_schema import (
    MeasurementAnchor,
    MeasurementLandmarkMapping,
    MeasurementLandmarkSchema,
    MeasurementGroup,
)


UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}


class MeasurementConstraintError(ValueError):
    """Raised when required measurement constraints cannot be constructed."""


@dataclass(frozen=True)
class MeasurementConstraint:
    """One target distance constraint expressed in image and physical units."""

    constraint_id: str
    measurement_name: str
    measurement_group: MeasurementGroup
    view: str
    geometry: str
    start: tuple[float, float]
    end: tuple[float, float]
    path: tuple[tuple[float, float], ...]
    target_mm: float
    target_pixels: float
    source_pixels: float
    weight: float
    tolerance_mm: float
    scale_reference: bool = True

    @property
    def source_mm_at_target_scale(self) -> float:
        """Physical length represented by the original image at target scale."""
        if self.target_pixels <= 0:
            return 0.0
        return self.source_pixels * self.target_mm / self.target_pixels


@dataclass(frozen=True)
class ConstraintBuildReport:
    constraints: tuple[MeasurementConstraint, ...]
    warnings: tuple[str, ...]
    ignored: tuple[str, ...]
    derived_measurements: Mapping[str, float]


def _resolve_anchor(
    anchor: MeasurementAnchor,
    landmarks: Mapping[str, tuple[float, float]],
    *,
    measurement_label: str,
) -> tuple[float, float]:
    missing = [name for name in anchor.landmarks if name not in landmarks]
    if missing:
        raise MeasurementConstraintError(
            f"{measurement_label}: missing landmark coordinate(s) {missing}."
        )

    points = [landmarks[name] for name in anchor.landmarks]
    if anchor.kind == "landmark":
        point = points[0]
    else:
        point = (
            sum(item[0] for item in points) / len(points),
            sum(item[1] for item in points) / len(points),
        )
    if not all(isfinite(float(value)) for value in point):
        raise MeasurementConstraintError(
            f"{measurement_label}: landmark anchor contains non-finite coordinates."
        )
    return float(point[0]), float(point[1])


def _measurement_index(
    measurement_data: Mapping,
    *,
    default_unit: str,
) -> dict[tuple[str, str], tuple[float, str]]:
    if not isinstance(measurement_data, Mapping):
        raise MeasurementConstraintError("measurements must be an object.")

    indexed: dict[tuple[str, str], tuple[float, str]] = {}
    for group in ("body", "finished_garment", "pattern", "back_view"):
        entries = measurement_data.get(group, [])
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
            raise MeasurementConstraintError(
                f"measurements.{group} must be a list of measurement objects."
            )
        for index, item in enumerate(entries):
            if not isinstance(item, Mapping):
                raise MeasurementConstraintError(
                    f"measurements.{group}[{index}] must be an object."
                )
            name = item.get("name")
            if not name:
                raise MeasurementConstraintError(
                    f"measurements.{group}[{index}] has no measurement name."
                )
            try:
                value = float(item["value"])
            except (KeyError, TypeError, ValueError) as exc:
                raise MeasurementConstraintError(
                    f"Measurement {group}.{name} must have a numeric value."
                ) from exc
            if not isfinite(value) or value <= 0:
                raise MeasurementConstraintError(
                    f"Measurement {group}.{name} must be positive and finite."
                )
            unit = str(item.get("unit") or default_unit).lower()
            if unit not in UNIT_TO_MM:
                raise MeasurementConstraintError(
                    f"Measurement {group}.{name} has unsupported unit {unit!r}."
                )
            key = (group, str(name))
            if key in indexed:
                raise MeasurementConstraintError(
                    f"Duplicate measurement {group}.{name}; provide one "
                    "authoritative value per measurement group."
                )
            indexed[key] = (value, unit)
    return indexed


def _constraint_from_mapping(
    mapping: MeasurementLandmarkMapping,
    *,
    value_mm: float,
    landmarks_by_view: Mapping[str, Mapping[str, tuple[float, float]]],
    target_pixels_per_mm: float,
    scale_reference: bool = True,
) -> MeasurementConstraint:
    view = mapping.view
    if view not in landmarks_by_view:
        raise MeasurementConstraintError(
            f"{mapping.measurement_group}.{mapping.measurement_name}: "
            f"no landmark coordinates supplied for {view} view."
        )
    landmarks = landmarks_by_view[view]
    label = f"{mapping.measurement_group}.{mapping.measurement_name}/{view}"

    start = _resolve_anchor(mapping.start, landmarks, measurement_label=label)
    end = _resolve_anchor(mapping.end, landmarks, measurement_label=label)

    if mapping.geometry == "straight_line":
        path = (start, end)
        source_pixels = hypot(end[0] - start[0], end[1] - start[1])
    elif mapping.geometry == "polyline":
        names = mapping.path_landmarks
        missing = [name for name in names if name not in landmarks]
        if missing:
            raise MeasurementConstraintError(
                f"{label}: missing polyline landmark coordinate(s) {missing}."
            )
        path = tuple((float(landmarks[name][0]), float(landmarks[name][1])) for name in names)
        source_pixels = sum(
            hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(path, path[1:])
        )
        start, end = path[0], path[-1]
    else:
        raise MeasurementConstraintError(
            f"{label}: unsupported measurement geometry {mapping.geometry!r}."
        )

    if source_pixels <= 1e-8:
        raise MeasurementConstraintError(
            f"{label}: measured landmark path has zero pixel length."
        )

    return MeasurementConstraint(
        constraint_id=(
            f"{mapping.measurement_group}.{mapping.measurement_name}."
            f"{view}.{len(path)}.{mapping.start.landmarks[0]}."
            f"{mapping.end.landmarks[0]}"
        ),
        measurement_name=mapping.measurement_name,
        measurement_group=mapping.measurement_group,
        view=view,
        geometry=mapping.geometry,
        start=start,
        end=end,
        path=path,
        target_mm=value_mm,
        target_pixels=value_mm * target_pixels_per_mm,
        source_pixels=source_pixels,
        weight=float(mapping.weight),
        tolerance_mm=float(mapping.tolerance_mm),
        scale_reference=bool(scale_reference),
    )


def build_measurement_constraints(
    *,
    measurement_data: Mapping,
    schema: MeasurementLandmarkSchema,
    landmarks_by_view: Mapping[str, Mapping[str, tuple[float, float]]],
    target_pixels_per_mm: float = 1.0,
    default_unit: str = "cm",
    synthetic_views: Sequence[str] = (),
    strict: bool = True,
) -> ConstraintBuildReport:
    """Translate input measurements and detected landmarks into constraints.

    Synthetic views are excluded from direct measurement constraints: a
    mirrored synthetic back is not an independent photographic observation.
    Measurements remain group-qualified so wearer body circumferences cannot
    overwrite finished-garment dimensions with the same name.
    """
    if not isfinite(target_pixels_per_mm) or target_pixels_per_mm <= 0:
        raise MeasurementConstraintError(
            "target_pixels_per_mm must be positive and finite."
        )
    default_unit = default_unit.lower()
    if default_unit not in UNIT_TO_MM:
        raise MeasurementConstraintError(
            f"Unsupported default measurement unit {default_unit!r}."
        )

    indexed = _measurement_index(measurement_data, default_unit=default_unit)
    synthetic = set(synthetic_views)
    constraints: list[MeasurementConstraint] = []
    warnings: list[str] = []
    ignored: list[str] = []
    derived: dict[str, float] = {}

    # First calculate explicitly derived values and validate them against
    # supplied values where both are present. Derived values are not added
    # as duplicate geometric constraints.
    for mapping in schema.mappings:
        key = (mapping.measurement_group, mapping.measurement_name)
        if mapping.status != "derived" or key not in indexed:
            continue
        source_key = (mapping.measurement_group, mapping.derived_from)
        if source_key not in indexed:
            warnings.append(
                f"{mapping.measurement_group}.{mapping.measurement_name} is "
                f"supplied but its derivation source {mapping.derived_from!r} "
                "is unavailable."
            )
            continue
        source_value, source_unit = indexed[source_key]
        supplied_value, supplied_unit = indexed[key]
        expected_mm = (
            source_value * UNIT_TO_MM[source_unit] * float(mapping.multiplier)
        )
        supplied_mm = supplied_value * UNIT_TO_MM[supplied_unit]
        derived[f"{mapping.measurement_group}.{mapping.measurement_name}"] = (
            expected_mm / UNIT_TO_MM[supplied_unit]
        )
        if abs(expected_mm - supplied_mm) > max(mapping.tolerance_mm, 1.0):
            warnings.append(
                f"{mapping.measurement_group}.{mapping.measurement_name} "
                f"({supplied_mm:.2f} mm) differs from its derived value "
                f"({expected_mm:.2f} mm); it will not create a second constraint."
            )

    for mapping in schema.mappings:
        key = (mapping.measurement_group, mapping.measurement_name)
        if key not in indexed:
            if mapping.status == "mapped" and mapping.required:
                message = (
                    f"Required measurement {mapping.measurement_group}."
                    f"{mapping.measurement_name} was not supplied."
                )
                if strict:
                    raise MeasurementConstraintError(message)
                warnings.append(message)
            continue

        value, unit = indexed[key]
        label = f"{mapping.measurement_group}.{mapping.measurement_name}"

        if mapping.status == "reference_only":
            ignored.append(f"{label}: {mapping.reason}")
            continue
        if mapping.status == "derived":
            ignored.append(f"{label}: derived value; not a separate constraint.")
            continue
        if mapping.status == "unsupported":
            message = f"{label}: {mapping.reason}"
            warnings.append(message)
            continue
        if mapping.view in synthetic:
            ignored.append(
                f"{label}/{mapping.view}: synthetic view is not an independent observation."
            )
            continue

        try:
            constraint = _constraint_from_mapping(
                mapping,
                value_mm=value * UNIT_TO_MM[unit],
                landmarks_by_view=landmarks_by_view,
                target_pixels_per_mm=target_pixels_per_mm,
            )
        except MeasurementConstraintError as exc:
            if strict and mapping.required:
                raise
            warnings.append(str(exc))
            continue
        constraints.append(constraint)

    # If the user has not supplied a separate upper-chest measurement,
    # create a geometric transition constraint halfway between the measured
    # shoulder and chest widths. This is an interpolation for shape continuity,
    # not a claimed physical measurement. It must not influence global scale a
    # second time because its target is derived from two existing dimensions.
    upper_chest_key = ("finished_garment", "upper_chest_width")
    shoulder_key = ("finished_garment", "shoulder_width")
    chest_key = ("finished_garment", "flat_chest_width")
    if upper_chest_key not in indexed and shoulder_key in indexed and chest_key in indexed:
        shoulder_value, shoulder_unit = indexed[shoulder_key]
        chest_value, chest_unit = indexed[chest_key]
        shoulder_mm = shoulder_value * UNIT_TO_MM[shoulder_unit]
        chest_mm = chest_value * UNIT_TO_MM[chest_unit]
        upper_chest_mm = (shoulder_mm + chest_mm) * 0.5
        for view in ("front", "back"):
            if view in synthetic or view not in landmarks_by_view:
                continue
            mapping = next((
                item for item in schema.mappings
                if item.measurement_group == "finished_garment"
                and item.measurement_name == "upper_chest_width"
                and item.view == view
                and item.status == "mapped"
            ), None)
            if mapping is None:
                continue
            try:
                constraint = _constraint_from_mapping(
                    mapping,
                    value_mm=upper_chest_mm,
                    landmarks_by_view=landmarks_by_view,
                    target_pixels_per_mm=target_pixels_per_mm,
                    scale_reference=False,
                )
            except MeasurementConstraintError as exc:
                warnings.append(str(exc))
                continue
            constraints.append(constraint)
            derived["finished_garment.upper_chest_width"] = (
                upper_chest_mm / UNIT_TO_MM[default_unit]
            )
            warnings.append(
                f"finished_garment.upper_chest_width/{view}: interpolated between "
                "shoulder_width and flat_chest_width for a continuous upper-body "
                "shape; this is not an independent physical measurement."
            )

    if not constraints:
        raise MeasurementConstraintError(
            "No usable geometric measurement constraints could be constructed."
        )

    return ConstraintBuildReport(
        constraints=tuple(constraints),
        warnings=tuple(warnings),
        ignored=tuple(ignored),
        derived_measurements=derived,
    )


__all__ = [
    "MeasurementConstraint",
    "ConstraintBuildReport",
    "MeasurementConstraintError",
    "build_measurement_constraints",
]
