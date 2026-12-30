"""Measurement-driven garment normalization into a mannequin coordinate frame.

This stage does not infer physical scale from image pixels. It reads the
finished-garment measurements, converts them to millimetres, and maps those
physical dimensions into the mannequin's world-space scale. Image landmarks
and contours are consumed by later reconstruction stages inside this frame.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Mapping


_UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}


@dataclass(frozen=True)
class GarmentPartFrame:
    """Measurement constraints for one garment part, in mannequin units."""

    part: str
    dimensions_mm: Mapping[str, float]
    dimensions_mannequin: Mapping[str, float]


@dataclass(frozen=True)
class MannequinFrameNormalization:
    """Physical-to-world transform and measurement-derived part constraints."""

    mannequin_height_mm: float
    mannequin_height_world: float
    world_units_per_mm: float
    mm_to_world_scale: tuple[float, float, float]
    parts: tuple[GarmentPartFrame, ...]

    def to_world(self, point_mm: tuple[float, float, float]) -> tuple[float, float, float]:
        """Convert a physical point (mm) to the mannequin's world frame."""
        return tuple(float(value) * self.world_units_per_mm for value in point_mm)

    def to_mm(self, point_world: tuple[float, float, float]) -> tuple[float, float, float]:
        """Convert a mannequin-frame point back to physical millimetres."""
        return tuple(float(value) / self.world_units_per_mm for value in point_world)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "coordinate_frame": "mannequin_world",
            "units": {
                "source": "mm",
                "target": "mannequin_world_units",
                "mannequin_height_mm": self.mannequin_height_mm,
                "mannequin_height_world": self.mannequin_height_world,
                "world_units_per_mm": self.world_units_per_mm,
            },
            "mm_to_world_scale": list(self.mm_to_world_scale),
            "parts": [asdict(part) for part in self.parts],
            "policy": (
                "Finished-garment measurements define physical dimensions. "
                "The mannequin height defines only the physical-to-world scale. "
                "Image pixel dimensions never determine garment scale."
            ),
        }


def _measurement_map(manifest: Mapping[str, Any]) -> dict[str, float]:
    groups = manifest.get("measurements")
    if not isinstance(groups, Mapping):
        raise ValueError("Input manifest must contain a measurements object.")

    result: dict[str, float] = {}
    # Finished garment dimensions take precedence. Body measurements are not
    # substituted for finished-garment dimensions.
    entries = groups.get("finished_garment", [])
    if isinstance(entries, Mapping):
        # NormalizedGarmentInput stores {name: {value_mm: ...}}.
        for name, item in entries.items():
            if not isinstance(item, Mapping):
                continue
            value = item.get("value_mm")
            if value is None:
                continue
            numeric = float(value)
            if not isfinite(numeric) or numeric <= 0:
                raise ValueError(f"Finished-garment measurement {name!r} must be positive and finite.")
            result[str(name)] = numeric
        return result
    if not isinstance(entries, list):
        raise ValueError("measurements.finished_garment must be a list or normalized mapping.")

    for item in entries:
        if not isinstance(item, Mapping):
            continue
        name, unit, value = item.get("name"), item.get("unit"), item.get("value")
        if not isinstance(name, str) or unit not in _UNIT_TO_MM:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not isfinite(numeric) or numeric <= 0:
            raise ValueError(f"Finished-garment measurement {name!r} must be positive and finite.")
        converted = numeric * _UNIT_TO_MM[unit]
        if name in result and abs(result[name] - converted) > 1e-6:
            raise ValueError(f"Conflicting finished-garment values for {name!r}.")
        result[name] = converted

    return result


def build_mannequin_frame_normalization(
    manifest: Mapping[str, Any],
    *,
    mannequin_height_mm: float,
    mannequin_height_world: float,
) -> MannequinFrameNormalization:
    """Build per-piece garment constraints in the mannequin's world scale.

    flat_chest_width is the full left-to-right width of each flat bodice view.
    The front and back panels each use that width; it is not halved. Sleeve length is the supplied
    shoulder-to-cuff chord, not an inferred pixel distance. The function
    deliberately does not invent missing sleeve/bodice dimensions.
    """
    for name, value in (
        ("mannequin_height_mm", mannequin_height_mm),
        ("mannequin_height_world", mannequin_height_world),
    ):
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")

    measurements = _measurement_map(manifest)
    required = ("flat_chest_width", "body_length", "shoulder_width", "sleeve_length")
    missing = [name for name in required if name not in measurements]
    if missing:
        raise ValueError(
            "Cannot normalize garment into mannequin frame; missing finished-"
            "garment measurements: " + ", ".join(missing)
        )

    scale = mannequin_height_world / mannequin_height_mm

    # These are physical construction constraints, not final mesh dimensions.
    # Pattern ease, seam allowance and front/back shaping remain separate.
    part_dimensions = (
        ("front_bodice", {
            "chest_width": measurements["flat_chest_width"],
            "body_length": measurements["body_length"],
            "shoulder_half_width": measurements["shoulder_width"] / 2.0,
        }),
        ("back_bodice", {
            "chest_width": measurements["flat_chest_width"],
            "body_length": measurements["body_length"],
            "shoulder_half_width": measurements["shoulder_width"] / 2.0,
        }),
        ("left_sleeve", {"shoulder_to_cuff_chord": measurements["sleeve_length"]}),
        ("right_sleeve", {"shoulder_to_cuff_chord": measurements["sleeve_length"]}),
    )
    parts = tuple(
        GarmentPartFrame(
            part=part,
            dimensions_mm=dict(dimensions),
            dimensions_mannequin={
                name: value * scale for name, value in dimensions.items()
            },
        )
        for part, dimensions in part_dimensions
    )

    return MannequinFrameNormalization(
        mannequin_height_mm=float(mannequin_height_mm),
        mannequin_height_world=float(mannequin_height_world),
        world_units_per_mm=float(scale),
        mm_to_world_scale=(float(scale), float(scale), float(scale)),
        parts=parts,
    )
