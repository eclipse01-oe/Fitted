"""Versioned garment input contract and normalization for flat-lay garment reconstruction.

The contract deliberately separates body, finished-garment and pattern
measurements. Direct tape measurements of the photographed garment are preferred;
manufacturer specifications and size charts are retained with their provenance
for documented reference tests. Body measurements are preserved for mannequin
fitting; pattern measurements are preserved as additional constraints when available.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
SUPPORTED_PROFILES = {"short_sleeve_shirt"}
UNITS_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}
MEASUREMENT_SOURCES = {
    "tape_measure", "manufacturer_spec", "size_chart",
    "pattern_measurement", "user_estimate",
}
REQUIRED_FINISHED_GARMENT_MEASUREMENTS = (
    "flat_chest_width", "body_length",
)
SCALE_REFERENCE_AXES = {
    "shoulder_width": "horizontal",
    "flat_chest_width": "horizontal",
    "body_length": "vertical",
}
REQUIRED_SCALE_MEASUREMENTS_PER_VIEW = (
    "flat_chest_width",
    "body_length",
)
REQUIRED_CAPTURE_ATTESTATIONS = (
    "garment_laid_flat",
    "not_stretched",
    "no_major_folds",
    "whole_garment_visible",
    "camera_perpendicular",
    "no_overlap_or_occlusion",
)


_NAME_ALIASES = {
    "pit_to_pit": "flat_chest_width",
    "chest_width_flat": "flat_chest_width",
    "flat_body_width": "flat_chest_width",
    "shirt_length": "body_length",
    "garment_length": "body_length",
    "shoulder_span": "shoulder_width",
    "arm_length": "sleeve_length",
}


class GarmentInputValidationError(ValueError):
    """All blocking input-contract issues, collected into one exception."""

    def __init__(self, issues: list[str] | tuple[str, ...]) -> None:
        self.issues = tuple(issues)
        super().__init__("garment input is not ready:\n- " + "\n- ".join(self.issues))


@dataclass(frozen=True)
class NormalizedGarmentInput:
    """Unit-normalized, validated input ready for the reconstruction pipeline."""

    manifest_path: Path
    garment_id: str
    profile_name: str
    images: dict[str, dict[str, Any]]
    measurements: dict[str, dict[str, dict[str, Any]]]
    scale_references: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]

    def to_document(self) -> dict[str, Any]:
        """Return serializable metadata; image paths remain local references."""
        return {
            "schema_version": SCHEMA_VERSION,
            "garment_id": self.garment_id,
            "profile_name": self.profile_name,
            "image_capture": {
                view: {
                    "source_type": data["source_type"],
                    "width_px": data["width_px"],
                    "height_px": data["height_px"],
                    "format": data["format"],
                    "capture": data["capture"],
                    "provenance": data["provenance"],
                    "path": str(data["path"]),
                }
                for view, data in self.images.items()
            },
            "measurements_mm": self.measurements,
            "scale_references": list(self.scale_references),
            "validation": {
                "status": "ready",
                "can_reconstruct": True,
                "blocking_issues": [],
                "warnings": list(self.warnings),
            },
        }


def canonical_measurement_name(name: str) -> str:
    key = "_".join(name.strip().lower().replace("-", " ").split())
    return _NAME_ALIASES.get(key, key)


def _inspect_image(path: Path, label: str, issues: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        issues.append(
            f"{label} image does not exist: {path}. Relative image paths are resolved "
            "from the directory containing the input JSON; place the photo there "
            "or update the manifest path."
        )
        return None

    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format or "unknown"
            mode = image.mode
    except Exception as exc:
        issues.append(f"{label} image cannot be decoded: {exc}")
        return None

    if width < 640 or height < 640:
        issues.append(
            f"{label} image is {width}x{height}; minimum is 640x640 pixels."
        )
    if width * height > 40_000_000:
        issues.append(f"{label} image exceeds the 40-megapixel processing limit.")

    return {
        "path": path,
        "width_px": int(width),
        "height_px": int(height),
        "format": image_format,
        "mode": mode,
    }


def _normalize_measurement_groups(
    raw_groups: Any,
    issues: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    if not isinstance(raw_groups, dict):
        issues.append("'measurements' must be an object with body, finished_garment and pattern groups.")
        raw_groups = {}

    normalized: dict[str, dict[str, dict[str, Any]]] = {}
    for group_name in ("body", "finished_garment", "pattern"):
        raw_items = raw_groups.get(group_name, [])
        if not isinstance(raw_items, list):
            issues.append(f"measurements.{group_name} must be an array.")
            raw_items = []

        group: dict[str, dict[str, Any]] = {}
        for index, item in enumerate(raw_items):
            label = f"measurements.{group_name}[{index}]"
            if not isinstance(item, dict):
                issues.append(f"{label} must be an object.")
                continue

            try:
                raw_name = item["name"]
                raw_value = item["value"]
                unit = str(item["unit"]).lower()
                source = str(item["source"]).lower()
            except KeyError as exc:
                issues.append(f"{label} is missing required field {exc.args[0]!r}.")
                continue

            if not isinstance(raw_name, str) or not raw_name.strip():
                issues.append(f"{label}.name must be a non-empty string.")
                continue
            name = canonical_measurement_name(raw_name)
            if name in group:
                issues.append(f"{label} duplicates measurement name {name!r}.")
                continue
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                issues.append(f"{label}.value must be a number.")
                continue
            if not math.isfinite(float(raw_value)) or float(raw_value) <= 0:
                issues.append(f"{label}.value must be finite and greater than zero.")
                continue
            if unit not in UNITS_TO_MM:
                issues.append(f"{label}.unit must be one of {sorted(UNITS_TO_MM)}.")
                continue
            if source not in MEASUREMENT_SOURCES:
                issues.append(f"{label}.source must be one of {sorted(MEASUREMENT_SOURCES)}.")
                continue

            confidence = item.get("confidence")
            if confidence is not None:
                if (
                    isinstance(confidence, bool)
                    or not isinstance(confidence, (int, float))
                    or not math.isfinite(float(confidence))
                    or not 0.0 <= float(confidence) <= 1.0
                ):
                    issues.append(f"{label}.confidence must be between 0 and 1.")
                    continue

            value_mm = float(raw_value) * UNITS_TO_MM[unit]
            group[name] = {
                "value_mm": value_mm,
                "original_value": float(raw_value),
                "original_unit": unit,
                "source": source,
                "confidence": None if confidence is None else float(confidence),
                "notes": str(item.get("notes", "")),
            }
        normalized[group_name] = group

    return normalized


def normalize_garment_manifest(
    manifest_path: str | Path,
    *,
    inspect_images: bool = True,
) -> NormalizedGarmentInput:
    """Load, validate and normalize one version-1 flat-lay input manifest.

    This stage does not alter or invent measurements. It converts declared
    values to millimetres, validates image/capture requirements and produces
    physical scale references for the existing affine calibrator.
    """
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"garment input manifest not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GarmentInputValidationError([f"Manifest JSON is invalid: {exc}"]) from exc

    issues: list[str] = []
    if not isinstance(raw, dict):
        raise GarmentInputValidationError(["Manifest root must be a JSON object."])

    if raw.get("schema_version") != SCHEMA_VERSION:
        issues.append(f"schema_version must be {SCHEMA_VERSION}.")
    profile_name = raw.get("profile_name")
    if profile_name not in SUPPORTED_PROFILES:
        issues.append(
            "profile_name must be one of the currently supported supported profiles: "
            + ", ".join(sorted(SUPPORTED_PROFILES))
            + "."
        )

    garment_id = raw.get("garment_id")
    if not isinstance(garment_id, str) or not garment_id.strip():
        issues.append("garment_id must be a non-empty string.")
        garment_id = "invalid-garment"

    raw_images = raw.get("images")
    if not isinstance(raw_images, dict):
        issues.append("'images' must contain front and back image objects.")
        raw_images = {}

    images: dict[str, dict[str, Any]] = {}
    for view in ("front", "back"):
        item = raw_images.get(view)
        if not isinstance(item, dict):
            issues.append(f"images.{view} is required and must be an object.")
            continue

        source_type = item.get("source_type")
        allowed_source_types = {
            "front": {"flat_lay", "catalog_product_image"},
            "back": {"flat_lay", "synthetic_estimated"},
        }[view]
        if source_type not in allowed_source_types:
            issues.append(
                f"images.{view}.source_type must be one of "
                f"{sorted(allowed_source_types)}; source provenance must not be mislabelled."
            )

        provenance = item.get("provenance")
        if source_type in {"catalog_product_image", "synthetic_estimated"}:
            if (
                not isinstance(provenance, dict)
                or not isinstance(provenance.get("method"), str)
                or not provenance["method"].strip()
            ):
                issues.append(
                    f"images.{view}.provenance.method must describe how this image was obtained."
                )
                provenance = provenance if isinstance(provenance, dict) else {}
        elif provenance is None:
            provenance = {}
        elif not isinstance(provenance, dict):
            issues.append(f"images.{view}.provenance must be an object when supplied.")
            provenance = {}

        if (
            source_type == "synthetic_estimated"
            and provenance.get("is_photographic_observation") is not False
        ):
            issues.append(
                "images.back.provenance.is_photographic_observation must be false "
                "for a synthetic estimated back view."
            )

        raw_capture = item.get("capture")
        if not isinstance(raw_capture, dict):
            issues.append(f"images.{view}.capture must be an object when supplied.")
            raw_capture = {}
        if source_type == "flat_lay":
            for attestation in REQUIRED_CAPTURE_ATTESTATIONS:
                if raw_capture.get(attestation) is not True:
                    issues.append(
                        f"images.{view}.capture.{attestation} must be true for a photographed flat-lay."
                    )

        image_path = item.get("path")
        if not isinstance(image_path, str) or not image_path.strip():
            issues.append(f"images.{view}.path must be a non-empty relative or absolute path.")
            continue
        resolved_image_path = Path(image_path).expanduser()
        if not resolved_image_path.is_absolute():
            resolved_image_path = (path.parent / resolved_image_path).resolve()

        technical = (
            _inspect_image(resolved_image_path, view.capitalize(), issues)
            if inspect_images
            else {"path": resolved_image_path, "width_px": None, "height_px": None,
                  "format": None, "mode": None}
        )
        if technical is None:
            continue
        images[view] = {
            **technical,
            "source_type": source_type,
            "capture": {
                name: raw_capture.get(name)
                for name in REQUIRED_CAPTURE_ATTESTATIONS
            },
            "provenance": provenance,
        }

    if len(images) == 2 and images["front"]["path"] == images["back"]["path"]:
        issues.append("Front and back views must reference two distinct image files.")

    measurements = _normalize_measurement_groups(raw.get("measurements", {}), issues)
    finished = measurements["finished_garment"]
    for name in REQUIRED_FINISHED_GARMENT_MEASUREMENTS:
        measurement = finished.get(name)
        if measurement is None:
            issues.append(
                f"measurements.finished_garment is missing required measurement {name!r}."
            )

    raw_references = raw.get("scale_references")
    if not isinstance(raw_references, list):
        issues.append("'scale_references' must be an array.")
        raw_references = []

    scale_references: list[dict[str, Any]] = []
    axes_seen: dict[str, dict[str, set[str]]] = {
        "front": {"horizontal": set(), "vertical": set()},
        "back": {"horizontal": set(), "vertical": set()},
    }
    for index, item in enumerate(raw_references):
        label = f"scale_references[{index}]"
        if not isinstance(item, dict):
            issues.append(f"{label} must be an object.")
            continue
        view = item.get("view")
        start = item.get("start_landmark")
        end = item.get("end_landmark")
        measurement_name = item.get("measurement_name")
        axis = item.get("physical_axis")
        direction = item.get("physical_direction", 1)

        if view not in ("front", "back"):
            issues.append(f"{label}.view must be 'front' or 'back'.")
            continue
        if not isinstance(start, str) or not start or not isinstance(end, str) or not end or start == end:
            issues.append(f"{label} requires distinct start_landmark and end_landmark names.")
            continue
        if axis not in ("horizontal", "vertical"):
            issues.append(f"{label}.physical_axis must be horizontal or vertical.")
            continue
        if isinstance(direction, bool) or direction not in (-1, 1):
            issues.append(f"{label}.physical_direction must be -1 or 1.")
            continue
        if not isinstance(measurement_name, str):
            issues.append(f"{label}.measurement_name must name a finished-garment measurement.")
            continue

        measurement_name = canonical_measurement_name(measurement_name)
        measurement = finished.get(measurement_name)
        if measurement is None:
            issues.append(
                f"{label} references missing finished-garment measurement {measurement_name!r}."
            )
            continue
        expected_axis = SCALE_REFERENCE_AXES.get(measurement_name)
        if expected_axis != axis:
            issues.append(
                f"{label} maps {measurement_name!r} to {axis!r}; expected {expected_axis!r}."
            )
            continue
        if measurement_name in axes_seen[view][axis]:
            issues.append(
                f"{view} view repeats scale measurement {measurement_name!r}."
            )
            continue

        axes_seen[view][axis].add(measurement_name)
        scale_references.append({
            "view": view,
            "start_landmark": start,
            "end_landmark": end,
            "physical_length_mm": measurement["value_mm"],
            "unit": "mm",
            "label": str(item.get("label") or measurement_name.replace("_", " ")),
            "physical_axis": axis,
            "physical_direction": int(direction),
            "measurement_name": measurement_name,
            "measurement_source": measurement["source"],
        })

    for view in ("front", "back"):
        for axis in ("horizontal", "vertical"):
            if not axes_seen[view][axis]:
                issues.append(
                    f"scale_references must provide a {axis} physical reference for the {view} view."
                )
        for measurement_name in REQUIRED_SCALE_MEASUREMENTS_PER_VIEW:
            expected_axis = SCALE_REFERENCE_AXES[measurement_name]
            if measurement_name not in axes_seen[view][expected_axis]:
                issues.append(
                    f"scale_references must include {measurement_name!r} for the {view} view."
                )

    if issues:
        raise GarmentInputValidationError(issues)

    warnings: list[str] = []
    if not measurements["body"]:
        warnings.append(
            "Body measurements are empty. This is acceptable for 2D pattern reconstruction "
            "but they are required before mannequin fitting."
        )
    if not measurements["pattern"]:
        warnings.append(
            "No direct pattern measurements supplied; generated pattern geometry will remain image-guided."
        )
    if images["front"]["source_type"] == "catalog_product_image":
        warnings.append(
            "The front input is a catalog-style product image, not a verified camera-captured flat-lay."
        )
    if images["back"]["source_type"] == "synthetic_estimated":
        warnings.append(
            "The back input is an AI-generated estimate, not a photograph of the physical garment. "
            "Back-view geometry requires visual review and must not be treated as observed evidence."
        )
    scale_sources = {
        finished[name]["source"]
        for name in REQUIRED_FINISHED_GARMENT_MEASUREMENTS
    }
    if scale_sources - {"tape_measure"}:
        warnings.append(
            "At least one scale value comes from a manufacturer specification, size "
            "chart or estimate rather than a tape measurement of the exact pictured "
            "garment. The output scale is a reference estimate, not verified ground truth."
        )

    return NormalizedGarmentInput(
        manifest_path=path,
        garment_id=garment_id.strip(),
        profile_name=str(profile_name),
        images=images,
        measurements=measurements,
        scale_references=tuple(scale_references),
        warnings=tuple(warnings),
    )


__all__ = [
    "GarmentInputValidationError",
    "NormalizedGarmentInput",
    "canonical_measurement_name",
    "normalize_garment_manifest",
]
