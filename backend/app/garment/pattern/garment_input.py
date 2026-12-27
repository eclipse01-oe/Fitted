"""Versioned garment input contract and normalization for image-guided reconstruction.

The contract deliberately separates body, finished-garment and pattern
measurements. Direct tape measurements of the photographed garment are preferred;
manufacturer specifications and size charts are retained with their provenance
for documented reference tests. Body measurements are preserved for mannequin
fitting; pattern measurements are preserved as additional constraints when available.
"""
from __future__ import annotations

import json
import math
import re
import tempfile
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
FEATURE_PATH_NAMES_BY_VIEW = {
    "front": {
        "front_left_armhole",
        "front_right_armhole",
        "left_sleeve_front_cap",
        "right_sleeve_front_cap",
    },
    "back": {
        "back_left_armhole",
        "back_right_armhole",
        "left_sleeve_back_cap",
        "right_sleeve_back_cap",
    },
}
FEATURE_PATH_SOURCES = {"manual_trace", "image_trace", "synthetic_estimate"}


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
    "chest_flat_width": "flat_chest_width",
    "flat_waist_width": "waist_flat_width",
    "flat_hem_width": "hem_flat_width",
    "upper_sleeve_width_flat": "upper_sleeve_flat_width",
    "sleeve_opening_width_flat": "sleeve_opening_flat_width",
}

# Measurement semantics are deliberately descriptive. They do not imply that a
# value is present, required, or safe to apply to geometry.
_MEASUREMENT_SEMANTICS = {
    "chest_circumference": ("circumference", "body_or_garment"),
    "waist_circumference": ("circumference", "body_or_garment"),
    "hip_circumference": ("circumference", "body"),
    "neck_circumference": ("circumference", "body"),
    "upper_arm_circumference": ("circumference", "body"),
    "armhole_circumference": ("circumference", "body"),
    "elbow_circumference": ("circumference", "body"),
    "wrist_circumference": ("circumference", "body"),
    "shoulder_width": ("width", "body_or_garment"),
    "chest_width": ("flat_width", "view_specific_garment"),
    "waist_width": ("flat_width", "view_specific_garment"),
    "hem_width": ("flat_width", "view_specific_garment"),
    "neck_depth": ("vertical_depth", "view_specific_garment"),
    "back_width": ("width", "body"),
    "armhole_depth": ("vertical_depth", "body_or_garment"),
    "front_torso_length": ("length", "body"),
    "back_torso_length": ("length", "body"),
    "shoulder_to_elbow": ("length", "body"),
    "shoulder_to_wrist": ("length", "body"),
    "flat_chest_width": ("flat_width", "finished_garment"),
    "waist_flat_width": ("flat_width", "finished_garment"),
    "hem_flat_width": ("flat_width", "finished_garment"),
    "front_body_length": ("length", "finished_garment"),
    "back_body_length": ("length", "finished_garment"),
    "body_length": ("length", "finished_garment"),
    "side_seam_length": ("length", "finished_garment"),
    "shoulder_slope": ("vertical_drop", "finished_garment"),
    "neck_opening_width": ("width", "finished_garment"),
    "front_neck_depth": ("vertical_depth", "finished_garment"),
    "back_neck_depth": ("vertical_depth", "finished_garment"),
    "finished_neck_ribbing_width": ("width", "finished_garment"),
    "approximate_neckline_circumference": ("circumference", "finished_garment"),
    "upper_sleeve_flat_width": ("flat_width", "finished_garment"),
    "upper_sleeve_circumference": ("circumference", "finished_garment"),
    "sleeve_opening_flat_width": ("flat_width", "finished_garment"),
    "sleeve_opening_circumference": ("circumference", "finished_garment"),
    "sleeve_length": ("length", "finished_garment"),
    "sleeve_cap_height": ("vertical_depth", "finished_garment_or_pattern"),
    "sleeve_underarm_length": ("length", "finished_garment_or_pattern"),
    "front_chest_width": ("pattern_width", "pattern"),
    "back_chest_width": ("pattern_width", "pattern"),
    "front_armhole_seam_length": ("seam_length", "pattern"),
    "back_armhole_seam_length": ("seam_length", "pattern"),
    "sleeve_cap_seam_length": ("seam_length", "pattern"),
    "sleeve_underarm_seam_length": ("seam_length", "pattern"),
    "seam_allowance": ("allowance_width", "pattern"),
    "shoulder_seam_allowance": ("allowance_width", "pattern"),
    "side_seam_allowance": ("allowance_width", "pattern"),
    "armhole_seam_allowance": ("allowance_width", "pattern"),
    "neckline_seam_allowance": ("allowance_width", "pattern"),
    "sleeve_underarm_seam_allowance": ("allowance_width", "pattern"),
    "sleeve_hem_allowance": ("hem_allowance_width", "pattern"),
    "bottom_hem_allowance": ("hem_allowance_width", "pattern"),
    "chest_ease": ("ease", "pattern"),
    "waist_ease": ("ease", "pattern"),
    "hem_or_hip_ease": ("ease", "pattern"),
    "shoulder_ease": ("ease", "pattern"),
    "upper_arm_ease": ("ease", "pattern"),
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
    garment_spec: dict[str, Any]
    images: dict[str, dict[str, Any]]
    measurements: dict[str, dict[str, dict[str, Any]]]
    scale_references: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]

    def to_document(self) -> dict[str, Any]:
        """Return serializable metadata; image paths remain local references."""
        required_seam_path_pairs = {
            "front": (
                ("front_left_armhole", "left_sleeve_front_cap"),
                ("front_right_armhole", "right_sleeve_front_cap"),
            ),
            "back": (
                ("back_left_armhole", "left_sleeve_back_cap"),
                ("back_right_armhole", "right_sleeve_back_cap"),
            ),
        }
        missing_feature_seams = []
        for view, pairs in required_seam_path_pairs.items():
            available = {
                feature["name"]
                for feature in self.images[view].get("feature_paths", [])
            }
            for pair in pairs:
                if not available.intersection(pair):
                    missing_feature_seams.append(
                        f"{view}: {' or '.join(pair)}"
                    )

        estimated_feature_seams = [
            f"{view}: {feature['name']}"
            for view in ("front", "back")
            for feature in self.images[view].get("feature_paths", [])
            if feature.get("source") == "synthetic_estimate"
        ]
        measurement_completeness = _measurement_completeness(self.measurements)
        # Feature paths may be added after initial manifest normalization (for
        # example, accepted HRNet image traces). Recompute this warning from
        # the current image data instead of retaining the stale parse-time copy.
        validation_warnings = [
            warning for warning in self.warnings
            if not warning.startswith(
                "Complete 2D panel reconstruction requires an explicit internal "
            )
        ]
        if missing_feature_seams:
            validation_warnings.append(
                "Complete 2D panel reconstruction requires an explicit internal "
                "trace for each armhole/sleeve-cap seam. Add feature_paths to the "
                "corresponding image entries for: "
                + "; ".join(missing_feature_seams)
                + ". Landmark-only curves are provisional and cannot replace these traces."
            )
        back_specific = self.measurements.get("back_view", {})
        shared_finished = self.measurements.get("finished_garment", {})
        back_dimension_fallbacks = {
            "chest_width": "flat_chest_width",
            "body_length": "body_length",
            "shoulder_width": "shoulder_width",
            "waist_width": "waist_flat_width",
            "hem_width": "hem_flat_width",
            "neck_depth": "back_neck_depth",
            "armhole_depth": "armhole_depth",
        }
        back_view_geometry_constraints = {}
        for dimension, shared_name in back_dimension_fallbacks.items():
            specific_item = back_specific.get(dimension)
            shared_item = shared_finished.get(shared_name)
            if isinstance(specific_item, dict) and specific_item.get("apply_to_geometry") is True:
                selected = specific_item
                source_status = "back_view_measurement"
            elif isinstance(shared_item, dict) and (
                shared_item.get("apply_to_geometry") is True
                or dimension in {"chest_width", "body_length"}
            ):
                selected = shared_item
                source_status = "shared_finished_garment_measurement"
            else:
                selected = None
                source_status = "synthetic_template_estimate"
            back_view_geometry_constraints[dimension] = {
                "source_status": source_status,
                "value_mm": None if selected is None else selected["value_mm"],
                "measurement_source": None if selected is None else selected["source"],
                "validation_only_value_mm": (
                    specific_item["value_mm"]
                    if isinstance(specific_item, dict) and specific_item.get("apply_to_geometry") is not True
                    else None
                ),
            }

        return {
            "schema_version": SCHEMA_VERSION,
            "garment_id": self.garment_id,
            "profile_name": self.profile_name,
            "garment_spec": self.garment_spec,
            "image_capture": {
                view: {
                    "garment_face": data["garment_face"],
                    "source_type": data["source_type"],
                    "width_px": data["width_px"],
                    "height_px": data["height_px"],
                    "format": data["format"],
                    "capture": data["capture"],
                    "provenance": data["provenance"],
                    "semantic_landmarks": data.get("semantic_landmarks"),
                    "feature_paths": data.get("feature_paths", []),
                    "path": str(data["path"]),
                }
                for view, data in self.images.items()
            },
            "measurements_mm": self.measurements,
            "scale_references": list(self.scale_references),
            "validation": {
                "status": (
                    "feature_traces_required" if missing_feature_seams
                    else "review_required" if estimated_feature_seams
                    else "ready"
                ),
                "can_reconstruct": not missing_feature_seams,
                "missing_feature_seams": missing_feature_seams,
                "estimated_feature_seams": estimated_feature_seams,
                "measurement_completeness": measurement_completeness,
                "back_view_geometry_constraints": back_view_geometry_constraints,
                "blocking_issues": [],
                "warnings": validation_warnings,
            },
        }


def _measurement_completeness(
    measurements: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Report measurement sufficiency separately from image/geometry readiness."""
    requirements = {
        "two_dimensional_reconstruction": {
            "required": {"finished_garment": ("flat_chest_width", "body_length")},
            "recommended": {
                "finished_garment": ("shoulder_width", "sleeve_length"),
                "body": ("chest_circumference",),
            },
        },
        "mannequin_fitting": {
            "required": {
                "body": (
                    "chest_circumference",
                    "shoulder_width",
                    "upper_arm_circumference",
                    "armhole_depth",
                ),
                "finished_garment": (
                    "flat_chest_width",
                    "shoulder_width",
                    "body_length",
                    "sleeve_length",
                    "upper_sleeve_flat_width",
                    "sleeve_opening_flat_width",
                    "neck_opening_width",
                    "front_neck_depth",
                    "back_neck_depth",
                ),
            },
            "recommended": {
                "body": ("back_width", "neck_circumference", "armhole_circumference"),
                "finished_garment": (
                    "waist_flat_width",
                    "hem_flat_width",
                    "front_body_length",
                    "back_body_length",
                    "armhole_depth",
                    "finished_neck_ribbing_width",
                    "upper_sleeve_circumference",
                    "sleeve_opening_circumference",
                    "side_seam_length",
                ),
            },
        },
    }

    def qualified_names(grouped_names: dict[str, tuple[str, ...]]) -> list[str]:
        return [
            f"{group}.{name}"
            for group, names in grouped_names.items()
            for name in names
        ]

    def missing_names(grouped_names: dict[str, tuple[str, ...]]) -> list[str]:
        return [
            f"{group}.{name}"
            for group, names in grouped_names.items()
            for name in names
            if name not in measurements.get(group, {})
        ]

    result: dict[str, Any] = {}
    for stage, stage_requirements in requirements.items():
        required = stage_requirements["required"]
        recommended = stage_requirements["recommended"]
        missing_required = missing_names(required)
        result[stage] = {
            "measurements_ready": not missing_required,
            "required_measurements": qualified_names(required),
            "missing_required": missing_required,
            "recommended_measurements": qualified_names(recommended),
            "missing_recommended": missing_names(recommended),
        }

    result["conditional"] = [
        {
            "measurements": [
                "body.waist_circumference",
                "finished_garment.waist_flat_width",
            ],
            "condition": "Required when the T-shirt is intentionally shaped or tapered at the waist.",
        },
        {
            "measurements": [
                "body.hip_circumference",
                "finished_garment.hem_flat_width",
            ],
            "condition": "Required when the T-shirt is longline, hip-shaped or has a deliberately shaped hem.",
        },
    ]
    result["measurement_accuracy_note"] = (
        "Readiness checks presence only. Source, confidence, specimen identity and "
        "measurement accuracy must still be reviewed."
    )
    return result


def canonical_measurement_name(name: str) -> str:
    key = "_".join(name.strip().lower().replace("-", " ").split())
    return _NAME_ALIASES.get(key, key)


_SYNTHETIC_BACK_TEMPLATE_LANDMARKS = {
    "collar_center_outer": (400.0, 145.0),
    "collar_l": (355.0, 160.0),
    "collar_inner_edge_anchor_1": (379.0, 172.0),
    "collar_center_inner": (400.0, 180.0),
    "collar_inner_edge_anchor_2": (421.0, 172.0),
    "collar_r": (445.0, 160.0),
    "shoulder_l": (252.0, 180.0),
    "sleeve_l_outer_edge_mid": (160.0, 245.0),
    "cuff_l": (100.0, 355.0),
    "cuff_l_inner": (172.0, 395.0),
    "sleeve_l_inner_edge": (212.0, 345.0),
    "armpit_l": (230.0, 340.0),
    "side_seam_l_upper": (230.0, 500.0),
    "side_seam_l_mid": (230.0, 680.0),
    "hem_l_corner": (230.0, 820.0),
    "hem_center": (400.0, 820.0),
    "hem_r_corner": (570.0, 820.0),
    "side_seam_r_mid": (570.0, 680.0),
    "side_seam_r_upper": (570.0, 500.0),
    "armpit_r": (570.0, 340.0),
    "sleeve_r_inner_edge": (588.0, 345.0),
    "cuff_r_inner": (628.0, 395.0),
    "cuff_r": (700.0, 355.0),
    "sleeve_r_outer_edge_mid": (640.0, 245.0),
    "shoulder_r": (548.0, 180.0),
}


def _synthetic_back_template_landmarks(
    template_name: str,
    *,
    view_measurements: dict[str, dict[str, Any]] | None = None,
    shared_measurements: dict[str, dict[str, Any]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Create a synthetic back view constrained by shared and back-only dimensions."""
    if template_name != "plain_short_sleeve_crew_neck_v1":
        raise ValueError(f"Unsupported synthetic back-view template: {template_name}")

    landmarks = dict(_SYNTHETIC_BACK_TEMPLATE_LANDMARKS)
    specific = view_measurements or {}
    shared = shared_measurements or {}

    def value(group: dict[str, dict[str, Any]], name: str, fallback: float) -> float:
        item = group.get(name)
        return float(item["value_mm"]) if isinstance(item, dict) else fallback

    shared_chest = value(shared, "flat_chest_width", 550.0)
    shared_length = value(shared, "body_length", 720.0)
    def enabled(group: dict[str, dict[str, Any]], name: str) -> dict[str, Any] | None:
        item = group.get(name)
        return item if isinstance(item, dict) and item.get("apply_to_geometry") is True else None

    back_chest_item = enabled(specific, "chest_width")
    back_length_item = enabled(specific, "body_length")
    back_chest = float(back_chest_item["value_mm"]) if back_chest_item else shared_chest
    back_length = float(back_length_item["value_mm"]) if back_length_item else shared_length
    sx = back_chest / shared_chest
    sy = back_length / shared_length
    center_x = 400.0
    top_y = landmarks["collar_center_outer"][1]
    landmarks = {
        name: (center_x + (point[0] - center_x) * sx,
               top_y + (point[1] - top_y) * sy)
        for name, point in landmarks.items()
    }

    def set_width(left_name: str, right_name: str, width_mm: float) -> None:
        width_px = 340.0 * width_mm / shared_chest
        landmarks[left_name] = (center_x - width_px / 2.0, landmarks[left_name][1])
        landmarks[right_name] = (center_x + width_px / 2.0, landmarks[right_name][1])

    shoulder_width = enabled(specific, "shoulder_width") or enabled(shared, "shoulder_width")
    waist_width = enabled(specific, "waist_width") or enabled(shared, "waist_flat_width")
    hem_width = enabled(specific, "hem_width") or enabled(shared, "hem_flat_width")
    neck_depth = enabled(specific, "neck_depth") or enabled(shared, "back_neck_depth")
    armhole_depth = enabled(specific, "armhole_depth") or enabled(shared, "armhole_depth")

    if shoulder_width:
        set_width("shoulder_l", "shoulder_r", float(shoulder_width["value_mm"]))
    if waist_width:
        set_width("side_seam_l_mid", "side_seam_r_mid", float(waist_width["value_mm"]))
    if hem_width:
        set_width("hem_l_corner", "hem_r_corner", float(hem_width["value_mm"]))
    if neck_depth:
        depth_px = 675.0 * float(neck_depth["value_mm"]) / shared_length
        landmarks["collar_center_inner"] = (landmarks["collar_center_inner"][0], top_y + depth_px)
        for name in ("collar_inner_edge_anchor_1", "collar_inner_edge_anchor_2"):
            landmarks[name] = (landmarks[name][0], top_y + depth_px * 0.72)
    if armhole_depth:
        depth_px = 675.0 * float(armhole_depth["value_mm"]) / shared_length
        shoulder_y = (landmarks["shoulder_l"][1] + landmarks["shoulder_r"][1]) / 2.0
        for name in ("armpit_l", "armpit_r"):
            landmarks[name] = (landmarks[name][0], shoulder_y + depth_px)

    return landmarks


def _synthetic_back_feature_paths(
    landmarks: dict[str, tuple[float, float]],
) -> list[dict[str, Any]]:
    """Build explicitly provisional seam curves for the procedural back proxy.

    Each sleeve-cap path is the reverse of its matching bodice armhole path.
    This creates a deterministic seam-length-compatible template pair, not
    evidence of the physical garment's true rear construction.
    """
    required = ("shoulder_l", "armpit_l", "shoulder_r", "armpit_r")
    missing = [name for name in required if name not in landmarks]
    if missing:
        raise ValueError(
            "Synthetic back seam template is missing landmarks: "
            + ", ".join(missing)
        )

    def cubic(p0, p1, p2, p3, count=17):
        result = []
        for index in range(count):
            t = index / (count - 1)
            u = 1.0 - t
            x = u**3*p0[0] + 3*u*u*t*p1[0] + 3*u*t*t*p2[0] + t**3*p3[0]
            y = u**3*p0[1] + 3*u*u*t*p1[1] + 3*u*t*t*p2[1] + t**3*p3[1]
            result.append([round(x, 3), round(y, 3)])
        return result

    generated = []
    for side, label in (("l", "left"), ("r", "right")):
        shoulder = landmarks["shoulder_" + side]
        armpit = landmarks["armpit_" + side]
        dx = armpit[0] - shoulder[0]
        dy = armpit[1] - shoulder[1]
        outward = -1.0 if side == "l" else 1.0
        armhole = cubic(
            shoulder,
            (shoulder[0] + dx*0.22 + outward*9.0,
             shoulder[1] + dy*0.30),
            (armpit[0] - dx*0.18 + outward*5.0,
             armpit[1] - dy*0.24),
            armpit,
        )
        generated.append({
            "name": "back_" + label + "_armhole",
            "points": armhole,
            "source": "synthetic_estimate",
            "confidence": 0.25,
            "assumption": "procedural_back_template_armhole_curve",
        })
        generated.append({
            "name": label + "_sleeve_back_cap",
            "points": list(reversed(armhole)),
            "source": "synthetic_estimate",
            "confidence": 0.25,
            "assumption": "paired_reverse_of_procedural_back_armhole_curve",
        })
    return generated


def _inspect_image(path: Path, label: str, issues: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        issues.append(
            f"{label} image does not exist: {path}. Relative image paths are resolved "
            "from the directory containing the input JSON; place the image there "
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


def _render_synthetic_back_proxy(garment_id: str, template_name: str, landmarks: dict[str, tuple[float, float]] | None = None) -> Path:
    """Render a deterministic, clearly synthetic back-view proxy for a plain T-shirt.

    This is a provisional geometric cue for image-guided reconstruction, not a
    photograph and not a claim about the physical shirt's exact rear silhouette.
    """
    from PIL import Image, ImageDraw

    if template_name != "plain_short_sleeve_crew_neck_v1":
        raise ValueError(f"Unsupported synthetic back-view template: {template_name}")

    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", garment_id).strip("-") or "garment"
    output = (
        Path(tempfile.gettempdir())
        / "fitted-garment-inputs"
        / f"{safe_id}-{template_name}.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    width, height = 800, 1000
    mask = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask)
    points = landmarks or _SYNTHETIC_BACK_TEMPLATE_LANDMARKS
    def xy(name):
        return (float(points[name][0]), float(points[name][1]))

    def smooth_path(anchors, steps=10):
        """Sample a Catmull-Rom contour through ordered silhouette landmarks."""
        result = []
        for index in range(len(anchors) - 1):
            p0 = anchors[max(0, index - 1)]
            p1 = anchors[index]
            p2 = anchors[index + 1]
            p3 = anchors[min(len(anchors) - 1, index + 2)]
            c1 = (p1[0] + (p2[0] - p0[0]) / 6.0,
                  p1[1] + (p2[1] - p0[1]) / 6.0)
            c2 = (p2[0] - (p3[0] - p1[0]) / 6.0,
                  p2[1] - (p3[1] - p1[1]) / 6.0)
            for sample in range(steps):
                t = sample / steps
                u = 1.0 - t
                x = u**3*p1[0] + 3*u*u*t*c1[0] + 3*u*t*t*c2[0] + t**3*p2[0]
                y = u**3*p1[1] + 3*u*u*t*c1[1] + 3*u*t*t*c2[1] + t**3*p2[1]
                result.append((round(x), round(y)))
        result.append((round(anchors[-1][0]), round(anchors[-1][1])))
        return result

    right_outer = smooth_path([
        xy("collar_r"), xy("shoulder_r"),
        xy("sleeve_r_outer_edge_mid"), xy("cuff_r"),
    ])
    right_inner = smooth_path([
        xy("cuff_r_inner"), xy("sleeve_r_inner_edge"), xy("armpit_r"),
    ])
    left_inner = smooth_path([
        xy("armpit_l"), xy("sleeve_l_inner_edge"), xy("cuff_l_inner"),
    ])
    left_outer = smooth_path([
        xy("cuff_l"), xy("sleeve_l_outer_edge_mid"),
        xy("shoulder_l"), xy("collar_l"),
    ])
    neckline = smooth_path([
        xy("collar_l"), xy("collar_center_outer"), xy("collar_r"),
    ])
    silhouette = (
        neckline
        + right_outer[1:]
        + [tuple(map(round, xy("cuff_r_inner")))]
        + right_inner[1:]
        + [tuple(map(round, xy("hem_r_corner"))),
           tuple(map(round, xy("hem_center"))),
           tuple(map(round, xy("hem_l_corner")))]
        + left_inner[1:]
        + [tuple(map(round, xy("cuff_l")))]
        + left_outer[1:]
    )
    mask_draw.polygon(silhouette, fill=255)

    fabric = Image.new("RGBA", (width, height), (190, 192, 194, 255))
    fabric_draw = ImageDraw.Draw(fabric)
    for y in range(height):
        shade = 188 + int(4 * math.sin((y / height) * math.pi))
        fabric_draw.line(
            (0, y, width, y),
            fill=(shade, shade + 1, shade + 2, 255),
        )

    # Transparency is intentional: the synthetic panel has an exact mask and
    # must not depend on a learned photographic background-removal model.
    canvas = Image.new("RGBA", (width, height), (250, 250, 250, 0))
    canvas.paste(fabric, (0, 0), mask)
    draw = ImageDraw.Draw(canvas)

    outline = tuple(silhouette + [silhouette[0]])
    draw.line(outline, fill=(125, 127, 129, 255), width=5, joint="curve")

    # Shallow rear crew-neck opening and collar stitching.
    neck_left = xy("collar_l")
    neck_right = xy("collar_r")
    neck_box = (
        min(neck_left[0], neck_right[0]),
        min(xy("collar_center_outer")[1], neck_left[1]) - 12,
        max(neck_left[0], neck_right[0]),
        max(neck_left[1], neck_right[1]) + 30,
    )
    draw.arc(neck_box, start=0, end=180, fill=(105, 107, 109, 255), width=8)
    draw.arc((neck_box[0] + 7, neck_box[1] + 7, neck_box[2] - 7, neck_box[3] - 7), start=0, end=180, fill=(218, 219, 220, 255), width=3)

    # Sleeve hems, side seams and lower hem are construction cues, not measured edges.
    draw.line((*xy("cuff_l"), *xy("cuff_l_inner")), fill=(132, 134, 136, 255), width=5)
    draw.line((*xy("cuff_r"), *xy("cuff_r_inner")), fill=(132, 134, 136, 255), width=5)
    draw.line((*xy("armpit_l"), *xy("hem_l_corner")), fill=(145, 147, 149, 255), width=2)
    draw.line((*xy("armpit_r"), *xy("hem_r_corner")), fill=(145, 147, 149, 255), width=2)
    draw.line((*xy("hem_l_corner"), *xy("hem_r_corner")), fill=(120, 122, 124, 255), width=5)

    # Preserve the silhouette alpha exactly; decorative stitching must never
    # create extra mask components outside the garment boundary.
    canvas.putalpha(mask)
    canvas.save(output, format="PNG", optimize=True)
    return output


def _normalize_measurement_groups(
    raw_groups: Any,
    issues: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    if not isinstance(raw_groups, dict):
        issues.append("'measurements' must be an object with body, finished_garment, back_view and pattern groups.")
        raw_groups = {}

    normalized: dict[str, dict[str, dict[str, Any]]] = {}
    for group_name in ("body", "finished_garment", "back_view", "pattern"):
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

            apply_to_geometry = item.get("apply_to_geometry", group_name == "back_view")
            if not isinstance(apply_to_geometry, bool):
                issues.append(f"{label}.apply_to_geometry must be a boolean when supplied.")
                continue

            measurement_path = item.get("measurement_path")
            if measurement_path is not None and (
                not isinstance(measurement_path, str) or not measurement_path.strip()
            ):
                issues.append(f"{label}.measurement_path must be a non-empty string when supplied.")
                continue

            value_mm = float(raw_value) * UNITS_TO_MM[unit]
            semantic = _MEASUREMENT_SEMANTICS.get(name)
            group[name] = {
                "value_mm": value_mm,
                "measurement_kind": semantic[0] if semantic else "unspecified",
                "measurement_basis": group_name,
                "original_value": float(raw_value),
                "original_unit": unit,
                "source": source,
                "confidence": None if confidence is None else float(confidence),
                "notes": str(item.get("notes", "")),
                "apply_to_geometry": apply_to_geometry,
                "measurement_path": measurement_path,
            }
        normalized[group_name] = group

    return normalized



def _normalize_garment_spec(raw_spec: Any, issues: list[str]) -> dict[str, Any]:
    """Validate optional style and material facts without guessing unknown values."""
    if raw_spec is None:
        return {}
    if not isinstance(raw_spec, dict):
        issues.append("'garment_spec' must be an object when supplied.")
        return {}

    category = raw_spec.get("category")
    style = raw_spec.get("style")
    if category != "t_shirt":
        issues.append("garment_spec.category must be 't_shirt' for short_sleeve_shirt.")
    if style != "crew_neck_short_sleeve":
        issues.append(
            "garment_spec.style must be 'crew_neck_short_sleeve' for this input profile."
        )

    result: dict[str, Any] = {"category": category, "style": style}
    fit = raw_spec.get("fit")
    if fit is not None:
        if fit not in {"slim", "regular", "relaxed", "oversized"}:
            issues.append("garment_spec.fit must be slim, regular, relaxed or oversized.")
        else:
            result["fit"] = fit

    fabric = raw_spec.get("fabric")
    if not isinstance(fabric, dict):
        issues.append("garment_spec.fabric must be an object.")
        fabric = {}
    construction = fabric.get("construction")
    if construction != "knit":
        issues.append("garment_spec.fabric.construction must be 'knit' for a T-shirt.")
    normalized_fabric: dict[str, Any] = {"construction": construction}

    fiber_content = fabric.get("fiber_content")
    if fiber_content is not None:
        if not isinstance(fiber_content, str) or not fiber_content.strip():
            issues.append("garment_spec.fabric.fiber_content must be a non-empty string.")
        else:
            normalized_fabric["fiber_content"] = fiber_content.strip()

    weight_gsm = fabric.get("weight_gsm")
    if weight_gsm is not None:
        if (
            isinstance(weight_gsm, bool)
            or not isinstance(weight_gsm, (int, float))
            or not math.isfinite(float(weight_gsm))
            or float(weight_gsm) <= 0
        ):
            issues.append("garment_spec.fabric.weight_gsm must be a positive finite number.")
        else:
            normalized_fabric["weight_gsm"] = float(weight_gsm)

    stretch_percentage = fabric.get("stretch_percentage")
    if stretch_percentage is not None:
        if (
            isinstance(stretch_percentage, bool)
            or not isinstance(stretch_percentage, (int, float))
            or not math.isfinite(float(stretch_percentage))
            or not 0 <= float(stretch_percentage) <= 100
        ):
            issues.append(
                "garment_spec.fabric.stretch_percentage must be between 0 and 100."
            )
        else:
            normalized_fabric["stretch_percentage"] = float(stretch_percentage)

    stretch_direction = fabric.get("stretch_direction")
    if stretch_direction is not None:
        if stretch_direction not in {"course", "wale", "both", "unknown"}:
            issues.append(
                "garment_spec.fabric.stretch_direction must be course, wale, both or unknown."
            )
        else:
            normalized_fabric["stretch_direction"] = stretch_direction

    result["fabric"] = normalized_fabric
    return result


def normalize_garment_manifest(
    manifest_path: str | Path,
    *,
    inspect_images: bool = True,
) -> NormalizedGarmentInput:
    """Load, validate and normalize one version-1 image-guided input manifest.

    This stage does not alter or invent measurements. It converts declared
    values to millimetres, validates image provenance/capture requirements and
    produces physical scale references for the existing affine calibrator.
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

    garment_spec = _normalize_garment_spec(raw.get("garment_spec"), issues)

    garment_id = raw.get("garment_id")
    if not isinstance(garment_id, str) or not garment_id.strip():
        issues.append("garment_id must be a non-empty string.")
        garment_id = "invalid-garment"

    raw_images = raw.get("images")
    if not isinstance(raw_images, dict):
        issues.append("'images' must contain front and back image objects.")
        raw_images = {}

    measurements = _normalize_measurement_groups(raw.get("measurements", {}), issues)
    images: dict[str, dict[str, Any]] = {}
    for view in ("front", "back"):
        item = raw_images.get(view)
        if not isinstance(item, dict):
            issues.append(f"images.{view} is required and must be an object.")
            continue

        garment_face = item.get("garment_face")
        if garment_face != view:
            issues.append(
                f"images.{view}.garment_face must be {view!r}; "
                "the image face must be explicit and match its input slot."
            )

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
        if source_type == "synthetic_estimated" and not image_path.startswith("generated:"):
            issues.append(
                "images.back currently supports synthetic_estimated only through a named "
                "generated: template path so it can bypass photographic segmentation and landmark inference."
            )
            continue
        synthetic_landmarks = None
        if image_path.startswith("generated:"):
            if source_type != "synthetic_estimated":
                issues.append(
                    f"images.{view}.generated paths are allowed only for synthetic_estimated inputs."
                )
                continue
            template_name = image_path.removeprefix("generated:")
            try:
                synthetic_landmarks = _synthetic_back_template_landmarks(
                    template_name,
                    view_measurements=measurements.get("back_view", {}),
                    shared_measurements=measurements.get("finished_garment", {}),
                )
                resolved_image_path = _render_synthetic_back_proxy(
                    garment_id, template_name, synthetic_landmarks
                )
            except ValueError as exc:
                issues.append(f"images.{view}.path: {exc}")
                continue
        else:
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
        raw_feature_paths = item.get("feature_paths", [])
        if not isinstance(raw_feature_paths, list):
            issues.append(f"images.{view}.feature_paths must be an array when supplied.")
            raw_feature_paths = []

        normalized_feature_paths = []
        feature_names_seen: set[str] = set()
        for feature_index, feature in enumerate(raw_feature_paths):
            label = f"images.{view}.feature_paths[{feature_index}]"
            if not isinstance(feature, dict):
                issues.append(f"{label} must be an object.")
                continue

            name = feature.get("name")
            if not isinstance(name, str) or not name.strip():
                issues.append(f"{label}.name must be a non-empty string.")
                continue
            if name not in FEATURE_PATH_NAMES_BY_VIEW[view]:
                issues.append(
                    f"{label}.name '{name}' is not a recognized feature path for the {view} view."
                )
                continue
            if name in feature_names_seen:
                issues.append(f"{label}.name duplicates feature path '{name}'.")
                continue

            source = feature.get("source")
            if source not in FEATURE_PATH_SOURCES:
                issues.append(
                    f"{label}.source must be one of {sorted(FEATURE_PATH_SOURCES)}."
                )
                continue

            raw_points = feature.get("points")
            if not isinstance(raw_points, list) or len(raw_points) < 2:
                issues.append(f"{label}.points must contain at least two [x, y] points.")
                continue

            points = []
            valid_points = True
            for point_index, raw_point in enumerate(raw_points):
                if not isinstance(raw_point, (list, tuple)) or len(raw_point) != 2:
                    issues.append(
                        f"{label}.points[{point_index}] must be a two-number [x, y] pair."
                    )
                    valid_points = False
                    break
                x, y = raw_point
                if (
                    isinstance(x, bool) or isinstance(y, bool)
                    or not isinstance(x, (int, float))
                    or not isinstance(y, (int, float))
                    or not math.isfinite(float(x))
                    or not math.isfinite(float(y))
                ):
                    issues.append(
                        f"{label}.points[{point_index}] must contain finite numeric coordinates."
                    )
                    valid_points = False
                    break
                x_value, y_value = float(x), float(y)
                if (
                    technical["width_px"] is not None
                    and not 0 <= x_value < technical["width_px"]
                ) or (
                    technical["height_px"] is not None
                    and not 0 <= y_value < technical["height_px"]
                ):
                    issues.append(
                        f"{label}.points[{point_index}] lies outside the original {view} image."
                    )
                    valid_points = False
                    break
                points.append([x_value, y_value])

            if not valid_points:
                continue
            if len({(point[0], point[1]) for point in points}) < 2:
                issues.append(f"{label}.points must contain at least two distinct points.")
                continue

            confidence = feature.get("confidence")
            if confidence is not None and (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence))
                or not 0.0 <= float(confidence) <= 1.0
            ):
                issues.append(f"{label}.confidence must be between 0 and 1 when supplied.")
                continue

            feature_names_seen.add(name)
            normalized_feature_paths.append({
                "name": name,
                "points": points,
                "source": source,
                "confidence": None if confidence is None else float(confidence),
                "coordinate_space": "original_image_pixels",
            })

        if view == "back" and source_type == "synthetic_estimated":
            supplied_names = {feature["name"] for feature in normalized_feature_paths}
            generated = _synthetic_back_feature_paths(synthetic_landmarks or {})
            normalized_feature_paths.extend(
                feature for feature in generated
                if feature["name"] not in supplied_names
            )

        images[view] = {
            **technical,
            "garment_face": view,
            "feature_paths": normalized_feature_paths,
            "source_type": source_type,
            "capture": {
                name: raw_capture.get(name)
                for name in REQUIRED_CAPTURE_ATTESTATIONS
            },
            "provenance": provenance,
            "semantic_landmarks": synthetic_landmarks,
        }

    if len(images) == 2 and images["front"]["path"] == images["back"]["path"]:
        issues.append("Front and back views must reference two distinct image files.")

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
        measurement_group = "finished_garment"
        selected_measurement_name = measurement_name

        # A synthetic or separately photographed back may have its own
        # measured dimensions. Prefer those values for the back-view scale;
        # otherwise retain the shared finished-garment measurement.
        if view == "back":
            back_override_names = {
                "flat_chest_width": "chest_width",
                "body_length": "body_length",
            }
            override_name = back_override_names.get(measurement_name)
            override = measurements.get("back_view", {}).get(override_name) if override_name else None
            if isinstance(override, dict) and override.get("apply_to_geometry") is True:
                measurement = override
                measurement_group = "back_view"
                selected_measurement_name = override_name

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
            "measurement_group": measurement_group,
            "selected_measurement_name": selected_measurement_name,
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
    required_seam_path_pairs = {
        "front": (
            ("front_left_armhole", "left_sleeve_front_cap"),
            ("front_right_armhole", "right_sleeve_front_cap"),
        ),
        "back": (
            ("back_left_armhole", "left_sleeve_back_cap"),
            ("back_right_armhole", "right_sleeve_back_cap"),
        ),
    }
    missing_feature_seams = []
    for view, pairs in required_seam_path_pairs.items():
        available = {
            feature["name"] for feature in images[view].get("feature_paths", [])
        }
        for pair in pairs:
            if not available.intersection(pair):
                missing_feature_seams.append(
                    f"{view}: {' or '.join(pair)}"
                )
    if missing_feature_seams:
        warnings.append(
            "Complete 2D panel reconstruction requires an explicit internal "
            "trace for each armhole/sleeve-cap seam. Add feature_paths to the "
            "corresponding image entries for: "
            + "; ".join(missing_feature_seams)
            + ". Landmark-only curves are provisional and cannot replace these traces."
        )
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
            "The back input is a synthetic procedural estimate, not a photograph of the physical garment. "
            "Back-view geometry requires visual review and must not be treated as observed evidence."
        )
    single_reference_axes = [
        (view, axis)
        for view in ("front", "back")
        for axis in ("horizontal", "vertical")
        if sum(
            1 for reference in scale_references
            if reference["view"] == view and reference["physical_axis"] == axis
        ) == 1
    ]
    if single_reference_axes:
        axes_label = ", ".join(f"{view} {axis}" for view, axis in single_reference_axes)
        warnings.append(
            "Scale uses one physical reference for these axis/view pairs: "
            f"{axes_label}. Their two-axis transforms are affine estimates, not "
            "independently validated physical calibration. Keep other dimensions "
            "such as shoulder width as independent geometry checks unless their "
            "image spans are confirmed to match the same measured specimen."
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
        garment_spec=garment_spec,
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
