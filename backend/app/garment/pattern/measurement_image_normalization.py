"""Measurement-constrained local normalization for 2D garment views."""
from __future__ import annotations

from math import hypot, isfinite
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

Point = tuple[float, float]
Anchor = tuple[Point, Point, float]


def _point(value: Sequence[float], name: str) -> Point:
    if len(value) != 2:
        raise ValueError(f"{name} must be a two-dimensional point.")
    x, y = float(value[0]), float(value[1])
    if not isfinite(x) or not isfinite(y):
        raise ValueError(f"{name} must contain finite coordinates.")
    return x, y


def _distance(a: Point, b: Point) -> float:
    return hypot(b[0] - a[0], b[1] - a[1])


def _weight(distance: np.ndarray | float, radius: float):
    if radius <= 1e-9:
        return np.zeros_like(distance, dtype=np.float64)
    ratio = np.clip(np.asarray(distance, dtype=np.float64) / radius, 0.0, 1.0)
    return 1.0 - (3.0 * ratio * ratio - 2.0 * ratio * ratio * ratio)


def _apply_scalar(point: Point, anchors: Sequence[Anchor]) -> Point:
    wx = wy = total = 0.0
    for origin, displacement, radius in anchors:
        weight = float(_weight(_distance(point, origin), radius))
        wx += displacement[0] * weight
        wy += displacement[1] * weight
        total += weight
    denominator = max(1.0, total)
    return point[0] + wx / denominator, point[1] + wy / denominator


def _apply_arrays(x: np.ndarray, y: np.ndarray, anchors: Sequence[Anchor]):
    dx = np.zeros_like(x, dtype=np.float64)
    dy = np.zeros_like(y, dtype=np.float64)
    total = np.zeros_like(x, dtype=np.float64)
    for (anchor_x, anchor_y), (move_x, move_y), radius in anchors:
        distance = np.hypot(x - anchor_x, y - anchor_y)
        weight = _weight(distance, radius)
        dx += move_x * weight
        dy += move_y * weight
        total += weight
    denominator = np.maximum(1.0, total)
    return x + dx / denominator, y + dy / denominator


def build_measurement_warp(
    landmarks: Mapping[str, Sequence[float]],
    *,
    shoulder_width_mm: float,
    sleeve_length_mm: float,
    pixels_per_mm: float = 1.0,
    maximum_adjustment_ratio: float = 0.35,
) -> dict:
    """Build a smooth local warp enforcing shoulder width and sleeve chords."""
    for name, value in (
        ("shoulder_width_mm", shoulder_width_mm),
        ("sleeve_length_mm", sleeve_length_mm),
        ("pixels_per_mm", pixels_per_mm),
        ("maximum_adjustment_ratio", maximum_adjustment_ratio),
    ):
        if not isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be positive and finite.")

    required = (
        "shoulder_l", "shoulder_r", "collar_l", "collar_r",
        "armpit_l", "armpit_r", "cuff_l", "cuff_l_inner",
        "cuff_r", "cuff_r_inner", "sleeve_l_outer_edge_mid",
        "sleeve_r_outer_edge_mid", "sleeve_l_inner_edge",
        "sleeve_r_inner_edge",
    )
    missing = [name for name in required if name not in landmarks]
    if missing:
        raise ValueError("Measurement normalization is missing landmarks: " + ", ".join(missing))
    points = {name: _point(value, name) for name, value in landmarks.items()}

    left, right = points["shoulder_l"], points["shoulder_r"]
    observed_shoulder = _distance(left, right)
    if observed_shoulder <= 1e-6:
        raise ValueError("Detected shoulder landmarks are coincident.")
    target_shoulder = shoulder_width_mm * pixels_per_mm
    shoulder_ratio = abs(target_shoulder - observed_shoulder) / observed_shoulder
    if shoulder_ratio > maximum_adjustment_ratio:
        raise ValueError(
            f"Shoulder-width correction {shoulder_ratio:.1%} exceeds the "
            f"{maximum_adjustment_ratio:.0%} automatic limit."
        )

    axis = ((right[0] - left[0]) / observed_shoulder,
            (right[1] - left[1]) / observed_shoulder)
    center = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0)
    half_target = target_shoulder / 2.0
    target_left = (center[0] - axis[0] * half_target,
                   center[1] - axis[1] * half_target)
    target_right = (center[0] + axis[0] * half_target,
                    center[1] + axis[1] * half_target)

    shoulder_anchors: list[Anchor] = []
    shoulder_deltas = {
        "l": (target_left[0] - left[0], target_left[1] - left[1]),
        "r": (target_right[0] - right[0], target_right[1] - right[1]),
    }
    for side, shoulder_name, collar_name, armpit_name in (
        ("l", "shoulder_l", "collar_l", "armpit_l"),
        ("r", "shoulder_r", "collar_r", "armpit_r"),
    ):
        shoulder = points[shoulder_name]
        radius = 0.9 * min(
            _distance(shoulder, points[collar_name]),
            _distance(shoulder, points[armpit_name]),
        )
        if radius <= 1e-6:
            raise ValueError(f"Cannot establish a local shoulder support radius for side {side}.")
        shoulder_anchors.append((shoulder, shoulder_deltas[side], radius))

    anchors: list[Anchor] = list(shoulder_anchors)
    exact_targets = dict(points)
    exact_targets["shoulder_l"] = target_left
    exact_targets["shoulder_r"] = target_right
    adjusted_names = {"shoulder_l", "shoulder_r"}
    sleeve_diagnostics = {}
    target_sleeve = sleeve_length_mm * pixels_per_mm
    for side in ("l", "r"):
        shoulder_name = f"shoulder_{side}"
        cuff_a_name, cuff_b_name = f"cuff_{side}", f"cuff_{side}_inner"
        shoulder_after = _apply_scalar(points[shoulder_name], shoulder_anchors)
        cuff_a, cuff_b = points[cuff_a_name], points[cuff_b_name]
        cuff_center = ((cuff_a[0] + cuff_b[0]) / 2.0,
                       (cuff_a[1] + cuff_b[1]) / 2.0)
        cuff_after = _apply_scalar(cuff_center, shoulder_anchors)
        observed = _distance(shoulder_after, cuff_after)
        if observed <= 1e-6:
            raise ValueError(f"Detected {side}-sleeve shoulder and cuff centre are coincident.")
        ratio = abs(target_sleeve - observed) / observed
        if ratio > maximum_adjustment_ratio:
            raise ValueError(
                f"{side}-sleeve length correction {ratio:.1%} exceeds the "
                f"{maximum_adjustment_ratio:.0%} automatic limit."
            )
        vector = (cuff_after[0] - shoulder_after[0],
                  cuff_after[1] - shoulder_after[1])
        delta = (vector[0] * (target_sleeve / observed - 1.0),
                 vector[1] * (target_sleeve / observed - 1.0))
        radius = max(1.0, observed * 0.55)
        sleeve_names = (
            cuff_a_name, cuff_b_name,
            f"sleeve_{side}_outer_edge_mid",
            f"sleeve_{side}_inner_edge",
        )
        anchors.append((cuff_center, delta, radius))
        for name in sleeve_names:
            point = points[name]
            if name in (cuff_a_name, cuff_b_name):
                t = 1.0
            else:
                relative = (point[0] - shoulder_after[0], point[1] - shoulder_after[1])
                t = max(0.0, min(1.0,
                    (relative[0] * vector[0] + relative[1] * vector[1]) / (observed * observed)))
            shoulder_adjusted = _apply_scalar(point, shoulder_anchors)
            target_point = (
                shoulder_adjusted[0] + delta[0] * t,
                shoulder_adjusted[1] + delta[1] * t,
            )
            exact_targets[name] = target_point
            adjusted_names.add(name)
            anchors.append((point, (target_point[0] - point[0], target_point[1] - point[1]), radius))
        sleeve_diagnostics[side] = {
            "observed_chord_px": observed,
            "target_chord_px": target_sleeve,
            "observed_chord_mm": observed / pixels_per_mm,
            "normalized_chord_mm": target_sleeve / pixels_per_mm,
            "relative_adjustment": ratio,
            "cuff_center_displacement_px": list(delta),
        }

    # Explicit zero-displacement anchors keep the torso and neckline fixed
    # while the smooth field deforms only the shoulder/sleeve neighbourhood.
    fixed_radius = max(24.0, 0.45 * max(observed_shoulder, target_sleeve))
    for name, point in points.items():
        if name not in adjusted_names:
            anchors.append((point, (0.0, 0.0), fixed_radius))

    diagnostics = {
        "status": "applied",
        "method": "smooth_local_measurement_displacement_field",
        "coordinate_space": "normalized_image_pixels",
        "pixels_per_mm": pixels_per_mm,
        "shoulder_width": {
            "observed_px": observed_shoulder,
            "target_px": target_shoulder,
            "observed_mm": observed_shoulder / pixels_per_mm,
            "normalized_mm": target_shoulder / pixels_per_mm,
            "relative_adjustment": shoulder_ratio,
            "left_displacement_px": list(shoulder_deltas["l"]),
            "right_displacement_px": list(shoulder_deltas["r"]),
        },
        "sleeves": sleeve_diagnostics,
        "preserved_dimensions": ["flat_chest_width", "body_length"],
        "maximum_adjustment_ratio": maximum_adjustment_ratio,
    }
    return {
        "anchors": anchors,
        "exact_targets": [
            (tuple(points[name]), tuple(target))
            for name, target in exact_targets.items()
        ],
        "diagnostics": diagnostics,
    }


def transform_measurement_point(point: Sequence[float], warp: Mapping) -> Point:
    source = _point(point, "point")
    for anchor, target in warp.get("exact_targets", ()):
        if _distance(source, anchor) <= 1e-6:
            return float(target[0]), float(target[1])
    return _apply_scalar(source, warp["anchors"])


def warp_image_to_measurements(image_path: str | Path, warp: Mapping) -> dict:
    """Warp an already chest/body-calibrated image with the shared local field."""
    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode image for measurement normalization: {path}")
    height, width = image.shape[:2]
    target_x, target_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    source_x = target_x.astype(np.float64)
    source_y = target_y.astype(np.float64)
    for _ in range(6):
        mapped_x, mapped_y = _apply_arrays(source_x, source_y, warp["anchors"])
        source_x = target_x - (mapped_x - source_x)
        source_y = target_y - (mapped_y - source_y)
    if image.ndim == 2:
        border = 255
    elif image.shape[2] == 4:
        border = (255, 255, 255, 0)
    else:
        border = (255, 255, 255)
    warped = cv2.remap(
        image, source_x.astype(np.float32), source_y.astype(np.float32),
        interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )
    if not cv2.imwrite(str(path), warped):
        raise OSError(f"Could not write measurement-normalized image: {path}")
    return {
        "normalized_image": str(path),
        "width_px": width,
        "height_px": height,
        **warp["diagnostics"],
    }


__all__ = ["build_measurement_warp", "transform_measurement_point", "warp_image_to_measurements"]
