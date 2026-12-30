"""Measurement-constrained local normalization for 2D garment views."""
from __future__ import annotations

from math import hypot, isfinite
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

Point = tuple[float, float]


def _point(value: Sequence[float], name: str) -> Point:
    if len(value) != 2:
        raise ValueError(f"{name} must be a two-dimensional point.")
    x, y = float(value[0]), float(value[1])
    if not isfinite(x) or not isfinite(y):
        raise ValueError(f"{name} must contain finite coordinates.")
    return x, y


def _distance(a: Point, b: Point) -> float:
    return hypot(b[0] - a[0], b[1] - a[1])


def _kernel(points: np.ndarray, anchors: np.ndarray, sigma: float) -> np.ndarray:
    delta = points[:, None, :] - anchors[None, :, :]
    distance_sq = np.sum(delta * delta, axis=2)
    return np.exp(-0.5 * distance_sq / (sigma * sigma))


def _displacement_scalar(point: Point, warp: Mapping) -> Point:
    query = np.asarray([point], dtype=np.float64)
    weights = _kernel(query, warp["anchor_points"], warp["sigma_px"])[0]
    result = weights @ warp["coefficients"]
    return float(result[0]), float(result[1])


def _displacement_arrays(x: np.ndarray, y: np.ndarray, warp: Mapping):
    dx = np.zeros_like(x, dtype=np.float64)
    dy = np.zeros_like(y, dtype=np.float64)
    sigma_sq = warp["sigma_px"] ** 2
    for (anchor_x, anchor_y), (move_x, move_y) in zip(
        warp["anchor_points"], warp["coefficients"]
    ):
        weight = np.exp(
            -0.5 * ((x - anchor_x) ** 2 + (y - anchor_y) ** 2) / sigma_sq
        )
        dx += weight * move_x
        dy += weight * move_y
    return dx, dy


def build_measurement_warp(
    landmarks: Mapping[str, Sequence[float]],
    *,
    shoulder_width_mm: float,
    sleeve_length_mm: float,
    pixels_per_mm: float = 1.0,
    maximum_adjustment_ratio: float = 0.35,
) -> dict:
    """Build a smooth landmark warp enforcing shoulder width and sleeve chords.

    The torso, neckline and hem landmarks remain fixed. Shoulder landmarks move
    symmetrically about their midpoint. Each cuff centre is then placed at the
    measured shoulder-to-cuff chord while preserving its observed direction.
    Sleeve contour landmarks are stretched/compressed along that chord. A
    Gaussian radial-basis field interpolates those displacements smoothly
    through the image and exactly reproduces every landmark constraint.
    """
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
    target_shoulder = float(shoulder_width_mm) * float(pixels_per_mm)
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
    target_shoulders = {
        "shoulder_l": (center[0] - axis[0] * half_target,
                       center[1] - axis[1] * half_target),
        "shoulder_r": (center[0] + axis[0] * half_target,
                       center[1] + axis[1] * half_target),
    }
    exact_targets: dict[str, Point] = dict(points)
    exact_targets.update(target_shoulders)

    target_sleeve = float(sleeve_length_mm) * float(pixels_per_mm)
    sleeve_diagnostics = {}
    adjusted_sleeve_names = set()
    for side in ("l", "r"):
        shoulder_name = f"shoulder_{side}"
        cuff_a_name, cuff_b_name = f"cuff_{side}", f"cuff_{side}_inner"
        shoulder = points[shoulder_name]
        shoulder_target = target_shoulders[shoulder_name]
        cuff_a, cuff_b = points[cuff_a_name], points[cuff_b_name]
        cuff_center = ((cuff_a[0] + cuff_b[0]) / 2.0,
                       (cuff_a[1] + cuff_b[1]) / 2.0)
        vector = (cuff_center[0] - shoulder[0], cuff_center[1] - shoulder[1])
        observed_chord = hypot(*vector)
        if observed_chord <= 1e-6:
            raise ValueError(f"Detected {side}-sleeve shoulder and cuff centre are coincident.")
        adjustment_ratio = abs(target_sleeve - observed_chord) / observed_chord
        if adjustment_ratio > maximum_adjustment_ratio:
            raise ValueError(
                f"{side}-sleeve length correction {adjustment_ratio:.1%} exceeds the "
                f"{maximum_adjustment_ratio:.0%} automatic limit."
            )

        unit = (vector[0] / observed_chord, vector[1] / observed_chord)
        target_cuff_center = (
            shoulder_target[0] + unit[0] * target_sleeve,
            shoulder_target[1] + unit[1] * target_sleeve,
        )
        cuff_translation = (
            target_cuff_center[0] - cuff_center[0],
            target_cuff_center[1] - cuff_center[1],
        )
        exact_targets[cuff_a_name] = (
            cuff_a[0] + cuff_translation[0], cuff_a[1] + cuff_translation[1]
        )
        exact_targets[cuff_b_name] = (
            cuff_b[0] + cuff_translation[0], cuff_b[1] + cuff_translation[1]
        )
        adjusted_sleeve_names.update((cuff_a_name, cuff_b_name))

        factor = target_sleeve / observed_chord
        for name in (
            f"sleeve_{side}_outer_edge_mid",
            f"sleeve_{side}_inner_edge",
        ):
            point = points[name]
            relative = (point[0] - shoulder[0], point[1] - shoulder[1])
            along = relative[0] * unit[0] + relative[1] * unit[1]
            exact_targets[name] = (
                shoulder_target[0] + relative[0] + unit[0] * along * (factor - 1.0),
                shoulder_target[1] + relative[1] + unit[1] * along * (factor - 1.0),
            )
            adjusted_sleeve_names.add(name)

        sleeve_diagnostics[side] = {
            "observed_chord_px": observed_chord,
            "target_chord_px": target_sleeve,
            "observed_chord_mm": observed_chord / pixels_per_mm,
            "normalized_chord_mm": target_sleeve / pixels_per_mm,
            "relative_adjustment": adjustment_ratio,
            "cuff_center_displacement_px": list(cuff_translation),
        }

    # Build a Gaussian RBF displacement field through every detected landmark.
    # Duplicate source coordinates are merged only when their targets agree.
    unique_sources: list[Point] = []
    unique_displacements: list[Point] = []
    for name, source in points.items():
        target = exact_targets[name]
        displacement = (target[0] - source[0], target[1] - source[1])
        duplicate = next(
            (i for i, existing in enumerate(unique_sources)
             if _distance(source, existing) <= 1e-6),
            None,
        )
        if duplicate is not None:
            existing = unique_displacements[duplicate]
            if _distance(displacement, existing) > 1e-4:
                raise ValueError(
                    f"Conflicting measurement constraints at coincident landmark {name!r}."
                )
            continue
        unique_sources.append(source)
        unique_displacements.append(displacement)

    anchor_points = np.asarray(unique_sources, dtype=np.float64)
    displacements = np.asarray(unique_displacements, dtype=np.float64)
    span = max(observed_shoulder, target_sleeve, 1.0)
    sigma = max(24.0, span * 0.45)
    system = _kernel(anchor_points, anchor_points, sigma)
    system += np.eye(len(anchor_points), dtype=np.float64) * 1e-8
    coefficients = np.linalg.solve(system, displacements)

    diagnostics = {
        "status": "applied",
        "method": "gaussian_rbf_landmark_constrained_warp",
        "coordinate_space": "normalized_image_pixels",
        "pixels_per_mm": pixels_per_mm,
        "shoulder_width": {
            "observed_px": observed_shoulder,
            "target_px": target_shoulder,
            "observed_mm": observed_shoulder / pixels_per_mm,
            "normalized_mm": target_shoulder / pixels_per_mm,
            "relative_adjustment": shoulder_ratio,
        },
        "sleeves": sleeve_diagnostics,
        "preserved_dimensions": ["flat_chest_width", "body_length"],
        "preserved_landmarks": [
            name for name in points
            if name not in target_shoulders and name not in adjusted_sleeve_names
        ],
        "maximum_adjustment_ratio": maximum_adjustment_ratio,
        "rbf_anchor_count": len(anchor_points),
        "rbf_sigma_px": sigma,
    }
    return {
        "anchor_points": anchor_points,
        "coefficients": coefficients,
        "sigma_px": sigma,
        "exact_targets": [
            (tuple(points[name]), tuple(target))
            for name, target in exact_targets.items()
        ],
        "diagnostics": diagnostics,
    }


def transform_measurement_point(point: Sequence[float], warp: Mapping) -> Point:
    """Map a point through the same smooth measurement warp as the image."""
    source = _point(point, "point")
    for anchor, target in warp["exact_targets"]:
        if _distance(source, anchor) <= 1e-6:
            return float(target[0]), float(target[1])
    dx, dy = _displacement_scalar(source, warp)
    return source[0] + dx, source[1] + dy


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
    # Invert the forward deformation with fixed-point iterations.
    for _ in range(8):
        dx, dy = _displacement_arrays(source_x, source_y, warp)
        source_x = target_x - dx
        source_y = target_y - dy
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
        "warp_iterations": 8,
    }


__all__ = [
    "build_measurement_warp",
    "transform_measurement_point",
    "warp_image_to_measurements",
]
